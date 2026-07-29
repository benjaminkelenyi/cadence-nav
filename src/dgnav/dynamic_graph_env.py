"""Frontier-driven replacement for NavGPT-2's ``R2RNavBatch``.

Serves the same per-step observation dict the released policy expects, but
built from live depth and features rather than a pre-built Matterport3D
connectivity graph, so an unmodified ``GMapNavAgent`` can run on HM3D.

Each observation carries ``instr_id``, ``scan``, ``viewpoint``, ``viewIndex``,
``position``, ``heading``, ``elevation``, a ``(36, 257, 1408)`` ``feature``
tensor and a ``candidate`` list. Each candidate carries ``viewpointId``,
``pointId``, ``position``, relative and absolute heading/elevation,
``distance`` as the graph edge cost, and its own ``(257, 1408)`` feature slice.
See ``make_candidate``.

``redetect_every_n_steps`` controls how often the full perception sweep runs.
Teacher fields (``gt_path``, ``shortest_distances``) are inference stubs.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Optional

import numpy as np

# These modules live under src_navgpt_r/ on the remote, navgpt_r/src/ locally.
# Either way, this file sits beside them.


# -------------------------------------------------------- coordinate utils


def yaw_elevation_to_view_index(yaw: float, elevation: float,
                                n_yaws: int = 12,
                                n_elevations: int = 3) -> int:
    """Return the panorama view index whose ray most closely matches the
    given relative yaw/elevation. Mirrors NavGPT-2's convention::

        viewIndex = (elevation_row * n_yaws) + yaw_col
        elevation_row 0 = looking down, 1 = horizon, 2 = looking up

    Returns 12 (horizon-forward) when inputs are NaN — defensive against
    bad ``pathfinder.snap_point`` results that can propagate NaN through
    the candidate geometry math.
    """
    if math.isnan(yaw) or math.isnan(elevation):
        return n_yaws  # horizon-forward as a safe default
    # Normalize yaw to [0, 2*pi)
    yaw_mod = yaw % (2 * math.pi)
    yaw_col = int(round(yaw_mod / (2 * math.pi / n_yaws))) % n_yaws

    if n_elevations == 3:
        if elevation < -math.radians(15):
            ele_row = 0
        elif elevation > math.radians(15):
            ele_row = 2
        else:
            ele_row = 1
    else:
        ele_row = 0
    return ele_row * n_yaws + yaw_col


def candidate_relative_geometry(agent_position_hab: np.ndarray,
                                agent_heading: float,
                                candidate_position_hab: np.ndarray
                                ) -> dict:
    """Compute relative heading + elevation from agent pose to candidate.

    Habitat-Sim uses (x, y, z) with y-up. Heading is rotation about y.
    Elevation is the pitch from horizontal toward the candidate.

    Returns dict with: normalized_heading, normalized_elevation,
    rel_heading, rel_elevation, distance.
    """
    dx = candidate_position_hab[0] - agent_position_hab[0]
    dy = candidate_position_hab[1] - agent_position_hab[1]
    dz = candidate_position_hab[2] - agent_position_hab[2]
    horiz = math.hypot(dx, dz)

    # Habitat convention: yaw=0 looks toward -z; positive yaw rotates toward +x.
    # atan2(x, -z) gives the world heading of the displacement.
    world_heading = math.atan2(dx, -dz)
    normalized_heading = world_heading
    rel_heading = (world_heading - agent_heading + math.pi) % (2 * math.pi) - math.pi

    normalized_elevation = math.atan2(dy, horiz) if horiz > 1e-6 else 0.0
    rel_elevation = normalized_elevation  # we render from a fixed-pitch agent
    distance = math.sqrt(dx * dx + dy * dy + dz * dz)

    return {
        "normalized_heading": float(normalized_heading),
        "normalized_elevation": float(normalized_elevation),
        "rel_heading": float(rel_heading),
        "rel_elevation": float(rel_elevation),
        "distance": float(distance),
    }


# ----------------------------------------------------- dynamic graph batch


class DynamicGraphEnvBatch:
    """Drop-in replacement for ``R2RNavBatch`` over a single HM3D scene.

    Single-scene, single-episode-at-a-time for the MVP. Batch=1 simplifies
    the prototype; growing to batch_size=N just means N parallel
    Habitat-Sim instances + N FrontierDetectors, no algorithmic change.
    """

    def __init__(self, sim, scene_id: str, instruction: str,
                 target_object: Optional[str] = None,
                 feature_extractor=None, frontier_detector=None,
                 detector_instance=None, intrinsic=None,
                 sweep_yaws_per_position: int = 8,
                 dedup_radius_m: float = 1.0,
                 redetect_every_n_steps: int = 1,
                 cache=None, max_candidates: int = 12,
                 agent_eye_height: float = 1.5,
                 frame_dump_dir: Optional[str] = None):
        """
        Args:
            sim:                Habitat-Sim Simulator handle (already configured).
            scene_id:           e.g. "00800-TEEsavR23oF"
            instruction:        the ObjectNav instruction text.
            target_object:      optional, for ObjectNav success check.
            feature_extractor:  callable(sim, pos, scene_id) → (36, 257, 1408).
                                If None, expects ``extract_features_at_position``
                                from live_feature_extractor.
            frontier_detector:  callable(sim, current_pos, prev_frames) →
                                list[(x, y, z)]. Legacy MVP interface.
            detector_instance:  a stateful ``FrontierDetector``
                                that persists across step() calls. The env will
                                drive a 360° sweep at each new position and
                                integrate into this detector, then re-cluster
                                to produce fresh candidates. Pair with
                                ``intrinsic``.
            intrinsic:          3×3 camera intrinsic matrix for the sim's depth
                                sensor. Required when ``detector_instance`` is
                                supplied.
            sweep_yaws_per_position: how many yaw bins to scan at each new
                                position (default 8 → 45° per step).
            dedup_radius_m:     skip new candidates within this radius of any
                                already-visited viewpoint (avoids cycles).
            cache:              optional FeatureCache for L3 features.
            max_candidates:     cap candidates passed to the policy.
            agent_eye_height:   how high to place rendered viewpoints above
                                the navmesh floor (matches NavGPT-2's MP3D
                                viewpoint height convention of ~1.5 m).
        """
        self.sim = sim
        self.scene_id = scene_id
        self.instruction = instruction
        self.target_object = target_object
        self.max_candidates = max_candidates
        self.agent_eye_height = agent_eye_height
        self.cache = cache

        if feature_extractor is None:
            from dgnav.live_feature_extractor import extract_features_at_position
            self._extract = lambda pos: extract_features_at_position(
                sim, pos, scene_id, cache=self.cache)
        else:
            self._extract = lambda pos: feature_extractor(sim, pos, scene_id)

        self._frontier_detector = frontier_detector       # legacy callable
        self._detector_instance = detector_instance       # owned
        self._intrinsic = intrinsic
        self._sweep_n_yaws = int(sweep_yaws_per_position)
        self._dedup_radius_m = float(dedup_radius_m)
        # How often the frontier sweep runs:
        #   1   every step, the naive default
        #   N>1 every N steps; other steps rebuild candidate dicts for the new
        #       pose from the cached frontier set, finding no new frontiers
        #   0   only at reset()
        # Features are always extracted at the new position.
        self._redetect_every_n_steps = int(redetect_every_n_steps)
        # Latest detector output; each sweep replaces it. Read by
        # `_update_candidates_from_frozen` on non-sweep steps.
        self._frozen_frontier_positions_hab: list[np.ndarray] | None = None
        self._visited_positions_hab: list[np.ndarray] = []
        self._step_idx = 0
        self._current_position = None      # habitat (x, y_eye, z)
        self._current_viewpoint_id = "hm3d_start"
        self._current_heading = 0.0
        self._current_feature = None       # (36, 257, 1408)
        self._current_candidates: list[dict] = []
        # Every viewpoint seen so far: spawn, visited and current candidates.
        # Only the training teacher reads this.
        self._vpid_to_pos: dict[str, np.ndarray] = {}

        # GMapNavAgent reads these during training; empty dicts keep an
        # accidental read from crashing. Inference never touches them.
        self.shortest_distances: dict = {}
        self.shortest_paths: dict = {}
        self.scans = {scene_id}
        self.name = f"hm3d_{scene_id}"
        self.batch = []  # filled by reset()

        # When set, each _refresh_obs_state() dumps RGB, the occupancy grid
        # and a state manifest. Call set_frame_dump_subdir() per episode, or
        # rollouts overwrite each other's frames.
        self._frame_dump_root: Optional[Path] = (
            Path(frame_dump_dir) if frame_dump_dir else None
        )
        self._frame_dump_dir: Optional[Path] = self._frame_dump_root
        self._last_sweep_was_full: bool = False
        if self._frame_dump_dir is not None:
            self._frame_dump_dir.mkdir(parents=True, exist_ok=True)

    def set_frame_dump_subdir(self, subdir: str) -> None:
        """Switch the frame dump dir to a per-episode sub-folder."""
        if self._frame_dump_root is None:
            return
        self._frame_dump_dir = self._frame_dump_root / subdir
        self._frame_dump_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------- candidate construction

    def _mint_vp_id(self, cluster_idx: int) -> str:
        return f"hm3d_s{self._step_idx}_c{cluster_idx}"

    def make_candidate(self, feature: np.ndarray, frontier_positions_hab,
                       view_index: int) -> list[dict]:
        """Build the candidate-dict list expected by GMapNavAgent.

        Args:
            feature:            (36, 257, 1408) panorama at current pose.
            frontier_positions_hab: list of (x, y, z) habitat world coords
                                from frontier_detector.cluster_centroids().
            view_index:         current panorama view index (0..35) — used
                                to compute relative heading/elevation.

        Returns:
            list of candidate dicts matching the R2RNavBatch contract.
        """
        agent_pos = np.asarray(self._current_position, dtype=np.float64)
        base_heading = (view_index % 12) * math.radians(30)
        base_elevation = (view_index // 12 - 1) * math.radians(30)

        candidates = []
        for cluster_idx, pos in enumerate(frontier_positions_hab):
            pos_arr = np.asarray(pos, dtype=np.float64)
            # snap_point returns NaN for some off-navmesh inputs, and NaN
            # reaches the view-index arithmetic as a ValueError.
            if not np.all(np.isfinite(pos_arr)):
                continue
            geom = candidate_relative_geometry(
                agent_pos, self._current_heading, pos_arr)
            view_idx_for_cand = yaw_elevation_to_view_index(
                geom["rel_heading"], geom["rel_elevation"])
            vp_id = self._mint_vp_id(cluster_idx)
            cand = {
                "heading": geom["rel_heading"] - base_heading,
                "elevation": geom["rel_elevation"] - base_elevation,
                "normalized_heading": geom["normalized_heading"],
                "normalized_elevation": geom["normalized_elevation"],
                "scanId": self.scene_id,
                "viewpointId": vp_id,
                "pointId": view_idx_for_cand,
                "distance": geom["distance"],
                "feature": feature[view_idx_for_cand],   # (257, 1408)
                "position": tuple(float(v) for v in pos_arr),
            }
            candidates.append(cand)
            self._vpid_to_pos[vp_id] = pos_arr.copy()
            if len(candidates) >= self.max_candidates:
                break
        return candidates

    # ----------------------------------------------------- obs / step / reset

    def _get_obs(self) -> list[dict]:
        """Return single-agent obs dict in a length-1 list (batch=1)."""
        if self._current_feature is None:
            raise RuntimeError("Call reset() before _get_obs()")
        ob = {
            "instr_id": f"{self.scene_id}_ep0",
            "scan": self.scene_id,
            "viewpoint": self._current_viewpoint_id,
            "viewIndex": 12,                 # horizon-forward view
            "position": tuple(float(v) for v in self._current_position),
            "heading": float(self._current_heading),
            "elevation": 0.0,
            "feature": self._current_feature,
            "candidate": self._current_candidates,
            "navigableLocations": {},        # MatterSim-specific; unused here
            "instruction": self.instruction,
            "gt_path": [],                   # ObjectNav has no GT viewpoint path
            "path_id": None,
            "distance": 0.0,                 # filled by ObjectNav success checker
        }
        return [ob]

    def reset(self, start_position_hab: Optional[np.ndarray] = None,
              start_heading: float = 0.0) -> list[dict]:
        """Start a new episode at the given position (or a random navigable point)."""
        if start_position_hab is None:
            start_position_hab = np.asarray(
                self.sim.pathfinder.get_random_navigable_point(),
                dtype=np.float64)
        self._step_idx = 0
        self._current_position = start_position_hab
        self._current_viewpoint_id = "hm3d_start"
        self._current_heading = float(start_heading)
        self._visited_positions_hab = [start_position_hab.copy()]
        self._frozen_frontier_positions_hab = None
        # Reset the vpid→position registry; spawn vp will be inserted below.
        self._vpid_to_pos = {"hm3d_start": start_position_hab.copy()}

        self._teleport_agent(start_position_hab, start_heading)
        self._refresh_obs_state()
        self.batch = [{"instr_id": f"{self.scene_id}_ep0",
                       "scan": self.scene_id,
                       "path": [self._current_viewpoint_id],
                       "instruction": self.instruction,
                       "path_id": None}]
        return self._get_obs()

    def step(self, actions) -> list[dict]:
        """Take an action — a list of selected viewpointId strings (one per agent)."""
        self._step_idx += 1
        # actions is a list because GMapNavAgent expects batched
        target_vp_id = actions[0]
        target_pos_hab = None
        for cand in self._current_candidates:
            if cand["viewpointId"] == target_vp_id:
                target_pos_hab = np.asarray(cand["position"], dtype=np.float64)
                break
        if target_pos_hab is None:
            # STOP or invalid action — stay put
            return self._get_obs()

        # Snap to navmesh (frontier centroids can land off the navigable area)
        snapped = self.sim.pathfinder.snap_point(target_pos_hab)
        snapped = np.asarray(snapped, dtype=np.float64)

        self._current_position = snapped
        self._current_viewpoint_id = target_vp_id
        # Update the vpid→position registry with the SNAPPED position
        # (the centroid stored in _vpid_to_pos earlier was unsnapped).
        self._vpid_to_pos[target_vp_id] = snapped.copy()
        # Append BEFORE the sweep so the next dedup filter excludes us.
        self._visited_positions_hab.append(snapped.copy())
        self._teleport_agent(snapped, self._current_heading)
        self._refresh_obs_state()
        return self._get_obs()

    # --------------------------------------------------- internal mechanics

    def _teleport_agent(self, position_hab: np.ndarray, heading: float) -> None:
        """Move the underlying Habitat-Sim agent to (position, heading)."""
        agent = self.sim.get_agent(0)
        state = agent.get_state()
        state.position = position_hab.astype(np.float32)
        # heading rotation about y-axis (Habitat is y-up)
        cy, sy = math.cos(heading / 2), math.sin(heading / 2)
        try:
            import quaternion as nq    # numpy-quaternion
            state.rotation = nq.quaternion(cy, 0.0, sy, 0.0)
        except ImportError:
            # Magnum quaternion form: (axis_vec, scalar)
            state.rotation = ([0.0, sy, 0.0], cy)
        agent.set_state(state)

    def _refresh_obs_state(self) -> None:
        """Re-extract features at current position and refresh candidate set.

        Three paths, in priority order:
          1. ``detector_instance`` set: sweep 360° at the new position,
             integrate, re-cluster and rebuild the candidate list.
          2. ``frontier_detector`` callable set: one-shot detection instead.
          3. Neither: leave the candidates for the caller's ``set_candidates``.
        """
        if self._detector_instance is not None:
            # Cadence rule; see ``_redetect_every_n_steps`` in __init__.
            is_first_call = self._frozen_frontier_positions_hab is None
            n = self._redetect_every_n_steps
            if is_first_call:
                # First call (reset()): always sweep — we need an initial
                # candidate set before the agent can even pick its first action.
                should_sweep = True
            elif n <= 0:
                # Never re-detect after spawn.
                should_sweep = False
            else:
                # step() increments _step_idx before calling us, so reset
                # sees 0 (handled above) and the first step sees 1.
                should_sweep = (self._step_idx % n == 0)

            if should_sweep:
                self._sweep_and_integrate()
            self._current_feature = self._extract(self._current_position)
            if should_sweep:
                self._update_candidates_from_detector()
                # Always refresh the frozen cache after a sweep — non-sweep
                # steps until the NEXT sweep will reuse this snapshot.
                self._frozen_frontier_positions_hab = [
                    np.asarray(c["position"], dtype=np.float64)
                    for c in self._current_candidates
                ]
            else:
                # Rebuild candidate dicts for the new pose from the cached
                # positions. No new frontiers are discovered.
                self._update_candidates_from_frozen()
            self._last_sweep_was_full = bool(should_sweep)
            if self._frame_dump_dir is not None:
                self._dump_frame()
            return

        self._current_feature = self._extract(self._current_position)
        if self._frontier_detector is not None:
            frontier_positions = self._frontier_detector(
                self.sim, self._current_position)
            self._current_candidates = self.make_candidate(
                self._current_feature, frontier_positions, view_index=12)

    def _dump_frame(self) -> None:
        """Save per-step demo artifacts: RGB view, occupancy map, manifest.

        Layout in the dump dir:
            stepNN_rgb.png       — forward-facing RGB at current pose
            stepNN_occupancy.png — top-down occupancy + frontiers + agent
            stepNN.json          — pose, candidates, sweep flag, selected vp
        """
        import json
        from PIL import Image as _Image

        step = int(self._step_idx)
        d = self._frame_dump_dir

        # ─── (1) RGB view ───
        try:
            obs = self.sim.get_sensor_observations()
            rgb = np.asarray(obs.get("color", obs.get("rgb")))
            if rgb is not None and rgb.size:
                # RGBA -> RGB
                if rgb.shape[-1] == 4:
                    rgb = rgb[..., :3]
                _Image.fromarray(rgb.astype(np.uint8)).save(
                    d / f"step{step:02d}_rgb.png")
        except Exception as e:
            print(f"[warn] rgb dump failed at step {step}: {e}")

        # ─── (2) Top-down occupancy (uses detector's render_colorized) ───
        if self._detector_instance is not None:
            try:
                det = self._detector_instance
                frontiers = det.find_frontiers()
                # The env stores habitat coords (x_hab, y_hab=up, z_hab); the
                # detector lives in its own (x_det, y_det) plane where the
                # mapping is (x_det, y_det) = (x_hab, z_hab).
                candidates_2d = [
                    (float(c["position"][0]), float(c["position"][2]),
                     int(c.get("pointId", 0)))
                    for c in self._current_candidates
                ]
                agent_xy = (float(self._current_position[0]),
                            float(self._current_position[2]))
                img = det.render_colorized(frontiers=frontiers,
                                            candidates=candidates_2d,
                                            agent_xy=agent_xy)
                _Image.fromarray(img).save(d / f"step{step:02d}_occupancy.png")
            except Exception as e:
                print(f"[warn] occupancy dump failed at step {step}: {e}")

        # ─── (3) Manifest ───
        manifest = {
            "step": step,
            "position_hab": [float(x) for x in self._current_position],
            "heading_rad": float(self._current_heading),
            "sweep_this_step": bool(self._last_sweep_was_full),
            "candidates": [
                {"viewpointId": c["viewpointId"],
                 "position": [float(p) for p in c["position"]],
                 "distance": float(c["distance"])}
                for c in self._current_candidates
            ],
        }
        with open(d / f"step{step:02d}.json", "w") as f:
            json.dump(manifest, f, indent=2)

    def _sweep_and_integrate(self) -> None:
        """Rotate 360° in place, integrating depth into the persistent detector.

        Restores the agent's heading at the end so feature extraction sees
        a deterministic orientation.
        """
        from dgnav.habitat_utils import (
            get_cam_to_world,
            habitat_extrinsic_to_detector_world_to_cam,
        )
        assert self._intrinsic is not None, "intrinsic required for sweep"
        original_heading = self._current_heading
        n = max(1, self._sweep_n_yaws)
        for i in range(n):
            obs = self.sim.get_sensor_observations()
            depth = np.asarray(obs["depth"]).astype(np.float32)
            T_hab = get_cam_to_world(self.sim)
            T_det = habitat_extrinsic_to_detector_world_to_cam(T_hab)
            self._detector_instance.integrate(depth, self._intrinsic, T_det)
            # Rotate via direct heading update; teleport keeps position fixed.
            self._current_heading = original_heading + (i + 1) * 2 * math.pi / n
            self._teleport_agent(self._current_position, self._current_heading)
        # Restore the original heading
        self._current_heading = original_heading
        self._teleport_agent(self._current_position, original_heading)

    def _update_candidates_from_detector(self) -> None:
        """Cluster the current occupancy grid + filter visited, refresh candidates.

        Important: ``pathfinder.snap_point`` can move the centroid by several
        metres to land on the navmesh, so dedup must run on the *snapped*
        position. Otherwise the policy can revisit an old viewpoint that
        a slightly-offset frontier centroid happens to snap to.
        """
        det = self._detector_instance
        clusters = det.cluster_frontiers(det.find_frontiers())
        cur_y = float(self._current_position[1])

        # Pre-snap all cluster centroids to the navmesh
        snapped_all = []
        for (x_det, y_det, _n) in clusters:
            raw = np.array([float(x_det), cur_y, float(y_det)],
                           dtype=np.float64)
            snapped_all.append(np.asarray(self.sim.pathfinder.snap_point(raw),
                                          dtype=np.float64))

        positions_hab: list[np.ndarray] = []
        for snapped in snapped_all:
            if any(np.linalg.norm(snapped - vp) < self._dedup_radius_m
                   for vp in self._visited_positions_hab):
                continue
            if any(np.linalg.norm(snapped - p) < self._dedup_radius_m
                   for p in positions_hab):
                continue
            positions_hab.append(snapped)
            if len(positions_hab) >= self.max_candidates:
                break

        # Fallback: if dedup leaves nothing, keep the unfiltered list so the
        # policy still has something to STOP on. Better than crashing the
        # rollout with zero candidates.
        if not positions_hab and snapped_all:
            for snapped in snapped_all[: self.max_candidates]:
                positions_hab.append(snapped)

        self._current_candidates = self.make_candidate(
            self._current_feature, positions_hab, view_index=12)

    def _update_candidates_from_frozen(self) -> None:
        """Ablation: rebuild candidate dicts from the spawn-time frontier set.

        Used when ``redetect_on_step=False``. We do *not* sweep, do *not*
        re-cluster — we just re-use the frontier positions captured at
        reset() and recompute the per-step relative angles + dedup.
        """
        if self._frozen_frontier_positions_hab is None:
            self._current_candidates = []
            return
        kept = []
        for pos in self._frozen_frontier_positions_hab:
            if any(np.linalg.norm(pos - vp) < self._dedup_radius_m
                   for vp in self._visited_positions_hab):
                continue
            kept.append(pos)
            if len(kept) >= self.max_candidates:
                break
        # Fallback to unfiltered if dedup empties the list
        if not kept:
            kept = list(self._frozen_frontier_positions_hab[: self.max_candidates])
        self._current_candidates = self.make_candidate(
            self._current_feature, kept, view_index=12)

    def set_candidates(self, frontier_positions_hab) -> None:
        """Inject externally-computed frontier positions (MVP)."""
        if self._current_feature is None:
            raise RuntimeError("Call reset() before set_candidates()")
        self._current_candidates = self.make_candidate(
            self._current_feature, frontier_positions_hab, view_index=12)

    # ----------------------------------------------- STOP verification hook

    def teleport_to(self, position_hab: np.ndarray) -> None:
        """Move the agent to ``position_hab`` and record it in the visited trail.

        Used by the detection-verified STOP path: when the verifier proposes
        a refined position, we want the scorer to see the corrected position
        as the final episode pose, and SPL to count the extra path segment.
        """
        snapped = np.asarray(self.sim.pathfinder.snap_point(position_hab),
                             dtype=np.float64)
        self._current_position = snapped
        self._visited_positions_hab.append(snapped.copy())
        self._teleport_agent(snapped, self._current_heading)

    # ----------------------------------------------------- compatibility API

    def size(self) -> int:
        return 1

    def _next_minibatch(self, *args, **kwargs) -> None:
        pass  # only one episode in scope

    def reset_epoch(self, *args, **kwargs) -> None:
        self._step_idx = 0
