"""Dynamic-graph environment that also offers object-goal candidates.

Frontier centroids sit on the explored/unknown boundary, so a policy limited to
them can never stop within 1 m of an object *inside* explored space. This runs
a detector on the RGB the frontier sweep already renders, and injects a
navmesh-snapped standoff viewpoint facing the detection.

The injected candidate fills the same dict contract as any other, so the frozen
policy simply sees one more viewpoint. Object maths is in Habitat's y-up frame.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Optional

import numpy as np


from dgnav.dynamic_graph_env import (  # noqa: E402
    DynamicGraphEnvBatch,
    candidate_relative_geometry,
    yaw_elevation_to_view_index,
)


class ObjectAwareGraphEnvBatch(DynamicGraphEnvBatch):
    """DynamicGraphEnvBatch + detection-triggered object-goal candidates."""

    def __init__(self, *args,
                 detection_tracker=None,
                 standoff_m: float = 1.0,
                 snap_tolerance_m: float = 0.75,
                 max_object_goals: int = 2,
                 inject_low_trust: bool = True,
                 blacklist_radius_m: float = 0.75,
                 blacklist_cooldown_steps: int = 6,
                 approach_detect_yaws: int = 4,
                 verify_box_threshold: float = 0.25,
                 verify_min_agree_views: int = 1,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self._detection_tracker = detection_tracker
        self._standoff_m = float(standoff_m)
        self._snap_tol_m = float(snap_tolerance_m)
        self._max_object_goals = int(max_object_goals)
        self._inject_low_trust = bool(inject_low_trust)
        self._blacklist_radius_m = float(blacklist_radius_m)
        self._blacklist_cooldown = int(blacklist_cooldown_steps)
        self._approach_detect_yaws = int(approach_detect_yaws)
        # Verify (close-range re-detection) uses a MORE LENIENT bar than
        # arming: once we've committed and walked up to the object, we just
        # confirm presence. Strict verify was the cause of the "lost" demotes.
        self._verify_box_threshold = float(verify_box_threshold)
        self._verify_min_agree_views = int(verify_min_agree_views)

        # Most-recent aggregated detection (refreshed on each full sweep).
        self._last_detection: Optional[dict] = None
        # Demoted object positions: list of (xyz, step_when_blacklisted).
        self._rejected_obj_xyz: list[tuple] = []
        # Diagnostics surfaced to the eval harness.
        self.diag_object_goals_injected = 0

    # ------------------------------------------------------- target plumbing
    def set_target_object(self, category: str) -> None:
        """Set the current episode's target category (used by the detector)."""
        self.target_object = category

    # ------------------------------------------------------------ episode reset
    def reset(self, *args, **kwargs):
        # Clear object-aware episode state BEFORE the parent triggers the
        # first sweep (parent.reset → _refresh_obs_state → _sweep_and_integrate).
        self._last_detection = None
        self._rejected_obj_xyz = []
        self.diag_object_goals_injected = 0
        return super().reset(*args, **kwargs)

    # --------------------------------------------- sweep + detection (override)
    def _sweep_and_integrate(self) -> None:
        """360 deg sweep: integrate depth (as parent) AND run detection on RGB.

        Faithful re-implementation of the parent loop (dynamic_graph_env.py:562)
        with two additions: capture per-yaw RGB+T, then aggregate detections
        into ``self._last_detection``.
        """
        from dgnav.habitat_utils import (
            get_cam_to_world,
            habitat_extrinsic_to_detector_world_to_cam,
        )
        assert self._intrinsic is not None, "intrinsic required for sweep"
        do_detect = (self._detection_tracker is not None and
                     bool(self.target_object))
        original_heading = self._current_heading
        n = max(1, self._sweep_n_yaws)
        frames = []
        for i in range(n):
            obs = self.sim.get_sensor_observations()
            depth = np.asarray(obs["depth"]).astype(np.float32)
            T_hab = get_cam_to_world(self.sim)
            T_det = habitat_extrinsic_to_detector_world_to_cam(T_hab)
            self._detector_instance.integrate(depth, self._intrinsic, T_det)
            if do_detect:
                rgb = np.asarray(obs.get("color", obs.get("rgb")))
                if rgb is not None and rgb.size:
                    frames.append((rgb, depth, T_hab))
            self._current_heading = original_heading + (i + 1) * 2 * math.pi / n
            self._teleport_agent(self._current_position, self._current_heading)
        # Restore original heading (parent contract).
        self._current_heading = original_heading
        self._teleport_agent(self._current_position, original_heading)

        if do_detect and frames:
            self._detection_tracker.free_gpu()
            self._last_detection = self._detection_tracker.aggregate_sweep(
                frames, self._intrinsic, self.target_object,
                self._current_position)
        # else: keep the previous _last_detection (object hasn't moved); a
        # non-sweep step will still re-inject it from the new pose.

    # ----------------------------------------- candidate refresh (override)
    def _refresh_obs_state(self) -> None:
        super()._refresh_obs_state()
        # After frontier candidates are built (or reused), append object-goals.
        try:
            self._inject_object_goal_candidates()
        except Exception as e:  # never let injection crash a rollout
            print(f"[ObjectAwareEnv] inject failed at step "
                  f"{self._step_idx}: {type(e).__name__}: {e}")

    # ------------------------------------------- on-demand detection (APPROACH)
    def detect_object_only(self, n_yaws: Optional[int] = None) -> Optional[dict]:
        """Lightweight detection-only mini-sweep at the current pose.

        Used by the approach controller every step (decoupled from the
        frontier cadence). Renders ``n_yaws`` views, runs the tracker, and
        returns the aggregated detection (or None).
        """
        if self._detection_tracker is None or not self.target_object:
            return None
        from dgnav.habitat_utils import get_cam_to_world
        n = max(1, int(n_yaws if n_yaws is not None else self._approach_detect_yaws))
        original_heading = self._current_heading
        frames = []
        for i in range(n):
            obs = self.sim.get_sensor_observations()
            rgb = np.asarray(obs.get("color", obs.get("rgb")))
            depth = np.asarray(obs["depth"]).astype(np.float32)
            T_hab = get_cam_to_world(self.sim)
            if rgb is not None and rgb.size:
                frames.append((rgb, depth, T_hab))
            self._current_heading = original_heading + (i + 1) * 2 * math.pi / n
            self._teleport_agent(self._current_position, self._current_heading)
        self._current_heading = original_heading
        self._teleport_agent(self._current_position, original_heading)
        if not frames:
            return None
        self._detection_tracker.free_gpu()
        return self._detection_tracker.aggregate_sweep(
            frames, self._intrinsic, self.target_object, self._current_position,
            box_threshold=self._verify_box_threshold,
            min_agree_views=self._verify_min_agree_views)

    # ------------------------------------------------------------- blacklist
    def blacklist_object(self, obj_xyz) -> None:
        """Demote a (false/failed) object position so it isn't re-injected."""
        self._rejected_obj_xyz.append(
            (np.asarray(obj_xyz, dtype=np.float64), int(self._step_idx)))

    def _is_blacklisted(self, obj_xyz: np.ndarray) -> bool:
        o = np.asarray(obj_xyz, dtype=np.float64)
        for rej, step in self._rejected_obj_xyz:
            if self._step_idx - step > self._blacklist_cooldown:
                continue
            if np.linalg.norm(o[[0, 2]] - rej[[0, 2]]) < self._blacklist_radius_m:
                return True
        return False

    # ------------------------------------------------------ standoff geometry
    def _is_reachable(self, src: np.ndarray, dst: np.ndarray) -> bool:
        try:
            import habitat_sim
            sp = habitat_sim.ShortestPath()
            sp.requested_start = np.asarray(src, dtype=np.float32)
            sp.requested_end = np.asarray(dst, dtype=np.float32)
            if self.sim.pathfinder.find_path(sp):
                return math.isfinite(sp.geodesic_distance)
        except Exception:
            pass
        return False

    def _compute_standoff(self, agent_pos: np.ndarray,
                          obj_xyz: np.ndarray) -> Optional[np.ndarray]:
        """~standoff_m short of the object along the agent->object ray,
        floor-height locked, navmesh-snapped with a tolerance + reachability
        check. Returns None if no safe standoff exists."""
        delta = np.asarray(obj_xyz) - np.asarray(agent_pos)
        horiz = np.array([delta[0], 0.0, delta[2]], dtype=np.float64)
        d = float(np.linalg.norm(horiz))
        unit = horiz / d if d > 1e-6 else np.array([1.0, 0.0, 0.0])
        standoff = np.asarray(obj_xyz, dtype=np.float64) - unit * self._standoff_m
        standoff[1] = float(agent_pos[1])  # lock to agent's floor

        def _try_snap(p):
            snp = np.asarray(self.sim.pathfinder.snap_point(p), dtype=np.float64)
            if not np.all(np.isfinite(snp)):
                return None
            if np.linalg.norm(snp - p) > self._snap_tol_m:
                return None
            return snp

        snapped = _try_snap(standoff)
        if snapped is None:
            # Standoff snapped through a wall — try the object point itself.
            alt = np.asarray(obj_xyz, dtype=np.float64).copy()
            alt[1] = float(agent_pos[1])
            snapped = _try_snap(alt)
        if snapped is None:
            return None
        if not self._is_reachable(agent_pos, snapped):
            return None
        return snapped

    # -------------------------------------------------- object-goal injection
    def _build_object_goal_candidate(self, standoff: np.ndarray,
                                     obj_xyz: np.ndarray, det: dict,
                                     k: int) -> dict:
        agent_pos = np.asarray(self._current_position, dtype=np.float64)
        # view_index=12 (horizon-forward) ⇒ base_heading=base_elevation=0,
        # matching make_candidate's convention.
        geom = candidate_relative_geometry(
            agent_pos, self._current_heading, np.asarray(standoff))
        obj_geom = candidate_relative_geometry(
            agent_pos, self._current_heading, np.asarray(obj_xyz))
        # Feature = the panorama view bin looking AT the object (same ray as
        # the standoff), so the EVA-CLIP-g token the policy reads depicts the
        # target, not empty floor.
        view_idx = yaw_elevation_to_view_index(
            obj_geom["rel_heading"], obj_geom["rel_elevation"])
        vp_id = f"objgoal_s{self._step_idx}_{k}"
        cand = {
            "heading": geom["rel_heading"],
            "elevation": geom["rel_elevation"],
            "normalized_heading": geom["normalized_heading"],
            "normalized_elevation": geom["normalized_elevation"],
            "scanId": self.scene_id,
            "viewpointId": vp_id,
            "pointId": view_idx,
            "distance": geom["distance"],
            "feature": self._current_feature[view_idx],
            "position": tuple(float(v) for v in standoff),
            # object-aware extras (ignored by the frozen policy):
            "is_object_goal": True,
            "obj_xyz": tuple(float(v) for v in np.asarray(obj_xyz)),
            "det_confidence": float(det["confidence"]),
            "det_trust": str(det["trust"]),
            "det_n_views": int(det["n_views"]),
        }
        self._vpid_to_pos[vp_id] = np.asarray(standoff, dtype=np.float64)
        return cand

    def _inject_object_goal_candidates(self) -> None:
        det = self._last_detection
        if det is None:
            return
        if det["trust"] != "high" and not self._inject_low_trust:
            return
        obj_xyz = np.asarray(det["obj_xyz"], dtype=np.float64)
        if self._is_blacklisted(obj_xyz):
            return
        standoff = self._compute_standoff(
            np.asarray(self._current_position, dtype=np.float64), obj_xyz)
        if standoff is None:
            return
        cand = self._build_object_goal_candidate(standoff, obj_xyz, det, k=0)

        # Make room: keep all object-goals (≤ max_object_goals) + frontiers up
        # to the global cap. Object-goals are prepended so they survive the cap.
        frontier_cands = [c for c in self._current_candidates
                          if not c.get("is_object_goal")]
        obj_cands = [c for c in self._current_candidates
                     if c.get("is_object_goal")]
        obj_cands.append(cand)
        # Dedup object-goals against each other by standoff position.
        deduped = []
        for c in obj_cands:
            p = np.asarray(c["position"], dtype=np.float64)
            if any(np.linalg.norm(p - np.asarray(o["position"])) < self._blacklist_radius_m
                   for o in deduped):
                continue
            deduped.append(c)
        obj_cands = deduped[: self._max_object_goals]
        keep_frontiers = max(0, self.max_candidates - len(obj_cands))
        self._current_candidates = obj_cands + frontier_cands[:keep_frontiers]
        self.diag_object_goals_injected += 1
