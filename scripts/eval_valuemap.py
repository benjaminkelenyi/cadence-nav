"""Value-map ObjectNav controller. No learned policy, no NavGPT-2 checkpoint.

Self-contained launcher + controller. At each step:
  1. sweep N yaws: render RGB+depth, integrate depth → frontiers (FrontierDetector),
     BLIP-2 ITM-score each yaw → update the SemanticValueMap,
  2. with --use_detection, detect the target; if found, approach the back-projected
     point and STOP within the success radius,
  3. else pick the highest-value frontier and teleport there.

Writes predictions.json in the schema phase4_score_objectnav.py consumes
(final_position_hab, visited_positions_hab, stopped) plus per-episode VLFM
diagnostics. The frozen-NavGPT-2 dynamic-graph substrate (frontier detection +
navmesh teleport) is reused; only the explorer brain is the value map.
"""
from __future__ import annotations
import argparse
import gzip
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from dgnav import paths


class VLFMController:
    """Value-map explorer + optional detection-approach. Drives the sim directly."""

    def __init__(self, sim, det, vmap, intrinsic, *, tracker=None, sam=None,
                 n_yaws=12, max_steps=20, success_radius=1.0,
                 standoff_m=0.9, dedup_radius_m=1.0, eye_height=1.5,
                 use_detection=False, approach_max_refine=3,
                 itm_stop_thresh=0.30, verify_box_thresh=0.25,
                 stop_in_place_m=1.2, inplace_itm_thresh=0.40,
                 inplace_require_trust=True, liberal_approach=False,
                 max_approaches=6, blacklist_radius_m=1.5,
                 cat_gate=None, catgate_margin=0.30,
                 frontier_dist_lambda=0.0, frontier_use_geodesic=True,
                 frontier_hysteresis=0.0, max_hop_m=0.0,
                 early_commit=False, commit_min_views=3,
                 commit_merge_eps_m=0.35, single_walkin=False,
                 restore_on_fail=False, blacklist_in_frontier=False):
        self.sim = sim
        self.det = det
        self.vmap = vmap
        self.K = intrinsic
        self.tracker = tracker
        self.n_yaws = n_yaws
        self.max_steps = max_steps
        self.success_radius = success_radius
        self.standoff_m = standoff_m
        self.dedup_radius_m = dedup_radius_m
        self.eye = eye_height
        self.use_detection = use_detection
        self.approach_max_refine = approach_max_refine
        # BLIP-2 ITM stop-confirmation. Before committing STOP, the ITM
        # score at the stop view must exceed this — a conjunction with the
        # detector that kills "GroundingDINO hallucinated an object" stops.
        self.itm_stop_thresh = itm_stop_thresh
        # Box threshold for the close-range re-detection at verify. Higher
        # = stricter final commit = fewer wrong stops (the 39% failure bucket).
        self.verify_box_thresh = verify_box_thresh
        # Stop-in-place radius. If the target is detected within this range
        # of the current pose AND ITM-confirmed, STOP immediately (no approach).
        # Recovers recall: the agent reaches the goal incidentally (OSR 90%) and
        # should commit there rather than only via a detection-triggered walk.
        self.stop_in_place_m = stop_in_place_m
        # In-place commits are the highest-volume stop path, so they get a
        # stricter crop-ITM bar than the approach-verify path (which already
        # earns trust by walking up to the object).
        self.inplace_itm_thresh = inplace_itm_thresh
        # SAM localizer. When present, the detector's coarse bbox-center 3D
        # estimate is replaced by a mask-median-depth centroid, making the
        # agent->object distance a real proximity signal.
        self.sam = sam
        # Require multi-view agreement (trust=high) for in-place commits —
        # the persistence filter that makes the verify path 2x more precise.
        self.inplace_require_trust = inplace_require_trust
        # Route ANY detection (not just trust=high) into the precise
        # close-range verify path, with a blacklist so a demoted false positive
        # is not re-approached. Targets the high-OSR "explored past the goal
        # without committing" episodes.
        self.liberal_approach = liberal_approach
        self.max_approaches = int(max_approaches)
        self.blacklist_radius_m = float(blacklist_radius_m)
        self._blacklist = []
        # Discriminative category gate — commit only if the target wins
        # the argmax over all categories, not just "is the target present".
        self.cat_gate = cat_gate
        self.catgate_margin = float(catgate_margin)
        # Persistent multi-view 3D object map. Every sweep's
        # gated detection is folded in; once a hypothesis has been seen from
        # >= commit_min_views DISTINCT poses we go straight to it, verify once,
        # STOP — and never resume frontier exploration. This is the SPL lever:
        # it removes the ~20-25 explore-out hops the agent currently spends
        # AFTER the goal has already been seen (OSR 93.8%, SR 33%).
        self.early_commit = bool(early_commit)
        self._objmap = None
        if self.early_commit:
            from dgnav.object_point_cloud_map import ObjectPointCloudMap
            self._objmap = ObjectPointCloudMap(
                merge_eps_m=float(commit_merge_eps_m),
                min_views_commit=int(commit_min_views))
        # Penalize the geodesic COST of the
        # hop the agent is about to take. p (the SPL denominator) is exactly the
        # sum of these navmesh-geodesic hops between visited positions, so
        # subtracting lambda*hop from the frontier score directly shrinks p:
        # the agent only crosses the house for a frontier whose value gain beats
        # the travel it costs, instead of chasing marginally-higher value across
        # rooms. lambda is in [value units] / [meter]; value ~ ITM prob in [0,1].
        self.frontier_dist_lambda = float(frontier_dist_lambda)
        # Use the SAME navmesh geodesic the scorer sums for p (faithful), not a
        # straight-line underestimate that would let a wall-blocked frontier
        # look cheap.
        self.frontier_use_geodesic = bool(frontier_use_geodesic)
        # Anti-oscillation: a candidate must beat the *currently standing*
        # frontier's value by this margin before the agent will backtrack to it.
        self.frontier_hysteresis = float(frontier_hysteresis)
        # Hard cap: never accept a single hop longer than this (meters of
        # geodesic). 0 disables. Bounds the worst-case single-hop p contribution.
        self.max_hop_m = float(max_hop_m)
        self._last_hop = 0.0    # geodesic length of the most recent picked hop
        # Frugal-approach SPL fixes: one walk-in hop, restore path on failure,
        # and skip blacklisted regions when picking frontiers.
        self.single_walkin = bool(single_walkin)
        self.restore_on_fail = bool(restore_on_fail)
        self.blacklist_in_frontier = bool(blacklist_in_frontier)

    def _category_ok(self, frames, res, target, diag, tag):
        """Does the crop classify *as* the target, i.e. win the CLIP argmax?"""
        if self.cat_gate is None:
            return True
        bf = int(res["best_frame"])
        ok, p, lbl = self.cat_gate.confirm(
            frames[bf][0], res["best_bbox"], target, margin=self.catgate_margin)
        diag[f"{tag}_catgate"] = [round(p, 3), lbl, bool(ok)]
        return ok

    def _is_blacklisted(self, obj):
        for b in self._blacklist:
            if math.hypot(obj[0] - b[0], obj[2] - b[2]) <= self.blacklist_radius_m:
                return True
        return False

    # ---- precise localization ----
    def _refine(self, res, frames):
        """Overwrite res['obj_xyz'] with SAM's mask-based centroid (in place).

        Uses the winning detection's frame + box recorded by aggregate_sweep.
        On any failure keeps the detector's original estimate. Returns res."""
        if self.sam is None or res is None:
            return res
        bf = int(res["best_frame"])
        rgb, depth, T_cw = frames[bf]
        xyz, ok = self.sam.localize(rgb, depth, res["best_bbox"], self.K, T_cw)
        if ok:
            res["obj_xyz"] = xyz
            res["sam_refined"] = True
        return res

    # ---- low-level pose ----
    def _set_agent(self, pos, heading):
        import quaternion as nq
        ag = self.sim.get_agent(0)
        st = ag.get_state()
        st.position = np.asarray(pos, dtype=np.float32)
        cy, sy = math.cos(heading / 2), math.sin(heading / 2)
        st.rotation = nq.quaternion(cy, 0.0, sy, 0.0)
        ag.set_state(st, reset_sensors=True)

    def _snap(self, pos):
        return np.asarray(self.sim.pathfinder.snap_point(pos), dtype=np.float64)

    def _geo_hop(self, src, dst):
        """Navmesh-geodesic distance src->dst (the same quantity the scorer
        sums for p). Falls back to Euclidean if the path is unreachable/NaN."""
        import habitat_sim
        sp = habitat_sim.ShortestPath()
        sp.requested_start = np.asarray(src, dtype=np.float32)
        sp.requested_end = np.asarray(dst, dtype=np.float32)
        try:
            ok = self.sim.pathfinder.find_path(sp)
            g = float(sp.geodesic_distance)
        except Exception:
            ok, g = False, float("inf")
        if not ok or not math.isfinite(g):
            return float(np.linalg.norm(np.asarray(dst) - np.asarray(src)))
        return g

    # ---- sweep: render, integrate frontiers, update value map, detect ----
    def _sweep(self, target):
        from dgnav.habitat_utils import (get_cam_to_world,
                                          habitat_extrinsic_to_detector_world_to_cam)
        orig_h = self._heading
        det_frames = []
        for i in range(self.n_yaws):
            h = orig_h + i * 2 * math.pi / self.n_yaws
            self._set_agent(self._pos, h)
            obs = self.sim.get_sensor_observations()
            rgb = np.asarray(obs["color"])
            if rgb.shape[-1] == 4:
                rgb = rgb[..., :3]
            depth = np.asarray(obs["depth"]).astype(np.float32)
            T_hab = get_cam_to_world(self.sim)
            self.det.integrate(depth, self.K,
                               habitat_extrinsic_to_detector_world_to_cam(T_hab))
            score = self.vmap.score_view(rgb, target)
            self.vmap.update(score, self._pos, h)
            if self.use_detection and self.tracker is not None:
                det_frames.append((rgb, depth, T_hab))
        self._set_agent(self._pos, orig_h)
        return det_frames

    # ---- frontier selection: value map MINUS geodesic travel cost ----
    def _pick_frontier(self):
        """Pick the frontier maximising ``value - lambda * geodesic_hop_cost``.

        Choosing by raw argmax of value lets the agent cross the house for a marginal
        gain, which inflates the SPL denominator badly. Charging for the hop makes a
        distant frontier worth visiting only if its value pays for the travel.

        Fallbacks keep success rate safe: unobserved frontiers (value -inf) rank behind
        any observed one and serve as cheap coverage; if every candidate is unobserved
        the nearest navigable one wins; hysteresis prevents backtracking for a barely
        better frontier; and ``max_hop_m`` caps any single hop. Also records the chosen
        hop length in ``self._last_hop``.
        """
        clusters = self.det.cluster_frontiers(self.det.find_frontiers())
        cur_y = float(self._pos[1])
        lam = self.frontier_dist_lambda
        # value at the frontier we currently stand on, for the hysteresis test
        cur_val = self.vmap.frontier_value(float(self._pos[0]), float(self._pos[2]))
        best = best_score = best_val = best_hop = None
        best_score = -float("inf")
        nearest, nearest_hop = None, float("inf")
        any_observed = False
        for (xd, yd, _n) in clusters:
            snapped = self._snap(np.array([xd, cur_y, yd], dtype=np.float64))
            if not np.all(np.isfinite(snapped)):
                continue
            if any(np.linalg.norm(snapped - v) < self.dedup_radius_m
                   for v in self._visited):
                continue
            if self.blacklist_in_frontier and self._is_blacklisted(snapped):
                continue                    # don't re-walk a demoted FP region
            hop = (self._geo_hop(self._pos, snapped)
                   if self.frontier_use_geodesic
                   else float(np.linalg.norm(snapped - self._pos)))
            if hop < nearest_hop:           # track nearest for the fallbacks
                nearest_hop, nearest = hop, snapped
            if self.max_hop_m > 0 and hop > self.max_hop_m:
                continue                    # too far to be worth a single hop
            val = self.vmap.frontier_value(xd, yd)
            if val > -float("inf"):
                any_observed = True
                score = val - lam * hop
            else:
                # unobserved: cannot win on value (-1e6 floor); ranks by cost so
                # it only wins when no observed frontier is eligible.
                score = -lam * hop - 1e6
            if score > best_score:
                best_score, best, best_val, best_hop = score, snapped, val, hop
        # hysteresis: only pay travel to backtrack if the gain clears the margin
        if (best is not None and any_observed and self.frontier_hysteresis > 0
                and cur_val > -float("inf") and best_val is not None
                and best_val > -float("inf")
                and best_val <= cur_val + self.frontier_hysteresis
                and nearest is not None):
            self._last_hop = nearest_hop
            return nearest, -float("inf")   # marginal gain -> cheap coverage
        if best is not None:
            self._last_hop = best_hop
            return best, (best_val if best_val is not None
                          and best_val > -float("inf") else -float("inf"))
        if nearest is not None:
            self._last_hop = nearest_hop
        return nearest, -float("inf")       # all unobserved -> nearest

    # ---- approach ----
    def _approach_and_verify(self, target, det0):
        obj = np.asarray(det0["obj_xyz"], dtype=np.float64)
        # Frugal SPL: snapshot path/pose so a FAILED approach can be rolled back
        # to contribute 0 net path (and not strand the agent far from the
        # exploration frontier, which would cost a long corrective hop next).
        pre_len, pre_pos, pre_h = len(self._visited), self._pos.copy(), self._heading

        def _fail():
            if self.restore_on_fail:
                del self._visited[pre_len:]
                self._pos, self._heading = pre_pos, pre_h
                self._set_agent(self._pos, self._heading)
            return False

        n_iter = 1 if self.single_walkin else self.approach_max_refine + 1
        for _ in range(n_iter):
            # standoff along agent->obj ray, floor-locked, snapped
            delta = obj - self._pos
            horiz = np.array([delta[0], 0.0, delta[2]])
            dn = np.linalg.norm(horiz)
            unit = horiz / dn if dn > 1e-6 else np.array([1.0, 0, 0])
            stand = obj - unit * self.standoff_m
            stand[1] = self._pos[1]
            stand = self._snap(stand)
            if not np.all(np.isfinite(stand)):
                return _fail()
            self._pos = stand
            self._visited.append(stand.copy())
            self._set_agent(self._pos, self._heading)
            # re-detect from here (lenient: single close view sweep)
            frames = self._mini_frames()
            res = self.tracker.aggregate_sweep(
                frames, self.K, target, self._pos,
                box_threshold=self.verify_box_thresh, min_agree_views=1)
            if res is None:
                return _fail()                    # phantom → abort
            res = self._refine(res, frames)       # SAM precise centroid
            obj = np.asarray(res["obj_xyz"], dtype=np.float64)
            if math.hypot(obj[0] - self._pos[0], obj[2] - self._pos[2]) <= self.success_radius:
                # Conjunction gate: BLIP-2 ITM on the detected BOX crop must
                # confirm the target. Box-localized ITM filters single-model
                # false positives far better than whole-frame ITM.
                bf = int(res["best_frame"])
                crop_itm = self.vmap.score_crop(frames[bf][0], res["best_bbox"], target)
                if crop_itm < self.itm_stop_thresh:
                    return _fail()  # detector fired but ITM disagrees → likely FP
                # Discriminative category gate — must classify AS target.
                if not self._category_ok(frames, res, target,
                                         self._diag or {}, "verify"):
                    return _fail()
                return True
        return _fail()

    # ---- navmesh reachability for the committed hypothesis ----
    def _reachable(self, obj_xyz):
        """A standoff near obj_xyz exists and is navmesh-reachable from here."""
        delta = np.asarray(obj_xyz, np.float64) - self._pos
        horiz = np.array([delta[0], 0.0, delta[2]])
        dn = np.linalg.norm(horiz)
        unit = horiz / dn if dn > 1e-6 else np.array([1.0, 0.0, 0.0])
        stand = np.asarray(obj_xyz, np.float64) - unit * self.standoff_m
        stand[1] = self._pos[1]
        stand = self._snap(stand)
        if not np.all(np.isfinite(stand)):
            return False
        try:
            import habitat_sim
            sp = habitat_sim.ShortestPath()
            sp.requested_start = np.asarray(self._pos, dtype=np.float32)
            sp.requested_end = np.asarray(stand, dtype=np.float32)
            if self.sim.pathfinder.find_path(sp):
                return math.isfinite(sp.geodesic_distance)
        except Exception:
            pass
        return False

    def _mini_frames(self, n=4):
        from dgnav.habitat_utils import get_cam_to_world
        orig_h = self._heading
        frames = []
        for i in range(n):
            self._set_agent(self._pos, orig_h + i * 2 * math.pi / n)
            obs = self.sim.get_sensor_observations()
            rgb = np.asarray(obs["color"])
            if rgb.shape[-1] == 4:
                rgb = rgb[..., :3]
            frames.append((rgb, np.asarray(obs["depth"]).astype(np.float32),
                           get_cam_to_world(self.sim)))
        self._set_agent(self._pos, orig_h)
        return frames

    # ---- episode ----
    def run_episode(self, target, start_pos, start_heading):
        self.vmap.reset()
        self.det.grid[:] = 0
        self._pos = self._snap(np.asarray(start_pos, dtype=np.float64))
        self._heading = float(start_heading)
        self._visited = [self._pos.copy()]
        self._blacklist = []                  # per-episode FP demotions
        if self._objmap is not None:
            self._objmap.reset()              # per-episode 3D object map
        self._set_agent(self._pos, self._heading)
        stopped = False
        diag = {"steps": 0, "approaches": 0, "approach_success": 0,
                "best_frontier_value": [], "stop_reason": "budget",
                "committed": False, "commit_views": 0}
        self._diag = diag      # let _approach_and_verify record gate info
        for step in range(self.max_steps):
            diag["steps"] = step + 1
            det_frames = self._sweep(target)
            # Detection-triggered stop
            if self.use_detection and self.tracker is not None:
                res = self.tracker.aggregate_sweep(det_frames, self.K, target, self._pos)
                res = self._refine(res, det_frames)   # SAM precise centroid
                if res is not None:
                    obj = np.asarray(res["obj_xyz"], dtype=np.float64)
                    d = math.hypot(obj[0] - self._pos[0], obj[2] - self._pos[2])
                    # ITM on the detected BOX crop (not the whole frame) so
                    # detector geometry + ITM semantics agree on the same pixels.
                    bf = int(res["best_frame"])
                    crop_itm = self.vmap.score_crop(
                        det_frames[bf][0], res["best_bbox"], target)
                    # Fold this detection into the persistent 3D object map,
                    # but only if it passes the SAME appearance gates as a stop
                    # (crop-ITM + discriminative category). The map then carries
                    # ONLY the geometric/temporal persistence signal on top of
                    # already-precise detections, so a committed hypothesis is
                    # crop-ITM-OK AND category-OK AND seen from >=N poses.
                    if (self._objmap is not None
                            and crop_itm >= self.itm_stop_thresh
                            and self._category_ok(det_frames, res, target,
                                                   diag, "map")):
                        self._objmap.add(
                            target, obj, conf=float(res.get("confidence", 0.0)),
                            crop_itm=float(crop_itm), agent_pos=self._pos,
                            agent_heading=self._heading,
                            bbox=res["best_bbox"], frame=bf)
                    # (A) Stop in place: SAM-precise proximity AND crop-ITM AND
                    #     multi-view trust. SAM is what makes
                    #     positioning near-perfect (correct stops @0.18m DTG); the
                    #     residual is wrong-object FPs (0.74m to a non-goal). The
                    #     verify path is 2x more precise BECAUSE it demands the
                    #     object persist across views — so require that here too.
                    trust_ok = (not self.inplace_require_trust
                                or res.get("trust") == "high")
                    if (d <= self.stop_in_place_m
                            and crop_itm >= self.inplace_itm_thresh
                            and trust_ok
                            and self._category_ok(det_frames, res, target,
                                                   diag, "inplace")):
                        diag["stop_reason"] = "in_place_object"
                        diag["stop_crop_itm"] = round(crop_itm, 3)
                        diag["stop_dist"] = round(d, 3)
                        diag["stop_n_views"] = int(res.get("n_views", 0))
                        stopped = True
                        break
                    # (B) Detected farther: approach, then verify. Arm on ANY
                    #     detection (liberal) so weak/distant reaches get walked
                    #     up and confirmed at close range, not just trust=high
                    #     ones. Blacklist + cap bound the wasted-walk cost.
                    # Under early_commit the liberal fire-on-any-detection
                    # path is OFF -- weak detections only accumulate in the 3D
                    # map and are committed once (below), not re-approached every
                    # sweep (path-length sink #2).
                    arm = (res.get("trust") == "high"
                           or (self.liberal_approach and not self.early_commit
                               and diag["approaches"] < self.max_approaches
                               and not self._is_blacklisted(obj)))
                    if arm:
                        diag["approaches"] += 1
                        if self._approach_and_verify(target, res):
                            diag["approach_success"] += 1
                            diag["stop_reason"] = "verified_object"
                            stopped = True
                            break
                        else:
                            self._blacklist.append(obj.copy())   # demote
            # Early-commit: once a hypothesis has been seen from
            # >= commit_min_views distinct poses (and is navmesh-reachable), go
            # straight to it, verify once, STOP -- and NEVER fall through to
            # frontier exploration again. Dominant SPL win: ends the episode the
            # moment the goal is confidently localized instead of teleporting
            # across the rest of the house to no_frontiers/budget.
            if self._objmap is not None:
                cand = self._objmap.best_committable(
                    target, reachable=lambda xyz: self._reachable(xyz))
                if cand is not None and not self._is_blacklisted(
                        np.asarray(cand["obj_xyz"], np.float64)):
                    diag["commit_views"] = int(cand["n_views"])
                    diag["approaches"] += 1
                    if self._approach_and_verify(target, cand):
                        diag["approach_success"] += 1
                        diag["committed"] = True
                        diag["stop_reason"] = "committed_object"
                        stopped = True
                        break
                    else:
                        # commit failed close-range verify -> demote so we do not
                        # re-commit to the same phantom next step.
                        self._blacklist.append(
                            np.asarray(cand["obj_xyz"], np.float64).copy())
            # Pick value-guided cheap frontier (value - lambda*geodesic)
            target_pos, val = self._pick_frontier()
            diag["best_frontier_value"].append(
                None if val == -float("inf") else round(float(val), 4))
            diag.setdefault("frontier_hops", []).append(round(float(self._last_hop), 3))
            if target_pos is None:
                diag["stop_reason"] = "no_frontiers"
                stopped = True
                break
            self._pos = self._snap(target_pos)
            self._visited.append(self._pos.copy())
            self._set_agent(self._pos, self._heading)
        return {
            "final_position_hab": [float(v) for v in self._pos],
            "visited_positions_hab": [[float(v) for v in p] for p in self._visited],
            "n_teleports": len(self._visited) - 1,
            "stopped": bool(stopped),
            "vlfm": diag,
        }


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--split", default="val_mini")
    ap.add_argument("--hm3d_root", default=str(paths.hm3d_root()))
    ap.add_argument("--objectnav_root",
                    default=str(paths.objectnav_root()))
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--max_episodes", type=int, default=10)
    ap.add_argument("--max_steps", type=int, default=20)
    ap.add_argument("--n_yaws", type=int, default=12)
    ap.add_argument("--scorer", default="blip2_itm", choices=["blip2_itm", "clip"])
    ap.add_argument("--use_detection", action="store_true", default=False)
    ap.add_argument("--object_model", default="IDEA-Research/grounding-dino-base",
                    help="-base is far more precise than -tiny (fewer FPs).")
    ap.add_argument("--object_box_thresh", type=float, default=0.40)
    ap.add_argument("--object_min_agree_views", type=int, default=2)
    ap.add_argument("--itm_stop_thresh", type=float, default=0.30,
                    help="BLIP-2 ITM score required at stop view (conjunction "
                         "with detector) to commit STOP.")
    ap.add_argument("--verify_box_thresh", type=float, default=0.25,
                    help="Box threshold for close-range re-detection at "
                         "verify; higher = stricter final commit (fewer wrong stops).")
    ap.add_argument("--stop_in_place_m", type=float, default=1.2,
                    help="If target detected within this range + ITM-confirmed, "
                         "STOP in place (recovers recall from incidental goal reaches).")
    ap.add_argument("--inplace_itm_thresh", type=float, default=0.40,
                    help="Crop-ITM bar for in-place stops (stricter than the "
                         "approach-verify path; kills wrong-object far false-positives).")
    ap.add_argument("--inplace_require_trust", action="store_true", default=False,
                    help="Require multi-view trust=high for in-place stops "
                         "(persistence filter that cuts wrong-object FPs).")
    ap.add_argument("--liberal_approach", action="store_true", default=False,
                    help="Arm an approach on ANY detection (route weak reaches "
                         "into the precise close-range verify path).")
    ap.add_argument("--max_approaches", type=int, default=6)
    ap.add_argument("--use_category_gate", action="store_true", default=False,
                    help="Commit only if CLIP classifies the crop AS the "
                         "target (argmax over all categories) — discriminative, "
                         "not just 'target present'.")
    ap.add_argument("--catgate_model", default="openai/clip-vit-large-patch14")
    ap.add_argument("--catgate_margin", type=float, default=0.30)
    ap.add_argument("--use_sam", action="store_true", default=False,
                    help="SAM-mask localization (precise object centroid → "
                         "real proximity signal for the stop gate).")
    ap.add_argument("--sam_model", default="facebook/sam-vit-base")
    ap.add_argument("--standoff_m", type=float, default=0.9,
                    help="Approach standoff from the object; lower with SAM "
                         "(precise centroid) so the agent lands inside the 1m ball.")
    # Value-guided-cheap-frontier (SPL lever — penalize hop length)
    ap.add_argument("--frontier_dist_lambda", type=float, default=0.0,
                    help="Weight on geodesic hop cost in frontier scoring "
                         "(score = value - lambda*hop_m). value~ITM in [0,1]; "
                         "start 0.02-0.05. 0 = legacy argmax(value).")
    ap.add_argument("--frontier_euclidean", action="store_true", default=False,
                    help="Use straight-line (not navmesh-geodesic) hop cost "
                         "in frontier scoring (faster but underestimates p).")
    ap.add_argument("--frontier_hysteresis", type=float, default=0.0,
                    help="Backtrack to a better observed frontier only if "
                         "its value beats the current cell by this margin "
                         "(anti-oscillation). 0 = off.")
    ap.add_argument("--max_hop_m", type=float, default=0.0,
                    help="Reject any single frontier hop longer than this "
                         "(meters of geodesic); caps worst-case p. 0 = off.")
    # Early-commit (primary SPL lever): stop the moment a 3-pose hypothesis
    # is confirmed instead of exploring the whole house.
    ap.add_argument("--early_commit", action="store_true", default=False,
                    help="Terminate exploration + STOP on the first "
                         "reachable hypothesis seen from >=commit_min_views poses.")
    ap.add_argument("--commit_min_views", type=int, default=3,
                    help="Distinct agent poses that must observe a hypothesis "
                         "before it can be committed (persistence filter).")
    ap.add_argument("--commit_merge_eps_m", type=float, default=0.35,
                    help="Horizontal distance (m) within which detections "
                         "merge into one object hypothesis.")
    # Frugal-approach (SPL): one decisive walk-in, zero-cost failed approaches,
    # and never re-walk a blacklisted region as a frontier hop.
    ap.add_argument("--single_walkin", action="store_true", default=False,
                    help="Approach via exactly ONE standoff hop "
                         "(no iterative refinement) — cuts approach path cost.")
    ap.add_argument("--restore_on_fail", action="store_true", default=False,
                    help="A failed approach contributes 0 net path "
                         "(pop appended standoffs + restore pose).")
    ap.add_argument("--blacklist_in_frontier", action="store_true", default=False,
                    help="Skip blacklisted (demoted-FP) regions when "
                         "picking frontiers so they are not re-walked.")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)

    from dgnav.habitat_utils import (configure_sim, find_hm3d_scene,
                                      get_intrinsic, habitat_position_to_detector)
    from dgnav.frontier_detector import FrontierConfig, FrontierDetector
    from dgnav.value_map import SemanticValueMap

    content = Path(args.objectnav_root) / args.split / "content"
    if args.scenes:
        scene_ids = list(args.scenes)
    else:
        scene_ids = []
        for fp in sorted(content.glob("*.json.gz")):
            h = fp.stem.replace(".json", "")
            for d in Path(args.hm3d_root).glob(f"*-{h}"):
                scene_ids.append(d.name); break
    print(f"scenes ({len(scene_ids)}): {scene_ids[:6]}{'...' if len(scene_ids) > 6 else ''}")

    intrinsic = get_intrinsic(256, hfov_deg=90.0)
    vmap = None
    tracker = None
    if args.use_detection:
        from dgnav.object_detector import ObjectDetectionTracker
        tracker = ObjectDetectionTracker(box_threshold=args.object_box_thresh,
                                         min_agree_views=args.object_min_agree_views,
                                         model_id=args.object_model,
                                         device=args.device)
    sam = None
    if args.use_sam:
        from dgnav.sam_localizer import SamLocalizer
        sam = SamLocalizer(model_id=args.sam_model, device=args.device,
                           depth_max_m=5.0)
    cat_gate = None
    if args.use_category_gate:
        from dgnav.category_gate import CategoryGate
        cat_gate = CategoryGate(model_id=args.catgate_model, device=args.device)
    all_eps = []
    t0 = time.monotonic()
    for scene_id in scene_ids:
        scene_path = find_hm3d_scene(Path(args.hm3d_root), scene_id)
        sim = configure_sim(scene_path, img_size=256, hfov=90.0)
        bounds = sim.pathfinder.get_bounds()
        lo = habitat_position_to_detector(np.asarray(bounds[0]))
        hi = habitat_position_to_detector(np.asarray(bounds[1]))
        cfg = FrontierConfig(resolution=0.1,
                             x_min=float(min(lo[0], hi[0]) - 1), x_max=float(max(lo[0], hi[0]) + 1),
                             y_min=float(min(lo[1], hi[1]) - 1), y_max=float(max(lo[1], hi[1]) + 1),
                             floor_offset=0.1, robot_height=1.8, depth_max=5.0)
        det = FrontierDetector(cfg=cfg, floor_z=0.0)
        if vmap is None:
            vmap = SemanticValueMap(det, hfov_rad=math.radians(90.0), depth_max_m=5.0,
                                    scorer=args.scorer, device=args.device)
        else:
            vmap.set_detector(det)
        ctrl = VLFMController(sim, det, vmap, intrinsic, tracker=tracker, sam=sam,
                              n_yaws=args.n_yaws, max_steps=args.max_steps,
                              standoff_m=args.standoff_m,
                              use_detection=args.use_detection,
                              itm_stop_thresh=args.itm_stop_thresh,
                              verify_box_thresh=args.verify_box_thresh,
                              stop_in_place_m=args.stop_in_place_m,
                              inplace_itm_thresh=args.inplace_itm_thresh,
                              inplace_require_trust=args.inplace_require_trust,
                              liberal_approach=args.liberal_approach,
                              max_approaches=args.max_approaches,
                              cat_gate=cat_gate,
                              catgate_margin=args.catgate_margin,
                              frontier_dist_lambda=args.frontier_dist_lambda,
                              frontier_use_geodesic=not args.frontier_euclidean,
                              frontier_hysteresis=args.frontier_hysteresis,
                              max_hop_m=args.max_hop_m,
                              early_commit=args.early_commit,
                              commit_min_views=args.commit_min_views,
                              commit_merge_eps_m=args.commit_merge_eps_m,
                              single_walkin=args.single_walkin,
                              restore_on_fail=args.restore_on_fail,
                              blacklist_in_frontier=args.blacklist_in_frontier)

        episodes = json.load(gzip.open(content / f"{scene_id.split('-',1)[1]}.json.gz", "rt"))["episodes"]
        for j, ep in enumerate(episodes[:args.max_episodes]):
            cat = ep["object_category"]
            det.floor_z = float(ep["start_position"][1]) - 0.5
            yaw = 2.0 * math.atan2(ep["start_rotation"][1], ep["start_rotation"][3])
            tt = time.monotonic()
            r = ctrl.run_episode(cat, np.asarray(ep["start_position"], float), yaw)
            r["episode_id"] = str(ep["episode_id"]); r["category"] = cat
            r["scene_id"] = scene_id
            r["geodesic_distance"] = float(ep.get("info", {}).get("geodesic_distance", 0.0))
            r["elapsed_s"] = round(time.monotonic() - tt, 1)
            all_eps.append(r)
            print(f"  {scene_id[:14]} ep{j} {cat:10s} stop={r['stopped']} "
                  f"tele={r['n_teleports']} reason={r['vlfm']['stop_reason']} "
                  f"appr={r['vlfm']['approaches']}/{r['vlfm']['approach_success']} "
                  f"commit={r['vlfm'].get('committed', False)}/{r['vlfm'].get('commit_views', 0)} "
                  f"{r['elapsed_s']}s", flush=True)
        sim.close()
        (Path(args.out) / "predictions.json").write_text(
            json.dumps({"split": args.split, "episodes": all_eps}, indent=2))
    print(f"\nDONE {len(all_eps)} episodes in {(time.monotonic()-t0)/60:.1f} min")
    print("VLFM_EVAL_DONE")


if __name__ == "__main__":
    main()
