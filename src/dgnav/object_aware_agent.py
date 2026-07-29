"""Agent wrapper adding a last-mile approach: explore, approach, stop.

Overrides ``make_equiv_action``. Once a trusted detection appears the agent
switches to a visual servo: re-detect from the new pose, recompute the standoff
from the closer and therefore more accurate estimate, and stop once inside the
success radius.

The servo is what makes this work. A detection made 2-4 m out back-projects
poorly, so a single check rejects real objects; stepping toward successively
closer detections converges, while a detection that vanishes is still rejected.
"""
from __future__ import annotations

import math

import numpy as np


def build_object_aware_agent_class(base_cls):
    """Return ObjectAwareNavAgent subclassing the given DynamicGraphNavAgent."""

    class ObjectAwareNavAgent(base_cls):
        # --- config (overridden by the eval harness after construction) ---
        oa_auto_approach: bool = True
        oa_passive: bool = False          # if True: object-goals are plain
        #   candidates and the base STOP behavior applies (no approach/verify).
        oa_success_radius: float = 1.0
        oa_verify_conf: float = 0.0       # extra confidence gate at VERIFY
        oa_max_approaches: int = 3        # distinct objects chased per episode
        oa_max_refine_steps: int = 3      # servo iterations within one approach

        def reset_episode_state(self):
            super().reset_episode_state()
            self._oa_state = "EXPLORE"
            self._oa_obj_xyz = None
            self._oa_approaches_used = 0
            self._oa_refine_steps = 0
            self._oa_diag = {
                "object_goals_seen": 0,
                "approaches_armed": 0,
                "verify_pass": 0,
                "verify_demote": 0,
                "verify_lost": 0,       # demote because object not re-detected
                "verify_toofar": 0,     # demote after exhausting refine budget
                "refine_steps": 0,      # total servo iterations taken
            }

        # ---------------------------------------------------------- helpers
        def _oa_can_approach(self) -> bool:
            return self._oa_approaches_used < self.oa_max_approaches

        @staticmethod
        def _oa_find_candidate(ob, vpid):
            for c in ob.get("candidate", []):
                if c.get("viewpointId") == vpid:
                    return c
            return None

        @staticmethod
        def _oa_find_high_trust_objgoal(ob):
            best, best_conf = None, -1.0
            for c in ob.get("candidate", []):
                if c.get("is_object_goal") and c.get("det_trust") == "high":
                    if c.get("det_confidence", 0.0) > best_conf:
                        best, best_conf = c, c.get("det_confidence", 0.0)
            return best

        def _oa_horiz_dist(self, a, b) -> float:
            a = np.asarray(a, dtype=np.float64)
            b = np.asarray(b, dtype=np.float64)
            return math.hypot(a[0] - b[0], a[2] - b[2])

        def _oa_arm_approach(self, i, ob, gmaps, traj, vpid, obj_xyz):
            self._oa_state = "APPROACH"
            self._oa_obj_xyz = np.asarray(obj_xyz, dtype=np.float64)
            self._oa_approaches_used += 1
            self._oa_refine_steps = 0
            self._oa_diag["approaches_armed"] += 1
            if traj is not None:
                traj[i]["path"].append(gmaps[i].graph.path(ob["viewpoint"], vpid))
            self.env.step([vpid])      # navigate to the first standoff

        def _oa_try_auto_approach(self, i, ob, gmaps, traj) -> bool:
            """Arm an approach toward a high-trust object goal, if there is one.

            Returns True when an approach was armed, so callers can skip the
            rest of the step.
            """
            if not (self.oa_auto_approach and self._oa_can_approach()):
                return False
            og = self._oa_find_high_trust_objgoal(ob)
            if og is None:
                return False
            self._oa_arm_approach(i, ob, gmaps, traj,
                                  og["viewpointId"], og["obj_xyz"])
            return True

        def _oa_demote(self, i, ob, gmaps, traj, reason):
            """Blacklist the current object, resume EXPLORE, keep moving."""
            self._oa_diag["verify_demote"] += 1
            self._oa_diag[reason] += 1
            if self._oa_obj_xyz is not None:
                self.env.blacklist_object(self._oa_obj_xyz)
            self._oa_state = "EXPLORE"
            self._oa_obj_xyz = None
            self._oa_refine_steps = 0
            alt = self._best_non_stop_action(i)
            if alt is not None:
                if traj is not None:
                    traj[i]["path"].append(gmaps[i].graph.path(ob["viewpoint"], alt))
                self.env.step([alt])
                return alt
            self.stop_emitted = True
            return None

        # ----------------------------------------------------- main override
        def make_equiv_action(self, a_t, gmaps, obs, traj=None):
            # Passive: object-goals are offered as ordinary candidates but no
            # approach is armed, so the policy decides alone. Isolates whether a
            # better candidate set helps without better stop control.
            if getattr(self, "oa_passive", False):
                return super().make_equiv_action(a_t, gmaps, obs, traj)
            for i, ob in enumerate(obs):
                action = a_t[i]
                if any(c.get("is_object_goal") for c in ob.get("candidate", [])):
                    self._oa_diag["object_goals_seen"] += 1

                # ---------- STATE: APPROACH (iterative visual servo) ----------
                if getattr(self, "_oa_state", "EXPLORE") == "APPROACH":
                    result = self.env.detect_object_only()
                    # (1) object lost / phantom -> demote
                    if result is None or result.get("confidence", 0.0) < self.oa_verify_conf:
                        a_t[i] = self._oa_demote(i, ob, gmaps, traj, "verify_lost")
                        continue
                    obj = np.asarray(result["obj_xyz"], dtype=np.float64)
                    d = self._oa_horiz_dist(obj, self.env._current_position)
                    # (2) within success radius -> VERIFY pass -> STOP
                    if d <= self.oa_success_radius:
                        self._oa_diag["verify_pass"] += 1
                        self.stop_emitted = True
                        a_t[i] = None
                        self._oa_state = "DONE"
                        continue
                    # (3) still detected but too far -> servo toward fresh estimate
                    if self._oa_refine_steps < self.oa_max_refine_steps:
                        self._oa_refine_steps += 1
                        self._oa_diag["refine_steps"] += 1
                        self._oa_obj_xyz = obj          # update to closer estimate
                        standoff = self.env._compute_standoff(
                            np.asarray(self.env._current_position, dtype=np.float64),
                            obj)
                        if standoff is not None:
                            self.env.teleport_to(standoff)
                            # keep the episode alive without a STOP: point a_t at
                            # the current viewpoint (a no-op nav that is non-None,
                            # so the rollout's ended-check stays False).
                            a_t[i] = ob["viewpoint"]
                            continue
                        # no safe standoff -> give up on this object
                        a_t[i] = self._oa_demote(i, ob, gmaps, traj, "verify_toofar")
                        continue
                    # (4) refine budget exhausted -> demote
                    a_t[i] = self._oa_demote(i, ob, gmaps, traj, "verify_toofar")
                    continue

                # ---------- STATE: EXPLORE ----------
                if action is not None:
                    cand = self._oa_find_candidate(ob, action)
                    if (cand is not None and cand.get("is_object_goal")
                            and self._oa_can_approach()):
                        self._oa_arm_approach(i, ob, gmaps, traj, action,
                                              cand["obj_xyz"])
                        continue
                    if self._oa_try_auto_approach(i, ob, gmaps, traj):
                        continue
                    if traj is not None:
                        traj[i]["path"].append(
                            gmaps[i].graph.path(ob["viewpoint"], action))
                    self.env.step([action])
                    continue

                # ---------- action is None: policy emitted STOP in EXPLORE ----
                if self._oa_try_auto_approach(i, ob, gmaps, traj):
                    continue
                self.stop_emitted = True
                # a_t[i] stays None -> rollout ends this episode as STOP

    return ObjectAwareNavAgent
