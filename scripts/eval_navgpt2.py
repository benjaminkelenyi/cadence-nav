"""Evaluation runner for the frozen NavGPT-2 policy on HM3D ObjectNav.

Loops over episodes from one or more scenes, drives the released policy over the
dynamic-graph environment, and writes one predictions JSON. The model, simulator
and detector are reused across episodes within a scene, which amortises the
~30 s model load and the per-scene simulator init.

Each entry in ``episodes`` carries: ``episode_id``, ``scene_id``, ``category``,
``start_position_hab``, ``geodesic_distance``, ``final_position_hab``,
``visited_positions_hab`` (the full teleport trail), ``stopped``,
``n_teleports`` and ``rollout_elapsed_s``. The file also records
``model_load_s`` and ``total_elapsed_s``.

Pass the result to ``score_objectnav.py`` for SR, SPL, Soft-SPL and DTG.

    python scripts/eval_navgpt2.py --split val_mini \\
        --scenes 00800-TEEsavR23oF --max_episodes 5 --out runs/eval_navgpt2
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
import types
from pathlib import Path

import numpy as np

from dgnav import paths


# ----------------------- bootstrapping the NavGPT-2 import chain ------------


def stub_mattersim() -> None:
    if "MatterSim" in sys.modules:
        return
    mod = types.ModuleType("MatterSim")

    class _StubSim:
        def __getattr__(self, name):
            raise RuntimeError(f"MatterSim.{name} called — should not happen")
    mod.Simulator = lambda: _StubSim()
    sys.modules["MatterSim"] = mod


def shim_transformers_for_lavis() -> None:
    """Make NavGPT-2's vendored lavis work on transformers>=4.30.

    Lavis imports ``apply_chunking_to_forward`` from
    ``transformers.modeling_utils`` but it was relocated to
    ``transformers.pytorch_utils`` in 4.30. GroundingDINO needs >=4.40,
    so we re-publish the symbol at its old location *before* any lavis
    import fires. Idempotent.
    """
    try:
        import transformers.modeling_utils as _mu
        import transformers.pytorch_utils as _pu
    except ImportError:
        return
    if not hasattr(_mu, "apply_chunking_to_forward") and hasattr(
            _pu, "apply_chunking_to_forward"):
        _mu.apply_chunking_to_forward = _pu.apply_chunking_to_forward


def add_paths(repo_root: Path) -> None:
    override_paths: list[Path] = []
    paths = [
        repo_root / "map_nav_src",
        repo_root / "map_nav_src" / "models",
        repo_root / "src_navgpt_r",
        repo_root / "navgpt_r" / "src",
        repo_root / "scripts_navgpt_r",
        repo_root / "navgpt_r" / "scripts",
    ]
    for p in reversed(paths):
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    for p in reversed(override_paths):
        if not p.is_dir():
            continue
        s = str(p)
        while s in sys.path:
            sys.path.remove(s)
        sys.path.insert(0, s)


def build_minimal_args(repo_root: Path, ckpt_path: Path,
                       qformer_ckpt: Path,
                       use_lora: bool = False,
                       lora_r: int = 16, lora_alpha: int = 32,
                       lora_dropout: float = 0.1,
                       lora_target_modules: str = "q,v"
                       ) -> argparse.Namespace:
    """Reuse the policy's own argparse flags, plus the fine-tune add-ons."""
    from r2r.parser import parse_args
    saved_argv = sys.argv
    argv = [
        "main_nav.py",
        "--root_dir", str(repo_root / "datasets"),
        "--dataset", "r2r",
        "--output_dir", str(args.out / "_runtime"),
        "--world_size", "1", "--seed", "0",
        "--tokenizer", "bert", "--enc_full_graph", "--graph_sprels",
        "--fusion", "global", "--expert_policy", "spl",
        "--train_alg", "dagger",
        "--num_x_layers", "4",
        "--max_action_steps", "15", "--max_instr_len", "200",
        "--batch_size", "1", "--lr", "1e-5", "--iters", "1",
        "--log_every", "2500", "--optim", "adamW",
        "--features", "eva-clip-g", "--image_feat_size", "1408",
        "--angle_feat_size", "4", "--ml_weight", "0.0",
        "--feat_dropout", "0.4", "--dropout", "0.5", "--gamma", "0.",
        "--freeze_qformer",
        "--qformer_ckpt_path", str(qformer_ckpt),
        "--resume_file", str(ckpt_path), "--test",
        "--bert_ckpt_file", str(ckpt_path),
    ]
    if use_lora:
        argv += [
            "--use_lora",
            "--lora_r", str(lora_r),
            "--lora_alpha", str(lora_alpha),
            "--lora_dropout", str(lora_dropout),
            "--lora_target_modules", lora_target_modules,
        ]
    sys.argv = argv
    try:
        args = parse_args()
    finally:
        sys.argv = saved_argv
    args.rank = 0
    args.node_rank = 0
    args.local_rank = -1
    return args


def build_dynamic_agent_class():
    from r2r.agent import GMapNavAgent
    from r2r.prompt_template import NavGPT_OBJECTNAV_PROMPT

    class DynamicGraphNavAgent(GMapNavAgent):
        def make_equiv_action(self, a_t, gmaps, obs, traj=None):
            import numpy as _np
            import torch as _torch
            for i, ob in enumerate(obs):
                action = a_t[i]
                if action is None:
                    # STOP-head override.
                    # The policy chose STOP. If the STOP-head disagrees
                    # (says CONTINUE), swap STOP for the best non-STOP
                    # candidate, taking the second-best from nav_logits.
                    if getattr(self, "stop_head", None) is not None \
                            and not self.stop_emitted:
                        stop_prob = self._stop_head_prob(ob)
                        self.stop_head_probs.append(float(stop_prob))
                        thr = self.stop_head_threshold
                        if stop_prob < thr:
                            # Override: pick best non-STOP candidate
                            alt_vpid = self._best_non_stop_action(i)
                            if alt_vpid is not None:
                                self.stop_overridden += 1
                                if traj is not None:
                                    traj[i]["path"].append(
                                        gmaps[i].graph.path(
                                            ob["viewpoint"], alt_vpid))
                                self.env.step([alt_vpid])
                                a_t[i] = alt_vpid
                                continue
                    # If a STOP verifier is attached, run it before committing.
                    if getattr(self, "stop_verifier", None) is not None \
                            and not self.stop_emitted:
                        self._run_stop_verifier()
                    self.stop_emitted = True
                    continue
                if traj is not None:
                    traj[i]["path"].append(
                        gmaps[i].graph.path(ob["viewpoint"], action))
                self.env.step([action])

        def _stop_head_prob(self, ob):
            """Run the STOP-head on the current obs; return P(STOP) ∈ [0,1].

            Supports both v1 (mean-pooled 36-view CLS) and v2 (12-view horizon
            CLS + spatial features).
            """
            import torch as _torch
            import numpy as _np
            feat = ob["feature"]               # (36, 257, 1408)
            cat_idx = self.STOP_HEAD_CAT_TO_IDX.get(
                self.current_target_category, 0)

            with _torch.no_grad():
                t_cat = _torch.tensor([cat_idx], dtype=_torch.long,
                                       device=self.device)
                if getattr(self, "stop_head_is_v2", False):
                    # v2: 12 horizon CLS + 4 spatial features
                    cls_horizon = feat[12:24, 0, :].astype(_np.float32)
                    t_feat = _torch.from_numpy(cls_horizon).unsqueeze(0).to(
                        self.device)
                    # Build spatial vec [step_idx, n_candidates, geo_spawn, n_visited]
                    env = self.env
                    step_norm = min(env._step_idx, 15) / 15.0
                    n_cands = len(env._current_candidates) / 12.0
                    n_vis = min(len(env._visited_positions_hab), 15) / 15.0
                    geo_spawn = 0.0
                    if env._visited_positions_hab:
                        import math as _math
                        spawn_pos = env._visited_positions_hab[0]
                        try:
                            import habitat_sim as _hsim
                            sp = _hsim.ShortestPath()
                            sp.requested_start = _np.asarray(
                                env._current_position, dtype=_np.float32)
                            sp.requested_end = _np.asarray(spawn_pos, dtype=_np.float32)
                            if env.sim.pathfinder.find_path(sp):
                                geo_spawn = float(sp.geodesic_distance)
                        except Exception:
                            geo_spawn = float(_np.linalg.norm(
                                env._current_position - spawn_pos))
                        if not _math.isfinite(geo_spawn):
                            geo_spawn = float(_np.linalg.norm(
                                env._current_position - spawn_pos))
                    geo_norm = min(geo_spawn, 30.0) / 30.0
                    sp_vec = _torch.tensor([[step_norm, n_cands, geo_norm, n_vis]],
                                            dtype=_torch.float32, device=self.device)
                    logit = self.stop_head(t_feat, t_cat, sp_vec)
                else:
                    # v1: mean-pooled 36-view CLS
                    cls_mean = feat[:, 0, :].mean(axis=0).astype(_np.float32)
                    t_feat = _torch.from_numpy(cls_mean).unsqueeze(0).to(
                        self.device)
                    logit = self.stop_head(t_feat, t_cat)
                return float(_torch.sigmoid(logit).item())

        def _best_non_stop_action(self, i):
            """Return the viewpointId of the best non-STOP candidate per
            nav_logits, skipping already-visited / no-vp slots."""
            import torch as _torch
            logits = getattr(self, "_last_nav_logits", None)
            vpids = getattr(self, "_last_nav_vpids", None)
            if logits is None or vpids is None:
                return None
            row = logits[i].detach().clone()
            row[0] = -float("inf")  # mask STOP slot
            idx = int(_torch.argmax(row).item())
            if 0 <= idx < len(vpids[i]):
                vpid = vpids[i][idx]
                if vpid is not None:
                    return vpid
            return None

        def _run_stop_verifier(self) -> None:
            """Run the open-vocab detector at the current pose; optionally refine.

            Records the verifier's decision on ``self.last_verifier_decision``
            so the eval loop can serialize it for paper-grade ablation stats.
            """
            v = self.stop_verifier
            env = self.env
            decision = v.verify_at_pose(
                sim=env.sim,
                position_hab=env._current_position,
                heading_rad=env._current_heading,
                intrinsic=env._intrinsic,
                target_category=self.current_target_category,
                pathfinder=env.sim.pathfinder)
            self.last_verifier_decision = decision
            refined = decision.get("refined_position_hab")
            if refined is not None:
                env.teleport_to(refined)

        def set_objectnav_prompt(self, target_object: str) -> None:
            self.prompt = NavGPT_OBJECTNAV_PROMPT.replace(
                "{target_object}", target_object)
            self.current_target_category = target_object

        def reset_episode_state(self):
            self.stop_emitted = False
            self.scanvp_cands = {}
            self.last_verifier_decision = None
            self.stop_head_probs = []
            self.stop_overridden = 0

        # Static cat-to-idx mapping used by the STOP-head
        STOP_HEAD_CAT_TO_IDX = {
            "chair": 0, "bed": 1, "plant": 2,
            "toilet": 3, "tv_monitor": 4, "sofa": 5,
        }

    return DynamicGraphNavAgent


# ----------------------- helpers ---------------------------------------


def load_scene_episodes(content_dir: Path, scene_id_full: str) -> list[dict]:
    """Load the per-scene episodes JSON, return its 'episodes' list.

    ``scene_id_full`` is e.g. ``"00800-TEEsavR23oF"``; the file is named
    by just the scene's hash suffix.
    """
    scene_hash = scene_id_full.split("-", 1)[1] if "-" in scene_id_full else scene_id_full
    fp = content_dir / f"{scene_hash}.json.gz"
    if not fp.is_file():
        raise FileNotFoundError(f"no episode file for {scene_id_full} at {fp}")
    with gzip.open(fp, "rt") as f:
        data = json.load(f)
    return data["episodes"]


def quaternion_to_yaw_y(q_xyzw: list[float]) -> float:
    """Convert habitat quaternion ([x, y, z, w]) → yaw about world Y.

    Habitat uses y-up; yaw is rotation about Y axis. For a pure-yaw
    quaternion (x=z=0), yaw = 2*atan2(y, w).
    """
    import math
    x, y, z, w = q_xyzw
    yaw = 2.0 * math.atan2(y, w)
    return yaw


def run_one_episode(env, agent, episode: dict, target_object: str,
                    max_steps: int) -> dict:
    """Reset env to the episode's start, run rollout, return per-episode dict."""
    start_pos = np.asarray(episode["start_position"], dtype=np.float64)
    start_heading = quaternion_to_yaw_y(episode["start_rotation"])

    # Reset env-level state (also resets detector occupancy because we hand
    # the env a *fresh* detector by re-using its existing one cleared below).
    env._visited_positions_hab = []
    env._step_idx = 0
    if env._detector_instance is not None:
        det = env._detector_instance
        det.grid[:] = 0  # UNKNOWN = 0 by convention in frontier_detector

    # Object-aware path: the env's detector needs the episode's target
    # category. Set it BEFORE reset(), because reset() triggers the first
    # 360° sweep (and the first detection pass).
    if hasattr(env, "set_target_object"):
        env.set_target_object(target_object)

    env.reset(start_position_hab=start_pos, start_heading=float(start_heading))
    agent.set_objectnav_prompt(target_object)
    agent.reset_episode_state()
    agent.args.max_action_steps = max_steps

    t0 = time.monotonic()
    try:
        results = agent.rollout(train_ml=None, train_rl=False, reset=False)
        elapsed = time.monotonic() - t0
        success = True
    except Exception as e:
        elapsed = time.monotonic() - t0
        results = []
        success = False
        print(f"        rollout failed: {type(e).__name__}: {e}")

    flat_path: list[str] = []
    n_teleports = max(0, len(env._visited_positions_hab) - 1)
    for traj in results or []:
        for edge in traj.get("path", []):
            for vp in edge:
                if not flat_path or flat_path[-1] != vp:
                    flat_path.append(vp)

    # Did the agent emit STOP? Our subclass tracked this via stop_emitted
    # whenever make_equiv_action received a_t[i] == None (the STOP token).
    stopped = bool(getattr(agent, "stop_emitted", False))

    # Verifier metadata — only populated when --use_verifier is on.
    verifier_decision = getattr(agent, "last_verifier_decision", None)
    if verifier_decision is not None:
        refined = verifier_decision.get("refined_position_hab")
        verifier_serializable = {
            "verified": bool(verifier_decision.get("verified", False)),
            "detected": bool(verifier_decision.get("detected", False)),
            "n_detections": int(verifier_decision.get("n_detections", 0)),
            "best_distance_m": (
                None if verifier_decision.get("best_distance_m") is None
                else float(verifier_decision["best_distance_m"])),
            "best_confidence": (
                None if verifier_decision.get("best_confidence") is None
                else float(verifier_decision["best_confidence"])),
            "refined": refined is not None,
            "refined_distance_m": (
                None if verifier_decision.get("refined_distance_m") is None
                else float(verifier_decision["refined_distance_m"])),
        }
    else:
        verifier_serializable = None

    # STOP-head per-episode stats
    stop_head_data = None
    if getattr(agent, "stop_head", None) is not None:
        stop_head_data = {
            "n_predictions": len(getattr(agent, "stop_head_probs", [])),
            "probs": [round(p, 4) for p in getattr(agent, "stop_head_probs", [])],
            "n_overrides": int(getattr(agent, "stop_overridden", 0)),
        }

    # object-aware diagnostics (only present in the object path).
    oa_diag = getattr(agent, "_oa_diag", None)
    object_aware_data = None
    if oa_diag is not None or hasattr(env, "diag_object_goals_injected"):
        object_aware_data = {
            "object_goals_injected": int(
                getattr(env, "diag_object_goals_injected", 0)),
            "final_state": getattr(agent, "_oa_state", None),
        }
        # Merge the full agent diag (object_goals_seen, approaches_armed,
        # verify_pass/demote, verify_lost, verify_toofar, refine_steps).
        if oa_diag:
            object_aware_data.update({k: int(v) for k, v in oa_diag.items()})

    return {
        "episode_id": str(episode["episode_id"]),
        "category": target_object,
        "start_position_hab": [float(v) for v in start_pos],
        "start_heading_rad": float(start_heading),
        "geodesic_distance": float(
            episode.get("info", {}).get("geodesic_distance", 0.0)),
        "final_position_hab": [float(v) for v in env._current_position],
        "visited_positions_hab": [
            [float(v) for v in p] for p in env._visited_positions_hab],
        "n_teleports": int(n_teleports),
        "n_flat_path_steps": len(flat_path),
        "stopped": bool(stopped),
        "rollout_succeeded": bool(success),
        "rollout_elapsed_s": round(elapsed, 2),
        "verifier": verifier_serializable,
        "stop_head": stop_head_data,
        "object_aware": object_aware_data,
    }


# ----------------------- main -----------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--repo_root", type=Path,
                    default=paths.navgpt2_root())
    ap.add_argument("--hm3d_root", type=Path,
                    default=paths.hm3d_root())
    ap.add_argument("--objectnav_root", type=Path,
                    default=paths.objectnav_root())
    ap.add_argument("--split", type=str, default="val_mini",
                    choices=["val_mini", "val", "train"])
    ap.add_argument("--scenes", nargs="*",
                    help="HM3D scene id (e.g. 00800-TEEsavR23oF); "
                         "default = all available in the split's content dir")
    ap.add_argument("--max_episodes", type=int, default=5,
                    help="cap episodes per scene (debugging)")
    ap.add_argument("--max_steps", type=int, default=10,
                    help="max navigation actions per episode")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--qformer_ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    # ---- load a fine-tune checkpoint over the base ----
    ap.add_argument("--ft_ckpt", type=Path, default=None,
                    help="Optional fine-tuned checkpoint (LoRA + DUET "
                         "deltas). Loaded AFTER --ckpt; only the trainable-"
                         "param subset present in this file is overlaid.")
    ap.add_argument("--use_lora", action="store_true", default=False,
                    help="Build the model with LoRA wrapping. Required when "
                         "--ft_ckpt was produced with LoRA training so the "
                         "adapter param keys exist in state_dict.")
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.1)
    ap.add_argument("--lora_target_modules", type=str, default="q,v")
    ap.add_argument("--cache_dir", type=Path,
                    default=paths.feature_cache())
    ap.add_argument("--cache_map_size_gb", type=int, default=300,
                    help="LMDB map size. Default 300GB — each panorama is "
                         "~52 MB and a full val pass (1000 ep × ~6 candidates) "
                         "can need ~300 GB.")
    ap.add_argument("--no_redetect", action="store_true", default=False,
                    help="ABLATION: disable per-step frontier re-detection "
                         "(sweep at spawn only). "
                         "Equivalent to --redetect_every 0.")
    ap.add_argument("--dump_frames_dir", type=Path, default=None,
                    help="Demo capture: dump per-step RGB + occupancy + JSON "
                         "manifests to this directory. Pair with --max_episodes 1 "
                         "and --scenes <scene_id> to capture a single episode.")
    ap.add_argument("--redetect_every", type=int, default=1,
                    help="Cadence (in steps) for frontier re-detection. "
                         "1 = every step, "
                         "N>1 = hybrid every N steps, "
                         "0 = never re-detect after spawn (same as --no_redetect).")
    # ---- Detection-verified STOP ----
    ap.add_argument("--use_verifier", action="store_true", default=False,
                    help="Enable detection-verified STOP: when policy emits "
                         "STOP, run GroundingDINO at the current pose and "
                         "refine the position via depth back-projection.")
    ap.add_argument("--verifier_model", type=str,
                    default="IDEA-Research/grounding-dino-tiny",
                    help="HF model ID for the open-vocab detector.")
    ap.add_argument("--verifier_box_thresh", type=float, default=0.30)
    ap.add_argument("--verifier_text_thresh", type=float, default=0.25)
    ap.add_argument("--verifier_n_yaws", type=int, default=8,
                    help="Yaws to scan in the verifier's 360° sweep.")
    ap.add_argument("--verifier_max_refine_m", type=float, default=3.0,
                    help="Don't refine to a detection farther than this. "
                         "3.0 m matches PIRLNav/OVRL-v2's object-detection "
                         "trust radius; larger values inflate SR via "
                         "lucky through-door hits and distort comparison.")
    ap.add_argument("--verifier_standoff_m", type=float, default=0.8,
                    help="Target standoff distance from the object after "
                         "refinement (≤1.0 m to land inside the success ball).")
    # ---- STOP-head override ----
    ap.add_argument("--stop_head_ckpt", type=Path, default=None,
                    help="Path to trained StopHead state_dict. If set, the "
                         "STOP-head overrides the policy's STOP decision when "
                         "P(STOP) < --stop_head_threshold.")
    ap.add_argument("--stop_head_threshold", type=float, default=0.5,
                    help="STOP-head probability threshold. If P(STOP) < this, "
                         "override STOP→CONTINUE.")
    # ---- StopHeadV2 (richer features) ----
    ap.add_argument("--stop_head_v2", action="store_true", default=False,
                    help="Use StopHeadV2 architecture (richer features).")
    ap.add_argument("--verifier_veto_policy", type=str, default="keep_stop",
                    choices=["keep_stop", "reject_stop"],
                    help="What to do when verifier doesn't detect the target: "
                         "'keep_stop' commits anyway (conservative); "
                         "'reject_stop' forces continued navigation.")
    ap.add_argument("--verifier_device", type=str, default="cpu",
                    choices=["cpu", "cuda:0"],
                    help="Where to load GroundingDINO. 'cpu' is the default "
                         "because NavGPT-2 (~7 GB) + EVA-CLIP-g (~2 GB) already "
                         "saturate a 10 GB RTX 3080. CPU adds ~5-10s/episode "
                         "at STOP — fine for val_mini smoke. For full val on a "
                         "bigger card or with model offloading, use 'cuda:0'.")
    # ---- object-aware navigation (object-goal candidates + approach) ----
    ap.add_argument("--use_object_goals", action="store_true", default=False,
                    help="Inject detection-triggered object-goal candidates into "
                         "the candidate set and run the EXPLORE→APPROACH→VERIFY "
                         "controller. The core fix for the 22%% SR ceiling: places "
                         "candidates AT detected objects, not just at frontiers.")
    ap.add_argument("--auto_approach", action="store_true", default=False,
                    help="When a high-trust detection exists, arm the approach "
                         "even if the policy didn't select the object-goal "
                         "candidate (or emitted a premature STOP).")
    ap.add_argument("--object_passive", action="store_true", default=False,
                    help="Passive mode: inject object-goals as ordinary "
                         "candidates but do NOT run the approach/verify "
                         "controller — the frozen policy navigates and STOPs "
                         "by its own judgment. Tests candidate-set effect alone.")
    ap.add_argument("--object_model", type=str,
                    default="IDEA-Research/grounding-dino-tiny")
    ap.add_argument("--object_box_thresh", type=float, default=0.35,
                    help="Detector box threshold (0.30 gave 67%% false positives; "
                         "we default higher and add multi-view agreement).")
    ap.add_argument("--object_text_thresh", type=float, default=0.25)
    ap.add_argument("--object_min_agree_views", type=int, default=2,
                    help="A detection is 'high trust' only if seen from ≥ this "
                         "many sweep yaws with clustered back-projections.")
    ap.add_argument("--object_agree_radius", type=float, default=0.75,
                    help="Back-projected points within this radius count as the "
                         "same object across views.")
    ap.add_argument("--object_standoff_m", type=float, default=0.9,
                    help="Standoff distance from the object for the injected "
                         "viewpoint. <1.0 m to land inside the success ball.")
    ap.add_argument("--object_snap_tol", type=float, default=0.75,
                    help="Reject a standoff whose navmesh-snap moved it more "
                         "than this (snapped through a wall).")
    ap.add_argument("--object_verify_conf", type=float, default=0.0,
                    help="Extra confidence gate at VERIFY (0 = re-detection "
                         "presence + within-radius is sufficient).")
    ap.add_argument("--object_verify_box_thresh", type=float, default=0.25,
                    help="LENIENT box threshold for close-range re-detection "
                         "at VERIFY (lower than arming --object_box_thresh; "
                         "the agent is already at the object, just confirming).")
    ap.add_argument("--object_verify_min_agree", type=int, default=1,
                    help="Min agreeing views for VERIFY re-detection (1 = a "
                         "single close-range view suffices to confirm).")
    ap.add_argument("--object_max_approaches", type=int, default=3,
                    help="Cap approaches per episode (anti-oscillation).")
    ap.add_argument("--object_device", type=str, default="cpu",
                    choices=["cpu", "cuda:0"],
                    help="Where to load the detector (see --verifier_device).")
    args = ap.parse_args()
    if args.no_redetect:
        # --no_redetect is a convenience alias.
        args.redetect_every = 0

    args.out.mkdir(parents=True, exist_ok=True)
    print("=" * 70)
    print(f"HM3D ObjectNav eval ({args.split})")
    print("=" * 70)

    stub_mattersim()
    shim_transformers_for_lavis()
    add_paths(args.repo_root)
    import matplotlib
    matplotlib.use("Agg")

    from dgnav.dynamic_graph_env import DynamicGraphEnvBatch
    from dgnav.frontier_detector import FrontierConfig, FrontierDetector
    from dgnav.live_feature_extractor import FeatureCache
    from dgnav.habitat_utils import (
        configure_sim, find_hm3d_scene, get_intrinsic,
        habitat_position_to_detector,
    )

    content_dir = args.objectnav_root / args.split / "content"
    if args.scenes:
        scene_ids = list(args.scenes)
    else:
        scene_ids = []
        for fp in sorted(content_dir.glob("*.json.gz")):
            scene_hash = fp.stem.replace(".json", "")
            # Match against scenes available in hm3d_root
            for d in args.hm3d_root.glob(f"*-{scene_hash}"):
                scene_ids.append(d.name)
                break
    if not scene_ids:
        raise SystemExit(f"no scenes found in {content_dir}")
    print(f"  scenes ({len(scene_ids)}): {scene_ids}")

    # --- load NavGPT-2 weights once (using a placeholder env so _build_model
    #     has *some* env to attach to before we reassign it per-scene).
    print(f"\n[1/3] Loading released NavGPT-2 weights once …")
    t0 = time.monotonic()
    placeholder_sim = None
    placeholder_env = None

    cfg_args = build_minimal_args(
        args.repo_root, args.ckpt, args.qformer_ckpt,
        use_lora=args.use_lora,
        lora_r=args.lora_r, lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_target_modules=args.lora_target_modules,
    )
    cfg_args.max_action_steps = args.max_steps

    DynamicGraphNavAgent = build_dynamic_agent_class()
    if args.use_object_goals:
        from dgnav.object_aware_agent import build_object_aware_agent_class
        AgentCls = build_object_aware_agent_class(DynamicGraphNavAgent)
    else:
        AgentCls = DynamicGraphNavAgent
    import collections
    import torch
    agent = AgentCls.__new__(AgentCls)
    agent.args = cfg_args
    agent.env = None        # filled in per scene
    agent.rank = 0
    agent.device = torch.device("cuda:0")
    agent.feedback = "argmax"
    agent.logs = collections.defaultdict(list)
    agent.criterion = torch.nn.CrossEntropyLoss(
        ignore_index=cfg_args.ignoreid, reduction="sum")
    agent._build_model(cfg_args)
    # ---- overlay fine-tune deltas on top of base ckpt ----
    if args.ft_ckpt is not None:
        ft_path = Path(args.ft_ckpt)
        if not ft_path.is_file():
            raise SystemExit(f"--ft_ckpt path does not exist: {ft_path}")
        # weights_only=True: these checkpoints hold only tensors,
        # int, dict, str. No arbitrary Python objects. Safe to lock down.
        ft = torch.load(str(ft_path), map_location="cpu", weights_only=True)
        ft_state = ft.get("NavGPT", {}).get("state_dict", {})
        if not ft_state:
            raise SystemExit(f"--ft_ckpt has no NavGPT.state_dict: {ft_path}")
        missing, unexpected = agent.NavGPT.load_state_dict(
            ft_state, strict=False)
        print(f"      [ft_ckpt] overlaid {len(ft_state)} params from {ft_path}")
        print(f"      [ft_ckpt] missing={len(missing)} unexpected={len(unexpected)}")
    model_load_s = time.monotonic() - t0
    print(f"      loaded in {model_load_s:.1f}s")

    # ---- STOP-head override ----
    agent.stop_head = None
    agent.stop_head_threshold = float(args.stop_head_threshold)
    agent.stop_head_is_v2 = bool(args.stop_head_v2)
    if args.stop_head_ckpt is not None:
        if not args.stop_head_ckpt.is_file():
            raise SystemExit(f"--stop_head_ckpt not found: {args.stop_head_ckpt}")
        if args.stop_head_v2:
            from dgnav.legacy.stop_head_v2 import StopHeadV2
            agent.stop_head = StopHeadV2()
        else:
            from dgnav.legacy.stop_head import StopHead
            agent.stop_head = StopHead(pano_dim=1408)
        # weights_only=True — checkpoint is a plain state_dict (tensors only).
        sd = torch.load(str(args.stop_head_ckpt), map_location=agent.device,
                         weights_only=True)
        agent.stop_head.load_state_dict(sd)
        agent.stop_head.to(agent.device).eval()
        n = sum(p.numel() for p in agent.stop_head.parameters())
        print(f"      STOP-head loaded: {n/1e3:.1f}K params, "
              f"threshold={args.stop_head_threshold}")

    # ---- Optional STOP verifier ----
    agent.stop_verifier = None
    if args.use_verifier:
        from dgnav.stop_verifier import StopVerifier
        agent.stop_verifier = StopVerifier(
            box_threshold=args.verifier_box_thresh,
            text_threshold=args.verifier_text_thresh,
            success_radius_m=1.0,
            max_refine_distance_m=args.verifier_max_refine_m,
            refine_target_distance_m=args.verifier_standoff_m,
            n_verify_yaws=args.verifier_n_yaws,
            model_id=args.verifier_model,
            device=args.verifier_device,
            veto_policy=args.verifier_veto_policy)
        # Preload now so the first episode doesn't pay the load cost.
        agent.stop_verifier._ensure_loaded()
        print(f"      STOP verifier ON ({args.verifier_model}, "
              f"veto={args.verifier_veto_policy})")

    # ---- object-goal detection tracker + approach config ----
    object_tracker = None
    if args.use_object_goals:
        from dgnav.object_detector import ObjectDetectionTracker
        object_tracker = ObjectDetectionTracker(
            box_threshold=args.object_box_thresh,
            text_threshold=args.object_text_thresh,
            agree_radius_m=args.object_agree_radius,
            min_agree_views=args.object_min_agree_views,
            model_id=args.object_model,
            device=args.object_device)
        object_tracker._ensure_loaded()
        # Configure the approach controller on the agent instance.
        agent.oa_auto_approach = bool(args.auto_approach)
        agent.oa_passive = bool(args.object_passive)
        agent.oa_success_radius = 1.0
        agent.oa_verify_conf = float(args.object_verify_conf)
        agent.oa_max_approaches = int(args.object_max_approaches)
        print(f"      object-goal injection ON ({args.object_model}, "
              f"box={args.object_box_thresh}, agree={args.object_min_agree_views} "
              f"views, standoff={args.object_standoff_m}m, "
              f"auto_approach={args.auto_approach})")

    all_episodes: list[dict] = []
    eval_t0 = time.monotonic()
    cache = FeatureCache(args.cache_dir, map_size_gb=args.cache_map_size_gb)
    intrinsic = get_intrinsic(256, hfov_deg=90.0)

    for scene_id in scene_ids:
        print(f"\n[2/3] Scene {scene_id}")
        scene_path = find_hm3d_scene(args.hm3d_root, scene_id)
        sim = configure_sim(scene_path, img_size=256, hfov=90.0)

        # Configure a detector per scene
        bounds = sim.pathfinder.get_bounds()
        bd_lo = habitat_position_to_detector(np.asarray(bounds[0]))
        bd_hi = habitat_position_to_detector(np.asarray(bounds[1]))
        cfg = FrontierConfig(
            resolution=0.1,
            x_min=float(min(bd_lo[0], bd_hi[0]) - 1),
            x_max=float(max(bd_lo[0], bd_hi[0]) + 1),
            y_min=float(min(bd_lo[1], bd_hi[1]) - 1),
            y_max=float(max(bd_lo[1], bd_hi[1]) + 1),
            floor_offset=0.1, robot_height=1.8, depth_max=5.0)
        det = FrontierDetector(cfg=cfg, floor_z=0.0)

        common_env_kwargs = dict(
            sim=sim, scene_id=scene_id,
            instruction="placeholder",
            detector_instance=det, intrinsic=intrinsic,
            sweep_yaws_per_position=8, dedup_radius_m=1.0,
            redetect_every_n_steps=int(args.redetect_every),
            cache=cache, max_candidates=12,
            frame_dump_dir=(str(args.dump_frames_dir / scene_id)
                            if args.dump_frames_dir else None))
        if args.use_object_goals:
            from dgnav.object_aware_env import ObjectAwareGraphEnvBatch
            env = ObjectAwareGraphEnvBatch(
                **common_env_kwargs,
                detection_tracker=object_tracker,
                standoff_m=args.object_standoff_m,
                snap_tolerance_m=args.object_snap_tol,
                max_object_goals=2,
                inject_low_trust=True,
                approach_detect_yaws=4,
                verify_box_threshold=args.object_verify_box_thresh,
                verify_min_agree_views=args.object_verify_min_agree)
        else:
            env = DynamicGraphEnvBatch(**common_env_kwargs)
        agent.env = env

        episodes = load_scene_episodes(content_dir, scene_id)
        episodes_to_run = episodes[: args.max_episodes]
        print(f"      {len(episodes)} episodes available, running "
              f"{len(episodes_to_run)}")

        for j, ep in enumerate(episodes_to_run):
            cat = ep["object_category"]
            # Aggressive memory hygiene — on a 10GB card with NavGPT-2 + EVA-CLIP-g
            # + GroundingDINO co-resident, fragmentation accumulates per-episode
            # and triggers OOM by episode ~3 without empty_cache.
            import gc
            import torch as _torch
            gc.collect()
            if _torch.cuda.is_available():
                _torch.cuda.empty_cache()
            print(f"      ep {j + 1}/{len(episodes_to_run)} "
                  f"id={ep['episode_id']} target={cat:10s} "
                  f"geo_dist={ep['info']['geodesic_distance']:5.2f}m …",
                  end=" ", flush=True)
            # Floor offset uses spawn height as a proxy for the floor.
            spawn_y = float(ep["start_position"][1])
            det.floor_z = spawn_y - 0.5    # set floor below spawn; eye=1.5 above
            # Demo capture: each episode dumps to its own subdir so frames
            # aren't overwritten across episodes.
            if args.dump_frames_dir is not None:
                env.set_frame_dump_subdir(
                    f"ep{j:02d}_{ep['episode_id']}_{cat}")
            ep_result = run_one_episode(env, agent, ep, cat, args.max_steps)
            ep_result["scene_id"] = scene_id
            all_episodes.append(ep_result)
            print(f"{ep_result['n_teleports']} teleports / "
                  f"{ep_result['rollout_elapsed_s']:.1f}s "
                  f"stopped={ep_result['stopped']}")

        sim.close()

        # Incremental checkpoint per scene — a kill mid-run still leaves
        # usable partial results.
        checkpoint_path = args.out / "predictions.json"
        checkpoint_path.write_text(json.dumps({
            "split": args.split,
            "scenes": scene_ids,
            "scenes_complete": [s for s in scene_ids
                                if any(e["scene_id"] == s for e in all_episodes)],
            "episodes": all_episodes,
            "checkpoint": True,
        }, indent=2))

    cache.close()
    total_s = time.monotonic() - eval_t0

    print(f"\n[3/3] Saving predictions ({len(all_episodes)} episodes total)")
    out_json = {
        "split": args.split,
        "scenes": scene_ids,
        "episodes": all_episodes,
        "model_load_s": round(model_load_s, 2),
        "total_elapsed_s": round(total_s, 2),
    }
    out_path = args.out / "predictions.json"
    out_path.write_text(json.dumps(out_json, indent=2))
    print(f"      wrote {out_path}")
    print("=" * 70)
    print(f"done; ran {len(all_episodes)} episodes in "
          f"{total_s:.0f}s (mean {total_s / max(1, len(all_episodes)):.1f}s/ep)")
    print("=" * 70)


if __name__ == "__main__":
    main()
