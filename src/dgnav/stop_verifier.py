"""Detection-verified STOP: commit, refine or veto.

The ``StopVerifier`` class is superseded by the value-map stop path. The module
stays because ``dgnav.grounding_utils`` re-exports its detector loading and
back-projection helpers, which the live modules use.

When the policy emits STOP, this re-detects on a fresh panorama and either
commits, teleports to within ~0.8 m of the back-projected position and commits
there, or vetoes. The veto policy is set at construction: ``keep_stop`` is
conservative, ``reject_stop`` forces further navigation.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np


# ----------------------------------------------------- model wrappers ------


def _lazy_load_grounding_dino(model_id: str, device: str, use_fp16: bool = False):
    """Load GroundingDINO from HuggingFace; cached after first call.

    Loaded in fp32 because GroundingDINO has internal BERT-style modules
    that don't fully convert via ``torch_dtype=float16``. Inference uses
    ``torch.autocast(float16)`` instead — same activation-memory savings
    without dtype mismatch errors. The fp32 param footprint (~700 MB) is
    tolerable on a 10 GB RTX 3080 once we empty_cache between episodes.
    """
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id)
    model.to(device).eval()
    return processor, model


# --------------------------------------------------- geometry helpers ------


def back_project_pixel_to_world(u: float, v: float, depth: float,
                                K: np.ndarray, T_cam_to_world: np.ndarray
                                ) -> np.ndarray:
    """Unproject a (u, v) pixel + depth into world coords.

    Args:
        u, v:        pixel coordinates (column, row) in the depth/RGB image.
        depth:       distance along the optical axis at (u, v), metres.
        K:           3×3 camera intrinsic matrix (fx, fy, cx, cy on diag/corners).
        T_cam_to_world: 4×4 transform that maps a (X, Y, Z, 1) homogeneous
                     point in CAMERA frame to WORLD frame. Habitat's
                     ``get_cam_to_world`` returns exactly this.

    Returns:
        np.ndarray shape (3,) — point in world frame.
    """
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    # Camera frame: +X right, +Y down, +Z forward (OpenCV/Habitat-sensor convention)
    x_cam = (u - cx) * depth / fx
    y_cam = (v - cy) * depth / fy
    z_cam = depth
    pt_cam = np.array([x_cam, y_cam, z_cam, 1.0], dtype=np.float64)
    pt_world = T_cam_to_world @ pt_cam
    return pt_world[:3]


# ------------------------------------------------- core verifier class -----


# Canonical target categories from HM3D ObjectNav v2. Lowercase + simple
# noun form gives GroundingDINO the best grounding.
HM3D_TARGET_PROMPTS = {
    "chair": "a chair .",
    "bed": "a bed .",
    "plant": "a potted plant .",
    "toilet": "a toilet .",
    "tv_monitor": "a tv monitor .",
    "sofa": "a sofa .",
    # Fallbacks (in case of unexpected categories in future splits)
}


def category_to_prompt(category: str) -> str:
    """Return the GroundingDINO text prompt for an HM3D category."""
    return HM3D_TARGET_PROMPTS.get(
        category, f"a {category.replace('_', ' ')} .")


class StopVerifier:
    """Wrap an open-vocab detector + depth back-projection for STOP verification.

    Usage::

        v = StopVerifier(target_category="bed")
        decision = v.verify_at_pose(sim, current_position_hab,
                                     current_heading, intrinsic)
        # Keys: verified, refined_position_hab, best_distance_m,
        # best_confidence, n_views_scanned.
    """

    def __init__(self,
                 box_threshold: float = 0.30,
                 text_threshold: float = 0.25,
                 success_radius_m: float = 1.0,
                 # 3.0 m matches the trust radius PIRLNav and OVRL-V2 report.
                 # Widening it buys SR through lucky through-door hits and makes
                 # the comparison to prior work dishonest.
                 max_refine_distance_m: float = 3.0,
                 refine_target_distance_m: float = 0.8,
                 n_verify_yaws: int = 8,
                 model_id: str = "IDEA-Research/grounding-dino-tiny",
                 device: str = "cuda:0",
                 veto_policy: str = "keep_stop"):
        """
        Args:
            box_threshold:        min confidence to accept a detection box.
            text_threshold:       min text-grounding confidence.
            success_radius_m:     HM3D ObjectNav success threshold (1.0 m).
            max_refine_distance_m: don't refine to a detection farther than this
                                  (likely a wrong-room detection).
            refine_target_distance_m: target standoff after refinement (≤ success
                                  radius so we land squarely in the success ball).
            n_verify_yaws:        how many yaws to scan in the 360° verifier sweep.
            model_id:             HuggingFace ID for the detector.
            device:               torch device.
            veto_policy:          'keep_stop' (default) or 'reject_stop'.
        """
        self.box_threshold = float(box_threshold)
        self.text_threshold = float(text_threshold)
        self.success_radius_m = float(success_radius_m)
        self.max_refine_distance_m = float(max_refine_distance_m)
        self.refine_target_distance_m = float(refine_target_distance_m)
        self.n_verify_yaws = int(n_verify_yaws)
        self.model_id = model_id
        self.device = device
        self.veto_policy = veto_policy

        self._processor = None
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is None:
            print(f"[StopVerifier] loading {self.model_id} on {self.device} ...")
            self._processor, self._model = _lazy_load_grounding_dino(
                self.model_id, self.device)
            print("[StopVerifier] detector ready.")

    # -------------------------------------------- single-frame detection ----

    def detect(self, rgb: np.ndarray, target_category: str
               ) -> list[dict]:
        """Detect target_category in a single RGB frame.

        Returns:
            List of {'bbox': (x1, y1, x2, y2), 'confidence': float, 'label': str}.
            Empty list if no detection above thresholds.
        """
        self._ensure_loaded()
        import torch
        from PIL import Image as _Image

        text = category_to_prompt(target_category)
        pil = _Image.fromarray(rgb.astype(np.uint8))
        inputs = self._processor(images=pil, text=text,
                                  return_tensors="pt").to(self.device)
        # Use autocast(fp16) only when the model lives on CUDA; on CPU we
        # forward at fp32 (CPU autocast adds little benefit and complicates
        # the dtype dance with the HF GroundingDINO post-processor).
        is_cuda = isinstance(self.device, str) and self.device.startswith("cuda")
        if is_cuda:
            with torch.no_grad(), torch.autocast(
                    device_type="cuda", dtype=torch.float16):
                outputs = self._model(**inputs)
        else:
            with torch.no_grad():
                outputs = self._model(**inputs)

        results = self._processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids,
            box_threshold=self.box_threshold,
            text_threshold=self.text_threshold,
            target_sizes=[pil.size[::-1]])
        out = results[0]
        boxes = out["boxes"].cpu().numpy()
        scores = out["scores"].cpu().numpy()
        labels = out["labels"]      # list of strings

        detections = []
        for box, score, lbl in zip(boxes, scores, labels):
            detections.append({
                "bbox": tuple(float(v) for v in box),
                "confidence": float(score),
                "label": str(lbl),
            })
        return detections

    # ------------------------------------------- 360° verification sweep ----

    def verify_at_pose(self, sim, position_hab: np.ndarray,
                       heading_rad: float, intrinsic: np.ndarray,
                       target_category: str,
                       pathfinder=None) -> dict:
        # Free fragmented activations so the EVA-CLIP-g forwards that follow
        # have headroom, even when this verifier runs on CPU.
        import torch as _torch
        if _torch.cuda.is_available():
            _torch.cuda.empty_cache()
        return self._verify_at_pose_inner(sim, position_hab, heading_rad,
                                            intrinsic, target_category,
                                            pathfinder)

    def _verify_at_pose_inner(self, sim, position_hab: np.ndarray,
                              heading_rad: float, intrinsic: np.ndarray,
                              target_category: str,
                              pathfinder=None) -> dict:
        """Rotate 360° at the current position, detect target, propose refinement.

        Returns a dict with::

            {
              'verified':            bool,             # commit STOP?
              'detected':            bool,             # any detection at all?
              'refined_position_hab': np.ndarray or None,
              'best_distance_m':     float or None,    # distance from current pose
              'best_confidence':     float or None,
              'best_yaw':            float or None,    # world heading where seen
              'n_detections':        int,              # total across all views
              'veto_policy':         str,
              'success_radius_m':    float,
            }
        """
        import quaternion as nq

        self._ensure_loaded()

        # --- imports from project (lazy, since this module is a leaf) ---
        from dgnav.habitat_utils import get_cam_to_world
        # K stays constant across yaws; precompute.
        K = np.asarray(intrinsic, dtype=np.float64)

        best = {
            "confidence": -1.0,
            "world_xyz": None,
            "yaw": None,
            "depth": None,
        }
        n_det = 0
        agent = sim.get_agent(0)
        original_state = agent.get_state()
        target_pos = np.asarray(position_hab, dtype=np.float64)
        n = max(1, self.n_verify_yaws)

        try:
            for i in range(n):
                yaw = heading_rad + i * 2 * math.pi / n
                # Teleport to (position, yaw)
                state = agent.get_state()
                state.position = target_pos.astype(np.float32)
                cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
                state.rotation = nq.quaternion(cy, 0.0, sy, 0.0)
                agent.set_state(state)

                obs = sim.get_sensor_observations()
                rgb = np.asarray(obs.get("color", obs.get("rgb")))
                depth = np.asarray(obs.get("depth"))
                if rgb is None or depth is None:
                    continue
                if rgb.shape[-1] == 4:
                    rgb = rgb[..., :3]
                # Detect
                dets = self.detect(rgb, target_category)
                if not dets:
                    continue
                n_det += len(dets)
                # Keep best detection (highest confidence) across the sweep
                T_cw = get_cam_to_world(sim)
                for d in dets:
                    if d["confidence"] <= best["confidence"]:
                        continue
                    x1, y1, x2, y2 = d["bbox"]
                    u = 0.5 * (x1 + x2)
                    v = 0.5 * (y1 + y2)
                    # Sample depth in a small patch around bbox center for
                    # robustness to glancing pixels / specular spots.
                    iu, iv = int(round(u)), int(round(v))
                    H, W = depth.shape[:2]
                    iu = max(0, min(W - 1, iu))
                    iv = max(0, min(H - 1, iv))
                    patch = depth[max(0, iv - 2): iv + 3,
                                  max(0, iu - 2): iu + 3]
                    finite = patch[np.isfinite(patch) & (patch > 0.05)]
                    if finite.size == 0:
                        continue
                    z = float(np.median(finite))
                    if z > self.max_refine_distance_m * 2.0:
                        continue   # likely a hallucination / through-wall hit
                    world_xyz = back_project_pixel_to_world(u, v, z, K, T_cw)
                    best = {
                        "confidence": float(d["confidence"]),
                        "world_xyz": world_xyz,
                        "yaw": float(yaw),
                        "depth": z,
                    }
        finally:
            agent.set_state(original_state)

        def decision(*, verified: bool, detected: bool, distance=None,
                     refined=None, **extra) -> dict:
            """Assemble the result. Only these few fields ever differ."""
            return {
                "verified": verified,
                "detected": detected,
                "refined_position_hab": refined,
                "best_distance_m": distance,
                "best_confidence": best["confidence"] if detected else None,
                "best_yaw": best["yaw"] if detected else None,
                "n_detections": n_det,
                "veto_policy": self.veto_policy,
                "success_radius_m": self.success_radius_m,
                **extra,
            }

        keep = self.veto_policy == "keep_stop"

        if best["world_xyz"] is None:
            return decision(verified=keep, detected=False)

        obj_xyz = best["world_xyz"]
        delta = obj_xyz - target_pos
        # Horizontal distance only; Y is up in Habitat.
        d_horiz = math.hypot(delta[0], delta[2])

        if d_horiz <= self.success_radius_m:
            return decision(verified=True, detected=True, distance=d_horiz)

        if d_horiz > self.max_refine_distance_m:
            # Too far to refine safely.
            return decision(verified=keep, detected=True, distance=d_horiz)

        # Refine: step along agent->object to leave a standoff, then snap.
        horiz_dir = np.array([delta[0], 0.0, delta[2]], dtype=np.float64)
        norm = float(np.linalg.norm(horiz_dir))
        unit = horiz_dir / norm if norm > 1e-6 else np.array([1.0, 0.0, 0.0])
        standoff = max(0.2, self.refine_target_distance_m)
        refined = target_pos + unit * max(0.0, d_horiz - standoff)
        # Keep the current floor height, or snap_point can land upstairs.
        refined[1] = target_pos[1]
        if pathfinder is not None:
            try:
                refined = np.asarray(pathfinder.snap_point(refined),
                                     dtype=np.float64)
            except Exception:
                pass
        # Report the post-snap distance; the snap can push us back outside.
        d_refined = math.hypot(refined[0] - obj_xyz[0],
                               refined[2] - obj_xyz[2])
        return decision(verified=True, detected=True, distance=d_horiz,
                        refined=refined, refined_distance_m=d_refined)
