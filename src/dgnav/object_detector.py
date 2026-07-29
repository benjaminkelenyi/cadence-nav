"""Turns raw detections into a trusted 3D object target.

Runs an open-vocabulary detector during the frontier sweep, reusing the RGB the
sweep already renders. ``aggregate_sweep`` trusts an object only when it is seen
from ``min_agree_views`` distinct yaws whose back-projections cluster within
``agree_radius_m``.

A trusted detection only *arms* an approach and never commits STOP by itself,
so a false positive costs a few steps and is then blacklisted.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Optional

import numpy as np

# This module sits beside stop_verifier.py (navgpt_r/src locally,
# src_navgpt_r on the remote). Make sure the dir is importable.

from dgnav.stop_verifier import (  # noqa: E402  (path set above)
    _lazy_load_grounding_dino,
    back_project_pixel_to_world,
    category_to_prompt,
)


def _median_depth_at(depth: np.ndarray, u: float, v: float,
                     patch: int = 2) -> Optional[float]:
    """Median finite, positive depth in a (2*patch+1)^2 window around (u, v).

    Mirrors stop_verifier.py:318-329. Returns None if no valid depth.
    """
    H, W = depth.shape[:2]
    iu = max(0, min(W - 1, int(round(u))))
    iv = max(0, min(H - 1, int(round(v))))
    win = depth[max(0, iv - patch): iv + patch + 1,
                max(0, iu - patch): iu + patch + 1]
    finite = win[np.isfinite(win) & (win > 0.05)]
    if finite.size == 0:
        return None
    return float(np.median(finite))


class ObjectDetectionTracker:
    """Open-vocab detector → robust 3D object position via multi-view voting.

    Typical use inside the env::

        tracker = ObjectDetectionTracker(device="cuda:0")
        # during a sweep, collect (rgb, depth, T_cam_to_world) per yaw:
        result = tracker.aggregate_sweep(frames, K, target_category,
                                         agent_pos)
        # result is None, or:
        #   {'obj_xyz': (3,), 'confidence': float, 'n_views': int,
        #    'trust': 'high'|'low'}
    """

    def __init__(self,
                 box_threshold: float = 0.35,
                 text_threshold: float = 0.25,
                 agree_radius_m: float = 0.75,
                 min_agree_views: int = 2,
                 depth_min_m: float = 0.3,
                 depth_max_m: float = 5.0,
                 model_id: str = "IDEA-Research/grounding-dino-tiny",
                 device: str = "cuda:0"):
        self.box_threshold = float(box_threshold)
        self.text_threshold = float(text_threshold)
        self.agree_radius_m = float(agree_radius_m)
        self.min_agree_views = int(min_agree_views)
        self.depth_min_m = float(depth_min_m)
        self.depth_max_m = float(depth_max_m)
        self.model_id = model_id
        self.device = device
        self._processor = None
        self._model = None

    # ------------------------------------------------------------- loading
    def _ensure_loaded(self) -> None:
        if self._model is None:
            print(f"[ObjectDetectionTracker] loading {self.model_id} "
                  f"on {self.device} ...")
            self._processor, self._model = _lazy_load_grounding_dino(
                self.model_id, self.device)
            print("[ObjectDetectionTracker] detector ready.")

    def free_gpu(self) -> None:
        """Release allocator cache between detection batches (10 GB GPU is tight)."""
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---------------------------------------------------- single-frame detect
    def detect_frame(self, rgb: np.ndarray, target_category: str,
                     box_threshold: float = None) -> list[dict]:
        """Detect ``target_category`` in one RGB frame.

        Returns [{'bbox': (x1,y1,x2,y2), 'confidence': float}, ...].
        ``box_threshold`` overrides ``self.box_threshold`` (used to verify at
        close range with a more lenient bar than arming).
        """
        self._ensure_loaded()
        import torch
        from PIL import Image as _Image

        box_thr = self.box_threshold if box_threshold is None else float(box_threshold)
        text = category_to_prompt(target_category)
        if rgb.shape[-1] == 4:
            rgb = rgb[..., :3]
        pil = _Image.fromarray(rgb.astype(np.uint8))
        inputs = self._processor(images=pil, text=text,
                                 return_tensors="pt").to(self.device)
        is_cuda = isinstance(self.device, str) and self.device.startswith("cuda")
        if is_cuda:
            with torch.no_grad(), torch.autocast(device_type="cuda",
                                                 dtype=torch.float16):
                outputs = self._model(**inputs)
        else:
            with torch.no_grad():
                outputs = self._model(**inputs)
        results = self._processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids,
            box_threshold=box_thr,
            text_threshold=self.text_threshold,
            target_sizes=[pil.size[::-1]])
        out = results[0]
        boxes = out["boxes"].cpu().numpy()
        scores = out["scores"].cpu().numpy()
        return [{"bbox": tuple(float(c) for c in box),
                 "confidence": float(s)}
                for box, s in zip(boxes, scores)]

    # ------------------------------------------------- multi-view aggregation
    def aggregate_sweep(self, frames: list, K: np.ndarray,
                        target_category: str,
                        agent_pos: Optional[np.ndarray] = None,
                        box_threshold: float = None,
                        min_agree_views: int = None
                        ) -> Optional[dict]:
        """Detect across a set of views, vote on a single 3D object position.

        Args:
            frames:  list of (rgb, depth, T_cam_to_world) — one per yaw.
            K:       3x3 camera intrinsic (constant across yaws).
            target_category: HM3D category string.
            agent_pos: optional (3,) current agent position (for logging only).

        Returns:
            None if no trusted-or-tentative detection. Otherwise a dict with
            ``obj_xyz`` (3,), ``confidence``, ``n_views`` (how many frames
            voted for the winning cluster), and ``trust`` ('high' if
            n_views >= min_agree_views else 'low').
        """
        K = np.asarray(K, dtype=np.float64)
        min_views = self.min_agree_views if min_agree_views is None else int(min_agree_views)
        # 1) Detect + back-project every box in every frame.
        votes = []  # list of (world_xyz (3,), confidence, frame_idx, bbox)
        for fi, (rgb, depth, T_cw) in enumerate(frames):
            dets = self.detect_frame(rgb, target_category, box_threshold=box_threshold)
            for d in dets:
                x1, y1, x2, y2 = d["bbox"]
                u, v = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                z = _median_depth_at(depth, u, v)
                if z is None or z < self.depth_min_m or z > self.depth_max_m:
                    continue
                xyz = back_project_pixel_to_world(u, v, z, K, T_cw)
                votes.append((np.asarray(xyz, dtype=np.float64),
                              float(d["confidence"]), int(fi), d["bbox"]))
        if not votes:
            return None

        # 2) Greedy spatial clustering of the back-projected points. Each
        #    cluster aggregates votes whose world points lie within
        #    agree_radius_m of the cluster's running (conf-weighted) centroid.
        clusters: list[dict] = []
        for xyz, conf, fi, bbox in votes:
            placed = False
            for c in clusters:
                if np.linalg.norm(xyz[[0, 2]] - c["centroid"][[0, 2]]) <= self.agree_radius_m:
                    # confidence-weighted running centroid update
                    w_old = c["weight"]
                    w_new = w_old + conf
                    c["centroid"] = (c["centroid"] * w_old + xyz * conf) / w_new
                    c["weight"] = w_new
                    c["frames"].add(fi)
                    if conf > c["max_conf"]:
                        # remember which frame+box carried the strongest vote so
                        # the caller can crop exactly that region for ITM confirm.
                        c["max_conf"] = conf
                        c["best_frame"] = fi
                        c["best_bbox"] = bbox
                    placed = True
                    break
            if not placed:
                clusters.append({
                    "centroid": xyz.copy(),
                    "weight": conf,
                    "frames": {fi},
                    "max_conf": conf,
                    "best_frame": fi,
                    "best_bbox": bbox,
                })

        # 3) Pick the cluster with the most distinct supporting views, then
        #    by confidence. n_views = number of distinct frames that voted.
        clusters.sort(key=lambda c: (len(c["frames"]), c["max_conf"]),
                      reverse=True)
        best = clusters[0]
        n_views = len(best["frames"])
        trust = "high" if n_views >= min_views else "low"
        return {
            "obj_xyz": best["centroid"],
            "confidence": float(best["max_conf"]),
            "n_views": int(n_views),
            "trust": trust,
            "best_frame": int(best["best_frame"]),
            "best_bbox": tuple(float(c) for c in best["best_bbox"]),
        }
