"""SAM-refined 3D object position.

A bounding box on an angled object spans floor and wall, so its centre depth
back-projects metres behind the object. Prompting SAM with the box gives a tight
mask, and the median depth over mask pixels plus the mask centroid give a much
better position, which is what turns agent-to-object distance into a usable
proximity signal.

Points are in Habitat's y-up world frame.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np


from dgnav.stop_verifier import back_project_pixel_to_world  # noqa: E402


class SamLocalizer:
    """Box-prompted SAM → precise 3D object centroid.

    Lazy-loads ``facebook/sam-vit-base`` (fp32; the mask decoder is small and
    box-prompted inference is a handful of calls per episode, not per frame).
    """

    def __init__(self, model_id: str = "facebook/sam-vit-base",
                 device: str = "cuda:0",
                 depth_min_m: float = 0.3, depth_max_m: float = 5.0,
                 min_mask_px: int = 10):
        self.model_id = model_id
        self.device = device
        self.depth_min_m = float(depth_min_m)
        self.depth_max_m = float(depth_max_m)
        self.min_mask_px = int(min_mask_px)
        self._model = None
        self._proc = None

    def _ensure(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import SamModel, SamProcessor
        self._proc = SamProcessor.from_pretrained(self.model_id)
        self._model = (SamModel.from_pretrained(self.model_id,
                                                torch_dtype=torch.float32)
                       .to(self.device).eval())

    def mask_for_box(self, rgb: np.ndarray, bbox) -> Optional[np.ndarray]:
        """Boolean HxW mask for the object in ``bbox`` (x1,y1,x2,y2), or None.

        SAM proposes 3 masks per prompt; we keep the highest predicted-IoU one.
        """
        import torch
        from PIL import Image
        self._ensure()
        if rgb.shape[-1] == 4:
            rgb = rgb[..., :3]
        pil = Image.fromarray(rgb.astype(np.uint8))
        # SAM input_boxes shape: (batch=1, n_boxes=1, 4)
        box = [[[float(bbox[0]), float(bbox[1]),
                 float(bbox[2]), float(bbox[3])]]]
        inp = self._proc(pil, input_boxes=box,
                         return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self._model(**inp)
        masks = self._proc.image_processor.post_process_masks(
            out.pred_masks.cpu(), inp["original_sizes"].cpu(),
            inp["reshaped_input_sizes"].cpu())[0][0]   # (n_masks, H, W) bool
        scores = out.iou_scores.cpu()[0, 0]            # (n_masks,)
        best = int(scores.argmax())
        m = np.asarray(masks[best]).astype(bool)
        return m if m.any() else None

    def localize(self, rgb: np.ndarray, depth: np.ndarray, bbox,
                 K: np.ndarray, T_cw: np.ndarray
                 ) -> Tuple[Optional[np.ndarray], bool]:
        """Precise 3D object centroid via the SAM mask.

        Returns (xyz, ok). ``ok=False`` (and xyz=None) when the mask is empty
        or carries too few valid-depth pixels — the caller then keeps the
        detector's coarse bbox-center estimate.
        """
        m = self.mask_for_box(rgb, bbox)
        if m is None:
            return None, False
        ys, xs = np.where(m)
        dvals = depth[ys, xs]
        if dvals.ndim > 1:                      # depth may be HxWx1
            dvals = dvals.reshape(-1)
        good = (np.isfinite(dvals) & (dvals > self.depth_min_m)
                & (dvals < self.depth_max_m))
        if int(good.sum()) < self.min_mask_px:
            return None, False
        z = float(np.median(dvals[good]))
        # centroid of the valid-depth mask pixels (robust to a few outliers)
        u = float(np.mean(xs[good]))
        v = float(np.mean(ys[good]))
        xyz = back_project_pixel_to_world(u, v, z, np.asarray(K, np.float64), T_cw)
        return np.asarray(xyz, np.float64), True
