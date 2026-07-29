"""Discriminative stop gate: does the crop classify *as* the target?

A presence test ("is a bed visible?") is passed by any bed-like furniture.
This runs CLIP zero-shot over the crop against every goal category plus
distractors, and commits only if the target wins the argmax by a margin.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

# HM3D ObjectNav v2 goal categories → natural-language prompts.
_CAT_PROMPTS = {
    "chair": "a chair",
    "bed": "a bed",
    "plant": "a potted plant",
    "toilet": "a toilet",
    "tv_monitor": "a television screen",
    "sofa": "a sofa couch",
}
# Distractors that the wrong-object false positives tend to actually be.
_DISTRACTORS = [
    "a wall", "a door", "a window", "the floor", "a cabinet",
    "a table", "a shelf", "a kitchen counter", "a mirror", "a picture frame",
]


class CategoryGate:
    """Zero-shot CLIP classifier over the goal-category label set."""

    def __init__(self, model_id: str = "openai/clip-vit-large-patch14",
                 device: str = "cuda:0", pad_frac: float = 0.15):
        self.model_id = model_id
        self.device = device
        self.pad_frac = float(pad_frac)
        self._model = None
        self._proc = None
        # Stable label order: all goal categories first, then distractors.
        self._labels = list(_CAT_PROMPTS.keys())
        self._texts = ([_CAT_PROMPTS[c] for c in self._labels]
                       + list(_DISTRACTORS))

    def _ensure(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self._proc = CLIPProcessor.from_pretrained(self.model_id)
        self._model = (CLIPModel.from_pretrained(self.model_id,
                                                 torch_dtype=torch.float32)
                       .to(self.device).eval())

    def _crop(self, rgb: np.ndarray, bbox) -> np.ndarray:
        h, w = rgb.shape[:2]
        x1, y1, x2, y2 = bbox
        pw, ph = (x2 - x1) * self.pad_frac, (y2 - y1) * self.pad_frac
        x1 = int(max(0, x1 - pw)); y1 = int(max(0, y1 - ph))
        x2 = int(min(w, x2 + pw)); y2 = int(min(h, y2 + ph))
        if x2 - x1 < 2 or y2 - y1 < 2:
            return rgb
        return rgb[y1:y2, x1:x2]

    def confirm(self, rgb: np.ndarray, bbox, target_category: str,
                margin: float = 0.30) -> Tuple[bool, float, str]:
        """Return (is_target, p_target, argmax_label).

        ``is_target`` is True iff the target category is the argmax over the
        full label set AND its softmax probability >= ``margin``. The margin is
        on the *winner* — a confident, discriminative commit.
        """
        import torch
        from PIL import Image
        self._ensure()
        if target_category not in _CAT_PROMPTS:
            # unknown category: fall back to "accept" (don't block on it)
            return True, 1.0, target_category
        if rgb.shape[-1] == 4:
            rgb = rgb[..., :3]
        crop = self._crop(rgb, bbox)
        pil = Image.fromarray(crop.astype(np.uint8))
        inp = self._proc(text=self._texts, images=pil, return_tensors="pt",
                         padding=True).to(self.device)
        with torch.no_grad():
            out = self._model(**inp)
            probs = out.logits_per_image.softmax(dim=-1)[0].cpu().numpy()
        ai = int(probs.argmax())
        argmax_label = (self._labels[ai] if ai < len(self._labels)
                        else _DISTRACTORS[ai - len(self._labels)])
        ti = self._labels.index(target_category)
        p_target = float(probs[ti])
        is_target = (ai == ti) and (p_target >= margin)
        return is_target, p_target, argmax_label
