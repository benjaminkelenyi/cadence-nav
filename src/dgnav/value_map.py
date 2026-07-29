"""Semantic value map for frontier selection, after VLFM.

Answers "how likely is the target in that direction?" for explored space.

* ``score_view`` -- contrastive match between an RGB view and "a photo of a
  {target}", softmaxed against a bank of background prompts.
* ``update`` -- paints that score into the camera's field-of-view cone on a
  top-down grid aligned with the occupancy grid, weighted by angle from the
  optical axis and accumulated as a confidence-weighted running average.
* ``frontier_value`` -- reads the accumulated value at a cluster centroid.
  Unobserved cells return -inf, so exploration continues when nothing looks
  promising.

The grid is in detector frame, where ``(x, y) = (x_hab, z_hab)``. A Habitat yaw
theta looks along ``(sin theta, -cos theta)`` there.
"""
from __future__ import annotations

import math

import numpy as np


# Background prompts for the contrastive denominator. Generic indoor surfaces
# the detector would see when the target is NOT in view.
_BACKGROUND_PROMPTS = [
    "a photo of a wall",
    "a photo of a floor",
    "a photo of a ceiling",
    "a photo of an empty room",
    "a photo of a doorway",
]

# Target prompt synonyms (averaged) per HM3D ObjectNav category.
_TARGET_PROMPTS = {
    "chair":      ["a photo of a chair", "a photo of an armchair"],
    "bed":        ["a photo of a bed"],
    "plant":      ["a photo of a potted plant", "a photo of a houseplant"],
    "toilet":     ["a photo of a toilet"],
    "tv_monitor": ["a photo of a television", "a photo of a tv monitor"],
    "sofa":       ["a photo of a sofa", "a photo of a couch"],
}


def _target_prompts(category: str) -> list[str]:
    return _TARGET_PROMPTS.get(category, [f"a photo of a {category.replace('_', ' ')}"])


def _to_pil(rgb: np.ndarray):
    """RGB or RGBA array to a PIL image. Slicing to 3 channels drops any alpha
    and is a no-op when there is none."""
    from PIL import Image
    return Image.fromarray(np.asarray(rgb)[..., :3].astype(np.uint8))


class SemanticValueMap:
    def __init__(self, detector, hfov_rad: float, depth_max_m: float = 5.0,
                 scorer: str = "blip2_itm",
                 clip_model_id: str = "openai/clip-vit-large-patch14",
                 blip2_model_id: str = "Salesforce/blip2-itm-vit-g",
                 device: str = "cuda:0", temperature: float = 0.07):
        self.det = detector
        self.H, self.W = detector.grid.shape
        self.res = float(detector.cfg.resolution)
        self.hfov = float(hfov_rad)
        self.depth_max = float(depth_max_m)
        self.device = device
        self.temperature = float(temperature)
        # Scorer: 'blip2_itm' (VLFM's choice — sharp, near-binary) or 'clip'.
        self.scorer = scorer
        self.value = np.zeros((self.H, self.W), dtype=np.float32)
        self.conf = np.zeros((self.H, self.W), dtype=np.float32)
        self._model = None
        self._proc = None
        self._clip_model_id = clip_model_id
        self._blip2_model_id = blip2_model_id
        self._neg_emb = None                 # (K, D) normalized   (clip)
        self._target_emb_cache = {}          # category -> (D,) normalized (clip)
        # blip2_itm state
        self._itm_model = None
        self._itm_proc = None

    # ----------------------------------------------------------- lifecycle
    def reset(self) -> None:
        self.value[:] = 0.0
        self.conf[:] = 0.0

    def set_detector(self, detector) -> None:
        """Rebind to a new scene's detector (reallocates grids; keeps the
        loaded scorer model). Call once per scene."""
        self.det = detector
        self.H, self.W = detector.grid.shape
        self.res = float(detector.cfg.resolution)
        self.value = np.zeros((self.H, self.W), dtype=np.float32)
        self.conf = np.zeros((self.H, self.W), dtype=np.float32)

    def _ensure_loaded(self) -> None:
        if self.scorer == "blip2_itm":
            self._ensure_blip2()
        else:
            self._ensure_clip()

    def _ensure_clip(self) -> None:
        if self._model is not None:
            return
        from transformers import CLIPModel, CLIPProcessor
        print(f"[SemanticValueMap] loading CLIP {self._clip_model_id} ...")
        self._model = CLIPModel.from_pretrained(self._clip_model_id).to(self.device).eval()
        self._proc = CLIPProcessor.from_pretrained(self._clip_model_id)
        self._neg_emb = self._encode_text(_BACKGROUND_PROMPTS)
        print("[SemanticValueMap] CLIP ready.")

    def _ensure_blip2(self) -> None:
        if self._itm_model is not None:
            return
        import torch
        from transformers import AutoProcessor, Blip2ForImageTextRetrieval
        print(f"[SemanticValueMap] loading BLIP-2 ITM {self._blip2_model_id} (fp16) ...")
        self._itm_proc = AutoProcessor.from_pretrained(self._blip2_model_id)
        self._itm_model = Blip2ForImageTextRetrieval.from_pretrained(
            self._blip2_model_id, torch_dtype=torch.float16).to(self.device).eval()
        print("[SemanticValueMap] BLIP-2 ITM ready.")

    def free_gpu(self) -> None:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------- encoders
    def _encode_text(self, prompts: list[str]) -> np.ndarray:
        import torch
        with torch.no_grad():
            tok = self._proc(text=prompts, return_tensors="pt",
                             padding=True, truncation=True).to(self.device)
            feats = self._model.get_text_features(**tok)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().numpy().astype(np.float32)

    def _target_embedding(self, category: str) -> np.ndarray:
        if category not in self._target_emb_cache:
            embs = self._encode_text(_target_prompts(category))   # (P, D)
            mean = embs.mean(axis=0)
            mean = mean / (np.linalg.norm(mean) + 1e-8)
            self._target_emb_cache[category] = mean.astype(np.float32)
        return self._target_emb_cache[category]

    def _encode_image(self, rgb: np.ndarray) -> np.ndarray:
        import torch
        pil = _to_pil(rgb)
        with torch.no_grad():
            inp = self._proc(images=pil, return_tensors="pt").to(self.device)
            f = self._model.get_image_features(**inp)
            f = f / f.norm(dim=-1, keepdim=True)
        return f.cpu().numpy().astype(np.float32)[0]   # (D,)

    # --------------------------------------------------------------- scoring
    def score_view(self, rgb: np.ndarray, target_category: str) -> float:
        """Match probability that ``target`` is in the view, in [0,1]."""
        self._ensure_loaded()
        if self.scorer == "blip2_itm":
            return self._score_blip2(rgb, target_category)
        # CLIP contrastive fallback
        img = self._encode_image(rgb)
        pos = self._target_embedding(target_category)
        sims = np.concatenate([[float(img @ pos)], (self._neg_emb @ img)])
        logits = sims / self.temperature
        logits -= logits.max()
        e = np.exp(logits)
        return float(e[0] / e.sum())

    def score_crop(self, rgb: np.ndarray, bbox, target_category: str,
                   pad_frac: float = 0.15) -> float:
        """ITM match prob on just the detected box (with a small context
        margin). This forces detector geometry and ITM semantics to agree on
        the SAME pixels — a GroundingDINO false-positive box scores low on its
        own crop even when the full frame happens to contain the target."""
        h, w = rgb.shape[:2]
        x1, y1, x2, y2 = bbox
        pw, ph = (x2 - x1) * pad_frac, (y2 - y1) * pad_frac
        x1 = int(max(0, x1 - pw)); y1 = int(max(0, y1 - ph))
        x2 = int(min(w, x2 + pw)); y2 = int(min(h, y2 + ph))
        if x2 - x1 < 2 or y2 - y1 < 2:
            return 0.0
        crop = rgb[y1:y2, x1:x2]
        return self.score_view(crop, target_category)

    def _score_blip2(self, rgb: np.ndarray, target_category: str) -> float:
        import torch
        pil = _to_pil(rgb)
        text = f"a {target_category.replace('_', ' ')}"
        inp = self._itm_proc(images=pil, text=text, return_tensors="pt").to(self.device)
        inp["pixel_values"] = inp["pixel_values"].to(torch.float16)
        with torch.no_grad():
            out = self._itm_model(**inp, use_image_text_matching_head=True)
            logits = out.logits_per_image
            t = logits.reshape(-1, logits.shape[-1]).float()
            return float(torch.softmax(t, dim=-1)[0, 1].item())

    # ---------------------------------------------------------- map update
    def update(self, score: float, agent_pos_hab, world_heading: float) -> None:
        """Project ``score`` into the FOV cone on the value grid.

        agent_pos_hab : (x, y, z) Habitat; detector xy = (x, z).
        world_heading : Habitat yaw θ; forward_det = (sin θ, -cos θ).
        """
        ax, ay = float(agent_pos_hab[0]), float(agent_pos_hab[2])
        fwd = np.array([math.sin(world_heading), -math.cos(world_heading)],
                       dtype=np.float64)
        ci, cj = self.det.world_to_cell(ax, ay)
        reach = int(self.depth_max / self.res) + 1
        half = self.hfov / 2.0
        i0, i1 = max(0, ci - reach), min(self.H, ci + reach + 1)
        j0, j1 = max(0, cj - reach), min(self.W, cj + reach + 1)
        for i in range(i0, i1):
            for j in range(j0, j1):
                cx, cy = self.det.cell_to_world(i, j)
                vx, vy = cx - ax, cy - ay
                d = math.hypot(vx, vy)
                if d < 1e-6 or d > self.depth_max:
                    continue
                # angular offset from the optical axis
                cosang = (vx * fwd[0] + vy * fwd[1]) / d
                cosang = max(-1.0, min(1.0, cosang))
                offset = math.acos(cosang)
                if offset > half:
                    continue
                # confidence: peak on-axis, falls to 0 at FOV edge (VLFM uses a
                # cosine-squared weighting on the normalized angle).
                w = math.cos((offset / half) * (math.pi / 2.0)) ** 2
                if w <= 0:
                    continue
                c_old = self.conf[i, j]
                c_new = c_old + w
                self.value[i, j] = (self.value[i, j] * c_old + score * w) / c_new
                self.conf[i, j] = c_new

    # ------------------------------------------------------ frontier lookup
    def frontier_value(self, x_det: float, y_det: float,
                       neighborhood: int = 2) -> float:
        """Accumulated value at a frontier centroid (detector world coords).

        Mean value over a small neighborhood of observed cells. Returns -inf
        if the centroid's region is unobserved (so exploration still happens).
        """
        ci, cj = self.det.world_to_cell(x_det, y_det)
        vals = []
        for i in range(ci - neighborhood, ci + neighborhood + 1):
            for j in range(cj - neighborhood, cj + neighborhood + 1):
                if 0 <= i < self.H and 0 <= j < self.W and self.conf[i, j] > 0:
                    vals.append(self.value[i, j])
        if not vals:
            return float("-inf")
        return float(np.mean(vals))
