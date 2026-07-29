"""Live EVA-CLIP-g panorama features at a candidate position.

Renders 36 views (12 yaws x 3 elevations) in Habitat-Sim, encodes each with
frozen EVA-CLIP-g and returns a ``(36, 257, 1408)`` tensor in the same format
as NavGPT-2's cached features. An optional LMDB cache keyed by scene and
quantised position skips re-encoding on revisits.

Positions are Habitat world coordinates (y-up); no conversion is needed here.
Requires ``NAVGPT2_ROOT`` to be set, since EVA-CLIP-g comes from the vendored
LAVIS inside NavGPT-2.
"""

from __future__ import annotations

import hashlib
import math
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np


# ----------------------------------------------------------- model handle


_MODEL_CACHE: dict[str, object] = {}


def get_eva_clip_g(device: str = "cuda", precision: str = "fp16"):
    """Lazy-load EVA-CLIP-g once per process; reuse across all calls.

    Caches the model handle keyed by ``(device, precision)``. First call
    triggers weight load (~5 s from disk cache; ~50 s on first ever use
    when the 1.89 GB weights file downloads from the EVA repo).
    """
    import torch
    cache_key = f"{device}:{precision}"
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    # The lavis package uses absolute imports, so the parent directory
    # of `lavis/` (i.e. `map_nav_src/models/`) must be on sys.path.
    from dgnav import paths
    lavis_parent = paths.navgpt2_root() / "map_nav_src" / "models"
    if str(lavis_parent) not in sys.path:
        sys.path.insert(0, str(lavis_parent))

    from lavis.models.eva_vit import create_eva_vit_g

    # NB: lavis's `precision='fp16'` doesn't fully convert weights.
    # We always load in fp32 then explicitly cast via .half() if needed.
    model = create_eva_vit_g(
        img_size=224, drop_path_rate=0.0, use_checkpoint=False, precision="fp32"
    )
    if precision == "fp16":
        model = model.half()
    model = model.to(device)
    model.train(False)        # inference mode (no dropout / no batchnorm running stats)
    _MODEL_CACHE[cache_key] = model
    return model


# ----------------------------------------------------------- panorama capture


def _capture_view(sim, position_hab: np.ndarray, yaw: float,
                  elevation: float = 0.0) -> np.ndarray:
    """Set the agent state, get sensor obs, return the RGB image as numpy.

    yaw      : radians, rotation about world Y (up). Positive = counter-clockwise from above.
    elevation: radians, pitch about the camera's local X axis (right) *after* yaw.
               Positive = camera tilts up; negative = camera tilts down.

    Combined quaternion construction:
        q_yaw   = (cos(yaw/2),   0, sin(yaw/2), 0)   in (w, x, y, z)
        q_pitch = (cos(ele/2), sin(ele/2),  0,   0)
        q_combined = q_yaw · q_pitch   # yaw applied first in local→world
                   = (cy*cp,  cy*sp,  sy*cp,  -sy*sp)
    where cy=cos(yaw/2), sy=sin(yaw/2), cp=cos(ele/2), sp=sin(ele/2).
    """
    import quaternion as nq  # type: ignore

    agent = sim.get_agent(0)
    state = agent.get_state()
    state.position = position_hab.astype(np.float32)

    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    cp, sp = math.cos(elevation / 2.0), math.sin(elevation / 2.0)
    # Combined quaternion (yaw then pitch). Order matters: yaw first since
    # pitch is applied about the camera's local-X (which itself is rotated
    # by yaw).
    qw = cy * cp
    qx = cy * sp
    qy = sy * cp
    qz = -sy * sp
    state.rotation = nq.quaternion(qw, qx, qy, qz)
    agent.set_state(state, reset_sensors=True)

    obs = sim.get_sensor_observations()
    rgb = np.asarray(obs.get("color", obs.get("color_sensor")))
    # Habitat returns RGBA (H, W, 4); drop alpha → RGB.
    if rgb.shape[-1] == 4:
        rgb = rgb[..., :3]
    return rgb


def render_panorama_habitat(sim, position_hab: np.ndarray,
                            n_yaws: int = 12, n_elevations: int = 3,
                            elevation_step_rad: float = math.radians(30.0)) -> np.ndarray:
    """Render a 36-view panorama at ``position_hab``.

    Returns a ``(N, H, W, 3)`` uint8 array with N = n_yaws × n_elevations.
    Frames are stacked in elevation-major order: the first n_yaws frames are
    at elevation = -elevation_step_rad (looking down), the next n_yaws at
    0 (horizon), the last n_yaws at +elevation_step_rad (looking up).
    Matches NavGPT-2's view-index convention (12 down, 12 horizon, 12 up).
    """
    views: list[np.ndarray] = []
    # Elevations: [-30°, 0°, +30°] for n_elevations=3 (NavGPT-2 standard)
    if n_elevations == 1:
        elevations = [0.0]
    else:
        half = (n_elevations - 1) / 2.0
        elevations = [(i - half) * elevation_step_rad for i in range(n_elevations)]
    for ele in elevations:
        for yaw_i in range(n_yaws):
            yaw = yaw_i * (2.0 * math.pi / n_yaws)
            views.append(_capture_view(sim, position_hab, yaw, ele))
    return np.stack(views, axis=0)


# ----------------------------------------------------------- feature extraction


def preprocess_view(rgb: np.ndarray, device: str = "cuda",
                    precision: str = "fp16"):
    """RGB (H, W, 3) uint8 → torch tensor (1, 3, 224, 224) on device.

    Resize to 224×224 (EVA-CLIP-g expected input) + ImageNet normalize.
    """
    import torch
    import torch.nn.functional as F

    arr = torch.from_numpy(rgb.astype(np.float32) / 255.0)   # (H, W, 3) in [0, 1]
    arr = arr.permute(2, 0, 1).unsqueeze(0)                  # (1, 3, H, W)
    if arr.shape[-1] != 224 or arr.shape[-2] != 224:
        arr = F.interpolate(arr, size=(224, 224), mode="bilinear",
                            align_corners=False)
    # ImageNet normalization (EVA-CLIP-g convention)
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
    arr = (arr - mean) / std
    arr = arr.to(device)
    if precision == "fp16":
        arr = arr.half()
    return arr


def extract_features_from_views(views: np.ndarray, model=None,
                                device: str = "cuda",
                                precision: str = "fp16") -> np.ndarray:
    """Run EVA-CLIP-g on a (N, H, W, 3) view stack → (N, 257, 1408) features."""
    import torch
    if model is None:
        model = get_eva_clip_g(device=device, precision=precision)

    features: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(views.shape[0]):
            x = preprocess_view(views[i], device=device, precision=precision)
            f = model(x)                              # (1, 257, 1408)
            features.append(f.detach().cpu().float().numpy()[0])
    return np.stack(features, axis=0)                # (N, 257, 1408)


# ----------------------------------------------------------- LMDB cache


class FeatureCache:
    """LMDB-backed cache: (scene_id, position_int) -> (N, 257, 1408) features.

    Position is quantized to ``resolution`` meters (default 0.1 m) so
    callers don't need to pass exact-match floats.
    """

    def __init__(self, lmdb_path: str | Path, resolution_m: float = 0.10,
                 map_size_gb: int = 50) -> None:
        try:
            import lmdb
        except ImportError as e:
            raise ImportError("lmdb required for FeatureCache; pip install lmdb") from e
        self.path = Path(lmdb_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.resolution = resolution_m
        self._env = lmdb.open(
            str(self.path),
            map_size=int(map_size_gb * (1024 ** 3)),
            subdir=True, create=True, readonly=False,
            lock=True, sync=False,
        )

    def _key(self, scene_id: str, position_hab: np.ndarray) -> bytes:
        # Quantize to integer-cell coordinates so near-identical positions hash equal
        qx = int(round(float(position_hab[0]) / self.resolution))
        qy = int(round(float(position_hab[1]) / self.resolution))
        qz = int(round(float(position_hab[2]) / self.resolution))
        raw = f"{scene_id}:{qx}:{qy}:{qz}".encode("utf-8")
        # Short stable hash so the LMDB key length is bounded
        return hashlib.sha1(raw).digest()

    def get(self, scene_id: str, position_hab: np.ndarray) -> Optional[np.ndarray]:
        with self._env.begin(write=False) as txn:
            value = txn.get(self._key(scene_id, position_hab))
        if value is None:
            return None
        # Stored as raw bytes: 4-byte int N + N*257*1408*4 (float32) bytes
        n = int(np.frombuffer(value[:4], dtype=np.int32)[0])
        feats = np.frombuffer(value[4:], dtype=np.float32).reshape(n, 257, 1408)
        return feats.copy()    # detach from LMDB-owned bytes

    def put(self, scene_id: str, position_hab: np.ndarray,
            features: np.ndarray) -> None:
        assert features.ndim == 3 and features.shape[1:] == (257, 1408), \
            f"expected (N, 257, 1408), got {features.shape}"
        features = features.astype(np.float32, copy=False)
        n_bytes = np.int32(features.shape[0]).tobytes()
        payload = n_bytes + features.tobytes()
        with self._env.begin(write=True) as txn:
            txn.put(self._key(scene_id, position_hab), payload)

    def close(self) -> None:
        self._env.close()


# ----------------------------------------------------------- top-level helper


def extract_features_at_position(
    sim, position_hab: np.ndarray, scene_id: str,
    cache: Optional[FeatureCache] = None,
    n_yaws: int = 12, n_elevations: int = 3,
) -> np.ndarray:
    """End-to-end: render panorama + extract features (with optional caching).

    Returns ``(n_yaws * n_elevations, 257, 1408)`` float32 features.
    Cache hits skip rendering and ViT-g forward.
    """
    if cache is not None:
        cached = cache.get(scene_id, position_hab)
        if cached is not None and cached.shape[0] == n_yaws * n_elevations:
            return cached

    views = render_panorama_habitat(sim, position_hab,
                                    n_yaws=n_yaws, n_elevations=n_elevations)
    features = extract_features_from_views(views)
    if cache is not None:
        cache.put(scene_id, position_hab, features)
    return features


# ----------------------------------------------------------- diagnostic helper


def measure_extraction_latency(sim, position_hab: np.ndarray,
                               n_warmup: int = 1, n_runs: int = 3) -> dict:
    """Time the full pipeline (render + ViT-g forward) at one position.

    Returns a dict with per-component timings. Used by `phase2_eva_check.py`
    to validate the end-to-end timing on real Habitat scenes (as opposed
    to a dummy-tensor benchmark).
    """
    model = get_eva_clip_g()

    for _ in range(n_warmup):
        views = render_panorama_habitat(sim, position_hab)
        _ = extract_features_from_views(views, model=model)

    render_times = []
    extract_times = []
    for _ in range(n_runs):
        t0 = time.monotonic()
        views = render_panorama_habitat(sim, position_hab)
        t1 = time.monotonic()
        _ = extract_features_from_views(views, model=model)
        t2 = time.monotonic()
        render_times.append(t1 - t0)
        extract_times.append(t2 - t1)

    return {
        "render_mean_s": float(np.mean(render_times)),
        "render_std_s": float(np.std(render_times)),
        "extract_mean_s": float(np.mean(extract_times)),
        "extract_std_s": float(np.std(extract_times)),
        "total_mean_s": float(np.mean([r + e for r, e in zip(render_times, extract_times)])),
    }
