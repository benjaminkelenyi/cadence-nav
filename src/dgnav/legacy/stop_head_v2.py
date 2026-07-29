"""Larger STOP head: 12 horizon tokens plus spatial features.

Unused -- see :mod:`dgnav.legacy`.

Per sample: ``pano_cls_horizon`` (12, 1408), a ``target_cat`` index, and
``spatial`` = [step index, candidate count, geodesic to spawn, visited count].
"""
from __future__ import annotations

import torch
import torch.nn as nn


N_CATEGORIES = 6


class StopHeadV2(nn.Module):
    """Richer STOP classifier.

    Architecture:
        pano (12*1408=16896)  ──┐
        target_cat (64)       ──┤
        spatial (4)            ──┤   concat → MLP(512) → MLP(128) → 1
                                 │
                                 ▼
                              P(STOP)

    Params: 16896*512 + 64*512 + 4*512 + ... ≈ 8.7M
    """

    def __init__(self,
                 n_views: int = 12,
                 view_dim: int = 1408,
                 n_categories: int = N_CATEGORIES,
                 cat_emb_dim: int = 64,
                 spatial_dim: int = 4,
                 hidden_1: int = 512,
                 hidden_2: int = 128,
                 dropout: float = 0.3):
        super().__init__()
        self.n_views = n_views
        self.view_dim = view_dim
        self.cat_embed = nn.Embedding(n_categories, cat_emb_dim)
        in_dim = n_views * view_dim + cat_emb_dim + spatial_dim
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_1, hidden_2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_2, 1),
        )
        # Optional temperature for post-hoc calibration. Set via fit_temperature().
        self.register_buffer("temperature", torch.tensor(1.0))

    def forward(self, pano_cls_horizon: torch.Tensor,
                target_cat: torch.Tensor,
                spatial: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            pano_cls_horizon: (B, 12, 1408) — CLS tokens of 12 horizon views.
            target_cat:       (B,)         — int64 category indices.
            spatial:          (B, 4)       — float32 spatial features.

        Returns:
            (B,) — STOP logits (apply sigmoid for probability).
        """
        B = pano_cls_horizon.shape[0]
        pano_flat = pano_cls_horizon.view(B, -1)            # (B, 12*1408)
        cat_emb = self.cat_embed(target_cat)                 # (B, cat_emb_dim)
        x = torch.cat([pano_flat, cat_emb, spatial], dim=-1) # (B, in_dim)
        logits = self.net(x).squeeze(-1)                      # (B,)
        return logits / self.temperature                      # apply temperature

    def predict_proba(self, *args, **kwargs) -> torch.Tensor:
        with torch.no_grad():
            return torch.sigmoid(self.forward(*args, **kwargs))


def fit_temperature(model: StopHeadV2, val_loader, device: str) -> float:
    """Fit a single temperature parameter on a held-out val set via LBFGS.

    This shifts the prediction distribution to be better calibrated
    (closer to actual class frequencies in [0, 1]).
    """
    import torch.nn.functional as F
    # Collect all val logits + targets
    all_logits, all_targets = [], []
    model.eval()
    with torch.no_grad():
        for pano, cat, spatial, label in val_loader:
            pano = pano.to(device)
            cat = cat.to(device)
            spatial = spatial.to(device)
            # Run with temperature=1.0 to get raw logits
            saved_T = model.temperature.clone()
            model.temperature.fill_(1.0)
            logits = model(pano, cat, spatial)
            model.temperature.copy_(saved_T)
            all_logits.append(logits.detach().cpu())
            all_targets.append(label)
    all_logits = torch.cat(all_logits)
    all_targets = torch.cat(all_targets)

    T = torch.nn.Parameter(torch.tensor(1.5))
    opt = torch.optim.LBFGS([T], lr=0.1, max_iter=50)
    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(
            all_logits / T, all_targets)
        loss.backward()
        return loss
    opt.step(closure)
    model.temperature.fill_(float(T.detach().clamp(min=0.1, max=10.0)))
    return float(model.temperature)
