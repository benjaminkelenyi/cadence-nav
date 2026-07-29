"""MLP predicting P(STOP) from a pooled panorama feature and goal category.

Unused -- see :mod:`dgnav.legacy`. Inputs are the mean-pooled 36-view CLS
feature, a learned category embedding, and optionally the step index.
"""
from __future__ import annotations

import torch
import torch.nn as nn


N_CATEGORIES = 6   # chair, bed, plant, toilet, tv_monitor, sofa


class StopHead(nn.Module):
    """Maps (pooled panorama feature, target category) to a STOP probability.

    Concatenates the 1408-d panorama feature with a 64-d category embedding, then
    three linear layers down to a sigmoid. About 393 K parameters.
    """

    def __init__(self, pano_dim: int = 1408, n_categories: int = N_CATEGORIES,
                 cat_emb_dim: int = 64, hidden_1: int = 256,
                 hidden_2: int = 64, dropout: float = 0.2):
        super().__init__()
        self.cat_embed = nn.Embedding(n_categories, cat_emb_dim)
        self.net = nn.Sequential(
            nn.Linear(pano_dim + cat_emb_dim, hidden_1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_1, hidden_2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_2, 1),
        )

    def forward(self, pano_cls_mean: torch.Tensor,
                target_cat: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            pano_cls_mean: (B, 1408) — mean of 36 CLS tokens per panorama.
            target_cat:    (B,)     — int64 category indices [0, 5].

        Returns:
            (B,) — STOP logits (apply sigmoid for probability).
        """
        cat_emb = self.cat_embed(target_cat)            # (B, cat_emb_dim)
        x = torch.cat([pano_cls_mean, cat_emb], dim=-1)  # (B, 1408+64)
        return self.net(x).squeeze(-1)                    # (B,)

    def predict_proba(self, pano_cls_mean: torch.Tensor,
                       target_cat: torch.Tensor) -> torch.Tensor:
        """Inference helper that returns probabilities, not logits."""
        with torch.no_grad():
            return torch.sigmoid(self.forward(pano_cls_mean, target_cat))
