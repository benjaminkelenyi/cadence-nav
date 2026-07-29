"""Occupancy-grid rendering helpers."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from dgnav.frontier_detector import FrontierDetector


def save_png(arr: np.ndarray, path: Path) -> None:
    """Save a 2D / RGB array as a standalone PNG at a sensible display size.

    Uses a fixed 8x8-inch figure regardless of underlying grid resolution
    so that small grids (e.g. 100x100 cells) still render at full visible
    size rather than as a thumbnail. dpi=130 → ~1040x1040 px output.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(arr, interpolation="nearest", origin="lower")
    ax.set_xlabel("x (cells, col)")
    ax.set_ylabel("y (cells, row)")
    fig.tight_layout()
    fig.savefig(str(path), dpi=130, bbox_inches="tight")
    plt.close(fig)


def save_summary_panel(
    det: FrontierDetector,
    frontiers: np.ndarray,
    candidates: list[tuple[float, float, int]],
    cam_xys: np.ndarray,
    out_path: Path,
    title: str = "Frontier detection",
) -> None:
    """Combined 3-panel figure: occupancy / frontiers / candidates+trajectory."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panel_occ = det.render_colorized()
    panel_frontiers = det.render_colorized(frontiers=frontiers)
    panel_cands = det.render_colorized(frontiers=frontiers, candidates=candidates)

    fig, axes = plt.subplots(1, 3, figsize=(15, 6))
    for ax, img, panel_title in zip(
        axes,
        [panel_occ, panel_frontiers, panel_cands],
        ["occupancy (gray=unknown, white=free, black=occupied)",
         "+ frontiers (magenta)",
         "+ cluster centroids (green +)"]
    ):
        ax.imshow(img, origin="lower", interpolation="nearest")
        ax.set_title(panel_title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])

    # Overlay camera trajectory on the third panel (z-up coords now)
    cam_cells = np.array(
        [det.world_to_cell(x, y) for x, y in cam_xys]
    )
    axes[2].plot(cam_cells[:, 1], cam_cells[:, 0],
                 color="cyan", linewidth=1.0, alpha=0.7,
                 label="camera trajectory")
    axes[2].scatter([cam_cells[0, 1]], [cam_cells[0, 0]],
                    color="cyan", s=60, marker="*",
                    edgecolor="black", linewidth=1.0, label="start")
    axes[2].scatter([cam_cells[-1, 1]], [cam_cells[-1, 0]],
                    color="orange", s=60, marker="X",
                    edgecolor="black", linewidth=1.0, label="end")
    axes[2].legend(loc="upper right", fontsize=8, framealpha=0.9)

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=130, bbox_inches="tight")
    plt.close(fig)
