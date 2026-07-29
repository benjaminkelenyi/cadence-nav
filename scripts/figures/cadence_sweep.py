"""Cadence ablation figure.

Reads every ``scores_*.json`` under ``results/ablations/`` and renders two
panels: overall SR / SPL / Soft-SPL per cadence, and a per-category SR heatmap
showing how the cadence shifts which categories succeed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


CATEGORIES = ["bed", "chair", "plant", "sofa", "toilet", "tv_monitor"]


def load_scores(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def find_runs(root: Path) -> dict[str, Path]:
    """Look for known result locations and tag each by its cadence label."""
    candidates = {
        "every step (N=1)": root / "scores_cadence1.json",
        "every 2 (N=2)":    root / "scores_cadence2.json",
        "every 3 (N=3)":    root / "scores_cadence3.json",
        "every 5 (N=5)":    root / "scores_cadence5.json",
        "never (N=0)":      root / "scores_cadence0.json",
    }
    return {k: v for k, v in candidates.items() if v.exists()}


def overall_panel(ax, runs: dict[str, dict]) -> None:
    labels = list(runs.keys())
    sr  = [runs[l]["sr"]       for l in labels]
    spl = [runs[l]["spl"]      for l in labels]
    ssp = [runs[l]["soft_spl"] for l in labels]

    x = np.arange(len(labels))
    width = 0.27
    ax.bar(x - width, sr,  width, label="SR",        color="#3a86ff")
    ax.bar(x,         spl, width, label="SPL",       color="#ffbe0b")
    ax.bar(x + width, ssp, width, label="Soft-SPL",  color="#fb5607")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Score")
    ax.set_ylim(0, max(sr + spl + ssp) * 1.25)
    ax.set_title("(a) Overall metrics vs re-detection cadence")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)

    # Annotate SR bars (the headline metric)
    for xi, v in zip(x - width, sr):
        ax.text(xi, v + 0.005, f"{v*100:.1f}", ha="center", fontsize=8)


def per_category_sr(per_episode: list[dict]) -> dict[str, float]:
    """Aggregate per-episode predictions into per-category SR."""
    by_cat: dict[str, list[int]] = {}
    for ep in per_episode:
        cat = ep.get("category", "unknown")
        by_cat.setdefault(cat, []).append(int(ep.get("success", False)))
    return {cat: (sum(v) / len(v) if v else float("nan"))
            for cat, v in by_cat.items()}


def per_category_panel(ax, runs: dict[str, dict]) -> None:
    labels = list(runs.keys())
    matrix = np.zeros((len(CATEGORIES), len(labels)))
    for j, l in enumerate(labels):
        cat_sr = per_category_sr(runs[l].get("per_episode", []))
        for i, cat in enumerate(CATEGORIES):
            matrix[i, j] = cat_sr.get(cat, float("nan"))

    im = ax.imshow(matrix, cmap="viridis", vmin=0, vmax=max(0.7, np.nanmax(matrix)))
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_yticks(range(len(CATEGORIES)))
    ax.set_yticklabels(CATEGORIES)
    ax.set_title("(b) Per-category SR (val_mini, 30 episodes)")
    plt.colorbar(im, ax=ax, label="SR")

    # Annotate cells with the SR value
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            v = matrix[i, j]
            if np.isnan(v):
                txt = "n/a"
                color = "white"
            else:
                txt = f"{v*100:.0f}"
                color = "white" if v < 0.35 else "black"
            ax.text(j, i, txt, ha="center", va="center",
                    fontsize=8, color=color)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path,
                    default=Path(__file__).resolve().parents[2]
                            / "results" / "ablations")
    ap.add_argument("--out", type=Path,
                    default=Path("/tmp/phase5_ablation.png"))
    args = ap.parse_args()
    root = args.root.resolve()

    paths = find_runs(root)
    if not paths:
        print(f"[err] no scores_*.json found in {root}", file=sys.stderr)
        sys.exit(1)

    runs = {label: load_scores(p) for label, p in paths.items()}
    print(f"[ok] loaded {len(runs)} runs: {list(runs.keys())}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5),
                             gridspec_kw={"width_ratios": [1.0, 1.2]})
    overall_panel(axes[0], runs)
    per_category_panel(axes[1], runs)
    fig.suptitle("Re-detection cadence trade-off (val_mini, max_steps=15)",
                 fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(args.out, dpi=140, bbox_inches="tight")
    print(f"[ok] wrote {args.out}")


if __name__ == "__main__":
    main()
