"""Failure-mode decomposition.

Sorts every episode in a ``scores.json`` into one bucket:

  SUCCESS
  NEAR_MISS     DTG <= 2 m, stopped -- close, but committed just off
  STOPPED_FAR   2 m < DTG <= 5 m, stopped -- right region, wrong spot
  WRONG_ROOM    DTG > 5 m, stopped -- wrong part of the scene
  TIMEOUT       never stopped

Writes a console table, a JSON with per-category counts, and a stacked bar chart.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


BUCKETS = ["SUCCESS", "NEAR_MISS", "STOPPED_FAR", "WRONG_ROOM", "TIMEOUT"]
BUCKET_COLORS = {
    "SUCCESS":     "#3a86ff",
    "NEAR_MISS":   "#8338ec",
    "STOPPED_FAR": "#ffbe0b",
    "WRONG_ROOM":  "#fb5607",
    "TIMEOUT":     "#999999",
}


def classify(ep: dict, success_radius: float = 1.0) -> str:
    """Assign one of BUCKETS to an episode based on outcome."""
    dtg = float(ep.get("dist_to_goal", float("inf")))
    stopped = bool(ep.get("stopped", False))
    success = bool(ep.get("success", False))

    if success:
        return "SUCCESS"
    if not stopped:
        return "TIMEOUT"
    # stopped but not within success_radius
    if dtg <= 2.0:
        return "NEAR_MISS"
    if dtg <= 5.0:
        return "STOPPED_FAR"
    return "WRONG_ROOM"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", type=Path, required=True,
                    help="path to scores.json produced by phase4_score_objectnav.py")
    ap.add_argument("--out", type=Path,
                    default=Path("/tmp/phase5_failure_modes.png"))
    ap.add_argument("--out_json", type=Path,
                    default=Path("/tmp/phase5_failure_modes.json"))
    args = ap.parse_args()

    with open(args.scores) as f:
        d = json.load(f)
    eps = d.get("per_episode", [])
    if not eps:
        sys.exit(f"[err] no per_episode in {args.scores}")

    by_cat: dict[str, Counter] = defaultdict(Counter)
    overall = Counter()
    for ep in eps:
        bucket = classify(ep)
        cat = ep.get("category", "unknown")
        by_cat[cat][bucket] += 1
        overall[bucket] += 1

    n = len(eps)
    print(f"loaded {n} episodes from {args.scores}\n")
    print(f"{'bucket':<14} {'N':>6} {'%':>8}")
    for b in BUCKETS:
        c = overall[b]
        print(f"{b:<14} {c:>6d} {100.0 * c / n:>7.2f}%")
    print()

    # Save aggregate JSON
    args.out_json.write_text(json.dumps({
        "n_episodes": n,
        "overall": dict(overall),
        "by_category": {cat: dict(cnt) for cat, cnt in by_cat.items()},
    }, indent=2))
    print(f"[ok] wrote {args.out_json}")

    # Stacked bar per category
    categories = sorted(by_cat.keys())
    fig, ax = plt.subplots(figsize=(9, 5))
    bottom = np.zeros(len(categories))
    for b in BUCKETS:
        heights = np.array([by_cat[c][b] / max(1, sum(by_cat[c].values()))
                            for c in categories])
        ax.bar(categories, heights, bottom=bottom,
               label=b, color=BUCKET_COLORS[b], edgecolor="white", linewidth=0.5)
        # Annotate non-trivial slices
        for i, h in enumerate(heights):
            if h >= 0.08:
                ax.text(i, bottom[i] + h / 2, f"{h*100:.0f}",
                        ha="center", va="center", color="white", fontsize=8)
        bottom += heights

    ax.set_ylabel("Fraction of episodes")
    ax.set_ylim(0, 1)
    ax.set_title(f"Failure-mode decomposition by category ({n} episodes)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.out, dpi=140, bbox_inches="tight")
    print(f"[ok] wrote {args.out}")


if __name__ == "__main__":
    main()
