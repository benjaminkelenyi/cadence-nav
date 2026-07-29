"""Generate the two new paper figures: the architecture diagram and the
stop-precision derivation chart. Pure matplotlib (no GPU, no habitat)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
from pathlib import Path

import os

# Output directory: $DGNAV_FIGURE_DIR, else <repo>/assets. Never default to
# writing into a paper directory that only existed on the author's machine.
OUT = Path(os.environ.get(
    "DGNAV_FIGURE_DIR",
    Path(__file__).resolve().parents[2] / "assets"))
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- architecture
def box(ax, x, y, w, h, text, fc, ec="#333333", fs=9, tc="#111111", lw=1.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                fc=fc, ec=ec, lw=lw, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color=tc, zorder=3, wrap=True)

def arrow(ax, p, q, color="#444444", lw=1.6, style="-|>"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=14,
                                 lw=lw, color=color, zorder=1,
                                 shrinkA=2, shrinkB=2))

def architecture():
    fig, ax = plt.subplots(figsize=(13, 5.0))
    ax.set_xlim(0, 13); ax.set_ylim(0, 5); ax.axis("off")

    GREY = "#e8e8e8"; BLUE = "#cfe2f3"; GREEN = "#d9ead3"; FAINT = "#f3f3f3"

    # group bands
    ax.text(2.1, 4.82, "SHARED SUBSTRATE", ha="center", fontsize=10, weight="bold", color="#666")
    ax.text(6.5, 4.82, "EXPLORER  (where to look)", ha="center", fontsize=10, weight="bold", color="#1c4587")
    ax.text(10.8, 4.82, "GROUNDING + STOP  (commit?)", ha="center", fontsize=10, weight="bold", color="#38761d")

    # substrate (grey)
    box(ax, 0.3, 3.3, 3.5, 0.7, "Habitat RGB-D + pose", GREY)
    box(ax, 0.3, 2.4, 3.5, 0.7, "Occupancy grid (0.1 m)\nYamauchi frontiers", GREY)
    box(ax, 0.3, 1.5, 3.5, 0.7, "DBSCAN clusters\n$\\rightarrow$ frontier candidates", GREY)
    box(ax, 0.3, 0.6, 3.5, 0.7, "navmesh teleport\nbetween candidates", GREY)
    arrow(ax, (2.05, 3.3), (2.05, 3.1)); arrow(ax, (2.05, 2.4), (2.05, 2.2))
    arrow(ax, (2.05, 1.5), (2.05, 1.3))

    # explorer (blue)
    box(ax, 4.6, 2.7, 3.8, 0.8, "multi-yaw panorama\n@ current pose", BLUE)
    box(ax, 4.6, 1.7, 3.8, 0.8, "BLIP-2 ITM score per view\n$\\rightarrow$ paint top-down VALUE MAP", BLUE)
    box(ax, 4.6, 0.7, 3.8, 0.8, "argmax: highest-value frontier", BLUE, ec="#1c4587", lw=2.0)
    arrow(ax, (6.5, 2.7), (6.5, 2.5)); arrow(ax, (6.5, 1.7), (6.5, 1.5))

    # candidates feed explorer + teleport
    arrow(ax, (3.8, 1.85), (4.6, 1.1), color="#888")   # candidates -> argmax
    arrow(ax, (6.5, 0.7), (2.05, 0.95), color="#1c4587")  # chosen frontier -> teleport (control loop)
    ax.text(4.3, 0.32, "move toward highest-value frontier (control loop)",
            ha="center", fontsize=7.5, color="#1c4587", style="italic")

    # grounding stack (green)
    box(ax, 9.0, 3.2, 3.7, 0.7, "GroundingDINO\nopen-vocab detection", GREEN)
    box(ax, 9.0, 2.3, 3.7, 0.7, "SAM mask $\\rightarrow$ median-depth\nprecise 3D localization", GREEN)
    box(ax, 9.0, 1.4, 3.7, 0.7, "multi-view 3D aggregation", GREEN)
    box(ax, 9.0, 0.45, 3.7, 0.75, "CLIP argmax category gate\n$\\wedge$ proximity $\\Rightarrow$ STOP",
        GREEN, ec="#38761d", lw=2.2, fs=9)
    arrow(ax, (10.85, 3.2), (10.85, 3.0)); arrow(ax, (10.85, 2.3), (10.85, 2.1))
    arrow(ax, (10.85, 1.4), (10.85, 1.2))
    # panorama feeds grounding too
    arrow(ax, (8.4, 2.9), (9.0, 3.5), color="#888")

    # faint replaced NavGPT-2
    box(ax, 4.6, 4.15, 3.8, 0.5, "frozen NavGPT-2 policy  (prior baseline — replaced)",
        FAINT, ec="#bbbbbb", fs=8, tc="#999999", lw=1.0)

    fig.tight_layout()
    fig.savefig(OUT / "fig_architecture.png", dpi=200, bbox_inches="tight")
    print("wrote fig_architecture.png")

# ---------------------------------------------------------------- derivation
def derivation():
    steps = ["S1\nverify", "S2\nin-place", "S3\nbox-ITM", "S4\n+trust",
             "S5\nSAM loc.", "S6\npersist.", "S7\nroute", "S8\nargmax gate"]
    sr  = [17.4, 20.1, 22.9, 19.4, 23.6, 22.2, 23.7, 33.3]
    osr = [90.3, 63.0, 60.0, 83.0, 67.0, 80.0, 75.0, 93.8]
    x = np.arange(len(steps))
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    ax.plot(x, osr, "o--", color="#999999", lw=1.8, label="OSR (oracle reach)")
    ax.plot(x, sr, "o-", color="#1c4587", lw=2.4, label="SR (success)")
    ax.axhspan(16, 24, color="#fde9e9", zorder=0)
    ax.text(2.6, 25.4, "presence-gate plateau", color="#b00", fontsize=9)
    ax.annotate("discriminative\nargmax gate", xy=(7, 33.3), xytext=(5.0, 40),
                fontsize=9, color="#1c4587",
                arrowprops=dict(arrowstyle="-|>", color="#1c4587"))
    ax.set_xticks(x); ax.set_xticklabels(steps, fontsize=8)
    ax.set_ylabel("Rate (%)"); ax.set_ylim(10, 100)
    ax.legend(loc="center right", fontsize=9, frameon=False)
    ax.set_title("Stop-precision derivation: reach stays high, success moves only at S8",
                 fontsize=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_derivation.png", dpi=200, bbox_inches="tight")
    print("wrote fig_derivation.png")

if __name__ == "__main__":
    architecture()
    derivation()
