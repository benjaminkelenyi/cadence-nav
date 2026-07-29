"""Professional architecture diagram: dynamic-graph substrate feeding two policy
heads (frozen NavGPT-2 baseline; value-map + discriminative-grounding stop).
Clean, no legend collision, explicit unclipped control loop."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

import os

# Output path: $DGNAV_FIGURE_DIR/fig_architecture.png, else <repo>/assets/.
_OUT_DIR = Path(os.environ.get(
    "DGNAV_FIGURE_DIR",
    Path(__file__).resolve().parents[2] / "assets"))
_OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT = _OUT_DIR / "fig_architecture.png"

SUB  = "#eef1f5"; SUB_E  = "#7d8ea6"
BASE = "#e9e2f4"; BASE_E = "#7a5ea8"
OURS = "#dcebd8"; OURS_E = "#4e8a3f"
ACT  = "#fbe6cf"; ACT_E  = "#c07d1f"
LOOP = "#b0382f"
TXT  = "#161616"
plt.rcParams.update({"font.family": "DejaVu Sans"})

fig, ax = plt.subplots(figsize=(13.4, 6.4))
ax.set_xlim(0, 13.4); ax.set_ylim(0, 6.5); ax.axis("off")

def box(x, y, w, h, text, fc, ec, fs=10, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=fc, ec=ec, lw=1.7, zorder=4))
    ax.text(x+w/2, y+h/2, text, ha="center", va="center", fontsize=fs, color=TXT,
            zorder=5, weight=("bold" if bold else "normal"))

def panel(x, y, w, h, label, ec, lc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.08",
                                fc="none", ec=ec, lw=1.5, ls=(0,(6,3)), zorder=1))
    ax.text(x+0.15, y+h+0.16, label, ha="left", va="center", fontsize=10.5,
            color=lc, weight="bold", zorder=6)

def arrow(p, q, color=TXT, lw=2.0, style="-|>", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=16, lw=lw,
                                 color=color, zorder=3, shrinkA=3, shrinkB=3,
                                 connectionstyle=(f"arc3,rad={rad}" if rad else "arc3,rad=0")))

# ===== substrate (top) =====
panel(0.30, 4.05, 12.8, 1.7, "Dynamic-graph substrate  (online topology from on-board sensors)", SUB_E, "#3f5168")
box(0.55, 4.35, 2.25, 1.05, "Habitat-Sim\nRGB-D + pose", SUB, SUB_E)
box(3.15, 4.35, 2.55, 1.05, "occupancy map\nYamauchi frontiers\nDBSCAN clusters", SUB, SUB_E, fs=9.5)
box(6.05, 4.35, 2.55, 1.05, "candidate viewpoints\n+ live EVA-CLIP-g\nfeatures", SUB, SUB_E, fs=9.5)
box(8.95, 4.35, 1.95, 1.05, "dynamic graph\n$G_t=(V_t,E_t)$", SUB, SUB_E, bold=True)
box(11.25, 4.35, 1.55, 1.05, "navmesh\nteleport", ACT, ACT_E, bold=True)
for a, b in [((2.80,4.875),(3.15,4.875)),((5.70,4.875),(6.05,4.875)),
             ((8.60,4.875),(8.95,4.875)),((10.90,4.875),(11.25,4.875))]:
    arrow(a, b, color=SUB_E, lw=1.8)
ax.text(5.7, 4.16, "full perception sweep every $N{=}3$ steps", ha="center",
        fontsize=8.6, color="#3f5168", style="italic")

# ===== graph feeds the two heads =====
arrow((9.92, 4.35), (9.92, 3.62), color=TXT, lw=2.2)
ax.text(10.06, 3.97, "candidates + features", fontsize=8.6, color=TXT, va="center", ha="left")
# distributor down to both heads
arrow((9.92, 3.55), (3.45, 3.30), color="#5a4382", lw=1.8, rad=0.16)
arrow((9.92, 3.55), (9.85, 3.18), color="#3c6b30", lw=1.8)

# ===== baseline head (bottom-left) =====
panel(0.30, 0.55, 6.05, 2.55, "Baseline policy", BASE_E, "#5a4382")
box(0.60, 2.05, 5.45, 0.8, "Frozen NavGPT-2  (used verbatim, no retraining)", BASE, BASE_E, bold=True)
box(0.60, 0.80, 1.70, 0.95, "Q-Former", BASE, BASE_E, fs=9.5)
box(2.50, 0.80, 1.70, 0.95, "FlanT5-XL\n(frozen LLM)", BASE, BASE_E, fs=9.5)
box(4.40, 0.80, 1.65, 0.95, "DUET cross-\nattention", BASE, BASE_E, fs=9.5)
for cx in (1.45, 3.35, 5.225):
    arrow((cx, 2.05), (cx, 1.75), color=BASE_E, lw=1.5)

# ===== ours head (bottom-right) =====
panel(6.75, 0.55, 6.35, 2.55, "This work: value-map explorer + discriminative grounding stop", OURS_E, "#3c6b30")
box(7.05, 2.05, 5.75, 0.8, "BLIP-2 image-text VALUE MAP  $\\rightarrow$  argmax frontier", OURS, OURS_E, bold=True)
box(7.05, 0.80, 1.75, 0.95, "GroundingDINO\ndetect target", OURS, OURS_E, fs=9)
box(9.00, 0.80, 1.70, 0.95, "SAM mask\n$\\rightarrow$ precise 3D", OURS, OURS_E, fs=9)
box(10.90, 0.80, 1.90, 0.95, "CLIP argmax gate\n$\\wedge$ proximity\n$\\Rightarrow$ STOP", OURS, OURS_E, fs=9, bold=True)
arrow((7.925, 2.05), (7.925, 1.75), color=OURS_E, lw=1.5)
arrow((8.80, 1.275), (9.00, 1.275), color=OURS_E, lw=1.5)
arrow((10.70, 1.275), (10.90, 1.275), color=OURS_E, lw=1.5)

# ===== control loop: heads -> action -> teleport -> back to RGB-D =====
# action out of both heads to a merge rail on the far right, then up to teleport
ax.add_patch(FancyArrowPatch((6.35, 1.45), (13.18, 1.45), arrowstyle="-", lw=1.8,
                             color=ACT_E, zorder=2))
arrow((3.2, 0.80), (3.2, 0.40), color=ACT_E, lw=1.4, style="-")   # base head down stub
ax.add_patch(FancyArrowPatch((3.2, 0.40), (13.18, 0.40), arrowstyle="-", lw=1.4, color=ACT_E, zorder=2))
ax.add_patch(FancyArrowPatch((13.18, 0.40), (13.18, 1.45), arrowstyle="-", lw=1.4, color=ACT_E, zorder=2))
arrow((13.18, 1.45), (13.18, 4.35), color=ACT_E, lw=2.0)          # up to teleport
ax.text(13.05, 2.9, "selected action", fontsize=8.6, color=ACT_E, rotation=90, va="center", ha="center")
# teleport -> back to RGB-D (per-step loop, clean arc over the top)
arrow((11.6, 5.40), (1.65, 5.40), color=LOOP, lw=2.0, rad=-0.14)
ax.text(6.6, 6.02, "agent teleports to the selected viewpoint, then re-perceives at the new pose",
        fontsize=8.8, color=LOOP, ha="center", style="italic")

fig.savefig(OUT, dpi=210, bbox_inches="tight", facecolor="white")
print("wrote", OUT)
