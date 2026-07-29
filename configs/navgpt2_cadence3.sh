#!/usr/bin/env bash
# Frozen NavGPT-2 over the dynamic graph at re-detection cadence N = 3.
#
#   bash configs/navgpt2_cadence3.sh runs/cadence3 [extra args...]
#
# This is the paper's main frozen-policy operating point. The released NavGPT-2
# R2R checkpoint is used verbatim — no parameter is retrained — and the only
# thing that changes is where its candidate viewpoints come from: live frontier
# detection instead of the pre-built Matterport3D connectivity graph.
#
# --redetect_every is the cadence N. Set it to 1 for the naive per-step sweep or
# pass --no_redetect for the N = 0 ablation. Sweeping it is the point of the
# paper; see the README section "The cadence flag".
#
# Requires NAVGPT2_ROOT to point at a NavGPT-2 checkout with the two released
# checkpoints in place, and patches/navgpt2_objectnav.patch applied only if you
# also want the LoRA / DAgger extras (the results below need neither).
set -euo pipefail

OUT="${1:?usage: $0 <output-dir> [extra args...]}"
shift || true

: "${NAVGPT2_ROOT:?set NAVGPT2_ROOT to your NavGPT-2 checkout}"
CKPT="${NAVGPT2_ROOT}/datasets/R2R/trained_models/best_val_unseen_xl"
QFORMER="${NAVGPT2_ROOT}/map_nav_src/models/lavis/output/NavGPT-InstructBLIP-FlanT5XL.pth"

python scripts/eval_navgpt2.py \
    --out "$OUT" \
    --split val \
    --max_episodes 100 \
    --max_steps 15 \
    --redetect_every 3 \
    --ckpt "$CKPT" \
    --qformer_ckpt "$QFORMER" \
    "$@"

python scripts/score_objectnav.py \
    --predictions "$OUT/predictions.json" \
    --split val \
    --success_radius 1.0 \
    --out_json "$OUT/scores.json" \
    --out_csv "$OUT/scores.csv"
