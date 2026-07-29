#!/usr/bin/env bash
# Sweep the frontier re-detection cadence, which is the paper's central claim.
#
#   bash configs/cadence_sweep.sh runs/sweep [max_steps] [split]
#
# Defaults to max_steps=15 on the full val split. The paper's published sweep was
# run on val_mini (30 episodes, 2 scenes), which is far too small to separate the
# cadence values: on that data every pairwise McNemar test returns p = 1.0, and
# the whole N=1-vs-N=3 success-rate difference is a single episode. Run
# `python scripts/stats.py` to see this for yourself.
#
# So prefer --split val, and sweep max_steps as well: the cadence benefit is a
# tight-budget effect, and N = 1 catches up with N = 3 once given more steps.
set -euo pipefail

OUT="${1:?usage: $0 <output-dir> [max_steps] [split]}"
MAX_STEPS="${2:-15}"
SPLIT="${3:-val}"

: "${NAVGPT2_ROOT:?set NAVGPT2_ROOT to your NavGPT-2 checkout}"
CKPT="${NAVGPT2_ROOT}/datasets/R2R/trained_models/best_val_unseen_xl"
QFORMER="${NAVGPT2_ROOT}/map_nav_src/models/lavis/output/NavGPT-InstructBLIP-FlanT5XL.pth"

for N in 1 2 3 5; do
    run="${OUT}/steps${MAX_STEPS}_cadence${N}"
    echo "=== cadence N = ${N}, max_steps = ${MAX_STEPS}, split = ${SPLIT}"
    python scripts/eval_navgpt2.py \
        --out "$run" --split "$SPLIT" --max_episodes 100 \
        --max_steps "$MAX_STEPS" --redetect_every "$N" \
        --ckpt "$CKPT" --qformer_ckpt "$QFORMER"
    python scripts/score_objectnav.py \
        --predictions "$run/predictions.json" --split "$SPLIT" \
        --out_json "$run/scores.json" --out_csv "$run/scores.csv"
done

# N = 0: sweep once at spawn, then never re-detect.
run="${OUT}/steps${MAX_STEPS}_cadence0"
echo "=== cadence N = 0 (never re-detect), max_steps = ${MAX_STEPS}"
python scripts/eval_navgpt2.py \
    --out "$run" --split "$SPLIT" --max_episodes 100 \
    --max_steps "$MAX_STEPS" --no_redetect \
    --ckpt "$CKPT" --qformer_ckpt "$QFORMER"
python scripts/score_objectnav.py \
    --predictions "$run/predictions.json" --split "$SPLIT" \
    --out_json "$run/scores.json" --out_csv "$run/scores.csv"

echo
echo "Each predictions.json records total_elapsed_s and per-episode"
echo "rollout_elapsed_s, so this sweep also yields the per-cadence wall-clock."
