#!/usr/bin/env bash
# Value-map explorer + discriminative grounding stop — variant S8, the paper's
# headline configuration. Needs no NavGPT-2 checkpoint.
#
#   bash configs/valuemap_s8.sh runs/s8 [extra args...]
#
# The stack: a BLIP-2 image-text-matching value map picks the next frontier;
# Grounding DINO proposes the target; SAM refines the box to a mask whose median
# depth back-projects to a metric position; and a CLIP argmax over the six goal
# categories plus distractors commits only when the target *wins*. That last
# gate is the one that matters — every presence-based variant (S1-S7) plateaus
# near 23% SR because a "is a bed visible?" test is passed by any bed-like
# furniture, while "is this more bed than sofa?" rejects the look-alike.
#
# See configs/README.md: these flags are RECONSTRUCTED, not a recorded transcript.
set -euo pipefail

OUT="${1:?usage: $0 <output-dir> [extra args...]}"
shift || true

python scripts/eval_valuemap.py \
    --out "$OUT" \
    --split val \
    --max_episodes 100 \
    --max_steps 20 \
    --n_yaws 12 \
    --scorer blip2_itm \
    --use_detection \
    --object_model IDEA-Research/grounding-dino-base \
    --object_box_thresh 0.40 \
    --object_min_agree_views 2 \
    --itm_stop_thresh 0.30 \
    --verify_box_thresh 0.25 \
    --stop_in_place_m 1.2 \
    --inplace_itm_thresh 0.40 \
    --inplace_require_trust \
    --liberal_approach \
    --max_approaches 6 \
    --use_sam \
    --sam_model facebook/sam-vit-base \
    --standoff_m 0.9 \
    --use_category_gate \
    --catgate_model openai/clip-vit-large-patch14 \
    --catgate_margin 0.30 \
    --early_commit \
    --commit_min_views 3 \
    --commit_merge_eps_m 0.35 \
    "$@"

# Always write per-episode records: the aggregate alone cannot be re-analysed,
# and confidence intervals need the per-episode outcomes.
python scripts/score_geo.py "$OUT/predictions.json" \
    --success_radius 1.0 \
    --out_json "$OUT/scores.json"
