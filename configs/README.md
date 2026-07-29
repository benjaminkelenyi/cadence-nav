# Operating points

These are runnable shell scripts rather than YAML, on purpose. Both evaluation
entry points are pure `argparse` — nothing in the codebase reads a config file —
so a YAML here would be documentation that silently drifts from what the scripts
actually accept. A shell script cannot drift: if a flag is renamed, the script
fails loudly.

Every script honours the same environment variables and forwards any extra
arguments, so you can override a single knob without editing the file:

```bash
export HM3D_ROOT=/data/HM3D
export OBJECTNAV_ROOT=/data/HM3D/objectnav_hm3d_v2
export NAVGPT2_ROOT=/opt/NavGPT-2          # frozen-policy pipeline only

bash configs/valuemap_s8.sh runs/s8 --split val          # override the split
```

Run `python -m dgnav.paths` to see how the roots resolve on your machine.

## ⚠️ Provenance of the values

The **cadence** operating point (`navgpt2_cadence3.sh`) is verified: its flags
reproduce the numbers in `results/ablations/scores_cadence3.json`, which
`scripts/stats.py` reads directly.

The **stop-ladder** flag sets (`valuemap_s8.sh`, `stop_ladder.sh`) are
**reconstructed** from the flag semantics in `scripts/eval_valuemap.py` and the
description of variants S1–S8 in the paper. The original invocations were run
interactively and were never recorded, so treat these as the best available
reconstruction rather than a transcript, and expect to re-verify the numbers
before quoting them. The same caveat is why `scripts/score_geo.py` now refuses
to stay quiet about `--out_json`.
