# cadence-nav

**Running a frozen Vision-and-Language Navigation policy on an unmapped scene, by
replacing its pre-built graph with live frontier detection.**

[![Paper](https://img.shields.io/badge/paper-ICSTCC%202026-b31b1b.svg)](https://benjaminkelenyi.github.io/cadence-nav/)
[![Project page](https://img.shields.io/badge/project-page-blue.svg)](https://benjaminkelenyi.github.io/cadence-nav/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](pyproject.toml)

Code for *"Cadence-Aware Frontier Re-Detection for Zero-Shot Object-Goal
Navigation with a Frozen Vision-Language Policy"*, ICSTCC 2026.

---

## The problem

Graph-based VLN agents — DUET, NavGPT, NavGPT-2 — navigate a **pre-built
connectivity graph** of Matterport3D panorama locations. That graph is handed to
them by the simulator. It is also the reason they cannot be dropped into an
unmapped environment: there is no graph to walk.

This repository is the adapter that removes that dependency. It builds the
topology online from depth — Yamauchi frontiers, DBSCAN candidate clustering,
live EVA-CLIP-g features — and hands the policy the *exact* observation dict it
already expects. The released NavGPT-2 checkpoint runs on HM3D ObjectNav scenes
with **no retraining and no parameter changes**.

![Architecture](assets/fig_architecture.png)

Once the graph is frontier-driven, a question appears that could not be asked
before: **how often should you re-detect?** That turns out to be a real
hyperparameter — `redetect_every_n_steps` — and this repo is also the study of it.

---

## What is in here

Two pipelines share one substrate. They are independent, and the second needs no
NavGPT-2 checkpoint at all.

| | Explorer | Stop decision | Entry point | Needs NavGPT-2? |
|---|---|---|---|---|
| **A** | frozen NavGPT-2 policy over the dynamic graph | the policy's own STOP token | `scripts/eval_navgpt2.py` | **yes** |
| **B** | BLIP-2 value map over the same frontier candidates | Grounding DINO → SAM → CLIP argmax | `scripts/eval_valuemap.py` | **no** |

Pipeline **A** is the paper's central claim: cross-benchmark policy transfer
through an adapter. Pipeline **B** is the follow-up that the failure analysis
pointed at — exploration was already reaching the goal region, so the stop
decision was the binding constraint.

---

## Results

On HM3D ObjectNav-v2 validation, everything on a single RTX 3080 (10 GB).

| Configuration | Eval | SR | 95% CI | SPL |
|---|---|---|---|---|
| Frozen NavGPT-2, cadence *N* = 3 | 364 ep, 13 scenes | **22.25%** | [17.3, 26.9] | 6.97 |
| Frozen NavGPT-2, cadence *N* = 3 | 30 ep, val_mini | 26.67% | [14.2, 44.4] | 9.70 |
| Value map + discriminative stop | 144 ep | 33.3% | [26.2, 41.4] | 2.4 |

Intervals are Wilson for the episode-level rows and a **scene-level cluster
bootstrap** for the 364-episode row, because episodes within a scene are strongly
correlated and an episode-level interval would be too narrow. Reproduce all of
them from the shipped data, with no GPU and no dataset:

```bash
python scripts/stats.py
```

Per-category success on the 364-episode run ranges from **36.4% (bed)** to
**4.5% (toilet)**; per-*scene* success ranges from **3.6% to 35.7%**. That
between-scene spread is the single largest source of variance in the whole study,
and it matters for reading the cadence result below.

### An honest note on the cadence claim

The paper's cadence sweep ran on val_mini: **30 episodes over 2 scenes**. That is
too small to separate the cadence values, and `scripts/stats.py` says so
explicitly:

- The success-rate difference between *N* = 1 and *N* = 3 is **one episode**
  (7/30 vs 8/30). Nine episodes flip; four are lost and five are gained.
- **Every pairwise McNemar exact test returns p = 1.000.**
- The paired SPL difference is +2.62 pp with a 95% CI of **[−4.61, +9.88]** —
  it crosses zero.

What the sweep *does* establish is different and still useful: success rate is
**insensitive** to *N* across a 5× range while perception cost falls
monotonically, so the cheap end of that range is free. If you want a
statistically resolved cadence effect, run `configs/cadence_sweep.sh` on the full
val split — see [The cadence flag](#the-cadence-flag) for why the step budget
matters too.

---

## Install

**1. Habitat-Sim** is not on PyPI and must come from conda:

```bash
conda create -n cadence-nav python=3.9 -y && conda activate cadence-nav
conda install habitat-sim=0.3.3 headless -c conda-forge -c aihabitat -y
```

**2. This package:**

```bash
git clone https://github.com/benjaminkelenyi/cadence-nav
cd cadence-nav
pip install -e ".[perception,figures]"
```

**3. Data.** HM3D scenes and HM3D ObjectNav v2 episodes, from the
[Matterport/HM3D](https://aihabitat.org/datasets/hm3d/) and
[Habitat challenge](https://github.com/facebookresearch/habitat-challenge) pages
(HM3D needs a signed academic licence). Point the environment at them:

```bash
export HM3D_ROOT=/data/HM3D                              # <scene-id>/<hash>.basis.glb + .navmesh
export OBJECTNAV_ROOT=/data/HM3D/objectnav_hm3d_v2       # <split>/content/<hash>.json.gz
python -m dgnav.paths                                    # check what resolved
```

**4. NavGPT-2 — only for pipeline A.** Clone
[NavGPT-2](https://github.com/GengzeZhou/NavGPT-2), fetch its two released
checkpoints with its own `download.py`, and set `export NAVGPT2_ROOT=/opt/NavGPT-2`.
Pipeline B never touches this.

> No patch to NavGPT-2 is needed to reproduce any published result — the adapter
> is genuinely drop-in. `patches/navgpt2_objectnav.patch` adds a LoRA fine-tune
> path and an ObjectNav DAgger teacher, which are exploratory extras that appear
> nowhere in the paper. Apply it only if you want those.

---

## Quickstart

The fastest thing to run, because it needs no NavGPT-2 checkpoint:

```bash
bash configs/valuemap_s8.sh runs/s8
```

That evaluates the value-map explorer with the discriminative stop and writes
`runs/s8/predictions.json` plus `runs/s8/scores.json` (aggregate **and**
per-episode records). For the frozen-policy pipeline:

```bash
bash configs/navgpt2_cadence3.sh runs/cadence3
```

Every operating point lives in [`configs/`](configs/README.md) as a runnable shell
script rather than a YAML, because nothing in the codebase reads a config file and
a YAML would silently drift from the flags the scripts actually accept.

---

## Using the adapter with your own policy

This is the reusable part. `DynamicGraphEnvBatch` is a drop-in replacement for
NavGPT-2's `R2RNavBatch`, and the contract it satisfies is **DUET's** observation
contract — shared by DUET, NavGPT-2, and other graph-based VLN policies. If your
policy consumes this dict, the adapter works for it unchanged.

Per agent, per step:

```python
{
  'instr_id':   str,
  'scan':       str,                 # scene id
  'viewpoint':  str,                 # current node id, e.g. "hm3d_s3_c1"
  'viewIndex':  int,                 # 0..35 panorama index
  'position':   (x, y, z),           # world coordinates
  'heading':    float,               # radians
  'elevation':  float,               # radians
  'feature':    np.ndarray(36, 257, 1408),   # EVA-CLIP-g panorama, float32
  'candidate':  [candidate_dict, ...],
  'instruction': str,                # "find <category>" for ObjectNav
  ...
}
```

and each candidate:

```python
{
  'viewpointId':          str,       # minted live as "hm3d_s{step}_c{cluster}"
  'pointId':              int,       # which of the 36 views looks at it
  'position':             (x, y, z),
  'heading':              float,     # relative to the current view
  'elevation':            float,
  'normalized_heading':   float,     # absolute
  'normalized_elevation': float,
  'distance':             float,     # graph edge cost
  'feature':              np.ndarray(257, 1408),
}
```

The `(36, 257, 1408)` tensor is bit-compatible with NavGPT-2's released MP3D
feature cache, so the Q-Former sees exactly the input distribution it was trained
on. Nothing about the policy needs to know the graph is being invented as it goes.

To swap the policy, subclass or instantiate `DynamicGraphEnvBatch` and drive it
from your own agent loop:

```python
from dgnav.dynamic_graph_env import DynamicGraphEnvBatch
from dgnav.frontier_detector import FrontierConfig

env = DynamicGraphEnvBatch(
    scenes=["00810-CrMo8WxCyVb"],
    frontier_config=FrontierConfig(resolution=0.10, dbscan_eps=0.4,
                                   dbscan_min_samples=4, max_candidates=12),
    redetect_every_n_steps=3,
)
obs = env.reset()
while not done:
    action = my_policy(obs)          # index into obs[i]['candidate'], or 0 for STOP
    obs = env.step(action)
```

`scripts/eval_navgpt2.py` is a worked example of exactly this against an
unmodified `GMapNavAgent`.

---

## The cadence flag

`redetect_every_n_steps` is the paper's subject. Its whole logic:

```python
if is_first_call:   sweep = True                     # reset() always sweeps
elif n <= 0:        sweep = False                    # N = 0: never re-detect
else:               sweep = (step_idx % n == 0)      # N > 0: every N steps
```

On a sweep step the agent renders a 12-yaw panorama, integrates depth into the
occupancy grid, re-clusters frontier cells, and extracts features. On a non-sweep
step it reuses the existing candidate set, recomputing relative angles for the new
pose and deduplicating against visited nodes, but discovers no new frontiers.

The two extremes are the obvious choices and neither is best: *N* = 1 pays full
perception cost every step, *N* = 0 never finds a frontier the spawn pose could
not see. Sweep it yourself:

```bash
bash configs/cadence_sweep.sh runs/sweep 15 val      # N in {0,1,2,3,5}
bash configs/cadence_sweep.sh runs/sweep 25 val      # and at a larger step budget
```

Sweep the step budget as well, because the cadence benefit is **budget-dependent**:
at `max_steps` 15 the *N* = 3 configuration reaches 26.67% while *N* = 1 reaches
23.33%, but give *N* = 1 `max_steps` 25 and it reaches 26.67% too. Whatever the
cadence buys, it buys by not spending step budget on redundant re-perception —
so the effect should shrink as the budget grows. Testing that is the most useful
experiment left in this repo.

---

## Reproducing the paper

```bash
python scripts/stats.py                              # all confidence intervals + tests
python scripts/figures/cadence_sweep.py              # the cadence figure
python scripts/figures/failure_modes.py --scores results/ablations/scores_val_full.json
python scripts/figures/paper_tables.py               # LaTeX tables
python scripts/figures/architecture.py               # architecture diagram
```

Figures land in `assets/`, or `$DGNAV_FIGURE_DIR` if set. The first four need
neither a GPU nor the dataset.

### Reproducibility status

Being precise about what ships with evidence and what does not:

| Claim | Backing in this repo |
|---|---|
| Cadence sweep, *N* ∈ {0,1,2,3,5}, val_mini | ✅ per-episode records in `results/ablations/` |
| Frozen policy, 364 ep / 13 scenes | ✅ per-episode records; `stats.py` recomputes the table |
| Failure-mode decomposition | ✅ recomputes exactly from `scores_val_full.json` |
| `max_steps` ∈ {15, 25} comparison | ✅ per-episode records |
| Value map + discriminative stop (33.3% SR, 93.8% OSR) | ⚠️ **run artifacts not included** |
| The S1–S8 stop-decision ladder | ⚠️ **run artifacts not included** |
| Per-module latency and GPU memory | ⚠️ not measured |

The two ⚠️ rows were produced by a scorer that printed to a terminal and wrote no
file, so the per-episode data behind them did not survive. That is a mistake worth
naming rather than hiding, and it is fixed here: `scripts/score_geo.py` now writes
per-episode records and warns when `--out_json` is omitted. The flag sets in
`configs/valuemap_s8.sh` are reconstructed from the source and the paper's
descriptions — see [`configs/README.md`](configs/README.md).

---

## Layout

```
src/dgnav/
  frontier_detector.py       Yamauchi frontiers + DBSCAN candidate clustering
  dynamic_graph_env.py       the adapter; owns redetect_every_n_steps
  live_feature_extractor.py  36-view EVA-CLIP-g -> (36, 257, 1408)
  habitat_utils.py           sim configuration, intrinsics, pose conversions
  value_map.py               BLIP-2 ITM semantic value map (VLFM-style)
  object_detector.py         Grounding DINO with multi-view agreement
  sam_localizer.py           SAM mask -> median depth -> metric 3D position
  category_gate.py           the discriminative CLIP argmax stop
  object_point_cloud_map.py  persistent multi-view object hypotheses
  grounding_utils.py         shared back-projection / prompt helpers
  paths.py                   dataset + checkpoint resolution
  legacy/                    learned STOP heads; no published result uses them
scripts/                     evaluation, scoring, statistics, figures
configs/                     runnable operating points
results/ablations/    per-episode records behind the shipped tables
patches/                     optional NavGPT-2 diff (LoRA + DAgger extras)
```

## Known rough edges

- **Teleport actions.** The agent moves by teleporting between navmesh-snapped
  frontier candidates, the topological abstraction inherited from R2R/DUET. This
  is why SPL is low (2.4 for pipeline B) and not comparable to continuous methods.
  A Fast-Marching planner over the occupancy grid, or a learned PointNav
  controller, would close it.
- **Ground-truth pose.** Occupancy integration uses Habitat's true agent pose.
  Robustness to localization drift is untested.
- **Depth is assumed clean.** Frontier *positions* should tolerate depth error
  well below the 0.4 m DBSCAN radius; the sensitive part is the height-band
  filter (floor + 0.1 m to eye + 0.3 m), where a systematic bias silently adds or
  drops occupied cells.
- **`VLFMController`** in `eval_valuemap.py` is named after the approach it
  follows ([VLFM](https://arxiv.org/abs/2312.03275)); it is our implementation,
  not their code.

## Acknowledgements

Built on [NavGPT-2](https://github.com/GengzeZhou/NavGPT-2) (MIT) and its vendored
[LAVIS](https://github.com/salesforce/LAVIS) (BSD-3-Clause), which supply the
frozen policy, EVA-CLIP-g and BLIP-2 ITM. The value-map explorer follows
[VLFM](https://arxiv.org/abs/2312.03275). Stop decisions use
[Grounding DINO](https://github.com/IDEA-Research/GroundingDINO),
[SAM](https://github.com/facebookresearch/segment-anything) and
[CLIP](https://github.com/openai/CLIP). Simulation is
[Habitat](https://aihabitat.org/) on [HM3D](https://aihabitat.org/datasets/hm3d/).
Frontier detection is [Yamauchi (1997)](https://doi.org/10.1109/CIRA.1997.613851).

Supported by Analog Devices Romania and the Romanian National Authority for
Scientific Research, project PN-IV-P7-7.1-PTE-2024-0105.

## Citation

```bibtex
@inproceedings{kelenyi2026cadence,
  title     = {Cadence-Aware Frontier Re-Detection for Zero-Shot Object-Goal
               Navigation with a Frozen Vision-Language Policy},
  author    = {Kelenyi, Benjamin and Tamas, Levente},
  booktitle = {2026 30th International Conference on System Theory,
               Control and Computing (ICSTCC)},
  year      = {2026}
}
```
