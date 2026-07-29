"""Confidence intervals and significance tests over the saved per-episode records.

Reads ``results/ablations/``, so every statistical claim in the paper can be
checked without a GPU, a simulator or the dataset:  ``python scripts/stats.py``

Three choices worth knowing about. **Wilson** intervals, because at n = 30 the
normal approximation is badly wrong near the tails. **McNemar's exact test**,
because all cadence runs used the same episodes in the same order (verified
before testing) and two runs can share a success rate while disagreeing about
which episodes succeeded. **Scene-level** bootstrap, because outcomes within a
scene are correlated, so resampling episodes independently gives an interval
that is too narrow.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results" / "ablations"

# label -> filename. The paper's cadence N is the re-detection period in steps.
CADENCE_RUNS = {
    "N = 1 (every step)": "scores_cadence1.json",
    "N = 2": "scores_cadence2.json",
    "N = 3": "scores_cadence3.json",
    "N = 5": "scores_cadence5.json",
    "N = 0 (never)": "scores_cadence0.json",
    "N = 1, max_steps = 25": "scores_cadence1_steps25.json",
}
FULL_VAL = "scores_val_full.json"

# (scene_id, episode_id) is NOT unique: the same episode id recurs across
# categories within a scene. The category is part of the key.
EPISODE_KEY = ("scene_id", "episode_id", "category")


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def key_of(episode: dict) -> tuple:
    return tuple(episode[k] for k in EPISODE_KEY)


def wilson(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion, as percentages."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    correction = z * z / n
    centre = (p + correction / 2) / (1 + correction)
    half = z * math.sqrt(p * (1 - p) / n + correction / (4 * n)) / (1 + correction)
    return (100 * max(0.0, centre - half), 100 * min(1.0, centre + half))


def mcnemar_exact(a: dict[tuple, bool], b: dict[tuple, bool]) -> tuple[int, int, float]:
    """Two-sided exact McNemar over the episodes both runs share.

    Returns (a_only_wins, b_only_wins, p). The exact test is a two-sided
    binomial test on the discordant pairs against p = 1/2, which is the right
    reference: under the null, an episode that flips is equally likely to flip
    either way.
    """
    shared = set(a) & set(b)
    a_only = sum(1 for k in shared if a[k] and not b[k])
    b_only = sum(1 for k in shared if b[k] and not a[k])
    discordant = a_only + b_only
    if discordant == 0:
        return a_only, b_only, 1.0
    tail = sum(math.comb(discordant, i) for i in range(min(a_only, b_only) + 1))
    return a_only, b_only, min(1.0, 2 * tail / 2 ** discordant)


def paired_bootstrap(deltas: list[float], iterations: int, seed: int
                     ) -> tuple[float, float, float]:
    """Mean and percentile CI of a paired per-episode difference."""
    rng = random.Random(seed)
    mean = sum(deltas) / len(deltas)
    draws = sorted(
        sum(rng.choice(deltas) for _ in deltas) / len(deltas)
        for _ in range(iterations)
    )
    lo = draws[int(0.025 * iterations)]
    hi = draws[int(0.975 * iterations)]
    return mean, lo, hi


def cluster_bootstrap(episodes: list[dict], iterations: int, seed: int
                      ) -> tuple[float, float]:
    """Percentile CI for success rate, resampling whole scenes with replacement."""
    rng = random.Random(seed)
    by_scene: dict[str, list[bool]] = {}
    for e in episodes:
        by_scene.setdefault(e["scene_id"], []).append(bool(e["success"]))
    scenes = list(by_scene)
    draws = []
    for _ in range(iterations):
        picked = [rng.choice(scenes) for _ in scenes]
        outcomes = [s for scene in picked for s in by_scene[scene]]
        draws.append(100 * sum(outcomes) / len(outcomes))
    draws.sort()
    return draws[int(0.025 * iterations)], draws[int(0.975 * iterations)]


def report_cadence(iterations: int, seed: int) -> None:
    runs, success = {}, {}
    for label, filename in CADENCE_RUNS.items():
        data = load(filename)
        runs[label] = data
        success[label] = {key_of(e): bool(e["success"]) for e in data["per_episode"]}

    print("=" * 72)
    print("Cadence sweep — HM3D ObjectNav val_mini (2 scenes, max_steps = 15)")
    print("=" * 72)

    # Pairing is a precondition for everything below it, so verify rather than assume.
    baseline = set(success["N = 3"])
    identical = all(set(v) == baseline for v in success.values())
    print(f"\nEpisode sets identical across all {len(runs)} runs: {identical} "
          f"(n = {len(baseline)})")
    if not identical:
        print("  !! runs do not share episodes — the paired tests below are invalid")

    print("\nSuccess rate with 95% Wilson intervals:\n")
    print(f"  {'configuration':24s} {'SR':>12s}   {'95% CI':>16s}   {'SPL':>6s}")
    for label, data in runs.items():
        hits = sum(success[label].values())
        n = len(success[label])
        lo, hi = wilson(hits, n)
        print(f"  {label:24s} {hits:2d}/{n} = {100 * hits / n:5.2f}%   "
              f"[{lo:5.1f}, {hi:5.1f}]   {100 * data['spl']:6.2f}")

    print("\nMcNemar exact test on paired per-episode outcomes:\n")
    print(f"  {'comparison':32s} {'A only':>7s} {'B only':>7s} {'p':>8s}")
    for a, b in [("N = 1 (every step)", "N = 3"),
                 ("N = 0 (never)", "N = 3"),
                 ("N = 1 (every step)", "N = 2"),
                 ("N = 1 (every step)", "N = 5"),
                 ("N = 1 (every step)", "N = 1, max_steps = 25")]:
        a_only, b_only, p = mcnemar_exact(success[a], success[b])
        print(f"  {a + '  vs  ' + b:32s} {a_only:7d} {b_only:7d} {p:8.4f}")

    print("\nEpisodes that change outcome between N = 1 and N = 3:\n")
    one = {key_of(e): e for e in runs["N = 1 (every step)"]["per_episode"]}
    three = {key_of(e): e for e in runs["N = 3"]["per_episode"]}
    flips = 0
    for k in sorted(one):
        if one[k]["success"] != three[k]["success"]:
            flips += 1
            direction = "gained" if three[k]["success"] else "lost "
            print(f"  {direction} {k[0]} ep{k[1]:>3s} {k[2]:11s} "
                  f"DTG {one[k]['dist_to_goal']:5.2f} m -> "
                  f"{three[k]['dist_to_goal']:5.2f} m")
    net = sum(three[k]["success"] for k in three) - sum(one[k]["success"] for k in one)
    print(f"\n  {flips} episodes flip, for a net difference of {net:+d}.")

    deltas = [three[k]["spl"] - one[k]["spl"] for k in sorted(one)]
    mean, lo, hi = paired_bootstrap(deltas, iterations, seed)
    changed = sum(1 for d in deltas if d != 0)
    print(f"\nPaired SPL difference, N = 3 minus N = 1 "
          f"({iterations} bootstrap resamples):")
    print(f"  mean {100 * mean:+.2f} pp, 95% CI "
          f"[{100 * lo:+.2f}, {100 * hi:+.2f}] "
          f"({changed}/{len(deltas)} episodes changed at all)")


def report_full_val(iterations: int, seed: int) -> None:
    data = load(FULL_VAL)
    episodes = data["per_episode"]
    hits = sum(bool(e["success"]) for e in episodes)
    n = len(episodes)
    by_scene: dict[str, list[bool]] = {}
    for e in episodes:
        by_scene.setdefault(e["scene_id"], []).append(bool(e["success"]))

    print("\n" + "=" * 72)
    print(f"Frozen policy on the val subset — {n} episodes, "
          f"{len(by_scene)} scenes")
    print("=" * 72)

    naive_lo, naive_hi = wilson(hits, n)
    clustered_lo, clustered_hi = cluster_bootstrap(episodes, iterations, seed)
    print(f"\n  SR {100 * hits / n:.2f}%  ({hits}/{n})")
    print(f"    episode-level Wilson CI : [{naive_lo:.1f}, {naive_hi:.1f}]  "
          f"(too narrow — treats clustered episodes as independent)")
    print(f"    scene-cluster bootstrap : [{clustered_lo:.1f}, {clustered_hi:.1f}]")

    per_scene = sorted((100 * sum(v) / len(v), s) for s, v in by_scene.items())
    print(f"\n  Per-scene SR spans {per_scene[0][0]:.1f}% "
          f"({per_scene[0][1]}) to {per_scene[-1][0]:.1f}% ({per_scene[-1][1]}).")
    print("  That between-scene spread is far larger than any cadence effect "
          "measured\n  on val_mini, which is why 30 episodes over 2 scenes "
          "cannot resolve cadence.")

    print("\n  Per-category SR with 95% Wilson intervals:\n")
    per_cat: dict[str, list[int]] = {}
    for e in episodes:
        entry = per_cat.setdefault(e["category"], [0, 0])
        entry[0] += int(bool(e["success"]))
        entry[1] += 1
    for cat, (cat_hits, cat_n) in sorted(
            per_cat.items(), key=lambda kv: -kv[1][0] / kv[1][1]):
        lo, hi = wilson(cat_hits, cat_n)
        print(f"    {cat:11s} n={cat_n:3d}  {100 * cat_hits / cat_n:5.2f}%   "
              f"[{lo:5.1f}, {hi:5.1f}]")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iterations", type=int, default=20000,
                    help="bootstrap resamples (default 20000)")
    ap.add_argument("--seed", type=int, default=0,
                    help="RNG seed, so reported intervals are reproducible")
    args = ap.parse_args()

    if not RESULTS.is_dir():
        raise SystemExit(f"results directory not found: {RESULTS}")
    report_cadence(args.iterations, args.seed)
    report_full_val(args.iterations, args.seed)


if __name__ == "__main__":
    main()
