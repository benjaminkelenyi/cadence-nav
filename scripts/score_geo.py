"""Official-criterion scorer for a predictions JSON: SR, SPL, OSR, DTG.

Needs the simulator because SPL depends on the agent's actual path length --
the sum of navmesh-geodesic hops between visited positions, since the agent
teleports -- and success is geodesic distance to a goal view-point, not
Euclidean. CPU only: a ``PathFinder`` is built directly, never a ``Simulator``.

This scores the value-map runs; ``score_objectnav.py`` is the equivalent for the
frozen-policy runs and reports Soft-SPL instead of OSR.

    python scripts/score_geo.py runs/valuemap/predictions.json \\
        --out_json runs/valuemap/scores.json

Two behaviours that differ from the original version. Per-episode records are
written, not just the aggregate, because an aggregate-only run cannot be
re-analysed. And episodes whose goal view-points fail to load are counted and
reported rather than skipped silently, which previously shrank the denominator
without saying so.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dgnav import paths  # noqa: E402


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("predictions", type=Path,
                    help="predictions.json written by eval_valuemap.py")
    ap.add_argument("--success_radius", type=float, default=1.0,
                    help="official ObjectNav radius, in metres (default 1.0)")
    ap.add_argument("--out_json", type=Path, default=None,
                    help="write aggregate + per-episode records here. Strongly "
                         "recommended: without it the run cannot be re-analysed.")
    ap.add_argument("--split", default=None,
                    help="override the split recorded in the predictions file")
    ap.add_argument("--hm3d_root", type=Path, default=paths.hm3d_root())
    ap.add_argument("--objectnav_root", type=Path, default=paths.objectnav_root())
    return ap.parse_args()


def load_pathfinder(hm3d_root: Path, scene_id: str):
    import habitat_sim
    scene_hash = scene_id.split("-", 1)[1]
    pf = habitat_sim.nav.PathFinder()
    pf.load_nav_mesh(str(hm3d_root / scene_id / f"{scene_hash}.basis.navmesh"))
    return pf if pf.is_loaded else None


def geodesic(pf, a, b) -> float:
    """Navmesh geodesic between two world points, snapping both onto the mesh.

    Falls back to Euclidean when the navmesh reports no connecting path, which
    happens for points on disconnected floors.
    """
    import habitat_sim
    a = pf.snap_point(np.asarray(a, np.float32))
    b = pf.snap_point(np.asarray(b, np.float32))
    sp = habitat_sim.ShortestPath()
    sp.requested_start, sp.requested_end = a, b
    pf.find_path(sp)
    d = sp.geodesic_distance
    if d is None or not np.isfinite(d):
        return float(np.linalg.norm(np.asarray(a, float) - np.asarray(b, float)))
    return float(d)


class GoalCache:
    """Goal view-point positions per (scene, category), loaded on demand."""

    def __init__(self, objectnav_root: Path, split: str) -> None:
        self._root = objectnav_root
        self._split = split
        self._cache: dict[tuple[str, str], list[np.ndarray]] = {}

    def __call__(self, scene_id: str, category: str) -> list[np.ndarray]:
        key = (scene_id, category)
        if key in self._cache:
            return self._cache[key]
        scene_hash = scene_id.split("-", 1)[1]
        ep_file = self._root / self._split / "content" / f"{scene_hash}.json.gz"
        points: list[np.ndarray] = []
        try:
            with gzip.open(ep_file, "rt") as fh:
                goals = json.load(fh)["goals_by_category"]
        except (OSError, KeyError, json.JSONDecodeError):
            self._cache[key] = points
            return points
        goal_key = next((k for k in goals if k.endswith("_" + category)), None)
        if goal_key:
            for goal in goals[goal_key]:
                for vp in goal.get("view_points", []):
                    points.append(np.asarray(vp["agent_state"]["position"], float))
        self._cache[key] = points
        return points


def score_episode(pf, episode: dict, goal_vps: list[np.ndarray],
                  radius: float) -> dict:
    """Official geodesic metrics for one episode, plus the lenient variant."""
    final = np.asarray(episode["final_position_hab"], float)
    visited = [np.asarray(v, float) for v in episode["visited_positions_hab"]]
    stopped = bool(episode["stopped"])
    shortest = float(episode.get("geodesic_distance", 0.0) or 0.0)

    euclidean_dtg = min(float(np.linalg.norm(final - vp)) for vp in goal_vps)
    geodesic_dtg = min(geodesic(pf, final, vp) for vp in goal_vps)
    path_length = sum(geodesic(pf, a, b) for a, b in zip(visited[:-1], visited[1:]))

    success = (geodesic_dtg <= radius) and stopped
    # OSR ignores where the agent stopped: did it ever come within radius?
    reached = any(min(geodesic(pf, v, vp) for vp in goal_vps) <= radius
                  for v in visited)
    spl = (shortest / max(shortest, path_length)) if success and path_length > 1e-6 \
        and shortest > 1e-6 else 0.0

    return {
        "scene_id": episode["scene_id"],
        "episode_id": episode["episode_id"],
        "category": episode["category"],
        "geodesic_distance": shortest,
        "actual_path_length": round(path_length, 4),
        "dist_to_goal": round(geodesic_dtg, 4),
        "dist_to_goal_euclidean": round(euclidean_dtg, 4),
        "stopped": stopped,
        "n_teleports": episode.get("n_teleports"),
        "success": success,
        "success_lenient": (euclidean_dtg <= radius) and stopped,
        "reached": reached,
        "spl": round(spl, 6),
    }


def main() -> None:
    args = parse_args()
    predictions = json.loads(args.predictions.read_text())
    split = args.split or predictions.get("split", "val")
    goal_cache = GoalCache(args.objectnav_root, split)

    by_scene: dict[str, list[dict]] = {}
    for episode in predictions["episodes"]:
        by_scene.setdefault(episode["scene_id"], []).append(episode)

    records: list[dict] = []
    skipped_no_navmesh: list[str] = []
    skipped_no_goals: list[str] = []

    for scene_id, episodes in sorted(by_scene.items()):
        pf = load_pathfinder(args.hm3d_root, scene_id)
        if pf is None:
            skipped_no_navmesh.append(scene_id)
            print(f"[skip {scene_id}] navmesh load failed", file=sys.stderr)
            continue
        for episode in episodes:
            goal_vps = goal_cache(scene_id, episode["category"])
            if not goal_vps:
                skipped_no_goals.append(f"{scene_id}/{episode['episode_id']}")
                continue
            records.append(score_episode(pf, episode, goal_vps,
                                         args.success_radius))

    if not records:
        raise SystemExit("no episodes could be scored — check --hm3d_root and "
                         "--objectnav_root:\n" + paths.describe())

    n = len(records)
    scores = {
        "predictions": str(args.predictions),
        "split": split,
        "success_radius": args.success_radius,
        "n_episodes": n,
        "n_episodes_in_predictions": len(predictions["episodes"]),
        "n_skipped_no_goals": len(skipped_no_goals),
        "n_skipped_scenes_no_navmesh": len(skipped_no_navmesh),
        "sr": sum(r["success"] for r in records) / n,
        "sr_lenient": sum(r["success_lenient"] for r in records) / n,
        "osr": sum(r["reached"] for r in records) / n,
        "spl": sum(r["spl"] for r in records) / n,
        "mean_dtg": sum(r["dist_to_goal"] for r in records) / n,
        "per_episode": records,
    }

    per_category: dict[str, list[int]] = {}
    for r in records:
        entry = per_category.setdefault(r["category"], [0, 0])
        entry[0] += int(r["success"])
        entry[1] += 1
    scores["per_category"] = {
        cat: {"n": total, "sr": hits / total}
        for cat, (hits, total) in sorted(per_category.items())
    }

    print(f"\n=== {args.predictions} (radius {args.success_radius} m, "
          f"N={n}) ===")
    print(f"SR  (official geodesic) : {100 * scores['sr']:.1f}%")
    print(f"SR  (lenient Euclidean) : {100 * scores['sr_lenient']:.1f}%")
    print(f"SPL (geodesic)          : {100 * scores['spl']:.1f}%")
    print(f"OSR (geodesic)          : {100 * scores['osr']:.1f}%")
    print(f"mean geo-DTG            : {scores['mean_dtg']:.2f} m")
    print("per-category SR         : " + "  ".join(
        f"{cat}:{100 * v['sr']:.0f}%(n={v['n']})"
        for cat, v in scores["per_category"].items()))

    # Report the denominator explicitly: a shrinking N is invisible otherwise,
    # and it makes reported percentages non-comparable across runs.
    if skipped_no_goals or skipped_no_navmesh:
        print(f"\n!! denominator is {n}, not "
              f"{len(predictions['episodes'])}: "
              f"{len(skipped_no_goals)} episodes had no loadable goal "
              f"viewpoints, {len(skipped_no_navmesh)} scenes had no navmesh.")
        if skipped_no_navmesh:
            print("   scenes: " + ", ".join(skipped_no_navmesh))

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(scores, indent=2))
        print(f"\nwrote {args.out_json}")
    else:
        print("\n!! --out_json not given: per-episode records are being "
              "discarded, so this run cannot be re-analysed later.")


if __name__ == "__main__":
    main()
