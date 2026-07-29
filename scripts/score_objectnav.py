"""Score an ObjectNav predictions JSON: SR, SPL, Soft-SPL, DTG.

Success needs the agent to have emitted STOP within ``--success_radius`` of a
goal view-point. SPL weights that by ``geodesic / max(actual, geodesic)``, and
Soft-SPL gives failed episodes partial credit for progress made.

Path length is summed over the visited trail with **navmesh-routed** distances,
since a straight-line sum would understate it and inflate SPL.

This is the scorer for the frozen-policy runs; ``score_geo.py`` is the
equivalent for the value-map runs and reports OSR instead of Soft-SPL.

    python scripts/score_objectnav.py --predictions runs/eval/predictions.json \\
        --out_json runs/eval/scores.json --out_csv runs/eval/scores.csv
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import types
from pathlib import Path

import numpy as np

from dgnav import paths


def stub_mattersim() -> None:
    if "MatterSim" in sys.modules:
        return
    mod = types.ModuleType("MatterSim")
    mod.Simulator = lambda: object()
    sys.modules["MatterSim"] = mod


def add_paths(repo_root: Path) -> None:
    override_paths: list[Path] = []
    paths = [
        repo_root / "scripts_navgpt_r",
        repo_root / "navgpt_r" / "scripts",
        repo_root / "src_navgpt_r",
        repo_root / "navgpt_r" / "src",
    ]
    for p in reversed(paths):
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    for p in reversed(override_paths):
        if not p.is_dir():
            continue
        s = str(p)
        while s in sys.path:
            sys.path.remove(s)
        sys.path.insert(0, s)


def load_goals_per_scene(content_dir: Path, scene_ids: list[str]) -> dict:
    """Return {scene_id: goals_by_category}."""
    out = {}
    for scene_id in scene_ids:
        scene_hash = scene_id.split("-", 1)[1] if "-" in scene_id else scene_id
        fp = content_dir / f"{scene_hash}.json.gz"
        if not fp.is_file():
            continue
        with gzip.open(fp, "rt") as f:
            data = json.load(f)
        out[scene_id] = data["goals_by_category"]
    return out


def geodesic_distance(sim, p1: np.ndarray, p2: np.ndarray) -> float:
    """Return navmesh A* path length between two habitat positions."""
    import habitat_sim
    sp = habitat_sim.ShortestPath()
    sp.requested_start = p1.astype(np.float32)
    sp.requested_end = p2.astype(np.float32)
    found = sim.pathfinder.find_path(sp)
    if found:
        return float(sp.geodesic_distance)
    return float("inf")


def path_length_navmesh(sim, positions: list[list[float]]) -> float:
    """Sum of navmesh geodesic distances between consecutive teleport endpoints."""
    if len(positions) < 2:
        return 0.0
    total = 0.0
    for i in range(len(positions) - 1):
        d = geodesic_distance(sim, np.asarray(positions[i]),
                              np.asarray(positions[i + 1]))
        if d == float("inf"):
            d = float(np.linalg.norm(
                np.asarray(positions[i]) - np.asarray(positions[i + 1])))
        total += d
    return total


def episode_success(final_pos: np.ndarray,
                    goals: list[dict],
                    success_radius: float) -> tuple[bool, float]:
    """Check if final_pos is within success_radius of any goal view_point.

    Returns (success, dist_to_nearest_view_point).
    """
    min_dist = float("inf")
    for g in goals:
        for vp in g.get("view_points", []):
            vp_pos = np.asarray(vp["agent_state"]["position"])
            d = float(np.linalg.norm(final_pos - vp_pos))
            if d < min_dist:
                min_dist = d
    return (min_dist <= success_radius), min_dist


def main() -> None:
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--objectnav_root", type=Path,
                    default=paths.objectnav_root())
    ap.add_argument("--hm3d_root", type=Path,
                    default=paths.hm3d_root())
    ap.add_argument("--repo_root", type=Path,
                    default=paths.navgpt2_root())
    ap.add_argument("--split", type=str, default="val_mini")
    ap.add_argument("--success_radius", type=float, default=1.0)
    ap.add_argument("--out_csv", type=Path, default=None)
    ap.add_argument("--out_json", type=Path, default=None)
    ap.add_argument("--require_stop", action="store_true", default=False,
                    help="Require explicit STOP for success (else just proximity)")
    args = ap.parse_args()

    stub_mattersim()
    add_paths(args.repo_root)
    from dgnav.habitat_utils import configure_sim, find_hm3d_scene

    preds = json.loads(args.predictions.read_text())
    print(f"loaded {len(preds['episodes'])} episode predictions "
          f"from split={preds.get('split', '?')}")

    # Group episodes by scene so we only load each sim once
    scene_ids = sorted({e["scene_id"] for e in preds["episodes"]})
    print(f"  scenes: {scene_ids}")
    content_dir = args.objectnav_root / args.split / "content"
    goals = load_goals_per_scene(content_dir, scene_ids)

    per_episode_rows: list[dict] = []
    for scene_id in scene_ids:
        scene_path = find_hm3d_scene(args.hm3d_root, scene_id)
        sim = configure_sim(scene_path, img_size=64, hfov=90.0)
        scene_goals = goals.get(scene_id, {})

        for ep in preds["episodes"]:
            if ep["scene_id"] != scene_id:
                continue
            cat = ep["category"]
            cat_key = next(
                (k for k in scene_goals
                 if k.endswith(f"_{cat}")), None)
            goal_list = scene_goals.get(cat_key, []) if cat_key else []

            final_pos = np.asarray(ep["final_position_hab"])
            start_pos = np.asarray(ep["start_position_hab"])
            geo_dist = float(ep.get("geodesic_distance", 0.0))

            succ, dtg = episode_success(final_pos, goal_list,
                                        args.success_radius)
            if args.require_stop and not ep.get("stopped", False):
                succ = False

            actual_len = path_length_navmesh(sim, ep.get("visited_positions_hab", []))
            spl_num = geo_dist
            spl_den = max(actual_len, geo_dist) if (geo_dist > 0 or actual_len > 0) else 1.0
            spl = (spl_num / spl_den) if succ else 0.0
            # Soft-SPL: partial credit by distance progress toward the goal
            soft_progress = 0.0
            if geo_dist > 0:
                # remaining geodesic distance from final position to closest goal
                if goal_list and not np.isinf(dtg):
                    remaining = min(
                        geodesic_distance(sim, final_pos,
                                          np.asarray(vp["agent_state"]["position"]))
                        for g in goal_list for vp in g.get("view_points", []))
                    soft_progress = max(0.0, 1.0 - remaining / geo_dist)
                if succ:
                    soft_progress = 1.0
            soft_spl = soft_progress * (spl_num / spl_den) if spl_den > 0 else 0.0

            verifier_info = ep.get("verifier") or {}
            per_episode_rows.append({
                "scene_id": scene_id,
                "episode_id": ep["episode_id"],
                "category": cat,
                "geodesic_distance": geo_dist,
                "actual_path_length": round(actual_len, 3),
                "dist_to_goal": round(dtg, 3),
                "stopped": ep.get("stopped", False),
                "n_teleports": ep["n_teleports"],
                "success": bool(succ),
                "spl": round(spl, 4),
                "soft_spl": round(soft_spl, 4),
                "verifier_used": ep.get("verifier") is not None,
                "verifier_detected": verifier_info.get("detected", False),
                "verifier_refined": verifier_info.get("refined", False),
                "verifier_dist_m": verifier_info.get("best_distance_m"),
            })
        sim.close()

    # Aggregate
    n = len(per_episode_rows)
    sr = sum(r["success"] for r in per_episode_rows) / max(1, n)
    spl_mean = sum(r["spl"] for r in per_episode_rows) / max(1, n)
    soft_spl_mean = sum(r["soft_spl"] for r in per_episode_rows) / max(1, n)
    mean_dtg = sum(r["dist_to_goal"] for r in per_episode_rows
                   if not np.isinf(r["dist_to_goal"])) / max(1, n)

    print("\n" + "=" * 70)
    print(f"HM3D ObjectNav results — split={args.split}, "
          f"success_radius={args.success_radius:.1f}m, "
          f"require_stop={args.require_stop}")
    print("=" * 70)
    print(f"  N episodes:   {n}")
    print(f"  SR (Success Rate):       {sr * 100:.2f}%")
    print(f"  SPL:                     {spl_mean * 100:.2f}%")
    print(f"  Soft-SPL:                {soft_spl_mean * 100:.2f}%")
    print(f"  Mean Distance To Goal:   {mean_dtg:.2f} m")
    print()
    # Per-category breakdown
    cats = sorted({r["category"] for r in per_episode_rows})
    print("  Per-category:")
    print(f"    {'category':12s} {'N':>4s}  {'SR':>6s}  {'SPL':>6s}  {'mean DTG':>9s}")
    for c in cats:
        rs = [r for r in per_episode_rows if r["category"] == c]
        if not rs:
            continue
        nc = len(rs)
        sc = sum(r["success"] for r in rs) / nc
        pc = sum(r["spl"] for r in rs) / nc
        dc = sum(r["dist_to_goal"] for r in rs
                 if not np.isinf(r["dist_to_goal"])) / nc
        print(f"    {c:12s} {nc:>4d}  {sc * 100:>5.1f}%  {pc * 100:>5.1f}%  "
              f"{dc:>7.2f}m")

    # Verifier-specific aggregate
    used_verifier = [r for r in per_episode_rows if r["verifier_used"]]
    if used_verifier:
        n_v = len(used_verifier)
        n_det = sum(r["verifier_detected"] for r in used_verifier)
        n_ref = sum(r["verifier_refined"] for r in used_verifier)
        succ_det = sum(r["success"] for r in used_verifier
                       if r["verifier_detected"])
        succ_ref = sum(r["success"] for r in used_verifier
                       if r["verifier_refined"])
        print()
        print("  Verifier stats (detection-verified STOP):")
        print(f"    triggered:           {n_v}/{n} ({n_v / n * 100:.1f}%)")
        print(f"    target detected:     {n_det}/{n_v} ({n_det / max(1, n_v) * 100:.1f}%)")
        print(f"    refinement teleport: {n_ref}/{n_v} ({n_ref / max(1, n_v) * 100:.1f}%)")
        print(f"    SR when detected:    {succ_det}/{n_det if n_det else 1} "
              f"({(succ_det / max(1, n_det)) * 100:.1f}%)")
        print(f"    SR when refined:     {succ_ref}/{n_ref if n_ref else 1} "
              f"({(succ_ref / max(1, n_ref)) * 100:.1f}%)")

    # Save outputs
    if args.out_csv:
        import csv
        with open(args.out_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(per_episode_rows[0].keys()))
            writer.writeheader()
            writer.writerows(per_episode_rows)
        print(f"\n  per-episode CSV → {args.out_csv}")
    if args.out_json:
        args.out_json.write_text(json.dumps({
            "split": args.split, "success_radius": args.success_radius,
            "n_episodes": n, "sr": sr, "spl": spl_mean,
            "soft_spl": soft_spl_mean, "mean_dtg": mean_dtg,
            "per_episode": per_episode_rows,
        }, indent=2, default=str))
        print(f"  aggregate JSON → {args.out_json}")


if __name__ == "__main__":
    main()
