"""Habitat-Sim setup and coordinate conversion.

Simulator configuration, HM3D scene lookup, camera intrinsics, and the pose
conversions between Habitat's frame and the detector's.

Habitat is y-up with the camera looking down -Z; the detector is z-up looking
along +Z. Two rotations bridge them: ``F`` flips Y and Z about the camera x
axis, and ``R_perm`` swaps world Y and Z.

Run as a script, it walks a scripted agent through one scene and saves
frontier-detection images.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from dgnav.frontier_detector import (   # noqa: E402
    FREE, OCCUPIED, UNKNOWN,
    FrontierConfig, FrontierDetector,
)
# Reuse visualization helpers from the Redwood validation script
from dgnav.viz import save_png, save_summary_panel


# ---------------------------------------------------------------- coord conversion

# Camera convention flip: Habitat (-Z forward, +Y up) → detector (+Z forward, +Y down)
# = 180° rotation about X axis = negate Y and Z of the camera frame.
_F_CAM = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64)

# World axis permutation: Habitat (y-up) → detector (z-up)
# Maps (x, y, z) → (x, z, y) so that habitat-y becomes detector-z (vertical).
_R_PERM = np.array([
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
], dtype=np.float64)


def habitat_position_to_detector(pos_hab) -> np.ndarray:
    """Habitat world (x, y, z) y-up → detector world (x, y_det, z_det) z-up."""
    p = np.asarray(pos_hab, dtype=np.float64).flatten()
    return np.array([p[0], p[2], p[1]], dtype=np.float64)


def habitat_extrinsic_to_detector_world_to_cam(T_hab_cam_to_world: np.ndarray) -> np.ndarray:
    """Convert Habitat cam-to-world to a world-to-cam matrix in detector convention."""
    T_my_cam_to_world = _R_PERM @ T_hab_cam_to_world @ _F_CAM
    return np.linalg.inv(T_my_cam_to_world)


# ---------------------------------------------------------------- scene + sim


def find_hm3d_scene(hm3d_root: Path, scene_id_hint: str | None = None) -> Path:
    """Locate one HM3D ``.basis.glb`` file under the dataset root."""
    # Recursively glob; filter out habitat-test-scenes (we want real HM3D)
    candidates = sorted(p for p in hm3d_root.rglob("*.basis.glb")
                        if "habitat-test-scenes" not in str(p))
    if scene_id_hint:
        filtered = [c for c in candidates if scene_id_hint in str(c)]
        if filtered:
            return filtered[0]
        print(f"  warning: no scene matched '{scene_id_hint}'; using first available")
    if not candidates:
        raise FileNotFoundError(f"No HM3D scenes (*.basis.glb) under {hm3d_root}")
    return candidates[0]


def configure_sim(scene_path: Path, img_size: int = 256,
                  eye_height: float = 1.5, hfov: float = 90.0):
    """Build a habitat-sim Simulator with RGB+Depth sensors and a basic action space."""
    import habitat_sim

    sim_cfg = habitat_sim.SimulatorConfiguration()
    sim_cfg.scene_id = str(scene_path)
    sim_cfg.gpu_device_id = 0
    sim_cfg.enable_physics = False

    rgb = habitat_sim.CameraSensorSpec()
    rgb.uuid = "color"
    rgb.sensor_type = habitat_sim.SensorType.COLOR
    rgb.resolution = [img_size, img_size]
    rgb.position = [0.0, eye_height, 0.0]
    rgb.hfov = hfov

    depth = habitat_sim.CameraSensorSpec()
    depth.uuid = "depth"
    depth.sensor_type = habitat_sim.SensorType.DEPTH
    depth.resolution = [img_size, img_size]
    depth.position = [0.0, eye_height, 0.0]
    depth.hfov = hfov

    agent_cfg = habitat_sim.AgentConfiguration()
    agent_cfg.sensor_specifications = [rgb, depth]
    agent_cfg.action_space = {
        "move_forward": habitat_sim.ActionSpec(
            "move_forward", habitat_sim.ActuationSpec(amount=0.5)
        ),
        "turn_left": habitat_sim.ActionSpec(
            "turn_left", habitat_sim.ActuationSpec(amount=30.0)
        ),
        "turn_right": habitat_sim.ActionSpec(
            "turn_right", habitat_sim.ActuationSpec(amount=30.0)
        ),
    }

    return habitat_sim.Simulator(habitat_sim.Configuration(sim_cfg, [agent_cfg]))


def get_intrinsic(img_size: int, hfov_deg: float) -> np.ndarray:
    """Pinhole intrinsic from a square sensor's FOV."""
    fx = (img_size / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    cx = img_size / 2.0
    cy = img_size / 2.0
    return np.array([[fx, 0.0, cx],
                     [0.0, fx, cy],
                     [0.0, 0.0, 1.0]], dtype=np.float64)


def get_cam_to_world(sim) -> np.ndarray:
    """Read the depth sensor's habitat cam-to-world 4x4 matrix."""
    from scipy.spatial.transform import Rotation as R
    agent = sim.get_agent(0)
    state = agent.get_state()
    sensor_state = state.sensor_states["depth"]
    cam_pos = np.asarray(sensor_state.position, dtype=np.float64)
    cam_q = sensor_state.rotation        # quaternion.quaternion from numpy-quaternion
    # numpy-quaternion attribute names are .w, .x, .y, .z (scalar + vector parts).
    # Some habitat versions instead expose `.vector` / `.scalar` (magnum-style); we
    # support both.
    if hasattr(cam_q, "x"):
        cam_q_xyzw = [float(cam_q.x), float(cam_q.y), float(cam_q.z), float(cam_q.w)]
    else:
        cam_q_xyzw = [
            float(cam_q.vector[0]),
            float(cam_q.vector[1]),
            float(cam_q.vector[2]),
            float(cam_q.scalar),
        ]
    rot_mat = R.from_quat(cam_q_xyzw).as_matrix()

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rot_mat
    T[:3, 3] = cam_pos
    return T


# ---------------------------------------------------------------- trajectory


def _capture_frame(sim, K: np.ndarray):
    """Single-frame capture helper: returns (depth, K, T_det, cam_xy_det)."""
    obs = sim.get_sensor_observations()
    depth = np.asarray(obs["depth"]).astype(np.float32)
    T_hab = get_cam_to_world(sim)
    T_det = habitat_extrinsic_to_detector_world_to_cam(T_hab)
    cam_pos_det = habitat_position_to_detector(T_hab[:3, 3])
    return depth, K, T_det, cam_pos_det[:2]


def run_forward_and_rotate(sim, n_macro: int, yaws_per_macro: int,
                           forward_steps: int = 2):
    """Original trajectory: rotate-then-forward pattern.

    Realistic robot motion (continuous), but easily blocked by walls —
    useful for testing physical motion characteristics but a poor
    explorer in cluttered scenes.
    """
    obs0 = sim.get_sensor_observations()
    img_size = obs0["depth"].shape[0]
    K = get_intrinsic(img_size, hfov_deg=90.0)

    for _macro in range(n_macro):
        for _yaw_i in range(yaws_per_macro):
            yield _capture_frame(sim, K)
            sim.step("turn_right")
        for _ in range(forward_steps):
            sim.step("move_forward")


def run_random_waypoint(sim, n_waypoints: int, yaws_per_waypoint: int,
                        rng_seed: int = 0):
    """Random navigable teleport + 360° rotation at each waypoint.

    Physically unrealistic (teleports), but guarantees reachability of
    every waypoint via Habitat's navmesh and produces dense angular
    coverage across many scene regions. Best for smoke-testing
    purposes where map coverage matters more than motion realism.
    """
    obs0 = sim.get_sensor_observations()
    img_size = obs0["depth"].shape[0]
    K = get_intrinsic(img_size, hfov_deg=90.0)

    # Deterministic point selection across runs
    sim.pathfinder.seed(rng_seed)

    for _i in range(n_waypoints):
        target = sim.pathfinder.get_random_navigable_point()
        state = sim.get_agent(0).get_state()
        state.position = np.asarray(target, dtype=np.float64)
        sim.get_agent(0).set_state(state)

        for _yaw_i in range(yaws_per_waypoint):
            yield _capture_frame(sim, K)
            sim.step("turn_right")


# ---------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--hm3d_root", type=Path, default=paths.hm3d_root())
    ap.add_argument("--scene", type=str, default=None,
                    help="Scene ID hint (e.g. '00800-TEEsavR23oF'); defaults to first available")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--trajectory", choices=("forward_rotate", "random_waypoint"),
                    default="random_waypoint",
                    help="`forward_rotate`: rotate-then-step-forward (realistic, easily blocked). "
                         "`random_waypoint`: teleport between navigable points, rotate at each "
                         "(unrealistic, but covers more of the scene).")
    ap.add_argument("--n_macro", type=int, default=15,
                    help="Number of macro steps (forward_rotate trajectory only)")
    ap.add_argument("--n_waypoints", type=int, default=12,
                    help="Number of waypoints to visit (random_waypoint trajectory only)")
    ap.add_argument("--yaws_per_macro", type=int, default=8,
                    help="Yaws captured per macro / waypoint (8 = every 45°)")
    ap.add_argument("--forward_steps", type=int, default=2,
                    help="Forward steps per macro (forward_rotate trajectory only)")
    ap.add_argument("--img_size", type=int, default=256)
    ap.add_argument("--resolution", type=float, default=0.10)
    ap.add_argument("--depth_max", type=float, default=5.0,
                    help="Max depth in meters; Habitat depth is clean so we can trust farther")
    ap.add_argument("--seed", type=int, default=0,
                    help="RNG seed for navigable-point sampling")
    args = ap.parse_args()

    print("=" * 70)
    print("Frontier detection on an HM3D scene")
    print("=" * 70)
    args.out.mkdir(parents=True, exist_ok=True)

    # ------------- locate + load scene
    scene_path = find_hm3d_scene(args.hm3d_root, args.scene)
    print(f"  scene: {scene_path}")
    print(f"  scene id: {scene_path.parent.name}")

    sim = configure_sim(scene_path, img_size=args.img_size)

    # ------------- spawn the agent at a random navigable point
    spawn_hab = sim.pathfinder.get_random_navigable_point()
    spawn_hab_np = np.asarray(spawn_hab, dtype=np.float64)
    state = sim.get_agent(0).get_state()
    state.position = spawn_hab_np
    sim.get_agent(0).set_state(state)
    spawn_det = habitat_position_to_detector(spawn_hab_np)
    print(f"  spawn (habitat coords): {spawn_hab_np}")
    print(f"  spawn (detector coords): {spawn_det}")

    # ------------- size the 2D grid from the scene's navigable bounds
    bounds_hab = sim.pathfinder.get_bounds()
    bmin_hab = np.asarray(bounds_hab[0], dtype=np.float64)
    bmax_hab = np.asarray(bounds_hab[1], dtype=np.float64)
    bmin_det = habitat_position_to_detector(bmin_hab)
    bmax_det = habitat_position_to_detector(bmax_hab)

    margin = 1.0
    cfg = FrontierConfig(
        x_min=float(min(bmin_det[0], bmax_det[0]) - margin),
        x_max=float(max(bmin_det[0], bmax_det[0]) + margin),
        y_min=float(min(bmin_det[1], bmax_det[1]) - margin),
        y_max=float(max(bmin_det[1], bmax_det[1]) + margin),
        resolution=args.resolution,
        depth_max=args.depth_max,
        depth_subsample=4,
    )
    # Floor z (in detector coords) is where the agent's feet are.
    # Camera is at eye_height (1.5 m) above the floor, so floor_z = cam_z - 1.5.
    floor_z = float(spawn_det[2] - 1.5)
    print(f"  scene bounds (detector): x={cfg.x_min:.2f}..{cfg.x_max:.2f}, "
          f"y={cfg.y_min:.2f}..{cfg.y_max:.2f}")
    print(f"  floor_z (detector): {floor_z:.2f}")

    # ------------- build the detector
    det = FrontierDetector(cfg=cfg, floor_z=floor_z)

    # ------------- run the trajectory + integrate
    if args.trajectory == "random_waypoint":
        traj_iter = run_random_waypoint(
            sim, n_waypoints=args.n_waypoints,
            yaws_per_waypoint=args.yaws_per_macro,
            rng_seed=args.seed,
        )
        n_expected = args.n_waypoints * args.yaws_per_macro
        print(f"  trajectory: random_waypoint, {args.n_waypoints} waypoints × "
              f"{args.yaws_per_macro} yaws = {n_expected} frames")
    else:
        traj_iter = run_forward_and_rotate(
            sim, n_macro=args.n_macro,
            yaws_per_macro=args.yaws_per_macro,
            forward_steps=args.forward_steps,
        )
        n_expected = args.n_macro * args.yaws_per_macro
        print(f"  trajectory: forward_rotate, {args.n_macro} macro × "
              f"{args.yaws_per_macro} yaws = {n_expected} frames")

    cam_xys: list[np.ndarray] = []
    n_frames = 0
    for depth, K_frame, T_det, cam_xy in traj_iter:
        det.integrate(depth, K_frame, T_det)
        cam_xys.append(np.asarray(cam_xy))
        n_frames += 1
        if n_frames % 20 == 0:
            n_free = int((det.grid == FREE).sum())
            n_occ = int((det.grid == OCCUPIED).sum())
            n_unk = int((det.grid == UNKNOWN).sum())
            print(f"  [{n_frames:>3d}] free={n_free} occ={n_occ} unknown={n_unk}")

    print(f"  done: {n_frames} frames integrated")

    # ------------- frontier detection + clustering
    print()
    print("=" * 70)
    print("Frontier extraction")
    print("=" * 70)
    frontiers = det.find_frontiers()
    n_frontiers = int(frontiers.sum())
    print(f"  raw frontier cells: {n_frontiers}")

    clusters = det.cluster_frontiers(frontiers)
    print(f"  cluster centroids: {len(clusters)}")
    for x, y, n in clusters:
        print(f"    ({x:6.2f}, {y:6.2f})  n_cells={n:3d}")

    # ------------- save outputs
    cam_xys_arr = np.stack(cam_xys, axis=0) if cam_xys else np.zeros((0, 2))
    save_summary_panel(
        det, frontiers, clusters, cam_xys_arr, args.out / "summary.png",
        title=f"Frontier detection on HM3D scene {scene_path.parent.name}",
    )
    save_png(det.render_colorized(), args.out / "occupancy.png")
    save_png(det.render_colorized(frontiers=frontiers),
             args.out / "with_frontiers.png")
    save_png(det.render_colorized(frontiers=frontiers, candidates=clusters),
             args.out / "with_candidates.png")

    summary = {
        "scene": str(scene_path),
        "scene_id": scene_path.parent.name,
        "trajectory": args.trajectory,
        "n_macro_steps": args.n_macro,
        "n_waypoints": args.n_waypoints,
        "yaws_per_macro": args.yaws_per_macro,
        "frames_integrated": n_frames,
        "grid_resolution_m": cfg.resolution,
        "grid_extent_m": [cfg.x_min, cfg.x_max, cfg.y_min, cfg.y_max],
        "spawn_habitat": spawn_hab_np.tolist(),
        "spawn_detector": spawn_det.tolist(),
        "floor_z": floor_z,
        "n_free_cells": int((det.grid == FREE).sum()),
        "n_occupied_cells": int((det.grid == OCCUPIED).sum()),
        "n_unknown_cells": int((det.grid == UNKNOWN).sum()),
        "n_frontier_cells": n_frontiers,
        "n_clusters": len(clusters),
        "clusters": [{"x": x, "y": y, "n_cells": n} for x, y, n in clusters],
    }
    (args.out / "stats.json").write_text(json.dumps(summary, indent=2))

    print()
    print("=" * 70)
    print(f"Outputs at {args.out}")
    print(f"  summary.png, occupancy.png, with_frontiers.png, with_candidates.png, stats.json")
    print("=" * 70)

    sim.close()


if __name__ == "__main__":
    main()
