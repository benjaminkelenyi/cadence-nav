"""Depth-based frontier detection, after Yamauchi (1997).

Integrates RGB-D frames into a 2D top-down occupancy grid, then finds free
cells bordering unobserved space and clusters them into candidate positions
that stand in for a pre-built viewpoint set.

Stateful: call ``integrate`` once per frame, then ``get_candidates``.
Pure numpy and scikit-learn, so it runs without a simulator.

The world frame is z-up and the grid lives in the world x-y plane at
``floor_z``. Cells are indexed ``[i, j]`` with ``i`` over y and ``j`` over x.
"""

from __future__ import annotations

import dataclasses
from typing import Iterable

import numpy as np


# ---------------------------------------------------------------- constants


UNKNOWN: int = 0
FREE: int = 1
OCCUPIED: int = 2


@dataclasses.dataclass
class FrontierConfig:
    """Tunables for the frontier detector."""

    # Spatial extent of the 2D grid, world coordinates (meters).
    x_min: float = -10.0
    x_max: float = 10.0
    y_min: float = -10.0
    y_max: float = 10.0
    resolution: float = 0.10   # meters per cell; 10 cm is robotics standard

    # Depth integration
    depth_min: float = 0.30    # closer than this is sensor noise / self-view
    depth_max: float = 5.00    # farther than this is unreliable
    floor_offset: float = 0.10 # surfaces below floor_z + this are "the floor itself" (FREE)
    robot_height: float = 1.80 # surfaces between floor_offset and this height count as obstacles
    floor_band: float = 0.40   # legacy parameter, retained for backwards-compat (unused if robot_height > 0)
    depth_subsample: int = 4   # only process every Nth pixel per dim → 16x speedup

    # Frontier definition
    min_unknown_neighbors: int = 1   # how many unknown neighbors to be a frontier

    # Clustering
    cluster_eps_cells: float = 5.0   # DBSCAN radius in cells (≈0.5 m at 10 cm res)
    cluster_min_samples: int = 3     # min points to form a cluster
    max_candidates: int = 12         # cap returned candidates (LLM-budget driven)


# ---------------------------------------------------------------- core class


class FrontierDetector:
    """Maintains an incremental 2D occupancy grid; emits frontier candidates."""

    def __init__(self, cfg: FrontierConfig | None = None,
                 floor_z: float = 0.0) -> None:
        self.cfg = cfg or FrontierConfig()
        self.floor_z = floor_z

        self.W = int(round((self.cfg.x_max - self.cfg.x_min) / self.cfg.resolution))
        self.H = int(round((self.cfg.y_max - self.cfg.y_min) / self.cfg.resolution))
        if self.W <= 0 or self.H <= 0:
            raise ValueError(
                f"degenerate grid extent: W={self.W} H={self.H}, "
                f"check cfg.x_min/x_max/y_min/y_max/resolution"
            )

        # uint8: UNKNOWN=0, FREE=1, OCCUPIED=2
        self.grid = np.zeros((self.H, self.W), dtype=np.uint8)
        self.frame_count = 0

    # ---------------- world ↔ grid coordinate helpers -------------------

    def world_to_cell(self, x: float, y: float) -> tuple[int, int]:
        """Map world (x, y) → (row=i, col=j)."""
        j = int((x - self.cfg.x_min) / self.cfg.resolution)
        i = int((y - self.cfg.y_min) / self.cfg.resolution)
        return i, j

    def cell_to_world(self, i: int, j: int) -> tuple[float, float]:
        """Map cell (i, j) → world (x, y) at cell center."""
        x = self.cfg.x_min + (j + 0.5) * self.cfg.resolution
        y = self.cfg.y_min + (i + 0.5) * self.cfg.resolution
        return x, y

    def _in_bounds(self, i: int, j: int) -> bool:
        return 0 <= i < self.H and 0 <= j < self.W

    # ---------------- frame integration ---------------------------------

    def integrate(
        self,
        depth: np.ndarray,
        intrinsic: np.ndarray,
        extrinsic_world_to_cam: np.ndarray,
    ) -> None:
        """Cast rays through every (subsampled) depth pixel.

        Parameters
        ----------
        depth : (H, W) float32 array, in meters (0 = invalid)
        intrinsic : (3, 3) camera intrinsic matrix (pinhole)
        extrinsic_world_to_cam : (4, 4) homogeneous world→camera transform
            (i.e. ``cam_pt = extrinsic_world_to_cam @ world_pt``).

        Each ray marks intermediate cells as FREE and the terminal cell
        as OCCUPIED, *promoting* states in a one-way order:
        UNKNOWN → FREE → OCCUPIED. Once OCCUPIED, never demoted.
        """
        # Invert to get cam→world transform (camera pose in world)
        T_cam_to_world = np.linalg.inv(extrinsic_world_to_cam)
        cam_position_world = T_cam_to_world[:3, 3]
        cam_i, cam_j = self.world_to_cell(cam_position_world[0],
                                          cam_position_world[1])

        fx, fy = intrinsic[0, 0], intrinsic[1, 1]
        cx, cy = intrinsic[0, 2], intrinsic[1, 2]

        Hd, Wd = depth.shape
        step = self.cfg.depth_subsample
        us = np.arange(0, Wd, step)
        vs = np.arange(0, Hd, step)
        uu, vv = np.meshgrid(us, vs)
        uu = uu.flatten()
        vv = vv.flatten()
        d = depth[vv, uu].astype(np.float32)

        # Filter invalid / out-of-range depth
        mask = (d > self.cfg.depth_min) & (d < self.cfg.depth_max)
        if not np.any(mask):
            self.frame_count += 1
            return
        uu, vv, d = uu[mask], vv[mask], d[mask]

        # Backproject to camera frame, then to world
        x_cam = (uu - cx) * d / fx
        y_cam = (vv - cy) * d / fy
        z_cam = d
        # homogeneous coords (N, 4)
        pts_cam = np.stack([x_cam, y_cam, z_cam, np.ones_like(z_cam)], axis=1)
        pts_world = (T_cam_to_world @ pts_cam.T).T[:, :3]

        # Ray-march every depth pixel: FREE along the ray, and OCCUPIED at the
        # endpoint only if the surface sits within the robot's height band. The
        # floor below and the ceiling above are passable, so they count as FREE.
        z_world = pts_world[:, 2]
        is_obstacle = (
            (z_world > self.floor_z + self.cfg.floor_offset) &
            (z_world < self.floor_z + self.cfg.robot_height)
        )
        pts2d = pts_world[:, :2]

        for k in range(len(pts2d)):
            x_end, y_end = pts2d[k]
            end_i, end_j = self.world_to_cell(x_end, y_end)
            self._mark_ray(cam_i, cam_j, end_i, end_j,
                           mark_endpoint_occupied=bool(is_obstacle[k]))
        self.frame_count += 1

    def _mark_ray(self, i0: int, j0: int, i1: int, j1: int,
                  mark_endpoint_occupied: bool = True) -> None:
        """Bresenham-style ray mark.

        Intermediate cells along the ray are promoted UNKNOWN→FREE.
        Endpoint is marked OCCUPIED if ``mark_endpoint_occupied=True``
        (a real surface in the navigable floor band) or FREE otherwise
        (a ceiling / high-wall hit; floor below was unobstructed).
        Already-OCCUPIED cells are never demoted: a hit beats a miss.
        """
        # Standard integer Bresenham
        di = abs(i1 - i0)
        dj = abs(j1 - j0)
        si = 1 if i0 < i1 else -1
        sj = 1 if j0 < j1 else -1
        err = di - dj

        i, j = i0, j0
        while True:
            if i == i1 and j == j1:
                if self._in_bounds(i, j):
                    if mark_endpoint_occupied:
                        self.grid[i, j] = OCCUPIED
                    elif self.grid[i, j] == UNKNOWN:
                        self.grid[i, j] = FREE
                break
            if self._in_bounds(i, j):
                if self.grid[i, j] == UNKNOWN:
                    self.grid[i, j] = FREE
                # Already-OCCUPIED stays OCCUPIED
            e2 = 2 * err
            if e2 > -dj:
                err -= dj
                i += si
            if e2 < di:
                err += di
                j += sj

    # ---------------- frontier extraction -------------------------------

    def find_frontiers(self) -> np.ndarray:
        """Return a boolean (H, W) mask of frontier cells.

        A frontier is a FREE cell with at least
        ``cfg.min_unknown_neighbors`` UNKNOWN neighbors (4-connected).
        """
        free = self.grid == FREE
        unknown = self.grid == UNKNOWN

        # 4-connected neighbor count of UNKNOWN
        up = np.zeros_like(unknown)
        up[1:, :] = unknown[:-1, :]
        down = np.zeros_like(unknown)
        down[:-1, :] = unknown[1:, :]
        left = np.zeros_like(unknown)
        left[:, 1:] = unknown[:, :-1]
        right = np.zeros_like(unknown)
        right[:, :-1] = unknown[:, 1:]
        n_unknown = up.astype(np.int8) + down + left + right

        return free & (n_unknown >= self.cfg.min_unknown_neighbors)

    def cluster_frontiers(
        self, frontier_mask: np.ndarray | None = None,
    ) -> list[tuple[float, float, int]]:
        """Cluster frontiers; return ``[(x, y, n_cells), ...]`` per cluster.

        Uses scikit-learn DBSCAN over cell indices. The world (x, y)
        returned is the cluster centroid; n_cells is the number of
        frontier cells in the cluster (a proxy for how "open" that
        boundary is — larger clusters are more compelling candidates).
        """
        try:
            from sklearn.cluster import DBSCAN
        except ImportError:
            # Fallback: each connected component is its own cluster
            return self._fallback_clusters(frontier_mask)

        if frontier_mask is None:
            frontier_mask = self.find_frontiers()
        if not frontier_mask.any():
            return []

        # Collect frontier cell (i, j) coordinates
        ii, jj = np.where(frontier_mask)
        points = np.stack([ii, jj], axis=1).astype(np.float32)

        labels = DBSCAN(
            eps=self.cfg.cluster_eps_cells,
            min_samples=self.cfg.cluster_min_samples,
        ).fit_predict(points)

        clusters: list[tuple[float, float, int]] = []
        for lbl in np.unique(labels):
            if lbl < 0:
                continue
            mask = labels == lbl
            cluster_pts = points[mask]
            ci = float(cluster_pts[:, 0].mean())
            cj = float(cluster_pts[:, 1].mean())
            x, y = self.cell_to_world(int(round(ci)), int(round(cj)))
            clusters.append((x, y, int(mask.sum())))

        # Sort by descending cluster size; trim to max_candidates
        clusters.sort(key=lambda c: -c[2])
        return clusters[: self.cfg.max_candidates]

    def _fallback_clusters(self, mask: np.ndarray | None
                           ) -> list[tuple[float, float, int]]:
        """Connected-components fallback when sklearn isn't installed."""
        if mask is None:
            mask = self.find_frontiers()
        if not mask.any():
            return []
        # Simple flood-fill connected components (4-connected)
        visited = np.zeros_like(mask, dtype=bool)
        clusters = []
        for i0 in range(self.H):
            for j0 in range(self.W):
                if not mask[i0, j0] or visited[i0, j0]:
                    continue
                stack = [(i0, j0)]
                cells = []
                while stack:
                    i, j = stack.pop()
                    if not self._in_bounds(i, j) or visited[i, j] or not mask[i, j]:
                        continue
                    visited[i, j] = True
                    cells.append((i, j))
                    stack.extend([(i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)])
                if len(cells) >= self.cfg.cluster_min_samples:
                    ci = sum(c[0] for c in cells) / len(cells)
                    cj = sum(c[1] for c in cells) / len(cells)
                    x, y = self.cell_to_world(int(round(ci)), int(round(cj)))
                    clusters.append((x, y, len(cells)))
        clusters.sort(key=lambda c: -c[2])
        return clusters[: self.cfg.max_candidates]

    # ---------------- public API for callers ----------------------------

    def get_candidates(self) -> list[tuple[float, float]]:
        """Return the current frontier candidate (x, y) positions, world coords.

        ``dynamic_graph_env`` calls this to
        replace NavGPT-2's pre-built MatterPort viewpoint set.
        """
        return [(x, y) for x, y, _ in self.cluster_frontiers()]

    # ---------------- visualization -------------------------------------

    def render_colorized(self,
                        frontiers: np.ndarray | None = None,
                        candidates: list[tuple[float, float, int]] | None = None,
                        agent_xy: tuple[float, float] | None = None,
                        ) -> np.ndarray:
        """Return an (H, W, 3) uint8 image of the current map.

        Color scheme: gray=unknown, white=free, black=occupied,
        magenta=frontier cells, green=cluster centroids,
        cyan=agent position.
        """
        img = np.full((self.H, self.W, 3), 100, dtype=np.uint8)   # gray base
        img[self.grid == FREE] = (240, 240, 240)
        img[self.grid == OCCUPIED] = (20, 20, 20)
        if frontiers is not None:
            img[frontiers] = (255, 0, 255)
        if candidates is not None:
            for x, y, _ in candidates:
                ci, cj = self.world_to_cell(x, y)
                self._draw_cross(img, ci, cj, (0, 255, 0), radius=3)
        if agent_xy is not None:
            ci, cj = self.world_to_cell(*agent_xy)
            self._draw_cross(img, ci, cj, (0, 200, 255), radius=4)
        return img

    @staticmethod
    def _draw_cross(img: np.ndarray, i: int, j: int,
                    color: tuple[int, int, int], radius: int = 3) -> None:
        H, W = img.shape[:2]
        for d in range(-radius, radius + 1):
            if 0 <= i + d < H and 0 <= j < W:
                img[i + d, j] = color
            if 0 <= i < H and 0 <= j + d < W:
                img[i, j + d] = color


# ---------------------------------------------------------------- helpers


def process_sequence(
    depth_arrays: Iterable[np.ndarray],
    extrinsics_world_to_cam: Iterable[np.ndarray],
    intrinsic: np.ndarray,
    cfg: FrontierConfig | None = None,
    floor_z: float = 0.0,
) -> FrontierDetector:
    """Convenience for offline / batch evaluation: integrate a full sequence.

    Used for visual validation
    against the Redwood Living Room 1 dataset.
    """
    det = FrontierDetector(cfg=cfg, floor_z=floor_z)
    for depth, T in zip(depth_arrays, extrinsics_world_to_cam):
        det.integrate(depth, intrinsic, T)
    return det
