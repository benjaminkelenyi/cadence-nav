"""Persistent 3D object hypotheses across an episode.

Accumulates detections into hypotheses and commits only to one that has been
seen, and back-projected to the same place, from several distinct poses. A
transient false positive appears once from one pose; a real object persists.

Pure geometry and bookkeeping: callers pass points already in the world frame.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np


class _Hypothesis:
    __slots__ = ("xyz", "weight", "max_conf", "max_crop_itm",
                 "poses", "last_bbox", "last_frame")

    def __init__(self, xyz, conf, crop_itm, pose_key, bbox, frame):
        self.xyz = np.asarray(xyz, np.float64).copy()
        self.weight = float(conf)
        self.max_conf = float(conf)
        self.max_crop_itm = float(crop_itm)
        self.poses = {pose_key}          # distinct agent poses that saw this
        self.last_bbox = bbox
        self.last_frame = frame

    def merge(self, xyz, conf, crop_itm, pose_key, bbox, frame):
        # confidence-weighted running centroid (stable against depth noise)
        w_old, w_new = self.weight, self.weight + conf
        self.xyz = (self.xyz * w_old + np.asarray(xyz, np.float64) * conf) / w_new
        self.weight = w_new
        self.poses.add(pose_key)
        if conf > self.max_conf:
            self.max_conf = float(conf)
            self.last_bbox = bbox
            self.last_frame = frame
        self.max_crop_itm = max(self.max_crop_itm, float(crop_itm))

    @property
    def n_views(self) -> int:
        return len(self.poses)


class ObjectPointCloudMap:
    """Per-episode store of 3D object hypotheses, one set per category.

    ``merge_eps_m`` — two world points within this horizontal distance are the
    same object. ``min_views_commit`` — distinct agent poses required before a
    hypothesis may be committed (the persistence filter).
    """

    def __init__(self, merge_eps_m: float = 0.35, min_views_commit: int = 3):
        self.merge_eps_m = float(merge_eps_m)
        self.min_views_commit = int(min_views_commit)
        self._cats: dict = {}

    def reset(self) -> None:
        self._cats = {}

    @staticmethod
    def _pose_key(pos, heading, q: float = 0.5) -> tuple:
        # quantize agent pose so re-observations from "the same spot" don't
        # inflate the distinct-view count; different teleport points → distinct.
        return (round(float(pos[0]) / q), round(float(pos[2]) / q),
                round(float(heading) / 0.5))

    def add(self, category: str, xyz, conf: float, crop_itm: float,
            agent_pos, agent_heading: float, bbox=None, frame=None) -> None:
        """Fold one detection (already in world frame) into the map."""
        pose_key = self._pose_key(agent_pos, agent_heading)
        hyps = self._cats.setdefault(category, [])
        xy = np.asarray(xyz, np.float64)[[0, 2]]
        for h in hyps:
            if np.linalg.norm(xy - h.xyz[[0, 2]]) <= self.merge_eps_m:
                h.merge(xyz, conf, crop_itm, pose_key, bbox, frame)
                return
        hyps.append(_Hypothesis(xyz, conf, crop_itm, pose_key, bbox, frame))

    def best_committable(self, category: str,
                         reachable: Optional[Callable[[np.ndarray], bool]] = None
                         ) -> Optional[dict]:
        """Highest-persistence hypothesis with >= min_views_commit distinct
        views that is (optionally) navmesh-reachable. None if none qualifies."""
        best, best_key = None, None
        for h in self._cats.get(category, []):
            if h.n_views < self.min_views_commit:
                continue
            if reachable is not None and not reachable(h.xyz):
                continue
            key = (h.n_views, h.max_conf)
            if best_key is None or key > best_key:
                best, best_key = h, key
        if best is None:
            return None
        return {"obj_xyz": best.xyz.copy(), "n_views": best.n_views,
                "confidence": best.max_conf, "max_crop_itm": best.max_crop_itm,
                "best_bbox": best.last_bbox, "best_frame": best.last_frame}

    def all_hypotheses(self, category: str) -> list:
        """Diagnostics: every hypothesis for a category as plain dicts."""
        return [{"obj_xyz": h.xyz.copy(), "n_views": h.n_views,
                 "confidence": h.max_conf} for h in self._cats.get(category, [])]
