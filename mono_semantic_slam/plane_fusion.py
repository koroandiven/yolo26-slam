#!/usr/bin/env python3
"""面片多帧关联融合(改进 2): 把当前帧面片与最近 N 帧面片按法向/偏移
关联, 融合成更稳定的面片, 降低逐帧独立拟合的抖动。

方法:
  - 缓存最近 N 帧的 PlanePatch(法向、偏移、内点、质心)
  - 当前帧面片与缓存面片做关联(同类 + 法向夹角 < assoc_normal_deg 且
    偏移差 < assoc_plane_dist_m)
  - 关联上的面片: 法向/偏移/质心做加权平均(按内点数加权)
  - 输出融合后的面片列表
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from mono_semantic_slam.structural_scan import PlanePatch


@dataclass
class _PlaneTrack:
    """面片跟踪(多帧融合用)。"""
    class_id: int
    normal: np.ndarray      # (3,) 单位法向
    d: float                # n·p = d
    centroid: np.ndarray    # (3,)
    points: np.ndarray      # (N,3) 子采样内点
    basis: np.ndarray       # (2,3)
    extents: np.ndarray     # (2,)
    n_inliers: int
    inlier_ratio: float
    sigma_d: float
    bbox: tuple
    n_obs: int = 1          # 观测帧数


class PlaneFusion:
    def __init__(self, max_history: int = 5, assoc_normal_deg: float = 20.0,
                 assoc_plane_dist_m: float = 0.25, min_obs: int = 2):
        self.max_history = int(max_history)
        self.assoc_normal_cos = float(np.cos(np.deg2rad(assoc_normal_deg)))
        self.assoc_plane_dist = float(assoc_plane_dist_m)
        self.min_obs = int(min_obs)
        self._tracks: List[_PlaneTrack] = []

    def fuse(self, planes: List[PlanePatch]) -> List[PlanePatch]:
        """当前帧面片与缓存面片关联融合, 返回融合后的面片列表。"""
        out = []
        used = set()
        for p in planes:
            best = None
            best_cost = None
            for i, tr in enumerate(self._tracks):
                if tr.class_id != p.class_id:
                    continue
                cos = float(tr.normal @ p.normal)
                if cos < self.assoc_normal_cos:
                    continue
                dd = abs(float(tr.normal @ p.centroid) - tr.d)
                if dd > self.assoc_plane_dist:
                    continue
                cost = dd + (1.0 - cos) * 0.5
                if best_cost is None or cost < best_cost:
                    best, best_cost = i, cost
            if best is None:
                out.append(p)
                continue
            tr = self._tracks[best]
            used.add(best)
            # 融合: 法向/偏移/质心按内点数加权平均
            w = min(tr.n_obs, 10)
            n_new = p.n_inliers
            n_old = tr.n_inliers
            normal = (tr.normal * w * n_old + p.normal * n_new) / (w * n_old + n_new)
            normal /= max(float(np.linalg.norm(normal)), 1e-9)
            d = (tr.d * w * n_old + p.d * n_new) / (w * n_old + n_new)
            centroid = (tr.centroid * w * n_old + p.centroid * n_new) / (w * n_old + n_new)
            # 点集合并(取并集子采样)
            pts = np.concatenate([tr.points, p.points], axis=0)
            if pts.shape[0] > 4000:
                sel = np.linspace(0, pts.shape[0] - 1, 4000).astype(np.int64)
                pts = pts[sel]
            out.append(PlanePatch(
                class_id=p.class_id, class_name=p.class_name,
                normal=normal, d=float(d), points=pts, centroid=centroid,
                basis=p.basis, extents=p.extents,
                n_inliers=int(tr.n_inliers + p.n_inliers),
                inlier_ratio=p.inlier_ratio,
                sigma_d=min(tr.sigma_d, p.sigma_d), bbox=p.bbox))
            tr.n_obs += 1
            tr.normal, tr.d, tr.centroid = normal, d, centroid
            tr.points = pts
            tr.n_inliers = int(tr.n_inliers + p.n_inliers)
        # 未关联上的缓存面片也输出(若观测帧数 >= min_obs)
        for i, tr in enumerate(self._tracks):
            if i in used:
                continue
            if tr.n_obs >= self.min_obs:
                out.append(PlanePatch(
                    class_id=tr.class_id, class_name="wall" if tr.class_id == 92 else "floor",
                    normal=tr.normal, d=tr.d, points=tr.points, centroid=tr.centroid,
                    basis=tr.basis, extents=tr.extents, n_inliers=tr.n_inliers,
                    inlier_ratio=1.0, sigma_d=tr.sigma_d, bbox=tr.bbox))
        # 更新缓存: 保留最近 max_history 个 track
        self._tracks = [tr for tr in self._tracks if tr.n_obs >= 1]
        if len(self._tracks) > self.max_history * 3:
            self._tracks = self._tracks[-self.max_history * 3:]
        return out

    def reset(self):
        self._tracks = []
