#!/usr/bin/env python3
"""单帧结构扫描(M1, 纯算法, 无 ROS 依赖的数学部分): 从 instance_mask +
metric depth (+ 可选灰度) 提取相机光学系面片、有限边、真实角点、支撑区
与不确定度。

输入约定:
  label  HxW uint8, 值 = class_id + 1(0=背景, 与 yolo26/seg_backend 一致)
  depth  HxW float32, 米制光轴深度(与 label 同分辨率, 由节点保证)
  gray   HxW uint8(可选, NV12 Y 平面, 供门框 LSD 线段提取)

坐标系: 相机光学系(x 右 / y 下 / z 前)。RANSAC/SVD 数学复用
plane_node._fit_plane_ransac(按 plan 第 4 节约定)。

输出:
  PlanePatch        墙/地面片(连通区 + 多轮 RANSAC, 同一连通墙区可取多个)
  EdgeObservation   有限边(墙墙/墙地交线=both_planes 支撑; 门框侧框/上沿=
                    depth 或 plane_ray 支撑; 被图像裁切的边 clipped=True,
                    只提供方向与区间约束)
  CornerObservation 真实角点(门框侧框x上沿; 墙墙地三线交点)
  StructuralScan    单帧汇总 + 各类别像素覆盖率(M0 统计)
"""
from __future__ import annotations

import os

# 必须在 numpy 导入前设置(同包内兄弟模块: OpenBLAS 自旋烧核)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - 目标环境必有 cv2
    cv2 = None

def _fit_plane_ransac(pts: np.ndarray, iters: int, thr: float, seed: int):
    """numpy RANSAC 平面拟合。pts (N,3) 相机系。
    返回 (normal, d, inlier_mask) 或 None; normal 单位向量, n·p = d。
    采样用固定种子 RNG(每帧可复现), 末端对内点再做一次 SVD 精修。
    (原 plane_node.py 的共享数学函数, 随结构链路独立保留)
    """
    n_pts = pts.shape[0]
    if n_pts < 3:
        return None
    rng = np.random.default_rng(seed)
    best_inl = None
    best_n, best_d = None, None
    best_count = -1
    for _ in range(int(iters)):
        ij = rng.integers(0, n_pts, size=3)
        p0, p1, p2 = pts[ij[0]], pts[ij[1]], pts[ij[2]]
        n_vec = np.cross(p1 - p0, p2 - p0)
        norm = float(np.linalg.norm(n_vec))
        if norm < 1e-6:
            continue
        n_vec = n_vec / norm
        d = float(n_vec @ p0)
        dist = np.abs(pts @ n_vec - d)
        inl = dist < thr
        cnt = int(inl.sum())
        if cnt > best_count:
            best_count = cnt
            best_inl = inl
            best_n, best_d = n_vec, d
    if best_inl is None or best_count < 3:
        return None
    # 内点 SVD 精修
    pin = pts[best_inl]
    c = pin.mean(axis=0)
    _, _, vh = np.linalg.svd(pin - c, full_matrices=False)
    n_vec = vh[2]
    n_vec = n_vec / max(float(np.linalg.norm(n_vec)), 1e-9)
    d = float(n_vec @ c)
    dist = np.abs(pts @ n_vec - d)
    inl = dist < thr
    return n_vec, d, inl


MIN_DEPTH_M = 0.05

# 边的支撑来源
SUPPORT_BOTH_PLANES = "both_planes"   # 两侧面片观测共同支持(墙墙/墙地交线)
SUPPORT_DEPTH = "depth"               # 框侧稳定深度支持(门框边)
SUPPORT_PLANE_RAY = "plane_ray"       # 端点像素射线 ∩ 关联墙平面(门框边)

# 边类型
EDGE_WALL_WALL = "wall_wall"
EDGE_WALL_FLOOR = "wall_floor"
EDGE_DOOR_SIDE = "door_side"
EDGE_DOOR_TOP = "door_top"

# 角点类型
CORNER_DOOR = "door_corner"
CORNER_WALL_WALL_FLOOR = "wall_wall_floor"


# ------------------------------------------------------------------ 数据结构


@dataclass(frozen=True)
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float


@dataclass
class PlanePatch:
    """墙/地面片(相机光学系)。normal 单位向量, n·p = d, 法向朝相机正则化。"""
    class_id: int
    class_name: str
    normal: np.ndarray          # (3,)
    d: float
    points: np.ndarray          # (N,3) 子采样内点
    centroid: np.ndarray        # (3,)
    basis: np.ndarray           # (2,3) 平面内正交基
    extents: np.ndarray         # (2,) 内点 5~95% 半长
    n_inliers: int
    inlier_ratio: float
    sigma_d: float              # 内点距离鲁棒 std(米)
    bbox: Tuple[int, int, int, int]  # 支撑像素包围盒 (x0,y0,x1,y1)


@dataclass
class EdgeObservation:
    """有限边(相机光学系)。p0/p1 为端点; clipped=True 表示被图像裁切,
    端点区间仅作约束、不可用于地图区间扩展。"""
    kind: str
    p0: np.ndarray              # (3,)
    p1: np.ndarray              # (3,)
    support: str
    clipped: bool
    plane_a: int = -1           # 关联面片下标(门框边为关联墙, 无则 -1)
    plane_b: int = -1
    sigma: float = 0.03         # 线位置不确定度(米)
    door_region_id: int = -1    # 门连通区域 ID(非门边或未知为 -1)

    @property
    def direction(self) -> np.ndarray:
        v = self.p1 - self.p0
        n = float(np.linalg.norm(v))
        return v / max(n, 1e-9)

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.p1 - self.p0))

    @property
    def midpoint(self) -> np.ndarray:
        return 0.5 * (self.p0 + self.p1)


@dataclass
class CornerObservation:
    """真实物理角点(相机光学系)。edge_a/edge_b 为 edges 列表下标。"""
    kind: str
    point: np.ndarray           # (3,)
    edge_a: int
    edge_b: int
    sigma: float = 0.03


@dataclass
class StructuralScan:
    stamp: float
    image_shape: Tuple[int, int]                # (h, w)
    planes: List[PlanePatch] = field(default_factory=list)
    edges: List[EdgeObservation] = field(default_factory=list)
    corners: List[CornerObservation] = field(default_factory=list)
    coverage: Dict[str, float] = field(default_factory=dict)  # 类名→像素占比

    def n_structures(self) -> int:
        return len(self.planes) + len(self.edges) + len(self.corners)


# -------------------------------------------------------------------- 工具


def _c(cfg: dict, key: str, default):
    v = cfg.get(key) if cfg else None
    return default if v is None else v


def backproject(ys: np.ndarray, xs: np.ndarray, z: np.ndarray,
                K: CameraIntrinsics) -> np.ndarray:
    """像素 + 深度 → 相机光学系 (N,3)。"""
    x = (xs.astype(np.float64) - K.cx) * z / K.fx
    y = (ys.astype(np.float64) - K.cy) * z / K.fy
    return np.stack([x, y, z.astype(np.float64)], axis=1)


def pixel_rays(us: np.ndarray, vs: np.ndarray, K: CameraIntrinsics) -> np.ndarray:
    """像素 → 单位射线方向 (N,3)。"""
    x = (us.astype(np.float64) - K.cx) / K.fx
    y = (vs.astype(np.float64) - K.cy) / K.fy
    d = np.stack([x, y, np.ones_like(x)], axis=1)
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def _make_basis(n: np.ndarray) -> np.ndarray:
    a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(n, a)
    e1 /= max(float(np.linalg.norm(e1)), 1e-9)
    e2 = np.cross(n, e1)
    return np.stack([e1, e2])


def _eroded_class_mask(label: np.ndarray, value: int, erode_px: int,
                       border_px: int) -> np.ndarray:
    """类别 mask 内部腐蚀 + 画面边界带剔除(遮挡边界与画面边界不作结构支撑)。"""
    m = (label == np.uint8(value)).astype(np.uint8)
    if border_px > 0:
        m[:border_px, :] = 0
        m[-border_px:, :] = 0
        m[:, :border_px] = 0
        m[:, -border_px:] = 0
    if erode_px > 0 and cv2 is not None:
        k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
        m = cv2.erode(m, k)
    return m


# --------------------------------------------------------------- 面片提取


def _component_points(mask: np.ndarray, depth: np.ndarray, K: CameraIntrinsics,
                      max_points: int, max_depth: float,
                      min_depth: float = MIN_DEPTH_M):
    """连通区 mask 内有效深度点反投影, 子采样到 max_points。
    返回 (pts (N,3), (ys, xs) 与子采样点对应的像素) 或 None。"""
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    z = depth[ys, xs].astype(np.float64)
    ok = np.isfinite(z) & (z > min_depth) & (z < max_depth)
    if int(ok.sum()) < 30:
        return None
    ys, xs, z = ys[ok], xs[ok], z[ok]
    # Invalid depth must not consume the sampling budget on sparse RGB-D input.
    if ys.size > max_points:
        sel = np.linspace(0, ys.size - 1, max_points).astype(np.int64)
        ys, xs, z = ys[sel], xs[sel], z[sel]
    return backproject(ys, xs, z, K), (ys, xs)


def _split_depth_support(pts: np.ndarray, pixels: Tuple[np.ndarray, np.ndarray],
                         gap: Optional[float]):
    """Experimental depth-range gap grouping of valid sampled axial Z values.

    Disabled by default (None). This is not full 3D adjacency, occlusion or
    physical identity reasoning, and may split a large slanted plane.
    Preserve original pixel order within groups and order groups by first index.
    """
    if gap is None:
        return [(pts, pixels)]
    gap = float(gap)
    if not np.isfinite(gap) or gap <= 0:
        raise ValueError("support_depth_gap_m must be None or finite and positive")
    if len(pts) == 0:
        return []
    order = np.argsort(pts[:, 2], kind="stable")
    cuts = np.flatnonzero(np.diff(pts[order, 2]) > gap) + 1
    groups = [np.sort(indices) for indices in np.split(order, cuts)]
    groups.sort(key=lambda indices: int(indices[0]))
    ys, xs = pixels
    return [(pts[indices], (ys[indices], xs[indices])) for indices in groups]


def extract_planes(label: np.ndarray, depth: np.ndarray, K: CameraIntrinsics,
                   class_ids: Dict[str, int], cfg: dict) -> List[PlanePatch]:
    """墙/地面片提取: 逐类腐蚀 → 连通区 → 多轮 RANSAC(剥离子内点)。

    class_ids: {"wall": id, "floor": id}(None 跳过)。cfg 见
    config/structural_edge_v8.yaml 的 scan 节。"""
    support_gap = _c(cfg, "support_depth_gap_m", None)
    if support_gap is not None:
        support_gap = float(support_gap)
        if not np.isfinite(support_gap) or support_gap <= 0:
            raise ValueError("support_depth_gap_m must be None or finite and positive")
    if cv2 is None:
        return []
    erode_px = int(_c(cfg, "erode_px", 5))
    border_px = int(_c(cfg, "border_px", 4))
    min_area = int(_c(cfg, "min_component_area", 400))
    max_points = int(_c(cfg, "max_points_per_plane", 4000))
    max_depth = float(_c(cfg, "max_depth_m", 10.0))
    iters = int(_c(cfg, "ransac_iters", 60))
    thr = float(_c(cfg, "inlier_thr_m", 0.04))
    min_inliers = int(_c(cfg, "min_plane_inliers", 300))
    min_ratio = float(_c(cfg, "min_inlier_ratio", 0.25))
    max_per_comp = int(_c(cfg, "max_planes_per_component", 3))
    extent_pct = float(_c(cfg, "extent_percentile", 95.0))
    seed = int(_c(cfg, "ransac_seed", 12345))

    patches: List[PlanePatch] = []
    for class_name, class_id in class_ids.items():
        if class_id is None or class_name not in ("wall", "floor"):
            continue
        m = _eroded_class_mask(label, class_id + 1, erode_px, border_px)
        n_comp, comp_lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
        for ci in range(1, n_comp):
            if int(stats[ci, cv2.CC_STAT_AREA]) < min_area:
                continue
            got = _component_points(comp_lab == ci, depth, K, max_points, max_depth)
            if got is None:
                continue
            for pts_all, (ys_all, xs_all) in _split_depth_support(*got, support_gap):
                remain = np.ones(pts_all.shape[0], dtype=bool)
                for _round in range(max_per_comp):
                    idx = np.flatnonzero(remain)
                    if idx.size < min_inliers:
                        break
                    fit = _fit_plane_ransac(pts_all[idx], iters, thr,
                                            seed + len(patches) * 97 + _round)
                    if fit is None:
                        break
                    n_vec, d, inl_sub = fit
                    n_in = int(inl_sub.sum())
                    if n_in < min_inliers or n_in / float(idx.size) < min_ratio:
                        break
                    inl_idx = idx[inl_sub]
                    pin = pts_all[inl_idx]
                    # 截尾精修: 剔出 >2xMAD 的尾点(角隅处相邻面污染)后二次 SVD
                    resid0 = np.abs(pin @ n_vec - d)
                    mad0 = 1.4826 * float(np.median(resid0))
                    trim = resid0 <= max(2.0 * mad0, 0.5 * thr)
                    if int(trim.sum()) >= min_inliers:
                        pin = pin[trim]
                        inl_idx = inl_idx[trim]
                    n_in = int(pin.shape[0])
                    if n_in < min_inliers or n_in / float(idx.size) < min_ratio:
                        break
                    # A refit can move retained points outside thr; require stable support.
                    stable = False
                    for _refine in range(5):
                        center = pin.mean(axis=0)
                        _, _, vh = np.linalg.svd(pin - center, full_matrices=False)
                        n_vec = vh[2]
                        n_vec = n_vec / max(float(np.linalg.norm(n_vec)), 1e-9)
                        d = float(n_vec @ center)
                        keep = np.abs(pin @ n_vec - d) < thr
                        pin = pin[keep]
                        inl_idx = inl_idx[keep]
                        n_in = int(pin.shape[0])
                        if n_in < min_inliers or n_in / float(idx.size) < min_ratio:
                            break
                        if bool(keep.all()):
                            stable = True
                            break
                    if not stable:
                        break
                    # 法向朝相机正则化(n·center < 0)
                    if float(n_vec @ center) > 0:
                        n_vec, d = -n_vec, -d
                    basis = _make_basis(n_vec)
                    uv = (pin - center) @ basis.T
                    lo = np.percentile(uv, 100.0 - extent_pct, axis=0)
                    hi = np.percentile(uv, extent_pct, axis=0)
                    extents = np.maximum((hi - lo) * 0.5, 0.1)
                    resid = np.abs(pin @ n_vec - d)
                    mad = float(np.median(resid))
                    sigma_d = max(1.4826 * mad, 0.005)
                    ys_in, xs_in = ys_all[inl_idx], xs_all[inl_idx]
                    bbox = (int(xs_in.min()), int(ys_in.min()),
                            int(xs_in.max()), int(ys_in.max()))
                    patches.append(PlanePatch(
                        class_id=int(class_id), class_name=class_name,
                        normal=n_vec, d=float(d), points=pin, centroid=center,
                        basis=basis, extents=extents, n_inliers=n_in,
                        inlier_ratio=n_in / float(idx.size), sigma_d=sigma_d,
                        bbox=bbox))
                    remain[inl_idx] = False
    return patches


# ------------------------------------------------------- 平面交线(墙墙/墙地)


def intersect_plane_pairs(patches: List[PlanePatch], cfg: dict,
                          diagnostics: Optional[List[dict]] = None
                          ) -> List[EdgeObservation]:
    """相邻非平行平面对解交线, 只保留两侧观测真正支持的共同可见区间。

    diagnostics 为可选输出列表: 每对 wall/floor 面片记录一条拒绝或接受原因
    (parallel/degenerate/support_missing/overlap_short/accepted), 供离线诊断
    plane_no_edge 使用。默认 None 时行为与输出完全不变。"""
    min_cos = float(np.cos(np.deg2rad(float(_c(cfg, "intersect_min_angle_deg", 20.0)))))
    support_dist = float(_c(cfg, "line_support_dist_m", 0.12))
    min_len = float(_c(cfg, "min_edge_len_m", 0.3))
    edges: List[EdgeObservation] = []
    n = len(patches)
    for i in range(n):
        for j in range(i + 1, n):
            pa, pb = patches[i], patches[j]
            kinds = {pa.class_name, pb.class_name}
            if kinds == {"wall", "floor"}:
                kind = EDGE_WALL_FLOOR
            elif kinds == {"wall"}:
                kind = EDGE_WALL_WALL
            else:
                continue
            na, nb = pa.normal, pb.normal
            cos_ab = abs(float(na @ nb))
            angle_deg = float(np.degrees(np.arccos(np.clip(cos_ab, 0.0, 1.0))))
            base = {"a": i, "b": j, "kind_a": pa.class_name,
                    "kind_b": pb.class_name, "edge_kind": kind,
                    "angle_deg": angle_deg}
            if cos_ab > min_cos:
                if diagnostics is not None:
                    diagnostics.append({**base, "reason": "parallel"})
                continue  # 近平行, 无稳定交线
            u = np.cross(na, nb)
            u /= max(float(np.linalg.norm(u)), 1e-9)
            # 交线上一点: 两平面方程的最小范数解
            A = np.stack([na, nb])
            G = A @ A.T
            if abs(np.linalg.det(G)) < 1e-9:
                if diagnostics is not None:
                    diagnostics.append({**base, "reason": "degenerate"})
                continue
            lam = np.linalg.solve(G, np.array([pa.d, pb.d]))
            p_line = A.T @ lam
            # 两侧内点到线距离 < support_dist 的点投影区间(5~95%)
            intervals, near_counts = [], []
            for patch in (pa, pb):
                rel = patch.points - p_line
                along = rel @ u
                perp = rel - np.outer(along, u)
                near = np.linalg.norm(perp, axis=1) < support_dist
                near_counts.append(int(near.sum()))
                if int(near.sum()) < 10:
                    intervals.append(None)
                    continue
                t = along[near]
                intervals.append((float(np.percentile(t, 5)),
                                  float(np.percentile(t, 95))))
            if intervals[0] is None or intervals[1] is None:
                if diagnostics is not None:
                    diagnostics.append({**base, "reason": "support_missing",
                                        "near_a": near_counts[0],
                                        "near_b": near_counts[1]})
                continue
            overlap = min(intervals[0][1], intervals[1][1]) - \
                max(intervals[0][0], intervals[1][0])
            if overlap < min_len:
                if diagnostics is not None:
                    diagnostics.append({**base, "reason": "overlap_short",
                                        "near_a": near_counts[0],
                                        "near_b": near_counts[1],
                                        "overlap_m": float(overlap),
                                        "interval_a": intervals[0],
                                        "interval_b": intervals[1]})
                continue
            if diagnostics is not None:
                diagnostics.append({**base, "reason": "accepted",
                                    "near_a": near_counts[0],
                                    "near_b": near_counts[1],
                                    "overlap_m": float(overlap),
                                    "interval_a": intervals[0],
                                    "interval_b": intervals[1]})
            lo = max(intervals[0][0], intervals[1][0])
            hi = min(intervals[0][1], intervals[1][1])
            sigma = max(pa.sigma_d, pb.sigma_d)
            edges.append(EdgeObservation(
                kind=kind, p0=p_line + u * lo, p1=p_line + u * hi,
                support=SUPPORT_BOTH_PLANES, clipped=False,
                plane_a=i, plane_b=j, sigma=sigma))
    return edges


# --------------------------------------------------------------- 门框边提取


def _line_angle_kind(dx: float, dy: float, side_deg: float, top_deg: float):
    """按 2D 方向分类门框边: 近竖直=侧框, 近水平=上沿。"""
    ang = abs(float(np.degrees(np.arctan2(dy, dx))))  # [0,180]
    if ang > 90.0:
        ang = 180.0 - ang
    # ang: 0=水平, 90=竖直
    if ang >= 90.0 - side_deg:
        return EDGE_DOOR_SIDE
    if ang <= top_deg:
        return EDGE_DOOR_TOP
    return None


def _depth_along_segment(depth: np.ndarray, u0: float, v0: float,
                         u1: float, v1: float, K: CameraIntrinsics,
                         max_depth: float, support_min: float,
                         spread_max: float):
    """沿线段采样深度, 鲁棒线性拟合 z(t)。排除两侧深度混合(玻璃/反光/
    遮挡过渡带)。返回 (z0, z1, ok)。"""
    n_s = max(8, int(np.hypot(u1 - u0, v1 - v0) / 3.0))
    ts = np.linspace(0.0, 1.0, n_s)
    us = u0 + (u1 - u0) * ts
    vs = v0 + (v1 - v0) * ts
    h, w = depth.shape
    ui = np.clip(np.round(us).astype(int), 0, w - 1)
    vi = np.clip(np.round(vs).astype(int), 0, h - 1)
    z = depth[vi, ui].astype(np.float64)
    ok = np.isfinite(z) & (z > MIN_DEPTH_M) & (z < max_depth)
    if ok.mean() < support_min:
        return 0.0, 0.0, False
    t_ok, z_ok = ts[ok], z[ok]
    p25, p75 = np.percentile(z_ok, [25, 75])
    if p75 - p25 > spread_max:
        return 0.0, 0.0, False  # 深度两侧混合, 排除
    # MAD 剔野点后一次最小二乘
    med = np.median(z_ok)
    mad = np.median(np.abs(z_ok - med)) * 1.4826 + 1e-6
    keep = np.abs(z_ok - med) < 3.0 * mad
    if keep.sum() < max(4, int(0.5 * ok.sum())):
        return 0.0, 0.0, False
    a, b = np.polyfit(t_ok[keep], z_ok[keep], 1)
    resid = np.abs(z_ok[keep] - (a * t_ok[keep] + b))
    if float(np.median(resid)) > spread_max:
        return 0.0, 0.0, False
    return float(b), float(a + b), True


def _ray_plane_segment(u0, v0, u1, v1, K: CameraIntrinsics, patch: PlanePatch,
                       min_ray_cos: float, max_depth: float):
    """框与墙近平面时: 端点像素射线 ∩ 墙平面。返回 (p0, p1) 或 None。"""
    rays = pixel_rays(np.array([u0, u1]), np.array([v0, v1]), K)
    pts = []
    for r in rays:
        cos = float(patch.normal @ r)
        if abs(cos) < min_ray_cos:
            return None  # 射线与平面近平行, 排除
        t = patch.d / cos
        if t < MIN_DEPTH_M or t > max_depth:
            return None
        pts.append(r * t)
    return pts[0], pts[1]


def extract_door_edges(gray: Optional[np.ndarray], label: np.ndarray,
                       depth: np.ndarray, K: CameraIntrinsics,
                       wall_patches: List[PlanePatch], plane_offset: int,
                       door_id: Optional[int], cfg: dict
                       ) -> List[EdgeObservation]:
    """门区从 Y 平面提取线段, 在候选区域及邻域搜索侧框和上沿。

    gray 为 None 或 LSD 不可用时返回空。plane_offset 为 wall_patches 在
    全帧 planes 列表中的起始下标(写回 plane_a)。"""
    if gray is None or cv2 is None or door_id is None:
        return []
    if not hasattr(cv2, "createLineSegmentDetector"):
        return []
    max_depth = float(_c(cfg, "max_depth_m", 10.0))
    margin_px = int(_c(cfg, "door_search_margin_px", 32))
    min_len_px = float(_c(cfg, "lsd_min_len_px", 24))
    side_deg = float(_c(cfg, "door_side_max_angle_deg", 25.0))
    top_deg = float(_c(cfg, "door_top_max_angle_deg", 25.0))
    support_min = float(_c(cfg, "door_depth_support_min", 0.6))
    spread_max = float(_c(cfg, "door_depth_spread_m", 0.25))
    min_ray_cos = float(_c(cfg, "min_ray_cos", 0.25))
    border_px = int(_c(cfg, "border_px", 4))

    door = (label == np.uint8(door_id + 1)).astype(np.uint8)
    if int(door.sum()) < int(_c(cfg, "door_min_pixels", 200)):
        return []
    dist, region_labels = cv2.distanceTransformWithLabels(
        1 - door, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_CCOMP)
    door_pixels = door.astype(bool)
    top_max_by_region = {}
    top_band_ratio = float(_c(cfg, "door_top_band_ratio", 0.4))
    for region_id in np.unique(region_labels[door_pixels]):
        region_ys = np.nonzero(door_pixels & (region_labels == region_id))[0]
        if region_ys.size:
            db_h = max(float(region_ys.max() - region_ys.min()), 1.0)
            top_max_by_region[int(region_id)] = float(region_ys.min()) + top_band_ratio * db_h

    lsd = cv2.createLineSegmentDetector(0)
    lines, _widths, _prec, _nfa = lsd.detect(gray)
    if lines is None:
        return []
    h, w = gray.shape
    edges: List[EdgeObservation] = []
    for line in lines.reshape(-1, 4):
        x0, y0, x1, y1 = [float(v) for v in line]
        seg_len = float(np.hypot(x1 - x0, y1 - y0))
        if seg_len < min_len_px:
            continue
        kind = _line_angle_kind(x1 - x0, y1 - y0, side_deg, top_deg)
        if kind is None:
            continue
        mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        mi_x = int(np.clip(round(mx), 0, w - 1))
        mi_y = int(np.clip(round(my), 0, h - 1))
        if float(dist[mi_y, mi_x]) > margin_px:
            continue  # 不在门区邻域
        n_region_samples = max(2, int(seg_len / 3.0) + 1)
        sample_us = np.clip(np.round(np.linspace(
            x0, x1, n_region_samples)).astype(int), 0, w - 1)
        sample_vs = np.clip(np.round(np.linspace(
            y0, y1, n_region_samples)).astype(int), 0, h - 1)
        region_ids = np.unique(region_labels[sample_vs, sample_us])
        region_ids = region_ids[region_ids > 0]
        if region_ids.size != 1:
            continue
        region_id = int(region_ids[0])
        if int(region_labels[mi_y, mi_x]) != region_id:
            continue
        if kind == EDGE_DOOR_TOP and my > top_max_by_region.get(region_id, -1.0):
            continue  # 上沿须在门区顶带内(排除地面交界伪边)
        clipped = (min(x0, x1) < border_px + 2 or max(x0, x1) > w - border_px - 3
                   or min(y0, y1) < border_px + 2 or max(y0, y1) > h - border_px - 3)
        z0, z1, ok = _depth_along_segment(
            depth, x0, y0, x1, y1, K, max_depth, support_min, spread_max)
        support = SUPPORT_DEPTH
        if ok:
            p0, p1 = backproject(
                np.array([y0, y1]), np.array([x0, x1]), np.array([z0, z1]), K)
        else:
            # 框与墙近平面: 端点射线 ∩ 关联墙平面(取 2D 上最近的墙面片)
            p0 = p1 = None
            best = None
            best_d2 = None
            for pi, patch in enumerate(wall_patches):
                bx0, by0, bx1, by1 = patch.bbox
                if not (bx0 - margin_px <= mx <= bx1 + margin_px
                        and by0 - margin_px <= my <= by1 + margin_px):
                    continue
                cwx, cwy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
                d2 = (cwx - mx) ** 2 + (cwy - my) ** 2
                if best_d2 is None or d2 < best_d2:
                    best_d2, best = d2, pi
            if best is not None:
                got = _ray_plane_segment(x0, y0, x1, y1, K,
                                         wall_patches[best], min_ray_cos, max_depth)
                if got is not None:
                    p0, p1 = got
                    support = SUPPORT_PLANE_RAY
            if p0 is None:
                continue  # 无支撑, 排除
        if float(np.linalg.norm(p1 - p0)) < float(_c(cfg, "min_edge_len_m", 0.3)):
            continue
        edges.append(EdgeObservation(
            kind=kind, p0=p0, p1=p1, support=support, clipped=bool(clipped),
            plane_a=(plane_offset + best) if support == SUPPORT_PLANE_RAY and best is not None else -1,
            plane_b=-1, sigma=0.03 if support == SUPPORT_DEPTH else 0.05,
            door_region_id=region_id))
    return edges


# ------------------------------------------------------------------ 角点


def _line_closest_point(p0: np.ndarray, u: np.ndarray,
                        q0: np.ndarray, v: np.ndarray):
    """两 3D 直线最近点对的中点与间隙。返回 (point, gap, t, s)。"""
    w0 = p0 - q0
    a = float(u @ u)
    b = float(u @ v)
    c = float(v @ v)
    d = float(u @ w0)
    e = float(v @ w0)
    den = a * c - b * b
    if den < 1e-9:
        return None
    t = (b * e - c * d) / den
    s = (a * e - b * d) / den
    pa = p0 + u * t
    pb = q0 + v * s
    return 0.5 * (pa + pb), float(np.linalg.norm(pa - pb)), t, s


def find_corners(edges: List[EdgeObservation], cfg: dict
                 ) -> List[CornerObservation]:
    """两条受支持边相交形成的物理角: 门框侧框×上沿; 共享墙面的
    墙墙边×墙地边三线交点。门角须同连通区域、未裁切且交点位于两端部。"""
    max_gap = float(_c(cfg, "door_corner_max_gap_m", 0.15))
    endpoint_tol = float(_c(cfg, "door_corner_endpoint_tol_m", 0.1))
    corners: List[CornerObservation] = []
    n = len(edges)
    for i in range(n):
        for j in range(i + 1, n):
            ea, eb = edges[i], edges[j]
            kinds = {ea.kind, eb.kind}
            door_pair = kinds == {EDGE_DOOR_SIDE, EDGE_DOOR_TOP}
            if door_pair:
                if ea.clipped or eb.clipped:
                    continue
                if (ea.door_region_id < 0
                        or ea.door_region_id != eb.door_region_id):
                    continue
                kind = CORNER_DOOR
            elif kinds == {EDGE_WALL_WALL, EDGE_WALL_FLOOR} and (
                    ea.plane_a in (eb.plane_a, eb.plane_b)
                    or ea.plane_b in (eb.plane_a, eb.plane_b)):
                kind = CORNER_WALL_WALL_FLOOR
            else:
                continue
            ua, ub = ea.direction, eb.direction
            got = _line_closest_point(ea.midpoint, ua, eb.midpoint, ub)
            if got is None:
                continue
            point, gap, t, s = got
            if gap > max_gap:
                continue
            la, lb = ea.length, eb.length
            ha, hb = 0.5 * la, 0.5 * lb
            interval_tol = endpoint_tol if door_pair else 0.1
            if abs(t) > ha + interval_tol or abs(s) > hb + interval_tol:
                continue
            if door_pair and (abs(abs(t) - ha) > endpoint_tol
                              or abs(abs(s) - hb) > endpoint_tol):
                continue
            corners.append(CornerObservation(
                kind=kind, point=point, edge_a=i, edge_b=j,
                sigma=max(ea.sigma, eb.sigma)))
    return corners


# ------------------------------------------------------------- 扫描总入口


def build_scan(stamp: float, label: np.ndarray, depth: np.ndarray,
               gray: Optional[np.ndarray], K: CameraIntrinsics,
               class_ids: Dict[str, Optional[int]], cfg: dict,
               diagnostics: Optional[Dict[str, object]] = None) -> StructuralScan:
    """单帧结构扫描总入口。class_ids: {"wall","floor","door","ceiling",
    "column"} → class_id 或 None(未检出/未配置)。

    diagnostics 非 None 时写入 plane_pairs(逐对拒绝原因)和门区统计;
    不改变面片/边/角或生产调用行为。"""
    cfg_scan = cfg.get("scan", cfg) if isinstance(cfg, dict) else {}
    pair_diag = [] if diagnostics is not None else None
    planes = extract_planes(label, depth, K, class_ids, cfg_scan)
    edges = intersect_plane_pairs(planes, cfg_scan, diagnostics=pair_diag)
    wall_idx = [i for i, p in enumerate(planes) if p.class_name == "wall"]
    wall_patches = [planes[i] for i in wall_idx]
    door_edges = extract_door_edges(
        gray, label, depth, K, wall_patches, wall_idx[0] if wall_idx else 0,
        class_ids.get("door"), cfg_scan)
    # extract_door_edges 以 wall_patches 的局部下标写 plane_a, 需映射回全局
    for e in door_edges:
        if e.support == SUPPORT_PLANE_RAY and e.plane_a >= 0:
            local = e.plane_a - (wall_idx[0] if wall_idx else 0)
            e.plane_a = wall_idx[local] if 0 <= local < len(wall_idx) else -1
    edges.extend(door_edges)
    corners = find_corners(edges, cfg_scan)
    if diagnostics is not None:
        door_id = class_ids.get("door")
        diagnostics["plane_pairs"] = pair_diag
        diagnostics["door_pixels"] = (int((label == np.uint8(door_id + 1)).sum())
                                      if door_id is not None else 0)
        diagnostics["door_edge_kinds"] = [e.kind for e in door_edges]
    coverage = {}
    total = float(label.size)
    for name, cid in class_ids.items():
        if cid is not None:
            coverage[name] = float(int((label == np.uint8(cid + 1)).sum())) / total
    return StructuralScan(stamp=stamp, image_shape=(int(label.shape[0]), int(label.shape[1])),
                          planes=planes, edges=edges, corners=corners,
                          coverage=coverage)


def transform_scan(scan: StructuralScan, T_wc: np.ndarray) -> StructuralScan:
    """扫描几何整体变换到世界系(T_wc: p_w = R p_c + t)。返回新对象。"""
    R = T_wc[:3, :3]
    t = T_wc[:3, 3]
    planes = []
    for p in scan.planes:
        n_w = R @ p.normal
        n_w /= max(float(np.linalg.norm(n_w)), 1e-9)
        c_w = R @ p.centroid + t
        planes.append(PlanePatch(
            class_id=p.class_id, class_name=p.class_name, normal=n_w,
            d=float(n_w @ c_w), points=p.points @ R.T + t, centroid=c_w,
            basis=p.basis @ R.T, extents=p.extents, n_inliers=p.n_inliers,
            inlier_ratio=p.inlier_ratio, sigma_d=p.sigma_d, bbox=p.bbox))
    edges = []
    for e in scan.edges:
        edges.append(EdgeObservation(
            kind=e.kind, p0=R @ e.p0 + t, p1=R @ e.p1 + t, support=e.support,
            clipped=e.clipped, plane_a=e.plane_a, plane_b=e.plane_b, sigma=e.sigma,
            door_region_id=e.door_region_id))
    corners = [CornerObservation(kind=c.kind, point=R @ c.point + t,
                                 edge_a=c.edge_a, edge_b=c.edge_b, sigma=c.sigma)
               for c in scan.corners]
    return StructuralScan(stamp=scan.stamp, image_shape=scan.image_shape,
                          planes=planes, edges=edges, corners=corners,
                          coverage=dict(scan.coverage))


def sample_scan_cloud(scan: StructuralScan, step_m: float = 0.05) -> np.ndarray:
    """候选边按步长采样 + 角点 → (N,3) float32(评估传感器用的单帧点云)。"""
    pts = []
    for e in scan.edges:
        n = max(2, int(e.length / max(step_m, 1e-3)) + 1)
        ts = np.linspace(0.0, 1.0, n)
        pts.append(e.p0[None, :] * (1 - ts[:, None]) + e.p1[None, :] * ts[:, None])
    for c in scan.corners:
        pts.append(c.point[None, :])
    if not pts:
        return np.zeros((0, 3), dtype=np.float32)
    return np.concatenate(pts, axis=0).astype(np.float32)
