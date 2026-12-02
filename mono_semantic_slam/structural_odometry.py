#!/usr/bin/env python3
"""结构里程计(M2, 纯算法): 陀螺旋转先验 + 当前扫描与最近跟踪良好关键帧
的鲁棒配准, 输出带状态与协方差的六自由度位姿。

约定:
  T_odom_cam (4x4): p_world = R @ p_cam + t, 相机光学系 → 局部世界系。
  首帧以相机原点 + 初始化的重力方向(IMU 加速度计, 缺失时单位阵)建局部系。
  位姿增量用世界系左乘扰动 δξ=[δρ; δφ]: T ← Exp(δξ) @ T。
  协方差 6x6 顺序 [x, y, z, rx, ry, rz](与 ROS Odometry 一致)。

位姿目标(plan 第 3 节): 点到面 + 点到线 + 物理角点对点 + 陀螺相对旋转
四项, 按观测不确定度加权, Huber 鲁棒核, 每面片采样权重上限。由归一化
信息矩阵特征谱判弱约束方向, 结合内点/残差/IMU 覆盖/创新决定状态机
INIT / TRACKING / DEGRADED / LOST; 仅 TRACKING 允许写永久图。
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from mono_semantic_slam.structural_scan import (
    EDGE_DOOR_SIDE, EDGE_DOOR_TOP, StructuralScan, transform_scan,
)

STATE_INIT = "INIT"
STATE_TRACKING = "TRACKING"
STATE_DEGRADED = "DEGRADED"
STATE_LOST = "LOST"

_DOOR_KINDS = (EDGE_DOOR_SIDE, EDGE_DOOR_TOP)


# --------------------------------------------------------------- SO3 / SE3


def skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]],
                     [v[2], 0.0, -v[0]],
                     [-v[1], v[0], 0.0]])


def exp_so3(w: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3) + skew(w)
    a = w / th
    K = skew(a)
    return np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K)


def log_so3(R: np.ndarray) -> np.ndarray:
    cos = (float(np.trace(R)) - 1.0) * 0.5
    cos = min(1.0, max(-1.0, cos))
    th = float(np.arccos(cos))
    if th < 1e-9:
        return np.zeros(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return w * (th / (2.0 * np.sin(th)))


def quat_from_R(R: np.ndarray) -> Tuple[float, float, float, float]:
    """旋转矩阵 → 四元数 (x, y, z, w)。"""
    tr = float(np.trace(R))
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        return ((R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s,
                (R[1, 0] - R[0, 1]) / s, 0.25 * s)
    i = int(np.argmax([R[0, 0], R[1, 1], R[2, 2]]))
    if i == 0:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        return (0.25 * s, (R[0, 1] + R[1, 0]) / s,
                (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s)
    if i == 1:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        return ((R[0, 1] + R[1, 0]) / s, 0.25 * s,
                (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s)
    s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
    return ((R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s,
            0.25 * s, (R[1, 0] - R[0, 1]) / s)


def exp_se3_left(delta: np.ndarray, T: np.ndarray) -> np.ndarray:
    """世界系左乘扰动: R' = Exp(δφ) R, t' = Exp(δφ) t + δρ。"""
    dR = exp_so3(delta[3:6])
    out = np.eye(4)
    out[:3, :3] = dR @ T[:3, :3]
    out[:3, 3] = dR @ T[:3, 3] + delta[:3]
    return out


def _c(cfg: dict, key: str, default):
    v = cfg.get(key) if cfg else None
    return default if v is None else v


# ------------------------------------------------------------ 陀螺积分器


class GyroIntegrator:
    """陀螺积分与静止重力/零偏估计。静止判据使用窗口方差和加速度模长，
    因而原始零偏大于 ``gyro_static_thresh`` 也能完成 bootstrap。"""

    def __init__(self, cfg: dict):
        self.R_e = np.eye(3)
        self.bias = np.zeros(3)
        self.static_thresh = float(_c(cfg, "gyro_static_thresh", 0.05))
        self.bias_alpha = float(_c(cfg, "gyro_bias_alpha", 0.01))
        self.gravity_window_s = float(_c(cfg, "gravity_window_s", 0.5))
        self.static_window_s = float(_c(cfg, "gyro_static_window_s",
                                          self.gravity_window_s))
        self.static_min_samples = int(_c(cfg, "gyro_static_min_samples", 5))
        self.static_min_span_s = float(_c(cfg, "gyro_static_min_span_s", 0.2))
        self.static_std_thresh = float(_c(cfg, "gyro_static_std_thresh", 0.02))
        self.static_max_gap_s = float(_c(cfg, "gyro_static_max_gap_s", 0.08))
        self.max_gap_s = float(_c(cfg, "gyro_max_gap_s", 0.08))
        self.min_coverage = float(_c(cfg, "gyro_min_coverage", 0.5))
        self.gravity_min_coverage = float(_c(cfg, "gravity_min_coverage", 0.5))
        self.gravity_expected = float(_c(cfg, "gravity_expected_mps2", 9.81))
        self.gravity_tolerance = float(_c(cfg, "gravity_tolerance_mps2", 2.0))
        self.gravity_max_std = float(_c(cfg, "gravity_max_std_mps2", 0.5))
        maxlen = int(_c(cfg, "gyro_buffer", 4000))
        self.samples = deque(maxlen=maxlen)
        self.n_bias = 0

    def set_extrinsic(self, R_imu_to_cam: np.ndarray):
        R = np.asarray(R_imu_to_cam, dtype=np.float64)
        if R.shape != (3, 3) or not np.all(np.isfinite(R)):
            raise ValueError("IMU extrinsic must be a finite 3x3 rotation matrix")
        gram = R.T @ R
        if np.linalg.det(R) <= 0.0 or np.linalg.norm(gram - np.eye(3)) > 0.01:
            raise ValueError("IMU extrinsic must be close to a proper rotation")
        if np.allclose(gram, np.eye(3), rtol=0.0, atol=1e-12):
            self.R_e = R.copy()
            return
        # Rounded calibration must not introduce scale in every relative rotation.
        U, _, Vt = np.linalg.svd(R)
        self.R_e = U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt

    @staticmethod
    def _std(a: np.ndarray) -> float:
        if a.shape[0] < 2:
            return float("inf")
        return float(np.max(np.std(a, axis=0, ddof=1)))

    @staticmethod
    def _max_gap(samples) -> float:
        if len(samples) < 2:
            return float("inf")
        ts = [s[0] for s in samples]
        return float(max(np.diff(ts)))

    def _update_static_bias(self):
        t1 = self.samples[-1][0]
        win = [s for s in self.samples if t1 - self.static_window_s <= s[0] <= t1]
        if len(win) < self.static_min_samples \
                or win[-1][0] - win[0][0] < self.static_min_span_s \
                or self._max_gap(win) > self.static_max_gap_s:
            return
        w = np.asarray([s[1] for s in win])
        a = np.asarray([s[2] for s in win])
        mean_a = np.mean(a, axis=0)
        if self._std(w) > self.static_std_thresh \
                or self._std(a) > self.gravity_max_std \
                or abs(float(np.linalg.norm(mean_a)) - self.gravity_expected) \
                > self.gravity_tolerance:
            return
        target = np.mean(w, axis=0)
        if self.n_bias == 0:
            self.bias = target.copy()
        else:
            self.bias = (1.0 - self.bias_alpha) * self.bias + self.bias_alpha * target
        self.n_bias += 1

    def add(self, stamp: float, omega, accel):
        w = np.asarray(omega, dtype=np.float64).reshape(3)
        a = np.asarray(accel, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(w)) or not np.all(np.isfinite(a)) \
                or not np.isfinite(stamp):
            return
        self.samples.append((float(stamp), w, a))
        self._update_static_bias()

    def ready(self) -> bool:
        if len(self.samples) < 2:
            return False
        return (self.samples[-1][0] - self.samples[0][0]) > 0.02

    def _integrate(self, t0: float, t1: float):
        duration = t1 - t0
        if duration <= 0.0 or len(self.samples) < 2:
            return np.eye(3), 0.0, False
        pts = [(s[0], s[1]) for s in sorted(self.samples, key=lambda s: s[0])]
        R = np.eye(3)
        covered = 0.0
        gap_ok = True
        for (ta, wa), (tb, wb) in zip(pts[:-1], pts[1:]):
            lo, hi = max(ta, t0), min(tb, t1)
            if hi <= lo:
                continue
            if tb - ta > self.max_gap_s:
                gap_ok = False
            dt = hi - lo
            wm = 0.5 * (wa + wb) - self.bias
            R = R @ exp_so3(wm * dt)
            covered += dt
        cov = min(1.0, covered / duration)
        return R, cov, gap_ok and cov >= self.min_coverage

    def relative_rotation(self, t0: float, t1: float):
        """返回相机系右乘相对旋转与真实区间覆盖率；大 gap 不接受先验。"""
        R, cov, valid = self._integrate(t0, t1)
        if not valid:
            return None, cov
        return self.R_e @ R @ self.R_e.T, cov

    def gravity_up_cam(self, t: float, window: Optional[float] = None):
        """仅用覆盖充分、采样连续且比力接近静止重力的窗口估计上方向。"""
        if len(self.samples) < 3:
            return None
        win_s = self.gravity_window_s if window is None else float(window)
        ordered = sorted(self.samples, key=lambda s: s[0])
        win = [s for s in ordered if abs(s[0] - t) <= win_s]
        if len(win) < 3 or self._max_gap(win) > self.max_gap_s:
            return None
        lo = max(t - win_s, ordered[0][0])
        hi = min(t + win_s, ordered[-1][0])
        available = hi - lo
        if available <= 0.0:
            return None
        cov = (win[-1][0] - win[0][0]) / available
        if cov < self.gravity_min_coverage:
            return None
        acc = np.asarray([s[2] for s in win])
        if self._std(acc) > self.gravity_max_std:
            return None
        a = np.mean(acc, axis=0)
        n = float(np.linalg.norm(a))
        if abs(n - self.gravity_expected) > self.gravity_tolerance:
            return None
        up = self.R_e @ (a / n)
        up /= max(float(np.linalg.norm(up)), 1e-9)
        return up

    def coverage(self, t0: float, t1: float) -> float:
        return self._integrate(t0, t1)[1]


# --------------------------------------------------------------- 位姿输出


@dataclass
class PoseEstimate:
    stamp: float
    T: np.ndarray                     # 4x4 T_odom_cam
    cov: np.ndarray                   # 6x6 [x y z rx ry rz]
    state: str
    n_matches: int                    # 优化前的一对一关联图元数
    rms: float                        # 后验内点的未加权几何 RMS；无内点为 NaN
    weak_dir: np.ndarray              # 联合信息最弱方向的兼容三维表示
    weak_ratio: float                 # 联合信息固定物理尺度的奇异值比
    allow_map_update: bool
    keyframe_id: int
    keyframe_created: bool
    wall_constrained: bool            # 兼容字段：现在等于最终 trusted
    gyro_coverage: float
    decision_reason: str = ""
    n_candidates: int = 0
    n_plane_candidates: int = 0
    n_line_candidates: int = 0
    n_corner_candidates: int = 0
    n_plane_matches: int = 0
    n_line_matches: int = 0
    n_corner_matches: int = 0
    n_posterior_inliers: int = 0
    n_plane_inliers: int = 0
    n_line_inliers: int = 0
    n_corner_inliers: int = 0
    n_independent_inliers: int = 0
    n_independent_plane_inliers: int = 0
    n_independent_line_inliers: int = 0
    n_independent_corner_inliers: int = 0
    geometry_spectrum: np.ndarray = field(default_factory=lambda: np.zeros(6))
    joint_spectrum: np.ndarray = field(default_factory=lambda: np.zeros(6))
    independent_spectrum: np.ndarray = field(default_factory=lambda: np.zeros(6))
    geometry_weak_ratio: float = 0.0
    joint_weak_ratio: float = 0.0
    independent_weak_ratio: float = 0.0
    weak_mode: np.ndarray = field(default_factory=lambda: np.zeros(6))
    geometry_weak_mode: np.ndarray = field(default_factory=lambda: np.zeros(6))
    independent_weak_mode: np.ndarray = field(default_factory=lambda: np.zeros(6))
    translation_innovation_m: float = float("nan")
    rotation_innovation_rad: float = float("nan")
    translation_innovation_mps: float = float("nan")
    rotation_innovation_radps: float = float("nan")
    trusted: bool = False
    independent_trusted: bool = False
    recovery_streak: int = 0
    reference_count: int = 0
    acquisition_epoch: int = 0
    raw_translation_innovation_m: float = float("nan")
    raw_rotation_innovation_rad: float = float("nan")
    selected_reference_serial: int = -1
    reference_candidates: list = field(default_factory=list)

    @property
    def n_inliers(self) -> int:
        return self.n_posterior_inliers

    @property
    def n_edge_candidates(self) -> int:
        return self.n_line_candidates

    @property
    def n_edge_matches(self) -> int:
        return self.n_line_matches

    @property
    def n_edge_inliers(self) -> int:
        return self.n_line_inliers

    @property
    def innovation_m(self) -> float:
        return self.translation_innovation_m

    @property
    def innovation_rad(self) -> float:
        return self.rotation_innovation_rad


@dataclass
class _Reference:
    scan: StructuralScan
    T: np.ndarray
    stamp: float
    serial: int
    trusted: bool = False


# --------------------------------------------------------------- 结构里程计


class StructuralOdometry:
    def __init__(self, cfg: dict):
        self.cfg = cfg or {}
        self.assoc_normal_cos = float(np.cos(np.deg2rad(
            float(_c(self.cfg, "assoc_normal_deg", 12.0)))))
        self.assoc_plane_dist = float(_c(self.cfg, "assoc_plane_dist_m", 0.15))
        self.assoc_plane_min_overlap = float(_c(self.cfg, "assoc_plane_min_overlap", 0.05))
        self.assoc_plane_bidir_rms = self.cfg.get("assoc_plane_bidir_rms_m")
        if self.assoc_plane_bidir_rms is not None:
            self.assoc_plane_bidir_rms = float(self.assoc_plane_bidir_rms)
            if not np.isfinite(self.assoc_plane_bidir_rms) or self.assoc_plane_bidir_rms <= 0:
                raise ValueError("assoc_plane_bidir_rms_m must be finite and positive or null")
        self.assoc_line_cos = float(np.cos(np.deg2rad(
            float(_c(self.cfg, "assoc_line_deg", 12.0)))))
        self.assoc_line_dist = float(_c(self.cfg, "assoc_line_dist_m", 0.15))
        self.assoc_corner_dist = float(_c(self.cfg, "assoc_corner_dist_m", 0.20))
        self.recovery_gate_scale = float(_c(self.cfg, "recovery_gate_scale", 2.0))
        self.lm_iters = int(_c(self.cfg, "lm_iters", 10))
        self.lm_lambda0 = float(_c(self.cfg, "lm_lambda0", 1e-3))
        self.huber_delta = float(_c(self.cfg, "huber_delta", 1.5))
        self.plane_max_points = int(_c(self.cfg, "plane_max_points", 30))
        self.plane_weight_cap = float(_c(self.cfg, "plane_weight_cap", 20.0))
        self.line_sample_step = float(_c(self.cfg, "line_sample_step_m", 0.05))
        self.line_max_points = int(_c(self.cfg, "line_max_points", 40))
        self.line_weight_cap = float(_c(self.cfg, "line_weight_cap", 20.0))
        self.gyro_sigma = float(np.deg2rad(float(_c(self.cfg, "gyro_sigma_deg", 1.5))))
        self.info_rotation_scale_m = float(_c(self.cfg, "info_rotation_scale_m", 1.0))
        self.unobservable_cov = float(_c(self.cfg, "unobservable_cov_diag", 1e6))
        self.init_min_structures = int(_c(self.cfg, "init_min_structures", 1))
        self.min_tracking_obs = int(_c(self.cfg, "min_tracking_obs", 3))
        self.min_degraded_obs = int(_c(self.cfg, "min_degraded_obs", 1))
        self.min_independent_obs = int(_c(self.cfg, "min_independent_obs",
                                          self.min_tracking_obs))
        self.recovery_min_obs = int(_c(self.cfg, "recovery_min_obs", 3))
        self.recovery_consecutive = max(1, int(_c(self.cfg, "recovery_consecutive", 2)))
        self.max_rms = float(_c(self.cfg, "max_rms_m", 0.08))
        self.max_rms_degraded = float(_c(self.cfg, "max_rms_degraded_m", 0.15))
        self.posterior_plane_inlier = float(_c(
            self.cfg, "posterior_plane_inlier_m", self.max_rms_degraded))
        self.posterior_line_inlier = float(_c(
            self.cfg, "posterior_line_inlier_m", self.max_rms_degraded))
        self.posterior_corner_inlier = float(_c(
            self.cfg, "posterior_corner_inlier_m", self.max_rms_degraded))
        self.max_innovation_m = float(_c(self.cfg, "max_innovation_m", 0.8))
        self.max_innovation_rad = float(_c(self.cfg, "max_innovation_rad", 0.5))
        self.max_velocity = float(_c(self.cfg, "max_velocity_mps", 2.0))
        self.max_angular_velocity = float(_c(self.cfg, "max_angular_velocity_radps", 3.0))
        self.weak_info_ratio = float(_c(self.cfg, "weak_info_ratio", 5e-3))
        self.degraded_cov_inflate = float(_c(self.cfg, "degraded_cov_inflate", 4.0))
        self.lost_cov = float(_c(self.cfg, "lost_cov_diag", 1.0))
        self.kf_trans_m = float(_c(self.cfg, "kf_trans_m", 0.25))
        self.kf_rot_cos = float(np.cos(np.deg2rad(
            float(_c(self.cfg, "kf_rot_deg", 12.0)))))
        self.lost_grace_s = max(0.0, float(_c(self.cfg, "lost_grace_s", 1.0)))
        self.lost_grace_frames = int(_c(self.cfg, "lost_grace_frames", 30))
        window_size = min(5, max(3, int(_c(self.cfg, "reference_window_size", 4))))
        self.reference_max_gap_s = float(_c(self.cfg, "reference_max_gap_s",
                                            max(1.0, 2.0 * self.lost_grace_s)))

        self.state = STATE_INIT
        self.T = np.eye(4)
        self.cov = np.eye(6)
        self.velocity = np.zeros(3)
        self.prev_stamp: Optional[float] = None
        self.ref_scan: Optional[StructuralScan] = None
        self.ref_T = np.eye(4)
        self.ref_stamp = 0.0
        self.kf_id = 0
        self._temp_refs = deque(maxlen=window_size)
        self._trusted_ref: Optional[_Reference] = None
        self._ref_serial = 0
        self._gravity_x_cam: Optional[np.ndarray] = None
        self._no_match_streak = 0
        self._no_match_elapsed = 0.0
        self._recovery_streak = 0
        self._acquisition_epoch = 0
        self._acquisition_pending = False
        self._measurement_rejected = False
        self.immediate_innovation_loss = bool(_c(cfg, "immediate_innovation_loss", True))
        self.reference_strategy = str(_c(cfg, "reference_strategy", "mixed"))
        if self.reference_strategy not in ("mixed", "single_reference"):
            raise ValueError("reference_strategy must be mixed or single_reference")

    # ------------------------------------------------------------ 参考与诊断

    def _references(self) -> List[_Reference]:
        refs = list(self._temp_refs)
        if self._trusted_ref is not None \
                and all(r is not self._trusted_ref for r in refs):
            refs.insert(0, self._trusted_ref)
        if self.ref_scan is not None \
                and all(r.scan is not self.ref_scan for r in refs):
            refs.insert(0, _Reference(self.ref_scan, self.ref_T.copy(),
                                      self.ref_stamp, -1, self._trusted_ref is not None))
        return refs

    def _new_diag(self, scan: StructuralScan) -> Dict:
        return {
            "n_candidates": scan.n_structures(),
            "n_plane_candidates": len(scan.planes),
            "n_line_candidates": len(scan.edges),
            "n_corner_candidates": len(scan.corners),
            "reference_count": len(self._references()),
        }

    def _add_temp_reference(self, scan: StructuralScan, T: np.ndarray,
                            stamp: float) -> _Reference:
        if self._temp_refs and stamp - self._temp_refs[-1].stamp > self.reference_max_gap_s:
            self._temp_refs.clear()
        entry = _Reference(transform_scan(scan, T), T.copy(), stamp, self._ref_serial)
        self._ref_serial += 1
        self._temp_refs.append(entry)
        if self._trusted_ref is None:
            self.ref_scan, self.ref_T, self.ref_stamp = entry.scan, entry.T.copy(), stamp
        return entry

    def _promote_reference(self, entry: _Reference):
        entry.trusted = True
        self._trusted_ref = entry
        self.ref_scan, self.ref_T, self.ref_stamp = entry.scan, entry.T.copy(), entry.stamp
        self.kf_id += 1

    def _reseed_acquisition(self, scan, stamp, reason, diag):
        """Start a private local hypothesis; never move an established map."""
        if self._trusted_ref is not None or scan.n_structures() < self.init_min_structures:
            return None
        self._temp_refs.clear()
        self.ref_scan = None
        # The origin is still arbitrary before the first trusted keyframe.
        self.T[:3, 3] = 0.0
        self.velocity[:] = 0.0
        self._recovery_streak = 0
        self._no_match_streak = 0
        self._no_match_elapsed = 0.0
        self._acquisition_epoch += 1
        self._acquisition_pending = True
        self._measurement_rejected = False
        self._add_temp_reference(scan, self.T, stamp)
        self.prev_stamp = stamp
        self.state = STATE_DEGRADED
        self.cov = np.eye(6) * self.unobservable_cov
        diag.update(decision_reason="acquisition_reseed_" + reason,
                    reference_count=len(self._references()))
        return self._estimate(stamp, 0, float("nan"), np.zeros(3), 0.0,
                              False, 0.0, **diag)

    def _gravity_rotation(self, up: np.ndarray) -> np.ndarray:
        up = np.asarray(up, dtype=np.float64).reshape(3)
        up /= max(float(np.linalg.norm(up)), 1e-12)
        f = np.array([0.0, 0.0, 1.0])
        pf = f - up * float(f @ up)
        nf = float(np.linalg.norm(pf))
        alternates = [] if self._gravity_x_cam is None else [self._gravity_x_cam]
        alternates.extend([np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])])
        xa = None
        for a in alternates:
            pa = a - up * float(a @ up)
            na = float(np.linalg.norm(pa))
            if na > 1e-8:
                xa = pa / na
                break
        if xa is None:
            xa = np.array([1.0, 0.0, 0.0])
        if nf > 1e-8:
            xf = pf / nf
            if float(xf @ xa) < 0.0:
                xf = -xf
            u = min(1.0, nf / 0.2)
            blend = u * u * (3.0 - 2.0 * u)
            x = blend * xf + (1.0 - blend) * xa
        else:
            x = xa
        x -= up * float(x @ up)
        x /= max(float(np.linalg.norm(x)), 1e-12)
        y = np.cross(up, x)
        y /= max(float(np.linalg.norm(y)), 1e-12)
        x = np.cross(y, up)
        self._gravity_x_cam = x.copy()
        return np.vstack([x, y, up])

    # ------------------------------------------------------------ 初始化

    def _initialize(self, scan: StructuralScan, gyro: Optional[GyroIntegrator],
                    stamp: float) -> PoseEstimate:
        diag = self._new_diag(scan)
        if scan.n_structures() < self.init_min_structures:
            diag["decision_reason"] = "init_insufficient_structure"
            return self._estimate(stamp, 0, float("nan"), np.zeros(3), 0.0,
                                  False, 0.0, **diag)
        up = gyro.gravity_up_cam(stamp) if gyro is not None else None
        T = np.eye(4)
        if up is not None:
            T[:3, :3] = self._gravity_rotation(up)
        self.T = T
        self._add_temp_reference(scan, T, stamp)
        self.prev_stamp = stamp
        self.velocity[:] = 0.0
        self.cov = np.eye(6) * 0.05 * self.degraded_cov_inflate
        self.state = STATE_DEGRADED
        diag.update(decision_reason="private_reference_initialized",
                    reference_count=len(self._references()))
        return self._estimate(stamp, 0, float("nan"), np.zeros(3), 0.0,
                              False, 0.0, **diag)

    # ------------------------------------------------------------ 主更新

    def update(self, scan: StructuralScan, gyro: Optional[GyroIntegrator],
               stamp: float, motion_hint=None) -> PoseEstimate:
        self.last_motion_hint_used = False
        if self.state == STATE_INIT:
            return self._initialize(scan, gyro, stamp)
        diag = self._new_diag(scan)
        T_prev = self.T.copy()
        dt_raw = stamp - float(self.prev_stamp)
        dt = max(dt_raw, 1e-3)
        R_rel, gyro_cov = (None, 0.0)
        if gyro is not None and gyro.ready():
            R_rel, gyro_cov = gyro.relative_rotation(self.prev_stamp, stamp)
        T_pred = self.T.copy()
        if R_rel is not None:
            T_pred[:3, :3] = self.T[:3, :3] @ R_rel
        if self.state in (STATE_TRACKING, STATE_DEGRADED) and dt_raw > 0.0:
            T_pred[:3, 3] = self.T[:3, 3] + self.velocity * dt
        if motion_hint is not None:
            hint = np.asarray(motion_hint, dtype=np.float64)
            if hint.shape != (4, 4) or not np.all(np.isfinite(hint)) \
                    or not np.allclose(hint[3], [0, 0, 0, 1]) \
                    or not np.allclose(hint[:3, :3].T @ hint[:3, :3], np.eye(3), atol=1e-6) \
                    or abs(np.linalg.det(hint[:3, :3]) - 1.) > 1e-6:
                raise ValueError("motion_hint must be a finite SE(3) previous<-current transform")
            hinted = self.T @ hint
            speed = float(np.linalg.norm(hint[:3, 3])) / dt
            angular_speed = float(np.linalg.norm(log_so3(hint[:3, :3]))) / dt
            # A local feature estimate changes only the starting point, never observability
            # or map authorization. Keep a covered gyro rotation as an independent prior.
            if dt_raw > 0 and speed <= self.max_velocity \
                    and angular_speed <= self.max_angular_velocity:
                self.last_motion_hint_used = True
                T_pred[:3, 3] = hinted[:3, 3]
                if R_rel is None:
                    T_pred[:3, :3] = hinted[:3, :3]
        R_tgt = T_pred[:3, :3].copy() if R_rel is not None else None
        scan_w = transform_scan(scan, T_pred)
        references = None
        solution = None
        if self.reference_strategy == "single_reference":
            selected, candidates, solution = self._select_reference(
                scan, scan_w, T_pred, R_tgt, with_solution=True)
            references = [selected] if selected is not None else []
            diag.update(selected_reference_serial=selected.serial if selected else -1,
                        reference_candidates=candidates)
        if solution is not None:
            matches, optimized = self._reuse_reference_solution(solution, T_pred, R_tgt)
        else:
            matches = self._associate(scan, scan_w, wide=self.state == STATE_LOST,
                                      **({"references": references} if references is not None else {}))
        n_matches = sum(len(matches[k]) for k in ("planes", "lines", "corners"))
        diag.update(n_plane_matches=len(matches["planes"]),
                    n_line_matches=len(matches["lines"]),
                    n_corner_matches=len(matches["corners"]))
        if n_matches < self.min_degraded_obs:
            reason = "empty_scan" if scan.n_structures() == 0 else "no_match"
            reseeded = self._reseed_acquisition(scan, stamp, reason, diag)
            if reseeded is not None:
                return reseeded
            return self._unmatched(stamp, dt_raw, T_pred, gyro_cov, reason,
                                   n_matches, diag)
        if solution is None:
            optimized = self._optimize(scan, matches, T_pred, R_tgt)
        T_sol, _cost, _opt_rms, _H, _aux = optimized
        inliers, independent, rms, post_diag = self._posterior_inliers(
            scan, matches, T_sol)
        diag.update(post_diag)
        if len(inliers["planes"]) + len(inliers["lines"]) + len(inliers["corners"]) \
                < self.min_degraded_obs:
            reseeded = self._reseed_acquisition(scan, stamp, "no_inliers", diag)
            if reseeded is not None:
                return reseeded
            return self._unmatched(stamp, dt_raw, T_pred, gyro_cov,
                                   "no_posterior_inliers", n_matches, diag, rms=rms)

        Hj, _gj, _cj, joint_aux = self._assemble(scan, inliers, T_sol, R_tgt)
        _Hg, _gg, _cg, geometry_aux = self._assemble(scan, inliers, T_sol, None)
        _Hi, _gi, _ci, independent_aux = self._assemble(scan, independent, T_sol, None)
        weak_dir, weak_ratio, cov = self._analyze(Hj, joint_aux)
        joint_spectrum, joint_mode = self._last_spectrum, self._last_weak_mode
        geometry_ratio, geometry_spectrum, geometry_mode = self._spectrum(geometry_aux)
        independent_ratio, independent_spectrum, independent_mode = self._spectrum(
            independent_aux)
        diag.update(geometry_spectrum=geometry_spectrum,
                    joint_spectrum=joint_spectrum,
                    independent_spectrum=independent_spectrum,
                    geometry_weak_ratio=geometry_ratio,
                    independent_weak_ratio=independent_ratio,
                    weak_mode=joint_mode,
                    geometry_weak_mode=geometry_mode,
                    independent_weak_mode=independent_mode)

        raw_rotation = log_so3(T_sol[:3, :3] @ T_pred[:3, :3].T)
        diag.update(raw_translation_innovation_m=float(
                        np.linalg.norm(T_sol[:3, 3] - T_pred[:3, 3])),
                    raw_rotation_innovation_rad=float(np.linalg.norm(raw_rotation)))
        T_accept = self._project_weak_solution(T_pred, T_sol, joint_aux)
        correction = T_accept @ np.linalg.inv(T_pred)
        innovation_t = float(np.linalg.norm(T_accept[:3, 3] - T_pred[:3, 3]))
        innovation_r = float(np.arccos(np.clip(
            (float(np.trace(correction[:3, :3])) - 1.0) * 0.5, -1.0, 1.0)))
        innovation_v = innovation_t / dt
        innovation_w = innovation_r / dt
        diag.update(translation_innovation_m=innovation_t,
                    rotation_innovation_rad=innovation_r,
                    translation_innovation_mps=innovation_v,
                    rotation_innovation_radps=innovation_w)
        innovation_reasons = []
        if innovation_t > self.max_innovation_m:
            innovation_reasons.append("translation")
        if innovation_r > self.max_innovation_rad:
            innovation_reasons.append("rotation")
        if innovation_v > self.max_velocity:
            innovation_reasons.append("velocity")
        if innovation_w > self.max_angular_velocity:
            innovation_reasons.append("angular_velocity")
        if innovation_reasons:
            reseeded = self._reseed_acquisition(scan, stamp, "innovation", diag)
            if reseeded is not None:
                return reseeded
            self._measurement_rejected = True
            if self.immediate_innovation_loss:
                self.state = STATE_LOST
            return self._unmatched(stamp, dt_raw, T_pred, gyro_cov,
                                   "innovation_rejected_" + "_".join(innovation_reasons),
                                   n_matches, diag, rms=rms)

        n_inliers = diag["n_posterior_inliers"]
        base_ok = n_inliers >= self.min_degraded_obs and rms <= self.max_rms_degraded
        if not base_ok:
            return self._unmatched(stamp, dt_raw, T_pred, gyro_cov,
                                   "posterior_rms", n_matches, diag, rms=rms)
        independent_ok = diag["n_independent_inliers"] >= self.min_independent_obs \
            and independent_ratio >= self.weak_info_ratio
        strong = n_inliers >= self.min_tracking_obs and rms <= self.max_rms \
            and weak_ratio >= self.weak_info_ratio and independent_ok
        diag["independent_trusted"] = bool(independent_ok)
        # Recheck residuals after removing unsupported motion. The accepted
        # pose, rather than the unconstrained optimizer output, must pass.
        _accepted_inliers, _accepted_independent, accepted_rms, accepted_diag = \
            self._posterior_inliers(scan, inliers, T_accept)
        if accepted_diag["n_posterior_inliers"] < diag["n_posterior_inliers"] \
                or not np.isfinite(accepted_rms) or accepted_rms > self.max_rms_degraded:
            reseeded = self._reseed_acquisition(scan, stamp, "projected_residual", diag)
            if reseeded is not None:
                return reseeded
            return self._unmatched(stamp, dt_raw, T_pred, gyro_cov,
                                   "projected_residual", n_matches, diag,
                                   rms=accepted_rms)
        rms = accepted_rms
        strong = strong and rms <= self.max_rms
        recovering = self.state == STATE_LOST or self._recovery_streak > 0 \
            or self._acquisition_pending or self._measurement_rejected
        completed_recovery = False
        if recovering:
            if not strong:
                reseeded = self._reseed_acquisition(scan, stamp, "weak_recovery", diag)
                if reseeded is not None:
                    return reseeded
                if self._measurement_rejected and self.state != STATE_LOST:
                    return self._unmatched(stamp, dt_raw, T_pred, gyro_cov,
                                           "recovery_weak_geometry", n_matches, diag,
                                           rms=rms)
                self._recovery_streak = 0
                self.T = T_pred
                self.cov = np.eye(6) * self.lost_cov
                self.state = STATE_LOST
                self.velocity[:] = 0.0
                self.prev_stamp = stamp
                diag["decision_reason"] = "recovery_weak_geometry"
                return self._estimate(stamp, n_matches, rms, weak_dir, weak_ratio,
                                      False, gyro_cov, **diag)
            self._recovery_streak += 1
            diag["recovery_streak"] = self._recovery_streak
            if self._recovery_streak < self.recovery_consecutive:
                self.T = T_accept
                self.cov = cov
                self.state = STATE_LOST if self.state == STATE_LOST else STATE_DEGRADED
                self.velocity[:] = 0.0
                self.prev_stamp = stamp
                self._no_match_elapsed = 0.0
                self._no_match_streak = 0
                diag["decision_reason"] = "recovery_validation"
                return self._estimate(stamp, n_matches, rms, weak_dir, weak_ratio,
                                      False, gyro_cov, **diag)
            completed_recovery = True
            self._recovery_streak = 0
            self._acquisition_pending = False
            self._measurement_rejected = False

        trusted = bool(strong)
        if strong:
            self.state = STATE_TRACKING
            diag["decision_reason"] = "recovered" if completed_recovery else "tracking"
        else:
            self.state = STATE_DEGRADED
            if not independent_ok:
                diag["decision_reason"] = "weak_independent_geometry"
            elif weak_ratio < self.weak_info_ratio:
                diag["decision_reason"] = "weak_joint_geometry"
            elif n_inliers < self.min_tracking_obs:
                diag["decision_reason"] = "insufficient_posterior_inliers"
            else:
                diag["decision_reason"] = "rms_above_tracking_limit"
        self.T = T_accept
        self.cov = cov * (self.degraded_cov_inflate
                          if self.state == STATE_DEGRADED else 1.0)
        if self.state == STATE_TRACKING:
            v_new = (self.T[:3, 3] - T_prev[:3, 3]) / dt
            if float(np.linalg.norm(v_new)) <= self.max_velocity:
                self.velocity = v_new
            else:
                self.velocity[:] = 0.0
        else:
            self.velocity[:] = 0.0
        self._no_match_elapsed = 0.0
        self._no_match_streak = 0
        entry = self._add_temp_reference(scan, self.T, stamp)
        keyframe_created = False
        if self.state == STATE_TRACKING and trusted and self._need_keyframe(self.T):
            self._promote_reference(entry)
            keyframe_created = True
        self.prev_stamp = stamp
        diag.update(trusted=trusted, reference_count=len(self._references()))
        return self._estimate(stamp, n_matches, rms, weak_dir, weak_ratio,
                              self.state == STATE_TRACKING and trusted, gyro_cov,
                              keyframe_created=keyframe_created, **diag)

    def _unmatched(self, stamp, dt, T_pred, gyro_cov, reason, n_matches, diag,
                   rms=float("nan")):
        self.T = T_pred
        self._recovery_streak = 0
        self._no_match_streak += 1
        self._no_match_elapsed += max(0.0, dt)
        grace = self.state != STATE_LOST and self._no_match_elapsed <= self.lost_grace_s
        if grace:
            self.state = STATE_DEGRADED
            self.cov = self.cov + np.eye(6) * self.degraded_cov_inflate * max(0.0, dt)
            diag["decision_reason"] = reason + "_grace"
        else:
            self.state = STATE_LOST
            self.cov = self.cov + np.eye(6) * self.lost_cov * max(0.0, dt)
            self.velocity[:] = 0.0
            suffix = "timeout" if dt > 0.0 else "lost"
            diag["decision_reason"] = reason + "_" + suffix
        self.prev_stamp = stamp
        diag["recovery_streak"] = 0
        return self._estimate(stamp, n_matches, rms, np.zeros(3), 0.0,
                              False, gyro_cov, **diag)

    def _estimate(self, stamp, n_matches, rms, weak_dir, weak_ratio,
                  allow_map, gyro_cov, keyframe_created=False,
                  wall_constrained=False, **diag) -> PoseEstimate:
        trusted = bool(diag.get("trusted", False))
        allow_map = bool(allow_map and trusted)
        defaults = dict(decision_reason="", reference_count=len(self._references()),
                        joint_weak_ratio=float(weak_ratio), trusted=trusted,
                        acquisition_epoch=self._acquisition_epoch)
        defaults.update(diag)
        arrays = ("geometry_spectrum", "joint_spectrum", "independent_spectrum",
                  "weak_mode", "geometry_weak_mode", "independent_weak_mode")
        for key in arrays:
            if key in defaults:
                defaults[key] = np.asarray(defaults[key], dtype=np.float64).copy()
        return PoseEstimate(
            stamp=stamp, T=self.T.copy(), cov=self.cov.copy(), state=self.state,
            n_matches=int(n_matches), rms=float(rms),
            weak_dir=np.asarray(weak_dir, dtype=np.float64),
            weak_ratio=float(weak_ratio), allow_map_update=allow_map,
            keyframe_id=self.kf_id, keyframe_created=bool(keyframe_created),
            wall_constrained=trusted, gyro_coverage=float(gyro_cov), **defaults)

    def _need_keyframe(self, T: np.ndarray) -> bool:
        if self._trusted_ref is None:
            return True
        dt = float(np.linalg.norm(T[:3, 3] - self.ref_T[:3, 3]))
        if dt >= self.kf_trans_m:
            return True
        dR = self.ref_T[:3, :3].T @ T[:3, :3]
        cos = min(1.0, max(-1.0, (float(np.trace(dR)) - 1.0) * 0.5))
        return cos <= self.kf_rot_cos

    # ------------------------------------------------------------ 关联

    def _plane_pair_rms(self, ref_p, cur_p):
        """Two directed support residuals in the same (predicted world) frame."""
        values = []
        for source, target in ((cur_p, ref_p), (ref_p, cur_p)):
            points = self._subsample(source.points, self.plane_max_points)
            if not len(points) or not np.all(np.isfinite(points)) \
                    or not np.all(np.isfinite(target.normal)) \
                    or not np.isfinite(target.d):
                return float("inf"), float("inf")
            norm = float(np.linalg.norm(target.normal))
            if norm < 1e-9:
                return float("inf"), float("inf")
            distances = (points @ target.normal - target.d) / norm
            values.append(float(np.sqrt(np.mean(distances ** 2))))
        return tuple(values)

    def _plane_support_overlap(self, ref_p, cur_p, scale: float) -> float:
        basis = ref_p.basis
        r_center = ref_p.centroid @ basis.T
        r_lo, r_hi = r_center - ref_p.extents, r_center + ref_p.extents
        pts = self._subsample(cur_p.points, self.plane_max_points)
        if pts.shape[0]:
            coords = pts @ basis.T
            c_lo, c_hi = np.min(coords, axis=0), np.max(coords, axis=0)
        else:
            c_center = cur_p.centroid @ basis.T
            c_lo, c_hi = c_center - cur_p.extents, c_center + cur_p.extents
        margin = 0.02 * scale
        overlap = np.maximum(0.0, np.minimum(r_hi, c_hi)
                             - np.maximum(r_lo, c_lo) + 2.0 * margin)
        ref_area = float(np.prod(np.maximum(r_hi - r_lo, 1e-6)))
        cur_area = float(np.prod(np.maximum(c_hi - c_lo, 1e-6)))
        return float(np.prod(overlap) / max(min(ref_area, cur_area), 1e-9))

    @staticmethod
    def _candidate_sort(c):
        return (c["cost"], -c["stamp"], c["serial"], c["cur"], c["ref_idx"])

    @staticmethod
    def _assign_candidates(candidates):
        used_cur, used_ref, accepted = set(), set(), []
        for c in sorted(candidates, key=StructuralOdometry._candidate_sort):
            ref_key = (c["serial"], c["ref_idx"])
            if c["cur"] in used_cur or ref_key in used_ref:
                continue
            used_cur.add(c["cur"])
            used_ref.add(ref_key)
            accepted.append(c)
        return sorted(accepted, key=lambda c: c["cur"])

    def _reuse_reference_solution(self, solution, T_pred, R_tgt):
        """Use only this update's selected hypothesis; no persistent pose cache."""
        return solution

    def _select_reference(self, scan, scan_w, T_pred, R_tgt, with_solution=False):
        """Rank complete single-frame hypotheses without modifying tracker state."""
        ranked, diagnostics = [], []
        for ref in self._references():
            matches = StructuralOdometry._associate(
                self, scan, scan_w, self.state == STATE_LOST, references=[ref])
            n = sum(len(v) for v in matches.values())
            if not n:
                diagnostics.append(dict(serial=ref.serial, matches=0, eligible=False))
                continue
            optimized = StructuralOdometry._optimize(self, scan, matches, T_pred, R_tgt)
            T, _cost, _rms, _H, _aux = optimized
            inliers, independent, rms, post = self._posterior_inliers(scan, matches, T)
            _, _, _, joint = self._assemble(scan, inliers, T, R_tgt)
            _, _, _, geometric = self._assemble(scan, independent, T, None)
            ratio = self._spectrum(joint)[0]
            independent_ratio = self._spectrum(geometric)[0]
            accepted = StructuralOdometry._project_weak_solution(self, T_pred, T, joint)
            _, _, projected_rms, projected_post = self._posterior_inliers(scan, inliers, accepted)
            translation = float(np.linalg.norm(accepted[:3, 3] - T_pred[:3, 3]))
            rotation = float(np.linalg.norm(log_so3(accepted[:3, :3] @ T_pred[:3, :3].T)))
            dt = max(scan.stamp - float(self.prev_stamp), 1e-3)
            motion_ok = translation <= self.max_innovation_m and rotation <= self.max_innovation_rad \
                and translation / dt <= self.max_velocity and rotation / dt <= self.max_angular_velocity
            residual_ok = np.isfinite(projected_rms) and projected_rms <= self.max_rms_degraded \
                and projected_post["n_posterior_inliers"] == post["n_posterior_inliers"]
            strong = residual_ok and rms <= self.max_rms and projected_rms <= self.max_rms \
                and post["n_posterior_inliers"] >= self.min_tracking_obs \
                and post["n_independent_inliers"] >= self.min_independent_obs \
                and ratio >= self.weak_info_ratio and independent_ratio >= self.weak_info_ratio
            eligible = bool(motion_ok and residual_ok)
            diagnostics.append(dict(serial=ref.serial, stamp=ref.stamp, matches=n,
                                    inliers=post["n_posterior_inliers"],
                                    independent_inliers=post["n_independent_inliers"],
                                    rms=projected_rms, independent_ratio=independent_ratio,
                                    joint_ratio=ratio, eligible=eligible, strong=bool(strong)))
            rank = (int(eligible and strong), int(eligible), post["n_independent_inliers"],
                    post["n_posterior_inliers"], -projected_rms if np.isfinite(projected_rms) else -np.inf,
                    ref.stamp, ref.serial)
            ranked.append((rank, ref, (matches, optimized)))
        winner = max(ranked, key=lambda pair: pair[0]) if ranked else None
        result = (winner[1] if winner else None), diagnostics
        if with_solution:
            return (*result, winner[2] if winner else None)
        return result

    def _associate(self, scan_cam: StructuralScan, scan_w: StructuralScan,
                   wide: bool = False, references=None) -> Dict:
        """跨临时参考与最后可信 KF 做确定性一对一关联；门重复簇保持拒绝。"""
        scale = self.recovery_gate_scale if wide else 1.0
        out = {"planes": [], "lines": [], "corners": []}
        refs = self._references() if references is None else references
        if not refs:
            return out
        candidates = {"planes": [], "lines": [], "corners": []}
        for pi, p in enumerate(scan_w.planes):
            for ref in refs:
                for ri, rp in enumerate(ref.scan.planes):
                    if rp.class_id != p.class_id \
                            or float(rp.normal @ p.normal) < self.assoc_normal_cos:
                        continue
                    dd = abs(float(rp.normal @ p.centroid) - rp.d)
                    if dd > self.assoc_plane_dist * scale \
                            or self._plane_support_overlap(rp, p, scale) \
                            < self.assoc_plane_min_overlap:
                        continue
                    if self.assoc_plane_bidir_rms is not None \
                            and max(self._plane_pair_rms(rp, p)) \
                            > self.assoc_plane_bidir_rms * scale:
                        continue
                    candidates["planes"].append(dict(
                        cost=dd / max(self.assoc_plane_dist * scale, 1e-9), raw=dd,
                        cur=pi, ref_idx=ri, ref_obj=rp, serial=ref.serial,
                        stamp=ref.stamp))
        for ei, e in enumerate(scan_w.edges):
            local = []
            u = e.direction
            for ref in refs:
                for ri, re in enumerate(ref.scan.edges):
                    if re.kind != e.kind:
                        continue
                    ru = re.direction
                    cos = abs(float(ru @ u))
                    if cos < self.assoc_line_cos:
                        continue
                    d = float(np.linalg.norm(np.cross(ru, e.midpoint - re.midpoint)))
                    if d > self.assoc_line_dist * scale:
                        continue
                    t0 = float((e.p0 - re.midpoint) @ ru)
                    t1 = float((e.p1 - re.midpoint) @ ru)
                    r0 = float((re.p0 - re.midpoint) @ ru)
                    r1 = float((re.p1 - re.midpoint) @ ru)
                    lo = max(min(t0, t1), min(r0, r1))
                    hi = min(max(t0, t1), max(r0, r1))
                    if hi - lo < -0.2:
                        continue
                    local.append(dict(
                        cost=d / max(self.assoc_line_dist * scale, 1e-9), raw=d,
                        cur=ei, ref_idx=ri, ref_obj=re, serial=ref.serial,
                        stamp=ref.stamp))
            if e.kind in _DOOR_KINDS and self._n_clusters(
                    [(c["raw"], c["ref_idx"], c["ref_obj"]) for c in local],
                    self.assoc_line_dist * scale) > 1:
                continue
            candidates["lines"].extend(local)
        for ci, c in enumerate(scan_w.corners):
            local = []
            for ref in refs:
                for ri, rc in enumerate(ref.scan.corners):
                    if rc.kind != c.kind:
                        continue
                    d = float(np.linalg.norm(rc.point - c.point))
                    if d > self.assoc_corner_dist * scale:
                        continue
                    local.append(dict(
                        cost=d / max(self.assoc_corner_dist * scale, 1e-9), raw=d,
                        cur=ci, ref_idx=ri, ref_obj=rc, serial=ref.serial,
                        stamp=ref.stamp))
            if c.kind.startswith("door") and self._n_clusters(
                    [(x["raw"], x["ref_idx"], x["ref_obj"]) for x in local],
                    self.assoc_corner_dist * scale) > 1:
                continue
            candidates["corners"].extend(local)
        for c in self._assign_candidates(candidates["planes"]):
            p = scan_w.planes[c["cur"]]
            out["planes"].append((c["cur"], c["ref_obj"], scan_cam.planes[c["cur"]],
                                  c["raw"], p.class_name == "wall"))
        for c in self._assign_candidates(candidates["lines"]):
            e = scan_w.edges[c["cur"]]
            out["lines"].append((c["cur"], c["ref_obj"], scan_cam.edges[c["cur"]],
                                 c["raw"], e.kind in ("wall_wall", "wall_floor")))
        for c in self._assign_candidates(candidates["corners"]):
            out["corners"].append((c["cur"], c["ref_obj"], scan_cam.corners[c["cur"]],
                                    c["raw"]))
        return out

    @staticmethod
    def _n_clusters(cands, thr) -> int:
        """候选的独立簇数(候选两两间距 < thr 视为同一物理结构的重复检测,
        如 LSD 双线; 只有空间上分离的多个候选才构成重复门歧义)。"""
        if not cands:
            return 0
        pts = []
        for c in cands:
            obj = c[-1]
            pts.append(obj.midpoint if hasattr(obj, "midpoint") else obj.point)
        n = 0
        assigned = [False] * len(pts)
        for i in range(len(pts)):
            if assigned[i]:
                continue
            n += 1
            for j in range(i + 1, len(pts)):
                if not assigned[j] and float(np.linalg.norm(
                        pts[i] - pts[j])) < thr:
                    assigned[j] = True
        return n

    # ------------------------------------------------------------ 求解

    def _subsample(self, pts: np.ndarray, max_n: int) -> np.ndarray:
        if pts.shape[0] <= max_n:
            return pts
        sel = np.linspace(0, pts.shape[0] - 1, max_n).astype(np.int64)
        return pts[sel]

    def _residuals(self, scan: StructuralScan, matches: Dict, T: np.ndarray,
                   R_tgt: Optional[np.ndarray]):
        """构造全部残差行: (r, J(…,6), sigma, kind_tag)。向量化装配。"""
        R = T[:3, :3]
        t = T[:3, 3]
        rows_r, rows_J, rows_s = [], [], []
        # 点到面(每面片权重上限, 防墙点淹没门角)
        for _pi, ref_p, cur_p, _cost, _is_wall in matches["planes"]:
            pts = self._subsample(cur_p.points, self.plane_max_points)
            pw = pts @ R.T + t
            n = ref_p.normal
            r = pw @ n - ref_p.d
            J = np.zeros((pts.shape[0], 6))
            J[:, :3] = n[None, :]
            J[:, 3:] = pw @ skew(n)     # -nᵀ[p]× = (p×n)ᵀ
            w_scale = min(1.0, self.plane_weight_cap / max(pts.shape[0], 1))
            sigma = max(ref_p.sigma_d, cur_p.sigma_d) / np.sqrt(w_scale)
            rows_r.append(r)
            rows_J.append(J)
            rows_s.append(np.full(r.shape, sigma))
        # 点到线(被裁切边同样只用方向约束, 不用端点)
        for _ei, ref_e, cur_e, _cost, _is_wall in matches["lines"]:
            u = ref_e.direction
            B = self._perp_basis(u)
            n_pts = min(self.line_max_points,
                        max(2, int(cur_e.length / self.line_sample_step) + 1))
            ts = np.linspace(0.0, 1.0, n_pts)
            pts = cur_e.p0[None, :] * (1 - ts[:, None]) + cur_e.p1[None, :] * ts[:, None]
            pw = pts @ R.T + t
            res = pw - ref_e.midpoint[None, :]
            r = res @ B.T                          # (N,2)
            J = np.zeros((n_pts, 2, 6))
            for k in range(2):
                J[:, k, :3] = B[k][None, :]
                J[:, k, 3:] = pw @ skew(B[k])      # -Bᵀ[p]× = (p×B)ᵀ
            rows_r.append(r.reshape(-1))
            rows_J.append(J.reshape(-1, 6))
            w_scale = min(1.0, self.line_weight_cap / max(2 * n_pts, 1))
            sigma = cur_e.sigma / np.sqrt(w_scale)
            rows_s.append(np.full(n_pts * 2, sigma))
        # 物理角点对点
        for _ci, ref_c, cur_c, _cost in matches["corners"]:
            pw = R @ cur_c.point + t
            r = pw - ref_c.point
            J = np.zeros((3, 6))
            J[:, :3] = np.eye(3)
            J[:, 3:] = -skew(pw)
            rows_r.append(r)
            rows_J.append(J)
            rows_s.append(np.full(3, cur_c.sigma))
        # 陀螺相对旋转先验(世界系左乘扰动下 J = [0, I])
        if R_tgt is not None:
            r_rot = log_so3(R @ R_tgt.T)
            J = np.zeros((3, 6))
            J[:, 3:] = np.eye(3)
            rows_r.append(r_rot)
            rows_J.append(J)
            rows_s.append(np.full(3, self.gyro_sigma))
        return rows_r, rows_J, rows_s

    @staticmethod
    def _perp_basis(u: np.ndarray) -> np.ndarray:
        a = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        e1 = np.cross(u, a)
        e1 /= max(float(np.linalg.norm(e1)), 1e-9)
        e2 = np.cross(u, e1)
        return np.stack([e1, e2])

    def _assemble(self, scan, matches, T, R_tgt):
        rows_r, rows_J, rows_s = self._residuals(scan, matches, T, R_tgt)
        if not rows_r:
            return None, None, None, None
        r = np.concatenate(rows_r)
        J = np.concatenate(rows_J, axis=0)
        s = np.concatenate(rows_s)
        rn = r / s
        abs_rn = np.abs(rn)
        w = np.where(abs_rn <= self.huber_delta,
                     1.0, self.huber_delta / np.maximum(abs_rn, 1e-9))
        wJ = J * (w / (s * s))[:, None]
        H = J.T @ wJ
        g = J.T @ (w * rn / s)
        cost = float(np.sum(np.where(abs_rn <= self.huber_delta,
                                     0.5 * rn ** 2,
                                     self.huber_delta * (abs_rn - 0.5 * self.huber_delta))))
        return H, g, cost, (r, J, s, w)

    def _optimize(self, scan, matches, T0, R_tgt):
        T = T0.copy()
        lam = self.lm_lambda0
        H, g, cost, aux = self._assemble(scan, matches, T, R_tgt)
        if H is None:
            return T, 0.0, float("nan"), np.eye(6) * 1e-6, None
        for _ in range(self.lm_iters):
            A = H + lam * np.diag(np.diag(H) + 1e-12)
            try:
                delta = np.linalg.solve(A, -g)
            except np.linalg.LinAlgError:
                delta = np.linalg.lstsq(A, -g, rcond=None)[0]
            if not np.all(np.isfinite(delta)) or np.linalg.norm(delta[:3]) > 2.0:
                lam = min(lam * 4.0, 1e6)
                continue
            T_new = exp_se3_left(delta, T)
            H2, g2, cost2, aux2 = self._assemble(scan, matches, T_new, R_tgt)
            if cost2 is not None and cost2 < cost:
                T, H, g, cost, aux = T_new, H2, g2, cost2, aux2
                lam = max(lam * 0.5, 1e-8)
                if float(np.linalg.norm(delta)) < 1e-6:
                    break
            else:
                lam = min(lam * 4.0, 1e6)
        r, _J, _s, _w = aux
        geom_n = r.shape[0] - (3 if R_tgt is not None else 0)
        rg = r[:max(0, geom_n)]
        rms = float(np.sqrt(np.mean(rg * rg))) if rg.size else float("nan")
        return T, cost, rms, H, aux

    def _posterior_inliers(self, scan, matches, T):
        inliers = {"planes": [], "lines": [], "corners": []}
        independent = {"planes": [], "lines": [], "corners": []}
        thresholds = {"planes": self.posterior_plane_inlier,
                      "lines": self.posterior_line_inlier,
                      "corners": self.posterior_corner_inlier}
        sum_sq, n_rows = 0.0, 0
        for kind in ("planes", "lines", "corners"):
            for match in matches[kind]:
                single = {"planes": [], "lines": [], "corners": []}
                single[kind] = [match]
                rows_r, _rows_J, _rows_s = self._residuals(scan, single, T, None)
                if not rows_r:
                    continue
                r = np.concatenate(rows_r)
                value = float(np.sqrt(np.mean(r * r))) if r.size else float("inf")
                if not np.isfinite(value) or value > thresholds[kind]:
                    continue
                inliers[kind].append(match)
                sum_sq += float(r @ r)
                n_rows += r.size
                if kind == "planes":
                    is_independent = not match[2].class_name.startswith("door")
                elif kind == "lines":
                    is_independent = match[2].kind not in _DOOR_KINDS \
                        and not match[2].kind.startswith("door")
                else:
                    is_independent = not match[2].kind.startswith("door")
                if is_independent:
                    independent[kind].append(match)
        rms = float(np.sqrt(sum_sq / n_rows)) if n_rows else float("nan")
        diag = {
            "n_posterior_inliers": sum(len(v) for v in inliers.values()),
            "n_plane_inliers": len(inliers["planes"]),
            "n_line_inliers": len(inliers["lines"]),
            "n_corner_inliers": len(inliers["corners"]),
            "n_independent_inliers": sum(len(v) for v in independent.values()),
            "n_independent_plane_inliers": len(independent["planes"]),
            "n_independent_line_inliers": len(independent["lines"]),
            "n_independent_corner_inliers": len(independent["corners"]),
        }
        return inliers, independent, rms, diag

    def _scaled_jacobian(self, aux):
        if aux is None:
            return None
        _r, J, s, w = aux
        Jw = J * (np.sqrt(w) / s)[:, None]
        scales = np.array([1.0, 1.0, 1.0,
                           self.info_rotation_scale_m,
                           self.info_rotation_scale_m,
                           self.info_rotation_scale_m])
        return Jw * scales[None, :], scales

    def _spectrum(self, aux):
        scaled = self._scaled_jacobian(aux)
        if scaled is None:
            return 0.0, np.zeros(6), np.zeros(6)
        A, scales = scaled
        H = A.T @ A
        evals, evecs = np.linalg.eigh(0.5 * (H + H.T))
        order = np.argsort(evals)[::-1]
        evals = np.maximum(evals[order], 0.0)
        evecs = evecs[:, order]
        spectrum = np.sqrt(evals)
        ratio = float(spectrum[-1] / spectrum[0]) if spectrum[0] > 1e-12 else 0.0
        mode = evecs[:, -1] / scales
        mode /= max(float(np.linalg.norm(mode)), 1e-12)
        return ratio, spectrum, mode

    def _project_weak_solution(self, T_pred, T_sol, aux):
        scaled = self._scaled_jacobian(aux)
        if scaled is None:
            return T_pred.copy()
        A, scales = scaled
        H = A.T @ A
        evals, evecs = np.linalg.eigh(0.5 * (H + H.T))
        cutoff = max(float(np.max(evals)), 0.0) * self.weak_info_ratio ** 2
        weak = evals <= max(cutoff, 1e-15)
        if not np.any(weak):
            return T_sol.copy()
        correction = T_sol @ np.linalg.inv(T_pred)
        delta = np.zeros(6)
        delta[:3] = correction[:3, 3]
        delta[3:] = log_so3(correction[:3, :3])
        if not np.all(np.isfinite(delta)):
            return T_pred.copy()
        q = delta / scales
        for i in np.flatnonzero(weak):
            v = evecs[:, i]
            q -= float(v @ q) * v
        return exp_se3_left(q * scales, T_pred)

    def _covariance(self, H):
        if H is None:
            return np.eye(6) * self.unobservable_cov
        H = 0.5 * (H + H.T)
        evals, evecs = np.linalg.eigh(H)
        evals = np.maximum(evals, 0.0)
        cutoff = max(float(np.max(evals)) * 1e-12, 1e-15)
        observed = evals > cutoff
        cov = np.zeros((6, 6))
        if np.any(observed):
            v = evecs[:, observed]
            cov = (v * (1.0 / evals[observed])[None, :]) @ v.T
        if np.any(~observed):
            v = evecs[:, ~observed]
            cov += (v @ v.T) * self.unobservable_cov
        return 0.5 * (cov + cov.T)

    def _analyze(self, H: np.ndarray, aux):
        """固定物理尺度的完整六模式谱；可观测块求逆，零空间单独膨胀。"""
        ratio, spectrum, mode = self._spectrum(aux)
        self._last_spectrum = spectrum
        self._last_weak_mode = mode
        weak_dir = np.zeros(3)
        if ratio < self.weak_info_ratio:
            if float(np.linalg.norm(mode[:3])) > 0.5:
                weak_dir = mode[:3] / max(float(np.linalg.norm(mode[:3])), 1e-12)
            elif float(np.linalg.norm(mode[3:])) > 1e-12:
                weak_dir = mode[3:] / float(np.linalg.norm(mode[3:]))
        return weak_dir, ratio, self._covariance(H)
