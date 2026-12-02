"""Self-contained RGB-D front-end: ORB + measured depth + PnP RANSAC.

Independent of stella_vslam_py and of the structural edge pipeline. Poses are
T_world_camera; the first frame is the world origin. Failure inherits the last
pose for continuity but is reported as not measured and is never trusted for
mapping.
"""
from __future__ import annotations

from dataclasses import dataclass
import time

import cv2
import numpy as np

REASONS = (
    "first_frame", "no_features", "insufficient_matches", "pnp_failed",
    "insufficient_depth", "invalid_input",
)


@dataclass
class FrontendConfig:
    min_depth_m: float = 0.15
    max_depth_m: float = 10.0
    n_features: int = 1000
    max_match_ratio: float = 0.9
    min_matches: int = 12
    min_inliers: int = 20
    pnp_iters: int = 200
    reproj_px: float = 6.0
    kf_trans_m: float = 0.05
    kf_rot_deg: float = 5.0
    max_fail_streak: int = 5
    depth_search_radius: int = 1
    translation_ransac_iters: int = 100
    translation_ransac_seed: int = 12345
    gyro_gate_deg: float = 0.0
    adaptive_features: bool = False
    adaptive_min_features: int = 300
    adaptive_n_features: int = 2000


def _positive(value, name):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


class RgbdFrontend:
    """Streaming ORB/PnP RGB-D odometry with reference-keyframe re-anchoring."""

    def __init__(self, cfg, K):
        self.cfg = FrontendConfig(**(cfg or {}))
        for name in ("min_depth_m", "max_depth_m", "max_match_ratio", "reproj_px",
                     "kf_trans_m", "kf_rot_deg"):
            _positive(getattr(self.cfg, name), name)
        if self.cfg.min_depth_m >= self.cfg.max_depth_m:
            raise ValueError("min_depth_m must be below max_depth_m")
        for name in ("n_features", "min_matches", "min_inliers", "pnp_iters",
                     "max_fail_streak", "translation_ransac_iters",
                     "translation_ransac_seed"):
            value = getattr(self.cfg, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.cfg.min_inliers < 4 or self.cfg.min_inliers > self.cfg.n_features:
            raise ValueError("min_inliers must be within [4, n_features]")
        self.cfg.depth_search_radius = int(self.cfg.depth_search_radius)
        if not 0 <= self.cfg.depth_search_radius <= 4:
            raise ValueError("depth_search_radius must be within [0, 4]")
        self.fx, self.fy, self.cx, self.cy = (float(v) for v in K)
        if not all(np.isfinite(v) for v in (self.fx, self.fy)) or self.fx <= 0 or self.fy <= 0:
            raise ValueError("intrinsics must be finite with positive focal length")
        self._K = np.array([[self.fx, 0., self.cx], [0., self.fy, self.cy], [0., 0., 1.]])
        self._orb = cv2.ORB_create(nfeatures=self.cfg.n_features)
        self._orb_adaptive = None
        for name in ("adaptive_min_features", "adaptive_n_features"):
            value = getattr(self.cfg, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.cfg.adaptive_n_features < self.cfg.n_features:
            raise ValueError("adaptive_n_features must not be below n_features")
        self._ref_xy = None
        self._ref_desc = None
        self._ref_pts = None
        self._ref_T = None
        self._last_T = np.eye(4)
        self._last_stamp_ns = None
        self._fail_streak = 0
        self._R_ref_prev = np.eye(3)
        self.cfg.gyro_gate_deg = float(self.cfg.gyro_gate_deg)
        if not np.isfinite(self.cfg.gyro_gate_deg) or self.cfg.gyro_gate_deg < 0:
            raise ValueError("gyro_gate_deg must be finite and nonnegative (0 disables)")
        self._offsets = sorted(
            ((du, dv) for du in range(-self.cfg.depth_search_radius, self.cfg.depth_search_radius + 1)
             for dv in range(-self.cfg.depth_search_radius, self.cfg.depth_search_radius + 1)),
            key=lambda o: (o[0] * o[0] + o[1] * o[1], o))

    # ---------------------------------------------------------------- geometry
    def _points(self, xy, depth):
        """Back-project keypoints using the nearest valid depth in a small window."""
        xy = np.asarray(xy, dtype=np.float64)
        pts = np.full((len(xy), 3), np.nan, dtype=np.float64)
        if not len(xy):
            return pts
        h, w = depth.shape
        u = np.round(xy[:, 0]).astype(int)
        v = np.round(xy[:, 1]).astype(int)
        z = np.full(len(xy), np.nan, dtype=np.float64)
        found = np.zeros(len(xy), dtype=bool)
        for du, dv in self._offsets:
            uu, vv = u + du, v + dv
            inside = (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h) & ~found
            if not inside.any():
                continue
            cand = np.full(len(xy), np.nan, dtype=np.float64)
            cand[inside] = depth[vv[inside], uu[inside]]
            good = np.isfinite(cand) & (cand >= self.cfg.min_depth_m) & (cand <= self.cfg.max_depth_m)
            z[good & ~found] = cand[good & ~found]
            found |= good
        valid = np.isfinite(z)
        pts[valid, 0] = (xy[valid, 0] - self.cx) / self.fx * z[valid]
        pts[valid, 1] = (xy[valid, 1] - self.cy) / self.fy * z[valid]
        pts[valid, 2] = z[valid]
        return pts

    @staticmethod
    def _match(ref_desc, cur_desc, ratio):
        """Ratio-tested, mutually unique Hamming matches."""
        if ref_desc is None or cur_desc is None or len(ref_desc) < 2 or len(cur_desc) < 2:
            return np.zeros(0, int), np.zeros(0, int)
        bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        forward = bf.knnMatch(ref_desc, cur_desc, k=2)
        reverse = bf.match(cur_desc, ref_desc)
        back = {m.queryIdx: m.trainIdx for m in reverse}
        idx_ref, idx_cur = [], []
        for pair in forward:
            if len(pair) < 2 or pair[0].distance >= ratio * pair[1].distance:
                continue
            r, c = pair[0].queryIdx, pair[0].trainIdx
            if back.get(c) == r:
                idx_ref.append(r)
                idx_cur.append(c)
        return np.asarray(idx_ref, int), np.asarray(idx_cur, int)

    def _extract(self, gray, mask):
        kps, desc = self._orb.detectAndCompute(gray, mask)
        if self.cfg.adaptive_features and (desc is None or len(kps) < self.cfg.adaptive_min_features):
            if self._orb_adaptive is None:
                self._orb_adaptive = cv2.ORB_create(nfeatures=self.cfg.adaptive_n_features)
            kps2, desc2 = self._orb_adaptive.detectAndCompute(gray, mask)
            if desc2 is not None and len(kps2) > len(kps):
                return kps2, desc2
        return kps, desc

    def _solve(self, pts, xy):
        if len(pts) < self.cfg.min_inliers:
            return None
        try:
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                pts, xy.astype(np.float64), self._K, np.zeros((1, 5)),
                iterationsCount=self.cfg.pnp_iters,
                reprojectionError=self.cfg.reproj_px,
                flags=cv2.SOLVEPNP_EPNP)
        except cv2.error:
            return None
        if not ok or inliers is None or len(inliers) < self.cfg.min_inliers:
            return None
        inliers = np.asarray(inliers).ravel()
        R, _ = cv2.Rodrigues(rvec)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, tvec.ravel()
        projected, _ = cv2.projectPoints(pts[inliers], rvec, tvec, self._K, np.zeros((1, 5)))
        error = projected.reshape(-1, 2) - xy[inliers]
        rms = float(np.sqrt(np.mean(np.sum(error ** 2, axis=1))))
        return T, len(inliers), rms

    @staticmethod
    def _angle(Ra, Rb):
        return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1.) / 2., -1., 1.))))

    def _solve_translation(self, R_cur_ref, pts, xy):
        """Translation-only RANSAC with rotation fixed by the IMU prior."""
        count = len(pts)
        if count < max(3, self.cfg.min_inliers):
            return None
        q = (xy.astype(np.float64) - np.array([self.cx, self.cy])) / np.array([self.fx, self.fy])
        a = pts @ R_cur_ref.T
        A = np.zeros((2 * count, 3))
        b = np.zeros(2 * count)
        A[0::2, 1], A[0::2, 2] = -1., q[:, 1]
        b[0::2] = a[:, 1] - q[:, 1] * a[:, 2]
        A[1::2, 0], A[1::2, 2] = 1., -q[:, 0]
        b[1::2] = -a[:, 0] + q[:, 0] * a[:, 2]
        rng = np.random.default_rng(self.cfg.translation_ransac_seed)
        best = None
        for _ in range(self.cfg.translation_ransac_iters):
            idx = rng.choice(count, 3, replace=False)
            t, *_ = np.linalg.lstsq(A[np.sort(np.concatenate([2 * idx, 2 * idx + 1]))],
                                    b[np.sort(np.concatenate([2 * idx, 2 * idx + 1]))], rcond=None)
            inliers = self._translation_inliers(R_cur_ref, pts, xy, t, a)
            if inliers is None:
                continue
            if best is None or len(inliers) > len(best[0]):
                best = (inliers, t)
        if best is None or len(best[0]) < self.cfg.min_inliers:
            return None
        inliers = best[0]
        t, *_ = np.linalg.lstsq(A[np.sort(np.concatenate([2 * inliers, 2 * inliers + 1]))],
                                b[np.sort(np.concatenate([2 * inliers, 2 * inliers + 1]))], rcond=None)
        inliers = self._translation_inliers(R_cur_ref, pts, xy, t, a)
        if inliers is None or len(inliers) < self.cfg.min_inliers:
            return None
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R_cur_ref, t.ravel()
        pred = a[inliers] + t
        uv = np.column_stack([self.fx * pred[:, 0] / pred[:, 2] + self.cx,
                              self.fy * pred[:, 1] / pred[:, 2] + self.cy])
        rms = float(np.sqrt(np.mean(np.sum((uv - xy[inliers]) ** 2, axis=1))))
        return T, len(inliers), rms

    def _translation_inliers(self, R_cur_ref, pts, xy, t, a):
        pred = a + t
        z = pred[:, 2]
        ok = z > 1e-6
        uv = np.full_like(xy, np.nan, dtype=np.float64)
        uv[ok, 0] = self.fx * pred[ok, 0] / z[ok] + self.cx
        uv[ok, 1] = self.fy * pred[ok, 1] / z[ok] + self.cy
        err = np.linalg.norm(uv - xy, axis=1)
        inliers = np.where(ok & (err <= self.cfg.reproj_px))[0]
        return inliers if len(inliers) else None

    @staticmethod
    def _so3(R):
        u, _, vt = np.linalg.svd(R)
        out = u @ vt
        if np.linalg.det(out) < 0:
            u[:, -1] *= -1
            out = u @ vt
        return out

    def _set_reference(self, T_wc, xy, desc, depth):
        pts = self._points(xy, depth)
        ok = np.isfinite(pts).all(axis=1)
        if ok.sum() < self.cfg.min_matches:
            return False
        self._ref_xy = xy[ok]
        self._ref_desc = desc[ok]
        self._ref_pts = pts[ok]
        self._ref_T = T_wc.copy()
        return True

    def _result(self, stamp_ns, started, T, state, reason, **extra):
        result = {
            "schema_version": 1, "stamp_ns": stamp_ns,
            "state": state, "reason": reason,
            "valid": state == "TRACKING",
            "T_world_camera": np.asarray(T).tolist(),
            "elapsed_ms": (time.perf_counter() - started) * 1000.0,
            "fail_streak": self._fail_streak,
        }
        result.update(extra)
        return result

    # ------------------------------------------------------------------ update
    def update(self, stamp_ns, gray, depth_m, mask=None, gyro_rotation=None,
               gyro_coverage=None):
        started = time.perf_counter()
        if type(stamp_ns) is not int or stamp_ns < 0:
            raise ValueError("stamp_ns must be a nonnegative integer")
        if self._last_stamp_ns is not None and stamp_ns <= self._last_stamp_ns:
            raise ValueError("stamp_ns must be strictly increasing")
        if not isinstance(gray, np.ndarray) or gray.dtype != np.uint8 or gray.ndim != 2:
            raise ValueError("gray must be an HxW uint8 array")
        if not isinstance(depth_m, np.ndarray) or depth_m.shape != gray.shape \
                or not np.issubdtype(depth_m.dtype, np.floating):
            raise ValueError("depth_m must be a float HxW array matching gray")
        if mask is not None and (not isinstance(mask, np.ndarray)
                                 or mask.shape != gray.shape or mask.dtype != bool):
            raise ValueError("mask must be a bool HxW array matching gray")
        R_prev_cur = None
        if gyro_rotation is not None:
            R_prev_cur = np.asarray(gyro_rotation, dtype=np.float64)
            if R_prev_cur.shape != (3, 3) or not np.all(np.isfinite(R_prev_cur)) \
                    or np.linalg.norm(R_prev_cur.T @ R_prev_cur - np.eye(3)) > 1e-5 \
                    or abs(np.linalg.det(R_prev_cur) - 1.) > 1e-6:
                raise ValueError("gyro_rotation must be a finite proper rotation")
        if gyro_coverage is not None:
            gyro_coverage = float(gyro_coverage)
            if not np.isfinite(gyro_coverage) or not 0.0 <= gyro_coverage <= 1.0:
                raise ValueError("gyro_coverage must be within [0, 1]")
        R_ref_cur = self._R_ref_prev @ R_prev_cur if R_prev_cur is not None else None
        self._last_stamp_ns = stamp_ns
        valid_depth = np.isfinite(depth_m) & (depth_m >= self.cfg.min_depth_m) & (depth_m <= self.cfg.max_depth_m)
        if valid_depth.mean() < 1e-4:
            self._fail_streak += 1
            if self._fail_streak >= self.cfg.max_fail_streak:
                self._fail_streak = 0
            if R_ref_cur is not None:
                self._R_ref_prev = R_ref_cur
            return self._result(stamp_ns, started, self._last_T, "DEGRADED",
                                "insufficient_depth", n_features=0, n_matches=0, n_inliers=0,
                                support_mode="none", gyro_coverage=gyro_coverage)
        use_mask = None if mask is None else (mask.astype(np.uint8) * 255)
        kps, desc = self._extract(gray, use_mask)
        if desc is None or len(kps) < self.cfg.min_matches:
            self._fail_streak += 1
            if self._fail_streak >= self.cfg.max_fail_streak and self._ref_pts is not None:
                self._fail_streak = 0
            if R_ref_cur is not None:
                self._R_ref_prev = R_ref_cur
            return self._result(stamp_ns, started, self._last_T, "DEGRADED",
                                "no_features", n_features=0, n_matches=0, n_inliers=0,
                                support_mode="none", gyro_coverage=gyro_coverage)
        xy = np.array([k.pt for k in kps], dtype=np.float32)
        if self._ref_pts is None:
            self._set_reference(np.eye(4), xy, desc, depth_m)
            self._R_ref_prev = np.eye(3)
            self._last_T = np.eye(4).copy()
            return self._result(stamp_ns, started, self._last_T, "INIT", "first_frame",
                                n_features=len(xy), n_matches=0, n_inliers=0,
                                is_keyframe=True, reanchored=False,
                                depth_valid_fraction=float(valid_depth.mean()))
        idx_ref, idx_cur = self._match(self._ref_desc, desc, self.cfg.max_match_ratio)
        if len(idx_ref) < self.cfg.min_matches:
            self._fail_streak += 1
            if self._fail_streak >= self.cfg.max_fail_streak:
                if self._set_reference(self._last_T, xy, desc, depth_m):
                    self._fail_streak = 0
                    self._R_ref_prev = np.eye(3)
            if R_ref_cur is not None:
                self._R_ref_prev = R_ref_cur
            return self._result(stamp_ns, started, self._last_T, "DEGRADED",
                                "insufficient_matches", n_features=len(xy),
                                n_matches=int(len(idx_ref)), n_inliers=0,
                                depth_valid_fraction=float(valid_depth.mean()),
                                support_mode="none", gyro_coverage=gyro_coverage)
        solved = self._solve(self._ref_pts[idx_ref], xy[idx_cur])
        support_mode = "pnp"
        if solved is None and R_ref_cur is not None:
            solved = self._solve_translation(R_ref_cur.T, self._ref_pts[idx_ref], xy[idx_cur])
            support_mode = "gyro_translation"
        if solved is None:
            self._fail_streak += 1
            if self._fail_streak >= self.cfg.max_fail_streak:
                if self._set_reference(self._last_T, xy, desc, depth_m):
                    self._fail_streak = 0
                    self._R_ref_prev = np.eye(3)
            if R_ref_cur is not None:
                self._R_ref_prev = R_ref_cur
            return self._result(stamp_ns, started, self._last_T, "DEGRADED",
                                "pnp_failed", n_features=len(xy),
                                n_matches=int(len(idx_ref)), n_inliers=0,
                                depth_valid_fraction=float(valid_depth.mean()),
                                support_mode="none", gyro_coverage=gyro_coverage)
        T_cur_ref, inliers, rms = solved
        T_wc = self._ref_T @ np.linalg.inv(T_cur_ref)
        T_wc[:3, :3] = self._so3(T_wc[:3, :3])
        translation = float(np.linalg.norm(T_cur_ref[:3, 3]))
        rotation = float(np.degrees(np.arccos(np.clip((np.trace(T_cur_ref[:3, :3]) - 1.) / 2., -1., 1.))))
        keyframe = translation > self.cfg.kf_trans_m or rotation > self.cfg.kf_rot_deg
        reanchored = False
        if keyframe and self._set_reference(T_wc, xy, desc, depth_m):
            reanchored = True
            self._fail_streak = 0
        if reanchored:
            self._R_ref_prev = np.eye(3)
        elif support_mode == "gyro_translation" and R_ref_cur is not None:
            self._R_ref_prev = R_ref_cur
        else:
            self._R_ref_prev = T_cur_ref[:3, :3].T
        gyro_error = None
        if R_ref_cur is not None:
            gyro_error = self._angle(T_cur_ref[:3, :3], R_ref_cur.T)
            if self.cfg.gyro_gate_deg > 0 and gyro_error > self.cfg.gyro_gate_deg:
                self._fail_streak += 1
                return self._result(stamp_ns, started, self._last_T, "DEGRADED",
                                    "gyro_inconsistent", n_features=len(xy),
                                    n_matches=int(len(idx_ref)), n_inliers=int(inliers),
                                    support_mode=support_mode, gyro_coverage=gyro_coverage,
                                    gyro_rotation_error_deg=gyro_error,
                                    depth_valid_fraction=float(valid_depth.mean()))
        self._last_T = T_wc.copy()
        return self._result(stamp_ns, started, T_wc, "TRACKING", "ok",
                            n_features=len(xy), n_matches=int(len(idx_ref)),
                            n_inliers=int(inliers), reprojection_rms_px=rms,
                            is_keyframe=bool(keyframe and reanchored), reanchored=reanchored,
                            reference_translation_m=translation, reference_rotation_deg=rotation,
                            depth_valid_fraction=float(valid_depth.mean()),
                            support_mode=support_mode,
                            gyro_used=R_prev_cur is not None,
                            gyro_coverage=gyro_coverage,
                            gyro_rotation_error_deg=gyro_error)