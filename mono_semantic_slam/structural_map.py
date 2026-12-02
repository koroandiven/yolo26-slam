#!/usr/bin/env python3
"""稳定边缘地图(M3, 纯算法): 候选 / 确认 / 冲突(冻结/撤回)三态的有限边
与真实角点维护。

晋升规则(plan 第 3 节, 阈值均为待标定初值):
  - 每条轨迹每个可信 KF 只有一票；KF 数、独立基线和残差均只取可信 KF；
  - 候选门框的 trusted 位姿由剔除门观测后的墙/其他结构独立验证，避免
    门扇同时决定自身位姿和稳定性；
  - 匹配检查世界系线方向、法向距离和可见区间；晋升检查可信残差中位数
    (confirm_resid_stat, 可回退 mean，排除创建帧的 0.0 残差)，并拒绝与
    已确认同 kind 边平行、世界线距/方向/支撑区间 IOU 均超限的重复轨迹。
地图保存实际支撑区间集合，不因关联或导出填平未观测空洞。无效深度、语义
不符和前景遮挡均为未知/遮挡，不累计冲突；只有连续可靠可见反证才冻结
(frozen)再撤回(withdrawn)，冻结边/角经不同可信 KF 验证后按原 ID 恢复。
节点只在 TRACKING(allow_map_update)且新建 KF 时调用 update()。
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from mono_semantic_slam.structural_scan import (
    CornerObservation, EdgeObservation, StructuralScan,
)

STATE_CANDIDATE = "candidate"
STATE_CONFIRMED = "confirmed"
STATE_FROZEN = "frozen"
STATE_WITHDRAWN = "withdrawn"

_LIVE_STATES = (STATE_CANDIDATE, STATE_CONFIRMED, STATE_FROZEN)


def _c(cfg: dict, key: str, default):
    v = cfg.get(key) if cfg else None
    return default if v is None else v


# ------------------------------------------------------------------ tracks


@dataclass
class EdgeTrack:
    track_id: int
    kind: str
    state: str
    u: np.ndarray                    # (3,) 单位线方向(世界系)
    q: np.ndarray                    # (3,) 线上锚点(世界系)
    lo: float                        # 全部支撑区间的外包范围(沿 u, 相对 q)
    hi: float
    support: str
    sigma: float
    obs_kfs: List[int] = field(default_factory=list)
    trusted_kfs: List[int] = field(default_factory=list)
    misses: int = 0
    sum_resid: float = 0.0
    n_resid: int = 0
    resid_by_kf: Dict[int, List[float]] = field(default_factory=dict)
    spans: List[Tuple[float, float]] = field(default_factory=list)
    recovery_kfs: List[int] = field(default_factory=list)
    creation_kf: Optional[int] = None

    @property
    def trusted_obs(self) -> int:
        return len(self.trusted_kfs)

    @property
    def p0(self) -> np.ndarray:
        return self.q + self.u * self.lo

    @property
    def p1(self) -> np.ndarray:
        return self.q + self.u * self.hi

    @property
    def midpoint(self) -> np.ndarray:
        return self.q + self.u * (0.5 * (self.lo + self.hi))

    @property
    def length(self) -> float:
        return float(sum(hi - lo for lo, hi in self.spans))

    @property
    def mean_resid(self) -> float:
        return self.sum_resid / max(self.n_resid, 1)

    @property
    def trusted_mean_resid(self) -> float:
        vals = [float(np.mean(self.resid_by_kf[k])) for k in self.trusted_kfs
                if self.resid_by_kf.get(k)]
        return float(np.mean(vals)) if vals else float("inf")

    @property
    def trusted_median_resid(self) -> float:
        """Robust identity residual: per-KF means excluding the creating frame.

        The creating observation has no association measurement; including its
        zero residual would bias a 3-KF track downward and let a false edge
        pass. Large association residuals stay in the median (median is already
        robust); only the zero creation sample is excluded.
        """
        vals = [float(np.mean(self.resid_by_kf[k])) for k in self.trusted_kfs
                if k != self.creation_kf and self.resid_by_kf.get(k)]
        return float(np.median(vals)) if vals else float("inf")

    @property
    def trusted_resid(self) -> float:
        return self.trusted_median_resid


@dataclass
class CornerTrack:
    track_id: int
    kind: str
    state: str
    point: np.ndarray
    sigma: float
    obs_kfs: List[int] = field(default_factory=list)
    trusted_kfs: List[int] = field(default_factory=list)
    misses: int = 0
    resid_by_kf: Dict[int, List[float]] = field(default_factory=dict)
    recovery_kfs: List[int] = field(default_factory=list)
    creation_kf: Optional[int] = None

    @property
    def trusted_obs(self) -> int:
        return len(self.trusted_kfs)

    @property
    def trusted_mean_resid(self) -> float:
        vals = [float(np.mean(self.resid_by_kf[k])) for k in self.trusted_kfs
                if self.resid_by_kf.get(k)]
        return float(np.mean(vals)) if vals else float("inf")

    @property
    def trusted_median_resid(self) -> float:
        vals = [float(np.mean(self.resid_by_kf[k])) for k in self.trusted_kfs
                if k != self.creation_kf and self.resid_by_kf.get(k)]
        return float(np.median(vals)) if vals else float("inf")

    @property
    def trusted_resid(self) -> float:
        return self.trusted_median_resid


# -------------------------------------------------------------------- map


class StructuralMap:
    def __init__(self, cfg: dict, fx: float = 0.0, fy: float = 0.0,
                 cx: float = 0.0, cy: float = 0.0):
        self.cfg = cfg or {}
        self.fx, self.fy, self.cx, self.cy = fx, fy, cx, cy
        self.assoc_dir_cos = float(np.cos(np.deg2rad(
            float(_c(self.cfg, "assoc_dir_deg", 10.0)))))
        self.assoc_dist = float(_c(self.cfg, "assoc_dist_m", 0.10))
        self.assoc_corner_dist = float(_c(self.cfg, "assoc_corner_dist_m", 0.15))
        self.join_gap = float(_c(self.cfg, "join_gap_m", 0.25))
        self.min_confirm = int(_c(self.cfg, "min_confirm_keyframes", 3))
        self.min_baseline = float(_c(self.cfg, "min_baseline_m", 0.15))
        self.min_trusted = int(_c(self.cfg, "min_trusted_obs", 3))
        self.max_confirm_resid = float(_c(self.cfg, "max_confirm_resid_m", 0.08))
        self.confirm_resid_stat = str(
            _c(self.cfg, "confirm_resid_stat", "median")).lower()
        if self.confirm_resid_stat not in ("mean", "median"):
            raise ValueError("confirm_resid_stat must be 'mean' or 'median'")
        self.duplicate_suppression = bool(
            _c(self.cfg, "duplicate_suppression", True))
        self.duplicate_dist = float(_c(self.cfg, "duplicate_dist_m", 0.30))
        self.duplicate_cos = float(_c(self.cfg, "duplicate_cos", 0.95))
        self.duplicate_span_iou = float(
            _c(self.cfg, "duplicate_span_iou", 0.70))
        self.freeze_misses = int(_c(self.cfg, "freeze_misses", 5))
        self.withdraw_misses = int(_c(self.cfg, "withdraw_misses", 10))
        self.recover_observations = int(_c(self.cfg, "recover_observations", 2))
        self.occlusion_depth = float(_c(self.cfg, "occlusion_depth_m", 0.25))
        self.visible_depth_tol = float(_c(self.cfg, "visible_depth_tol_m", 0.35))
        self.visible_min_samples = int(_c(self.cfg, "visible_min_samples", 2))
        self.edge_sample_step = float(_c(self.cfg, "edge_sample_step_m", 0.05))
        self.voxel_size = float(_c(self.cfg, "voxel_size_m", 0.05))
        self.edges: Dict[int, EdgeTrack] = {}
        self.corners: Dict[int, CornerTrack] = {}
        self.keyframes: Dict[int, Tuple[np.ndarray, float]] = {}
        self._next_id = 1
        self._events: List[dict] = []
        self._scan_seq = 0

    # ------------------------------------------------------------- 主更新

    def update(self, kf_id: int, T_wc: np.ndarray, scan_w: StructuralScan,
               trusted: bool, visibility: Optional[dict] = None,
               scan_seq: Optional[int] = None) -> Dict[str, object]:
        """以可信位姿关键帧更新地图；每轨迹每个可信 KF 仅投一票。"""
        self.keyframes[int(kf_id)] = (T_wc.copy(), float(scan_w.stamp))
        if len(self.keyframes) > 500:
            for old in sorted(self.keyframes)[:-500]:
                del self.keyframes[old]
        self._events = []
        self._scan_seq = int(scan_seq if scan_seq is not None else kf_id)
        summary: Dict[str, object] = {
            "new_edges": 0, "promoted": 0, "frozen": 0, "withdrawn": 0,
            "duplicates_suppressed": 0,
            "new_corners": 0, "recovered": 0, "occluded": 0, "unknown": 0,
        }
        matched_e, matched_c = set(), set()
        for e in scan_w.edges:
            tid = self._match_edge(e)
            if tid is None:
                tid = self._add_edge(e, kf_id, trusted)
                summary["new_edges"] += 1
            else:
                self._update_edge(self.edges[tid], e, kf_id, trusted)
            matched_e.add(tid)
            self._recover_track(self.edges[tid], kf_id, trusted, summary)
        for c in scan_w.corners:
            tid = self._match_corner(c)
            if tid is None:
                tid = self._add_corner(c, kf_id, trusted)
                summary["new_corners"] += 1
            else:
                self._update_corner(self.corners[tid], c, kf_id, trusted)
            matched_c.add(tid)
            self._recover_track(self.corners[tid], kf_id, trusted, summary)
        for kind, tracks in (("edge", self.edges), ("corner", self.corners)):
            for tr in tracks.values():
                if tr.state != STATE_CANDIDATE or not self._promotable(tr):
                    continue
                duplicate = (self._duplicate_edge(tr)
                             if kind == "edge" and self.duplicate_suppression
                             else None)
                if duplicate is not None:
                    other, dist, cos, iou = duplicate
                    self._transition(tr, kind, STATE_WITHDRAWN,
                                     "duplicate_confirmed")
                    self._events[-1].update({
                        "duplicate_of": int(other.track_id),
                        "duplicate_dist_m": float(dist),
                        "duplicate_cos": float(cos),
                        "duplicate_span_iou": float(iou),
                        "kept_trusted_kfs": list(other.trusted_kfs),
                    })
                    summary["duplicates_suppressed"] += 1
                    continue
                self._transition(tr, kind, STATE_CONFIRMED, "trusted_keyframes")
                summary["promoted"] += 1
        for tid, tr in self.edges.items():
            if tr.state not in _LIVE_STATES or tid in matched_e:
                continue
            state = self._edge_visibility(tr, T_wc, scan_w.image_shape, visibility)
            if state != "visible":
                summary[state] += 1
                continue
            tr.misses += 1
            self._conflict_track(tr, "edge", summary)
        for tid, tr in self.corners.items():
            if tr.state not in _LIVE_STATES or tid in matched_c:
                continue
            state = self._points_visibility([tr.point], tr.kind, T_wc,
                                            scan_w.image_shape, visibility)
            if state != "visible":
                summary[state] += 1
                continue
            tr.misses += 1
            self._conflict_track(tr, "corner", summary)
        summary["events"] = self.drain_events()
        return summary

    def drain_events(self) -> List[dict]:
        events = list(self._events)
        self._events = []
        return events

    def _transition(self, tr, kind: str, new_state: str, reason: str):
        old_state = tr.state
        if old_state == new_state:
            return
        tr.state = new_state
        self._events.append({
            "track_id": int(tr.track_id), "track_type": kind, "kind": tr.kind,
            "old_state": old_state, "new_state": new_state, "reason": reason,
            "scan_seq": self._scan_seq, "trusted_kfs": list(tr.trusted_kfs),
            "trusted_mean_resid_m": float(tr.trusted_mean_resid),
            "trusted_median_resid_m": float(tr.trusted_median_resid),
            "confirm_resid_stat": self.confirm_resid_stat,
        })

    def _recover_track(self, tr, kf_id: int, trusted: bool, summary: Dict[str, object]):
        if tr.state != STATE_FROZEN:
            return
        if trusted and int(kf_id) not in tr.recovery_kfs:
            tr.recovery_kfs.append(int(kf_id))
        if len(tr.recovery_kfs) >= self.recover_observations:
            tr.recovery_kfs = []
            self._transition(tr, "corner" if hasattr(tr, "point") else "edge",
                             STATE_CONFIRMED, "verified_reappearance")
            summary["recovered"] += 1

    # ------------------------------------------------------------- 关联

    def _match_edge(self, e: EdgeObservation) -> Optional[int]:
        best, best_d = None, None
        u = e.direction
        for tid, tr in self.edges.items():
            if tr.state not in _LIVE_STATES or tr.kind != e.kind:
                continue
            cos = float(tr.u @ u)
            if abs(cos) < self.assoc_dir_cos:
                continue
            d = float(np.linalg.norm(np.cross(tr.u, e.midpoint - tr.midpoint)))
            if d > self.assoc_dist:
                continue
            # 可见区间交叠(沿 track 方向投影)
            t0 = float((e.p0 - tr.q) @ tr.u)
            t1 = float((e.p1 - tr.q) @ tr.u)
            lo, hi = min(t0, t1), max(t0, t1)
            gap = max(tr.lo - hi, lo - tr.hi)
            if gap > self.join_gap:
                continue
            if best_d is None or d < best_d:
                best, best_d = tid, d
        return best

    def _match_corner(self, c: CornerObservation) -> Optional[int]:
        best, best_d = None, None
        for tid, tr in self.corners.items():
            if tr.state not in _LIVE_STATES or tr.kind != c.kind:
                continue
            d = float(np.linalg.norm(tr.point - c.point))
            if d <= self.assoc_corner_dist and (best_d is None or d < best_d):
                best, best_d = tid, d
        return best

    # ----------------------------------------------------------- 增/更新

    def _register_observation(self, tr, kf_id: int, trusted: bool, resid: float):
        kf_id = int(kf_id)
        if kf_id not in tr.obs_kfs:
            tr.obs_kfs.append(kf_id)
        if trusted and kf_id not in tr.trusted_kfs:
            tr.trusted_kfs.append(kf_id)
        if trusted:
            tr.resid_by_kf.setdefault(kf_id, []).append(float(resid))
        if hasattr(tr, "sum_resid"):
            tr.sum_resid += float(resid)
            tr.n_resid += 1
        tr.misses = 0

    def _add_edge(self, e: EdgeObservation, kf_id: int, trusted: bool) -> int:
        tid = self._next_id
        self._next_id += 1
        u = e.direction
        q = e.midpoint
        t0 = float((e.p0 - q) @ u)
        t1 = float((e.p1 - q) @ u)
        lo, hi = min(t0, t1), max(t0, t1)
        tr = EdgeTrack(
            track_id=tid, kind=e.kind, state="new", u=u, q=q,
            lo=lo, hi=hi, support=e.support, sigma=e.sigma, spans=[(lo, hi)],
            creation_kf=int(kf_id))
        self.edges[tid] = tr
        self._register_observation(tr, kf_id, trusted, 0.0)
        self._transition(tr, "edge", STATE_CANDIDATE, "created")
        return tid

    @staticmethod
    def _project_span(tr: EdgeTrack, p0: np.ndarray, p1: np.ndarray):
        t0 = float((p0 - tr.q) @ tr.u)
        t1 = float((p1 - tr.q) @ tr.u)
        return min(t0, t1), max(t0, t1)

    def _append_span(self, tr: EdgeTrack, lo: float, hi: float):
        spans = sorted(tr.spans + [(min(lo, hi), max(lo, hi))])
        merged: List[Tuple[float, float]] = []
        for a, b in spans:
            if merged and a <= merged[-1][1] + 1e-6:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else:
                merged.append((a, b))
        tr.spans = merged
        tr.lo = min(a for a, _b in merged)
        tr.hi = max(b for _a, b in merged)

    def _update_edge(self, tr: EdgeTrack, e: EdgeObservation,
                     kf_id: int, trusted: bool):
        u_new = e.direction
        if float(tr.u @ u_new) < 0:
            u_new = -u_new
        d = float(np.linalg.norm(np.cross(u_new, e.midpoint - tr.midpoint)))
        self._register_observation(tr, kf_id, trusted, d)
        if tr.state == STATE_FROZEN:
            return
        old_spans = [(tr.q + tr.u * a, tr.q + tr.u * b) for a, b in tr.spans]
        w = min(len(tr.obs_kfs), 20)
        tr.u = (tr.u * (w - 1) + u_new) / w
        tr.u /= max(float(np.linalg.norm(tr.u)), 1e-9)
        tr.spans = [self._project_span(tr, a, b) for a, b in old_spans]
        if not e.clipped:
            lo, hi = self._project_span(tr, e.p0, e.p1)
            self._append_span(tr, lo, hi)
        else:
            tr.lo = min(a for a, _b in tr.spans)
            tr.hi = max(b for _a, b in tr.spans)

    def _add_corner(self, c: CornerObservation, kf_id: int, trusted: bool) -> int:
        tid = self._next_id
        self._next_id += 1
        tr = CornerTrack(track_id=tid, kind=c.kind, state="new",
                         point=c.point.copy(), sigma=c.sigma,
                         creation_kf=int(kf_id))
        self.corners[tid] = tr
        self._register_observation(tr, kf_id, trusted, 0.0)
        self._transition(tr, "corner", STATE_CANDIDATE, "created")
        return tid

    def _update_corner(self, tr: CornerTrack, c: CornerObservation,
                       kf_id: int, trusted: bool):
        d = float(np.linalg.norm(c.point - tr.point))
        self._register_observation(tr, kf_id, trusted, d)
        if tr.state == STATE_FROZEN:
            return
        w = min(len(tr.obs_kfs), 20)
        tr.point = (tr.point * (w - 1) + c.point) / w

    # ----------------------------------------------------------- 晋升/冲突

    @staticmethod
    def _merged_intervals(tr, u: np.ndarray, q: np.ndarray):
        raw = []
        for lo, hi in tr.spans:
            t0 = float((tr.q + tr.u * lo - q) @ u)
            t1 = float((tr.q + tr.u * hi - q) @ u)
            raw.append((min(t0, t1), max(t0, t1)))
        raw.sort()
        merged = []
        for a, b in raw:
            if merged and a <= merged[-1][1] + 1e-9:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else:
                merged.append((a, b))
        return merged

    def _span_iou(self, a: EdgeTrack, b: EdgeTrack) -> float:
        """Support-interval IoU along the confirmed track's line axis."""
        if not a.spans or not b.spans:
            return 0.0
        ia = self._merged_intervals(a, a.u, a.q)
        ib = self._merged_intervals(b, a.u, a.q)
        inter = sum(max(0.0, min(ahi, bhi) - max(alo, blo))
                    for alo, ahi in ia for blo, bhi in ib)
        union = (sum(hi - lo for lo, hi in ia)
                 + sum(hi - lo for lo, hi in ib) - inter)
        return float(inter / union) if union > 1e-9 else 0.0

    def _duplicate_edge(self, tr: EdgeTrack):
        """Nearest confirmed same-kind edge that duplicates a promotable track."""
        best = None
        for other in self.edges.values():
            if (other.track_id == tr.track_id or other.state != STATE_CONFIRMED
                    or other.kind != tr.kind):
                continue
            cos = abs(float(tr.u @ other.u))
            if cos < self.duplicate_cos:
                continue
            dist = float(np.linalg.norm(
                np.cross(other.u, tr.midpoint - other.midpoint)))
            if dist > self.duplicate_dist:
                continue
            iou = self._span_iou(other, tr)
            if iou < self.duplicate_span_iou:
                continue
            score = (dist, -iou)
            if best is None or score < best[0]:
                best = (score, other, dist, cos, iou)
        return None if best is None else best[1:]

    def _promotable(self, tr) -> bool:
        required = max(self.min_confirm, self.min_trusted)
        resid = (tr.trusted_median_resid if self.confirm_resid_stat == "median"
                 else tr.trusted_mean_resid)
        if len(tr.trusted_kfs) < required or resid > self.max_confirm_resid:
            return False
        poses = [self.keyframes[k][0] for k in tr.trusted_kfs if k in self.keyframes]
        if len(poses) < required:
            return False
        ts = np.array([T[:3, 3] for T in poses])
        dmax = max(float(np.linalg.norm(ts[i] - ts, axis=1).max())
                   for i in range(len(ts)))
        return dmax >= self.min_baseline

    def _conflict_track(self, tr, kind: str, summary: Dict[str, object]):
        tr.recovery_kfs = []
        if tr.state == STATE_CONFIRMED and tr.misses >= self.freeze_misses:
            self._transition(tr, kind, STATE_FROZEN, "reliable_absence")
            summary["frozen"] += 1
        if tr.misses >= self.withdraw_misses:
            self._transition(tr, kind, STATE_WITHDRAWN, "persistent_reliable_absence")
            summary["withdrawn"] += 1

    def _project(self, p_w: np.ndarray, T_wc: np.ndarray,
                 image_shape: Tuple[int, int]):
        if self.fx <= 0 or self.fy <= 0:
            return None
        Rcw = T_wc[:3, :3].T
        pc = Rcw @ p_w - Rcw @ T_wc[:3, 3]
        if pc[2] < 0.3:
            return None
        h, w = image_shape
        u = self.fx * pc[0] / pc[2] + self.cx
        v = self.fy * pc[1] / pc[2] + self.cy
        if not (0 <= u < w and 0 <= v < h):
            return None
        return pc, int(round(u)), int(round(v))

    def _points_visibility(self, points: List[np.ndarray], kind: str,
                           T_wc: np.ndarray, image_shape: Tuple[int, int],
                           visibility: Optional[dict]) -> str:
        if not visibility:
            return "unknown"
        label = visibility.get("label")
        depth = visibility.get("depth")
        class_ids = visibility.get("class_ids") or {}
        if label is None or depth is None:
            return "unknown"
        names = ("door", "wall") if kind.startswith("door") else ("wall", "floor")
        valid_labels = {int(class_ids[n]) + 1 for n in names
                        if class_ids.get(n) is not None}
        reliable = 0
        occluded = False
        for point in points:
            got = self._project(point, T_wc, image_shape)
            if got is None:
                continue
            pc, u, v = got
            if not (0 <= v < depth.shape[0] and 0 <= u < depth.shape[1]):
                continue
            z = float(depth[v, u])
            if np.isfinite(z) and z > 0 and z < pc[2] - self.occlusion_depth:
                occluded = True
                continue
            if int(label[v, u]) not in valid_labels:
                continue
            if np.isfinite(z) and abs(z - pc[2]) <= self.visible_depth_tol:
                reliable += 1
        if reliable >= self.visible_min_samples:
            return "visible"
        return "occluded" if occluded else "unknown"

    def _edge_visibility(self, tr: EdgeTrack, T_wc: np.ndarray,
                         image_shape: Tuple[int, int], visibility: Optional[dict]) -> str:
        points = []
        for lo, hi in tr.spans:
            points.extend((tr.q + tr.u * lo, tr.q + tr.u * (0.5 * (lo + hi)),
                           tr.q + tr.u * hi))
        return self._points_visibility(points, tr.kind, T_wc, image_shape, visibility)

    # ------------------------------------------------------------- 输出

    def confirmed_edges(self) -> List[EdgeTrack]:
        return [t for t in self.edges.values() if t.state == STATE_CONFIRMED]

    def sample_points(self, voxel_size: Optional[float] = None,
                      step: Optional[float] = None):
        """确认边/角按步长采样 + 体素去重 → (pts (N,3) float32, ids (N,))。"""
        vs = float(voxel_size or self.voxel_size)
        st = float(step or self.edge_sample_step)
        vox: Dict[Tuple[int, int, int], Tuple[np.ndarray, int]] = {}
        for tr in self.confirmed_edges():
            for lo, hi in tr.spans:
                n = max(2, int((hi - lo) / max(st, 1e-3)) + 1)
                ts = np.linspace(lo, hi, n)
                pts = tr.q[None, :] + ts[:, None] * tr.u[None, :]
                for p in pts:
                    key = tuple((p / vs).astype(int))
                    vox.setdefault(key, (p, tr.track_id))
        for tr in self.corners.values():
            if tr.state != STATE_CONFIRMED:
                continue
            key = tuple((tr.point / vs).astype(int))
            vox.setdefault(key, (tr.point, tr.track_id))
        if not vox:
            return np.zeros((0, 3), np.float32), np.zeros((0,), np.int32)
        pts = np.array([v[0] for v in vox.values()], dtype=np.float32)
        ids = np.array([v[1] for v in vox.values()], dtype=np.int32)
        return pts, ids

    def wireframe(self) -> List[Tuple[np.ndarray, np.ndarray, int, str]]:
        """确认边的实际支撑段: (p0, p1, track_id, kind)，不填补观测空洞。"""
        return [(t.q + t.u * lo, t.q + t.u * hi, t.track_id, t.kind)
                for t in self.confirmed_edges() for lo, hi in t.spans]

    def stats(self) -> Dict[str, int]:
        out = {"edges_total": len(self.edges), "corners_total": len(self.corners)}
        for st in (STATE_CANDIDATE, STATE_CONFIRMED, STATE_FROZEN,
                   STATE_WITHDRAWN):
            out[f"edges_{st}"] = sum(1 for t in self.edges.values()
                                     if t.state == st)
            out[f"corners_{st}"] = sum(1 for t in self.corners.values()
                                       if t.state == st)
        return out

    def save_ply(self, path: str) -> int:
        """确认边采样点写 ASCII PLY，track_id 与点云/Marker 一致。"""
        pts, ids = self.sample_points()
        with open(path, "w", encoding="utf-8") as f:
            f.write("ply\nformat ascii 1.0\n")
            f.write(f"element vertex {pts.shape[0]}\n")
            f.write("property float x\nproperty float y\nproperty float z\n")
            f.write("property int track_id\nend_header\n")
            for p, tid in zip(pts, ids):
                f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {int(tid)}\n")
        return int(pts.shape[0])
