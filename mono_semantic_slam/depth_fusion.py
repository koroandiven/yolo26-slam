#!/usr/bin/env python3
"""深度多帧融合滤波器(改进 1): 用位姿把最近 N 帧深度 warp 到当前帧,
对每个像素取中位数融合, 降低神经深度噪声/抖动。

输入: 当前帧深度 + 最近 N 帧(深度, T_wc 位姿)
输出: 融合后的深度图(与当前帧同分辨率)。

方法: 对每帧历史深度, 反投影成 3D 点, 用相对位姿(T_cur⁻¹·T_hist)变换到
当前帧, 投影回像素; 与当前帧深度做中位数融合(仅保留 |z_hist - z_cur| <
depth_tol 的一致点)。
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

from typing import List, Optional, Tuple

import numpy as np


class DepthFusion:
    def __init__(self, max_history: int = 5, depth_tol: float = 0.08,
                 min_support: int = 2):
        self.max_history = int(max_history)
        self.depth_tol = float(depth_tol)      # 米, 历史深度与当前深度的一致门限
        self.min_support = int(min_support)    # 至少 N 帧一致才融合

    def fuse(self, depth_cur: np.ndarray, K: Tuple[float, float, float, float],
             warped_depths: List[np.ndarray]) -> np.ndarray:
        """depth_cur: (H,W) float32 当前深度(米)。
        warped_depths: [depth_i] 最近几帧已 warp 到当前帧的深度图。
        返回融合后的深度图(与当前帧同分辨率)。"""
        if not warped_depths:
            return depth_cur
        fx, fy, cx, cy = K
        h, w = depth_cur.shape
        z = depth_cur.astype(np.float64)
        cand = [z]
        for z_h in warped_depths:
            z_h = z_h.astype(np.float64)
            ok = np.isfinite(z_h) & (z_h > 0.05) & (np.abs(z_h - z) < self.depth_tol)
            cand.append(np.where(ok, z_h, np.nan))
        arr = np.stack(cand, axis=0)          # (N+1, H, W)
        out = np.nanmedian(arr, axis=0)
        out = np.where(np.isfinite(out), out, z)
        return out.astype(np.float32)

    @staticmethod
    def warp_depth(depth_hist: np.ndarray, T_wc_hist: np.ndarray,
                   T_wc_cur: np.ndarray, K: Tuple[float, float, float, float],
                   out_shape: Tuple[int, int]) -> np.ndarray:
        """把历史帧深度 warp 到当前帧(相对位姿 T_wc_cur⁻¹·T_wc_hist)。
        返回与当前帧同分辨率的深度图(无覆盖处为 0)。"""
        fx, fy, cx, cy = K
        h_h, w_h = depth_hist.shape
        h_c, w_c = out_shape
        # 历史帧像素网格
        us, vs = np.meshgrid(np.arange(w_h, dtype=np.float32),
                             np.arange(h_h, dtype=np.float32))
        z = depth_hist.astype(np.float64)
        valid = np.isfinite(z) & (z > 0.05)
        x = (us - cx) * z / fx
        y = (vs - cy) * z / fy
        # 历史帧 3D 点(相机系)
        pts = np.stack([x, y, z], axis=-1).reshape(-1, 3)
        valid_flat = valid.reshape(-1)
        pts = pts[valid_flat]
        if pts.shape[0] == 0:
            return np.zeros(out_shape, np.float32)
        # 相对位姿: T_cur_hist = T_wc_cur⁻¹ · T_wc_hist
        T_rel = np.linalg.inv(T_wc_cur) @ T_wc_hist
        R, t = T_rel[:3, :3], T_rel[:3, 3]
        # 变换到当前帧
        pts_cur = pts @ R.T + t
        z_cur = pts_cur[:, 2]
        ok = z_cur > 0.05
        pts_cur = pts_cur[ok]
        z_cur = z_cur[ok]
        # 投影回当前帧像素
        u = (fx * pts_cur[:, 0] / z_cur + cx).astype(np.int32)
        v = (fy * pts_cur[:, 1] / z_cur + cy).astype(np.int32)
        ok = (u >= 0) & (u < w_c) & (v >= 0) & (v < h_c)
        u, v, z_cur = u[ok], v[ok], z_cur[ok]
        out = np.zeros(out_shape, np.float32)
        # 同像素取最近深度(z-buffer)
        for ui, vi, zi in zip(u, v, z_cur):
            if out[vi, ui] == 0 or zi < out[vi, ui]:
                out[vi, ui] = zi
        return out
