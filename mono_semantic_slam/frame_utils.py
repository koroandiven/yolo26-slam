"""相机系→世界系变换共享工具(P0 位姿链 / P2 平面的同一约定)。

坐标系约定(依据 stella_vslam_py.utils.get_ros_pose):
  - stella 内部相机系 = 光学相机系: x 右 / y 下 / z 前
  - /slam/pose 的位姿定义在该 cv 相机系上(已做 rot_ros_to_cv_map_frame
    相似变换), map 系为 ROS 约定(x 右 / y 前 / z 上)
  - 光学相机系的点/向量要先乘 CV2ROS 才能进位姿链:
        p_world = R_pose @ (CV2ROS @ p_cam) + t_pose
  - fusion_node 的 T_slam_cam 语义为"世界系之后再左乘的静态外参"(默认单位阵):
        p_final = T_slam_cam @ p_world
"""
from __future__ import annotations

import numpy as np

# 光学相机系(x 右/y 下/z 前) → stella cv 相机系(x 右/y 前/z 上)
# = stella_vslam_py.rot_ros_to_cv_map_frame(stella_vslam_py.py:275)
CV2ROS = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)


def rotation_pose_chain(R_pose: np.ndarray, t_pose: np.ndarray,
                        T_extra: np.ndarray = None):
    """返回组合后的 (R_w, t_w): p_w = R_w @ p_cam + t_w(含 CV2ROS 与外参)。

    R_pose/t_pose 为最新 stella 位姿(T_map_cam, cv 相机系); T_extra 为
    fusion_node 语义的静态外参(世界系之后左乘, 默认 None=单位阵)。
    """
    R_w = R_pose @ CV2ROS
    t_w = np.asarray(t_pose, dtype=np.float64).copy()
    if T_extra is not None:
        R_w = T_extra[:3, :3] @ R_w
        t_w = T_extra[:3, :3] @ t_w + T_extra[:3, 3]
    return R_w, t_w


def cam_to_world(p_cam, R_pose: np.ndarray, t_pose: np.ndarray,
                 T_extra: np.ndarray = None) -> np.ndarray:
    """单点/法向(光学相机系) → 最终世界系。法向用同一旋转链(不归一化)。"""
    R_w, t_w = rotation_pose_chain(R_pose, t_pose, T_extra)
    return R_w @ np.asarray(p_cam, dtype=np.float64) + t_w


def world_transform_points(pts_cam: np.ndarray, R_pose: np.ndarray,
                           t_pose: np.ndarray,
                           T_extra: np.ndarray = None) -> np.ndarray:
    """(N,3) 光学相机系点云 → 最终世界系(batched, 行向量实现)。"""
    R_w, t_w = rotation_pose_chain(R_pose, t_pose, T_extra)
    return np.asarray(pts_cam, dtype=np.float64) @ R_w.T + t_w


def pose_matrix_from_odometry(msg) -> tuple:
    """nav_msgs/Odometry → (R 3x3, t 3)(T_map_cam, cv 相机系)。"""
    p = msg.pose.pose
    R = np.array(
        [
            [1 - 2 * (p.orientation.y ** 2 + p.orientation.z ** 2),
             2 * (p.orientation.x * p.orientation.y - p.orientation.w * p.orientation.z),
             2 * (p.orientation.x * p.orientation.z + p.orientation.w * p.orientation.y)],
            [2 * (p.orientation.x * p.orientation.y + p.orientation.w * p.orientation.z),
             1 - 2 * (p.orientation.x ** 2 + p.orientation.z ** 2),
             2 * (p.orientation.y * p.orientation.z - p.orientation.w * p.orientation.x)],
            [2 * (p.orientation.x * p.orientation.z - p.orientation.w * p.orientation.y),
             2 * (p.orientation.y * p.orientation.z + p.orientation.w * p.orientation.x),
             1 - 2 * (p.orientation.x ** 2 + p.orientation.y ** 2)],
        ],
        dtype=np.float64,
    )
    t = np.array([p.position.x, p.position.y, p.position.z], dtype=np.float64)
    return R, t


def stamp_sec(msg) -> float:
    return float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
