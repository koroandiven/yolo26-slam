#!/usr/bin/env python3
"""结构边缘 SLAM 入口节点(M4 集成): USB 相机 v8 感知 → 单帧结构扫描 →
结构里程计 → 稳定边缘地图。

输入(plan 第 1 节感知契约):
  image_topic    NV12 Y 平面(默认 /image_nv12, 置空串则不做门框 LSD)
  mask_topic     /yolo26_seg/instance_mask(8UC1, 值=class_id+1)
  depth_topic    /yolo26_depth/depth(32FC1 米)
  imu_topic      /imu0(sensor_msgs/Imu, 陀螺+加速度)

同步: 按源帧整数纳秒 stamp 索引缓存，同源 stamp 立即配对；exact_sync=false
时也须等待 nearest_wait_s 才允许 max_pair_dt 内最近帧兜底。超时整组丢弃，
重复/乱序输入不重复扫描。status 保存三戳、配对质量、唯一 scan_seq、原因、
当前帧耗时及累计计数；周期日志使用独立窗口计数。

输出(plan 第 4 节接口):
  /structural/scan         PointCloud2(相机光学系, 单帧候选边采样)
  /structural/odom         Odometry(odom→camera_optical, 协方差, 源帧 stamp)
  /structural/status       String JSON(状态/内点/弱方向/allow_map_update/耗时)
  /structural/map_edges    PointCloud2(世界系确认边体素去重采样)
  /structural/map_markers  MarkerArray(确认边线框+角点, 稳定 ID)

运行不依赖 Stella/SP/plane/fusion/dense; 类别 ID 启动时按名字从
models/yolov8s-seg.yaml 解析并与配置白名单核对。
"""
from __future__ import annotations

import copy
import json
import os
import time
from collections import deque
from typing import Optional

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np
import rclpy
import yaml
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, Imu, PointCloud2, PointField
from std_msgs.msg import ColorRGBA, String
from visualization_msgs.msg import Marker, MarkerArray

try:
    import cv2 as _cv2

    _cv2.setNumThreads(2)
except Exception:
    _cv2 = None

from mono_semantic_slam.class_priors import resolve_names_file
from mono_semantic_slam.frame_utils import stamp_sec
from mono_semantic_slam.image_proc import depth_msg_to_array, msg_to_gray
from mono_semantic_slam.seg_infer import load_class_names
from mono_semantic_slam.structural_map import StructuralMap
from mono_semantic_slam.structural_odometry import (
    GyroIntegrator, StructuralOdometry, quat_from_R,
)
from mono_semantic_slam.structural_scan import (
    CameraIntrinsics, build_scan, sample_scan_cloud, transform_scan,
)


def _cloud_xyz(points: np.ndarray, header, ids: Optional[np.ndarray] = None) -> PointCloud2:
    """(N,3) float32 → PointCloud2；地图点可选携带稳定 track_id。"""
    pts = np.ascontiguousarray(points, dtype=np.float32).reshape(-1, 3)
    msg = PointCloud2()
    msg.header = header
    msg.height = 1
    msg.width = int(pts.shape[0])
    msg.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    msg.point_step = 12
    payload = pts.tobytes()
    if ids is not None:
        track_ids = np.ascontiguousarray(ids, dtype=np.int32).reshape(-1)
        if track_ids.size != pts.shape[0]:
            raise ValueError("track_id 数量必须与点云点数一致")
        msg.fields.append(PointField(
            name="track_id", offset=12, datatype=PointField.INT32, count=1))
        msg.point_step = 16
        packed = np.zeros(pts.shape[0], dtype=np.dtype([
            ("xyz", np.float32, (3,)), ("track_id", np.int32)]))
        packed["xyz"] = pts
        packed["track_id"] = track_ids
        payload = packed.tobytes()
    msg.is_bigendian = False
    msg.row_step = msg.point_step * msg.width
    msg.is_dense = True
    msg.data = payload
    return msg


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    return value


class StructuralEdgeNode(Node):
    def __init__(self):
        super().__init__("structural_edge_node")
        self.declare_parameter("image_topic", "/image_nv12")
        self.declare_parameter("mask_topic", "/yolo26_seg/instance_mask")
        self.declare_parameter("depth_topic", "/yolo26_depth/depth")
        self.declare_parameter("imu_topic", "/imu0")
        self.declare_parameter("scan_topic", "/structural/scan")
        self.declare_parameter("odom_topic", "/structural/odom")
        self.declare_parameter("status_topic", "/structural/status")
        self.declare_parameter("map_edges_topic", "/structural/map_edges")
        self.declare_parameter("map_markers_topic", "/structural/map_markers")
        self.declare_parameter("odom_frame", "odom")
        self.declare_parameter("child_frame", "camera_optical")
        self.declare_parameter(
            "config_file",
            resolve_names_file("config/structural_edge_v8.yaml"))
        self.declare_parameter(
            "seg_classes_file", resolve_names_file("models/yolov8s-seg.yaml"))
        self.declare_parameter("camera_fx", 0.0)
        self.declare_parameter("camera_fy", 0.0)
        self.declare_parameter("camera_cx", 0.0)
        self.declare_parameter("camera_cy", 0.0)
        self.declare_parameter("max_depth_m", 10.0)
        self.declare_parameter("R_imu_to_cam", [0.0, 0.0, 1.0,
                                                0.9983, 0.059, 0.0,
                                                -0.059, 0.9983, 0.0])
        self.declare_parameter("sync_timeout_s", 0.3)
        self.declare_parameter("exact_sync", True)
        self.declare_parameter("nearest_wait_s", 0.08)
        self.declare_parameter("max_pair_dt", 0.06)
        self.declare_parameter("gray_max_dt", 0.1)
        self.declare_parameter("instance_tracking_enabled", False)
        self.declare_parameter("instance_motion_enabled", False)
        self.declare_parameter("instance_background_enabled", False)
        self.declare_parameter("instances_topic", "/yolo26_seg/instances")
        self.declare_parameter("instance_wait_s", 0.15)
        self.declare_parameter("object_database_output", "")
        self.declare_parameter("door_require_exact_pair", True)
        self.declare_parameter("door_max_pair_dt", 0.02)
        self.declare_parameter("door_max_gray_dt", 0.03)
        self.declare_parameter("door_max_gyro_rate", 1.5)
        self.declare_parameter("map_publish_hz", 1.0)
        self.declare_parameter("publish_scan_cloud", True)
        self.declare_parameter("ply_output", "", ParameterDescriptor(dynamic_typing=True))
        self.declare_parameter("diag_period_s", 5.0)

        # ---------------- 配置 ----------------
        self.cfg = self._load_config(str(self.get_parameter("config_file").value))
        scan_cfg = dict(self.cfg.get("scan") or {})
        scan_cfg["max_depth_m"] = float(self.get_parameter("max_depth_m").value)
        self.cfg["scan"] = scan_cfg
        self.K = CameraIntrinsics(
            fx=float(self.get_parameter("camera_fx").value),
            fy=float(self.get_parameter("camera_fy").value),
            cx=float(self.get_parameter("camera_cx").value),
            cy=float(self.get_parameter("camera_cy").value))
        if self.K.fx <= 0 or self.K.fy <= 0:
            self.get_logger().error(
                "camera_fx/fy 未设置(<=0), 结构扫描不可用; 请传入标定内参")
        self.class_ids = self._resolve_classes(
            str(self.get_parameter("seg_classes_file").value))

        # ---------------- 算法模块 ----------------
        imu_cfg = self.cfg.get("imu") or {}
        self.gyro = GyroIntegrator(imu_cfg)
        r9 = [float(v) for v in self.get_parameter("R_imu_to_cam").value]
        if len(r9) == 9:
            self.gyro.set_extrinsic(np.array(r9).reshape(3, 3))
        else:
            self.get_logger().error(f"R_imu_to_cam 需 9 个数, 得到 {len(r9)}; 用单位阵")
        self.odom = StructuralOdometry(self.cfg.get("odometry") or {})
        self.smap = StructuralMap(self.cfg.get("map") or {},
                                  fx=self.K.fx, fy=self.K.fy,
                                  cx=self.K.cx, cy=self.K.cy)
        self.instance_enabled = bool(self.get_parameter("instance_tracking_enabled").value)
        self.instance_motion_enabled = bool(self.get_parameter("instance_motion_enabled").value)
        if self.instance_motion_enabled and not self.instance_enabled:
            raise ValueError("instance_motion_enabled requires instance_tracking_enabled")
        self._instance_cache, self._rgb_cache = {}, {}
        self.instance_wait_s = float(self.get_parameter("instance_wait_s").value)
        if self.instance_wait_s < 0 or not np.isfinite(self.instance_wait_s):
            raise ValueError("instance_wait_s must be finite and nonnegative")
        self._instance_result = None
        if self.instance_enabled:
            from mono_semantic_slam.instance_pipeline import InstancePipeline
            instance_cfg = copy.deepcopy(self.cfg.get("instances") or {})
            if bool(self.get_parameter("instance_background_enabled").value):
                instance_cfg.setdefault("motion", {})["background_enabled"] = True
            self.instance_pipeline = InstancePipeline(instance_cfg, self.K)
            self.instance_sub = self.create_subscription(
                String, str(self.get_parameter("instances_topic").value), self._on_instances, 10)
            self.instance_pub = self.create_publisher(String, "/structural/instances", 10)
            self.database_pub = self.create_publisher(String, "/structural/object_database", 10)
        # P2 融合默认关闭；基线及 P0/P1 验收不得混入历史帧观测。
        from mono_semantic_slam.depth_fusion import DepthFusion
        self.declare_parameter("depth_fusion_enabled", False)
        self.declare_parameter("depth_fusion_max_history", 5)
        self.declare_parameter("depth_fusion_tol_m", 0.08)
        self._depth_fusion_enabled = bool(
            self.get_parameter("depth_fusion_enabled").value)
        self._depth_fusion_max_history = int(
            self.get_parameter("depth_fusion_max_history").value)
        self._depth_fuser = DepthFusion(
            max_history=self._depth_fusion_max_history,
            depth_tol=float(self.get_parameter("depth_fusion_tol_m").value))
        self._depth_history = []
        from mono_semantic_slam.plane_fusion import PlaneFusion
        self.declare_parameter("plane_fusion_enabled", False)
        self.declare_parameter("plane_fusion_max_history", 5)
        self._plane_fusion_enabled = bool(
            self.get_parameter("plane_fusion_enabled").value)
        self._plane_fuser = PlaneFusion(
            max_history=int(self.get_parameter("plane_fusion_max_history").value))

        # ---------------- 同步器 ----------------
        self.sync_timeout = float(self.get_parameter("sync_timeout_s").value)
        self.exact_sync = bool(self.get_parameter("exact_sync").value)
        self.nearest_wait = float(self.get_parameter("nearest_wait_s").value)
        self.max_pair_dt = float(self.get_parameter("max_pair_dt").value)
        self.gray_max_dt = float(self.get_parameter("gray_max_dt").value)
        self.door_require_exact = bool(
            self.get_parameter("door_require_exact_pair").value)
        self.door_max_pair_dt = float(self.get_parameter("door_max_pair_dt").value)
        self.door_max_gray_dt = float(self.get_parameter("door_max_gray_dt").value)
        self.door_max_gyro_rate = float(self.get_parameter("door_max_gyro_rate").value)
        self._mask_cache = {}     # key -> (stamp, label, header, received_monotonic)
        self._depth_cache = {}    # key -> (stamp, depth, received_monotonic)
        self._gray_cache = {}     # key -> (stamp, gray, received_monotonic)
        self._last_processed_key = None
        self._processed_order = deque(maxlen=4096)
        self._processed_set = set()
        self._scan_seq = 0
        self._n_received_mask = 0
        self._n_paired = 0
        self._n_nearest = 0
        self._n_drop_mask = 0
        self._n_drop_depth = 0
        self._n_duplicate = 0
        self._n_out_of_order = 0
        self._n_depth_resized = 0
        self._n_door_suppressed = 0
        self._gyro_covered = 0
        self._window = {k: 0 for k in (
            "paired", "nearest", "drop_mask", "drop_depth", "gyro_covered")}

        # ---------------- ROS 接口 ----------------
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                         history=HistoryPolicy.KEEP_LAST, depth=1)
        self.mask_sub = self.create_subscription(
            Image, str(self.get_parameter("mask_topic").value), self._on_mask, qos)
        self.depth_sub = self.create_subscription(
            Image, str(self.get_parameter("depth_topic").value), self._on_depth, qos)
        image_topic = str(self.get_parameter("image_topic").value)
        if image_topic:
            self.image_sub = self.create_subscription(
                Image, image_topic, self._on_image, qos)
        imu_topic = str(self.get_parameter("imu_topic").value)
        if imu_topic:
            self.imu_sub = self.create_subscription(
                Imu, imu_topic, self._on_imu, 200)
        self.scan_pub = self.create_publisher(
            PointCloud2, str(self.get_parameter("scan_topic").value), 5)
        self.odom_pub = self.create_publisher(
            Odometry, str(self.get_parameter("odom_topic").value), 10)
        self.status_pub = self.create_publisher(
            String, str(self.get_parameter("status_topic").value), 10)
        self.map_edges_pub = self.create_publisher(
            PointCloud2, str(self.get_parameter("map_edges_topic").value), 1)
        self.map_markers_pub = self.create_publisher(
            MarkerArray, str(self.get_parameter("map_markers_topic").value), 1)

        self.odom_frame = str(self.get_parameter("odom_frame").value)
        self.child_frame = str(self.get_parameter("child_frame").value)
        self.ply_output = str(self.get_parameter("ply_output").value or "").strip()
        self.publish_scan_cloud = bool(self.get_parameter("publish_scan_cloud").value)
        self.diag_period = float(self.get_parameter("diag_period_s").value)
        rate = float(self.get_parameter("map_publish_hz").value)
        self.map_timer = self.create_timer(
            1.0 / rate if rate > 0 else 1.0, self._publish_map)
        self.sync_timer = self.create_timer(
            min(0.02, max(0.005, self.nearest_wait / 4.0)), self._try_sync)

        self._timing = {k: deque(maxlen=200) for k in (
            "depth_fusion", "scan", "plane_fusion", "odom", "map", "total",
            "queue", "end_to_end")}
        self._latest_coverage = {}
        self._latest_map_stats = {}
        self._t0 = time.monotonic()
        self.get_logger().info(
            f"structural_edge_node 启动: class_ids={self.class_ids} "
            f"fx={self.K.fx} fy={self.K.fy} cx={self.K.cx} cy={self.K.cy} "
            f"config={str(self.get_parameter('config_file').value)}")

    # ------------------------------------------------------------ 配置解析

    @staticmethod
    def _load_config(path: str) -> dict:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
        except OSError as exc:
            rclpy.logging.get_logger("structural_edge_node").warn(
                f"config_file 读取失败({exc}), 用代码内默认阈值")
            return {}
        if not isinstance(data, dict):
            return {}
        return data

    def _resolve_classes(self, classes_file: str) -> dict:
        """按名字从类别表解析 ID(plan 第 1 节表), 与配置白名单核对。"""
        try:
            names = load_class_names(classes_file)
        except Exception as exc:
            self.get_logger().error(f"seg_classes_file 读取失败({exc})")
            names = ()
        wanted = (self.cfg.get("classes") or {})
        out = {}
        missing = []
        for key, cls_name in wanted.items():
            if cls_name is None:
                out[key] = None
                continue
            cls_name = str(cls_name)
            if cls_name in names:
                out[key] = int(names.index(cls_name))
            else:
                out[key] = None
                missing.append(cls_name)
        for req in ("wall", "floor", "door"):
            if out.get(req) is None:
                self.get_logger().error(
                    f"必需类别 {req}({wanted.get(req)})未在类别表 {classes_file} "
                    f"中找到, 对应结构提取不可用")
        if missing:
            self.get_logger().warn(f"配置白名单中未解析的类别: {missing}")
        return out

    # ------------------------------------------------------------ 消息回调

    def _on_imu(self, msg: Imu):
        self.gyro.add(stamp_sec(msg),
                      [msg.angular_velocity.x, msg.angular_velocity.y,
                       msg.angular_velocity.z],
                      [msg.linear_acceleration.x, msg.linear_acceleration.y,
                       msg.linear_acceleration.z])

    def _on_image(self, msg: Image):
        if _cv2 is None:
            return
        try:
            gray, _uv = msg_to_gray(msg)
        except Exception as exc:
            self.get_logger().warn(f"image decode failed: {exc}")
            return
        self._gray_cache[self._key(msg)] = (stamp_sec(msg), gray, time.monotonic())
        if getattr(self, "instance_enabled", False):
            from yolo26_seg.image_io import msg_to_rgb
            self._rgb_cache[self._key(msg)] = msg_to_rgb(msg, "")
            self._try_sync()
        self._gc_caches(self._newest_stamp())

    def _on_instances(self, msg):
        try:
            payload = json.loads(msg.data)
            ns = payload["stamp_ns"]
            if payload.get("schema_version") != 1 or type(ns) is not int or ns < 0:
                raise ValueError("invalid instance schema or source timestamp")
            key = divmod(ns, 1_000_000_000)
            if self._last_processed_key is not None and key <= self._last_processed_key:
                return
            self._instance_cache.setdefault(key, payload)
            while len(self._instance_cache) > 32:
                del self._instance_cache[min(self._instance_cache)]
            self._try_sync()
        except (ValueError, KeyError, TypeError) as exc:
            self.get_logger().warn(f"invalid instance packet: {exc}")

    def _on_depth(self, msg: Image):
        key = self._key(msg)
        if key in self._processed_set or key in self._depth_cache:
            self._n_duplicate += 1
            return
        if self._last_processed_key is not None and key < self._last_processed_key:
            self._n_out_of_order += 1
            return
        try:
            depth = depth_msg_to_array(msg)
        except Exception as exc:
            self.get_logger().error(f"depth decode failed: {exc}")
            return
        self._depth_cache[key] = (stamp_sec(msg), depth, time.monotonic())
        self._try_sync()

    def _on_mask(self, msg: Image):
        enc = (msg.encoding or "").lower()
        if enc not in ("8uc1", "mono8"):
            self.get_logger().error(f"instance_mask 编码异常 {msg.encoding!r}")
            return
        w, h, step = int(msg.width), int(msg.height), int(msg.step)
        buf = np.frombuffer(msg.data, dtype=np.uint8)
        if buf.size < step * h:
            self.get_logger().error("instance_mask buffer short")
            return
        key = self._key(msg)
        self._n_received_mask += 1
        if key in self._processed_set or key in self._mask_cache:
            self._n_duplicate += 1
            return
        if self._last_processed_key is not None and key < self._last_processed_key:
            self._n_out_of_order += 1
            return
        label = np.ascontiguousarray(buf[: step * h].reshape(h, step)[:, :w])
        self._mask_cache[key] = (stamp_sec(msg), label, msg.header, time.monotonic())
        self._try_sync()

    # ------------------------------------------------------------ 同步器

    @staticmethod
    def _key(msg) -> tuple:
        return (int(msg.header.stamp.sec), int(msg.header.stamp.nanosec))

    @staticmethod
    def _key_ns(key) -> int:
        return int(key[0]) * 1_000_000_000 + int(key[1])

    def _newest_stamp(self) -> float:
        newest = 0.0
        for cache in (self._mask_cache, self._depth_cache, self._gray_cache):
            for v in cache.values():
                newest = max(newest, v[0])
        return newest

    def _gc_caches(self, newest: float):
        for key in [k for k, v in self._mask_cache.items()
                    if newest - v[0] > self.sync_timeout]:
            del self._mask_cache[key]
            self._n_drop_mask += 1
            self._window["drop_mask"] += 1
        for key in [k for k, v in self._depth_cache.items()
                    if newest - v[0] > self.sync_timeout]:
            del self._depth_cache[key]
            self._n_drop_depth += 1
            self._window["drop_depth"] += 1
        for key in [k for k, v in self._gray_cache.items()
                    if newest - v[0] > 2.0 * self.sync_timeout]:
            del self._gray_cache[key]
        for cache in (getattr(self, "_instance_cache", {}), getattr(self, "_rgb_cache", {})):
            for key in list(cache):
                if newest - self._key_ns(key) / 1e9 > 2.0 * self.sync_timeout:
                    del cache[key]
            while len(cache) > 32:
                del cache[min(cache)]

    def _remember_processed(self, key: tuple):
        if len(self._processed_order) == self._processed_order.maxlen:
            self._processed_set.discard(self._processed_order[0])
        self._processed_order.append(key)
        self._processed_set.add(key)
        self._last_processed_key = key

    def _try_sync(self):
        newest = self._newest_stamp()
        self._gc_caches(newest)
        for key in sorted(list(self._mask_cache.keys())):
            entry = self._mask_cache.get(key)
            if entry is None:
                continue
            if key in self._processed_set or (
                    self._last_processed_key is not None and key <= self._last_processed_key):
                del self._mask_cache[key]
                self._n_out_of_order += 1
                continue
            stamp, label, header = entry[:3]
            received = entry[3] if len(entry) > 3 else time.monotonic()
            depth_key = key if key in self._depth_cache else None
            used_nearest = False
            if depth_key is None and not self.exact_sync:
                near_key, near_dt = self._nearest(self._depth_cache, stamp)
                if near_key is not None and near_dt <= self.max_pair_dt:
                    if time.monotonic() - received < self.nearest_wait:
                        continue
                    depth_key = near_key
                    used_nearest = True
            if depth_key is None:
                continue
            instance_payload = None
            if getattr(self, "instance_enabled", False):
                instance_payload = self._instance_cache.get(key)
                if (instance_payload is None or key not in self._rgb_cache) \
                        and time.monotonic() - received < self.instance_wait_s:
                    continue
            got = self._depth_cache.pop(depth_key)
            del self._mask_cache[key]
            gray = None
            gray_key = None
            if self._gray_cache:
                gkey, gdt = self._nearest(self._gray_cache, stamp)
                if gkey is not None and gdt <= self.gray_max_dt:
                    gray_key = gkey
                    gray = self._gray_cache[gkey][1]
            self._n_paired += 1
            self._window["paired"] += 1
            if used_nearest:
                self._n_nearest += 1
                self._window["nearest"] += 1
            pair_dt_ns = abs(self._key_ns(depth_key) - self._key_ns(key))
            meta = {
                "mask_stamp_ns": self._key_ns(key),
                "depth_stamp_ns": self._key_ns(depth_key),
                "gray_stamp_ns": self._key_ns(gray_key) if gray_key is not None else None,
                "exact_pair": not used_nearest,
                "pair_dt_ns": int(pair_dt_ns),
                "gray_dt_ns": (abs(self._key_ns(gray_key) - self._key_ns(key))
                               if gray_key is not None else None),
                "received_monotonic": received,
                "queue_ms": max(0.0, (time.monotonic() - received) * 1e3),
            }
            if getattr(self, "instance_enabled", False):
                meta["instance_payload"] = self._instance_cache.pop(key, None)
                meta["instance_rgb"] = self._rgb_cache.pop(key, None)
            self._remember_processed(key)
            self._process(stamp, label, got[1], gray, header, meta)

    @staticmethod
    def _nearest(cache: dict, stamp: float):
        best_key, best_dt = None, None
        for k, v in cache.items():
            dt = abs(v[0] - stamp)
            if best_dt is None or dt < best_dt:
                best_key, best_dt = k, dt
        return best_key, (best_dt if best_dt is not None else 0.0)

    # ------------------------------------------------------------ 深度融合

    def _fuse_depth(self, depth: np.ndarray, stamp: float) -> np.ndarray:
        """改进 1: 深度多帧融合。用上一帧位姿作为当前预测位姿, 把最近
        N 帧深度 warp 到当前帧, 与当前深度做中值融合。"""
        if not self._depth_fusion_enabled:
            return depth
        # 当前帧预测位姿(用上一帧位姿; odom 尚未更新)
        T_cur = self.odom.T.copy()
        # 缓存: 最近 N 帧(深度, 位姿)
        hist = []
        for d, T in self._depth_history:
            # 相对位姿: T_cur_hist = T_cur⁻¹ · T_hist
            T_rel = np.linalg.inv(T_cur) @ T
            hist.append((d, T_rel))
        # warp 历史深度到当前帧
        warped = []
        for d, T_rel in hist:
            w = self._depth_fuser.warp_depth(
                d, T_rel, np.eye(4), (self.K.fx, self.K.fy, self.K.cx, self.K.cy),
                depth.shape)
            warped.append(w)
        # 融合
        out = self._depth_fuser.fuse(depth, (self.K.fx, self.K.fy, self.K.cx, self.K.cy),
                                     warped)
        # 更新缓存(当前帧深度 + 当前预测位姿)
        self._depth_history.append((depth.copy(), T_cur))
        if len(self._depth_history) > self._depth_fusion_max_history:
            self._depth_history.pop(0)
        return out

    # ------------------------------------------------------------ 主流水线

    def _max_gyro_rate(self, stamp: float) -> Optional[float]:
        samples = getattr(self.gyro, "samples", ())
        if not samples:
            return None
        t0 = self.odom.prev_stamp if self.odom.prev_stamp is not None else stamp - 0.1
        rates = [float(np.linalg.norm(w - self.gyro.bias))
                 for t, w, _a in samples if t0 <= t <= stamp]
        return max(rates) if rates else None

    def _door_geometry_reason(self, meta: dict, gray, stamp: float) -> Optional[str]:
        if gray is None:
            return "gray_unavailable"
        if self.door_require_exact and not meta.get("exact_pair", True):
            return "non_exact_depth"
        if meta.get("pair_dt_ns", 0) > int(self.door_max_pair_dt * 1e9):
            return "depth_dt"
        gray_dt_ns = meta.get("gray_dt_ns")
        if gray_dt_ns is None or gray_dt_ns > int(self.door_max_gray_dt * 1e9):
            return "gray_dt"
        max_rate = self._max_gyro_rate(stamp)
        if max_rate is not None and max_rate > self.door_max_gyro_rate:
            return "high_gyro_rate"
        return None

    def _process(self, stamp, label, depth, gray, header, meta=None):
        if self.K.fx <= 0:
            return
        meta = dict(meta or {})
        meta.setdefault("mask_stamp_ns", int(header.stamp.sec) * 1_000_000_000
                        + int(header.stamp.nanosec))
        meta.setdefault("depth_stamp_ns", meta["mask_stamp_ns"])
        meta.setdefault("gray_stamp_ns", None)
        meta.setdefault("exact_pair", True)
        meta.setdefault("pair_dt_ns", 0)
        meta.setdefault("gray_dt_ns", 0 if gray is not None else None)
        meta.setdefault("received_monotonic", time.monotonic())
        meta.setdefault("queue_ms", 0.0)
        self._scan_seq += 1
        meta["scan_seq"] = self._scan_seq
        t_start = time.perf_counter()
        h, w = label.shape
        meta["depth_resized"] = bool(depth.shape != (h, w))
        if depth.shape != (h, w):
            if _cv2 is None:
                return
            depth = _cv2.resize(depth, (w, h), interpolation=_cv2.INTER_LINEAR)
            self._n_depth_resized += 1
        if gray is not None and gray.shape != (h, w):
            gray = _cv2.resize(gray, (w, h), interpolation=_cv2.INTER_AREA)
        raw_depth = depth
        t0 = time.perf_counter()
        depth = self._fuse_depth(depth, stamp)
        t1 = time.perf_counter()
        scan = build_scan(stamp, label, depth, gray, self.K,
                          self.class_ids, self.cfg)
        door_reason = self._door_geometry_reason(meta, gray, stamp)
        meta["door_geometry_suppressed"] = False
        meta["door_geometry_reason"] = door_reason
        if door_reason is not None:
            old_n = len(scan.edges) + len(scan.corners)
            scan.edges = [e for e in scan.edges if not e.kind.startswith("door")]
            scan.corners = [c for c in scan.corners if not c.kind.startswith("door")]
            meta["door_geometry_suppressed"] = bool(
                old_n != len(scan.edges) + len(scan.corners))
            if meta["door_geometry_suppressed"]:
                self._n_door_suppressed += 1
        t2 = time.perf_counter()
        if self._plane_fusion_enabled:
            scan.planes = self._plane_fuser.fuse(scan.planes)
        t3 = time.perf_counter()
        hint = None
        self._instance_result = None
        if getattr(self, "instance_enabled", False):
            packet, rgb = meta.pop("instance_payload", None), meta.pop("instance_rgb", None)
            reason = None
            if packet is None or rgb is None:
                reason = "missing_exact_instance_or_rgb"
            elif not meta["exact_pair"] or meta["depth_resized"]:
                reason = "depth_not_exact_or_aligned"
            else:
                previous_stamp = self.odom.prev_stamp
                rotation = None
                motion_source = self.instance_pipeline.motion._previous
                if motion_source is not None and self.gyro.ready():
                    rotation, _ = self.gyro.relative_rotation(motion_source.stamp_ns / 1e9, stamp)
                try:
                    epoch = int(self.odom._acquisition_epoch)
                    self._instance_result = self.instance_pipeline.process(
                        meta["mask_stamp_ns"], rgb, raw_depth, packet, epoch, rotation)
                    motion = self._instance_result["motion"]
                    adjacent = (previous_stamp is not None and motion.get("previous_stamp_ns") is not None
                                and abs(motion["previous_stamp_ns"] - int(round(previous_stamp * 1e9))) < 1024)
                    if self.instance_motion_enabled and motion["valid"] and adjacent:
                        hint = motion["T_previous_current"]
                        self._instance_result["motion_applied"] = True
                except (ValueError, KeyError, TypeError) as exc:
                    reason = str(exc)
            if reason:
                self.instance_pipeline.pending = None
                self._instance_result = {"schema_version": 1, "stamp_ns": meta["mask_stamp_ns"],
                                         "reason": reason, "motion_applied": False}
        est = (self.odom.update(scan, self.gyro, stamp, motion_hint=hint) if hint is not None
               else self.odom.update(scan, self.gyro, stamp))
        if getattr(self, "instance_enabled", False):
            self._instance_result["motion_applied"] = bool(self.odom.last_motion_hint_used)
            self.instance_pipeline.commit(est, int(est.acquisition_epoch))
            self.instance_pub.publish(String(data=json.dumps(_json_safe(self._instance_result), allow_nan=False)))
            self.database_pub.publish(String(data=json.dumps(self.instance_pipeline.database.to_dict(), allow_nan=False)))
            output = str(self.get_parameter("object_database_output").value)
            if output and est.allow_map_update and est.keyframe_created:
                self.instance_pipeline.database.save(output)
        t4 = time.perf_counter()
        map_summary = None
        if est.allow_map_update and est.keyframe_created:
            scan_w = transform_scan(scan, est.T)
            trusted = bool(getattr(est, "independent_valid",
                                   getattr(est, "trusted", est.wall_constrained)))
            map_summary = self.smap.update(
                est.keyframe_id, est.T, scan_w, trusted,
                visibility={"label": label, "depth": raw_depth,
                            "class_ids": self.class_ids},
                scan_seq=self._scan_seq)
        t5 = time.perf_counter()
        current = {
            "depth_fusion": (t1 - t0) * 1e3,
            "scan": (t2 - t1) * 1e3,
            "plane_fusion": (t3 - t2) * 1e3,
            "odom": (t4 - t3) * 1e3,
            "map": (t5 - t4) * 1e3,
            "total": (t5 - t_start) * 1e3,
            "queue": float(meta["queue_ms"]),
            "end_to_end": 0.0,
        }
        self._latest_coverage = dict(scan.coverage)
        self._scan_summary = self._summarize_scan(scan)
        self._latest_map_stats = self.smap.stats()
        if est.gyro_coverage >= 0.5:
            self._gyro_covered += 1
            self._window["gyro_covered"] += 1
        out_header = type(header)()
        out_header.stamp = header.stamp
        out_header.frame_id = self.child_frame
        if self.publish_scan_cloud:
            cloud = sample_scan_cloud(
                scan, float((self.cfg.get("scan") or {}).get(
                    "edge_sample_step_m", 0.05)))
            self.scan_pub.publish(_cloud_xyz(cloud, out_header))
        self._publish_odom(est, header)
        current["end_to_end"] = max(
            0.0, (time.monotonic() - meta["received_monotonic"]) * 1e3)
        for key, value in current.items():
            self._timing[key].append(value)
        self._last_frame_timings = current
        self._publish_status(est, map_summary, meta)
        self._diag()

    def _publish_odom(self, est, header):
        msg = Odometry()
        msg.header.stamp = header.stamp
        msg.header.frame_id = self.odom_frame
        msg.child_frame_id = self.child_frame
        msg.pose.pose.position.x = float(est.T[0, 3])
        msg.pose.pose.position.y = float(est.T[1, 3])
        msg.pose.pose.position.z = float(est.T[2, 3])
        qx, qy, qz, qw = quat_from_R(est.T[:3, :3])
        msg.pose.pose.orientation.x = qx
        msg.pose.pose.orientation.y = qy
        msg.pose.pose.orientation.z = qz
        msg.pose.pose.orientation.w = qw
        cov = np.asarray(est.cov, dtype=np.float64).reshape(-1)
        msg.pose.covariance = [float(v) for v in cov]
        self.odom_pub.publish(msg)

    @staticmethod
    def _summarize_scan(scan) -> dict:
        """每帧扫描摘要(M1 帧间一致性量测用): 面片类别/法向/偏移/内点,
        边类型/长度/支撑, 角点数。"""
        return {
            "planes": [
                {"cls": p.class_name, "n": [round(float(v), 3) for v in p.normal],
                 "d": round(float(p.d), 3), "inl": p.n_inliers,
                 "sigma": round(p.sigma_d, 4)}
                for p in scan.planes
            ],
            "edges": [
                {"kind": e.kind, "len": round(e.length, 2),
                 "support": e.support, "clipped": e.clipped}
                for e in scan.edges
            ],
            "n_corners": len(scan.corners),
        }

    def _publish_status(self, est, map_summary, meta):
        scan_summary = getattr(self, "_scan_summary", {})
        payload = {
            "schema_version": 2,
            "scan_seq": int(meta["scan_seq"]),
            "stamp": float(est.stamp),
            "stamp_ns": int(meta["mask_stamp_ns"]),
            "mask_stamp_ns": int(meta["mask_stamp_ns"]),
            "depth_stamp_ns": int(meta["depth_stamp_ns"]),
            "gray_stamp_ns": meta.get("gray_stamp_ns"),
            "exact_pair": bool(meta.get("exact_pair", True)),
            "pair_dt_ns": int(meta.get("pair_dt_ns", 0)),
            "gray_dt_ns": meta.get("gray_dt_ns"),
            "state": est.state,
            "decision_reason": str(getattr(est, "decision_reason", "unspecified")),
            "frame_id": self.odom_frame,
            "child_frame_id": self.child_frame,
            "n_matches": est.n_matches,
            "rms_m": float(est.rms),
            "weak_dir": est.weak_dir,
            "weak_ratio": float(est.weak_ratio),
            "allow_map_update": est.allow_map_update,
            "map_write_executed": map_summary is not None,
            "keyframe_id": est.keyframe_id,
            "keyframe_created": est.keyframe_created,
            "wall_constrained": est.wall_constrained,
            "gyro_coverage": float(est.gyro_coverage),
            "candidates": {
                "planes": len(scan_summary.get("planes", [])),
                "edges": len(scan_summary.get("edges", [])),
                "corners": int(scan_summary.get("n_corners", 0)),
            },
            "pair": {
                "received_mask": self._n_received_mask,
                "paired": self._n_paired,
                "nearest_used": self._n_nearest,
                "dropped_mask": self._n_drop_mask,
                "dropped_depth": self._n_drop_depth,
                "duplicate": self._n_duplicate,
                "out_of_order": self._n_out_of_order,
                "depth_resized": self._n_depth_resized,
                "door_suppressed": self._n_door_suppressed,
            },
            "depth_resized": bool(meta.get("depth_resized", False)),
            "door_geometry_suppressed": bool(meta.get("door_geometry_suppressed", False)),
            "door_geometry_reason": meta.get("door_geometry_reason"),
            "coverage": self._latest_coverage,
            "scan": scan_summary,
            "timing_ms": getattr(self, "_last_frame_timings", {}),
            "map": self._latest_map_stats,
            "fusion": {
                "depth": self._depth_fusion_enabled,
                "plane": self._plane_fusion_enabled,
            },
        }
        if getattr(self, "instance_enabled", False):
            result = self._instance_result or {}
            observations = result.get("tracking", {}).get("observations", [])
            payload["instances"] = {
                "reason": result.get("reason"),
                "observations": len(observations),
                "matched": sum(o.get("match_reason") == "matched" for o in observations),
                "ambiguous": sum(o.get("match_reason") == "ambiguous" for o in observations),
                "motion": result.get("motion"),
                "motion_applied": result.get("motion_applied", False),
            }
        base = {"stamp", "T", "cov", "state", "n_matches", "rms", "weak_dir",
                "weak_ratio", "allow_map_update", "keyframe_id", "keyframe_created",
                "wall_constrained", "gyro_coverage"}
        payload["odometry"] = {k: v for k, v in vars(est).items() if k not in base}
        if map_summary is not None:
            payload["map_update"] = map_summary
        self.status_pub.publish(String(data=json.dumps(
            _json_safe(payload), ensure_ascii=False, allow_nan=False)))

    # ------------------------------------------------------------ 地图发布

    def _publish_map(self):
        now = self.get_clock().now().to_msg()
        # 直接构造 std_msgs/Header, 避免引入额外依赖
        from std_msgs.msg import Header
        header = Header()
        header.stamp = now
        header.frame_id = self.odom_frame
        pts, ids = self.smap.sample_points()
        self.map_edges_pub.publish(_cloud_xyz(pts, header, ids))
        arr = MarkerArray()
        arr.markers.append(Marker(action=Marker.DELETEALL))
        from geometry_msgs.msg import Point
        segments = {}
        for p0, p1, tid, kind in self.smap.wireframe():
            segments.setdefault((tid, kind), []).append((p0, p1))
        for (tid, kind), spans in sorted(segments.items()):
            marker = Marker()
            marker.header = header
            marker.ns = "structural_edges/" + kind
            marker.id = int(tid)
            marker.type = Marker.LINE_LIST
            marker.action = Marker.ADD
            marker.scale.x = 0.03
            marker.color = ColorRGBA(r=0.2, g=0.9, b=0.4, a=1.0)
            for p0, p1 in spans:
                marker.points.append(Point(x=float(p0[0]), y=float(p0[1]), z=float(p0[2])))
                marker.points.append(Point(x=float(p1[0]), y=float(p1[1]), z=float(p1[2])))
            arr.markers.append(marker)
        for tr in self.smap.corners.values():
            if tr.state != "confirmed":
                continue
            marker = Marker()
            marker.header = header
            marker.ns = "structural_corners/" + tr.kind
            marker.id = int(tr.track_id)
            marker.type = Marker.SPHERE
            marker.action = Marker.ADD
            marker.pose.position = Point(x=float(tr.point[0]), y=float(tr.point[1]),
                                         z=float(tr.point[2]))
            marker.pose.orientation.w = 1.0
            marker.scale.x = marker.scale.y = marker.scale.z = 0.08
            marker.color = ColorRGBA(r=1.0, g=0.5, b=0.1, a=1.0)
            arr.markers.append(marker)
        self.map_markers_pub.publish(arr)

    # ------------------------------------------------------------ 诊断

    def _diag(self):
        if time.monotonic() - self._t0 < self.diag_period:
            return
        self._t0 = time.monotonic()
        w = self._window
        total = w["paired"] + w["drop_mask"]
        pair_rate = (w["paired"] / total) if total else 0.0
        gyro_rate = w["gyro_covered"] / max(w["paired"], 1)
        timing = {k: (round(float(np.percentile(v, 50)), 1),
                      round(float(np.percentile(v, 95)), 1)) if v else (0.0, 0.0)
                  for k, v in self._timing.items()}
        cov = {k: round(v, 3) for k, v in self._latest_coverage.items()}
        self.get_logger().info(
            f"窗口配对率={pair_rate:.2f}(paired={w['paired']} "
            f"nearest={w['nearest']} drop_mask={w['drop_mask']} "
            f"drop_depth={w['drop_depth']}) IMU覆盖={gyro_rate:.2f} "
            f"累计配对={self._n_paired} 类别占比={cov} "
            f"P50/P95ms={timing} map={self._latest_map_stats}")
        for key in self._window:
            self._window[key] = 0

    def destroy_node(self):
        if self.ply_output:
            try:
                os.makedirs(os.path.dirname(self.ply_output), exist_ok=True)
                n = self.smap.save_ply(self.ply_output)
                self.get_logger().info(
                    f"确认边地图已保存 {self.ply_output}({n} 点)")
            except Exception as exc:
                self.get_logger().error(f"PLY 保存失败: {exc}")
        try:
            self.map_markers_pub.publish(
                MarkerArray(markers=[Marker(action=Marker.DELETEALL)]))
        except Exception:
            pass
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = StructuralEdgeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
