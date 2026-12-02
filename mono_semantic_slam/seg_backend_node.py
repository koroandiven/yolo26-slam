#!/usr/bin/env python3
"""yolov8s-seg 120 类后端节点(路线B P0): 模型卡驱动的分割 + 3D 物体输出。

话题契约与 yolo26_seg 节点完全一致(统一名, 下游 mask/fusion 免改):
  订阅  <image_topic>(nv12/yuyv/mono8/bgr8, hobot_codec 解码输出)
  订阅  depth_topic(默认 /yolo26_depth/depth, 32FC1, enable_3d=true 时)
  发布  objects3d_topic (String JSON, 相机系, 默认 /yolo26_seg/objects3d)
        mask_topic      (Image 8UC1, 值=class_id+1, 默认 /yolo26_seg/instance_mask)
        seg_vis_topic   (bgr8, 默认 /yolo26_seg/seg_vis)
        objects3d_markers_topic (MarkerArray, 默认 /yolo26_seg/objects3d_markers)

与 yolo26_seg 节点同款三级流水线: BPU 推理(线程1, C++ runner 释放 GIL)
∥ 后处理/3D(主线程) ∥ 可视图渲染发布(线程2); 1 槽有序队列, 跟不上丢旧帧。

差异: 模型卡(config/model_cards/*.yaml)驱动解码(DFL box、120 类名字、
conf 默认), 每 30 帧打印一次检出类别分布(top 类别按像素数统计), 便于验收
建筑类(wall/floor/window/door)检出情况。
"""
from __future__ import annotations

import json
import os

# 必须在 numpy 导入前设置:numpy 链接 OpenBLAS(独立 8 线程池,自旋烧核)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import queue
import threading
import time
from collections import Counter

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import Header, String
from visualization_msgs.msg import MarkerArray

try:
    import cv2 as _cv2

    _cv2.setNumThreads(2)
except Exception:
    pass

from mono_semantic_slam.class_priors import resolve_names_file
from mono_semantic_slam.seg_infer import (
    CardRuntime, annotate_seg_vis, box_corners, class_color_bgr, decode_seg,
    draw_box3d, extract_objects3d, load_model_card, render_seg,
)
from mono_semantic_slam.image_proc import depth_msg_to_array
from yolo26_seg.image_io import (
    msg_to_nv12_letterbox, msg_to_rgb, to_compressed_jpeg, to_image_msg,
)

MIN_DEPTH_M = 0.05


def _default_card_path() -> str:
    share = get_package_share_directory("mono_semantic_slam")
    return os.path.join(share, "config", "model_cards", "yolov8s-seg_480.yaml")


def cv2_resize_depth(depth: np.ndarray, shape_hw) -> np.ndarray:
    import cv2

    return cv2.resize(depth, (int(shape_hw[1]), int(shape_hw[0])),
                      interpolation=cv2.INTER_LINEAR)


class SegBackendNode(Node):
    def __init__(self):
        super().__init__("seg_backend_node")
        self.declare_parameter("model_card", _default_card_path())
        self.declare_parameter("model_path", "")   # 非空则覆盖模型卡内路径
        self.declare_parameter("image_topic", "/image_nv12")
        self.declare_parameter("split", "")
        self.declare_parameter("conf", -1.0)       # <0 用模型卡默认
        self.declare_parameter("iou", -1.0)
        self.declare_parameter("cross_class_nms", True)
        self.declare_parameter("mask_overlap_priority", "order")
        self.declare_parameter("pad_value", 114)
        self.declare_parameter("frame_id", "camera_usb")
        self.declare_parameter("mask_topic", "/yolo26_seg/instance_mask")
        self.declare_parameter("instances_topic", "/yolo26_seg/instances")
        self.declare_parameter("seg_vis_topic", "/yolo26_seg/seg_vis")
        self.declare_parameter("max_fps", 0.0)
        self.declare_parameter("publish_raw", True)    # instance_mask 8UC1
        self.declare_parameter("publish_instances", False)
        self.declare_parameter("publish_vis", False)   # seg_vis bgr8
        self.declare_parameter("publish_jpeg", False)  # 节点内 JPEG 直发
        self.declare_parameter("jpeg_quality", 70)
        self.declare_parameter("vis_width", 640)
        # 3D 物体:订阅 depth_topic, 逐实例掩码像素反投影成相机系 3D
        self.declare_parameter("enable_3d", True)
        self.declare_parameter("depth_topic", "/yolo26_depth/depth")
        self.declare_parameter("camera_fx", 0.0)
        self.declare_parameter("camera_fy", 0.0)
        self.declare_parameter("camera_cx", 0.0)
        self.declare_parameter("camera_cy", 0.0)
        self.declare_parameter("max_depth_m", 10.0)
        self.declare_parameter("min_pixels_3d", 30)
        self.declare_parameter("inset_px_3d", 2)
        self.declare_parameter("objects3d_topic", "/yolo26_seg/objects3d")
        self.declare_parameter("publish_markers", True)
        self.declare_parameter("objects3d_markers_topic", "/yolo26_seg/objects3d_markers")
        # 检出类别分布统计: 每 stats_period_frames 帧打印 top-N
        self.declare_parameter("stats_period_frames", 30)
        self.declare_parameter("stats_top_n", 10)

        card_path = str(self.get_parameter("model_card").value)
        self.card = load_model_card(card_path)
        model_path = str(self.get_parameter("model_path").value) or self.card["model_path"]
        self.image_topic = str(self.get_parameter("image_topic").value)
        self.split = str(self.get_parameter("split").value)
        conf = float(self.get_parameter("conf").value)
        iou = float(self.get_parameter("iou").value)
        self.card["conf"] = self.card["conf"] if conf < 0 else conf
        self.card["iou"] = self.card["iou"] if iou < 0 else iou
        self.card["cross_class_nms"] = str(
            self.get_parameter("cross_class_nms").value).strip().lower() in (
            "1", "true", "yes", "on")
        self.card["mask_overlap_priority"] = str(
            self.get_parameter("mask_overlap_priority").value).strip().lower()
        if self.card["mask_overlap_priority"] not in ("order", "score"):
            raise ValueError("mask_overlap_priority must be 'order' or 'score'")
        self.pad_value = int(self.get_parameter("pad_value").value)
        self.frame_id = str(self.get_parameter("frame_id").value)
        self.max_fps = float(self.get_parameter("max_fps").value)
        self.publish_raw = str(self.get_parameter("publish_raw").value).strip().lower() in (
            "1", "true", "yes", "on")
        self.publish_instances = str(
            self.get_parameter("publish_instances").value).strip().lower() in (
            "1", "true", "yes", "on")
        self.publish_vis = str(self.get_parameter("publish_vis").value).strip().lower() in (
            "1", "true", "yes", "on")
        self.publish_jpeg = str(self.get_parameter("publish_jpeg").value).strip().lower() in (
            "1", "true", "yes", "on")
        self.jpeg_quality = int(self.get_parameter("jpeg_quality").value)
        self.vis_width = int(self.get_parameter("vis_width").value)
        self.enable_3d = str(self.get_parameter("enable_3d").value).strip().lower() in (
            "1", "true", "yes", "on")
        self.depth_topic = str(self.get_parameter("depth_topic").value)
        self.cam_fx = float(self.get_parameter("camera_fx").value)
        self.cam_fy = float(self.get_parameter("camera_fy").value)
        self.cam_cx = float(self.get_parameter("camera_cx").value)
        self.cam_cy = float(self.get_parameter("camera_cy").value)
        self.max_depth_m = float(self.get_parameter("max_depth_m").value)
        self.min_pixels_3d = int(self.get_parameter("min_pixels_3d").value)
        self.inset_px_3d = int(self.get_parameter("inset_px_3d").value)
        self._intr_ok = self.enable_3d and self.cam_fx > 0 and self.cam_fy > 0
        self.publish_markers = self._intr_ok and str(
            self.get_parameter("publish_markers").value).strip().lower() in (
            "1", "true", "yes", "on")
        if self.enable_3d and not self._intr_ok:
            self.get_logger().warn(
                "enable_3d=true but camera intrinsics unset (camera_fx/fy/cx/cy); "
                "3D output disabled, seg outputs unchanged")
        self._min_dt = (1.0 / self.max_fps) if self.max_fps > 0 else 0.0
        self._last_t = 0.0
        self._latest_depth = None
        self._depth_lock = threading.Lock()
        self.stats_period = max(1, int(self.get_parameter("stats_period_frames").value))
        self.stats_top_n = max(1, int(self.get_parameter("stats_top_n").value))

        self.get_logger().info(f"Loading BPU model {model_path}")
        self.get_logger().info(
            f"model_card={card_path} classes={self.card['classes_num']} "
            f"canvas={self.card['canvas']} strides={self.card['strides']}")
        self.runtime = CardRuntime(model_path, self.card)
        self.get_logger().info(
            f"Loaded {self.runtime.model_name} in={self.runtime.input_shape} "
            f"seg_order={[n.split('/')[-1] for n in self.runtime.seg_output_names]}")
        # NV12 打包输入形状 (1, H*3//2, H), 短边即模型边长
        self.model_h = int(self.runtime.input_shape[2])
        # 三级流水线(同 yolo26_seg node)
        self._inf_in = queue.Queue(maxsize=1)
        self._inf_out = queue.Queue(maxsize=1)
        self._infer_thread = threading.Thread(target=self._infer_loop, daemon=True)
        self._infer_thread.start()
        self._pub_in = queue.Queue(maxsize=1)
        self._pub_thread = threading.Thread(target=self._pub_loop, daemon=True)
        self._pub_thread.start()
        if self.runtime.using_cpp_runner:
            self.get_logger().info("BPU C++ runner enabled (GIL released, CPU/BPU pipelined)")

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.sub = self.create_subscription(Image, self.image_topic, self._on_image, qos)
        self.mask_pub = self.create_publisher(Image, str(self.get_parameter("mask_topic").value), 10)
        self.instances_pub = (self.create_publisher(
            String, str(self.get_parameter("instances_topic").value), 10)
            if self.publish_instances else None)
        self.seg_vis_pub = self.create_publisher(
            Image, str(self.get_parameter("seg_vis_topic").value), 10)
        self.seg_jpeg_pub = self.create_publisher(CompressedImage, "/yolo26_seg/seg_jpeg", 10)
        self.objects3d_pub = self.create_publisher(
            String, str(self.get_parameter("objects3d_topic").value), 10)
        self.objects3d_markers_pub = self.create_publisher(
            MarkerArray, str(self.get_parameter("objects3d_markers_topic").value), 10)
        if self._intr_ok:
            self.depth_sub = self.create_subscription(
                Image, self.depth_topic, self._on_depth, qos)

        self._n = 0
        self._post3d_ms = 0.0
        self._pub_ms = 0.0
        # 类别分布统计: 帧计数 + {class_id: 像素数}
        self._stats_frames = 0
        self._stats_pixels = Counter()
        self._stats_dets = Counter()
        self.get_logger().info(
            f"Subscribed {self.image_topic} split={self.split!r} "
            f"enable_3d={self.enable_3d} depth_topic={self.depth_topic} "
            f"intr_ok={self._intr_ok} conf={self.card['conf']} iou={self.card['iou']}")

    def _infer_loop(self):
        """推理线程:BPU run(C++ runner,期间释放 GIL),产出最新结果。"""
        while True:
            item = self._inf_in.get()
            if item is None:
                return
            t0 = time.monotonic()
            try:
                item["outs"] = self.runtime.run_raw(item["model_in"])
            except Exception as exc:
                self.get_logger().error(f"BPU inference failed: {exc}")
                continue
            item["inf_ms"] = (time.monotonic() - t0) * 1000.0
            del item["model_in"]
            if self._inf_out.full():
                try:
                    self._inf_out.get_nowait()
                except queue.Empty:
                    pass
            self._inf_out.put(item)

    def _on_depth(self, msg: Image):
        try:
            depth = depth_msg_to_array(msg)
        except Exception as exc:
            self.get_logger().error(f"depth decode failed: {exc}")
            return
        with self._depth_lock:
            self._latest_depth = (float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9, depth)

    def _take_depth(self):
        with self._depth_lock:
            return None if self._latest_depth is None else self._latest_depth[1]

    def _on_image(self, msg: Image):
        now = time.monotonic()
        if self._min_dt and (now - self._last_t) < self._min_dt:
            return
        t0 = time.monotonic()
        try:
            rgb = msg_to_rgb(msg, self.split)
            model_in, geom, out_hw = msg_to_nv12_letterbox(
                msg, self.model_h, self.split, self.pad_value
            )
        except Exception as exc:
            self.get_logger().error(f"decode failed: {exc}")
            return
        self._last_t = now
        if self._inf_in.full():
            try:
                self._inf_in.get_nowait()
            except queue.Empty:
                pass
        self._inf_in.put({
            "model_in": model_in, "geom": geom, "out_hw": out_hw,
            "stamp": msg.header.stamp, "frame_id": msg.header.frame_id,
            "rgb": rgb,
        })
        try:
            item = self._inf_out.get_nowait()
        except queue.Empty:
            return
        self._publish_seg(item, t0)

    def _publish_seg(self, item, t0):
        rgb = item["rgb"]
        t1 = time.monotonic()
        try:
            result = decode_seg(
                item["outs"], self.runtime.seg_output_names, self.runtime.output_scales,
                self.card, item["out_hw"], item["geom"],
                return_instances=self.publish_instances,
            )
        except Exception as exc:
            self.get_logger().error(f"postprocess failed: {exc}")
            return
        t2 = time.monotonic()
        header = Header()
        header.stamp = item["stamp"]
        header.frame_id = self.frame_id or item["frame_id"]
        label = result["label_map"]
        if self.publish_instances:
            self.instances_pub.publish(String(data=json.dumps({
                "schema_version": 1,
                "stamp_ns": int(header.stamp.sec) * 1_000_000_000 + int(header.stamp.nanosec),
                "frame_id": header.frame_id,
                "image_shape": [int(d) for d in label.shape],
                "instances": result["instances"],
                "model": "yolov8s-seg-480",
            }, separators=(",", ":"))))
        objects3d = []
        depth = None
        if self._intr_ok:
            depth = self._take_depth()
            if depth is None:
                if self._n == 0:
                    self.get_logger().warn(
                        f"no depth frame yet on {self.depth_topic}; 3D output paused")
            else:
                if depth.shape != label.shape:
                    depth = cv2_resize_depth(depth, label.shape)
                t3a = time.monotonic()
                objects3d = extract_objects3d(
                    depth, label, result["boxes_xyxy"], result["scores"], result["class_ids"],
                    self.cam_fx, self.cam_fy, self.cam_cx, self.cam_cy,
                    class_names=self.card["classes"],
                    max_depth=self.max_depth_m, min_pixels=self.min_pixels_3d,
                    inset=self.inset_px_3d,
                )
                self._post3d_ms = (time.monotonic() - t3a) * 1000.0
                self.objects3d_pub.publish(String(data=json.dumps({
                    "stamp": {"sec": header.stamp.sec, "nanosec": header.stamp.nanosec},
                    "frame_id": header.frame_id,
                    "model": "yolov8s-seg-480",
                    "classes_num": self.card["classes_num"],
                    "objects": objects3d,
                })))
                if self.publish_markers:
                    self.objects3d_markers_pub.publish(
                        self._build_marker_array(objects3d, header.frame_id))
        if self.publish_raw:
            self.mask_pub.publish(to_image_msg(label, "8UC1", header))
        if self._pub_in.full():
            try:
                self._pub_in.get_nowait()
            except queue.Empty:
                pass
        self._pub_in.put({
            "rgb": rgb, "label": label, "result": result,
            "objects3d": objects3d, "header": header,
        })
        t3 = time.monotonic()
        self._n += 1
        self._update_class_stats(result)
        if self._n <= 3 or self._n % 10 == 0:
            n3d = f" n3d={len(objects3d)} post3d={self._post3d_ms:.1f}ms" if self._intr_ok else ""
            self.get_logger().info(
                f"#{self._n} {rgb.shape[1]}x{rgb.shape[0]} "
                f"dec={(t1-t0)*1000:.0f}ms inf={item['inf_ms']:.0f}ms "
                f"post={(t2-t1)*1000:.0f}ms pub_th={self._pub_ms:.0f}ms "
                f"dets={len(result['scores'])}{n3d}"
            )

    # ---- 检出类别分布: 每 stats_period_frames 帧打印 top-N(按像素数) ----

    def _update_class_stats(self, result):
        self._stats_frames += 1
        class_ids = result["class_ids"]
        if len(class_ids):
            label = result["label_map"]
            counts = np.bincount(label.reshape(-1), minlength=self.card["classes_num"] + 1)
            for cid in np.unique(class_ids):
                cid = int(cid)
                self._stats_pixels[cid] += int(counts[cid + 1]) if cid + 1 < counts.size else 0
                self._stats_dets[cid] += 1
        if self._stats_frames >= self.stats_period:
            self._log_class_stats()
            self._stats_frames = 0
            self._stats_pixels.clear()
            self._stats_dets.clear()

    def _log_class_stats(self):
        if not self._stats_pixels:
            self.get_logger().info(
                f"[class-stats] {self._stats_frames} 帧无检出")
            return
        top = self._stats_pixels.most_common(self.stats_top_n)
        names = self.card["classes"]
        parts = [
            f"{names[c] if c < len(names) else c}:{px}px/{self._stats_dets[c]}次"
            for c, px in top
        ]
        self.get_logger().info(
            f"[class-stats] 近 {self._stats_frames} 帧 top{len(top)} 类别(像素/检出次数): "
            + " ".join(parts))

    # ---- 发布线程: 可视图渲染+发布, 与主线程 dec/post 并行 ----

    def _pub_loop(self):
        while True:
            item = self._pub_in.get()
            if item is None:
                return
            t0 = time.monotonic()
            try:
                self._render_vis(item["rgb"], item["label"], item["result"],
                                 item["objects3d"], item["header"])
            except Exception as exc:
                self.get_logger().error(f"render/pub failed: {exc}")
                continue
            self._pub_ms = (time.monotonic() - t0) * 1000.0

    def _render_vis(self, rgb, label, result, objects3d, header):
        if (self.seg_jpeg_pub.get_subscription_count() == 0
                and self.seg_vis_pub.get_subscription_count() == 0):
            return
        h, w = rgb.shape[:2]
        tw = self.vis_width
        if tw and tw < w:
            th = int(round(h * tw / float(w)))
            s = tw / float(w)
            rgb_r = _cv2.resize(rgb, (tw, th), interpolation=_cv2.INTER_AREA)
            label_r = _cv2.resize(label, (tw, th), interpolation=_cv2.INTER_NEAREST)
            boxes = (result["boxes_xyxy"] * np.float32(s)
                     if len(result["boxes_xyxy"]) else result["boxes_xyxy"])
            fx, fy = self.cam_fx * s, self.cam_fy * s
            cx, cy = self.cam_cx * s, self.cam_cy * s
        else:
            rgb_r, label_r, boxes = rgb, label, result["boxes_xyxy"]
            fx, fy, cx, cy = self.cam_fx, self.cam_fy, self.cam_cx, self.cam_cy
        seg_vis = render_seg(
            rgb_r, label_r, boxes, result["scores"], result["class_ids"],
            class_names=self.card["classes"], draw_boxes=not self._intr_ok,
        )
        if objects3d:
            for rec in objects3d:
                if rec.get("centroid_xyz") is None:
                    continue
                draw_box3d(
                    seg_vis, rec, fx, fy, cx, cy,
                    color=class_color_bgr(rec["class_id"]),
                )
            seg_vis = annotate_seg_vis(seg_vis, objects3d, fx, fy, cx, cy)
        if self.publish_jpeg:
            self.seg_jpeg_pub.publish(to_compressed_jpeg(seg_vis, header, self.jpeg_quality))
        if self.publish_vis:
            self.seg_vis_pub.publish(to_image_msg(seg_vis, "bgr8", header))

    @staticmethod
    def _build_marker_array(objects, frame_id):
        """visualization_msgs/MarkerArray: 立方体线框 + 标签(相机系)。"""
        from geometry_msgs.msg import Point
        from std_msgs.msg import ColorRGBA
        from visualization_msgs.msg import Marker

        arr = MarkerArray()
        wipe = Marker()
        wipe.action = Marker.DELETEALL
        arr.markers.append(wipe)
        for i, rec in enumerate(objects):
            if rec.get("centroid_xyz") is None or rec.get("size_xyz") is None:
                continue
            b, g, r = class_color_bgr(rec["class_id"])
            m = Marker()
            m.header.frame_id = frame_id
            m.ns = "objects3d"
            m.id = i
            m.type = Marker.LINE_LIST
            m.action = Marker.ADD
            m.scale.x = 0.02
            m.color = ColorRGBA(r=r / 255.0, g=g / 255.0, b=b / 255.0, a=1.0)
            m.pose.orientation.w = 1.0
            corners = box_corners(rec)
            for a, bb in ((0, 1), (1, 2), (2, 3), (3, 0),
                          (4, 5), (5, 6), (6, 7), (7, 4),
                          (0, 4), (1, 5), (2, 6), (3, 7)):
                for idx in (a, bb):
                    p = corners[idx]
                    m.points.append(Point(x=float(p[0]), y=float(p[1]), z=float(p[2])))
            arr.markers.append(m)
            if rec.get("distance_m") is not None:
                top = box_corners(rec)
                t = Marker()
                t.header.frame_id = frame_id
                t.ns = "objects3d_label"
                t.id = i
                t.type = Marker.TEXT_VIEW_FACING
                t.action = Marker.ADD
                t.scale.z = 0.12
                t.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
                hi = top[top[:, 2].argmax()]
                t.pose.position.x = float(hi[0])
                t.pose.position.y = float(hi[1])
                t.pose.position.z = float(hi[2] + 0.12)
                t.pose.orientation.w = 1.0
                t.text = f"{rec['class_name']} {rec['distance_m']:.2f}m"
                arr.markers.append(t)
        return arr


def main(args=None):
    rclpy.init(args=args)
    node = SegBackendNode()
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
