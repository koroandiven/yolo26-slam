"""结构边缘 SLAM(M4 集成)独立链路: USB 相机/bag → v8 感知 → 结构里程计。

hobot_usb_cam(mjpeg 30fps) → hobot_codec_decode(硬件 VDEC jpeg→nv12) → /image_nv12
  ├─ seg_backend_node(yolov8s-seg 120 类, publish_raw → /yolo26_seg/instance_mask)
  ├─ yolo26_depth_node(→ /yolo26_depth/depth, 32FC1 米)
  └─ structural_edge_node(mask+depth+Y平面+/imu0 →
        /structural/scan /structural/odom /structural/status
        /structural/map_edges /structural/map_markers)

按 plan M4: 不启动 Stella、SP、原 plane/fusion/dense 节点, 不加载 f2f2d
preload; seg 发布原始 mask, 关闭 objects3d 与可视化开销; IMU 由
structural_edge_node 直接订阅。bag 回放: start_usb:=false(相机链关闭,
解码链保留, 订阅 /image)。
"""
import os

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory("mono_semantic_slam")
    depth_share = get_package_share_directory("yolo26_depth")

    def _inc(pkg, launch, condition=None, **kwargs):
        return IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(get_package_share_directory(pkg), "launch", launch)
            ),
            condition=condition,
            launch_arguments={k: v for k, v in kwargs.items()}.items(),
        )

    usb_input_format = LaunchConfiguration("usb_input_format")
    is_mjpeg = PythonExpression(["'", usb_input_format, "' == 'mjpeg'"])
    pixel_format_expr = PythonExpression([
        "'mjpeg' if '", usb_input_format, "' == 'mjpeg' else '",
        LaunchConfiguration("usb_pixel_format"), "'"])
    infer_image_topic = PythonExpression([
        "'", LaunchConfiguration("image_topic"), "' + '_nv12' if '", usb_input_format,
        "' == 'mjpeg' else '", LaunchConfiguration("image_topic"), "'"])

    v8_names = os.path.join(pkg_share, "models", "yolov8s-seg.yaml")
    edge_cfg = os.path.join(pkg_share, "config", "structural_edge_v8.yaml")

    shm = _inc("hobot_shm", "hobot_shm.launch.py")
    _usb_calib = os.path.join(
        get_package_prefix("hobot_usb_cam"),
        "lib/hobot_usb_cam/config/usb_camera_calibration.yaml",
    )
    usb = Node(
        package="hobot_usb_cam",
        executable="hobot_usb_cam",
        name="hobot_usb_cam",
        parameters=[
            {"camera_calibration_file_path": _usb_calib},
            {"video_device": LaunchConfiguration("video_device")},
            {"image_width": LaunchConfiguration("image_width")},
            {"image_height": LaunchConfiguration("image_height")},
            {"framerate": LaunchConfiguration("framerate")},
            {"pixel_format": pixel_format_expr},
            {"io_method": "mmap"},
            {"zero_copy": False},
            {"brightness": LaunchConfiguration("usb_brightness")},
        ],
        arguments=["--ros-args", "--log-level", "warn"],
        condition=IfCondition(LaunchConfiguration("start_usb")),
    )
    # 国内市电 50Hz,相机默认 60Hz 会有工频条纹;每次启动写一次
    usb_flicker = ExecuteProcess(
        cmd=[
            "v4l2-ctl",
            "-d", LaunchConfiguration("video_device"),
            "--set-ctrl", ["power_line_frequency=", LaunchConfiguration("usb_power_line_freq")],
        ],
        output="screen",
        condition=IfCondition(LaunchConfiguration("start_usb")),
    )
    decode = _inc(
        "hobot_codec",
        "hobot_codec_decode.launch.py",
        condition=IfCondition(is_mjpeg),
        codec_in_mode="ros",
        codec_out_mode="ros",
        codec_in_format="jpeg",
        codec_out_format="nv12",
        codec_sub_topic=LaunchConfiguration("image_topic"),
        codec_pub_topic=infer_image_topic,
        codec_channel=LaunchConfiguration("decode_channel"),
        log_level="warn",
    )

    # ---------------- 感知层(固定 serial_v8) ----------------
    # seg_backend_node: 只发原始 mask, 关闭 objects3d/可视化(M4 预算要求)
    seg_v8 = Node(
        package="mono_semantic_slam",
        executable="seg_backend_node",
        name="seg_backend_node",
        output="screen",
        condition=IfCondition(LaunchConfiguration("start_seg")),
        parameters=[{
            "model_card": os.path.join(pkg_share, "config", "model_cards",
                                       "yolov8s-seg_480.yaml"),
            "image_topic": infer_image_topic,
            "split": LaunchConfiguration("split"),
            "conf": LaunchConfiguration("conf"),
            "max_fps": LaunchConfiguration("seg_max_fps"),
            "publish_raw": True,
            "publish_instances": LaunchConfiguration("instance_tracking_enabled"),
            "publish_vis": False,
            "publish_jpeg": False,
            "enable_3d": False,
            "mask_topic": "/yolo26_seg/instance_mask",
            "seg_vis_topic": "/yolo26_seg/seg_vis",
            "objects3d_topic": "/yolo26_seg/objects3d",
            "objects3d_markers_topic": "/yolo26_seg/objects3d_markers",
        }],
    )
    depth = Node(
        package="yolo26_depth",
        executable="yolo26_depth_node",
        name="yolo26_depth_node",
        output="screen",
        # bag 内已含真实深度时(start_depth:=false)不启动, 避免覆盖 bag 深度
        condition=IfCondition(LaunchConfiguration("start_depth")),
        parameters=[{
            "model_path": os.path.join(depth_share, "model", "yolo26s_depth_768_logit_v3.bin"),
            "image_topic": infer_image_topic,
            "split": LaunchConfiguration("split"),
            "max_fps": LaunchConfiguration("depth_max_fps"),
            "publish_raw": True,
            "publish_vis": False,
        }],
    )

    # ---------------- 结构边缘 SLAM 主节点 ----------------
    edge = Node(
        package="mono_semantic_slam",
        executable="structural_edge_node",
        name="structural_edge_node",
        output="screen",
        parameters=[{
            "image_topic": infer_image_topic,
            "mask_topic": "/yolo26_seg/instance_mask",
            "depth_topic": "/yolo26_depth/depth",
            "imu_topic": LaunchConfiguration("imu_topic"),
            "config_file": LaunchConfiguration("config_file"),
            "seg_classes_file": v8_names,
            "camera_fx": LaunchConfiguration("camera_fx"),
            "camera_fy": LaunchConfiguration("camera_fy"),
            "camera_cx": LaunchConfiguration("camera_cx"),
            "camera_cy": LaunchConfiguration("camera_cy"),
            "max_depth_m": LaunchConfiguration("max_depth_m"),
            "R_imu_to_cam": LaunchConfiguration("r_imu_to_cam"),
            "ply_output": LaunchConfiguration("ply_output"),
            "map_publish_hz": LaunchConfiguration("map_publish_hz"),
            "depth_fusion_enabled": LaunchConfiguration("depth_fusion_enabled"),
            "plane_fusion_enabled": LaunchConfiguration("plane_fusion_enabled"),
            "exact_sync": LaunchConfiguration("exact_sync"),
            "nearest_wait_s": LaunchConfiguration("nearest_wait_s"),
            "sync_timeout_s": LaunchConfiguration("sync_timeout_s"),
            "max_pair_dt": LaunchConfiguration("max_pair_dt"),
            "instance_tracking_enabled": LaunchConfiguration("instance_tracking_enabled"),
            "instance_motion_enabled": LaunchConfiguration("instance_motion_enabled"),
            "instance_background_enabled": LaunchConfiguration("instance_background_enabled"),
            "object_database_output": LaunchConfiguration("object_database_output"),
        }],
    )

    return LaunchDescription([
        DeclareLaunchArgument("start_usb", default_value="true"),
        DeclareLaunchArgument("start_seg", default_value="true"),
        DeclareLaunchArgument("start_depth", default_value="true"),
        DeclareLaunchArgument("instance_tracking_enabled", default_value="false"),
        DeclareLaunchArgument("instance_motion_enabled", default_value="false"),
        DeclareLaunchArgument("instance_background_enabled", default_value="false"),
        DeclareLaunchArgument("object_database_output", default_value=""),
        DeclareLaunchArgument("depth_fusion_enabled", default_value="false"),
        DeclareLaunchArgument("plane_fusion_enabled", default_value="false"),
        DeclareLaunchArgument("exact_sync", default_value="true"),
        DeclareLaunchArgument("nearest_wait_s", default_value="0.08"),
        DeclareLaunchArgument("sync_timeout_s", default_value="0.3"),
        DeclareLaunchArgument("max_pair_dt", default_value="0.06"),
        DeclareLaunchArgument("video_device", default_value="/dev/video0"),
        DeclareLaunchArgument("usb_pixel_format", default_value="yuyv"),
        DeclareLaunchArgument("usb_input_format", default_value="mjpeg"),
        DeclareLaunchArgument("decode_channel", default_value="0"),
        DeclareLaunchArgument("usb_brightness", default_value="128"),
        DeclareLaunchArgument("usb_power_line_freq", default_value="1"),
        DeclareLaunchArgument("image_topic", default_value="/image"),
        DeclareLaunchArgument("image_width", default_value="640"),
        DeclareLaunchArgument("image_height", default_value="480"),
        DeclareLaunchArgument("framerate", default_value="30"),
        DeclareLaunchArgument("split", default_value=""),
        DeclareLaunchArgument("conf", default_value="0.25"),
        # BPU 节流(1x 实流需实测 feed_rate; 0.3x 回放评估可保持 10Hz)
        DeclareLaunchArgument("seg_max_fps", default_value="10.0"),
        DeclareLaunchArgument("depth_max_fps", default_value="10.0"),
        # 占位内参(FOV60°@640x480), 需标定
        DeclareLaunchArgument("camera_fx", default_value="692.8203"),
        DeclareLaunchArgument("camera_fy", default_value="692.8203"),
        DeclareLaunchArgument("camera_cx", default_value="320.0"),
        DeclareLaunchArgument("camera_cy", default_value="240.0"),
        DeclareLaunchArgument("max_depth_m", default_value="10.0"),
        # IMU 话题(空串禁用陀螺先验)
        DeclareLaunchArgument("imu_topic", default_value="/imu0"),
        # IMU→相机(光学系)旋转外参(2026-11-19 四姿态重力标定), 行主序 9 元
        DeclareLaunchArgument(
            "r_imu_to_cam",
            default_value="[0.0, 0.0, 1.0, 0.9983, 0.059, 0.0, -0.059, 0.9983, 0.0]"),
        DeclareLaunchArgument("config_file", default_value=edge_cfg),
        DeclareLaunchArgument(
            "ply_output",
            default_value="/root/software/slam_debug_file/structural_edge/map_edges.ply"),
        DeclareLaunchArgument("map_publish_hz", default_value="1.0"),
        shm,
        usb,
        usb_flicker,
        decode,
        seg_v8,
        depth,
        edge,
    ])
