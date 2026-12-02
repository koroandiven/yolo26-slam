# mono_semantic_slam

USB 单目 RGB-D **结构边缘 SLAM** ROS 2 包：用 `YOLOv8-seg` 类别 mask、米制深度和 IMU，完成单帧结构扫描、结构里程计和稳定边缘地图。不依赖 `stella_vslam_py` / SuperPoint。

```
/image_nv12 (Y)
/yolo26_seg/instance_mask (8UC1, value = class_id + 1)
/yolo26_depth/depth (32FC1, m)
/imu0
        ↓
structural_edge_node
  ├─ structural_scan.py       墙面/地面面片、墙墙/墙地交线、门框边、物理角点
  ├─ structural_odometry.py   陀螺先验 + 鲁棒点面/点线/角点配准 + 状态机
  └─ structural_map.py        候选 / 确认 / 冻结 / 撤回边缘地图
        ↓
/structural/scan  /structural/odom  /structural/status
/structural/map_edges  /structural/map_markers  (+ PLY)
```

## 目录

| 路径 | 内容 |
|---|---|
| `mono_semantic_slam/` | 节点与纯算法模块 |
| `config/` | `structural_edge_v8.yaml`、模型卡、类别先验 |
| `launch/` | `structural_edge_usb.launch.py` |
| `models/` | YOLOv8s-seg 120 类模型配置与 BPU 模型 |
| `test/` | 结构扫描、里程计、地图、同步、实例模块测试 |

## 依赖

- ROS 2 Humble
- RDK X5 / TROS：`hobot_usb_cam`、`hobot_codec`、`hobot_shm`
- `yolo26_seg`、`yolo26_depth`（`package.xml` 已声明 `exec_depend`）
- Python：`numpy`、`opencv-python`、`scipy`、`PyYAML`
- 离线 PGO 可选：`gtsam`（未安装时相关测试自动跳过）

## 构建

将本包放入 colcon 工作空间的 `src/` 下：

```bash
source /opt/ros/humble/setup.bash
source /opt/tros/humble/setup.bash
cd <workspace>
colcon build --packages-select mono_semantic_slam --symlink-install
source install/setup.bash
```

## 运行

USB 相机：

```bash
ros2 launch mono_semantic_slam structural_edge_usb.launch.py \
  start_usb:=true start_seg:=true start_depth:=true \
  imu_topic:=/imu0 \
  camera_fx:=692.8203 camera_fy:=692.8203 \
  camera_cx:=320.0 camera_cy:=240.0
```

固定感知 bag（bag 已含 `/image_nv12`、`/yolo26_seg/instance_mask`、`/yolo26_depth/depth`、`/imu0`）：

```bash
ros2 launch mono_semantic_slam structural_edge_usb.launch.py \
  start_usb:=false start_seg:=false start_depth:=false \
  imu_topic:=/imu0
```

默认内参是占位值，实际使用前必须用相机标定替换；IMU 外参 `R_imu_to_cam` 也应按实际安装标定。

## 话题

| 话题 | 类型 | 说明 |
|---|---|---|
| `/structural/scan` | `PointCloud2` | 相机光学系单帧候选边点云 |
| `/structural/odom` | `Odometry` | `odom → camera_optical` 位姿与 6×6 协方差 |
| `/structural/status` | `String` JSON | 状态、原因、三戳、内点、谱、耗时、地图事件 |
| `/structural/map_edges` | `PointCloud2` | 世界系确认边体素采样，含 `track_id` |
| `/structural/map_markers` | `MarkerArray` | 确认边线框与角点 |
| `ply_output` | 文件 | 确认边/角 ASCII PLY |

## 默认算法行为

- 扫描：mask 腐蚀 3 px、边界 4 px、连通区 ≥150 px；RANSAC 阈值 0.06 m、最少 120 内点、内点率 0.15；每连通区最多 3 个面；交线最小夹角 20°、支撑带 0.12 m、最短边 0.30 m。
- 里程计：关联 25°/0.30 m（面）、20°/0.25 m（线）；LM + Huber；每面片权重上限 20；陀螺先验 σ=1.5°；`weak_info_ratio=0.005`；`max_rms=0.08/0.15 m`。
- 状态机：`INIT / TRACKING / DEGRADED / LOST`；仅 `TRACKING + trusted + keyframe_created` 写永久地图；创新超限默认立即 `LOST`。
- 地图：每个可信 KF 每轨迹一票；3 个不同可信 KF、基线 ≥0.15 m、median 残差 ≤0.08 m 才晋升；平行重复边按 0.30 m / 0.95 / 支撑区间 IoU 0.70 抑制；冻结 5 次、撤回 10 次、恢复需 2 个不同可信 KF。

以下为离线实验开关，默认关闭：`single_reference`、创新拒绝 grace、双向面支撑门、深度空档分组、`min_edge_len 0.15`、放宽关联/支撑门、前端 `min_inliers=16/min_matches=10`、回环 `residual` 主门、GTSAM、结构边 PGO。

## 当前能力边界

- 独立 RGB-D 前端（离线工具）在 TUM 可达 99.8% TRACKING，ETH3D 75.2%，USB 64.7%。
- 局部结构地图在 ETH3D 可形成 2 条 distinct 确认边，GT 最近约 9.2 mm / 1.0 mm。
- TUM fr1 顺序关联门边 GT 中位 1.76 cm、最大 2.89 cm。
- 全局漂移、USB 重复观测、结构边覆盖和实时性仍未解决；当前适合辅助/短距离结构扫描，不建议作为长时间、多房间、唯一 SLAM 方案。

## 测试

```bash
source /opt/ros/humble/setup.bash
source /opt/tros/humble/setup.bash
source <workspace>/install/setup.bash
export PYTHONPATH=$PWD:<workspace>/src/yolo26_seg:$PYTHONPATH
python3 -m pytest -q test
```