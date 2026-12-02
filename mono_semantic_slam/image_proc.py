"""共享图像/消息工具:NV12→gray 解码、Image 打包、深度解码。

cv_bridge 在本环境(ROS2 humble RDK X5 镜像)不支持 nv12 编码(实测
imgmsg_to_cv2 抛 Unrecognized image encoding [nv12]),且 stella mono
只消费 mono8,因此本包所有节点直接用 numpy 解包,不经过 cv_bridge。
"""
from __future__ import annotations

import array
from typing import Tuple

import numpy as np
from sensor_msgs.msg import Image

try:
    import cv2
except ImportError:
    cv2 = None


def _plane(buf: np.ndarray, h: int, width_bytes: int, step: int) -> np.ndarray:
    need = step * h
    if buf.size < need:
        raise ValueError(f"image buffer short: {buf.size} < {need}")
    return buf[:need].reshape(h, step)[:, :width_bytes]


def msg_to_gray(msg: Image) -> Tuple[np.ndarray, np.ndarray]:
    """解码为 (gray HxW uint8, uv 平面或 None)。

    nv12 只取 Y 平面(SLAM 用灰度即可,免全图 YUV→RGB 转换);
    mono8 直通;bgr8/rgb8 转灰度。返回 uv 平面供 nv12 原编码回包使用。
    """
    enc = (msg.encoding or "").lower()
    w, h, step = int(msg.width), int(msg.height), int(msg.step)
    if w <= 0 or h <= 0:
        raise ValueError(f"bad image size {w}x{h}")
    buf = np.frombuffer(msg.data, dtype=np.uint8)

    if enc in ("nv12", "yuv420sp"):
        gray = np.ascontiguousarray(_plane(buf, h, w, max(step, w)))
        uv = np.ascontiguousarray(_plane(buf[h * step:], h // 2, w, max(step, w)))
        return gray, uv
    if enc in ("mono8", "8uc1"):
        gray = np.ascontiguousarray(_plane(buf, h, w, max(step, w)))
        return gray, None
    if enc in ("yuv422_yuy2", "yuyv", "yuy2"):
        if cv2 is None:
            raise RuntimeError("decoding yuv422_yuy2 requires cv2")
        yuyv = _plane(buf, h, w * 2, max(step, w * 2)).reshape(h, w, 2)
        return np.ascontiguousarray(yuyv[:, :, 0]), None
    if enc in ("bgr8", "8uc3"):
        img = _plane(buf, h, w * 3, max(step, w * 3)).reshape(h, w, 3)
        if cv2 is None:
            raise RuntimeError("decoding bgr8 requires cv2")
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None
    if enc in ("rgb8",):
        img = _plane(buf, h, w * 3, max(step, w * 3)).reshape(h, w, 3)
        if cv2 is None:
            raise RuntimeError("decoding rgb8 requires cv2")
        return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), None
    raise ValueError(f"unsupported encoding {msg.encoding!r}")


def gray_to_msg(gray: np.ndarray, header, encoding: str = "mono8") -> Image:
    """打包灰度图为 Image(nv12 输出时用 gray+中性 UV 重组成 nv12 布局)。"""
    gray = np.ascontiguousarray(gray, dtype=np.uint8)
    msg = Image()
    msg.header = header
    msg.is_bigendian = 0
    if encoding.lower() in ("nv12", "yuv420sp"):
        h, w = gray.shape
        uv = np.full((h // 2, w), 128, np.uint8)  # 中性色度
        packed = np.concatenate([gray.reshape(-1), uv.reshape(-1)])
        msg.height = int(h)
        msg.width = int(w)
        msg.encoding = "nv12"
        msg.step = int(w)
    else:
        h, w = gray.shape
        msg.height = int(h)
        msg.width = int(w)
        msg.encoding = "mono8"
        msg.step = int(w)
        packed = gray.reshape(-1)
    msg.data = array.array("B", packed.tobytes())
    return msg


def depth_msg_to_array(msg: Image) -> np.ndarray:
    """32FC1(兼容 16UC1 mm)深度 → float32 米制数组。"""
    enc = (msg.encoding or "").lower()
    w, h, step = int(msg.width), int(msg.height), int(msg.step)
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    if enc in ("32fc1",):
        arr = buf[: step * h].view(np.float32).reshape(h, step // 4)[:, :w]
    elif enc in ("16uc1", "mono16"):
        arr = buf[: step * h].view(np.uint16).reshape(h, step // 2)[:, :w].astype(np.float32) * 0.001
    else:
        raise ValueError(f"unsupported depth encoding {msg.encoding!r} (expect 32FC1)")
    # frombuffer 只读且与 msg 生命周期绑定,复制成独立数组
    return np.ascontiguousarray(arr, dtype=np.float32)


def depth_to_msg(depth: np.ndarray, header) -> Image:
    """float32 米制深度 → Image(32FC1)。"""
    arr = np.ascontiguousarray(depth, dtype=np.float32)
    h, w = arr.shape
    msg = Image()
    msg.header = header
    msg.is_bigendian = 0
    msg.height = int(h)
    msg.width = int(w)
    msg.encoding = "32FC1"
    msg.step = int(w * 4)
    msg.data = array.array("B", arr.tobytes())
    return msg


def parse_float_list(value, cast=float) -> list:
    """参数兼容 list / "a,b,c" 字符串 / JSON 字符串(workflow json 传参均为字符串)。"""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [cast(v) for v in value]
    s = str(value).strip()
    if not s:
        return []
    if s.startswith("["):
        import json

        return [cast(v) for v in json.loads(s)]
    return [cast(v) for v in s.replace(";", ",").split(",") if str(v).strip() != ""]
