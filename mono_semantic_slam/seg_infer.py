"""模型卡驱动的 yolov8s-seg(120 类, NV12 480x480, DFL box)推理与解码。

与 yolo26_seg.bpu_infer 同构: BpuRuntime 负责 BPU 推理(优先 C++ runner,
YOLO_BPU_CPP=0 回退 hbm_runtime), decode_seg 为纯 numpy 后处理, 可在推理
线程之外运行。差异:

1. 输出名带语义(cls_{stride}/box_{stride}/mces_{stride}/protos), 无需按形状
   重排, CardRuntime 按名字直接建立 10 路输出顺序。
2. box 头是 DFL: 64 = 4 边 x 16 bin, 需 softmax-期望解码成 4 个距离后再走
   yolo26 同款网格公式 (x1=(gx+0.5-d0)*stride 等), 输出即 480 输入坐标系。
3. 类别表/先验/conf 默认来自模型卡(yaml), 120 类名字从 classes_yaml 读取。

模型卡示例见 config/model_cards/yolov8s-seg_480.yaml。
"""
from __future__ import annotations

import os
import re
from numbers import Integral
from typing import Dict, List, Tuple

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

import yaml

# 复用已安装的 yolo26_seg 图像工具(letterbox/unletterbox/打包), 其行为与
# 模型无关; C++ runner 模块经 yolo26_seg.bpu_infer 的加载器进程级缓存
from yolo26_seg.bpu_infer import _load_cpp_module  # noqa: F401  (re-exported)
from yolo26_seg.image_io import scale_boxes_to_orig, unletterbox  # noqa: F401

GRID_CACHE: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}


def grids(h: int, w: int) -> Tuple[np.ndarray, np.ndarray]:
    """检测头网格坐标缓存(60/30/15, 尺寸固定, 免每帧 np.indices 分配)。"""
    key = (h, w)
    g = GRID_CACHE.get(key)
    if g is None:
        g = np.indices((h, w))
        GRID_CACHE[key] = g
    return g


# ---------------------------------------------------------------- model card


def _resolve_path(value: str, card_dir: str) -> str:
    """$(share pkg)/... 前缀走 ament; 绝对路径原样; 其余相对模型卡目录。"""
    s = str(value).strip()
    m = re.match(r"^\$\(share\s+([A-Za-z0-9_]+)\)(.*)$", s)
    if m:
        from ament_index_python.packages import get_package_share_directory

        return os.path.join(get_package_share_directory(m.group(1)), m.group(2).lstrip("/"))
    if os.path.isabs(s):
        return s
    return os.path.normpath(os.path.join(card_dir, s))


def load_class_names(classes_yaml: str) -> Tuple[str, ...]:
    """读取 {names: {id: name}, nc: N} 格式的类别表, 返回按 id 排序的名字元组。"""
    with open(classes_yaml, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    names = data.get("names") or {}
    pairs = sorted(((int(k), str(v)) for k, v in names.items()), key=lambda kv: kv[0])
    out = [name for _, name in pairs]
    nc = data.get("nc")
    if nc is not None and int(nc) != len(out):
        raise ValueError(f"{classes_yaml}: nc={nc} 与 names 数 {len(out)} 不一致")
    return tuple(out)


def load_model_card(card_path: str) -> Dict:
    """加载模型卡, 补齐派生字段(classes_num/classes/n模型路径绝对化)。"""
    card_path = os.path.abspath(card_path)
    with open(card_path, "r", encoding="utf-8") as f:
        card = yaml.safe_load(f) or {}
    card_dir = os.path.dirname(card_path)
    for key in ("model_path", "classes_yaml", "priors"):
        if card.get(key):
            card[key] = _resolve_path(card[key], card_dir)
    card["classes"] = load_class_names(card["classes_yaml"])
    card["classes_num"] = len(card["classes"])
    card["canvas"] = int(card.get("input_size", 480))
    card["strides"] = [int(s) for s in (card.get("strides") or [8, 16, 32])]
    card["dfl_bins"] = int(card.get("dfl_bins", 16))
    card["mask_coef_dim"] = int(card.get("mask_coef_dim", 32))
    card["proto_hw"] = [int(v) for v in (card.get("proto_size") or [120, 120])]
    card["conf"] = float(card.get("conf", 0.25))
    card["iou"] = float(card.get("iou", 0.45))
    card["max_det"] = int(card.get("max_det", 100))
    return card


# ------------------------------------------------------------------- runtime

_NAME_RE = re.compile(r"(?:^|/)(cls|box|mces)_(\d+)$")
_PROTO_RE = re.compile(r"proto", re.IGNORECASE)


class CardRuntime:
    """BPU 运行时 + 语义输出名解析(名字带语义, 直接映射, 不按形状猜)。"""

    def __init__(self, model_path: str, card: Dict):
        from hbm_runtime import HB_HBMRuntime

        self.card = card
        self.rt = HB_HBMRuntime(str(model_path))
        self.model_name = self.rt.model_names[0]
        self.input_name = self.rt.input_names[self.model_name][0]
        self.input_shape = tuple(self.rt.input_shapes[self.model_name][self.input_name])
        self.output_names = list(self.rt.output_names[self.model_name])
        self.output_shapes = dict(self.rt.output_shapes[self.model_name])
        # 整型量化输出的反量化标量(int8/int16 -> float)
        self.output_scales = {}
        for k, q in self.rt.output_quants.get(self.model_name, {}).items():
            s = np.asarray(q.scale).ravel()
            if s.size:
                self.output_scales[k] = float(s[0])
        # 语义顺序: [cls_s, box_s, mces_s] x strides + protos(与 yolo26 的
        # seg_output_names 同构, decode_seg 按下标取用)
        self.seg_output_names = self._semantic_order(self.output_names)
        # C++ runner: 推理期间释放 GIL, 与上一帧 CPU 后处理并行。
        # YOLO_BPU_CPP=0 禁用并回退 hbm_runtime。
        self._cpp = None
        if os.environ.get("YOLO_BPU_CPP", "1") != "0":
            mod = _load_cpp_module()
            if mod is not None:
                try:
                    self._cpp = mod.BpuRunner(str(model_path))
                except Exception:
                    self._cpp = None
        self.using_cpp_runner = self._cpp is not None

    @staticmethod
    def _semantic_order(output_names: List[str]) -> List[str]:
        by_key: Dict[str, Dict[int, str]] = {"cls": {}, "box": {}, "mces": {}}
        proto = None
        for name in output_names:
            base = name.split("/")[-1] if "/" in name else name
            m = _NAME_RE.search(name) or _NAME_RE.search(base)
            if m:
                by_key[m.group(1)][int(m.group(2))] = name
            elif _PROTO_RE.search(name) or _PROTO_RE.search(base):
                proto = name
        if proto is None:
            raise RuntimeError(f"proto 输出未找到: {list(output_names)}")
        ordered: List[str] = []
        for stride in sorted(by_key["cls"]):
            for kind in ("cls", "box", "mces"):
                if stride not in by_key[kind]:
                    raise RuntimeError(
                        f"检测头不完整 stride={stride}: {list(output_names)}")
                ordered.append(by_key[kind][stride])
        ordered.append(proto)
        if len(ordered) != 3 * len(by_key["cls"]) + 1:
            raise RuntimeError(f"输出路数异常: {list(output_names)}")
        return ordered

    def run_raw(self, model_input: np.ndarray) -> Dict[str, np.ndarray]:
        """Run inference, 返回 {输出名: 原始张量}(优先 C++ runner)。"""
        if self._cpp is not None:
            return dict(self._cpp.run_u8(np.ascontiguousarray(model_input)))
        out = self.rt.run({self.input_name: model_input})
        return {k: np.asarray(v) for k, v in out[self.model_name].items()}


# ------------------------------------------------------------------- decode


def _dequantize(arr: np.ndarray, name: str, scales: Dict[str, float]) -> np.ndarray:
    a = np.asarray(arr)
    if np.issubdtype(a.dtype, np.integer):
        s = np.float32(scales.get(name, 1.0))
        return a.astype(np.float32) * s
    return a.astype(np.float32)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _dfl_distances(box_rows: np.ndarray, bins: int) -> np.ndarray:
    """DFL 解码: (N,4*bins) logits(已按阈值选行) -> softmax -> x*arange(bins)
    期望 -> (N,4) 距离 l,t,r,b。"""
    b = box_rows.reshape(-1, 4, bins)
    e = np.exp(b - b.max(axis=-1, keepdims=True))
    p = e / e.sum(axis=-1, keepdims=True)
    return (p * np.arange(bins, dtype=np.float32)).sum(axis=-1)


def _decode_layer(box_feat, cls_feat, mc_feat, stride, score_thres, bins):
    """Decode one NHWC det head; returns (N, 6 + NM) proposals in canvas coords."""
    if box_feat.ndim == 4:
        box_feat = box_feat[0]
    if cls_feat.ndim == 4:
        cls_feat = cls_feat[0]
    if mc_feat.ndim == 4:
        mc_feat = mc_feat[0]

    h, w, _ = box_feat.shape
    safe_thres = np.clip(score_thres, 1e-6, 1.0 - 1e-6)
    logit_thres = -np.log(1.0 / safe_thres - 1.0)
    max_logits = np.max(cls_feat, axis=-1)
    mask = max_logits >= logit_thres
    if not np.any(mask):
        return np.empty((0, 6 + mc_feat.shape[-1]), dtype=np.float32)

    grid_y, grid_x = grids(h, w)
    vx, vy = grid_x[mask], grid_y[mask]
    vb, vm = box_feat[mask], mc_feat[mask]
    vcls = cls_feat[mask]
    score = np.max(_sigmoid(vcls), axis=-1)
    cls_id = np.argmax(vcls, axis=-1)
    d = _dfl_distances(vb, bins)          # (N,4) 距离 l,t,r,b
    cx = vx.astype(np.float32) + 0.5
    cy = vy.astype(np.float32) + 0.5
    x1 = (cx - d[:, 0]) * stride
    y1 = (cy - d[:, 1]) * stride
    x2 = (cx + d[:, 2]) * stride
    y2 = (cy + d[:, 3]) * stride

    out = np.stack([x1, y1, x2, y2, score, cls_id], axis=-1)
    return np.concatenate([out, vm], axis=-1).astype(np.float32)


def _nms_xyxy(xyxy: np.ndarray, scores: np.ndarray, iou: float, max_det: int,
              class_ids: np.ndarray = None, cross_class: bool = True) -> np.ndarray:
    xywh = np.asarray(xyxy, dtype=np.float32).copy()
    xywh[:, 2:] -= xywh[:, :2]

    def nms_indices(boxes, box_scores):
        idxs = cv2.dnn.NMSBoxes(
            boxes.tolist(), box_scores.astype(np.float32).tolist(), 0.0, float(iou))
        return np.asarray(idxs).reshape(-1).astype(np.int64)

    if cross_class:
        return nms_indices(xywh, scores)[:max_det]
    if class_ids is None:
        raise ValueError("class_ids is required when cross_class=False")
    selected = []
    for class_id in np.unique(class_ids):
        cls_indices = np.flatnonzero(class_ids == class_id)
        local = nms_indices(xywh[cls_indices], scores[cls_indices])
        selected.extend(cls_indices[local].tolist())
    if not selected:
        return np.empty((0,), dtype=np.int64)
    keep = np.asarray(selected, dtype=np.int64)
    keep = keep[np.argsort(-scores[keep], kind="stable")]
    return keep[:max_det]


def encode_binary_mask(mask: np.ndarray) -> Dict:
    """Encode a 2D bool/integer 0/1 mask as C-order RLE, background run first."""
    mask = np.asarray(mask)
    if mask.ndim != 2 or any(d <= 0 for d in mask.shape):
        raise ValueError("mask must have two positive dimensions")
    if mask.dtype.kind not in "biu":
        raise ValueError("mask dtype must be bool or integer")
    if np.any((mask != 0) & (mask != 1)):
        raise ValueError("mask must contain only 0 and 1")
    flat = mask.ravel(order="C")
    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    counts = np.diff(np.concatenate(([0], changes, [flat.size]))).tolist()
    if flat[0]:
        counts.insert(0, 0)
    return {"size": [int(d) for d in mask.shape], "counts": counts}


def decode_binary_mask(rle: Dict) -> np.ndarray:
    """Validate and decode uncompressed C-order RLE to a 2D bool array.

    Dimensions/counts must be integers (not bool or floats). Validate the entire
    payload with Python integer arithmetic before allocating or casting counts.
    """
    if not isinstance(rle, dict):
        raise ValueError("RLE must be a dict")
    size, counts = rle.get("size"), rle.get("counts")
    if not isinstance(size, (list, tuple)) or len(size) != 2:
        raise ValueError("RLE size must be [height, width]")
    limit = np.iinfo(np.intp).max
    for d in size:
        if (not isinstance(d, Integral) or isinstance(d, (bool, np.bool_))
                or d <= 0 or d > limit):
            raise ValueError("RLE dimensions must be positive platform-sized integers")
    h, w = (int(d) for d in size)
    total = h * w
    if total > limit:
        raise ValueError("RLE size overflows platform index range")
    if not isinstance(counts, (list, tuple)) or not counts:
        raise ValueError("RLE counts must be a nonempty integer sequence")
    length = 0
    for count in counts:
        if (not isinstance(count, Integral) or isinstance(count, (bool, np.bool_))
                or count < 0 or count > total - length):
            raise ValueError("RLE count must be a nonnegative integer within size")
        length += int(count)
    if length != total:
        raise ValueError("RLE counts do not sum to height * width")
    flat = np.zeros(total, dtype=np.bool_)
    offset = 0
    for i, count in enumerate(counts):
        end = offset + int(count)
        if i % 2:
            flat[offset:end] = True
        offset = end
    return flat.reshape(h, w)


def _class_label_map(proto, coeffs, boxes_lb, class_ids, canvas, scores=None,
                     overlap_priority="order", mask_callback=None):
    """按实例合成类别标注图; order 后写覆盖, score 高分最后写入。"""
    priority = str(overlap_priority).strip().lower()
    if priority not in ("order", "score"):
        raise ValueError("overlap_priority must be 'order' or 'score'")
    label = np.zeros((canvas, canvas), dtype=np.uint8)
    if coeffs.size == 0 or proto.size == 0:
        if mask_callback is not None:
            for i in range(coeffs.shape[0]):
                mask_callback(i, np.zeros((canvas, canvas), dtype=np.bool_))
        return label
    c = proto.shape[0]
    n = coeffs.shape[0]
    mh, mw = proto.shape[1], proto.shape[2]
    masks = _sigmoid(coeffs @ proto.reshape(c, -1)).reshape(n, mh, mw)
    if priority == "score":
        if scores is None:
            raise ValueError("scores is required when overlap_priority='score'")
        write_order = np.argsort(scores, kind="stable")
    else:
        write_order = np.arange(n)
    for i in write_order:
        m = cv2.resize(masks[i], (canvas, canvas), interpolation=cv2.INTER_LINEAR)
        # boxes_lb 为 canvas 坐标系, 掩码已放大到 canvas, 同尺度裁剪
        x1, y1, x2, y2 = boxes_lb[i]
        x1i, y1i = max(0, int(x1)), max(0, int(y1))
        x2i, y2i = min(canvas, int(np.ceil(x2))), min(canvas, int(np.ceil(y2)))
        if x2i <= x1i or y2i <= y1i:
            if mask_callback is not None:
                mask_callback(i, np.zeros((canvas, canvas), dtype=np.bool_))
            continue
        binary = m > 0.5
        binary[:y1i, :] = False
        binary[y2i:, :] = False
        binary[:, :x1i] = False
        binary[:, x2i:] = False
        if mask_callback is not None:
            mask_callback(i, binary)
        label[binary] = np.uint8(int(class_ids[i]) + 1)
    return label


def decode_seg(
    outs: Dict[str, np.ndarray],
    seg_names: List[str],
    scales: Dict[str, float],
    card: Dict,
    out_hw: Tuple[int, int],
    geom: Tuple[float, int, int, int, int],
    conf: float = None,
    iou: float = None,
    cross_class_nms: bool = None,
    mask_overlap_priority: str = None,
    return_instances: bool = False,
) -> Dict:
    """纯 numpy 后处理(outs 为 run_raw 原始输出, 可在推理线程之外运行)。

    输出与 yolo26 decode_seg 同构: boxes_xyxy 原图坐标; label_map 为 out_hw
    尺寸的 class_id+1 标注图(0=背景); scores/class_ids 经 NMS。
    return_instances=True adds independent original-image C-order RLE masks,
    with detection_id=1..N in NMS order and area including zero for empty masks.
    """
    if cv2 is None:
        raise RuntimeError("opencv-python is required")
    conf = float(card["conf"] if conf is None else conf)
    iou = float(card["iou"] if iou is None else iou)
    cross_class_nms = (bool(card.get("cross_class_nms", True))
                       if cross_class_nms is None else bool(cross_class_nms))
    mask_overlap_priority = str(
        card.get("mask_overlap_priority", "order")
        if mask_overlap_priority is None else mask_overlap_priority)
    canvas = int(card["canvas"])
    bins = int(card["dfl_bins"])
    nm = int(card["mask_coef_dim"])
    gain, pad_l, pad_t, unpad_w, unpad_h = geom

    decoded = []
    for i, stride in enumerate(card["strides"]):
        base = i * 3
        cls_feat = _dequantize(outs[seg_names[base]], seg_names[base], scales)
        box_feat = _dequantize(outs[seg_names[base + 1]], seg_names[base + 1], scales)
        mc_feat = _dequantize(outs[seg_names[base + 2]], seg_names[base + 2], scales)
        decoded.append(_decode_layer(box_feat, cls_feat, mc_feat, stride, conf, bins))
    pred = np.concatenate(decoded, axis=0) if decoded else np.empty((0, 6 + nm))

    proto = _dequantize(outs[seg_names[-1]], seg_names[-1], scales)
    if proto.ndim == 4:
        proto = proto[0]
    if proto.ndim == 3 and proto.shape[-1] == nm:  # (mh, mw, 32) NHWC
        proto = np.ascontiguousarray(proto.transpose(2, 0, 1), dtype=np.float32)

    if pred.shape[0] == 0:
        boxes_lb = np.zeros((0, 4), np.float32)
        scores = np.zeros((0,), np.float32)
        class_ids = np.zeros((0,), np.int32)
        coeffs = np.zeros((0, nm), np.float32)
    else:
        boxes_lb = pred[:, :4]
        scores = pred[:, 4]
        class_ids = pred[:, 5].astype(np.int32)
        coeffs = pred[:, 6:]
        keep = _nms_xyxy(boxes_lb, scores, iou, int(card["max_det"]),
                         class_ids=class_ids, cross_class=cross_class_nms)
        boxes_lb, scores, class_ids, coeffs = (
            boxes_lb[keep], scores[keep], class_ids[keep], coeffs[keep])

    boxes_orig = scale_boxes_to_orig(boxes_lb, gain, pad_l, pad_t, out_hw)
    instances = [None] * len(scores) if return_instances else None

    def collect_instance(i, binary):
        mask = unletterbox(
            binary.astype(np.uint8), out_hw, pad_l, pad_t, unpad_w, unpad_h,
            cv2.INTER_NEAREST)
        instances[i] = {
            "detection_id": int(i) + 1,
            "class_id": int(class_ids[i]),
            "score": float(scores[i]),
            "box_xyxy": [float(v) for v in boxes_orig[i]],
            "mask_rle": encode_binary_mask(mask),
            "area": int(np.count_nonzero(mask)),
        }

    label_lb = _class_label_map(
        proto, coeffs, boxes_lb, class_ids, canvas, scores=scores,
        overlap_priority=mask_overlap_priority,
        mask_callback=collect_instance if return_instances else None)
    result = {
        "label_map": unletterbox(
            label_lb, out_hw, pad_l, pad_t, unpad_w, unpad_h, cv2.INTER_NEAREST
        ).astype(np.uint8),
        "boxes_xyxy": boxes_orig,
        "scores": scores,
        "class_ids": class_ids,
    }
    if return_instances:
        result["instances"] = instances
    return result


def infer_seg(runtime: CardRuntime, model_input: np.ndarray,
              out_hw: Tuple[int, int], geom, conf=None, iou=None,
              cross_class_nms=None, mask_overlap_priority=None,
              return_instances=False) -> Dict:
    """run_raw + decode_seg 同步包装(离线测试用); 在线节点请拆开并行。"""
    return decode_seg(
        runtime.run_raw(model_input), runtime.seg_output_names,
        runtime.output_scales, runtime.card, out_hw, geom, conf, iou,
        cross_class_nms=cross_class_nms,
        mask_overlap_priority=mask_overlap_priority,
        return_instances=return_instances)


# ------------------------------------------------------------- 3D extraction

# 深度有效下限(近端噪声)
MIN_DEPTH_M = 0.05


def extract_objects3d(
    depth: np.ndarray,
    label_map: np.ndarray,
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    fx: float, fy: float, cx: float, cy: float,
    class_names: Tuple[str, ...] = (),
    max_depth: float = 10.0,
    min_pixels: int = 30,
    inset: int = 2,
    max_pts: int = 4096,
) -> List[Dict]:
    """把 2D 检测提升为逐实例相机系 3D 簇(与 yolo26 obj3d 同构, 类别名外置)。

    先按 4096 上限均匀子采样掩码像素再 gather 深度, 全量 fancy-index 在 CPU
    争抢下 30ms+, 4096 点估计质心/百分位数足够且快一个数量级。
    """
    h, w = depth.shape
    objects: List[Dict] = []
    if boxes_xyxy is None or len(boxes_xyxy) == 0:
        return objects
    for box, score, cls in zip(boxes_xyxy, scores, class_ids):
        x1 = int(max(0, int(box[0]) + inset))
        y1 = int(max(0, int(box[1]) + inset))
        x2 = int(min(w, int(np.ceil(box[2])) - inset))
        y2 = int(min(h, int(np.ceil(box[3])) - inset))
        if x2 <= x1 or y2 <= y1:
            continue
        region = label_map[y1:y2, x1:x2]
        ys, xs = np.nonzero(region == np.uint8(int(cls) + 1))
        n = int(ys.size)
        name = (class_names[int(cls)] if 0 <= int(cls) < len(class_names)
                else str(int(cls)))
        rec = {
            "class_id": int(cls),
            "class_name": name,
            "score": float(score),
            "box_xyxy": [float(v) for v in box],
            "n_pixels": n,
        }
        if n == 0:
            rec.update(distance_m=None, centroid_xyz=None, size_xyz=None, low_pixels=True)
            objects.append(rec)
            continue
        if n > int(max_pts):
            sel = np.linspace(0, n - 1, int(max_pts)).astype(np.int64)
            ys = ys[sel]
            xs = xs[sel]
        gy = ys + y1
        gx = xs + x1
        z_all = depth[gy, gx].astype(np.float32)
        ok = np.isfinite(z_all) & (z_all > MIN_DEPTH_M) & (z_all < float(max_depth))
        if not ok.any():
            rec.update(distance_m=None, centroid_xyz=None, size_xyz=None, low_pixels=True)
            objects.append(rec)
            continue
        idx = np.flatnonzero(ok)
        z = z_all[idx]
        gx = gx[idx].astype(np.float32)
        gy = gy[idx].astype(np.float32)
        x = (gx - cx) * z / fx
        y = (gy - cy) * z / fy
        pts = np.stack([x, y, z], axis=1)
        centroid = pts.mean(axis=0)
        lo, hi = np.percentile(pts, 5, axis=0), np.percentile(pts, 95, axis=0)
        size = np.maximum(hi - lo, 0.0)
        rec.update(
            distance_m=float(np.median(z)),
            centroid_xyz=[float(v) for v in centroid],
            size_xyz=[float(v) for v in size],
            low_pixels=n < int(min_pixels),
        )
        objects.append(rec)
    return objects


# -------------------------------------------------------------------- render

_PALETTE = np.array(
    [
        [0, 0, 0],
        [0, 0, 255],
        [0, 255, 0],
        [255, 0, 0],
        [0, 255, 255],
        [255, 0, 255],
        [255, 255, 0],
        [128, 0, 255],
        [0, 128, 255],
        [128, 255, 0],
        [255, 128, 0],
        [0, 64, 255],
        [64, 255, 0],
        [255, 64, 128],
        [128, 128, 255],
        [255, 128, 128],
    ],
    dtype=np.uint8,
)
# 256-entry LUT, cv2.LUT 比 fancy 索引快一个数量级
_LABEL_LUT = _PALETTE[np.arange(256) % len(_PALETTE)].reshape(256, 1, 3).copy()


def render_seg(rgb: np.ndarray, label_map: np.ndarray, boxes, scores, class_ids,
               class_names: Tuple[str, ...] = (), draw_boxes: bool = True) -> np.ndarray:
    """分割叠加可视化(与 yolo26 render_seg 同构, 类别名外置)。"""
    vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if label_map.shape[:2] != vis.shape[:2]:
        label_map = cv2.resize(label_map, (vis.shape[1], vis.shape[0]),
                               interpolation=cv2.INTER_NEAREST)
    mask = label_map > 0
    if mask.any():
        label3 = cv2.cvtColor(label_map, cv2.COLOR_GRAY2BGR)
        color_img = cv2.LUT(label3, _LABEL_LUT)
        blended = cv2.addWeighted(vis, 0.45, color_img, 0.55, 0)
        cv2.copyTo(blended, mask.astype(np.uint8), vis)
    if not draw_boxes:
        return vis
    for box, score, cls in zip(boxes, scores, class_ids):
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        name = (class_names[int(cls)] if 0 <= int(cls) < len(class_names)
                else str(int(cls)))
        cv2.putText(
            vis,
            f"{name} {score:.2f}",
            (x1, max(0, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
    return vis


# ---- 3D 线框/标注(与 yolo26 obj3d 同构, 供 seg_vis enable_3d 标注) ----

_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)
_CORNER_SIGNS = np.array(
    [
        [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
        [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
    ],
    dtype=np.float32,
)

_PALETTE_BGR = (
    (0, 255, 255), (0, 255, 0), (255, 0, 0), (0, 165, 255), (255, 0, 255),
    (255, 255, 0), (255, 128, 0), (0, 128, 255),
)


def class_color_bgr(class_id: int):
    return _PALETTE_BGR[int(class_id) % len(_PALETTE_BGR)]


def box_corners(rec: Dict) -> np.ndarray:
    c = np.asarray(rec["centroid_xyz"], dtype=np.float32)
    s = np.asarray(rec["size_xyz"], dtype=np.float32) * 0.5
    return c + _CORNER_SIGNS * s


def project_points(pts: np.ndarray, fx: float, fy: float, cx: float, cy: float):
    z = pts[:, 2]
    u = fx * pts[:, 0] / z + cx
    v = fy * pts[:, 1] / z + cy
    return np.stack([u, v], axis=1), z


def draw_box3d(vis_bgr, rec, fx, fy, cx, cy, color=(0, 255, 255), thickness=2):
    """3D 立方体线框投影(跳过相机后方角点)。"""
    corners = box_corners(rec)
    pts2d, z = project_points(corners, fx, fy, cx, cy)
    ok = z > MIN_DEPTH_M
    for a, b in _EDGES:
        if ok[a] and ok[b]:
            pa = tuple(int(v) for v in pts2d[a])
            pb = tuple(int(v) for v in pts2d[b])
            cv2.line(vis_bgr, pa, pb, color, thickness)
    return vis_bgr


def annotate_seg_vis(vis_bgr, objects, fx, fy, cx, cy) -> np.ndarray:
    """`class confidence` 标签锚在 3D 线框顶角(enable_3d 路径, 不画 2D 框)。"""
    for rec in objects:
        if rec.get("centroid_xyz") is None:
            continue
        pts2d, z = project_points(box_corners(rec), fx, fy, cx, cy)
        ok = z > MIN_DEPTH_M
        if not ok.any():
            continue
        v = pts2d[ok, 1]
        anchor = pts2d[ok][int(v.argmin())]
        color = class_color_bgr(rec["class_id"])
        cv2.putText(
            vis_bgr,
            f"{rec['class_name']} {rec['score']:.2f}",
            (int(anchor[0]), max(12, int(anchor[1]) - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    return vis_bgr
