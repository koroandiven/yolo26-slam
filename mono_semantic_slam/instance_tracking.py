"""CPU instance association and conservative object memory, without ROS or BPU.

``update`` returns JSON-safe dictionaries. Invalid inputs raise ValueError before
state changes; duplicate/late timestamps return accepted=False. Depth must be in
metres and have the exact source timestamp (the caller enforces synchronization).
Detection IDs identify this frame only. Track IDs survive short occlusions, and
landmark IDs belong to ObjectDatabase. Coarse mask centres are NEVER pose points.
"""
from __future__ import annotations

import copy
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np


def _integer(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _finite_array(value, shape, name):
    try:
        array = np.asarray(value, dtype=np.float64)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"invalid {name}") from exc
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite with shape {shape}")
    return array


def decode_mask_rle(rle, shape=None, max_pixels=16_777_216):
    """Decode uncompressed C-order, background-first RLE; never import seg_infer."""
    if not isinstance(rle, dict) or set(rle) != {"size", "counts"}:
        raise ValueError("mask_rle requires size and counts")
    size, counts = rle["size"], rle["counts"]
    if not isinstance(size, (list, tuple)) or len(size) != 2:
        raise ValueError("invalid RLE size")
    h, w = (_integer(v, "RLE dimension", 1) for v in size)
    if h * w > max_pixels or (shape is not None and (h, w) != tuple(shape)):
        raise ValueError("RLE shape mismatch or size limit")
    if not isinstance(counts, (list, tuple)) or not counts or len(counts) > h * w + 1:
        raise ValueError("invalid RLE counts")
    runs = [_integer(v, "RLE count") for v in counts]
    if sum(runs) != h * w:
        raise ValueError("RLE counts do not fill the mask")
    mask = np.zeros(h * w, dtype=np.uint8)
    start = 0
    for i, run in enumerate(runs):
        end = start + run
        if i % 2:
            mask[start:end] = 1
        start = end
    return mask.reshape(h, w).astype(bool)


@dataclass(frozen=True)
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float

    def __post_init__(self):
        values = _finite_array((self.fx, self.fy, self.cx, self.cy), (4,), "K")
        if min(values[:2]) < 1e-6 or np.max(np.abs(values)) > 1e9:
            raise ValueError("intrinsics exceed numerical limits")


@dataclass(frozen=True)
class InstanceTrackerConfig:
    ttl_ns: int = 2_000_000_000
    max_tracks: int = 128
    max_instances: int = 256
    max_pixels: int = 16_777_216
    gallery_size: int = 4
    erosion_iterations: int = 1
    min_mask_pixels: int = 9
    orb_features: int = 64
    use_orb: bool = True
    min_iou: float = 0.05
    max_center_displacement: float = 1.0
    max_color_distance: float = 0.55
    max_descriptor_distance: float = 0.40
    max_depth_ratio: float = 2.0
    ambiguity_margin: float = 0.08
    min_depth_m: float = 0.1
    max_depth_m: float = 30.0

    def __post_init__(self):
        for name in ("ttl_ns", "max_tracks", "max_instances", "max_pixels",
                     "gallery_size", "min_mask_pixels", "orb_features"):
            _integer(getattr(self, name), name, 1)
        _integer(self.erosion_iterations, "erosion_iterations")
        for name in ("min_iou", "max_center_displacement", "max_color_distance",
                     "max_descriptor_distance", "max_depth_ratio", "ambiguity_margin",
                     "min_depth_m", "max_depth_m"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"invalid {name}")
        if not isinstance(self.use_orb, bool):
            raise ValueError("use_orb must be boolean")
        if self.min_depth_m <= 0 or self.max_depth_m <= self.min_depth_m or self.max_depth_m > 1e6 or self.max_depth_ratio < 1:
            raise ValueError("invalid depth limits")
        if max(self.min_iou, self.max_color_distance, self.max_descriptor_distance) > 1:
            raise ValueError("distance/IoU limits must be <= 1")


def _config(cls, cfg):
    if cfg is None:
        return cls()
    if isinstance(cfg, cls):
        return cfg
    if not isinstance(cfg, dict):
        raise ValueError(f"cfg must be a dict or {cls.__name__}")
    try:
        return cls(**cfg)
    except TypeError as exc:
        raise ValueError(f"invalid {cls.__name__} keys") from exc


def _histogram(value):
    array = _finite_array(value, (192,), "color_hist")
    if np.any(array < 0) or not np.isclose(array.sum(), 1.0, atol=1e-5):
        raise ValueError("color_hist must be a normalized nonnegative histogram")
    return array


def _iou_center(a, b):
    a, b = np.asarray(a), np.asarray(b)
    overlap = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    inter = float(np.prod(overlap))
    area_a, area_b = float(np.prod(a[2:] - a[:2])), float(np.prod(b[2:] - b[:2]))
    iou = inter / max(area_a + area_b - inter, 1e-12)
    scale = max(math.sqrt(area_a), math.sqrt(area_b), 1.0)
    displacement = float(np.linalg.norm((a[:2] + a[2:] - b[:2] - b[2:]) * 0.5)) / scale
    return iou, displacement


class InstanceTracker:
    """Association only: no static inference and no world-position measurements.

    Observations include the input mask, confidence, match_reason, compact
    appearance (192-bin HSV histogram and ORB count), and optional coarse camera
    geometry. Ambiguous observations have track_id=None; they neither create a
    replacement identity nor update a gallery. ``candidates`` explains every
    same-class pair, including failed gates and both ambiguity margins.
    """

    def __init__(self, cfg=None, K=None):
        self.cfg = _config(InstanceTrackerConfig, cfg)
        if K is None:
            raise ValueError("K is required")
        if isinstance(K, CameraIntrinsics):
            self.K = K
        elif all(hasattr(K, key) for key in ("fx", "fy", "cx", "cy")):
            self.K = CameraIntrinsics(K.fx, K.fy, K.cx, K.cy)
        else:
            values = _finite_array(K, (4,), "K")
            self.K = CameraIntrinsics(*values)
        self.tracks = {}
        self.last_stamp_ns = None
        self.submap_id = None
        self.next_track_id = 1
        self._orb = cv2.ORB_create(nfeatures=self.cfg.orb_features) if self.cfg.use_orb else None

    def _feature(self, instance, rgb, hsv, gray, depth):
        if not isinstance(instance, dict):
            raise ValueError("instance must be a dict")
        detection_id = _integer(instance.get("detection_id"), "detection_id")
        class_id = _integer(instance.get("class_id"), "class_id")
        score = instance.get("score")
        if isinstance(score, bool) or not isinstance(score, (int, float, np.number)) or not np.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("score must be finite and in [0,1]")
        box = _finite_array(instance.get("box_xyxy"), (4,), "box_xyxy")
        h, w = rgb.shape[:2]
        if np.any(box[:2] < 0) or box[2] > w or box[3] > h or np.any(box[2:] < box[:2]):
            raise ValueError("box_xyxy must be ordered and within the image")
        mask = decode_mask_rle(instance.get("mask_rle"), (h, w), self.cfg.max_pixels)
        interior = mask.astype(np.uint8)
        if self.cfg.erosion_iterations:
            interior = cv2.erode(interior, np.ones((3, 3), np.uint8),
                                 iterations=self.cfg.erosion_iterations,
                                 borderType=cv2.BORDER_CONSTANT, borderValue=0)
        observation = {
            "detection_id": detection_id, "class_id": class_id,
            "score": float(score), "confidence": float(score), "box_xyxy": box.tolist(),
            "mask_rle": {"size": [h, w], "counts": [int(n) for n in instance["mask_rle"]["counts"]]},
            "track_id": None, "landmark_id": None, "motion_state": "unknown",
            "geometry_verified": False, "match_reason": "insufficient_mask_interior",
            "appearance": None, "geometry": None,
        }
        if np.any(box[2:] == box[:2]):
            observation["match_reason"] = "empty_box"
            return observation, None
        if int(interior.sum()) < self.cfg.min_mask_pixels:
            return observation, None
        hist = cv2.calcHist([hsv], [0, 1, 2], interior, [12, 4, 4],
                            [0, 180, 0, 256, 0, 256]).ravel().astype(np.float64)
        hist /= hist.sum()
        descriptors = None
        if self._orb is not None:
            _, descriptors = self._orb.detectAndCompute(gray, interior * 255)
        geometry = None
        if depth is not None:
            valid = (interior != 0) & np.isfinite(depth) & (depth >= self.cfg.min_depth_m) & (depth <= self.cfg.max_depth_m)
            v, u = np.nonzero(valid)
            if len(u) >= self.cfg.min_mask_pixels:
                # Bound work and retain coverage, rather than allocating all XYZ pixels.
                take = np.linspace(0, len(u) - 1, min(len(u), 4096), dtype=int)
                u, v = u[take], v[take]
                z = depth[v, u].astype(np.float64)
                xyz = np.column_stack(((u - self.K.cx) * z / self.K.fx,
                                       (v - self.K.cy) * z / self.K.fy, z))
                geometry = {"center_cam": np.median(xyz, axis=0).tolist(),
                            "median_depth_m": float(np.median(z)),
                            "median_range_m": float(np.median(np.linalg.norm(xyz, axis=1))),
                            "size_cam_m": (np.percentile(xyz, 90, axis=0) - np.percentile(xyz, 10, axis=0)).tolist(),
                            "depth_samples": len(u), "use": "coarse_only_not_pose"}
        observation["geometry"] = geometry
        observation["appearance"] = {"color_hist": hist.tolist(),
                                      "orb_count": 0 if descriptors is None else len(descriptors)}
        return observation, {"hist": hist, "descriptors": descriptors}

    def _pair(self, observation, feature, track, stamp_ns):
        iou, center = _iou_center(observation["box_xyxy"], track["box_xyxy"])
        diagnostic = {"detection_id": observation["detection_id"], "track_id": track["track_id"],
                      "iou": iou, "center_displacement": center,
                      "elapsed_ns": stamp_ns - track["last_stamp_ns"], "eligible": False}
        if iou < self.cfg.min_iou and center > self.cfg.max_center_displacement:
            diagnostic["reason"] = "spatial_gate"
            return diagnostic
        depth_ratio = None
        if observation["geometry"] is not None and track["geometry"] is not None:
            a = observation["geometry"]["median_range_m"]
            b = track["geometry"]["median_range_m"]
            depth_ratio = max(a, b) / min(a, b)
            if depth_ratio > self.cfg.max_depth_ratio:
                diagnostic.update(reason="depth_gate", depth_ratio=depth_ratio)
                return diagnostic
        alternatives = []
        for view in track["gallery"]:
            distance = math.sqrt(max(0.0, 1.0 - float(np.sqrt(feature["hist"] * view["hist"]).sum())))
            descriptor_distance = None
            a, b = feature["descriptors"], view["descriptors"]
            if a is not None and b is not None and min(len(a), len(b)) >= 4:
                matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(a, b)
                if len(matches) >= 4:
                    descriptor_distance = float(np.median([m.distance for m in matches])) / 256.0
            if distance <= self.cfg.max_color_distance and (descriptor_distance is None or descriptor_distance <= self.cfg.max_descriptor_distance):
                cost = 0.65 * distance + 0.25 * min(center, 2.0) / 2.0 + 0.10 * (1 - iou)
                if descriptor_distance is not None:
                    cost += 0.15 * descriptor_distance
                alternatives.append((cost, distance, descriptor_distance))
        if not alternatives:
            diagnostic["reason"] = "appearance_gate"
            return diagnostic
        cost, color, descriptor = min(alternatives, key=lambda item: item[0])
        diagnostic.update(eligible=True, reason="candidate", cost=cost,
                          color_distance=color, descriptor_distance=descriptor, depth_ratio=depth_ratio)
        return diagnostic

    def _summary(self):
        return [{key: copy.deepcopy(track[key]) for key in
                 ("track_id", "class_id", "submap_id", "first_stamp_ns", "last_stamp_ns",
                  "box_xyxy", "geometry", "hits", "motion_state")}
                | {"landmark_id": None, "gallery_size": len(track["gallery"])}
                for track in self.tracks.values()]

    def update(self, stamp_ns, rgb, depth, instances, submap_id=0):
        stamp_ns = _integer(stamp_ns, "stamp_ns")
        submap_id = _integer(submap_id, "submap_id")
        if self.last_stamp_ns is not None and stamp_ns <= self.last_stamp_ns:
            return {"accepted": False, "reason": "non_monotonic_stamp", "stamp_ns": stamp_ns,
                    "submap_id": self.submap_id, "observations": [], "tracks": self._summary(),
                    "candidates": [], "rejected": []}
        if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1 or rgb.shape[0] * rgb.shape[1] > self.cfg.max_pixels:
            raise ValueError("rgb must be uint8 HxWx3 RGB within max_pixels")
        if depth is not None and (not isinstance(depth, np.ndarray) or depth.shape != rgb.shape[:2] or not np.issubdtype(depth.dtype, np.floating)):
            raise ValueError("depth must be floating HxW metres matching rgb")
        if not isinstance(instances, list) or len(instances) > self.cfg.max_instances:
            raise ValueError("instances must be a bounded list")
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        prepared = [self._feature(item, rgb, hsv, gray, depth) for item in instances]
        ids = [observation["detection_id"] for observation, _ in prepared]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate detection_id in frame")
        # Validation and feature extraction above are transactional with respect to tracks.
        epoch_changed = self.submap_id is not None and self.submap_id != submap_id
        active = {} if epoch_changed else {
            tid: track for tid, track in self.tracks.items()
            if stamp_ns - track["last_stamp_ns"] <= self.cfg.ttl_ns}
        diagnostics = []
        for observation, feature in prepared:
            if feature is None:
                continue
            for track in active.values():
                if track["class_id"] == observation["class_id"]:
                    diagnostics.append(self._pair(observation, feature, track, stamp_ns))
        eligible = [pair for pair in diagnostics if pair["eligible"]]
        rows, columns = {}, {}
        for pair in eligible:
            rows.setdefault(pair["detection_id"], []).append(pair)
            columns.setdefault(pair["track_id"], []).append(pair)
        for group in list(rows.values()) + list(columns.values()):
            group.sort(key=lambda pair: (pair["cost"], pair["track_id"], pair["detection_id"]))
        matches = {}
        for detection_id, row in rows.items():
            best = row[0]
            column = columns[best["track_id"]]
            row_margin = row[1]["cost"] - best["cost"] if len(row) > 1 else None
            column_margin = column[1]["cost"] - column[0]["cost"] if len(column) > 1 else None
            best.update(detection_margin=row_margin, track_margin=column_margin)
            clear = column[0] is best and all(margin is None or margin > self.cfg.ambiguity_margin for margin in (row_margin, column_margin))
            best["reason"] = "matched" if clear else "ambiguous"
            if clear:
                matches[detection_id] = best["track_id"]
        self.tracks = active
        self.submap_id, self.last_stamp_ns = submap_id, stamp_ns
        rejected = []
        for observation, feature in prepared:
            detection_id = observation["detection_id"]
            track_id = matches.get(detection_id)
            if feature is None:
                pass
            elif track_id is None and detection_id in rows:
                observation["match_reason"] = "ambiguous"
            elif track_id is None and len(self.tracks) >= self.cfg.max_tracks:
                observation["match_reason"] = "capacity"
            else:
                if track_id is None:
                    track_id = self.next_track_id
                    self.next_track_id += 1
                    self.tracks[track_id] = {"track_id": track_id, "class_id": observation["class_id"],
                                             "submap_id": submap_id, "first_stamp_ns": stamp_ns,
                                             "hits": 0, "gallery": [], "motion_state": "unknown"}
                    observation["match_reason"] = "new"
                else:
                    observation["match_reason"] = "matched"
                track = self.tracks[track_id]
                observation["track_id"] = track_id
                track.update(last_stamp_ns=stamp_ns, box_xyxy=observation["box_xyxy"][:],
                             geometry=copy.deepcopy(observation["geometry"]), hits=track["hits"] + 1)
                track["gallery"].append(feature)
                del track["gallery"][:-self.cfg.gallery_size]
            if observation["track_id"] is None:
                rejected.append({"detection_id": detection_id, "reason": observation["match_reason"]})
            observation.update(stamp_ns=stamp_ns, submap_id=submap_id)
        return {"accepted": True, "reason": "epoch_changed" if epoch_changed else "updated",
                "stamp_ns": stamp_ns, "submap_id": submap_id, "observations": [o for o, _ in prepared],
                "tracks": self._summary(), "candidates": diagnostics, "rejected": rejected}


@dataclass(frozen=True)
class ObjectDatabaseConfig:
    max_landmarks: int = 512
    gallery_size: int = 4
    max_evidence: int = 32
    min_keyframes: int = 3
    min_baseline_m: float = 0.15
    max_center_covariance_m2: float = 0.04
    max_center_residual_m: float = 0.75
    dynamic_class_ids: tuple = (0,)

    def __post_init__(self):
        for name in ("max_landmarks", "gallery_size", "max_evidence", "min_keyframes"):
            _integer(getattr(self, name), name, 1)
        if self.min_keyframes < 3 or self.max_evidence < self.min_keyframes:
            raise ValueError("at least three distinct evidence keyframes are required")
        for name in ("min_baseline_m", "max_center_covariance_m2", "max_center_residual_m"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"invalid {name}")
        if self.min_baseline_m < 0.15:
            raise ValueError("min_baseline_m must be >= 0.15")
        if not isinstance(self.dynamic_class_ids, (list, tuple)):
            raise ValueError("dynamic_class_ids must be a sequence")
        for value in self.dynamic_class_ids:
            _integer(value, "dynamic_class_id")
        if 0 not in self.dynamic_class_ids:
            raise ValueError("COCO person class 0 must remain dynamic")


class ObjectDatabase:
    """Bounded per-submap object memory; appearance never merges landmarks.

    update(observations, stamp_ns, submap_id, keyframe_id, T_odom_cam, trusted)
    returns assignments of temporal track_id to database landmark_id. Only
    trusted distinct keyframes contribute world centres or gallery entries.
    Three keyframes, camera baseline and low centre covariance allow the label
    static_candidate, which is NOT evidence of static motion. Confirmation also
    requires explicit geometry_verified=True from independent rigid tests on
    three trusted keyframes. Dynamic/person objects cannot confirm; observed
    motion revokes confirmation permanently. No returned centre is a pose factor.
    """

    SCHEMA_VERSION = 1

    def __init__(self, cfg=None):
        self.cfg = _config(ObjectDatabaseConfig, cfg)
        self.landmarks = {}
        self.next_landmark_id = 1
        self.last_stamp_ns = None

    def _state(self, landmark):
        evidence = landmark["evidence"]
        if landmark["dynamic"]:
            return "dynamic", 0.0, None
        if len(evidence) < 2:
            return "candidate", 0.0, None
        positions = np.asarray([item["camera_world"] for item in evidence])
        baseline = float(np.max(np.linalg.norm(positions[:, None] - positions[None, :], axis=2)))
        centers = np.asarray([item["center_world"] for item in evidence])
        covariance = float(np.linalg.eigvalsh(np.cov(centers, rowvar=False)).max())
        enough = len(evidence) >= self.cfg.min_keyframes and baseline >= self.cfg.min_baseline_m and covariance <= self.cfg.max_center_covariance_m2
        verified = [item for item in evidence if item["geometry_verified"]]
        verified_enough = False
        if len(verified) >= self.cfg.min_keyframes:
            cameras = np.asarray([item["camera_world"] for item in verified])
            verified_enough = float(np.max(np.linalg.norm(cameras[:, None] - cameras[None, :], axis=2))) >= self.cfg.min_baseline_m
        state = "confirmed" if enough and verified_enough else "static_candidate" if enough else "candidate"
        return state, baseline, covariance

    def _summary(self):
        result = []
        for landmark in self.landmarks.values():
            evidence = landmark["evidence"]
            state, baseline, covariance = self._state(landmark)
            result.append({key: copy.deepcopy(landmark[key]) for key in
                           ("landmark_id", "submap_id", "track_id", "class_id", "last_stamp_ns")}
                          | {"state": state, "motion_state": "dynamic" if landmark["dynamic"] else "unknown",
                             "trusted_keyframes": [e["keyframe_id"] for e in evidence],
                             "geometry_verified_keyframes": [e["keyframe_id"] for e in evidence if e["geometry_verified"]],
                             "center_world": np.mean([e["center_world"] for e in evidence], axis=0).tolist() if evidence else None,
                             "baseline_m": baseline, "center_covariance_max_m2": covariance,
                             "gallery_size": len(landmark["gallery"]), "use": "database_only_not_pose"})
        return result

    def query(self, observations, submap_id, top_k=3):
        """Return appearance proposals, never confirmed identities or assignments.

        Each landmark uses its closest gallery histogram (Hellinger distance).
        Ambiguity uses the best two landmarks before top_k truncation, with a
        0.08 minimum margin. A caller must independently verify geometry before
        connecting any proposed identity. This method does not access world
        geometry, modify observations, or mutate database state.
        """
        submap_id = _integer(submap_id, "submap_id")
        top_k = _integer(top_k, "top_k", 1)
        if top_k > 10:
            raise ValueError("top_k must be <= 10")
        if not isinstance(observations, list) or len(observations) > self.cfg.max_landmarks:
            raise ValueError("observations must be a bounded list")
        proposals = []
        for observation in observations:
            if not isinstance(observation, dict):
                raise ValueError("observation must be a dict")
            detection_id = observation.get("detection_id")
            if detection_id is not None:
                detection_id = _integer(detection_id, "detection_id")
            track_id = observation.get("track_id")
            if track_id is not None:
                track_id = _integer(track_id, "track_id", 1)
            class_id = _integer(observation.get("class_id"), "class_id")
            if "submap_id" in observation and _integer(observation["submap_id"], "observation submap_id") != submap_id:
                raise ValueError("observation submap mismatch")
            appearance = observation.get("appearance")
            if appearance is not None and not isinstance(appearance, dict):
                raise ValueError("appearance must be a dict or None")
            histogram = None if appearance is None else appearance.get("color_hist")
            candidates = []
            if histogram is not None:
                histogram = _histogram(histogram)
                root = np.sqrt(histogram / histogram.sum())
                for landmark in self.landmarks.values():
                    if landmark["submap_id"] != submap_id or landmark["class_id"] != class_id or not landmark["gallery"]:
                        continue
                    distance = min(float(np.linalg.norm(root - np.sqrt(
                        np.asarray(hist, dtype=np.float64) / np.sum(hist))) / math.sqrt(2.0))
                                   for hist in landmark["gallery"])
                    candidates.append({"landmark_id": landmark["landmark_id"],
                                       "appearance_distance": distance,
                                       "same_track": track_id is not None and track_id == landmark["track_id"]})
                candidates.sort(key=lambda item: (item["appearance_distance"], item["landmark_id"]))
            ambiguous = len(candidates) > 1 and candidates[1]["appearance_distance"] - candidates[0]["appearance_distance"] <= 0.08
            proposals.append({"detection_id": detection_id, "track_id": track_id,
                              "candidates": candidates[:top_k], "ambiguous": ambiguous,
                              "action": "proposal_only", "candidate_is_confirmed_id": False,
                              "geometry_verification_required": True})
        return proposals

    def update(self, observations, stamp_ns, submap_id, keyframe_id, T_odom_cam, trusted):
        stamp_ns = _integer(stamp_ns, "stamp_ns")
        submap_id = _integer(submap_id, "submap_id")
        keyframe_id = _integer(keyframe_id, "keyframe_id")
        if not isinstance(trusted, bool):
            raise ValueError("trusted must be boolean")
        if self.last_stamp_ns is not None and stamp_ns <= self.last_stamp_ns:
            return {"accepted": False, "reason": "non_monotonic_stamp", "assignments": [], "landmarks": self._summary()}
        if not isinstance(observations, list) or len(observations) > self.cfg.max_landmarks:
            raise ValueError("observations must be a bounded list")
        pose = None
        if trusted:
            pose = _finite_array(T_odom_cam, (4, 4), "T_odom_cam")
            rotation = pose[:3, :3]
            if not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-6) or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5):
                raise ValueError("T_odom_cam must be a rigid SE(3) transform")
            if np.max(np.abs(pose[:3, 3])) > 1e9:
                raise ValueError("pose translation exceeds numerical limits")
        prepared, seen = [], set()
        for observation in observations:
            if not isinstance(observation, dict):
                raise ValueError("observation must be a dict")
            if observation.get("track_id") is None:
                continue
            track_id = _integer(observation.get("track_id"), "track_id", 1)
            class_id = _integer(observation.get("class_id"), "class_id")
            if track_id in seen:
                raise ValueError("duplicate track_id")
            seen.add(track_id)
            if "submap_id" in observation and _integer(observation["submap_id"], "observation submap_id") != submap_id:
                raise ValueError("observation submap mismatch")
            if "stamp_ns" in observation and _integer(observation["stamp_ns"], "observation stamp_ns") != stamp_ns:
                raise ValueError("observation source timestamp mismatch")
            verified = observation.get("geometry_verified", False)
            if not isinstance(verified, bool):
                raise ValueError("geometry_verified must be boolean")
            motion = observation.get("motion_state", "unknown")
            if motion not in ("unknown", "dynamic", "static_candidate", "static"):
                raise ValueError("invalid motion_state")
            geometry = observation.get("geometry")
            center = None
            if geometry is not None:
                if not isinstance(geometry, dict):
                    raise ValueError("geometry must be a dict or None")
                center = _finite_array(geometry.get("center_cam"), (3,), "center_cam")
                if center[2] <= 0 or np.max(np.abs(center)) > 1e9:
                    raise ValueError("center_cam must be in front of camera within numerical limits")
            appearance = observation.get("appearance")
            hist = None
            if appearance is not None:
                if not isinstance(appearance, dict):
                    raise ValueError("appearance must be a dict or None")
                hist = _histogram(appearance.get("color_hist")).tolist()
            prepared.append((track_id, class_id, verified, motion, center, hist))
        # Work on a copy so a class conflict cannot partially commit a frame.
        updated = copy.deepcopy(self.landmarks)
        next_id, assignments, rejected = self.next_landmark_id, [], []
        by_track = {(item["submap_id"], item["track_id"]): item for item in updated.values()}
        for track_id, class_id, verified, motion, center, hist in prepared:
            landmark = by_track.get((submap_id, track_id))
            if landmark is not None and landmark["class_id"] != class_id:
                raise ValueError("class changed for a database track")
            if not trusted:
                if landmark is not None:
                    assignments.append({"track_id": track_id, "landmark_id": landmark["landmark_id"]})
                continue
            if landmark is None:
                if len(updated) >= self.cfg.max_landmarks:
                    rejected.append({"track_id": track_id, "reason": "capacity"})
                    continue
                landmark = {"landmark_id": next_id, "submap_id": submap_id, "track_id": track_id,
                            "class_id": class_id, "last_stamp_ns": stamp_ns, "dynamic": False,
                            "last_keyframe_id": None, "evidence": [], "gallery": []}
                updated[next_id] = landmark
                by_track[submap_id, track_id] = landmark
                next_id += 1
            assignments.append({"track_id": track_id, "landmark_id": landmark["landmark_id"]})
            if landmark["last_keyframe_id"] is not None and keyframe_id <= landmark["last_keyframe_id"]:
                rejected.append({"track_id": track_id, "reason": "duplicate_or_old_keyframe"})
                continue
            landmark["last_keyframe_id"] = keyframe_id
            landmark["last_stamp_ns"] = stamp_ns
            landmark["dynamic"] |= class_id in self.cfg.dynamic_class_ids or motion == "dynamic"
            if center is not None:
                world = pose[:3, :3] @ center + pose[:3, 3]
                old_centers = [item["center_world"] for item in landmark["evidence"]]
                if old_centers and np.linalg.norm(world - np.median(old_centers, axis=0)) > self.cfg.max_center_residual_m:
                    landmark["dynamic"] = True
                landmark["evidence"].append({"keyframe_id": keyframe_id, "stamp_ns": stamp_ns,
                                             "center_world": world.tolist(), "camera_world": pose[:3, 3].tolist(),
                                             "geometry_verified": verified})
                del landmark["evidence"][:-self.cfg.max_evidence]
            if hist is not None:
                landmark["gallery"].append(hist)
                del landmark["gallery"][:-self.cfg.gallery_size]
        self.landmarks, self.next_landmark_id, self.last_stamp_ns = updated, next_id, stamp_ns
        return {"accepted": True, "reason": "updated" if trusted else "untrusted_no_write",
                "assignments": assignments, "rejected": rejected, "landmarks": self._summary()}

    def to_dict(self):
        """Detached JSON-safe schema-v1 snapshot, including derived summaries.

        ``landmarks`` contains bounded evidence for save/load; ``summaries`` is
        the public compact view, with state, coarse world centre and KF counts.
        Loaded states are always recomputed from evidence, never from summaries.
        """
        return {"schema_version": self.SCHEMA_VERSION, "config": asdict(self.cfg),
                "last_stamp_ns": self.last_stamp_ns, "next_landmark_id": self.next_landmark_id,
                "landmarks": copy.deepcopy(list(self.landmarks.values())),
                "summaries": self._summary()}

    def save(self, path):
        """Atomically replace a JSON snapshot in an existing directory."""
        path = Path(path)
        payload = self.to_dict()
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                             prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
                temporary = stream.name
                json.dump(payload, stream, allow_nan=False, separators=(",", ":"))
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            if temporary is not None and os.path.exists(temporary):
                os.unlink(temporary)

    @classmethod
    def load(cls, path, cfg=None):
        """Validate schema and all evidence before exposing loaded state."""
        path = Path(path)
        if path.stat().st_size > 64 * 1024 * 1024:
            raise ValueError("database file exceeds size limit")
        def unique_object(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError("duplicate JSON key")
                result[key] = value
            return result
        with path.open(encoding="utf-8") as stream:
            payload = json.load(stream, object_pairs_hook=unique_object)
        if not isinstance(payload, dict) or set(payload) != {"schema_version", "config", "last_stamp_ns", "next_landmark_id", "landmarks", "summaries"}:
            raise ValueError("invalid database schema")
        if _integer(payload["schema_version"], "schema_version", 1) != cls.SCHEMA_VERSION:
            raise ValueError("unsupported schema_version")
        stored_cfg = _config(ObjectDatabaseConfig, payload["config"])
        database = cls(stored_cfg if cfg is None else cfg)
        database.last_stamp_ns = None if payload["last_stamp_ns"] is None else _integer(payload["last_stamp_ns"], "last_stamp_ns")
        database.next_landmark_id = _integer(payload["next_landmark_id"], "next_landmark_id", 1)
        items = payload["landmarks"]
        if not isinstance(items, list) or len(items) > database.cfg.max_landmarks:
            raise ValueError("too many landmarks")
        keys, identities = set(), set()
        expected = {"landmark_id", "submap_id", "track_id", "class_id", "last_stamp_ns", "dynamic", "last_keyframe_id", "evidence", "gallery"}
        for item in items:
            if not isinstance(item, dict) or set(item) != expected:
                raise ValueError("invalid landmark schema")
            for name in ("landmark_id", "track_id"):
                _integer(item[name], name, 1)
            for name in ("submap_id", "class_id", "last_stamp_ns"):
                _integer(item[name], name)
            identity = (item["submap_id"], item["track_id"])
            if item["landmark_id"] in keys or identity in identities or item["landmark_id"] >= database.next_landmark_id:
                raise ValueError("duplicate landmark or invalid next ID")
            keys.add(item["landmark_id"])
            identities.add(identity)
            if database.last_stamp_ns is None or item["last_stamp_ns"] > database.last_stamp_ns:
                raise ValueError("invalid landmark timestamp")
            if not isinstance(item["dynamic"], bool) or (item["class_id"] in database.cfg.dynamic_class_ids and not item["dynamic"]):
                raise ValueError("invalid dynamic flag")
            last_kf = _integer(item["last_keyframe_id"], "last_keyframe_id")
            evidence = item["evidence"]
            if not isinstance(evidence, list) or len(evidence) > database.cfg.max_evidence:
                raise ValueError("too much evidence")
            previous_kf, previous_stamp = -1, -1
            for entry in evidence:
                if not isinstance(entry, dict) or set(entry) != {"keyframe_id", "stamp_ns", "center_world", "camera_world", "geometry_verified"}:
                    raise ValueError("invalid evidence schema")
                kf, stamp = _integer(entry["keyframe_id"], "keyframe_id"), _integer(entry["stamp_ns"], "stamp_ns")
                if not previous_kf < kf <= last_kf or not previous_stamp < stamp <= item["last_stamp_ns"] or not isinstance(entry["geometry_verified"], bool):
                    raise ValueError("invalid or duplicated keyframe evidence")
                previous_kf, previous_stamp = kf, stamp
                for name in ("center_world", "camera_world"):
                    if np.max(np.abs(_finite_array(entry[name], (3,), name))) > 4e9:
                        raise ValueError("world geometry exceeds numerical limits")
            gallery = item["gallery"]
            if not isinstance(gallery, list) or len(gallery) > database.cfg.gallery_size:
                raise ValueError("too many gallery entries")
            for hist in gallery:
                _histogram(hist)
            database.landmarks[item["landmark_id"]] = item
        if not isinstance(payload["summaries"], list):
            raise ValueError("summaries must be a list")
        # Summary data has no authority; configuration overrides may change it.
        json.dumps(payload["summaries"], allow_nan=False)
        return database
