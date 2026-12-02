"""Adjacent-frame instance feature motion, for prediction/diagnostics only.

The caller selects static-candidate classes and supplies persistent track IDs,
aligned optical-axis metric depth, and rectified RGB images. No map, pose history,
ROS, GT, or learned model is consulted or modified. Even agreeing objects and
background can move together: this estimator cannot certify a static world or
grant map write permission. T_previous_current maps current camera points into the
previous camera frame; optional gyro_rotation uses the same rotation direction
and must cover exactly the returned source timestamps.

Every well-formed, time-admissible frame becomes the next source, including poor
frames. Duplicate/backward timestamps and long gaps leave the source untouched.
Call reset() after a long gap; changing submap_id starts a fresh epoch. Track IDs
must be unique within an epoch. Instances with overlapping masks contribute only
pixels with unique ownership, so one feature cannot support multiple tracks.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class _Frame:
    stamp_ns: int
    submap_id: int
    shape: tuple
    depth: np.ndarray
    features: dict


class InstanceMotionEstimator:
    """Pure visual metric motion; cfg is a mapping with the defaults below.

    min_matches/min_inliers >= 12, min_tracks >= 2 and min_track_inliers >= 6
    are safety floors. Opt-in mixed support needs at least one real track plus
    background with >=20 inliers, >=0.6 ratio, >=0.1 hull ratio and >=3 quadrants
    in both views. Background coverage/count floors can only be tightened.
    Depth is sampled at the nearest pixel to each previous ORB keypoint.
    Instances are weighted equally when selecting a consensus, independently of
    their feature counts. Competing equally supported motions are rejected.
    """

    _DEFAULTS = dict(
        orb_features_per_track=400, erosion_px=3, ratio=0.75,
        min_matches=12, min_inliers=12, min_tracks=2, min_track_inliers=6,
        min_track_inlier_ratio=0.6, min_hull_area_ratio=0.02,
        min_quadrants=3, min_depth_m=0.1, max_depth_m=30.0,
        min_dt_s=0.001, max_dt_s=0.5, ransac_iterations=200,
        ransac_confidence=0.999, ransac_reprojection_px=3.0,
        max_reprojection_rms_px=2.0, max_translation_m=1.0,
        max_rotation_rad=0.6, max_velocity_m_s=3.0,
        max_angular_rate_rad_s=4.0, max_gyro_innovation_rad=0.15,
        ambiguity_translation_m=0.03, ambiguity_rotation_rad=0.03,
        ambiguity_score_margin=0.1,
        background_enabled=False, background_min_matches=20,
        background_min_hull_ratio=0.1, background_min_quadrants=3,
    )

    def __init__(self, cfg, K: tuple):
        if not isinstance(cfg, Mapping):
            raise TypeError("cfg must be a mapping")
        unknown = set(cfg) - self._DEFAULTS.keys()
        if unknown:
            raise ValueError("unknown instance motion settings: " + str(sorted(unknown)))
        self.cfg = dict(self._DEFAULTS, **cfg)
        for name, value in self.cfg.items():
            if name == "background_enabled":
                if not isinstance(value, (bool, np.bool_)):
                    raise ValueError("background_enabled must be a bool")
                self.cfg[name] = bool(value)
                continue
            if (isinstance(value, (bool, np.bool_))
                    or not isinstance(value, (int, float, np.integer, np.floating))
                    or not np.isfinite(value) or value <= 0):
                raise ValueError("invalid setting: " + name)
        for name in ("orb_features_per_track", "erosion_px", "min_matches",
                     "min_inliers", "min_tracks", "min_track_inliers",
                     "min_quadrants", "ransac_iterations", "background_min_matches",
                     "background_min_quadrants"):
            if int(self.cfg[name]) != self.cfg[name]:
                raise ValueError("setting must be an integer: " + name)
            self.cfg[name] = int(self.cfg[name])
        for name, floor in (("min_matches", 12), ("min_inliers", 12),
                            ("min_tracks", 2), ("min_track_inliers", 6),
                            ("background_min_matches", 20),
                            ("background_min_quadrants", 3),
                            ("background_min_hull_ratio", 0.1)):
            if self.cfg[name] < floor:
                raise ValueError(name + " is below the safety floor")
        if (not 0 < self.cfg["ratio"] < 1
                or not 0 < self.cfg["ransac_confidence"] < 1
                or self.cfg["min_track_inlier_ratio"] > 1
                or self.cfg["min_hull_area_ratio"] > 1
                or self.cfg["min_quadrants"] > 4
                or self.cfg["background_min_quadrants"] > 4
                or self.cfg["background_min_hull_ratio"] > 1
                or self.cfg["min_depth_m"] >= self.cfg["max_depth_m"]
                or self.cfg["min_dt_s"] >= self.cfg["max_dt_s"]):
            raise ValueError("inconsistent instance motion thresholds")
        intrinsics = np.asarray(K, dtype=np.float64)
        if intrinsics.shape != (4,) or not np.all(np.isfinite(intrinsics)):
            raise ValueError("K must be finite (fx, fy, cx, cy)")
        fx, fy, cx, cy = intrinsics
        if fx <= 0 or fy <= 0:
            raise ValueError("focal lengths must be positive")
        self.K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
        self._orb = cv2.ORB_create(nfeatures=self.cfg["orb_features_per_track"])
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self._previous = None

    def reset(self):
        """Discard the source explicitly, e.g. following a rejected long gap."""
        self._previous = None

    def _features(self, rgb, masks):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        ownership = np.zeros(gray.shape, dtype=np.uint16)
        for _, mask in masks:
            # Saturate at two, avoiding overflow for arbitrarily many masks.
            ownership = np.minimum(ownership + mask, 2)
        radius = self.cfg["erosion_px"]
        kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
        result = {}
        for track_id, mask in masks:
            interior = cv2.erode((mask & (ownership == 1)).astype(np.uint8),
                                 kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
            keys, descriptors = self._orb.detectAndCompute(gray, interior * 255)
            if descriptors is None or not keys:
                continue
            points = np.asarray([key.pt for key in keys], dtype=np.float64)
            pixels = np.rint(points).astype(int)
            good = ((pixels[:, 0] >= 0) & (pixels[:, 0] < gray.shape[1])
                    & (pixels[:, 1] >= 0) & (pixels[:, 1] < gray.shape[0]))
            indices = np.flatnonzero(good)
            indices = indices[interior[pixels[indices, 1], pixels[indices, 0]] != 0]
            if len(indices):
                result[track_id] = (points[indices], descriptors[indices].copy())
        return result

    def _match(self, previous, current):
        if len(previous) < 2 or len(current) < 2:
            return []

        def ratio_pairs(a, b):
            return {(pair[0].queryIdx, pair[0].trainIdx)
                    for pair in self._matcher.knnMatch(a, b, k=2)
                    if len(pair) == 2
                    and pair[0].distance < self.cfg["ratio"] * pair[1].distance}

        forward = ratio_pairs(previous, current)
        backward = ratio_pairs(current, previous)
        # Mutual ratio matches enforce forward/backward symmetry and uniqueness.
        return sorted((a, b) for a, b in forward if (b, a) in backward)

    def _distributed(self, points, shape, background=False):
        height, width = shape
        if len(points) < 3:
            return False
        hull = cv2.convexHull(np.asarray(points, np.float32))
        area = cv2.contourArea(hull) / (height * width)
        quadrants = ((points[:, 0] >= width / 2).astype(int)
                     + 2 * (points[:, 1] >= height / 2).astype(int))
        min_area = self.cfg["background_min_hull_ratio" if background
                            else "min_hull_area_ratio"]
        min_quadrants = self.cfg["background_min_quadrants" if background
                                 else "min_quadrants"]
        return area >= min_area and len(np.unique(quadrants)) >= min_quadrants

    def _source_mode(self, sources):
        """Eligibility only; each source must separately pass _support to vote."""
        real_count = sum(source > 0 for source in sources)
        if self.cfg["background_enabled"] and -1 in sources and real_count >= 1:
            return "instance_background"
        if real_count >= self.cfg["min_tracks"]:
            return "instance_only"
        return None

    @staticmethod
    def _angle(rotation):
        return float(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1)))

    def _fit(self, xyz, uv):
        if len(xyz) < 6:
            return None
        try:
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                np.ascontiguousarray(xyz), np.ascontiguousarray(uv), self.K, None,
                iterationsCount=self.cfg["ransac_iterations"],
                reprojectionError=self.cfg["ransac_reprojection_px"],
                confidence=self.cfg["ransac_confidence"], flags=cv2.SOLVEPNP_EPNP)
            if not ok or inliers is None or len(inliers) < 6:
                return None
            indices = inliers.ravel()
            ok, rvec, tvec = cv2.solvePnP(
                xyz[indices], uv[indices], self.K, None, rvec, tvec,
                useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok or not np.all(np.isfinite(rvec)) or not np.all(np.isfinite(tvec)):
                return None
            return cv2.Rodrigues(rvec)[0], tvec.reshape(3)
        except cv2.error:
            return None

    def _support(self, pose, xyz, uv, tracks, shape=None):
        rotation, translation = pose
        transformed = xyz @ rotation.T + translation
        projected = transformed @ self.K.T
        with np.errstate(divide="ignore", invalid="ignore"):
            errors = np.linalg.norm(projected[:, :2] / projected[:, 2:] - uv, axis=1)
        inliers = ((transformed[:, 2] > self.cfg["min_depth_m"])
                   & np.isfinite(errors)
                   & (errors <= self.cfg["ransac_reprojection_px"]))
        support = []
        ratios = []
        for track in np.unique(tracks):
            selected = tracks == track
            count = int(np.count_nonzero(inliers & selected))
            ratio = count / int(np.count_nonzero(selected))
            if track == -1:
                if (not self.cfg["background_enabled"] or shape is None
                        or count < self.cfg["background_min_matches"]
                        or ratio < max(0.6, self.cfg["min_track_inlier_ratio"])):
                    continue
                selected_inliers = selected & inliers
                source_uv = xyz[selected_inliers] @ self.K.T
                source_uv = source_uv[:, :2] / source_uv[:, 2:]
                if (not self._distributed(source_uv, shape, background=True)
                        or not self._distributed(uv[selected_inliers], shape,
                                                 background=True)):
                    continue
            elif (track <= 0 or count < self.cfg["min_track_inliers"]
                  or ratio < self.cfg["min_track_inlier_ratio"]):
                continue
            support.append(int(track))
            ratios.append(ratio)
        inliers &= np.isin(tracks, support)
        return support, inliers, errors, float(np.mean(ratios)) if ratios else 0.0

    def update(self, stamp_ns: int, rgb: np.ndarray, depth: np.ndarray,
               masks: list, submap_id: int = 0, gyro_rotation=None,
               background_mask=None) -> dict:
        """Return JSON-safe diagnostics; valid never means map-write authority.

        Invalid outputs always have T_previous_current=None. n_matches counts
        symmetric matches with usable source depth; n_inliers counts geometrical
        inliers on sources passing their own support gates. Unavailable scalar
        measurements are None (never NaN). A supplied invalid gyro matrix rejects
        the estimate; a valid SO(3) matrix is an independent innovation gate only.
        background_mask is an optional bool HW mask disjoint from every eligible
        instance mask. Source -1 is reserved for background, never an object ID.
        Mixed support is prediction evidence only, not proof of a static scene.
        n_background_sources counts nonempty enabled background masks (0 or 1),
        n_background_features counts current extracted features, and background
        matches count symmetric pairs with usable previous depth. Background
        inliers count final validated support; -1 appears only in support_source_ids.
        """
        previous = self._previous
        result = dict(valid=False, reason="first_frame", T_previous_current=None,
                      inlier_track_ids=[], n_matches=0, n_inliers=0,
                      reprojection_rms_px=None, translation_m=None, rotation_rad=None,
                      previous_stamp_ns=None if previous is None else previous.stamp_ns,
                      stamp_ns=int(stamp_ns), support_mode="instance_only",
                      support_source_ids=[], n_background_sources=0,
                      n_background_features=0, n_background_matches=0,
                      n_background_inliers=0)

        def reject(reason):
            result["reason"] = reason
            return result

        if (not isinstance(stamp_ns, (int, np.integer)) or isinstance(stamp_ns, bool)
                or not isinstance(submap_id, (int, np.integer))):
            return reject("invalid_input")
        same_epoch = previous is not None and submap_id == previous.submap_id
        if same_epoch:
            dt = (int(stamp_ns) - previous.stamp_ns) * 1e-9
            if dt <= 0:
                return reject("non_increasing_stamp")
            if dt < self.cfg["min_dt_s"]:
                return reject("dt_too_small")
            if dt > self.cfg["max_dt_s"]:
                return reject("long_gap")
        if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8
                or rgb.ndim != 3 or rgb.shape[2] != 3
                or min(rgb.shape[:2]) < 2 or not isinstance(depth, np.ndarray)
                or depth.shape != rgb.shape[:2] or depth.dtype.kind != "f"):
            return reject("invalid_input")
        masks = list(masks)
        ids = set()
        for track, mask in masks:
            if (not isinstance(track, (int, np.integer))
                    or isinstance(track, (bool, np.bool_)) or track <= 0 or track in ids
                    or not isinstance(mask, np.ndarray) or mask.dtype != np.bool_
                    or mask.shape != depth.shape):
                return reject("invalid_masks")
            ids.add(track)
        if background_mask is not None:
            if (not isinstance(background_mask, np.ndarray)
                    or background_mask.dtype != np.bool_
                    or background_mask.shape != depth.shape
                    or any(np.any(background_mask & mask) for _, mask in masks)):
                return reject("invalid_background_mask")
            if self.cfg["background_enabled"]:
                result["n_background_sources"] = int(np.any(background_mask))
                masks.append((-1, background_mask))
        features = self._features(rgb, masks)
        if -1 in features:
            result["n_background_features"] = len(features[-1][0])
        self._previous = _Frame(int(stamp_ns), int(submap_id), depth.shape,
                                depth.copy(), features)
        if previous is None:
            return result
        if not same_epoch:
            return reject("epoch_changed")
        if previous.shape != depth.shape:
            return reject("image_shape_changed")
        if not previous.features or not features:
            return reject("no_features")
        common = sorted(previous.features.keys() & features.keys())
        if self._source_mode(common) is None:
            return reject("insufficient_tracks")
        source, target, track_ids = [], [], []
        raw_matches = 0
        for track in common:
            old_points, old_descriptors = previous.features[track]
            new_points, new_descriptors = features[track]
            pairs = self._match(old_descriptors, new_descriptors)
            raw_matches += len(pairs)
            for old, new in pairs:
                u, v = old_points[old]
                z = float(previous.depth[int(round(v)), int(round(u))])
                if (not np.isfinite(z) or z < self.cfg["min_depth_m"]
                        or z > self.cfg["max_depth_m"]):
                    continue
                source.append([(u - self.K[0, 2]) * z / self.K[0, 0],
                               (v - self.K[1, 2]) * z / self.K[1, 1], z])
                target.append(new_points[new])
                track_ids.append(track)
        result["n_matches"] = len(source)
        result["n_background_matches"] = track_ids.count(-1)
        if raw_matches == 0:
            return reject("no_matches")
        if not source:
            return reject("no_depth")
        if len(source) < self.cfg["min_matches"]:
            return reject("insufficient_matches")
        xyz, uv = np.asarray(source), np.asarray(target)
        tracks = np.asarray(track_ids, dtype=np.int64)
        if self._source_mode(np.unique(tracks)) is None:
            return reject("insufficient_tracks")
        source_uv = (xyz @ self.K.T)
        source_uv = source_uv[:, :2] / source_uv[:, 2:]
        if (not self._distributed(source_uv, previous.shape)
                or not self._distributed(uv, depth.shape)):
            return reject("insufficient_coverage")

        # A pooled majority alone is unsafe: one moving instance can dominate it.
        # Per-source hypotheses let validated source support outrank point count.
        # Two sources (including background) still cannot prove a static scene.
        hypotheses = [self._fit(xyz, uv)]
        hypotheses.extend(self._fit(xyz[tracks == track], uv[tracks == track])
                          for track in np.unique(tracks))
        candidates = []
        for pose in hypotheses:
            if pose is None:
                continue
            support, inliers, errors, score = self._support(pose, xyz, uv, tracks,
                                                           shape=depth.shape)
            if (self._source_mode(support) is not None
                    and np.count_nonzero(inliers) >= self.cfg["min_inliers"]):
                candidates.append((len(support), score, pose, support, inliers))
        if not candidates:
            return reject("no_multitrack_consensus")
        candidates.sort(key=lambda candidate: (candidate[0], candidate[1]), reverse=True)
        best = candidates[0]
        competitive = [candidate for candidate in candidates
                       if candidate[0] == best[0]
                       and best[1] - candidate[1] <= self.cfg["ambiguity_score_margin"]]
        # A pooled best can sit between incompatible source fits, each within
        # threshold of best. All competitive fits must agree with each other.
        for index, candidate in enumerate(competitive):
            for alternative in competitive[index + 1:]:
                rotation_delta = self._angle(candidate[2][0] @ alternative[2][0].T)
                translation_delta = np.linalg.norm(candidate[2][1] - alternative[2][1])
                if (rotation_delta > self.cfg["ambiguity_rotation_rad"]
                        or translation_delta > self.cfg["ambiguity_translation_m"]):
                    return reject("ambiguous_motion")
        pose = self._fit(xyz[best[4]], uv[best[4]])
        if pose is None:
            return reject("pnp_failed")
        support, inliers, errors, _ = self._support(pose, xyz, uv, tracks,
                                                   shape=depth.shape)
        result.update(inlier_track_ids=[track for track in support if track > 0],
                      support_source_ids=support,
                      n_background_inliers=int(np.count_nonzero(inliers & (tracks == -1))),
                      n_inliers=int(np.count_nonzero(inliers)))
        mode = self._source_mode(support)
        if (mode is None
                or result["n_inliers"] < self.cfg["min_inliers"]):
            return reject("no_multitrack_consensus")
        if (not self._distributed(source_uv[inliers], previous.shape)
                or not self._distributed(uv[inliers], depth.shape)):
            return reject("insufficient_inlier_coverage")
        rotation, translation = pose
        # _support already excludes points behind the current camera; require
        # the final contributing set to retain positive depth after refinement.
        if np.any((xyz[inliers] @ rotation.T + translation)[:, 2] <= 0):
            return reject("cheirality_failed")
        rms = float(np.sqrt(np.mean(errors[inliers] ** 2)))
        distance = float(np.linalg.norm(translation))
        angle = self._angle(rotation)
        result.update(reprojection_rms_px=rms, translation_m=distance, rotation_rad=angle)
        if rms > self.cfg["max_reprojection_rms_px"]:
            return reject("reprojection_rms")
        if (distance > self.cfg["max_translation_m"]
                or distance / dt > self.cfg["max_velocity_m_s"]):
            return reject("translation_limit")
        if (angle > self.cfg["max_rotation_rad"]
                or angle / dt > self.cfg["max_angular_rate_rad_s"]):
            return reject("rotation_limit")
        if gyro_rotation is not None:
            gyro = np.asarray(gyro_rotation, dtype=np.float64)
            if (gyro.shape != (3, 3) or not np.all(np.isfinite(gyro))
                    or not np.allclose(gyro.T @ gyro, np.eye(3), atol=1e-5)
                    or not np.isclose(np.linalg.det(gyro), 1.0, atol=1e-5)):
                return reject("invalid_gyro_rotation")
            if self._angle(rotation @ gyro) > self.cfg["max_gyro_innovation_rad"]:
                return reject("gyro_innovation")
        transform = np.eye(4)
        transform[:3, :3] = rotation.T
        transform[:3, 3] = -rotation.T @ translation
        result.update(valid=True, reason="ok", T_previous_current=transform.tolist(),
                      support_mode=mode)
        return result
