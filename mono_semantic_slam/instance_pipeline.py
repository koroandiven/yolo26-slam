"""Instance association and local motion, isolated from structural write authority."""
import copy
import numpy as np

from mono_semantic_slam.instance_tracking import InstanceTracker, ObjectDatabase
from mono_semantic_slam.instance_motion import InstanceMotionEstimator
from mono_semantic_slam.seg_infer import decode_binary_mask


class InstancePipeline:
    def __init__(self, cfg, K):
        self.cfg = dict(cfg)
        self.K = (K.fx, K.fy, K.cx, K.cy)
        self.tracker = InstanceTracker(self.cfg.get("tracking", {}), self.K)
        self.database = ObjectDatabase(self.cfg.get("database", {}))
        self.motion = InstanceMotionEstimator(self.cfg.get("motion", {}), self.K)
        self.epoch = 0
        self.pending = None
        self.last_result = None
        self.stream_epoch = 0

    def process(self, stamp_ns, rgb, depth, packet, submap_id, gyro_rotation=None):
        # Snapshot only mutable data: OpenCV ORB/BFMatcher handles cannot be copied.
        tracker_state = {key: copy.deepcopy(getattr(self.tracker, key))
                         for key in ("tracks", "last_stamp_ns", "submap_id", "next_track_id")}
        motion_state = self.motion._previous
        previous = (self.epoch, self.pending, self.last_result)
        try:
            return self._process(stamp_ns, rgb, depth, packet, submap_id, gyro_rotation)
        except Exception:
            for key, value in tracker_state.items():
                setattr(self.tracker, key, value)
            self.motion._previous = motion_state
            self.epoch, self.pending, self.last_result = previous
            raise

    def _process(self, stamp_ns, rgb, depth, packet, submap_id, gyro_rotation=None):
        if packet.get("stamp_ns") != stamp_ns or tuple(packet.get("image_shape", ())) != rgb.shape[:2]:
            raise ValueError("instance packet must match exact source stamp and image shape")
        if depth.shape != rgb.shape[:2]:
            raise ValueError("instance depth must be aligned, not silently resized")
        self.epoch = submap_id
        # Camera-relative temporal identity survives structural acquisition reseeds.
        # World evidence is still partitioned by the current structural submap.
        result = self.tracker.update(stamp_ns, rgb, depth, packet["instances"], submap_id=self.stream_epoch)
        if not result.get("accepted", True):
            return {"schema_version": 1, "stamp_ns": stamp_ns, "submap_id": submap_id,
                    "tracking": result, "motion": {"valid": False, "reason": result["reason"],
                    "T_previous_current": None}, "motion_applied": False}
        observations = result.get("observations", [])
        for observation in observations:
            observation["submap_id"] = submap_id
        proposals = self.database.query(observations, submap_id)
        # A class whitelist expresses eligibility only; it is not evidence of staticity.
        eligible = self.cfg.get("motion_class_ids", [])
        masks = [(o["track_id"], decode_binary_mask(o["mask_rle"]))
                 for o in observations if o.get("track_id") is not None
                  and o["class_id"] in eligible and o.get("match_reason") != "ambiguous"]
        background, background_info = None, None
        if self.motion.cfg.get("background_enabled", False):
            from mono_semantic_slam.motion_support import build_background_mask
            background, background_info = build_background_mask(
                packet["instances"], depth.shape,
                allowed_class_ids=self.cfg.get("background_class_ids", [92, 102, 98]),
                extra_exclude=[mask for _, mask in masks],
                margin_px=self.cfg.get("background_margin_px", 3))
        kwargs = {} if background is None else {"background_mask": background}
        motion = self.motion.update(stamp_ns, rgb, depth, masks,
                                    submap_id=self.stream_epoch, gyro_rotation=gyro_rotation, **kwargs)
        if motion.get("reason") == "long_gap":
            self.motion.reset()
            motion = self.motion.update(stamp_ns, rgb, depth, masks, submap_id=self.stream_epoch, **kwargs)
        self.pending = (stamp_ns, submap_id, copy.deepcopy(observations))
        self.last_result = {"schema_version": 1, "stamp_ns": stamp_ns, "submap_id": submap_id,
                            "tracking": result, "retrieval_proposals": proposals,
                            "motion": motion, "motion_applied": False}
        if background_info is not None:
            self.last_result["background"] = background_info
        return self.last_result

    def commit(self, estimate, submap_id):
        if self.pending is None:
            return
        stamp_ns, epoch, observations = self.pending
        self.pending = None
        # Reseeding changed coordinates during this frame: none of its observations
        # can be submitted using the old coordinate identity.
        if epoch != submap_id:
            return
        trusted = bool(estimate.state == "TRACKING" and estimate.allow_map_update
                       and estimate.keyframe_created and getattr(estimate, "independent_trusted", False))
        if trusted:
            pose = np.asarray(estimate.T, dtype=float)
            if pose.shape != (4, 4) or not np.isfinite(pose).all() \
                    or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-6) \
                    or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5) \
                    or not np.isclose(np.linalg.det(pose[:3, :3]), 1., atol=1e-5):
                if self.last_result is not None:
                    self.last_result["database_update"] = {
                        "accepted": False, "reason": "invalid_structural_pose", "assignments": []}
                return
        # No independent object-motion verifier exists yet; retain candidate objects.
        for obs in observations:
            obs["geometry_verified"] = False
        updated = self.database.update(observations, stamp_ns=stamp_ns, submap_id=epoch,
                                       keyframe_id=estimate.keyframe_id, T_odom_cam=estimate.T,
                                       trusted=trusted)
        if self.last_result is not None:
            self.last_result["database_update"] = updated
            ids = {a["track_id"]: a["landmark_id"] for a in updated.get("assignments", [])}
            for observation in self.last_result["tracking"].get("observations", []):
                observation["landmark_id"] = ids.get(observation.get("track_id"))
