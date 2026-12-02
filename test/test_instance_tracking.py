import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from mono_semantic_slam.instance_tracking import (
    CameraIntrinsics, InstanceTracker, InstanceTrackerConfig, ObjectDatabase,
    ObjectDatabaseConfig, decode_mask_rle,
)


def rle(mask):
    counts, previous, count = [], False, 0
    for value in mask.ravel(order="C"):
        if bool(value) != previous:
            counts.append(count)
            count, previous = 0, bool(value)
        count += 1
    counts.append(count)
    return {"size": list(mask.shape), "counts": counts}


def frame(objects):
    rgb = np.zeros((96, 128, 3), np.uint8)
    instances = []
    for detection_id, box, color, class_id in objects:
        x0, y0, x1, y1 = box
        mask = np.zeros(rgb.shape[:2], bool)
        mask[y0:y1, x0:x1] = True
        rgb[mask] = color
        instances.append({"detection_id": detection_id, "class_id": class_id,
                          "score": 0.9, "box_xyxy": list(box), "mask_rle": rle(mask)})
    return rgb, np.full(rgb.shape[:2], 2.0, np.float32), instances


RED = (240, 0, 0)
GREEN = (0, 240, 0)
LEFT = (15, 20, 45, 65)
RIGHT = (55, 20, 85, 65)


class InstanceTrackerTest(unittest.TestCase):
    def tracker(self, **kwargs):
        return InstanceTracker(kwargs, CameraIntrinsics(100, 100, 64, 48))

    def test_color_identity_survives_detector_reorder(self):
        tracker = self.tracker()
        first = tracker.update(10, *frame([(1, LEFT, RED, 5), (2, RIGHT, GREEN, 5)]))
        second = tracker.update(20, *frame([(1, RIGHT, GREEN, 5), (2, LEFT, RED, 5)]))
        self.assertEqual([2, 1], [o["track_id"] for o in second["observations"]])
        self.assertEqual(["matched", "matched"], [o["match_reason"] for o in second["observations"]])
        self.assertEqual([1, 2], [o["track_id"] for o in first["observations"]])
        self.assertTrue(all(o["motion_state"] == "unknown" for o in second["observations"]))
        json.dumps(second, allow_nan=False)
        self.assertNotIn("descriptors", second["observations"][0]["appearance"])

    def test_ambiguous_twins_do_not_pollute_existing_gallery(self):
        tracker = self.tracker()
        data = frame([(1, LEFT, RED, 5), (2, LEFT, RED, 5)])
        tracker.update(1, *data)
        before = [(t["last_stamp_ns"], t["hits"], len(t["gallery"])) for t in tracker.tracks.values()]
        second = tracker.update(2, *data)
        self.assertEqual([None, None], [o["track_id"] for o in second["observations"]])
        self.assertEqual(["ambiguous", "ambiguous"], [o["match_reason"] for o in second["observations"]])
        self.assertEqual(before, [(t["last_stamp_ns"], t["hits"], len(t["gallery"])) for t in tracker.tracks.values()])
        self.assertEqual(3, tracker.next_track_id)

    def test_bidirectional_ambiguity_rejects_two_detections_for_one_track(self):
        tracker = self.tracker()
        tracker.update(1, *frame([(1, LEFT, RED, 5)]))
        output = tracker.update(2, *frame([(1, LEFT, RED, 5), (2, LEFT, RED, 5)]))
        self.assertTrue(all(o["track_id"] is None for o in output["observations"]))
        self.assertEqual(1, tracker.tracks[1]["hits"])

    def test_occlusion_and_ttl_reidentification(self):
        tracker = self.tracker(ttl_ns=100)
        data = frame([(1, LEFT, RED, 5)])
        tracker.update(1, *data)
        tracker.update(30, *frame([]))
        self.assertEqual(1, tracker.update(80, *data)["observations"][0]["track_id"])
        self.assertEqual(2, tracker.update(181, *data)["observations"][0]["track_id"])

    def test_class_change_creates_separate_track(self):
        tracker = self.tracker()
        tracker.update(1, *frame([(1, LEFT, RED, 5)]))
        output = tracker.update(2, *frame([(1, LEFT, RED, 6)]))
        self.assertEqual(2, output["observations"][0]["track_id"])
        self.assertEqual(5, tracker.tracks[1]["class_id"])

    def test_duplicate_late_stamp_and_epoch_are_transactional(self):
        tracker = self.tracker()
        data = frame([(1, LEFT, RED, 5)])
        tracker.update(100, *data)
        before = tracker._summary()
        for stamp in (100, 99):
            result = tracker.update(stamp, None, None, [], submap_id=2)
            self.assertFalse(result["accepted"])
            self.assertEqual(before, tracker._summary())
            self.assertEqual(0, tracker.submap_id)
        output = tracker.update(101, *data, submap_id=2)
        self.assertEqual("epoch_changed", output["reason"])
        self.assertEqual([2], list(tracker.tracks))
        self.assertEqual(2, output["observations"][0]["track_id"])
        output = tracker.update(102, *data, submap_id=0)
        self.assertEqual(3, output["observations"][0]["track_id"])

    def test_bad_inputs_never_modify_state(self):
        tracker = self.tracker()
        good = frame([(1, LEFT, RED, 5)])
        tracker.update(1, *good)
        bad = []
        for field, value in (("score", float("nan")), ("class_id", True),
                             ("box_xyxy", [1, 2, float("inf"), 4]),
                             ("mask_rle", {"size": [96, 128], "counts": [1]})):
            instances = copy.deepcopy(good[2])
            instances[0][field] = value
            bad.append((good[0], good[1], instances))
        bad.extend([(good[0].astype(float), good[1], good[2]),
                    (good[0], good[1][:2], good[2]),
                    (good[0], good[1], good[2] + good[2])])
        before = tracker._summary()
        for data in bad:
            with self.subTest(data_type=type(data[0])):
                with self.assertRaises(ValueError):
                    tracker.update(2, *data)
                self.assertEqual(before, tracker._summary())
                self.assertEqual(1, tracker.last_stamp_ns)

    def test_rle_strict_shape_runs_and_background_first(self):
        mask = np.array([[True, False, True], [True, True, False]])
        np.testing.assert_array_equal(mask, decode_mask_rle(rle(mask)))
        np.testing.assert_array_equal([[True]], decode_mask_rle({"size": [1, 1], "counts": [0, 1]}))
        for runs in ([True, 5], [-1, 7], [1.5, 4.5], [7], [], [0] * 8):
            with self.subTest(runs=runs), self.assertRaises(ValueError):
                decode_mask_rle({"size": [2, 3], "counts": runs})
        with self.assertRaises(ValueError):
            decode_mask_rle(rle(mask), (3, 2))
        with self.assertRaises(ValueError):
            decode_mask_rle({"size": [2**63, 2**63], "counts": [0]})

    def test_geometry_uses_interior_and_is_never_pose_measurement(self):
        tracker = self.tracker()
        rgb, depth, instances = frame([(1, LEFT, RED, 5)])
        depth[20:65, 15:45] = 3
        depth[20, :] = 20
        depth[22:24, 17:20] = np.nan
        output = tracker.update(1, rgb, depth, instances)
        observation = output["observations"][0]
        geometry = observation["geometry"]
        self.assertEqual(3, geometry["median_depth_m"])
        self.assertEqual("coarse_only_not_pose", geometry["use"])
        self.assertFalse(observation["geometry_verified"])
        self.assertEqual("unknown", observation["motion_state"])
        depth.fill(np.nan)
        observation = tracker.update(2, rgb, depth, instances)["observations"][0]
        self.assertIsNone(observation["geometry"])
        json.dumps(observation, allow_nan=False)

    def test_depth_gate_and_capacity_and_gallery_bounds(self):
        tracker = self.tracker(max_tracks=1, gallery_size=2, use_orb=False)
        data = frame([(1, LEFT, RED, 5)])
        for stamp in range(1, 8):
            tracker.update(stamp, *data)
        self.assertEqual(2, len(tracker.tracks[1]["gallery"]))
        rgb, depth, instances = data
        output = tracker.update(8, rgb, depth * 4, instances)
        self.assertEqual("capacity", output["observations"][0]["match_reason"])
        self.assertEqual("depth_gate", output["candidates"][0]["reason"])
        self.assertEqual(7, tracker.tracks[1]["last_stamp_ns"])

    def test_tiny_mask_is_rejected_without_new_track(self):
        tracker = self.tracker()
        output = tracker.update(1, *frame([(1, (1, 1, 3, 3), RED, 5)]))
        self.assertEqual("insufficient_mask_interior", output["rejected"][0]["reason"])
        self.assertFalse(tracker.tracks)

    def test_empty_detection_does_not_reject_other_instances(self):
        tracker = self.tracker()
        rgb, depth, instances = frame([(1, LEFT, RED, 5)])
        empty = {"detection_id": 2, "class_id": 5, "score": 0.7,
                 "box_xyxy": [2, 2, 2, 10], "mask_rle": rle(np.zeros(rgb.shape[:2], bool))}
        output = tracker.update(1, rgb, depth, instances + [empty])
        self.assertEqual(1, output["observations"][0]["track_id"])
        self.assertIsNone(output["observations"][1]["track_id"])
        self.assertEqual("empty_box", output["rejected"][0]["reason"])

    def test_intrinsics_and_config_validation(self):
        InstanceTracker(InstanceTrackerConfig(), (100, 100, 64, 48))
        for k in ((0, 1, 0, 0), (1, 1, 0, np.nan), np.eye(3)):
            with self.assertRaises(ValueError):
                InstanceTracker({}, k)
        for cfg in ({"ttl_ns": True}, {"gallery_size": 0}, {"max_color_distance": np.nan}, {"unknown": 1}):
            with self.assertRaises(ValueError):
                self.tracker(**cfg)

    def test_real_orb_and_exact_large_nanosecond_stamps(self):
        tracker = self.tracker()
        random = np.random.default_rng(7)
        rgb = random.integers(0, 256, (160, 160, 3), dtype=np.uint8)
        mask = np.zeros((160, 160), bool)
        mask[8:152, 8:152] = True
        instances = [{"detection_id": 1, "class_id": 5, "score": 1,
                      "box_xyxy": [8, 8, 152, 152], "mask_rle": rle(mask)}]
        stamp = 1_795_621_000_123_456_789
        first = tracker.update(stamp, rgb, None, instances)
        self.assertGreater(first["observations"][0]["appearance"]["orb_count"], 4)
        output = tracker.update(stamp + 1, rgb, None, instances)
        self.assertEqual(stamp + 1, output["observations"][0]["stamp_ns"])
        self.assertEqual("matched", output["observations"][0]["match_reason"])
        self.assertEqual(1, output["candidates"][0]["elapsed_ns"])
        self.assertEqual(0.0, output["candidates"][0]["descriptor_distance"])
        self.assertEqual(stamp + 1, json.loads(json.dumps(output))["stamp_ns"])


def pose(x=0):
    transform = np.eye(4)
    transform[0, 3] = x
    return transform


def observation(camera_x=0, track_id=1, class_id=5, verified=False, motion="unknown"):
    hist = np.zeros(192)
    hist[0] = 1
    return {"track_id": track_id, "class_id": class_id, "geometry_verified": verified,
            "motion_state": motion, "geometry": {"center_cam": [-camera_x, 0, 3]},
            "appearance": {"color_hist": hist.tolist(), "orb_count": 0}}


class ObjectDatabaseTest(unittest.TestCase):
    def test_query_ranks_gallery_views_and_marks_same_track(self):
        database = ObjectDatabase()
        first, second = observation(track_id=1), observation(track_id=2)
        second["appearance"]["color_hist"] = np.eye(1, 192, 1).ravel().tolist()
        database.update([first, second], 1, 0, 1, pose(), True)
        # A later view must not hide the earlier matching gallery entry.
        later = copy.deepcopy(second)
        later["appearance"]["color_hist"] = np.eye(1, 192, 2).ravel().tolist()
        database.update([later], 2, 0, 2, pose(), True)
        query = copy.deepcopy(second)
        query["detection_id"] = 9
        result = database.query([query], 0)[0]
        self.assertEqual([2, 1], [c["landmark_id"] for c in result["candidates"]])
        self.assertEqual(0.0, result["candidates"][0]["appearance_distance"])
        self.assertAlmostEqual(1.0, result["candidates"][1]["appearance_distance"])
        self.assertTrue(result["candidates"][0]["same_track"])
        self.assertFalse(result["candidates"][1]["same_track"])
        self.assertFalse(result["ambiguous"])
        self.assertEqual(9, result["detection_id"])
        self.assertEqual("proposal_only", result["action"])
        self.assertFalse(result["candidate_is_confirmed_id"])
        self.assertTrue(result["geometry_verification_required"])
        json.dumps(result, allow_nan=False)

    def test_query_twin_ambiguity_checks_before_top_k_truncation(self):
        database = ObjectDatabase()
        database.update([observation(track_id=1), observation(track_id=2)], 1, 0, 1, pose(), True)
        query = observation(track_id=99)
        result = database.query([query], 0, top_k=1)[0]
        self.assertEqual(1, len(result["candidates"]))
        self.assertEqual(1, result["candidates"][0]["landmark_id"])
        self.assertTrue(result["ambiguous"])
        self.assertFalse(result["candidates"][0]["same_track"])

    def test_query_submap_class_isolation_missing_hist_and_no_side_effects(self):
        database = ObjectDatabase()
        database.update([observation()], 1, 0, 1, pose(), True)
        database.update([observation()], 2, 1, 1, pose(), True)
        query = observation(track_id=99)
        query["detection_id"] = 8
        # Retrieval uses appearance only, without reading or validating geometry.
        query["geometry"] = {"center_cam": [float("nan"), 0, 0]}
        missing = copy.deepcopy(query)
        missing["appearance"] = {}
        absent = copy.deepcopy(query)
        absent["appearance"] = None
        other_class = observation(class_id=6)
        queries = [query, missing, absent, other_class]
        before = database.to_dict()
        input_before = copy.deepcopy(queries)
        result = database.query(queries, 1)
        self.assertEqual([2], [c["landmark_id"] for c in result[0]["candidates"]])
        self.assertTrue(all(item["candidates"] == [] for item in result[1:]))
        self.assertEqual([], database.query([query], 2)[0]["candidates"])
        self.assertEqual(before, database.to_dict())
        self.assertEqual(json.dumps(input_before), json.dumps(queries))
        result[0]["candidates"][0]["landmark_id"] = 123
        self.assertEqual(before, database.to_dict())
        self.assertEqual([2], [c["landmark_id"] for c in database.query([query], 1)[0]["candidates"]])

    def test_query_rejects_invalid_top_k_and_histogram_without_state_change(self):
        database = ObjectDatabase()
        database.update([observation()], 1, 0, 1, pose(), True)
        before = database.to_dict()
        for top_k in (0, -1, 11, True, 1.5, None, "3"):
            with self.subTest(top_k=top_k), self.assertRaises(ValueError):
                database.query([observation()], 0, top_k=top_k)
        bad = observation()
        bad["appearance"]["color_hist"][0] = float("nan")
        with self.assertRaises(ValueError):
            database.query([bad], 0)
        self.assertEqual(before, database.to_dict())
        self.assertEqual(1, len(database.query([observation()], 0, top_k=10)[0]["candidates"]))

    def test_distinct_trusted_kfs_only_static_candidate_without_verifier(self):
        database = ObjectDatabase()
        for kf, x in enumerate((0, 0.1, 0.2), 1):
            result = database.update([observation(x)], kf, 0, kf, pose(x), True)
        landmark = result["landmarks"][0]
        self.assertEqual("static_candidate", landmark["state"])
        self.assertEqual("unknown", landmark["motion_state"])
        self.assertEqual([1, 2, 3], landmark["trusted_keyframes"])
        self.assertEqual("database_only_not_pose", landmark["use"])
        np.testing.assert_allclose([0, 0, 3], landmark["center_world"])

    def test_confirmation_requires_independent_verified_keyframes(self):
        database = ObjectDatabase()
        for stamp, x in enumerate((0, 0.1, 0.2), 1):
            output = database.update([observation(x, verified=True)], stamp, 0, stamp, pose(x), True)
        self.assertEqual("confirmed", output["landmarks"][0]["state"])
        output = database.update([observation(0.3, motion="dynamic")], 4, 0, 4, pose(0.3), True)
        self.assertEqual("dynamic", output["landmarks"][0]["state"])
        for stamp in range(5, 10):
            output = database.update([observation(verified=True)], stamp, 0, stamp, pose(), True)
        self.assertEqual("dynamic", output["landmarks"][0]["state"])

    def test_person_never_confirms_and_dynamic_state_is_sticky(self):
        for class_id, motion in ((0, "unknown"), (5, "dynamic")):
            with self.subTest(class_id=class_id):
                database = ObjectDatabase()
                for kf, x in enumerate((0, 0.1, 0.2, 0.3), 1):
                    output = database.update([observation(x, class_id=class_id, verified=True, motion=motion)], kf, 0, kf, pose(x), True)
                self.assertEqual("dynamic", output["landmarks"][0]["state"])

    def test_duplicate_old_keyframe_cannot_add_evidence_or_gallery(self):
        database = ObjectDatabase()
        database.update([observation(verified=False)], 1, 0, 10, pose(), True)
        for stamp, kf in ((2, 10), (3, 9), (4, 10)):
            output = database.update([observation(0.5, verified=True)], stamp, 0, kf, pose(0.5), True)
        landmark = output["landmarks"][0]
        self.assertEqual([10], landmark["trusted_keyframes"])
        self.assertEqual([], landmark["geometry_verified_keyframes"])
        self.assertEqual(1, landmark["gallery_size"])
        self.assertEqual("candidate", landmark["state"])

    def test_untrusted_does_not_create_or_write_world_geometry(self):
        database = ObjectDatabase()
        output = database.update([observation()], 1, 0, 1, None, False)
        self.assertEqual([], output["landmarks"])
        database.update([observation()], 2, 0, 2, pose(), True)
        before = copy.deepcopy(database.landmarks)
        output = database.update([observation(5, verified=True, motion="dynamic")], 3, 0, 3, None, False)
        self.assertEqual(before, database.landmarks)
        self.assertEqual([{ "track_id": 1, "landmark_id": 1}], output["assignments"])

    def test_baseline_covariance_and_submap_identity_gates(self):
        database = ObjectDatabase()
        for stamp in (1, 2, 3):
            output = database.update([observation(verified=True)], stamp, 0, stamp, pose(), True)
        self.assertEqual("candidate", output["landmarks"][0]["state"])
        output = database.update([observation(0.3, verified=True)], 4, 1, 1, pose(0.3), True)
        self.assertEqual(2, len(output["landmarks"]))
        self.assertEqual(2, output["assignments"][0]["landmark_id"])
        database = ObjectDatabase({"max_center_residual_m": 10})
        for stamp, x in enumerate((0, 0.3, 0.6), 1):
            output = database.update([observation(verified=True)], stamp, 0, stamp, pose(x), True)
        self.assertEqual("candidate", output["landmarks"][0]["state"])
        self.assertGreater(output["landmarks"][0]["center_covariance_max_m2"], 0.04)

    def test_database_validation_and_timestamp_transaction(self):
        database = ObjectDatabase()
        database.update([observation()], 1, 0, 1, pose(), True)
        before = copy.deepcopy(database.landmarks)
        self.assertFalse(database.update([], 1, 3, 2, None, True)["accepted"])
        bad = observation(class_id=7)
        with self.assertRaises(ValueError):
            database.update([observation(track_id=2), bad], 2, 0, 2, pose(), True)
        self.assertEqual(before, database.landmarks)
        transform = pose()
        transform[0, 0] = 2
        with self.assertRaises(ValueError):
            database.update([], 2, 0, 2, transform, True)
        bad = observation()
        bad["geometry"]["center_cam"][0] = float("nan")
        with self.assertRaises(ValueError):
            database.update([bad], 2, 0, 2, pose(), True)
        self.assertEqual(1, database.last_stamp_ns)

    def test_bounded_memory_and_atomic_save_load(self):
        database = ObjectDatabase({"max_landmarks": 2, "gallery_size": 2, "max_evidence": 3})
        for stamp in range(1, 7):
            x = stamp * 0.1
            database.update([observation(x)], stamp, 0, stamp, pose(x), True)
        self.assertEqual(3, len(database.landmarks[1]["evidence"]))
        self.assertEqual(2, len(database.landmarks[1]["gallery"]))
        database.update([observation(track_id=2)], 7, 0, 7, pose(), True)
        output = database.update([observation(track_id=3)], 8, 0, 8, pose(), True)
        self.assertEqual("capacity", output["rejected"][0]["reason"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "objects.json"
            database.save(path)
            restored = ObjectDatabase.load(path)
            self.assertEqual(database.landmarks, restored.landmarks)
            self.assertEqual(database._summary(), restored._summary())
            self.assertEqual(database.next_landmark_id, restored.next_landmark_id)
            restored.save(path)
            self.assertEqual([path], list(Path(directory).iterdir()))
            json.dumps(restored._summary(), allow_nan=False)

    def test_loaded_schema_rejects_corrupt_or_promoted_evidence(self):
        database = ObjectDatabase()
        database.update([observation()], 1, 0, 1, pose(), True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "objects.json"
            database.save(path)
            original = json.loads(path.read_text())
            mutations = []
            bad = copy.deepcopy(original)
            bad["schema_version"] = 2
            mutations.append(bad)
            bad = copy.deepcopy(original)
            bad["next_landmark_id"] = 1
            mutations.append(bad)
            bad = copy.deepcopy(original)
            bad["landmarks"][0]["evidence"] *= 2
            mutations.append(bad)
            bad = copy.deepcopy(original)
            bad["landmarks"][0]["gallery"][0][0] = float("nan")
            mutations.append(bad)
            bad = copy.deepcopy(original)
            bad["landmarks"][0]["class_id"] = 0
            mutations.append(bad)
            for payload in mutations:
                path.write_text(json.dumps(payload))
                with self.assertRaises(ValueError):
                    ObjectDatabase.load(path)
        with self.assertRaises(ValueError):
            ObjectDatabaseConfig(min_keyframes=2)
        with self.assertRaises(ValueError):
            ObjectDatabaseConfig(dynamic_class_ids=(5,))

    def test_to_dict_is_detached_and_summary_has_no_confirmation_authority(self):
        database = ObjectDatabase()
        database.update([observation()], 1, 0, 1, pose(), True)
        payload = database.to_dict()
        self.assertEqual(1, payload["schema_version"])
        self.assertEqual("candidate", payload["summaries"][0]["state"])
        payload["summaries"][0]["state"] = "confirmed"
        payload["landmarks"][0]["gallery"][0][0] = 0.5
        self.assertEqual(1, database.landmarks[1]["gallery"][0][0])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "objects.json"
            payload = database.to_dict()
            payload["summaries"][0]["state"] = "confirmed"
            path.write_text(json.dumps(payload))
            restored = ObjectDatabase.load(path)
            self.assertEqual("candidate", restored.to_dict()["summaries"][0]["state"])

    def test_atomic_save_failure_preserves_previous_snapshot_and_cleans_temp(self):
        database = ObjectDatabase()
        database.update([observation()], 1, 0, 1, pose(), True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "objects.json"
            database.save(path)
            old = path.read_bytes()
            database.update([observation(0.2)], 2, 0, 2, pose(0.2), True)
            with patch("mono_semantic_slam.instance_tracking.os.replace", side_effect=OSError("replace failed")):
                with self.assertRaises(OSError):
                    database.save(path)
            self.assertEqual(old, path.read_bytes())
            self.assertEqual([path], list(Path(directory).iterdir()))


if __name__ == "__main__":
    unittest.main()
