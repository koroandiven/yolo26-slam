import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from mono_semantic_slam.instance_pipeline import InstancePipeline
from mono_semantic_slam.seg_infer import encode_binary_mask


class InstancePipelineTest(unittest.TestCase):
    def make_pipeline(self):
        pipeline = InstancePipeline({}, SimpleNamespace(fx=100., fy=100., cx=8., cy=8.))
        pipeline.tracker = Mock()
        pipeline.motion = Mock()
        pipeline.database = Mock()
        pipeline.database.update.return_value = {"assignments": []}
        return pipeline

    def test_source_timestamp_and_depth_shape_must_match(self):
        pipeline = self.make_pipeline()
        rgb = np.zeros((16, 16, 3), np.uint8)
        for packet, depth in (({"stamp_ns": 2, "image_shape": [16, 16]}, np.ones((16, 16))),
                              ({"stamp_ns": 1, "image_shape": [16, 16]}, np.ones((8, 8)))):
            with self.assertRaises(ValueError):
                pipeline.process(1, rgb, depth, packet, 0)
        pipeline.tracker.update.assert_not_called()

    def test_independent_structure_authorizes_database_not_motion(self):
        pipeline = self.make_pipeline()
        obs = {"track_id": 1, "class_id": 71,
               "mask_rle": encode_binary_mask(np.ones((16, 16), bool))}
        pipeline.tracker.update.return_value = {"observations": [obs]}
        pipeline.motion.update.return_value = {"valid": True}
        packet = {"stamp_ns": 1, "image_shape": [16, 16], "instances": []}
        result = pipeline.process(1, np.zeros((16, 16, 3), np.uint8),
                                  np.ones((16, 16)), packet, 0)
        self.assertFalse(result["motion_applied"])
        estimate = SimpleNamespace(state="DEGRADED", allow_map_update=False,
                                   keyframe_created=False, independent_trusted=False,
                                   keyframe_id=0, T=np.eye(4))
        pipeline.commit(estimate, 0)
        self.assertFalse(pipeline.database.update.call_args.kwargs["trusted"])
        stored_obs = pipeline.database.update.call_args.args[0]
        self.assertFalse(stored_obs[0]["geometry_verified"])

    def test_real_pose_independent_trusted_field_reaches_database(self):
        pipeline = self.make_pipeline()
        pipeline.pending = (1, 0, [])
        pipeline.database.update.return_value = {"assignments": []}
        estimate = SimpleNamespace(state="TRACKING", allow_map_update=True,
                                   keyframe_created=True, independent_trusted=True,
                                   keyframe_id=1, T=np.eye(4))
        pipeline.commit(estimate, 0)
        self.assertTrue(pipeline.database.update.call_args.kwargs["trusted"])

    def test_nonrigid_structural_pose_is_rejected_without_crashing_stream(self):
        pipeline = self.make_pipeline()
        pipeline.pending = (1, 0, [])
        pipeline.last_result = {}
        bad_pose = np.eye(4)
        bad_pose[0, 0] = 1.01
        pipeline.commit(SimpleNamespace(state="TRACKING", allow_map_update=True,
                        keyframe_created=True, independent_trusted=True, T=bad_pose), 0)
        pipeline.database.update.assert_not_called()
        self.assertEqual(pipeline.last_result["database_update"]["reason"], "invalid_structural_pose")

    def test_coordinate_epoch_change_discards_pending_world_updates(self):
        pipeline = self.make_pipeline()
        pipeline.pending = (1, 0, [])
        pipeline.commit(SimpleNamespace(), 1)
        pipeline.database.update.assert_not_called()
        self.assertIsNone(pipeline.pending)

    def test_motion_failure_rolls_back_identity_and_allows_same_stamp_retry(self):
        pipeline = InstancePipeline({}, SimpleNamespace(fx=100., fy=100., cx=8., cy=8.))
        rgb = np.zeros((16, 16, 3), np.uint8)
        packet = {"stamp_ns": 1, "image_shape": [16, 16], "instances": [{
            "detection_id": 1, "class_id": 71, "score": .9, "box_xyxy": [0, 0, 15, 15],
            "mask_rle": encode_binary_mask(np.ones((16, 16), bool))}]}
        from unittest.mock import patch
        with patch.object(pipeline.motion, "update", side_effect=ValueError("injected failure")):
            with self.assertRaises(ValueError):
                pipeline.process(1, rgb, np.ones((16, 16)), packet, 0)
        self.assertIsNone(pipeline.tracker.last_stamp_ns)
        self.assertEqual(pipeline.tracker.next_track_id, 1)
        self.assertFalse(pipeline.tracker.tracks)
        retried = pipeline.process(1, rgb, np.ones((16, 16)), packet, 0)
        self.assertTrue(retried["tracking"]["accepted"])

    def test_visual_identity_survives_structural_reseed_but_world_evidence_is_partitioned(self):
        pipeline = InstancePipeline({}, SimpleNamespace(fx=100., fy=100., cx=8., cy=8.))
        rgb = np.zeros((16, 16, 3), np.uint8)
        packet = {"stamp_ns": 1, "image_shape": [16, 16], "instances": [{
            "detection_id": 1, "class_id": 71, "score": .9, "box_xyxy": [0, 0, 15, 15],
            "mask_rle": encode_binary_mask(np.ones((16, 16), bool))}]}
        first = pipeline.process(1, rgb, np.ones((16, 16)), packet, 0)
        packet["stamp_ns"] = 100_000_001
        second = pipeline.process(packet["stamp_ns"], rgb, np.ones((16, 16)), packet, 2)
        a, b = first["tracking"]["observations"][0], second["tracking"]["observations"][0]
        self.assertEqual(a["track_id"], b["track_id"])
        self.assertEqual(b["submap_id"], 2)
        self.assertEqual(b["match_reason"], "matched")
        self.assertNotEqual(second["motion"]["reason"], "epoch_changed")

    def test_background_is_surface_union_minus_instances_and_dynamic_objects(self):
        from unittest.mock import patch
        pipeline = InstancePipeline({"motion_class_ids": [71],
            "motion": {"background_enabled": True}},
            SimpleNamespace(fx=100., fy=100., cx=32., cy=24.))
        shape = (48, 64)
        masks = [np.ones(shape, bool), np.zeros(shape, bool), np.zeros(shape, bool)]
        masks[1][8:30, 12:26] = True
        masks[2][10:32, 40:55] = True
        instances = [{"detection_id": i + 1, "class_id": cid, "score": .9,
                      "box_xyxy": [0, 0, 64, 48], "mask_rle": encode_binary_mask(mask)}
                     for i, (cid, mask) in enumerate(zip([92, 71, 0], masks))]
        packet = {"stamp_ns": 1, "image_shape": list(shape), "instances": instances}
        with patch.object(pipeline.motion, "update", wraps=pipeline.motion.update) as motion:
            result = pipeline.process(1, np.zeros((*shape, 3), np.uint8),
                                      np.ones(shape), packet, 0)
        supplied = motion.call_args.kwargs["background_mask"]
        self.assertTrue(supplied.any())
        self.assertFalse(supplied[masks[1] | masks[2]].any())
        self.assertIn("background", result)


if __name__ == "__main__":
    unittest.main()
