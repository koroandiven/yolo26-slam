"""Synthetic feature correspondences, real BF matching and OpenCV PnP."""

import json
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from mono_semantic_slam.instance_motion import InstanceMotionEstimator


class InstanceMotionTest(unittest.TestCase):
    K = (500.0, 500.0, 320.0, 240.0)
    stamp = 1_000_000_000
    dt = 100_000_000

    def scene(self, counts=(24, 24), motions=None, noise=0.0):
        rng = np.random.default_rng(57)
        rotation = cv2.Rodrigues(np.array([0.015, -0.025, 0.012]))[0]
        translation = np.array([0.045, -0.018, 0.025])
        if motions is None:
            motions = [(rotation, translation)] * len(counts)
        rgb = np.zeros((480, 640, 3), np.uint8)
        depth = np.full((480, 640), np.nan, np.float32)
        old_features, new_features, masks = {}, {}, []
        occupied = set()
        for track, (count, motion) in enumerate(zip(counts, motions), 1):
            # Each independently fitted object spans both axes, with nonplanar depth.
            x = np.linspace(90, 540, 6)
            y = np.linspace(70, 400, (count + 5) // 6)
            uv = np.array([(u, v) for v in y for u in x])[:count]
            uv += rng.uniform(-8, 8, uv.shape) + [track * 2, track * 3]
            for point in uv:
                while tuple(np.rint(point).astype(int)) in occupied:
                    point[0] += 1.0
                occupied.add(tuple(np.rint(point).astype(int)))
            z = rng.uniform(2.5, 6.0, count)
            xyz = np.column_stack(((uv[:, 0] - 320) * z / 500,
                                   (uv[:, 1] - 240) * z / 500, z))
            pixels = np.rint(uv).astype(int)
            depth[pixels[:, 1], pixels[:, 0]] = z
            current_xyz = xyz @ motion[0].T + motion[1]
            current_uv = current_xyz[:, :2] / current_xyz[:, 2:] * 500 + [320, 240]
            current_uv += rng.normal(0, noise, current_uv.shape)
            descriptors = rng.integers(0, 256, (count, 32), dtype=np.uint8)
            old_features[track] = (uv, descriptors)
            new_features[track] = (current_uv, descriptors.copy())
            masks.append((track, np.ones(depth.shape, dtype=bool)))
        expected = np.eye(4)
        expected[:3, :3] = rotation.T
        expected[:3, 3] = -rotation.T @ translation
        return rgb, depth, masks, old_features, new_features, expected

    def run_scene(self, cfg=None, counts=(24, 24), motions=None, noise=0.0,
                  gyro_rotation=None):
        rgb, depth, masks, old, new, expected = self.scene(counts, motions, noise)
        estimator = InstanceMotionEstimator(cfg or {}, self.K)
        with patch.object(estimator, "_features", side_effect=[old, new]):
            first = estimator.update(self.stamp, rgb, depth, masks)
            result = estimator.update(self.stamp + self.dt, rgb, depth, masks,
                                      gyro_rotation=gyro_rotation)
        self.assertFalse(first["valid"])
        self.assertEqual(first["reason"], "first_frame")
        json.dumps(result, allow_nan=False)
        if not result["valid"]:
            self.assertIsNone(result["T_previous_current"])
        return estimator, result, expected

    def test_actual_pnp_direction_and_json_contract(self):
        _, result, expected = self.run_scene()
        self.assertTrue(result["valid"], result)
        np.testing.assert_allclose(result["T_previous_current"], expected, atol=2e-5)
        self.assertEqual(result["inlier_track_ids"], [1, 2])
        self.assertEqual(result["n_matches"], 48)
        self.assertEqual(result["n_inliers"], 48)
        self.assertLess(result["reprojection_rms_px"], 1e-3)
        self.assertEqual(result["previous_stamp_ns"], self.stamp)
        self.assertEqual(result["stamp_ns"], self.stamp + self.dt)
        self.assertEqual(set(result), {
            "valid", "reason", "T_previous_current", "inlier_track_ids", "n_matches",
            "n_inliers", "reprojection_rms_px", "translation_m", "rotation_rad",
            "previous_stamp_ns", "stamp_ns", "support_mode", "support_source_ids",
            "n_background_sources", "n_background_features", "n_background_matches",
            "n_background_inliers"})
        self.assertAlmostEqual(result["translation_m"], np.linalg.norm(expected[:3, 3]), 5)

    def test_dense_moving_track_cannot_outvote_two_independent_tracks(self):
        rotation = cv2.Rodrigues(np.array([0.015, -0.025, 0.012]))[0]
        static = (rotation, np.array([0.045, -0.018, 0.025]))
        moving = (np.eye(3), np.array([0.35, 0.05, 0.0]))
        _, result, expected = self.run_scene(counts=(18, 18, 90),
                                            motions=[static, static, moving])
        self.assertTrue(result["valid"], result)
        self.assertEqual(result["inlier_track_ids"], [1, 2])
        self.assertEqual(result["n_inliers"], 36)
        np.testing.assert_allclose(result["T_previous_current"], expected, atol=2e-5)

    def test_one_track_cannot_prove_camera_motion(self):
        _, result, _ = self.run_scene(counts=(48,))
        self.assertEqual(result["reason"], "insufficient_tracks")

    def test_two_disagreeing_tracks_reject(self):
        _, result, _ = self.run_scene(motions=[(np.eye(3), np.zeros(3)),
                                              (np.eye(3), np.array([0.35, 0, 0]))])
        self.assertEqual(result["reason"], "no_multitrack_consensus")

    def test_two_competing_multitrack_motions_reject(self):
        stationary = (np.eye(3), np.zeros(3))
        moving = (np.eye(3), np.array([0.35, 0, 0]))
        _, result, _ = self.run_scene(counts=(18, 18, 18, 18),
                                     motions=[stationary, stationary, moving, moving])
        self.assertEqual(result["reason"], "ambiguous_motion")

    def test_no_features_and_poor_frame_is_immediate_source(self):
        rgb, depth, masks, old, new, _ = self.scene()
        estimator = InstanceMotionEstimator({}, self.K)
        with patch.object(estimator, "_features", side_effect=[old, {}, new]):
            estimator.update(self.stamp, rgb, depth, masks)
            poor = estimator.update(self.stamp + self.dt, rgb, depth, masks)
            following = estimator.update(self.stamp + 2 * self.dt, rgb, depth, masks)
        self.assertEqual(poor["reason"], "no_features")
        self.assertEqual(following["reason"], "no_features")
        self.assertEqual(following["previous_stamp_ns"], self.stamp + self.dt)

    def test_no_source_depth_including_zero_nan_inf_negative(self):
        rgb, depth, masks, old, new, _ = self.scene()
        depth[:] = np.resize([0.0, np.nan, np.inf, -1.0], depth.shape)
        estimator = InstanceMotionEstimator({}, self.K)
        with patch.object(estimator, "_features", side_effect=[old, new]):
            estimator.update(self.stamp, rgb, depth, masks)
            result = estimator.update(self.stamp + self.dt, rgb, depth, masks)
        self.assertEqual(result["reason"], "no_depth")
        self.assertFalse(result["valid"])
        self.assertEqual(result["n_matches"], 0)

    def test_current_depth_not_used_and_source_is_owned(self):
        rgb, depth, masks, old, new, expected = self.scene()
        estimator = InstanceMotionEstimator({}, self.K)
        with patch.object(estimator, "_features", side_effect=[old, new]):
            estimator.update(self.stamp, rgb, depth, masks)
            depth[:] = np.nan
            result = estimator.update(self.stamp + self.dt, rgb, depth, masks)
        self.assertTrue(result["valid"], result)
        np.testing.assert_allclose(result["T_previous_current"], expected, atol=2e-5)

    def test_time_rejections_leave_source_and_features_untouched(self):
        rgb, depth, masks, old, new, _ = self.scene()
        estimator = InstanceMotionEstimator({}, self.K)
        with patch.object(estimator, "_features", side_effect=[old, new]) as extract:
            estimator.update(self.stamp, rgb, depth, masks)
            source = estimator._previous
            for offset, reason in ((0, "non_increasing_stamp"),
                                   (-1, "non_increasing_stamp"),
                                   (100, "dt_too_small"),
                                   (1_000_000_000, "long_gap")):
                result = estimator.update(self.stamp + offset, rgb, depth, masks)
                self.assertEqual(result["reason"], reason)
                self.assertIs(estimator._previous, source)
                self.assertIsNone(result["T_previous_current"])
            self.assertEqual(extract.call_count, 1)
            valid = estimator.update(self.stamp + self.dt, rgb, depth, masks)
        self.assertTrue(valid["valid"], valid)
        estimator.reset()
        self.assertIsNone(estimator._previous)

    def test_epoch_boundary_reseeds_even_if_clock_restarts(self):
        rgb, depth, masks, old, new, _ = self.scene()
        estimator = InstanceMotionEstimator({}, self.K)
        with patch.object(estimator, "_features", side_effect=[old, old, new]):
            estimator.update(self.stamp, rgb, depth, masks, submap_id=7)
            boundary = estimator.update(0, rgb, depth, masks, submap_id=8)
            result = estimator.update(self.dt, rgb, depth, masks, submap_id=8)
        self.assertEqual(boundary["reason"], "epoch_changed")
        self.assertFalse(boundary["valid"])
        self.assertIsNone(boundary["T_previous_current"])
        self.assertTrue(result["valid"], result)
        self.assertEqual(result["previous_stamp_ns"], 0)

    def test_optional_gyro_direction_innovation_and_invalid_rotation(self):
        *_, expected = self.scene()
        _, result, _ = self.run_scene(gyro_rotation=expected[:3, :3])
        self.assertTrue(result["valid"], result)
        bad = cv2.Rodrigues(np.array([0.4, 0, 0]))[0]
        _, result, _ = self.run_scene(gyro_rotation=bad)
        self.assertEqual(result["reason"], "gyro_innovation")
        _, result, _ = self.run_scene(gyro_rotation=np.zeros((3, 3)))
        self.assertEqual(result["reason"], "invalid_gyro_rotation")

    def test_velocity_rotation_and_rms_gates(self):
        for cfg, reason in (({"max_velocity_m_s": 0.01}, "translation_limit"),
                            ({"max_translation_m": 0.01}, "translation_limit"),
                            ({"max_angular_rate_rad_s": 0.01}, "rotation_limit"),
                            ({"max_rotation_rad": 0.01}, "rotation_limit")):
            with self.subTest(cfg=cfg):
                _, result, _ = self.run_scene(cfg)
                self.assertEqual(result["reason"], reason)
        _, result, _ = self.run_scene({"max_reprojection_rms_px": 0.02}, noise=0.15)
        self.assertEqual(result["reason"], "reprojection_rms")

    def test_insufficient_matches(self):
        _, result, _ = self.run_scene(counts=(5, 5))
        self.assertEqual(result["reason"], "insufficient_matches")

    def test_per_track_inlier_ratio_is_required(self):
        rgb, depth, masks, old, new, _ = self.scene()
        # Leave only 12/24 exact correspondences on the second track. Its
        # partial agreement must not count as a second independent object.
        new[2][0][12:] += [90, 60]
        estimator = InstanceMotionEstimator({}, self.K)
        with patch.object(estimator, "_features", side_effect=[old, new]):
            estimator.update(self.stamp, rgb, depth, masks)
            result = estimator.update(self.stamp + self.dt, rgb, depth, masks)
        self.assertEqual(result["reason"], "no_multitrack_consensus")
        self.assertIsNone(result["T_previous_current"])

    def test_pnp_failure_is_explicit(self):
        with patch("mono_semantic_slam.instance_motion.cv2.solvePnPRansac",
                   side_effect=cv2.error("synthetic degenerate geometry")):
            _, result, _ = self.run_scene()
        self.assertEqual(result["reason"], "no_multitrack_consensus")

    def test_final_inlier_coverage_is_checked(self):
        # Input correspondences may span the image while surviving inliers do
        # not. Check both stages independently, with actual PnP still running.
        with patch.object(InstanceMotionEstimator, "_distributed",
                          side_effect=[True, True, False]):
            _, result, _ = self.run_scene()
        self.assertEqual(result["reason"], "insufficient_inlier_coverage")

    def test_large_nanosecond_stamps_remain_exact(self):
        rgb, depth, masks, old, new, _ = self.scene()
        estimator = InstanceMotionEstimator({}, self.K)
        stamp = 1_795_621_000_123_456_789
        with patch.object(estimator, "_features", side_effect=[old, new]):
            estimator.update(stamp, rgb, depth, masks)
            result = estimator.update(stamp + self.dt, rgb, depth, masks)
        self.assertTrue(result["valid"], result)
        self.assertEqual(result["previous_stamp_ns"], stamp)
        self.assertEqual(result["stamp_ns"], stamp + self.dt)
        self.assertIs(type(result["previous_stamp_ns"]), int)
        self.assertEqual(json.loads(json.dumps(result))["previous_stamp_ns"], stamp)

    def test_no_common_tracks_and_no_descriptor_matches(self):
        rgb, depth, masks, old, new, _ = self.scene()
        estimator = InstanceMotionEstimator({}, self.K)
        renamed = {track + 10: feature for track, feature in new.items()}
        with patch.object(estimator, "_features", side_effect=[old, renamed]):
            estimator.update(self.stamp, rgb, depth, masks)
            result = estimator.update(self.stamp + self.dt, rgb, depth, masks)
        self.assertEqual(result["reason"], "insufficient_tracks")
        estimator.reset()
        # Equal descriptors have no unique nearest neighbor in either direction.
        ambiguous = {track: (points, np.zeros_like(descriptors))
                     for track, (points, descriptors) in old.items()}
        with patch.object(estimator, "_features", side_effect=[ambiguous, ambiguous]):
            estimator.update(self.stamp, rgb, depth, masks)
            result = estimator.update(self.stamp + self.dt, rgb, depth, masks)
        self.assertEqual(result["reason"], "no_matches")

    def test_shape_change_caches_without_cross_resolution_pose(self):
        estimator = InstanceMotionEstimator({}, self.K)
        rgb, depth, masks, old, _, _ = self.scene()
        with patch.object(estimator, "_features", return_value=old):
            estimator.update(self.stamp, rgb, depth, masks)
            result = estimator.update(self.stamp + self.dt, rgb[:240], depth[:240],
                                      [(track, mask[:240]) for track, mask in masks])
        self.assertEqual(result["reason"], "image_shape_changed")
        self.assertIsNone(result["T_previous_current"])
        self.assertEqual(estimator._previous.shape, (240, 640))

    def test_hull_and_quadrant_coverage(self):
        estimator = InstanceMotionEstimator({}, self.K)
        spread = np.array([[60, 60], [580, 60], [60, 420], [580, 420]], float)
        self.assertTrue(estimator._distributed(spread, (480, 640)))
        self.assertFalse(estimator._distributed(spread * 0.1, (480, 640)))
        line = np.array([[50, 50], [200, 150], [350, 250], [500, 350]], float)
        self.assertFalse(estimator._distributed(line, (480, 640)))
        _, result, _ = self.run_scene({"min_hull_area_ratio": 0.9})
        self.assertEqual(result["reason"], "insufficient_coverage")

    def test_forward_backward_ratio_and_unique_matches(self):
        estimator = InstanceMotionEstimator({}, self.K)
        rng = np.random.default_rng(4)
        descriptors = rng.integers(0, 256, (16, 32), dtype=np.uint8)
        order = rng.permutation(16)
        pairs = estimator._match(descriptors, descriptors[order])
        self.assertEqual(len(pairs), 16)
        self.assertEqual(len({b for _, b in pairs}), 16)
        self.assertEqual(set(pairs), {(int(old), new) for new, old in enumerate(order)})
        duplicate = np.vstack([descriptors[0], descriptors[0], descriptors[1:]])
        pairs = estimator._match(descriptors, duplicate)
        self.assertNotIn(0, {a for a, _ in pairs})
        self.assertEqual(len(pairs), 15)
        self.assertEqual(estimator._match(descriptors[:1], descriptors), [])

    def test_orb_uses_rgb_and_eroded_unique_masks(self):
        estimator = InstanceMotionEstimator({}, self.K)
        rgb = np.zeros((100, 120, 3), np.uint8)
        rgb[:, :, 0] = 255
        first = np.zeros((100, 120), bool)
        first[10:90, 10:70] = True
        second = np.zeros_like(first)
        second[10:90, 60:110] = True
        calls = []

        class FakeORB:
            def detectAndCompute(self, gray, mask):
                calls.append((gray.copy(), mask.copy()))
                return [cv2.KeyPoint(20.0, 20.0, 10)], np.zeros((1, 32), np.uint8)

        estimator._orb = FakeORB()
        estimator._features(rgb, [(1, first), (2, second)])
        self.assertEqual(len(calls), 2)
        self.assertEqual(int(calls[0][0][0, 0]), 76)
        self.assertEqual(calls[0][1][10, 20], 0)
        self.assertEqual(calls[0][1][20, 20], 255)
        self.assertEqual(calls[0][1][20, 62], 0)
        self.assertEqual(calls[1][1][20, 62], 0)

    def test_actual_orb_blank_image(self):
        estimator = InstanceMotionEstimator({}, self.K)
        rgb = np.zeros((480, 640, 3), np.uint8)
        depth = np.ones((480, 640), np.float32)
        masks = [(1, np.ones(depth.shape, bool))]
        estimator.update(self.stamp, rgb, depth, masks)
        result = estimator.update(self.stamp + self.dt, rgb, depth, masks)
        self.assertEqual(result["reason"], "no_features")

    def test_cheirality_excludes_behind_camera_points(self):
        estimator = InstanceMotionEstimator({}, self.K)
        xyz = np.array([[x, y, 3.0] for x in (-1, 0, 1) for y in (-1, 0, 1)])
        xyz = np.vstack([xyz, xyz])
        projected = xyz @ estimator.K.T
        uv = projected[:, :2] / projected[:, 2:]
        support, inliers, _, _ = estimator._support(
            (np.eye(3), np.array([0, 0, -6.0])), xyz, uv,
            np.repeat([1, 2], 9))
        self.assertEqual(support, [])
        self.assertFalse(inliers.any())

    def test_safety_floors_and_no_map_authorization(self):
        for cfg in ({"min_tracks": 1}, {"min_inliers": 11}, {"min_matches": 11},
                    {"min_track_inliers": 5}, {"ratio": 1.0}, {"min_dt_s": 1.0}):
            with self.subTest(cfg=cfg), self.assertRaises(ValueError):
                InstanceMotionEstimator(cfg, self.K)
        _, result, _ = self.run_scene()
        self.assertNotIn("allow_map_update", result)
        self.assertNotIn("trusted", result)
        self.assertNotIn("keyframe_created", result)

    def background_scene(self, counts=(24, 24), motions=None):
        rgb, depth, _, old, new, expected = self.scene(
            tuple(max(1, count) for count in counts), motions)
        for track, count in enumerate(counts, 1):
            old[track] = tuple(value[:count] for value in old[track])
            new[track] = tuple(value[:count] for value in new[track])
        old[-1], new[-1] = old.pop(2), new.pop(2)
        instance_mask = np.zeros(depth.shape, bool)
        for points in (old[1][0], new[1][0]):
            pixels = np.rint(points).astype(int)
            instance_mask[pixels[:, 1], pixels[:, 0]] = True
        return (rgb, depth, [(1, instance_mask)], ~instance_mask,
                old, new, expected)

    def run_background(self, counts=(24, 24), motions=None, cfg=None, edit=None,
                       gyro_rotation=None):
        rgb, depth, masks, background, old, new, expected = self.background_scene(
            counts, motions)
        if edit is not None:
            edit(depth, old, new)
        estimator = InstanceMotionEstimator(dict(background_enabled=True, **(cfg or {})),
                                             self.K)
        with patch.object(estimator, "_features", side_effect=[old, new]) as extract:
            first = estimator.update(self.stamp, rgb, depth, masks,
                                     background_mask=background)
            result = estimator.update(self.stamp + self.dt, rgb, depth, masks,
                                      background_mask=background,
                                      gyro_rotation=gyro_rotation)
        self.assertEqual(first["reason"], "first_frame")
        self.assertEqual(extract.call_args.args[1][-1][0], -1)
        json.dumps(result, allow_nan=False)
        if not result["valid"]:
            self.assertIsNone(result["T_previous_current"])
        self.assertNotIn(-1, result["inlier_track_ids"])
        return estimator, result, expected

    def test_actual_pnp_instance_background_and_separate_source_ids(self):
        _, result, expected = self.run_background(counts=(6, 20))
        self.assertTrue(result["valid"], result)
        np.testing.assert_allclose(result["T_previous_current"], expected, atol=2e-5)
        self.assertEqual(result["support_mode"], "instance_background")
        self.assertEqual(result["inlier_track_ids"], [1])
        self.assertEqual(result["support_source_ids"], [-1, 1])
        self.assertEqual(result["n_background_sources"], 1)
        self.assertEqual(result["n_background_features"], 20)
        self.assertEqual(result["n_background_matches"], 20)
        self.assertEqual(result["n_background_inliers"], 20)
        self.assertEqual(result["n_matches"], 26)
        self.assertEqual(result["n_inliers"], 26)
        self.assertNotIn("allow_map_update", result)
        self.assertNotIn("trusted", result)

    def test_background_zero_few_and_only_one_kind_of_source_reject(self):
        for instance_count, background_count in ((24, 0), (24, 19), (0, 24), (5, 24)):
            with self.subTest(counts=(instance_count, background_count)):
                def remove_empty(depth, old, new):
                    for source in list(old):
                        if len(old[source][0]) == 0:
                            old.pop(source)
                            new.pop(source)
                _, result, _ = self.run_background(
                    counts=(instance_count, background_count), edit=remove_empty)
                self.assertFalse(result["valid"], result)

    def test_background_depth_zero_does_not_count_as_usable_matches(self):
        def remove_depth(depth, old, new):
            pixels = np.rint(old[-1][0]).astype(int)
            depth[pixels[:, 1], pixels[:, 0]] = 0
        _, result, _ = self.run_background(edit=remove_depth)
        self.assertFalse(result["valid"], result)
        self.assertEqual(result["n_background_matches"], 0)

    def test_background_own_coverage_previous_and_current_required(self):
        for old_cluster, new_cluster in ((True, False), (False, True), (True, True)):
            with self.subTest(previous=old_cluster, current=new_cluster):
                def cluster(depth, old, new):
                    old_uv, descriptors = old[-1]
                    pixels = np.rint(old_uv).astype(int)
                    z = depth[pixels[:, 1], pixels[:, 0]].copy()
                    if old_cluster:
                        old_uv = old_uv * 0.05 + [250, 190]
                        old[-1] = (old_uv, descriptors)
                        pixels = np.rint(old_uv).astype(int)
                        depth[pixels[:, 1], pixels[:, 0]] = z
                    xyz = np.column_stack(((old_uv[:, 0] - 320) * z / 500,
                                           (old_uv[:, 1] - 240) * z / 500, z))
                    if new_cluster != old_cluster:
                        # A zoom-like inconsistent source is also unsafe, even
                        # when pooled instance coverage is broad.
                        current_uv = new[-1][0] * (0.05 if new_cluster else 1)
                        new[-1] = (current_uv, descriptors)
                    else:
                        rotation = cv2.Rodrigues(np.array([0.015, -0.025, 0.012]))[0]
                        current = xyz @ rotation.T + [0.045, -0.018, 0.025]
                        new[-1] = (current[:, :2] / current[:, 2:] * 500 + [320, 240],
                                   descriptors)
                _, result, _ = self.run_background(edit=cluster)
                self.assertFalse(result["valid"], result)

    def test_dense_moving_instance_cannot_outvote_disagreeing_background(self):
        moving = (np.eye(3), np.array([0.35, 0.05, 0]))
        static = (np.eye(3), np.zeros(3))
        _, result, _ = self.run_background(counts=(120, 24), motions=[moving, static])
        self.assertFalse(result["valid"], result)
        self.assertEqual(result["reason"], "no_multitrack_consensus")

    def test_background_ratio_and_configured_safety_floors(self):
        def outliers(depth, old, new):
            new[-1][0][20:] += [90, 60]
        _, result, _ = self.run_background(counts=(24, 40), edit=outliers)
        self.assertFalse(result["valid"], result)
        for cfg in ({"background_min_matches": 25}, {"min_track_inliers": 25},
                    {"min_inliers": 49}):
            with self.subTest(cfg=cfg):
                _, result, _ = self.run_background(cfg=cfg)
                self.assertFalse(result["valid"], result)

    def test_background_ratio_cannot_be_relaxed_below_point_six(self):
        for count, valid in ((24, True), (23, False)):
            with self.subTest(background_inliers=count):
                def outliers(depth, old, new):
                    new[-1][0][count:] += [90, 60]
                _, result, _ = self.run_background(
                    counts=(24, 40), cfg={"min_track_inlier_ratio": 0.1}, edit=outliers)
                self.assertEqual(result["valid"], valid, result)
                if valid:
                    self.assertEqual(result["n_background_inliers"], count)

    def test_background_support_checks_both_views_before_voting(self):
        estimator = InstanceMotionEstimator({"background_enabled": True}, self.K)
        for previous_cluster in (True, False):
            with self.subTest(previous_cluster=previous_cluster):
                extent = 20 if previous_cluster else 220
                uv = np.array([(320 + x, 240 + y)
                               for y in np.linspace(-extent, extent, 5)
                               for x in np.linspace(-extent, extent, 6)])
                xyz = np.column_stack(((uv[:, 0] - 320) * 3 / 500,
                                       (uv[:, 1] - 240) * 3 / 500,
                                       np.full(len(uv), 3.0)))
                translation = np.array([0, 0, -2.8 if previous_cluster else 30])
                current = xyz + translation
                target = current[:, :2] / current[:, 2:] * 500 + [320, 240]
                self.assertEqual(estimator._distributed(uv, (480, 640), background=True),
                                 not previous_cluster)
                self.assertEqual(estimator._distributed(target, (480, 640), background=True),
                                 previous_cluster)
                support, inliers, errors, _ = estimator._support(
                    (np.eye(3), translation), xyz, target, np.full(len(uv), -1),
                    shape=(480, 640))
                self.assertLess(errors.max(), 1e-8)
                self.assertEqual(support, [])
                self.assertFalse(inliers.any())

    def test_background_coverage_floors_and_cheirality(self):
        estimator = InstanceMotionEstimator({"background_enabled": True}, self.K)
        # Wide points in only two image quadrants still fail the background gate.
        top_half = np.array([[20, 20], [620, 20], [20, 230], [620, 230]], float)
        self.assertFalse(estimator._distributed(top_half, (480, 640), background=True))
        narrow_hull = np.array([[270, 180], [370, 180], [270, 300], [370, 300]], float)
        self.assertTrue(estimator._distributed(narrow_hull, (480, 640)))
        self.assertFalse(estimator._distributed(narrow_hull, (480, 640), background=True))
        uv = np.array([(u, v) for v in (50, 150, 330, 430)
                       for u in (50, 150, 250, 390, 490, 590)], float)
        xyz = np.column_stack(((uv[:, 0] - 320) * 3 / 500,
                               (uv[:, 1] - 240) * 3 / 500, np.full(len(uv), 3.0)))
        support, inliers, _, _ = estimator._support(
            (np.eye(3), np.array([0, 0, -6.])), xyz, uv, np.full(len(uv), -1),
            shape=(480, 640))
        self.assertEqual(support, [])
        self.assertFalse(inliers.any())

    def test_background_rms_gate_is_retained(self):
        def add_noise(depth, old, new):
            rng = np.random.default_rng(8)
            for points, _ in new.values():
                points += rng.normal(0, 0.15, points.shape)
        _, result, _ = self.run_background(
            cfg={"max_reprojection_rms_px": 0.02}, edit=add_noise)
        self.assertEqual(result["reason"], "reprojection_rms")

    def test_background_enabled_retains_two_real_track_route(self):
        rgb, depth, masks, old, new, expected = self.scene(counts=(24, 24, 24))
        old[-1], new[-1] = old.pop(3), new.pop(3)
        # Bad background motion is not an independent vote for either object.
        new[-1][0][:] += [90, 60]
        masks = [(track, np.zeros(depth.shape, bool)) for track in (1, 2)]
        estimator = InstanceMotionEstimator({"background_enabled": True}, self.K)
        with patch.object(estimator, "_features", side_effect=[old, new]):
            estimator.update(self.stamp, rgb, depth, masks,
                             background_mask=np.ones(depth.shape, bool))
            result = estimator.update(self.stamp + self.dt, rgb, depth, masks,
                                      background_mask=np.ones(depth.shape, bool))
        self.assertTrue(result["valid"], result)
        self.assertEqual(result["support_mode"], "instance_only")
        self.assertEqual(result["support_source_ids"], [1, 2])
        self.assertEqual(result["inlier_track_ids"], [1, 2])
        self.assertEqual(result["n_background_inliers"], 0)
        np.testing.assert_allclose(result["T_previous_current"], expected, atol=2e-5)

    def test_background_keeps_all_original_motion_gates(self):
        for cfg, gyro, reason in (
                ({"max_velocity_m_s": 0.01}, None, "translation_limit"),
                ({"max_translation_m": 0.01}, None, "translation_limit"),
                ({"max_angular_rate_rad_s": 0.01}, None, "rotation_limit"),
                ({"max_rotation_rad": 0.01}, None, "rotation_limit"),
                ({}, np.zeros((3, 3)), "invalid_gyro_rotation"),
                ({}, cv2.Rodrigues(np.array([0.4, 0, 0]))[0], "gyro_innovation")):
            with self.subTest(cfg=cfg, reason=reason):
                _, result, _ = self.run_background(cfg=cfg, gyro_rotation=gyro)
                self.assertEqual(result["reason"], reason)

    def test_background_disabled_default_is_framewise_identical(self):
        rgb, depth, masks, old, new, _ = self.scene()
        outputs = []
        for cfg, background in (({}, None), ({"background_enabled": False},
                                           np.zeros(depth.shape, bool))):
            estimator = InstanceMotionEstimator(cfg, self.K)
            with patch.object(estimator, "_features", side_effect=[old, new]) as extract:
                frames = [estimator.update(self.stamp, rgb, depth, masks,
                                           background_mask=background),
                          estimator.update(self.stamp + self.dt, rgb, depth, masks,
                                           background_mask=background)]
                self.assertEqual(len(extract.call_args.args[1]), 2)
            outputs.append(frames)
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(outputs[0][1]["support_mode"], "instance_only")
        self.assertEqual(outputs[0][1]["support_source_ids"], [1, 2])

    def test_invalid_background_mask_is_transactional(self):
        rgb, depth, masks, background, old, _, _ = self.background_scene()
        estimator = InstanceMotionEstimator({"background_enabled": True}, self.K)
        invalid = [np.zeros(depth.shape, np.uint8), np.full(depth.shape, np.nan),
                   np.zeros(depth.shape[0], bool), np.zeros((1, 1), bool),
                   background.tolist(), np.ones(depth.shape, bool)]
        with patch.object(estimator, "_features", return_value=old) as extract:
            estimator.update(self.stamp, rgb, depth, masks, background_mask=background)
            previous = estimator._previous
            for mask in invalid:
                with self.subTest(mask_type=type(mask), shape=np.shape(mask)):
                    result = estimator.update(self.stamp + self.dt, rgb, depth, masks,
                                              background_mask=mask)
                    self.assertEqual(result["reason"], "invalid_background_mask")
                    self.assertIs(estimator._previous, previous)
            self.assertEqual(extract.call_count, 1)

    def test_reserved_background_id_cannot_be_supplied_as_object(self):
        rgb = np.zeros((40, 50, 3), np.uint8)
        depth = np.ones((40, 50), np.float32)
        estimator = InstanceMotionEstimator({"background_enabled": True}, self.K)
        for track in (-1, 0, -2, True, np.bool_(True)):
            with self.subTest(track=track):
                result = estimator.update(self.stamp, rgb, depth,
                                          [(track, np.ones(depth.shape, bool))])
                self.assertEqual(result["reason"], "invalid_masks")
                self.assertIsNone(estimator._previous)

    def test_background_config_type_nan_shape_and_floors(self):
        for value in (False, True, np.bool_(False)):
            InstanceMotionEstimator({"background_enabled": value}, self.K)
        invalid = ({"background_enabled": value}
                   for value in (0, 1, "false", None, np.nan, [], np.array([False])))
        for cfg in list(invalid) + [
                {"background_min_matches": 19}, {"background_min_matches": 20.5},
                {"background_min_matches": True}, {"background_min_matches": np.nan},
                {"background_min_hull_ratio": 0.09},
                {"background_min_hull_ratio": np.inf},
                {"background_min_hull_ratio": np.array([0.1])},
                {"background_min_quadrants": 2}, {"background_min_quadrants": 5}]:
            with self.subTest(cfg=cfg), self.assertRaises(ValueError):
                InstanceMotionEstimator(cfg, self.K)

    def test_background_extraction_masks_are_disjoint_after_erosion(self):
        estimator = InstanceMotionEstimator({"background_enabled": True}, self.K)
        rgb = np.zeros((100, 120, 3), np.uint8)
        instance = np.zeros((100, 120), bool)
        instance[10:90, 10:55] = True
        calls = []

        class FakeORB:
            def detectAndCompute(self, gray, mask):
                calls.append(mask.copy())
                point = (20.0, 20.0) if len(calls) == 1 else (90.0, 50.0)
                return [cv2.KeyPoint(*point, 10)], np.zeros((1, 32), np.uint8)

        estimator._orb = FakeORB()
        first = estimator.update(self.stamp, rgb, np.ones(instance.shape, np.float32),
                                 [(7, instance)], background_mask=~instance)
        self.assertFalse(np.any(calls[0] & calls[1]))
        self.assertFalse(np.any(calls[1][instance]))
        self.assertEqual(set(estimator._previous.features), {-1, 7})
        self.assertEqual(first["n_background_features"], 1)

    def run_midpoint_scene(self, background, displacement):
        rgb, depth, masks, bg_mask, old, new, _ = self.background_scene()
        if not background:
            old[2], new[2] = old.pop(-1), new.pop(-1)
            masks.append((2, bg_mask))
        estimator = InstanceMotionEstimator({"background_enabled": background}, self.K)
        rng = np.random.default_rng(117)
        depth[:] = np.nan
        for source, (uv, descriptors) in old.items():
            z = rng.uniform(6, 7, len(uv))
            pixels = np.rint(uv).astype(int)
            depth[pixels[:, 1], pixels[:, 0]] = z
            xyz = np.column_stack(((uv[:, 0] - 320) * z / 500,
                                   (uv[:, 1] - 240) * z / 500, z))
            if source != 1:
                xyz[:, 0] += displacement
            new[source] = (xyz[:, :2] / xyz[:, 2:] * 500 + [320, 240], descriptors.copy())
        with patch.object(estimator, "_features", side_effect=[old, new]), \
                patch.object(estimator, "_fit", wraps=estimator._fit) as fits:
            estimator.update(self.stamp, rgb, depth, masks,
                             background_mask=bg_mask if background else None)
            result = estimator.update(self.stamp + self.dt, rgb, depth, masks,
                                      background_mask=bg_mask if background else None)
        # Recompute the actual pooled and per-source fits, independently of which
        # candidates the ambiguity gate compares. BF matching and PnP are real.
        poses = [estimator._fit(*call.args) for call in fits.call_args_list[:3]]
        self.assertEqual(len(poses), 3)
        self.assertTrue(all(pose is not None for pose in poses))
        json.dumps(result, allow_nan=False)
        return estimator, result, poses

    def test_competing_source_fits_cannot_hide_behind_pooled_midpoint(self):
        for background in (False, True):
            with self.subTest(background=background):
                estimator, result, poses = self.run_midpoint_scene(background, 0.035)
                pooled, first, second = poses
                threshold = estimator.cfg["ambiguity_translation_m"]
                self.assertLess(np.linalg.norm(pooled[1] - first[1]), threshold)
                self.assertLess(np.linalg.norm(pooled[1] - second[1]), threshold)
                self.assertGreater(np.linalg.norm(first[1] - second[1]), threshold)
                self.assertEqual(result["n_matches"], 48)
                self.assertFalse(result["valid"], result)
                self.assertEqual(result["reason"], "ambiguous_motion")
                self.assertIsNone(result["T_previous_current"])

    def test_nearly_identical_source_fits_remain_valid(self):
        for background in (False, True):
            with self.subTest(background=background):
                estimator, result, poses = self.run_midpoint_scene(background, 0.005)
                for index, first in enumerate(poses):
                    for second in poses[index + 1:]:
                        self.assertLess(np.linalg.norm(first[1] - second[1]),
                                        estimator.cfg["ambiguity_translation_m"])
                        self.assertLess(estimator._angle(first[0] @ second[0].T),
                                        estimator.cfg["ambiguity_rotation_rad"])
                self.assertTrue(result["valid"], result)
                self.assertEqual(result["support_mode"],
                                 "instance_background" if background else "instance_only")


if __name__ == "__main__":
    unittest.main()
