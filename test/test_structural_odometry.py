import math
import unittest
from unittest.mock import patch

import numpy as np

from mono_semantic_slam.structural_odometry import (
    STATE_DEGRADED,
    STATE_LOST,
    STATE_TRACKING,
    GyroIntegrator,
    PoseEstimate,
    StructuralOdometry,
    exp_so3,
)
from mono_semantic_slam.structural_scan import (
    CornerObservation,
    PlanePatch,
    StructuralScan,
    transform_scan,
)


RICH_POINTS = np.array([[0.0, 0.0, 2.0],
                        [1.0, 0.0, 2.0],
                        [0.0, 1.0, 2.0]])


def corner_scan(points=RICH_POINTS, stamp=0.0, kind="wall_wall_floor"):
    return StructuralScan(
        stamp=stamp, image_shape=(480, 640),
        corners=[CornerObservation(kind, np.asarray(p, dtype=float), -1, -1, 0.03)
                 for p in points])


def wall_patch(center_y=0.0):
    points = np.array([[2.0, center_y + y, z]
                       for y in np.linspace(-1.0, 1.0, 5)
                       for z in np.linspace(1.0, 3.0, 5)])
    return PlanePatch(
        class_id=92, class_name="wall", normal=np.array([1.0, 0.0, 0.0]),
        d=2.0, points=points, centroid=np.mean(points, axis=0),
        basis=np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        extents=np.array([1.0, 1.0]), n_inliers=len(points), inlier_ratio=1.0,
        sigma_d=0.01, bbox=(0, 0, 10, 10))


def wall_scan(rich, stamp):
    corners = [CornerObservation("wall_wall_floor", p.copy(), -1, -1, 0.03)
               for p in RICH_POINTS] if rich else []
    return StructuralScan(stamp=stamp, image_shape=(480, 640),
                          planes=[wall_patch()], corners=corners)


def scan_at_pose(world_scan, T):
    return transform_scan(world_scan, np.linalg.inv(T))


class GyroIntegratorTest(unittest.TestCase):
    def test_rounded_usb_extrinsic_preserves_so3_over_long_product(self):
        rounded = np.array([[0., 0., 1.], [.9983, .059, 0.], [-.059, .9983, 0.]])
        expected = rounded.copy()
        expected[1:] /= np.hypot(.9983, .059)
        for omega in (np.zeros(3), np.array([.2, -.1, .3])):
            with self.subTest(omega=omega):
                gyro = GyroIntegrator({"gyro_buffer": 4})
                gyro.set_extrinsic(rounded)
                np.testing.assert_allclose(gyro.R_e, expected, rtol=0., atol=1e-14)
                self.assertAlmostEqual(np.linalg.det(gyro.R_e), 1., places=14)
                gyro.add(0., omega, [0., 0., 9.81])
                product = np.eye(3)
                for i in range(1, 1001):
                    gyro.add(i * .02, omega, [0., 0., 9.81])
                    relative, coverage = gyro.relative_rotation((i - 1) * .02, i * .02)
                    self.assertIsNotNone(relative)
                    self.assertAlmostEqual(coverage, 1.)
                    np.testing.assert_allclose(relative.T @ relative, np.eye(3),
                                               rtol=0., atol=1e-14)
                    self.assertAlmostEqual(np.linalg.det(relative), 1., places=13)
                    product = product @ relative
                np.testing.assert_allclose(product.T @ product, np.eye(3),
                                           rtol=0., atol=1e-10)
                self.assertAlmostEqual(np.linalg.det(product), 1., places=10)
                np.testing.assert_allclose(product, expected @ exp_so3(omega * 20.) @ expected.T,
                                           rtol=0., atol=1e-10)

    def test_invalid_extrinsic_rejected_without_replacing_rotation(self):
        gyro = GyroIntegrator({})
        valid = exp_so3(np.array([.2, -.3, .4]))
        gyro.set_extrinsic(valid)
        invalid = [np.diag([1., 1., -1.]), np.zeros((3, 3)),
                   np.diag([1., 1., 0.]), np.eye(3) * 1.01,
                   np.array([[1., .1, 0.], [0., 1., 0.], [0., 0., 1.]]),
                   np.eye(4), np.ones(9), np.ones((1, 9)), [[1., 0.], [0.]],
                   None, "invalid"]
        for value in (np.nan, np.inf, -np.inf):
            matrix = np.eye(3)
            matrix[0, 0] = value
            invalid.append(matrix)
        for matrix in invalid:
            with self.subTest(matrix=matrix):
                with self.assertRaises(ValueError):
                    gyro.set_extrinsic(matrix)
                np.testing.assert_array_equal(gyro.R_e, valid)

    def test_default_identity_and_exact_rotations_are_unchanged(self):
        gyro = GyroIntegrator({})
        np.testing.assert_array_equal(gyro.R_e, np.eye(3))
        for rotation in (np.eye(3), exp_so3(np.array([.2, -.3, .4]))):
            with self.subTest(rotation=rotation):
                gyro.set_extrinsic(rotation)
                np.testing.assert_array_equal(gyro.R_e, rotation)
                self.assertFalse(np.shares_memory(gyro.R_e, rotation))


class StructuralOdometryTest(unittest.TestCase):
    def test_instance_motion_hint_is_only_prediction_not_geometry(self):
        odom = StructuralOdometry({})
        odom.update(wall_scan(False, 0.), None, 0.)
        hint = np.eye(4)
        hint[1, 3] = .02
        captured = []
        associate = odom._associate
        def record(scan, world, **kwargs):
            captured.append(world)
            return associate(scan, world, **kwargs)
        with patch.object(odom, "_associate", side_effect=record):
            est = odom.update(wall_scan(False, .1), None, .1, motion_hint=hint)
        self.assertAlmostEqual(captured[0].planes[0].centroid[1], .02)
        self.assertFalse(est.allow_map_update)
        self.assertNotEqual(est.state, STATE_TRACKING)

    def test_invalid_hint_rejected_and_fast_hint_not_used(self):
        odom = StructuralOdometry({})
        odom.update(wall_scan(False, 0.), None, 0.)
        with self.assertRaises(ValueError):
            odom.update(wall_scan(False, .1), None, .1, motion_hint=np.zeros((4, 4)))
        fast = np.eye(4)
        fast[1, 3] = 10.
        with patch.object(odom, "_associate", wraps=odom._associate) as associate:
            odom.update(wall_scan(False, .1), None, .1, motion_hint=fast)
        self.assertAlmostEqual(associate.call_args.args[1].planes[0].centroid[1], 0.)

    def test_first_frame_is_private_and_gravity_rotation_is_correct(self):
        scan = corner_scan([[0.0, 0.0, 2.0]])
        est = StructuralOdometry({}).update(scan, None, 1.0)
        self.assertEqual(est.state, STATE_DEGRADED)
        self.assertFalse(est.allow_map_update)
        self.assertFalse(est.keyframe_created)
        self.assertFalse(est.trusted)
        self.assertEqual(est.gyro_coverage, 0.0)
        self.assertTrue(math.isnan(est.rms))

        odom = StructuralOdometry({})
        for up in (np.array([0.0, -1.0, 0.0]),
                   np.array([0.2, -0.3, 1.0]),
                   np.array([1e-7, 0.0, 1.0]),
                   np.array([0.0, 0.0, 1.0])):
            up = up / np.linalg.norm(up)
            R = odom._gravity_rotation(up)
            np.testing.assert_allclose(R @ up, [0.0, 0.0, 1.0], atol=1e-10)
            np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-10)
            self.assertAlmostEqual(np.linalg.det(R), 1.0, places=10)

    def test_gravity_yaw_is_stable_through_vertical_singularity(self):
        odom = StructuralOdometry({})
        rotations = []
        for tilt in (-1e-6, 0.0, 1e-6):
            up = np.array([math.sin(tilt), 0.0, math.cos(tilt)])
            rotations.append(odom._gravity_rotation(up))
        self.assertLess(np.linalg.norm(rotations[1] - rotations[0]), 1e-4)
        self.assertLess(np.linalg.norm(rotations[2] - rotations[1]), 1e-4)

    def test_fixed_scale_six_mode_spectrum_and_nullspace_covariance(self):
        odom = StructuralOdometry({})
        J = np.hstack([np.eye(3), np.zeros((3, 3))])
        aux = (np.zeros(3), J, np.ones(3), np.ones(3))
        _weak_dir, ratio, cov = odom._analyze(J.T @ J, aux)
        self.assertEqual(ratio, 0.0)
        np.testing.assert_allclose(odom._last_spectrum,
                                   [1.0, 1.0, 1.0, 0.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(np.diag(cov)[:3], np.ones(3), atol=1e-12)
        self.assertTrue(np.all(np.diag(cov)[3:] >= odom.unobservable_cov))

        J_gyro = np.hstack([np.zeros((3, 3)), np.eye(3)])
        J_joint = np.vstack([J, J_gyro])
        aux_joint = (np.zeros(6), J_joint, np.ones(6), np.ones(6))
        _weak_dir, joint_ratio, joint_cov = odom._analyze(J_joint.T @ J_joint, aux_joint)
        self.assertAlmostEqual(joint_ratio, 1.0, places=12)
        np.testing.assert_allclose(odom._last_spectrum, np.ones(6), atol=1e-12)
        np.testing.assert_allclose(joint_cov, np.eye(6), atol=1e-10)

    def test_single_corner_never_gets_map_permission(self):
        odom = StructuralOdometry({})
        scan = corner_scan([[0.0, 0.0, 2.0]])
        odom.update(scan, None, 0.0)
        est = odom.update(scan, None, 0.1)
        self.assertEqual(est.state, STATE_DEGRADED)
        self.assertEqual(est.n_posterior_inliers, 1)
        self.assertEqual(est.n_independent_inliers, 1)
        self.assertEqual(est.independent_weak_ratio, 0.0)
        self.assertFalse(est.allow_map_update)
        self.assertFalse(est.keyframe_created)

    def test_collinear_corners_cannot_write_or_recover(self):
        odom = StructuralOdometry({"lost_grace_s": 0.0})
        scan = corner_scan([[0.0, 0.0, 2.0], [1.0, 0.0, 2.0], [2.0, 0.0, 2.0]])
        odom.update(scan, None, 0.0)
        degraded = odom.update(scan, None, 0.1)
        self.assertEqual(degraded.state, STATE_DEGRADED)
        self.assertLess(degraded.independent_weak_ratio, odom.weak_info_ratio)
        self.assertFalse(degraded.allow_map_update)
        lost = odom.update(StructuralScan(0.2, (480, 640)), None, 0.2)
        self.assertEqual(lost.state, STATE_LOST)
        recovered = odom.update(scan, None, 0.3)
        self.assertEqual(recovered.state, STATE_DEGRADED)
        self.assertEqual(recovered.decision_reason, "acquisition_reseed_weak_recovery")
        self.assertFalse(recovered.allow_map_update)

    def test_acquisition_restarts_after_unrelated_weak_seed(self):
        odom = StructuralOdometry({})
        seed = corner_scan([[10.0, 0.0, 2.0]], kind="door_corner")
        odom.update(seed, None, 0.0)
        first = odom.update(wall_scan(True, 1.1), None, 1.1)
        self.assertEqual(first.decision_reason, "acquisition_reseed_no_match")
        self.assertFalse(first.allow_map_update)
        self.assertEqual(first.keyframe_id, 0)
        validation = odom.update(wall_scan(True, 1.2), None, 1.2)
        self.assertEqual(validation.decision_reason, "recovery_validation")
        self.assertFalse(validation.allow_map_update)
        accepted = odom.update(wall_scan(True, 1.3), None, 1.3)
        self.assertEqual(accepted.state, STATE_TRACKING)
        self.assertTrue(accepted.allow_map_update)
        self.assertTrue(accepted.keyframe_created)

    def test_trusted_map_is_not_rebased_to_unrelated_geometry(self):
        odom = StructuralOdometry({"lost_grace_s": 0.0})
        odom.update(corner_scan(), None, 0.0)
        odom.update(corner_scan(), None, 0.1)
        trusted = odom._trusted_ref
        pose = odom.T.copy()
        for i in range(3):
            est = odom.update(corner_scan(RICH_POINTS + [10.0, 0.0, 0.0]),
                              None, 0.2 + i * 0.1)
            self.assertEqual(est.state, STATE_LOST)
            self.assertFalse(est.allow_map_update)
            self.assertIs(odom._trusted_ref, trusted)
            np.testing.assert_allclose(est.T, pose)
        self.assertEqual(odom._acquisition_epoch, 0)

    def test_weak_tangential_step_is_removed_before_motion_gate(self):
        odom = StructuralOdometry({})
        scan = wall_scan(False, 0.0)
        odom.update(scan, None, 0.0)
        original = odom._optimize

        def perturbed(*args):
            T, cost, rms, H, aux = original(*args)
            T[1, 3] += 10.0   # along the wall: no measured translation
            return T, cost, rms, H, aux

        with patch.object(odom, "_optimize", side_effect=perturbed):
            est = odom.update(scan, None, 0.1)
        self.assertEqual(est.state, STATE_DEGRADED)
        self.assertFalse(est.allow_map_update)
        self.assertAlmostEqual(est.raw_translation_innovation_m, 10.0)
        self.assertLess(est.translation_innovation_m, 1e-6)
        np.testing.assert_allclose(est.T[:3, 3], 0.0, atol=1e-6)

    def test_noncollinear_structure_recovers_with_consecutive_validation(self):
        odom = StructuralOdometry({"lost_grace_s": 0.0, "recovery_consecutive": 2})
        scan = corner_scan()
        odom.update(scan, None, 0.0)
        tracking = odom.update(scan, None, 0.1)
        self.assertEqual(tracking.state, STATE_TRACKING)
        self.assertTrue(tracking.allow_map_update)
        self.assertTrue(tracking.keyframe_created)
        self.assertTrue(tracking.independent_trusted)
        self.assertEqual(tracking.geometry_spectrum.shape, (6,))
        self.assertEqual(tracking.joint_spectrum.shape, (6,))
        odom.update(StructuralScan(0.2, (480, 640)), None, 0.2)
        first = odom.update(scan, None, 0.3)
        self.assertEqual(first.state, STATE_LOST)
        self.assertEqual(first.decision_reason, "recovery_validation")
        self.assertEqual(first.recovery_streak, 1)
        self.assertFalse(first.allow_map_update)
        second = odom.update(scan, None, 0.4)
        self.assertEqual(second.state, STATE_TRACKING)
        self.assertEqual(second.decision_reason, "recovered")
        self.assertTrue(second.allow_map_update)
        self.assertTrue(second.trusted)

    def test_door_only_geometry_does_not_self_certify(self):
        odom = StructuralOdometry({})
        scan = corner_scan(kind="door_corner")
        odom.update(scan, None, 0.0)
        est = odom.update(scan, None, 0.1)
        self.assertEqual(est.n_posterior_inliers, 3)
        self.assertEqual(est.n_independent_inliers, 0)
        self.assertFalse(est.independent_trusted)
        self.assertFalse(est.allow_map_update)

    def test_temporary_reference_window_admits_new_structure(self):
        odom = StructuralOdometry({"reference_window_size": 4})
        first = odom.update(wall_scan(False, 0.0), None, 0.0)
        self.assertFalse(first.allow_map_update)
        second = odom.update(wall_scan(True, 0.1), None, 0.1)
        self.assertEqual(second.n_plane_matches, 1)
        self.assertEqual(second.n_corner_matches, 0)
        self.assertFalse(second.allow_map_update)
        third = odom.update(wall_scan(True, 0.2), None, 0.2)
        self.assertEqual(third.n_corner_matches, 3)
        self.assertEqual(third.n_corner_inliers, 3)
        self.assertEqual(third.state, STATE_TRACKING)
        self.assertTrue(third.allow_map_update)
        for i in range(3, 9):
            est = odom.update(wall_scan(True, i * 0.1), None, i * 0.1)
            self.assertEqual(est.n_corner_matches, 3)
            self.assertLessEqual(len(odom._temp_refs), 4)
            self.assertLessEqual(len(odom._references()), 5)

    def test_plane_association_requires_finite_support_overlap(self):
        odom = StructuralOdometry({})
        ref = StructuralScan(0.0, (10, 10), planes=[wall_patch()])
        odom.ref_scan = ref
        odom.ref_T = np.eye(4)
        overlap = StructuralScan(0.1, (10, 10), planes=[wall_patch(0.5)])
        distant = StructuralScan(0.1, (10, 10), planes=[wall_patch(10.0)])
        self.assertEqual(len(odom._associate(overlap, overlap)["planes"]), 1)
        self.assertEqual(len(odom._associate(distant, distant)["planes"]), 0)

    def test_cross_reference_assignment_is_one_to_one_and_deterministic(self):
        odom = StructuralOdometry({})
        ref = corner_scan([[0.0, 0.0, 2.0]])
        odom._add_temp_reference(ref, np.eye(4), 0.0)
        odom._add_temp_reference(ref, np.eye(4), 0.1)
        current = corner_scan([[0.0, 0.0, 2.0]])
        first = odom._associate(current, current)["corners"]
        second = odom._associate(current, current)["corners"]
        self.assertEqual(len(first), 1)
        self.assertEqual(len(second), 1)
        self.assertIs(first[0][1], second[0][1])
        self.assertIs(first[0][1], odom._temp_refs[-1].scan.corners[0])

    def test_single_reference_candidate_does_not_mix_reference_geometry(self):
        odom = StructuralOdometry({"reference_strategy": "single_reference"})
        first = corner_scan()
        second = corner_scan(RICH_POINTS + [0.02, 0., 0.])
        odom._add_temp_reference(first, np.eye(4), 0.0)
        odom._add_temp_reference(second, np.eye(4), 0.1)
        odom.prev_stamp = 0.1
        current = corner_scan([RICH_POINTS[0], RICH_POINTS[1] + [0.02, 0., 0.],
                               RICH_POINTS[2] + [0.02, 0., 0.]], stamp=0.2)
        selected, candidates = odom._select_reference(current, current, np.eye(4), None)
        self.assertEqual(len(candidates), 2)
        self.assertIsNotNone(selected)
        matches = odom._associate(current, current, references=[selected])
        self.assertEqual(len(matches["corners"]), 3)
        selected_ids = {id(c) for c in selected.scan.corners}
        self.assertTrue(all(id(m[1]) in selected_ids for m in matches["corners"]))

    def test_single_reference_empty_candidates_and_invalid_strategy(self):
        odom = StructuralOdometry({"reference_strategy": "single_reference"})
        selected, candidates = odom._select_reference(corner_scan(), corner_scan(), np.eye(4), None)
        self.assertIsNone(selected)
        self.assertEqual(candidates, [])
        with self.assertRaises(ValueError):
            StructuralOdometry({"reference_strategy": "invalid"})

    def test_single_reference_reuses_selected_solve_without_changing_decisions(self):
        class RecomputedOdometry(StructuralOdometry):
            def _reuse_reference_solution(self, solution, T_pred, R_tgt):
                matches, _ = solution
                scan = self.current_scan
                return matches, self._optimize(scan, matches, T_pred, R_tgt)

        cached = StructuralOdometry({"reference_strategy": "single_reference"})
        recomputed = RecomputedOdometry({"reference_strategy": "single_reference"})
        for t, offset in ((0., 0.), (.1, .02), (.2, .04), (.3, .06)):
            scan = corner_scan(RICH_POINTS + [offset, 0., 0.], stamp=t)
            recomputed.current_scan = scan
            with patch.object(cached, "_optimize", wraps=cached._optimize) as solve:
                actual = cached.update(scan, None, t)
            expected = recomputed.update(scan, None, t)
            self.assertEqual(solve.call_count, 0)
            self.assertEqual(actual.state, expected.state)
            self.assertEqual(actual.decision_reason, expected.decision_reason)
            self.assertEqual(actual.allow_map_update, expected.allow_map_update)
            self.assertEqual(actual.keyframe_id, expected.keyframe_id)
            self.assertEqual(actual.selected_reference_serial, expected.selected_reference_serial)
            np.testing.assert_allclose(actual.T, expected.T, atol=1e-12)
            np.testing.assert_allclose(actual.cov, expected.cov, atol=1e-12)

    def test_bidirectional_support_rejects_tilt_hidden_by_small_patch(self):
        reference = wall_scan(False, 0.)
        current = wall_scan(False, .1)
        p = current.planes[0]
        center = p.centroid.copy()
        R = exp_so3(np.array([0., 0., .15]))
        p.points = (p.points - center) @ R.T * .05 + center
        p.normal = R @ p.normal
        p.d = float(p.normal @ center)
        p.basis = p.basis @ R.T
        p.extents *= .05
        baseline = StructuralOdometry({})
        baseline._add_temp_reference(reference, np.eye(4), 0.)
        self.assertEqual(len(baseline._associate(current, current)["planes"]), 1)
        gated = StructuralOdometry({"assoc_plane_bidir_rms_m": .05})
        gated._add_temp_reference(reference, np.eye(4), 0.)
        forward, reverse = gated._plane_pair_rms(reference.planes[0], p)
        self.assertLess(forward, .05)
        self.assertGreater(reverse, .05)
        self.assertEqual(gated._associate(current, current)["planes"], [])

    def test_single_reference_solves_each_candidate_only_once(self):
        odom = StructuralOdometry({"reference_strategy": "single_reference"})
        odom.update(corner_scan(), None, 0.)
        original = StructuralOdometry._optimize
        with patch.object(StructuralOdometry, "_optimize", autospec=True,
                          side_effect=original) as solve:
            estimate = odom.update(corner_scan(stamp=.1), None, .1)
        nonempty = sum(c["matches"] > 0 for c in estimate.reference_candidates)
        self.assertGreater(nonempty, 0)
        self.assertEqual(solve.call_count, nonempty)

    def test_bidirectional_support_uses_prediction_and_keeps_overlap_gate(self):
        odom = StructuralOdometry({"assoc_plane_bidir_rms_m": .04})
        world = wall_scan(False, 0.)
        odom._add_temp_reference(world, np.eye(4), 0.)
        T = np.eye(4)
        T[:3, :3] = exp_so3(np.array([0., .1, 0.]))
        T[:3, 3] = [.1, .2, .3]
        camera = scan_at_pose(world, T)
        predicted = transform_scan(camera, T)
        self.assertEqual(len(odom._associate(camera, predicted)["planes"]), 1)
        distant = StructuralScan(.1, (480, 640), planes=[wall_patch(10.)])
        self.assertEqual(odom._associate(distant, distant)["planes"], [])
        shifted = wall_scan(False, .1)
        shifted.planes[0].points[:, 0] += .06
        shifted.planes[0].centroid[0] += .06
        shifted.planes[0].d += .06
        self.assertEqual(odom._associate(shifted, shifted)["planes"], [])
        self.assertEqual(len(odom._associate(shifted, shifted, wide=True)["planes"]), 1)

    def test_bidirectional_support_rejects_invalid_inputs_and_config(self):
        odom = StructuralOdometry({"assoc_plane_bidir_rms_m": .05})
        ref, cur = wall_patch(), wall_patch()
        cur.points[0, 0] = np.nan
        self.assertTrue(np.isinf(max(odom._plane_pair_rms(ref, cur))))
        cur.points = np.empty((0, 3))
        self.assertTrue(np.isinf(max(odom._plane_pair_rms(ref, cur))))
        for value in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                StructuralOdometry({"assoc_plane_bidir_rms_m": value})

    def test_single_reference_rich_sequence_still_requires_map_evidence(self):
        odom = StructuralOdometry({"reference_strategy": "single_reference"})
        self.assertFalse(odom.update(corner_scan(), None, 0.0).allow_map_update)
        est = odom.update(corner_scan(stamp=0.1), None, 0.1)
        self.assertEqual(est.state, STATE_TRACKING)
        self.assertGreaterEqual(est.selected_reference_serial, 0)
        self.assertEqual(len(est.reference_candidates), 1)
        weak = StructuralOdometry({"reference_strategy": "single_reference"})
        for t in (0., 0.1, 0.2):
            est = weak.update(corner_scan(kind="door_corner", stamp=t), None, t)
            self.assertFalse(est.allow_map_update)

    def test_innovation_is_correction_to_prediction(self):
        odom = StructuralOdometry({})
        world = corner_scan()
        odom.update(world, None, 0.0)
        odom.update(world, None, 0.1)
        odom.velocity = np.array([0.1, 0.0, 0.0])
        T = np.eye(4)
        T[0, 3] = 0.01
        est = odom.update(scan_at_pose(world, T), None, 0.2)
        self.assertEqual(est.state, STATE_TRACKING)
        self.assertAlmostEqual(est.translation_innovation_m, 0.0, places=7)
        self.assertAlmostEqual(est.rotation_innovation_rad, 0.0, places=7)
        np.testing.assert_allclose(est.T[:3, 3], T[:3, 3], atol=1e-7)

    def test_time_normalized_translation_and_rotation_innovation_reject(self):
        world = corner_scan()
        odom = StructuralOdometry({"max_velocity_mps": 0.05, "immediate_innovation_loss": False})
        odom.update(world, None, 0.0)
        odom.update(world, None, 0.1)
        T = np.eye(4)
        T[0, 3] = 0.01
        est = odom.update(scan_at_pose(world, T), None, 0.2)
        self.assertEqual(est.state, STATE_DEGRADED)
        self.assertIn("velocity", est.decision_reason)
        self.assertGreater(est.translation_innovation_mps, 0.05)
        self.assertFalse(est.allow_map_update)

        odom = StructuralOdometry({"max_angular_velocity_radps": 0.05, "immediate_innovation_loss": False})
        odom.update(world, None, 0.0)
        odom.update(world, None, 0.1)
        T = np.eye(4)
        T[:3, :3] = exp_so3(np.array([0.0, 0.0, 0.01]))
        est = odom.update(scan_at_pose(world, T), None, 0.2)
        self.assertEqual(est.state, STATE_DEGRADED)
        self.assertIn("angular_velocity", est.decision_reason)
        self.assertGreater(est.rotation_innovation_radps, 0.05)
        self.assertFalse(est.allow_map_update)

    def test_bad_frame_is_quarantined_then_good_frames_recover_same_map(self):
        odom = StructuralOdometry({"max_velocity_mps": 0.05, "immediate_innovation_loss": False})
        world = corner_scan()
        odom.update(world, None, 0.0)
        odom.update(world, None, 0.1)
        trusted = odom._trusted_ref
        before = len(odom._temp_refs)
        T_bad = np.eye(4)
        T_bad[0, 3] = 0.01
        bad = odom.update(scan_at_pose(world, T_bad), None, 0.2)
        self.assertEqual(bad.state, STATE_DEGRADED)
        self.assertFalse(bad.allow_map_update)
        self.assertIs(odom._trusted_ref, trusted)
        self.assertEqual(len(odom._temp_refs), before)
        np.testing.assert_allclose(bad.T, np.eye(4), atol=1e-8)
        validation = odom.update(world, None, 0.3)
        self.assertEqual(validation.decision_reason, "recovery_validation")
        self.assertFalse(validation.allow_map_update)
        self.assertIs(odom._trusted_ref, trusted)
        recovered = odom.update(world, None, 0.4)
        self.assertEqual(recovered.state, STATE_TRACKING)
        self.assertEqual(recovered.acquisition_epoch, 0)
        np.testing.assert_allclose(recovered.T, np.eye(4), atol=1e-8)

    def test_repeated_bad_frames_timeout_without_reference_or_map_changes(self):
        odom = StructuralOdometry({"max_velocity_mps": 0.05, "lost_grace_s": 0.25,
                                   "immediate_innovation_loss": False})
        world = corner_scan()
        odom.update(world, None, 0.0)
        odom.update(world, None, 0.1)
        trusted = odom._trusted_ref
        before = len(odom._temp_refs)
        T_bad = np.eye(4)
        T_bad[0, 3] = 0.01
        cov = odom.cov.copy()
        for t in (0.2, 0.3, 0.4):
            est = odom.update(scan_at_pose(world, T_bad), None, t)
            self.assertFalse(est.allow_map_update)
            self.assertIs(odom._trusted_ref, trusted)
            self.assertEqual(len(odom._temp_refs), before)
            self.assertGreaterEqual(np.min(np.linalg.eigvalsh(est.cov - cov)), -1e-8)
            cov = est.cov.copy()
        self.assertEqual(est.state, STATE_LOST)
        self.assertTrue(est.decision_reason.endswith("timeout"))

    def test_default_preserves_immediate_innovation_loss(self):
        odom = StructuralOdometry({"max_velocity_mps": 0.05})
        world = corner_scan()
        odom.update(world, None, 0.0)
        odom.update(world, None, 0.1)
        trusted = odom._trusted_ref
        pose = np.eye(4)
        pose[0, 3] = 0.01
        est = odom.update(scan_at_pose(world, pose), None, 0.2)
        self.assertEqual(est.state, STATE_LOST)
        self.assertFalse(est.allow_map_update)
        self.assertIs(odom._trusted_ref, trusted)

    def test_grace_uses_source_seconds_and_distinguishes_reasons(self):
        odom = StructuralOdometry({"lost_grace_s": 0.25})
        world = corner_scan()
        odom.update(world, None, 0.0)
        odom.update(world, None, 0.1)
        unmatched = odom.update(corner_scan(RICH_POINTS + [10.0, 0.0, 0.0]), None, 0.2)
        self.assertEqual(unmatched.state, STATE_DEGRADED)
        self.assertEqual(unmatched.decision_reason, "no_match_grace")
        self.assertTrue(math.isnan(unmatched.rms))
        empty = odom.update(StructuralScan(0.3, (480, 640)), None, 0.3)
        self.assertEqual(empty.state, STATE_DEGRADED)
        self.assertEqual(empty.decision_reason, "empty_scan_grace")
        lost = odom.update(StructuralScan(0.46, (480, 640)), None, 0.46)
        self.assertEqual(lost.state, STATE_LOST)
        self.assertEqual(lost.decision_reason, "empty_scan_timeout")
        self.assertTrue(math.isnan(lost.rms))

    def test_original_pose_estimate_fields_remain_compatible(self):
        args = (0.0, np.eye(4), np.eye(6), STATE_DEGRADED, 0, float("nan"),
                np.zeros(3), 0.0, False, 0, False, False, 0.0)
        est = PoseEstimate(*args)
        self.assertEqual(est.n_candidates, 0)
        self.assertEqual(est.joint_spectrum.shape, (6,))
        self.assertEqual(est.decision_reason, "")


if __name__ == "__main__":
    unittest.main()
