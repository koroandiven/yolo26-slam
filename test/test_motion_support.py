import copy
import unittest

import numpy as np

from mono_semantic_slam.motion_support import build_background_mask, assess_motion_support
from mono_semantic_slam.structural_scan import PlanePatch, StructuralScan, transform_scan


def detection(class_id, mask):
    flat = np.asarray(mask, bool).ravel()
    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    counts = np.diff(np.r_[0, changes, len(flat)]).tolist()
    if flat[0]:
        counts.insert(0, 0)
    return {"class_id": class_id, "mask_rle": {"size": list(mask.shape), "counts": counts}}


def plane(axis, offset=2., class_id=92, center=None, spread=1.):
    basis = np.delete(np.eye(3), axis, axis=0)
    n = np.eye(3)[axis]
    center = n * offset if center is None else np.asarray(center)
    points = np.array([center + u * basis[0] + v * basis[1]
                       for u in np.linspace(-spread, spread, 7)
                       for v in np.linspace(-spread, spread, 7)])
    return PlanePatch(class_id, "surface", n, offset, points, center, basis,
                      np.ones(2) * spread, len(points), 1., .01, (0, 0, 10, 10))


def scan(planes):
    return StructuralScan(0., (48, 64), planes=planes)


class BackgroundMaskTest(unittest.TestCase):
    def test_mixed_overlapping_detections_and_tracked_exclusion(self):
        wall = np.ones((15, 17), bool)
        person = np.zeros_like(wall)
        person[5:9, 6:10] = True
        tracked = np.zeros_like(wall)
        tracked[8:11, 10:13] = True
        records = [detection(0, person), detection(92, wall)]
        original = copy.deepcopy(records)
        mask, diag = build_background_mask(records, wall.shape, [92, 102, 98], 0,
                                           extra_exclude=[tracked])
        np.testing.assert_array_equal(mask, wall & ~person & ~tracked)
        self.assertEqual(diag["n_excluded"], 1)
        self.assertEqual(diag["allowed_pixels"], wall.size)
        self.assertEqual(diag["background_pixels"], mask.sum())
        self.assertEqual(records, original)
        np.testing.assert_array_equal(tracked[8:11, 10:13], True)
        reversed_mask, _ = build_background_mask(records[::-1], wall.shape, [92], 0,
                                                 extra_exclude=[tracked])
        np.testing.assert_array_equal(mask, reversed_mask)

    def test_unknown_disabled_and_explicit_opt_in(self):
        surface = np.zeros((9, 9), bool)
        surface[2:7, 2:7] = True
        person = np.zeros_like(surface)
        person[0, 0] = True
        records = [detection(92, surface), detection(0, person)]
        mask, diag = build_background_mask(records, surface.shape, [92], 0)
        np.testing.assert_array_equal(mask, surface)
        self.assertEqual(diag["unknown_pixels"], 55)
        mask, _ = build_background_mask(records, surface.shape, [92], 0, allow_unknown=True)
        np.testing.assert_array_equal(mask, ~person)
        mask, _ = build_background_mask([detection(0, person)], surface.shape, [92], 0)
        self.assertFalse(mask.any())
        mask, _ = build_background_mask([], surface.shape, [], 0)
        self.assertFalse(mask.any())

    def test_union_and_erosion_including_image_boundary(self):
        left = np.zeros((13, 13), bool)
        left[:, :7] = True
        right = ~left
        mask, diag = build_background_mask([detection(92, left), detection(102, right)],
                                           left.shape, [92, 102])
        expected = np.zeros_like(left)
        expected[3:-3, 3:-3] = True
        np.testing.assert_array_equal(mask, expected)
        self.assertEqual(diag["eroded_pixels"], 120)

    def test_strict_rle_and_extra_mask_validation(self):
        record = detection(92, np.ones((5, 5), bool))
        for invalid in ([0, 24], [0, 26], [True, 25], [0, 25.], [-1, 26]):
            bad = copy.deepcopy(record)
            bad["mask_rle"]["counts"] = invalid
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                build_background_mask([bad], (5, 5), [92])
        with self.assertRaises(ValueError):
            build_background_mask([record], (5, 6), [92])
        for bad in (np.zeros((4, 5), bool), np.ones((5, 5)) * .5):
            with self.assertRaises(ValueError):
                build_background_mask([record], (5, 5), [92], extra_exclude=[bad])


class MotionSupportTest(unittest.TestCase):
    def setUp(self):
        self.previous = scan([plane(0), plane(1, class_id=102), plane(2)])
        angle = .13
        c, s = np.cos(angle), np.sin(angle)
        self.T = np.eye(4)
        self.T[:3, :3] = [[c, 0., s], [0., 1., 0.], [-s, 0., c]]
        self.T[:3, 3] = [.12, -.04, .08]
        self.current = transform_scan(self.previous, np.linalg.inv(self.T))

    def test_known_transform_passes_and_inputs_unchanged(self):
        before = copy.deepcopy((self.previous, self.current, self.T))
        result = assess_motion_support(self.previous, self.current, self.T)
        self.assertTrue(result["eligible"], result)
        self.assertEqual(result["n_matches"], 3)
        self.assertEqual(result["normal_rank"], 3)
        self.assertEqual(result["info_rank"], 6)
        self.assertLess(result["rms"], 1e-12)
        for original, saved in zip((self.previous, self.current), before[:2]):
            for a, b in zip(original.planes, saved.planes):
                np.testing.assert_array_equal(a.points, b.points)
                np.testing.assert_array_equal(a.normal, b.normal)
                self.assertEqual(a.d, b.d)
        np.testing.assert_array_equal(self.T, before[2])

    def test_bidirectional_jacobians_and_information_match_finite_difference(self):
        length_scale, h, cap, distance = 1.7, 1e-6, 31, .15
        R, t = self.T[:3, :3], self.T[:3, 3]
        self.assertGreater(np.linalg.norm(R - np.eye(3)), .1)
        self.assertGreater(np.linalg.norm(t), .1)
        current = copy.deepcopy(self.current)
        # Keep a proper plane but make some sampled finite support disjoint.
        for patch in current.planes:
            patch.points[-7:] += 8. * patch.basis[0]
        H_fd = np.zeros((6, 6))
        for previous, source in zip(self.previous.planes, current.planes):
            a = previous.points[np.linspace(0, len(previous.points) - 1, cap, dtype=int)]
            b = source.points[np.linspace(0, len(source.points) - 1, cap, dtype=int)]
            distances = np.linalg.norm(a[:, None] - (b @ R.T + t)[None, :], axis=2)
            support_a = distances.min(axis=1) <= distance
            support_b = distances.min(axis=0) <= distance
            self.assertGreaterEqual(min(support_a.sum(), support_b.sum()), 12)
            self.assertLess(support_b.sum(), cap)
            a, b = a[support_a], b[support_b]
            na, nb = previous.normal, source.normal

            def residuals(delta):
                # Independent Rodrigues evaluation of R'=Exp(dw/L)R, t'=t+dv.
                w = delta[3:] / length_scale
                theta = np.linalg.norm(w)
                dR = np.eye(3)
                if theta:
                    x, y, z = w / theta
                    K = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
                    dR += np.sin(theta) * K + (1. - np.cos(theta)) * (K @ K)
                perturbed_R, perturbed_t = dR @ R, t + delta[:3]
                return ((b @ perturbed_R.T + perturbed_t) @ na - previous.d,
                        ((a - perturbed_t) @ perturbed_R) @ nb - source.d)

            forward_fd, reverse_fd = np.zeros((len(b), 6)), np.zeros((len(a), 6))
            for axis in range(6):
                step = np.eye(6)[axis] * h
                plus, minus = residuals(step), residuals(-step)
                forward_fd[:, axis] = (plus[0] - minus[0]) / (2. * h)
                reverse_fd[:, axis] = (plus[1] - minus[1]) / (2. * h)
            forward = np.column_stack((np.broadcast_to(na, b.shape),
                                       np.cross(b @ R.T, na) / length_scale))
            reverse = -np.column_stack((np.broadcast_to(R @ nb, a.shape),
                                        np.cross(a - t, R @ nb) / length_scale))
            np.testing.assert_allclose(forward_fd, forward, rtol=1e-8, atol=1e-9)
            np.testing.assert_allclose(reverse_fd, reverse, rtol=1e-8, atol=1e-9)
            H_fd += .5 * (forward_fd.T @ forward_fd / len(b) +
                          reverse_fd.T @ reverse_fd / len(a))
        H_fd /= len(self.previous.planes)
        result = assess_motion_support(self.previous, current, self.T, {
            "length_scale_m": length_scale, "max_points": cap,
            "support_distance_m": distance})
        self.assertTrue(result["eligible"], result)
        self.assertEqual(result["n_matches"], 3)
        np.testing.assert_allclose(result["eigenvalues"], np.linalg.eigvalsh(H_fd),
                                   rtol=1e-8, atol=1e-9)

    def test_rigid_object_motion_is_indistinguishable_from_camera_motion(self):
        # Rank is conditional on fixed geometry and associations, not static proof.
        # A fixed camera seeing one moving rigid three-plane object supplies the
        # same scans as a moving camera seeing that object stationary in world.
        object_previous = scan([plane(i) for i in range(3)])
        object_motion = np.linalg.inv(self.T)
        moving_object_current = transform_scan(object_previous, object_motion)
        camera_pose = self.T
        static_object_current = transform_scan(object_previous, np.linalg.inv(camera_pose))
        for moving, stationary in zip(moving_object_current.planes, static_object_current.planes):
            np.testing.assert_array_equal(moving.points, stationary.points)
            np.testing.assert_array_equal(moving.normal, stationary.normal)
            self.assertEqual(moving.d, stationary.d)
        moving_result = assess_motion_support(object_previous, moving_object_current, self.T)
        static_result = assess_motion_support(object_previous, static_object_current, self.T)
        self.assertTrue(moving_result["eligible"], moving_result)
        self.assertEqual(moving_result["normal_rank"], 3)
        self.assertEqual(moving_result["info_rank"], 6)
        self.assertEqual(moving_result, static_result)

    def test_coplanar_and_two_nonparallel_planes_reject_rank(self):
        for planes, rank in (([plane(2)], 1), ([plane(0), plane(1)], 2)):
            previous = scan(planes)
            result = assess_motion_support(previous, previous, np.eye(4))
            self.assertFalse(result["eligible"])
            self.assertEqual(result["normal_rank"], rank)
            self.assertLess(result["info_rank"], 6)
            self.assertEqual(result["reason"], "insufficient_normal_rank")

    def test_three_normals_still_require_full_information_rank(self):
        tiny = scan([plane(i, spread=.001) for i in range(3)])
        result = assess_motion_support(tiny, tiny, np.eye(4))
        self.assertEqual(result["normal_rank"], 3)
        self.assertLess(result["info_rank"], 6)
        self.assertFalse(result["eligible"])
        self.assertEqual(result["reason"], "insufficient_information_rank")

    def test_ambiguity_rejected_in_both_directions(self):
        duplicate = scan([plane(0), plane(0)])
        single = scan([plane(0)])
        for previous, current in ((duplicate, single), (single, duplicate)):
            result = assess_motion_support(previous, current, np.eye(4))
            self.assertFalse(result["eligible"])
            self.assertEqual(result["n_matches"], 0)
            self.assertEqual(result["reason"], "ambiguous_matches")

    def test_wrong_transform_geometry_and_class_reject(self):
        wrong = self.T.copy()
        wrong[:3, 3] += .4
        self.assertFalse(assess_motion_support(self.previous, self.current, wrong)["eligible"])
        unrelated = scan([plane(i, offset=4.) for i in range(3)])
        self.assertFalse(assess_motion_support(self.previous, unrelated, np.eye(4))["eligible"])
        wrong_class = copy.deepcopy(self.current)
        for patch in wrong_class.planes:
            patch.class_id = 1
        self.assertEqual(assess_motion_support(self.previous, wrong_class, self.T)["n_matches"], 0)

    def test_normal_sign_gauge_and_angle_gate(self):
        flipped = copy.deepcopy(self.current)
        for patch in flipped.planes:
            patch.normal *= -1
            patch.d *= -1
        self.assertTrue(assess_motion_support(self.previous, flipped, self.T)["eligible"])
        a, b = scan([plane(2)]), scan([plane(2)])
        b.planes[0].normal = np.array([.5, 0., np.sqrt(.75)])
        b.planes[0].d = 2 * np.sqrt(.75)
        result = assess_motion_support(a, b, np.eye(4))
        self.assertEqual(result["n_matches"], 0)

    def test_insufficient_sampled_support_count_rejects(self):
        a, b = scan([plane(0)]), scan([plane(0)])
        b.planes[0].points[1:, 1] += 10.
        result = assess_motion_support(a, b, np.eye(4), {"min_overlap": .001})
        self.assertEqual(result["n_matches"], 0)

    def test_finite_support_and_bidirectional_residual_required(self):
        # Same infinite plane, disjoint finite supports along its tangent.
        a, b = scan([plane(0)]), scan([plane(0, center=[2., 8., 0.])])
        self.assertEqual(assess_motion_support(a, b, np.eye(4))["n_matches"], 0)
        # Source lies on destination plane, but destination does not lie on
        # the slightly tilted source plane over its wider finite support.
        a, b = scan([plane(2)]), scan([plane(2, spread=.02)])
        theta = .1
        b.planes[0].normal = np.array([np.sin(theta), 0., np.cos(theta)])
        b.planes[0].d = 2 * np.cos(theta)
        result = assess_motion_support(a, b, np.eye(4), {"min_overlap": .01})
        self.assertEqual(result["n_matches"], 0)

    def test_invalid_geometry_and_transform_fail_closed(self):
        bad = self.T.copy()
        bad[0, 0] *= 2
        self.assertEqual(assess_motion_support(self.previous, self.current, bad)["reason"], "invalid_transform")
        bad_scan = copy.deepcopy(self.current)
        bad_scan.planes[0].points[0, 0] = np.nan
        self.assertEqual(assess_motion_support(self.previous, bad_scan, self.T)["reason"], "invalid_geometry")


if __name__ == "__main__":
    unittest.main()
