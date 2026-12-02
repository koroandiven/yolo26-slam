import unittest
from unittest.mock import patch

import cv2
import numpy as np

from mono_semantic_slam.structural_scan import (
    CORNER_DOOR,
    CORNER_WALL_WALL_FLOOR,
    EDGE_DOOR_SIDE,
    EDGE_DOOR_TOP,
    EDGE_WALL_FLOOR,
    EDGE_WALL_WALL,
    SUPPORT_BOTH_PLANES,
    SUPPORT_DEPTH,
    CameraIntrinsics,
    EdgeObservation,
    PlanePatch,
    StructuralScan,
    _component_points,
    _fit_plane_ransac,
    _split_depth_support,
    backproject,
    build_scan,
    extract_door_edges,
    extract_planes,
    find_corners,
    intersect_plane_pairs,
    transform_scan,
)


class _FakeLsd:
    def __init__(self, lines):
        self._lines = np.asarray(lines, dtype=np.float32).reshape(-1, 1, 4)

    def detect(self, _gray):
        return self._lines, None, None, None


def _edge(kind, p0, p1, region_id=-1, clipped=False, plane_a=-1, plane_b=-1):
    support = SUPPORT_DEPTH if kind in (EDGE_DOOR_SIDE, EDGE_DOOR_TOP) else SUPPORT_BOTH_PLANES
    return EdgeObservation(
        kind=kind,
        p0=np.asarray(p0, dtype=np.float64),
        p1=np.asarray(p1, dtype=np.float64),
        support=support,
        clipped=clipped,
        plane_a=plane_a,
        plane_b=plane_b,
        door_region_id=region_id,
    )


def _door_cfg():
    return {
        "max_depth_m": 10.0,
        "door_search_margin_px": 32,
        "lsd_min_len_px": 20,
        "door_side_max_angle_deg": 25.0,
        "door_top_max_angle_deg": 25.0,
        "door_top_band_ratio": 0.4,
        "door_depth_support_min": 0.6,
        "door_depth_spread_m": 0.1,
        "min_ray_cos": 0.25,
        "border_px": 4,
        "door_min_pixels": 50,
        "min_edge_len_m": 0.1,
        "door_corner_max_gap_m": 0.1,
        "door_corner_endpoint_tol_m": 0.08,
    }


class ComponentSamplingTest(unittest.TestCase):
    def setUp(self):
        self.k = CameraIntrinsics(fx=100.0, fy=100.0, cx=50.0, cy=50.0)

    def test_sparse_valid_depth_does_not_lose_sampling_budget(self):
        mask = np.ones((100, 100), dtype=bool)
        depth = np.zeros(mask.shape, dtype=np.float32)
        depth[1::5, 1::10] = 2.0

        points, (ys, xs) = _component_points(mask, depth, self.k, 150, 10.0)

        self.assertEqual(len(points), 150)
        np.testing.assert_array_equal(depth[ys, xs], 2.0)
        self.assertEqual(len(set(zip(ys, xs))), 150)
        again = _component_points(mask, depth, self.k, 150, 10.0)
        np.testing.assert_array_equal(points, again[0])

    def test_dense_depth_preserves_original_even_sampling(self):
        mask = np.ones((100, 100), dtype=bool)
        depth = np.full(mask.shape, 2.0, dtype=np.float32)

        points, (ys, xs) = _component_points(mask, depth, self.k, 150, 10.0)

        selected = np.linspace(0, mask.size - 1, 150).astype(np.int64)
        np.testing.assert_array_equal(ys * mask.shape[1] + xs, selected)
        np.testing.assert_array_equal(points[:, 2], 2.0)

    def test_invalid_and_out_of_range_depth_still_rejected(self):
        mask = np.ones((10, 10), dtype=bool)
        depth = np.resize(np.array([0.0, np.nan, np.inf, -1.0, 0.05, 10.0], dtype=np.float32), mask.shape)
        # Use an exactly represented custom near bound for the boundary check.
        depth[depth == np.float32(0.05)] = 0.125
        depth.flat[:29] = 2.0
        self.assertIsNone(_component_points(mask, depth, self.k, 100, 10.0, 0.125))
        depth.flat[29] = 2.0

        points, _ = _component_points(mask, depth, self.k, 100, 10.0, 0.125)

        self.assertEqual(len(points), 30)
        np.testing.assert_array_equal(points[:, 2], 2.0)

    def test_sparse_plane_passes_unchanged_inlier_threshold(self):
        label = np.full((100, 100), 3, dtype=np.uint8)
        depth = np.zeros(label.shape, dtype=np.float32)
        depth[1::5, 1::10] = 2.0
        cfg = {"erode_px": 0, "border_px": 0, "min_component_area": 150,
               "max_points_per_plane": 200, "min_plane_inliers": 120,
               "min_inlier_ratio": 0.15, "inlier_thr_m": 0.06}

        planes = extract_planes(label, depth, self.k, {"floor": 2}, cfg)

        self.assertEqual(len(planes), 1)
        self.assertEqual(planes[0].n_inliers, 200)
        self.assertAlmostEqual(abs(planes[0].d), 2.0)


class DepthSupportTest(unittest.TestCase):
    def setUp(self):
        self.k = CameraIntrinsics(fx=100.0, fy=100.0, cx=30.0, cy=20.0)
        self.cfg = {
            "erode_px": 0, "border_px": 0, "min_component_area": 30,
            "max_points_per_plane": 4000, "min_plane_inliers": 100,
            "min_inlier_ratio": 0.25, "inlier_thr_m": 0.04,
            "ransac_iters": 80, "max_planes_per_component": 1,
        }

    def test_disabled_returns_original_group_without_copying_or_reordering(self):
        points = np.array([[0.0, 0.0, 3.5], [1.0, 1.0, 0.9]])
        pixels = (np.array([2, 4]), np.array([7, 1]))

        groups = _split_depth_support(points, pixels, None)

        self.assertEqual(len(groups), 1)
        self.assertIs(groups[0][0], points)
        self.assertIs(groups[0][1], pixels)

    def test_default_and_none_keep_dense_sampling_and_legacy_fit(self):
        label = np.full((40, 60), 3, dtype=np.uint8)
        depth = np.full(label.shape, 0.9, dtype=np.float32)
        depth[:, 40:] = 3.5
        cfg = {**self.cfg, "max_points_per_plane": 300}
        points, pixels = _component_points(label != 0, depth, self.k, 300, 10.0)
        selected = np.linspace(0, label.size - 1, 300).astype(np.int64)
        np.testing.assert_array_equal(pixels[0] * label.shape[1] + pixels[1], selected)
        expected_fit = _fit_plane_ransac(points, 80, 0.04, 12345)

        results = []
        for extra in ({}, {"support_depth_gap_m": None}):
            with self.subTest(extra=extra), patch(
                    "mono_semantic_slam.structural_scan._fit_plane_ransac",
                    wraps=_fit_plane_ransac) as fit:
                planes = extract_planes(label, depth, self.k, {"floor": 2}, {**cfg, **extra})
                self.assertEqual(fit.call_count, 1)
                np.testing.assert_array_equal(fit.call_args.args[0], points)
                self.assertEqual(fit.call_args.args[1:], (80, 0.04, 12345))
                self.assertEqual(len(planes), 1)
                self.assertEqual(planes[0].n_inliers, int(expected_fit[2].sum()))
                np.testing.assert_array_equal(planes[0].points, points[expected_fit[2]])
                results.append(planes[0])
        for name, value in vars(results[0]).items():
            np.testing.assert_array_equal(value, getattr(results[1], name))

    def test_invalid_gap_rejected_even_without_components(self):
        points = np.zeros((0, 3))
        pixels = (np.array([], dtype=int), np.array([], dtype=int))
        label = np.zeros((10, 10), dtype=np.uint8)
        for gap in (0.0, -0.1, np.nan, np.inf, -np.inf, "invalid"):
            with self.subTest(gap=gap):
                with self.assertRaises(ValueError):
                    _split_depth_support(points, pixels, gap)
                with self.assertRaises(ValueError):
                    extract_planes(label, label.astype(float), self.k, {"floor": 2},
                                   {**self.cfg, "support_depth_gap_m": gap})

    def test_groups_preserve_point_pixel_mapping_and_original_index_order(self):
        points = np.column_stack((np.arange(6), np.zeros(6), [3.5, 0.9, 3.6, 1.0, 2.1, 2.0]))
        pixels = (np.array([8, 1, 4, 2, 7, 0]), np.array([2, 9, 1, 6, 3, 5]))

        groups = _split_depth_support(points, pixels, 0.5)

        self.assertEqual(len(groups), 3)
        for (group, (ys, xs)), indices in zip(groups, ([0, 2], [1, 3], [4, 5])):
            np.testing.assert_array_equal(group, points[indices])
            np.testing.assert_array_equal(ys, pixels[0][indices])
            np.testing.assert_array_equal(xs, pixels[1][indices])

    def test_same_depth_spatially_separated_support_is_not_split(self):
        points = np.array([[0.0, 0.0, 2.0], [100.0, 100.0, 2.0]])
        pixels = (np.array([0, 1000]), np.array([0, 1000]))

        groups = _split_depth_support(points, pixels, 0.1)

        self.assertEqual(len(groups), 1)
        np.testing.assert_array_equal(groups[0][0], points)

    def test_gap_boundary_is_strict_and_empty_input_is_supported(self):
        points = np.array([[0.0, 0.0, 1.0], [1.0, 1.0, 1.5]])
        pixels = (np.array([0, 1]), np.array([0, 1]))
        self.assertEqual(len(_split_depth_support(points, pixels, 0.5)), 1)
        self.assertEqual(_split_depth_support(points[:0], (pixels[0][:0], pixels[1][:0]), 0.5), [])

    def test_continuous_slanted_depth_remains_one_plane(self):
        label = np.full((40, 60), 3, dtype=np.uint8)
        ys, _ = np.indices(label.shape)
        # y + z = 2: a slanted plane whose total Z span exceeds the gap.
        depth = (2.0 / (1.0 + (ys - self.k.cy) / self.k.fy)).astype(np.float32)
        points, pixels = _component_points(label != 0, depth, self.k, 4000, 10.0)
        self.assertGreater(float(np.ptp(points[:, 2])), 0.1)
        self.assertEqual(len(_split_depth_support(points, pixels, 0.1)), 1)

        planes = extract_planes(label, depth, self.k, {"floor": 2},
                                {**self.cfg, "support_depth_gap_m": 0.1})

        self.assertEqual(len(planes), 1)
        self.assertEqual(planes[0].n_inliers, label.size)
        np.testing.assert_allclose(planes[0].normal, [0.0, -2**-0.5, -2**-0.5], atol=1e-6)

    def test_both_sufficient_groups_fit_with_original_pixel_bboxes(self):
        label = np.full((40, 60), 3, dtype=np.uint8)
        depth = np.full(label.shape, 0.9, dtype=np.float32)
        # The first group is the smaller, farther group, not the largest or nearest.
        depth[:, :10] = 3.5

        planes = extract_planes(label, depth, self.k, {"floor": 2},
                                {**self.cfg, "support_depth_gap_m": 0.5})

        self.assertEqual(len(planes), 2)
        for plane, z, count, bbox in zip(planes, (3.5, 0.9), (400, 2000),
                                        ((0, 0, 9, 39), (10, 0, 59, 39))):
            self.assertAlmostEqual(abs(plane.d), z, places=6)
            self.assertEqual(plane.n_inliers, count)
            self.assertEqual(plane.inlier_ratio, 1.0)
            self.assertEqual(plane.bbox, bbox)

    def test_each_support_group_runs_multiple_ransac_rounds(self):
        label = np.full((40, 40), 3, dtype=np.uint8)
        depth = np.repeat(np.array([[1.0, 1.2, 3.0, 3.2]], dtype=np.float32), 10, axis=1)
        depth = np.repeat(depth, 40, axis=0)
        cfg = {**self.cfg, "support_depth_gap_m": 0.5,
               "max_planes_per_component": 2, "inlier_thr_m": 0.01}

        planes = extract_planes(label, depth, self.k, {"floor": 2}, cfg)

        self.assertEqual(len(planes), 4)
        np.testing.assert_allclose(sorted(abs(p.d) for p in planes), [1.0, 1.2, 3.0, 3.2], atol=1e-6)
        self.assertTrue(all(p.n_inliers == 400 for p in planes))
        self.assertTrue(all(p.centroid[2] < 2.0 for p in planes[:2]))
        self.assertTrue(all(p.centroid[2] > 2.0 for p in planes[2:]))

    def test_subthreshold_far_support_cannot_tilt_main_near_plane(self):
        xx, zz = np.meshgrid(np.linspace(-0.5, 0.5, 79), np.linspace(0.87, 0.98, 50))
        near = np.column_stack((xx.ravel(), np.full(xx.size, 0.5), zz.ravel()))[:3935]
        far_z = np.linspace(3.47, 3.63, 29)
        far = np.column_stack((np.linspace(-0.4, 0.4, 29),
                               0.5 + np.tan(np.deg2rad(23.0)) * (far_z - 0.925), far_z))
        points = np.concatenate((near, far))
        pixels = np.divmod(np.arange(len(points)), 64)
        label = np.full((62, 64), 3, dtype=np.uint8)
        cfg = {**self.cfg, "min_plane_inliers": 300, "ransac_iters": 600}
        with patch("mono_semantic_slam.structural_scan._component_points",
                   return_value=(points, pixels)):
            legacy = extract_planes(label, np.ones(label.shape), self.k, {"floor": 2}, cfg)
            split = extract_planes(label, np.ones(label.shape), self.k, {"floor": 2},
                                   {**cfg, "support_depth_gap_m": 0.5})

        self.assertEqual(len(legacy), 1)
        legacy_angle = np.degrees(np.arccos(abs(legacy[0].normal[1])))
        self.assertGreater(legacy_angle, 15.0)
        self.assertLess(legacy[0].sigma_d, 0.04)
        self.assertEqual(len(split), 1)
        self.assertEqual(split[0].n_inliers, len(near))
        np.testing.assert_array_equal(split[0].points, near)
        np.testing.assert_allclose(split[0].normal, [0.0, -1.0, 0.0], atol=1e-9)
        self.assertAlmostEqual(split[0].d, -0.5)


class FinalPlaneSupportTest(unittest.TestCase):
    def setUp(self):
        self.k = CameraIntrinsics(100.0, 100.0, 14.5, 14.5)
        self.label = np.full((30, 30), 3, dtype=np.uint8)
        self.cfg = {
            "erode_px": 0, "border_px": 0, "min_component_area": 120,
            "max_points_per_plane": 4000, "min_plane_inliers": 120,
            "min_inlier_ratio": 0.15, "inlier_thr_m": 0.06,
            "ransac_iters": 60, "ransac_seed": 12345,
            "max_planes_per_component": 1,
        }

    def assert_support_metadata(self, plane, depth):
        points = plane.points
        xs = np.rint(self.k.fx * points[:, 0] / points[:, 2] + self.k.cx).astype(int)
        ys = np.rint(self.k.fy * points[:, 1] / points[:, 2] + self.k.cy).astype(int)
        np.testing.assert_array_equal(points, backproject(ys, xs, depth[ys, xs].astype(float), self.k))
        self.assertTrue(np.all(np.diff(ys * depth.shape[1] + xs) > 0))
        center = points.mean(axis=0)
        np.testing.assert_array_equal(plane.centroid, center)
        _, _, vh = np.linalg.svd(points - center, full_matrices=False)
        normal = vh[2] / np.linalg.norm(vh[2])
        if normal @ center > 0:
            normal = -normal
        np.testing.assert_allclose(plane.normal, normal, atol=1e-14)
        self.assertAlmostEqual(plane.d, float(normal @ center), places=14)
        self.assertEqual(plane.n_inliers, len(points))
        self.assertEqual(plane.inlier_ratio, len(points) / float(depth.size))
        self.assertEqual(plane.bbox, (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())))
        np.testing.assert_allclose(plane.basis @ plane.normal, 0.0, atol=1e-14)
        uv = (points - center) @ plane.basis.T
        expected_extents = np.maximum((np.percentile(uv, 95, axis=0)
                                       - np.percentile(uv, 5, axis=0)) * 0.5, 0.1)
        np.testing.assert_array_equal(plane.extents, expected_extents)
        residual = np.abs(points @ plane.normal - plane.d)
        self.assertTrue(np.all(residual < self.cfg["inlier_thr_m"]))
        self.assertEqual(plane.sigma_d, max(1.4826 * float(np.median(residual)), 0.005))

    def test_seed_zero_noisy_plane_refits_until_all_support_is_strictly_inside(self):
        depth = (2.0 + np.random.default_rng(0).normal(0.0, 0.04, self.label.shape)).astype(np.float32)
        points, _ = _component_points(self.label != 0, depth, self.k, 4000, 10.0)
        normal, d, mask = _fit_plane_ransac(points, 60, 0.06, 12345)
        original = points[mask]
        residual = np.abs(original @ normal - d)
        original = original[residual <= max(2.0 * 1.4826 * np.median(residual), 0.03)]
        center = original.mean(axis=0)
        _, _, vh = np.linalg.svd(original - center, full_matrices=False)
        self.assertEqual(len(original), 801)
        self.assertEqual(int((np.abs((original - center) @ vh[2]) >= 0.06).sum()), 3)

        planes = extract_planes(self.label, depth, self.k, {"floor": 2}, self.cfg)

        self.assertEqual(len(planes), 1)
        self.assertEqual(planes[0].n_inliers, 797)
        self.assert_support_metadata(planes[0], depth)
        self.assertTrue(np.all(np.isin(planes[0].points[:, 2], original[:, 2])))

    def test_clean_plane_preserves_support_and_single_final_fit(self):
        depth = np.full(self.label.shape, 2.0, dtype=np.float32)
        points, _ = _component_points(self.label != 0, depth, self.k, 4000, 10.0)
        with patch("mono_semantic_slam.structural_scan.np.linalg.svd",
                   wraps=np.linalg.svd) as svd:
            planes = extract_planes(self.label, depth, self.k, {"floor": 2}, self.cfg)

        self.assertEqual(svd.call_count, 2)  # RANSAC refinement and final fit.
        self.assertEqual(len(planes), 1)
        np.testing.assert_array_equal(planes[0].points, points)
        np.testing.assert_array_equal(planes[0].normal, [0.0, 0.0, -1.0])
        self.assertEqual(planes[0].d, -2.0)
        self.assert_support_metadata(planes[0], depth)

    def test_applied_mad_trim_below_original_ratio_rejects_plane(self):
        depth = np.full(self.label.shape, 2.0, dtype=np.float32)
        depth[:, 20:] = 2.04
        fit = (np.array([0.0, 0.0, 1.0]), 2.0, np.ones(depth.size, dtype=bool))
        with patch("mono_semantic_slam.structural_scan._fit_plane_ransac", return_value=fit):
            self.assertEqual(extract_planes(self.label, depth, self.k, {"floor": 2},
                                            {**self.cfg, "min_inlier_ratio": 0.8}), [])

    def test_optional_mad_trim_below_minimum_preserves_legacy_support(self):
        depth = np.full(self.label.shape, 2.0, dtype=np.float32)
        depth[:, 20:] = 2.04
        fit = (np.array([0.0, 0.0, 1.0]), 2.0, np.ones(depth.size, dtype=bool))
        with patch("mono_semantic_slam.structural_scan._fit_plane_ransac", return_value=fit):
            planes = extract_planes(self.label, depth, self.k, {"floor": 2},
                                    {**self.cfg, "min_plane_inliers": 700})
        self.assertEqual(len(planes), 1)
        self.assertEqual(planes[0].n_inliers, depth.size)
        self.assert_support_metadata(planes[0], depth)

    def test_final_threshold_filter_below_original_minimum_or_ratio_rejects_plane(self):
        depth = np.full(self.label.shape, 2.0, dtype=np.float32)
        fit = (np.array([0.0, 0.0, 1.0]), 2.0, np.ones(depth.size, dtype=bool))
        vh = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
        for limits in ({"min_plane_inliers": 400}, {"min_inlier_ratio": 0.5}):
            with self.subTest(limits=limits), patch(
                    "mono_semantic_slam.structural_scan._fit_plane_ransac", return_value=fit), patch(
                    "mono_semantic_slam.structural_scan.np.linalg.svd", return_value=(None, None, vh)) as svd:
                self.assertEqual(extract_planes(self.label, depth, self.k, {"floor": 2},
                                                {**self.cfg, "inlier_thr_m": 0.1, **limits}), [])
                self.assertEqual(svd.call_count, 1)

    def test_unstable_support_exhausting_five_fits_rejects_plane(self):
        depth = np.full(self.label.shape, 2.0, dtype=np.float32)
        fit = (np.array([0.0, 0.0, 1.0]), 2.0, np.ones(depth.size, dtype=bool))
        angles = iter(np.deg2rad([0, 10, 20, 30, 40]))
        counts = []

        def shifting_svd(centered, **_kwargs):
            counts.append(len(centered))
            angle = next(angles)
            vh = np.eye(3)
            vh[2] = [np.cos(angle), np.sin(angle), 0.0]
            # Every fit discards support while staying above both original gates.
            kept = int((np.abs(centered @ vh[2]) < 0.2).sum())
            self.assertLess(kept, len(centered))
            self.assertGreaterEqual(kept, self.cfg["min_plane_inliers"])
            self.assertGreaterEqual(kept / float(depth.size), self.cfg["min_inlier_ratio"])
            return None, None, vh

        with patch("mono_semantic_slam.structural_scan._fit_plane_ransac", return_value=fit), patch(
                "mono_semantic_slam.structural_scan.np.linalg.svd", side_effect=shifting_svd):
            self.assertEqual(extract_planes(self.label, depth, self.k, {"floor": 2},
                                            {**self.cfg, "inlier_thr_m": 0.2}), [])
        self.assertEqual(counts, [900, 600, 566, 536, 510])


class DoorGeometryTest(unittest.TestCase):
    def test_depth_support_uses_axial_z_for_center_and_off_axis_pixels(self):
        label = np.zeros((160, 220), dtype=np.uint8)
        label[20:130, 70:190] = 6
        depth = np.full((160, 220), 2.0, dtype=np.float32)
        gray = np.zeros((160, 220), dtype=np.uint8)
        k = CameraIntrinsics(fx=100.0, fy=100.0, cx=110.0, cy=80.0)
        lines = [
            [110.0, 40.0, 110.0, 120.0],
            [160.0, 40.0, 160.0, 120.0],
        ]

        with patch.object(cv2, "createLineSegmentDetector", return_value=_FakeLsd(lines)):
            edges = extract_door_edges(gray, label, depth, k, [], 0, 5, _door_cfg())

        self.assertEqual(len(edges), 2)
        for edge, line in zip(edges, lines):
            for point, (u, v) in zip((edge.p0, edge.p1), ((line[0], line[1]), (line[2], line[3]))):
                expected = np.array([
                    (u - k.cx) * 2.0 / k.fx,
                    (v - k.cy) * 2.0 / k.fy,
                    2.0,
                ])
                np.testing.assert_allclose(point, expected, atol=1e-9)
                self.assertAlmostEqual(k.fx * point[0] / point[2] + k.cx, u, places=9)
                self.assertAlmostEqual(k.fy * point[1] / point[2] + k.cy, v, places=9)

    def test_extract_assigns_regions_and_rejects_cross_door_corners(self):
        label = np.zeros((160, 220), dtype=np.uint8)
        label[20:121, 20:81] = 6
        label[20:121, 130:191] = 6
        depth = np.full((160, 220), 2.0, dtype=np.float32)
        gray = np.zeros((160, 220), dtype=np.uint8)
        k = CameraIntrinsics(fx=100.0, fy=100.0, cx=110.0, cy=80.0)
        lines = [
            [20.0, 40.0, 20.0, 100.0],
            [20.0, 40.0, 70.0, 40.0],
            [130.0, 40.0, 130.0, 100.0],
            [130.0, 40.0, 180.0, 40.0],
        ]

        with patch.object(cv2, "createLineSegmentDetector", return_value=_FakeLsd(lines)):
            edges = extract_door_edges(gray, label, depth, k, [], 0, 5, _door_cfg())
        corners = find_corners(edges, _door_cfg())

        self.assertEqual(len(edges), 4)
        self.assertGreater(edges[0].door_region_id, 0)
        self.assertEqual(edges[0].door_region_id, edges[1].door_region_id)
        self.assertEqual(edges[2].door_region_id, edges[3].door_region_id)
        self.assertNotEqual(edges[0].door_region_id, edges[2].door_region_id)
        self.assertEqual(len(corners), 2)
        self.assertTrue(all(c.kind == CORNER_DOOR for c in corners))

    def test_four_l_orientations_return_the_same_physical_corner(self):
        side = np.array([[0.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
        top = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        for reverse_side in (False, True):
            for reverse_top in (False, True):
                with self.subTest(reverse_side=reverse_side, reverse_top=reverse_top):
                    side_points = side[::-1] if reverse_side else side
                    top_points = top[::-1] if reverse_top else top
                    edges = [
                        _edge(EDGE_DOOR_SIDE, *side_points, region_id=7),
                        _edge(EDGE_DOOR_TOP, *top_points, region_id=7),
                    ]
                    corners = find_corners(edges, _door_cfg())
                    self.assertEqual(len(corners), 1)
                    np.testing.assert_allclose(corners[0].point, np.zeros(3), atol=1e-9)

    def test_door_corner_rejects_false_intersections(self):
        base_side = _edge(
            EDGE_DOOR_SIDE, [0.0, 0.0, 0.0], [0.0, 2.0, 0.0], region_id=1)
        base_top = _edge(
            EDGE_DOOR_TOP, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], region_id=1)
        cases = {
            "cross_door": [base_side, _edge(
                EDGE_DOOR_TOP, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], region_id=2)],
            "unknown_region": [_edge(
                EDGE_DOOR_SIDE, [0.0, 0.0, 0.0], [0.0, 2.0, 0.0]), _edge(
                EDGE_DOOR_TOP, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0])],
            "clipped": [base_side, _edge(
                EDGE_DOOR_TOP, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
                region_id=1, clipped=True)],
            "extended_lines": [_edge(
                EDGE_DOOR_SIDE, [0.0, 0.5, 0.0], [0.0, 2.0, 0.0], region_id=1), _edge(
                EDGE_DOOR_TOP, [0.5, 0.0, 0.0], [1.5, 0.0, 0.0], region_id=1)],
            "interior_intersection": [_edge(
                EDGE_DOOR_SIDE, [0.0, -1.0, 0.0], [0.0, 1.0, 0.0], region_id=1), base_top],
        }
        for name, edges in cases.items():
            with self.subTest(name=name):
                self.assertEqual(find_corners(edges, _door_cfg()), [])

    def test_wall_corner_does_not_require_door_region(self):
        edges = [
            _edge(EDGE_WALL_WALL, [0.0, 0.0, 0.0], [0.0, 2.0, 0.0],
                  plane_a=0, plane_b=1),
            _edge(EDGE_WALL_FLOOR, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
                  plane_a=0, plane_b=2),
        ]

        corners = find_corners(edges, _door_cfg())

        self.assertEqual(len(corners), 1)
        self.assertEqual(corners[0].kind, CORNER_WALL_WALL_FLOOR)
        np.testing.assert_allclose(corners[0].point, np.zeros(3), atol=1e-9)

    def test_transform_scan_preserves_door_region_id(self):
        scan = StructuralScan(
            stamp=1.0,
            image_shape=(10, 10),
            edges=[_edge(EDGE_DOOR_SIDE, [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], region_id=9)],
        )
        transform = np.eye(4)
        transform[:3, 3] = [2.0, 3.0, 4.0]

        transformed = transform_scan(scan, transform)

        self.assertEqual(transformed.edges[0].door_region_id, 9)
        np.testing.assert_allclose(transformed.edges[0].p0, [3.0, 3.0, 4.0])


class RichStructuralScanTest(unittest.TestCase):
    def test_two_walls_floor_and_door_produce_planes_edges_and_corners(self):
        height, width = 180, 240
        label = np.zeros((height, width), dtype=np.uint8)
        depth = np.zeros((height, width), dtype=np.float32)
        gray = np.zeros((height, width), dtype=np.uint8)
        k = CameraIntrinsics(fx=100.0, fy=100.0, cx=120.0, cy=90.0)

        vv, uu = np.mgrid[:height, :width]
        left = (slice(75, 121), slice(35, 80))
        back = (slice(25, 121), slice(81, 190))
        floor = (slice(121, 176), slice(35, 190))
        label[left] = 2
        depth[left] = 120.0 / (120.0 - uu[left])
        label[back] = 2
        depth[back] = 3.0
        label[25:75, 81:95] = 0
        depth[25:75, 81:95] = 0.0
        label[105:121, 115:190] = 0
        depth[105:121, 115:190] = 0.0
        label[floor] = 3
        depth[floor] = 90.0 / (vv[floor] - 90.0)
        label[45:105, 110:151] = 6
        depth[45:105, 110:151] = 3.0
        cv2.line(gray, (110, 50), (110, 100), 255, 2)
        cv2.line(gray, (110, 50), (150, 50), 255, 2)

        cfg = {
            "erode_px": 0,
            "border_px": 4,
            "min_component_area": 80,
            "max_points_per_plane": 3000,
            "ransac_iters": 80,
            "inlier_thr_m": 0.02,
            "min_plane_inliers": 60,
            "min_inlier_ratio": 0.15,
            "max_planes_per_component": 2,
            "extent_percentile": 95.0,
            "ransac_seed": 12345,
            "intersect_min_angle_deg": 20.0,
            "line_support_dist_m": 0.15,
            "min_edge_len_m": 0.2,
            "door_min_pixels": 100,
            "door_search_margin_px": 20,
            "lsd_min_len_px": 20,
            "door_side_max_angle_deg": 25.0,
            "door_top_max_angle_deg": 25.0,
            "door_top_band_ratio": 0.4,
            "door_depth_support_min": 0.5,
            "door_depth_spread_m": 0.05,
            "min_ray_cos": 0.25,
            "door_corner_max_gap_m": 0.08,
            "door_corner_endpoint_tol_m": 0.08,
        }

        scan = build_scan(
            1.0, label, depth, gray, k,
            {"wall": 1, "floor": 2, "door": 5}, {"scan": cfg})

        self.assertGreaterEqual(sum(p.class_name == "wall" for p in scan.planes), 2)
        self.assertGreaterEqual(sum(p.class_name == "floor" for p in scan.planes), 1)
        plane_edge_kinds = {
            e.kind for e in scan.edges if e.support == SUPPORT_BOTH_PLANES}
        self.assertIn(EDGE_WALL_WALL, plane_edge_kinds)
        self.assertIn(EDGE_WALL_FLOOR, plane_edge_kinds)
        door_edges = [e for e in scan.edges if e.kind in (EDGE_DOOR_SIDE, EDGE_DOOR_TOP)]
        self.assertIn(EDGE_DOOR_SIDE, {e.kind for e in door_edges})
        self.assertIn(EDGE_DOOR_TOP, {e.kind for e in door_edges})
        self.assertTrue(all(e.door_region_id > 0 for e in door_edges))
        self.assertTrue(any(c.kind == CORNER_DOOR for c in scan.corners))
        self.assertTrue(any(c.kind == CORNER_WALL_WALL_FLOOR for c in scan.corners))


class PlanePairDiagnosticsTest(unittest.TestCase):
    cfg = {
        "intersect_min_angle_deg": 20.0,
        "line_support_dist_m": 0.12,
        "min_edge_len_m": 0.3,
    }

    @staticmethod
    def _patch(class_name, normal, d, points):
        points = np.asarray(points, dtype=np.float64)
        normal = np.asarray(normal, dtype=np.float64)
        center = points.mean(axis=0)
        return PlanePatch(
            class_id=2, class_name=class_name, normal=normal, d=float(d),
            points=points, centroid=center, basis=np.eye(3)[:2],
            extents=np.array([1.0, 1.0]), n_inliers=len(points),
            inlier_ratio=1.0, sigma_d=0.01, bbox=(0, 0, 1, 1))

    def _wall(self, xs=(-1.0, 1.0), y=1.5, z=2.0, count=30):
        return self._patch("wall", [0, 0, -1], -z,
                           np.column_stack((np.linspace(*xs, count),
                                            np.full(count, y),
                                            np.full(count, z))))

    def _floor(self, xs=(-1.0, 1.0), y=1.5, z=2.0, count=30):
        return self._patch("floor", [0, -1, 0], -y,
                           np.column_stack((np.linspace(*xs, count),
                                            np.full(count, y),
                                            np.full(count, z))))

    def test_accepted_pair_records_overlap_and_keeps_edge(self):
        diag = []
        edges = intersect_plane_pairs([self._wall(), self._floor()], self.cfg, diag)
        self.assertEqual(len(edges), 1)
        self.assertEqual(edges[0].kind, EDGE_WALL_FLOOR)
        self.assertEqual(diag[0]["reason"], "accepted")
        self.assertGreater(diag[0]["overlap_m"], 1.5)
        self.assertEqual(diag[0]["near_a"], 30)
        self.assertEqual(diag[0]["near_b"], 30)

    def test_parallel_pair_records_reason_without_edge(self):
        diag = []
        wall_far = self._patch("wall", [0, 0, -1], -3.0,
                               np.column_stack((np.linspace(-1, 1, 30),
                                                np.full(30, 1.5),
                                                np.full(30, 3.0))))
        edges = intersect_plane_pairs([self._wall(), wall_far], self.cfg, diag)
        self.assertEqual(edges, [])
        self.assertEqual([record["reason"] for record in diag], ["parallel"])

    def test_support_missing_records_both_near_counts(self):
        wall = self._patch("wall", [0, 0, -1], -2.0,
                           np.column_stack((np.linspace(-1, 1, 30),
                                            np.zeros(30), np.full(30, 2.0))))
        floor = self._patch("floor", [0, -1, 0], -1.5,
                            np.column_stack((np.linspace(-1, 1, 30),
                                             np.full(30, 1.5), np.ones(30))))
        diag = []
        edges = intersect_plane_pairs([wall, floor], self.cfg, diag)
        self.assertEqual(edges, [])
        self.assertEqual(diag[0]["reason"], "support_missing")
        self.assertEqual((diag[0]["near_a"], diag[0]["near_b"]), (0, 0))

    def test_overlap_short_records_length_below_minimum(self):
        wall = self._wall(xs=(-0.15, 0.15))
        floor = self._floor(xs=(-0.05, 0.25))
        diag = []
        edges = intersect_plane_pairs([wall, floor], self.cfg, diag)
        self.assertEqual(edges, [])
        self.assertEqual(diag[0]["reason"], "overlap_short")
        self.assertGreater(diag[0]["overlap_m"], 0.0)
        self.assertLess(diag[0]["overlap_m"], self.cfg["min_edge_len_m"])

    def test_build_scan_diagnostics_do_not_change_edges(self):
        planes = [self._wall(), self._floor()]
        with patch("mono_semantic_slam.structural_scan.extract_planes",
                   return_value=planes), \
                patch("mono_semantic_slam.structural_scan.extract_door_edges",
                      return_value=[]):
            plain = build_scan(1.0, np.zeros((4, 4), np.uint8),
                               np.zeros((4, 4), np.float32), None,
                               CameraIntrinsics(100.0, 100.0, 2.0, 2.0),
                               {"wall": 0, "floor": 1, "door": None},
                               {"scan": self.cfg})
            diag = {}
            measured = build_scan(1.0, np.zeros((4, 4), np.uint8),
                                  np.zeros((4, 4), np.float32), None,
                                  CameraIntrinsics(100.0, 100.0, 2.0, 2.0),
                                  {"wall": 0, "floor": 1, "door": None},
                                  {"scan": self.cfg}, diagnostics=diag)

        self.assertEqual(len(plain.edges), len(measured.edges))
        for left, right in zip(plain.edges, measured.edges):
            self.assertEqual(left.kind, right.kind)
            np.testing.assert_array_equal(left.p0, right.p0)
            np.testing.assert_array_equal(left.p1, right.p1)
        self.assertEqual(diag["plane_pairs"][0]["reason"], "accepted")
        self.assertEqual(diag["door_pixels"], 0)
        self.assertEqual(diag["door_edge_kinds"], [])


if __name__ == "__main__":
    unittest.main()
