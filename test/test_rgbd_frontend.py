import unittest

import cv2
import numpy as np

from mono_semantic_slam.rgbd_frontend import RgbdFrontend


def texture(height=700, width=900, seed=7):
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 256, (height, width), dtype=np.uint8)
    image = cv2.GaussianBlur(image, (5, 5), 0)
    for x in range(20, width - 20, 90):
        for y in range(20, height - 20, 70):
            cv2.circle(image, (x, y), 8, int((x * 7 + y * 3) % 255), -1)
            cv2.rectangle(image, (x + 20, y + 15), (x + 38, y + 33), 255, 2)
    return image


class RgbdFrontendTest(unittest.TestCase):
    def setUp(self):
        self.K = (400., 400., 320., 240.)
        self.tex = texture()

    def frame(self, index, shift_px=4, depth=2.0):
        image = self.tex[100:580, 100 + shift_px * index:740 + shift_px * index]
        return np.ascontiguousarray(image), np.full(image.shape, depth, np.float32)

    def run_sequence(self, count=8, **cfg):
        frontend = RgbdFrontend(cfg, self.K)
        results = []
        for i in range(count):
            gray, depth = self.frame(i)
            results.append(frontend.update(1_000_000_000 + i * 100_000_000, gray, depth))
        return frontend, results

    def test_actual_orb_pnp_recovers_translation_without_stella(self):
        _, results = self.run_sequence()
        self.assertEqual(results[0]["state"], "INIT")
        valid = [r for r in results if r["state"] == "TRACKING"]
        self.assertGreaterEqual(len(valid), 6)
        for i, result in enumerate(results):
            T = np.asarray(result["T_world_camera"])
            self.assertTrue(np.all(np.isfinite(T)))
            self.assertAlmostEqual(np.linalg.det(T[:3, :3]), 1.0, places=6)
            if result["state"] == "TRACKING":
                self.assertAlmostEqual(T[0, 3], 0.02 * i, delta=0.012)
                self.assertLess(abs(T[2, 3]), 0.02)
        self.assertGreater(valid[-1]["n_inliers"], 20)
        self.assertLess(valid[-1]["reprojection_rms_px"], 8.0)

    def test_failure_inherits_pose_then_recovers(self):
        frontend = RgbdFrontend({"max_fail_streak": 5}, self.K)
        for i in range(3):
            gray, depth = self.frame(i)
            last = frontend.update(1 + i * 10**8, gray, depth)
        blank = np.zeros_like(gray)
        failed = frontend.update(1 + 3 * 10**8, blank, np.full_like(blank, 2., dtype=np.float32))
        self.assertEqual(failed["state"], "DEGRADED")
        self.assertEqual(failed["reason"], "no_features")
        np.testing.assert_allclose(failed["T_world_camera"], last["T_world_camera"])
        gray, depth = self.frame(1)
        recovered = frontend.update(1 + 4 * 10**8, gray, depth)
        self.assertEqual(recovered["state"], "TRACKING")

    def test_mask_excludes_features_inside_masked_region(self):
        frontend = RgbdFrontend({"n_features": 600}, self.K)
        gray, depth = self.frame(0)
        mask = np.zeros(gray.shape, bool)
        result = frontend.update(1, gray, depth, mask=mask)
        self.assertEqual(result["state"], "DEGRADED")
        self.assertEqual(result["reason"], "no_features")
        self.assertEqual(result["n_features"], 0)  # detectAndCompute applies the mask

    def test_depth_window_and_invalid_inputs(self):
        frontend = RgbdFrontend({"depth_search_radius": 1, "min_depth_m": .2}, self.K)
        depth = np.zeros((10, 10), np.float32)
        depth[5, 6] = 2.0
        pts = frontend._points(np.array([[5., 5.]]), depth)
        self.assertTrue(np.isfinite(pts).all())
        self.assertAlmostEqual(pts[0, 2], 2.0)
        gray = np.zeros((10, 10), np.uint8)
        with self.assertRaises(ValueError):
            frontend.update(2, gray, depth.astype(np.int32))
        with self.assertRaises(ValueError):
            frontend.update(1, gray, np.zeros((9, 10), np.float32))
        with self.assertRaises(ValueError):
            RgbdFrontend({"min_depth_m": 2., "max_depth_m": 1.}, self.K)
        with self.assertRaises(ValueError):
            RgbdFrontend({"min_inliers": 0}, self.K)
        with self.assertRaises(ValueError):
            RgbdFrontend({}, (0., 400., 320., 240.))

    def test_stamp_must_strictly_increase(self):
        frontend = RgbdFrontend({}, self.K)
        gray, depth = self.frame(0)
        frontend.update(5, gray, depth)
        with self.assertRaises(ValueError):
            frontend.update(5, gray, depth)
        with self.assertRaises(ValueError):
            frontend.update(4, gray, depth)

    def test_translation_solver_with_known_rotation(self):
        frontend = RgbdFrontend({"min_inliers": 12}, self.K)
        rng = np.random.default_rng(3)
        pts = np.column_stack([rng.uniform(-.5, .5, 40), rng.uniform(-.35, .35, 40),
                               np.full(40, 2.0)])
        ang = np.deg2rad(12.0)
        R = np.array([[np.cos(ang), 0, np.sin(ang)], [0, 1, 0],
                      [-np.sin(ang), 0, np.cos(ang)]])
        t = np.array([.03, -.02, .01])
        cam = pts @ R.T + t
        uv = np.column_stack([400 * cam[:, 0] / cam[:, 2] + 320,
                              400 * cam[:, 1] / cam[:, 2] + 240]).astype(np.float32)
        solved = frontend._solve_translation(R, pts, uv)
        self.assertIsNotNone(solved)
        T, inliers, rms = solved
        np.testing.assert_allclose(T[:3, 3], t, atol=1e-6)
        np.testing.assert_allclose(T[:3, :3], R, atol=1e-9)
        self.assertEqual(inliers, 40)
        self.assertLess(rms, 1e-3)

    def test_imu_translation_fallback_recovers_pose(self):
        from unittest.mock import patch
        frontend = RgbdFrontend({"min_inliers": 20}, self.K)
        for i in range(2):
            gray, depth = self.frame(i)
            if i == 0:
                frontend.update(1, gray, depth)
            else:
                with patch.object(frontend, "_solve", return_value=None):
                    result = frontend.update(1 + 10**8, gray, depth, gyro_rotation=np.eye(3),
                                             gyro_coverage=1.0)
        self.assertEqual(result["state"], "TRACKING")
        self.assertEqual(result["support_mode"], "gyro_translation")
        self.assertTrue(result["gyro_used"])
        self.assertAlmostEqual(np.asarray(result["T_world_camera"])[0, 3], 0.02, delta=0.01)

    def test_invalid_gyro_and_gate_configuration(self):
        frontend = RgbdFrontend({}, self.K)
        gray, depth = self.frame(0)
        with self.assertRaises(ValueError):
            frontend.update(1, gray, depth, gyro_rotation=np.zeros((3, 3)))
        with self.assertRaises(ValueError):
            frontend.update(1, gray, depth, gyro_rotation=np.eye(3), gyro_coverage=1.5)
        with self.assertRaises(ValueError):
            RgbdFrontend({"gyro_gate_deg": -1}, self.K)

    def test_adaptive_features_retry_is_opt_in(self):
        from unittest.mock import Mock
        frontend = RgbdFrontend({"adaptive_features": True, "adaptive_min_features": 500,
                                 "adaptive_n_features": 2000, "n_features": 600}, self.K)
        frontend._orb = Mock()
        frontend._orb.detectAndCompute.return_value = ([0] * 100, np.zeros((100, 32), np.uint8))
        frontend._orb_adaptive = Mock()
        frontend._orb_adaptive.detectAndCompute.return_value = ([0] * 900, np.zeros((900, 32), np.uint8))
        kps, desc = frontend._extract(np.zeros((10, 10), np.uint8), None)
        self.assertEqual(len(kps), 900)
        self.assertEqual(desc.shape[0], 900)
        base = RgbdFrontend({"n_features": 600}, self.K)
        base._orb = Mock()
        base._orb.detectAndCompute.return_value = ([0] * 100, np.zeros((100, 32), np.uint8))
        kps, _ = base._extract(np.zeros((10, 10), np.uint8), None)
        self.assertEqual(len(kps), 100)
        with self.assertRaises(ValueError):
            RgbdFrontend({"n_features": 1000, "adaptive_n_features": 500}, self.K)

    def test_sparse_zero_depth_is_reported_not_crashed(self):
        frontend = RgbdFrontend({}, self.K)
        gray, _ = self.frame(0)
        result = frontend.update(1, gray, np.zeros_like(gray, dtype=np.float32))
        self.assertEqual(result["state"], "DEGRADED")
        self.assertEqual(result["reason"], "insufficient_depth")
        self.assertEqual(result["n_features"], 0)


if __name__ == "__main__":
    unittest.main()