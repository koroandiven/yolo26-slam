import unittest

import numpy as np

from mono_semantic_slam.structural_map import (
    STATE_CANDIDATE, STATE_CONFIRMED, STATE_FROZEN, STATE_WITHDRAWN, StructuralMap,
)
from mono_semantic_slam.structural_scan import (
    CornerObservation, EdgeObservation, StructuralScan,
)


def edge(p0, p1, kind="wall_floor", clipped=False):
    return EdgeObservation(kind=kind, p0=np.asarray(p0, dtype=float),
                           p1=np.asarray(p1, dtype=float), support="test",
                           clipped=clipped)


def scan(edges=(), corners=(), stamp=1.0):
    return StructuralScan(stamp=stamp, image_shape=(100, 100),
                          edges=list(edges), corners=list(corners))


def pose(x=0.0):
    T = np.eye(4)
    T[0, 3] = x
    return T


class StructuralMapTest(unittest.TestCase):
    def setUp(self):
        self.cfg = {
            "min_confirm_keyframes": 3,
            "min_trusted_obs": 3,
            "min_baseline_m": 0.15,
            "recover_observations": 2,
        }

    def test_fragments_and_untrusted_keyframes_cannot_promote(self):
        smap = StructuralMap(self.cfg)
        fragments = [edge((x, 0, 2), (x + 0.4, 0, 2)) for x in (0, 0.4, 0.8)]
        smap.update(1, pose(0), scan(fragments), True)
        tr = next(iter(smap.edges.values()))
        self.assertEqual(1, tr.trusted_obs)
        smap.update(2, pose(0.2), scan([edge((0, 0, 2), (1.2, 0, 2))]), False)
        smap.update(3, pose(0.4), scan([edge((0, 0, 2), (1.2, 0, 2))]), False)
        self.assertEqual(STATE_CANDIDATE, tr.state)

    def test_three_distinct_trusted_keyframes_promote_once(self):
        smap = StructuralMap(self.cfg)
        for kf, x in ((1, 0), (2, 0.2), (3, 0.4)):
            summary = smap.update(kf, pose(x), scan([edge((0, 0, 2), (1, 0, 2))],
                                                        stamp=kf), True, scan_seq=kf)
        tr = next(iter(smap.edges.values()))
        self.assertEqual(STATE_CONFIRMED, tr.state)
        self.assertEqual(1, summary["promoted"])
        self.assertEqual([1, 2, 3], tr.trusted_kfs)
        reasons = [e["reason"] for e in summary["events"]]
        self.assertIn("trusted_keyframes", reasons)

    def test_new_edge_and_corner_have_zero_misses(self):
        smap = StructuralMap(self.cfg)
        corner = CornerObservation(kind="door", point=np.array([0.0, 0.0, 2.0]),
                                   edge_a=0, edge_b=1)
        smap.update(1, pose(), scan([edge((0, 0, 2), (1, 0, 2))], [corner]), True)
        self.assertEqual(0, next(iter(smap.edges.values())).misses)
        self.assertEqual(0, next(iter(smap.corners.values())).misses)

    def test_frozen_corner_recovers_with_same_id_after_validation(self):
        smap = StructuralMap(self.cfg)
        corner = CornerObservation(kind="door", point=np.array([0.0, 0.0, 2.0]),
                                   edge_a=0, edge_b=1)
        for kf, x in ((1, 0), (2, 0.2), (3, 0.4)):
            smap.update(kf, pose(x), scan(corners=[corner], stamp=kf), True)
        tid, tr = next(iter(smap.corners.items()))
        tr.state = STATE_FROZEN
        smap.update(4, pose(0.5), scan(corners=[corner], stamp=4), True)
        self.assertEqual(STATE_FROZEN, tr.state)
        smap.update(5, pose(0.6), scan(corners=[corner], stamp=5), True)
        self.assertEqual(STATE_CONFIRMED, tr.state)
        self.assertEqual(tid, next(iter(smap.corners)))

    def test_untrusted_reappearance_does_not_recover(self):
        smap = StructuralMap(self.cfg)
        corner = CornerObservation(kind="door", point=np.array([0.0, 0.0, 2.0]),
                                   edge_a=0, edge_b=1)
        smap.update(1, pose(), scan(corners=[corner]), True)
        tr = next(iter(smap.corners.values()))
        tr.state = STATE_FROZEN
        smap.update(2, pose(0.2), scan(corners=[corner], stamp=2), False)
        smap.update(3, pose(0.4), scan(corners=[corner], stamp=3), False)
        self.assertEqual(STATE_FROZEN, tr.state)

    def test_disjoint_support_is_not_filled(self):
        smap = StructuralMap(self.cfg)
        smap.update(1, pose(), scan([edge((0, 0, 2), (1, 0, 2))]), True)
        smap.update(2, pose(0.2), scan([edge((1.2, 0, 2), (2, 0, 2))], stamp=2), True)
        tr = next(iter(smap.edges.values()))
        tr.state = STATE_CONFIRMED
        self.assertEqual(2, len(tr.spans))
        self.assertEqual(2, len(smap.wireframe()))
        pts, _ = smap.sample_points(voxel_size=0.01, step=0.05)
        self.assertFalse(np.any((pts[:, 0] > 1.01) & (pts[:, 0] < 1.19)))

    def test_occlusion_and_unknown_do_not_count_as_conflict(self):
        smap = StructuralMap(self.cfg, fx=100, fy=100, cx=50, cy=50)
        smap.update(1, pose(), scan([edge((-0.2, 0, 3), (0.2, 0, 3))]), True)
        tr = next(iter(smap.edges.values()))
        tr.state = STATE_CONFIRMED
        label = np.ones((100, 100), dtype=np.uint8)
        visibility = {"label": label, "depth": np.ones((100, 100), np.float32),
                      "class_ids": {"wall": 0, "floor": 1, "door": 2}}
        summary = smap.update(2, pose(0.2), scan(stamp=2), True, visibility)
        self.assertEqual(0, tr.misses)
        self.assertEqual(1, summary["occluded"])
        visibility["depth"] = np.full((100, 100), np.nan, np.float32)
        summary = smap.update(3, pose(0.4), scan(stamp=3), True, visibility)
        self.assertEqual(0, tr.misses)
        self.assertEqual(1, summary["unknown"])

    def test_reliable_visible_absence_counts_as_conflict(self):
        smap = StructuralMap(self.cfg, fx=100, fy=100, cx=50, cy=50)
        smap.update(1, pose(), scan([edge((-0.2, 0, 3), (0.2, 0, 3))]), True)
        tr = next(iter(smap.edges.values()))
        tr.state = STATE_CONFIRMED
        visibility = {"label": np.ones((100, 100), dtype=np.uint8),
                      "depth": np.full((100, 100), 3.0, np.float32),
                      "class_ids": {"wall": 0, "floor": 1, "door": 2}}
        smap.update(2, pose(0.2), scan(stamp=2), True, visibility)
        self.assertEqual(1, tr.misses)

    def test_reliable_absence_freezes_then_withdraws_with_events(self):
        smap = StructuralMap(self.cfg, fx=100, fy=100, cx=50, cy=50)
        smap.update(1, pose(), scan([edge((-0.2, 0, 3), (0.2, 0, 3))]), True)
        tr = next(iter(smap.edges.values()))
        tr.state = STATE_CONFIRMED
        visibility = {"label": np.ones((100, 100), dtype=np.uint8),
                      "depth": np.full((100, 100), 3.0, np.float32),
                      "class_ids": {"wall": 0, "floor": 1, "door": 2}}
        events = []
        for kf in range(2, 12):
            summary = smap.update(kf, pose(), scan(stamp=kf), True, visibility)
            events.extend(summary["events"])
        self.assertEqual(STATE_WITHDRAWN, tr.state)
        self.assertEqual(["reliable_absence", "persistent_reliable_absence"],
                         [e["reason"] for e in events])

    def test_moving_door_does_not_promote(self):
        smap = StructuralMap(self.cfg)
        for kf in range(1, 5):
            corner = CornerObservation(
                kind="door", point=np.array([0.3 * kf, 0.0, 2.0]),
                edge_a=0, edge_b=1)
            smap.update(kf, pose(0.2 * kf), scan(corners=[corner], stamp=kf), True)
        self.assertEqual(4, len(smap.corners))
        self.assertTrue(all(tr.state == STATE_CANDIDATE
                            for tr in smap.corners.values()))

    def test_trusted_residual_gate_blocks_promotion(self):
        cfg = dict(self.cfg, max_confirm_resid_m=0.01)
        smap = StructuralMap(cfg)
        for kf, x in ((1, 0), (2, 0.2), (3, 0.4)):
            smap.update(kf, pose(x), scan(
                [edge((0, 0.08 * (kf % 2), 2), (1, 0.08 * (kf % 2), 2))],
                stamp=kf), True)
        tr = next(iter(smap.edges.values()))
        self.assertEqual(3, tr.trusted_obs)
        self.assertGreater(tr.trusted_mean_resid, cfg["max_confirm_resid_m"])
        self.assertEqual(STATE_CANDIDATE, tr.state)

    def test_median_gate_excludes_creation_and_rejects_high_samples(self):
        def run(stat):
            cfg = dict(self.cfg, assoc_dist_m=0.2, confirm_resid_stat=stat,
                       duplicate_suppression=False)
            smap = StructuralMap(cfg)
            for kf, x, offset in ((1, 0.0, 0.0), (2, 0.2, 0.0835),
                                  (3, 0.4, 0.0878)):
                smap.update(kf, pose(x),
                            scan([edge((0, offset, 2), (1, offset, 2))],
                                 stamp=kf), True, scan_seq=kf)
            return next(iter(smap.edges.values()))

        median_track = run("median")
        self.assertEqual(STATE_CANDIDATE, median_track.state)
        self.assertAlmostEqual(median_track.trusted_median_resid,
                               0.08565, places=6)
        self.assertAlmostEqual(median_track.trusted_mean_resid,
                               0.0571, places=4)
        mean_track = run("mean")
        self.assertEqual(STATE_CONFIRMED, mean_track.state)

    def test_duplicate_confirmed_edge_is_suppressed_with_span_iou(self):
        smap = StructuralMap(self.cfg)
        for kf, x in ((1, 0.0), (2, 0.2), (3, 0.4)):
            smap.update(kf, pose(x),
                        scan([edge((0, 0, 2), (1, 0, 2))], stamp=kf),
                        True, scan_seq=kf)
        for kf, x in ((4, 0.6), (5, 0.8), (6, 1.0)):
            smap.update(kf, pose(x),
                        scan([edge((0.05, 0.14, 2), (1.05, 0.14, 2))],
                             stamp=kf), True, scan_seq=kf)
        confirmed = [t for t in smap.edges.values() if t.state == STATE_CONFIRMED]
        withdrawn = [t for t in smap.edges.values() if t.state == STATE_WITHDRAWN]
        self.assertEqual(len(confirmed), 1)
        self.assertEqual(len(withdrawn), 1)
        self.assertEqual(withdrawn[0].kind, confirmed[0].kind)

    def test_duplicate_gate_respects_nonoverlapping_spans(self):
        smap = StructuralMap(self.cfg)
        for kf, x in ((1, 0.0), (2, 0.2), (3, 0.4)):
            smap.update(kf, pose(x),
                        scan([edge((0, 0, 2), (1, 0, 2))], stamp=kf),
                        True, scan_seq=kf)
        for kf, x in ((4, 0.6), (5, 0.8), (6, 1.0)):
            smap.update(kf, pose(x),
                        scan([edge((2, 0.14, 2), (3, 0.14, 2))], stamp=kf),
                        True, scan_seq=kf)
        self.assertEqual(2, len(smap.confirmed_edges()))

    def test_duplicate_gate_keeps_real_parallel_door_sides(self):
        smap = StructuralMap(self.cfg)
        for kf, x in ((1, 0.0), (2, 0.2), (3, 0.4)):
            smap.update(kf, pose(x),
                        scan([edge((0, 0, 2), (1, 0, 2))], stamp=kf),
                        True, scan_seq=kf)
        for kf, x in ((4, 0.6), (5, 0.8), (6, 1.0)):
            smap.update(kf, pose(x),
                        scan([edge((0, 0.8, 2), (1, 0.8, 2))], stamp=kf),
                        True, scan_seq=kf)
        self.assertEqual(2, len(smap.confirmed_edges()))

    def test_duplicate_suppression_can_be_disabled(self):
        cfg = dict(self.cfg, duplicate_suppression=False)
        smap = StructuralMap(cfg)
        for kf, x in ((1, 0.0), (2, 0.2), (3, 0.4)):
            smap.update(kf, pose(x),
                        scan([edge((0, 0, 2), (1, 0, 2))], stamp=kf),
                        True, scan_seq=kf)
        for kf, x in ((4, 0.6), (5, 0.8), (6, 1.0)):
            smap.update(kf, pose(x),
                        scan([edge((0.05, 0.14, 2), (1.05, 0.14, 2))],
                             stamp=kf), True, scan_seq=kf)
        self.assertEqual(2, len(smap.confirmed_edges()))

    def test_invalid_residual_stat_is_rejected(self):
        with self.assertRaises(ValueError):
            StructuralMap(dict(self.cfg, confirm_resid_stat="trimmed"))


if __name__ == "__main__":
    unittest.main()
