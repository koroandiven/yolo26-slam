import time
import unittest
from collections import deque
from types import SimpleNamespace

import numpy as np

from mono_semantic_slam.structural_edge_node import StructuralEdgeNode


class SyncHarness:
    _key = staticmethod(StructuralEdgeNode._key)
    _key_ns = staticmethod(StructuralEdgeNode._key_ns)
    _nearest = staticmethod(StructuralEdgeNode._nearest)
    _newest_stamp = StructuralEdgeNode._newest_stamp
    _gc_caches = StructuralEdgeNode._gc_caches
    _remember_processed = StructuralEdgeNode._remember_processed
    _try_sync = StructuralEdgeNode._try_sync
    _diag = StructuralEdgeNode._diag

    def __init__(self):
        self.sync_timeout = 0.3
        self.exact_sync = False
        self.nearest_wait = 0.08
        self.max_pair_dt = 0.06
        self._mask_cache = {}
        self._depth_cache = {}
        self._gray_cache = {}
        self._last_processed_key = None
        self._processed_order = deque(maxlen=4096)
        self._processed_set = set()
        self._n_received_mask = 0
        self._n_paired = 0
        self._n_nearest = 0
        self._n_drop_mask = 0
        self._n_drop_depth = 0
        self._n_duplicate = 0
        self._n_out_of_order = 0
        self._n_depth_resized = 0
        self._n_door_suppressed = 0
        self._gyro_covered = 0
        self._window = {k: 0 for k in (
            "paired", "nearest", "drop_mask", "drop_depth", "gyro_covered")}
        self.calls = []

    def _process(self, stamp, label, depth, gray, header, meta):
        self.calls.append((stamp, label, depth, gray, header, meta))

    def add_mask(self, key, age=0.0):
        stamp = key[0] + key[1] * 1e-9
        self._mask_cache[key] = (stamp, np.zeros((2, 2), np.uint8),
                                 SimpleNamespace(), time.monotonic() - age)

    def add_depth(self, key, value=1.0):
        stamp = key[0] + key[1] * 1e-9
        self._depth_cache[key] = (stamp, np.full((2, 2), value, np.float32),
                                  time.monotonic())


class StructuralSyncTest(unittest.TestCase):
    def setUp(self):
        self.node = SyncHarness()
        self.key = (100, 123456789)

    def test_integer_nanosecond_key_is_exact(self):
        self.assertEqual(100123456789, self.node._key_ns(self.key))

    def test_instances_wait_for_exact_rgb_and_packet_then_release(self):
        node = self.node
        node.instance_enabled = True
        node.instance_wait_s = .15
        node._instance_cache, node._rgb_cache = {}, {}
        node.add_mask(self.key)
        node.add_depth(self.key)
        node._try_sync()
        self.assertFalse(node.calls)
        packet = {"stamp_ns": node._key_ns(self.key), "instances": []}
        node._instance_cache[self.key] = packet
        node._rgb_cache[self.key] = np.zeros((2, 2, 3), np.uint8)
        node._try_sync()
        self.assertEqual(len(node.calls), 1)
        self.assertEqual(node.calls[0][-1]["instance_payload"], packet)
        self.assertFalse(node._instance_cache)

    def test_missing_instance_packet_does_not_stall_structural_frames(self):
        node = self.node
        node.instance_enabled = True
        node.instance_wait_s = .15
        node._instance_cache, node._rgb_cache = {}, {}
        node.add_mask(self.key, age=.2)
        node.add_depth(self.key)
        node._try_sync()
        self.assertEqual(len(node.calls), 1)
        self.assertIsNone(node.calls[0][-1]["instance_payload"])

    def test_late_exact_depth_wins_over_available_nearest(self):
        self.node.add_mask(self.key)
        self.node.add_depth((100, 163456789), 2.0)
        self.node._try_sync()
        self.assertEqual(0, len(self.node.calls))
        self.node.add_depth(self.key, 3.0)
        self.node._try_sync()
        self.assertEqual(1, len(self.node.calls))
        meta = self.node.calls[0][-1]
        self.assertTrue(meta["exact_pair"])
        self.assertEqual(3.0, float(self.node.calls[0][2][0, 0]))
        self.assertEqual(0, meta["pair_dt_ns"])

    def test_nearest_is_used_only_after_bounded_wait(self):
        self.node.add_mask(self.key, age=0.1)
        self.node.add_depth((100, 163456789))
        self.node._try_sync()
        self.assertEqual(1, len(self.node.calls))
        meta = self.node.calls[0][-1]
        self.assertFalse(meta["exact_pair"])
        self.assertEqual(40000000, meta["pair_dt_ns"])

    def test_exact_only_never_consumes_nearest(self):
        self.node.exact_sync = True
        self.node.add_mask(self.key, age=0.1)
        self.node.add_depth((100, 163456789))
        self.node._try_sync()
        self.assertEqual(0, len(self.node.calls))
        self.assertEqual(1, len(self.node._depth_cache))

    def test_duplicate_and_late_messages_do_not_reprocess(self):
        self.node.add_mask(self.key)
        self.node.add_depth(self.key)
        self.node._try_sync()
        self.node.add_mask(self.key)
        self.node.add_depth(self.key)
        self.node._try_sync()
        self.assertEqual(1, len(self.node.calls))
        self.assertEqual(1, self.node._n_out_of_order)

    def test_125_unique_frames_have_125_scan_denominator(self):
        for i in range(125):
            key = (100 + i, 123456789)
            self.node.add_mask(key)
            self.node.add_depth(key)
            self.node._try_sync()
            self.node.add_mask(key)
            self.node.add_depth(key)
            self.node._try_sync()
        self.assertEqual(125, len(self.node.calls))
        self.assertEqual(125, len({c[-1]["mask_stamp_ns"] for c in self.node.calls}))

    def test_periodic_diag_does_not_clear_cumulative_counts(self):
        self.node.add_mask(self.key)
        self.node.add_depth(self.key)
        self.node._try_sync()
        self.node._t0 = 0.0
        self.node.diag_period = 5.0
        self.node._timing = {k: deque([1.0]) for k in ("scan", "odom")}
        self.node._latest_coverage = {}
        self.node._latest_map_stats = {}
        self.node.get_logger = lambda: SimpleNamespace(info=lambda _msg: None)
        self.node._diag()
        self.assertEqual(1, self.node._n_paired)
        self.assertEqual(0, self.node._window["paired"])


class DoorGeometryGateTest(unittest.TestCase):
    def setUp(self):
        self.node = SimpleNamespace(
            door_require_exact=True, door_max_pair_dt=0.02,
            door_max_gray_dt=0.03, door_max_gyro_rate=1.5,
            gyro=SimpleNamespace(samples=[], bias=np.zeros(3)),
            odom=SimpleNamespace(prev_stamp=0.9))
        self.node._max_gyro_rate = lambda stamp: StructuralEdgeNode._max_gyro_rate(
            self.node, stamp)
        self.gray = np.zeros((2, 2), np.uint8)
        self.meta = {"exact_pair": True, "pair_dt_ns": 0, "gray_dt_ns": 0}

    def reason(self):
        return StructuralEdgeNode._door_geometry_reason(self.node, self.meta, self.gray, 1.0)

    def test_non_exact_depth_is_rejected(self):
        self.meta["exact_pair"] = False
        self.assertEqual("non_exact_depth", self.reason())

    def test_depth_and_gray_timestamp_gates(self):
        self.meta["pair_dt_ns"] = 30_000_000
        self.assertEqual("depth_dt", self.reason())
        self.meta["pair_dt_ns"] = 0
        self.meta["gray_dt_ns"] = 40_000_000
        self.assertEqual("gray_dt", self.reason())

    def test_high_angular_rate_is_rejected(self):
        self.node.gyro.samples = [(1.0, np.array([2.0, 0.0, 0.0]), np.zeros(3))]
        self.assertEqual("high_gyro_rate", self.reason())

    def test_good_pair_is_accepted(self):
        self.assertIsNone(self.reason())


if __name__ == "__main__":
    unittest.main()
