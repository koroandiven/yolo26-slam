import unittest
from unittest.mock import patch

import cv2
import numpy as np

from mono_semantic_slam.seg_infer import (
    _class_label_map, _nms_xyxy, decode_binary_mask, decode_seg,
    encode_binary_mask, infer_seg,
)
from yolo26_seg.image_io import unletterbox


def synthetic_outputs(class_ids=(0, 0), empty_mask=False, no_detections=False):
    """Two overlapping boxes decoded through the actual DFL and NMS paths."""
    names = ["cls_4", "box_4", "mces_4", "protos"]
    cls = np.full((1, 1, 2, 2), -10.0, dtype=np.float32)
    if not no_detections:
        for i, cid in enumerate(class_ids):
            cls[0, 0, i, cid] = 4.0 - i
    boxes = np.tile(np.array([-10.0, 10.0], np.float32), (1, 1, 2, 4))
    coeffs = np.array([[[[10.0, 0.0], [0.0, -10.0 if empty_mask else 10.0]]]],
                      dtype=np.float32)
    outs = dict(zip(names, [cls, boxes, coeffs, np.ones((1, 2, 3, 2), np.float32)]))
    card = dict(canvas=8, dfl_bins=2, mask_coef_dim=2, strides=[4],
                conf=0.25, iou=0.9, max_det=10)
    return outs, names, {}, card, (3, 9), (8 / 9, 0, 2, 8, 3)


class NmsAndMaskOverlapTest(unittest.TestCase):
    def test_nms_converts_xyxy_to_xywh_without_mutating_boxes(self):
        boxes = np.array([
            [100.0, 100.0, 120.0, 120.0],
            [125.0, 100.0, 145.0, 120.0],
        ], dtype=np.float32)
        original = boxes.copy()
        scores = np.array([0.9, 0.8], dtype=np.float32)

        keep = _nms_xyxy(boxes, scores, 0.45, 10)

        np.testing.assert_array_equal(keep, np.array([0, 1]))
        np.testing.assert_array_equal(boxes, original)

    def test_cross_class_nms_defaults_on_and_can_be_disabled(self):
        boxes = np.array([
            [0.0, 0.0, 10.0, 10.0],
            [0.0, 0.0, 10.0, 10.0],
        ], dtype=np.float32)
        scores = np.array([0.9, 0.8], dtype=np.float32)
        class_ids = np.array([2, 7], dtype=np.int32)

        legacy = _nms_xyxy(boxes, scores, 0.45, 10, class_ids=class_ids)
        class_aware = _nms_xyxy(
            boxes, scores, 0.45, 10, class_ids=class_ids, cross_class=False)

        np.testing.assert_array_equal(legacy, np.array([0]))
        np.testing.assert_array_equal(np.sort(class_aware), np.array([0, 1]))

    def test_class_aware_nms_still_suppresses_same_class(self):
        boxes = np.array([
            [0.0, 0.0, 10.0, 10.0],
            [0.0, 0.0, 10.0, 10.0],
        ], dtype=np.float32)
        scores = np.array([0.9, 0.8], dtype=np.float32)
        class_ids = np.array([2, 2], dtype=np.int32)

        keep = _nms_xyxy(
            boxes, scores, 0.45, 10, class_ids=class_ids, cross_class=False)

        np.testing.assert_array_equal(keep, np.array([0]))

    def test_mask_overlap_defaults_to_last_write_with_score_option(self):
        proto = np.ones((1, 1, 1), dtype=np.float32)
        coeffs = np.full((2, 1), 10.0, dtype=np.float32)
        boxes = np.array([
            [0.0, 0.0, 4.0, 4.0],
            [0.0, 0.0, 4.0, 4.0],
        ], dtype=np.float32)
        class_ids = np.array([3, 7], dtype=np.int32)
        scores = np.array([0.9, 0.1], dtype=np.float32)

        legacy = _class_label_map(proto, coeffs, boxes, class_ids, 4)
        score_priority = _class_label_map(
            proto, coeffs, boxes, class_ids, 4, scores=scores,
            overlap_priority="score")

        np.testing.assert_array_equal(legacy, np.full((4, 4), 8, dtype=np.uint8))
        np.testing.assert_array_equal(
            score_priority, np.full((4, 4), 4, dtype=np.uint8))

    def test_invalid_mask_overlap_priority_is_rejected(self):
        with self.assertRaises(ValueError):
            _class_label_map(
                np.ones((1, 1, 1), dtype=np.float32),
                np.ones((1, 1), dtype=np.float32),
                np.array([[0.0, 0.0, 1.0, 1.0]], dtype=np.float32),
                np.array([0], dtype=np.int32), 1, overlap_priority="unknown")


class BinaryMaskRleTest(unittest.TestCase):
    def test_c_order_and_initial_background_run(self):
        mask = np.array([[1, 1, 0], [0, 1, 0]], np.uint8)
        rle = encode_binary_mask(mask)
        self.assertEqual(rle, {"size": [2, 3], "counts": [0, 2, 2, 1, 1]})
        decoded = decode_binary_mask(rle)
        self.assertEqual(decoded.dtype, np.bool_)
        np.testing.assert_array_equal(decoded, mask)

    def test_roundtrip_empty_full_and_noncontiguous_masks(self):
        rng = np.random.default_rng(18)
        for mask in (np.zeros((1, 7), bool), np.ones((7, 1), bool),
                     rng.integers(0, 2, (7, 11), dtype=np.uint8)[:, ::2]):
            with self.subTest(shape=mask.shape):
                np.testing.assert_array_equal(decode_binary_mask(encode_binary_mask(mask)), mask)
        self.assertEqual(encode_binary_mask(np.zeros((2, 3), bool))["counts"], [6])
        self.assertEqual(encode_binary_mask(np.ones((2, 3), bool))["counts"], [0, 6])

    def test_encoder_rejects_invalid_dtype_shape_and_nonbinary_values(self):
        for mask in (np.zeros((2, 3), np.float32), np.array([[0, 2]], np.uint8),
                     np.array([[-1, 1]], np.int64), np.zeros((0, 2), bool),
                     np.ones((2, 3, 1), bool), np.array([[True]], object)):
            with self.subTest(mask=mask):
                with self.assertRaises(ValueError):
                    encode_binary_mask(mask)

    def test_decoder_rejects_malformed_size_counts_and_integer_overflow(self):
        invalid = [None, {}, {"size": [2], "counts": [2]},
                   {"size": [2, 3, 1], "counts": [6]},
                   {"size": [0, 3], "counts": [0]},
                   {"size": [-1, 3], "counts": [0]},
                   {"size": [True, 3], "counts": [3]},
                   {"size": [2.0, 3], "counts": [6]},
                   {"size": [2, 3], "counts": []},
                   {"size": [2, 3], "counts": [5]},
                   {"size": [2, 3], "counts": [7]},
                   {"size": [2, 3], "counts": [2, -1, 5]},
                   {"size": [2, 3], "counts": [True, 5]},
                   {"size": [2, 3], "counts": [6.0]},
                   {"size": [2, 3], "counts": "6"},
                   {"size": [2, 3], "counts": [2**80]},
                   {"size": [2, 3], "counts": [np.uint64(2**64 - 1)]},
                   {"size": [2**80, 1], "counts": [2**80]},
                   {"size": [np.iinfo(np.intp).max, 2], "counts": [0]}]
        for rle in invalid:
            with self.subTest(rle=rle):
                with self.assertRaises(ValueError):
                    decode_binary_mask(rle)


class InstanceDecodeTest(unittest.TestCase):
    def test_same_class_detections_have_distinct_ids_and_independent_overlap(self):
        args = synthetic_outputs()
        result = decode_seg(*args, return_instances=True)
        instances = result["instances"]
        self.assertEqual([r["detection_id"] for r in instances], [1, 2])
        self.assertEqual([r["class_id"] for r in instances], [0, 0])
        masks = [decode_binary_mask(r["mask_rle"]) for r in instances]
        self.assertTrue(np.any(masks[0] & masks[1]))
        self.assertTrue(np.any(masks[0] != masks[1]))
        for i, (rec, mask) in enumerate(zip(instances, masks)):
            self.assertEqual(mask.shape, args[4])
            self.assertEqual(rec["area"], int(mask.sum()))
            self.assertEqual(rec["score"], float(result["scores"][i]))
            self.assertEqual(rec["box_xyxy"], result["boxes_xyxy"][i].tolist())

    def test_label_map_matches_legacy_pixels_for_both_overlap_priorities(self):
        args = synthetic_outputs(class_ids=(0, 1))
        for priority in ("order", "score"):
            with self.subTest(priority=priority):
                default = decode_seg(*args, mask_overlap_priority=priority)
                enabled = decode_seg(*args, return_instances=True,
                                     mask_overlap_priority=priority)
                self.assertEqual(set(default), {"label_map", "boxes_xyxy", "scores", "class_ids"})
                for key in default:
                    np.testing.assert_array_equal(default[key], enabled[key])
                # Independent frozen expectation: historical box crop and write order.
                expected = np.zeros((8, 8), np.uint8)
                if priority == "order":
                    expected[:6, :6] = 1
                    expected[:6, 2:] = 2
                else:
                    expected[:6, 2:] = 2
                    expected[:6, :6] = 1
                expected = unletterbox(expected, args[4], 0, 2, 8, 3, cv2.INTER_NEAREST)
                np.testing.assert_array_equal(default["label_map"], expected)
                self.assertEqual([r["class_id"] for r in enabled["instances"]], [0, 1])
                masks = [decode_binary_mask(r["mask_rle"]) for r in enabled["instances"]]
                self.assertTrue(np.any(masks[0] & masks[1]))

    def test_proto_matrix_decode_runs_once_when_instances_enabled(self):
        from mono_semantic_slam.seg_infer import _sigmoid

        calls = []

        def spy(values):
            calls.append(values.shape)
            return _sigmoid(values)

        with patch("mono_semantic_slam.seg_infer._sigmoid", side_effect=spy):
            decode_seg(*synthetic_outputs(), return_instances=True)
        self.assertEqual(calls.count((2, 6)), 1)

    def test_spatial_proto_masks_survive_semantic_occlusion_and_unletterbox(self):
        args = list(synthetic_outputs(class_ids=(0, 1)))
        proto = np.array([[[2, -2], [2, 2], [-2, 2]],
                          [[-2, 2], [2, 2], [2, -2]]], np.float32)
        args[0]["protos"] = proto[None]
        args[4] = (11, 3)
        args[5] = (8 / 11, 2, 0, 3, 8)
        proposals = np.array([[0, 0, 8, 8, .9, 0, 10, 0],
                              [0, 0, 8, 8, .8, 1, 0, 10]], np.float32)
        with patch("mono_semantic_slam.seg_infer._decode_layer", return_value=proposals):
            result = decode_seg(*args, cross_class_nms=False, return_instances=True)
        for i, rec in enumerate(result["instances"]):
            probabilities = 1 / (1 + np.exp(-10 * proto[:, :, i]))
            canvas_mask = cv2.resize(probabilities, (8, 8),
                                     interpolation=cv2.INTER_LINEAR) > .5
            expected = cv2.resize(canvas_mask[:, 2:5].astype(np.uint8), (3, 11),
                                  interpolation=cv2.INTER_NEAREST).astype(bool)
            np.testing.assert_array_equal(decode_binary_mask(rec["mask_rle"]), expected)
        first = decode_binary_mask(result["instances"][0]["mask_rle"])
        second = decode_binary_mask(result["instances"][1]["mask_rle"])
        self.assertTrue((first & second).any())
        self.assertTrue((first & (result["label_map"] == 2)).any())

    def test_empty_mask_is_retained_and_empty_detection_list_is_supported(self):
        result = decode_seg(*synthetic_outputs(empty_mask=True), return_instances=True)
        self.assertEqual(len(result["instances"]), 2)
        self.assertEqual(result["instances"][1]["area"], 0)
        self.assertFalse(decode_binary_mask(result["instances"][1]["mask_rle"]).any())
        empty = decode_seg(*synthetic_outputs(no_detections=True), return_instances=True)
        self.assertEqual(empty["instances"], [])
        self.assertEqual(empty["boxes_xyxy"].shape, (0, 4))
        self.assertFalse(empty["label_map"].any())

    def test_invalid_box_still_gets_an_empty_instance(self):
        proposal = np.array([[5, 4, 2, 1, .9, 0, 10, 0]], np.float32)
        with patch("mono_semantic_slam.seg_infer._decode_layer", return_value=proposal), \
                patch("mono_semantic_slam.seg_infer._nms_xyxy", return_value=np.array([0])):
            result = decode_seg(*synthetic_outputs(), return_instances=True)
        self.assertEqual(result["instances"][0]["area"], 0)

    def test_infer_seg_forwards_instance_option(self):
        from types import SimpleNamespace

        outs, names, scales, card, out_hw, geom = synthetic_outputs()
        runtime = SimpleNamespace(run_raw=lambda _: outs, seg_output_names=names,
                                  output_scales=scales, card=card)
        self.assertEqual(len(infer_seg(runtime, None, out_hw, geom,
                                      return_instances=True)["instances"]), 2)


if __name__ == "__main__":
    unittest.main()
