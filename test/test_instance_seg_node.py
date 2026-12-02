import json
import queue
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from builtin_interfaces.msg import Time
from std_msgs.msg import String

from mono_semantic_slam import seg_backend_node as backend
from mono_semantic_slam.seg_infer import encode_binary_mask


def stub_node(publish_instances, frame_id):
    node = backend.SegBackendNode.__new__(backend.SegBackendNode)
    node.publish_instances = publish_instances
    node.publish_raw = True
    node.frame_id = frame_id
    node.runtime = SimpleNamespace(seg_output_names=[], output_scales={})
    node.card = {}
    node._intr_ok = False
    node._pub_in = queue.Queue(maxsize=1)
    node._n = 3
    node.mask_pub = Mock()
    node.instances_pub = Mock()
    node._update_class_stats = Mock()
    return node


@pytest.mark.parametrize("publish_instances", [False, True])
@pytest.mark.parametrize("frame_id", ["", "camera_override"])
@pytest.mark.parametrize("empty", [False, True])
def test_publish_instances_uses_source_header_and_exact_integer_stamp(
        publish_instances, frame_id, empty):
    node = stub_node(publish_instances, frame_id)
    shape = (3, 7)
    mask = np.zeros(shape, np.uint8)
    mask[1, 2:5] = 1
    instances = [] if empty else [{
        "detection_id": 1, "class_id": 2, "score": 0.75,
        "box_xyxy": [2.0, 1.0, 5.0, 2.0],
        "mask_rle": encode_binary_mask(mask), "area": 3,
    }]
    result = dict(label_map=mask, boxes_xyxy=np.empty((0, 4), np.float32),
                  scores=np.empty(0, np.float32), class_ids=np.empty(0, np.int32))
    if publish_instances:
        result["instances"] = instances
    stamp = Time(sec=1_700_000_000, nanosec=987_654_321)
    item = dict(rgb=np.zeros((*shape, 3), np.uint8), outs={}, out_hw=shape,
                geom=(1.0, 0, 0, 7, 3), stamp=stamp, frame_id="source_camera", inf_ms=0)

    with patch.object(backend, "decode_seg", return_value=result) as decode:
        node._publish_seg(item, time.monotonic())

    assert decode.call_args.kwargs["return_instances"] is publish_instances
    raw_msg = node.mask_pub.publish.call_args.args[0]
    assert raw_msg.header.stamp == stamp
    assert raw_msg.header.frame_id == (frame_id or "source_camera")
    assert (raw_msg.height, raw_msg.width, raw_msg.encoding) == (3, 7, "8UC1")
    if publish_instances:
        message = node.instances_pub.publish.call_args.args[0]
        assert isinstance(message, String)
        payload = json.loads(message.data)
        assert payload == {
            "schema_version": 1, "stamp_ns": 1_700_000_000_987_654_321,
            "frame_id": raw_msg.header.frame_id, "image_shape": list(shape),
            "instances": instances, "model": "yolov8s-seg-480",
        }
        assert type(payload["stamp_ns"]) is int
    else:
        node.instances_pub.publish.assert_not_called()
    queued = node._pub_in.get_nowait()
    assert queued["header"] == raw_msg.header
    assert queued["result"] is result


@pytest.mark.parametrize("enabled", [False, True])
def test_parameter_defaults_and_optional_string_publisher_without_bpu(enabled):
    node = backend.SegBackendNode.__new__(backend.SegBackendNode)
    declared = {}

    def declare(name, value):
        declared[name] = value

    def parameter(name):
        value = True if enabled and name == "publish_instances" else declared[name]
        return SimpleNamespace(value=value)

    card = dict(model_path="synthetic.hbm", conf=.25, iou=.45, classes_num=2,
                classes=("a", "b"), canvas=8, strides=[4])
    runtime = SimpleNamespace(model_name="synthetic", input_shape=(1, 12, 8),
                              seg_output_names=[], using_cpp_runner=False)
    with patch.object(backend.Node, "__init__", return_value=None), \
            patch.object(backend.Node, "declare_parameter", side_effect=declare), \
            patch.object(backend.Node, "get_parameter", side_effect=parameter), \
            patch.object(backend.Node, "get_logger", return_value=Mock()), \
            patch.object(backend.Node, "create_subscription", return_value=Mock()), \
            patch.object(backend.Node, "create_publisher", side_effect=lambda *a: Mock()) as create, \
            patch.object(backend, "_default_card_path", return_value="synthetic.yaml"), \
            patch.object(backend, "load_model_card", return_value=card), \
            patch.object(backend, "CardRuntime", return_value=runtime), \
            patch.object(backend.threading, "Thread"):
        node.__init__()

    assert declared["publish_instances"] is False
    assert declared["instances_topic"] == "/yolo26_seg/instances"
    assert declared["enable_3d"] is True
    instance_publishers = [call for call in create.call_args_list
                           if call.args[1] == "/yolo26_seg/instances"]
    assert len(instance_publishers) == int(enabled)
    if enabled:
        assert instance_publishers[0].args == (String, "/yolo26_seg/instances", 10)
    else:
        assert node.instances_pub is None
