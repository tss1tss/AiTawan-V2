"""Model nodes (.aimodel): package checks, pre/post-processing and the two nodes with a fake runtime.

ONNX Runtime / PyTorch are not needed: a fake runner returns hand-made network outputs whose correct
result is known.
"""

from __future__ import annotations

import asyncio
import json

import numpy as np
import pytest

pytest.importorskip("cryptography")
cv2 = pytest.importorskip("cv2")

from AiTawan.builtin_nodes.ai_models import ClassificationModelNode, ObjectDetectionModelNode  # noqa: E402
from AiTawan.core import inference  # noqa: E402
from AiTawan.core.aimodel import pack  # noqa: E402
from AiTawan.core.base_node import NodeUserError  # noqa: E402
from AiTawan.core.inference import (  # noqa: E402
    BACKEND_ORT_CPU,
    BACKEND_TORCH_CPU,
    LoadedModel,
    ModelError,
    decode_yolo,
    detect,
    load_model,
    nms,
    preprocess_classify,
    preprocess_letterbox,
)
from AiTawan.messages.schemas import NodeMessage  # noqa: E402
from AiTawan.sdk import images  # noqa: E402

CLASSES = ["ok", "scratch"]


def det_spec(conf=0.5):
    return {"schema": "aitawan-platform-model/1", "task": "detect", "title": "line 1", "classes": CLASSES,
            "input": {"size": 32, "resize": "letterbox", "pad_value": 114, "scale": 1 / 255},
            "outputs": ["stride8"],
            "decode": {"type": "yolo", "strides": [8], "num_classes": 2, "scale_xy": 1.0, "wh_exp_clamp": 4.0,
                       "anchors": [[[10, 6], [20, 20], [4, 4]]]},
            "postprocess": {"conf_threshold": conf, "nms_iou": 0.45, "max_detections": 300, "pre_nms_topk": 10000}}


def cls_spec():
    return {"schema": "aitawan-platform-model/1", "task": "classify", "title": "sorter", "classes": CLASSES,
            "input": {"size": 8, "resize": "stretch", "scale": 1 / 255, "mean": [0.5, 0.5, 0.5],
                      "std": [0.25, 0.25, 0.25]},
            "outputs": ["logits"], "postprocess": {"type": "softmax"}}


def yolo_raw(cells):
    """One stride-8 map for a 32x32 input, everything 'background' except ``cells``:
    (anchor, gy, gx, class, tx, ty, tw, th)."""
    o = np.full((3, 7, 4, 4), -12.0, np.float32)
    for a, gy, gx, c, tx, ty, tw, th in cells:
        o[a, 0, gy, gx], o[a, 1, gy, gx], o[a, 2, gy, gx], o[a, 3, gy, gx] = tx, ty, tw, th
        o[a, 4, gy, gx] = 12.0
        o[a, 5 + c, gy, gx] = 12.0
    return o.reshape(1, 21, 4, 4)


class FakeRunner:
    version = "fake"
    device = "cpu"

    def __init__(self, outputs):
        self.outputs = outputs
        self.inputs = []

    def run(self, x):
        self.inputs.append(x)
        return self.outputs


def fake_model(spec, outputs, backend=BACKEND_ORT_CPU):
    return LoadedModel(path="m.aimodel", backend=backend, header={"title": spec["title"]}, spec=spec,
                       runner=FakeRunner(outputs))


def test_letterbox_and_classify_preprocessing():
    frame = np.zeros((48, 64, 3), np.uint8)
    frame[..., 2] = 255                                         # BGR red
    x, (r, px, py) = preprocess_letterbox(inference.to_rgb(frame), det_spec())
    assert x.shape == (1, 3, 32, 32) and x.dtype == np.float32
    assert (r, px, py) == (0.5, 0, 4)                            # 64x48 -> 32x24, centred vertically
    assert np.allclose(x[0, :, 0, 0], 114 / 255) and np.allclose(x[0, :, 10, 10], [1, 0, 0])   # RGB order
    x = preprocess_classify(inference.to_rgb(np.full((20, 30), 128, np.uint8)), cls_spec())   # grayscale
    assert x.shape == (1, 3, 8, 8) and np.allclose(x, (128 / 255 - 0.5) / 0.25, atol=1e-5)
    with pytest.raises(ModelError):
        inference.to_rgb(np.zeros((4, 4, 3), np.float32))


def test_yolo_decode_matches_hand_calculation():
    raw = yolo_raw([(0, 1, 2, 1, 0.0, 0.0, 0.0, 0.0)])
    boxes, scores, labels = decode_yolo([raw], det_spec(), 0.5)
    assert len(boxes) == 1 and labels[0] == 1
    # centre ((0.5 + 2) * 8, (0.5 + 1) * 8) = (20, 12); size = anchor 10 x 6
    assert np.allclose(boxes[0], [15, 9, 25, 15]) and scores[0] > 0.99
    spec = det_spec()
    spec["decode"]["scale_xy"] = 1.05                            # YOLOv4 grid sensitivity: same centre at 0.5
    assert np.allclose(decode_yolo([raw], spec, 0.5)[0][0], [15, 9, 25, 15])


def test_nms_is_per_class():
    b = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [0, 0, 10, 10], [20, 20, 30, 30]], float)
    s = np.array([0.9, 0.8, 0.7, 0.6])
    keep = nms(b, s, np.array([0, 0, 1, 0]), 0.45, 300)
    assert keep.tolist() == [0, 2, 3]
    assert nms(b, s, np.array([0, 0, 1, 0]), 0.45, 2).tolist() == [0, 2]
    assert nms(np.zeros((0, 4)), np.zeros(0), np.zeros(0, int), 0.45, 5).size == 0


def test_detect_maps_back_to_the_original_image():
    raw = yolo_raw([(0, 1, 2, 1, 0.0, 0.0, 0.0, 0.0), (1, 2, 2, 0, 0.0, 0.0, 0.0, 0.0)])
    model = fake_model(det_spec(), [raw])
    res = detect(model, np.zeros((48, 64, 3), np.uint8))
    assert res["count"] == 2 and res["counts"] == {"scratch": 1, "ok": 1} and res["image_size"] == [64, 48]
    o = next(x for x in res["objects"] if x["class"] == "scratch")
    # network box [15, 9, 25, 15]; letterbox r = 0.5, pad y = 4 -> [30, 10, 50, 22]
    assert o["box"] == [30.0, 10.0, 50.0, 22.0]
    assert detect(model, np.zeros((48, 64, 3), np.uint8), conf=0.9999999)["count"] == 0
    assert detect(model, np.zeros((48, 64, 3), np.uint8))["conf_threshold"] == 0.5        # from training


def _write(tmp_path, spec, files=("model.onnx",), header=None, name="m.aimodel"):
    payload = {"model.json": json.dumps(spec).encode()}
    for f in files:
        payload[f] = b"graph"
    path = tmp_path / name
    path.write_bytes(pack(header or {"title": spec["title"], "task": spec["task"]}, payload))
    return path


def test_load_model_reports_user_errors(tmp_path):
    with pytest.raises(ModelError, match="No model file"):
        load_model("", BACKEND_ORT_CPU, "detect")
    with pytest.raises(ModelError, match="not found"):
        load_model(str(tmp_path / "x.aimodel"), BACKEND_ORT_CPU, "detect")
    p = _write(tmp_path, det_spec())
    with pytest.raises(ModelError, match="Object Detection Model node"):
        load_model(str(p), BACKEND_ORT_CPU, "classify")
    with pytest.raises(ModelError, match="without PyTorch"):
        load_model(str(p), BACKEND_TORCH_CPU, "detect")
    bad = tmp_path / "bad.aimodel"
    data = bytearray(p.read_bytes())
    data[-5] ^= 1
    bad.write_bytes(bytes(data))
    with pytest.raises(ModelError, match="damaged"):
        load_model(str(bad), BACKEND_ORT_CPU, "detect")
    (tmp_path / "zip.aimodel").write_bytes(b"PK\x03\x04 not a model")
    with pytest.raises(ModelError, match="not an .aimodel"):
        load_model(str(tmp_path / "zip.aimodel"), BACKEND_ORT_CPU, "detect")
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        with pytest.raises(ModelError, match="ONNX Runtime is not installed"):
            load_model(str(p), BACKEND_ORT_CPU, "detect")


def _run(node, msg):
    return asyncio.run(node.process(msg))


def test_detection_node_end_to_end(monkeypatch):
    raw = yolo_raw([(0, 1, 2, 1, 0.0, 0.0, 0.0, 0.0)])
    loads = []

    def fake_load(path, backend, task):
        loads.append((path, backend, task))
        return fake_model(det_spec(), [raw], backend)

    monkeypatch.setattr(inference, "load_model", fake_load)
    monkeypatch.setattr(inference, "model_key", lambda path, backend: (path, backend))
    node = ObjectDetectionModelNode("det1", params={"title": "Station A", "model_file": "a.aimodel"})
    frame = np.zeros((48, 64, 3), np.uint8)
    name = images.write(frame, name=images.block_name_for("test_ai_in"))
    try:
        out = _run(node, NodeMessage(img=name, payload={"camera": 1}))
        res = out.payload["detection"]
        assert res["model"] == "Station A" and res["count"] == 1 and res["objects"][0]["box"] == [30, 10, 50, 22]
        assert out.payload["camera"] == 1 and out.img != name and node.status == "1 object"
        drawn = images.read(out.img)
        assert drawn.shape == frame.shape and drawn.any()                     # boxes drawn on a copy
        assert not images.read(name).any()                                    # the input frame is untouched
        _run(node, NodeMessage(img=name))
        assert len(loads) == 1                                                # loaded once
        node.update_params({"backend": BACKEND_TORCH_CPU, "draw": False, "output_key": "line1"})
        out = _run(node, NodeMessage(img=name))
        assert len(loads) == 2 and loads[-1][1] == BACKEND_TORCH_CPU          # backend change -> reload
        assert out.img == name and "line1" in out.payload
        with pytest.raises(NodeUserError, match="No image"):
            _run(node, NodeMessage())
    finally:
        node.dispose()
        images.release(name)


def test_classification_node_and_wrong_model(monkeypatch):
    model = fake_model(cls_spec(), [np.array([[0.0, 2.0]], np.float32)])
    monkeypatch.setattr(inference, "load_model", lambda path, backend, task: model)
    monkeypatch.setattr(inference, "model_key", lambda path, backend: (path, backend))
    node = ClassificationModelNode("c1", params={"model_file": "c.aimodel", "top_k": 2})
    name = images.write(np.zeros((20, 30, 3), np.uint8), name=images.block_name_for("test_ai_cls"))
    try:
        out = _run(node, NodeMessage(img=name))
        res = out.payload["classification"]
        assert res["class"] == "scratch" and abs(res["conf"] - 0.8808) < 1e-3 and len(res["top"]) == 2
        assert res["model"] == "Classification" and node.status.startswith("scratch")

        def wrong(path, backend, task):
            raise ModelError("m.aimodel is a object detection model")

        monkeypatch.setattr(inference, "load_model", wrong)
        node2 = ClassificationModelNode("c2", params={"model_file": "d.aimodel"})
        with pytest.raises(NodeUserError, match="object detection"):
            _run(node2, NodeMessage(img=name))
    finally:
        node.dispose()
        images.release(name)


def test_nodes_are_registered_with_file_filter():
    from AiTawan.core.node_registry import global_node_registry

    for ntype in ("ClassificationModelNode", "ObjectDetectionModelNode"):
        spec = global_node_registry.get_spec(ntype)
        assert spec is not None and spec.category == "AI Vision"
        f = spec.get_param("model_file")
        assert f.type == "file" and getattr(f, "file_filter") == "AiTawan model (*.aimodel)"
        assert spec.get_param("backend").options == inference.BACKENDS
        assert "file_filter" in json.dumps(spec.model_dump())                # reaches the UI over ZMQ


def test_cuda_dll_dirs_found_from_nvidia_installers(tmp_path, monkeypatch):
    cuda = tmp_path / "CUDA" / "v12.8"
    (cuda / "bin").mkdir(parents=True)
    cudnn = tmp_path / "PF" / "NVIDIA" / "CUDNN" / "v9.5" / "bin" / "12.6"
    cudnn.mkdir(parents=True)
    monkeypatch.setenv("CUDA_PATH", str(cuda))
    monkeypatch.setenv("ProgramFiles", str(tmp_path / "PF"))
    dirs = inference.cuda_dll_dirs()
    assert str(cuda / "bin") in dirs and str(cudnn) in dirs
    monkeypatch.setenv("PATH", "x")
    inference._use_cuda_dll_dirs()
    import os

    assert os.environ["PATH"].startswith(str(cuda / "bin")) or os.environ["PATH"].startswith(str(cudnn))


def test_check_model_command(tmp_path, monkeypatch):
    import json as _json

    import run_app

    raw = yolo_raw([(0, 1, 2, 1, 0.0, 0.0, 0.0, 0.0)])
    p = _write(tmp_path, det_spec())
    monkeypatch.setattr(inference, "load_model", lambda path, backend, task: fake_model(det_spec(), [raw], backend))
    monkeypatch.setenv("AITAWAN_LOG_DIR", str(tmp_path / "logs"))
    out = tmp_path / "r.json"
    assert run_app.run_check_model(str(p), None, None, str(out)) == 0
    res = _json.loads(out.read_text(encoding="utf-8"))
    assert res["ok"] and res["task"] == "detect" and res["result"]["count"] == 1
    assert (tmp_path / "logs" / "checkmodel-report.json").is_file()
    assert run_app.run_check_model(str(tmp_path / "missing.aimodel"), None, None, str(out)) == 1
    assert "FileNotFoundError" in _json.loads(out.read_text(encoding="utf-8"))["error"]
