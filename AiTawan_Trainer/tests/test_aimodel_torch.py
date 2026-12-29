"""Build .aimodel packages with PyTorch - runs where torch + torchvision are installed (the training PC).

    pytest tests/test_aimodel_torch.py -v

ONNX parts need ``pip install onnx onnxruntime`` (skipped otherwise).
"""

from __future__ import annotations

import io
import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("cryptography")

from aitawan_trainer.aimodel_format import unpack  # noqa: E402
from aitawan_trainer.detection.anchors import default_anchors  # noqa: E402
from aitawan_trainer.torch_backend.aimodel_export import AimodelExportError, build_aimodel  # noqa: E402
from aitawan_trainer.torch_backend.detect_models import build_detector  # noqa: E402
from aitawan_trainer.torch_backend.models import build_model  # noqa: E402

CLASSES = ["ok", "ng", "other"]


def _export_folder(tmp_path, task, arch, size):
    d = tmp_path / arch
    d.mkdir()
    torch.manual_seed(0)
    spec = {"schema": "aitawan-torch-model/1", "task": task, "arch": arch, "classes": CLASSES,
            "input": {"size": size}, "weights_file": "model.pt", "run_id": "r1"}
    if task == "detect":
        anchors = default_anchors(6 if "tiny" in arch else 9, size)
        model = build_detector(arch, len(CLASSES), size, anchors)
        spec["anchors"] = [list(a) for a in anchors]
        spec["postprocess"] = {"conf_threshold": 0.3}
    else:
        model = build_model(arch, len(CLASSES), size)
    model.eval()
    torch.save({"weights": model.state_dict()}, d / "model.pt")
    (d / "model.json").write_text(json.dumps(spec), encoding="utf-8")
    return d, model


def _formats():
    try:
        import onnx  # noqa: F401, PLC0415
    except ImportError:
        return ("torchscript",)
    return ("onnx", "torchscript")


@pytest.mark.parametrize(("task", "arch", "size"), [("classify", "tinycnn", 64), ("classify", "resnet18", 64),
                                                     ("detect", "yolov4-tiny", 128), ("detect", "yolov3-tiny", 128)])
def test_build_and_read_back(tmp_path, task, arch, size):
    folder, model = _export_folder(tmp_path, task, arch, size)
    res = build_aimodel(folder, tmp_path / "out" / "m.aimodel", title="สายพาน 1", formats=_formats())
    data = (tmp_path / "out" / "m.aimodel").read_bytes()
    head, files = unpack(data)
    assert head["title"] == "สายพาน 1" and head["task"] == task and head["classes"] == CLASSES
    spec = json.loads(files["model.json"])
    assert spec["input"]["size"] == size and spec["layout"] == "NCHW"
    x = torch.rand(1, 3, size, size)
    ts = torch.jit.load(io.BytesIO(files["model.ts"]), map_location="cpu")
    with torch.no_grad():
        got = ts(x)
        want = model.net(x) if task == "detect" else model(x)
    got = list(got) if isinstance(got, tuple | list) else [got]
    want = list(want) if isinstance(want, tuple | list) else [want]
    assert len(got) == len(want) == len(spec["outputs"])
    for g, w, shape in zip(got, want, spec["output_shapes"], strict=True):
        assert list(g.shape) == shape and torch.allclose(g, w, atol=1e-4, rtol=1e-4)
    if task == "detect":
        d = spec["decode"]
        assert d["type"] == "yolo" and len(d["anchors"]) == len(d["strides"]) == len(spec["outputs"])
        assert spec["postprocess"]["conf_threshold"] == 0.3
    else:
        assert spec["input"]["mean"] and spec["postprocess"]["type"] == "softmax"
    if "onnx" in _formats():
        assert "model.onnx" in files and res["checks"]


def test_unsupported_detector_is_refused(tmp_path):
    d = tmp_path / "fcos"
    d.mkdir()
    model = build_detector("fcos_resnet50_fpn", 2, 128, None)
    torch.save({"weights": model.state_dict()}, d / "model.pt")
    (d / "model.json").write_text(json.dumps({"task": "detect", "arch": "fcos_resnet50_fpn", "classes": ["a", "b"],
                                              "input": {"size": 128}, "weights_file": "model.pt"}), encoding="utf-8")
    with pytest.raises(AimodelExportError, match="yolov"):
        build_aimodel(d, tmp_path / "x.aimodel", formats=("torchscript",))
    assert not (tmp_path / "x.aimodel").exists()
