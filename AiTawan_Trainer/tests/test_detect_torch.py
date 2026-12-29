"""Detection models with PyTorch - runs only where torch + torchvision are installed (the training PC).

    pytest tests/test_detect_torch.py -v
"""

from __future__ import annotations

import io
import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from aitawan_trainer.detection.anchors import default_anchors  # noqa: E402
from aitawan_trainer.engine.control import QueueControl  # noqa: E402
from aitawan_trainer.projects import fingerprint  # noqa: E402
from aitawan_trainer.protocol.config import ARCHS, preset  # noqa: E402
from aitawan_trainer.protocol.run import create_run  # noqa: E402
from aitawan_trainer.session import build_torch_loop  # noqa: E402
from aitawan_trainer.synthetic import make_synthetic_detect_project  # noqa: E402
from aitawan_trainer.torch_backend.detect_models import (  # noqa: E402
    TV_ARCHS,
    YOLO_NETS,
    anchor_count,
    box_iou,
    build_detector,
    ciou,
)

ALL = list(YOLO_NETS) + list(TV_ARCHS)


def _targets():
    return [{"boxes": torch.tensor([[10.0, 12.0, 60.0, 70.0], [70.0, 20.0, 120.0, 50.0]]),
             "labels": torch.tensor([0, 2])},
            {"boxes": torch.zeros((0, 4)), "labels": torch.zeros((0,), dtype=torch.long)}]   # empty image


def _model(arch, size):
    k = anchor_count(arch)
    return build_detector(arch, 3, size, default_anchors(k, size) if k else None)


def test_ciou_and_iou():
    b = torch.tensor([[0.0, 0.0, 10.0, 10.0], [5.0, 5.0, 15.0, 15.0]])
    assert torch.allclose(ciou(b, b), torch.ones(2), atol=1e-5)
    assert ciou(b[:1], b[1:]).item() < box_iou(b[:1], b[1:]).item()
    assert abs(box_iou(b[:1], b[1:]).item() - 25 / 175) < 1e-5


@pytest.mark.parametrize("arch", ALL)
def test_every_model_trains_and_detects(arch):
    size = ARCHS[arch].get("input_fixed") or 128
    torch.manual_seed(0)
    m = _model(arch, size)
    x = torch.rand(2, 3, size, size)
    m.train()
    loss, parts = m.loss(x, _targets())
    assert torch.isfinite(loss) and parts["loss"] > 0
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    m.eval()
    out = m.detect(x, conf=0.001)
    assert len(out) == 2
    for o in out:
        assert o["boxes"].shape[-1] == 4 and len(o["boxes"]) == len(o["scores"]) == len(o["labels"])
        if len(o["boxes"]):
            assert o["boxes"].min() >= -1 and o["boxes"].max() <= size + 1
            assert o["labels"].min() >= 0 and o["labels"].max() < 3


def test_yolo_can_overfit_one_batch():
    torch.manual_seed(0)
    size = 128
    m = _model("yolov4-tiny", size)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    x = torch.rand(2, 3, size, size)
    t = _targets()
    m.train()
    first = None
    for _ in range(80):
        opt.zero_grad()
        loss, _ = m.loss(x, t)
        loss.backward()
        opt.step()
        first = first or loss.item()
    assert loss.item() < 0.4 * first
    det = m.detect(x, conf=0.1)[0]          # train-mode BatchNorm: the statistics it was fitted with
    assert len(det["boxes"]) and box_iou(det["boxes"], t[0]["boxes"]).max() > 0.5


def test_detection_training_loop_end_to_end(tmp_path):
    from aitawan_trainer.model_export import export_best
    from aitawan_trainer.torch_backend.predict import Predictor, serve

    project = make_synthetic_detect_project(tmp_path / "d", images=24, size=128)
    cfg = preset("detect", "yolov3-tiny", "fast", "split_v1", device="cpu", precision="fp32",
                 input={"size": 128}, batch={"size": 4}, schedule={"epochs": 2, "warmup_epochs": 0},
                 data={"workers": 0}, checkpoint={"every_minutes": 0}, early_stop={"patience": 0})
    fp, shas = fingerprint(project, "split_v1")
    run = create_run(project.root, cfg, dataset_fingerprint=fp, split_sha256=shas,
                     classes=project.split_classes("split_v1"), run_id="r")
    ctl = QueueControl()
    loop = build_torch_loop(run, cfg, ctl, step_every=1)
    loop.events.listeners.append(lambda ev: ctl.send("stop") if ev["type"] == "step" and ev["step"] == 5 else None)
    assert loop.start() == "stopped"
    loop.events.close()
    meta = json.loads((run.root / "model_meta.json").read_text())
    assert len(meta["anchors"]) == 6
    loop = build_torch_loop(run, cfg, QueueControl())
    assert loop.start("resume") == "completed"
    loop.events.close()
    report = json.loads((run.eval_dir / "test_report.json").read_text())
    assert 0.0 <= report["metrics"]["map50"] <= 1.0 and report["extra"]["task"] == "detect"
    assert report["extra"]["samples"] and "gt" in report["extra"]["samples"][0]
    folder = export_best(run)
    spec = json.loads((folder / "model.json").read_text())
    assert spec["task"] == "detect" and spec["anchors"] == meta["anchors"] and spec["input"]["resize"] == "letterbox"
    img = str(project.image_path(project.read_split("split_v1")[1]["test"][0]))
    res = Predictor(folder, device="cpu").predict_paths([img], conf=0.001)
    assert "objects" in res[0] and all(len(o["box"]) == 4 for o in res[0]["objects"])
    out = io.StringIO()
    serve(folder, device="cpu", stdin=io.StringIO(json.dumps({"id": 1, "paths": [img], "conf": 0.5}) + "\n"),
          stdout=out)
    msgs = [json.loads(x) for x in out.getvalue().splitlines()]
    assert msgs[0]["task"] == "detect" and msgs[1]["results"][0]["path"] == img
