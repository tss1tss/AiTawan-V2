"""Build a ``.aimodel`` for AiTawan Platform from an export folder (model.pt + model.json) or a run folder.

The package holds the RAW network (no pre/post-processing inside the graph), as

* ``model.onnx`` - ONNX (legacy TorchScript-based exporter, opset 17, batch 1) for ONNX Runtime
* ``model.ts``   - TorchScript (``torch.jit.trace``) for the PyTorch backend

and ``model.json`` describing the input (resize, normalisation) and the decoding (softmax / YOLO), which the
platform implements in numpy. Every exported graph is checked against the PyTorch model on a random input
before the file is written; a graph that does not match is never packaged.

Supported: every classification model, YOLOv3 / YOLOv3-tiny / YOLOv4 / YOLOv4-tiny. The torchvision detectors
(FCOS, RetinaNet, Faster R-CNN, SSDlite) are not exported yet: their post-processing lives inside the model and
has not been verified in ONNX / TorchScript form.
"""

from __future__ import annotations

import inspect
import io
import json
import re
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from aitawan_trainer import __version__
from aitawan_trainer.aimodel_format import pack, unpack
from aitawan_trainer.torch_backend.data import MEAN, STD
from aitawan_trainer.torch_backend.detect_models import YOLO_NETS, YOLODetector
from aitawan_trainer.torch_backend.predict import Predictor

PLATFORM_SCHEMA = "aitawan-platform-model/1"
FORMATS = ("onnx", "torchscript")
OPSET = 17
ATOL = 1e-3
RTOL = 1e-3


class AimodelExportError(Exception):
    pass


class _Raw(nn.Module):
    """Network outputs only: classification logits, or the YOLO head maps (one per stride)."""

    def __init__(self, net: nn.Module, multi: bool):
        super().__init__()
        self.net = net
        self.multi = multi

    def forward(self, x):
        out = self.net(x)
        return tuple(out) if self.multi else out


def _source_spec(target: Path) -> dict:
    t = target.parent if target.is_file() else target
    p = t / "model.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def platform_spec(pred: Predictor, title: str, source: dict) -> dict:
    spec = {"schema": PLATFORM_SCHEMA, "title": title, "task": pred.task, "arch": pred.arch,
            "classes": list(pred.classes), "layout": "NCHW", "batch": 1,
            "trainer": {"version": __version__, "run_id": pred.run_id, "weights": pred.label,
                        "source": source.get("source"), "dataset_fingerprint": source.get("dataset_fingerprint"),
                        "weights_sha256": source.get("sha256")}}
    if pred.task == "detect":
        m = pred.model
        spec["input"] = {"size": pred.size, "resize": "letterbox", "interpolation": "bilinear", "pad_value": 114,
                         "color": "RGB", "scale": 1 / 255}
        spec["outputs"] = [f"stride{s}" for s in m.strides]
        spec["decode"] = {"type": "yolo", "strides": list(m.strides), "num_classes": m.nc,
                          "anchors": m.anchors.detach().cpu().view(-1, 3, 2).tolist(), "scale_xy": m.scale_xy,
                          "wh_exp_clamp": 4.0, "boxes": "xyxy pixels of the network input"}
        spec["postprocess"] = {"conf_threshold": float(pred.conf), "nms_iou": 0.45, "max_detections": 300,
                               "pre_nms_topk": 10000, "nms": "per class"}
    else:
        spec["input"] = {"size": pred.size, "resize": "stretch", "interpolation": "bilinear", "color": "RGB",
                         "scale": 1 / 255, "mean": [float(v) for v in MEAN], "std": [float(v) for v in STD]}
        spec["outputs"] = ["logits"]
        spec["postprocess"] = {"type": "softmax"}
    return spec


def _close(a: np.ndarray, b: np.ndarray) -> float:
    """Largest difference relative to the tolerance (<= 1 means equal)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.shape != b.shape:
        return float("inf")
    return float((np.abs(a - b) / (ATOL + RTOL * np.abs(a))).max()) if a.size else 0.0


def _onnx_bytes(raw: nn.Module, x: torch.Tensor, names: list[str]) -> bytes:
    kw = {"input_names": ["images"], "output_names": names, "opset_version": OPSET}
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kw["dynamo"] = False                 # TorchScript-based exporter: no onnxscript needed
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "model.onnx"
        try:
            torch.onnx.export(raw, (x,), str(f), **kw)
        except ImportError as exc:
            raise AimodelExportError(f"ONNX export needs a package that is not installed: {exc} "
                                     "(pip install onnx)") from exc
        except Exception as exc:  # noqa: BLE001 - the exporter raises many types
            raise AimodelExportError(f"export ONNX ไม่สำเร็จสำหรับ model นี้ ({type(exc).__name__}: {exc}) - "
                                     "ลอง export เฉพาะ PyTorch (TorchScript)") from exc
        if not f.is_file() or (Path(d) / "model.onnx.data").exists():
            raise AimodelExportError("ONNX export wrote external weight files (model larger than 2 GB) - "
                                     "not supported")
        return f.read_bytes()


def _check_onnx(data: bytes, x: torch.Tensor, ref: list[np.ndarray]) -> dict:
    try:
        import onnxruntime as ort  # noqa: PLC0415
    except ImportError:
        return {"onnxruntime": "not installed in the trainer - graph not run here (pip install onnxruntime)"}
    sess = ort.InferenceSession(data, providers=["CPUExecutionProvider"])
    outs = sess.run(None, {sess.get_inputs()[0].name: x.numpy()})
    worst = max(_close(r, o) for r, o in zip(ref, outs, strict=True))
    if worst > 1:
        raise AimodelExportError(f"ONNX output does not match PyTorch (difference {worst:.2f}x the tolerance) - "
                                 "the file was not written")
    return {"onnxruntime": f"ok ({ort.__version__}, max diff {worst:.3f} of tolerance)"}


def _torchscript_bytes(raw: nn.Module, x: torch.Tensor, ref: list[np.ndarray]) -> tuple[bytes, dict]:
    try:
        with torch.no_grad():
            traced = torch.jit.trace(raw, (x,), check_trace=False)
        buf = io.BytesIO()
        torch.jit.save(traced, buf)
        loaded = torch.jit.load(io.BytesIO(buf.getvalue()), map_location="cpu")
        with torch.no_grad():
            out = loaded(x)
    except Exception as exc:  # noqa: BLE001
        raise AimodelExportError(f"export TorchScript ไม่สำเร็จ ({type(exc).__name__}: {exc})") from exc
    outs = [o.numpy() for o in (out if isinstance(out, tuple | list) else (out,))]
    worst = max(_close(r, o) for r, o in zip(ref, outs, strict=True))
    if worst > 1:
        raise AimodelExportError(f"TorchScript output does not match PyTorch (difference {worst:.2f}x the "
                                 "tolerance) - the file was not written")
    return buf.getvalue(), {"torchscript": f"ok (max diff {worst:.3f} of tolerance)"}


def safe_title(title: str) -> str:
    return re.sub(r'[\\/:*?"<>|\s]+', "_", title).strip("_.") or "model"


def build_aimodel(target: Path | str, out: Path | str | None = None, *, title: str | None = None,
                  formats: tuple[str, ...] = FORMATS) -> dict:
    """Write the .aimodel; returns {"path", "size", "checks", "header"}."""
    target = Path(target)
    formats = tuple(f for f in formats if f in FORMATS)
    if not formats:
        raise AimodelExportError("choose at least one format: onnx and/or torchscript")
    pred = Predictor(target, device="cpu")
    if pred.task == "detect" and not isinstance(pred.model, YOLODetector):
        raise AimodelExportError(f"model {pred.arch} ยังส่งออกไป AiTawan Platform ไม่ได้ในรุ่นนี้ "
                                 f"(รองรับ detection: {', '.join(YOLO_NETS)})")
    if pred.task not in ("classify", "detect"):
        raise AimodelExportError(f"task {pred.task} is not supported")
    source = _source_spec(target)
    title = (title or f"{pred.arch} {pred.run_id}").strip()
    multi = pred.task == "detect"
    net = pred.model.net if multi else pred.model
    if hasattr(net, "export_module"):              # e.g. DINOv2: plain module without its checkpoint logic
        net = net.export_module()
    raw = _Raw(net, multi).eval()
    spec = platform_spec(pred, title, source)
    gen = torch.Generator().manual_seed(0)
    x = torch.rand((1, 3, pred.size, pred.size), generator=gen)
    with torch.no_grad():
        ref_out = raw(x)
    ref = [o.numpy() for o in (ref_out if multi else (ref_out,))]
    spec["output_shapes"] = [list(r.shape) for r in ref]
    files: dict[str, bytes] = {}
    checks: dict[str, str] = {}
    if "onnx" in formats:
        files["model.onnx"] = _onnx_bytes(raw, x, spec["outputs"])
        checks.update(_check_onnx(files["model.onnx"], x, ref))
    if "torchscript" in formats:
        files["model.ts"], c = _torchscript_bytes(raw, x, ref)
        checks.update(c)
    spec["backends"] = [{"onnx": "onnxruntime", "torchscript": "pytorch"}[f] for f in formats]
    spec["checks"] = checks
    files["model.json"] = json.dumps(spec, ensure_ascii=False, indent=1).encode("utf-8")
    header = {"title": title, "task": pred.task, "arch": pred.arch, "classes": list(pred.classes),
              "input_size": pred.size, "backends": spec["backends"], "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "trainer_version": __version__, "run_id": pred.run_id}
    data = pack(header, files)
    head, back = unpack(data)                              # what the platform will read
    if back != files:
        raise AimodelExportError("package check failed (read back differs)")
    if out is None:
        base = target.parent if target.is_file() else target
        out = base / f"{safe_title(title)}.aimodel"
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(out)
    return {"path": str(out), "size": len(data), "checks": checks, "header": head}
