"""Run models trained with AiTawan Trainer (``.aimodel``) inside the Engine.

* ``load_model``  decrypts the package and opens the runtime chosen by the user:
  ONNX Runtime (CPU / CUDA) for ``model.onnx`` or PyTorch (CPU / CUDA) for ``model.ts`` (TorchScript)
* the networks are raw (no pre/post-processing in the graph): resizing, normalisation, softmax and YOLO
  decoding + NMS are done here in numpy / OpenCV, exactly as described by the package's ``model.json``

Every call here is blocking: nodes run it with ``asyncio.to_thread`` (AGENTS.md rule 6).
Images arrive as OpenCV frames (BGR, uint8); the models were trained on RGB.
"""

from __future__ import annotations

import io
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from AiTawan.core.aimodel import AimodelError, unpack

BACKEND_ORT_CPU = "ONNX Runtime (CPU)"
BACKEND_ORT_CUDA = "ONNX Runtime (CUDA)"
BACKEND_TORCH_CPU = "PyTorch (CPU)"
BACKEND_TORCH_CUDA = "PyTorch (CUDA)"
BACKENDS = [BACKEND_ORT_CPU, BACKEND_ORT_CUDA, BACKEND_TORCH_CPU, BACKEND_TORCH_CUDA]
PLATFORM_SCHEMA = "aitawan-platform-model/1"
TASK_NAMES = {"classify": "classification", "detect": "object detection", "segment": "segmentation"}


class ModelError(Exception):
    """A problem the user can fix (wrong file, missing package, no GPU...). Message is shown on the node."""


# ---------------------------------------------------------------------------
# runtimes: raw network outputs for one NCHW float32 batch
# ---------------------------------------------------------------------------


def cuda_dll_dirs() -> list[str]:
    """Folders of the CUDA 12 / cuDNN 9 DLLs installed by NVIDIA's Windows installers.

    The CUDA Toolkit installer sets CUDA_PATH (bin = cudart, cublas ...); the cuDNN 9 installer puts its DLLs in
    C:\\Program Files\\NVIDIA\\CUDNN\\v9.x\\bin\\12.x without adding them to PATH."""
    import glob

    dirs: list[str] = []
    for key, value in os.environ.items():
        if key.upper() == "CUDA_PATH" or key.upper().startswith("CUDA_PATH_V12"):
            dirs.append(os.path.join(value, "bin"))
    program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    cudnn_root = os.path.join(program_files, "NVIDIA", "CUDNN")
    for pattern in ("v9*",):
        for version_dir in sorted(glob.glob(os.path.join(cudnn_root, pattern)), reverse=True):
            dirs += sorted(glob.glob(os.path.join(version_dir, "bin", "12*")), reverse=True)
            dirs.append(os.path.join(version_dir, "bin"))
    seen: list[str] = []
    for d in dirs:
        if os.path.isdir(d) and d not in seen:
            seen.append(d)
    return seen


def _use_cuda_dll_dirs() -> list[str]:
    """Make the NVIDIA DLL folders findable for onnxruntime_providers_cuda.dll (PATH + DLL search path)."""
    dirs = cuda_dll_dirs()
    current = os.environ.get("PATH", "").split(os.pathsep)
    missing = [d for d in dirs if d not in current]
    if missing:
        os.environ["PATH"] = os.pathsep.join(missing + current)
    for d in dirs:
        try:
            os.add_dll_directory(d)          # Windows only; keeps the directory registered for this process
        except (AttributeError, OSError):
            pass
    return dirs


class OnnxRunner:
    def __init__(self, data: bytes, cuda: bool):
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ModelError("ONNX Runtime is not installed (pip install onnxruntime-gpu) - "
                             "or choose a PyTorch backend") from exc
        available = ort.get_available_providers()
        if cuda and "CUDAExecutionProvider" not in available:
            raise ModelError("ONNX Runtime on this PC has no CUDA support (installed providers: "
                             f"{', '.join(available)}). Install onnxruntime-gpu with CUDA 12 + cuDNN 9, "
                             "or choose ONNX Runtime (CPU)")
        dll_dirs = _use_cuda_dll_dirs() if cuda else []
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if cuda else ["CPUExecutionProvider"]
        try:
            self.session = ort.InferenceSession(data, providers=providers)
        except Exception as exc:  # noqa: BLE001 - onnxruntime raises its own exception types
            raise ModelError(f"ONNX Runtime cannot open the model: {exc}") from exc
        if cuda and "CUDAExecutionProvider" not in self.session.get_providers():
            where = "; ".join(dll_dirs) or "no CUDA_PATH and no C:\\Program Files\\NVIDIA\\CUDNN\\v9.x found"
            raise ModelError("ONNX Runtime could not start CUDA: install NVIDIA CUDA Toolkit 12.x and cuDNN 9 for "
                             f"CUDA 12 (searched: {where}) - or choose ONNX Runtime (CPU)")
        self.input_name = self.session.get_inputs()[0].name
        self.device = "cuda" if cuda else "cpu"
        self.version = f"onnxruntime {ort.__version__}"

    def run(self, x: np.ndarray) -> list[np.ndarray]:
        return [np.asarray(o) for o in self.session.run(None, {self.input_name: x})]


class TorchRunner:
    def __init__(self, data: bytes, cuda: bool):
        try:
            import torch
        except ImportError as exc:
            raise ModelError("PyTorch is not installed on this PC - choose an ONNX Runtime backend") from exc
        if cuda and not torch.cuda.is_available():
            raise ModelError("PyTorch on this PC cannot use CUDA (CPU-only build or no NVIDIA driver) - "
                             "choose PyTorch (CPU)")
        self.torch = torch
        self.device = "cuda" if cuda else "cpu"
        try:
            self.module = torch.jit.load(io.BytesIO(data), map_location=self.device)
        except Exception as exc:  # noqa: BLE001
            raise ModelError(f"PyTorch cannot open the model: {exc}") from exc
        self.module.eval()
        self.version = f"torch {torch.__version__}"

    def run(self, x: np.ndarray) -> list[np.ndarray]:
        torch = self.torch
        with torch.inference_mode():
            out = self.module(torch.from_numpy(x).to(self.device))
        outs = out if isinstance(out, (tuple, list)) else (out,)
        return [o.float().cpu().numpy() for o in outs]


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------


@dataclass
class LoadedModel:
    path: str
    backend: str
    header: dict
    spec: dict
    runner: Any
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def task(self) -> str:
        return self.spec["task"]

    @property
    def classes(self) -> list[str]:
        return list(self.spec["classes"])

    @property
    def title(self) -> str:
        return str(self.spec.get("title") or self.header.get("title") or Path(self.path).stem)

    def run(self, x: np.ndarray) -> list[np.ndarray]:
        with self.lock:
            return self.runner.run(np.ascontiguousarray(x, dtype=np.float32))


def model_key(path: str, backend: str) -> tuple:
    """Changes when the file is replaced or the backend is changed (the node then reloads)."""
    st = os.stat(path)
    return (os.path.abspath(path), st.st_mtime_ns, st.st_size, backend)


def load_model(path: str, backend: str, task: str) -> LoadedModel:
    """Decrypt, check and open a ``.aimodel`` for ``task`` ("classify" / "detect"). Raises ModelError."""
    path = str(path or "").strip().strip('"')
    if not path:
        raise ModelError("No model file selected - open the settings (gear) and choose a .aimodel file")
    if not os.path.isfile(path):
        raise ModelError(f"Model file not found: {path}")
    if backend not in BACKENDS:
        raise ModelError(f"Unknown backend '{backend}' - choose one of: {', '.join(BACKENDS)}")
    try:
        with open(path, "rb") as f:
            data = f.read()
        header, files = unpack(data)
    except AimodelError as exc:
        raise ModelError(f"{Path(path).name}: {exc}") from exc
    except OSError as exc:
        raise ModelError(f"Cannot read {path}: {exc}") from exc
    try:
        spec = json.loads(files["model.json"].decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ModelError(f"{Path(path).name}: model description is damaged") from exc
    if spec.get("schema") != PLATFORM_SCHEMA:
        raise ModelError(f"{Path(path).name}: model format {spec.get('schema')} is not supported by this version")
    if spec.get("task") != task:
        raise ModelError(f"{Path(path).name} is a {TASK_NAMES.get(spec.get('task'), spec.get('task'))} model - "
                         f"use it in the {TASK_NAMES.get(spec.get('task'), '?').title()} Model node "
                         f"(this node needs a {TASK_NAMES[task]} model)")
    if task == "detect" and spec.get("decode", {}).get("type") != "yolo":
        raise ModelError(f"{Path(path).name}: detection decoder '{spec.get('decode', {}).get('type')}' "
                         "is not supported by this version")
    onnx = backend in (BACKEND_ORT_CPU, BACKEND_ORT_CUDA)
    member = "model.onnx" if onnx else "model.ts"
    if member not in files:
        has = [b for b, m in ((BACKEND_ORT_CPU.split(" (")[0], "model.onnx"),
                              (BACKEND_TORCH_CPU.split(" (")[0], "model.ts")) if m in files]
        raise ModelError(f"{Path(path).name} was exported without {'ONNX' if onnx else 'PyTorch (TorchScript)'} - "
                         f"choose a {' / '.join(has) or 'different'} backend or export it again with that backend")
    cuda = backend in (BACKEND_ORT_CUDA, BACKEND_TORCH_CUDA)
    runner = OnnxRunner(files[member], cuda) if onnx else TorchRunner(files[member], cuda)
    return LoadedModel(path=path, backend=backend, header=header, spec=spec, runner=runner)


# ---------------------------------------------------------------------------
# pre-processing (same geometry as the trainer)
# ---------------------------------------------------------------------------


def to_rgb(frame: np.ndarray) -> np.ndarray:
    import cv2

    if not isinstance(frame, np.ndarray) or frame.size == 0:
        raise ModelError("The message has no usable image")
    if frame.dtype != np.uint8:
        raise ModelError(f"Model nodes need 8-bit images, got {frame.dtype}")
    if frame.ndim == 2 or (frame.ndim == 3 and frame.shape[2] == 1):
        return cv2.cvtColor(frame.reshape(frame.shape[0], frame.shape[1]), cv2.COLOR_GRAY2RGB)
    if frame.ndim == 3 and frame.shape[2] == 3:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    if frame.ndim == 3 and frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2RGB)
    raise ModelError(f"Unsupported image shape {frame.shape}")


def _resize(rgb: np.ndarray, w: int, h: int) -> np.ndarray:
    import cv2

    shrink = w < rgb.shape[1] and h < rgb.shape[0]
    return cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)


def letterbox_params(w: int, h: int, size: int) -> tuple[float, int, int, int, int]:
    """(scale, new_w, new_h, pad_x, pad_y) - identical to the trainer."""
    r = size / max(w, h)
    nw, nh = max(1, round(w * r)), max(1, round(h * r))
    return r, nw, nh, (size - nw) // 2, (size - nh) // 2


def preprocess_classify(rgb: np.ndarray, spec: dict) -> np.ndarray:
    inp = spec["input"]
    s = int(inp["size"])
    x = _resize(rgb, s, s).astype(np.float32) * float(inp.get("scale", 1 / 255))
    if inp.get("mean") is not None:
        x = (x - np.asarray(inp["mean"], np.float32)) / np.asarray(inp["std"], np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32)


def preprocess_letterbox(rgb: np.ndarray, spec: dict) -> tuple[np.ndarray, tuple[float, int, int]]:
    inp = spec["input"]
    s = int(inp["size"])
    h, w = rgb.shape[:2]
    r, nw, nh, px, py = letterbox_params(w, h, s)
    canvas = np.full((s, s, 3), int(inp.get("pad_value", 114)), np.uint8)
    canvas[py:py + nh, px:px + nw] = _resize(rgb, nw, nh)
    x = canvas.astype(np.float32) * float(inp.get("scale", 1 / 255))
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32), (r, px, py)


# ---------------------------------------------------------------------------
# post-processing
# ---------------------------------------------------------------------------


def softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, np.float64)
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def _sigmoid(v: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-v))


def decode_yolo(outputs: list[np.ndarray], spec: dict, conf: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Raw head maps of ONE image -> (boxes xyxy in network-input pixels, scores, labels), before NMS."""
    d = spec["decode"]
    nc = int(d["num_classes"])
    k = float(d["scale_xy"])
    clamp = float(d.get("wh_exp_clamp", 4.0))
    all_b, all_s, all_l = [], [], []
    for o, stride, anchors in zip(outputs, d["strides"], d["anchors"], strict=True):
        o = np.asarray(o, np.float64)
        _, _, gh, gw = o.shape
        o = o[0].reshape(3, 5 + nc, gh, gw).transpose(0, 2, 3, 1)            # (3, gh, gw, 5 + nc)
        gy, gx = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")
        cx = (_sigmoid(o[..., 0]) * k - (k - 1) / 2 + gx) * stride
        cy = (_sigmoid(o[..., 1]) * k - (k - 1) / 2 + gy) * stride
        wh = np.exp(np.minimum(o[..., 2:4], clamp)) * np.asarray(anchors, np.float64).reshape(3, 1, 1, 2)
        boxes = np.stack([cx - wh[..., 0] / 2, cy - wh[..., 1] / 2, cx + wh[..., 0] / 2, cy + wh[..., 1] / 2], -1)
        boxes = boxes.reshape(-1, 4)
        flat = o.reshape(-1, 5 + nc)
        obj = _sigmoid(flat[:, 4])
        if nc > 1:
            cls_p = _sigmoid(flat[:, 5:]) * obj[:, None]
            idx, cls = np.nonzero(cls_p > conf)
            all_b.append(boxes[idx])
            all_s.append(cls_p[idx, cls])
            all_l.append(cls)
        else:
            keep = obj > conf
            all_b.append(boxes[keep])
            all_s.append(obj[keep])
            all_l.append(np.zeros(int(keep.sum()), np.int64))
    return (np.concatenate(all_b).reshape(-1, 4), np.concatenate(all_s), np.concatenate(all_l).astype(np.int64))


def nms(boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray, iou: float, max_det: int) -> np.ndarray:
    """Greedy NMS per class (a box only suppresses boxes of its own class). Indices, highest score first."""
    if len(scores) == 0:
        return np.zeros(0, np.int64)
    offset = labels.astype(np.float64)[:, None] * (float(boxes.max()) + 1.0)
    b = boxes + offset
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    order = np.argsort(-scores, kind="stable")
    keep: list[int] = []
    while order.size and len(keep) < max_det:
        i = int(order[0])
        keep.append(i)
        rest = order[1:]
        xx1 = np.maximum(b[i, 0], b[rest, 0])
        yy1 = np.maximum(b[i, 1], b[rest, 1])
        xx2 = np.minimum(b[i, 2], b[rest, 2])
        yy2 = np.minimum(b[i, 3], b[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        ov = inter / np.maximum(area[i] + area[rest] - inter, 1e-12)
        order = rest[ov <= iou]
    return np.asarray(keep, np.int64)


def unletterbox(boxes: np.ndarray, r: float, px: int, py: int, w: int, h: int) -> np.ndarray:
    b = np.asarray(boxes, np.float64).reshape(-1, 4).copy()
    b[:, [0, 2]] = np.clip((b[:, [0, 2]] - px) / r, 0, w)
    b[:, [1, 3]] = np.clip((b[:, [1, 3]] - py) / r, 0, h)
    return b


# ---------------------------------------------------------------------------
# one image
# ---------------------------------------------------------------------------


def classify(model: LoadedModel, frame: np.ndarray, top_k: int = 3) -> dict:
    t0 = time.perf_counter()
    x = preprocess_classify(to_rgb(frame), model.spec)
    logits = model.run(x)[0].reshape(1, -1)[0]
    p = softmax(logits)
    order = np.argsort(-p)[:max(1, int(top_k))]
    names = model.classes
    top = [{"class": names[int(i)], "conf": round(float(p[i]), 4)} for i in order]
    return {"class": top[0]["class"], "conf": top[0]["conf"], "top": top,
            "time_ms": round((time.perf_counter() - t0) * 1000, 1)}


def detect(model: LoadedModel, frame: np.ndarray, conf: Optional[float] = None) -> dict:
    t0 = time.perf_counter()
    rgb = to_rgb(frame)
    h, w = rgb.shape[:2]
    x, (r, px, py) = preprocess_letterbox(rgb, model.spec)
    outputs = model.run(x)
    post = model.spec["postprocess"]
    thr = float(post["conf_threshold"]) if conf is None or conf <= 0 else float(conf)
    boxes, scores, labels = decode_yolo(outputs, model.spec, thr)
    topk = int(post.get("pre_nms_topk", 10000))
    if len(scores) > topk:
        sel = np.argsort(-scores, kind="stable")[:topk]
        boxes, scores, labels = boxes[sel], scores[sel], labels[sel]
    size = float(model.spec["input"]["size"])
    boxes = np.clip(boxes, 0, size)
    keep = nms(boxes, scores, labels, float(post.get("nms_iou", 0.45)), int(post.get("max_detections", 300)))
    boxes = unletterbox(boxes[keep], r, px, py, w, h)
    names = model.classes
    objects = [{"class": names[int(c)], "conf": round(float(s), 4), "box": [round(float(v), 1) for v in b]}
               for b, s, c in zip(boxes, scores[keep], labels[keep])]
    counts: dict[str, int] = {}
    for o in objects:
        counts[o["class"]] = counts.get(o["class"], 0) + 1
    return {"objects": objects, "count": len(objects), "counts": counts, "conf_threshold": round(thr, 4),
            "image_size": [int(w), int(h)], "time_ms": round((time.perf_counter() - t0) * 1000, 1)}


__all__ = ["BACKENDS", "LoadedModel", "ModelError", "classify", "decode_yolo", "detect", "load_model",
           "model_key", "nms", "preprocess_classify", "preprocess_letterbox", "softmax", "to_rgb"]
