"""Model nodes: run a model trained with AiTawan Trainer (``.aimodel``) on every incoming image.

* Classification Model    -> ``msg.payload[<output key>] = {"class", "conf", "top": [...]}``
* Object Detection Model  -> ``msg.payload[<output key>] = {"objects": [{"class", "conf", "box"}], "count", ...}``

The user names each node (shown on the canvas), chooses the model file and the backend
(ONNX Runtime CPU / CUDA, PyTorch CPU / CUDA). The model is loaded once, and again only when the file, the
backend or the settings change. Loading and inference run in a worker thread (AGENTS.md rule 6); the image
travels in shared memory (rules 3 & 7). With "Draw results" on, the node outputs a copy of the frame with the
results drawn (its own shared-memory block); otherwise ``msg.img`` is passed on unchanged.
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any, Optional

import numpy as np

from AiTawan.core.base_node import BaseNode, NodeUserError
from AiTawan.messages.schemas import NodeMessage, NodeSpec, ParamSpec

MODEL_FILTER = "AiTawan model (*.aimodel)"
_PALETTE = [(56, 142, 255), (60, 200, 80), (255, 140, 60), (200, 80, 220), (40, 210, 220), (240, 200, 40),
            (120, 120, 255), (255, 100, 150), (150, 220, 120), (90, 160, 200)]   # BGR


def _common_params(default_title: str, output_key: str) -> list[ParamSpec]:
    from AiTawan.core.inference import BACKENDS

    return [
        ParamSpec(name="title", type="str", default=default_title, label="Name",
                  description="Name shown on the node (e.g. the station or the defect it checks)"),
        ParamSpec(name="model_file", type="file", default="", label="Model file (.aimodel)",
                  description="Model exported from AiTawan Trainer (Predict tab > Export to AiTawan Platform)",
                  file_filter=MODEL_FILTER),
        ParamSpec(name="backend", type="select", options=list(BACKENDS), default=BACKENDS[0], label="Backend",
                  description="ONNX Runtime needs onnxruntime(-gpu); PyTorch needs torch on this PC. "
                              "CUDA = NVIDIA GPU"),
        ParamSpec(name="output_key", type="str", default=output_key, label="Output key in msg.payload",
                  description="Results are written to msg.payload[<key>]; use different keys for several models"),
        ParamSpec(name="draw", type="bool", default=True, label="Draw results on the image",
                  description="On: msg.img becomes a copy of the frame with the results drawn. "
                              "Off: msg.img is passed on unchanged"),
    ]


class _ModelNode(BaseNode):
    """Shared loading / caching / error handling of the model nodes."""

    TASK = ""

    def __init__(self, node_id: str, **kwargs: Any) -> None:
        self._model = None
        self._key: Optional[tuple] = None
        self._load_lock = threading.Lock()
        super().__init__(node_id, **kwargs)

    # -- model -------------------------------------------------------------------------------
    def _get_model(self):
        """Blocking (worker thread): the loaded model for the current settings."""
        from AiTawan.core.inference import ModelError, load_model, model_key

        path = str(self.get_param("model_file", "") or "").strip().strip('"')
        backend = str(self.get_param("backend", "") or "")
        with self._load_lock:
            try:
                key = model_key(path, backend) if path else None
            except OSError:
                key = None
            if key is not None and key == self._key and self._model is not None:
                return self._model
            self._model, self._key = None, None
            try:
                model = load_model(path, backend, self.TASK)
            except ModelError as exc:
                raise NodeUserError(str(exc)) from None
            self._model, self._key = model, key
            self.logger.info(f"{self.node_id}: loaded {path} ({model.task}, {len(model.classes)} classes) "
                             f"with {backend} [{model.runner.version}]")
            return model

    def unload(self) -> None:
        with self._load_lock:
            self._model, self._key = None, None

    def dispose(self) -> None:
        self.unload()
        super().dispose()

    # -- helpers -----------------------------------------------------------------------------
    def _title(self, model) -> str:
        return str(self.get_param("title", "") or model.title)

    def _output_key(self, default: str) -> str:
        return str(self.get_param("output_key", "") or default).strip() or default

    def _read_frame(self, msg: NodeMessage) -> np.ndarray:
        from AiTawan.sdk import images

        if not msg.img:
            raise NodeUserError("No image in the message - connect an image source (e.g. Camera Input) before "
                                "this node")
        try:
            return images.read(msg.img, copy=True)
        except Exception as exc:  # noqa: BLE001
            raise NodeUserError(f"Cannot read the image ({exc})") from None

    def _write_frame(self, frame: np.ndarray) -> str:
        from AiTawan.sdk import images

        return images.write(frame, owner=self, slot="drawn")

    async def _run(self, func, *args):
        from AiTawan.core.inference import ModelError

        try:
            return await asyncio.to_thread(func, *args)
        except ModelError as exc:
            raise NodeUserError(str(exc)) from None


def _bgr_copy(frame: np.ndarray) -> np.ndarray:
    import cv2

    if frame.ndim == 2 or (frame.ndim == 3 and frame.shape[2] == 1):
        return cv2.cvtColor(frame.reshape(frame.shape[0], frame.shape[1]), cv2.COLOR_GRAY2BGR)
    if frame.ndim == 3 and frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    return frame.copy()


def _label(img: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int], scale: float) -> None:
    import cv2

    thick = max(1, int(round(scale * 2)))
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    y = max(th + base + 2, y)
    cv2.rectangle(img, (x, y - th - base - 4), (x + tw + 6, y), color, -1)
    cv2.putText(img, text, (x + 3, y - base - 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20), thick,
                cv2.LINE_AA)


def draw_detections(frame: np.ndarray, objects: list[dict], classes: list[str]) -> np.ndarray:
    import cv2

    img = _bgr_copy(frame)
    scale = max(0.4, min(img.shape[:2]) / 900)
    for o in objects:
        idx = classes.index(o["class"]) if o["class"] in classes else 0
        color = _PALETTE[idx % len(_PALETTE)]
        x1, y1, x2, y2 = (int(round(v)) for v in o["box"])
        cv2.rectangle(img, (x1, y1), (x2, y2), color, max(2, int(round(scale * 3))))
        _label(img, f"{o['class']} {o['conf']:.2f}", x1, y1, color, scale)
    return img


def draw_classification(frame: np.ndarray, result: dict) -> np.ndarray:
    img = _bgr_copy(frame)
    scale = max(0.5, min(img.shape[:2]) / 600)
    _label(img, f"{result['class']} {result['conf']:.2f}", 8, int(40 * scale), (60, 200, 80), scale)
    return img


class ClassificationModelNode(_ModelNode):
    TASK = "classify"

    @classmethod
    def define_spec(cls) -> NodeSpec:
        return NodeSpec(
            node_type="ClassificationModelNode",
            name="Classification Model",
            category="AI Vision",
            description="Classifies each incoming image with a model from AiTawan Trainer (.aimodel). "
                        "Result: msg.payload[<output key>] = {class, conf, top}.",
            params=_common_params("Classification", "classification") + [
                ParamSpec(name="top_k", type="int", default=3, min_value=1, max_value=20, label="Top-k classes",
                          description="How many of the most likely classes to list in 'top'"),
            ],
            inputs=1,
            outputs=1,
        )

    async def process(self, msg: NodeMessage) -> Optional[NodeMessage]:
        from AiTawan.core.inference import classify

        frame = self._read_frame(msg)
        model = await self._run(self._get_model)
        try:
            top_k = int(self.get_param("top_k", 3) or 3)
        except (TypeError, ValueError):
            top_k = 3
        result = await self._run(classify, model, frame, top_k)
        result = {"model": self._title(model), **result, "backend": model.backend}
        out = msg
        out.payload[self._output_key("classification")] = result
        if self.get_param("draw", True):
            drawn = await asyncio.to_thread(draw_classification, frame, result)
            out.img = await asyncio.to_thread(self._write_frame, drawn)
        self.set_status(f"{result['class']} {result['conf']:.2f}")
        return out


class ObjectDetectionModelNode(_ModelNode):
    TASK = "detect"

    @classmethod
    def define_spec(cls) -> NodeSpec:
        return NodeSpec(
            node_type="ObjectDetectionModelNode",
            name="Object Detection Model",
            category="AI Vision",
            description="Finds objects in each incoming image with a model from AiTawan Trainer (.aimodel). "
                        "Result: msg.payload[<output key>] = {objects: [{class, conf, box}], count, counts}.",
            params=_common_params("Object Detection", "detection") + [
                ParamSpec(name="confidence", type="float", default=0.0, min_value=0.0, max_value=0.99, step=0.05,
                          label="Min. confidence (0 = from training)",
                          description="0 uses the threshold chosen on the validation set during training"),
            ],
            inputs=1,
            outputs=1,
        )

    async def process(self, msg: NodeMessage) -> Optional[NodeMessage]:
        from AiTawan.core.inference import detect

        frame = self._read_frame(msg)
        model = await self._run(self._get_model)
        try:
            conf = float(self.get_param("confidence", 0.0) or 0.0)
        except (TypeError, ValueError):
            conf = 0.0
        result = await self._run(detect, model, frame, conf)
        result = {"model": self._title(model), **result, "backend": model.backend}
        out = msg
        out.payload[self._output_key("detection")] = result
        if self.get_param("draw", True):
            drawn = await asyncio.to_thread(draw_detections, frame, result["objects"], model.classes)
            out.img = await asyncio.to_thread(self._write_frame, drawn)
        n = result["count"]
        self.set_status(f"{n} object" + ("s" if n != 1 else ""))
        return out


__all__ = ["ClassificationModelNode", "ObjectDetectionModelNode", "draw_classification", "draw_detections"]
