"""``TrainConfig`` (``runs/<id>/config.json``, schema ``aitawan-train-config/1``) - engine-gui-design 1.3.

The saved config is fully resolved (no "auto" values) so a run can be repeated exactly; its SHA256
(``config_hash``) is stored in ``run.json`` and in every checkpoint.
"""

from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

CONFIG_SCHEMA = "aitawan-train-config/1"

Task = Literal["classify", "detect", "segment_semantic", "segment_instance"]

# arch -> task, implemented?, display name, parameters (millions, approximate), default input size.
# torchvision architectures are built from scratch (weights=None): code BSD-3, no pretrained weights (TD 7).
ARCHS: dict[str, dict] = {
    "tinycnn": {"task": "classify", "implemented": True, "name": "TinyCNN (ทดสอบระบบ)", "params_m": 0.1,
                "input": 64, "lr": 2e-3},
    "mobilenet_v3_large": {"task": "classify", "implemented": True, "name": "MobileNetV3-Large", "params_m": 5.5,
                           "input": 224, "lr": 1e-3},
    "efficientnet_b0": {"task": "classify", "implemented": True, "name": "EfficientNet-B0", "params_m": 5.3,
                        "input": 224, "lr": 1e-3},
    "resnet18": {"task": "classify", "implemented": True, "name": "ResNet-18", "params_m": 11.7, "input": 224,
                 "lr": 1e-3},
    "resnet50": {"task": "classify", "implemented": True, "name": "ResNet-50", "params_m": 25.6, "input": 224,
                 "lr": 1e-3},
    "convnext_tiny": {"task": "classify", "implemented": True, "name": "ConvNeXt-Tiny", "params_m": 28.6,
                      "input": 224, "lr": 5e-4},
    "vit_b_16": {"task": "classify", "implemented": True, "name": "ViT-B/16", "params_m": 86.6, "input": 224,
                 "lr": 3e-4, "input_multiple": 16},
    # DINOv2 (Apache-2.0): pretrained backbone from the offline model store; "modes" = model.mode choices,
    # "lr" = linear probe, "lr_finetune" = finetune_last_k / full. ViT-L: linear probe only (TD 4.9).
    "dinov2-vits14": {"task": "classify", "implemented": True, "name": "DINOv2 ViT-S/14 (pretrained)",
                      "params_m": 22.1, "input": 224, "lr": 1e-3, "lr_finetune": 5e-5, "input_multiple": 14,
                      "pretrained": True, "modes": ("linear", "finetune_last_k", "full"), "depth": 12},
    "dinov2-vitb14": {"task": "classify", "implemented": True, "name": "DINOv2 ViT-B/14 (pretrained)",
                      "params_m": 86.6, "input": 224, "lr": 1e-3, "lr_finetune": 3e-5, "input_multiple": 14,
                      "pretrained": True, "modes": ("linear", "finetune_last_k", "full"), "depth": 12},
    "dinov2-vitl14": {"task": "classify", "implemented": True, "name": "DINOv2 ViT-L/14 (pretrained)",
                      "params_m": 304.4, "input": 224, "lr": 1e-3, "input_multiple": 14, "pretrained": True,
                      "modes": ("linear",), "depth": 24},
    # detection (aitawan_trainer.torch_backend.detect_models), params for 80 classes (approximate)
    "yolov4-tiny": {"task": "detect", "implemented": True, "name": "YOLOv4-tiny", "params_m": 6.1, "input": 416,
                    "lr": 1e-3, "input_multiple": 32, "batch": 16},
    "yolov3-tiny": {"task": "detect", "implemented": True, "name": "YOLOv3-tiny", "params_m": 8.9, "input": 416,
                    "lr": 1e-3, "input_multiple": 32, "batch": 16},
    "yolov3": {"task": "detect", "implemented": True, "name": "YOLOv3", "params_m": 61.9, "input": 416,
               "lr": 1e-3, "input_multiple": 32, "batch": 8},
    "yolov4": {"task": "detect", "implemented": True, "name": "YOLOv4", "params_m": 64.4, "input": 416,
               "lr": 1e-3, "input_multiple": 32, "batch": 8},
    "ssdlite320_mobilenet_v3": {"task": "detect", "implemented": True, "name": "SSDlite320 MobileNetV3",
                                "params_m": 3.4, "input": 320, "lr": 1e-3, "input_fixed": 320, "batch": 16},
    "fcos_resnet50_fpn": {"task": "detect", "implemented": True, "name": "FCOS ResNet-50 FPN", "params_m": 32.3,
                          "input": 512, "lr": 1e-4, "input_multiple": 32, "batch": 4},
    "retinanet_resnet50_fpn": {"task": "detect", "implemented": True, "name": "RetinaNet ResNet-50 FPN",
                               "params_m": 34.0, "input": 512, "lr": 1e-4, "input_multiple": 32, "batch": 4},
    "fasterrcnn_resnet50_fpn": {"task": "detect", "implemented": True, "name": "Faster R-CNN ResNet-50 FPN",
                                "params_m": 41.8, "input": 512, "lr": 1e-4, "input_multiple": 32, "batch": 4},
}
DETECT_METRICS = ("map50", "map50_95")


def implemented_archs(task: str) -> list[str]:
    return [k for k, v in ARCHS.items() if v["task"] == task and v["implemented"]]


# fields that may differ between the checkpoint's config and the config used to resume (3.5)
RESUME_SAFE_FIELDS = {("data", "workers"), ("data", "cache"), ("checkpoint",), ("early_stop", "patience"),
                      ("device",)}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class InitConfig(_Strict):
    kind: Literal["pretrained", "distill", "scratch", "from_run"] = "scratch"
    run: str | None = None                       # from_run: run id inside the same project
    checkpoint: Literal["best", "last"] = "best"


class ModelConfig(_Strict):
    arch: str
    init: InitConfig = Field(default_factory=InitConfig)
    mode: Literal["linear", "finetune_last_k", "full"] | None = None
    k: int | None = None


class InputConfig(_Strict):
    size: int = Field(224, ge=16, le=2048)
    letterbox: bool = False


class BatchConfig(_Strict):
    size: int = Field(32, ge=1)          # micro-batch that goes through the GPU at once
    accumulate: int = Field(1, ge=1)     # micro-batches per optimizer step
    oom_fallback: bool = False           # True: halve the batch automatically when the GPU runs out of memory

    @property
    def effective(self) -> int:
        return self.size * self.accumulate


class OptimConfig(_Strict):
    name: Literal["sgd", "adamw"] = "adamw"
    lr: float = Field(1e-3, gt=0)
    weight_decay: float = Field(0.05, ge=0)
    momentum: float = Field(0.9, ge=0, lt=1)


class ScheduleConfig(_Strict):
    epochs: int = Field(30, ge=1)
    warmup_epochs: float = Field(1.0, ge=0)
    kind: Literal["cosine", "constant"] = "cosine"
    min_lr_ratio: float = Field(0.01, ge=0, le=1)


class EmaConfig(_Strict):
    enabled: bool = True
    decay: float = Field(0.999, gt=0, lt=1)


class EvalConfig(_Strict):
    every_epochs: int = Field(1, ge=1)
    metric: Literal["macro_f1", "accuracy", "weighted_f1", "map50", "map50_95"] = "macro_f1"


class EarlyStopConfig(_Strict):
    patience: int = Field(10, ge=0)       # 0 = off
    min_delta: float = Field(0.0, ge=0)


class CheckpointConfig(_Strict):
    every_epochs: int = Field(1, ge=1)
    every_minutes: float = Field(15.0, ge=0)   # 0 = only at epoch ends
    keep_every_epochs: int = Field(0, ge=0)
    backup_every_epochs: int = Field(2, ge=0)  # full copy of last.pt in checkpoints/backup every N epochs (0 = off)
    backup_keep: int = Field(3, ge=1)          # number of backups kept (oldest deleted)


class DataConfig(_Strict):
    workers: int = Field(2, ge=0)
    cache: Literal["none", "ram", "disk"] = "none"


class AugmentConfig(_Strict):
    """Training-image augmentation (aitawan_trainer.augment). Probabilities are 0..1, strengths are +-range."""
    preset: Literal["none", "light", "standard", "strong", "custom"] = "light"   # what the user picked (info)
    crop_scale: float = Field(1.0, gt=0, le=1)       # random crop: smallest area fraction kept (1 = off)
    hflip: float = Field(0.5, ge=0, le=1)
    vflip: float = Field(0.0, ge=0, le=1)
    rotate90: float = Field(0.0, ge=0, le=1)         # probability of a random 90/180/270 degree turn
    rotate: float = Field(0.0, ge=0, le=180)         # random rotation +- degrees
    brightness: float = Field(0.2, ge=0, le=1)
    contrast: float = Field(0.2, ge=0, le=1)
    saturation: float = Field(0.0, ge=0, le=1)
    hue: float = Field(0.0, ge=0, le=0.5)
    grayscale: float = Field(0.0, ge=0, le=1)
    blur: float = Field(0.0, ge=0, le=1)
    noise: float = Field(0.0, ge=0, le=0.3)          # max standard deviation of gaussian noise (0..1 scale)
    cutout: float = Field(0.0, ge=0, le=1)           # probability of erasing one random rectangle
    # detection only: geometry applied to the image and its boxes / polygons together
    mosaic: float = Field(0.0, ge=0, le=1)           # probability of a 4-image mosaic
    scale: float = Field(0.0, ge=0, le=0.9)          # random zoom +- (0.3 = 0.7x .. 1.3x)
    translate: float = Field(0.0, ge=0, le=0.5)      # random shift +- fraction of the image size

    @classmethod
    def from_preset(cls, name: str, task: str = "classify") -> AugmentConfig:
        from aitawan_trainer.augment import DETECT_PRESETS, PRESETS  # noqa: PLC0415

        return cls(preset=name, **(DETECT_PRESETS if task == "detect" else PRESETS)[name])


class TrainConfig(_Strict):
    schema_: Literal["aitawan-train-config/1"] = Field(CONFIG_SCHEMA, alias="schema")
    task: Task
    split: str
    model: ModelConfig
    input: InputConfig = Field(default_factory=InputConfig)
    batch: BatchConfig = Field(default_factory=BatchConfig)
    optim: OptimConfig = Field(default_factory=OptimConfig)
    schedule: ScheduleConfig = Field(default_factory=ScheduleConfig)
    precision: Literal["fp16", "bf16", "fp32"] = "fp16"
    ema: EmaConfig = Field(default_factory=EmaConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)
    early_stop: EarlyStopConfig = Field(default_factory=EarlyStopConfig)
    checkpoint: CheckpointConfig = Field(default_factory=CheckpointConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    augment: AugmentConfig = Field(default_factory=AugmentConfig)
    device: Literal["cuda", "cpu"] = "cuda"
    seed: int = 42

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    @model_validator(mode="after")
    def _check(self) -> TrainConfig:
        info = ARCHS.get(self.model.arch)
        if info is None:
            raise ValueError(f"unknown model.arch '{self.model.arch}' (known: {sorted(ARCHS)})")
        if info["task"] != self.task:
            raise ValueError(f"model.arch '{self.model.arch}' is for task '{info['task']}', not '{self.task}'")
        modes = info.get("modes")
        if modes:
            if self.model.mode not in modes:
                raise ValueError(f"model '{self.model.arch}' needs model.mode = one of {list(modes)}")
            if self.model.mode == "finetune_last_k" and not (self.model.k and 1 <= self.model.k < info["depth"]):
                raise ValueError(f"model.mode 'finetune_last_k' needs model.k between 1 and {info['depth'] - 1} "
                                 "(all blocks = mode 'full')")
            if self.model.mode != "finetune_last_k" and self.model.k is not None:
                raise ValueError("model.k is used only with model.mode 'finetune_last_k'")
        elif self.model.mode is not None or self.model.k is not None:
            raise ValueError(f"model '{self.model.arch}' has no model.mode / model.k")
        if info.get("pretrained") and self.model.init.kind != "pretrained":
            raise ValueError(f"model '{self.model.arch}' starts from its pretrained weights (model.init.kind "
                             "'pretrained')")
        if self.model.init.kind == "pretrained" and not info.get("pretrained"):
            raise ValueError(f"model '{self.model.arch}' has no pretrained weights (only DINOv2 has, TD 7)")
        if self.model.init.kind == "from_run" and not self.model.init.run:
            raise ValueError("model.init.kind 'from_run' needs model.init.run")
        mult = info.get("input_multiple")
        if mult and self.input.size % mult:
            raise ValueError(f"model '{self.model.arch}' needs an input size that is a multiple of {mult}")
        fixed = info.get("input_fixed")
        if fixed and self.input.size != fixed:
            raise ValueError(f"model '{self.model.arch}' needs input size {fixed}")
        if (self.task == "detect") != (self.eval.metric in DETECT_METRICS):
            raise ValueError(f"eval.metric '{self.eval.metric}' does not fit task '{self.task}'")
        if self.schedule.warmup_epochs >= self.schedule.epochs:
            raise ValueError("schedule.warmup_epochs must be smaller than schedule.epochs")
        return self

    def to_json_dict(self) -> dict:
        return self.model_dump(by_alias=True, mode="json")

    def config_hash(self) -> str:
        return config_hash(self.to_json_dict())


def config_hash(data: dict) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _strip(data: dict, paths: set[tuple[str, ...]]) -> dict:
    out = json.loads(json.dumps(data))
    for path in paths:
        node = out
        for key in path[:-1]:
            node = node.get(key, {})
        node.pop(path[-1], None)
    return out


def resume_differences(saved: dict, new: dict) -> list[str]:
    """Fields that differ and are NOT allowed to change on resume (empty list = compatible)."""
    a, b = _strip(saved, RESUME_SAFE_FIELDS), _strip(new, RESUME_SAFE_FIELDS)
    diffs: list[str] = []

    def walk(x, y, prefix):
        if isinstance(x, dict) and isinstance(y, dict):
            for k in sorted(set(x) | set(y)):
                walk(x.get(k), y.get(k), f"{prefix}.{k}" if prefix else k)
        elif x != y:
            diffs.append(prefix)

    walk(a, b, "")
    return diffs


def dinov2_model(arch: str, mode: str = "linear", k: int | None = None) -> dict:
    """``model`` section of a DINOv2 config; ``k`` defaults to a quarter of the blocks for finetune_last_k."""
    info = ARCHS[arch]
    if mode == "finetune_last_k" and not k:
        k = max(1, info["depth"] // 4)
    return {"arch": arch, "init": {"kind": "pretrained"}, "mode": mode,
            "k": k if mode == "finetune_last_k" else None}


def preset(task: str, arch: str, level: Literal["fast", "balanced", "accurate"], split: str,
           **overrides) -> TrainConfig:
    """Starting configurations (engine-gui-design 1.3); every value can be changed in the GUI."""
    info = ARCHS.get(arch, {})
    if task == "detect":
        epochs = {"fast": 50, "balanced": 150, "accurate": 300}[level]
        data = {"task": task, "split": split, "model": {"arch": arch},
                "schedule": {"epochs": epochs, "warmup_epochs": 3}, "eval": {"metric": "map50"},
                "early_stop": {"patience": 50}, "augment": AugmentConfig.from_preset("standard", "detect").model_dump()}
        if info.get("implemented"):
            data.update(input={"size": info["input"]}, batch={"size": info.get("batch", 8)},
                        optim={"name": "adamw", "lr": info["lr"], "weight_decay": 5e-4})
    else:
        epochs = {"fast": 10, "balanced": 30, "accurate": 60}[level]
        data = {"task": task, "split": split, "model": {"arch": arch},
                "schedule": {"epochs": epochs, "warmup_epochs": 1 if epochs > 2 else 0}}
        if info.get("implemented"):
            data.update(input={"size": info["input"]}, batch={"size": 32 if info["params_m"] < 20 else 16},
                        optim={"name": "adamw", "lr": info["lr"],
                               "weight_decay": 0.01 if arch == "tinycnn" else 0.05})
        if info.get("pretrained"):
            model = overrides.pop("model", None) or dinov2_model(arch)
            linear = model.get("mode") == "linear"
            data["model"] = model
            data["batch"] = {"size": 32 if linear or info["params_m"] < 50 else 16}
            data["optim"] = {"name": "adamw", "lr": info["lr"] if linear else info["lr_finetune"],
                             "weight_decay": 0.0 if linear else 0.05}
    for key, value in overrides.items():
        data[key] = value
    return TrainConfig.model_validate(data)
