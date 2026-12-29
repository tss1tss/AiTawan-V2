"""Everything the GUI needs that is not a widget (no Qt, no torch) - unit-tested without a display.

* project helpers   create / open a class-folder project (images stay where the user keeps them)
* hyper-parameters  the editable fields of TrainConfig + augmentation, with Thai labels, ranges and help
* VRAM advice       turns the ``aitawan-train probe`` JSON into a Thai message + a suggested fix
* UI state          autosave of the forms in <project>/.studio/ui_state.json (restored after a crash)
* EventTail         incremental reader of train_log.jsonl (tolerates half-written lines)
* commands          how the GUI starts the trainer process
"""

from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from aitawan_dataset.class_folders import (
    ClassFolderProject,
    ProjectError,
    class_of,
    read_json,
    write_json_atomic,
)
from aitawan_dataset.detection import DetectProject
from aitawan_trainer.augment import DETECT_PRESETS
from aitawan_trainer.augment import PRESETS as AUGMENT_PRESETS
from aitawan_trainer.projects import fingerprint, split_classes
from aitawan_trainer.protocol.config import (
    ARCHS,
    AugmentConfig,
    TrainConfig,
    dinov2_model,
    implemented_archs,
    preset,
)
from aitawan_trainer.protocol.run import RunDir, create_run

# ---------------------------------------------------------------------------
# project
# ---------------------------------------------------------------------------


def suggest_project_dir(source: Path | str) -> Path:
    """Next to the image folder (never inside it, where it would look like a class)."""
    s = Path(source)
    return s.parent / f"{s.name}-aitawan"


def create_project(project_dir: Path | str, source_dir: Path | str, name: str = "", task: str = "classify",
                   classes: list[str] | None = None):
    if not str(source_dir).strip():
        raise ValueError("เลือกโฟลเดอร์ภาพก่อน")
    if not str(project_dir).strip():
        raise ValueError("เลือกโฟลเดอร์ project ก่อน")
    try:
        if task == "detect":
            return DetectProject.create(project_dir, source_dir, name, [c for c in (classes or []) if c.strip()])
        return ClassFolderProject.create(project_dir, source_dir, name)
    except (ProjectError, OSError) as exc:
        raise ValueError(str(exc)) from None


def task_of(project) -> str:
    return "detect" if isinstance(project, DetectProject) else "classify"


def open_project(path: Path | str):
    p = Path(path)
    if DetectProject.is_project(p):
        project = DetectProject(p)
        try:
            project.load()
        except (ProjectError, OSError, ValueError) as exc:
            raise ValueError(f"เปิด project ไม่ได้: {exc}") from None
        return project
    if ClassFolderProject.is_project(p):
        project = ClassFolderProject(p)
        try:
            project.load()
        except (ProjectError, OSError, ValueError) as exc:
            raise ValueError(f"เปิด project ไม่ได้: {exc}") from None
        return project
    if (p / "dataset" / "dataset.json").is_file() or (p / "dataset.json").is_file():
        raise ValueError("โฟลเดอร์นี้เป็น project แบบเก่า (คัดลอกภาพไว้ใน dataset\\) ซึ่งหน้าจอนี้ไม่ใช้แล้ว - "
                         "สร้าง project ใหม่โดยเลือกโฟลเดอร์ภาพที่แยก class ไว้แทน")
    raise ValueError(f"ไม่พบ project.json ใน {p}")


def class_rows(project: ClassFolderProject, scan) -> list[tuple[str, int]]:
    counts = scan.counts() if scan else {}
    return [(c, counts.get(c, 0)) for c in project.classes]


def locate_image(project: ClassFolderProject, path: str | Path) -> tuple[str, str] | None:
    """(class, relative path) of an absolute image path inside the source folder, else None."""
    try:
        rel = Path(path).resolve().relative_to(project.source_root.resolve()).as_posix()
    except (ValueError, OSError):
        return None
    return class_of(rel), rel


def list_splits(project: ClassFolderProject) -> list[str]:
    return project.list_splits()


def split_summary(project: ClassFolderProject, name: str) -> dict:
    return project.split_summary(name)


def split_images(project: ClassFolderProject, name: str, subset: str = "train", limit: int = 200) -> list[str]:
    try:
        _, lists = project.read_split(name)
    except (ProjectError, OSError):
        return []
    return [str(project.image_path(r)) for r in lists[subset][:limit]]


# ---------------------------------------------------------------------------
# hyper-parameters
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Field_:
    path: tuple[str, ...]
    label: str
    kind: str                       # int | float | choice | bool
    help: str
    minimum: float | None = None
    maximum: float | None = None
    step: float | None = None
    decimals: int = 0
    choices: tuple[str, ...] = ()
    group: str = "ทั่วไป"


HYPERPARAMETERS: list[Field_] = [
    Field_(("schedule", "epochs"), "Epochs", "int", "จำนวนรอบที่ train ผ่านข้อมูลทั้งหมด", 1, 5000, 1),
    Field_(("input", "size"), "ขนาดภาพ (px)", "int", "ภาพถูกย่อ/ขยายเป็นสี่เหลี่ยมขนาดนี้ ใหญ่ขึ้น = ละเอียดขึ้นแต่ใช้ VRAM มาก",
           16, 1024, 16),
    Field_(("batch", "size"), "Batch (ต่อครั้งบน GPU)", "int", "จำนวนภาพที่ผ่าน GPU พร้อมกัน ตัวแปรหลักที่กำหนด VRAM",
           1, 1024, 1),
    Field_(("batch", "accumulate"), "Accumulate", "int",
           "รวม gradient กี่ batch ก่อนอัปเดต 1 ครั้ง ใช้ชดเชยเมื่อต้องลด batch (batch เสมือน = batch × accumulate)",
           1, 256, 1),
    Field_(("precision",), "Precision", "choice", "fp16 ใช้ VRAM น้อยและเร็วบน GPU NVIDIA · fp32 แม่นเชิงตัวเลขแต่ใช้ VRAM มาก",
           choices=("fp16", "bf16", "fp32")),
    Field_(("optim", "name"), "Optimizer", "choice", "adamw เหมาะกับค่าเริ่มต้นทั่วไป · sgd ต้องจูน lr มากกว่า",
           choices=("adamw", "sgd"), group="Optimizer"),
    Field_(("optim", "lr"), "Learning rate", "float", "ขนาดก้าวของการเรียนรู้ ถ้า loss แกว่งหรือเป็น NaN ให้ลด",
           1e-6, 1.0, 1e-4, 6, group="Optimizer"),
    Field_(("optim", "weight_decay"), "Weight decay", "float", "ลด overfit", 0, 1, 0.01, 4, group="Optimizer"),
    Field_(("optim", "momentum"), "Momentum (sgd)", "float", "ใช้กับ sgd เท่านั้น", 0, 0.999, 0.01, 3,
           group="Optimizer"),
    Field_(("schedule", "warmup_epochs"), "Warmup (epoch)", "float", "ค่อย ๆ เพิ่ม learning rate ช่วงแรก", 0, 100, 0.5, 1,
           group="Optimizer"),
    Field_(("schedule", "kind"), "LR schedule", "choice", "cosine: ลด lr ลงเรื่อย ๆ จนจบ", choices=("cosine", "constant"),
           group="Optimizer"),
    Field_(("ema", "enabled"), "EMA", "bool", "เฉลี่ย weights ระหว่าง train ช่วยให้ผลนิ่งขึ้น", group="ขั้นสูง"),
    Field_(("data", "workers"), "Data workers", "int", "จำนวน process ที่โหลดภาพ (0 = ใน process หลัก)", 0, 16, 1,
           group="ขั้นสูง"),
    Field_(("early_stop", "patience"), "Early stop (epoch)", "int", "หยุดเองเมื่อ val ไม่ดีขึ้นกี่ epoch (0 = ปิด)", 0, 1000, 1,
           group="ขั้นสูง"),
    Field_(("checkpoint", "every_minutes"), "บันทึก checkpoint ทุก (นาที)", "float", "นอกจากทุก epoch (0 = เฉพาะจบ epoch)",
           0, 240, 1, 1, group="ขั้นสูง"),
    Field_(("checkpoint", "backup_every_epochs"), "สำรอง checkpoint ทุก (epoch)", "int",
           "เก็บสำเนา checkpoint แยกไว้ในโฟลเดอร์ backup (ใช้ train ต่อได้ถ้าไฟดับแล้วไฟล์ล่าสุดเสีย) 0 = ปิด",
           0, 1000, 1, group="ขั้นสูง"),
    Field_(("checkpoint", "backup_keep"), "จำนวน backup ที่เก็บ", "int", "เกินนี้ลบอันเก่าสุด (แต่ละไฟล์ใหญ่เท่า checkpoint)",
           1, 100, 1, group="ขั้นสูง"),
    Field_(("batch", "oom_fallback"), "ลด batch อัตโนมัติเมื่อ VRAM เต็ม", "bool",
           "ปิด = หยุดและแจ้ง error เมื่อ VRAM ไม่พอ · เปิด = ลด batch ครึ่งหนึ่งแล้ว train ต่อ", group="ขั้นสูง"),
    Field_(("device",), "อุปกรณ์", "choice", "cuda = GPU NVIDIA · cpu = ช้ามาก ใช้ทดสอบ", choices=("cuda", "cpu"),
           group="ขั้นสูง"),
    Field_(("seed",), "Seed", "int", "เลขสุ่มตั้งต้น (ค่าเดิม = ผลซ้ำได้)", 0, 2 ** 31 - 1, 1, group="ขั้นสูง"),
]


AUGMENT_FIELDS: list[Field_] = [
    Field_(("augment", "crop_scale"), "สุ่มครอป: พื้นที่เล็กสุด", "float",
           "ตัดบางส่วนของภาพแบบสุ่มแล้วขยายเต็ม (1 = ไม่ครอป) ระวัง: ถ้าจุดที่ต้องดูเล็ก อาจถูกตัดออก", 0.1, 1.0, 0.05, 2,
           group="Augmentation"),
    Field_(("augment", "hflip"), "กลับซ้าย-ขวา (โอกาส)", "float", "0 = ไม่ใช้ · 0.5 = ครึ่งหนึ่งของภาพ", 0, 1, 0.1, 2,
           group="Augmentation"),
    Field_(("augment", "vflip"), "กลับบน-ล่าง (โอกาส)", "float", "ใช้เมื่อวัตถุกลับหัวได้จริง (เช่นชิ้นงานบนสายพาน)", 0, 1,
           0.1, 2, group="Augmentation"),
    Field_(("augment", "rotate90"), "หมุน 90/180/270° (โอกาส)", "float", "ใช้เมื่อวัตถุวางได้ทุกทิศ", 0, 1, 0.1, 2,
           group="Augmentation"),
    Field_(("augment", "rotate"), "หมุนสุ่ม ± องศา", "float", "0 = ไม่หมุน", 0, 180, 1, 0, group="Augmentation"),
    Field_(("augment", "brightness"), "ความสว่าง ±", "float", "0.2 = สุ่มสว่างขึ้น/ลง 20%", 0, 1, 0.05, 2,
           group="Augmentation"),
    Field_(("augment", "contrast"), "Contrast ±", "float", "0.2 = ±20%", 0, 1, 0.05, 2, group="Augmentation"),
    Field_(("augment", "saturation"), "ความสดของสี ±", "float", "0 = ไม่เปลี่ยน", 0, 1, 0.05, 2, group="Augmentation"),
    Field_(("augment", "hue"), "เฉดสี ±", "float", "ระวัง: ถ้า class แยกกันด้วยสี ให้ตั้ง 0", 0, 0.5, 0.01, 2,
           group="Augmentation"),
    Field_(("augment", "grayscale"), "ภาพขาวดำ (โอกาส)", "float", "", 0, 1, 0.05, 2, group="Augmentation"),
    Field_(("augment", "blur"), "เบลอ (โอกาส)", "float", "จำลองภาพไม่ชัด/โฟกัสพลาด", 0, 1, 0.05, 2, group="Augmentation"),
    Field_(("augment", "noise"), "Noise สูงสุด", "float", "จำลอง noise ของกล้อง (0.03 = เล็กน้อย)", 0, 0.3, 0.01, 2,
           group="Augmentation"),
    Field_(("augment", "cutout"), "ลบสี่เหลี่ยมสุ่ม (โอกาส)", "float",
           "ช่วยให้ model ไม่พึ่งจุดเดียว ระวัง: อาจลบจุด defect ที่เล็ก", 0, 1, 0.05, 2, group="Augmentation"),
]
AUGMENT_PRESET_CHOICES = [("none", "ไม่ใช้"), ("light", "เบา: กลับซ้าย-ขวา + ความสว่าง/contrast"),
                          ("standard", "มาตรฐาน: + ครอป หมุน ±10° สี"),
                          ("strong", "แรง: + เบลอ noise ลบสี่เหลี่ยม"), ("custom", "กำหนดเอง (Advanced)")]


def augment_values(name: str, task: str = "classify") -> dict[tuple[str, ...], float]:
    presets = DETECT_PRESETS if task == "detect" else AUGMENT_PRESETS
    return {("augment", k): v for k, v in presets[name].items()}


DETECT_AUGMENT_FIELDS: list[Field_] = [
    Field_(("augment", "mosaic"), "Mosaic 4 ภาพ (โอกาส)", "float",
           "รวม 4 ภาพเป็นภาพเดียว ช่วยให้เห็นวัตถุหลายขนาด/หลายตำแหน่ง (YOLOv4)", 0, 1, 0.1, 2, group="Augmentation"),
    Field_(("augment", "scale"), "ซูมสุ่ม ±", "float", "0.3 = ย่อ/ขยาย 0.7-1.3 เท่า", 0, 0.9, 0.05, 2,
           group="Augmentation"),
    Field_(("augment", "translate"), "เลื่อนสุ่ม ±", "float", "สัดส่วนของขนาดภาพ", 0, 0.5, 0.05, 2,
           group="Augmentation"),
]


def fields_for(task: str) -> list[Field_]:
    """Augmentation fields used by a task (crop / cutout are classification only)."""
    if task == "detect":
        skip = {("augment", "crop_scale"), ("augment", "cutout")}
        return [f for f in AUGMENT_FIELDS if f.path not in skip] + DETECT_AUGMENT_FIELDS
    return list(AUGMENT_FIELDS)


def get_path(data: dict, path: tuple[str, ...]):
    for k in path:
        data = data[k]
    return data


def set_path(data: dict, path: tuple[str, ...], value) -> None:
    for k in path[:-1]:
        data = data.setdefault(k, {})
    data[path[-1]] = value


def model_choices(task: str = "classify") -> list[tuple[str, str]]:
    """(arch id, display text) for every implemented model - the user may pick any of them."""
    out = []
    for arch in implemented_archs(task):
        info = ARCHS[arch]
        out.append((arch, f"{info['name']}  ·  {info['params_m']:g} M params  ·  ภาพ {info['input']} px"))
    return out


MODE_TEXT = {
    "linear": "Linear probe - train เฉพาะชั้นสุดท้าย (ข้อมูลน้อยก็ได้ผล, เร็ว, VRAM น้อย) แนะนำ",
    "finetune_last_k": "Fine-tune k block สุดท้าย (ข้อมูลมากขึ้น, ใช้ VRAM มากขึ้น)",
    "full": "Fine-tune ทุก block (ข้อมูลมาก, VRAM มาก)",
}


def mode_choices(arch: str) -> list[tuple[str, str]]:
    """(mode, text) for models with a pretrained backbone (DINOv2); empty for the others."""
    return [(m, MODE_TEXT[m]) for m in ARCHS.get(arch, {}).get("modes", ())]


def default_config(arch: str, split: str, level: str = "balanced", augment: str | None = None,
                   mode: str | None = None, k: int | None = None) -> TrainConfig:
    task = ARCHS.get(arch, {}).get("task", "classify")
    extra = {}
    if ARCHS.get(arch, {}).get("pretrained"):
        modes = ARCHS[arch]["modes"]
        extra["model"] = dinov2_model(arch, mode if mode in modes else modes[0], k)
    cfg = preset(task, arch, level, split, **extra)
    if augment in AUGMENT_PRESETS:
        cfg = cfg.model_copy(update={"augment": AugmentConfig.from_preset(augment, task)})
    return cfg


def config_with(base: TrainConfig, values: dict[tuple[str, ...], object], *, arch: str | None = None,
                split: str | None = None) -> TrainConfig:
    """Apply form values; raises ValueError with a readable (Thai) message."""
    data = base.to_json_dict()
    if arch:
        data["model"]["arch"] = arch
    if split:
        data["split"] = split
    for path, value in values.items():
        set_path(data, path, value)
    try:
        return TrainConfig.model_validate(data)
    except ValidationError as exc:
        labels = {f.path: f.label for f in HYPERPARAMETERS + AUGMENT_FIELDS + DETECT_AUGMENT_FIELDS}
        msgs = []
        for err in exc.errors():
            loc = tuple(str(x) for x in err["loc"])
            msgs.append(f"{labels.get(loc, '.'.join(loc) or 'ค่า')}: {err['msg']}")
        raise ValueError("ค่าไม่ถูกต้อง\n" + "\n".join(msgs)) from None


# ---------------------------------------------------------------------------
# VRAM advice
# ---------------------------------------------------------------------------


@dataclass
class VramAdvice:
    ok: bool
    title: str
    lines: list[str]
    suggestion: dict | None = None     # {"batch": .., "accumulate": ..} to apply with one click


def smaller_models(arch: str) -> list[str]:
    p = ARCHS.get(arch, {}).get("params_m", 0)
    return [ARCHS[a]["name"] for a in implemented_archs("classify")
            if ARCHS[a]["params_m"] < p and a != "tinycnn"]


def vram_advice(probe: dict) -> VramAdvice:
    code = probe.get("code")
    if code == "CPU":
        return VramAdvice(True, "train บน CPU", ["ไม่มีข้อจำกัด VRAM แต่ช้ามาก เหมาะกับทดสอบเท่านั้น"])
    if code == "NO_CUDA":
        return VramAdvice(False, "ไม่พบ GPU (CUDA)", [
            "ตรวจว่ามีการ์ด NVIDIA และติดตั้ง driver แล้ว (เปิด AiTawan Trainer Doctor)",
            "หรือเปลี่ยน 'อุปกรณ์' เป็น cpu เพื่อทดสอบ (ช้ามาก)"])
    if code == "NAN_LOSS":
        lines = [f"{probe.get('arch_name', probe.get('arch'))} · {probe.get('precision')}: ค่า loss เป็น NaN/Inf "
                 "ตั้งแต่ step ทดสอบ (ยังไม่ได้ใช้ภาพจริง)", f"การ์ด: {probe.get('gpu', 'GPU')}"]
        if probe.get("precision") in ("fp16", "bf16"):
            lines.append("ทางแก้: เปลี่ยน Precision เป็น fp32 (ใน Advanced config) แล้วตรวจอีกครั้ง")
        lines.append("ถ้ายังเป็น: ลด Learning rate")
        return VramAdvice(False, "ค่า loss เป็น NaN (train ไม่ได้ด้วยค่านี้)", lines,
                          {"precision": "fp32"} if probe.get("precision") != "fp32" else None)
    if code == "MODEL_NOT_AVAILABLE":
        return VramAdvice(False, "สร้าง model ไม่ได้", [probe.get("message", "")])
    name, b, size = probe.get("arch_name", probe.get("arch")), probe["batch"], probe["input"]
    budget, peak = probe.get("budget_mb"), probe.get("peak_mb")
    gpu = f"{probe.get('gpu', 'GPU')} (ว่าง {probe.get('free_mb', '?')} MB จาก {probe.get('total_mb', '?')} MB)"
    if code == "OK":
        pct = round(100 * probe.get("usage", 0))
        lines = [f"{name} · batch {b} · ภาพ {size} px · {probe['precision']} ใช้ประมาณ {peak} MB ({pct}% ของที่ใช้ได้)",
                 f"การ์ด: {gpu}"]
        if pct >= 85:
            lines.append("ใช้ VRAM เกือบเต็ม ถ้าเปิดโปรแกรมอื่นที่ใช้ GPU ระหว่าง train อาจไม่พอ")
        return VramAdvice(True, "VRAM พอ", lines)
    # VRAM_NOT_ENOUGH
    need = f"ต้องการมากกว่า {peak} MB" if peak else "เกินหน่วยความจำของการ์ด"
    lines = [f"{name} · batch {b} · ภาพ {size} px · {probe['precision']}: {need} แต่ใช้ได้ {budget} MB",
             f"การ์ด: {gpu}", "", "ทางแก้ (เลือกอย่างใดอย่างหนึ่งหรือหลายอย่าง):"]
    suggestion = None
    mb = probe.get("max_batch")
    if mb:
        acc = math.ceil(b * probe.get("accumulate", 1) / mb)
        suggestion = {"batch": mb, "accumulate": acc}
        lines.append(f"1. ลด Batch เป็น {mb} และตั้ง Accumulate = {acc} (batch เสมือนเท่าเดิม = {mb * acc}) "
                     "← กด 'ใช้ค่าที่แนะนำ'")
    else:
        lines.append("1. แม้ Batch = 1 ก็ยังไม่พอ ต้องลดขนาดภาพหรือเลือก model ที่เล็กลง")
    lines.append(f"2. ลดขนาดภาพ เช่น {size} → {max(32, (size * 3 // 4) // 16 * 16)} px")
    if probe.get("precision") == "fp32":
        lines.append("3. เปลี่ยน Precision เป็น fp16 (ใช้ VRAM ประมาณครึ่งหนึ่งของ activation)")
    small = smaller_models(probe.get("arch", ""))
    if small:
        lines.append("4. เลือก model ที่เล็กกว่า: " + ", ".join(small))
    lines.append("5. ปิดโปรแกรมอื่นที่ใช้ GPU (เกม, เบราว์เซอร์ที่เปิดวิดีโอ, โปรแกรม AI อื่น)")
    return VramAdvice(False, "VRAM ไม่พอสำหรับค่าที่ตั้งไว้", lines, suggestion)


# ---------------------------------------------------------------------------
# runs / processes / events
# ---------------------------------------------------------------------------


def prepare_run(project: ClassFolderProject, cfg: TrainConfig) -> RunDir:
    from aitawan_trainer import __version__  # noqa: PLC0415

    try:
        fp, shas = fingerprint(project, cfg.split)
        classes = split_classes(project, cfg.split)
    except (ProjectError, OSError, KeyError) as exc:
        raise ValueError(f"อ่าน split '{cfg.split}' ไม่ได้: {exc}") from None
    return create_run(project.root, cfg, dataset_fingerprint=fp, split_sha256=shas, classes=classes,
                      trainer_version=__version__)


# ---------------------------------------------------------------------------
# autosave of the forms (restored when the project is opened again, also after a crash)
# ---------------------------------------------------------------------------


def ui_state_path(project: ClassFolderProject) -> Path:
    return project.studio_dir / "ui_state.json"


def load_ui_state(project: ClassFolderProject) -> dict:
    p = ui_state_path(project)
    try:
        data = read_json(p) if p.is_file() else {}
    except (OSError, ValueError):
        data = {}          # a damaged autosave must never stop the project from opening
    return data if isinstance(data, dict) else {}


def save_ui_state(project: ClassFolderProject, state: dict) -> None:
    write_json_atomic(ui_state_path(project), {"schema": "aitawan-ui-state/1", **state})


def form_to_json(values: dict[tuple[str, ...], object]) -> dict[str, object]:
    return {".".join(k): v for k, v in values.items()}


def form_from_json(data: dict) -> dict[tuple[str, ...], object]:
    known = {f.path for f in HYPERPARAMETERS + AUGMENT_FIELDS + DETECT_AUGMENT_FIELDS}
    out = {}
    for k, v in (data or {}).items():
        path = tuple(k.split("."))
        if path in known:
            out[path] = v
    return out


def trainer_command(*args: str) -> tuple[str, list[str]]:
    """(program, arguments) for QProcess: the same Python interpreter, module aitawan_trainer.
    When the GUI itself runs under pythonw.exe, the trainer uses python.exe next to it (needs stdout)."""
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe" and exe.with_name("python.exe").is_file():
        exe = exe.with_name("python.exe")
    return str(exe), ["-X", "utf8", "-m", "aitawan_trainer", *args]


def process_environment() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    return env


class EventTail:
    """Reads only the new complete lines of train_log.jsonl on every poll()."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.offset = 0
        self._partial = b""

    def poll(self) -> list[dict]:
        if not self.path.is_file():
            return []
        with open(self.path, "rb") as f:
            f.seek(self.offset)
            chunk = f.read()
        if not chunk:
            return []
        self.offset += len(chunk)
        data = self._partial + chunk
        lines = data.split(b"\n")
        self._partial = lines.pop()          # incomplete last line (no newline yet)
        out = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line.decode("utf-8", errors="replace")))
            except json.JSONDecodeError:
                continue
        return out


def describe_event(ev: dict) -> str | None:
    """One Thai log line for an event (None = not shown in the log)."""
    t = ev.get("type")
    if t == "run_start":
        return (f"เริ่ม train · train {ev['train_images']} / val {ev['val_images']} / test {ev['test_images']} ภาพ · "
                f"{ev['steps_per_epoch']} step ต่อ epoch")
    if t == "eval":
        best = "  ← best" if ev.get("is_best") else ""
        return f"epoch {ev['epoch']}: val {ev['metric']} = {ev['primary']:.4f}{best}"
    if t == "checkpoint":
        return f"บันทึก {ev['file']} ({ev['reason']}, {ev['size'] / 2 ** 20:.1f} MB)"
    if t == "warning":
        return f"[เตือน] {ev.get('message')}"
    if t == "state":
        names = {"running": "กำลัง train", "paused": "หยุดชั่วคราว", "stopped": "หยุดแล้ว", "completed": "เสร็จแล้ว",
                 "failed": "ล้มเหลว", "evaluating_test": "กำลังประเมิน test", "early_stop": "หยุดก่อนกำหนด (early stop)"}
        msg = f" · {ev['message']}" if ev.get("message") else ""
        return f"== {names.get(ev['state'], ev['state'])}{msg}"
    if t == "resume":
        return f"resume จาก {ev['from']} (epoch {ev['epoch']}, step {ev['step']})"
    if t == "export":
        return f"export model แล้ว: {ev.get('path')} (ใช้ทดสอบได้ที่หน้า Predict)"
    if t == "test_report":
        return f"ผล TEST: {ev['metric']} = {ev['primary']:.4f}"
    if t == "error":
        return f"[ERROR] {ev['message']}"
    return None


def load_test_report(run: RunDir) -> dict | None:
    p = run.eval_dir / "test_report.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def cell_samples(report: dict, true_idx: int, pred_idx: int) -> list[dict]:
    return [s for s in report.get("extra", {}).get("samples", []) if s["true"] == true_idx and s["pred"] == pred_idx]


def friendly_failure(message: str | None) -> str:
    if not message:
        return ""
    if "IMAGES_MISSING" in message:
        return ("ภาพบางไฟล์ของ split นี้ถูกย้ายหรือลบไปแล้ว: ไปที่หน้า Project กด 'สแกนใหม่' แล้วสร้าง split ใหม่ "
                "(เลือก 'ต่อจาก split เดิม' เพื่อให้ภาพ test เดิมยังเป็น test)\n\n" + message)
    if "IMAGE_UNREADABLE" in message:
        return ("มีไฟล์ภาพที่เปิดไม่ได้: ที่หน้า Project กด 'ตรวจไฟล์ภาพเสีย' แล้วสร้าง split ใหม่ "
                "(ไฟล์เสียจะถูกตัดออก) หรือลบไฟล์นั้นออกจากโฟลเดอร์\n\n" + message)
    if "NAN_LOSS" in message:
        return ("ค่า loss เป็น NaN/Inf (ตัวเลขล้น) train ต่อไม่ได้ ทางแก้ตามลำดับ:\n"
                "1. เปลี่ยน Precision เป็น fp32 (ใน Advanced config) - การ์ดบางรุ่นมีปัญหากับ fp16\n"
                "2. ลด Learning rate ลงครึ่งหนึ่ง\n"
                "3. ที่หน้า Project กด 'ตรวจไฟล์ภาพเสีย'\n"
                "แล้วเริ่ม run ใหม่\n\n" + message)
    if "VRAM_NOT_ENOUGH" in message:
        return ("VRAM ไม่พอระหว่าง train: ลด Batch (และเพิ่ม Accumulate), ลดขนาดภาพ, ใช้ fp16, เลือก model ที่เล็กลง "
                "หรือเปิด 'ลด batch อัตโนมัติเมื่อ VRAM เต็ม' แล้วเริ่ม run ใหม่\n\n" + message)
    return message


# ---------------------------------------------------------------------------
# training monitor: what the Train page shows (progress, numbers, log) from the run folder
# ---------------------------------------------------------------------------

STATE_TH = {"created": "รอเริ่ม", "preparing": "กำลังเตรียม", "running": "กำลัง train", "paused": "หยุดชั่วคราว",
            "stopped": "หยุดแล้ว", "evaluating_test": "วัดผล test", "completed": "เสร็จแล้ว", "failed": "ล้มเหลว",
            "interrupted": "หยุดไม่ปกติ"}
STATE_LEVEL = {"running": "accent", "preparing": "accent", "evaluating_test": "accent", "paused": "warning",
               "completed": "ok", "failed": "error", "interrupted": "error", "stopped": "info", "created": "info"}


def _ts(text: str | None) -> float | None:
    from datetime import datetime  # noqa: PLC0415

    try:
        return datetime.fromisoformat(text).timestamp() if text else None
    except ValueError:
        return None


def fmt_duration(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    s = int(max(0, seconds))
    h, m = s // 3600, s % 3600 // 60
    return f"{h} ชม. {m:02d} นาที" if h else f"{m} นาที {s % 60:02d} วินาที"


@dataclass
class MonitorView:
    state: str
    state_text: str
    level: str
    headline: str                      # big line: what is happening now
    epoch_pct: float | None            # 0..100, None = unknown (show busy bar)
    epoch_text: str
    total_pct: float | None
    total_text: str
    tiles: dict[str, str]


class RunMonitor:
    """Reads train_log.jsonl incrementally and turns events + status.json into numbers for the screen."""

    LOG_STEP_EVERY_S = 10.0

    def __init__(self, run: RunDir):
        self.run = run
        cfg = run.load_config()
        self.metric = cfg.eval.metric
        self.eff_batch = cfg.batch.effective
        self.tail = EventTail(run.events)
        self.loss_pts: list[tuple[float, float]] = []
        self.avg_pts: list[tuple[float, float]] = []     # (epoch, mean train loss of that epoch)
        self.metric_pts: list[tuple[float, float]] = []
        self.best_pt: tuple[float, float] | None = None
        self.last_step: dict | None = None
        self.last_eval: dict | None = None
        self.spe: int | None = None
        self.rate: list[tuple[float, int]] = []            # (time, step) of recent step events
        self._last_log_t = -1e18

    def poll(self) -> tuple[list[str], list[dict]]:
        """New log lines and new events (so the page can react to e.g. 'export')."""
        lines, events = [], []
        for ev in self.tail.poll():
            events.append(ev)
            t = ev.get("type")
            ts = _ts(ev.get("t"))
            if t == "run_start":
                self.spe = ev.get("steps_per_epoch")
            elif t == "step":
                self.last_step = ev
                if "loss" in ev.get("losses", {}):
                    self.loss_pts.append((ev["step"], ev["losses"]["loss"]))
                if ts is not None:
                    self.rate = [*self.rate[-19:], (ts, ev["step"])]
                    if ts - self._last_log_t >= self.LOG_STEP_EVERY_S:
                        self._last_log_t = ts
                        lines.append(f"{ev.get('t', '')[11:19]}  {self.step_line(ev)}")
                continue
            elif t == "epoch_end" and ev.get("train_losses", {}).get("loss") is not None:
                self.avg_pts = [p for p in self.avg_pts if p[0] < ev["epoch"]]
                self.avg_pts.append((ev["epoch"], ev["train_losses"]["loss"]))
                lines.append(f"{ev.get('t', '')[11:19]}  จบ epoch {ev['epoch']} · loss เฉลี่ย "
                             f"{ev['train_losses']['loss']:.4f}")
                continue
            elif t == "eval":
                self.last_eval = ev
                self.metric_pts = [p for p in self.metric_pts if p[0] < ev["epoch"]]
                self.metric_pts.append((ev["epoch"], ev["primary"]))
                if ev.get("is_best"):
                    self.best_pt = (ev["epoch"], ev["primary"])
            elif t in ("resume", "state") and ts is not None:
                self.rate = []                              # no speed across a pause / restart
            text = describe_event(ev)
            if text:
                lines.append(f"{ev.get('t', '')[11:19]}  {text}")
        return lines, events

    def step_line(self, ev: dict) -> str:
        loss = ev.get("losses", {}).get("loss")
        avg = ev.get("epoch_avg", {}).get("loss")
        parts = [f"epoch {ev.get('epoch', 0) + 1}", f"step {ev.get('step')}"]
        if loss is not None:
            parts.append(f"loss {loss:.4f}")
        if avg is not None:
            parts.append(f"เฉลี่ย epoch {avg:.4f}")
        if ev.get("lr") is not None:
            parts.append(f"lr {ev['lr']:.2e}")
        return " · ".join(parts)

    def speed(self) -> float | None:
        """Training images per second from the recent step events."""
        if len(self.rate) < 2:
            return None
        (t0, s0), (t1, s1) = self.rate[0], self.rate[-1]
        return (s1 - s0) * self.eff_batch / (t1 - t0) if t1 > t0 and s1 > s0 else None

    def view(self, status: dict, state: str) -> MonitorView:
        epochs = status.get("epochs") or 0
        done_epochs = status.get("epoch", 0) or 0
        step = status.get("step", 0) or 0
        total = status.get("total_steps") or 0
        spe = self.spe or (total // epochs if epochs and total else None)
        cur_epoch = min(done_epochs + 1, epochs) if epochs else done_epochs + 1
        epoch_pct = total_pct = None
        epoch_text, total_text = "", ""
        if spe:
            in_epoch = max(0, min(spe, step - done_epochs * spe))
            if state in ("completed", "evaluating_test"):
                in_epoch = spe
            epoch_pct = 100.0 * in_epoch / spe
            epoch_text = f"epoch {cur_epoch} / {epochs} · step {in_epoch:,} / {spe:,} ใน epoch นี้"
        if total:
            total_pct = 100.0 * min(step, total) / total
            total_text = f"ทั้งหมด {total_pct:.1f}% · step {step:,} / {total:,}"
        if state == "completed":
            epoch_pct = total_pct = 100.0
        phase = status.get("phase") or ""
        if state == "preparing":
            headline = f"กำลังเตรียม: {phase or 'เริ่ม process'}…"
            epoch_pct = total_pct = None
        elif state == "created":
            headline = "รอ trainer เริ่มทำงาน…"
            epoch_pct = total_pct = None
        elif state == "running" and step == 0:
            headline = "เริ่ม train แล้ว · กำลังโหลดภาพชุดแรกเข้า GPU…"
            epoch_pct = None
        elif state == "running":
            headline = f"กำลัง train · epoch {cur_epoch} จาก {epochs}"
        elif state == "evaluating_test":
            headline = "train ครบแล้ว · กำลังวัดผลบนชุด test ด้วย best model"
        elif state == "completed":
            headline = "train เสร็จแล้ว · กด 'ดูผล' เพื่อดูผลบนชุด test"
        elif state == "paused":
            headline = f"หยุดชั่วคราวที่ epoch {cur_epoch} · กด 'ทำงานต่อ'"
        elif state == "stopped":
            headline = f"หยุดแล้วที่ epoch {cur_epoch} · กด 'Resume' เพื่อ train ต่อ"
        elif state == "interrupted":
            headline = "หยุดไม่ปกติ (ไฟดับ / ปิดเครื่อง / crash) · กด 'Resume'"
        else:
            headline = "ล้มเหลว · ดูรายละเอียดด้านล่าง"
        ls = self.last_step or {}
        loss = ls.get("losses", {}).get("loss")
        avg = ls.get("epoch_avg", {}).get("loss") if ls.get("epoch") == done_epochs else None
        best = status.get("best")
        speed = self.speed() if state == "running" else None
        vram = f"{ls['vram_mb']:,} MB (สูงสุด {ls.get('vram_peak_mb', 0):,})" if "vram_mb" in ls else "-"
        tiles = {
            "loss": f"{loss:.4f}" if loss is not None else "-",
            "loss_avg": f"{avg:.4f}" if avg is not None else "-",
            "lr": f"{ls['lr']:.2e}" if ls.get("lr") is not None else "-",
            "val": f"{self.last_eval['primary']:.4f}" if self.last_eval else "-",
            "best": f"{best['value']:.4f} (ep {best['epoch']})" if best else "-",
            "speed": f"{speed:,.1f} ภาพ/วิ" if speed else "-",
            "elapsed": fmt_duration(status.get("elapsed_s")),
            "eta": fmt_duration(status.get("eta_seconds")) if state == "running" else "-",
            "vram": vram,
        }
        return MonitorView(state, STATE_TH.get(state, state), STATE_LEVEL.get(state, "info"), headline,
                           epoch_pct, epoch_text, total_pct, total_text, tiles)


TILE_LABELS = [("loss", "Loss ล่าสุด"), ("loss_avg", "Loss เฉลี่ย epoch นี้"), ("lr", "Learning rate"),
               ("val", "val ล่าสุด"), ("best", "Best val"), ("speed", "ความเร็ว"), ("elapsed", "ใช้เวลาไป"),
               ("eta", "เหลือประมาณ"), ("vram", "VRAM")]
