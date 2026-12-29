"""Shared machinery for importers: copy images, write labels, grow the class lists."""

from __future__ import annotations

import filecmp
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from pydantic import ValidationError

from aitawan_dataset.format import (
    TASKS,
    Annotation,
    DatasetInfo,
    FormatError,
    ObjectAnn,
    Project,
    SegmentationInfo,
)
from aitawan_dataset.imaging import ImageReadError, read_image_info


class ImportError_(Exception):
    """Import cannot continue (bad source folder, missing class names, ...)."""


@dataclass
class ImportResult:
    images: int = 0
    labels: int = 0
    backgrounds: int = 0
    skipped: int = 0
    new_classes: list[str] = field(default_factory=list)
    new_image_classes: list[str] = field(default_factory=list)
    notes: Counter = field(default_factory=Counter)     # aggregated warnings: message -> count
    examples: dict[str, str] = field(default_factory=dict)  # message -> first file

    def note(self, message: str, file: str = "") -> None:
        self.notes[message] += 1
        if file and message not in self.examples:
            self.examples[message] = file

    def summary(self) -> str:
        lines = [f"Imported {self.images} image(s), wrote {self.labels} label file(s) "
                 f"({self.backgrounds} background), skipped {self.skipped}."]
        if self.new_classes:
            lines.append(f"New classes: {self.new_classes}")
        if self.new_image_classes:
            lines.append(f"New image classes: {self.new_image_classes}")
        for msg, n in self.notes.most_common():
            ex = f"  e.g. {self.examples[msg]}" if msg in self.examples else ""
            lines.append(f"  [{n}x] {msg}{ex}")
        return "\n".join(lines)


def clean_rel(rel: str | PurePosixPath, prefix: str = "") -> str:
    p = PurePosixPath(str(rel).replace("\\", "/"))  # PurePosixPath drops "./" segments
    if prefix:
        p = PurePosixPath(prefix.replace("\\", "/").strip("/")) / p
    if p.is_absolute() or ".." in p.parts or not p.parts or ":" in p.parts[0]:
        raise ImportError_(f"unsafe image path '{rel}'")
    return str(p)


class ImportSession:
    """Collects annotations for one import run and writes them into the project."""

    def __init__(self, project: Project, *, name: str | None = None, overwrite: bool = False,
                 prefix: str = ""):
        self.project = project
        self.overwrite = overwrite
        self.prefix = prefix
        self.result = ImportResult()
        if project.exists():
            info = project.load_info()
            self._base = info.model_dump()
        else:
            self._base = {"name": name or project.root.name, "tasks": [], "classes": [], "image_classes": []}
        self.tasks: set[str] = set(self._base["tasks"])
        self.classes: list[str] = list(self._base["classes"])
        self.image_classes: list[str] = list(self._base["image_classes"])
        self.segmentation = self._base.get("segmentation")

    # -- classes / tasks ------------------------------------------------------
    def add_task(self, task: str) -> None:
        assert task in TASKS
        self.tasks.add(task)
        if task == "segment" and self.segmentation is None:
            self.segmentation = SegmentationInfo(type="polygon").model_dump()

    def ensure_class(self, name: str) -> str:
        name = name.strip()
        if name not in self.classes:
            self.classes.append(name)
            self.result.new_classes.append(name)
        return name

    def ensure_image_class(self, name: str) -> str:
        name = name.strip()
        if name not in self.image_classes:
            self.image_classes.append(name)
            self.result.new_image_classes.append(name)
        return name

    # -- images -----------------------------------------------------------------
    def add(self, src_image: Path, rel: str, *, objects: list[ObjectAnn] | None = None,
            classification: list[str] | None = None, width: int | None = None, height: int | None = None,
            group: str | None = None) -> bool:
        """Copy one image and write its label. ``width``/``height`` = size the coordinates refer to
        (defaults to the real image size)."""
        rel = clean_rel(rel, self.prefix)
        try:
            real = read_image_info(src_image)
        except ImageReadError as exc:
            self.result.skipped += 1
            self.result.note(f"unreadable image skipped ({exc})", str(src_image))
            return False
        w, h = width or real.width, height or real.height
        if (w, h) != (real.width, real.height):
            self.result.note("size in the source annotation differs from the image file "
                             "(kept the annotation's size; 'validate' will report SIZE_MISMATCH)", rel)

        dest_img = self.project.image_path(rel)
        dest_lbl = self.project.label_path(rel)
        if dest_lbl.exists() and not self.overwrite:
            self.result.skipped += 1
            self.result.note("label already exists - skipped (use --overwrite to replace)", rel)
            return False
        if dest_img.exists() and not filecmp.cmp(src_image, dest_img, shallow=False) and not self.overwrite:
            self.result.skipped += 1
            self.result.note("a different image with the same name already exists - skipped "
                             "(use --prefix or --overwrite)", rel)
            return False
        try:
            ann = Annotation(image=rel, width=w, height=h, group=group,
                             classification=classification or [], objects=objects or [])
        except ValidationError as exc:
            self.result.skipped += 1
            self.result.note(f"invalid annotation skipped ({exc.errors()[0]['msg']})", rel)
            return False

        dest_img.parent.mkdir(parents=True, exist_ok=True)
        if not dest_img.exists() or dest_img.resolve() != Path(src_image).resolve():
            shutil.copy2(src_image, dest_img)
        self.project.save_annotation(ann)
        self.result.images += 1
        self.result.labels += 1
        if not ann.objects and not ann.classification:
            self.result.backgrounds += 1
        return True

    # -- finish ------------------------------------------------------------------
    def finish(self) -> ImportResult:
        data = dict(self._base)
        data.update(tasks=sorted(self.tasks, key=TASKS.index), classes=self.classes,
                    image_classes=self.image_classes)
        if self.segmentation is not None:
            data["segmentation"] = self.segmentation
        if not data["tasks"]:
            raise ImportError_("nothing was imported (no images found)")
        try:
            info = DatasetInfo.model_validate(data)
        except ValidationError as exc:
            raise ImportError_(f"dataset.json would be invalid: {exc.errors()[0]['msg']}") from None
        if self.project.exists():
            self.project.save_info(info)
        else:
            self.project.create(info)
        return self.result


def make_object(cls_name: str, *, bbox=None, polygon=None, difficult: bool = False) -> ObjectAnn:
    return ObjectAnn(**{"class": cls_name, "bbox": bbox, "polygon": polygon, "difficult": difficult})


def bbox_from_points(points: list[tuple[float, float]]) -> tuple[float, float, float, float]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    return ((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0)


__all__ = ["ImportError_", "ImportResult", "ImportSession", "FormatError", "bbox_from_points",
           "clean_rel", "make_object"]
