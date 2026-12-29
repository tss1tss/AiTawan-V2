"""AiTawan YOLO-JSON dataset format (``aitawan-yolo-json/1``).

Project layout (see docs/trainer-design.md, section 2)::

    <project>/
        dataset/
            dataset.json          DatasetInfo
            images/<rel>          jpg / png / bmp / tif (sub-folders allowed)
            labels/<rel>.json     Annotation, same relative path as the image, extension .json
            masks/<rel>.png       optional index masks (segmentation.type == "mask")
        splits/<name>/            train.txt val.txt test.txt split.json report.json
        runs/                     training output (aitawan-trainer)

Coordinates are YOLO-style and normalised to 0..1:
``bbox = [cx, cy, w, h]``, ``polygon = [[x, y], ...]``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

FORMAT_ID = "aitawan-yolo-json/1"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
TASKS = ("detect", "classify", "segment")
COORD_DECIMALS = 6

Task = Literal["detect", "classify", "segment"]


class FormatError(Exception):
    """A file does not follow the aitawan-yolo-json format."""

    def __init__(self, path: Path | str, message: str):
        super().__init__(f"{path}: {message}")
        self.path = str(path)
        self.message = message


def _check_names(names: list[str], field: str) -> list[str]:
    cleaned = [n.strip() for n in names]
    if any(not n for n in cleaned):
        raise ValueError(f"{field}: empty name")
    dupes = sorted({n for n in cleaned if cleaned.count(n) > 1})
    if dupes:
        raise ValueError(f"{field}: duplicate names {dupes}")
    return cleaned


class SegmentationInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["polygon", "mask"] = "polygon"
    background: str = "background"


class DatasetInfo(BaseModel):
    """Content of ``dataset.json``. Class ids are the index in ``classes`` / ``image_classes``."""

    model_config = ConfigDict(extra="forbid")

    format: Literal["aitawan-yolo-json/1"] = FORMAT_ID
    name: str
    tasks: list[Task] = Field(min_length=1)
    classes: list[str] = Field(default_factory=list)
    image_classes: list[str] = Field(default_factory=list)
    segmentation: SegmentationInfo | None = None
    created: str | None = None
    notes: str = ""

    @field_validator("classes")
    @classmethod
    def _classes(cls, v: list[str]) -> list[str]:
        return _check_names(v, "classes")

    @field_validator("image_classes")
    @classmethod
    def _image_classes(cls, v: list[str]) -> list[str]:
        return _check_names(v, "image_classes")

    @field_validator("tasks")
    @classmethod
    def _tasks(cls, v: list[str]) -> list[str]:
        return sorted(set(v), key=TASKS.index)

    @model_validator(mode="after")
    def _task_requirements(self) -> DatasetInfo:
        if "classify" in self.tasks and not self.image_classes:
            raise ValueError("task 'classify' needs 'image_classes'")
        if ("detect" in self.tasks or "segment" in self.tasks) and not self.classes:
            raise ValueError("tasks 'detect'/'segment' need 'classes'")
        return self


class ObjectAnn(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    cls: str = Field(alias="class")
    bbox: tuple[float, float, float, float] | None = None
    polygon: list[tuple[float, float]] | None = Field(default=None, min_length=3)
    difficult: bool = False

    @field_validator("bbox")
    @classmethod
    def _finite_bbox(cls, v):
        if v is not None and not all(math.isfinite(x) for x in v):
            raise ValueError("bbox contains NaN/inf")
        return v

    @field_validator("polygon")
    @classmethod
    def _finite_polygon(cls, v):
        if v is not None and not all(math.isfinite(x) and math.isfinite(y) for x, y in v):
            raise ValueError("polygon contains NaN/inf")
        return v

    @model_validator(mode="after")
    def _has_geometry(self) -> ObjectAnn:
        if self.bbox is None and self.polygon is None:
            raise ValueError("object needs 'bbox' or 'polygon'")
        return self

    def effective_bbox(self) -> tuple[float, float, float, float]:
        """``bbox`` if given, otherwise the bounding box of ``polygon`` (both normalised)."""
        if self.bbox is not None:
            return self.bbox
        xs = [p[0] for p in self.polygon or []]
        ys = [p[1] for p in self.polygon or []]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        return ((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0)


class Annotation(BaseModel):
    """Content of one ``labels/<rel>.json`` file."""

    model_config = ConfigDict(extra="forbid")

    image: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    group: str | None = None
    tags: list[str] = Field(default_factory=list)
    classification: list[str] = Field(default_factory=list)
    objects: list[ObjectAnn] = Field(default_factory=list)

    @field_validator("image")
    @classmethod
    def _image_rel(cls, v: str) -> str:
        v = v.replace("\\", "/")
        p = PurePosixPath(v)
        if not v or p.is_absolute() or ".." in p.parts or ":" in p.parts[0]:
            raise ValueError("'image' must be a relative path inside dataset/images")
        return str(p)

    def to_dict(self) -> dict:
        data: dict = {"image": self.image, "width": self.width, "height": self.height}
        if self.group is not None:
            data["group"] = self.group
        if self.tags:
            data["tags"] = list(self.tags)
        if self.classification:
            data["classification"] = list(self.classification)
        objs = []
        for o in self.objects:
            d: dict = {"class": o.cls}
            if o.bbox is not None:
                d["bbox"] = [round(x, COORD_DECIMALS) for x in o.bbox]
            if o.polygon is not None:
                d["polygon"] = [[round(x, COORD_DECIMALS), round(y, COORD_DECIMALS)] for x, y in o.polygon]
            if o.difficult:
                d["difficult"] = True
            objs.append(d)
        data["objects"] = objs
        return data


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------


def read_json(path: Path) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except UnicodeDecodeError as exc:
        raise FormatError(path, f"not UTF-8 text ({exc.reason})") from exc
    except json.JSONDecodeError as exc:
        raise FormatError(path, f"invalid JSON: {exc.msg} (line {exc.lineno}, column {exc.colno})") from exc


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(path)


def _pydantic_message(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors():
        loc = ".".join(str(x) for x in err["loc"]) or "(root)"
        parts.append(f"{loc}: {err['msg']}")
    return "; ".join(parts)


def load_annotation(path: Path) -> Annotation:
    try:
        return Annotation.model_validate(read_json(path))
    except ValidationError as exc:
        raise FormatError(path, _pydantic_message(exc)) from None


# ---------------------------------------------------------------------------
# Project
# ---------------------------------------------------------------------------


class Project:
    """A training project folder (``<project>/dataset``, ``splits``, ``runs``)."""

    def __init__(self, root: Path | str):
        self.root = Path(root).resolve()
        self.dataset_dir = self.root / "dataset"
        self.info_path = self.dataset_dir / "dataset.json"
        self.images_dir = self.dataset_dir / "images"
        self.labels_dir = self.dataset_dir / "labels"
        self.masks_dir = self.dataset_dir / "masks"
        self.splits_dir = self.root / "splits"
        self.runs_dir = self.root / "runs"

    @classmethod
    def locate(cls, path: Path | str) -> Project:
        """Accept either the project folder or its ``dataset`` folder."""
        p = Path(path).resolve()
        if (p / "dataset.json").is_file() and not (p / "dataset" / "dataset.json").is_file():
            return cls(p.parent)
        return cls(p)

    # -- dataset.json -----------------------------------------------------
    def exists(self) -> bool:
        return self.info_path.is_file()

    def load_info(self) -> DatasetInfo:
        if not self.info_path.is_file():
            raise FormatError(self.info_path, "not found (run 'aitawan-dataset init' first)")
        try:
            return DatasetInfo.model_validate(read_json(self.info_path))
        except ValidationError as exc:
            raise FormatError(self.info_path, _pydantic_message(exc)) from None

    def save_info(self, info: DatasetInfo) -> None:
        write_json(self.info_path, info.model_dump(exclude_none=True))

    def create(self, info: DatasetInfo) -> None:
        for d in (self.images_dir, self.labels_dir, self.splits_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.save_info(info)

    # -- files ------------------------------------------------------------
    def iter_images(self) -> list[str]:
        """Relative POSIX paths of all images under ``dataset/images`` (sorted)."""
        if not self.images_dir.is_dir():
            return []
        out = [
            p.relative_to(self.images_dir).as_posix()
            for p in self.images_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]
        return sorted(out)

    def iter_labels(self) -> list[str]:
        """Relative POSIX paths (under ``dataset/labels``) of all label JSON files (sorted)."""
        if not self.labels_dir.is_dir():
            return []
        return sorted(p.relative_to(self.labels_dir).as_posix()
                      for p in self.labels_dir.rglob("*.json") if p.is_file())

    @staticmethod
    def label_rel_for_image(image_rel: str) -> str:
        return str(PurePosixPath(image_rel).with_suffix(".json"))

    def image_path(self, image_rel: str) -> Path:
        return self.images_dir / Path(*PurePosixPath(image_rel).parts)

    def label_path(self, image_rel: str) -> Path:
        return self.labels_dir / Path(*PurePosixPath(self.label_rel_for_image(image_rel)).parts)

    def mask_path(self, image_rel: str) -> Path:
        return self.masks_dir / Path(*PurePosixPath(image_rel).with_suffix(".png").parts)

    def dataset_rel(self, path: Path) -> str:
        """Path relative to ``dataset/`` in POSIX form (used in split lists)."""
        return Path(path).resolve().relative_to(self.dataset_dir).as_posix()

    def load_annotation(self, image_rel: str) -> Annotation:
        return load_annotation(self.label_path(image_rel))

    def save_annotation(self, ann: Annotation) -> Path:
        path = self.label_path(ann.image)
        write_json(path, ann.to_dict())
        return path
