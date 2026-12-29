"""``aitawan-dataset validate``: check a project's dataset folder.

Severity:
    error    the trainer would learn something wrong or crash -> must be fixed
    warning  probably a mistake, training still possible
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field

import numpy as np
from PIL import Image

from aitawan_dataset.format import Annotation, DatasetInfo, FormatError, Project, load_annotation
from aitawan_dataset.imaging import (
    ImageReadError,
    dhash,
    file_sha256,
    near_duplicate_pairs,
    polygon_area,
    read_image_info,
    verify_image,
)
from aitawan_dataset.stats import compute_stats, format_stats

TOL = 1e-3            # tolerance for normalised coordinates (rounding in annotation tools)
TINY_PX = 2.0         # bbox side below this many pixels -> warning
IMBALANCE_WARN = 10.0
MASK_IGNORE = 255


@dataclass
class Issue:
    severity: str   # "error" | "warning"
    code: str
    file: str       # relative to dataset/
    message: str


@dataclass
class ValidationReport:
    project: str
    issues: list[Issue] = field(default_factory=list)
    stats: dict | None = None
    annotations: dict[str, Annotation] = field(default_factory=dict, repr=False)

    def add(self, severity: str, code: str, file: str, message: str) -> None:
        self.issues.append(Issue(severity, code, file, message))

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "warning"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict:
        return {
            "project": self.project,
            "ok": self.ok,
            "errors": len(self.errors),
            "warnings": len(self.warnings),
            "issues": [asdict(i) for i in self.issues],
            "stats": self.stats,
        }


def validate_project(
    project: Project,
    *,
    check_duplicates: bool = True,
    near_duplicate_distance: int = 4,
    deep: bool = False,
) -> ValidationReport:
    report = ValidationReport(project=str(project.root))
    try:
        info = project.load_info()
    except FormatError as exc:
        report.add("error", "DATASET_JSON", "dataset.json", exc.message)
        return report

    images = project.iter_images()
    image_set = set(images)
    img_file = {rel: f"images/{rel}" for rel in images}

    # --- label name collisions (a.jpg + a.png -> both want labels/a.json) --------
    by_label: dict[str, list[str]] = defaultdict(list)
    for rel in images:
        by_label[project.label_rel_for_image(rel)].append(rel)
    for label_rel, rels in by_label.items():
        if len(rels) > 1:
            report.add("error", "DUPLICATE_STEM", f"labels/{label_rel}",
                       f"images {rels} would share one label file; rename one of them")

    # --- images ---------------------------------------------------------------
    sizes: dict[str, tuple[int, int]] = {}
    for rel in images:
        path = project.image_path(rel)
        try:
            ii = read_image_info(path)
            if deep:
                verify_image(path)
        except ImageReadError as exc:
            report.add("error", "IMAGE_UNREADABLE", img_file[rel], str(exc))
            continue
        sizes[rel] = (ii.width, ii.height)
        if ii.exif_orientation != 1:
            report.add("warning", "EXIF_ROTATION", img_file[rel],
                       f"EXIF orientation={ii.exif_orientation}: some viewers/annotation tools show this image "
                       "rotated; coordinates are checked against the stored pixels")
        if not project.label_path(rel).is_file():
            report.add("warning", "IMAGE_WITHOUT_LABEL", img_file[rel],
                       "no label file (not used for training; run 'aitawan-dataset add-negatives' "
                       "if it really contains no objects)")

    # --- labels ---------------------------------------------------------------
    for label_rel in project.iter_labels():
        lfile = f"labels/{label_rel}"
        try:
            ann = load_annotation(project.labels_dir / label_rel)
        except FormatError as exc:
            report.add("error", "LABEL_FORMAT", lfile, exc.message)
            continue
        if project.label_rel_for_image(ann.image) != label_rel:
            report.add("error", "LABEL_PATH_MISMATCH", lfile,
                       f"'image' is '{ann.image}' but its label must be labels/"
                       f"{project.label_rel_for_image(ann.image)}")
            continue
        if ann.image not in image_set:
            report.add("error", "LABEL_WITHOUT_IMAGE", lfile, f"image '{ann.image}' not found in images/")
            continue
        if ann.image not in sizes:
            continue  # unreadable image already reported
        _check_annotation(report, project, info, ann, lfile, sizes[ann.image])
        report.annotations[ann.image] = ann

    # --- duplicates -------------------------------------------------------------
    if check_duplicates:
        _check_duplicates(report, project, [r for r in images if r in sizes], near_duplicate_distance)

    # --- statistics ---------------------------------------------------------------
    report.stats = compute_stats(info, report.annotations.values())
    for name, c in report.stats["classes"].items():
        if c["objects"] == 0 and ("detect" in info.tasks or "segment" in info.tasks):
            report.add("warning", "CLASS_UNUSED", "dataset.json", f"class '{name}' has no objects")
    for name, n in report.stats["image_classes"].items():
        if n == 0 and "classify" in info.tasks:
            report.add("warning", "CLASS_UNUSED", "dataset.json", f"image class '{name}' has no images")
    ratio = report.stats["class_imbalance_ratio"]
    if ratio is not None and ratio > IMBALANCE_WARN:
        report.add("warning", "CLASS_IMBALANCE", "dataset.json",
                   f"most frequent class has {ratio}x more objects than the rarest one")
    return report


def _check_annotation(report: ValidationReport, project: Project, info: DatasetInfo, ann: Annotation,
                      lfile: str, size: tuple[int, int]) -> None:
    width, height = size
    if (ann.width, ann.height) != (width, height):
        report.add("error", "SIZE_MISMATCH", lfile,
                   f"label says {ann.width}x{ann.height} but image is {width}x{height} "
                   "(labels were probably made for another version of the image)")
    classes = set(info.classes)
    for c in ann.classification:
        if c not in info.image_classes:
            report.add("error", "UNKNOWN_IMAGE_CLASS", lfile, f"classification '{c}' is not in image_classes")
    if "classify" in info.tasks and not ann.classification:
        report.add("warning", "NO_CLASSIFICATION", lfile, "task 'classify' but the image has no classification")

    polygon_mode = "segment" in info.tasks and (info.segmentation is None or info.segmentation.type == "polygon")
    for i, obj in enumerate(ann.objects):
        where = f"objects[{i}] ({obj.cls})"
        if obj.cls not in classes:
            report.add("error", "UNKNOWN_CLASS", lfile, f"{where}: class not in dataset.json 'classes'")
        if obj.bbox is not None:
            cx, cy, w, h = obj.bbox
            if w <= 0 or h <= 0:
                report.add("error", "BBOX_EMPTY", lfile, f"{where}: bbox width/height must be > 0")
            elif (cx - w / 2 < -TOL or cy - h / 2 < -TOL or cx + w / 2 > 1 + TOL or cy + h / 2 > 1 + TOL):
                report.add("error", "BBOX_OUT_OF_IMAGE", lfile,
                           f"{where}: bbox {list(obj.bbox)} goes outside the image "
                           "(bbox must be [cx, cy, w, h] normalised 0-1)")
            elif w * width < TINY_PX or h * height < TINY_PX:
                report.add("warning", "BBOX_TINY", lfile,
                           f"{where}: bbox is only {w * width:.1f}x{h * height:.1f} px")
        if obj.polygon is not None:
            if any(x < -TOL or y < -TOL or x > 1 + TOL or y > 1 + TOL for x, y in obj.polygon):
                report.add("error", "POLYGON_OUT_OF_IMAGE", lfile, f"{where}: polygon point outside 0-1")
            elif polygon_area(obj.polygon) * width * height < 1.0:
                report.add("error", "POLYGON_DEGENERATE", lfile, f"{where}: polygon has (almost) zero area")
        elif polygon_mode:
            report.add("warning", "NO_POLYGON", lfile, f"{where}: task 'segment' but the object has no polygon")

    if info.segmentation is not None and info.segmentation.type == "mask":
        _check_mask(report, project, info, ann, lfile, size)


def _check_mask(report: ValidationReport, project: Project, info: DatasetInfo, ann: Annotation,
                lfile: str, size: tuple[int, int]) -> None:
    mpath = project.mask_path(ann.image)
    mfile = project.dataset_rel(mpath)
    if not mpath.is_file():
        report.add("warning", "MASK_MISSING", lfile, f"no mask {mfile}")
        return
    try:
        with Image.open(mpath) as im:
            if im.mode not in ("L", "P"):
                report.add("error", "MASK_FORMAT", mfile,
                           f"mask must be a single-channel index PNG, got mode {im.mode}")
                return
            if im.size != size:
                report.add("error", "MASK_SIZE", mfile,
                           f"mask is {im.size[0]}x{im.size[1]}, image is {size[0]}x{size[1]}")
                return
            values = np.unique(np.asarray(im))
    except OSError as exc:
        report.add("error", "MASK_UNREADABLE", mfile, str(exc))
        return
    bad = [int(v) for v in values if v > len(info.classes) and v != MASK_IGNORE]
    if bad:
        report.add("error", "MASK_VALUE", mfile,
                   f"values {bad} are not class indexes (0=background, 1..{len(info.classes)}=classes, 255=ignore)")


def _check_duplicates(report: ValidationReport, project: Project, images: list[str], max_distance: int) -> None:
    by_sha: dict[str, list[str]] = defaultdict(list)
    for rel in images:
        by_sha[file_sha256(project.image_path(rel))].append(rel)
    exact_members: set[str] = set()
    for rels in by_sha.values():
        if len(rels) > 1:
            exact_members.update(rels[1:])
            report.add("warning", "DUPLICATE_IMAGE", f"images/{rels[0]}", f"identical files: {rels}")

    if max_distance < 0:
        return
    candidates = [r for r in images if r not in exact_members]
    hashes: list[int] = []
    kept: list[str] = []
    for rel in candidates:
        try:
            hashes.append(dhash(project.image_path(rel)))
            kept.append(rel)
        except ImageReadError:
            continue
    for i, j, d in near_duplicate_pairs(hashes, max_distance):
        report.add("warning", "NEAR_DUPLICATE", f"images/{kept[i]}",
                   f"looks almost the same as images/{kept[j]} (distance {d}); keep them in the same split "
                   "(split --group-by ... --merge-near-duplicates)")


def format_report(report: ValidationReport, info: DatasetInfo | None, max_per_code: int = 20) -> str:
    lines: list[str] = []
    by_code: dict[tuple[str, str], list[Issue]] = defaultdict(list)
    for issue in report.issues:
        by_code[(issue.severity, issue.code)].append(issue)
    for (severity, code), items in sorted(by_code.items(), key=lambda kv: (kv[0][0] != "error", kv[0][1])):
        lines.append(f"[{severity.upper()}] {code} ({len(items)})")
        for it in items[:max_per_code]:
            lines.append(f"    {it.file}: {it.message}")
        if len(items) > max_per_code:
            lines.append(f"    ... {len(items) - max_per_code} more (use --json for the full list)")
    if report.stats is not None and info is not None:
        lines.append("")
        lines.append(format_stats(report.stats, info))
    lines.append("")
    lines.append(f"Result: {'OK' if report.ok else 'FAILED'} - {len(report.errors)} error(s), "
                 f"{len(report.warnings)} warning(s)")
    return "\n".join(lines)


def load_valid_annotations(project: Project) -> tuple[DatasetInfo, dict[str, Annotation], ValidationReport]:
    """Validate (without the slow duplicate check) and return only the usable annotations."""
    report = validate_project(project, check_duplicates=False)
    if not report.ok:
        raise ValueError("dataset has errors - run 'aitawan-dataset validate' and fix them first:\n"
                         + "\n".join(f"  {i.file}: {i.message}" for i in report.errors[:20]))
    return project.load_info(), report.annotations, report


__all__ = ["Issue", "ValidationReport", "validate_project", "format_report", "load_valid_annotations"]
