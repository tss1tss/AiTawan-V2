"""Object-detection projects on the user's own image folder (images are never copied).

    D:\\images\\ ... any folder structure ...                     <- source root
    D:\\images-aitawan\\                                           <- project folder
        project.json             schema aitawan-project/1, task "detect", classes (order = class index)
        annotations\\<rel>.txt    one text file per image (only for images that were labelled)
        splits\\<name>\\           train.txt / val.txt / test.txt (relative image paths)
        runs\\<id>\\
        .studio\\index.txt        last scan of the image folder

Annotation file (aitawan-det/1) - plain text, one object per line, pixel coordinates of the image file:

    # aitawan-det/1 1920x1080
    box scratch 100 200 340 420              x1 y1 x2 y2
    poly dent 10 20 30 40 50 60 70 80        x y pairs, at least 3 points

* no file          -> image not labelled yet (not used for training)
* header only      -> labelled, and there is nothing to find in this image (ground truth = empty)
* polygons are kept as polygons: after a rotation (augmentation) the box is computed from the rotated points,
  so it stays tight around the object; a box rotates as its 4 corners (looser).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from aitawan_dataset.class_folders import (
    NAME_RE,
    PROJECT_FILE,
    PROJECT_SCHEMA,
    SPLIT_FORMAT,
    SUBSETS,
    Issue,
    ProjectError,
    ScanCancelled,
    _now,
    list_sha256,
    read_json,
    write_json_atomic,
    write_text_atomic,
)
from aitawan_dataset.format import IMAGE_EXTENSIONS

DET_FORMAT = "aitawan-det/1"
CLASS_NAME_RE = re.compile(r"^[^\s#][^\s]*$")
_HEADER_RE = re.compile(r"^#\s*aitawan-det/1(?:\s+(\d+)x(\d+))?\s*$")


class AnnotationError(Exception):
    pass


# ---------------------------------------------------------------------------
# annotation objects and the text format
# ---------------------------------------------------------------------------


@dataclass
class DetObject:
    kind: str                                    # "box" | "poly"
    cls: str
    points: list[tuple[float, float]]            # box: [(x1, y1), (x2, y2)]; poly: >= 3 points

    def bbox(self) -> tuple[float, float, float, float]:
        xs = [p[0] for p in self.points]
        ys = [p[1] for p in self.points]
        return min(xs), min(ys), max(xs), max(ys)

    def polygon(self) -> list[tuple[float, float]]:
        """Outline points; a box becomes its 4 corners."""
        if self.kind == "box":
            x1, y1, x2, y2 = self.bbox()
            return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        return list(self.points)

    def copy(self) -> DetObject:
        return DetObject(self.kind, self.cls, list(self.points))


@dataclass
class DetAnnotation:
    width: int | None = None
    height: int | None = None
    objects: list[DetObject] = field(default_factory=list)

    def class_counts(self) -> Counter:
        return Counter(o.cls for o in self.objects)


def check_class_name(name: str) -> str:
    name = name.strip()
    if not CLASS_NAME_RE.match(name):
        raise ProjectError(f"ชื่อ class '{name}' ใช้ไม่ได้: ห้ามมีช่องว่าง และห้ามขึ้นต้นด้วย # (ใช้ _ แทนช่องว่าง)")
    return name


def _num(v: float) -> str:
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def format_annotation(ann: DetAnnotation) -> str:
    size = f" {ann.width}x{ann.height}" if ann.width and ann.height else ""
    lines = [f"# {DET_FORMAT}{size}"]
    for o in ann.objects:
        b = o.bbox()
        pts = o.points if o.kind == "poly" else [(b[0], b[1]), (b[2], b[3])]
        coords = " ".join(f"{_num(x)} {_num(y)}" for x, y in pts)
        lines.append(f"{o.kind} {o.cls} {coords}")
    return "\n".join(lines) + "\n"


def parse_annotation(text: str, source: str = "") -> DetAnnotation:
    ann = DetAnnotation()
    where = f"{source}: " if source else ""
    lines = text.splitlines()
    for no, raw in enumerate(lines, 1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            m = _HEADER_RE.match(line)
            if m and m.group(1):
                ann.width, ann.height = int(m.group(1)), int(m.group(2))
            continue
        ann.objects.append(_parse_object(line, f"{where}บรรทัด {no}"))
    return ann


def _parse_object(line: str, where: str) -> DetObject:
    """One ``box cls x1 y1 x2 y2`` / ``poly cls x y x y x y ...`` line."""
    parts = line.split()
    kind = parts[0].lower()
    if kind not in ("box", "poly") or len(parts) < 2:
        raise AnnotationError(f"{where}: ต้องขึ้นต้นด้วย box หรือ poly ตามด้วยชื่อ class")
    try:
        nums = [float(v) for v in parts[2:]]
    except ValueError:
        raise AnnotationError(f"{where}: พิกัดต้องเป็นตัวเลข") from None
    if len(nums) % 2:
        raise AnnotationError(f"{where}: จำนวนตัวเลขต้องเป็นคู่ (x y)")
    pts = list(zip(nums[0::2], nums[1::2], strict=True))
    if kind == "box":
        if len(pts) != 2:
            raise AnnotationError(f"{where}: box ต้องมี 4 ตัวเลข x1 y1 x2 y2")
        (x1, y1), (x2, y2) = pts
        pts = [(min(x1, x2), min(y1, y2)), (max(x1, x2), max(y1, y2))]
        if pts[1][0] - pts[0][0] <= 0 or pts[1][1] - pts[0][1] <= 0:
            raise AnnotationError(f"{where}: box กว้างหรือสูงเป็น 0")
    elif len(pts) < 3:
        raise AnnotationError(f"{where}: polygon ต้องมีอย่างน้อย 3 จุด")
    return DetObject(kind, parts[1], pts)


# ---------------------------------------------------------------------------
# scan of an image folder (any structure)
# ---------------------------------------------------------------------------


def _skip_dir(name: str) -> bool:
    return name.startswith(".") or name.startswith("$") or name == "System Volume Information"


def scan_images(source: Path, *, exclude: Path | None = None, progress: Callable[[int], None] | None = None,
                cancel: Callable[[], bool] | None = None) -> tuple[list[str], list[str]]:
    """(sorted relative POSIX paths of all images, folders that could not be read)."""
    source = Path(source)
    if not source.is_dir():
        raise ProjectError(f"ไม่พบโฟลเดอร์ภาพ: {source}")
    excl = os.path.normcase(os.path.abspath(exclude)) if exclude else None
    out: list[str] = []
    errors: list[str] = []
    seen = 0
    stack = [(str(source), "")]
    while stack:
        path, rel_dir = stack.pop()
        try:
            entries = list(os.scandir(path))
        except OSError as exc:
            errors.append(f"{rel_dir or '.'}: {exc.strerror or exc}")
            continue
        for e in entries:
            seen += 1
            if seen % 256 == 0 and cancel and cancel():
                raise ScanCancelled()
            try:
                if e.is_dir(follow_symlinks=False):
                    if not _skip_dir(e.name) and not (excl and os.path.normcase(os.path.abspath(e.path)) == excl):
                        stack.append((e.path, f"{rel_dir}/{e.name}" if rel_dir else e.name))
                    continue
                if not e.is_file():
                    continue
            except OSError:
                continue
            if os.path.splitext(e.name)[1].lower() in IMAGE_EXTENSIONS:
                out.append(f"{rel_dir}/{e.name}" if rel_dir else e.name)
                if progress and len(out) % 2000 == 0:
                    progress(len(out))
    out.sort(key=str.casefold)
    if progress:
        progress(len(out))
    return out, errors


# ---------------------------------------------------------------------------
# project
# ---------------------------------------------------------------------------


@dataclass
class DetectScan:
    source: Path
    images: list[str]
    errors: list[str] = field(default_factory=list)
    seconds: float = 0.0
    scanned: str = ""

    @property
    def total(self) -> int:
        return len(self.images)


class DetectProject:
    kind = "detect_images"
    task = "detect"

    def __init__(self, root: Path | str):
        self.root = Path(root).resolve()
        self.project_file = self.root / PROJECT_FILE
        self.splits_dir = self.root / "splits"
        self.runs_dir = self.root / "runs"
        self.studio_dir = self.root / ".studio"
        self.ann_dir = self.root / "annotations"
        self.index_file = self.studio_dir / "index.txt"
        self.index_meta = self.studio_dir / "index.json"
        self.bad_file = self.studio_dir / "bad_images.json"

    # -- create / open ------------------------------------------------------------------
    @staticmethod
    def is_project(path: Path | str) -> bool:
        p = Path(path) / PROJECT_FILE
        if not p.is_file():
            return False
        try:
            return read_json(p).get("task") == "detect"
        except (OSError, ValueError):
            return False

    @classmethod
    def create(cls, root: Path | str, source: Path | str, name: str = "",
               classes: list[str] | None = None) -> DetectProject:
        root, source = Path(root).resolve(), Path(source).resolve()
        if not source.is_dir():
            raise ProjectError(f"ไม่พบโฟลเดอร์ภาพ: {source}")
        if root == source:
            raise ProjectError("โฟลเดอร์ project ต้องไม่ใช่โฟลเดอร์ภาพเดียวกัน เลือกโฟลเดอร์อื่น เช่น "
                               + str(source.parent / (source.name + "-aitawan")))
        p = cls(root)
        if p.project_file.is_file():
            raise ProjectError(f"มี project อยู่แล้วที่ {root} - ใช้ 'เปิด project' แทน")
        names = []
        for c in classes or []:
            c = check_class_name(c)
            if c in names:
                raise ProjectError(f"ชื่อ class '{c}' ซ้ำ")
            names.append(c)
        root.mkdir(parents=True, exist_ok=True)
        write_json_atomic(p.project_file, {"schema": PROJECT_SCHEMA, "name": name or source.name, "task": "detect",
                                           "source": {"kind": cls.kind, "root": str(source)}, "classes": names,
                                           "created": _now()})
        p.splits_dir.mkdir(exist_ok=True)
        p.ann_dir.mkdir(exist_ok=True)
        return p

    def load(self) -> dict:
        if not self.project_file.is_file():
            raise ProjectError(f"ไม่พบ {PROJECT_FILE} ใน {self.root}")
        data = read_json(self.project_file)
        if data.get("schema") != PROJECT_SCHEMA or data.get("task") != "detect":
            raise ProjectError(f"{self.project_file}: ไม่ใช่ project object detection")
        return data

    def _save(self, data: dict) -> None:
        write_json_atomic(self.project_file, data)

    @property
    def name(self) -> str:
        return self.load().get("name", self.root.name)

    @property
    def source_root(self) -> Path:
        return Path(self.load()["source"]["root"])

    def set_source_root(self, source: Path | str) -> None:
        data = self.load()
        data["source"]["root"] = str(Path(source).resolve())
        self._save(data)

    @property
    def classes(self) -> list[str]:
        return list(self.load().get("classes", []))

    def image_path(self, rel: str) -> Path:
        return self.source_root / Path(*PurePosixPath(rel).parts)

    # -- classes ------------------------------------------------------------------------
    def add_class(self, name: str) -> list[str]:
        name = check_class_name(name)
        data = self.load()
        if name in data["classes"]:
            raise ProjectError(f"มี class '{name}' อยู่แล้ว")
        data["classes"].append(name)
        self._save(data)
        return data["classes"]

    def rename_class(self, old: str, new: str, progress=None) -> int:
        """Renames in project.json and in every annotation file. Returns the number of files changed."""
        new = check_class_name(new)
        data = self.load()
        if old not in data["classes"]:
            raise ProjectError(f"ไม่มี class '{old}'")
        if new in data["classes"]:
            raise ProjectError(f"มี class '{new}' อยู่แล้ว")
        changed = 0
        for i, rel in enumerate(self.annotated()):
            ann = self.load_annotation(rel)
            if ann and any(o.cls == old for o in ann.objects):
                for o in ann.objects:
                    if o.cls == old:
                        o.cls = new
                self.save_annotation(rel, ann)
                changed += 1
            if progress and i % 500 == 0:
                progress(i)
        data = self.load()
        data["classes"] = [new if c == old else c for c in data["classes"]]
        self._save(data)
        return changed

    def delete_class(self, name: str) -> None:
        """Only a class that no annotation uses (rename / relabel first)."""
        data = self.load()
        if name not in data["classes"]:
            raise ProjectError(f"ไม่มี class '{name}'")
        used = sum(1 for rel in self.annotated()
                   if (a := self.load_annotation(rel)) and any(o.cls == name for o in a.objects))
        if used:
            raise ProjectError(f"class '{name}' ยังถูกใช้ใน {used} ภาพ - เปลี่ยนเป็น class อื่นหรือลบ object ก่อน")
        data["classes"] = [c for c in data["classes"] if c != name]
        self._save(data)

    # -- scan / index ----------------------------------------------------------------------
    def scan(self, progress=None, cancel=None) -> DetectScan:
        t0 = time.monotonic()
        source = self.source_root
        exclude = self.root if self.root.is_relative_to(source) else None
        images, errors = scan_images(source, exclude=exclude, progress=progress, cancel=cancel)
        scan = DetectScan(source, images, errors, round(time.monotonic() - t0, 2), _now())
        write_text_atomic(self.index_file, "".join(r + "\n" for r in images))
        write_json_atomic(self.index_meta, {"source": str(source), "scanned": scan.scanned, "seconds": scan.seconds,
                                            "count": len(images), "errors": errors[:100]})
        return scan

    def load_index(self) -> DetectScan | None:
        if not (self.index_file.is_file() and self.index_meta.is_file()):
            return None
        meta = read_json(self.index_meta)
        with open(self.index_file, encoding="utf-8") as f:
            images = [ln.rstrip("\n") for ln in f if ln.strip()]
        return DetectScan(Path(meta.get("source", self.source_root)), images, list(meta.get("errors", [])),
                          meta.get("seconds", 0.0), meta.get("scanned", ""))

    def bad_images(self) -> dict[str, str]:
        return read_json(self.bad_file) if self.bad_file.is_file() else {}

    def save_bad_images(self, bad: dict[str, str]) -> None:
        write_json_atomic(self.bad_file, bad)

    # -- annotations -------------------------------------------------------------------------
    def annotation_path(self, rel: str) -> Path:
        return self.ann_dir / Path(*PurePosixPath(rel + ".txt").parts)

    def has_annotation(self, rel: str) -> bool:
        return self.annotation_path(rel).is_file()

    def load_annotation(self, rel: str) -> DetAnnotation | None:
        p = self.annotation_path(rel)
        if not p.is_file():
            return None
        return parse_annotation(p.read_text(encoding="utf-8-sig"), rel + ".txt")

    def save_annotation(self, rel: str, ann: DetAnnotation) -> Path:
        p = self.annotation_path(rel)
        write_text_atomic(p, format_annotation(ann))
        return p

    def delete_annotation(self, rel: str) -> None:
        p = self.annotation_path(rel)
        if p.is_file():
            p.unlink()

    def annotated(self) -> list[str]:
        """Relative image paths that have an annotation file (sorted)."""
        if not self.ann_dir.is_dir():
            return []
        out = []
        base = str(self.ann_dir)
        for d, _dirs, files in os.walk(base):
            rel_dir = os.path.relpath(d, base).replace(os.sep, "/")
            for f in files:
                if f.endswith(".txt"):
                    r = f[:-4] if rel_dir == "." else f"{rel_dir}/{f[:-4]}"
                    out.append(r)
        return sorted(out, key=str.casefold)

    def statistics(self, rels: list[str] | None = None) -> dict:
        """Objects per class, images per class, empty images, unreadable files (for the problem list)."""
        rels = self.annotated() if rels is None else rels
        objects: Counter = Counter()
        images: Counter = Counter()
        empty, broken, unknown = 0, {}, Counter()
        known = set(self.classes)
        for rel in rels:
            try:
                ann = self.load_annotation(rel)
            except (AnnotationError, OSError, UnicodeDecodeError) as exc:
                broken[rel] = str(exc)
                continue
            if ann is None:
                continue
            if not ann.objects:
                empty += 1
            counts = ann.class_counts()
            objects.update(counts)
            images.update(counts.keys())
            for c in counts:
                if c not in known:
                    unknown[c] += counts[c]
        return {"annotated": len(rels), "objects": dict(objects), "images": dict(images), "empty": empty,
                "broken": broken, "unknown_classes": dict(unknown)}

    # -- splits -----------------------------------------------------------------------------
    def list_splits(self) -> list[str]:
        if not self.splits_dir.is_dir():
            return []
        return sorted(d.name for d in self.splits_dir.iterdir() if (d / "split.json").is_file())

    def read_split(self, name: str) -> tuple[dict, dict[str, list[str]]]:
        d = self.splits_dir / name
        if not (d / "split.json").is_file():
            raise ProjectError(f"ไม่พบ split '{name}'")
        meta = read_json(d / "split.json")
        lists = {}
        for s in SUBSETS:
            p = d / f"{s}.txt"
            lists[s] = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()] \
                if p.is_file() else []
        return meta, lists

    def split_classes(self, name: str) -> list[str]:
        return list(self.read_split(name)[0]["classes"])

    def split_summary(self, name: str) -> dict:
        report = read_json(self.splits_dir / name / "report.json")
        out = {s: {"images": st["images"], "classes": dict(st.get("objects", {}))}
               for s, st in report["subsets"].items()}
        return {"subsets": out, "warnings": report.get("warnings", [])}


def find_detect_issues(project: DetectProject, scan: DetectScan | None, stats: dict | None) -> list[Issue]:
    out: list[Issue] = []
    classes = project.classes
    if not classes:
        out.append(Issue("error", "NO_CLASSES", "ยังไม่มี class - เพิ่ม class ก่อนเริ่มวาด box", True))
    if scan is not None and not scan.images:
        out.append(Issue("error", "NO_IMAGES", f"ไม่พบภาพใน {scan.source}", True))
    if stats is None:
        return out
    if stats["annotated"] == 0:
        out.append(Issue("error", "NOT_LABELLED", "ยังไม่มีภาพที่ label แล้ว - ไปที่แท็บ Label เพื่อวาด box", True))
    for why in list(stats["broken"].values())[:5]:
        out.append(Issue("error", "BAD_ANNOTATION", f"ไฟล์ annotation อ่านไม่ได้: {why}", True))
    for c, n in stats["unknown_classes"].items():
        out.append(Issue("error", "UNKNOWN_CLASS", f"มี object class '{c}' {n} ชิ้น ที่ไม่อยู่ในรายชื่อ class - "
                                                   "เพิ่ม class นี้หรือแก้ใน annotation", True))
    for c in classes:
        n = stats["objects"].get(c, 0)
        if n == 0:
            out.append(Issue("warning", "CLASS_WITHOUT_OBJECTS", f"class '{c}' ยังไม่มี object"))
        elif n < 10:
            out.append(Issue("warning", "FEW_OBJECTS", f"class '{c}' มีเพียง {n} object - ผลอาจไม่น่าเชื่อถือ"))
    if scan is not None and scan.images:
        left = len(scan.images) - stats["annotated"]
        if left > 0:
            out.append(Issue("info", "UNLABELLED", f"ยังไม่ได้ label {left:,} ภาพ (ไม่ถูกใช้ train)"))
    return out


# ---------------------------------------------------------------------------
# split (stratified by the classes present in each image)
# ---------------------------------------------------------------------------


def _hash_key(seed: int, rel: str) -> str:
    return hashlib.sha256(f"{seed}:{rel}".encode()).hexdigest()


def make_detect_split(project: DetectProject, name: str, ratios=(70, 15, 15), seed: int = 42,
                      base: str | None = None) -> dict:
    """Images are assigned so that every class gets its share of images in train / val / test (greedy
    stratification, rarest class first). ``base``: images of that split keep their subset."""
    if not NAME_RE.match(name or ""):
        raise ProjectError("ชื่อ split ใช้ได้เฉพาะ A-Z a-z 0-9 _ . -")
    if (project.splits_dir / name / "split.json").is_file():
        raise ProjectError(f"มี split '{name}' อยู่แล้ว - ตั้งชื่อใหม่")
    ratios = tuple(float(r) for r in ratios)
    if len(ratios) != 3 or any(r < 0 for r in ratios) or ratios[0] <= 0:
        raise ProjectError("สัดส่วนไม่ถูกต้อง (train ต้องมากกว่า 0)")
    total_r = sum(ratios)
    frac = [r / total_r for r in ratios]
    classes = project.classes
    known = set(classes)
    bad = project.bad_images()
    rels = [r for r in project.annotated() if r not in bad]
    if not rels:
        raise ProjectError("ยังไม่มีภาพที่ label แล้ว")
    present: dict[str, list[str]] = {}
    objects: dict[str, Counter] = {}
    problems = []
    for rel in rels:
        try:
            ann = project.load_annotation(rel)
        except (AnnotationError, OSError, UnicodeDecodeError) as exc:
            problems.append(str(exc))
            continue
        if not project.image_path(rel).is_file():
            continue                                   # annotation of an image that was moved / deleted
        cnt = ann.class_counts()
        unknown = [c for c in cnt if c not in known]
        if unknown:
            problems.append(f"{rel}: class {unknown} ไม่อยู่ในรายชื่อ class")
            continue
        present[rel] = sorted(cnt)
        objects[rel] = cnt
    if problems:
        raise ProjectError(f"แก้ annotation ก่อนสร้าง split ({len(problems)} ปัญหา) เช่น:\n" + "\n".join(problems[:5]))
    base_of: dict[str, str] = {}
    if base:
        _, base_lists = project.read_split(base)
        base_of = {r: s for s in SUBSETS for r in base_lists[s]}
    assign: dict[str, str] = {r: base_of[r] for r in present if r in base_of}
    freq = Counter(c for cs in present.values() for c in cs)
    want = {c: [freq[c] * f for f in frac] for c in freq}            # images per class per subset
    have = {c: [0.0, 0.0, 0.0] for c in freq}
    for r, s in assign.items():
        for c in present[r]:
            have[c][SUBSETS.index(s)] += 1
    rest = [r for r in present if r not in assign]
    rng = random.Random(seed)
    rest.sort(key=lambda r: _hash_key(seed, r))
    rest.sort(key=lambda r: min((freq[c] for c in present[r]), default=10 ** 9))     # rarest class first
    n_total = len(present)
    sub_have = [0, 0, 0]
    for s in assign.values():
        sub_have[SUBSETS.index(s)] += 1
    for r in rest:
        cs = present[r]
        if cs:
            rare = min(cs, key=lambda c: freq[c])
            deficit = [want[rare][i] - have[rare][i] for i in range(3)]
        else:                                                         # empty image: keep subset sizes
            deficit = [n_total * frac[i] - sub_have[i] for i in range(3)]
        best = max(range(3), key=lambda i: (deficit[i], frac[i], rng.random()))
        if frac[best] == 0:
            best = 0
        assign[r] = SUBSETS[best]
        sub_have[best] += 1
        for c in cs:
            have[c][best] += 1
    lists = {s: sorted((r for r, a in assign.items() if a == s), key=str.casefold) for s in SUBSETS}
    report = {"subsets": {}, "warnings": []}
    for s in SUBSETS:
        obj = Counter()
        img = Counter()
        for r in lists[s]:
            obj.update(objects[r])
            img.update(objects[r].keys())
        report["subsets"][s] = {"images": len(lists[s]), "objects": {c: obj.get(c, 0) for c in classes},
                                "image_classes": {c: img.get(c, 0) for c in classes},
                                "empty": sum(1 for r in lists[s] if not present[r])}
    for c in classes:
        for s, f in zip(SUBSETS, frac, strict=True):
            if f > 0 and report["subsets"][s]["objects"].get(c, 0) == 0 and freq.get(c):
                report["warnings"].append(f"class '{c}' ไม่มีใน {s}")
        if not freq.get(c):
            report["warnings"].append(f"class '{c}' ยังไม่มี object เลย")
    d = project.splits_dir / name
    d.mkdir(parents=True, exist_ok=True)
    for s in SUBSETS:
        write_text_atomic(d / f"{s}.txt", "".join(r + "\n" for r in lists[s]))
    write_json_atomic(d / "report.json", report)
    write_json_atomic(d / "split.json", {
        "format": SPLIT_FORMAT, "kind": DetectProject.kind, "task": "detect", "name": name, "created": _now(),
        "ratios": list(ratios), "seed": seed, "base": base, "classes": classes,
        "source_root": str(project.source_root), "sha256": {s: list_sha256(lists[s]) for s in SUBSETS}})
    return report


# ---------------------------------------------------------------------------
# import / export for other tools
# ---------------------------------------------------------------------------


def _image_size(path: Path) -> tuple[int, int]:
    from PIL import Image  # noqa: PLC0415

    with Image.open(path) as im:
        return im.size


def export_yolo(project: DetectProject, out_dir: Path) -> int:
    """Darknet / YOLO text labels: <out>/labels/<rel without extension>.txt ("cls cx cy w h", normalised),
    <out>/classes.txt and <out>/images.txt (absolute image paths). Polygons are exported as their box."""
    out_dir = Path(out_dir)
    classes = project.classes
    index = {c: i for i, c in enumerate(classes)}
    n = 0
    paths = []
    for rel in project.annotated():
        ann = project.load_annotation(rel)
        img = project.image_path(rel)
        if ann is None or not img.is_file():
            continue
        w, h = (ann.width, ann.height) if ann.width and ann.height else _image_size(img)
        lines = []
        for o in ann.objects:
            if o.cls not in index:
                continue
            x1, y1, x2, y2 = o.bbox()
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            lines.append(f"{index[o.cls]} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                         f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
        target = out_dir / "labels" / Path(*PurePosixPath(rel).with_suffix(".txt").parts)
        write_text_atomic(target, "".join(ln + "\n" for ln in lines))
        paths.append(str(img))
        n += 1
    write_text_atomic(out_dir / "classes.txt", "".join(c + "\n" for c in classes))
    write_text_atomic(out_dir / "images.txt", "".join(p + "\n" for p in paths))
    return n


def import_yolo(project: DetectProject, labels_dir: Path, class_names: list[str], *,
                overwrite: bool = False) -> dict:
    """Reads "<labels_dir>/<rel without extension>.txt" for every scanned image (same sub-folders as the image
    folder, or a flat folder of names). Unknown class indices are reported; existing annotations are kept
    unless ``overwrite``."""
    labels_dir = Path(labels_dir)
    scan = project.load_index() or project.scan()
    for c in class_names:
        if c not in project.classes:
            project.add_class(c)
    done, skipped, errors = 0, 0, []
    for rel in scan.images:
        cand = [labels_dir / Path(*PurePosixPath(rel).with_suffix(".txt").parts),
                labels_dir / (PurePosixPath(rel).stem + ".txt")]
        src = next((p for p in cand if p.is_file()), None)
        if src is None:
            continue
        if project.has_annotation(rel) and not overwrite:
            skipped += 1
            continue
        try:
            w, h = _image_size(project.image_path(rel))
            objs = []
            for no, line in enumerate(src.read_text(encoding="utf-8-sig").splitlines(), 1):
                parts = line.split()
                if not parts:
                    continue
                k = int(parts[0])
                cx, cy, bw, bh = (float(v) for v in parts[1:5])
                if not 0 <= k < len(class_names):
                    raise ValueError(f"บรรทัด {no}: class {k} ไม่มีในรายชื่อ")
                objs.append(DetObject("box", class_names[k], [((cx - bw / 2) * w, (cy - bh / 2) * h),
                                                              ((cx + bw / 2) * w, (cy + bh / 2) * h)]))
        except (OSError, ValueError) as exc:
            errors.append(f"{src}: {exc}")
            continue
        project.save_annotation(rel, DetAnnotation(w, h, objs))
        done += 1
    return {"imported": done, "skipped_existing": skipped, "errors": errors}


def export_coco(project: DetectProject, out_path: Path) -> int:
    """One COCO-style JSON file with every annotated image (boxes + polygons as segmentation)."""
    classes = project.classes
    cats = [{"id": i + 1, "name": c} for i, c in enumerate(classes)]
    cat_id = {c: i + 1 for i, c in enumerate(classes)}
    images, anns = [], []
    for rel in project.annotated():
        ann = project.load_annotation(rel)
        img = project.image_path(rel)
        if ann is None or not img.is_file():
            continue
        w, h = (ann.width, ann.height) if ann.width and ann.height else _image_size(img)
        iid = len(images) + 1
        images.append({"id": iid, "file_name": rel, "width": w, "height": h})
        for o in ann.objects:
            if o.cls not in cat_id:
                continue
            x1, y1, x2, y2 = o.bbox()
            entry = {"id": len(anns) + 1, "image_id": iid, "category_id": cat_id[o.cls],
                     "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                     "area": round((x2 - x1) * (y2 - y1), 2), "iscrowd": 0}
            if o.kind == "poly":
                entry["segmentation"] = [[round(v, 2) for p in o.points for v in p]]
            anns.append(entry)
    out_path = Path(out_path)
    write_text_atomic(out_path, json.dumps({"images": images, "annotations": anns, "categories": cats,
                                            "info": {"source": str(project.source_root), "format": DET_FORMAT}},
                                           ensure_ascii=False))
    return len(images)


# ---------------------------------------------------------------------------
# every label in ONE file: our text format (aitawan-labels/1) and COCO JSON
# ---------------------------------------------------------------------------

LABELS_FORMAT = "aitawan-labels/1"
_IMAGE_LINE_RE = re.compile(r"^image\s+(\d+)x(\d+)\s+(.+?)\s*$")


def _object_line(o: DetObject) -> str:
    b = o.bbox()
    pts = o.points if o.kind == "poly" else [(b[0], b[1]), (b[2], b[3])]
    return f"{o.kind} {o.cls} " + " ".join(f"{_num(x)} {_num(y)}" for x, y in pts)


def export_labels_file(project: DetectProject, out_path: Path) -> dict:
    """Every labelled image in one text file (``aitawan-labels/1``)::

        # aitawan-labels/1
        classes scratch dent
        image 1920x1080 line1/0001.jpg          <- size, then the image path relative to the image folder
        box scratch 100 200 340 420
        poly dent 10 20 30 40 50 60
        image 640x480 line1/0002.jpg            <- no object lines: labelled, nothing to find

    Images that are not in the file are not labelled. Annotation files that cannot be read are reported in
    ``errors`` and left out (nothing is guessed)."""
    lines = [f"# {LABELS_FORMAT}",
             "# 1 ไฟล์ = label ทุกภาพ · image <กว้าง>x<สูง> <ภาพ เทียบกับโฟลเดอร์ภาพ> แล้วตามด้วย box / poly ของภาพนั้น",
             "# ภาพที่มีแต่บรรทัด image = ไม่มีวัตถุ · ภาพที่ไม่อยู่ในไฟล์ = ยังไม่ label",
             "classes " + " ".join(project.classes)]
    n_img = n_obj = 0
    errors: list[str] = []
    for rel in project.annotated():
        try:
            ann = project.load_annotation(rel)
            if ann is None:
                continue
            w, h = (ann.width, ann.height) if ann.width and ann.height else _image_size(project.image_path(rel))
        except (AnnotationError, OSError, UnicodeDecodeError) as exc:
            errors.append(f"{rel}: {exc}")
            continue
        lines.append(f"image {w}x{h} {rel}")
        lines += [_object_line(o) for o in ann.objects]
        n_img += 1
        n_obj += len(ann.objects)
    write_text_atomic(Path(out_path), "\n".join(lines) + "\n")
    return {"images": n_img, "objects": n_obj, "errors": errors}


def parse_labels_file(text: str, source: str = "") -> tuple[list[str], list[tuple[str, DetAnnotation]], list[str]]:
    """(classes, [(rel, annotation)], errors). A broken line drops its whole image (reported), never part
    of it."""
    where = f"{source}: " if source else ""
    classes: list[str] = []
    entries: list[tuple[str, DetAnnotation]] = []
    errors: list[str] = []
    bad: set[int] = set()
    for no, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        head = line.split(None, 1)[0].lower()
        if head == "classes":
            classes += [c for c in line.split()[1:] if c not in classes]
            continue
        if head == "image":
            m = _IMAGE_LINE_RE.match(line)
            if not m:
                errors.append(f"{where}บรรทัด {no}: ต้องเป็น image <กว้าง>x<สูง> <path ของภาพ>")
                entries.append(("", DetAnnotation()))
                bad.add(len(entries) - 1)
                continue
            rel = m.group(3).replace("\\", "/").strip("/")
            entries.append((rel, DetAnnotation(int(m.group(1)), int(m.group(2)))))
            continue
        if not entries:
            errors.append(f"{where}บรรทัด {no}: box / poly ต้องอยู่หลังบรรทัด image")
            continue
        try:
            entries[-1][1].objects.append(_parse_object(line, f"{where}บรรทัด {no}"))
        except AnnotationError as exc:
            errors.append(f"{exc} (ข้ามภาพ {entries[-1][0] or '?'} ทั้งภาพ)")
            bad.add(len(entries) - 1)
    return classes, [e for i, e in enumerate(entries) if i not in bad], errors


def _apply_import(project: DetectProject, classes: list[str], entries: list[tuple[str, DetAnnotation]],
                  errors: list[str], overwrite: bool, check_size: bool = True) -> dict:
    """Write imported annotations. Images must be in the project's image list with the same size."""
    scan = project.load_index() or project.scan()
    known = set(scan.images)
    added: list[str] = []
    for c in classes + [o.cls for _, a in entries for o in a.objects]:
        if c not in project.classes:
            try:
                project.add_class(c)
                added.append(c)
            except ProjectError as exc:
                errors.append(str(exc))
    names = set(project.classes)
    done = skipped = 0
    not_found: list[str] = []
    seen: set[str] = set()
    for rel, ann in entries:
        if rel in seen:
            errors.append(f"{rel}: มีภาพนี้ซ้ำในไฟล์ - ใช้ชุดแรก")
            continue
        seen.add(rel)
        if rel not in known:
            not_found.append(rel)
            continue
        if any(o.cls not in names for o in ann.objects):
            errors.append(f"{rel}: มีชื่อ class ที่ใช้ไม่ได้ - ข้ามภาพนี้")
            continue
        if project.has_annotation(rel) and not overwrite:
            skipped += 1
            continue
        if check_size and ann.width and ann.height:
            try:
                size = _image_size(project.image_path(rel))
            except OSError as exc:
                errors.append(f"{rel}: เปิดภาพไม่ได้ ({exc})")
                continue
            if tuple(size) != (ann.width, ann.height):
                errors.append(f"{rel}: ขนาดภาพจริง {size[0]}x{size[1]} ไม่ตรงกับในไฟล์ {ann.width}x{ann.height} "
                              "- ข้าม (พิกัดจะผิดตำแหน่ง)")
                continue
        project.save_annotation(rel, ann)
        done += 1
    return {"imported": done, "skipped_existing": skipped, "not_found": not_found, "errors": errors,
            "classes_added": added}


def import_labels_file(project: DetectProject, path: Path, *, overwrite: bool = False) -> dict:
    """Read a file written by :func:`export_labels_file` (or edited by hand)."""
    path = Path(path)
    classes, entries, errors = parse_labels_file(path.read_text(encoding="utf-8-sig"), path.name)
    return _apply_import(project, classes, entries, errors, overwrite)


def parse_coco(data: dict) -> tuple[list[str], list[tuple[str, DetAnnotation]], list[str]]:
    """COCO detection / instance JSON -> (classes, [(rel, annotation)], errors).

    * one polygon in ``segmentation`` -> ``poly``; anything else (several polygons, RLE) -> ``box`` from ``bbox``
    * an image listed without annotations -> labelled, nothing to find
    * category names: spaces become ``_``"""
    errors: list[str] = []
    cats = {}
    for c in data.get("categories", []):
        name = re.sub(r"\s+", "_", str(c.get("name", "")).strip())
        if not name:
            errors.append(f"category id {c.get('id')}: ไม่มีชื่อ")
            continue
        cats[c.get("id")] = name
    by_image: dict = {}
    for a in data.get("annotations", []):
        by_image.setdefault(a.get("image_id"), []).append(a)
    entries: list[tuple[str, DetAnnotation]] = []
    for im in data.get("images", []):
        rel = str(im.get("file_name", "")).replace("\\", "/").strip("/")
        w, h = im.get("width"), im.get("height")
        ann = DetAnnotation(int(w) if w else None, int(h) if h else None)
        problem = None
        for a in by_image.get(im.get("id"), []):
            cls = cats.get(a.get("category_id"))
            if cls is None:
                problem = f"annotation {a.get('id')} มี category_id {a.get('category_id')} ที่ไม่มีอยู่"
                break
            try:
                seg = a.get("segmentation")
                if isinstance(seg, list) and len(seg) == 1 and isinstance(seg[0], list) and len(seg[0]) >= 6 \
                        and len(seg[0]) % 2 == 0:
                    v = [float(x) for x in seg[0]]
                    ann.objects.append(DetObject("poly", cls, list(zip(v[0::2], v[1::2], strict=True))))
                    continue
                bbox = [float(v) for v in (a.get("bbox") or [])]
            except (TypeError, ValueError):
                problem = f"annotation {a.get('id')} มีพิกัดที่ไม่ใช่ตัวเลข"
                break
            if len(bbox) != 4 or bbox[2] <= 0 or bbox[3] <= 0:
                problem = f"annotation {a.get('id')} ไม่มี bbox ที่ใช้ได้"
                break
            x, y, bw, bh = bbox
            ann.objects.append(DetObject("box", cls, [(x, y), (x + bw, y + bh)]))
        if problem is None:
            entries.append((rel, ann))
        else:
            errors.append(f"{rel}: {problem} (ข้ามภาพนี้ทั้งภาพ)")
    return list(dict.fromkeys(cats.values())), entries, errors


def import_coco(project: DetectProject, path: Path, *, overwrite: bool = False) -> dict:
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise ProjectError(f"อ่าน COCO JSON ไม่ได้: {exc}") from None
    if not isinstance(data, dict) or "images" not in data:
        raise ProjectError("ไฟล์นี้ไม่ใช่ COCO JSON (ไม่มี images)")
    classes, entries, errors = parse_coco(data)
    return _apply_import(project, classes, entries, errors, overwrite)


def export_labels_coco(project: DetectProject, out_path: Path) -> dict:
    """COCO JSON with every labelled image; unreadable annotation files are reported, not exported."""
    classes = project.classes
    cats = [{"id": i + 1, "name": c} for i, c in enumerate(classes)]
    cat_id = {c: i + 1 for i, c in enumerate(classes)}
    images, anns, errors = [], [], []
    for rel in project.annotated():
        try:
            ann = project.load_annotation(rel)
            if ann is None:
                continue
            w, h = (ann.width, ann.height) if ann.width and ann.height else _image_size(project.image_path(rel))
        except (AnnotationError, OSError, UnicodeDecodeError) as exc:
            errors.append(f"{rel}: {exc}")
            continue
        missing = sorted({o.cls for o in ann.objects if o.cls not in cat_id})
        if missing:
            errors.append(f"{rel}: class {', '.join(missing)} ไม่อยู่ในรายชื่อ class ของ project - ไม่ export ภาพนี้")
            continue
        iid = len(images) + 1
        images.append({"id": iid, "file_name": rel, "width": w, "height": h})
        for o in ann.objects:
            x1, y1, x2, y2 = o.bbox()
            entry = {"id": len(anns) + 1, "image_id": iid, "category_id": cat_id[o.cls],
                     "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                     "area": round((x2 - x1) * (y2 - y1), 2), "iscrowd": 0}
            if o.kind == "poly":
                entry["segmentation"] = [[round(v, 2) for p in o.points for v in p]]
            anns.append(entry)
    write_text_atomic(Path(out_path), json.dumps(
        {"images": images, "annotations": anns, "categories": cats,
         "info": {"source": str(project.source_root), "format": DET_FORMAT}}, ensure_ascii=False))
    return {"images": len(images), "objects": len(anns), "errors": errors}
