"""Classification project that uses the customer's own folder tree - images are NOT copied.

    D:\\images\\                    <- source root (chosen by the user)
        apple\\ *.jpg              <- one sub-folder per class; sub-folders inside a class are allowed
        banana\\ *.jpg
    D:\\images-aitawan\\             <- project folder (ours)
        project.json               schema aitawan-project/1: name, source root, class order
        splits\\<name>\\             train.txt / val.txt / test.txt (paths relative to the source root)
        runs\\<id>\\
        .studio\\index.txt          last scan (one relative path per line) + index.json (summary)

The class of an image is the first folder of its relative path, so a split list fully defines the labels.
Organising images into class folders is the user's job; the program only reads the tree.

Scanning uses ``os.scandir`` (on Windows the directory listing already contains size and time, no extra
system call per file), so 100 000 images take seconds, and it reports progress / can be cancelled.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from aitawan_dataset.format import IMAGE_EXTENSIONS

PROJECT_FILE = "project.json"
PROJECT_SCHEMA = "aitawan-project/1"
SPLIT_FORMAT = "aitawan-split/1"
SUBSETS = ("train", "val", "test")
NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
FEW_IMAGES_ERROR = 3        # below this a class cannot have train + val + test
FEW_IMAGES_WARN = 10


class ProjectError(Exception):
    pass


class ScanCancelled(Exception):
    pass


def _now() -> str:
    return datetime.now(UTC).astimezone().isoformat(timespec="seconds")


def _replace(src: Path, dst: Path, attempts: int = 40) -> None:
    """os.replace with retries: on Windows a reader (antivirus, the GUI) may hold the target for a moment."""
    for i in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(0.05)


def write_text_atomic(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    _replace(tmp, path)


def write_json_atomic(path: Path, data) -> None:
    write_text_atomic(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def list_sha256(items: list[str]) -> str:
    """Same definition as aitawan_dataset.split.list_sha256."""
    return hashlib.sha256("".join(i + "\n" for i in sorted(items)).encode("utf-8")).hexdigest()


def class_of(rel: str) -> str:
    return rel.split("/", 1)[0]


# ---------------------------------------------------------------------------
# scan
# ---------------------------------------------------------------------------


@dataclass
class ScanResult:
    source: Path
    classes: list[str]                                   # folder names found (sorted)
    files: dict[str, list[str]]                          # class -> sorted relative POSIX paths
    stray: list[str] = field(default_factory=list)       # images directly in the source root (first 1000)
    stray_count: int = 0
    other_files: int = 0                                 # non-image files (ignored)
    errors: list[str] = field(default_factory=list)      # folders that could not be read
    seconds: float = 0.0
    scanned: str = ""

    @property
    def total(self) -> int:
        return sum(len(v) for v in self.files.values())

    def counts(self) -> dict[str, int]:
        return {c: len(self.files.get(c, [])) for c in self.classes}


def _skip_dir(name: str) -> bool:
    return name.startswith(".") or name.startswith("$") or name in ("System Volume Information",)


def scan_class_folders(source: Path, *, exclude: Path | None = None,
                       progress: Callable[[int], None] | None = None,
                       cancel: Callable[[], bool] | None = None) -> ScanResult:
    """List every image under ``source/<class>/``. ``exclude``: a folder to ignore (our own project folder
    when the user placed it inside the image tree)."""
    t0 = time.monotonic()
    source = Path(source)
    if not source.is_dir():
        raise ProjectError(f"ไม่พบโฟลเดอร์ภาพ: {source}")
    excl = os.path.normcase(os.path.abspath(exclude)) if exclude else None
    result = ScanResult(source=source, classes=[], files={})
    count = 0
    seen = 0
    try:
        top = sorted(os.scandir(source), key=lambda e: e.name.casefold())
    except OSError as exc:
        raise ProjectError(f"อ่านโฟลเดอร์ไม่ได้: {source} ({exc})") from None
    for entry in top:
        try:
            is_dir = entry.is_dir(follow_symlinks=False)
        except OSError:
            continue
        if is_dir:
            if _skip_dir(entry.name) or (excl and os.path.normcase(os.path.abspath(entry.path)) == excl):
                continue
            cls = entry.name
            found: list[str] = []
            stack = [(entry.path, cls)]
            while stack:
                path, rel_dir = stack.pop()
                try:
                    it = list(os.scandir(path))
                except OSError as exc:
                    result.errors.append(f"{rel_dir}: {exc.strerror or exc}")
                    continue
                for e in it:
                    seen += 1
                    if seen % 256 == 0 and cancel and cancel():
                        raise ScanCancelled()
                    try:
                        if e.is_dir(follow_symlinks=False):
                            if not _skip_dir(e.name) and not (
                                    excl and os.path.normcase(os.path.abspath(e.path)) == excl):
                                stack.append((e.path, f"{rel_dir}/{e.name}"))
                            continue
                        if not e.is_file():
                            continue
                    except OSError:
                        continue
                    if os.path.splitext(e.name)[1].lower() in IMAGE_EXTENSIONS:
                        found.append(f"{rel_dir}/{e.name}")
                        count += 1
                        if count % 2000 == 0 and progress:
                            progress(count)
                    else:
                        result.other_files += 1
            found.sort(key=str.casefold)
            result.classes.append(cls)
            result.files[cls] = found
        else:
            try:
                if entry.is_file() and os.path.splitext(entry.name)[1].lower() in IMAGE_EXTENSIONS:
                    result.stray_count += 1
                    if len(result.stray) < 1000:
                        result.stray.append(entry.name)
            except OSError:
                continue
    if progress:
        progress(count)
    result.seconds = round(time.monotonic() - t0, 2)
    result.scanned = _now()
    return result


# ---------------------------------------------------------------------------
# problems
# ---------------------------------------------------------------------------


@dataclass
class Issue:
    level: str          # "error" (red) | "warning" (amber) | "info"
    code: str
    message: str        # Thai, shown to the user
    blocking: bool = False     # True: a split / training cannot be made until it is fixed


def in_cloud_sync_folder(path: Path | str) -> bool:
    """True for folders synced by OneDrive (files may be online-only; the sync client locks files)."""
    parts = re.split(r"[\\/]+", str(path))
    return any(part.casefold().startswith("onedrive") for part in parts)


def find_issues(scan: ScanResult, bad_files: dict[str, str] | None = None) -> list[Issue]:
    out: list[Issue] = []
    if in_cloud_sync_folder(scan.source):
        out.append(Issue("warning", "CLOUD_FOLDER",
                         "โฟลเดอร์ภาพอยู่ใน OneDrive: ภาพที่ยังไม่ได้ดาวน์โหลดจะถูกโหลดตอน train (ช้า) "
                         "แนะนำคัดลอกไปไว้ในดิสก์ปกติ เช่น D:\\datasets\\ หรือเลือก 'Always keep on this device'"))
    counts = scan.counts()
    non_empty = [c for c, n in counts.items() if n > 0]
    if len(non_empty) < 2:
        out.append(Issue("error", "TOO_FEW_CLASSES",
                         f"ต้องมีอย่างน้อย 2 class ที่มีภาพ (พบ {len(non_empty)}) - สร้างโฟลเดอร์ย่อยตามชื่อ class "
                         f"ใน {scan.source} แล้วย้ายภาพเข้าไป", True))
    for c, n in counts.items():
        if n == 0:
            out.append(Issue("error", "EMPTY_CLASS", f"class '{c}' ไม่มีภาพ - ใส่ภาพหรือลบ/ย้ายโฟลเดอร์ออก", True))
        elif n < FEW_IMAGES_ERROR:
            out.append(Issue("error", "FEW_IMAGES",
                             f"class '{c}' มีเพียง {n} ภาพ - แบ่ง train/val/test ไม่ได้ ควรมีอย่างน้อย {FEW_IMAGES_WARN}"))
        elif n < FEW_IMAGES_WARN:
            out.append(Issue("warning", "FEW_IMAGES", f"class '{c}' มีเพียง {n} ภาพ - ผลอาจไม่น่าเชื่อถือ"))
    if scan.stray_count:
        ex = ", ".join(scan.stray[:3])
        out.append(Issue("error", "IMAGES_WITHOUT_CLASS",
                         f"ภาพ {scan.stray_count} ไฟล์อยู่นอกโฟลเดอร์ class (ไม่ถูกนำไป train) เช่น {ex} - "
                         "ย้ายเข้าโฟลเดอร์ class ที่ถูกต้อง"))
    if bad_files:
        ex = ", ".join(list(bad_files)[:3])
        out.append(Issue("error", "BAD_IMAGES",
                         f"เปิดภาพไม่ได้ {len(bad_files)} ไฟล์ (จะถูกตัดออกจาก split) เช่น {ex}"))
    sizes = [n for n in counts.values() if n > 0]
    if len(sizes) >= 2 and min(sizes) * 10 < max(sizes):
        small = min(counts, key=lambda c: counts[c] or 10 ** 12)
        big = max(counts, key=lambda c: counts[c])
        out.append(Issue("warning", "IMBALANCED",
                         f"จำนวนภาพต่างกันมาก: '{big}' {counts[big]} ภาพ แต่ '{small}' {counts[small]} ภาพ"))
    for e in scan.errors[:5]:
        out.append(Issue("warning", "READ_ERROR", f"อ่านโฟลเดอร์ไม่ได้: {e}"))
    return out


def check_images(source: Path, rels: list[str], *, progress: Callable[[int], None] | None = None,
                 cancel: Callable[[], bool] | None = None) -> dict[str, str]:
    """Open every image header (not a full decode). Returns {rel: reason} of files that cannot be read."""
    from PIL import Image  # noqa: PLC0415

    bad: dict[str, str] = {}
    for i, rel in enumerate(rels, 1):
        try:
            with Image.open(source / Path(*rel.split("/"))) as im:
                w, h = im.size
            if w <= 0 or h <= 0:
                bad[rel] = "ขนาดภาพเป็น 0"
        except Exception as exc:  # noqa: BLE001 - any decoder error means "cannot be used"
            bad[rel] = f"{type(exc).__name__}: {exc}"[:200]
        if i % 500 == 0 and progress:
            progress(i)
        if i % 16 == 0 and cancel and cancel():
            raise ScanCancelled()
    if progress:
        progress(len(rels))
    return bad


# ---------------------------------------------------------------------------
# project
# ---------------------------------------------------------------------------


class ClassFolderProject:
    kind = "class_folders"

    def __init__(self, root: Path | str):
        self.root = Path(root).resolve()
        self.project_file = self.root / PROJECT_FILE
        self.splits_dir = self.root / "splits"
        self.runs_dir = self.root / "runs"
        self.studio_dir = self.root / ".studio"
        self.index_file = self.studio_dir / "index.txt"
        self.index_meta = self.studio_dir / "index.json"
        self.bad_file = self.studio_dir / "bad_images.json"

    # -- create / open --------------------------------------------------------------
    @staticmethod
    def is_project(path: Path | str) -> bool:
        p = Path(path) / PROJECT_FILE
        if not p.is_file():
            return False
        try:
            return read_json(p).get("task", "classify") == "classify"
        except (OSError, ValueError):
            return False

    @classmethod
    def create(cls, root: Path | str, source: Path | str, name: str = "") -> ClassFolderProject:
        root, source = Path(root).resolve(), Path(source).resolve()
        if not source.is_dir():
            raise ProjectError(f"ไม่พบโฟลเดอร์ภาพ: {source}")
        if root == source:
            raise ProjectError("โฟลเดอร์ project ต้องไม่ใช่โฟลเดอร์ภาพเดียวกัน (จะถูกมองเป็น class) "
                               "เลือกโฟลเดอร์อื่น เช่น " + str(source.parent / (source.name + "-aitawan")))
        p = cls(root)
        if p.project_file.is_file():
            raise ProjectError(f"มี project อยู่แล้วที่ {root} - ใช้ 'เปิด project' แทน")
        root.mkdir(parents=True, exist_ok=True)
        write_json_atomic(p.project_file, {"schema": PROJECT_SCHEMA, "name": name or source.name,
                                           "task": "classify", "source": {"kind": cls.kind, "root": str(source)},
                                           "classes": [], "created": _now()})
        p.splits_dir.mkdir(exist_ok=True)
        return p

    def load(self) -> dict:
        if not self.project_file.is_file():
            raise ProjectError(f"ไม่พบ {PROJECT_FILE} ใน {self.root}")
        data = read_json(self.project_file)
        if data.get("schema") != PROJECT_SCHEMA:
            raise ProjectError(f"{self.project_file}: schema '{data.get('schema')}' ไม่รองรับ")
        return data

    @property
    def name(self) -> str:
        return self.load().get("name", self.root.name)

    @property
    def source_root(self) -> Path:
        return Path(self.load()["source"]["root"])

    def set_source_root(self, source: Path | str) -> None:
        data = self.load()
        data["source"]["root"] = str(Path(source).resolve())
        write_json_atomic(self.project_file, data)

    @property
    def classes(self) -> list[str]:
        return list(self.load().get("classes", []))

    def image_path(self, rel: str) -> Path:
        return self.source_root / Path(*PurePosixPath(rel).parts)

    # -- scan / index ----------------------------------------------------------------
    def scan(self, progress=None, cancel=None) -> ScanResult:
        source = self.source_root
        exclude = self.root if self.root.is_relative_to(source) else None
        result = scan_class_folders(source, exclude=exclude, progress=progress, cancel=cancel)
        data = self.load()
        old = [c for c in data.get("classes", []) if c in result.classes]       # keep the known order
        new = [c for c in result.classes if c not in old]
        data["classes"] = old + new
        write_json_atomic(self.project_file, data)
        lines = [r for c in data["classes"] for r in result.files[c]]
        write_text_atomic(self.index_file, "".join(r + "\n" for r in lines))
        write_json_atomic(self.index_meta, {"source": str(source), "scanned": result.scanned,
                                            "seconds": result.seconds, "counts": result.counts(),
                                            "stray": result.stray, "stray_count": result.stray_count,
                                            "other_files": result.other_files, "errors": result.errors[:100]})
        result.classes = data["classes"]
        return result

    def load_index(self) -> ScanResult | None:
        """The last scan, or None when the project was never scanned."""
        if not (self.index_file.is_file() and self.index_meta.is_file()):
            return None
        meta = read_json(self.index_meta)
        files: dict[str, list[str]] = {c: [] for c in self.classes}
        with open(self.index_file, encoding="utf-8") as f:
            for line in f:
                rel = line.rstrip("\n")
                if rel:
                    files.setdefault(class_of(rel), []).append(rel)
        return ScanResult(source=Path(meta.get("source", self.source_root)), classes=list(files), files=files,
                          stray=list(meta.get("stray", [])), stray_count=meta.get("stray_count", 0),
                          other_files=meta.get("other_files", 0), errors=list(meta.get("errors", [])),
                          seconds=meta.get("seconds", 0.0), scanned=meta.get("scanned", ""))

    def bad_images(self) -> dict[str, str]:
        return read_json(self.bad_file) if self.bad_file.is_file() else {}

    def save_bad_images(self, bad: dict[str, str]) -> None:
        write_json_atomic(self.bad_file, bad)

    # -- splits ----------------------------------------------------------------------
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
        out = {s: {"images": st["images"], "classes": dict(st.get("image_classes", {}))}
               for s, st in report["subsets"].items()}
        return {"subsets": out, "warnings": report.get("warnings", [])}


# ---------------------------------------------------------------------------
# split
# ---------------------------------------------------------------------------


def _quota(n: int, ratios: tuple[float, float, float]) -> list[int]:
    """Largest remainder; a class with >= 3 images gets at least 1 val and 1 test image (when requested)."""
    total = sum(ratios)
    raw = [n * r / total for r in ratios]
    q = [int(x) for x in raw]
    for i in sorted(range(3), key=lambda i: raw[i] - q[i], reverse=True)[: n - sum(q)]:
        q[i] += 1
    if n >= FEW_IMAGES_ERROR:
        for i in (1, 2):
            if ratios[i] > 0 and q[i] == 0:
                j = max(range(3), key=lambda k: q[k])
                q[j] -= 1
                q[i] += 1
    return q


def _rng(seed: int, cls: str) -> random.Random:
    return random.Random(int.from_bytes(hashlib.sha256(f"{seed}:{cls}".encode()).digest()[:8], "big"))


def make_class_split(project: ClassFolderProject, name: str, ratios=(70, 15, 15), seed: int = 42,
                     base: str | None = None, scan: ScanResult | None = None) -> dict:
    """Stratified per class. ``base``: keep every image that is still present in the subset it had in that
    split (test stays test) and distribute only the new images. Returns the report."""
    if not NAME_RE.match(name or ""):
        raise ProjectError("ชื่อ split ใช้ได้เฉพาะ A-Z a-z 0-9 _ . -")
    if (project.splits_dir / name / "split.json").is_file():
        raise ProjectError(f"มี split '{name}' อยู่แล้ว - ตั้งชื่อใหม่")
    ratios = tuple(float(r) for r in ratios)
    if len(ratios) != 3 or any(r < 0 for r in ratios) or ratios[0] <= 0:
        raise ProjectError("สัดส่วนไม่ถูกต้อง (train ต้องมากกว่า 0)")
    scan = scan or project.load_index()
    if scan is None:
        raise ProjectError("ยังไม่ได้สแกนโฟลเดอร์ภาพ - กด 'สแกนใหม่' ที่หน้า Project")
    bad = project.bad_images()
    blocking = [i for i in find_issues(scan) if i.blocking]
    if blocking:
        raise ProjectError("แก้ปัญหาก่อนสร้าง split:\n" + "\n".join(i.message for i in blocking))
    base_of: dict[str, str] = {}
    if base:
        _, base_lists = project.read_split(base)
        base_of = {rel: s for s in SUBSETS for rel in base_lists[s]}
    lists: dict[str, list[str]] = {s: [] for s in SUBSETS}
    per_class: dict[str, dict[str, int]] = {s: {} for s in SUBSETS}
    warnings: list[str] = []
    classes = [c for c in project.classes if scan.files.get(c)]
    kept = moved_out = 0
    for c in classes:
        files = [r for r in scan.files[c] if r not in bad]
        target = _quota(len(files), ratios)
        have = [0, 0, 0]
        new = []
        for r in files:
            s = base_of.get(r)
            if s is not None:
                lists[s].append(r)
                have[SUBSETS.index(s)] += 1
                kept += 1
            else:
                new.append(r)
        new.sort()
        _rng(seed, c).shuffle(new)
        need = [max(0, t - h) for t, h in zip(target, have, strict=True)]
        pos = 0
        for i in (2, 1, 0):                 # fill test and val first, the rest goes to train
            take = new[pos: pos + need[i]] if i else new[pos:]
            lists[SUBSETS[i]].extend(take)
            pos += len(take)
        for s in SUBSETS:
            per_class[s][c] = sum(1 for r in lists[s] if class_of(r) == c)
        if len(files) < FEW_IMAGES_ERROR:
            warnings.append(f"class '{c}' มี {len(files)} ภาพ: ใช้เป็น train เท่านั้น")
        elif per_class["test"][c] == 0 and ratios[2] > 0:
            warnings.append(f"class '{c}' ไม่มีภาพใน test")
    if base:
        moved_out = sum(1 for r in base_of if class_of(r) not in classes or r in bad)
        if moved_out:
            warnings.append(f"ภาพจาก split '{base}' {moved_out} ไฟล์หายไปหรือเปิดไม่ได้ จึงไม่อยู่ใน split นี้")
    if bad:
        warnings.append(f"ตัดภาพที่เปิดไม่ได้ออก {len(bad)} ไฟล์")
    d = project.splits_dir / name
    d.mkdir(parents=True, exist_ok=True)
    for s in SUBSETS:
        lists[s].sort()
        write_text_atomic(d / f"{s}.txt", "".join(r + "\n" for r in lists[s]))
    report = {"subsets": {s: {"images": len(lists[s]), "image_classes": per_class[s]} for s in SUBSETS},
              "warnings": warnings, "kept_from_base": kept}
    write_json_atomic(d / "report.json", report)
    write_json_atomic(d / "split.json", {
        "format": SPLIT_FORMAT, "kind": ClassFolderProject.kind, "name": name, "created": _now(),
        "ratios": list(ratios), "seed": seed, "base": base, "classes": classes,
        "source_root": str(project.source_root),
        "sha256": {s: list_sha256(lists[s]) for s in SUBSETS}})
    return report
