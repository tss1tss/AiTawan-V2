"""Import YOLO ``.txt`` datasets (detection ``c cx cy w h`` and segmentation ``c x1 y1 x2 y2 ...``).

Supported layouts (``<rel>`` may contain sub-folders such as ``train/``)::

    src/images/<rel>.jpg  +  src/labels/<rel>.txt        (also src/train/images + src/train/labels)
    src/<rel>.jpg         +  src/<rel>.txt               (Darknet style, label next to the image)

Class names: ``--names a,b,c`` or a ``classes.txt`` / ``obj.names`` / ``*.names`` file in ``src``.
An image without a ``.txt`` file is a background image (YOLO convention).
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath

from pydantic import ValidationError

from aitawan_dataset.format import IMAGE_EXTENSIONS, Project
from aitawan_dataset.importers.common import (
    ImportError_,
    ImportResult,
    ImportSession,
    bbox_from_points,
    make_object,
)


def find_class_names(src: Path) -> list[str] | None:
    for cand in [src / "classes.txt", src / "obj.names", *sorted(src.glob("*.names"))]:
        if cand.is_file():
            names = [ln.strip() for ln in cand.read_text(encoding="utf-8-sig").splitlines()]
            return [n for n in names if n]
    return None


def label_for(src: Path, image: Path) -> Path | None:
    rel_parts = list(image.relative_to(src).parts)
    if "images" in rel_parts[:-1]:
        idx = len(rel_parts) - 2 - rel_parts[:-1][::-1].index("images")
        swapped = rel_parts.copy()
        swapped[idx] = "labels"
        cand = src.joinpath(*swapped).with_suffix(".txt")
        if cand.is_file():
            return cand
    cand = image.with_suffix(".txt")
    return cand if cand.is_file() else None


def dest_rel_for(src: Path, image: Path) -> str:
    parts = list(image.relative_to(src).parts)
    if "images" in parts[:-1]:
        idx = len(parts) - 2 - parts[:-1][::-1].index("images")
        del parts[idx]
    return str(PurePosixPath(*parts))


def _parse_index(token: str) -> int | None:
    try:
        v = float(token)
    except ValueError:
        return None
    return int(v) if v.is_integer() and v >= 0 else None


def import_yolo_txt(project: Project, src: Path, *, names: list[str] | None = None, overwrite: bool = False,
                    prefix: str = "", dataset_name: str | None = None) -> ImportResult:
    src = Path(src).resolve()
    if not src.is_dir():
        raise ImportError_(f"source folder not found: {src}")
    names = names or find_class_names(src)
    if not names:
        raise ImportError_("class names not found - add classes.txt / obj.names to the source folder "
                           "or pass --names name1,name2,...")

    session = ImportSession(project, name=dataset_name, overwrite=overwrite, prefix=prefix)
    for n in names:
        session.ensure_class(n)
    session.add_task("detect")

    images = sorted(p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
                    and project.dataset_dir not in p.parents)
    if not images:
        raise ImportError_(f"no images found under {src}")

    for image in images:
        rel = dest_rel_for(src, image)
        txt = label_for(src, image)
        objects = []
        if txt is None:
            session.result.note("no .txt label -> imported as background image (YOLO convention)", rel)
        else:
            for lineno, line in enumerate(txt.read_text(encoding="utf-8-sig").splitlines(), 1):
                tokens = line.split()
                if not tokens:
                    continue
                where = f"{txt.name}:{lineno}"
                idx = _parse_index(tokens[0])
                if idx is None or idx >= len(names):
                    session.result.note("line skipped: class index not in the class list", where)
                    continue
                try:
                    values = [float(t) for t in tokens[1:]]
                except ValueError:
                    session.result.note("line skipped: not numbers", where)
                    continue
                try:
                    if len(values) == 4:
                        objects.append(make_object(names[idx], bbox=tuple(values)))
                    elif len(values) >= 6 and len(values) % 2 == 0:
                        pts = [(values[i], values[i + 1]) for i in range(0, len(values), 2)]
                        objects.append(make_object(names[idx], bbox=bbox_from_points(pts), polygon=pts))
                        session.add_task("segment")
                    else:
                        session.result.note(f"line skipped: {len(tokens)} values is neither bbox (5) "
                                            "nor polygon (odd, >= 7)", where)
                except ValidationError as exc:
                    session.result.note(f"line skipped: {exc.errors()[0]['msg']}", where)
        session.add(image, rel, objects=objects)
    return session.finish()
