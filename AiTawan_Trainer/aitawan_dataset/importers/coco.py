"""Import a COCO ``instances*.json`` file (bbox + polygon segmentation).

* ``bbox`` [x, y, w, h] in pixels  ->  normalised [cx, cy, w, h]
* polygon ``segmentation`` -> ``polygon``. Our format stores ONE polygon per object: when COCO has
  several parts, the largest part is kept and the import report says how many objects were affected.
* RLE ``segmentation`` (usually ``iscrowd: 1``) is not converted to a polygon (bbox only).
* ``iscrowd: 1`` -> ``difficult: true`` (ignored as false negative in evaluation, like COCO).
  ``"difficult": true`` written by our COCO exporter is read back as well.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path, PurePosixPath

from pydantic import ValidationError

from aitawan_dataset.format import FormatError, Project, read_json
from aitawan_dataset.imaging import polygon_area
from aitawan_dataset.importers.common import ImportError_, ImportResult, ImportSession, make_object


def _find_image(images_dir: Path, file_name: str) -> Path | None:
    rel = PurePosixPath(file_name.replace("\\", "/"))
    for cand in (images_dir.joinpath(*rel.parts), images_dir / rel.name):
        if cand.is_file():
            return cand
    return None


def import_coco(project: Project, json_path: Path, *, images_dir: Path | None = None, overwrite: bool = False,
                prefix: str = "", dataset_name: str | None = None) -> ImportResult:
    json_path = Path(json_path).resolve()
    try:
        data = read_json(json_path)
    except FormatError as exc:
        raise ImportError_(str(exc)) from None
    if not isinstance(data, dict) or not isinstance(data.get("images"), list):
        raise ImportError_(f"{json_path} is not a COCO annotation file (no 'images' list)")
    if images_dir is None:
        images_dir = json_path.parent / "images" if (json_path.parent / "images").is_dir() else json_path.parent
    images_dir = Path(images_dir).resolve()

    categories = sorted(data.get("categories", []), key=lambda c: c["id"])
    names = [str(c["name"]) for c in categories]
    if len(set(names)) != len(names):
        raise ImportError_("COCO categories contain duplicate names")
    cat_name = {c["id"]: str(c["name"]) for c in categories}

    session = ImportSession(project, name=dataset_name, overwrite=overwrite, prefix=prefix)
    for n in names:
        session.ensure_class(n)
    session.add_task("detect")

    anns_by_image: dict[int, list[dict]] = defaultdict(list)
    for a in data.get("annotations", []):
        anns_by_image[a["image_id"]].append(a)

    for img in data["images"]:
        file_name = str(img["file_name"])
        src = _find_image(images_dir, file_name)
        if src is None:
            session.result.skipped += 1
            session.result.note(f"image file not found under {images_dir}", file_name)
            continue
        W, H = int(img["width"]), int(img["height"])
        objects = []
        for a in anns_by_image.get(img["id"], []):
            where = f"{file_name} annotation id {a.get('id')}"
            name = cat_name.get(a.get("category_id"))
            if name is None:
                session.result.note("annotation skipped: unknown category_id", where)
                continue
            x, y, w, h = (float(v) for v in a["bbox"])
            bbox = ((x + w / 2) / W, (y + h / 2) / H, w / W, h / H)
            polygon = None
            seg = a.get("segmentation")
            if isinstance(seg, list) and seg:
                parts = [[(p[i] / W, p[i + 1] / H) for i in range(0, len(p) - 1, 2)] for p in seg if len(p) >= 6]
                if parts:
                    polygon = max(parts, key=polygon_area)
                    if len(parts) > 1:
                        session.result.note("object with several polygon parts: only the largest part kept", where)
                    session.add_task("segment")
            elif isinstance(seg, dict):
                session.result.note("RLE segmentation not converted (bbox only)", where)
            try:
                difficult = bool(a.get("iscrowd", 0) or a.get("difficult", False))
                objects.append(make_object(name, bbox=bbox, polygon=polygon, difficult=difficult))
            except ValidationError as exc:
                session.result.note(f"annotation skipped: {exc.errors()[0]['msg']}", where)
        session.add(src, file_name, objects=objects, width=W, height=H)
    return session.finish()
