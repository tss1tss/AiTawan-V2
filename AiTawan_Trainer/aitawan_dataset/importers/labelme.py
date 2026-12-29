"""Import LabelMe JSON files (one JSON per image).

* ``rectangle`` -> ``bbox``;  ``polygon`` -> ``polygon`` (+ its bbox)
* other shape types (circle, line, linestrip, point, mask, ...) are skipped and counted in the report
* if the image file is missing but the JSON embeds ``imageData``, the embedded image is used
"""

from __future__ import annotations

import base64
import binascii
import tempfile
from pathlib import Path, PurePosixPath

from pydantic import ValidationError

from aitawan_dataset.format import FormatError, Project, read_json
from aitawan_dataset.importers.common import (
    ImportError_,
    ImportResult,
    ImportSession,
    bbox_from_points,
    make_object,
)


def import_labelme(project: Project, src: Path, *, overwrite: bool = False, prefix: str = "",
                   dataset_name: str | None = None) -> ImportResult:
    src = Path(src).resolve()
    if not src.is_dir():
        raise ImportError_(f"source folder not found: {src}")
    session = ImportSession(project, name=dataset_name, overwrite=overwrite, prefix=prefix)
    session.add_task("detect")
    found = 0
    with tempfile.TemporaryDirectory() as tmp:
        for jpath in sorted(src.rglob("*.json")):
            if project.dataset_dir in jpath.parents:
                continue
            try:
                data = read_json(jpath)
            except FormatError as exc:
                session.result.note(f"unreadable JSON skipped ({exc.message})", str(jpath))
                continue
            if not isinstance(data, dict) or "shapes" not in data or "imagePath" not in data:
                continue  # not a LabelMe file
            found += 1
            image_name = PurePosixPath(str(data["imagePath"]).replace("\\", "/")).name
            rel = str(PurePosixPath(jpath.parent.relative_to(src).as_posix()) / image_name)
            image = jpath.parent / Path(*PurePosixPath(str(data["imagePath"]).replace("\\", "/")).parts)
            if not image.is_file():
                image = jpath.parent / image_name
            if not image.is_file():
                if not data.get("imageData"):
                    session.result.skipped += 1
                    session.result.note("image not found and no embedded imageData", str(jpath))
                    continue
                try:
                    raw = base64.b64decode(data["imageData"], validate=False)
                except (binascii.Error, ValueError):
                    session.result.skipped += 1
                    session.result.note("embedded imageData is not valid base64", str(jpath))
                    continue
                image = Path(tmp) / f"{found}_{image_name}"
                image.write_bytes(raw)

            W = int(data.get("imageWidth") or 0) or None
            H = int(data.get("imageHeight") or 0) or None
            if W is None or H is None:
                from aitawan_dataset.imaging import read_image_info
                real = read_image_info(image)
                W, H = real.width, real.height

            objects = []
            for k, shape in enumerate(data.get("shapes") or []):
                where = f"{jpath.name} shapes[{k}]"
                stype = shape.get("shape_type") or "polygon"
                label = str(shape.get("label", "")).strip()
                if not label:
                    session.result.note("shape without label skipped", where)
                    continue
                pts = [(float(x) / W, float(y) / H) for x, y in (shape.get("points") or [])]
                try:
                    if stype == "rectangle" and len(pts) == 2:
                        objects.append(make_object(session.ensure_class(label), bbox=bbox_from_points(pts)))
                    elif stype == "polygon" and len(pts) >= 3:
                        objects.append(make_object(session.ensure_class(label), bbox=bbox_from_points(pts),
                                                   polygon=pts))
                        session.add_task("segment")
                    else:
                        session.result.note(f"shape type '{stype}' is not supported - skipped", where)
                except ValidationError as exc:
                    session.result.note(f"shape skipped: {exc.errors()[0]['msg']}", where)
            session.add(image, rel, objects=objects, width=W, height=H)
        if found == 0:
            raise ImportError_(f"no LabelMe JSON files found under {src}")
        return session.finish()
