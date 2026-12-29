"""Export to COCO JSON (one ``<subset>.json`` per subset, or ``annotations.json`` for the whole dataset).

* bbox -> [x, y, w, h] pixels; polygon -> one-part ``segmentation`` in pixels
* ``area`` = polygon area if there is a polygon, else bbox area
* ``iscrowd`` is always 0; ``difficult`` objects get an extra ``"difficult": true`` field
* images are NOT copied: ``file_name`` is the path relative to ``dataset/images``
"""

from __future__ import annotations

from pathlib import Path

from aitawan_dataset.exporters.common import select_subsets
from aitawan_dataset.format import Project, write_json
from aitawan_dataset.imaging import polygon_area


def export_coco(project: Project, out: Path, *, split_dir: Path | None = None,
                subsets: list[str] | None = None) -> dict:
    info = project.load_info()
    cat_id = {c: i + 1 for i, c in enumerate(info.classes)}
    categories = [{"id": cat_id[c], "name": c, "supercategory": ""} for c in info.classes]
    out = Path(out)
    summary: dict = {"files": {}}
    for subset, anns in select_subsets(project, split_dir, subsets).items():
        images, annotations = [], []
        ann_id = 1
        for img_id, ann in enumerate(anns, 1):
            W, H = ann.width, ann.height
            images.append({"id": img_id, "file_name": ann.image, "width": W, "height": H})
            for obj in ann.objects:
                cx, cy, w, h = obj.effective_bbox()
                bbox = [round((cx - w / 2) * W, 2), round((cy - h / 2) * H, 2), round(w * W, 2), round(h * H, 2)]
                entry = {"id": ann_id, "image_id": img_id, "category_id": cat_id[obj.cls], "bbox": bbox,
                         "iscrowd": 0}
                if obj.polygon is not None:
                    px = [(x * W, y * H) for x, y in obj.polygon]
                    entry["segmentation"] = [[round(v, 2) for p in px for v in p]]
                    entry["area"] = round(polygon_area(px), 2)
                else:
                    entry["segmentation"] = []
                    entry["area"] = round(bbox[2] * bbox[3], 2)
                if obj.difficult:
                    entry["difficult"] = True
                annotations.append(entry)
                ann_id += 1
        path = out / ("annotations.json" if subset == "all" else f"{subset}.json")
        write_json(path, {"info": {"description": info.name}, "images": images,
                          "annotations": annotations, "categories": categories})
        summary["files"][subset] = str(path)
    return summary
