"""Export to YOLO ``.txt`` (``out/images/<subset>/<rel>``, ``out/labels/<subset>/<rel>.txt``, ``classes.txt``).

``task="detect"``  -> ``c cx cy w h`` (bbox, or the bbox of the polygon)
``task="segment"`` -> ``c x1 y1 x2 y2 ...`` (objects without a polygon are skipped and counted)
Objects marked ``difficult`` are exported like any other object (plain YOLO has no such flag).
"""

from __future__ import annotations

import shutil
from pathlib import Path, PurePosixPath

from aitawan_dataset.exporters.common import select_subsets
from aitawan_dataset.format import Project


def export_yolo_txt(project: Project, out: Path, *, task: str = "detect", split_dir: Path | None = None,
                    subsets: list[str] | None = None, copy_images: bool = True) -> dict:
    if task not in ("detect", "segment"):
        raise ValueError("task must be 'detect' or 'segment'")
    info = project.load_info()
    index = {c: i for i, c in enumerate(info.classes)}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "classes.txt").write_text("\n".join(info.classes) + "\n", encoding="utf-8", newline="\n")

    summary: dict = {"images": 0, "objects": 0, "skipped_objects_without_polygon": 0, "subsets": {}}
    for subset, anns in select_subsets(project, split_dir, subsets).items():
        sub = PurePosixPath() if subset == "all" else PurePosixPath(subset)
        listing = []
        for ann in anns:
            rel_img = sub / ann.image
            lines = []
            for obj in ann.objects:
                if task == "detect":
                    cx, cy, w, h = obj.effective_bbox()
                    lines.append(f"{index[obj.cls]} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
                elif obj.polygon is not None:
                    pts = " ".join(f"{x:.6f} {y:.6f}" for x, y in obj.polygon)
                    lines.append(f"{index[obj.cls]} {pts}")
                else:
                    summary["skipped_objects_without_polygon"] += 1
                    continue
                summary["objects"] += 1
            lbl = out / "labels" / Path(*rel_img.with_suffix(".txt").parts)
            lbl.parent.mkdir(parents=True, exist_ok=True)
            lbl.write_text("".join(ln + "\n" for ln in lines), encoding="utf-8", newline="\n")
            dst = out / "images" / Path(*rel_img.parts)
            if copy_images:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(project.image_path(ann.image), dst)
            listing.append(f"images/{rel_img}")
            summary["images"] += 1
        list_name = "all.txt" if subset == "all" else f"{subset}.txt"
        (out / list_name).write_text("".join(p + "\n" for p in listing), encoding="utf-8", newline="\n")
        summary["subsets"][subset] = len(anns)
    return summary
