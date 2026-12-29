"""One interface for the two project layouts the trainer can train from (no torch, no Qt).

* ClassFolderProject (aitawan_dataset.class_folders): the customer's own ``<root>/<class>/`` tree, no copy
* Project (aitawan_dataset.format): ``dataset/`` in aitawan-yolo-json/1 (CLI, self-test, detection later)
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from aitawan_dataset.class_folders import SUBSETS, ClassFolderProject, ProjectError, class_of, list_sha256
from aitawan_dataset.detection import AnnotationError, DetectProject
from aitawan_dataset.format import Project
from aitawan_trainer.data_items import DataError, load_classify_items
from aitawan_trainer.protocol.fingerprint import dataset_fingerprint

AnyProject = ClassFolderProject | DetectProject | Project


def open_project(path: Path | str) -> AnyProject:
    p = Path(path)
    if DetectProject.is_project(p):
        return DetectProject(p)
    if ClassFolderProject.is_project(p):
        return ClassFolderProject(p)
    project = Project.locate(p)
    if project.exists():
        return project
    raise DataError(f"no AiTawan project in {p} (project.json or dataset/dataset.json)")


def split_classes(project: AnyProject, split: str) -> list[str]:
    if isinstance(project, (ClassFolderProject, DetectProject)):
        return project.split_classes(split)
    return list(project.load_info().image_classes)


def classify_items(project: AnyProject, split: str) -> tuple[dict[str, list[tuple[str, int]]], list[str]]:
    if not isinstance(project, ClassFolderProject):
        return load_classify_items(project, split)
    try:
        meta, lists = project.read_split(split)
        source = project.source_root
    except (ProjectError, OSError, KeyError, ValueError) as exc:
        raise DataError(str(exc)) from None
    classes = list(meta["classes"])
    index = {c: i for i, c in enumerate(classes)}
    items: dict[str, list[tuple[str, int]]] = {}
    missing: list[str] = []
    for s in SUBSETS:
        out = []
        for rel in lists[s]:
            c = class_of(rel)
            if c not in index:
                raise DataError(f"{rel}: class '{c}' is not in the split's class list")
            path = os.path.join(source, *rel.split("/"))
            if not os.path.isfile(path):
                missing.append(rel)
                continue
            out.append((path, index[c]))
        items[s] = out
    if missing:
        raise DataError(f"IMAGES_MISSING: {len(missing)} image(s) of split '{split}' are no longer in {source}, "
                        f"e.g. {', '.join(missing[:3])} - scan the folder again and create a new split")
    if len(items["train"]) < 2:
        raise DataError("the train subset needs at least 2 images")
    return items, classes


def fingerprint(project: AnyProject, split: str) -> tuple[str, dict[str, str]]:
    """Folder projects: the class of an image is its folder, so classes + the three lists define every
    label (image content is not hashed, same rule as the dataset format). Detection: + the content of every
    annotation file of the split."""
    if isinstance(project, DetectProject):
        meta, lists = project.read_split(split)
        shas = {s: list_sha256(lists[s]) for s in SUBSETS}
        h = hashlib.sha256(json.dumps({"kind": "detect", "classes": meta["classes"], "lists": shas},
                                      sort_keys=True).encode())
        for s in SUBSETS:
            for rel in sorted(lists[s]):
                p = project.annotation_path(rel)
                h.update(rel.encode() + b"\0")
                h.update(hashlib.sha256(p.read_bytes()).digest() if p.is_file() else b"missing")
        return h.hexdigest(), shas
    if not isinstance(project, ClassFolderProject):
        return dataset_fingerprint(project, split)
    meta, lists = project.read_split(split)
    shas = {s: list_sha256(lists[s]) for s in SUBSETS}
    h = hashlib.sha256(json.dumps({"kind": "class_folders", "classes": meta["classes"], "lists": shas},
                                  sort_keys=True).encode())
    return h.hexdigest(), shas


def detect_items(project: DetectProject, split: str) -> tuple[dict[str, list[tuple[str, list]]], list[str]]:
    """{subset: [(image path, [(points (K, 2) list, class index), ...]), ...]}, classes.
    Every annotation is read once here (the trainer keeps them in memory)."""
    try:
        meta, lists = project.read_split(split)
        source = project.source_root
    except (ProjectError, OSError, KeyError, ValueError) as exc:
        raise DataError(str(exc)) from None
    classes = list(meta["classes"])
    index = {c: i for i, c in enumerate(classes)}
    items: dict[str, list] = {}
    missing, problems = [], []
    for s in SUBSETS:
        out = []
        for rel in lists[s]:
            path = os.path.join(source, *rel.split("/"))
            if not os.path.isfile(path):
                missing.append(rel)
                continue
            try:
                ann = project.load_annotation(rel)
            except (AnnotationError, OSError, UnicodeDecodeError) as exc:
                problems.append(str(exc))
                continue
            if ann is None:
                problems.append(f"{rel}: annotation was deleted after the split was made")
                continue
            objs = []
            for o in ann.objects:
                if o.cls not in index:
                    problems.append(f"{rel}: class '{o.cls}' is not in the split's class list {classes}")
                    break
                objs.append(([list(p) for p in o.polygon()], index[o.cls]))
            out.append((path, objs))
        items[s] = out
    if missing:
        raise DataError(f"IMAGES_MISSING: {len(missing)} image(s) of split '{split}' are no longer in {source}, "
                        f"e.g. {', '.join(missing[:3])} - scan the folder again and create a new split")
    if problems:
        raise DataError(f"{len(problems)} annotation problem(s), e.g.: " + "; ".join(problems[:5]))
    if len(items["train"]) < 2:
        raise DataError("the train subset needs at least 2 images")
    return items, classes
