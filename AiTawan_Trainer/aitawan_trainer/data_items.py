"""Turn a project + split into the per-subset sample lists a task needs (no torch)."""

from __future__ import annotations

from pathlib import Path

from aitawan_dataset.format import FormatError, Project, load_annotation
from aitawan_dataset.split import SUBSETS, read_split


class DataError(Exception):
    pass


def load_classify_items(project: Project, split: str) -> tuple[dict[str, list[tuple[str, int]]], list[str]]:
    """Single-label classification: every image of the split must have exactly one known image class."""
    info = project.load_info()
    if "classify" not in info.tasks:
        raise DataError("dataset.json has no 'classify' task")
    classes = list(info.image_classes)
    index = {c: i for i, c in enumerate(classes)}
    split_dir = project.splits_dir / split
    if not split_dir.is_dir():
        raise DataError(f"split '{split}' not found in {project.splits_dir}")
    _, lists = read_split(split_dir)
    items: dict[str, list[tuple[str, int]]] = {}
    problems = []
    for subset in SUBSETS:
        out = []
        for rel in lists[subset]:
            try:
                ann = load_annotation(project.dataset_dir / Path(*rel.split("/")))
            except FormatError as exc:
                problems.append(exc.message)
                continue
            if len(ann.classification) != 1 or ann.classification[0] not in index:
                problems.append(f"{rel}: needs exactly one image class from {classes}, has {ann.classification}")
                continue
            out.append((str(project.image_path(ann.image)), index[ann.classification[0]]))
        items[subset] = out
    if problems:
        raise DataError(f"{len(problems)} label problem(s), e.g.: " + "; ".join(problems[:5]))
    if len(items["train"]) < 2:
        raise DataError("the train subset needs at least 2 images")
    return items, classes
