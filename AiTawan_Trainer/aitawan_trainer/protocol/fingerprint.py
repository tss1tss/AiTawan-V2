"""Dataset fingerprint (engine-gui-design 1.5): classes/tasks + content of every label file in the split
+ the split lists. Images are not hashed (too slow); replaced images are caught by ``validate``."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from aitawan_dataset.format import Project
from aitawan_dataset.split import SUBSETS, list_sha256, read_split


def split_lists(project: Project, split: str) -> dict[str, list[str]]:
    _, lists = read_split(project.splits_dir / split)
    return lists


def dataset_fingerprint(project: Project, split: str) -> tuple[str, dict[str, str]]:
    """Returns (fingerprint, {subset: sha256 of the list})."""
    info = project.load_info()
    lists = split_lists(project, split)
    h = hashlib.sha256()
    h.update(json.dumps({"classes": info.classes, "image_classes": info.image_classes, "tasks": info.tasks},
                        sort_keys=True).encode())
    shas = {}
    for s in SUBSETS:
        shas[s] = list_sha256(lists[s])
        h.update(f"\n[{s}] {shas[s]}\n".encode())
        for rel in sorted(lists[s]):
            h.update(rel.encode() + b"\0")
            h.update(hashlib.sha256((project.dataset_dir / Path(*rel.split("/"))).read_bytes()).digest())
    return h.hexdigest(), shas
