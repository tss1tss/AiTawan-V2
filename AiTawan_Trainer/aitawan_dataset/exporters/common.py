"""Select which annotations to export (whole dataset, or the subsets of a split)."""

from __future__ import annotations

from pathlib import Path

from aitawan_dataset.format import Annotation, Project, load_annotation


def select_subsets(project: Project, split_dir: Path | None, subsets: list[str] | None
                   ) -> dict[str, list[Annotation]]:
    """``{"all": [...]}`` without a split, else ``{"train": [...], "val": [...], ...}``."""
    if split_dir is None:
        anns = [load_annotation(project.labels_dir / rel) for rel in project.iter_labels()]
        return {"all": anns}
    out: dict[str, list[Annotation]] = {}
    for name in subsets or ["train", "val", "test"]:
        lst = Path(split_dir) / f"{name}.txt"
        if not lst.is_file():
            continue
        rels = [ln.strip() for ln in lst.read_text(encoding="utf-8").splitlines() if ln.strip()]
        out[name] = [load_annotation(project.dataset_dir / rel) for rel in rels]
    if not out:
        raise FileNotFoundError(f"no train/val/test lists in {split_dir}")
    return out
