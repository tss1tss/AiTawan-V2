from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aitawan_dataset.format import Annotation, DatasetInfo, Project  # noqa: E402
from aitawan_dataset.importers.common import make_object  # noqa: E402


def make_image(path: Path, size=(64, 48), seed: int = 0, fmt: str | None = None) -> Path:
    """Random-noise image; different seeds give visually different images (different dHash)."""
    rng = np.random.default_rng(seed)
    # coarse random blocks, upscaled -> stable perceptual hash per seed
    small = rng.integers(0, 256, size=(8, 9, 3), dtype=np.uint8)
    img = Image.fromarray(small).resize(size, Image.Resampling.NEAREST)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format=fmt)
    return path


@pytest.fixture
def make_project(tmp_path):
    def _make(n: int = 10, classes=("a", "b"), tasks=("detect",), image_classes=(), objects_fn=None,
              group_fn=None, name="proj") -> Project:
        project = Project(tmp_path / name)
        info = DatasetInfo(name=name, tasks=list(tasks), classes=list(classes), image_classes=list(image_classes))
        project.create(info)
        for i in range(n):
            rel = f"cam{i % 2}/img_{i:04d}.png"
            make_image(project.image_path(rel), seed=1000 + i)
            objs = objects_fn(i) if objects_fn else [make_object(classes[i % len(classes)], bbox=(0.5, 0.5, 0.2, 0.2))]
            cls = [image_classes[i % len(image_classes)]] if image_classes else []
            project.save_annotation(Annotation(image=rel, width=64, height=48, objects=objs, classification=cls,
                                               group=group_fn(i) if group_fn else None))
        return project

    return _make
