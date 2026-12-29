"""Synthetic classification project for self-tests: circles / squares / triangles on noisy backgrounds.

Uses the real dataset format + split (aitawan_dataset), so the self-test exercises the same path as a customer
project. No PyTorch needed to create it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from aitawan_dataset.format import Annotation, DatasetInfo, Project
from aitawan_dataset.split import SplitConfig, make_split

SHAPES = ("circle", "square", "triangle")


def draw_shape(shape: str, size: int, rng: np.random.Generator) -> Image.Image:
    bg = rng.integers(0, 90, size=(size, size, 3), dtype=np.uint8)
    img = Image.fromarray(bg)
    d = ImageDraw.Draw(img)
    r = int(size * rng.uniform(0.18, 0.32))
    cx, cy = (int(v) for v in rng.integers(r + 2, size - r - 2, size=2))
    color = tuple(int(c) for c in rng.integers(150, 256, size=3))
    if shape == "circle":
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)
    elif shape == "square":
        d.rectangle([cx - r, cy - r, cx + r, cy + r], fill=color)
    else:
        d.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill=color)
    return img


def make_synthetic_project(root: Path, *, per_class: int = 120, size: int = 64, seed: int = 0,
                           split: str = "split_v1", ratios=(0.7, 0.15, 0.15)) -> Project:
    project = Project(root)
    project.create(DatasetInfo(name="selftest", tasks=["classify"], image_classes=list(SHAPES)))
    rng = np.random.default_rng(seed)
    for shape in SHAPES:
        for i in range(per_class):
            rel = f"{shape}/{shape}_{i:04d}.png"
            path = project.image_path(rel)
            path.parent.mkdir(parents=True, exist_ok=True)
            draw_shape(shape, size, rng).save(path)
            project.save_annotation(Annotation(image=rel, width=size, height=size, classification=[shape]))
    make_split(project, SplitConfig(name=split, ratios=ratios, seed=seed))
    return project


def make_synthetic_class_folders(source: Path, *, per_class: int = 20, size: int = 48, seed: int = 0) -> Path:
    """``source/<shape>/<shape>_NNNN.png`` - the layout a customer uses with the GUI (no copy)."""
    rng = np.random.default_rng(seed)
    for shape in SHAPES:
        d = Path(source) / shape
        d.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            draw_shape(shape, size, rng).save(d / f"{shape}_{i:04d}.png")
    return Path(source)


def make_synthetic_detect_project(root: Path, *, images: int = 240, size: int = 256, seed: int = 0,
                                  split: str = "split_v1"):
    """Object-detection project: noisy backgrounds with 1-4 shapes; circles / triangles are polygons, squares
    are boxes (both annotation kinds are exercised). Images in root/images, project in root/project."""
    import math as _m  # noqa: PLC0415

    from aitawan_dataset.detection import DetAnnotation, DetectProject, DetObject, make_detect_split  # noqa: PLC0415

    rng = np.random.default_rng(seed)
    src = Path(root) / "images"
    src.mkdir(parents=True, exist_ok=True)
    project = DetectProject.create(Path(root) / "project", src, "selftest-detect", list(SHAPES))
    for i in range(images):
        bg = rng.integers(0, 90, size=(size, size, 3), dtype=np.uint8)
        img = Image.fromarray(bg)
        d = ImageDraw.Draw(img)
        objs = []
        for _ in range(int(rng.integers(1, 5))):
            shape = SHAPES[int(rng.integers(0, 3))]
            r = int(size * rng.uniform(0.06, 0.16))
            cx, cy = (int(v) for v in rng.integers(r + 2, size - r - 2, size=2))
            color = tuple(int(c) for c in rng.integers(150, 256, size=3))
            if shape == "circle":
                d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)
                pts = [(cx + r * _m.cos(a), cy + r * _m.sin(a)) for a in np.linspace(0, 2 * _m.pi, 16, endpoint=False)]
                objs.append(DetObject("poly", shape, pts))
            elif shape == "square":
                d.rectangle([cx - r, cy - r, cx + r, cy + r], fill=color)
                objs.append(DetObject("box", shape, [(cx - r, cy - r), (cx + r, cy + r)]))
            else:
                pts = [(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)]
                d.polygon(pts, fill=color)
                objs.append(DetObject("poly", shape, pts))
        rel = f"img_{i:04d}.png"
        img.save(src / rel)
        project.save_annotation(rel, DetAnnotation(size, size, objs))
    project.scan()
    make_detect_split(project, split, (70, 15, 15), seed=seed)
    return project
