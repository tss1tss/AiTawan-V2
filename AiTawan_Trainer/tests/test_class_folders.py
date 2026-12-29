"""Class-folder projects (no copy), their split, trainer items, and augmentation."""

from __future__ import annotations

import time

import numpy as np
import pytest
from PIL import Image

from aitawan_dataset.class_folders import (
    ClassFolderProject,
    ProjectError,
    ScanCancelled,
    check_images,
    find_issues,
    make_class_split,
    scan_class_folders,
)
from aitawan_trainer.augment import PRESETS, augment_image, is_active, preview
from aitawan_trainer.data_items import DataError
from aitawan_trainer.projects import classify_items, fingerprint, open_project, split_classes
from aitawan_trainer.protocol.config import AugmentConfig, TrainConfig
from aitawan_trainer.synthetic import make_synthetic_class_folders
from tests.conftest import make_image


def _tree(root, counts):
    for c, n in counts.items():
        (root / c).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            sub = root / c / ("deep" if i % 4 == 0 else "")
            make_image(sub / f"{c}_{i}.png", seed=i)
    return root


def test_scan_issues_and_project_inside_source(tmp_path):
    src = _tree(tmp_path / "img", {"apple": 30, "banana": 2, "empty": 0})
    make_image(src / "stray.png")
    (src / "apple" / "notes.txt").write_text("x")
    (src / ".hidden").mkdir()
    make_image(src / ".hidden" / "h.png")
    p = ClassFolderProject.create(src / "_aitawan", src)           # project inside the image tree is ignored
    scan = p.scan()
    assert scan.counts() == {"apple": 30, "banana": 2, "empty": 0}
    assert scan.stray_count == 1 and scan.other_files == 1
    assert "apple/deep/apple_0.png" in scan.files["apple"]
    codes = {(i.code, i.level, i.blocking) for i in find_issues(scan)}
    assert ("EMPTY_CLASS", "error", True) in codes
    assert ("FEW_IMAGES", "error", False) in codes
    assert ("IMAGES_WITHOUT_CLASS", "error", False) in codes
    with pytest.raises(ProjectError, match="empty"):
        make_class_split(p, "s1")
    # the index is reloaded without scanning again
    again = ClassFolderProject(p.root).load_index()
    assert again.counts() == scan.counts() and again.stray_count == 1


def test_class_order_is_stable_across_scans(tmp_path):
    src = _tree(tmp_path / "img", {"b": 3, "c": 3})
    p = ClassFolderProject.create(tmp_path / "proj", src)
    p.scan()
    assert p.classes == ["b", "c"]
    _tree(src, {"a": 3})
    p.scan()
    assert p.classes == ["b", "c", "a"]          # new class appended, old indices unchanged


def test_scan_many_files_is_fast_and_cancellable(tmp_path):
    src = tmp_path / "big"
    for c in range(4):
        d = src / f"c{c}"
        d.mkdir(parents=True)
        for i in range(5000):
            (d / f"{i}.jpg").touch()                  # scanning never opens files
    t0 = time.monotonic()
    seen = []
    scan = scan_class_folders(src, progress=seen.append)
    assert scan.total == 20000 and seen[-1] == 20000
    assert time.monotonic() - t0 < 20
    with pytest.raises(ScanCancelled):
        scan_class_folders(src, cancel=lambda: True)


def test_split_stratified_and_continue_from_base(tmp_path):
    src = _tree(tmp_path / "img", {"a": 40, "b": 20})
    p = ClassFolderProject.create(tmp_path / "proj", src)
    p.scan()
    rep = make_class_split(p, "s1", (70, 15, 15), seed=3)
    assert rep["subsets"]["test"]["image_classes"] == {"a": 6, "b": 3}
    with pytest.raises(ProjectError, match="อยู่แล้ว"):
        make_class_split(p, "s1")
    _, l1 = p.read_split("s1")
    _tree(src, {"a": 60})                             # 20 new images in class a (names a_40..a_59)
    (src / "b" / "b_1.png").unlink()                   # and one removed
    p.scan()
    make_class_split(p, "s2", (70, 15, 15), seed=3, base="s1")
    _, l2 = p.read_split("s2")
    for s in ("train", "val", "test"):
        assert set(l1[s]) - {"b/b_1.png"} <= set(l2[s])    # old images keep their subset
    assert sum(len(v) for v in l2.values()) == 79
    rep = make_class_split(p, "s3", (70, 15, 15), seed=3)
    assert rep["subsets"]["test"]["image_classes"]["a"] == 9


def test_bad_images_are_excluded(tmp_path):
    src = _tree(tmp_path / "img", {"a": 10, "b": 10})
    (src / "a" / "broken.jpg").write_bytes(b"not an image")
    p = ClassFolderProject.create(tmp_path / "proj", src)
    scan = p.scan()
    bad = check_images(p.source_root, [r for c in p.classes for r in scan.files[c]])
    assert list(bad) == ["a/broken.jpg"]
    p.save_bad_images(bad)
    assert any(i.code == "BAD_IMAGES" for i in find_issues(scan, bad))
    make_class_split(p, "s1")
    _, lists = p.read_split("s1")
    assert "a/broken.jpg" not in {r for v in lists.values() for r in v}


def test_trainer_items_fingerprint_and_missing_files(tmp_path):
    src = make_synthetic_class_folders(tmp_path / "img", per_class=10, size=32)
    p = ClassFolderProject.create(tmp_path / "proj", src)
    p.scan()
    make_class_split(p, "s1")
    project = open_project(p.root)
    items, classes = classify_items(project, "s1")
    assert classes == ["circle", "square", "triangle"] == split_classes(project, "s1")
    assert sum(len(v) for v in items.values()) == 30
    path, label = items["train"][0]
    assert path.startswith(str(src)) and classes[label] in path
    fp1, shas = fingerprint(project, "s1")
    assert fp1 == fingerprint(project, "s1")[0] and set(shas) == {"train", "val", "test"}
    (src / "circle" / "circle_0000.png").unlink()
    with pytest.raises(DataError, match="IMAGES_MISSING"):
        classify_items(project, "s1")
    with pytest.raises(DataError):
        open_project(tmp_path / "nothing")


def test_augmentation_is_deterministic_and_bounded(tmp_path):
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (60, 80, 3), dtype=np.uint8))
    everything = {k: 1.0 for k in PRESETS["none"]} | {"crop_scale": 0.3, "rotate": 45, "hue": 0.5, "noise": 0.3}
    a = augment_image(img, 40, np.random.default_rng(7), everything)
    b = augment_image(img, 40, np.random.default_rng(7), everything)
    assert a.shape == (40, 40, 3) and a.dtype == np.float32 and np.array_equal(a, b)
    assert 0.0 <= a.min() and a.max() <= 1.0
    assert not is_active(PRESETS["none"]) and is_active(PRESETS["light"])
    for name in PRESETS:
        cfg = AugmentConfig.from_preset(name)
        assert cfg.preset == name
        augment_image(img, 32, np.random.default_rng(1), cfg.model_dump())
    path = tmp_path / "x.png"
    img.save(path)
    shots = preview(str(path), 32, everything, n=4)
    assert len(shots) == 4 and shots[0].dtype == np.uint8


def test_config_rejects_legacy_or_bad_augment():
    base = {"task": "classify", "split": "s", "model": {"arch": "resnet18"}}
    assert TrainConfig.model_validate(base).augment.preset == "light"
    with pytest.raises(ValueError):
        TrainConfig.model_validate({**base, "augment": {"hflip": 2}})
    with pytest.raises(ValueError):
        TrainConfig.model_validate({**base, "data": {"augment": "light"}})
