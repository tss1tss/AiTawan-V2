import json
import shutil

import numpy as np
from PIL import Image

from aitawan_dataset.format import Annotation, DatasetInfo, Project
from aitawan_dataset.importers.common import make_object
from aitawan_dataset.validate import validate_project
from tests.conftest import make_image


def codes(report, severity=None):
    return {i.code for i in report.issues if severity is None or i.severity == severity}


def test_clean_dataset_is_ok(make_project):
    project = make_project(6)
    report = validate_project(project)
    assert report.ok, report.issues
    assert report.issues == []
    assert report.stats["objects"] == 6
    assert report.stats["classes"]["a"]["objects"] == 3


def test_missing_dataset_json(tmp_path):
    report = validate_project(Project(tmp_path / "nothing"))
    assert codes(report) == {"DATASET_JSON"}


def test_label_errors(make_project):
    project = make_project(4)
    lbl = project.label_path("cam0/img_0000.png")
    data = json.loads(lbl.read_text(encoding="utf-8"))
    data["width"] = 99
    data["objects"] = [{"class": "zzz", "bbox": [0.95, 0.5, 0.2, 0.2]}]
    lbl.write_text(json.dumps(data), encoding="utf-8")

    (project.labels_dir / "cam1" / "img_0001.json").write_text("{", encoding="utf-8")        # broken json
    orphan = Annotation(image="ghost.png", width=64, height=48)
    project.save_annotation(orphan)                                                          # no image
    moved = project.labels_dir / "cam1" / "moved.json"
    moved.write_text(json.dumps({"image": "cam0/img_0002.png", "width": 64, "height": 48}), encoding="utf-8")

    report = validate_project(project)
    assert not report.ok
    assert {"SIZE_MISMATCH", "UNKNOWN_CLASS", "BBOX_OUT_OF_IMAGE", "LABEL_FORMAT",
            "LABEL_WITHOUT_IMAGE", "LABEL_PATH_MISMATCH"} <= codes(report, "error")


def test_image_problems(make_project):
    project = make_project(3)
    (project.images_dir / "broken.png").write_bytes(b"not an image")
    make_image(project.image_path("cam0/img_0000.jpg"), seed=5)            # same stem as .png
    make_image(project.image_path("unlabeled.png"), seed=77)
    shutil.copy(project.image_path("cam1/img_0001.png"), project.image_path("copy.png"))
    report = validate_project(project)
    assert "IMAGE_UNREADABLE" in codes(report, "error")
    assert "DUPLICATE_STEM" in codes(report, "error")
    assert "IMAGE_WITHOUT_LABEL" in codes(report, "warning")
    assert "DUPLICATE_IMAGE" in codes(report, "warning")


def test_near_duplicate_and_tiny_bbox(make_project):
    project = make_project(2, objects_fn=lambda i: [make_object("a", bbox=(0.5, 0.5, 0.01, 0.5))])
    src = Image.open(project.image_path("cam0/img_0000.png"))
    arr = np.asarray(src).astype(np.int16)
    arr[0, 0] = (arr[0, 0] + 3) % 256                                       # tiny change, not identical
    Image.fromarray(arr.astype(np.uint8)).save(project.image_path("near.png"))
    project.save_annotation(Annotation(image="near.png", width=64, height=48))
    report = validate_project(project)
    assert "NEAR_DUPLICATE" in codes(report, "warning")
    assert "BBOX_TINY" in codes(report, "warning")
    assert report.ok


def test_task_specific_warnings(tmp_path):
    project = Project(tmp_path / "p")
    project.create(DatasetInfo(name="p", tasks=["classify", "segment"], classes=["a"], image_classes=["ok", "ng"]))
    make_image(project.image_path("x.png"), seed=1)
    project.save_annotation(Annotation(image="x.png", width=64, height=48,
                                       objects=[make_object("a", bbox=(0.5, 0.5, 0.2, 0.2))]))
    make_image(project.image_path("y.png"), seed=2)
    project.save_annotation(Annotation(image="y.png", width=64, height=48, classification=["maybe"]))
    report = validate_project(project)
    assert {"NO_CLASSIFICATION", "NO_POLYGON", "CLASS_UNUSED"} <= codes(report, "warning")
    assert "UNKNOWN_IMAGE_CLASS" in codes(report, "error")


def test_masks(tmp_path):
    project = Project(tmp_path / "p")
    project.create(DatasetInfo(name="p", tasks=["segment"], classes=["a", "b"], segmentation={"type": "mask"}))
    for name, seed in (("ok.png", 1), ("bad.png", 2), ("nomask.png", 3), ("rgb.png", 4)):
        make_image(project.image_path(name), seed=seed)
        project.save_annotation(Annotation(image=name, width=64, height=48,
                                           objects=[make_object("a", bbox=(0.5, 0.5, 0.2, 0.2))]))
    project.masks_dir.mkdir(parents=True)
    m = np.zeros((48, 64), np.uint8)
    m[0, 0], m[1, 1] = 2, 255
    Image.fromarray(m).save(project.mask_path("ok.png"))
    m[2, 2] = 7
    Image.fromarray(m).save(project.mask_path("bad.png"))
    Image.new("RGB", (64, 48)).save(project.mask_path("rgb.png"))
    report = validate_project(project)
    by_file = {(i.code, i.file) for i in report.issues}
    assert ("MASK_VALUE", "masks/bad.png") in by_file
    assert ("MASK_FORMAT", "masks/rgb.png") in by_file
    assert ("MASK_MISSING", "labels/nomask.json") in by_file
    assert not any(f == "masks/ok.png" for _, f in by_file)


def test_exif_rotation_warning(tmp_path):
    project = Project(tmp_path / "p")
    project.create(DatasetInfo(name="p", tasks=["detect"], classes=["a"]))
    img = Image.new("RGB", (64, 48), (10, 20, 30))
    exif = Image.Exif()
    exif[0x0112] = 6
    project.images_dir.mkdir(parents=True, exist_ok=True)
    img.save(project.image_path("r.jpg"), exif=exif)
    project.save_annotation(Annotation(image="r.jpg", width=64, height=48))
    report = validate_project(project, check_duplicates=False)
    assert "EXIF_ROTATION" in codes(report, "warning")
