import json

import pytest
from pydantic import ValidationError

from aitawan_dataset.format import Annotation, DatasetInfo, FormatError, ObjectAnn, Project, load_annotation


def test_annotation_example_from_design_doc(tmp_path):
    doc = {
        "image": "cam1/img_0001.jpg", "width": 1920, "height": 1080,
        "group": "cam1_2026-09-27_batch3", "tags": ["night"], "classification": ["ng"],
        "objects": [{"class": "scratch", "bbox": [0.512, 0.433, 0.12, 0.08],
                     "polygon": [[0.455, 0.401], [0.571, 0.398], [0.569, 0.470], [0.452, 0.468]],
                     "difficult": False}],
    }
    p = tmp_path / "a.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    ann = load_annotation(p)
    assert ann.objects[0].cls == "scratch"
    assert ann.to_dict()["objects"][0]["class"] == "scratch"
    assert "difficult" not in ann.to_dict()["objects"][0]  # default omitted
    assert Annotation.model_validate(ann.to_dict()) == ann


def test_bbox_from_polygon():
    o = ObjectAnn(**{"class": "x", "polygon": [(0.1, 0.2), (0.3, 0.2), (0.3, 0.6)]})
    cx, cy, w, h = o.effective_bbox()
    assert (round(cx, 6), round(cy, 6), round(w, 6), round(h, 6)) == (0.2, 0.4, 0.2, 0.4)


@pytest.mark.parametrize("obj", [
    {"class": "x"},                                        # no geometry
    {"class": "x", "bbox": [0.1, 0.2, 0.3]},               # 3 values
    {"class": "x", "polygon": [[0, 0], [1, 1]]},           # < 3 points
    {"class": "x", "bbox": [0.1, 0.2, 0.3, 0.4], "extra": 1},
])
def test_bad_objects(obj):
    with pytest.raises(ValidationError):
        ObjectAnn.model_validate(obj)


@pytest.mark.parametrize("image", ["/abs/a.jpg", "../a.jpg", "C:/a.jpg", ""])
def test_image_must_be_relative(image):
    with pytest.raises(ValidationError):
        Annotation(image=image, width=1, height=1)


def test_backslashes_normalised():
    assert Annotation(image="cam1\\a.jpg", width=1, height=1).image == "cam1/a.jpg"


def test_dataset_info_rules():
    with pytest.raises(ValidationError):
        DatasetInfo(name="x", tasks=["detect"], classes=["a", "a"])
    with pytest.raises(ValidationError):
        DatasetInfo(name="x", tasks=["classify"], classes=["a"])  # needs image_classes
    with pytest.raises(ValidationError):
        DatasetInfo(name="x", tasks=["detect"])  # needs classes
    info = DatasetInfo(name="x", tasks=["segment", "detect", "detect"], classes=["a"])
    assert info.tasks == ["detect", "segment"]


def test_project_locate_and_paths(tmp_path):
    p = Project(tmp_path / "p")
    p.create(DatasetInfo(name="p", tasks=["detect"], classes=["a"]))
    assert Project.locate(p.dataset_dir).root == p.root
    assert Project.locate(p.root).root == p.root
    assert p.label_path("cam1/x.jpg") == p.labels_dir / "cam1" / "x.json"
    assert p.mask_path("cam1/x.jpg") == p.masks_dir / "cam1" / "x.png"


def test_load_info_errors(tmp_path):
    p = Project(tmp_path / "p")
    with pytest.raises(FormatError):
        p.load_info()
    p.dataset_dir.mkdir(parents=True)
    p.info_path.write_text("{bad json", encoding="utf-8")
    with pytest.raises(FormatError, match="invalid JSON"):
        p.load_info()


def test_thai_class_names_roundtrip(tmp_path):
    p = Project(tmp_path / "p")
    p.create(DatasetInfo(name="ไลน์ 1", tasks=["detect"], classes=["รอยขีดข่วน"]))
    assert "รอยขีดข่วน" in p.info_path.read_text(encoding="utf-8")
    assert p.load_info().classes == ["รอยขีดข่วน"]
