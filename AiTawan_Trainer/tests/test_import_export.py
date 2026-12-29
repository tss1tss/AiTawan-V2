import base64
import json

import pytest

from aitawan_dataset.exporters import export_coco, export_yolo_txt
from aitawan_dataset.format import Project
from aitawan_dataset.importers import ImportError_, import_coco, import_folders, import_labelme, import_yolo_txt
from aitawan_dataset.validate import validate_project
from tests.conftest import make_image


def _labels(project):
    return {rel: project.load_annotation(rel) for rel in project.iter_images()
            if project.label_path(rel).is_file()}


def test_yolo_txt_ultralytics_layout(tmp_path):
    src = tmp_path / "src"
    make_image(src / "images" / "train" / "a.jpg", size=(100, 50), seed=1)
    make_image(src / "images" / "train" / "b.jpg", size=(100, 50), seed=2)
    make_image(src / "images" / "val" / "c.png", size=(100, 50), seed=3)
    (src / "labels" / "train").mkdir(parents=True)
    (src / "labels" / "val").mkdir(parents=True)
    (src / "labels" / "train" / "a.txt").write_text("0 0.5 0.5 0.2 0.4\n1 0.25 0.25 0.1 0.1\n\n")
    (src / "labels" / "val" / "c.txt").write_text(
        "1 0.1 0.1 0.3 0.1 0.3 0.4\n5 0.5 0.5 0.1 0.1\n0 0.5 0.5 0.1 0.1 0.9\n")  # seg, bad idx, 6 values
    (src / "classes.txt").write_text("cat\ndog\n")

    project = Project(tmp_path / "proj")
    res = import_yolo_txt(project, src)
    assert res.images == 3 and res.backgrounds == 1  # b.jpg has no .txt
    info = project.load_info()
    assert info.classes == ["cat", "dog"] and info.tasks == ["detect", "segment"]
    anns = _labels(project)
    assert set(anns) == {"train/a.jpg", "train/b.jpg", "val/c.png"}
    assert anns["train/a.jpg"].objects[0].bbox == (0.5, 0.5, 0.2, 0.4)
    poly = anns["val/c.png"].objects
    assert len(poly) == 1 and len(poly[0].polygon) == 3
    assert any("class index" in m for m in res.notes)
    assert any("neither bbox" in m for m in res.notes)
    assert validate_project(project).ok


def test_yolo_txt_darknet_layout_and_names(tmp_path):
    src = tmp_path / "src"
    make_image(src / "x.jpg", seed=1)
    (src / "x.txt").write_text("0 0.5 0.5 0.5 0.5\n")
    project = Project(tmp_path / "proj")
    with pytest.raises(ImportError_, match="class names"):
        import_yolo_txt(project, src)
    import_yolo_txt(project, src, names=["only"])
    assert project.load_annotation("x.jpg").objects[0].cls == "only"


def test_coco_import(tmp_path):
    src = tmp_path / "coco"
    make_image(src / "images" / "sub" / "a.jpg", size=(200, 100), seed=1)
    make_image(src / "images" / "b.jpg", size=(200, 100), seed=2)
    coco = {
        "images": [{"id": 1, "file_name": "sub/a.jpg", "width": 200, "height": 100},
                   {"id": 2, "file_name": "b.jpg", "width": 200, "height": 100},
                   {"id": 3, "file_name": "missing.jpg", "width": 200, "height": 100}],
        "categories": [{"id": 7, "name": "bolt"}, {"id": 3, "name": "nut"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 7, "bbox": [20, 10, 40, 20], "iscrowd": 0,
             "segmentation": [[20, 10, 60, 10, 60, 30, 20, 30], [0, 0, 2, 0, 2, 2]]},
            {"id": 2, "image_id": 1, "category_id": 3, "bbox": [100, 50, 50, 25], "iscrowd": 1,
             "segmentation": {"counts": "abc", "size": [100, 200]}},
        ],
    }
    (src / "instances.json").write_text(json.dumps(coco))
    project = Project(tmp_path / "proj")
    res = import_coco(project, src / "instances.json")
    assert res.images == 2 and res.skipped == 1
    info = project.load_info()
    assert info.classes == ["nut", "bolt"]  # ordered by category id
    a = project.load_annotation("sub/a.jpg")
    bolt, nut = a.objects
    assert bolt.bbox == pytest.approx((0.2, 0.2, 0.2, 0.2))
    assert len(bolt.polygon) == 4  # largest part kept
    assert nut.difficult and nut.polygon is None
    assert any("largest part" in m for m in res.notes) and any("RLE" in m for m in res.notes)
    assert project.load_annotation("b.jpg").objects == []
    assert validate_project(project).ok


def test_labelme_import(tmp_path):
    src = tmp_path / "lm"
    make_image(src / "cam1" / "a.jpg", size=(100, 100), seed=1)
    (src / "cam1" / "a.json").write_text(json.dumps({
        "imagePath": "a.jpg", "imageWidth": 100, "imageHeight": 100, "imageData": None,
        "shapes": [
            {"label": "scratch", "shape_type": "rectangle", "points": [[60, 40], [20, 10]]},
            {"label": "dent", "shape_type": "polygon", "points": [[10, 10], [50, 10], [30, 40]]},
            {"label": "dot", "shape_type": "circle", "points": [[5, 5], [8, 8]]},
        ]}))
    embedded = make_image(tmp_path / "tmp_b.png", size=(40, 30), seed=2)
    (src / "b.json").write_text(json.dumps({
        "imagePath": "gone/b.png", "imageWidth": 40, "imageHeight": 30,
        "imageData": base64.b64encode(embedded.read_bytes()).decode(), "shapes": []}))
    (src / "other.json").write_text(json.dumps({"not": "labelme"}))

    project = Project(tmp_path / "proj")
    res = import_labelme(project, src)
    assert res.images == 2
    a = project.load_annotation("cam1/a.jpg")
    assert a.objects[0].bbox == pytest.approx((0.4, 0.25, 0.4, 0.3))
    assert a.objects[1].polygon is not None
    assert any("circle" in m for m in res.notes)
    assert project.image_path("b.png").read_bytes() == embedded.read_bytes()
    assert project.load_info().tasks == ["detect", "segment"]
    assert validate_project(project).ok


def test_folders_import(tmp_path):
    src = tmp_path / "cls"
    make_image(src / "ok" / "1.png", seed=1)
    make_image(src / "ng" / "deep" / "2.png", seed=2)
    (src / "empty").mkdir()
    project = Project(tmp_path / "proj")
    res = import_folders(project, src)
    assert res.images == 2
    info = project.load_info()
    assert info.tasks == ["classify"] and info.image_classes == ["ng", "ok"]
    assert project.load_annotation("ng/deep/2.png").classification == ["ng"]
    assert validate_project(project).ok


def test_import_conflicts_and_prefix(tmp_path):
    src = tmp_path / "cls"
    make_image(src / "ok" / "1.png", seed=1)
    project = Project(tmp_path / "proj")
    import_folders(project, src)
    res = import_folders(project, src)
    assert res.images == 0 and res.skipped == 1
    make_image(src / "ok" / "1.png", seed=9)                         # different content, same name
    res = import_folders(project, src, prefix="batch2")
    assert res.images == 1
    assert project.label_path("batch2/ok/1.png").is_file()


def test_yolo_export_roundtrip(make_project, tmp_path):
    from aitawan_dataset.importers.common import make_object
    project = make_project(4, objects_fn=lambda i: [
        make_object("a", bbox=(0.5, 0.5, 0.2, 0.2)),
        make_object("b", polygon=[(0.1, 0.1), (0.3, 0.1), (0.2, 0.3)]),
    ])
    out = tmp_path / "yolo"
    summary = export_yolo_txt(project, out)
    assert summary["images"] == 4 and summary["objects"] == 8
    back = Project(tmp_path / "back")
    import_yolo_txt(back, out)
    for rel, ann in _labels(project).items():
        b = back.load_annotation(rel)
        assert [o.cls for o in b.objects] == ["a", "b"]
        assert b.objects[0].bbox == pytest.approx(ann.objects[0].bbox, abs=1e-6)
        assert b.objects[1].bbox == pytest.approx(ann.objects[1].effective_bbox(), abs=1e-6)

    seg = export_yolo_txt(project, tmp_path / "seg", task="segment", copy_images=False)
    assert seg["skipped_objects_without_polygon"] == 4
    assert not (tmp_path / "seg" / "images").exists()


def test_coco_export_roundtrip(make_project, tmp_path):
    from aitawan_dataset.importers.common import make_object
    project = make_project(3, objects_fn=lambda i: [
        make_object("b", polygon=[(0.1, 0.1), (0.5, 0.1), (0.5, 0.5), (0.1, 0.5)], difficult=True)])
    export_coco(project, tmp_path / "coco")
    data = json.loads((tmp_path / "coco" / "annotations.json").read_text(encoding="utf-8"))
    assert len(data["images"]) == 3 and data["annotations"][0]["area"] == pytest.approx(0.16 * 64 * 48, rel=1e-3)
    back = Project(tmp_path / "back")
    import_coco(back, tmp_path / "coco" / "annotations.json", images_dir=project.images_dir)
    for rel, ann in _labels(project).items():
        assert back.load_annotation(rel).objects[0].difficult
        got = [c for pt in back.load_annotation(rel).objects[0].polygon for c in pt]
        want = [c for pt in ann.objects[0].polygon for c in pt]   # flat: pytest.approx has no nested lists
        assert got == pytest.approx(want, abs=1e-3)
