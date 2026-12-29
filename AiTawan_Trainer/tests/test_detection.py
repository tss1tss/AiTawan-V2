"""Object detection without torch: annotation format, project, split, import/export, editing model,
augmentation geometry, anchors and mAP."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image, ImageDraw

from aitawan_dataset.class_folders import ProjectError
from aitawan_dataset.detection import (
    AnnotationError,
    DetAnnotation,
    DetectProject,
    DetObject,
    export_coco,
    export_labels_coco,
    export_labels_file,
    export_yolo,
    find_detect_issues,
    format_annotation,
    import_coco,
    import_labels_file,
    import_yolo,
    make_detect_split,
    parse_annotation,
)
from aitawan_trainer.augment import DETECT_PRESETS
from aitawan_trainer.detection.anchors import default_anchors, kmeans_anchors
from aitawan_trainer.detection.augment import augment_sample, eval_sample, letterbox_params, unletterbox
from aitawan_trainer.detection.metrics import evaluate_detections, image_outcome
from aitawan_trainer.gui.annotate import AnnotationDoc
from aitawan_trainer.projects import detect_items, fingerprint, open_project
from aitawan_trainer.protocol.config import TrainConfig, preset
from aitawan_trainer.synthetic import make_synthetic_detect_project


def test_annotation_text_roundtrip_and_errors():
    ann = DetAnnotation(640, 480, [DetObject("box", "scratch", [(10.25, 20), (100, 80.5)]),
                                   DetObject("poly", "dent", [(1, 2), (30, 4), (15, 40)])])
    text = format_annotation(ann)
    assert text.splitlines()[0] == "# aitawan-det/1 640x480"
    assert "box scratch 10.25 20 100 80.5" in text
    back = parse_annotation(text)
    assert (back.width, back.height) == (640, 480) and back.objects == ann.objects
    assert parse_annotation("# aitawan-det/1 10x10\n").objects == []          # labelled, nothing to detect
    assert parse_annotation("box a 5 5 1 1\n").objects[0].points == [(1, 1), (5, 5)]   # corners normalised
    for bad in ("circle a 1 2 3 4", "box a 1 2 3", "box a 1 1 1 5", "poly a 1 1 2 2", "box a x 1 2 3"):
        with pytest.raises(AnnotationError):
            parse_annotation(bad)
    assert DetObject("box", "a", [(0, 0), (2, 3)]).polygon() == [(0, 0), (2, 0), (2, 3), (0, 3)]


@pytest.fixture
def det_project(tmp_path):
    return make_synthetic_detect_project(tmp_path / "d", images=40, size=128)


def test_project_classes_split_items_fingerprint(tmp_path, det_project):
    p = det_project
    assert DetectProject.is_project(p.root) and isinstance(open_project(p.root), DetectProject)
    assert p.classes == ["circle", "square", "triangle"]
    assert not list(p.root.rglob("*.png"))                     # images stay in the user's folder
    st = p.statistics()
    assert st["annotated"] == 40 and sum(st["objects"].values()) > 40
    assert not [i for i in find_detect_issues(p, p.load_index(), st) if i.blocking]
    meta, lists = p.read_split("split_v1")
    assert sum(len(v) for v in lists.values()) == 40 and meta["classes"] == p.classes
    for s in ("train", "val", "test"):                       # every class in every subset
        assert all(p.split_summary("split_v1")["subsets"][s]["classes"][c] > 0 for c in p.classes)
    items, classes = detect_items(p, "split_v1")
    path, objs = items["train"][0]
    assert classes == p.classes and objs and len(objs[0][0]) >= 3
    fp1 = fingerprint(p, "split_v1")[0]
    rel = lists["train"][0]
    ann = p.load_annotation(rel)
    ann.objects = ann.objects[:-1] or ann.objects
    ann.objects[0] = DetObject("box", "square", [(1, 1), (20, 20)])
    p.save_annotation(rel, ann)
    assert fingerprint(p, "split_v1")[0] != fp1               # labels changed -> resume is refused
    with pytest.raises(ProjectError, match="อยู่แล้ว"):
        make_detect_split(p, "split_v1")
    # continue from the earlier split: old images keep their subset
    make_detect_split(p, "split_v2", base="split_v1")
    _, l2 = p.read_split("split_v2")
    assert all(set(lists[s]) <= set(l2[s]) for s in lists)


def test_class_rename_delete_and_unknown_class(det_project):
    p = det_project
    n = p.rename_class("square", "box_shape")
    assert n > 0 and p.classes == ["circle", "box_shape", "triangle"]
    assert "box_shape" in p.statistics()["objects"]
    with pytest.raises(ProjectError, match="ถูกใช้"):
        p.delete_class("circle")
    p.add_class("unused")
    p.delete_class("unused")
    with pytest.raises(ProjectError, match="ช่องว่าง"):
        p.add_class("two words")
    rel = p.annotated()[0]
    p.save_annotation(rel, DetAnnotation(128, 128, [DetObject("box", "ghost", [(1, 1), (9, 9)])]))
    issues = find_detect_issues(p, p.load_index(), p.statistics())
    assert any(i.code == "UNKNOWN_CLASS" and i.blocking for i in issues)
    with pytest.raises(ProjectError, match="ไม่อยู่ในรายชื่อ"):
        make_detect_split(p, "split_x")


def test_yolo_and_coco_export_import(tmp_path, det_project):
    p = det_project
    assert export_yolo(p, tmp_path / "yolo") == 40
    first = sorted((tmp_path / "yolo" / "labels").rglob("*.txt"))[0].read_text().split()
    assert len(first) % 5 == 0 and 0 <= float(first[1]) <= 1
    q = DetectProject.create(tmp_path / "q", p.source_root)
    q.scan()
    res = import_yolo(q, tmp_path / "yolo" / "labels", p.classes)
    assert res["imported"] == 40 and not res["errors"] and q.classes == p.classes
    a = p.load_annotation(p.annotated()[0])
    b = q.load_annotation(q.annotated()[0])
    assert [o.cls for o in a.objects] == [o.cls for o in b.objects]
    assert np.allclose([o.bbox() for o in a.objects], [o.bbox() for o in b.objects], atol=0.01)
    assert export_coco(p, tmp_path / "coco.json") == 40
    coco = json.loads((tmp_path / "coco.json").read_text())
    assert len(coco["categories"]) == 3 and any("segmentation" in x for x in coco["annotations"])


def _objects(project, rel):
    return [(o.kind, o.cls, [tuple(round(v, 2) for v in pt) for pt in o.points])
            for o in project.load_annotation(rel).objects]


def test_single_file_labels_roundtrip(tmp_path, det_project):
    p = det_project
    rels = p.annotated()
    a = p.load_annotation(rels[0])
    a.objects.append(DetObject("poly", "circle", [(1.5, 2), (30, 2), (15.25, 40)]))
    p.save_annotation(rels[0], a)
    p.save_annotation(rels[1], DetAnnotation(128, 128, []))                 # labelled, nothing to find
    p.annotation_path(rels[2]).write_text("box circle 1 2\n", encoding="utf-8")   # unreadable file
    out = tmp_path / "all_labels.txt"
    r = export_labels_file(p, out)
    assert r["images"] == 39 and len(r["errors"]) == 1 and rels[2] in r["errors"][0]
    text = out.read_text(encoding="utf-8")
    assert text.startswith("# aitawan-labels/1") and "classes circle square triangle" in text
    assert f"image 128x128 {rels[1]}\nimage" in text or text.rstrip().endswith(f"image 128x128 {rels[1]}")

    q = DetectProject.create(tmp_path / "q", p.source_root)
    q.scan()
    res = import_labels_file(q, out)
    assert res["imported"] == 39 and not res["errors"] and not res["not_found"]
    assert q.classes == p.classes
    assert _objects(q, rels[0]) == _objects(p, rels[0]) and ("poly", "circle") in [o[:2] for o in _objects(q, rels[0])]
    assert q.has_annotation(rels[1]) and q.load_annotation(rels[1]).objects == []
    assert not q.has_annotation(rels[2])

    # existing labels are kept unless overwrite; broken lines drop only their image; unknown images reported
    edited = text.replace(f"image 128x128 {rels[3]}\n", f"image 128x128 {rels[3]}\nbox circle 5 5 x 9\n")
    edited = edited.replace(f"image 128x128 {rels[4]}\n", f"image 64x64 {rels[4]}\n")
    edited += "image 10x10 nowhere/x.png\nbox new_class 1 1 5 5\n"
    out.write_text(edited, encoding="utf-8")
    z = DetectProject.create(tmp_path / "z", p.source_root)
    z.scan()
    res = import_labels_file(z, out)
    assert res["not_found"] == ["nowhere/x.png"] and "new_class" in res["classes_added"]
    assert not z.has_annotation(rels[3]) and not z.has_annotation(rels[4])
    assert any("x" in e and rels[3] in e for e in res["errors"]) and any("ขนาดภาพจริง" in e for e in res["errors"])
    assert res["imported"] == 37
    again = import_labels_file(z, out)
    assert again["imported"] == 0 and again["skipped_existing"] == 37


def test_single_file_coco_roundtrip(tmp_path, det_project):
    p = det_project
    rels = p.annotated()
    a = p.load_annotation(rels[0])
    a.objects.append(DetObject("poly", "square", [(1, 1), (20, 1), (20, 30), (2, 25)]))
    p.save_annotation(rels[0], a)
    p.save_annotation(rels[1], DetAnnotation(128, 128, []))
    out = tmp_path / "coco.json"
    r = export_labels_coco(p, out)
    assert r["images"] == 40 and not r["errors"]
    q = DetectProject.create(tmp_path / "q", p.source_root)
    q.scan()
    res = import_coco(q, out)
    assert res["imported"] == 40 and not res["errors"]
    assert _objects(q, rels[0]) == _objects(p, rels[0])
    assert q.load_annotation(rels[1]).objects == []

    data = json.loads(out.read_text(encoding="utf-8"))
    iid = next(i["id"] for i in data["images"] if i["file_name"] == rels[0])
    first = next(x for x in data["annotations"] if x["image_id"] == iid)
    first["segmentation"] = [[1, 1, 5, 1, 5, 5], [8, 8, 9, 8, 9, 9]]     # 2 parts -> its box
    data["categories"][0]["name"] = "big circle"
    other = next(i["id"] for i in data["images"] if i["file_name"] == rels[5])
    data["annotations"].append({"id": 999, "image_id": other, "category_id": 77, "bbox": [1, 1, 2, 2]})
    out.write_text(json.dumps(data), encoding="utf-8")
    z = DetectProject.create(tmp_path / "z", p.source_root)
    z.scan()
    res = import_coco(z, out)
    assert "big_circle" in z.classes and res["imported"] == 39
    assert not z.has_annotation(rels[5]) and any("77" in e for e in res["errors"])
    kinds = [o.kind for o in z.load_annotation(rels[0]).objects]
    assert kinds.count("poly") == 1 and len(kinds) == len(p.load_annotation(rels[0]).objects)


def test_annotation_doc_editing_and_undo():
    doc = AnnotationDoc(100, 80)
    assert not doc.labelled
    assert doc.add_box("a", 10, 10, 11, 11) is None                  # a click is not a box
    i = doc.add_box("a", 50, 40, 10, 10)
    assert doc.objects[i].points == [(10, 10), (50, 40)] and doc.labelled and doc.dirty
    j = doc.add_polygon("b", [(60, 10), (90, 10), (90, 10.2), (75, 50)])
    assert len(doc.objects[j].points) == 3                          # duplicate point dropped
    h = doc.hit(75, 25, 2)
    assert h.index == j and h.part == "inside"
    doc.selected = i
    assert doc.hit(50, 40, 2).part == "handle"
    doc.change()
    doc.move_handle(i, 4, 200, 200)                                  # clamped to the image
    assert doc.objects[i].bbox() == (10, 10, 100, 80)
    doc.change()
    orig = doc.objects[i].copy()
    doc.move_object(i, orig, -50, 0)                                 # cannot leave the image
    assert doc.objects[i].bbox()[0] == 0
    doc.selected = j
    assert doc.hit(75, 50, 2).part == "vertex"
    v = doc.insert_vertex(j, 0, 75, 10)
    assert len(doc.objects[j].points) == 4 and v == 1
    assert doc.delete_vertex(j, 1) and not doc.delete_vertex(j, 0)  # a triangle keeps 3 points
    doc.set_class(j, "a")
    assert doc.undo() and doc.objects[j].cls == "b"
    assert doc.redo() and doc.objects[j].cls == "a"
    doc.mark_empty()
    assert doc.labelled and not doc.objects
    doc.undo()
    assert len(doc.objects) == 2
    doc.mark_unlabelled()
    assert not doc.labelled and doc.to_annotation().objects == []


def _shape_image(i: int):
    img = Image.new("RGB", (200, 120), (0, 0, 0))
    ImageDraw.Draw(img).rectangle([20 + i, 30, 60 + i, 70], fill=(255, 0, 0))
    return img, [(np.array([[20 + i, 30], [60 + i, 30], [60 + i, 70], [20 + i, 70]], float), 0)]


def test_augmentation_keeps_boxes_on_the_object():
    cfg = dict(DETECT_PRESETS["strong"], brightness=0.0, contrast=0.0, saturation=0.0, hue=0.0, noise=0.0,
               blur=0.0, rotate=0.0)
    total = inside = 0
    for seed in range(40):
        arr, boxes, labels = augment_sample(_shape_image, seed % 5, 5, 160, np.random.default_rng(seed), cfg)
        assert arr.shape == (160, 160, 3) and len(boxes) == len(labels)
        for x1, y1, x2, y2 in boxes:
            crop = arr[int(y1) + 1:int(y2) - 1, int(x1) + 1:int(x2) - 1]
            total += 1
            inside += crop.size and (crop[..., 0] > 0.6).mean() > 0.9
    assert total > 40 and inside == total
    # rotation: the box of the rotated outline still covers the object
    arr, boxes, _ = augment_sample(_shape_image, 0, 1, 160, np.random.default_rng(1), {**cfg, "rotate": 45.0,
                                                                                       "mosaic": 0.0})
    red = arr[..., 0] > 0.6
    ys, xs = np.nonzero(red)
    x1, y1, x2, y2 = boxes[0]
    assert xs.min() >= x1 - 2 and xs.max() <= x2 + 2 and ys.min() >= y1 - 2 and ys.max() <= y2 + 2
    a1 = augment_sample(_shape_image, 2, 5, 128, np.random.default_rng(7), DETECT_PRESETS["strong"])
    a2 = augment_sample(_shape_image, 2, 5, 128, np.random.default_rng(7), DETECT_PRESETS["strong"])
    assert np.array_equal(a1[0], a2[0]) and np.array_equal(a1[1], a2[1])         # deterministic


def test_letterbox_roundtrip():
    img, objs = _shape_image(0)
    arr, boxes, labels, (r, px, py) = eval_sample(img, objs, 160)
    assert letterbox_params(200, 120, 160) == (0.8, 160, 96, 0, 32)
    assert np.allclose(boxes, [[16, 56, 48, 88]]) and labels.tolist() == [0]
    assert np.allclose(unletterbox(boxes, r, px, py, 200, 120), [[20, 30, 60, 70]])


def test_anchors_kmeans():
    rng = np.random.default_rng(0)
    wh = np.concatenate([rng.normal(20, 2, (100, 2)), rng.normal(80, 5, (100, 2)), rng.normal(200, 10, (100, 2))])
    anchors, fit = kmeans_anchors(wh, 6, 416)
    assert len(anchors) == 6 and fit > 0.8
    assert anchors == sorted(anchors, key=lambda a: a[0] * a[1])
    few, _ = kmeans_anchors(wh[:3], 9, 832)
    assert few == default_anchors(9, 832) and few[0] == (20.0, 26.0)


def test_map_and_outcomes():
    gts = [{"boxes": [[0, 0, 10, 10], [20, 20, 30, 30]], "labels": [0, 1]},
           {"boxes": np.zeros((0, 4)), "labels": []}]
    perfect = [{"boxes": [[0, 0, 10, 10], [20, 20, 30, 30]], "scores": [0.9, 0.8], "labels": [0, 1]},
               {"boxes": np.zeros((0, 4)), "scores": [], "labels": []}]
    m = evaluate_detections(perfect, gts, ["a", "b"])
    assert m["map50"] == 1.0 and m["map50_95"] == 1.0 and m["precision"] == 1.0 and m["recall"] == 1.0
    shifted = [{"boxes": [[0, 0, 10, 10], [1, 1, 11, 11]], "scores": [0.9, 0.95], "labels": [0, 0]},
               {"boxes": [[5, 5, 9, 9]], "scores": [0.99], "labels": [1]}]
    m = evaluate_detections(shifted, gts, ["a", "b"])
    assert m["per_class"]["a"]["ap50"] == 1.0 and m["per_class"]["a"]["ap50_95"] == 0.7
    assert m["per_class"]["b"]["ap50"] == 0.0 and m["map50"] == 0.5
    assert image_outcome(shifted[0], gts[0], 0.5) == {"tp": 1, "fp": 1, "fn": 1}
    assert image_outcome(shifted[1], gts[1], 0.5) == {"tp": 0, "fp": 1, "fn": 0}


def test_detection_config_presets():
    cfg = preset("detect", "yolov4-tiny", "balanced", "s")
    assert cfg.eval.metric == "map50" and cfg.input.size == 416 and cfg.augment.mosaic == 0.5
    with pytest.raises(ValueError, match="multiple of 32"):
        TrainConfig.model_validate({**cfg.to_json_dict(), "input": {"size": 400}})
    with pytest.raises(ValueError, match="does not fit"):
        TrainConfig.model_validate({**cfg.to_json_dict(), "eval": {"metric": "accuracy"}})
    ssd = preset("detect", "ssdlite320_mobilenet_v3", "fast", "s")
    assert ssd.input.size == 320
    with pytest.raises(ValueError, match="input size 320"):
        TrainConfig.model_validate({**ssd.to_json_dict(), "input": {"size": 416}})
