import json
from collections import Counter

import pytest

from aitawan_dataset.format import Annotation
from aitawan_dataset.importers.common import make_object
from aitawan_dataset.split import SUBSETS, SplitConfig, SplitError, list_sha256, make_split, normalize_ratios
from tests.conftest import make_image


def by_subset(result):
    out = {s: [] for s in SUBSETS}
    for k, s in result.assignment.items():
        out[s].append(k)
    return out


def rare_objects(i):
    """class 'rare' on every 10th image, 'common' elsewhere, some backgrounds."""
    if i % 10 == 0:
        return [make_object("rare", bbox=(0.5, 0.5, 0.2, 0.2))]
    if i % 7 == 0:
        return []
    return [make_object("common", bbox=(0.5, 0.5, 0.2, 0.2))]


def test_normalize_ratios():
    assert normalize_ratios([0.8, 0.2]) == (0.8, 0.2, 0.0)
    assert normalize_ratios([7, 2, 1]) == pytest.approx((0.7, 0.2, 0.1))
    for bad in ([0, 1, 0], [1], [-1, 1, 1], [0, 0, 0]):
        with pytest.raises(SplitError):
            normalize_ratios(bad)


def test_files_and_ratios(make_project):
    project = make_project(100, classes=("common", "rare"), objects_fn=rare_objects)
    res = make_split(project, SplitConfig(name="split_v1", ratios=(0.7, 0.2, 0.1)))
    d = project.splits_dir / "split_v1"
    for f in ("train.txt", "val.txt", "test.txt", "split.json", "report.json"):
        assert (d / f).is_file()
    assert res.counts == {"train": 70, "val": 20, "test": 10}
    meta = json.loads((d / "split.json").read_text(encoding="utf-8"))
    lines = (d / "test.txt").read_text(encoding="utf-8").splitlines()
    assert meta["sha256"]["test"] == list_sha256(lines)
    assert all(ln.startswith("labels/") and ln.endswith(".json") for ln in lines)
    assert all((project.dataset_dir / ln).is_file() for ln in lines)
    # stratified: the 10 'rare' images are distributed 7/2/1
    rare = Counter(s for k, s in res.assignment.items() if int(k[-9:-5]) % 10 == 0)
    assert rare == {"train": 7, "val": 2, "test": 1}
    report = json.loads((d / "report.json").read_text(encoding="utf-8"))
    assert report["subsets"]["test"]["classes"]["rare"]["objects"] == 1


def test_deterministic_and_seed(make_project):
    project = make_project(60, classes=("common", "rare"), objects_fn=rare_objects)
    a = make_split(project, SplitConfig(name="a", seed=1)).assignment
    b = make_split(project, SplitConfig(name="b", seed=1)).assignment
    c = make_split(project, SplitConfig(name="c", seed=2)).assignment
    assert a == b
    assert a != c


def test_two_way_and_train_only(make_project):
    project = make_project(20)
    res = make_split(project, SplitConfig(name="tv", ratios=(0.8, 0.2)))
    assert res.counts["test"] == 0
    assert not (project.splits_dir / "tv" / "test.txt").exists()
    res = make_split(project, SplitConfig(name="all", ratios=(1, 0, 0)))
    assert res.counts == {"train": 20, "val": 0, "test": 0}


def test_groups_never_cross_subsets(make_project):
    project = make_project(40, group_fn=lambda i: f"batch{i // 4}")
    res = make_split(project, SplitConfig(name="g", group_by="group"))
    subsets_per_group = {}
    for k, s in res.assignment.items():
        g = project.load_annotation(k[len("labels/"):-len(".json")] + ".png").group
        subsets_per_group.setdefault(g, set()).add(s)
    assert all(len(v) == 1 for v in subsets_per_group.values())
    assert res.split_json["counts"]["train"]["groups"] + res.split_json["counts"]["val"]["groups"] \
        + res.split_json["counts"]["test"]["groups"] == 10


def test_group_by_regex(make_project):
    project = make_project(20)
    res = make_split(project, SplitConfig(name="r", group_by=r"regex:^(cam\d)/"))
    assert len(set(res.assignment.values())) <= 2           # only 2 groups: cam0, cam1
    with pytest.raises(SplitError):
        make_split(project, SplitConfig(name="bad", group_by="regex:("))
    with pytest.raises(SplitError):
        make_split(project, SplitConfig(name="bad", group_by="folder"))


def test_merge_near_duplicates(make_project):
    project = make_project(20)
    src = project.image_path("cam0/img_0000.png")
    for n in range(5):  # 5 exact visual copies of one image
        rel = f"dup/d{n}.png"
        project.image_path(rel).parent.mkdir(parents=True, exist_ok=True)
        project.image_path(rel).write_bytes(src.read_bytes())
        project.save_annotation(Annotation(image=rel, width=64, height=48,
                                           objects=[make_object("a", bbox=(0.5, 0.5, 0.2, 0.2))]))
    res = make_split(project, SplitConfig(name="nd", merge_near_duplicates=2))
    dup_subsets = {s for k, s in res.assignment.items() if k.startswith("labels/dup/") or k.endswith("img_0000.json")}
    assert len(dup_subsets) == 1
    assert any("near-duplicate" in w for w in res.warnings)


def test_hash_method_is_stable_when_adding_images(make_project):
    project = make_project(50)
    first = make_split(project, SplitConfig(name="h1", method="hash", seed=3)).assignment
    for i in range(50, 80):
        rel = f"new/img_{i}.png"
        make_image(project.image_path(rel), seed=i)
        project.save_annotation(Annotation(image=rel, width=64, height=48))
    second = make_split(project, SplitConfig(name="h2", method="hash", seed=3)).assignment
    assert all(second[k] == s for k, s in first.items())


def test_base_keeps_assignments_and_locks_test(make_project):
    project = make_project(50)
    v1 = make_split(project, SplitConfig(name="v1")).assignment
    for i in range(50, 70):
        rel = f"new/img_{i}.png"
        make_image(project.image_path(rel), seed=i)
        project.save_annotation(Annotation(image=rel, width=64, height=48,
                                           objects=[make_object("a", bbox=(0.5, 0.5, 0.2, 0.2))]))
    res = make_split(project, SplitConfig(name="v2", base=project.splits_dir / "v1"))
    assert all(res.assignment[k] == s for k, s in v1.items())
    new_subsets = {s for k, s in res.assignment.items() if k.startswith("labels/new/")}
    assert "test" not in new_subsets                     # test locked
    assert res.split_json["test_locked"] and not res.split_json["test_changed"]
    res = make_split(project, SplitConfig(name="v3", base=project.splits_dir / "v1", allow_test_change=True,
                                          ratios=(0.2, 0.2, 0.6)))
    assert "test" in {s for k, s in res.assignment.items() if k.startswith("labels/new/")}
    assert res.split_json["test_changed"]


def test_reuse_test(make_project):
    project = make_project(40)
    v1 = by_subset(make_split(project, SplitConfig(name="v1")))
    res = make_split(project, SplitConfig(name="v2", reuse_test=project.splits_dir / "v1", seed=99))
    assert sorted(by_subset(res)["test"]) == sorted(v1["test"])
    # a test image disappears -> refused unless allowed
    gone = v1["test"][0]
    (project.dataset_dir / gone).unlink()
    with pytest.raises(SplitError, match="allow-test-change"):
        make_split(project, SplitConfig(name="v3", reuse_test=project.splits_dir / "v1"))
    res = make_split(project, SplitConfig(name="v3", reuse_test=project.splits_dir / "v1", allow_test_change=True))
    assert gone not in res.assignment


def test_group_joining_test_group_needs_permission(make_project):
    project = make_project(30, group_fn=lambda i: f"g{i // 3}")
    v1 = by_subset(make_split(project, SplitConfig(name="v1", group_by="group")))
    test_group = project.load_annotation(v1["test"][0][len("labels/"):-5] + ".png").group
    make_image(project.image_path("late.png"), seed=5000)
    project.save_annotation(Annotation(image="late.png", width=64, height=48, group=test_group))
    with pytest.raises(SplitError, match="test set would change"):
        make_split(project, SplitConfig(name="v2", group_by="group", base=project.splits_dir / "v1"))


def test_overwrite_rules(make_project):
    project = make_project(20)
    make_split(project, SplitConfig(name="s"))
    with pytest.raises(SplitError, match="already exists"):
        make_split(project, SplitConfig(name="s"))
    make_split(project, SplitConfig(name="s", force=True))           # same seed -> same test -> fine
    with pytest.raises(SplitError, match="test set would change"):
        make_split(project, SplitConfig(name="s", force=True, seed=7))
    make_split(project, SplitConfig(name="s", force=True, seed=7, allow_test_change=True))
    with pytest.raises(SplitError):
        make_split(project, SplitConfig(name="../evil"))


def test_warnings_min_per_class_and_unlabeled(make_project):
    project = make_project(20, classes=("common", "rare"),
                           objects_fn=lambda i: [make_object("rare" if i == 0 else "common", bbox=(0.5, 0.5, .2, .2))])
    make_image(project.image_path("nolabel.png"), seed=4242)
    res = make_split(project, SplitConfig(name="w", min_per_class=1))
    assert any("without a label" in w for w in res.warnings)
    assert any("'rare'" in w for w in res.warnings)
    assert "labels/nolabel.json" not in res.assignment


def test_classification_stratified(make_project):
    project = make_project(40, tasks=("classify",), classes=(), image_classes=("ok", "ng"),
                           objects_fn=lambda i: [])
    res = make_split(project, SplitConfig(name="c", ratios=(0.5, 0.5)))
    assert res.split_json["stratify_by"] == "image_classes"
    per = Counter((s, project.load_annotation(k[len("labels/"):-5] + ".png").classification[0])
                  for k, s in res.assignment.items())
    assert per[("train", "ok")] == per[("val", "ok")] == 10


def test_refuses_dataset_with_errors(make_project):
    project = make_project(5)
    project.label_path("cam0/img_0000.png").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="validate"):
        make_split(project, SplitConfig(name="x"))
