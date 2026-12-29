import json

from aitawan_dataset.cli import main
from aitawan_dataset.format import Project
from tests.conftest import make_image


def test_end_to_end(tmp_path, capsys):
    src = tmp_path / "yolo"
    for i in range(30):
        make_image(src / "images" / f"{i:03d}.jpg", seed=i)
        if i % 5:
            (src / "labels").mkdir(parents=True, exist_ok=True)
            (src / "labels" / f"{i:03d}.txt").write_text(f"{i % 2} 0.5 0.5 0.3 0.3\n")
    proj = tmp_path / "proj"
    assert main(["import", "yolo-txt", str(src), str(proj), "--names", "scratch,dent"]) == 0
    assert main(["validate", str(proj), "--json", str(tmp_path / "v.json")]) == 0
    assert json.loads((tmp_path / "v.json").read_text(encoding="utf-8"))["ok"] is True
    assert main(["stats", str(proj / "dataset")]) == 0
    assert main(["split", str(proj), "--name", "split_v1", "--ratios", "0.7", "0.2", "0.1"]) == 0
    assert main(["split", str(proj), "--name", "split_v1"]) == 1          # exists
    assert main(["split", str(proj), "--name", "split_v2", "--reuse-test", "splits/split_v1"]) == 0
    assert main(["export", "coco", str(proj), str(tmp_path / "coco"), "--split", "split_v1"]) == 0
    assert {p.name for p in (tmp_path / "coco").iterdir()} == {"train.json", "val.json", "test.json"}
    assert main(["export", "yolo-txt", str(proj), str(tmp_path / "out"), "--split", "split_v1",
                 "--subsets", "train"]) == 0
    assert (tmp_path / "out" / "train.txt").is_file()
    out = capsys.readouterr().out
    assert "Result: OK" in out and "split_v1" in out


def test_init_and_add_negatives(tmp_path, capsys):
    proj = tmp_path / "p"
    assert main(["init", str(proj), "--task", "detect", "--classes", "a,b"]) == 0
    assert main(["init", str(proj)]) == 1
    project = Project(proj)
    make_image(project.image_path("empty/1.png"), seed=1)
    make_image(project.image_path("other/2.png"), seed=2)
    assert main(["validate", str(proj), "--strict"]) == 1                 # unlabeled -> warning -> strict fail
    assert main(["add-negatives", str(proj), "--pattern", "empty/*", "--dry-run"]) == 0
    assert not project.label_path("empty/1.png").exists()
    assert main(["add-negatives", str(proj), "--pattern", "empty/*"]) == 0
    assert project.load_annotation("empty/1.png").objects == []
    assert not project.label_path("other/2.png").exists()
    assert main(["init", str(tmp_path / "c"), "--task", "classify"]) == 1  # needs image classes


def test_validate_exit_code_on_errors(tmp_path):
    proj = tmp_path / "p"
    main(["init", str(proj), "--classes", "a"])
    Project(proj).labels_dir.mkdir(parents=True, exist_ok=True)
    (Project(proj).labels_dir / "x.json").write_text("{}", encoding="utf-8")
    assert main(["validate", str(proj)]) == 1
