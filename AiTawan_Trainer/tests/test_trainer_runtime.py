"""Trainer runtime pieces that do not need PyTorch: synthetic project, data items, guards, CLI."""

from __future__ import annotations

import json
import os

import pytest

from aitawan_dataset.format import Annotation
from aitawan_dataset.validate import validate_project
from aitawan_trainer.cli import main
from aitawan_trainer.data_items import DataError, load_classify_items
from aitawan_trainer.protocol.fingerprint import dataset_fingerprint
from aitawan_trainer.runtime_guards import GpuBusy, GpuLock
from aitawan_trainer.synthetic import SHAPES, make_synthetic_project


def test_synthetic_project_is_valid(tmp_path):
    project = make_synthetic_project(tmp_path / "p", per_class=12, size=32)
    assert validate_project(project, check_duplicates=False).ok
    items, classes = load_classify_items(project, "split_v1")
    assert classes == list(SHAPES)
    assert sum(len(v) for v in items.values()) == 36 and len(items["test"]) > 0
    fp1, shas = dataset_fingerprint(project, "split_v1")
    assert set(shas) == {"train", "val", "test"}
    rel = items["train"][0][0]
    ann_path = project.label_path(os.path.relpath(rel, project.images_dir).replace(os.sep, "/"))
    data = json.loads(ann_path.read_text())
    data["tags"] = ["edited"]
    ann_path.write_text(json.dumps(data))
    assert dataset_fingerprint(project, "split_v1")[0] != fp1        # label edit changes the fingerprint


def test_classify_items_rejects_bad_labels(tmp_path):
    project = make_synthetic_project(tmp_path / "p", per_class=6, size=32)
    lists = (project.splits_dir / "split_v1" / "train.txt").read_text().split()
    rel = lists[0]
    ann = Annotation.model_validate_json((project.dataset_dir / rel).read_text())
    ann.classification = ["circle", "square"]
    project.save_annotation(ann)
    with pytest.raises(DataError, match="exactly one"):
        load_classify_items(project, "split_v1")
    with pytest.raises(DataError, match="not found"):
        load_classify_items(project, "nope")


def test_gpu_lock(tmp_path):
    lock_path = tmp_path / "gpu.lock"
    with GpuLock(lock_path, "run-a"):
        assert json.loads(lock_path.read_text())["run_id"] == "run-a"
        other = GpuLock(lock_path, "run-b")
        other.acquire()                          # same PID -> allowed (nested use in one process)
        other.held = False
    assert not lock_path.exists()
    lock_path.write_text(json.dumps({"pid": 999999999, "run_id": "dead"}))   # stale lock is taken over
    with GpuLock(lock_path, "run-c"):
        assert json.loads(lock_path.read_text())["run_id"] == "run-c"


def test_gpu_lock_busy(tmp_path, monkeypatch):
    lock_path = tmp_path / "gpu.lock"
    lock_path.write_text(json.dumps({"pid": 4242, "run_id": "busy"}))
    monkeypatch.setattr("aitawan_trainer.runtime_guards.pid_alive", lambda pid: True)
    with pytest.raises(GpuBusy, match="busy"):
        GpuLock(lock_path, "me").acquire()


def test_cli_numpy_selftest(capsys):
    assert main(["selftest", "--backend", "numpy"]) == 0
    out = capsys.readouterr().out
    assert "SELFTEST PASSED" in out and "identical weights" in out


def test_cli_control_and_runs(tmp_path, capsys):
    from aitawan_trainer.protocol.config import preset
    from aitawan_trainer.protocol.run import create_run

    project = make_synthetic_project(tmp_path / "p", per_class=6, size=32)
    run = create_run(project.root, preset("classify", "tinycnn", "fast", "split_v1"), dataset_fingerprint="x",
                     split_sha256={}, classes=list(SHAPES), run_id="r1")
    assert main(["stop", str(run.root)]) == 0
    assert json.loads(run.control_json.read_text())["command"] == "stop"
    assert main(["save-now", str(run.root)]) == 0
    assert json.loads(run.control_json.read_text())["command"] == "save_now"
    assert main(["runs", str(project.root)]) == 0
    assert "r1" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["resume", str(tmp_path)])
