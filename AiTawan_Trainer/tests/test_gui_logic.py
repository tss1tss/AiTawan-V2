"""GUI logic without Qt / torch."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from aitawan_dataset.class_folders import make_class_split
from aitawan_trainer.gui import logic
from aitawan_trainer.protocol.config import TrainConfig
from tests.conftest import make_image

GUI_DIR = Path(__file__).resolve().parent.parent / "aitawan_trainer" / "gui"


def test_gui_package_never_imports_torch():
    for py in GUI_DIR.glob("*.py"):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for n in names:
                assert not n.startswith(("torch", "torchvision")), f"{py.name} imports {n}"
                assert "torch_backend" not in n and n not in ("aitawan_trainer.session",), f"{py.name} imports {n}"


@pytest.fixture
def folder_project(tmp_path):
    src = tmp_path / "images"
    for c in ("ok", "ng"):
        for i in range(12):
            make_image(src / c / f"{c}_{i}.png", seed=i + (100 if c == "ng" else 0))
    project = logic.create_project(logic.suggest_project_dir(src), src, "demo")
    project.scan()
    return project


def test_create_and_open_project_rules(tmp_path, folder_project):
    src = folder_project.source_root
    assert folder_project.root == (tmp_path / "images-aitawan").resolve()
    assert not list(folder_project.root.rglob("*.png"))            # images are never copied
    with pytest.raises(ValueError, match="อยู่แล้ว"):
        logic.create_project(folder_project.root, src)
    with pytest.raises(ValueError, match="ไม่ใช่โฟลเดอร์ภาพเดียวกัน"):
        logic.create_project(src, src)
    with pytest.raises(ValueError):
        logic.create_project("", src)
    assert logic.open_project(folder_project.root).classes == ["ng", "ok"]
    old = tmp_path / "old"
    (old / "dataset").mkdir(parents=True)
    (old / "dataset" / "dataset.json").write_text("{}")
    with pytest.raises(ValueError, match="แบบเก่า"):
        logic.open_project(old)
    with pytest.raises(ValueError, match="project.json"):
        logic.open_project(tmp_path)
    img = src / "ok" / "ok_3.png"
    assert logic.locate_image(folder_project, img) == ("ok", "ok/ok_3.png")
    assert logic.locate_image(folder_project, tmp_path / "x.png") is None


def test_split_summary_and_prepare_run(folder_project):
    make_class_split(folder_project, "split_v1", (60, 20, 20), seed=1)
    assert logic.list_splits(folder_project) == ["split_v1"]
    summ = logic.split_summary(folder_project, "split_v1")
    assert sum(v["images"] for v in summ["subsets"].values()) == 24
    assert set(summ["subsets"]["train"]["classes"]) == {"ok", "ng"}
    assert len(logic.split_images(folder_project, "split_v1", "train")) == summ["subsets"]["train"]["images"]
    cfg = logic.default_config("resnet18", "split_v1", augment="standard")
    assert cfg.augment.preset == "standard" and cfg.augment.rotate == 10
    run = logic.prepare_run(folder_project, cfg)
    assert run.load_run()["classes"] == ["ng", "ok"] and run.read_status()["state"] == "created"
    with pytest.raises(ValueError, match="split"):
        logic.prepare_run(folder_project, logic.default_config("resnet18", "nope"))


def test_ui_state_autosave_roundtrip(folder_project):
    assert logic.load_ui_state(folder_project) == {}
    values = {("batch", "size"): 8, ("augment", "rotate"): 15.0, ("not", "a field"): 1}
    logic.save_ui_state(folder_project, {"train_form": {"values": logic.form_to_json(values)}, "tab": 3})
    state = logic.load_ui_state(folder_project)
    assert state["tab"] == 3
    back = logic.form_from_json(state["train_form"]["values"])
    assert back == {("batch", "size"): 8, ("augment", "rotate"): 15.0}
    logic.ui_state_path(folder_project).write_text("{broken", encoding="utf-8")
    assert logic.load_ui_state(folder_project) == {}                 # damaged autosave never blocks opening


def test_hyperparameters_roundtrip_and_errors():
    cfg = logic.default_config("resnet18", "s1")
    for f in logic.HYPERPARAMETERS + logic.AUGMENT_FIELDS:      # every field exists in the config
        logic.get_path(cfg.to_json_dict(), f.path)
    for key, _ in logic.AUGMENT_PRESET_CHOICES[:-1]:
        assert logic.config_with(cfg, logic.augment_values(key)).augment.hflip == logic.augment_values(key)[
            ("augment", "hflip")]
    with pytest.raises(ValueError, match="เฉดสี"):
        logic.config_with(cfg, {("augment", "hue"): 0.9})
    new = logic.config_with(cfg, {("batch", "size"): 8, ("batch", "accumulate"): 4, ("optim", "lr"): 0.0005,
                                  ("precision",): "fp32"}, arch="efficientnet_b0")
    assert (new.batch.size, new.batch.effective, new.model.arch, new.precision) == (8, 32, "efficientnet_b0", "fp32")
    with pytest.raises(ValueError, match="Batch"):
        logic.config_with(cfg, {("batch", "size"): 0})
    with pytest.raises(ValueError, match="multiple of 16"):
        logic.config_with(cfg, {("input", "size"): 200}, arch="vit_b_16")
    ids = [a for a, _ in logic.model_choices()]
    assert "tinycnn" in ids and "vit_b_16" in ids and "yolov4" not in ids


def test_vram_advice():
    base = {"arch": "vit_b_16", "arch_name": "ViT-B/16", "batch": 64, "accumulate": 1, "input": 224,
            "precision": "fp32", "gpu": "GTX 1650", "total_mb": 4096, "free_mb": 3600, "budget_mb": 3420}
    bad = logic.vram_advice({**base, "ok": False, "code": "VRAM_NOT_ENOUGH", "max_batch": 8, "peak_mb": None})
    assert not bad.ok and bad.suggestion == {"batch": 8, "accumulate": 8}
    text = "\n".join(bad.lines)
    assert "fp16" in text and "ResNet-50" in text and "ปิดโปรแกรมอื่น" in text
    worst = logic.vram_advice({**base, "ok": False, "code": "VRAM_NOT_ENOUGH", "max_batch": None})
    assert worst.suggestion is None and "Batch = 1" in "\n".join(worst.lines)
    good = logic.vram_advice({**base, "ok": True, "code": "OK", "peak_mb": 3100, "usage": 0.9})
    assert good.ok and "เกือบเต็ม" in "\n".join(good.lines)
    assert not logic.vram_advice({"code": "NO_CUDA"}).ok
    assert logic.vram_advice({"code": "CPU"}).ok


def test_event_tail_and_descriptions(tmp_path):
    p = tmp_path / "log.jsonl"
    tail = logic.EventTail(p)
    assert tail.poll() == []
    p.write_text(json.dumps({"type": "run_start", "train_images": 8, "val_images": 2, "test_images": 2,
                             "steps_per_epoch": 1}) + "\n" + '{"type": "ev', encoding="utf-8")
    evs = tail.poll()
    assert [e["type"] for e in evs] == ["run_start"]
    with open(p, "a", encoding="utf-8") as f:
        f.write('al", "epoch": 1, "metric": "macro_f1", "primary": 0.5, "is_best": true}\n')
    evs = tail.poll()
    assert evs[0]["type"] == "eval" and "best" in logic.describe_event(evs[0])
    assert logic.describe_event({"type": "step"}) is None
    assert "VRAM" in logic.friendly_failure("GPU memory is not enough for batch 32 (VRAM_NOT_ENOUGH)")
    assert "สแกนใหม่" in logic.friendly_failure("IMAGES_MISSING: 3 image(s)")
    assert "ไฟล์ภาพเสีย" in logic.friendly_failure("IMAGE_UNREADABLE: cannot read image x")


def test_commands_and_cell_samples():
    prog, args = logic.trainer_command("start", "R")
    assert args[-3:] == ["aitawan_trainer", "start", "R"] and prog
    assert logic.process_environment()["PYTHONIOENCODING"] == "utf-8"
    report = {"extra": {"samples": [{"path": "a", "true": 0, "pred": 1, "conf": 0.9},
                                    {"path": "b", "true": 0, "pred": 0, "conf": 0.8}]}}
    assert [s["path"] for s in logic.cell_samples(report, 0, 1)] == ["a"]
    assert isinstance(TrainConfig, type)


def test_nan_advice_and_cloud_folder():
    from aitawan_dataset.class_folders import in_cloud_sync_folder

    adv = logic.vram_advice({"code": "NAN_LOSS", "arch": "resnet50", "arch_name": "ResNet-50", "precision": "fp16",
                             "gpu": "NVIDIA GeForce GTX 1650"})
    assert not adv.ok and adv.suggestion == {"precision": "fp32"} and "fp32" in "\n".join(adv.lines)
    assert "fp32" in logic.friendly_failure("loss became NaN/Inf again after a rollback (NAN_LOSS) - x")
    assert in_cloud_sync_folder(r"C:\Users\W\OneDrive\Documents\fruits")
    assert in_cloud_sync_folder("/home/u/OneDrive - Company/x")
    assert not in_cloud_sync_folder(r"D:\datasets\fruits")


def test_run_monitor_view(folder_project):
    make_class_split(folder_project, "split_v1", (60, 20, 20), seed=1)
    run = logic.prepare_run(folder_project, logic.default_config("resnet18", "split_v1"))
    evs = [{"t": "2026-09-30T09:00:00+07:00", "type": "run_start", "steps_per_epoch": 10, "train_images": 100,
            "val_images": 10, "test_images": 10},
           {"t": "2026-09-30T09:00:10+07:00", "type": "step", "epoch": 1, "step": 12, "lr": 0.001,
            "losses": {"loss": 0.8}, "epoch_avg": {"loss": 0.9}, "vram_mb": 900, "vram_peak_mb": 1000},
           {"t": "2026-09-30T09:00:20+07:00", "type": "step", "epoch": 1, "step": 15, "lr": 0.001,
            "losses": {"loss": 0.7}, "epoch_avg": {"loss": 0.85}, "vram_mb": 900, "vram_peak_mb": 1000},
           {"t": "2026-09-30T09:00:21+07:00", "type": "epoch_end", "epoch": 2, "step": 20,
            "train_losses": {"loss": 0.8}}]
    run.events.write_text("\n".join(json.dumps(e) for e in evs) + "\n", encoding="utf-8")
    m = logic.RunMonitor(run)
    lines, events = m.poll()
    assert len(events) == 4 and any("loss 0.8000" in ln for ln in lines) and any("จบ epoch 2" in ln for ln in lines)
    assert m.speed() == pytest.approx(3 * m.eff_batch / 10)
    v = m.view({"epoch": 1, "epochs": 30, "step": 15, "total_steps": 300, "elapsed_s": 75, "eta_seconds": 3600,
                "best": {"metric": "macro_f1", "value": 0.5, "epoch": 1}}, "running")
    assert v.headline == "กำลัง train · epoch 2 จาก 30" and v.epoch_pct == 50.0 and v.total_pct == 5.0
    assert v.tiles["loss"] == "0.7000" and v.tiles["loss_avg"] == "0.8500" and v.tiles["eta"] == "1 ชม. 00 นาที"
    assert "step 5 / 10" in v.epoch_text and v.state_text == "กำลัง train"
    prep = m.view({"state": "preparing", "phase": "สร้าง model"}, "preparing")
    assert "สร้าง model" in prep.headline and prep.epoch_pct is None
    assert m.view({"epochs": 30, "epoch": 30, "step": 300, "total_steps": 300}, "completed").total_pct == 100.0
