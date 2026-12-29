"""Engine core without PyTorch: protocol files, sampler, schedule, checkpoints and the full TrainLoop on the
numpy reference backend (bit-exact resume, OOM fallback, NaN rollback, pause/stop, early stop, train more)."""

from __future__ import annotations

import json
import os
import pickle
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from aitawan_trainer.engine.checkpoint import CheckpointError, CheckpointStore, NoCheckpoint
from aitawan_trainer.engine.control import FileControl, NoControl, QueueControl, send_file_command
from aitawan_trainer.engine.loop import ResumeRefused, TrainLoop
from aitawan_trainer.engine.reference import ArrayData, NumpyStepper, make_blobs
from aitawan_trainer.engine.sampler import epoch_order, plan_steps, sample_rng, steps_per_epoch
from aitawan_trainer.engine.schedule import EarlyStopper, LRSchedule
from aitawan_trainer.metrics import classification_metrics, confusion_matrix
from aitawan_trainer.protocol.config import TrainConfig, preset, resume_differences
from aitawan_trainer.protocol.events import EventWriter, read_events
from aitawan_trainer.protocol.run import RunDir, create_run, effective_state, list_runs

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def pickle_save(obj, path):
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def pickle_load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


class FakeClock:
    def __init__(self, step: float = 1.0):
        self.t = 0.0
        self.step = step

    def __call__(self) -> float:
        self.t += self.step
        return self.t


def deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


BASE_CFG = {"task": "classify", "split": "s1", "model": {"arch": "tinycnn"}, "device": "cpu", "precision": "fp32",
            "batch": {"size": 32, "oom_fallback": True}, "optim": {"name": "sgd", "lr": 0.05}, "ema": {"enabled": True},
            "schedule": {"epochs": 4, "warmup_epochs": 0.5}, "checkpoint": {"every_minutes": 0},
            "early_stop": {"patience": 0}, "seed": 7}


def dataset(with_val=True, with_test=True):
    x, y = make_blobs(360, 3, 5, seed=1, spread=1.5)
    subsets = {"train": (x[:240], y[:240])}
    if with_val:
        subsets["val"] = (x[240:300], y[240:300])
    if with_test:
        subsets["test"] = (x[300:], y[300:])
    return subsets


class Harness:
    def __init__(self, tmp_path, cfg_over=None, *, fingerprint="fp1", subsets=None, run=None):
        self.cfg = TrainConfig.model_validate(deep_merge(BASE_CFG, cfg_over or {}))
        self.subsets = subsets or dataset()
        self.fingerprint = fingerprint
        self.run = run or create_run(tmp_path, self.cfg, dataset_fingerprint=fingerprint, split_sha256={},
                                     classes=["a", "b", "c"], trainer_version="test")

    def loop(self, control=None, clock=None, sleep=None, cfg=None, **stepper_kw) -> TrainLoop:
        cfg = cfg or self.cfg
        data = ArrayData(self.subsets, seed=cfg.seed)
        self.stepper = NumpyStepper(data, 3, 5, seed=0, class_names=["a", "b", "c"], **stepper_kw)
        store = CheckpointStore(self.run.checkpoints, pickle_save, pickle_load)
        events = EventWriter(self.run.events, step_every=1)
        return TrainLoop(cfg, self.run, self.stepper, data, store, events, control or NoControl(),
                         dataset_fingerprint=self.fingerprint, primary_metric="macro_f1",
                         clock=clock or FakeClock(), sleep=sleep or (lambda s: None))

    def weights(self):
        return self.stepper.state_dict()


def same_weights(a, b):
    return all(np.array_equal(a[k], b[k]) for k in a)


# ---------------------------------------------------------------------------
# protocol
# ---------------------------------------------------------------------------


def test_config_rules_and_hash():
    cfg = preset("classify", "tinycnn", "fast", "split_v1")
    assert cfg.schedule.epochs == 10 and cfg.to_json_dict()["schema"] == "aitawan-train-config/1"
    vit = preset("classify", "vit_b_16", "fast", "s")
    assert vit.input.size == 224 and vit.batch.size == 16
    with pytest.raises(ValueError, match="multiple of 16"):
        TrainConfig.model_validate(deep_merge(vit.to_json_dict(), {"input": {"size": 100}}))
    assert cfg.config_hash() == TrainConfig.model_validate(cfg.to_json_dict()).config_hash()
    with pytest.raises(ValueError, match="for task"):
        TrainConfig.model_validate({**BASE_CFG, "model": {"arch": "yolov4-tiny"}})
    with pytest.raises(ValueError, match="unknown model.arch"):
        TrainConfig.model_validate({**BASE_CFG, "model": {"arch": "alexnet"}})
    with pytest.raises(ValueError, match="warmup"):
        TrainConfig.model_validate(deep_merge(BASE_CFG, {"schedule": {"epochs": 2, "warmup_epochs": 2}}))
    with pytest.raises(ValueError):
        TrainConfig.model_validate({**BASE_CFG, "typo_field": 1})


def test_resume_differences():
    a = TrainConfig.model_validate(BASE_CFG).to_json_dict()
    b = deep_merge(a, {"data": {"workers": 8}, "checkpoint": {"every_minutes": 5}, "early_stop": {"patience": 3}})
    assert resume_differences(a, b) == []
    c = deep_merge(a, {"optim": {"lr": 0.5}})
    assert resume_differences(a, c) == ["optim.lr"]


def test_run_dir_and_states(tmp_path):
    cfg = TrainConfig.model_validate(BASE_CFG)
    r1 = create_run(tmp_path, cfg, dataset_fingerprint="x", split_sha256={"train": "1"}, classes=["a"],
                    run_id="r")
    r2 = create_run(tmp_path, cfg, dataset_fingerprint="x", split_sha256={}, classes=["a"], run_id="r")
    assert (r1.run_id, r2.run_id) == ("r", "r-2")
    assert r1.load_config().config_hash() == cfg.config_hash()
    assert r1.load_run()["config_hash"] == cfg.config_hash()
    old = (datetime.now(UTC) - timedelta(minutes=5)).isoformat()
    assert effective_state({"state": "running", "heartbeat": old, "pid": 999999999}) == "interrupted"
    assert effective_state({"state": "running", "heartbeat": old, "pid": os.getpid()}) == "running"
    assert effective_state({"state": "completed"}) == "completed"
    assert {r["run_id"] for r in list_runs(tmp_path)} == {"r", "r-2"}


def test_events_throttle_and_torn_line(tmp_path):
    w = EventWriter(tmp_path / "log.jsonl", step_every=3, step_interval_s=1e9)
    w.emit("run_start")
    emitted = [w.step(step=i) for i in range(7)]
    assert sum(e is not None for e in emitted) >= 2
    w.close()
    with open(tmp_path / "log.jsonl", "a", encoding="utf-8") as f:
        f.write('{"type": "step", "st')          # power loss in the middle of a line
    evs = read_events(tmp_path / "log.jsonl")
    assert evs[0]["type"] == "run_start" and all("t" in e for e in evs)
    with pytest.raises(ValueError):
        EventWriter(tmp_path / "x.jsonl").emit("bogus")


def test_file_control(tmp_path):
    p = tmp_path / "control.json"
    send_file_command(p, "stop")               # written before the training started -> ignored
    c = FileControl(p)
    assert c.poll() == []
    send_file_command(p, "save_now")
    assert c.poll() == ["save_now"] and c.poll() == []
    with pytest.raises(ValueError):
        send_file_command(p, "explode")


# ---------------------------------------------------------------------------
# sampler / schedule / metrics
# ---------------------------------------------------------------------------


def test_sampler_determinism_and_plans():
    assert np.array_equal(epoch_order(100, 1, 3), epoch_order(100, 1, 3))
    assert not np.array_equal(epoch_order(100, 1, 3), epoch_order(100, 1, 4))
    assert sample_rng(1, 2, 3).random() == sample_rng(1, 2, 3).random()
    plans = plan_steps(100, 0, 32, 16)
    assert [(p.start, p.end) for p in plans] == [(0, 32), (32, 64), (64, 96), (96, 100)]
    assert plans[0].micro == [(0, 16), (16, 32)]
    assert steps_per_epoch(97, 32) == 3                      # tail of 1 sample dropped
    assert plan_steps(97, 64, 32, 32)[-1].end == 96
    with pytest.raises(ValueError):
        plan_steps(100, 10, 32, 32)


def test_schedule_and_extend():
    s = LRSchedule.initial(1.0, 100, 10, "cosine", 0.01)
    assert s.lr_at(0) == pytest.approx(0.1) and s.lr_at(10) == pytest.approx(1.0)
    assert s.lr_at(100) == pytest.approx(0.01)
    assert s.lr_at(55) < s.lr_at(20)
    lr60 = s.lr_at(60)
    s.extend(60, 160)
    assert s.lr_at(60) == pytest.approx(lr60)                 # no jump when training more
    assert s.lr_at(160) == pytest.approx(0.01)
    assert LRSchedule.from_state(s.state_dict()).lr_at(90) == s.lr_at(90)
    with pytest.raises(ValueError):
        s.extend(100, 150)


def test_early_stopper():
    e = EarlyStopper(patience=2, min_delta=0.01)
    assert e.update(0.5, 1) and not e.update(0.505, 2) and not e.should_stop
    assert not e.update(0.4, 3) and e.should_stop
    lower = EarlyStopper(patience=1, higher_is_better=False)
    assert lower.update(1.0, 1) and lower.update(0.5, 2)


def test_metrics():
    cm = confusion_matrix([0, 0, 1, 1, 2], [0, 1, 1, 1, 0], 3)
    m = classification_metrics(cm, ["a", "b", "c"])
    assert m["accuracy"] == pytest.approx(0.6)
    assert m["per_class"]["b"]["precision"] == pytest.approx(2 / 3)
    assert m["per_class"]["c"]["f1"] == 0.0 and m["samples"] == 5


# ---------------------------------------------------------------------------
# checkpoint store
# ---------------------------------------------------------------------------


def test_checkpoint_rotation_and_fallback(tmp_path):
    st = CheckpointStore(tmp_path, pickle_save, pickle_load)
    with pytest.raises(NoCheckpoint):
        st.load_latest()
    st.save_last({"v": 1}, {"epoch": 1})
    st.save_last({"v": 2}, {"epoch": 2})
    assert st.load_latest()[0] == {"v": 2}
    (tmp_path / "last.pt").write_bytes((tmp_path / "last.pt").read_bytes()[:-3])   # truncated
    payload, meta, used, problems = st.load_latest()
    assert payload == {"v": 1} and used == "last.prev" and problems
    (tmp_path / "last.prev.json").unlink()
    with pytest.raises(CheckpointError, match="no usable"):
        st.load_latest()
    (tmp_path / "x.pt.tmp").write_bytes(b"half")
    assert st.cleanup_tmp() == ["x.pt.tmp"]
    info = st.save("best", {"w": 1}, {"epoch": 3})
    assert st.verify("best") == (True, "ok") and info["sha256"]


# ---------------------------------------------------------------------------
# TrainLoop (numpy reference backend)
# ---------------------------------------------------------------------------


def test_full_run_completes_with_reports(tmp_path):
    h = Harness(tmp_path)
    assert h.loop().start() == "completed"
    rd = h.run
    report = json.loads((rd.eval_dir / "test_report.json").read_text())
    assert report["subset"] == "test" and report["weights"] == "best (val)"
    assert report["metrics"]["accuracy"] > 0.9
    hist = json.loads((rd.eval_dir / "val_history.json").read_text())
    assert [e["epoch"] for e in hist["epochs"]] == [1, 2, 3, 4]
    assert (rd.checkpoints / "best.pt").is_file() and (rd.checkpoints / "last.prev.pt").is_file()
    types = [e["type"] for e in read_events(rd.events)]
    assert types[0] == "run_start" and types[-1] == "run_end" and "test_report" in types
    status = rd.read_status()
    assert status["state"] == "completed" and status["best"]["metric"] == "macro_f1"


def reference_weights(tmp_path, cfg_over=None):
    h = Harness(tmp_path / "ref", cfg_over)
    h.loop().start()
    return h.weights()


def test_stop_and_resume_is_bit_exact(tmp_path):
    ref = reference_weights(tmp_path)
    h = Harness(tmp_path / "a")
    ctl = QueueControl()
    loop = h.loop(control=ctl)
    orig = loop._one_step

    def one_step(plan, batches):            # send "stop" in the middle of epoch 2
        orig(plan, batches)
        if loop.state.step == 11:
            ctl.send("stop")

    loop._one_step = one_step
    assert loop.start() == "stopped"
    assert h.run.read_status()["state"] == "stopped"
    meta = json.loads((h.run.checkpoints / "last.json").read_text())
    assert meta["reason"] == "stop" and meta["samples_in_epoch"] > 0          # mid-epoch
    assert h.loop().start("resume") == "completed"
    assert same_weights(h.weights(), ref)
    assert h.run.load_run()["resumes"][0]["mode"] == "resume"


def test_crash_then_resume_from_timer_checkpoint_is_bit_exact(tmp_path):
    over = {"checkpoint": {"every_minutes": 0.05}}          # 3 s; FakeClock advances 1 s per call
    ref = reference_weights(tmp_path, over)
    h = Harness(tmp_path / "a", over)
    with pytest.raises(RuntimeError, match="simulated crash"):
        h.loop(crash_at_step=17).start()
    assert h.run.read_status()["state"] == "failed"
    reasons = [e["reason"] for e in read_events(h.run.events, {"checkpoint"})]
    assert "timer" in reasons
    assert h.loop().start("resume") == "completed"
    assert same_weights(h.weights(), ref)


def test_oom_fallback_keeps_training(tmp_path):
    ref = reference_weights(tmp_path)
    h = Harness(tmp_path / "a")
    assert h.loop(oom_above=8).start() == "completed"
    warns = [e for e in read_events(h.run.events, {"warning"}) if e["code"] == "OOM_FALLBACK"]
    assert [w["micro_batch"] for w in warns] == [16, 8]
    assert all(np.allclose(h.weights()[k], ref[k], atol=1e-9) for k in ref)   # same maths, other rounding
    meta_loop = pickle_load(h.run.checkpoints / "last.pt")["loop"]
    assert meta_loop["micro"] == 8


def test_oom_at_batch_one_fails_cleanly(tmp_path):
    h = Harness(tmp_path, {"batch": {"size": 2, "oom_fallback": True}})
    assert h.loop(oom_above=0).start() == "failed"
    assert "batch 1" in h.run.read_status()["message"]


def test_oom_without_fallback_fails_with_advice(tmp_path):
    h = Harness(tmp_path, {"batch": {"size": 32, "oom_fallback": False}})
    assert h.loop(oom_above=8).start() == "failed"
    msg = h.run.read_status()["message"]
    assert "VRAM_NOT_ENOUGH" in msg and "batch 32" in msg


def test_nan_rollback_then_success(tmp_path):
    h = Harness(tmp_path)
    assert h.loop(nan_calls={10, 11, 12}).start() == "completed"
    codes = [e["code"] for e in read_events(h.run.events, {"warning"})]
    assert codes.count("NON_FINITE_LOSS") == 3 and "NAN_ROLLBACK" in codes
    loop_state = pickle_load(h.run.checkpoints / "last.pt")["loop"]
    assert loop_state["lr_scale"] == 0.5 and loop_state["rollbacks"] == 1


def test_nan_again_after_rollback_fails(tmp_path):
    h = Harness(tmp_path)
    assert h.loop(nan_calls=set(range(10, 13)) | set(range(13, 400))).start() == "failed"
    assert "again after a rollback" in h.run.read_status()["message"]


def test_nan_in_the_first_steps_rolls_back_to_the_start_checkpoint(tmp_path):
    h = Harness(tmp_path)
    assert h.loop(nan_calls={0, 1, 2}).start() == "completed"
    assert "NAN_ROLLBACK" in [e["code"] for e in read_events(h.run.events, {"warning"})]
    h2 = Harness(tmp_path / "b", {"precision": "fp16"})
    assert h2.loop(nan_calls=set(range(0, 400))).start() == "failed"
    msg = h2.run.read_status()["message"]
    assert "NAN_LOSS" in msg and "learning rate" in msg and "fp32" in msg


def test_pause_resume_and_save_now(tmp_path):
    ref = reference_weights(tmp_path)
    h = Harness(tmp_path / "a")
    ctl = QueueControl()
    ctl.send("save_now")
    ctl.send("pause")
    sleeps = []

    def sleep(s):
        sleeps.append(s)
        if len(sleeps) == 3:
            ctl.send("resume")

    assert h.loop(control=ctl, sleep=sleep).start() == "completed"
    states = [e["state"] for e in read_events(h.run.events, {"state"})]
    assert states[:3] == ["running", "paused", "running"]
    reasons = [e["reason"] for e in read_events(h.run.events, {"checkpoint"})]
    assert reasons[:3] == ["start", "manual", "pause"]
    assert same_weights(h.weights(), ref)                   # pausing does not change the result


def test_early_stop(tmp_path):
    h = Harness(tmp_path, {"schedule": {"epochs": 30}, "early_stop": {"patience": 2, "min_delta": 0.001}})
    assert h.loop().start() == "completed"
    last = pickle_load(h.run.checkpoints / "last.pt")["loop"]
    assert last["epoch"] < 30
    assert any(e["state"] == "early_stop" for e in read_events(h.run.events, {"state"}))


def test_resume_refusals(tmp_path):
    h = Harness(tmp_path)
    h.loop().start()
    with pytest.raises(ResumeRefused, match="completed"):
        h.loop().start("resume")
    h2 = Harness(tmp_path, fingerprint="changed", run=h.run)
    with pytest.raises(ResumeRefused, match="dataset"):
        h2.loop().start("resume")
    changed = TrainConfig.model_validate(deep_merge(BASE_CFG, {"optim": {"lr": 0.9}}))
    with pytest.raises(ResumeRefused, match="optim.lr"):
        h.loop(cfg=changed).start("resume")
    with pytest.raises(ResumeRefused, match="larger"):
        h.loop().start("train_more", new_epochs=3)


def test_train_more_continues_without_lr_jump(tmp_path):
    h = Harness(tmp_path)
    h.loop().start()
    more = TrainConfig.model_validate(deep_merge(BASE_CFG, {"schedule": {"epochs": 6}}))
    assert h.loop(cfg=more).start("train_more", new_epochs=6) == "completed"
    assert h.run.load_config().schedule.epochs == 6
    steps = [e for e in read_events(h.run.events, {"step"})]
    boundary = [s for s in steps if s["step"] in (32, 33)]
    lrs = [s["lr"] for s in boundary]
    assert len(lrs) >= 2 and max(lrs) <= lrs[0] * 1.001      # lr continues downwards, no restart
    hist = json.loads((h.run.eval_dir / "val_history.json").read_text())
    assert [e["epoch"] for e in hist["epochs"]] == [1, 2, 3, 4, 5, 6]


def test_resume_uses_prev_when_last_damaged(tmp_path):
    h = Harness(tmp_path)
    ctl = QueueControl()
    loop = h.loop(control=ctl)
    orig = loop._one_step

    def one_step(plan, batches):
        orig(plan, batches)
        if loop.state.step == 20:
            ctl.send("stop")

    loop._one_step = one_step
    loop.start()
    p = h.run.checkpoints / "last.pt"
    p.write_bytes(p.read_bytes()[:10])
    assert h.loop().start("resume") == "completed"
    assert any(e.get("code") == "CHECKPOINT_FALLBACK" for e in read_events(h.run.events, {"warning"}))


def test_without_val_uses_last_weights_for_test(tmp_path):
    h = Harness(tmp_path, subsets=dataset(with_val=False))
    assert h.loop().start() == "completed"
    report = json.loads((h.run.eval_dir / "test_report.json").read_text())
    assert report["weights"].startswith("last")
    assert not (h.run.eval_dir / "val_history.json").exists()


def test_run_dir_roundtrip_status(tmp_path):
    h = Harness(tmp_path)
    h.loop().start()
    rd = RunDir(h.run.root)
    assert rd.read_status()["pid"] == os.getpid()
    assert list_runs(tmp_path)[0]["state"] == "completed"


def test_backup_every_two_epochs_and_resume_when_last_files_are_damaged(tmp_path):
    over = {"checkpoint": {"every_minutes": 0, "backup_every_epochs": 2, "backup_keep": 1}}
    ref = reference_weights(tmp_path, over)
    h = Harness(tmp_path / "a", over)
    ctl = QueueControl()
    loop = h.loop(control=ctl)
    orig = loop._one_step

    def one_step(plan, batches):             # stop in epoch 3, after the epoch-2 backup
        orig(plan, batches)
        if loop.state.step == 20:
            ctl.send("stop")

    loop._one_step = one_step
    assert loop.start() == "stopped"
    backups = sorted(p.name for p in (h.run.checkpoints / "backup").iterdir())
    assert backups == ["epoch_0002.json", "epoch_0002.pt"]
    for name in ("last.pt", "last.prev.pt"):                     # e.g. power loss damaged both
        p = h.run.checkpoints / name
        p.write_bytes(p.read_bytes()[:10])
    assert h.loop().start("resume") == "completed"
    assert same_weights(h.weights(), ref)                        # resumed exactly from the epoch-2 backup
    resume = h.run.load_run()["resumes"][0]
    assert resume["epoch"] == 2
    ref_run = Harness(tmp_path / "b", over)
    ref_run.loop().start()
    assert sorted(p.name for p in (ref_run.run.checkpoints / "backup").glob("*.pt")) == ["epoch_0004.pt"]  # keep=1


def test_export_current_weights_while_training_and_best_copy(tmp_path):
    from aitawan_trainer.model_export import export_best, list_models  # noqa: PLC0415

    h = Harness(tmp_path)
    ctl = QueueControl()
    loop = h.loop(control=ctl)
    orig = loop._one_step

    def one_step(plan, batches):
        orig(plan, batches)
        if loop.state.step == 5:
            ctl.send("export")

    loop._one_step = one_step
    assert loop.start() == "completed"                          # training went on after the export
    exports = [d for d in (h.run.root / "exports").iterdir()]
    assert len(exports) == 1
    spec = json.loads((exports[0] / "model.json").read_text())
    assert spec["source"]["kind"] == "current" and spec["source"]["step"] == 5
    assert spec["classes"] == ["a", "b", "c"] and spec["arch"] == "tinycnn"
    assert set(pickle_load(exports[0] / "model.pt")["weights"]) == set(h.stepper.eval_weights())
    assert any(e["type"] == "export" for e in read_events(h.run.events))
    copy = export_best(h.run)
    assert json.loads((copy / "model.json").read_text())["source"]["kind"] == "best"
    kinds = [m["kind"] for m in list_models(tmp_path)]
    assert kinds.count("export") == 2 and kinds.count("run") == 1
