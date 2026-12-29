"""``aitawan-train selftest``: prove on THIS PC that training, checkpoint and resume work.

    --backend torch  (default) synthetic 3-class image project -> tinycnn on GPU (or CPU)
                     phase 1 is stopped in the middle of an epoch, phase 2 resumes and finishes,
                     then the test report is checked
    --backend numpy  same engine with the numpy reference model (no PyTorch needed); also checks
                     that stop + resume gives bit-identical weights
"""

from __future__ import annotations

import json
import pickle
import shutil
import tempfile
import time
from pathlib import Path

from aitawan_trainer.engine.checkpoint import CheckpointStore
from aitawan_trainer.engine.control import QueueControl
from aitawan_trainer.engine.loop import TrainLoop
from aitawan_trainer.protocol.config import preset
from aitawan_trainer.protocol.events import EventWriter
from aitawan_trainer.protocol.run import create_run


class Result:
    def __init__(self):
        self.checks: list[tuple[str, bool, str]] = []

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        self.checks.append((name, bool(ok), detail))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
        return ok

    @property
    def ok(self) -> bool:
        return all(ok for _, ok, _ in self.checks)


def _stop_after(control: QueueControl, step: int):
    sent = {"done": False}

    def listener(ev):
        if ev["type"] == "step" and ev["step"] >= step and not sent["done"]:
            sent["done"] = True
            control.send("stop")

    return listener


# ---------------------------------------------------------------------------
# numpy backend
# ---------------------------------------------------------------------------


def _pickle_save(obj, path):
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def _pickle_load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def selftest_numpy(workdir: Path) -> Result:
    import numpy as np  # noqa: PLC0415

    from aitawan_trainer.engine.reference import ArrayData, NumpyStepper, make_blobs  # noqa: PLC0415

    res = Result()
    x, y = make_blobs(600, 3, 8, seed=3, spread=1.5)
    subsets = {"train": (x[:400], y[:400]), "val": (x[400:500], y[400:500]), "test": (x[500:], y[500:])}
    cfg = preset("classify", "tinycnn", "fast", "synthetic", device="cpu", precision="fp32",
                 schedule={"epochs": 6, "warmup_epochs": 1}, optim={"name": "sgd", "lr": 0.05},
                 checkpoint={"every_minutes": 0}, early_stop={"patience": 0})

    def session(root, control):
        run = create_run(root, cfg, dataset_fingerprint="synthetic", split_sha256={}, classes=["a", "b", "c"],
                         run_id="numpy") if not (root / "runs" / "numpy").exists() else None
        from aitawan_trainer.protocol.run import RunDir  # noqa: PLC0415

        run = run or RunDir(root / "runs" / "numpy")
        data = ArrayData(subsets, seed=cfg.seed)
        stepper = NumpyStepper(data, 3, 8, seed=0, class_names=["a", "b", "c"])
        loop = TrainLoop(cfg, run, stepper, data, CheckpointStore(run.checkpoints, _pickle_save, _pickle_load),
                         EventWriter(run.events, step_every=1, listeners=[]), control,
                         dataset_fingerprint="synthetic", primary_metric="macro_f1")
        return loop, stepper, run

    loop, ref_stepper, _ = session(workdir / "reference", QueueControl())
    res.check("uninterrupted run completes", loop.start() == "completed")
    ctl = QueueControl()
    loop, _, run = session(workdir / "resumed", ctl)
    loop.events.listeners.append(_stop_after(ctl, 20))
    res.check("stop in the middle of an epoch", loop.start() == "stopped")
    loop2, stepper2, run = session(workdir / "resumed", QueueControl())
    res.check("resume completes", loop2.start("resume") == "completed")
    a, b = ref_stepper.state_dict(), stepper2.state_dict()
    res.check("stop + resume gives identical weights", all(np.array_equal(a[k], b[k]) for k in a))
    report = json.loads((run.eval_dir / "test_report.json").read_text(encoding="utf-8"))
    res.check("test accuracy >= 0.9", report["metrics"]["accuracy"] >= 0.9, f"{report['metrics']['accuracy']:.3f}")
    return res


# ---------------------------------------------------------------------------
# torch backend
# ---------------------------------------------------------------------------


def selftest_torch(workdir: Path, device: str, epochs: int, workers: int) -> Result:
    import torch  # noqa: PLC0415

    from aitawan_trainer.session import ConsolePrinter, build_torch_loop, torch_env, torch_load  # noqa: PLC0415
    from aitawan_trainer.synthetic import make_synthetic_project  # noqa: PLC0415

    res = Result()
    if epochs < 2:
        res.check("--epochs must be at least 2 (phase 1 stops in epoch 2)", False)
        return res
    env = torch_env()
    print("environment: " + ", ".join(f"{k}={v}" for k, v in env.items()), flush=True)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not res.check("CUDA available", torch.cuda.is_available(),
                                          "run 'aitawan-setup doctor' or use --device cpu"):
        return res
    t0 = time.monotonic()
    project = make_synthetic_project(workdir / "project", per_class=120, size=64, seed=0)
    print(f"synthetic project: {project.root} ({time.monotonic() - t0:.1f} s)", flush=True)
    cfg = preset("classify", "tinycnn", "fast", "split_v1", device=device,
                 precision="fp16" if device == "cuda" else "fp32",
                 schedule={"epochs": epochs, "warmup_epochs": 1}, data={"workers": workers},
                 checkpoint={"every_minutes": 0}, early_stop={"patience": 0})
    from aitawan_dataset.split import read_split  # noqa: PLC0415
    from aitawan_trainer.protocol.fingerprint import dataset_fingerprint  # noqa: PLC0415

    fp, shas = dataset_fingerprint(project, "split_v1")
    run = create_run(project.root, cfg, dataset_fingerprint=fp, split_sha256=shas,
                     classes=project.load_info().image_classes, trainer_version="selftest")
    n_train = len(read_split(project.splits_dir / "split_v1")[1]["train"])
    spe = -(-n_train // cfg.batch.effective)
    stop_step = spe + spe // 2                                    # middle of epoch 2
    printer = ConsolePrinter(step_every_s=1.0)

    ctl = QueueControl()
    loop = build_torch_loop(run, cfg, ctl, listeners=[printer, _stop_after(ctl, stop_step)], step_every=1)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t1 = time.monotonic()
    state = loop.start()
    loop.events.close()
    res.check("phase 1 stopped in the middle of epoch 2", state == "stopped")
    meta = json.loads((run.checkpoints / "last.json").read_text(encoding="utf-8"))
    res.check("checkpoint is mid-epoch", meta["samples_in_epoch"] > 0,
              f"epoch {meta['epoch']}, sample {meta['samples_in_epoch']}")
    try:
        ck = torch_load(run.checkpoints / "last.pt")
        res.check("last.pt loads with torch.load(weights_only=True)", "backend" in ck)
    except Exception as exc:  # noqa: BLE001
        res.check("last.pt loads with torch.load(weights_only=True)", False, f"{type(exc).__name__}: {exc}")

    loop = build_torch_loop(run, cfg, QueueControl(), listeners=[printer], step_every=1)
    state = loop.start("resume")
    loop.events.close()
    seconds = time.monotonic() - t1
    res.check("phase 2 resumed and completed", state == "completed")
    report_path = run.eval_dir / "test_report.json"
    if res.check("test report written", report_path.is_file()):
        report = json.loads(report_path.read_text(encoding="utf-8"))
        acc = report["metrics"]["accuracy"]
        res.check("test accuracy >= 0.90", acc >= 0.9, f"{acc:.3f}")
    sizes = {p.name: round(p.stat().st_size / 2 ** 20, 2) for p in run.checkpoints.glob("*.pt")}
    extra = ""
    if device == "cuda":
        extra = f", peak VRAM {torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MB"
    print(f"\ntraining time {seconds:.1f} s{extra}; checkpoints (MB): {sizes}")
    print(f"run folder: {run.root}")
    return res


DETECT_SMOKE_ARCHS = ("yolov4-tiny", "yolov3-tiny", "yolov4", "yolov3", "ssdlite320_mobilenet_v3",
                      "fcos_resnet50_fpn", "retinanet_resnet50_fpn", "fasterrcnn_resnet50_fpn")


def selftest_detect(workdir: Path, device: str, epochs: int, workers: int, arch: str) -> Result:
    """Object detection end to end on a synthetic shapes project: train (with stop + resume), mAP on test,
    export, predict. ``arch='all'``: every detection model for ``epochs`` epochs (does each one train?)."""
    import torch  # noqa: PLC0415

    from aitawan_trainer.model_export import export_best  # noqa: PLC0415
    from aitawan_trainer.projects import fingerprint  # noqa: PLC0415
    from aitawan_trainer.protocol.config import ARCHS  # noqa: PLC0415
    from aitawan_trainer.session import ConsolePrinter, build_torch_loop, torch_env  # noqa: PLC0415
    from aitawan_trainer.synthetic import make_synthetic_detect_project  # noqa: PLC0415
    from aitawan_trainer.torch_backend.predict import Predictor  # noqa: PLC0415

    res = Result()
    env = torch_env()
    print("environment: " + ", ".join(f"{k}={v}" for k, v in env.items()), flush=True)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not res.check("CUDA available", torch.cuda.is_available(),
                                          "run 'aitawan-setup doctor' or use --device cpu"):
        return res
    project = make_synthetic_detect_project(workdir / "detect", images=240 if arch != "all" else 60, size=256)
    print(f"synthetic detection project: {project.root}", flush=True)
    archs = DETECT_SMOKE_ARCHS if arch == "all" else (arch,)
    printer = ConsolePrinter(step_every_s=2.0)
    for a in archs:
        info = ARCHS[a]
        size = info.get("input_fixed") or 256
        cfg = preset("detect", a, "fast", "split_v1", device=device,
                     precision="fp16" if device == "cuda" else "fp32", input={"size": size},
                     batch={"size": min(8, info.get("batch", 8))},
                     schedule={"epochs": epochs, "warmup_epochs": 1 if epochs > 2 else 0},
                     data={"workers": workers}, checkpoint={"every_minutes": 0, "backup_every_epochs": 0},
                     early_stop={"patience": 0})
        fp, shas = fingerprint(project, "split_v1")
        run = create_run(project.root, cfg, dataset_fingerprint=fp, split_sha256=shas,
                         classes=project.split_classes("split_v1"), trainer_version="selftest")
        print(f"\n=== {info['name']} ({a}), {epochs} epoch(s), input {size}", flush=True)
        t0 = time.monotonic()
        try:
            if arch != "all" and epochs >= 2:
                ctl = QueueControl()
                n_train = len(project.read_split("split_v1")[1]["train"])
                spe = -(-n_train // cfg.batch.effective)
                loop = build_torch_loop(run, cfg, ctl, listeners=[printer, _stop_after(ctl, spe + spe // 2)],
                                        step_every=1)
                state = loop.start()
                loop.events.close()
                res.check(f"{a}: stopped in epoch 2", state == "stopped")
                loop = build_torch_loop(run, cfg, QueueControl(), listeners=[printer], step_every=1)
                state = loop.start("resume")
            else:
                loop = build_torch_loop(run, cfg, QueueControl(), listeners=[printer], step_every=1)
                state = loop.start()
            loop.events.close()
        except Exception as exc:  # noqa: BLE001 - report and continue with the next model
            res.check(f"{a}: training runs", False, f"{type(exc).__name__}: {exc}")
            continue
        res.check(f"{a}: training completed", state == "completed", f"{time.monotonic() - t0:.0f} s")
        report_path = run.eval_dir / "test_report.json"
        if not res.check(f"{a}: test report written", report_path.is_file()):
            continue
        m = json.loads(report_path.read_text(encoding="utf-8"))["metrics"]
        print(f"{a}: test mAP50 {m['map50']:.3f}  mAP50-95 {m['map50_95']:.3f}  P {m['precision']:.3f}  "
              f"R {m['recall']:.3f}", flush=True)
        if arch != "all" and epochs >= 30:
            res.check(f"{a}: test mAP50 >= 0.5", m["map50"] >= 0.5, f"{m['map50']:.3f}")
        try:
            pred = Predictor(export_best(run), device=device)
            imgs = [str(project.image_path(r)) for r in project.read_split("split_v1")[1]["test"][:4]]
            out = pred.predict_paths(imgs)
            res.check(f"{a}: export + predict", len(out) == len(imgs) and all("objects" in o for o in out))
        except Exception as exc:  # noqa: BLE001
            res.check(f"{a}: export + predict", False, f"{type(exc).__name__}: {exc}")
        if device == "cuda":
            torch.cuda.empty_cache()
    return res


def run_selftest(backend: str = "torch", device: str = "auto", keep: Path | None = None, epochs: int = 6,
                 workers: int = 2, task: str = "classify", arch: str = "yolov4-tiny") -> int:
    workdir = Path(keep) if keep else Path(tempfile.mkdtemp(prefix="aitawan-selftest-"))
    if keep and workdir.exists() and any(workdir.iterdir()):
        print(f"[ERROR] {workdir} is not empty")
        return 2
    workdir.mkdir(parents=True, exist_ok=True)
    print(f"AiTawan Trainer self-test ({backend}) in {workdir}", flush=True)
    try:
        if task == "detect":
            res = selftest_detect(workdir, device, epochs, workers, arch)
        elif backend == "numpy":
            res = selftest_numpy(workdir)
        else:
            res = selftest_torch(workdir, device, epochs, workers)
    finally:
        if not keep:
            shutil.rmtree(workdir, ignore_errors=True)
    print(f"\nSELFTEST {'PASSED' if res.ok and res.checks else 'FAILED'} "
          f"({sum(ok for _, ok, _ in res.checks)}/{len(res.checks)} checks)")
    return 0 if res.ok and res.checks else 1
