"""Build a training session (backend + data + loop) for a run folder, and a console progress printer."""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

from aitawan_trainer import __version__
from aitawan_trainer.engine.checkpoint import CheckpointStore
from aitawan_trainer.engine.loop import TrainingFailed, TrainLoop
from aitawan_trainer.projects import classify_items, detect_items, fingerprint, open_project
from aitawan_trainer.protocol.config import ARCHS, TrainConfig
from aitawan_trainer.protocol.events import EventWriter
from aitawan_trainer.protocol.run import RunDir, write_json_atomic


class ConsolePrinter:
    """Event listener that prints a readable progress log."""

    def __init__(self, stream=None, step_every_s: float = 2.0):
        self.stream = stream or sys.stdout
        self.step_every_s = step_every_s
        self._last = 0.0
        self.epochs = None

    def _p(self, text: str) -> None:
        try:
            print(text, file=self.stream, flush=True)
        except UnicodeEncodeError:
            print(text.encode("ascii", "replace").decode(), file=self.stream, flush=True)

    def __call__(self, ev: dict) -> None:
        t = ev["type"]
        if t == "run_start":
            self.epochs = ev.get("epochs")
            self._p(f"train {ev['train_images']} / val {ev['val_images']} / test {ev['test_images']} images · "
                    f"{ev['steps_per_epoch']} steps per epoch · {ev['epochs']} epochs")
        elif t == "step":
            now = time.monotonic()
            if now - self._last >= self.step_every_s:
                self._last = now
                mem = f"  vram {ev['vram_mb']} MB (peak {ev['vram_peak_mb']})" if "vram_mb" in ev else ""
                loss = ", ".join(f"{k} {v:.4f}" for k, v in ev.get("losses", {}).items())
                self._p(f"  epoch {ev['epoch'] + 1}  step {ev['step']}  {loss}  lr {ev['lr']:.2e}{mem}")
        elif t == "eval":
            best = "  <- best" if ev.get("is_best") else ""
            self._p(f"epoch {ev['epoch']}: val {ev['metric']} = {ev['primary']:.4f}{best}")
        elif t == "checkpoint":
            self._p(f"  checkpoint {ev['file']} ({ev['reason']}, {ev['size'] / 2 ** 20:.1f} MB, {ev['seconds']} s)")
        elif t == "warning":
            self._p(f"[WARN] {ev.get('code')}: {ev.get('message')}")
        elif t == "state":
            self._p(f"== {ev['state']}" + (f": {ev['message']}" if ev.get("message") else ""))
        elif t == "resume":
            self._p(f"resumed from {ev['from']} at epoch {ev['epoch']}, step {ev['step']}")
        elif t == "test_report":
            self._p(f"TEST {ev['metric']} = {ev['primary']:.4f}  ({ev['path']})")
        elif t == "error":
            self._p(f"[ERROR] {ev['message']}")


def torch_env() -> dict:
    import torch  # noqa: PLC0415

    env = {"python": sys.version.split()[0], "os": platform.platform(), "torch": torch.__version__,
           "cuda_build": torch.version.cuda, "cuda_available": torch.cuda.is_available(), "trainer": __version__}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        env.update(gpu=p.name, vram_gb=round(p.total_memory / 2 ** 30, 2), capability=f"{p.major}.{p.minor}",
                   cudnn=torch.backends.cudnn.version())
    return env


def torch_save(obj, path: Path) -> None:
    import torch  # noqa: PLC0415

    torch.save(obj, path)


def torch_load(path: Path):
    import torch  # noqa: PLC0415

    return torch.load(path, map_location="cpu", weights_only=True)


def model_meta_path(run: RunDir) -> Path:
    return run.root / "model_meta.json"


def detection_anchors(run: RunDir, cfg: TrainConfig, items: dict) -> list | None:
    """YOLO anchors: computed once from the training boxes (k-means) and kept in runs/<id>/model_meta.json, so a
    resume / export uses exactly the same anchors."""
    from aitawan_trainer.detection.anchors import kmeans_anchors  # noqa: PLC0415
    from aitawan_trainer.detection.augment import letterbox_params  # noqa: PLC0415
    from aitawan_trainer.torch_backend.detect_models import anchor_count  # noqa: PLC0415

    k = anchor_count(cfg.model.arch)
    if not k:
        return None
    p = model_meta_path(run)
    if p.is_file():
        meta = json.loads(p.read_text(encoding="utf-8"))
        if meta.get("anchors") and len(meta["anchors"]) == k:
            return [tuple(a) for a in meta["anchors"]]
    from PIL import Image  # noqa: PLC0415

    wh = []
    for path, objs in items["train"]:
        if not objs:
            continue
        with Image.open(path) as im:
            w, h = im.size
        r = letterbox_params(w, h, cfg.input.size)[0]
        for pts, _ in objs:
            xs = [q[0] for q in pts]
            ys = [q[1] for q in pts]
            wh.append(((max(xs) - min(xs)) * r, (max(ys) - min(ys)) * r))
    anchors, fit = kmeans_anchors(wh, k, cfg.input.size, seed=cfg.seed)
    write_json_atomic(p, {"anchors": [list(a) for a in anchors], "anchor_fit": round(fit, 4),
                          "boxes": len(wh), "input": cfg.input.size})
    return anchors


def build_torch_loop(run: RunDir, cfg: TrainConfig, control, *, listeners=(), step_every: int = 20) -> TrainLoop:
    import torch  # noqa: PLC0415

    from aitawan_trainer.torch_backend.data import TorchClassifyData  # noqa: PLC0415
    from aitawan_trainer.torch_backend.models import build_model  # noqa: PLC0415
    from aitawan_trainer.torch_backend.stepper import TorchStepper  # noqa: PLC0415

    if not ARCHS[cfg.model.arch]["implemented"]:
        raise TrainingFailed(f"model '{cfg.model.arch}' is planned for {ARCHS[cfg.model.arch].get('phase')} "
                             "and not available in this version")
    if cfg.task not in ("classify", "detect"):
        raise TrainingFailed(f"task '{cfg.task}' is not available in this version")
    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise TrainingFailed("CUDA is not available (run 'aitawan-setup doctor'), or use --device cpu")
    run.write_status(phase="อ่านรายชื่อภาพ / annotation และตรวจว่าไฟล์ยังอยู่ครบ")
    project = open_project(run.root.parent.parent)
    detect = cfg.task == "detect"
    if detect:
        items, classes = detect_items(project, cfg.split)
    else:
        items, classes = classify_items(project, cfg.split)
    fp, _ = fingerprint(project, cfg.split)
    torch.manual_seed(cfg.seed)
    cuda = cfg.device == "cuda"
    if cuda:
        torch.backends.cudnn.benchmark = True
    run.write_status(phase="สร้าง model และเตรียม GPU" + (" (ตรวจ SHA256 ของ weights ใน model store)"
                                                            if ARCHS[cfg.model.arch].get("pretrained") else ""))
    common = dict(class_names=classes, device=cfg.device, precision=cfg.precision, optimizer=cfg.optim.name,
                  lr=cfg.optim.lr, weight_decay=cfg.optim.weight_decay, momentum=cfg.optim.momentum,
                  ema_decay=cfg.ema.decay if cfg.ema.enabled else None, metric=cfg.eval.metric)
    if detect:
        from aitawan_trainer.torch_backend.detect_data import TorchDetectData  # noqa: PLC0415
        from aitawan_trainer.torch_backend.detect_models import build_detector  # noqa: PLC0415
        from aitawan_trainer.torch_backend.detect_stepper import DetectStepper  # noqa: PLC0415

        run.write_status(phase="คำนวณ anchor จาก box ของชุด train")
        anchors = detection_anchors(run, cfg, items)
        data = TorchDetectData(items, size=cfg.input.size, seed=cfg.seed, augment=cfg.augment.model_dump(),
                               workers=cfg.data.workers, pin_memory=cuda)
        model = build_detector(cfg.model.arch, len(classes), cfg.input.size, anchors)
        stepper = DetectStepper(model, data, eval_batch=max(1, cfg.batch.size), **common)
    else:
        data = TorchClassifyData(items, size=cfg.input.size, seed=cfg.seed, augment=cfg.augment.model_dump(),
                                 workers=cfg.data.workers, pin_memory=cuda)
        try:
            model = build_model(cfg.model.arch, len(classes), cfg.input.size, mode=cfg.model.mode, k=cfg.model.k)
        except NotImplementedError as exc:              # e.g. DINOv2 weights not in the model store
            raise TrainingFailed(str(exc)) from exc
        stepper = TorchStepper(model, data, eval_batch=max(1, cfg.batch.size * 2), **common)
    write_json_atomic(run.env_json, torch_env())
    store = CheckpointStore(run.checkpoints, torch_save, torch_load)
    events = EventWriter(run.events, listeners=list(listeners), step_every=step_every)
    for note in stepper.notes:
        events.emit("warning", code="PRECISION", message=note)
    stepper.notes.clear()
    return TrainLoop(cfg, run, stepper, data, store, events, control, dataset_fingerprint=fp,
                     primary_metric=cfg.eval.metric, higher_is_better=True)
