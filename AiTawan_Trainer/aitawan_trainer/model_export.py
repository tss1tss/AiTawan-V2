"""Model snapshots for testing: ``runs/<id>/exports/<name>/model.pt`` + ``model.json`` (no torch here).

* from the GUI at any time: copy of ``best.pt`` (weights of the best val epoch so far) - a file copy, no GPU
* while training: the trainer writes the CURRENT weights (EMA if enabled) at the next safe point after an
  ``export`` command, then continues training

``model.pt`` = ``{"weights": state_dict}`` (load with ``torch.load(weights_only=True)``); ``model.json``
describes how to build the model and feed images. This PyTorch snapshot is for testing in AiTawan Trainer
(Predict page / ``aitawan-train predict``); the ONNX ``.aimodel`` for the platform is a separate, later step.
"""

from __future__ import annotations

import hashlib
import shutil
from datetime import datetime
from pathlib import Path

from aitawan_trainer.protocol.run import RunDir, now_iso, read_json, write_json_atomic

MODEL_SCHEMA = "aitawan-torch-model/1"
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def exports_dir(run: RunDir) -> Path:
    return run.root / "exports"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(4 << 20):
            h.update(block)
    return h.hexdigest()


def new_export_dir(run: RunDir, label: str) -> Path:
    base = exports_dir(run) / f"{datetime.now():%Y%m%d-%H%M%S}_{label}"
    d, n = base, 1
    while d.exists():
        n += 1
        d = base.with_name(f"{base.name}-{n}")
    return d


def best_conf_threshold(run: RunDir, default: float = 0.25) -> float:
    """Detection: the confidence threshold with the best F1 on val at the best epoch (never from test)."""
    p = run.eval_dir / "val_history.json"
    try:
        epochs = read_json(p)["epochs"] if p.is_file() else []
    except (OSError, ValueError, KeyError):
        epochs = []
    best = [e for e in epochs if e.get("is_best")]
    conf = (best[-1] if best else (epochs[-1] if epochs else {})).get("metrics", {}).get("conf_threshold")
    return float(conf) if isinstance(conf, (int, float)) and conf > 0 else default


def model_json(run: RunDir, source: dict, weights_file: Path, sha256: str | None = None) -> dict:
    cfg = run.load_config()
    info = run.load_run()
    if cfg.task == "detect":
        meta_p = run.root / "model_meta.json"
        meta = read_json(meta_p) if meta_p.is_file() else {}
        input_spec = {"size": cfg.input.size, "resize": "letterbox", "pad_value": 114, "color": "RGB",
                      "scale": 1 / 255, "exif_orientation": "ignore"}
        extra = {"anchors": meta.get("anchors"),
                 "postprocess": {"conf_threshold": best_conf_threshold(run), "nms_iou": 0.45, "max_detections": 300,
                                 "threshold_source": "best F1 on val"}}
    else:
        input_spec = {"size": cfg.input.size, "resize": "stretch", "color": "RGB", "scale": 1 / 255,
                      "mean": MEAN, "std": STD, "exif_orientation": "ignore"}
        extra = {}
    return {"schema": MODEL_SCHEMA, "task": cfg.task, "arch": cfg.model.arch, "classes": info["classes"],
            "input": input_spec, **extra,
            "weights_file": weights_file.name, "sha256": sha256 or _sha256(weights_file),
            "size": weights_file.stat().st_size,
            "run_id": run.run_id, "config_hash": info.get("config_hash"),
            "dataset_fingerprint": info.get("dataset_fingerprint"), "source": source, "exported": now_iso()}


def finish_export(run: RunDir, target: Path, source: dict, sha256: str | None = None) -> Path:
    """``target/model.pt`` must already be written; adds model.json (last, so a folder with model.json is
    always complete)."""
    write_json_atomic(target / "model.json", model_json(run, source, target / "model.pt", sha256))
    return target


def export_best(run: RunDir) -> Path:
    """Copy of best.pt - works during or after training, without torch and without the GPU."""
    best = run.checkpoints / "best.pt"
    if not best.is_file():
        raise FileNotFoundError("run นี้ยังไม่มี best.pt (ต้องจบ epoch แรกที่มีการประเมิน val ก่อน)")
    meta_path = run.checkpoints / "best.json"
    meta = read_json(meta_path) if meta_path.is_file() else {}
    epoch = meta.get("epoch", "?")
    target = new_export_dir(run, f"best_ep{epoch}")
    target.mkdir(parents=True)
    tmp = target / "model.pt.tmp"
    shutil.copyfile(best, tmp)
    tmp.replace(target / "model.pt")
    digest = _sha256(target / "model.pt")
    if meta.get("sha256") and digest != meta["sha256"]:
        shutil.rmtree(target, ignore_errors=True)
        raise OSError("best.pt ถูกเขียนทับระหว่างคัดลอก - ลองอีกครั้ง")
    best_info = meta.get("best") or {}
    return finish_export(run, target, {"kind": "best", "epoch": epoch, "step": meta.get("step"),
                                       "metric": best_info.get("metric"), "value": best_info.get("value")},
                         digest)


def copy_export(src: Path, dest_root: Path, run_id: str) -> Path:
    """Copy an export folder to a folder the user chose: <dest_root>/<run_id>_<export name>/."""
    src, dest_root = Path(src), Path(dest_root)
    if dest_root.resolve() == src.parent.resolve():
        return src
    base = dest_root / f"{run_id}_{src.name}"
    d, n = base, 1
    while d.exists():
        n += 1
        d = base.with_name(f"{base.name}-{n}")
    d.mkdir(parents=True)
    shutil.copyfile(src / "model.pt", d / "model.pt")
    shutil.copyfile(src / "model.json", d / "model.json")      # last: a folder with model.json is complete
    return d


def list_models(project_root: Path) -> list[dict]:
    """Every model that can be tested: best.pt of each run + every complete export (newest first)."""
    out = []
    runs = Path(project_root) / "runs"
    if not runs.is_dir():
        return out
    for rd in sorted(runs.iterdir(), reverse=True):
        run = RunDir(rd)
        if not run.run_json.is_file():
            continue
        best = run.checkpoints / "best.pt"
        if best.is_file():
            meta_path = run.checkpoints / "best.json"
            try:
                meta = read_json(meta_path) if meta_path.is_file() else {}
            except (OSError, ValueError):
                meta = {}
            b = meta.get("best") or {}
            val = f" · val {b['value']:.3f}" if isinstance(b.get("value"), (int, float)) else ""
            out.append({"kind": "run", "path": str(run.root), "label": f"{run.run_id} · best{val}"})
        ex = exports_dir(run)
        if ex.is_dir():
            for d in sorted(ex.iterdir(), reverse=True):
                mj = d / "model.json"
                if not mj.is_file():
                    continue
                try:
                    src = read_json(mj).get("source", {})
                except (OSError, ValueError):
                    continue
                kind = "ตอนกำลัง train" if src.get("kind") == "current" else "best"
                out.append({"kind": "export", "path": str(d),
                            "label": f"{run.run_id} · export {kind} epoch {src.get('epoch', '?')} ({d.name[:15]})"})
    return out
