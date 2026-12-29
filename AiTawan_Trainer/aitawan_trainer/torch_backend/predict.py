"""Inference with a trained run (best.pt): classify image files / folders."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

from aitawan_dataset.format import IMAGE_EXTENSIONS
from aitawan_trainer.augment import load_rgb
from aitawan_trainer.protocol.run import RunDir
from aitawan_trainer.session import torch_load
from aitawan_trainer.torch_backend.data import load_image
from aitawan_trainer.torch_backend.models import build_model


def expand_inputs(inputs: list[str | Path]) -> list[Path]:
    files: list[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            files += sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS)
        elif p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            files.append(p)
    return files


class Predictor:
    """A model loaded once. ``target``: a run folder (checkpoints/best.pt) or an export folder / its
    model.json (model.pt next to it)."""

    def __init__(self, target: Path | str, *, device: str | None = None, weights: str = "best"):
        target = Path(target)
        if target.is_file() and target.name == "model.json":
            target = target.parent
        self.anchors = None
        self.conf = 0.25
        if (target / "model.json").is_file():
            spec = json.loads((target / "model.json").read_text(encoding="utf-8"))
            self.arch, self.classes, self.size = spec["arch"], spec["classes"], spec["input"]["size"]
            self.task = spec.get("task", "classify")
            self.anchors = spec.get("anchors")
            self.conf = float(spec.get("postprocess", {}).get("conf_threshold", 0.25))
            ck = target / spec.get("weights_file", "model.pt")
            self.run_id, self.label, cfg_device = spec.get("run_id", target.name), f"export {target.name}", "cuda"
        else:
            run = RunDir(target)
            cfg = run.load_config()
            self.arch, self.classes, self.size = cfg.model.arch, run.load_run()["classes"], cfg.input.size
            self.task = cfg.task
            if self.task == "detect":
                from aitawan_trainer.model_export import best_conf_threshold  # noqa: PLC0415

                meta = run.root / "model_meta.json"
                self.anchors = json.loads(meta.read_text(encoding="utf-8")).get("anchors") if meta.is_file() else None
                self.conf = best_conf_threshold(run)
            ck = run.checkpoints / f"{weights}.pt"
            self.run_id, self.label, cfg_device = run.run_id, f"{weights}.pt", cfg.device
        self.device = device or ("cuda" if cfg_device == "cuda" and torch.cuda.is_available() else "cpu")
        if not ck.is_file():
            raise FileNotFoundError(f"{ck} not found - the run has no trained weights yet")
        state = torch_load(ck)["weights"]
        if self.task == "detect":
            from aitawan_trainer.torch_backend.detect_models import build_detector  # noqa: PLC0415

            if self.anchors:
                anchors = [tuple(a) for a in self.anchors]
            elif "anchors" in state:                         # YOLO keeps its anchors in the weights too
                anchors = [tuple(a) for a in state["anchors"].view(-1, 2).tolist()]
            else:
                anchors = None
            self.model = build_detector(self.arch, len(self.classes), self.size, anchors)
        else:
            self.model = build_model(self.arch, len(self.classes), self.size)
        self.model.load_state_dict(state)
        self.model.eval().to(self.device)

    def info(self) -> dict:
        return {"run_id": self.run_id, "weights": self.label, "device": self.device, "classes": self.classes,
                "arch": self.arch, "input": self.size, "task": self.task, "conf_threshold": self.conf}

    @torch.no_grad()
    def predict_paths(self, paths: list[str], batch: int = 16, conf: float | None = None) -> list[dict]:
        """One result per path, in order; an unreadable image gives {"path", "error"} instead of stopping."""
        if self.task == "detect":
            return self._detect_paths(paths, batch, self.conf if conf is None else conf)
        results: list[dict] = []
        for i in range(0, len(paths), batch):
            chunk, tensors, ok = paths[i:i + batch], [], []
            errors: dict[str, str] = {}
            for p in chunk:
                try:
                    tensors.append(load_image(str(p), self.size, None))
                    ok.append(str(p))
                except Exception as exc:  # noqa: BLE001 - reported per image
                    errors[str(p)] = str(exc)
            probs = {}
            if tensors:
                prob = torch.softmax(self.model(torch.stack(tensors).to(self.device)).float(), dim=1).cpu()
                probs = dict(zip(ok, prob, strict=True))
            for p in chunk:
                p = str(p)
                if p in errors:
                    results.append({"path": p, "error": errors[p]})
                    continue
                pr = probs[p]
                k = int(pr.argmax())
                results.append({"path": p, "pred": self.classes[k], "conf": round(float(pr[k]), 4),
                                "probs": {c: round(float(v), 4) for c, v in zip(self.classes, pr, strict=True)}})
        return results


    @torch.no_grad()
    def _detect_paths(self, paths: list[str], batch: int, conf: float) -> list[dict]:
        from aitawan_trainer.detection.augment import eval_sample, unletterbox  # noqa: PLC0415

        results: list[dict] = []
        for i in range(0, len(paths), batch):
            chunk, tensors, metas, errors = paths[i:i + batch], [], [], {}
            for p in chunk:
                try:
                    img = load_rgb(str(p))
                    arr, _, _, (r, px, py) = eval_sample(img, [], self.size)
                    tensors.append(torch.from_numpy(arr.transpose(2, 0, 1).copy()))
                    metas.append((str(p), r, px, py, img.width, img.height))
                except Exception as exc:  # noqa: BLE001
                    errors[str(p)] = f"cannot read image: {exc}"
            dets = {}
            if tensors:
                out = self.model.detect(torch.stack(tensors).to(self.device), conf=conf)
                for o, (p, r, px, py, w, h) in zip(out, metas, strict=True):
                    boxes = unletterbox(o["boxes"].float().cpu().numpy(), r, px, py, w, h)
                    dets[p] = [{"box": [round(float(v), 1) for v in b], "cls": self.classes[int(c)],
                                "conf": round(float(s), 4)}
                               for b, c, s in zip(boxes, o["labels"].cpu().numpy(), o["scores"].float().cpu().numpy(),
                                                  strict=True)]
            for p in chunk:
                p = str(p)
                if p in errors:
                    results.append({"path": p, "error": errors[p]})
                    continue
                objs = dets[p]
                counts: dict[str, int] = {}
                for o in objs:
                    counts[o["cls"]] = counts.get(o["cls"], 0) + 1
                top = max(objs, key=lambda o: o["conf"]) if objs else None
                results.append({"path": p, "objects": objs, "counts": counts,
                                "pred": f"{len(objs)} object" if objs else "ไม่พบ",
                                "conf": top["conf"] if top else 0.0})
        return results


def serve(target: Path | str, *, device: str | None = None, stdin=None, stdout=None) -> int:
    """JSON lines over stdin/stdout so the GUI keeps one process (model loaded once):
    -> {"ready": true, ...info}      <- {"id": 1, "paths": [...]}      -> {"id": 1, "results": [...]}
    <- {"quit": true} or end of input stops the server."""
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout

    def send(obj):
        stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
        stdout.flush()

    try:
        pred = Predictor(target, device=device)
    except Exception as exc:  # noqa: BLE001
        send({"ready": False, "error": f"{type(exc).__name__}: {exc}"})
        return 1
    send({"ready": True, **pred.info()})
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            send({"error": "bad request"})
            continue
        if req.get("quit"):
            break
        try:
            send({"id": req.get("id"), "results": pred.predict_paths(list(req.get("paths", [])),
                                                                     conf=req.get("conf"))})
        except Exception as exc:  # noqa: BLE001 - e.g. CUDA out of memory: keep serving
            send({"id": req.get("id"), "error": f"{type(exc).__name__}: {exc}"})
    return 0


def predict(run_dir: Path, inputs: list[str | Path], *, device: str | None = None, batch: int = 16,
            weights: str = "best") -> dict:
    """``run_dir``: a run folder (uses checkpoints/<weights>.pt) or an export folder (model.json + model.pt)."""
    pred = Predictor(run_dir, device=device, weights=weights)
    results = [r for r in pred.predict_paths([str(f) for f in expand_inputs(inputs)], batch) if "error" not in r]
    return {**pred.info(), "count": len(results), "results": results}
