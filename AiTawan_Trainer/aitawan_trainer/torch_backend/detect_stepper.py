"""Stepper for object detection: same AMP / EMA / OOM / checkpoint behaviour as TorchStepper, detection loss and
mAP evaluation (aitawan_trainer.detection.metrics)."""

from __future__ import annotations

import numpy as np
import torch

from aitawan_trainer.detection.augment import unletterbox
from aitawan_trainer.detection.metrics import evaluate_detections
from aitawan_trainer.engine.loop import EvalResult, OutOfMemory
from aitawan_trainer.torch_backend.stepper import TorchStepper, is_oom

SAMPLE_CONF = 0.05          # predictions kept per image for the result gallery
SAMPLE_MAX = 100


class DetectStepper(TorchStepper):
    def forward_backward(self, batch, weight: float) -> dict[str, float]:
        x, targets, _ = batch
        self.model.train()
        self._backup_buffers()
        message = None
        try:
            x = x.to(self.device, non_blocking=True)
            targets = [{k: v.to(self.device, non_blocking=True) for k, v in t.items()} for t in targets]
            with self._autocast():
                loss, parts = self.model.loss(x, targets)
            self.scaler.scale(loss * weight).backward()
            return {k: v for k, v in parts.items() if k != "positives"}
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if not is_oom(exc):
                raise
            message = str(exc).splitlines()[0]
        raise OutOfMemory(message)

    @torch.no_grad()
    def _predict(self, subset: str, batch: int):
        preds, gts, metas = [], [], []
        self.ema.eval()
        for x, targets, meta in self.data.eval_loader(subset, batch):
            with self._autocast():
                out = self.ema.detect(x.to(self.device, non_blocking=True))
            for o, t, m in zip(out, targets, meta, strict=True):
                preds.append({"boxes": o["boxes"].float().cpu().numpy(), "scores": o["scores"].float().cpu().numpy(),
                              "labels": o["labels"].cpu().numpy()})
                gts.append({"boxes": t["boxes"].numpy(), "labels": t["labels"].numpy()})
                metas.append(m)
        return preds, gts, metas

    def evaluate(self, subset: str) -> EvalResult:
        batch = self.eval_batch
        while True:
            retry = False
            try:
                preds, gts, metas = self._predict(subset, batch)
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                if not is_oom(exc) or batch == 1:
                    raise
                retry = True
            if not retry:
                break
            self.release_memory()
            batch = max(1, batch // 2)
            self.eval_batch = batch
            self.notes.append(f"evaluation batch reduced to {batch} (GPU memory)")
        m = evaluate_detections(preds, gts, self.class_names)
        paths = [p for p, _ in self.data.items[subset]]
        samples = []
        for p, g, meta in zip(preds, gts, metas, strict=True):
            keep = np.argsort(-p["scores"])[:SAMPLE_MAX]
            keep = keep[p["scores"][keep] >= SAMPLE_CONF]
            args = (meta["r"], meta["px"], meta["py"], meta["w"], meta["h"])
            pb = unletterbox(p["boxes"][keep], *args)
            gb = unletterbox(g["boxes"], *args)
            samples.append({"path": paths[meta["index"]],
                            "gt": [[round(float(v), 1) for v in b] + [int(c)] for b, c in zip(gb, g["labels"],
                                                                                               strict=True)],
                            "pred": [[round(float(v), 1) for v in b] + [int(c), round(float(s), 4)]
                                     for b, c, s in zip(pb, p["labels"][keep], p["scores"][keep], strict=True)]})
        return EvalResult(metrics=m, primary=m[self.metric], extra={"class_names": self.class_names,
                                                                     "samples": samples, "task": "detect"})
