"""``TorchStepper``: the Stepper interface of engine.loop for PyTorch (AMP, GradScaler, EMA, OOM mapping)."""

from __future__ import annotations

import contextlib
import copy
import gc
from collections import OrderedDict

import numpy as np
import torch
from torch import nn

from aitawan_trainer.engine.loop import EvalResult, OutOfMemory
from aitawan_trainer.metrics import classification_metrics, confusion_matrix


def _cpu_clone(state: dict) -> dict:
    out = OrderedDict((k, v.detach().to("cpu", copy=True) if torch.is_tensor(v) else v) for k, v in state.items())
    meta = getattr(state, "_metadata", None)
    if meta is not None:
        out._metadata = meta          # module versions (used by some layers when loading)
    return out


def _native_bf16() -> bool:
    try:
        return torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:                         # older torch without the argument
        return torch.cuda.is_bf16_supported()


def is_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc)
    return isinstance(exc, RuntimeError) and ("out of memory" in msg or "ALLOC_FAILED" in msg)


class TorchStepper:
    def __init__(self, model: nn.Module, data, *, class_names: list[str], device: str, precision: str,
                 optimizer: str, lr: float, weight_decay: float, momentum: float, ema_decay: float | None,
                 metric: str, eval_batch: int):
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"
        self.model = model.to(self.device)
        self.data = data
        self.class_names = class_names
        self.metric = metric
        self.eval_batch = eval_batch
        self.notes: list[str] = []          # emitted as warnings by the session
        if precision == "fp16" and self.cuda:
            self.amp_dtype = torch.float16
        elif precision == "bf16" and self.cuda and not _native_bf16():
            self.amp_dtype = torch.float16
            self.notes.append("this GPU has no native bf16 - using fp16 instead")
        elif precision == "bf16":
            self.amp_dtype = torch.bfloat16
        else:
            self.amp_dtype = None
            if precision != "fp32":
                self.notes.append(f"{precision} is not used on {self.device.type} - training in fp32")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_dtype == torch.float16)
        params = [p for p in self.model.parameters() if p.requires_grad]
        if optimizer == "sgd":
            self.opt = torch.optim.SGD(params, lr=lr, momentum=momentum, nesterov=momentum > 0,
                                       weight_decay=weight_decay)
        else:
            self.opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
        self.loss_fn = nn.CrossEntropyLoss()
        self.ema_decay = ema_decay
        self.ema = copy.deepcopy(self.model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.ema_updates = 0
        self._buffer_backup: list[torch.Tensor] | None = None   # model buffers at the start of the open step

    # -- training --------------------------------------------------------------------
    def set_lr(self, lr: float) -> None:
        for g in self.opt.param_groups:
            g["lr"] = lr

    def zero_grad(self) -> None:
        self.opt.zero_grad(set_to_none=True)

    def _autocast(self):
        if self.amp_dtype is None:           # fp32: no autocast context at all
            return contextlib.nullcontext()
        return torch.autocast(device_type=self.device.type, dtype=self.amp_dtype)

    def _backup_buffers(self) -> None:
        """Copy of the model buffers (BatchNorm running mean/var/count) before the first forward of a step.

        A training forward updates these buffers even when the loss turns out NaN/Inf and the step is skipped.
        Without a restore, one bad batch leaves NaN running statistics in the model (and, through the EMA
        update, in the evaluation weights): evaluation then predicts one class forever although the training
        loss keeps falling (seen with fp16 on the owner's GTX 1650).
        """
        if self._buffer_backup is None:
            self._buffer_backup = [b.detach().clone() for b in self.model.buffers()]

    @torch.no_grad()
    def discard_step(self) -> None:
        """The loop skips this step (loss not finite): drop the gradients and restore the model buffers."""
        self.zero_grad()
        if self._buffer_backup is not None:
            for b, saved in zip(self.model.buffers(), self._buffer_backup, strict=True):
                b.copy_(saved)
        self._buffer_backup = None

    def forward_backward(self, batch, weight: float) -> dict[str, float]:
        x, y = batch
        self.model.train()
        self._backup_buffers()
        message = None
        try:
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)
            with self._autocast():
                loss = self.loss_fn(self.model(x), y)
            self.scaler.scale(loss * weight).backward()
            return {"loss": float(loss.detach())}
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if not is_oom(exc):
                raise
            message = str(exc).splitlines()[0]
        raise OutOfMemory(message)            # raised outside the except block: activations can be freed

    def optimizer_step(self) -> bool:
        before = self.scaler.get_scale() if self.scaler.is_enabled() else None
        message = None
        try:
            self.scaler.step(self.opt)        # AdamW allocates its state here on the first step
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if not is_oom(exc):
                raise
            message = str(exc).splitlines()[0]
        if message is not None:
            raise OutOfMemory(message)
        self.scaler.update()
        self._buffer_backup = None            # the step is done: its buffer updates are kept
        skipped = before is not None and self.scaler.get_scale() < before
        if not skipped:
            self._ema_update()
        return not skipped

    @torch.no_grad()
    def _ema_update(self) -> None:
        self.ema_updates += 1
        if self.ema_decay is None:
            d = 0.0
        else:  # warm-up: short runs are not dominated by the random initial weights
            d = min(self.ema_decay, (1 + self.ema_updates) / (10 + self.ema_updates))
        msd = self.model.state_dict()
        for k, v in self.ema.state_dict().items():
            if not torch.is_tensor(v):                     # extra state (e.g. DINOv2 backbone SHA256)
                continue
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else:
                v.copy_(msd[k])

    def amp_scale(self) -> float | None:
        return self.scaler.get_scale() if self.scaler.is_enabled() else None

    # -- evaluation ------------------------------------------------------------------------
    @torch.no_grad()
    def _predict(self, subset: str, batch: int):
        preds, ys, confs = [], [], []
        for x, y in self.data.eval_loader(subset, batch):
            with self._autocast():
                out = self.ema(x.to(self.device, non_blocking=True))
            prob = torch.softmax(out.float(), dim=1)
            conf, pred = prob.max(dim=1)
            preds.append(pred.cpu().numpy())
            confs.append(conf.cpu().numpy())
            ys.append(y.numpy())
        return preds, ys, confs

    def evaluate(self, subset: str) -> EvalResult:
        self.ema.eval()
        batch = self.eval_batch
        while True:
            retry = False
            try:
                preds, ys, confs = self._predict(subset, batch)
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
        y_true = np.concatenate(ys) if ys else np.zeros(0, np.int64)
        y_pred = np.concatenate(preds) if preds else np.zeros(0, np.int64)
        conf = np.concatenate(confs) if confs else np.zeros(0, np.float32)
        cm = confusion_matrix(y_true, y_pred, len(self.class_names))
        m = classification_metrics(cm, self.class_names)
        paths = [p for p, _ in self.data.items[subset]]
        samples = [{"path": paths[i], "true": int(y_true[i]), "pred": int(y_pred[i]), "conf": round(float(conf[i]), 4)}
                   for i in range(len(y_true))]
        return EvalResult(metrics=m, primary=m[self.metric], extra={"confusion_matrix": cm.tolist(),
                                                                     "class_names": self.class_names,
                                                                     "samples": samples})

    def eval_weights(self) -> dict:
        return _cpu_clone(self.ema.state_dict())

    def load_eval_weights(self, weights: dict) -> None:
        self.ema.load_state_dict(weights)

    # -- state (only tensors / numbers / lists / dicts: loadable with weights_only=True) -----
    def state_dict(self) -> dict:
        rng = {"torch_cpu": torch.get_rng_state()}
        if self.cuda:
            rng["torch_cuda"] = torch.cuda.get_rng_state_all()
        return {"model": _cpu_clone(self.model.state_dict()), "ema": _cpu_clone(self.ema.state_dict()),
                "ema_updates": self.ema_updates, "optimizer": self.opt.state_dict(),
                "scaler": self.scaler.state_dict() if self.scaler.is_enabled() else {}, "rng": rng}

    def load_state_dict(self, state: dict) -> None:
        self._buffer_backup = None
        self.model.load_state_dict(state["model"])
        self.ema.load_state_dict(state["ema"])
        self.ema_updates = int(state["ema_updates"])
        self.opt.load_state_dict(state["optimizer"])
        if state.get("scaler") and self.scaler.is_enabled():
            self.scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["rng"]["torch_cpu"])
        if self.cuda and "torch_cuda" in state["rng"]:
            torch.cuda.set_rng_state_all(state["rng"]["torch_cuda"])

    def memory_info(self) -> dict:
        if not self.cuda:
            return {}
        return {"vram_mb": round(torch.cuda.memory_allocated(self.device) / 2 ** 20),
                "vram_peak_mb": round(torch.cuda.max_memory_allocated(self.device) / 2 ** 20)}

    def release_memory(self) -> None:
        gc.collect()
        if self.cuda:
            torch.cuda.empty_cache()
