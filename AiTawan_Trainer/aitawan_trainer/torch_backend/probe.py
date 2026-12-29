"""VRAM check before training: run real training steps with random data and measure the GPU memory.

A measurement (not an estimate) of: model + optimizer state + activations for one micro-batch + AMP +
evaluation forward. The CUDA context and other programs (e.g. the Windows desktop) are accounted for by
comparing against the memory that is FREE right after CUDA starts.
"""

from __future__ import annotations

import gc
import math

import torch

from aitawan_trainer.protocol.config import ARCHS, TrainConfig
from aitawan_trainer.torch_backend.detect_stepper import DetectStepper
from aitawan_trainer.torch_backend.models import build_model, count_parameters
from aitawan_trainer.torch_backend.stepper import TorchStepper, is_oom

SAFETY = 0.95        # use at most 95% of the free memory


def _build(cfg: TrainConfig, n_classes: int):
    if cfg.task == "detect":
        from aitawan_trainer.detection.anchors import default_anchors  # noqa: PLC0415
        from aitawan_trainer.torch_backend.detect_models import anchor_count, build_detector  # noqa: PLC0415

        k = anchor_count(cfg.model.arch)
        return build_detector(cfg.model.arch, n_classes, cfg.input.size,
                              default_anchors(k, cfg.input.size) if k else None)
    return build_model(cfg.model.arch, n_classes, cfg.input.size, mode=cfg.model.mode, k=cfg.model.k)


def _random_targets(batch: int, n_classes: int, size: int, per_image: int = 8) -> list[dict]:
    """Some boxes per image (memory of the loss grows with the number of objects)."""
    g = torch.Generator().manual_seed(0)
    out = []
    for _ in range(batch):
        xy = torch.rand(per_image, 2, generator=g) * size * 0.7
        wh = torch.rand(per_image, 2, generator=g) * size * 0.3 + 8
        out.append({"boxes": torch.cat([xy, (xy + wh).clamp(max=size)], 1),
                    "labels": torch.randint(0, n_classes, (per_image,), generator=g)})
    return out


def _attempt(cfg: TrainConfig, n_classes: int, batch: int, steps: int = 2, flags: dict | None = None) -> int | None:
    """Peak reserved bytes for ``steps`` training steps + one eval forward, or None on out-of-memory.
    ``flags["nan_loss"]`` is set when a forward pass gave a NaN/Inf loss (e.g. fp16 problems of some GPUs)."""
    stepper = model = x = y = data = None
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model = _build(cfg, n_classes)
        kind = DetectStepper if cfg.task == "detect" else TorchStepper
        stepper = kind(model, None, class_names=[str(i) for i in range(n_classes)], device="cuda",
                       precision=cfg.precision, optimizer=cfg.optim.name, lr=cfg.optim.lr,
                       weight_decay=cfg.optim.weight_decay, momentum=cfg.optim.momentum,
                       ema_decay=cfg.ema.decay if cfg.ema.enabled else None, metric=cfg.eval.metric,
                       eval_batch=batch * 2)
        s = cfg.input.size
        if cfg.task == "detect":
            x = torch.rand(batch, 3, s, s)
            y = _random_targets(batch, n_classes, s)
            data = (x, y, None)
        else:
            x = torch.randn(batch, 3, s, s)
            y = torch.randint(0, n_classes, (batch,))
            data = (x, y)
        done = 0
        for _ in range(10):     # AMP may skip the first steps (inf grads): AdamW state appears on a real step
            stepper.zero_grad()
            losses = stepper.forward_backward(data, 1.0)
            if flags is not None and not all(math.isfinite(v) for v in losses.values()):
                flags["nan_loss"] = True
            done += bool(stepper.optimizer_step())
            if done >= steps:
                break
        with torch.no_grad(), stepper._autocast():
            stepper.ema.eval()
            if cfg.task == "detect":
                stepper.ema.detect(torch.rand(batch, 3, s, s, device="cuda"))
            else:
                stepper.ema(torch.randn(batch * 2, 3, s, s, device="cuda"))
        torch.cuda.synchronize()
        peak = int(torch.cuda.max_memory_reserved())
    except Exception as exc:  # noqa: BLE001
        if not _is_oom(exc):
            raise
        peak = None
    finally:
        del stepper, model, x, y
        data = None
        gc.collect()
    if not _empty_cache():
        return None
    return peak


def _is_oom(exc: BaseException) -> bool:
    return type(exc).__name__ == "OutOfMemory" or is_oom(exc)


def _empty_cache() -> bool:
    """torch.cuda.empty_cache(); False when CUDA reports an out-of-memory error here instead.

    CUDA may report an out-of-memory error of earlier GPU work only at the next call (seen on the owner's
    GTX 1650 with torch 2.14: torch.AcceleratorError "CUDA error: out of memory" from empty_cache). That
    attempt did not fit, so the caller treats it as out-of-memory instead of crashing the probe.
    """
    try:
        torch.cuda.empty_cache()
    except Exception as exc:  # noqa: BLE001
        if not _is_oom(exc):
            raise
        return False
    return True


def probe(cfg: TrainConfig, n_classes: int) -> dict:
    info = ARCHS.get(cfg.model.arch, {})
    out = {"arch": cfg.model.arch, "arch_name": info.get("name", cfg.model.arch), "batch": cfg.batch.size,
           "accumulate": cfg.batch.accumulate, "input": cfg.input.size, "precision": cfg.precision,
           "device": cfg.device}
    try:
        out["params_m"] = round(count_parameters(_build(cfg, n_classes)) / 1e6, 2)
    except NotImplementedError as exc:
        return {**out, "ok": False, "code": "MODEL_NOT_AVAILABLE", "message": str(exc)}
    if cfg.device == "cpu":
        return {**out, "ok": True, "code": "CPU", "message": "training on CPU: no VRAM limit (slow)"}
    if not torch.cuda.is_available():
        return {**out, "ok": False, "code": "NO_CUDA", "message": "CUDA is not available"}
    torch.cuda.init()
    torch.backends.cudnn.benchmark = True          # same as training (can use larger workspaces)
    _attempt(cfg, n_classes, 2, steps=1)     # warm-up: load cuDNN / cuBLAS (memory outside the allocator)
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    props = torch.cuda.get_device_properties(0)
    budget = int(free * SAFETY)
    out.update(gpu=props.name, total_mb=round(total / 2 ** 20), free_mb=round(free / 2 ** 20),
               budget_mb=round(budget / 2 ** 20))
    # Windows drivers may move GPU memory into "shared GPU memory" (system RAM) instead of reporting
    # out-of-memory (NVIDIA "CUDA - Sysmem Fallback Policy"): a too-big attempt then runs 10-100x slower and
    # the probe seems to hang. Capping PyTorch's allocator at the budget makes such an attempt fail fast with
    # an out-of-memory error. The cap applies to this process only and is removed again below.
    _cap_memory(budget, total)
    try:
        flags: dict = {}
        peak = _attempt(cfg, n_classes, cfg.batch.size, flags=flags)
        if peak is not None:
            out["peak_mb"] = round(peak / 2 ** 20)
        if flags.get("nan_loss"):
            return {**out, "ok": False, "code": "NAN_LOSS",
                    "message": f"loss was NaN/Inf in a test step with precision {cfg.precision}"}
        if peak is not None and peak <= budget:
            return {**out, "ok": True, "code": "OK", "usage": round(peak / budget, 3)}
        # does not fit: find the largest micro-batch that fits (halving)
        max_batch = None
        b = cfg.batch.size // 2
        while b >= (2 if cfg.model.arch.startswith("ssdlite") else 1):
            p = _attempt(cfg, n_classes, b)
            if p is not None and p <= budget:
                max_batch = b
                out["max_batch_peak_mb"] = round(p / 2 ** 20)
                break
            b //= 2
        return {**out, "ok": False, "code": "VRAM_NOT_ENOUGH", "max_batch": max_batch}
    finally:
        _cap_memory(None, total)


def _cap_memory(budget: int | None, total: int) -> None:
    """Limit PyTorch's CUDA allocator to ``budget`` bytes (None = no limit, the PyTorch default)."""
    fraction = 1.0 if budget is None else min(1.0, max(budget, 1) / total)
    torch.cuda.set_per_process_memory_fraction(fraction)
