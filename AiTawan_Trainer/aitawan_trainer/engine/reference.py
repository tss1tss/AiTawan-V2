"""Numpy reference backend: softmax regression + SGD momentum + EMA.

Not a product model. It exists so the whole TrainLoop (checkpoint / resume / OOM / NaN / control / early
stop / test report) can be tested bit-exactly on any PC without PyTorch, and it is what
``aitawan-train selftest --backend numpy`` runs. Fault injection hooks simulate OOM, NaN and crashes.
"""

from __future__ import annotations

import numpy as np

from aitawan_trainer.engine.loop import EvalResult, OutOfMemory
from aitawan_trainer.engine.sampler import sample_rng
from aitawan_trainer.metrics import classification_metrics, confusion_matrix


def make_blobs(n: int, n_classes: int, dim: int, seed: int, spread: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 3, size=(n_classes, dim))
    y = rng.integers(0, n_classes, size=n)
    x = centers[y] + rng.normal(0, spread, size=(n, dim))
    return x.astype(np.float64), y.astype(np.int64)


class ArrayData:
    """subset -> (X, y). Training samples get Gaussian noise from sample_rng(seed, epoch, position)."""

    def __init__(self, subsets: dict[str, tuple[np.ndarray, np.ndarray]], seed: int, noise: float = 0.1):
        self.subsets = subsets
        self.seed = seed
        self.noise = noise

    def size(self, subset: str) -> int:
        return len(self.subsets.get(subset, (np.zeros(0),))[0])

    def iter_steps(self, epoch, order, plans):
        x, y = self.subsets["train"]
        for plan in plans:
            micro = []
            for a, b in plan.micro:
                idx = order[a:b]
                xb = x[idx].copy()
                for j, pos in enumerate(range(a, b)):
                    xb[j] += sample_rng(self.seed, epoch, pos).normal(0, self.noise, size=xb.shape[1])
                micro.append((xb, y[idx]))
            yield plan, micro


class NumpyStepper:
    def __init__(self, data: ArrayData, n_classes: int, dim: int, *, seed: int = 0, momentum: float = 0.9,
                 weight_decay: float = 0.0, ema_decay: float | None = 0.9, class_names: list[str] | None = None,
                 metric: str = "macro_f1", oom_above: int | None = None, nan_calls: set[int] | None = None,
                 crash_at_step: int | None = None):
        rng = np.random.default_rng(seed)
        self.data = data
        self.w = rng.normal(0, 0.01, size=(dim, n_classes))
        self.b = np.zeros(n_classes)
        self.vw = np.zeros_like(self.w)
        self.vb = np.zeros_like(self.b)
        self.gw = np.zeros_like(self.w)
        self.gb = np.zeros_like(self.b)
        self.ema_decay = ema_decay
        self.ew, self.eb = self.w.copy(), self.b.copy()
        self.lr = 0.1
        self.momentum = momentum
        self.wd = weight_decay
        self.class_names = class_names or [str(i) for i in range(n_classes)]
        self.metric = metric
        # fault injection (process-local counters, not part of the saved state)
        self.oom_above = oom_above
        self.nan_calls = set(nan_calls or ())   # indexes of forward_backward calls that return NaN
        self.crash_at_step = crash_at_step
        self.calls = 0
        self.steps_done = 0

    # -- training -----------------------------------------------------------------
    def set_lr(self, lr: float) -> None:
        self.lr = lr

    def zero_grad(self) -> None:
        self.gw[:] = 0
        self.gb[:] = 0

    def forward_backward(self, batch, weight: float) -> dict[str, float]:
        x, y = batch
        call = self.calls
        self.calls += 1
        if self.oom_above is not None and len(y) > self.oom_above:
            raise OutOfMemory(f"simulated OOM for micro-batch {len(y)}")
        if self.crash_at_step is not None and self.steps_done == self.crash_at_step:
            raise RuntimeError("simulated crash")
        logits = x @ self.w + self.b
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(axis=1, keepdims=True)
        loss = float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean())
        if call in self.nan_calls:
            loss = float("nan")
        p[np.arange(len(y)), y] -= 1
        p /= len(y)
        self.gw += weight * (x.T @ p)
        self.gb += weight * p.sum(axis=0)
        return {"loss": loss}

    def optimizer_step(self) -> bool:
        self.vw = self.momentum * self.vw + self.gw + self.wd * self.w
        self.vb = self.momentum * self.vb + self.gb
        self.w -= self.lr * self.vw
        self.b -= self.lr * self.vb
        if self.ema_decay is not None:
            d = self.ema_decay
            self.ew = d * self.ew + (1 - d) * self.w
            self.eb = d * self.eb + (1 - d) * self.b
        else:
            self.ew, self.eb = self.w.copy(), self.b.copy()
        self.steps_done += 1
        return True

    def amp_scale(self) -> float | None:
        return None

    # -- evaluation -------------------------------------------------------------------
    def evaluate(self, subset: str) -> EvalResult:
        x, y = self.data.subsets[subset]
        pred = (x @ self.ew + self.eb).argmax(axis=1)
        cm = confusion_matrix(y, pred, len(self.class_names))
        m = classification_metrics(cm, self.class_names)
        return EvalResult(metrics=m, primary=m[self.metric], extra={"confusion_matrix": cm.tolist()})

    def eval_weights(self) -> dict:
        return {"w": self.ew.copy(), "b": self.eb.copy()}

    def load_eval_weights(self, weights: dict) -> None:
        self.ew, self.eb = np.array(weights["w"]), np.array(weights["b"])

    # -- state ---------------------------------------------------------------------------
    def state_dict(self) -> dict:
        return {k: getattr(self, k).copy() for k in ("w", "b", "vw", "vb", "ew", "eb")}

    def load_state_dict(self, state: dict) -> None:
        for k, v in state.items():
            setattr(self, k, np.array(v))

    def memory_info(self) -> dict:
        return {}

    def release_memory(self) -> None:
        pass
