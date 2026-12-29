"""Learning-rate schedule as a list of segments (saved in every checkpoint).

Segment 0: linear warmup (10% -> 100% of base lr) then cosine (or constant) down to ``min_ratio``.
"Train more" appends a segment: cosine from the current lr down to min over the added steps, so the lr
does not jump back up (engine-gui-design 3.5).
"""

from __future__ import annotations

import math


class LRSchedule:
    def __init__(self, segments: list[dict]):
        if not segments:
            raise ValueError("schedule needs at least one segment")
        self.segments = [dict(s) for s in segments]

    @classmethod
    def initial(cls, base_lr: float, total_steps: int, warmup_steps: int, kind: str = "cosine",
                min_ratio: float = 0.01) -> LRSchedule:
        return cls([{"start": 0, "end": max(1, total_steps), "kind": kind, "base": base_lr,
                     "warmup": min(warmup_steps, max(0, total_steps - 1)), "from_ratio": 1.0,
                     "min_ratio": min_ratio}])

    def extend(self, current_step: int, new_total_steps: int) -> None:
        if new_total_steps <= self.segments[-1]["end"]:
            raise ValueError("train more: the new total must be larger than the current one")
        last = self.segments[-1]
        ratio = self.lr_at(current_step) / last["base"]
        self.segments.append({"start": current_step, "end": new_total_steps, "kind": "cosine", "base": last["base"],
                              "warmup": 0, "from_ratio": ratio, "min_ratio": last["min_ratio"]})

    @property
    def total_steps(self) -> int:
        return self.segments[-1]["end"]

    def lr_at(self, step: int) -> float:
        seg = self.segments[0]
        for s in self.segments:
            if step >= s["start"]:
                seg = s
        base, start, end = seg["base"], seg["start"], seg["end"]
        local = step - start
        if seg["warmup"] and local < seg["warmup"]:
            return base * (0.1 + 0.9 * local / seg["warmup"])
        if seg["kind"] == "constant":
            return base * seg["from_ratio"]
        span = max(1, end - start - seg["warmup"])
        t = min(1.0, max(0.0, (local - seg["warmup"]) / span))
        hi, lo = seg["from_ratio"], seg["min_ratio"]
        return base * (lo + (hi - lo) * 0.5 * (1 + math.cos(math.pi * t)))

    def state_dict(self) -> dict:
        return {"segments": [dict(s) for s in self.segments]}

    @classmethod
    def from_state(cls, state: dict) -> LRSchedule:
        return cls(state["segments"])


class EarlyStopper:
    def __init__(self, patience: int, min_delta: float = 0.0, higher_is_better: bool = True):
        self.patience = patience
        self.min_delta = min_delta
        self.higher = higher_is_better
        self.best: float | None = None
        self.best_epoch: int | None = None
        self.bad_epochs = 0

    def update(self, value: float, epoch: int) -> bool:
        """Returns True when ``value`` is a new best."""
        if value != value:  # NaN never improves
            self.bad_epochs += 1
            return False
        better = (self.best is None or
                  (value > self.best + self.min_delta if self.higher else value < self.best - self.min_delta))
        if better:
            self.best, self.best_epoch, self.bad_epochs = value, epoch, 0
        else:
            self.bad_epochs += 1
        return better

    @property
    def should_stop(self) -> bool:
        return self.patience > 0 and self.bad_epochs >= self.patience

    def state_dict(self) -> dict:
        return {"best": self.best, "best_epoch": self.best_epoch, "bad_epochs": self.bad_epochs}

    def load_state_dict(self, s: dict) -> None:
        self.best, self.best_epoch, self.bad_epochs = s["best"], s["best_epoch"], s["bad_epochs"]
