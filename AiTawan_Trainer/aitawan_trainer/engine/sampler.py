"""Deterministic data order (engine-gui-design 2.5).

* order of epoch ``e`` = permutation from PCG64(seed, e) - rebuilt identically after a resume
* position in the epoch counts SAMPLES, not batches, so a batch-size change (OOM fallback) keeps it valid
* augmentation randomness comes from ``sample_rng(seed, epoch, position)`` - independent of worker count
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

AUG_STREAM = 0xA06


def epoch_order(n: int, seed: int, epoch: int) -> np.ndarray:
    return np.random.Generator(np.random.PCG64([seed, epoch])).permutation(n)


def sample_rng(seed: int, epoch: int, position: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64([seed, epoch, position, AUG_STREAM]))


@dataclass(frozen=True)
class StepPlan:
    start: int                       # first position (inclusive) in the epoch order
    end: int                         # last position (exclusive)
    micro: list[tuple[int, int]]     # (start, end) positions of each micro-batch


def epoch_end_position(n: int, step_size: int) -> int:
    """Samples used per epoch: a trailing step with a single sample is dropped (BatchNorm needs >= 2)."""
    tail = n % step_size
    return n - 1 if tail == 1 and n > 1 else n


def steps_per_epoch(n: int, step_size: int) -> int:
    end = epoch_end_position(n, step_size)
    return -(-end // step_size)


def plan_steps(n: int, start: int, step_size: int, micro_size: int) -> list[StepPlan]:
    end_all = epoch_end_position(n, step_size)
    if start % step_size and start < end_all:
        raise ValueError(f"resume position {start} is not at an optimizer-step boundary ({step_size})")
    plans = []
    for s in range(start, end_all, step_size):
        e = min(s + step_size, end_all)
        micro = [(m, min(m + micro_size, e)) for m in range(s, e, micro_size)]
        plans.append(StepPlan(s, e, micro))
    return plans
