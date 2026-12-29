"""``TrainLoop``: the training loop of engine-gui-design 2.4, independent of PyTorch.

It talks to two small interfaces:

* ``Stepper``  - model + optimizer + AMP + EMA of one backend (``torch_backend.TorchStepper``, or the numpy
  ``reference.NumpyStepper`` used by the tests)
* ``DataSource`` - yields the micro-batches of each optimizer step for a given epoch order

All training state that must survive a restart lives in ``LoopState`` + ``stepper.state_dict()`` and is written
to ``last.pt`` at safe points (after a complete optimizer step): every epoch, every N minutes, on pause /
stop / save_now / Ctrl+C.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from typing import Protocol

from aitawan_trainer import __version__
from aitawan_trainer.engine.checkpoint import CKPT_FORMAT, CheckpointError, CheckpointStore
from aitawan_trainer.engine.sampler import StepPlan, epoch_order, plan_steps, steps_per_epoch
from aitawan_trainer.engine.schedule import EarlyStopper, LRSchedule
from aitawan_trainer.protocol.config import TrainConfig, resume_differences
from aitawan_trainer.protocol.events import EventWriter
from aitawan_trainer.protocol.run import RunDir, read_json, write_json_atomic

STATUS_EVERY_S = 5.0
NAN_STREAK_LIMIT = 3
AMP_SCALE_FLOOR = 1e-4


class OutOfMemory(Exception):
    """Raised by a Stepper when the device ran out of memory (e.g. torch.cuda.OutOfMemoryError)."""


class TrainingFailed(Exception):
    pass


class ResumeRefused(Exception):
    pass


class _Restart(Exception):
    """Internal: state was rolled back to a checkpoint, restart the epoch loop."""


@dataclass
class EvalResult:
    metrics: dict
    primary: float
    extra: dict = field(default_factory=dict)


class Stepper(Protocol):
    def set_lr(self, lr: float) -> None: ...
    def zero_grad(self) -> None: ...
    def forward_backward(self, batch, weight: float) -> dict[str, float]: ...
    def optimizer_step(self) -> bool: ...                 # also updates EMA; False = skipped by AMP
    # optional: def discard_step(self) -> None - step skipped (loss NaN/Inf): drop gradients, undo buffer updates
    def amp_scale(self) -> float | None: ...
    def evaluate(self, subset: str) -> EvalResult: ...    # with the evaluation weights (EMA if enabled)
    def eval_weights(self) -> dict: ...                   # weights used by evaluate() -> best.pt
    def load_eval_weights(self, weights: dict) -> None: ...
    def state_dict(self) -> dict: ...
    def load_state_dict(self, state: dict) -> None: ...
    def memory_info(self) -> dict: ...
    def release_memory(self) -> None: ...


class DataSource(Protocol):
    def size(self, subset: str) -> int: ...
    def iter_steps(self, epoch: int, order, plans: list[StepPlan]) -> Iterator[tuple[StepPlan, list]]: ...


@dataclass
class LoopState:
    epoch: int = 0
    step: int = 0
    samples_in_epoch: int = 0
    elapsed_s: float = 0.0
    micro: int = 1
    lr_scale: float = 1.0
    rollbacks: int = 0
    nan_streak: int = 0
    completed: bool = False
    schedule: dict = field(default_factory=dict)
    early: dict = field(default_factory=dict)
    best: dict | None = None


class TrainLoop:
    def __init__(self, cfg: TrainConfig, run: RunDir, stepper: Stepper, data: DataSource, store: CheckpointStore,
                 events: EventWriter, control, *, dataset_fingerprint: str, primary_metric: str,
                 higher_is_better: bool = True, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        self.cfg = cfg
        self.run = run
        self.stepper = stepper
        self.data = data
        self.store = store
        self.events = events
        self.control = control
        self.fingerprint = dataset_fingerprint
        self.primary = primary_metric
        self.higher = higher_is_better
        self.clock = clock
        self.sleep = sleep
        self.state = LoopState(micro=cfg.batch.size)
        self.schedule: LRSchedule | None = None
        self.early = EarlyStopper(cfg.early_stop.patience, cfg.early_stop.min_delta, higher_is_better)
        self._last_status = -1e9
        self._last_ckpt = 0.0
        self._t_start = 0.0
        self._elapsed_base = 0.0
        self._step_times: list[float] = []
        self._ep_key = -1                      # epoch of the running training-loss average below
        self._ep_sums: dict[str, float] = {}
        self._ep_n = 0

    # ------------------------------------------------------------------ sizes
    @property
    def step_size(self) -> int:
        return self.cfg.batch.effective

    def _spe(self) -> int:
        return steps_per_epoch(self.data.size("train"), self.step_size)

    # ------------------------------------------------------------------ checkpoint
    def _payload(self) -> dict:
        self.state.schedule = self.schedule.state_dict()
        self.state.early = self.early.state_dict()
        self.state.elapsed_s = self._elapsed()
        return {"format": CKPT_FORMAT, "trainer_version": __version__, "config": self.cfg.to_json_dict(),
                "config_hash": self.cfg.config_hash(), "dataset_fingerprint": self.fingerprint,
                "loop": asdict(self.state), "backend": self.stepper.state_dict()}

    def _meta(self, reason: str) -> dict:
        return {"reason": reason, "epoch": self.state.epoch, "step": self.state.step,
                "samples_in_epoch": self.state.samples_in_epoch, "config_hash": self.cfg.config_hash(),
                "dataset_fingerprint": self.fingerprint, "best": self.state.best}

    def save_last(self, reason: str) -> dict:
        t0 = self.clock()
        info = self.store.save_last(self._payload(), self._meta(reason))
        self._last_ckpt = self.clock()
        self.events.emit("checkpoint", file=info["file"], size=info["size"], reason=reason,
                         seconds=round(self._last_ckpt - t0, 3), epoch=self.state.epoch, step=self.state.step)
        self._status(force=True, last_checkpoint=info["saved"])
        return info

    def _epoch_avg(self) -> dict[str, float]:
        """Mean training loss of the current epoch so far (steps since the start or the last resume)."""
        if self._ep_key != self.state.epoch or not self._ep_n:
            return {}
        return {k: round(v / self._ep_n, 6) for k, v in self._ep_sums.items()}

    def _backup(self) -> None:
        """Full copy of last.pt kept in checkpoints/backup (power loss while writing, damaged disk sectors)."""
        try:
            info = self.store.backup_last(f"epoch_{self.state.epoch:04d}", self.cfg.checkpoint.backup_keep)
        except (OSError, CheckpointError) as exc:
            self.events.emit("warning", code="BACKUP_FAILED", epoch=self.state.epoch, step=self.state.step,
                             message=f"backup not written: {exc}")
            return
        self.events.emit("checkpoint", file=f"backup/{info['file']}", size=info["size"], reason="backup",
                         seconds=0, epoch=self.state.epoch, step=self.state.step)

    def _export_current(self) -> None:
        """Current weights (EMA if enabled) as a test model in runs/<id>/exports - training continues."""
        from aitawan_trainer.model_export import finish_export, new_export_dir  # noqa: PLC0415

        try:
            target = new_export_dir(self.run, f"current_ep{self.state.epoch}_step{self.state.step}")
            target.mkdir(parents=True)
            tmp = target / "model.pt.tmp"
            self.store.save_fn({"weights": self.stepper.eval_weights()}, tmp)
            os.replace(tmp, target / "model.pt")
            finish_export(self.run, target, {"kind": "current", "epoch": self.state.epoch, "step": self.state.step,
                                             "samples_in_epoch": self.state.samples_in_epoch,
                                             "best": self.state.best})
        except OSError as exc:
            self.events.emit("warning", code="EXPORT_FAILED", epoch=self.state.epoch, step=self.state.step,
                             message=f"export failed: {exc}")
            return
        self.events.emit("export", path=str(target), epoch=self.state.epoch, step=self.state.step)

    def _restore(self, payload: dict) -> None:
        self.stepper.load_state_dict(payload["backend"])
        self.state = LoopState(**payload["loop"])
        self.schedule = LRSchedule.from_state(self.state.schedule)
        self.early.load_state_dict(self.state.early)

    # ------------------------------------------------------------------ status
    def _elapsed(self) -> float:
        return self._elapsed_base + (self.clock() - self._t_start)

    def _status(self, force: bool = False, **extra) -> None:
        now = self.clock()
        if not force and now - self._last_status < STATUS_EVERY_S:
            return
        self._last_status = now
        total = self.schedule.total_steps if self.schedule else 0
        eta = None
        if self._step_times:
            avg = sum(self._step_times[-50:]) / len(self._step_times[-50:])
            eta = round(avg * max(0, total - self.state.step))
        try:
            self.run.write_status(pid=os.getpid(), epoch=self.state.epoch, epochs=self.cfg.schedule.epochs,
                                  step=self.state.step, total_steps=total,
                                  samples_in_epoch=self.state.samples_in_epoch, best=self.state.best,
                                  micro_batch=self.state.micro, eta_seconds=eta,
                                  elapsed_s=round(self._elapsed(), 1), train_images=self.data.size("train"),
                                  **extra)
        except OSError:
            if force:          # state changes must be written; heartbeats may be skipped once
                raise

    def _set_state(self, state: str, message: str | None = None) -> None:
        self.events.emit("state", state=state, message=message, epoch=self.state.epoch, step=self.state.step)
        self._status(force=True, state=state, message=message)

    # ------------------------------------------------------------------ entry
    def start(self, mode: str = "new", new_epochs: int | None = None) -> str:
        """mode: ``new`` | ``resume`` | ``train_more`` (with ``new_epochs``). Returns the final state."""
        self.store.cleanup_tmp()
        self._t_start = self.clock()
        n_train = self.data.size("train")
        if n_train < 2:
            raise TrainingFailed("the training subset needs at least 2 images")
        if mode == "new":
            spe = self._spe()
            self.schedule = LRSchedule.initial(self.cfg.optim.lr, self.cfg.schedule.epochs * spe,
                                               round(self.cfg.schedule.warmup_epochs * spe),
                                               self.cfg.schedule.kind, self.cfg.schedule.min_lr_ratio)
            self.state = LoopState(micro=self.cfg.batch.size)
            self.events.emit("run_start", config_hash=self.cfg.config_hash(), epochs=self.cfg.schedule.epochs,
                             steps_per_epoch=spe, train_images=n_train, val_images=self.data.size("val"),
                             test_images=self.data.size("test"))
        else:
            self._resume(mode, new_epochs)
        self._elapsed_base = self.state.elapsed_s
        self._last_ckpt = self.clock()
        self._set_state("running")
        try:
            if mode == "new":
                self.save_last("start")     # a point to roll back to if the very first steps go NaN
            result = self._main()
        except KeyboardInterrupt:
            self.save_last("interrupt")
            self._set_state("stopped", "interrupted by Ctrl+C")
            return "stopped"
        except TrainingFailed as exc:
            self.events.emit("error", message=str(exc), epoch=self.state.epoch, step=self.state.step)
            self._set_state("failed", str(exc))
            return "failed"
        except Exception as exc:
            self.events.emit("error", message=f"{type(exc).__name__}: {exc}", epoch=self.state.epoch,
                             step=self.state.step)
            self._set_state("failed", f"{type(exc).__name__}: {exc}")
            raise
        return result

    def _resume(self, mode: str, new_epochs: int | None) -> None:
        payload, meta, used, problems = self.store.load_latest()
        for p in problems:
            self.events.emit("warning", code="CHECKPOINT_FALLBACK", message=p)
        if payload.get("format") != CKPT_FORMAT:
            raise ResumeRefused(f"unknown checkpoint format {payload.get('format')!r}")
        if payload["dataset_fingerprint"] != self.fingerprint:
            raise ResumeRefused("the dataset (labels or split) changed since this run started - "
                                "start a Fine-tune run instead of resuming")
        saved_cfg = payload["config"]
        new_cfg = self.cfg.to_json_dict()
        if mode == "train_more":
            new_cfg = {**new_cfg, "schedule": {**new_cfg["schedule"], "epochs": saved_cfg["schedule"]["epochs"]}}
        diffs = resume_differences(saved_cfg, new_cfg)
        if diffs:
            raise ResumeRefused(f"settings changed that cannot change on resume: {diffs} - start a Fine-tune run")
        self._restore(payload)
        if mode == "resume" and self.state.completed:
            raise ResumeRefused("this run is already completed - use Train more to add epochs")
        if mode == "train_more":
            if not new_epochs or new_epochs <= saved_cfg["schedule"]["epochs"]:
                raise ResumeRefused("train more: the new number of epochs must be larger than the current one")
            self.schedule.extend(self.state.step, new_epochs * self._spe())
            self.state.completed = False
            self.early.bad_epochs = 0
            write_json_atomic(self.run.config_json, self.cfg.to_json_dict())
        entry = {"at": meta.get("saved"), "from": used, "epoch": self.state.epoch, "step": self.state.step,
                 "mode": mode}
        self.run.add_resume(entry)
        self.events.emit("resume", **entry)

    # ------------------------------------------------------------------ main loop
    def _main(self) -> str:
        epochs = self.cfg.schedule.epochs
        while self.state.epoch < epochs:
            try:
                if self._train_epoch() == "stop":
                    return "stopped"
            except _Restart:
                continue
            train_losses = self._epoch_avg()
            self.state.epoch += 1
            self.state.samples_in_epoch = 0
            self.events.emit("epoch_end", epoch=self.state.epoch, step=self.state.step,
                             elapsed_s=round(self._elapsed(), 1), train_losses=train_losses)
            stop_early = self._evaluate_epoch()
            saved = False
            if self.state.epoch % self.cfg.checkpoint.every_epochs == 0 or stop_early or self.state.epoch == epochs:
                self.save_last("epoch")
                saved = True
            b = self.cfg.checkpoint.backup_every_epochs
            if b and self.state.epoch % b == 0:
                if not saved:
                    self.save_last("epoch")
                self._backup()
            k = self.cfg.checkpoint.keep_every_epochs
            if k and self.state.epoch % k == 0:
                self.store.save(f"epoch_{self.state.epoch:04d}", {"weights": self.stepper.eval_weights()},
                                self._meta("keep_every"))
            if stop_early:
                self.events.emit("state", state="early_stop", epoch=self.state.epoch, step=self.state.step,
                                 message=f"no improvement for {self.early.bad_epochs} epoch(s)")
                break
        return self._finish()

    def _train_epoch(self) -> str | None:
        n = self.data.size("train")
        order = epoch_order(n, self.cfg.seed, self.state.epoch)
        while True:
            plans = plan_steps(n, self.state.samples_in_epoch, self.step_size, self.state.micro)
            if not plans:
                return None
            oom = False
            try:
                for plan, micro_batches in self.data.iter_steps(self.state.epoch, order, plans):
                    self._one_step(plan, micro_batches)
                    if self._safe_point() == "stop":
                        return "stop"
                return None
            except OutOfMemory:
                oom = True      # handled below, after the traceback (and the GPU tensors it holds) is gone
            if oom:
                self._oom_fallback()

    def _one_step(self, plan: StepPlan, micro_batches: list) -> None:
        t0 = self.clock()
        lr = self.schedule.lr_at(self.state.step) * self.state.lr_scale
        self.stepper.set_lr(lr)
        self.stepper.zero_grad()
        totals: dict[str, float] = {}
        n = plan.end - plan.start
        for (a, b), batch in zip(plan.micro, micro_batches, strict=True):
            for k, v in self.stepper.forward_backward(batch, (b - a) / n).items():
                totals[k] = totals.get(k, 0.0) + v * (b - a) / n
        scale = self.stepper.amp_scale()
        finite = all(math.isfinite(v) for v in totals.values()) and (scale is None or scale >= AMP_SCALE_FLOOR)
        if finite:
            self.stepper.optimizer_step()
            self.state.nan_streak = 0
            if self._ep_key != self.state.epoch:
                self._ep_key, self._ep_sums, self._ep_n = self.state.epoch, {}, 0
            for k, v in totals.items():
                self._ep_sums[k] = self._ep_sums.get(k, 0.0) + v
            self._ep_n += 1
        else:
            # discard_step() also restores state the forward pass changed (BatchNorm running statistics);
            # steppers without such state only drop the gradients
            getattr(self.stepper, "discard_step", self.stepper.zero_grad)()
            self.state.nan_streak += 1
            self.events.emit("warning", code="NON_FINITE_LOSS", epoch=self.state.epoch, step=self.state.step,
                             message=f"loss not finite ({totals}); step skipped ({self.state.nan_streak})")
            if self.state.nan_streak >= NAN_STREAK_LIMIT:
                self._nan_rollback()
        self.state.step += 1
        self.state.samples_in_epoch = plan.end
        self._step_times.append(self.clock() - t0)
        self.events.step(epoch=self.state.epoch, step=self.state.step, lr=lr,
                         losses={k: round(v, 6) for k, v in totals.items()}, epoch_avg=self._epoch_avg(),
                         samples_in_epoch=self.state.samples_in_epoch, **self.stepper.memory_info())

    def _safe_point(self) -> str | None:
        self._status()
        for cmd in self.control.poll():
            if cmd == "save_now":
                self.save_last("manual")
            elif cmd == "export":
                self._export_current()
            elif cmd == "stop":
                self.save_last("stop")
                self._set_state("stopped", "stopped by user")
                return "stop"
            elif cmd == "pause":
                if self._pause() == "stop":
                    return "stop"
        minutes = self.cfg.checkpoint.every_minutes
        if minutes and self.clock() - self._last_ckpt >= minutes * 60:
            self.save_last("timer")
        return None

    def _pause(self) -> str | None:
        self.save_last("pause")
        self._set_state("paused")
        while True:
            self.sleep(0.5)
            self._status(force=False)
            cmds = self.control.poll()
            if "export" in cmds:
                self._export_current()
            if "stop" in cmds:
                self._set_state("stopped", "stopped by user while paused")
                return "stop"
            if "resume" in cmds:
                self._set_state("running")
                return None

    def _oom_fallback(self) -> None:
        before = self.state.micro
        if not self.cfg.batch.oom_fallback:
            raise TrainingFailed(f"GPU memory is not enough for batch {before} (VRAM_NOT_ENOUGH) - lower the batch "
                                 "size (raise 'accumulate' to keep the effective batch), lower the input size, use "
                                 "fp16, choose a smaller model, or enable automatic batch reduction")
        if before <= 1:
            raise TrainingFailed("GPU memory is not enough even with batch 1 (VRAM_NOT_ENOUGH) - choose a smaller "
                                 "input size or a smaller model")
        self.stepper.zero_grad()
        self.stepper.release_memory()
        self.state.micro = max(1, before // 2)
        acc = -(-self.step_size // self.state.micro)
        self.events.emit("warning", code="OOM_FALLBACK", epoch=self.state.epoch, step=self.state.step,
                         message=f"GPU memory full: batch {before} -> {self.state.micro} "
                                 f"(accumulate {acc}), training continues", micro_batch=self.state.micro)

    def _nan_advice(self) -> str:
        tips = []
        if self.cfg.precision in ("fp16", "bf16"):
            tips.append(f"set precision to fp32 (training runs in {self.cfg.precision} now)")
        tips.append(f"lower the learning rate (now {self.cfg.optim.lr:g})")
        tips.append("check that the images open correctly")
        return "; ".join(tips)

    def _nan_rollback(self) -> None:
        rollbacks = self.state.rollbacks + 1
        lr_scale = self.state.lr_scale * 0.5
        if rollbacks > 1:
            raise TrainingFailed("loss became NaN/Inf again after a rollback (NAN_LOSS) - " + self._nan_advice())
        try:
            payload, _meta, used, _ = self.store.load_latest()
        except Exception as exc:  # noqa: BLE001
            raise TrainingFailed(f"loss became NaN/Inf and there is no checkpoint to roll back to (NAN_LOSS: {exc}) "
                                 "- " + self._nan_advice()) from exc
        self._restore(payload)
        self._ep_key = -1                      # steps after the checkpoint are replayed: restart the average
        self.state.rollbacks = rollbacks
        self.state.lr_scale = lr_scale
        self.state.nan_streak = 0
        self.events.emit("warning", code="NAN_ROLLBACK", epoch=self.state.epoch, step=self.state.step,
                         message=f"loss NaN/Inf {NAN_STREAK_LIMIT}x: rolled back to {used}, learning rate x0.5")
        raise _Restart()

    # ------------------------------------------------------------------ evaluation
    def _evaluate_epoch(self) -> bool:
        if self.data.size("val") == 0 or self.state.epoch % self.cfg.eval.every_epochs:
            return False
        res = self.stepper.evaluate("val")
        improved = self.early.update(res.primary, self.state.epoch)
        if improved:
            self.state.best = {"metric": self.primary, "value": res.primary, "epoch": self.state.epoch}
            self.store.save("best", {"weights": self.stepper.eval_weights(), "metrics": res.metrics},
                            self._meta("best"))
        hist_path = self.run.eval_dir / "val_history.json"
        history = read_json(hist_path)["epochs"] if hist_path.is_file() else []
        history = [h for h in history if h["epoch"] < self.state.epoch]   # after a rollback/resume
        history.append({"epoch": self.state.epoch, "step": self.state.step, "metrics": res.metrics,
                        "primary": res.primary, "is_best": improved})
        write_json_atomic(hist_path, {"metric": self.primary, "epochs": history})
        self.events.emit("eval", subset="val", epoch=self.state.epoch, step=self.state.step, primary=res.primary,
                         metric=self.primary, is_best=improved,
                         metrics={k: v for k, v in res.metrics.items() if not isinstance(v, dict)})
        return self.early.should_stop

    def _finish(self) -> str:
        self.state.completed = True
        if self.state.best is None:           # no val: the final weights are the model
            self.store.save("best", {"weights": self.stepper.eval_weights(), "metrics": {}}, self._meta("final"))
        self.save_last("completed")
        if self.data.size("test"):
            self._set_state("evaluating_test")
            weights_from = "best (val)" if self.data.size("val") else "last (no val subset)"
            best, _ = self.store.load("best")
            self.stepper.load_eval_weights(best["weights"])
            res = self.stepper.evaluate("test")
            report = {"subset": "test", "weights": weights_from, "metric": self.primary, "primary": res.primary,
                      "metrics": res.metrics, "extra": res.extra, "best": self.state.best,
                      "run_id": self.run.run_id, "config_hash": self.cfg.config_hash(),
                      "dataset_fingerprint": self.fingerprint}
            write_json_atomic(self.run.eval_dir / "test_report.json", report)
            self.events.emit("test_report", primary=res.primary, metric=self.primary,
                             path="eval/test_report.json", epoch=self.state.epoch, step=self.state.step)
        self._set_state("completed")
        self.events.emit("run_end", epoch=self.state.epoch, step=self.state.step,
                         elapsed_s=round(self._elapsed(), 1), best=self.state.best)
        return "completed"
