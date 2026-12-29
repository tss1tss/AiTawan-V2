"""Run folder ``<project>/runs/<run_id>/`` (engine-gui-design 1.2 / 1.4 / 2.7).

Everything the GUI needs is in files, so it can reconnect after a restart or show a crashed run.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from aitawan_trainer.protocol.config import TrainConfig

RUN_SCHEMA = "aitawan-run/1"
STATES = ("created", "running", "paused", "stopped", "evaluating_test", "completed", "failed", "interrupted")
ACTIVE_STATES = ("preparing", "running", "paused", "evaluating_test")
HEARTBEAT_STALE_SECONDS = 60


def now_iso() -> str:
    return datetime.now(UTC).astimezone().isoformat(timespec="seconds")


def replace_retry(src: Path, dst: Path, attempts: int = 200, delay: float = 0.05) -> None:
    """os.replace that retries on Windows when another process has ``dst`` open for a moment
    (e.g. the GUI reading status.json while the trainer rewrites it)."""
    for i in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(delay)


def write_json_atomic(path: Path, data: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
        f.flush()
        os.fsync(f.fileno())
    replace_retry(tmp, path)


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def make_run_id(task: str, arch: str, when: datetime | None = None) -> str:
    when = when or datetime.now()
    return f"{when:%Y%m%d-%H%M}_{task}_{re.sub(r'[^A-Za-z0-9.-]+', '-', arch)}"


@dataclass(frozen=True)
class RunDir:
    root: Path

    @property
    def run_json(self) -> Path:
        return self.root / "run.json"

    @property
    def config_json(self) -> Path:
        return self.root / "config.json"

    @property
    def status_json(self) -> Path:
        return self.root / "status.json"

    @property
    def events(self) -> Path:
        return self.root / "train_log.jsonl"

    @property
    def env_json(self) -> Path:
        return self.root / "env.json"

    @property
    def checkpoints(self) -> Path:
        return self.root / "checkpoints"

    @property
    def eval_dir(self) -> Path:
        return self.root / "eval"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    @property
    def control_json(self) -> Path:
        return self.root / "control.json"

    @property
    def run_id(self) -> str:
        return self.root.name

    # -- files -----------------------------------------------------------------
    def load_run(self) -> dict:
        return read_json(self.run_json)

    def load_config(self) -> TrainConfig:
        return TrainConfig.model_validate(read_json(self.config_json))

    def read_status(self) -> dict:
        try:
            return read_json(self.status_json)
        except (OSError, json.JSONDecodeError):
            return {"state": "created"}

    def write_status(self, **fields) -> dict:
        status = self.read_status()
        status.update(fields)
        status["heartbeat"] = now_iso()
        write_json_atomic(self.status_json, status)
        return status

    def add_resume(self, entry: dict) -> None:
        run = self.load_run()
        run.setdefault("resumes", []).append(entry)
        write_json_atomic(self.run_json, run)


def create_run(project_root: Path, config: TrainConfig, *, dataset_fingerprint: str, split_sha256: dict,
               classes: list[str], kind: str = "new", parent_run: str | None = None,
               trainer_version: str = "", run_id: str | None = None) -> RunDir:
    runs = Path(project_root) / "runs"
    base = run_id or make_run_id(config.task, config.model.arch)
    rid, n = base, 1
    while (runs / rid).exists():
        n += 1
        rid = f"{base}-{n}"
    rd = RunDir(runs / rid)
    for d in (rd.checkpoints, rd.eval_dir, rd.logs):
        d.mkdir(parents=True, exist_ok=True)
    write_json_atomic(rd.config_json, config.to_json_dict())
    write_json_atomic(rd.run_json, {
        "schema": RUN_SCHEMA, "run_id": rid, "created": now_iso(), "kind": kind, "parent_run": parent_run,
        "task": config.task, "arch": config.model.arch, "config_hash": config.config_hash(),
        "split": {"name": config.split, "sha256": split_sha256}, "dataset_fingerprint": dataset_fingerprint,
        "classes": classes, "trainer_version": trainer_version, "resumes": [],
    })
    rd.write_status(state="created", pid=None, epoch=0, epochs=config.schedule.epochs, step=0)
    return rd


def pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    if os.name == "nt":
        import ctypes  # noqa: PLC0415

        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(handle)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def effective_state(status: dict, *, now: datetime | None = None) -> str:
    """``interrupted`` when the status still says active but the heartbeat is old AND the process is gone."""
    state = status.get("state", "created")
    if state not in ACTIVE_STATES:
        return state
    try:
        hb = datetime.fromisoformat(status["heartbeat"])
    except (KeyError, ValueError):
        return "interrupted"
    now = now or datetime.now(UTC)
    if now - hb > timedelta(seconds=HEARTBEAT_STALE_SECONDS) and not pid_alive(status.get("pid")):
        return "interrupted"
    return state


def list_runs(project_root: Path) -> list[dict]:
    out = []
    runs = Path(project_root) / "runs"
    if not runs.is_dir():
        return out
    for d in sorted(runs.iterdir()):
        rd = RunDir(d)
        if not rd.run_json.is_file():
            continue
        run = rd.load_run()
        status = rd.read_status()
        out.append({"run_id": run["run_id"], "task": run.get("task"), "arch": run.get("arch"),
                    "split": run.get("split", {}).get("name"), "state": effective_state(status),
                    "best": status.get("best"), "created": run.get("created")})
    return out
