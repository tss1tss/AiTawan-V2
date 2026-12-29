"""Where the AiTawan Trainer source code is (the installer lives in its own folder).

Default layout (E:\\dev\\AiTawan_V<version>):
    ..\\..\\AiTawan_Trainer               source code (aitawan_trainer, aitawan_dataset, aitawan_setup, tests)
    ..\\..\\AiTawan_Installer\\trainer    this folder: build scripts, installer script, outputs (build\\, Output\\)

Also found: archive layout (E:\\AiTawan\\V_x: ..\\..\\trainer) and the old dev layout
(E:\\dev\\AiTawan_installer\\trainer + E:\\dev\\AiTawan\\aitawan-ml).
Another location: set AITAWAN_TRAINER_SRC to the source folder before building.
"""

from __future__ import annotations

import os
from pathlib import Path

INSTALLER = Path(__file__).resolve().parent


SOURCE_CANDIDATES = (
    INSTALLER.parents[1] / "AiTawan_Trainer",       # E:\\dev\\AiTawan_V2.0.0.0\\{AiTawan_Installer\\trainer, AiTawan_Trainer}
    INSTALLER.parents[1] / "trainer",               # E:\\AiTawan\\V_x\\{installer\\trainer, trainer}
    INSTALLER.parents[1] / "AiTawan" / "aitawan-ml",  # E:\\dev\\{AiTawan_installer\\trainer, AiTawan\\aitawan-ml}
)


def _default_source() -> Path:
    for candidate in SOURCE_CANDIDATES:
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return SOURCE_CANDIDATES[0]


SOURCE_ROOT = Path(os.environ.get("AITAWAN_TRAINER_SRC") or _default_source()).resolve()
BUILD = INSTALLER / "build"


def check_source() -> Path:
    if not (SOURCE_ROOT / "pyproject.toml").is_file() or not (SOURCE_ROOT / "aitawan_trainer").is_dir():
        raise SystemExit(f"[ERROR] AiTawan Trainer source not found at {SOURCE_ROOT}\n"
                         "        Set AITAWAN_TRAINER_SRC to the source folder (the one with pyproject.toml).")
    return SOURCE_ROOT
