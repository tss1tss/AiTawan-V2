"""Where the iCamera source code is (the installer lives in its own folder).

Default layout (E:\\dev\\AiTawan_V<version>):
    ..\\..\\AiTawan_iCamera               source code (run_icamera.py, src\\icamera, plugin\\icamera, tests)
    ..\\..\\AiTawan_Installer\\icamera    this folder: build script, installer script, outputs
Another location: set AITAWAN_ICAMERA_SRC to the source folder before building.
"""

from __future__ import annotations

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE_ROOT = Path(os.environ.get("AITAWAN_ICAMERA_SRC") or HERE.parents[1] / "AiTawan_iCamera").resolve()


def check_source() -> Path:
    if not (SOURCE_ROOT / "run_icamera.py").is_file() or not (SOURCE_ROOT / "plugin" / "icamera").is_dir():
        raise SystemExit(f"[ERROR] iCamera source not found at {SOURCE_ROOT}\n"
                         "        Set AITAWAN_ICAMERA_SRC to the source folder (the one with run_icamera.py).")
    return SOURCE_ROOT
