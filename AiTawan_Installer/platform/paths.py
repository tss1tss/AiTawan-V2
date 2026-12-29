"""Where the AiTawan Platform source code is (the installer lives in its own folder).

Default layout (E:\\dev\\AiTawan_V<version>):
    ..\\..\\AiTawan_Platform               source code (run_app.py, src\\AiTawan, examples, tests)
    ..\\..\\AiTawan_Installer\\platform    this folder: build scripts, installer script, outputs

Also found: archive layout (E:\\AiTawan\\V_x: ..\\..\\platform) and the old dev layout
(E:\\dev\\AiTawan_installer\\platform + E:\\dev\\AiTawan\\V1.0.0.1).
Another location: set AITAWAN_PLATFORM_SRC to the source folder before building.
"""

from __future__ import annotations

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent


SOURCE_CANDIDATES = (
    HERE.parents[1] / "AiTawan_Platform",       # E:\\dev\\AiTawan_V2.0.0.0\\{AiTawan_Installer\\platform, AiTawan_Platform}
    HERE.parents[1] / "platform",               # E:\\AiTawan\\V_x\\{installer\\platform, platform}
    HERE.parents[1] / "AiTawan" / "V1.0.0.1",    # E:\\dev\\{AiTawan_installer\\platform, AiTawan\\V1.0.0.1}
)


def _default_source() -> Path:
    for candidate in SOURCE_CANDIDATES:
        if (candidate / "run_app.py").is_file():
            return candidate
    return SOURCE_CANDIDATES[0]


SOURCE_ROOT = Path(os.environ.get("AITAWAN_PLATFORM_SRC") or _default_source()).resolve()


def check_source() -> Path:
    if not (SOURCE_ROOT / "run_app.py").is_file() or not (SOURCE_ROOT / "src" / "AiTawan").is_dir():
        raise SystemExit(f"[ERROR] AiTawan Platform source not found at {SOURCE_ROOT}\n"
                         "        Set AITAWAN_PLATFORM_SRC to the source folder (the one with run_app.py).")
    return SOURCE_ROOT
