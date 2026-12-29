"""One version number for the Trainer: pyproject.toml == every package __version__ (see platform DECISIONS.md)."""

import re
import tomllib
from pathlib import Path

import aitawan_dataset
import aitawan_setup
import aitawan_trainer

ROOT = Path(__file__).resolve().parents[1]


def test_pyproject_and_package_versions_match():
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    assert re.fullmatch(r"\d+\.\d+\.\d+\.\d+", version)
    assert aitawan_trainer.__version__ == aitawan_dataset.__version__ == aitawan_setup.__version__ == version
