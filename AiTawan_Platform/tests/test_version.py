"""One version number: pyproject.toml == AiTawan.__version__ (four numbers, see docs/DECISIONS.md)."""

import re
import tomllib
from pathlib import Path

import AiTawan

ROOT = Path(__file__).resolve().parents[1]


def test_pyproject_and_package_version_match():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["version"] == AiTawan.__version__
    assert re.fullmatch(r"\d+\.\d+\.\d+\.\d+", AiTawan.__version__)
