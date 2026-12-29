"""Plugin manifest (``plugin.json``) and plugin load-status schemas.

Shared by the Engine (validation while loading) and the UI (display of plugin
status) - no plugin CODE is ever needed to read these.

Example ``plugin.json``::

    {
      "id": "rgb_to_grayscale",
      "name": "RGB to Grayscale",
      "version": "1.0.0",
      "author": "AiTawan Team",
      "description": "Converts color images to grayscale.",
      "sdk_version": ">=1.0,<2.0",
      "entry": "nodes",
      "nodes": ["RgbToGrayscaleNode"],
      "category": "Image Processing",
      "python_requires": ">=3.12",
      "requirements": ["numpy>=1.26"],
      "isolation": "in_process",
      "permissions": [],
      "enabled": true
    }
"""

from __future__ import annotations

import re
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

MANIFEST_FILENAME = "plugin.json"

_ID_RE = re.compile(r"^[a-z][a-z0-9_]{1,63}$")
_NODE_TYPE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{1,127}$")
_VERSION_RE = re.compile(r"^\d+(\.\d+){0,2}([.-]?[A-Za-z0-9.+-]+)?$")
_ENTRY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$")
_SPEC_CLAUSE_RE = re.compile(r"^\s*(==|!=|>=|<=|>|<|~=)\s*([0-9][0-9A-Za-z.]*)\s*$")
_REQ_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(\[[^\]]*\])?\s*(.*)$")


# ---------------------------------------------------------------------------
# Tiny, dependency-free version specifier support (works inside the .exe)
# ---------------------------------------------------------------------------


def parse_version(text: str) -> tuple[int, ...]:
    """'1.2.3' -> (1, 2, 3); non-numeric suffixes are ignored ('1.2rc1' -> (1, 2))."""
    parts: list[int] = []
    for piece in str(text).strip().split("."):
        match = re.match(r"^(\d+)", piece)
        if not match:
            break
        parts.append(int(match.group(1)))
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts)


def version_satisfies(version: str, specifier: str) -> bool:
    """True if ``version`` matches every clause of ``specifier`` (e.g. '>=1.0,<2.0').

    Supports ==, !=, >=, <=, >, < and ~= (compatible release). An empty specifier
    matches everything.
    """
    if not specifier or not specifier.strip():
        return True
    current = parse_version(version)
    for clause in specifier.split(","):
        if not clause.strip():
            continue
        match = _SPEC_CLAUSE_RE.match(clause)
        if not match:
            raise ValueError(f"Invalid version specifier clause: '{clause.strip()}'")
        op, raw = match.groups()
        target = parse_version(raw)
        if op == "==" and not current == target:
            return False
        if op == "!=" and current == target:
            return False
        if op == ">=" and not current >= target:
            return False
        if op == "<=" and not current <= target:
            return False
        if op == ">" and not current > target:
            return False
        if op == "<" and not current < target:
            return False
        if op == "~=":
            depth = max(1, len([p for p in raw.split(".") if p]) - 1)
            if not (current >= target and current[:depth] == target[:depth]):
                return False
    return True


def split_requirement(requirement: str) -> tuple[str, str]:
    """'numpy>=1.26' -> ('numpy', '>=1.26')."""
    match = _REQ_RE.match(requirement)
    if not match:
        raise ValueError(f"Invalid requirement: '{requirement}'")
    return match.group(1), (match.group(3) or "").strip()


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


class PluginManifest(BaseModel):
    """Validated contents of a plugin's ``plugin.json``."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(description="Unique plugin id; must equal the plugin folder name.")
    name: str = Field(min_length=1, max_length=80)
    version: str = Field(description="Plugin version (SemVer).")
    author: str = ""
    description: str = ""
    sdk_version: str = Field(description="Supported AiTawan SDK range, e.g. '>=1.0,<2.0'.")
    entry: str = Field(default="nodes", description="Module (relative to the folder) to import.")
    nodes: list[str] = Field(min_length=1, description="node_types this plugin provides.")
    category: Optional[str] = Field(default=None, description="Default Library category.")
    python_requires: str = ""
    requirements: list[str] = Field(default_factory=list)
    isolation: Literal["in_process", "subprocess"] = "in_process"
    permissions: list[str] = Field(default_factory=list)
    enabled: bool = True
    homepage: str = ""
    license: str = ""
    # Design saved by the Node Builder (lets the box be edited again); ignored by the loader
    builder: Optional[dict] = None

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        if not _ID_RE.match(value):
            raise ValueError(
                "must be 2-64 chars of lowercase letters, digits or '_' and start "
                "with a letter (e.g. 'rgb_to_grayscale')"
            )
        return value

    @field_validator("version")
    @classmethod
    def _check_version(cls, value: str) -> str:
        if not _VERSION_RE.match(value.strip()):
            raise ValueError("must look like '1.0.0'")
        return value.strip()

    @field_validator("sdk_version", "python_requires")
    @classmethod
    def _check_specifier(cls, value: str) -> str:
        version_satisfies("0.0.0", value)  # raises ValueError on bad syntax
        return value.strip()

    @field_validator("entry")
    @classmethod
    def _check_entry(cls, value: str) -> str:
        if not _ENTRY_RE.match(value):
            raise ValueError("must be a dotted module path inside the plugin, e.g. 'nodes'")
        return value

    @field_validator("nodes")
    @classmethod
    def _check_nodes(cls, value: list[str]) -> list[str]:
        for node_type in value:
            if not _NODE_TYPE_RE.match(node_type):
                raise ValueError(f"invalid node_type '{node_type}'")
        if len(set(value)) != len(value):
            raise ValueError("node types must be unique")
        return value

    @field_validator("requirements")
    @classmethod
    def _check_requirements(cls, value: list[str]) -> list[str]:
        for req in value:
            _name, spec = split_requirement(req)
            version_satisfies("0.0.0", spec)
        return value


# ---------------------------------------------------------------------------
# Load status (reported by the Engine via GetPluginStatus)
# ---------------------------------------------------------------------------

PluginState = Literal["loaded", "failed", "disabled", "incompatible"]


class PluginStatus(BaseModel):
    """Outcome of loading one plugin (folder plugin or legacy single file)."""

    id: str
    name: str = ""
    version: str = ""
    path: str = ""
    kind: Literal["package", "legacy_file"] = "package"
    state: PluginState = "failed"
    nodes: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


__all__ = [
    "MANIFEST_FILENAME",
    "PluginManifest",
    "PluginStatus",
    "PluginState",
    "parse_version",
    "version_satisfies",
    "split_requirement",
]
