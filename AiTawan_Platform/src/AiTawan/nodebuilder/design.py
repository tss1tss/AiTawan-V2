"""What the Node Builder knows about a box: its design (name, ports, settings) and checks.

Pure Python + the shared schemas only (no Qt, no Engine), so the UI may import it
(AGENTS.md rule 2) and it can be unit-tested without a display.
"""

from __future__ import annotations

import keyword
import re
from dataclasses import dataclass
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from AiTawan.messages.schemas import ParamSpec

BUILDER_FORMAT = 1  # version of the "builder" block stored in plugin.json

TemplateKind = Literal["image", "data", "router", "blank"]


@dataclass(frozen=True)
class TemplateInfo:
    kind: str
    title: str
    summary: str
    inputs: int
    outputs: int
    min_outputs: int


TEMPLATES: dict[str, TemplateInfo] = {
    "image": TemplateInfo(
        "image", "Image processing",
        "Reads the image (msg.img), changes it in process_image() and sends the new image on.",
        1, 1, 1,
    ),
    "data": TemplateInfo(
        "data", "Data processing",
        "Reads / writes msg.payload (e.g. results of an AI model box); the image passes through.",
        1, 1, 1,
    ),
    "router": TemplateInfo(
        "router", "Routing (several outputs)",
        "Sends each message to ONE output, e.g. OK -> output 1, NG -> output 2.",
        1, 2, 2,
    ),
    "blank": TemplateInfo(
        "blank", "Blank",
        "Minimal box: process() passes the message on unchanged. Write everything yourself.",
        1, 1, 0,
    ),
}

# Setting types the settings dialog can show (ui/settings/settings_dialog.py)
PARAM_TYPES: dict[str, str] = {
    "str": "Text",
    "int": "Whole number",
    "float": "Decimal number",
    "bool": "On / Off",
    "select": "Choice list",
    "file": "File",
    "folder": "Folder",
    "code": "Code / long text",
}

MAX_OUTPUTS = 8
MAX_INPUTS = 1  # the Engine has one input per box (single-wire dataflow)

_PLUGIN_ID_RE = re.compile(r"^[a-z][a-z0-9_]{1,63}$")
_NODE_TYPE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{1,127}$")
_PARAM_RE = re.compile(r"^[a-z_][a-z0-9_]{0,63}$")
_VERSION_RE = re.compile(r"^\d+(\.\d+){0,2}$")
# Names used by the generated code; a setting with one of these keys would shadow them
_RESERVED_PARAMS = {"msg", "self", "frame", "settings", "result", "images", "np", "out"}


# What an output sends (used by the generated code; routing boxes send the message to ONE output)
OUTPUT_CONTENTS: dict[str, str] = {
    "result": "Result of this box (changed image / data)",
    "original": "Original message, as it arrived (original image)",
}

_PORT_KEY_RE = re.compile(r"^[a-z_][a-z0-9_]{0,31}$")


class PortDesign(BaseModel):
    """One input or output of the box: name used in code, label on the canvas, what it carries."""

    model_config = ConfigDict(extra="ignore")

    key: str = ""
    label: str = ""
    description: str = ""
    content: Literal["result", "original"] = "result"  # outputs only

    def info(self) -> dict[str, str]:
        return {"key": self.key, "label": self.label or self.key, "description": self.description}


def _default_input() -> PortDesign:
    return PortDesign(key="input", label="Input",
                      description="Message from the previous box: image in msg.img, data in msg.payload")


_DEFAULT_OUTPUTS: dict[str, list[PortDesign]] = {
    "image": [PortDesign(key="result", label="Result", description="Processed image (msg.img) + data")],
    "data": [PortDesign(key="result", label="Result", description="Message with the data of this box in msg.payload")],
    "router": [
        PortDesign(key="ok", label="OK", description="Messages that pass the check"),
        PortDesign(key="ng", label="NG", description="Messages that fail the check"),
    ],
    "blank": [PortDesign(key="out", label="Output", description="")],
}


def fit_ports(template: str, ports: list[PortDesign], count: int, inputs: bool = False) -> list[PortDesign]:
    """Port list with exactly ``count`` entries: keeps the given ones, adds defaults, drops extras."""
    out = [p.model_copy(deep=True) for p in ports[:count]]
    defaults = [_default_input()] if inputs else _DEFAULT_OUTPUTS.get(template, [])
    taken = {p.key for p in out}
    while len(out) < count:
        i = len(out)
        cand = defaults[i].model_copy(deep=True) if i < len(defaults) else None
        if cand is None or cand.key in taken:
            n = i + 1
            while f"out_{n}" in taken or f"in_{n}" in taken:
                n += 1
            cand = PortDesign(key=f"in_{n}" if inputs else f"out_{n}",
                              label=f"Input {n}" if inputs else f"Output {n}")
        taken.add(cand.key)
        out.append(cand)
    return out


class NodeDesign(BaseModel):
    """Everything the Node Builder generates a plugin from (stored in plugin.json "builder")."""

    model_config = ConfigDict(extra="ignore")

    format: int = BUILDER_FORMAT
    template: TemplateKind = "image"
    name: str = ""
    node_type: str = ""
    plugin_id: str = ""
    category: str = "Plugins"
    description: str = ""
    author: str = ""
    version: str = "1.0.0"
    inputs: int = 1
    outputs: int = 1
    params: list[ParamSpec] = Field(default_factory=list)
    input_ports: list[PortDesign] = Field(default_factory=list)
    output_ports: list[PortDesign] = Field(default_factory=list)
    icon: str = ""  # file name inside the plugin's icons\ folder ("" = generated icon)

    def fitted_inputs(self) -> list[PortDesign]:
        return fit_ports(self.template, self.input_ports, self.inputs, inputs=True)

    def fitted_outputs(self) -> list[PortDesign]:
        return fit_ports(self.template, self.output_ports, self.outputs)

    def as_builder_block(self) -> dict[str, Any]:
        data = self.model_dump()
        data["params"] = [clean_param(p) for p in self.params]
        return data


def clean_param(param: ParamSpec) -> dict[str, Any]:
    """ParamSpec as stored / generated: only the fields that were set (no runtime 'value')."""
    data = param.model_dump(exclude_none=True)
    data.pop("value", None)
    if data.get("label") == data.get("name"):
        data.pop("label", None)
    for key in ("description", "widget"):
        if data.get(key) == "":
            data.pop(key)
    if not data.get("options"):
        data.pop("options", None)
    return data


# ---------------------------------------------------------------------------
# Names
# ---------------------------------------------------------------------------


def _words(text: str) -> list[str]:
    return [w for w in re.split(r"[^A-Za-z0-9]+", text) if w]


def suggest_node_type(name: str) -> str:
    """'Edge detect 2' -> 'EdgeDetect2Node' (ASCII only; Thai names give '' -> user types one)."""
    words = _words(name)
    if not words:
        return ""
    base = "".join(w[:1].upper() + w[1:] for w in words)
    if base[0].isdigit():
        base = "N" + base
    return base if base.endswith("Node") else base + "Node"


def suggest_plugin_id(name: str) -> str:
    """'Edge detect 2' -> 'edge_detect_2'."""
    words = [w.lower() for w in _words(name)]
    pid = "_".join(words)
    if pid and not pid[0].isalpha():
        pid = "p_" + pid
    return pid[:64]


def suggest_param_name(label: str, taken: set[str]) -> str:
    base = "_".join(w.lower() for w in _words(label)) or "setting"
    if base[0].isdigit():
        base = "s_" + base
    base = base[:60]
    name, i = base, 2
    while name in taken or name in _RESERVED_PARAMS or keyword.iskeyword(name):
        name, i = f"{base}_{i}", i + 1
    return name


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def coerce_default(param: ParamSpec) -> Any:
    """Default value converted to the setting's type (raises ValueError if impossible)."""
    value = param.default
    ptype = param.type
    if ptype == "int":
        if value in (None, ""):
            return 0
        if isinstance(value, bool):
            raise ValueError("must be a whole number")
        if isinstance(value, float) and not value.is_integer():
            raise ValueError("must be a whole number")
        return int(str(value).strip()) if isinstance(value, str) else int(value)
    if ptype == "float":
        if value in (None, ""):
            return 0.0
        if isinstance(value, bool):
            raise ValueError("must be a number")
        return float(value)
    if ptype == "bool":
        if isinstance(value, str):
            low = value.strip().lower()
            if low in ("true", "on", "1", "yes"):
                return True
            if low in ("false", "off", "0", "no", ""):
                return False
            raise ValueError("must be on or off")
        return bool(value)
    if ptype == "select":
        options = list(param.options or [])
        if value in (None, "") and options:
            return options[0]
        if str(value) not in options:
            raise ValueError("must be one of the choices")
        return str(value)
    return "" if value is None else str(value)


def validate_design(
    design: NodeDesign,
    existing_node_types: Optional[set[str]] = None,
    existing_plugin_ids: Optional[set[str]] = None,
) -> list[str]:
    """Readable problems; an empty list means the design can be generated."""
    errors: list[str] = []
    if not design.name.strip():
        errors.append("Name: enter the name shown on the box.")
    elif len(design.name) > 80:
        errors.append("Name: at most 80 characters.")
    if not _NODE_TYPE_RE.match(design.node_type or ""):
        errors.append("Node type: English letters, digits and _ only, starting with a letter "
                      "(e.g. EdgeDetectNode).")
    elif existing_node_types and design.node_type in existing_node_types:
        errors.append(f"Node type: '{design.node_type}' is already used by another box.")
    if not _PLUGIN_ID_RE.match(design.plugin_id or ""):
        errors.append("Folder name: 2-64 lowercase letters, digits or _, starting with a letter "
                      "(e.g. edge_detect).")
    elif existing_plugin_ids and design.plugin_id in existing_plugin_ids:
        errors.append(f"Folder name: a plugin '{design.plugin_id}' already exists.")
    if not _VERSION_RE.match(design.version or ""):
        errors.append("Version: numbers like 1.0.0.")
    if not (design.category or "").strip():
        errors.append("Category: enter a library group (e.g. Image Processing).")
    if not 0 <= design.inputs <= MAX_INPUTS:
        errors.append(f"Inputs: 0 or {MAX_INPUTS}.")
    info = TEMPLATES[design.template]
    if not info.min_outputs <= design.outputs <= MAX_OUTPUTS:
        errors.append(f"Outputs: {info.min_outputs} to {MAX_OUTPUTS} for the '{info.title}' template.")

    for kind, ports in (("Input", design.fitted_inputs()), ("Output", design.fitted_outputs())):
        keys: set[str] = set()
        for i, port in enumerate(ports, start=1):
            where = f"{kind} {i} ({port.label or port.key or '?'})"
            if not _PORT_KEY_RE.match(port.key or "") or keyword.iskeyword(port.key):
                errors.append(f"{where}: name must be lowercase English letters, digits or _ "
                              "(e.g. result).")
            elif port.key in keys:
                errors.append(f"{where}: name '{port.key}' is used twice.")
            keys.add(port.key)

    seen: set[str] = set()
    for i, param in enumerate(design.params, start=1):
        label = param.label or param.name or f"#{i}"
        where = f"Setting {i} ({label})"
        if not _PARAM_RE.match(param.name or "") or keyword.iskeyword(param.name):
            errors.append(f"{where}: key must be lowercase English letters, digits or _ "
                          "(e.g. threshold).")
        elif param.name in _RESERVED_PARAMS:
            errors.append(f"{where}: key '{param.name}' is reserved, choose another.")
        elif param.name in seen:
            errors.append(f"{where}: key '{param.name}' is used twice.")
        seen.add(param.name)
        if param.type not in PARAM_TYPES:
            errors.append(f"{where}: unknown type '{param.type}'.")
            continue
        if param.type == "select" and not [o for o in (param.options or []) if str(o).strip()]:
            errors.append(f"{where}: a choice list needs at least one choice.")
            continue
        try:
            default = coerce_default(param)
        except (TypeError, ValueError) as exc:
            errors.append(f"{where}: default {exc}.")
            continue
        if param.type in ("int", "float"):
            lo, hi = param.min_value, param.max_value
            if lo is not None and hi is not None and lo > hi:
                errors.append(f"{where}: minimum is larger than maximum.")
            elif (lo is not None and default < lo) or (hi is not None and default > hi):
                errors.append(f"{where}: default is outside minimum / maximum.")
    return errors


def normalized(design: NodeDesign) -> NodeDesign:
    """Copy with defaults converted to their types and blank texts stripped (call after validate)."""
    out = design.model_copy(deep=True)
    out.name = out.name.strip()
    out.category = out.category.strip()
    out.description = out.description.strip()
    out.author = out.author.strip()
    params = []
    for p in out.params:
        q = p.model_copy(deep=True)
        if q.type == "select":
            q.options = [str(o).strip() for o in (q.options or []) if str(o).strip()]
        else:
            q.options = None
        q.default = coerce_default(q)
        q.value = None
        if q.type not in ("int", "float"):
            q.min_value = q.max_value = q.step = None
        params.append(q)
    out.params = params
    out.input_ports = [p.model_copy(update={"label": (p.label or p.key).strip(),
                                            "description": p.description.strip()})
                       for p in out.fitted_inputs()]
    out.output_ports = [p.model_copy(update={"label": (p.label or p.key).strip(),
                                             "description": p.description.strip()})
                        for p in out.fitted_outputs()]
    return out


__all__ = [
    "BUILDER_FORMAT", "MAX_INPUTS", "MAX_OUTPUTS", "PARAM_TYPES", "TEMPLATES",
    "OUTPUT_CONTENTS", "NodeDesign", "PortDesign", "TemplateInfo", "clean_param", "fit_ports", "coerce_default", "normalized",
    "suggest_node_type", "suggest_param_name", "suggest_plugin_id", "validate_design",
]
