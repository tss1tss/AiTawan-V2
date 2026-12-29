"""Strict Pydantic schemas for AiTawan-Platform node messaging and specifications.

Follows AGENTS.md and SPEC.md:
- Strictly implement ONLY NodeMessage, NodeSpec, and ParamSpec.
- No chat-related schemas.
"""

from typing import Any, Optional
from pydantic import BaseModel, ConfigDict, Field, model_validator


class NodeMessage(BaseModel):
    """Unified message object passed along the single wire between nodes.

    Attributes:
        payload: Dictionary for standard variables, states, and text data.
        img: Shared memory block name where current image frame is stored (or None).
    """

    model_config = ConfigDict(extra="allow")

    payload: dict[str, Any] = Field(
        default_factory=dict,
        description="Standard payload dictionary for variables, states, and text data.",
    )
    img: Optional[str] = Field(
        default=None,
        description="Shared memory block name (shm_name) for image data, or None.",
    )

    def to_dict(self) -> dict[str, Any]:
        """Convert message to standard dictionary representation."""
        return self.model_dump()


class ParamSpec(BaseModel):
    """Specification of a node parameter used to auto-generate Settings Dialog UI.

    Attributes:
        name: Unique identifier for the parameter within the node.
        type: Data type of the parameter (e.g. 'int', 'float', 'str', 'bool', 'code', 'file', 'select').
        default: Default value for the parameter.
        value: Current value of the parameter.
        label: Human-readable display label in the UI dialog.
        description: Description / tooltip for the parameter.
        min_value: Minimum numeric value (for spinboxes/sliders).
        max_value: Maximum numeric value (for spinboxes/sliders).
        step: Increment step for numeric values.
        options: List of choices for dropdown/select widgets.
        widget: Explicit UI widget override (e.g. 'spinbox', 'lineedit', 'checkbox', 'filebrowser', 'code_editor').
    """

    model_config = ConfigDict(extra="allow")

    name: str = Field(description="Parameter key/name identifier")
    type: str = Field(
        default="str",
        description=(
            "Parameter type: 'int', 'float', 'str', 'bool', 'code', 'file', 'folder', 'select', "
            "'text' (multi-line, SDK 1.2). A select may set options_from='connections:<kind>' (SDK 1.2): "
            "its choices are the database connection profiles of the PC."
        ),
    )
    default: Any = Field(default=None, description="Default parameter value")
    value: Any = Field(default=None, description="Current parameter value")
    label: Optional[str] = Field(
        default=None, description="Label displayed in the settings form"
    )
    description: Optional[str] = Field(
        default=None, description="Help text or tooltip"
    )
    min_value: Optional[float] = Field(
        default=None, description="Minimum numeric value"
    )
    max_value: Optional[float] = Field(
        default=None, description="Maximum numeric value"
    )
    step: Optional[float] = Field(
        default=None, description="Step increment for numeric values"
    )
    options: Optional[list[str]] = Field(
        default=None, description="Allowed choices for select widget"
    )
    widget: Optional[str] = Field(
        default=None,
        description="Widget type override ('spinbox', 'lineedit', 'checkbox', 'filebrowser', 'code_editor')",
    )

    @model_validator(mode="after")
    def _apply_defaults(self) -> "ParamSpec":
        if self.label is None:
            self.label = self.name
        if self.value is None and self.default is not None:
            self.value = self.default
        return self


class NodeSpec(BaseModel):
    """Specification of a visual node for library indexing, canvas rendering, and UI generation.

    Attributes:
        node_type: Unique node type identifier (e.g. 'camera_input', 'image_slide', 'python_script').
        name: Human-readable node display name.
        category: Library category/tag (e.g. 'Core', 'Logic', 'AI Vision').
        description: Detailed description of node functionality.
        icon: Icon identifier or path for canvas display.
        params: List of ParamSpec describing the node's configurable properties.
        inputs: Number of input ports (0 for sources/generators, 1+ for processing).
        outputs: Number of output ports (0 for sinks/endpoints, 1+ for processing).
    """

    model_config = ConfigDict(extra="allow")

    node_type: str = Field(description="Unique node type identifier")
    name: str = Field(description="Human-readable node display name")
    category: str = Field(
        default="Core",
        description="Library category tag (e.g. 'Core', 'Logic', 'AI Vision')",
    )
    description: str = Field(
        default="", description="Description of node function"
    )
    icon: Optional[str] = Field(
        default=None, description="Icon name or resource path"
    )
    params: list[ParamSpec] = Field(
        default_factory=list,
        description="Configurable parameters for auto-generating settings dialog",
    )
    inputs: int = Field(default=1, ge=0, description="Number of input ports")
    outputs: int = Field(default=1, ge=0, description="Number of output ports")
    # Optional names / descriptions of the ports (canvas tooltips), one dict per port:
    # {"key": "result", "label": "Result", "description": "Processed image"}
    inputs_info: list[dict[str, str]] = Field(default_factory=list, description="Input port names")
    outputs_info: list[dict[str, str]] = Field(default_factory=list, description="Output port names")

    def get_param(self, name: str) -> Optional[ParamSpec]:
        """Retrieve a parameter specification by name."""
        for param in self.params:
            if param.name == name:
                return param
        return None

    def get_param_values(self) -> dict[str, Any]:
        """Return a dictionary of all parameter names and their current values."""
        return {p.name: p.value for p in self.params}

    def update_params(self, values: dict[str, Any]) -> None:
        """Update parameter values from a dictionary."""
        for param in self.params:
            if param.name in values:
                param.value = values[param.name]


__all__ = ["NodeMessage", "ParamSpec", "NodeSpec"]
