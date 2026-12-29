"""Tests for strictly defined messaging schemas in AiTawan."""

import pytest
from pydantic import ValidationError
from AiTawan.messages.schemas import NodeMessage, NodeSpec, ParamSpec
import AiTawan.messages.schemas as schemas_module


def test_node_message_defaults():
    """Verify NodeMessage initializes with default empty payload and None img."""
    msg = NodeMessage()
    assert msg.payload == {}
    assert msg.img is None
    assert msg.to_dict() == {"payload": {}, "img": None}


def test_node_message_with_data():
    """Verify NodeMessage stores dictionary payload and shm_name string."""
    msg = NodeMessage(
        payload={"count": 42, "status": "ok", "items": ["a", "b"]},
        img="aitawan_img_test_123",
    )
    assert msg.payload["count"] == 42
    assert msg.payload["status"] == "ok"
    assert msg.img == "aitawan_img_test_123"

    dumped = msg.model_dump()
    assert dumped["payload"]["count"] == 42
    assert dumped["img"] == "aitawan_img_test_123"


def test_param_spec_basic():
    """Verify ParamSpec attributes and default fallback behaviors."""
    p = ParamSpec(name="threshold", type="float", default=0.5)
    assert p.name == "threshold"
    assert p.type == "float"
    assert p.default == 0.5
    # Value should auto-populate from default if None
    assert p.value == 0.5
    # Label should auto-populate from name if None
    assert p.label == "threshold"


def test_param_spec_with_custom_ui_properties():
    """Verify ParamSpec numeric bounds, widgets, and choices."""
    p = ParamSpec(
        name="filter_type",
        type="select",
        default="Gaussian",
        value="Median",
        label="Filter Algorithm",
        description="Select smoothing algorithm",
        options=["Gaussian", "Median", "Bilateral"],
        widget="combobox",
    )
    assert p.name == "filter_type"
    assert p.label == "Filter Algorithm"
    assert p.value == "Median"
    assert p.options == ["Gaussian", "Median", "Bilateral"]
    assert p.widget == "combobox"

    num_p = ParamSpec(
        name="kernel_size",
        type="int",
        default=3,
        min_value=1,
        max_value=31,
        step=2,
        widget="spinbox",
    )
    assert num_p.min_value == 1
    assert num_p.max_value == 31
    assert num_p.step == 2
    assert num_p.widget == "spinbox"


def test_node_spec_creation_and_helpers():
    """Verify NodeSpec creation, category, ports, and helper methods."""
    p1 = ParamSpec(name="camera_id", type="int", default=0)
    p2 = ParamSpec(name="resolution", type="select", default="1920x1080", options=["640x480", "1280x720", "1920x1080"])

    node = NodeSpec(
        node_type="camera_input",
        name="Camera Input",
        category="AI Vision",
        description="Captures frames from a camera device",
        params=[p1, p2],
        inputs=0,
        outputs=1,
    )

    assert node.node_type == "camera_input"
    assert node.name == "Camera Input"
    assert node.category == "AI Vision"
    assert node.inputs == 0
    assert node.outputs == 1
    assert len(node.params) == 2

    # Lookup param
    retrieved = node.get_param("camera_id")
    assert retrieved is not None
    assert retrieved.name == "camera_id"
    assert retrieved.value == 0

    assert node.get_param("unknown") is None

    # Values dictionary
    values = node.get_param_values()
    assert values == {"camera_id": 0, "resolution": "1920x1080"}

    # Update params
    node.update_params({"camera_id": 1, "resolution": "1280x720"})
    assert node.get_param("camera_id").value == 1
    assert node.get_param("resolution").value == "1280x720"


def test_no_chat_schemas_exist():
    """Enforce architectural rule: No chat-related schemas."""
    exported_names = set(schemas_module.__all__)
    assert exported_names == {"NodeMessage", "ParamSpec", "NodeSpec"}

    for forbidden in ["TextMessage", "ChatMessage", "CommandMessage", "AgentMessage", "UserMessage"]:
        assert not hasattr(schemas_module, forbidden), f"Forbidden schema '{forbidden}' found!"
