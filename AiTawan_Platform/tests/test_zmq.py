"""Tests for ZmqServer REP command handling and PUB status streaming."""

import asyncio
import json
import socket
from typing import Optional

import pytest
import zmq
import zmq.asyncio

from AiTawan.builtin_nodes.trigger import TriggerNode
from AiTawan.core.base_node import BaseNode
from AiTawan.core.engine import EngineScheduler
from AiTawan.core.zmq_server import ZmqServer
from AiTawan.messages.schemas import NodeMessage, NodeSpec, ParamSpec


def get_free_port() -> int:
    """Find an available local TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class SimpleTestNode(BaseNode):
    """Test node that tracks process invocations."""

    @classmethod
    def define_spec(cls) -> NodeSpec:
        return NodeSpec(
            node_type="SimpleTestNode",
            name="Simple Test Node",
            params=[ParamSpec(name="threshold", type="float", default=0.5)],
        )

    def __init__(self, node_id: str, **kwargs) -> None:
        super().__init__(node_id, **kwargs)
        self.call_count = 0

    async def process(self, msg: NodeMessage) -> Optional[NodeMessage]:
        self.call_count += 1
        msg.payload["processed_by"] = self.node_id
        return msg


@pytest.mark.asyncio
async def test_zmq_rep_commands():
    """Verify synchronous commands via ZMQ REP: StartFlow, UpdateParams, InjectMessage, GetStatus, StopFlow."""
    rep_port = get_free_port()
    pub_port = get_free_port()

    engine = EngineScheduler()
    trigger = TriggerNode("trig")
    node = SimpleTestNode("test_node", params={"threshold": 0.5})
    engine.add_node(trigger)
    engine.add_node(node)
    engine.add_edge("trig", "test_node")

    server = ZmqServer(
        engine=engine,
        rep_endpoint=f"tcp://127.0.0.1:{rep_port}",
        pub_endpoint=f"tcp://127.0.0.1:{pub_port}",
    )

    await server.start()

    ctx = zmq.asyncio.Context()
    req_sock = ctx.socket(zmq.REQ)
    req_sock.connect(f"tcp://127.0.0.1:{rep_port}")

    try:
        # 0. Trigger before authorization is rejected (Start Flow = permission only)
        await req_sock.send_json({"command": "InjectMessage", "node_id": "trig"})
        resp = await req_sock.recv_json()
        assert resp["status"] == "error"
        assert "not authorized" in resp["error"]

        # 1. StartFlow
        await req_sock.send_json({"command": "StartFlow"})
        resp = await req_sock.recv_json()
        assert resp["status"] == "ok"
        assert engine.is_running is True

        # 2. UpdateParams
        await req_sock.send_json({
            "command": "UpdateParams",
            "node_id": "test_node",
            "params": {"threshold": 0.95},
        })
        resp = await req_sock.recv_json()
        assert resp["status"] == "ok"
        assert node.get_param("threshold") == 0.95

        # StartFlow alone must NOT start the data flow
        await asyncio.sleep(0.05)
        assert node.call_count == 0

        # 3a. InjectMessage into a non-trigger node is rejected
        await req_sock.send_json({
            "command": "InjectMessage",
            "node_id": "test_node",
            "payload": {"data": "hello"},
        })
        resp = await req_sock.recv_json()
        assert resp["status"] == "error"
        assert "not a Trigger node" in resp["error"]

        # 3b. InjectMessage into the Trigger node initiates the flow
        await req_sock.send_json({
            "command": "InjectMessage",
            "node_id": "trig",
            "payload": {"data": "hello"},
        })
        resp = await req_sock.recv_json()
        assert resp["status"] == "ok"

        # Wait for processing
        for _ in range(30):
            if node.call_count >= 1:
                break
            await asyncio.sleep(0.01)
        assert node.call_count == 1

        # 4. GetStatus
        await req_sock.send_json({"command": "GetStatus"})
        resp = await req_sock.recv_json()
        assert resp["status"] == "ok"
        assert resp["is_running"] is True
        assert "test_node" in resp["nodes"]
        assert resp["nodes"]["test_node"]["params"]["threshold"] == 0.95

        # 5. StopFlow
        await req_sock.send_json({"command": "StopFlow"})
        resp = await req_sock.recv_json()
        assert resp["status"] == "ok"
        assert engine.is_running is False

        # 6. Unknown Command
        await req_sock.send_json({"command": "NonExistentCommand"})
        resp = await req_sock.recv_json()
        assert resp["status"] == "error"
        assert "Unknown command" in resp["error"]

    finally:
        req_sock.close()
        ctx.term()
        await server.stop()


@pytest.mark.asyncio
async def test_zmq_pub_status_streaming():
    """Verify that node status changes are broadcast over ZMQ PUB socket."""
    rep_port = get_free_port()
    pub_port = get_free_port()

    engine = EngineScheduler()
    node = SimpleTestNode("status_node")
    engine.add_node(node)

    server = ZmqServer(
        engine=engine,
        rep_endpoint=f"tcp://127.0.0.1:{rep_port}",
        pub_endpoint=f"tcp://127.0.0.1:{pub_port}",
    )

    await server.start()

    ctx = zmq.asyncio.Context()
    sub_sock = ctx.socket(zmq.SUB)
    sub_sock.connect(f"tcp://127.0.0.1:{pub_port}")
    sub_sock.subscribe(b"node_status")

    # Give ZMQ subscription time to establish
    await asyncio.sleep(0.15)

    try:
        # Trigger explicit status change on the node
        node.set_status("processing")

        # Receive from PUB
        topic, raw_data = await asyncio.wait_for(sub_sock.recv_multipart(), timeout=1.0)
        assert topic == b"node_status"

        data = json.loads(raw_data.decode("utf-8"))
        assert data["node_id"] == "status_node"
        assert data["status"] == "processing"
        assert data["error"] is None

        # Trigger status change with error
        node.set_status("error", error="Sensor disconnect")
        topic, raw_data = await asyncio.wait_for(sub_sock.recv_multipart(), timeout=1.0)
        data = json.loads(raw_data.decode("utf-8"))
        assert data["node_id"] == "status_node"
        assert data["status"] == "error"
        assert data["error"] == "Sensor disconnect"

    finally:
        sub_sock.close()
        ctx.term()
        await server.stop()


def test_zmq_client_configurable_timeout_and_retry():
    """Verify ZmqClient default timeout is 5000ms and retry mechanism works."""
    from AiTawan.ui.zmq_client import ZmqClient, DEFAULT_TIMEOUT_MS, DEFAULT_MAX_RETRIES

    client = ZmqClient(
        rep_endpoint="tcp://127.0.0.1:59999",  # Unbound port
        pub_endpoint="tcp://127.0.0.1:59998",
        timeout_ms=100,  # Short timeout for testing retries
        max_retries=3,
    )
    assert client.timeout_ms == 100
    assert client.max_retries == 3
    assert DEFAULT_TIMEOUT_MS >= 5000
    assert DEFAULT_MAX_RETRIES >= 3

    client.start()
    try:
        # Send command to nonexistent server - should exhaust 3 retries and return error gracefully
        resp = client.send_command({"command": "StartFlow"})
        assert resp["status"] == "error"
        assert "timed out after 3 attempts" in resp["error"]
    finally:
        client.stop()


@pytest.mark.asyncio
async def test_start_stop_start_transition_lifecycle():
    """Verify rapid StartFlow -> StopFlow -> StartFlow transitions without REQ/REP timeout or deadlock."""
    rep_port = get_free_port()
    pub_port = get_free_port()

    engine = EngineScheduler()
    node = SimpleTestNode("test_transition_node")
    engine.add_node(node)

    server = ZmqServer(
        engine=engine,
        rep_endpoint=f"tcp://127.0.0.1:{rep_port}",
        pub_endpoint=f"tcp://127.0.0.1:{pub_port}",
    )
    await server.start()

    ctx = zmq.asyncio.Context()
    req = ctx.socket(zmq.REQ)
    req.setsockopt(zmq.LINGER, 0)
    req.setsockopt(zmq.RCVTIMEO, 2000)
    req.connect(f"tcp://127.0.0.1:{rep_port}")

    try:
        # Cycle multiple Start -> Stop -> Start -> Stop transitions
        for cycle in range(3):
            # 1. Start Flow
            await req.send_json({"command": "StartFlow"})
            resp = await req.recv_json()
            assert resp["status"] == "ok"
            assert engine.is_running is True

            # 2. Stop Flow
            await req.send_json({"command": "StopFlow"})
            resp = await req.recv_json()
            assert resp["status"] == "ok"
            assert engine.is_running is False
            assert node.status == "idle"

        # Final start to confirm engine is healthy and responsive
        await req.send_json({"command": "StartFlow"})
        resp = await req.recv_json()
        assert resp["status"] == "ok"
        assert engine.is_running is True

    finally:
        req.close()
        ctx.term()
        await server.stop()
