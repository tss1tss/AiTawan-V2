"""Tests for EngineScheduler, BaseNode, single-wire routing, and auto-yield loop protection."""

import asyncio
from typing import Optional

import pytest

from AiTawan.core.base_node import BaseNode
from AiTawan.core.engine import EngineScheduler
from AiTawan.messages.schemas import NodeMessage, NodeSpec, ParamSpec


class IncrementNode(BaseNode):
    """Test node that increments a payload counter and supports configurable step parameter."""

    @classmethod
    def define_spec(cls) -> NodeSpec:
        return NodeSpec(
            node_type="IncrementNode",
            name="Increment Node",
            category="Logic",
            params=[
                ParamSpec(name="step", type="int", default=1),
                ParamSpec(name="multiplier", type="int", default=1),
            ],
            inputs=1,
            outputs=1,
        )

    def __init__(self, node_id: str, **kwargs) -> None:
        super().__init__(node_id, **kwargs)
        self.processed_count = 0

    async def process(self, msg: NodeMessage) -> NodeMessage:
        self.processed_count += 1
        current = msg.payload.get("count", 0)
        step = self.get_param("step", 1)
        mult = self.get_param("multiplier", 1)
        msg.payload["count"] = (current + step) * mult
        return msg


class InfiniteLoopNode(BaseNode):
    """Test node designed to loop indefinitely when connected to itself."""

    def __init__(self, node_id: str) -> None:
        super().__init__(node_id)
        self.iterations = 0

    async def process(self, msg: NodeMessage) -> NodeMessage:
        self.iterations += 1
        msg.payload["iterations"] = self.iterations
        return msg


class FailingNode(BaseNode):
    """Test node that raises an intentional exception."""

    async def process(self, msg: NodeMessage) -> Optional[NodeMessage]:
        raise RuntimeError("Intentional node failure for testing")


@pytest.mark.asyncio
async def test_update_params_updates_node_state():
    """Verify that update_params correctly updates node state and ParamSpec."""
    engine = EngineScheduler()
    node = IncrementNode("inc_1", params={"step": 2, "multiplier": 1})
    engine.add_node(node)

    assert node.get_param("step") == 2
    assert node.get_param("multiplier") == 1
    assert node.spec.get_param("step").value == 2

    # Update parameters via engine
    success = engine.update_node_params("inc_1", {"step": 10, "multiplier": 3})
    assert success is True
    assert node.get_param("step") == 10
    assert node.get_param("multiplier") == 3
    assert node.spec.get_param("step").value == 10
    assert node.spec.get_param("multiplier").value == 3

    # Updating unknown node returns False
    assert engine.update_node_params("unknown_node", {"step": 5}) is False


@pytest.mark.asyncio
async def test_single_wire_pipeline_execution():
    """Verify single-wire sequential routing from Node 1 -> Node 2 -> Node 3."""
    engine = EngineScheduler()

    node1 = IncrementNode("n1", params={"step": 5, "multiplier": 1})
    node2 = IncrementNode("n2", params={"step": 10, "multiplier": 1})
    node3 = IncrementNode("n3", params={"step": 1, "multiplier": 2})

    engine.add_node(node1)
    engine.add_node(node2)
    engine.add_node(node3)

    engine.add_edge("n1", "n2")
    engine.add_edge("n2", "n3")

    await engine.start()
    try:
        # Initial message count = 0
        # After n1: (0 + 5) * 1 = 5
        # After n2: (5 + 10) * 1 = 15
        # After n3: (15 + 1) * 2 = 32
        engine.inject_message("n1", NodeMessage(payload={"count": 0}))

        # Wait briefly for execution through the 3 nodes
        for _ in range(50):
            if node3.processed_count >= 1:
                break
            await asyncio.sleep(0.01)

        assert node1.processed_count == 1
        assert node2.processed_count == 1
        assert node3.processed_count == 1
    finally:
        await engine.stop()


@pytest.mark.asyncio
async def test_auto_yield_infinite_loop_prevention():
    """CRITICAL ARCHITECTURAL TEST:

    Verify that an intentional infinite loop (Node A -> Node A) does NOT freeze
    the asyncio event loop, because of the mandatory 1ms auto-yield scheduler delay.
    """
    engine = EngineScheduler()
    loop_node = InfiniteLoopNode("loop_a")
    engine.add_node(loop_node)
    engine.add_edge("loop_a", "loop_a")  # Cycle: routes back to itself

    heartbeat_ticks = 0
    heartbeat_running = True

    async def heartbeat_worker():
        nonlocal heartbeat_ticks
        while heartbeat_running:
            await asyncio.sleep(0.005)
            heartbeat_ticks += 1

    heartbeat_task = asyncio.create_task(heartbeat_worker())

    await engine.start()
    try:
        # Trigger the infinite loop
        engine.inject_message("loop_a", NodeMessage(payload={"iterations": 0}))

        # Let the engine and heartbeat run concurrently for 80 milliseconds
        await asyncio.wait_for(asyncio.sleep(0.08), timeout=1.0)

        # Stop heartbeat and engine
        heartbeat_running = False
        await heartbeat_task

        # Assertions proving the loop executed continuously WITHOUT locking the event loop
        assert loop_node.iterations > 5, (
            f"Infinite loop node should have executed multiple cycles, got {loop_node.iterations}"
        )
        assert heartbeat_ticks > 2, (
            f"Heartbeat should have run concurrently without being starved, got {heartbeat_ticks} ticks"
        )
    finally:
        heartbeat_running = False
        if not heartbeat_task.done():
            heartbeat_task.cancel()
        await engine.stop()


@pytest.mark.asyncio
async def test_node_error_handling_and_recovery():
    """Verify that an exception inside a node sets error status and does not crash engine."""
    engine = EngineScheduler()
    fail_node = FailingNode("fail_node")
    good_node = IncrementNode("good_node")

    engine.add_node(fail_node)
    engine.add_node(good_node)
    engine.add_edge("fail_node", "good_node")

    await engine.start()
    try:
        engine.inject_message("fail_node", NodeMessage())

        for _ in range(30):
            if fail_node.status == "error":
                break
            await asyncio.sleep(0.01)

        assert fail_node.status == "error"
        assert fail_node.error is not None
        assert "Intentional node failure" in fail_node.error
        # Good node downstream should NOT have processed because fail_node crashed before emitting
        assert good_node.processed_count == 0

        # Engine itself is still healthy and running!
        assert engine.is_running is True

        # Now inject directly into good_node to prove engine is operational
        engine.inject_message("good_node", NodeMessage(payload={"count": 10}))
        for _ in range(30):
            if good_node.processed_count == 1:
                break
            await asyncio.sleep(0.01)

        assert good_node.processed_count == 1
    finally:
        await engine.stop()


@pytest.mark.asyncio
async def test_branching_single_wire():
    """Verify 1-to-N branching: one node outputs to two downstream nodes."""
    engine = EngineScheduler()
    source = IncrementNode("source", params={"step": 1, "multiplier": 1})
    branch_a = IncrementNode("branch_a", params={"step": 10, "multiplier": 1})
    branch_b = IncrementNode("branch_b", params={"step": 100, "multiplier": 1})

    engine.add_node(source)
    engine.add_node(branch_a)
    engine.add_node(branch_b)

    engine.add_edge("source", "branch_a")
    engine.add_edge("source", "branch_b")

    await engine.start()
    try:
        engine.inject_message("source", NodeMessage(payload={"count": 0}))

        for _ in range(50):
            if branch_a.processed_count >= 1 and branch_b.processed_count >= 1:
                break
            await asyncio.sleep(0.01)

        assert branch_a.processed_count == 1
        assert branch_b.processed_count == 1
    finally:
        await engine.stop()


# ---------------------------------------------------------------------------
# Several outputs: a list result goes to the wires of the matching output only
# ---------------------------------------------------------------------------


class OkNgNode(BaseNode):
    """Routes to output 1 when payload["ok"] is true, otherwise to output 2."""

    @classmethod
    def define_spec(cls) -> NodeSpec:
        return NodeSpec(node_type="OkNgNode", name="OK/NG", inputs=1, outputs=2)

    async def process(self, msg: NodeMessage):
        return [msg, None] if msg.payload.get("ok") else [None, msg]


class SinkNode(BaseNode):
    def __init__(self, node_id: str) -> None:
        super().__init__(node_id)
        self.received: list[dict] = []

    async def process(self, msg: NodeMessage):
        self.received.append(dict(msg.payload))
        return None


async def _run_until(engine: EngineScheduler, condition, timeout: float = 2.0) -> None:
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while not condition() and loop.time() < end:
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_list_result_routes_to_the_matching_output_only():
    engine = EngineScheduler()
    router, ok_sink, ng_sink = OkNgNode("r"), SinkNode("ok"), SinkNode("ng")
    for n in (router, ok_sink, ng_sink):
        engine.add_node(n)
    engine.add_edge("r", "ok", 0)
    engine.add_edge("r", "ng", 1)
    await engine.start()
    try:
        engine.inject_message("r", NodeMessage(payload={"ok": True, "id": 1}))
        engine.inject_message("r", NodeMessage(payload={"ok": False, "id": 2}))
        await _run_until(engine, lambda: ok_sink.received and ng_sink.received)
    finally:
        await engine.stop()
    assert [p["id"] for p in ok_sink.received] == [1]
    assert [p["id"] for p in ng_sink.received] == [2]
    assert "timestamp" in ok_sink.received[0]  # list entries are stamped too


@pytest.mark.asyncio
async def test_single_message_still_goes_to_every_output():
    """Old behaviour kept: one message (not a list) is sent on every wire of every output."""

    class TwoOut(IncrementNode):
        @classmethod
        def define_spec(cls) -> NodeSpec:
            return NodeSpec(node_type="TwoOut", name="Two out", inputs=1, outputs=2)

    engine = EngineScheduler()
    src, a, b = TwoOut("s"), SinkNode("a"), SinkNode("b")
    for n in (src, a, b):
        engine.add_node(n)
    engine.add_edge("s", "a", 0)
    engine.add_edge("s", "b", 1)
    await engine.start()
    try:
        engine.inject_message("s", NodeMessage(payload={"count": 0}))
        await _run_until(engine, lambda: a.received and b.received)
    finally:
        await engine.stop()
    assert len(a.received) == 1 and len(b.received) == 1


def test_bad_results_are_reported_as_user_errors():
    from AiTawan.core.base_node import is_user_error

    node = OkNgNode("r")
    with pytest.raises(Exception) as too_many:
        BaseNode.normalize_output(node, [NodeMessage(), None, None])
    assert is_user_error(too_many.value) and "3 messages" in str(too_many.value)
    with pytest.raises(Exception) as wrong_type:
        BaseNode.normalize_output(node, [{"a": 1}])
    assert is_user_error(wrong_type.value)
    with pytest.raises(Exception) as not_a_message:
        BaseNode.normalize_output(node, "text")
    assert is_user_error(not_a_message.value)
    assert BaseNode.normalize_output(node, None) is None
    assert BaseNode.normalize_output(node, [None, None]) == [None, None]


def test_remove_node_and_edge_forget_ports():
    engine = EngineScheduler()
    for n in (OkNgNode("r"), SinkNode("x")):
        engine.add_node(n)
    engine.add_edge("r", "x", 1)
    assert engine.get_downstream_of_port("r", 1) == ["x"] and engine.get_downstream_of_port("r", 0) == []
    engine.remove_edge("r", "x")
    assert ("r", "x") not in engine.edge_ports
    engine.add_edge("r", "x", 0)
    engine.remove_node("x")
    assert not engine.edge_ports
