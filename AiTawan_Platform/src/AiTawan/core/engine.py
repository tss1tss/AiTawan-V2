"""Engine Scheduler for AiTawan-Platform.

Features:
- Single-wire execution model via asyncio.Queue.
- Topology routing: maps output msg of source node to downstream target nodes.
- Authorization vs. Execution (ARCHITECTURE RULE):
  - 'Start Flow' / 'Stop Flow' are ONLY authorization toggles (is_running).
    They never start the data flow themselves.
  - Execution is initiated EXCLUSIVELY by trigger-source nodes:
    * TriggerNode   -> manual Play button (``trigger_node``), while authorized.
    * AutoTriggerNode -> fires itself once per platform session via its
      ``on_flow_authorized`` hook (and via its Play button).
  - External trigger requests are rejected unless the target node is a
    trigger source AND the flow is authorized.
  - 'Stop Flow' sets is_running = False, drains queues, and resets node states to idle.
  (``activate()`` / ``halt()`` are synchronous so the ZMQ server can reply FIRST.)
- Global timestamp: every node output gets payload["timestamp"] (ISO-8601) via
  BaseNode.process_wrapper before being routed downstream.
  - ZMQ server loops run independently and never block or terminate on StopFlow.
- Auto-yield scheduler cycle protection (1ms yield).
"""

import asyncio
import logging
from collections import defaultdict
from typing import Any, Callable, Optional

from AiTawan.core.base_node import BaseNode, is_user_error
from AiTawan.messages.schemas import NodeMessage

logger = logging.getLogger(__name__)


class TriggerRejected(Exception):
    """Raised when an external trigger request violates the execution rules."""


class EngineScheduler:
    """Asyncio-based execution engine and scheduler for visual node pipelines."""

    def __init__(self) -> None:
        self.nodes: dict[str, BaseNode] = {}
        # edges: source_node_id -> list of target_node_ids
        self.edges: dict[str, list[str]] = defaultdict(list)
        # Output port(s) each wire starts from: (source, target) -> {port index}.
        # A node that returns ONE message sends it to every wire (ports ignored);
        # a node that returns a list sends entry i only to the wires of output i.
        self.edge_ports: dict[tuple[str, str], set[int]] = defaultdict(set)
        self._queue: asyncio.Queue[tuple[str, NodeMessage]] = asyncio.Queue()
        self._running: bool = False
        self._worker_task: Optional[asyncio.Task[None]] = None
        self._status_listeners: list[Callable[..., None]] = []
        # Incremented on every activate/halt; in-flight results from an older
        # epoch are dropped so a Stop -> Start cycle never leaks stale messages.
        self._epoch: int = 0
        # Platform-session scratch space for node hooks (e.g. AutoTrigger's
        # "already fired" bookkeeping). Lives as long as the Engine process.
        self.session: dict[str, Any] = {}
        # Event loop of the worker (set by activate); BaseNode.emit() from other threads
        # hands messages to it with call_soon_threadsafe.
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def add_status_listener(
        self, listener: Callable[..., None]
    ) -> None:
        """Register a global status listener: callback(node_id, status, error, data)."""
        self._status_listeners.append(listener)

    def remove_status_listener(
        self, listener: Callable[..., None]
    ) -> None:
        """Unregister a global status listener."""
        if listener in self._status_listeners:
            self._status_listeners.remove(listener)

    def _notify_status(
        self,
        node_id: str,
        status: str,
        error: Optional[str] = None,
        data: Optional[dict[str, Any]] = None,
    ) -> None:
        """Notify all global status listeners."""
        for listener in self._status_listeners:
            try:
                listener(node_id, status, error, data)
            except TypeError:
                try:
                    listener(node_id, status, error)
                except Exception:
                    pass
            except Exception as exc:
                logger.debug(f"Status listener exception: {exc}")

    def add_node(self, node: BaseNode) -> None:
        """Add a node to the execution graph."""
        self.nodes[node.node_id] = node
        node.add_status_listener(self._notify_status)
        node.__dict__["_emitter"] = self._emit_from_node
        # A node added to an already-authorized flow gets its authorization hook
        if self._running:
            self._offer_authorization(node)

    def remove_node(self, node_id: str) -> None:
        """Remove a node and all connected edges from the graph."""
        if node_id in self.nodes:
            node = self.nodes.pop(node_id)
            node.remove_status_listener(self._notify_status)
            node.__dict__.pop("_emitter", None)
            self._safe_hook(node, "dispose")

        # Remove outgoing edges
        self.edges.pop(node_id, None)

        # Remove incoming edges
        for src in list(self.edges.keys()):
            self.edges[src] = [dst for dst in self.edges[src] if dst != node_id]
        for key in [k for k in self.edge_ports if node_id in k]:
            del self.edge_ports[key]

    def add_edge(self, source_id: str, target_id: str, source_port: int = 0) -> None:
        """Connect output ``source_port`` of the source node to the target node's input."""
        if target_id not in self.edges[source_id]:
            self.edges[source_id].append(target_id)
        self.edge_ports[(source_id, target_id)].add(max(0, int(source_port or 0)))

    def remove_edge(self, source_id: str, target_id: str) -> None:
        """Disconnect single-wire connection between source and target nodes."""
        if source_id in self.edges and target_id in self.edges[source_id]:
            self.edges[source_id].remove(target_id)
        self.edge_ports.pop((source_id, target_id), None)

    def get_downstream_of_port(self, source_id: str, port: int) -> list[str]:
        """Target node IDs wired to output ``port`` of ``source_id``."""
        return [dst for dst in self.edges.get(source_id, [])
                if port in self.edge_ports.get((source_id, dst), {0})]

    def _route(self, node_id: str, out: Any) -> None:
        """Queue a node's result for the downstream nodes.

        ``NodeMessage`` -> every wire; list/tuple -> entry i to the wires of output i
        (``None`` entries send nothing). ``BaseNode.process_wrapper`` validated it.
        """
        if isinstance(out, (list, tuple)):
            for port, port_msg in enumerate(out):
                if port_msg is None:
                    continue
                for target_id in self.get_downstream_of_port(node_id, port):
                    if target_id in self.nodes:
                        self._queue.put_nowait((target_id, port_msg.model_copy(deep=True)))
            return
        for target_id in self.get_downstream(node_id):
            if target_id in self.nodes:
                self._queue.put_nowait((target_id, out.model_copy(deep=True)))

    def _emit_from_node(self, node: BaseNode, out: Any) -> bool:
        """``BaseNode.emit``: route a result produced outside ``process()`` (any thread).

        Dropped (False) while the flow is Off, for a node that is no longer deployed,
        or when Stop/Start happened between the emit and its routing (run epoch).
        """
        if not self._running or self.nodes.get(node.node_id) is not node:
            return False
        normalized = BaseNode.normalize_output(node, out)  # NodeUserError on a bad result
        if normalized is None:
            return False
        loop, epoch = self._loop, self._epoch
        if loop is None or loop.is_closed():
            return False

        def _deliver() -> None:
            if self._running and epoch == self._epoch and self.nodes.get(node.node_id) is node:
                self._route(node.node_id, normalized)

        try:
            loop.call_soon_threadsafe(_deliver)
        except RuntimeError:  # loop closed meanwhile (shutdown)
            return False
        return True

    def get_downstream(self, source_id: str) -> list[str]:
        """Get all downstream target node IDs connected to source_id."""
        return list(self.edges.get(source_id, []))

    def update_node_params(self, node_id: str, params: dict[str, Any]) -> bool:
        """Update parameters for a specific node in the graph."""
        node = self.nodes.get(node_id)
        if node is not None:
            node.update_params(params)
            return True
        return False

    def inject_message(self, node_id: str, msg: Optional[NodeMessage] = None) -> None:
        """INTERNAL/test API: enqueue a message for any node without rule checks.

        External requests (UI / ZMQ) must use ``trigger_node`` instead, which
        enforces the "only Trigger nodes, only while authorized" rule.
        """
        if node_id not in self.nodes:
            raise KeyError(f"Node '{node_id}' not found in engine.")
        message = msg if msg is not None else NodeMessage()
        self._queue.put_nowait((node_id, message))

    async def inject_message_async(
        self, node_id: str, msg: Optional[NodeMessage] = None
    ) -> None:
        """Asynchronously inject a NodeMessage into the execution queue."""
        if node_id not in self.nodes:
            raise KeyError(f"Node '{node_id}' not found in engine.")
        message = msg if msg is not None else NodeMessage()
        await self._queue.put((node_id, message))

    def trigger_node(self, node_id: str, msg: Optional[NodeMessage] = None) -> None:
        """External entry point to initiate execution (UI Play button / InjectMessage).

        Enforces the architecture rule and never blocks:
        - the target must exist,
        - it must be a trigger-source node (Trigger / AutoTrigger),
        - the flow must be authorized (Start Flow).

        Raises:
            TriggerRejected: with a human-readable reason when not allowed.
        """
        node = self.nodes.get(node_id)
        if node is None:
            raise TriggerRejected(f"Node '{node_id}' not found in engine.")
        if not getattr(node, "is_trigger_source", False):
            ntype = getattr(node.spec, "node_type", type(node).__name__)
            raise TriggerRejected(
                f"Node '{node_id}' ({ntype}) is not a Trigger node. "
                "Execution can only be initiated by Trigger / AutoTrigger nodes."
            )
        if not self._running:
            raise TriggerRejected(
                "Flow is not authorized. Turn the flow 'On' before triggering."
            )
        self._queue.put_nowait((node_id, msg if msg is not None else NodeMessage()))

    def _offer_authorization(self, node: BaseNode) -> None:
        """Call the node's on_flow_authorized hook; enqueue what IT decides to emit."""
        hook = getattr(node, "on_flow_authorized", None)
        if hook is None:
            return
        try:
            initial = hook(self.session)
        except Exception as exc:
            logger.error(
                f"on_flow_authorized failed for node '{node.node_id}': {exc}",
                exc_info=True,
            )
            return
        if initial is not None:
            self._queue.put_nowait((node.node_id, initial))

    def _clear_queue(self) -> None:
        """Drain all pending messages from the execution queue."""
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except (asyncio.QueueEmpty, ValueError):
                break

    # ------------------------------------------------------------------
    # Lifecycle: synchronous, non-blocking primitives (safe to call right
    # after a ZMQ reply has been sent - they never await anything).
    # ------------------------------------------------------------------

    def activate(self) -> None:
        """Authorize execution (non-blocking). Does NOT start the data flow.

        Lifecycle Rule:
        - Sets is_running = True (permission to run) and makes sure the idle
          worker loop exists.
        - Each node is then offered ``on_flow_authorized``; only nodes that
          choose to self-initiate (AutoTrigger, once per session) emit.
          The engine itself never selects or enqueues nodes.
        - Never awaits: safe to invoke from the ZMQ REP loop after replying.
        """
        if self._running:
            return

        # 1. Reset queue state and open a new run epoch
        self._clear_queue()
        self._epoch += 1
        self._loop = asyncio.get_running_loop()
        self._running = True

        # 2. Launch background execution worker loop (reuse if still alive)
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.get_running_loop().create_task(
                self._run_loop(), name="AiTawan-EngineWorker"
            )

        # 3. Notify nodes of the authorization; nodes decide whether to initiate
        for node in list(self.nodes.values()):
            self._offer_authorization(node)

    def halt(self) -> None:
        """Deauthorize execution (non-blocking) - used by the StopFlow command.

        ONLY flips is_running to False and drains the asyncio.Queue. The worker
        task is NOT cancelled here: it observes ``_running`` and exits on its
        own, and any result produced by an in-flight node is discarded thanks
        to the run epoch check. ZMQ loops are never touched.
        """
        self._running = False
        self._epoch += 1
        self._clear_queue()

        # Reset node states to idle so the UI badges settle immediately and let
        # nodes release live resources (e.g. webcam) - non-blocking hooks.
        for node in self.nodes.values():
            node.status = "idle"
            node.error = None
            self._safe_hook(node, "on_flow_halted")

    @staticmethod
    def _safe_hook(node: BaseNode, hook_name: str) -> None:
        """Invoke an optional lifecycle hook, never letting it break the engine."""
        hook = getattr(node, hook_name, None)
        if hook is None:
            return
        try:
            hook()
        except Exception as exc:
            logger.warning(f"{hook_name}() failed for node '{node.node_id}': {exc}")

    # ------------------------------------------------------------------
    # Async wrappers (backwards compatible API)
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Start the engine scheduler (async wrapper around ``activate``)."""
        self.activate()

    async def stop(self) -> None:
        """Full stop used for teardown/redeploy: halt + cancel worker task."""
        self.halt()

        task = self._worker_task
        self._worker_task = None
        if task is not None and not task.done():
            task.cancel()
            # Bounded wait so a misbehaving node can never hang shutdown
            await asyncio.wait({task}, timeout=1.0)

    def clear(self) -> None:
        """Clear all nodes, edges, and queued messages."""
        for node in list(self.nodes.values()):
            node.remove_status_listener(self._notify_status)
            node.__dict__.pop("_emitter", None)
            self._safe_hook(node, "dispose")
        self.nodes.clear()
        self.edges.clear()
        self.edge_ports.clear()
        self._clear_queue()

    @property
    def is_running(self) -> bool:
        """Check if scheduler loop is actively running."""
        return self._running

    async def _run_loop(self) -> None:
        """Continuous execution loop processing nodes from the queue."""
        while self._running:
            try:
                try:
                    node_id, msg = await asyncio.wait_for(
                        self._queue.get(), timeout=0.05
                    )
                except asyncio.TimeoutError:
                    continue

                if not self._running:
                    self._queue.task_done()
                    break

                epoch = self._epoch
                node = self.nodes.get(node_id)
                if node is None:
                    self._queue.task_done()
                    continue

                # Process node execution (process_wrapper injects the global timestamp)
                out_msg: Any = None
                try:
                    node.set_status("processing")
                    runner = getattr(node, "process_wrapper", None)
                    if runner is not None:
                        out_msg = await runner(msg)
                    else:
                        out_msg = BaseNode.normalize_output(node, await node.process(msg))
                    if node.status == "processing":
                        node.set_status("idle")
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    # User errors (bad script, camera missing...) -> one concise line;
                    # unexpected internal errors keep the full traceback.
                    logger.error(
                        f"Execution error in node '{node_id}': {exc}",
                        exc_info=not is_user_error(exc),
                    )
                    node.set_status("error", error=str(exc))
                    self._queue.task_done()
                    continue

                # =====================================================================
                # 1ms Auto-Yield Scheduler Cycle Protection
                # =====================================================================
                await asyncio.sleep(0.001)

                if not self._running or epoch != self._epoch:
                    # Flow was stopped (or restarted) while this node ran: drop result
                    self._queue.task_done()
                    if not self._running:
                        break
                    continue

                # Route output message(s) to downstream nodes (Single-Wire)
                if out_msg is not None:
                    self._route(node_id, out_msg)

                self._queue.task_done()

            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.error(f"Unexpected error in engine loop: {exc}", exc_info=True)


__all__ = ["EngineScheduler", "TriggerRejected"]
