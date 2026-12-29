"""ZeroMQ IPC Server for AiTawan-Platform.

Features:
- ZMQ REP socket: Receives synchronous commands from the UI process
  (StartFlow, StopFlow, UpdateParams, DeployFlow, InjectMessage, GetStatus,
  GetAvailableNodes, GetPluginStatus).
- ZMQ PUB socket: Broadcasts real-time node statuses (idle, processing, error, debug).
- Robust state machine protection: Guaranteed prompt replies to prevent REQ/REP deadlock.
  * The REP loop uses ``poll()`` instead of cancelling in-flight ``recv()`` futures.
  * StartFlow / StopFlow reply ``{"status": "ok"}`` FIRST, then apply the state
    change synchronously (``engine.activate()`` / ``engine.halt()``).
  * If a reply cannot be sent, the REP socket is rebuilt so it can never get
    stuck in the "must send" state.
- Decoupled server lifecycle: StartFlow / StopFlow manage the Engine scheduler
  without ever interrupting or terminating the ZMQ communication channels.
"""

import asyncio
import json
import logging
import threading
import time
from typing import Any, Callable, Coroutine, Optional, Union

import zmq
import zmq.asyncio

from AiTawan.core.engine import EngineScheduler, TriggerRejected
from AiTawan.messages.schemas import NodeMessage

logger = logging.getLogger(__name__)

# Upper bound on buffered PUB status events (prevents unbounded memory growth
# if the PUB loop ever stalls). Oldest events are dropped first.
PUB_QUEUE_MAXSIZE = 10_000

# A deferred action runs right AFTER the REP reply has been sent.
DeferredAction = Callable[[], Union[None, Coroutine[Any, Any, None]]]


class ZmqServer:
    """ZMQ Server managing REP (commands) and PUB (status streaming) sockets for the Engine."""

    def __init__(
        self,
        engine: EngineScheduler,
        rep_endpoint: str = "tcp://127.0.0.1:5555",
        pub_endpoint: str = "tcp://127.0.0.1:5556",
    ) -> None:
        self.engine = engine
        self.rep_endpoint = rep_endpoint
        self.pub_endpoint = pub_endpoint

        self._ctx: Optional[zmq.asyncio.Context] = None
        self._rep_sock: Optional[zmq.asyncio.Socket] = None
        self._pub_sock: Optional[zmq.asyncio.Socket] = None

        self._running: bool = False
        # Loop + thread that own _pub_queue: status from other threads (boxes working in the
        # background, SDK 1.2 emit) is handed over with call_soon_threadsafe.
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._loop_thread: Optional[int] = None
        self._rep_task: Optional[asyncio.Task[None]] = None
        self._pub_task: Optional[asyncio.Task[None]] = None
        self._pub_queue: asyncio.Queue[tuple[bytes, bytes]] = asyncio.Queue(
            maxsize=PUB_QUEUE_MAXSIZE
        )

        # Set by run_app: the loader that read the plugin folder (ReloadPlugins re-reads it).
        # The lock keeps a reload from overlapping the first background load.
        self.plugin_loader: Any = None
        self.plugins_lock = asyncio.Lock()

        self._custom_handlers: dict[
            str, Callable[[dict[str, Any]], Coroutine[Any, Any, dict[str, Any]]]
        ] = {}

    def register_command(
        self,
        command_name: str,
        handler: Callable[[dict[str, Any]], Coroutine[Any, Any, dict[str, Any]]],
    ) -> None:
        """Register a custom async command handler."""
        self._custom_handlers[command_name] = handler

    async def start(self) -> None:
        """Initialize ZMQ sockets and start background listener tasks."""
        if self._running:
            return

        self._ctx = zmq.asyncio.Context()
        try:
            # Setup REP socket
            self._rep_sock = self._create_rep_socket()

            # Setup PUB socket
            self._pub_sock = self._ctx.socket(zmq.PUB)
            self._pub_sock.setsockopt(zmq.LINGER, 0)
            self._pub_sock.bind(self.pub_endpoint)
        except zmq.ZMQError as exc:
            # Never leave a half-initialised server behind (leaked ctx / port)
            logger.error(
                f"ZMQ bind failed ({exc}). Is another AiTawan Engine still running "
                f"on {self.rep_endpoint} / {self.pub_endpoint}?"
            )
            self._close_sockets()
            raise

        self._loop = asyncio.get_running_loop()
        self._loop_thread = threading.get_ident()
        self._running = True

        # Connect engine status events to PUB queue
        self.engine.add_status_listener(self._on_node_status)

        # Launch background loops
        self._rep_task = asyncio.create_task(self._run_rep_loop())
        self._pub_task = asyncio.create_task(self._run_pub_loop())

        logger.info(
            f"ZMQ Server started. REP: {self.rep_endpoint}, PUB: {self.pub_endpoint}"
        )

    async def stop(self) -> None:
        """Stop background tasks and close ZMQ sockets cleanly (Application Shutdown only)."""
        if not self._running:
            return

        self._running = False
        self.engine.remove_status_listener(self._on_node_status)

        # Cancel background tasks
        for task in [self._rep_task, self._pub_task]:
            if task is not None:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

        self._rep_task = None
        self._pub_task = None

        # Explicitly set LINGER=0 on BOTH sockets BEFORE closing them so that
        # pending messages are discarded and port 5555/5556 is released at once.
        for sock in (self._rep_sock, self._pub_sock):
            if sock is not None:
                try:
                    sock.setsockopt(zmq.LINGER, 0)
                except zmq.ZMQError:
                    pass

        # Close sockets + terminate context
        self._close_sockets()

        logger.info("ZMQ Server stopped.")

    def _create_rep_socket(self) -> zmq.asyncio.Socket:
        """Create, configure and bind the REP command socket."""
        assert self._ctx is not None
        sock = self._ctx.socket(zmq.REP)
        try:
            sock.setsockopt(zmq.LINGER, 0)
            sock.bind(self.rep_endpoint)
        except zmq.ZMQError:
            # Not yet stored in self._rep_sock, so _close_sockets() cannot see it:
            # close it here, otherwise Context.term() waits for it forever.
            sock.close(linger=0)
            raise
        return sock

    def _close_sockets(self) -> None:
        """Close REP/PUB sockets with LINGER=0 and terminate the context."""
        for attr in ("_rep_sock", "_pub_sock"):
            sock = getattr(self, attr)
            if sock is not None:
                try:
                    # Discard pending messages immediately -> frees the TCP port
                    sock.setsockopt(zmq.LINGER, 0)
                except zmq.ZMQError:
                    pass
                try:
                    sock.close(linger=0)
                except Exception:
                    pass
                setattr(self, attr, None)

        if self._ctx is not None:
            try:
                self._ctx.term()
            except Exception:
                pass
            self._ctx = None

    async def _reset_rep_socket(self) -> None:
        """Rebuild the REP socket after a failed send (REP state-machine recovery)."""
        if self._rep_sock is not None:
            try:
                self._rep_sock.setsockopt(zmq.LINGER, 0)
                self._rep_sock.close(linger=0)
            except Exception:
                pass
            self._rep_sock = None

        # libzmq releases the port asynchronously; retry the bind briefly.
        last_exc: Optional[Exception] = None
        for _ in range(50):
            try:
                self._rep_sock = self._create_rep_socket()
                logger.warning("ZMQ REP socket was reset after a send failure.")
                return
            except zmq.ZMQError as exc:
                last_exc = exc
                await asyncio.sleep(0.02)
        logger.error(f"Failed to recreate ZMQ REP socket: {last_exc}")

    def _on_node_status(
        self,
        node_id: str,
        status: str,
        error: Optional[str] = None,
        data: Optional[dict[str, Any]] = None,
    ) -> None:
        """Engine callback: enqueue node status for broadcast via ZMQ PUB."""
        if not self._running:
            return
        payload = {
            "node_id": node_id,
            "status": status,
            "error": error,
            "data": data,
            "timestamp": time.time(),
        }
        try:
            # default=str: numpy scalars / datetimes etc. must never break publishing
            json_bytes = json.dumps(payload, default=str).encode("utf-8")
        except Exception as exc:
            logger.debug(f"Could not serialize status for '{node_id}': {exc}")
            return
        item = (b"node_status", json_bytes)
        loop = self._loop
        if loop is not None and self._loop_thread is not None and threading.get_ident() != self._loop_thread:
            # asyncio.Queue is not thread-safe: enqueue on the loop's own thread
            try:
                loop.call_soon_threadsafe(self._enqueue_pub, item)
            except RuntimeError:  # loop closed (shutdown)
                pass
            return
        self._enqueue_pub(item)

    def _enqueue_pub(self, item: tuple[bytes, bytes]) -> None:
        """Put one PUB item, dropping the oldest when full (event-loop thread only)."""
        try:
            self._pub_queue.put_nowait(item)
        except asyncio.QueueFull:
            # Drop the oldest event to keep memory bounded
            try:
                self._pub_queue.get_nowait()
                self._pub_queue.task_done()
            except (asyncio.QueueEmpty, ValueError):
                pass
            try:
                self._pub_queue.put_nowait(item)
            except asyncio.QueueFull:
                pass

    async def publish_status(
        self,
        node_id: str,
        status: str,
        error: Optional[str] = None,
        data: Optional[dict[str, Any]] = None,
    ) -> None:
        """Explicitly enqueue a status update to broadcast via PUB."""
        self._on_node_status(node_id, status, error, data)

    async def _run_pub_loop(self) -> None:
        """Broadcast status messages from internal queue through PUB socket."""
        while self._running:
            try:
                try:
                    topic, data = await asyncio.wait_for(
                        self._pub_queue.get(), timeout=0.05
                    )
                except asyncio.TimeoutError:
                    continue

                if self._pub_sock is not None:
                    await self._pub_sock.send_multipart([topic, data])
                self._pub_queue.task_done()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.error(f"Error in ZMQ PUB loop: {exc}", exc_info=True)

    async def _run_rep_loop(self) -> None:
        """Handle synchronous command requests arriving via REP socket.

        Deadlock-proof REQ/REP handling:
        1. ``poll()`` is used for the idle timeout instead of cancelling an
           in-flight ``recv()`` (cancelling recv futures can drop a request,
           leaving the UI's REQ socket waiting forever).
        2. The reply is ALWAYS sent before any deferred state change runs.
        3. If sending fails, the REP socket is rebuilt so the next request
           is never rejected with EFSM.
        """
        while self._running:
            try:
                sock = self._rep_sock
                if sock is None:
                    break

                events = await sock.poll(timeout=100, flags=zmq.POLLIN)
                if not (events & zmq.POLLIN):
                    continue

                raw_msg = await sock.recv()

                response: dict[str, Any]
                deferred: Optional[DeferredAction] = None
                try:
                    req_data = json.loads(raw_msg.decode("utf-8"))
                    if not isinstance(req_data, dict):
                        raise ValueError("Request must be a JSON object")
                    response, deferred = await self._dispatch_request(req_data)
                except (json.JSONDecodeError, UnicodeDecodeError) as jde:
                    response = {"status": "error", "error": f"Invalid JSON: {jde}"}
                except Exception as exc:
                    logger.error(f"Command execution error: {exc}", exc_info=True)
                    response = {
                        "status": "error",
                        "error": f"Command execution failed: {exc}",
                    }

                # 1) ALWAYS reply immediately to the REP socket
                try:
                    resp_bytes = json.dumps(response, default=str).encode("utf-8")
                    await sock.send(resp_bytes)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.error(f"Error sending ZMQ REP response: {exc}", exc_info=True)
                    await self._reset_rep_socket()

                # 2) THEN apply the state change (never blocks the reply)
                if deferred is not None:
                    await self._run_deferred(deferred)

            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.error(f"Error in ZMQ REP loop: {exc}", exc_info=True)
                await asyncio.sleep(0.01)

    async def _run_deferred(self, action: DeferredAction) -> None:
        """Run a post-reply action; exceptions are logged, never propagated."""
        try:
            result = action()
            if asyncio.iscoroutine(result):
                await result
        except Exception as exc:
            logger.error(f"Deferred command action failed: {exc}", exc_info=True)

    async def _dispatch_request(
        self, req: dict[str, Any]
    ) -> tuple[dict[str, Any], Optional[DeferredAction]]:
        """Route a request, returning (reply, action_to_run_after_reply).

        StartFlow / StopFlow are answered with ``{"status": "ok"}`` immediately;
        the actual state change is returned as a deferred action which the REP
        loop executes only after the reply has been sent.
        """
        cmd = req.get("command")

        if cmd not in self._custom_handlers:
            if cmd == "StartFlow":
                # Authorization only (is_running = True). Does not start the data
                # flow; AutoTrigger nodes self-initiate via their own hook.
                return (
                    {"status": "ok", "message": "Flow authorized (waiting for Trigger / AutoTrigger)"},
                    self.engine.activate,
                )
            if cmd == "StopFlow":
                # ONLY clears the asyncio.Queue and sets is_running = False.
                # The ZMQ listening loops are never cancelled.
                return (
                    {"status": "ok", "message": "Flow authorization revoked"},
                    self.engine.halt,
                )

        return await self._dispatch_command(req), None

    async def _dispatch_command(self, req: dict[str, Any]) -> dict[str, Any]:
        """Dispatch a command request dictionary to appropriate engine handlers."""
        cmd = req.get("command")
        if not cmd:
            return {"status": "error", "error": "Missing 'command' field"}

        # Custom handler check
        if cmd in self._custom_handlers:
            return await self._custom_handlers[cmd](req)

        # NOTE: when called through the REP loop, StartFlow/StopFlow are handled
        # reply-first by ``_dispatch_request``. These branches remain for direct
        # (programmatic) callers of ``_dispatch_command``.
        if cmd == "StartFlow":
            self.engine.activate()
            return {"status": "ok", "message": "Flow authorized (waiting for Trigger / AutoTrigger)"}

        elif cmd == "StopFlow":
            self.engine.halt()
            return {"status": "ok", "message": "Flow authorization revoked"}

        elif cmd == "UpdateParams":
            node_id = req.get("node_id")
            params = req.get("params", {})
            if not node_id:
                return {"status": "error", "error": "Missing 'node_id'"}
            if not isinstance(params, dict):
                return {"status": "error", "error": "'params' must be a dictionary"}

            success = self.engine.update_node_params(node_id, params)
            if success:
                return {
                    "status": "ok",
                    "node_id": node_id,
                    "updated_params": params,
                }
            else:
                return {
                    "status": "error",
                    "error": f"Node '{node_id}' not found in engine",
                }

        elif cmd == "InjectMessage":
            node_id = req.get("node_id")
            if not node_id:
                return {"status": "error", "error": "Missing 'node_id'"}
            payload = req.get("payload", {})
            img = req.get("img")
            if not isinstance(payload, dict):
                return {"status": "error", "error": "'payload' must be a dictionary"}
            msg = NodeMessage(payload=payload, img=img)
            try:
                # Enforced: Trigger/AutoTrigger nodes only, and only while authorized.
                self.engine.trigger_node(node_id, msg)
                return {"status": "ok", "node_id": node_id}
            except TriggerRejected as exc:
                return {"status": "error", "error": str(exc), "rejected": True}

        elif cmd == "GetStatus":
            node_summaries = {}
            for nid, node in self.engine.nodes.items():
                node_summaries[nid] = {
                    "status": node.status,
                    "error": node.error,
                    "params": node.params,
                }
            return {
                "status": "ok",
                "is_running": self.engine.is_running,
                "nodes": node_summaries,
            }

        elif cmd == "DeployFlow":
            nodes_data = req.get("nodes", [])
            edges_data = req.get("edges", [])

            # Wiring rule: no self-loops (a node's output into its own input).
            self_loops = sorted(
                {ed.get("source") for ed in edges_data
                 if ed.get("source") and ed.get("source") == ed.get("target")}
            )
            if self_loops:
                return {
                    "status": "error",
                    "error": (
                        "Deploy refused: self-loop wire(s) on node(s) "
                        + ", ".join(self_loops)
                        + ". A node's output cannot connect to its own input."
                    ),
                }

            from AiTawan.core.node_registry import global_node_registry

            was_running = self.engine.is_running
            if was_running:
                await self.engine.stop()

            self.engine.clear()

            # Instantiate nodes
            for nd in nodes_data:
                nid = nd.get("node_id")
                ntype = nd.get("node_type")
                params = nd.get("params", {})
                if not nid or not ntype:
                    continue

                try:
                    node_instance = global_node_registry.create_node(
                        node_type=ntype,
                        node_id=nid,
                        params=params,
                    )
                    self.engine.add_node(node_instance)
                except Exception as exc:
                    return {
                        "status": "error",
                        "error": f"Failed to instantiate node '{nid}' of type '{ntype}': {exc}",
                    }

            # Connect edges
            for ed in edges_data:
                src = ed.get("source")
                dst = ed.get("target")
                if src and dst:
                    try:
                        port = int(ed.get("source_port", 0) or 0)
                    except (TypeError, ValueError):
                        port = 0
                    self.engine.add_edge(src, dst, port)

            if was_running:
                await self.engine.start()

            return {
                "status": "ok",
                "message": "Flow deployed successfully",
                "nodes_count": len(self.engine.nodes),
                "edges_count": sum(len(v) for v in self.engine.edges.values()),
            }

        elif cmd == "ReloadPlugins":
            loader = self.plugin_loader
            if loader is None:
                return {"status": "error", "error": "Plugin loading is not available in this Engine."}
            if self.engine.is_running:
                return {"status": "error", "error": "Switch the flow Off before reloading plugins."}
            async with self.plugins_lock:
                # Deployed nodes may be instances of the old plugin classes: drop the deployed
                # flow (the UI deploys the canvas again on the next On / Trigger).
                self.engine.clear()
                try:
                    summary = await asyncio.to_thread(loader.reload)
                except Exception as exc:
                    logger.error(f"Plugin reload failed: {exc}", exc_info=True)
                    return {"status": "error", "error": f"Plugin reload failed: {exc}"}
            logger.info(
                f"Plugins reloaded: {summary['loaded']} loaded, {summary['failed']} failed, "
                f"{summary['disabled']} disabled"
            )
            return {"status": "ok", **summary}

        elif cmd == "TestConnection":
            return await self._test_connection(req)

        elif cmd == "GetPluginStatus":
            from AiTawan.core.node_registry import global_node_registry

            plugins = [
                st.model_dump() if hasattr(st, "model_dump") else dict(st)
                for st in global_node_registry.plugin_statuses.values()
            ]
            from AiTawan.sdk.version import SDK_VERSION

            return {"status": "ok", "sdk_version": SDK_VERSION, "plugins": plugins}

        elif cmd == "GetAvailableNodes":
            from AiTawan.core.node_registry import global_node_registry

            # Each spec carries "origin" (builtin | plugin) and, for plugins, a
            # resolved absolute "icon" path (UI tabs + icon registry use these).
            specs = global_node_registry.describe_all()
            return {
                "status": "ok",
                "nodes": specs,
            }

        else:
            return {"status": "error", "error": f"Unknown command '{cmd}'"}

    async def _test_connection(self, req: dict[str, Any]) -> dict[str, Any]:
        """Database Connections dialog "Test": run the tester a plugin registered for that kind.

        ``profile``: the profile fields as typed in the dialog (incl. the password, loopback only), so a
        profile can be tested before it is saved. The driver lives in the plugin, never in the core.
        """
        from AiTawan.messages.connection_profiles import KINDS, ConnectionProfile
        from AiTawan.sdk.connections import get_tester

        data = req.get("profile")
        if not isinstance(data, dict):
            return {"status": "error", "error": "Missing 'profile'"}
        try:
            profile = ConnectionProfile(**data)
        except Exception as exc:
            return {"status": "error", "error": f"Invalid connection settings: {exc}"}
        tester = get_tester(profile.kind)
        if tester is None:
            name = KINDS.get(profile.kind, profile.kind)
            return {"status": "error",
                    "error": f"No {name} plugin is loaded (Plugins tab): install / switch on the plugin first."}
        try:
            timeout = float(req.get("timeout_s", 10))
            message = await asyncio.wait_for(asyncio.to_thread(tester, profile), timeout=timeout)
        except asyncio.TimeoutError:
            return {"status": "error", "error": f"No answer within {timeout:.0f} s (host / port / firewall?)"}
        except Exception as exc:
            return {"status": "error", "error": str(exc) or type(exc).__name__}
        return {"status": "ok", "message": str(message)}

    async def __aenter__(self) -> "ZmqServer":
        await self.start()
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        await self.stop()


__all__ = ["ZmqServer"]
