"""PySide6-compatible ZeroMQ client for UI process.

STRICT AGENTS.md RULE:
The UI process must NEVER import code from `src/AiTawan/core`.
Communication with the Engine occurs EXCLUSIVELY via ZeroMQ and schemas from
`src/AiTawan/messages`.

Features:
- Configurable timeout (default: 5000ms) and retry mechanism (default: 3 attempts).
- Non-blocking background subscription to ZMQ PUB status events via QThread.
"""

import json
import logging
from typing import Any, Optional

import zmq
from PySide6.QtCore import QObject, QThread, Signal

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_MS = 5000
DEFAULT_MAX_RETRIES = 3


class ZmqPubListenerWorker(QThread):
    """Background worker thread listening to real-time status messages from ZMQ PUB socket."""

    # Signal emitted to Qt main thread: (node_id, status_string, error_or_None, data_or_None)
    status_received = Signal(str, str, object, object)
    connection_lost = Signal()

    def __init__(self, pub_endpoint: str, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self.pub_endpoint = pub_endpoint
        self._running = True

    def run(self) -> None:
        ctx = zmq.Context()
        sub_sock = ctx.socket(zmq.SUB)
        sub_sock.setsockopt(zmq.LINGER, 0)
        sub_sock.setsockopt(zmq.RCVTIMEO, 200)  # 200ms polling timeout
        sub_sock.connect(self.pub_endpoint)
        sub_sock.subscribe(b"node_status")

        poller = zmq.Poller()
        poller.register(sub_sock, zmq.POLLIN)

        try:
            while self._running:
                socks = dict(poller.poll(200))
                if sub_sock in socks and socks[sub_sock] == zmq.POLLIN:
                    try:
                        frames = sub_sock.recv_multipart(flags=zmq.NOBLOCK)
                        if len(frames) >= 2:
                            topic = frames[0]
                            data = json.loads(frames[1].decode("utf-8"))
                            node_id = data.get("node_id", "")
                            status = data.get("status", "idle")
                            error = data.get("error")
                            extra_data = data.get("data")
                            self.status_received.emit(node_id, status, error, extra_data)
                    except zmq.Again:
                        pass
                    except Exception as exc:
                        logger.debug(f"Error decoding PUB message: {exc}")
        finally:
            try:
                sub_sock.close()
                ctx.term()
            except Exception:
                pass

    def stop(self) -> None:
        """Signal thread loop to terminate and wait for exit."""
        self._running = False
        self.wait(1000)


class ZmqClient(QObject):
    """ZMQ client used by the PySide6 UI to send commands and receive live status updates."""

    status_received = Signal(str, str, object, object)

    def __init__(
        self,
        rep_endpoint: str = "tcp://127.0.0.1:5555",
        pub_endpoint: str = "tcp://127.0.0.1:5556",
        timeout_ms: int = DEFAULT_TIMEOUT_MS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self.rep_endpoint = rep_endpoint
        self.pub_endpoint = pub_endpoint
        self.timeout_ms = max(50, int(timeout_ms))
        self.max_retries = max(1, int(max_retries))

        self._ctx: Optional[zmq.Context] = None
        self._req_sock: Optional[zmq.Socket] = None
        self._worker: Optional[ZmqPubListenerWorker] = None

    def start(self) -> None:
        """Initialize REQ socket and start background PUB listener thread."""
        self._ctx = zmq.Context()
        self._create_req_socket()

        # Start PUB subscriber thread
        self._worker = ZmqPubListenerWorker(self.pub_endpoint)
        self._worker.status_received.connect(self.status_received)
        self._worker.start()

    def _create_req_socket(self) -> None:
        """Create and configure the ZMQ REQ socket."""
        if self._ctx is None:
            self._ctx = zmq.Context()
        self._req_sock = self._ctx.socket(zmq.REQ)
        self._req_sock.setsockopt(zmq.LINGER, 0)
        self._req_sock.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
        self._req_sock.setsockopt(zmq.SNDTIMEO, self.timeout_ms)
        self._req_sock.connect(self.rep_endpoint)

    def stop(self) -> None:
        """Stop background listener and close sockets."""
        if self._worker is not None:
            self._worker.stop()
            self._worker = None

        if self._req_sock is not None:
            try:
                self._req_sock.close()
            except Exception:
                pass
            self._req_sock = None

        if self._ctx is not None:
            try:
                self._ctx.term()
            except Exception:
                pass
            self._ctx = None

    def _reset_req_socket(self) -> None:
        """Recreate the REQ socket after a timeout or network error to reset the REQ/REP state machine."""
        if self._req_sock is not None:
            try:
                self._req_sock.close()
            except Exception:
                pass
            self._req_sock = None

        try:
            self._create_req_socket()
        except Exception as exc:
            logger.error(f"Failed to recreate REQ socket: {exc}")

    def send_command(
        self,
        cmd_dict: dict[str, Any],
        timeout_ms: Optional[int] = None,
        max_retries: Optional[int] = None,
    ) -> dict[str, Any]:
        """Send a synchronous command request to the Engine REP server with configurable retry loop.

        Args:
            cmd_dict: Command payload dictionary.
            timeout_ms: Per-attempt timeout in milliseconds (defaults to self.timeout_ms).
            max_retries: Number of retry attempts (defaults to self.max_retries).

        Returns:
            dict[str, Any]: Decoded JSON response from the Engine.
        """
        eff_timeout = timeout_ms if timeout_ms is not None else self.timeout_ms
        eff_retries = max_retries if max_retries is not None else self.max_retries
        cmd_name = cmd_dict.get("command", "Unknown")

        last_error = "Unknown error"

        for attempt in range(1, eff_retries + 1):
            if self._req_sock is None:
                self._reset_req_socket()
                if self._req_sock is None:
                    return {
                        "status": "error",
                        "error": "ZMQ Client not connected and could not re-establish socket",
                    }

            try:
                req_data = json.dumps(cmd_dict).encode("utf-8")
                self._req_sock.send(req_data)

                # Use Poller for precise non-blocking timeout handling
                poller = zmq.Poller()
                poller.register(self._req_sock, zmq.POLLIN)
                socks = dict(poller.poll(eff_timeout))

                if self._req_sock in socks and socks[self._req_sock] == zmq.POLLIN:
                    reply_bytes = self._req_sock.recv()
                    return json.loads(reply_bytes.decode("utf-8"))
                else:
                    last_error = f"Request timed out after {eff_timeout}ms (attempt {attempt}/{eff_retries})"
                    logger.warning(
                        f"ZMQ command '{cmd_name}' {last_error}. Reconnecting socket for retry..."
                    )
                    self._reset_req_socket()

            except Exception as exc:
                last_error = f"Socket error: {exc} (attempt {attempt}/{eff_retries})"
                logger.warning(
                    f"ZMQ command '{cmd_name}' {last_error}. Reconnecting socket for retry..."
                )
                self._reset_req_socket()

        return {
            "status": "error",
            "error": f"{cmd_name} error: Request timed out after {eff_retries} attempts ({eff_timeout}ms threshold): {last_error}",
        }

    def start_flow(self, timeout_ms: Optional[int] = None) -> dict[str, Any]:
        """Send StartFlow command to Engine."""
        return self.send_command({"command": "StartFlow"}, timeout_ms=timeout_ms)

    def stop_flow(self, timeout_ms: Optional[int] = None) -> dict[str, Any]:
        """Send StopFlow command to Engine."""
        return self.send_command({"command": "StopFlow"}, timeout_ms=timeout_ms)

    def update_params(
        self,
        node_id: str,
        params: dict[str, Any],
        timeout_ms: Optional[int] = None,
    ) -> dict[str, Any]:
        """Send UpdateParams command to Engine."""
        return self.send_command(
            {
                "command": "UpdateParams",
                "node_id": node_id,
                "params": params,
            },
            timeout_ms=timeout_ms,
        )

    def inject_message(
        self,
        node_id: str,
        payload: Optional[dict[str, Any]] = None,
        img: Optional[str] = None,
        timeout_ms: Optional[int] = None,
    ) -> dict[str, Any]:
        """Send InjectMessage command to trigger a specific node."""
        return self.send_command(
            {
                "command": "InjectMessage",
                "node_id": node_id,
                "payload": payload or {},
                "img": img,
            },
            timeout_ms=timeout_ms,
        )

    def get_status(self, timeout_ms: Optional[int] = None) -> dict[str, Any]:
        """Query Engine status and running node states."""
        return self.send_command({"command": "GetStatus"}, timeout_ms=timeout_ms)

    def deploy_flow(
        self,
        nodes: list[dict[str, Any]],
        edges: list[dict[str, Any]],
        timeout_ms: Optional[int] = None,
    ) -> dict[str, Any]:
        """Deploy workflow topology and parameters to Engine."""
        return self.send_command(
            {
                "command": "DeployFlow",
                "nodes": nodes,
                "edges": edges,
            },
            timeout_ms=timeout_ms,
        )

    def get_plugin_status(self, timeout_ms: Optional[int] = None) -> dict[str, Any]:
        """Fetch the per-plugin load report (loaded / failed / disabled / incompatible)."""
        return self.send_command({"command": "GetPluginStatus"}, timeout_ms=timeout_ms)

    def get_available_nodes(
        self, timeout_ms: Optional[int] = None, max_retries: Optional[int] = None
    ) -> dict[str, Any]:
        """Fetch list of available node specifications from Engine."""
        return self.send_command(
            {"command": "GetAvailableNodes"}, timeout_ms=timeout_ms, max_retries=max_retries
        )

    def reload_plugins(self, timeout_ms: Optional[int] = 30000) -> dict[str, Any]:
        """Re-read the plugin folder in the Engine (refused while a flow is running)."""
        return self.send_command({"command": "ReloadPlugins"}, timeout_ms=timeout_ms, max_retries=1)

    def test_connection(self, profile: dict[str, Any], timeout_ms: Optional[int] = 15000) -> dict[str, Any]:
        """Ask the Engine to open a database connection with these settings (Database Connections dialog)."""
        return self.send_command({"command": "TestConnection", "profile": profile, "timeout_s": 10},
                                 timeout_ms=timeout_ms, max_retries=1)


__all__ = ["ZmqClient", "ZmqPubListenerWorker", "DEFAULT_TIMEOUT_MS", "DEFAULT_MAX_RETRIES"]
