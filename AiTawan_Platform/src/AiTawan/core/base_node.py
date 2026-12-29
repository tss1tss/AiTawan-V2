"""BaseNode abstract definition for AiTawan-Platform nodes.

Every node in the execution graph derives from BaseNode and implements:
    async def process(self, msg: NodeMessage) -> Optional[NodeMessage]:
"""

import asyncio
import datetime
import logging
from abc import ABC, abstractmethod
from copy import deepcopy
from typing import Any, Callable, ClassVar, Optional

from AiTawan.messages.schemas import NodeMessage, NodeSpec, ParamSpec


class NodeUserError(Exception):
    """An error caused by user input/configuration (bad script, missing camera...).

    The Engine reports it on the node (red badge + message) and logs ONE concise
    line instead of a full Python traceback.
    """


_USER_ERROR_FLAG = "_aitawan_user_error"


def mark_user_error(exc: BaseException) -> BaseException:
    """Flag any exception as a user error (concise logging, no traceback)."""
    try:
        setattr(exc, _USER_ERROR_FLAG, True)
    except Exception:
        pass
    return exc


def is_user_error(exc: BaseException) -> bool:
    """True for NodeUserError or exceptions flagged via mark_user_error()."""
    return isinstance(exc, NodeUserError) or bool(getattr(exc, _USER_ERROR_FLAG, False))


class BaseNode(ABC):
    """Abstract base class for all AiTawan computational and visual nodes.

    Attributes:
        node_id: Unique string identifier for this node instance in the flow.
        spec: NodeSpec metadata defining ports, category, and parameters.
        params: Dictionary of current parameter values (keyed by parameter name).
        status: Real-time status string (e.g. 'idle', 'processing', '1/8', 'error').
        error: Last error message string, or None if healthy.
    """

    # ------------------------------------------------------------------
    # Execution-initiation contract (ARCHITECTURE RULE)
    # ------------------------------------------------------------------
    # Start/Stop Flow are authorization toggles ONLY. Data flow may be
    # initiated exclusively by "trigger source" nodes (Trigger / AutoTrigger).
    # Only nodes with is_trigger_source = True may be fired from outside the
    # engine (UI Play button / InjectMessage).
    is_trigger_source: ClassVar[bool] = False

    def __init__(
        self,
        node_id: str,
        params: Optional[dict[str, Any]] = None,
        spec: Optional[NodeSpec] = None,
    ) -> None:
        self.node_id = str(node_id)
        # Clone or create spec
        if spec is not None:
            self.spec = spec.model_copy(deep=True)
        else:
            self.spec = self.define_spec()

        # Internal parameter store
        self.params: dict[str, Any] = self.spec.get_param_values()
        if params:
            self.update_params(params)

        self.status: str = "idle"
        self.error: Optional[str] = None
        self._status_listeners: list[Callable[[str, str, Optional[str]], None]] = []

    @classmethod
    def define_spec(cls) -> NodeSpec:
        """Define default specification for this node class.

        Subclasses should override this method to specify default name,
        category, parameters, inputs, and outputs.
        """
        return NodeSpec(
            node_type=cls.__name__,
            name=cls.__name__,
            category="Core",
            description="",
            params=[],
            inputs=1,
            outputs=1,
        )

    def add_status_listener(
        self, listener: Callable[[str, str, Optional[str]], None]
    ) -> None:
        """Register a callback for status changes: listener(node_id, status, error)."""
        self._status_listeners.append(listener)

    def remove_status_listener(
        self, listener: Callable[[str, str, Optional[str]], None]
    ) -> None:
        """Unregister a status callback."""
        if listener in self._status_listeners:
            self._status_listeners.remove(listener)

    def set_status(
        self,
        status: str,
        error: Optional[str] = None,
        data: Optional[dict[str, Any]] = None,
    ) -> None:
        """Update node status and notify registered listeners."""
        self.status = status
        self.error = error
        for listener in self._status_listeners:
            try:
                listener(self.node_id, self.status, self.error, data)
            except TypeError:
                try:
                    listener(self.node_id, self.status, self.error)
                except Exception:
                    pass
            except Exception:
                pass

    def get_param(self, name: str, default: Any = None) -> Any:
        """Retrieve a parameter value by name."""
        return self.params.get(name, default)

    def update_params(self, new_params: dict[str, Any]) -> None:
        """Update node parameters and synchronize with NodeSpec.

        Args:
            new_params: Dictionary of parameter names and new values.
        """
        for key, val in new_params.items():
            self.params[key] = val
        self.spec.update_params(new_params)

    def on_flow_authorized(self, session: dict[str, Any]) -> Optional[NodeMessage]:
        """Hook: called by the engine when this node is present in an authorized flow.

        Called (a) when Start Flow authorizes execution, and (b) when the node is
        added to an engine that is already authorized. The ENGINE never decides
        to start a node; a node that wants to initiate the data flow on its own
        (AutoTrigger) returns the message to emit, otherwise None.

        Args:
            session: Engine-lifetime scratch dict (one per platform session),
                shared by all nodes; survives Stop/Start and redeploys.
        """
        return None

    def on_flow_halted(self) -> None:
        """Hook: Stop Flow revoked authorization. Release live resources
        (e.g. close the webcam) - must be quick and non-blocking."""
        return None

    def dispose(self) -> None:
        """Hook: node is being removed (redeploy / clear / shutdown).
        Release every resource held by the node. Subclasses that override this
        should call ``super().dispose()``."""
        self.on_flow_halted()
        self.release_owned_images()

    # ------------------------------------------------------------------
    # SDK conveniences (exposed to plugins through AiTawan.sdk)
    # ------------------------------------------------------------------

    async def run_blocking(self, func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Run CPU-heavy / blocking work off the Engine event loop (AGENTS.md rule 6)."""
        return await asyncio.to_thread(func, *args, **kwargs)

    def emit(self, out: Any) -> bool:
        """Send a result downstream LATER, outside ``process()`` (SDK 1.2).

        For boxes that finish work in the background (e.g. a database writer that
        flushes a batch every second). ``out`` is the same as a ``process()`` result:
        one ``NodeMessage`` (every output) or a list with one entry per output.

        Safe to call from any thread. The message is routed like a normal result
        (timestamp added, 1 ms yield rule of the scheduler is not involved because
        the message just enters the queue). Returns False and sends nothing when the
        box is not deployed or the flow is Off (Start/Stop rule: nothing runs while Off).
        Raises NodeUserError for an invalid ``out`` (same check as ``process()``).
        """
        sender = self.__dict__.get("_emitter")
        if sender is None:
            return False
        return bool(sender(self, out))

    @property
    def logger(self) -> logging.Logger:
        """Per-node logger: ``AiTawan.node.<node_type>``."""
        return logging.getLogger(f"AiTawan.node.{self.spec.node_type}")

    def release_owned_images(self) -> None:
        """Free shared-memory image blocks created via ``AiTawan.sdk.images.write``."""
        blocks = self.__dict__.pop("_sdk_shm_blocks", None)
        if not blocks:
            return
        try:
            from AiTawan.core.shm_manager import SharedMemoryManager

            for name in blocks:
                SharedMemoryManager.release(name)
        except Exception:
            pass

    @staticmethod
    def stamp_timestamp(msg: Optional[NodeMessage]) -> Optional[NodeMessage]:
        """Inject an ISO-8601 completion timestamp into ``msg.payload`` (in place).

        Applied globally to EVERY node output so downstream nodes always see
        when the previous node finished processing.
        """
        if msg is None:
            return None
        if not isinstance(msg.payload, dict):
            # User scripts may have replaced payload with a non-dict; wrap it.
            msg.payload = {"value": msg.payload}
        msg.payload["timestamp"] = datetime.datetime.now().isoformat()
        return msg

    @staticmethod
    def normalize_output(node: "BaseNode", out: Any) -> Any:
        """Check a ``process()`` result and stamp the timestamp on every message.

        Allowed: ``None`` (nothing sent), one ``NodeMessage`` (sent on every output) or a
        list/tuple with one entry per output port (``NodeMessage`` or ``None``).
        """
        if out is None or isinstance(out, NodeMessage):
            return BaseNode.stamp_timestamp(out)
        if isinstance(out, (list, tuple)):
            outputs = int(getattr(getattr(node, "spec", None), "outputs", 1) or 0)
            if len(out) > outputs:
                raise NodeUserError(
                    f"process() returned {len(out)} messages but the node has {outputs} output(s)"
                )
            result = []
            for i, item in enumerate(out):
                if item is not None and not isinstance(item, NodeMessage):
                    raise NodeUserError(
                        f"process() list entry {i + 1} must be a message or None, "
                        f"got {type(item).__name__}"
                    )
                result.append(BaseNode.stamp_timestamp(item))
            return result
        raise NodeUserError(
            f"process() must return a message, a list of messages (one per output) or None, "
            f"got {type(out).__name__}"
        )

    async def process_wrapper(self, msg: NodeMessage) -> Any:
        """Execute ``process()`` and apply engine-wide post-processing.

        The EngineScheduler calls this instead of ``process()`` directly so that
        cross-cutting behaviour (result check + global timestamp injection) lives in
        one place and applies to built-in nodes and external plugins alike.
        """
        out = await self.process(msg)
        return self.normalize_output(self, out)

    @abstractmethod
    async def process(self, msg: NodeMessage) -> Optional[NodeMessage]:
        """Process incoming message and return outgoing message for downstream nodes.

        Args:
            msg: The single-wire NodeMessage received from upstream node.

        Returns:
            ``None`` to stop this path, one ``NodeMessage`` to send it on every output, or
            a list with one entry per output port (``NodeMessage`` or ``None``), e.g.
            ``[msg, None]`` = output 1 only, ``[None, msg]`` = output 2 only.
        """
        raise NotImplementedError("Subclasses must implement process()")


__all__ = ["BaseNode", "NodeUserError", "mark_user_error", "is_user_error"]
