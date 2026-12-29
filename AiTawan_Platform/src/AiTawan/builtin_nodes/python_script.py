"""Built-in Python Script Node for AiTawan-Platform.

Allows users to write arbitrary Python code in the Settings Dialog
to inspect and mutate msg.payload and msg.img directly.
"""

import asyncio
import traceback
from typing import Any, Optional

import numpy as np

from AiTawan.core.base_node import BaseNode, NodeUserError, mark_user_error
from AiTawan.messages.schemas import NodeMessage, NodeSpec, ParamSpec

DEFAULT_SCRIPT = (
    "# Python Script Node\n"
    "# Direct read/write access to 'msg' (NodeMessage)\n"
    "# 'np' (numpy) is available in scope.\n"
    "#\n"
    "# Example:\n"
    "# msg.payload['result'] = msg.payload.get('input', 0) * 2\n"
    "# return msg\n"
)


class PythonScriptNode(BaseNode):
    """Custom scripting node executing user-defined Python logic on incoming messages."""

    def __init__(self, node_id: str, **kwargs: Any) -> None:
        self._compiled_src: Optional[str] = None
        self._compiled_func = None
        super().__init__(node_id, **kwargs)

    @classmethod
    def define_spec(cls) -> NodeSpec:
        return NodeSpec(
            node_type="PythonScriptNode",
            name="Python Script",
            category="Core",
            description="Execute custom Python script with direct read/write access to msg.payload and msg.img.",
            params=[
                ParamSpec(
                    name="code",
                    type="code",
                    widget="code_editor",
                    default=DEFAULT_SCRIPT,
                    label="Python Code",
                    description="User script executed on each incoming message.",
                )
            ],
            inputs=1,
            outputs=1,
        )

    # ------------------------------------------------------------------
    # Script compilation (cached) with user-friendly error reporting
    # ------------------------------------------------------------------

    @staticmethod
    def wrap_user_code(code_str: str) -> str:
        """Indent user code inside a wrapper function.

        Supports both ``return msg`` and bare statements. The wrapper adds ONE
        line on top, so user line N == wrapper line N + 1.
        """
        indented_lines = ["    " + line for line in code_str.splitlines()]
        code_body = "\n".join(indented_lines) or "    pass"
        return f"def _user_script_func(msg, np):\n{code_body}\n    return msg\n"

    def _script_filename(self) -> str:
        return f"<PythonScript {self.node_id}>"

    def _compile(self, code_str: str):
        """Compile user code once per distinct source (cached)."""
        if self._compiled_src == code_str and self._compiled_func is not None:
            return self._compiled_func
        try:
            code_obj = compile(
                self.wrap_user_code(code_str), self._script_filename(), "exec"
            )
        except SyntaxError as exc:
            user_line = max(1, (exc.lineno or 2) - 1)
            text = (exc.text or "").strip()
            detail = f": {text}" if text else ""
            raise NodeUserError(
                f"SyntaxError in script line {user_line}: {exc.msg}{detail}"
            ) from None

        exec_scope: dict = {}
        exec(code_obj, {"__builtins__": __builtins__}, exec_scope)
        self._compiled_func = exec_scope["_user_script_func"]
        self._compiled_src = code_str
        return self._compiled_func

    def _user_line_of(self, exc: BaseException) -> Optional[int]:
        """Find the user-script line where a runtime error was raised."""
        filename = self._script_filename()
        line = None
        for frame in traceback.extract_tb(exc.__traceback__):
            if frame.filename == filename and frame.lineno:
                line = frame.lineno - 1
        return line

    def _execute_script(self, code_str: str, msg: NodeMessage) -> Optional[NodeMessage]:
        """Run the (cached) compiled user script with access to msg and np."""
        func = self._compile(code_str)
        try:
            result = func(msg, np)
        except Exception as exc:
            # Keep the original exception TYPE (callers may rely on it) but make
            # the message point at the user's script line, and flag it as a
            # user error so the engine logs one concise line (no traceback).
            line = self._user_line_of(exc)
            where = f" at script line {line}" if line else ""
            exc.args = (f"{type(exc).__name__}{where}: {exc}",)
            mark_user_error(exc)
            raise exc.with_traceback(None) from None

        if result is None:
            return None
        if isinstance(result, NodeMessage):
            return result
        # If user returned a dict or other payload, wrap into msg.payload
        if isinstance(result, dict):
            msg.payload = result
            return msg
        return msg

    async def process(self, msg: NodeMessage) -> Optional[NodeMessage]:
        code = self.get_param("code", "")
        if not code or not code.strip():
            return msg

        # Execute user code via asyncio.to_thread to keep main loop non-blocking (AGENTS.md Rule 6)
        result = await asyncio.to_thread(self._execute_script, code, msg)
        return result


__all__ = ["PythonScriptNode"]
