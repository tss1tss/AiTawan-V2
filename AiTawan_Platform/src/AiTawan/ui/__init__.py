"""AiTawan UI module (PySide6).

STRICT ARCHITECTURAL RULE:
The UI process must NEVER import code from `src/AiTawan/core` or plugins.
Shared schemas live in `src/AiTawan/messages`.
"""

from AiTawan.ui.main_window import MainWindow

__all__ = ["MainWindow"]
