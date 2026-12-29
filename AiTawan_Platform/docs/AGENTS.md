# AGENTS.md — AiTawan-Platform

AiTawan-Platform is an industrial-grade, drag-and-drop visual programming tool for AI and Automation.
This document contains the absolute architectural rules that any AI or developer MUST follow.

## Tech Stack (Strictly Enforced)
- **Language:** Python 3.12
- **UI Framework:** PySide6
- **IPC & Messaging:** ZeroMQ (pyzmq)
- **Image Handling:** `multiprocessing.shared_memory` + numpy + opencv-python-headless
- **Data Validation:** Pydantic v2
- **Async Framework:** `asyncio`

## Core Architecture Rules
1. **Process Isolation:** The UI (PySide6) and Engine (asyncio) MUST run as completely separate processes. They communicate ONLY via ZeroMQ.
2. **No Direct UI Imports:** The UI process must NEVER import code from `src/AiTawan/core` or plugins. Shared schemas live in `src/AiTawan/messages`.
3. **Shared Memory for Images:** Raw image arrays (OpenCV/numpy) are NEVER sent over ZMQ. Store images in shared memory and pass only the memory reference name (`shm_name`) in the ZMQ payload.
4. **Single-Wire Dataflow:** There is NO separate trigger and data wire. Outputting a `msg` automatically triggers the downstream node.
5. **Auto-Yield Engine:** The Engine Scheduler MUST explicitly inject `await asyncio.sleep(0.001)` after processing any node before routing to the next. This prevents infinite loop starvation.
6. **No Blocking I/O:** Never run heavy OpenCV processing on the main asyncio event loop. Use `asyncio.to_thread`.
7. STRICT SHARED MEMORY RULE: Shared memory is EXCLUSIVELY for handling raw OpenCV images (numpy.ndarray). Do NOT use it for JSON, strings, or dicts. Standard dictionaries (payloads) MUST travel normally via ZMQ.
8. **Deployment & IP Protection:** The core source code in `src/AiTawan/` MUST remain hidden from end-users. The architecture must support compilation into a standalone Windows executable (.exe) using tools like Nuitka or PyInstaller. Plugins in `C:\AiTawan-Plugins` are separate from the core: `.py` while developing, compiled `.pyd` (no source) in our releases.
9. **Plugins follow `docs/PLUGIN_STANDARD.md`.** Layout, SDK-only imports, tests, `build_plugin.py --check`, compiled release. New plugin = `+ New box` or a copy of `examples/plugin_template/my_box`.
