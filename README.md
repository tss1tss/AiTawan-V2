# AiTawan 1.0.1.0 (AiTawan Solution) - source code

> **Next agent / new session: read `HANDOFF.md` in this folder first.** It has the rules, status, backlog and which docs to read.

| Folder | Program | Was |
|---|---|---|
| `AiTawan_Platform\` | AiTawan Platform (node-based visual programming, PySide6 UI + Engine) | old 1.0.0.1 source folder |
| `AiTawan_Trainer\` | AiTawan Trainer (offline PyTorch trainer + GUI) | old trainer source folder |
| `AiTawan_Installer\` | build + installer scripts (`platform\build.bat`, `trainer\build_trainer.bat`) | `E:\dev\AiTawan_installer` |

All names use AiTawan: Python package `AiTawan` (plugins import `AiTawan.sdk`), trainer packages `aitawan_*`,
commands `aitawan-*`, plugin folder `C:\AiTawan-Plugins`, data folder `C:\ProgramData\AiTawan`, env vars `AITAWAN_*`.

## First start on this PC

```bat
:: Platform (uses Python 3.12 of the PC)
cd /d E:\dev\AiTawan_V2.0.0.0\AiTawan_Platform
python -m pip install -e .[dev,onnx-gpu]
python -m pytest -q
python run_app.py

:: Trainer (own .venv with the CUDA build of PyTorch, about 3 GB download)
cd /d E:\dev\AiTawan_V2.0.0.0\AiTawan_Trainer
setup_venv.bat
.venv\Scripts\activate
pytest -q
```

`pip install -e` points Python to the source folder it is run in: run it again here so the new folder is used,
not an old source folder. The installer scripts find `..\..\AiTawan_Platform` / `..\..\AiTawan_Trainer`
automatically.

Not copied on purpose: caches (`__pycache__`, `.pytest_cache`, `.coverage`, `*.egg-info`), old build files, test
model files (`.aimodel`), `docs.zip`, screenshots, `.venv` (re-created by `setup_venv.bat`).
