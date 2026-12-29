# AiTawan Platform

© AiTawan Solution — industrial visual programming for AI and automation.

(Internal names are unchanged: Python package `AiTawan`, folders `C:\AiTawan-Plugins`, `C:\ProgramData\AiTawan`.)

## Quick Start (Running from Source)

```bash
# Install dependencies in editable mode
pip install -e .

# Run the application (launches Engine and PySide6 UI with process isolation)
python run_app.py
```

### CLI Options

- `--rep-port <port>` / `--pub-port <port>`: ZMQ ports (default: config file or `5555` / `5556`)
- `--plugin-dir <dir>`: External plugin directory (default: config file or `C:\AiTawan-Plugins`)
- `--engine-only`: Runs only the Engine in headless mode
- `--ui-only`: Runs only the UI process (connects to an existing Engine)
- `--self-test`: Checks the installation (Qt/SVG, icons, SDK, plugin libraries) and exits (0 = OK)
- `--version`

Settings can also come from `C:\ProgramData\AiTawan\config.json` (written by the installer),
`%APPDATA%\AiTawan\config.json` or `AITAWAN_*` environment variables (see `src/AiTawan/app_config.py`).
Logs: `%LOCALAPPDATA%\AiTawan\logs\`.

## Testing

Run full test suite:
```bash
pytest -v
```

## Build, Installer & Release

Build scripts, the installer script and all build outputs are kept **outside the source code**, in
`..\AiTawan_Installer\platform` (see its `README.md` and `docs\RELEASE.md`):

```cmd
cd /d E:\dev\AiTawan_V2.0.0.0\AiTawan_Installer\platform
build.bat            :: dev build   : PyInstaller + tests + smoke test
build.bat release    :: release     : Nuitka + tests + smoke test + code signing + installer + SHA256
```

The scripts read this source folder (default `..\..\AiTawan_Platform`, or set `AITAWAN_PLATFORM_SRC`).
