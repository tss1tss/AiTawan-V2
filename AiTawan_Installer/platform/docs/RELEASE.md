# Release Process: build → test → package → deliver

> Location: `E:\dev\AiTawan_V2.0.0.0\AiTawan_Installer\platform` (build / installer only). The source code is in `..\..\AiTawan_Platform`; set `AITAWAN_PLATFORM_SRC` if it is elsewhere. All outputs (`build\`, `dist\`, `Output\`) are created in this folder.

Audience: the dev team. The end-user guide is `docs\INSTALL_TH.md` (this folder).

## 1. Build PC (one-time setup)

| Tool | Version | Why |
|---|---|---|
| Windows 10/11 x64 | — | The build must happen on the target OS |
| Python | **3.12.x** x64 (python.org) | Same version as in `pyproject.toml` |
| Project + dev deps | `pip install -e .[dev]` | PySide6, pyzmq, numpy, OpenCV, pydantic, pytest, PyInstaller, Nuitka |
| C compiler for Nuitka | Visual Studio 2022 Build Tools ("Desktop development with C++") | Nuitka compiles to C (it can also download MinGW itself on first run) |
| Inno Setup | **6.3+** (jrsoftware.org; install 6.5+ to build the Trainer too) | Builds the installer (`x64compatible` needs 6.3). Found in `Program Files\Inno Setup 6`, `%LOCALAPPDATA%\Programs\Inno Setup 6` ("install for me only") or PATH; otherwise `set ISCC=C:\path\to\ISCC.exe` |
| Code-signing certificate (recommended) | OV or EV Authenticode `.pfx` + Windows SDK `signtool` | Reduces SmartScreen and antivirus warnings |

## 2. Versioning

- **Single source of truth:** `src/AiTawan/__init__.py` → `__version__ = "1.0.1.0"` (and the same number in `pyproject.toml`; a test checks both). The installer file name, the Windows file version and "About" all read it from there.
- **Four numbers, `MAJOR.MINOR.PATCH.BUILD`** (like the Windows file version): MAJOR for breaking `.aiflow` or plugin-SDK changes, MINOR for features, PATCH for fixes, BUILD for a rebuilt release with no code change. **Platform and Trainer use the same number** for a release (decided 2026-10-03). The plugin SDK has its own version (`AiTawan/sdk/version.py`); bump it only when the plugin API changes.
- **Never change** the installer `AppId` in `AiTawan-Platform.iss`. Upgrades and uninstall depend on it.

## 3. Build

```bat
build.bat            :: dev build   - PyInstaller + tests + smoke test (fast, NOT for customers)
build.bat release    :: release     - Nuitka (compiled) + tests + smoke test + sign + installer + SHA256
```

Steps performed by `build.bat release`:

| # | Step | Stops the release when… |
|---|---|---|
| 1 | `pytest` on the source | any test fails |
| 2 | `build_exe.py --tool nuitka` → `dist\AiTawan-Platform\` (trimmed; bundle verified) | build error, or icons / data files missing, or a plugin was bundled by mistake |
| 3 | `smoke_test.py` on the built exe (self-test, headless engine, plugins, deploy, self-loop refused, image end-to-end, ports released) | any check fails |
| 4 | Sign `AiTawan-Platform.exe` (if `AITAWAN_SIGN_CERT` is set) | signing / verification fails |
| 5 | Inno Setup → `Output\AiTawan-Platform-Setup-<ver>.exe`, then sign it | compile error |
| 6 | `AiTawan-Platform-Setup-<ver>.exe.sha256` | — |

Signing environment variables: `AITAWAN_SIGN_CERT`, `AITAWAN_SIGN_PASSWORD`, optional `AITAWAN_TIMESTAMP_URL`.
**Never commit the certificate or its password.**

## 4. Test on a clean machine (mandatory for every release)

Use a **fresh Windows VM snapshot with no Python installed**. This is the only way to catch missing DLLs.

| # | Check | Expected |
|---|---|---|
| 1 | Run the installer as a normal user | UAC prompt, then wizard; SmartScreen shows the publisher name (if signed) |
| 2 | Choose plugin folder `D:\Plugins` (or the default), tick the example plugin | Installs without errors; no "installation check" warning |
| 3 | Start from the Start Menu | Window opens; Original + Plugins tabs; "RGB to Grayscale" listed with icon |
| 4 | Help → About | Correct version, plugin folder, log folder |
| 5 | Trigger → Camera Input → RGB to Grayscale → Debug; loop Camera → Trigger; On; Play | Gray live image in Debug; no memory growth over 10 min (Task Manager) |
| 6 | Close window → reopen immediately | Opens (no "port in use"); no leftover `AiTawan-Platform.exe` in Task Manager |
| 7 | Start twice | Second start: "already running" message |
| 8 | Start Menu → AiTawan Engine (headless), then "connect to running Engine" | UI connects; stop via Task Manager |
| 9 | Copy a broken plugin into the plugin folder, Plugins tab → ⟳ Reload | Listed under "⚠ Off or not loaded"; app works |
| 9a | Plugins → New box… (template "Routing", 2 outputs, one setting) → Create box; wire both outputs; On; Play | Box appears without restart, its settings dialog matches the preview; messages go to ONE output |
| 9b | Right-click the new box → Edit box… (add a setting) → Save; Switch off; Switch on; Delete | Canvas box updated; off/on via Reload; folder in the Recycle Bin |
| 10 | Install the **previous** release, then this one over it | Upgrade in place; plugins/settings kept |
| 11 | Uninstall → answer "No" | Program removed; plugin folder + `C:\ProgramData\AiTawan` kept |
| 12 | Silent install (`/VERYSILENT /SUPPRESSMSGBOXES /PLUGINDIR=...`) + silent uninstall | Exit code 0, no dialogs |
| 13 | Scan the installer with Windows Defender (and VirusTotal for release candidates) | No detections (false positives → submit to the vendor before shipping) |

Record the results in the release notes (template below).

## 5. What to deliver to users

A **release package** (zip or download page) per version:

```
AiTawan-Platform-1.0.1.0\
├── AiTawan-Platform-Setup-1.0.1.0.exe          signed installer
├── AiTawan-Platform-Setup-1.0.1.0.exe.sha256   checksum
├── INSTALL_TH.pdf                            docs/user/INSTALL_TH.md exported to PDF
└── RELEASE_NOTES_1.0.1.0.pdf                   what changed / known issues
```

- **Distribution:** use a download link (company portal, SharePoint or Drive) rather than email attachments. Many mail servers block `.exe` files.
- **Always publish the SHA256 value next to the link.** Users can then verify the file (INSTALL_TH section 3).
- **Keep every shipped installer** (e.g. `\\fileserver\releases\AiTawan-Platform\1.0.1.0\`). This allows rollback: uninstall, then install the previous version. Plugins and settings are kept.

### Release notes template

```markdown
# AiTawan Platform 1.0.1.0 (2026-10-xx)
## New
- ...
## Fixed
- ...
## Known issues
- ...
## Compatibility
- Plugin SDK: 1.0 (plugins declaring "sdk_version": ">=1.0,<2.0" work)
- .aiflow files from: 1.0.x
## Tested on
- Windows 11 23H2 (clean VM): checklist 1–13 passed on <date> by <name>
```

## 6. Where things live on a customer PC

| What | Path |
|---|---|
| Program | `C:\Program Files\AiTawan-Platform\` |
| Plugins | chosen during setup, default `C:\AiTawan-Plugins\` |
| Machine settings | `C:\ProgramData\AiTawan\config.json` (`plugin_dir`, `rep_port`, `pub_port`) |
| Per-user settings (optional) | `%APPDATA%\AiTawan\config.json` (overrides machine settings) |
| Logs | `%LOCALAPPDATA%\AiTawan\logs\` (`aitawan-ui.log`, `aitawan-engine.log`, `selftest-report.txt`; rotating 5 × 5 MB) |

Settings precedence: command line > environment variables (`AITAWAN_PLUGIN_DIR`, `AITAWAN_REP_PORT`, `AITAWAN_PUB_PORT`) > user config > machine config > defaults.

## 7. Plugin runtime inside the exe

Plugins and Python Script nodes can only import libraries that are **inside the exe**. Customers cannot `pip install` extra packages. The list is `PLUGIN_RUNTIME` in `build_exe.py`: currently numpy, OpenCV (cv2), pydantic and pyzmq.

- Adding a library there is a product decision: bigger installer, but more plugins possible. Document it in the release notes.
- Pure-Python dependencies can be shipped by a plugin in its own `lib/` folder (see `docs/plugin-architecture.md`).

## 8. AI model nodes (.aimodel)

Decided 2026-10-02: the exe **bundles onnxruntime-gpu** (CUDA 12 build, versions 1.21-1.26). NVIDIA CUDA / cuDNN
DLLs are **not** bundled (no redistribution question); customers who want the GPU backend install them.

| Backend in the node | Works on the customer PC when |
|---|---|
| ONNX Runtime (CPU) | always |
| ONNX Runtime (CUDA) | NVIDIA driver + **CUDA Toolkit 12.x** + **cuDNN 9 for CUDA 12** installed (the program finds `CUDA_PATH\bin` and `C:\Program Files\NVIDIA\CUDNN\v9.x\bin\12.x` itself) |
| PyTorch (CPU / CUDA) | the customer installed PyTorch in the same Python - **not possible with the exe**; source installs only |

Build PC:
- `pip install "onnxruntime-gpu>=1.21,<1.27" cryptography` - `build_exe.py` refuses to build with the CPU package
  or with onnxruntime-gpu 1.27+ (those need CUDA 13 + driver 580+ on every customer PC).
- `set AITAWAN_TEST_AIMODEL=<a real .aimodel>` before `build.bat release`: the smoke test then runs the model in
  the built exe with ONNX Runtime CPU (must pass) and CUDA (reported; needs CUDA 12 + cuDNN 9 on the build PC).
- Support on a customer PC: `AiTawan-Platform.exe --check-model <file.aimodel> --backend "ONNX Runtime (CUDA)"`
  writes `%LOCALAPPDATA%\AiTawan\logs\checkmodel-report.json`; `--self-test` lists the CUDA/cuDNN folders found.
