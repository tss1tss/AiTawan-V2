# AiTawan — hand-off for the next session (after 1.0.1.0)

> **For the agent of the next session: read this file completely before changing anything.**
> It is the single starting point: rules, folder layout, what exists, what was verified, what is not, the backlog
> and how to work with the owner. Reply to the owner in **Thai**, concise, with exact commands.
> Written 2026-10-03 at the end of the 1.0.1.0 session.

## 0. TL;DR

- Two programs of **AiTawan Solution**: **AiTawan Platform** (node-based visual programming for AI / automation,
  PySide6 UI + asyncio Engine, separate processes over ZeroMQ) and **AiTawan Trainer** (offline PyTorch trainer
  with GUI, exports encrypted `.aimodel` files the Platform runs).
- Work folder: **`E:\dev\AiTawan_V2.0.0.0`** (this folder, next version 2.0.0.0; started 2026-11-06 as a
  copy of the 1.0.1.0 source without caches, `.venv`, build outputs and logs). Previous version: `E:\dev\AiTawan_V1.0.1.0`
  (keep as reference, do not edit). Frozen older release: `E:\AiTawan\V_1.0.0.1`.
- 1.0.1.0 added: **Node Builder** (users create / edit / remove plugin boxes from templates in the GUI), boxes with
  **several outputs**, one list of built-in nodes, plugins reload without restart. Details §4.2.
- **Nothing has ever been built for customers** (release scripts exist, never completed on Windows). §6.
- First thing to do in a new session: §9.

## 1. Folder layout

```
E:\dev\AiTawan_V2.0.0.0\
  HANDOFF.md            this file
  README.md             short description + first-start commands
  AiTawan_Platform\     platform source + tests + docs        (Python package: AiTawan, in src\AiTawan)
  AiTawan_Trainer\      trainer source + tests + docs          (packages: aitawan_trainer, aitawan_dataset, aitawan_setup)
                        setup_venv.bat creates .venv (torch 2.14.0 + torchvision 0.29.0, CUDA 12.6)
  AiTawan_Installer\
    platform\           build.bat [release], build_exe.py, smoke_test.py, AiTawan-Platform.iss, docs\INSTALL_TH.md/.pdf, docs\RELEASE.md
    trainer\            build_trainer.bat/.py, runtime\, models\, bin\, AiTawan-Trainer.iss, docs\distribution.md
C:\AiTawan-Plugins\      plugin folder of the platform (user boxes made with the Node Builder live here)
```

The installer scripts find `..\..\AiTawan_Platform` / `..\..\AiTawan_Trainer` automatically (also the archive
layout `..\..\platform` and the old dev layout); override with `AITAWAN_PLATFORM_SRC` / `AITAWAN_TRAINER_SRC`.
These folders are **not git repositories** on the owner's PC; the agent kept its own git copies in its sandbox,
which do not survive the session. Treat the files on the PC as the truth.

## 2. Binding rules from the owner (never break)

1. **"อันไหนไม่แน่ใจห้ามทำเด็ดขาด ไม่ใส่เข้าไปด้วย"**: if you are not sure something is correct, do not add it.
   Verify against real sources (installed package code, official docs) or leave it out and say so.
2. **Licensing:** no Darknet weights, no `.weights` import, no torchvision pretrained weights, no COCO / ImageNet
   weights or datasets. Only allowed pretrained weights: **DINOv2 (Apache-2.0)**. No code from Ultralytics (AGPL)
   or PyTorch_YOLOv4 (GPL); the YOLO models were written from the papers.
3. **Platform architecture** (`AiTawan_Platform\docs\AGENTS.md`): UI and Engine are separate processes, ZeroMQ
   only; the UI never imports `AiTawan.core` or plugin code; images only through shared memory (`msg.img` = block
   name), JSON payloads over ZMQ; single-wire dataflow; 1 ms auto-yield; blocking work off the event loop; core
   compiled into the exe (Nuitka), plugins stay `.py` in `C:\AiTawan-Plugins`.
4. **One name: AiTawan** (owner, 2026-11-06). The old product name is gone from code, paths and docs: package
   `AiTawan` (plugins import `AiTawan.sdk`), `aitawan_*`, `C:\AiTawan-Plugins`, `C:\ProgramData\AiTawan`,
   `%LOCALAPPDATA%\AiTawan`, `AITAWAN_*` env vars, mutexes `AiTawan-*-Running`. Never change the installer **AppIds**
   (Platform `{9C7E3F52-5B1A-4D8E-9E0B-2F4A6C1D7B3E}`, Trainer `{375F2146-74AD-4D71-9005-04C921EE1287}`).
5. Source folders hold source code only (+ tests, docs); build / installer files live in `AiTawan_Installer`.
6. Ask the owner (multiple-choice) when a decision is theirs; explain trade-offs and recommend one option.
7. Every product decision → a row in `AiTawan_Platform\docs\DECISIONS.md`.

## 3. Owner's environment

- Windows, NVIDIA **GTX 1650 4 GB**, works in Thai. Runs everything locally and pastes results back.
- Platform: system **Python 3.12.0**, PySide6, pyzmq, OpenCV, numpy 2.x, pydantic 2.13, cryptography.
  onnxruntime-gpu: project requires **`>=1.21,<1.27`** (CUDA 12 + cuDNN 9; 1.27+ need CUDA 13). The owner once had
  1.30 installed: check `python -m pip show onnxruntime-gpu`.
- Trainer: `.venv` must be **re-created** in `AiTawan_Trainer` with `setup_venv.bat` (a Windows venv cannot be
  moved: its `.exe` launchers keep the old path). Versions: torch 2.14.0+cu126, torchvision 0.29.0+cu126.
- After moving folders, `pip install -e .` must be run again in the new platform / trainer folder.
- Avoid OneDrive paths for projects / training runs (a NaN / rollback problem was traced to a OneDrive project).

## 4. What exists

### 4.1 From 1.0.0.1 (still valid)

**Platform** (`AiTawan_Platform`)
- Engine (`src\AiTawan\core`): scheduler, ZMQ REP/PUB server, shared-memory manager, plugin loader (`plugin.json`,
  SDK `AiTawan.sdk` v1.0), node registry. `run_app.py --self-test`, `--check-model FILE [--backend …]`.
- Built-in nodes: Trigger, AutoTrigger, Debug, Delay, Python Script, Camera Input, Image Slide,
  Classification Model, Object Detection Model (`.aimodel`; ONNX Runtime CPU/CUDA, PyTorch CPU/CUDA).
- `core\aimodel.py` (encrypted container, identical to the trainer's `aimodel_format.py` except the docstring),
  `core\inference.py` (numpy/OpenCV pre/post-processing; must stay identical to the trainer's predictor).
- UI: canvas, schema-driven settings dialog (`ParamSpec`: int/float/bool/select/code/file/folder, `file_filter`).

**Trainer** (`AiTawan_Trainer`)
- Dataset tools (classification class folders; detection projects with box/polygon labels, one-file labels
  import/export), training engine (checkpoints, resume, NaN rollback), classification archs from scratch, YOLOv3 /
  v3-tiny / v4 / v4-tiny from the papers, torchvision detectors with `weights=None`, mAP, GUI (Project, Label,
  Split, Train, Results, Predict + export `.aimodel` for the Platform), `aitawan_setup` doctor / model store.

**Installer** (`AiTawan_Installer`): platform `build.bat` (PyInstaller dev / Nuitka release → smoke test → Inno
Setup 6 → SHA256 → PDF guide; bundles onnxruntime-gpu, not CUDA/cuDNN); trainer `build_trainer.bat` (embedded
Python 3.12.10 runtime pack + DINOv2 model packs, Inno Setup 6.5; release needs the NVIDIA legal approval ref).

### 4.2 New in 1.0.1.0 (details: `AiTawan_Platform\docs\node-builder.md`)

- **Several outputs:** `process()` may return a list, one entry per output (`[msg, None]` = output 1 only); one
  message still goes to every output. `BaseNode.normalize_output`, `EngineScheduler._route`; wires keep `source_port`.
- **One list of built-in nodes:** `src\AiTawan\builtin_nodes\__init__.py` → `BUILTIN_NODES`. The UI library has no
  list of its own (filled from the Engine at start-up). The UI-only "Filter" placeholder was removed.
- **Node Builder** (Plugins tab → **+ New box**, Ctrl+Shift+N): tabs Box / Ports / Settings (live preview of the
  real settings dialog) / Code (edit `nodes.py`, variables list, Check code). Templates: image, data, routing
  (several outputs), blank. Writes `C:\AiTawan-Plugins\<folder>\{plugin.json (+ "builder" design), node_spec.py
  (generated: Settings dataclass, read_settings, OUTPUTS, pack_outputs, build_spec), nodes.py (user code, never
  overwritten; saved from the Code tab with nodes.py.bak), icons\, README.md}`. Code: `src\AiTawan\nodebuilder\`
  (pure Python) + `src\AiTawan\ui\node_builder_dialog.py`.
- In user code: `s = self.settings()` → `s.<key>`; `return pack_outputs(result=msg, original=original)`;
  each output with its own image needs its own slot: `images.write(img, owner=self, slot="gray")`.
- **Plugins tab** right-click: Edit box…, Switch off / on, Delete (Recycle Bin only), Open its folder,
  **Export as built-in node** (source checkout only; explains why when unavailable; also a button in the Node
  Builder). `ReloadPlugins` ZMQ command (flow must be Off); boxes on the canvas follow edited specs (wires from
  removed outputs are dropped, never moved). Port tooltips on the canvas from `inputs_info` / `outputs_info`.
- **Built-in node "Gray"** (`builtin_nodes\gray.py` + `GrayNode.svg`): made by the owner with the Node Builder and
  exported; output 1 = image, output 2 = gray image. Owner's code (an unused variable `original` is harmless).
- Installer: Inno Setup also found in `%LOCALAPPDATA%\Programs\Inno Setup 6` and via `set ISCC=…`; Thai customer
  guide §6 (Node Builder, plugin management) + PDF regenerated; `RELEASE.md` checklist rows 9a / 9b.
- Last fix of the session: circular import when a built-in module is imported before the registry (made
  `tests\test_ai_models.py` and `tests\test_builtin_nodes.py` fail to import on the owner's PC); regression test
  `test_builtin_module_can_be_imported_first`.

### 4.3 Database work (session 2026-10-04, after 1.0.1.0) - PostgreSQL first

Plan + owner's answers: Connection Profiles instead of Node-RED config nodes; the customer installs the database
server AND the driver (into the plugin's `lib\`); Stop Flow writes everything still buffered, then closes; PostgreSQL
first (MongoDB later, reusing `buffer.py`). Rows in `docs\DECISIONS.md` (2026-10-04).

- **SDK 1.2** (`SDK_VERSION = "1.2.0"`): `BaseNode.emit()` (results later from threads, `EngineScheduler._emit_from_node`),
  thread-safe status publishing (`ZmqServer._on_node_status`), `AiTawan.sdk.connections`, `ParamSpec(type="text")`,
  `options_from="connections:<kind>"` selects, `sdk.testing.capture_emits`.
- **Connection profiles:** `messages\connection_profiles.py` (file `%PROGRAMDATA%\AiTawan\db\connections.json`, DPAPI
  machine scope; env `AITAWAN_DB_PROFILES` for tests), UI **Tools > Database Connections…** (`ui\db_connections_dialog.py`),
  Engine command `TestConnection` (runs the tester registered by the plugin).
- **Plugin `postgres_db`** (source: `E:\dev\AiTawan_V2.0.0.0\AiTawan_Plugins\postgres_db`, install = copy to
  `C:\AiTawan-Plugins\postgres_db` + `py -3.12 -m pip install --target C:\AiTawan-Plugins\postgres_db\lib "psycopg[binary]"`):
  Insert (queue / wait), Update, Delete, Query; README in the folder.
- Verified in the sandbox (Python 3.13, no PySide6 / pyzmq / psycopg - PyPI blocked; pytest stand-in): plugin tests
  26 passed with a fake driver; the plugin loads with the real loader and runs in the real `EngineScheduler`
  (emit to output 1 / 2); `build_plugin.py --check` OK; every generated SQL statement executed on a real
  **PostgreSQL 16**; platform tests that can run here: no regression, `tests\test_db_core.py` passes.
- **NOT verified yet (owner's PC):** Qt parts (dialog, Tools menu, dropdown, `text` field), DPAPI on Windows
  (`test_profiles_round_trip...` checks `dpapi:`), the real psycopg driver (`tests\test_postgres_real.py` with
  `AITAWAN_PG_TEST`), the full `pytest`, writing to `C:\ProgramData\AiTawan\db` as a normal user.
- Known limits: on app close the UI waits ~2 s for the Engine, so a large unwritten queue can be cut off (Stop Flow
  first); a profile edit applies on the next flow On; at most 4 connections per profile.

## 5. Docs to read for each area

| Area | File |
|---|---|
| Architecture rules | `AiTawan_Platform\docs\AGENTS.md`, `SPEC.md` |
| Decisions (append!) | `AiTawan_Platform\docs\DECISIONS.md` |
| Plugins / SDK | `AiTawan_Platform\docs\plugin-architecture.md`, `docs\node-builder.md` |
| AI model nodes, `.aimodel` | `AiTawan_Platform\docs\ai-model-nodes.md` |
| Flow execution | `AiTawan_Platform\docs\flow-execution.md` |
| Trainer design | `AiTawan_Platform\docs\trainer-design.md`, `AiTawan_Trainer\docs\engine-gui-design.md` (§10 status) |
| Trainer test guide (Thai) | `AiTawan_Trainer\docs\E2E_TEST_TH.md` |
| Release / build | `AiTawan_Installer\platform\docs\RELEASE.md`, `AiTawan_Installer\trainer\docs\distribution.md` |
| Customer guides (Thai) | `AiTawan_Installer\platform\docs\INSTALL_TH.md`, `trainer\docs\INSTALL_TRAINER_TH.md` |
| Lessons from customer flows of another tool (.npj) | `AiTawan_Platform\docs\npj-flow-analysis.md` |
## 6. Verified / NOT verified at the end of 1.0.1.0

Verified by the agent (sandbox, Python 3.11, no PySide6 / pytest / torch available — pypi is blocked there; a small
pytest stand-in was used): platform non-Qt tests 106 passed; installer tests 10 + 19 passed with the new layout;
generated boxes of every template load and run through the real plugin loader.

Verified by the owner: the Node Builder dialog opens, boxes can be created, the Code tab is used, export as
built-in works (Gray).

**Not verified / open:**
- The owner has **not yet run the full `pytest`** in the new folder (last run in the old folder showed the import
  errors fixed above). Qt tests (`test_node_builder_ui.py`, `test_ui.py`, …) were never run by the agent.
- "Create box did not appear" (reported once): cause not confirmed; Create now selects the box in the Plugins tab
  or explains why it did not load. Ask the owner if it happens again (status bar / message text).
- **Never built**: no dev or release build has completed. Nuitka must include the onnxruntime DLLs (smoke test checks).
- **Version numbers inconsistent:** platform `__version__` / pyproject = **1.0.0** (installer uses it) while the
  owner calls the release 1.0.1.0; trainer pyproject **0.1.0** vs `aitawan_trainer.__version__` **0.2.0**.
  Ask the owner which numbers to use, then make them consistent.
- Trainer release blocked by the NVIDIA redistribution legal approval; `runtime\build_runtime.py lock` not run.
- No code-signing certificate (SmartScreen warning).
- Platform resizes with OpenCV, trainer with Pillow → confidences can differ in the 2nd–3rd decimal.
- `.aimodel` key is compiled in: stops casual copying, not a determined attacker.

## 7. Backlog (owner's requests + agreed next steps)

1. **Instance segmentation** (owner chose *instance*): trainer model + training + mask mAP + export, then a separate
   **Segmentation Model** node in the platform. Respect §2.2 licensing.
2. First real builds: platform `build.bat` then `build.bat release`; trainer `build_runtime.py lock` + internal
   media; clean-VM tests (`RELEASE.md`); fix what breaks.
3. Consistent version numbers (§6).
4. DINOv2 classification (only allowed pretrained weights; model packs already prepared).
5. Export torchvision detectors to `.aimodel` (only after verifying ONNX/TorchScript equivalence).
6. Decisions pending: bundle CUDA/cuDNN with the platform? code-signing certificate? trainer legal approval.
7. Database: verify §4.3 on the owner's PC, then MongoDB plugin (`mongodb_db`, reuse `buffer.py` / profiles,
   kind "mongodb"), optional spool-to-disk for rows that could not be written at shutdown.
8. Plugin Phase 2 leftovers: `plugin_id@version` in `.aiflow`, `aitawan-plugin check` command line; optional port
   labels drawn on the canvas (today: tooltips only).

## 8. Working method that worked + tool limits

- Plan → ask the owner only real decisions → implement → lint (`ruff`) + tests → write files to the owner's PC →
  owner runs Windows tests / GUI and pastes the output → fix. Keep answers in Thai.
- After any change, run the **whole** test suite (a change in one place broke imports elsewhere this session).
- Verify uncertain APIs against code installed on the owner's PC (stage the file from the venv) before using them.
- Before writing to the owner's PC: list the folder, compare sizes / mtimes, pass `expectedMtimeMs` so files the
  owner changed are never overwritten; the owner may also change files (e.g. export a built-in node) — pull them
  into your copy first.
- Device tools of the last session: write files (≤ 50 per call), stage files, list folders, request folder access.
  **No shell on the owner's PC: cannot delete, move or rename** — tell the owner which files to delete.
  Images written through the tools get C2PA metadata (size differs, content the same).
- Keep `core\aimodel.py` ≡ `aimodel_format.py`; keep `core\inference.py` ≡ trainer predictor pre/post-processing.
- Update `docs\node-builder.md`, `DECISIONS.md`, trainer `engine-gui-design.md` §10 / `E2E_TEST_TH.md` when
  features change.

## 9. Starting the next session

1. Read this file; then `AiTawan_Platform\docs\AGENTS.md` and `DECISIONS.md`.
2. Ask the owner for the result of (in `E:\dev\AiTawan_V2.0.0.0`):
   ```bat
   cd /d E:\dev\AiTawan_V2.0.0.0\AiTawan_Platform
   py -3.12 -m pip install -e .[dev,onnx-gpu]
   python -m pytest -q
   python run_app.py --self-test

   cd /d E:\dev\AiTawan_V2.0.0.0\AiTawan_Trainer
   setup_venv.bat
   .venv\Scripts\activate
   pytest -q

   cd /d E:\dev\AiTawan_V2.0.0.0\AiTawan_Installer\platform
   python -m pytest -q tests
   ```
3. Fix failures first; then ask the owner the version number of the next release and the priority of §7.
4. Before the next big change, consider freezing this folder like `E:\AiTawan\V_1.0.0.1` (copy, do not edit).
