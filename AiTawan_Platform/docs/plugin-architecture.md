# Plugin Architecture: User-Created Nodes

**Status:** Phase 1 implemented · Phases 2–4 proposed · **Applies to:** AiTawan-Platform V1.x · **Related:** AGENTS.md (rules 2, 3, 6, 7, 8), flow-execution.md

## Phase 1: what is implemented

| Piece | Where |
|---|---|
| Plugin SDK (`SDK_VERSION = 1.0.0`): `BaseNode`, `NodeMessage`, `NodeSpec`, `ParamSpec`, `NodeUserError`, `images.read/write/release`, `run_blocking`, `logger` | `src/AiTawan/sdk/` (`__init__.py`, `images.py`, `version.py`, `testing.py`) |
| `plugin.json` schema + version checks (dependency-free, so they work in the `.exe`) | `src/AiTawan/messages/plugin_manifest.py` (`PluginManifest`, `PluginStatus`) |
| Validating loader: discover → validate → load → verify → register; loads a plugin completely or not at all; each plugin imported as `aitawan_plugins.<id>`; node-type clash detection; requirement, SDK and Python checks; warning when a plugin imports `AiTawan.core`; legacy single-file plugins still load | `src/AiTawan/core/plugin_loader.py` |
| Registry tracks `plugin_id`, `plugin_version` and category; `GetPluginStatus` ZMQ command | `core/node_registry.py`, `core/zmq_server.py` |
| UI: Plugins tab refreshes once the Engine has loaded plugins in the background; plugins that failed to load are listed under "⚠ Plugin problems", with the reasons in the tooltip | `ui/main_window.py` |
| Example plugin **RGB to Grayscale** | `examples/plugins/rgb_to_grayscale/` (install by copying the folder to `C:\AiTawan-Plugins\`) |
| Tests | `tests/test_plugin_system.py` |

## Phase 2 (UX): what is implemented (2026-10-03)

| Piece | Where |
|---|---|
| Node Builder: new box from a template, settings dialog designer with live preview, edit later (keeps `nodes.py`), export as built-in | `src/AiTawan/nodebuilder/` (pure Python), `ui/node_builder_dialog.py`, `docs/node-builder.md` |
| `ReloadPlugins` (flow Off only): unregister plugin nodes, forget modules, read the folder again | `PluginLoader.reload()`, `zmq_server.py`, UI `MainWindow.reload_plugins()` |
| Plugins tab: + New box, ⟳ Reload, right-click Edit box / Switch on-off / Delete (Recycle Bin) / Open folder / Export as built-in | `ui/main_window.py` |
| Several outputs: `process()` returns a list, one entry per output | `BaseNode.normalize_output`, `EngineScheduler._route` |

## SDK 1.2 (2026-10-04, Database work)

| Piece | Where |
|---|---|
| `BaseNode.emit()`: results sent later from threads / tasks (engine routes them with `call_soon_threadsafe`, run epoch respected) | `core/base_node.py`, `EngineScheduler._emit_from_node`; test helper `sdk.testing.capture_emits` |
| Thread-safe status publishing (`set_status` from worker threads) | `ZmqServer._on_node_status` / `_enqueue_pub` |
| Database connection profiles (file per PC, DPAPI passwords), `AiTawan.sdk.connections`, `TestConnection` command, Tools > Database Connections… dialog, `options_from="connections:<kind>"` selects | `messages/connection_profiles.py`, `sdk/connections.py`, `core/zmq_server.py`, `ui/db_connections_dialog.py`, `ui/settings/settings_dialog.py` |
| `ParamSpec` type `text` (multi-line, not Python-checked) | `ui/settings/settings_dialog.py` |
| First plugin using it: PostgreSQL (`AiTawan_Plugins\postgres_db`) | its README |

Still open from Phase 2: `plugin_id@version` in `.aiflow`, an `aitawan-plugin check` command line.


## 1. Goals and constraints

| Goal | What it means |
|---|---|
| Easy to write | A useful node is one folder with a small manifest, one `.py` file and an optional icon. |
| Safe for the platform | A broken plugin never crashes the Engine, the UI or other plugins. Errors show up in the UI, not only in a log. |
| Stable contract | Plugins use a small, versioned **SDK**, not Engine internals, so core refactors don't break them. |
| Fits the architecture | UI and Engine stay separate processes. **The UI never imports plugin code**, only reads its manifest data and icon files. Images go through shared memory only. |
| Works with the compiled `.exe` | Core code stays compiled and hidden (rule 8). Plugins stay raw `.py` in `C:\AiTawan-Plugins`. |

**Current state:** `core/plugin_loader.py` imports every top-level `*.py` in the plugin folder and registers every `BaseNode` subclass it finds. It has no manifest, versioning, validation report, dependency handling or isolation, and no way to reload. It also has a small bug: the "category → Plugins" fix is applied to a *copy* of the spec, so it has no effect. The loader already tags nodes with `origin="plugin"` and resolves their icons, which drives the **Plugins** tab.

## 2. File structure and formats

### 2.1 Plugin root

```
C:\AiTawan-Plugins\                     # configurable: --plugin-dir
├── acme_vision\                       # ONE folder = ONE plugin (folder name == plugin id)
│   ├── plugin.json                    # REQUIRED manifest (metadata + nodes + requirements)
│   ├── __init__.py                    # optional; entry module (can also be nodes.py etc.)
│   ├── nodes\                         # node implementations (any layout you like)
│   │   ├── detector.py
│   │   └── blur.py
│   ├── icons\                         # icons: <node_type>.svg|png  (file name == node_type)
│   │   ├── AcmeDetectorNode.svg
│   │   └── AcmeBlurNode.svg
│   ├── models\                        # optional assets (weights, labels, ...), read-only
│   ├── lib\                           # optional vendored pure-Python dependencies
│   ├── requirements.txt               # optional: documents deps (NOT auto-installed)
│   └── README.md                      # optional: shown in the plugin manager
├── _disabled\                         # plugins moved here are ignored
└── legacy_single_file.py              # still supported (V1 compatibility), no manifest
```

**Rules**

- A folder counts as a plugin only if it contains `plugin.json`. Names starting with `_` or `.` are skipped.
- Icons use the same rule as built-in nodes: `icons/<node_type>.<ext>`, with `node_type` matched **exactly**. The Engine resolves the icon and sends its absolute path to the UI, so the Library and the canvas use the same file.
- `node_type` must be **globally unique**. Convention: prefix with the vendor or plugin, e.g. `AcmeDetectorNode`. The loader rejects any clash with a built-in node or another plugin, rather than silently overriding it.

### 2.2 `plugin.json` (the manifest)

```json
{
  "id": "acme_vision",
  "name": "ACME Vision Tools",
  "version": "1.2.0",
  "author": "ACME Automation",
  "description": "Object detection and image filters.",
  "sdk_version": ">=1.0,<2.0",
  "entry": "nodes",
  "nodes": ["AcmeDetectorNode", "AcmeBlurNode"],
  "category": "ACME Vision",
  "python_requires": ">=3.12",
  "requirements": ["onnxruntime>=1.18"],
  "isolation": "in_process",
  "permissions": ["camera", "filesystem:read:models"],
  "enabled": true
}
```

| Field | Required | Purpose |
|---|---|---|
| `id` | yes | Unique id; must equal the folder name (`[a-z0-9_]+`). |
| `version` | yes | SemVer of the plugin, shown in the UI. |
| `sdk_version` | yes | Range of AiTawan **SDK** versions it supports. Incompatible plugins are refused with a clear message. |
| `entry` | yes | Module (relative to the plugin folder) that defines or imports the node classes. |
| `nodes` | yes | Node types the plugin declares. The loader checks that exactly these are registered, which catches typos and stray classes. |
| `category` | no | Default Library category for the plugin's nodes. |
| `requirements` | no | Declared third-party dependencies, checked (not installed) at load time. |
| `isolation` | no | `in_process` (default) or `subprocess` (see §3.4). |
| `permissions` | no | Declared capabilities. Informational in V1, enforceable later. |

The manifest is validated with a **Pydantic model** (`PluginManifest`) in `AiTawan/messages/`, the shared-schema package, so the UI can show manifest data without importing plugin code.

### 2.3 Node code: written against the SDK only

```python
# acme_vision/nodes/blur.py
from AiTawan.sdk import BaseNode, NodeMessage, NodeSpec, ParamSpec, images, NodeUserError

class AcmeBlurNode(BaseNode):
    @classmethod
    def define_spec(cls) -> NodeSpec:
        return NodeSpec(
            node_type="AcmeBlurNode", name="Blur", category="ACME Vision",
            params=[ParamSpec(name="ksize", type="int", default=5, min_value=1, max_value=99, step=2)],
            inputs=1, outputs=1,
        )

    async def process(self, msg: NodeMessage) -> NodeMessage | None:
        if msg.img is None:
            raise NodeUserError("Blur needs an image input (msg.img is empty)")
        frame = images.read(msg.img)                       # shared memory -> ndarray
        k = int(self.get_param("ksize", 5)) | 1
        blurred = await self.run_blocking(cv2.GaussianBlur, frame, (k, k), 0)  # off the event loop
        msg.img = images.write(blurred, owner=self)        # ndarray -> per-node shm block
        msg.payload["blur_ksize"] = k
        return msg
```

`AiTawan.sdk` is a new, small, **versioned facade** (`SDK_VERSION = "1.0"`) that re-exports:

- `BaseNode`, `NodeMessage`, `NodeSpec` and `ParamSpec`
- `NodeUserError`, for user-facing errors: the node turns red with the message and the log gets one line
- `images.read`, `images.write` and `images.release`, the shared-memory helpers, each node reusing its own block
- `BaseNode.run_blocking()`, a wrapper around `asyncio.to_thread` for CPU-heavy work (rule 6)
- `self.logger` and `self.set_status()`
- the lifecycle hooks `on_flow_authorized`, `on_flow_halted` and `dispose`

Plugins **must not** import `AiTawan.core.*`. The loader warns about it, and CI for first-party plugins treats it as an error.

## 3. Loading mechanism

### 3.1 When loading happens

| Moment | What happens |
|---|---|
| Engine start | Full scan runs in a **background thread**. The ZMQ server is already answering, so the UI never waits. |
| `ReloadPlugins` command (new; a menu item in the UI) | Re-scans, loads new or changed plugins, and unloads removed ones. Refused while the flow is **On** (instances are live). |
| UI start / after a reload | The UI calls `GetAvailableNodes` (specs with `origin`, `plugin_id` and icon path) and `GetPluginStatus` (per-plugin load report). |

### 3.2 Pipeline: discover → validate → load → verify → register

```
for each folder in plugin_dir (sorted, skip _/. and _disabled):
  1. DISCOVER   plugin.json present?                         -> else skip (or legacy *.py path)
  2. VALIDATE   parse manifest with PluginManifest           -> error: "manifest invalid: <field>"
                id == folder name, sdk_version compatible,
                python_requires ok, requirements importable (importlib.metadata / find_spec)
  3. LOAD       import entry module under a private package name
                "aitawan_plugins.<id>" with the plugin folder (+ lib/) on a scoped path;
                exceptions are caught and recorded, never propagated
  4. VERIFY     collect BaseNode subclasses defined in the plugin package;
                define_spec() must succeed and pass NodeSpec validation;
                node_type set == manifest.nodes; no clash with built-ins/other plugins;
                (optional) instantiate once with default params as a smoke test
  5. REGISTER   registry.register(cls, origin="plugin", plugin_id=id, source_dir=folder)
                -> icon resolved from icons/<node_type>.<ext>
  record PluginStatus{id, version, state: loaded|failed|disabled|incompatible, errors[], nodes[]}
```

**Key details**

- **All or nothing per plugin.** If any declared node fails verification, none of that plugin's nodes are registered. That avoids half-loaded plugins.
- **Namespacing.** Each plugin is imported as `aitawan_plugins.<id>`, with relative imports inside it working. Two plugins can then both have a `utils.py` without colliding, which the current flat `aitawan_plugin_<stem>` import doesn't handle.
- **Dependencies.** The compiled `.exe` cannot `pip install` at runtime. Plugins may **vendor** pure-Python dependencies in `lib/`, which is added to that plugin's import path. Heavy native dependencies are either shipped with the platform or require `isolation: "subprocess"` with the plugin's own Python environment (§3.4). Missing requirements lead to `state = failed` with a message such as "requires onnxruntime>=1.18".
- **Reload.** Unregister the plugin's node types, drop its `aitawan_plugins.<id>*` modules from `sys.modules`, and load it again. Only allowed while the flow is Off. Flows that reference unloaded types show those nodes in an "unknown node" error state rather than crashing.
- **Hash and cache.** Store a hash of each plugin folder, so an unchanged plugin is skipped on reload and "changed on disk" can be reported.

### 3.3 Trust and safety

Plugins are arbitrary Python code with the same rights as the Engine, and the product should say so openly. Mitigations, in order of value:

1. **Explicit enable.** A new plugin appears as *disabled* (`enabled: false` in a local `plugins.lock.json`) until the user enables it once in the plugin manager, which shows the name, author, version and permissions.
2. **Failure containment.** Import errors, exceptions and timeouts are captured per plugin and per node. The Engine keeps running.
3. **Optional signing** for enterprise use: a list of allowed publisher keys, where the plugin ships `plugin.sig` over its file hashes.
4. **Subprocess isolation** (below) for untrusted or crash-prone code, such as native libraries or GPU drivers.

### 3.4 Isolation modes

| Mode | How | Use for | Cost |
|---|---|---|---|
| `in_process` (default) | Node runs in the Engine's asyncio loop; blocking work via `run_blocking` | Fast, simple nodes, most plugins | Pure-Python crashes are contained, but a segfault in a native library kills the Engine |
| `subprocess` | Engine creates a **proxy node** that forwards messages to a plugin worker process over ZMQ (DEALER/ROUTER). Images stay in shared memory. | Native / GPU / untrusted code, separate Python environment | About 0.1–0.5 ms extra per message; worker start-up time |

The subprocess worker is a small runner, `aitawan-plugin-host` (bundled with the `.exe`), that imports the plugin, speaks the protocol in §4.3 and sends heartbeats. The Engine supervises it:

- If a request isn't answered within the node's timeout, that node goes into error.
- If a heartbeat is missed, the worker is restarted, with back-off.
- Stop / Off releases or pauses the worker.
- Shutdown kills the whole process tree.

## 4. Data transmission and communication

### 4.1 The contract: `NodeMessage`, same as built-ins

| Part | Content | Transport |
|---|---|---|
| `msg.payload` | JSON-compatible `dict` of numbers, strings, lists and dicts; plus `timestamp`, added by the Engine | In memory in-process; JSON (or msgpack) to workers and the UI |
| `msg.img` | **Name** of a shared-memory block holding a numpy image | Only the name travels (rules 3 and 7) |
| return value | `NodeMessage` (routed downstream) or `None` (stop this path) | — |

**Rules for plugin authors**

1. **Never put raw arrays, bytes or objects in `payload`.** Use `images.write()` for images, and small JSON values for everything else. The Engine publishes payloads to the UI with `json.dumps(default=str)`, so non-JSON values would be turned into strings.
2. **Write images through `images.write(frame, owner=self)`.** That reuses one block per node, so streaming doesn't use more memory over time. The block is released when the node is disposed.
3. **Treat incoming images as read-only.** Copy before modifying, because other branches may read the same block.
4. **Keep payload keys namespaced** when they're plugin-specific, e.g. `payload["acme"]["boxes"]`, to avoid clobbering keys from other nodes.
5. **Don't block the event loop.** Anything over about 1 ms goes through `await self.run_blocking(...)`.
6. **Report errors, don't swallow them.** `raise NodeUserError("readable reason")` marks the node red with that text. Other exceptions are logged with a traceback.

### 4.2 Plugin ↔ Engine ↔ UI

```
 ┌────────────┐  ZMQ REQ/REP :5555 (commands)      ┌──────────────────────────────┐
 │   UI (Qt)  │ ─────────────────────────────────▶ │ Engine (asyncio)             │
 │            │ ◀───────────────────────────────── │  ├─ Scheduler (single-wire)  │
 │ Library    │  ZMQ PUB/SUB :5556 (node_status,   │  ├─ Registry (builtin+plugin)│
 │ Canvas     │  debug payload + shm name)         │  ├─ in_process plugin nodes  │
 │ Settings   │                                    │  └─ proxy nodes ──┐          │
 └────────────┘                                    └───────────────────│──────────┘
       ▲  reads icon FILES + manifest data only        ZMQ DEALER/ROUTER│ + shared memory
       │  (never imports plugin code)                                  ▼
       └──────────────────────────── C:\AiTawan-Plugins\<id>\  ◀── plugin host process
```

- **UI ↔ Engine** is unchanged. New commands: `GetPluginStatus`, `ReloadPlugins`, `SetPluginEnabled`. `GetAvailableNodes` also returns `plugin_id` and `plugin_version`.
- **Settings UI.** Settings forms are generated from `ParamSpec` (types `int`, `float`, `str`, `bool`, `select`, `file`, `code`), so plugins get settings dialogs without shipping UI code. Custom widgets aren't supported, because the UI must not run plugin code. A later option is a declarative `ui_hint` field such as slider, color or multiline.
- **Status.** Plugins call `self.set_status("processing" | "3/10" | ...)`, which is published over the existing PUB channel.

### 4.3 Engine ↔ plugin worker protocol (subprocess mode)

Envelope, JSON or msgpack over ZMQ DEALER/ROUTER. One worker can host all nodes of a plugin:

```json
{"v": 1, "type": "process", "req_id": "b7f…", "node_id": "AcmeDetectorNode_1a2b3c",
 "params": {"confidence": 0.5}, "msg": {"payload": {...}, "img": "aitawan_cam_9f…"}}
→ {"v": 1, "type": "result", "req_id": "b7f…", "msg": {...} | null}
→ {"v": 1, "type": "error",  "req_id": "b7f…", "user_error": true, "message": "…"}
   {"v": 1, "type": "status", "node_id": "…", "status": "processing"}
   {"v": 1, "type": "heartbeat"}      (worker → engine every 1 s)
   {"v": 1, "type": "create" | "update_params" | "halt" | "dispose" | "shutdown", …}
```

- Each request carries a timeout, set per node or plugin, 10 s by default. A late reply is discarded by `req_id`, the same way the scheduler already drops stale messages with its run counter.
- Frames stay in shared memory. Both processes attach by name, so no pixel data crosses the socket.

## 5. Lifecycle hooks available to plugins

| Hook | When | Typical use |
|---|---|---|
| `__init__` / `define_spec` | Deploy | Declare ports and params; cheap, no I/O |
| `on_flow_authorized(session)` | Flow turned **On** / node deployed while On | Self-triggering sources (like AutoTrigger) |
| `process(msg)` | Every incoming message | The work |
| `update_params` | Settings applied | Re-open devices, reload models |
| `on_flow_halted()` | Flow turned **Off** | Release cameras and handles; must not block |
| `dispose()` | Redeploy, reload or shutdown | Free everything, including shared-memory blocks |

## 6. Versioning and compatibility

- `AiTawan.sdk.SDK_VERSION` follows SemVer. Minor versions only add; breaking changes bump the major version and ship at least one release of deprecation warnings.
- The manifest's `sdk_version` is checked at load time. A plugin that doesn't match shows as *incompatible* with the reason, and its flows open with those nodes marked in red.
- `.aiflow` files store `plugin_id@version` per node, so a missing or changed plugin is detected when a flow is loaded.

## 7. Developer experience

- `aitawan-plugin new acme_vision`: a template with a manifest, one node, an icon placeholder and a test.
- `aitawan-plugin check <folder>`: runs the same validation pipeline offline (manifest, imports, specs, SDK-only imports) and prints the report.
- Test helper: `from AiTawan.sdk.testing import run_node` runs `process()` with fake shared memory, without the UI or Engine.
- The Plugins tab gains a status line per plugin: loaded, failed (hover for errors), disabled or incompatible.

## 8. Rollout plan

| Phase | Scope | Result |
|---|---|---|
| **P1: Foundations** | `AiTawan.sdk` facade + `images` helpers; `PluginManifest` schema; folder-based loader with validate/verify/all-or-nothing; namespaced imports; clash detection; `GetPluginStatus`; fix category bug; keep legacy single-file loading | Safe in-process plugins with clear errors |
| **P2: UX** | Plugin status in the Plugins tab; enable/disable; `ReloadPlugins`; `plugin_id@version` in `.aiflow`; `aitawan-plugin new/check` CLI | Easy authoring and management |
| **P3: Isolation** | `aitawan-plugin-host`, proxy nodes, DEALER/ROUTER protocol, heartbeats and timeouts, per-plugin Python environment | Crash-proof native/GPU plugins |
| **P4: Trust** | Signing / allow-list, enforced permissions (camera, filesystem, network) | Enterprise deployments |

**Recommendation:** implement P1 next. It needs no protocol changes, fixes the current loader's weak points, and gives plugin authors a stable SDK now. P3 can be added later without changing plugin code, because plugins only depend on the SDK.

## Compiled plugins (.pyd) - plugins without source code

A plugin module can be a compiled extension instead of a `.py` file. The loader treats both the same way and a
plugin may mix them (Python imports `x.<tag>.pyd` before `x.py`; a `.py` hidden this way is reported as a warning).

```
C:\AiTawan-Plugins\icamera\
    plugin.json
    icons\ICameraNode.svg
    nodes.cp312-win_amd64.pyd     <- compiled from nodes.py
    link.cp312-win_amd64.pyd      <- compiled from link.py (relative imports keep working)
```

- Build: `python AiTawan_Installer\plugins\build_plugin.py <plugin folder>` (Nuitka, output `dist\plugins\<id>`).
  Each module is compiled under its final name `aitawan_plugins.<id>.<module>`; the tool then loads the result with
  the real loader in a separate process and fails if a node is missing or a `.py` file was left behind.
- The tag must match the platform's Python (`cp312` = Python 3.12, 64-bit Windows). Another tag is reported as
  "compiled for another Python ... rebuild the plugin".
- Compiled modules cannot be unloaded from a running process: Reload works while the file is unchanged; after a
  new build is copied in, Reload reports "restart AiTawan Platform". Windows locks a loaded `.pyd`, so updating or
  deleting a compiled plugin needs the platform closed (installers use the platform's mutex to ask for that).
- `__init__.py` must be empty (it stays a source file). `lib\` (third-party pure-Python packages) is copied as is.
- Protection level: no Python source or bytecode is shipped; the logic is machine code. Text constants (messages,
  names) remain visible. Not unbreakable - keep real secrets out of client-side code.
- User boxes made with the Node Builder stay `.py` (the user edits them).

**Standard:** every plugin follows `docs/PLUGIN_STANDARD.md` (layout, rules, tests, `build_plugin.py --check`,
compiled release). SDK 1.1 adds `AiTawan.sdk.testing.load_plugin(folder)` for plugin tests;
`AiTawan.core.plugin_loader.release_problems(folder)` lists what would break a compiled build.
