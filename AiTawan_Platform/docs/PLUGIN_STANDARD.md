# AiTawan Plugin Standard (v1)

The one way to make a plugin box for AiTawan Platform: by hand, with **+ New box**, or by an AI agent.
Every plugin we release follows this file, is compiled (no source code shipped) and passes the checks in section 7.

> **สรุปภาษาไทย:** กล่อง plugin ทุกตัวของเรามี 1 โฟลเดอร์ = 1 plugin (`plugin.json`, `nodes.py`, `icons/`,
> `tests/`). โค้ด import แค่ `AiTawan.sdk` (+ numpy / cv2 / ไฟล์ของตัวเองแบบ relative import),
> งานหนักผ่าน `run_blocking`, ภาพผ่าน `images.write(..., owner=self)`.
> ตอนพัฒนาใช้ `.py` ได้ตามปกติ ส่วนตอนส่งลูกค้าต้อง compile เป็น `.pyd` (ไม่มีซอร์ส) ด้วย
> `build_plugin.py` ซึ่งจะตรวจตามกฎข้อ 4 ให้เอง
> เริ่มต้นได้ 2 ทาง: **+ New box** ในแท็บ Plugins (กล่องง่าย ๆ ไม่ต้องเขียนโค้ดมาก)
> หรือคัดลอก `examples/plugin_template/my_box` (กล่องใหญ่ หลายไฟล์ มีเทสเอง)

---

## 1. Start

| Way | When | Result |
|---|---|---|
| Platform → Plugins tab → **+ New box** | a box = settings + one `process()`; no code or a little code | plugin folder in `C:\AiTawan-Plugins\<id>` incl. `tests/` and README with the release steps |
| copy `examples/plugin_template/my_box` | bigger boxes: several modules, own unit tests, `lib/` | same layout, written by hand |
| AI agent | give the agent **this file** + the task (section 9) | same layout |

## 2. Folder layout

```
<id>\                          id = folder name: lowercase letters, digits, _   (e.g. edge_check)
    plugin.json                manifest (section 3)
    nodes.py                   ENTRY module: the box classes (spec, settings, process)
    processing.py              optional: the work as plain functions (any number of modules, any names)
    node_spec.py               only in Node Builder boxes: GENERATED, never edit by hand
    icons\<NodeType>.svg       icon per box, file name = node type (svg or png)
    tests\test_<id>.py         tests - NOT shipped in a release
    lib\                       optional: third-party PURE-Python packages (copied as is, not compiled)
    README.md                  what the box does, settings, ports
    __init__.py                optional and EMPTY
```

Module and folder names: Python names only (`edge_check.py`, not `edge-check.py`).

## 3. `plugin.json`

```json
{
  "id": "edge_check",
  "name": "Edge Check",
  "version": "1.0.0",
  "author": "AiTawan Solution",
  "description": "One sentence: what the box does.",
  "sdk_version": ">=1.0,<2.0",
  "entry": "nodes",
  "nodes": ["EdgeCheckNode"],
  "category": "Inspection",
  "python_requires": ">=3.12",
  "requirements": [],
  "isolation": "in_process",
  "permissions": [],
  "enabled": true,
  "license": "Proprietary (AiTawan Solution)"
}
```

- `nodes` lists EVERY node type of the plugin (the loader checks the exact set).
- `node_type` (`EdgeCheckNode`) and `id` are permanent after release: saved flows store them.
- `requirements`: only libraries the platform exe already ships (numpy, opencv, pydantic, pyzmq); anything else
  pure-Python goes into `lib\`.
- `"builder": {...}` exists only in Node Builder boxes (it makes **Edit box…** possible); the release build removes it.

## 4. Code rules (MUST - checked by `build_plugin.py --check` / `release_problems()`)

1. Import only from `AiTawan.sdk` (`BaseNode, NodeMessage, NodeSpec, ParamSpec, NodeUserError, images`, and since
   SDK 1.2 `connections`), numpy, cv2,
   the standard library, `lib\`, and your own modules with **relative imports** (`from .processing import ...`).
   Never `AiTawan.core` / `AiTawan.ui`.
2. `__init__.py` empty (or absent). Code lives in modules.
3. No `__doc__` at run time (docstrings are removed when compiled) - put texts in normal strings.
4. No `inspect.getsource()` / reading your own `.py` files - a release has no `.py`.
5. Data files next to the code: `Path(__file__).parent / "models" / "x.onnx"` (works compiled too).

## 5. Box rules (MUST)

| Rule | How |
|---|---|
| One message in → result out | `async def process(self, msg)`: return `msg`, `None` (stop), or a list `[msg, None]` (one entry per output) |
| Never block the Engine | anything > ~1 ms: `result = await self.run_blocking(func, args...)` |
| Images only in shared memory | read `images.read(msg.img)`; write `msg.img = images.write(img, owner=self)` (one reused block per box) |
| Payload = small JSON | `msg.payload["<id>"] = {...}` under the plugin's own key; never arrays / bytes / objects |
| Don't change the input image in place | `images.read` returns a copy; other branches may read the same block |
| User errors are readable | `raise NodeUserError("what is wrong and what to do")` → red box with that text |
| Settings | `ParamSpec(name, type, default, label, description, min_value, max_value, options)`; read with `self.get_param(name, default)` and fall back on bad values |
| Stop Flow / remove | release cameras, files, threads in `on_flow_halted()` (quick, non-blocking) and `dispose()` (call `super().dispose()`) |
| No global state between boxes | keep state on `self`; two boxes of the same type must not share it |

### SDK 1.2 additions (AiTawan Platform with the Database work)

| What | Use |
|---|---|
| `self.emit(msg)` / `self.emit([msg, None])` | send a result LATER from a background thread / task (thread-safe; dropped while the flow is Off). For boxes that must not make the flow wait (database, network). Test with `AiTawan.sdk.testing.capture_emits(node)` |
| `connections.get_profile(name, kind="postgres")` | database connection of this PC (host, port, database, user, password, options); `ProfileError` = readable text for the user |
| `ParamSpec(type="select", options_from="connections:postgres")` | dropdown filled with the connection profiles of the PC (Tools > Database Connections…) |
| `connections.register_tester(kind, fn)` | makes the **Test connection** button work for that kind (`fn(profile) -> "Connected: ..."`, runs in the Engine) |
| `ParamSpec(type="text")` | multi-line text (SQL, templates) - not checked as Python like `code` |
| `"sdk_version": ">=1.2,<2.0"` | required in `plugin.json` when a plugin uses any of these |

Drivers the customer installs (e.g. psycopg for PostgreSQL) go into the plugin's `lib\` with
`py -3.12 -m pip install --target <plugin>\lib <package>`; import them lazily (inside a function) and turn a missing
driver into a `NodeUserError` that shows that command. Do not list them in `requirements` (checked before `lib\` is on
the path) and never ship a customer-installed `lib\` in a release (build from the source folder, which has no `lib\`).
Example: `AiTawan_Plugins\postgres_db`.

## 6. Tests (MUST)

`tests/test_<id>.py`, run in the plugin folder with the platform's Python (3.12):

```python
from pathlib import Path
from AiTawan.sdk.testing import load_plugin, make_image_message, run_node

PLUGIN = Path(__file__).resolve().parents[1]

def test_known_input_gives_known_output():
    node = load_plugin(PLUGIN)["EdgeCheckNode"]("t1")      # loaded exactly like the platform does
    try:
        out = run_node(node, make_image_message(frame))
        assert out.payload["edge_check"]["count"] == 3
    finally:
        node.dispose()
```

At least: the box loads, one known input → known output, the "no image / bad input" error.
(`load_plugin` needs SDK 1.1 = AiTawan Platform 1.0.1.0 or newer.)

## 7. Check and release

```bat
cd <plugin folder>
python -m pytest -q tests                                                    :: 1. tests
python E:\dev\AiTawan_V2.0.0.0\AiTawan_Installer\plugins\build_plugin.py . --check   :: 2. rules (seconds)
python E:\dev\AiTawan_V2.0.0.0\AiTawan_Installer\plugins\build_plugin.py .           :: 3. compile
```

Step 3 (Nuitka, platform venv with Python **3.12**) writes `AiTawan_Installer\plugins\dist\plugins\<id>\`:
`plugin.json` (without `builder`), `icons\`, `README.md`, `lib\`, and `<module>.cp312-win_amd64.pyd` for every module -
**no `.py`**. It then loads that folder with the real loader in a separate process and fails if a box is missing.
Ship that folder (installer or copy to `C:\AiTawan-Plugins\<id>`; close the platform first: a loaded `.pyd` is locked).

Keep the source folder in version control: a compiled box cannot be edited (Edit box… / nodes.py are gone).

## 8. What the platform does with it

- Loads `.py` and compiled `.pyd` the same way; a `.pyd` wins over a `.py` of the same name (warning shown).
- A `.pyd` for another Python ("compiled for another Python … rebuild") or a changed `.pyd` after loading
  ("restart AiTawan Platform") is reported in the Plugins tab.
- Version bump rules: change `version` in plugin.json for every release; new settings get defaults so old flows
  keep working; never rename `node_type`, setting names, or remove outputs that flows may use.

## 9. Brief for an AI agent (copy with this file)

```
Task: make an AiTawan Platform plugin box "<name>" that <does what>.
Inputs/outputs: <ports>. Settings: <name: type, default, range>. Output payload: msg.payload["<id>"] = {...}.
Follow docs/PLUGIN_STANDARD.md exactly:
- start from examples/plugin_template/my_box (copy, rename to <id>, rename MyBoxNode to <NodeType>)
- rules of sections 4 and 5; tests of section 6 with known input -> expected output
- done = `python -m pytest -q tests` passes and `build_plugin.py <folder> --check` prints OK
- do not touch the platform source; do not add dependencies outside section 3
```

## 10. Checklist

- [ ] folder name = `id`; `nodes` lists every node type; icon per node type
- [ ] imports: `AiTawan.sdk` + numpy / cv2 / stdlib / relative only; `__init__.py` empty
- [ ] heavy work in `run_blocking`; image via `images.write(owner=self)`; payload under own key
- [ ] readable `NodeUserError` messages; resources released in `on_flow_halted` / `dispose`
- [ ] `tests/` pass; `build_plugin.py --check` OK; release build OK (no `.py` in output)
- [ ] README: what it does, settings, ports; `version` bumped
