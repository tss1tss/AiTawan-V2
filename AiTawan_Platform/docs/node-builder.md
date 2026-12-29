# Node Builder: create, edit and remove boxes

Two kinds of boxes:

| Kind | Where | Made by | Added / removed |
|---|---|---|---|
| **Built-in** (Original tab) | compiled into the program: `src/AiTawan/builtin_nodes/` | AiTawan Solution | source code + rebuild (see "Built-in nodes") |
| **Plugin** (Plugins tab) | `.py` files in the plugin folder (default `C:\AiTawan-Plugins`) | the user | Node Builder, Reload, right-click menu - no restart |

## วิธีใช้แบบย่อ (ผู้ใช้)

1. แท็บ **Plugins** → **+ New box** (หรือเมนู **Plugins → New box…**, `Ctrl+Shift+N`)
2. แท็บ **1. Box**: เลือก template, ตั้งชื่อกล่อง (node type / ชื่อโฟลเดอร์จะตั้งให้อัตโนมัติจากชื่อภาษาอังกฤษ), กลุ่ม, ไอคอน
3. แท็บ **2. Ports**: จำนวน input / output และแต่ละช่องเสียบ: **ชื่อในโค้ด**, **ป้าย** (เห็นเมื่อเอาเมาส์ชี้ที่ port บน canvas), **รับ/ส่งอะไร**, และ output ส่ง **ผลของกล่อง** หรือ **ข้อความเดิมตอนเข้ามา (ภาพต้นฉบับ)** เช่น output 1 = original, output 2 = ภาพที่ปรับแล้ว
4. แท็บ **3. Settings (dialog)**: เพิ่มช่องตั้งค่าของกล่อง ด้านขวาแสดง **หน้าต่างตั้งค่าจริง** ทันที แต่ละช่องกลายเป็น **ตัวแปร** ในโค้ด: `s = self.settings()` แล้วใช้ `s.threshold`
5. แท็บ **4. Code**: แก้ `nodes.py` ได้ในหน้านี้ (ด้านขวามีรายการตัวแปร ดับเบิลคลิกเพื่อแทรก, ปุ่ม **Check code** ตรวจ syntax) ส่วน `node_spec.py` สร้างอัตโนมัติ แก้ไม่ได้
6. **Create box** → สร้างโฟลเดอร์ใน `C:\AiTawan-Plugins\<ชื่อโฟลเดอร์>` โหลดทันที เปิดแท็บ Plugins และเลือกกล่องให้ (ถ้า flow เป็น On จะถามว่าให้ปิดแล้วโหลดเลยไหม; ถ้าโหลดไม่ได้จะแสดงสาเหตุ)
7. คลิกขวาที่กล่องในแท็บ Plugins: **Edit box…** (แก้ชื่อ / port / ช่องตั้งค่า โค้ดใน nodes.py ไม่หาย), **Switch off / on**, **Delete** (ย้ายไปถังขยะ Windows กู้คืนได้)
8. นำไปใช้เครื่องอื่น: คัดลอกทั้งโฟลเดอร์ไปไว้ในโฟลเดอร์ปลั๊กอินของเครื่องนั้น แล้วกด Reload

## Templates

| Template | Ports | What `nodes.py` starts with |
|---|---|---|
| Image processing | 1 in / 1 out | `process_image(frame, settings)` runs in a worker thread; result written back to `msg.img` (one reusable shared-memory block per box); `msg.payload[<folder name>] = {width, height}` |
| Data processing | 1 in / 1 out | reads / writes `msg.payload`; the image passes through |
| Routing (several outputs) | 1 in / 2-8 out | `choose_output(msg, settings)` returns 1, 2, … (0 = drop); `process()` returns a list with the message on that output only |
| Blank | 1 in / 1 out (0-8 out) | `process()` returns the message unchanged |

All templates: `self.settings()` returns the current values of every setting (keys as designed);
`raise NodeUserError("reason")` shows a red error on the box.

## Ports, settings variables, code (generated helpers)

`node_spec.py` (generated, rewritten on every save) provides to `nodes.py`:

| Name | Use |
|---|---|
| `Settings`, `read_settings(node)` | `s = self.settings()` → typed variables `s.<key>` (int / float / bool / str) |
| `OUTPUTS` (`INPUTS`) | port names in port order |
| `pack_outputs(**messages)` | `return pack_outputs(original=original, result=msg)` → one entry per output; unnamed outputs get nothing; an unknown name is a box error |
| `build_spec()` | NodeSpec incl. `inputs_info` / `outputs_info` (`key`, `label`, `description`) → canvas port tooltips |

Templates already use them; an output marked "original" gets `original = msg.model_copy(deep=True)` taken before the box changes the message.

**Code tab:** `nodes.py` can be edited in the dialog. New box: it follows the template until the user types in it
("Reset to template" goes back). Edit box: it shows the file; it is written only if changed (syntax checked first,
old file kept as `nodes.py.bak`, refused if the file was changed in another program meanwhile). Keys of saved
settings never change by themselves (the code uses them); only a setting added in the open window follows its label.

## Several outputs (Engine)

`process()` may return:

| Return | Sent to |
|---|---|
| `None` | nothing (this path stops) |
| one `NodeMessage` | **every** wire of every output (unchanged behaviour of all existing boxes) |
| a list, one entry per output, e.g. `[msg, None]` | entry *i* only to the wires of output *i*; `None` = nothing on that output |

A list longer than the number of outputs, or an entry that is not a message / `None`, is a box error.
Each message gets the global timestamp. Wires keep their output number (`source_port`) in `.aiflow` files
and in DeployFlow. Code: `BaseNode.normalize_output`, `EngineScheduler._route`.

## Plugin folder written by the Node Builder

```
C:\AiTawan-Plugins\edge_detect\
  plugin.json     manifest + "builder" block (the design - lets the box be edited again)
  node_spec.py    GENERATED: NODE_TYPE + build_spec() (name, ports, settings) - rewritten by Edit box…
  nodes.py        YOUR code - written once from the template, never overwritten
  icons\EdgeDetectNode.svg|png    chosen icon, or generated initials
  README.md       written once (incl. test + release steps)
  tests\test_edge_detect.py      written once: loads the folder like the platform and runs the box
```

Boxes made here follow `docs/PLUGIN_STANDARD.md` (a test checks every template: loads, runs, `release_problems()` empty,
generated test passes). Release without source code: `build_plugin.py <folder>` (section 7 of the standard); the
release copy has no `builder` block, so it cannot be edited with **Edit box…** - keep the source folder.

* **Edit box…** rewrites only `node_spec.py` and `plugin.json` (keeps `enabled`, `requirements` and other hand
  changes). Node type and folder name cannot change (saved flows use them).
* Boxes already on the canvas follow the new spec after the reload: position, size, wires and the values of
  settings that kept their name and type are kept; a wire from an output that no longer exists is removed (never
  moved to another output). The status bar reports both.
* Plugins written by hand (no `builder` block) load as before; **Edit box…** is disabled for them.

## Reload, switch off, delete (no restart)

* `ReloadPlugins` (ZMQ): refused while the flow is On. The Engine drops its deployed flow (old plugin classes),
  unregisters every plugin node type, forgets the imported plugin modules and reads the folder again. The UI
  rebuilds both library tabs from `GetAvailableNodes` and deploys the canvas again on the next On / Trigger.
* **Switch off / on** writes `"enabled"` in `plugin.json`, then reloads. Off plugins are listed under
  "⚠ Off or not loaded".
* **Delete** moves the folder to the Windows Recycle Bin (`QFile.moveToTrash`) after a confirmation; if that is not
  possible nothing is deleted and the user is told why.
* Boxes on the canvas whose plugin was removed / switched off stay on the canvas; the status bar names them and
  the Engine refuses to deploy them until the plugin is back or the boxes are deleted.

## Built-in nodes

`src/AiTawan/builtin_nodes/__init__.py` → `BUILTIN_NODES` is the **only** list. The Engine registers exactly these
classes; the UI library has no list of its own (it shows what the Engine reports), so there is nothing else to edit.

* **Add:** Node Builder → test the box as a plugin → right-click → **Export as built-in node (source code)…**
  (shown only when the platform runs from source). It writes `builtin_nodes/<folder name>.py` (spec + your code in
  one module), copies the icon, adds the import and the `BUILTIN_NODES` entry, and switches the plugin off. Then
  restart, add tests, rebuild. By hand: one module + icon, one import line, one list entry.
* **Imports in a built-in module:** never `from AiTawan.sdk import NodeMessage, …` — import `BaseNode`,
  `NodeUserError` from `AiTawan.core.base_node` and `NodeMessage`, `NodeSpec`, `ParamSpec` from
  `AiTawan.messages.schemas`; only `from AiTawan.sdk import images` is allowed. (Importing `AiTawan.sdk` first runs
  core → registry → `builtin_nodes` while the SDK is half imported: a circular import that dropped the Gray node
  in `--self-test`.) The export rewrites these lines itself (`codegen.builtin_imports`); a test checks every module.
* **Remove:** delete the module and its icon, its import line and its `BUILTIN_NODES` entry, and its tests; rebuild.
  Flows that still contain the box show it as unknown (deploy is refused until it is deleted from the canvas).

## Tests

`tests/test_node_builder.py` (generator, every template loads and runs, edit keeps code, export, reload),
`tests/test_node_builder_ui.py` (dialog, live preview, canvas update, reload / switch off / delete in the main window),
`tests/test_engine.py` (output routing).
