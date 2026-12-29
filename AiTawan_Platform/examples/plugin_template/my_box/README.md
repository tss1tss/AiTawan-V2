# My Box - plugin template (AiTawan Platform)

Starting point for a plugin box written **by hand**, following the AiTawan plugin standard
(`AiTawan_Platform/docs/PLUGIN_STANDARD.md`). A box that only needs settings + code is faster with
**Plugins → + New box** in the platform; use this template for bigger boxes (several modules, own tests, lib/).

## สร้างกล่องใหม่จาก template นี้ (5 ขั้น)

1. คัดลอกโฟลเดอร์ `my_box` แล้วตั้งชื่อใหม่ เช่น `edge_check` (ตัวเล็ก ตัวเลข `_` เท่านั้น)
2. `plugin.json`: `id` = ชื่อโฟลเดอร์, `name`, `nodes` = ชื่อคลาส node type (เช่น `EdgeCheckNode`), `category`
3. `nodes.py`: เปลี่ยน `MyBoxNode` / `node_type` / `PAYLOAD_KEY` / settings / `process()`
4. `processing.py`: งานภาพ / ข้อมูลจริง (ฟังก์ชันธรรมดา) - เปลี่ยนชื่อไฟล์ได้ (แก้ import ใน nodes.py)
5. `icons/<NodeType>.svg`, `tests/`, README นี้ - แล้วทดสอบ + ตรวจ + build ตามด้านล่าง

## Files

| File | |
|---|---|
| `plugin.json` | manifest (id = folder name; `nodes` = every node type in this plugin) |
| `nodes.py` | the box: spec (name, ports, settings), `process()` - entry module |
| `processing.py` | the work, plain functions (no platform imports) |
| `icons/MyBoxNode.svg` | icon, file name = node type |
| `tests/test_my_box.py` | tests (not shipped in a release) |

## Develop, check, release

```bat
:: 1. try it: copy the folder to C:\AiTawan-Plugins, Plugins tab -> Reload
:: 2. tests (platform dev venv, Python 3.12)
cd <this folder>
python -m pytest -q tests
:: 3. standard rules (fast)
python E:\dev\AiTawan_V2.0.0.0\AiTawan_Installer\plugins\build_plugin.py <this folder> --check
:: 4. release without source code -> AiTawan_Installer\plugins\dist\plugins\<id>\  (.pyd, no .py)
python E:\dev\AiTawan_V2.0.0.0\AiTawan_Installer\plugins\build_plugin.py <this folder>
```
