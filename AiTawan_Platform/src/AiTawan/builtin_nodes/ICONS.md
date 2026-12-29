# Built-in node icons

Put each built-in node's icon **in this folder**, next to its code.
The file name must match the node's `node_type` **exactly** (case-sensitive):

| node_type | Code file | Icon file |
|---|---|---|
| `CameraInputNode` | `camera_input.py` | `CameraInputNode.svg` |
| `DebugNode` | `debug_node.py` | `DebugNode.svg` |
| `DelayNode` | `delay_node.py` | `DelayNode.svg` |
| `PythonScriptNode` | `python_script.py` | `PythonScriptNode.svg` |
| `TriggerNode` | `trigger.py` | *no icon (by design)* |
| `AutoTriggerNode` | `auto_trigger.py` | *no icon (by design)* |
| `ImageSlideNode` | `image_slide.py` | `ImageSlideNode.svg` (add your icon) |
| `ClassificationModelNode` | `ai_models.py` | `ClassificationModelNode.svg` (add your icon) |
| `ObjectDetectionModelNode` | `ai_models.py` | `ObjectDetectionModelNode.svg` (add your icon) |

- Formats: `.svg` (recommended), `.png`, `.ico`, `.jpg`, `.jpeg`, `.bmp`. Raster icons should be at least 64×64 px.
- **One file per node, used everywhere.** The same file is drawn small next to the name in the Node Library and large in the center of the node on the canvas.
- Resolution: the Engine (`core/node_registry.py → resolve_icon`) finds the file and sends its absolute path to the UI with `GetAvailableNodes`. The UI (`ui/icon_registry.py`) also looks in this folder directly, so icons appear even before the Engine answers.
- Packaging: `pyproject.toml` lists these image files as package data, and PyInstaller `--collect-all AiTawan` / Nuitka `--include-package-data=AiTawan` ship them with the `.exe`.
