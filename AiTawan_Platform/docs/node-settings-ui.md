# Plan — Node Settings UI (Gear Icon & Schema-Driven Popups)

## Goal
- Eliminate fixed side-panels for properties. 
- Implement a non-modal popup settings dialog that opens when clicking a gear icon (⚙) on the node.
- Ensure the settings UI is automatically generated from the node's Python schema.

## UI Components & Design

### 1. Node Item on Canvas (`QGraphicsItem`)
- **Header:** Displays the Node Name and an icon.
- **Controls:** A Gear Icon (⚙) positioned visibly on the node.
- **Status Label:** A text field at the bottom of the node updated via ZMQ PUB/SUB (e.g., showing "1/8" for an Image Slide or "Error: No Image").
- **Interaction:** Clicking the gear icon or double-clicking the node opens the `SettingsDialog`.

### 2. Settings Dialog (`QDialog`)
- **Non-Modal:** The user can open the settings dialog and still interact with the canvas. Opening settings for the same node twice just brings the existing window to the front.
- **Schema-Driven Form:** The dialog dynamically creates Qt Widgets (SpinBox, LineEdit, CheckBox, FileBrowser) based on the `NodeSpec.params` defined in Pydantic.
- **Live Update:** When the user clicks "Apply" or "OK", the UI sends an `UpdateParams(node_id, new_params)` command over ZMQ to the Engine. The Engine applies these parameters on the node's very next execution cycle.

### 3. Custom Scripting Interface
- **Python Script Node:** For nodes requiring custom code (e.g., the built-in Python Script node), the auto-generated UI must render a monospace Code Editor text box.
- The code written in this box is saved as a string parameter and sent to the Engine. The Engine safely executes this code within the node's `process()` method, providing access to `msg.payload` and `msg.img`.

### 4. Additions (SDK 1.2)
- `type="text"`: multi-line monospace box (e.g. SQL); not syntax-checked as Python.
- `type="select"` with `options_from="connections:<kind>"`: the choices are the database connection profiles of this PC
  (read from `%PROGRAMDATA%\AiTawan\db\connections.json`, created in **Tools > Database Connections…**). A value that is
  not a profile on this PC is still shown, so opening the dialog never changes a flow made on another PC.
