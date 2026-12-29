"""Node Builder dialog, canvas update after a reload, plugin management in the main window."""

from __future__ import annotations

import json
import os
from unittest.mock import MagicMock

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPointF, Qt  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from AiTawan.messages.schemas import NodeSpec, ParamSpec  # noqa: E402
from AiTawan.nodebuilder import NodeDesign, create_plugin, load_design  # noqa: E402


@pytest.fixture
def qapp():
    return QApplication.instance() or QApplication([])


def test_new_box_dialog_creates_a_plugin(qapp, tmp_path):
    from AiTawan.ui.node_builder_dialog import NodeBuilderDialog

    dlg = NodeBuilderDialog(plugin_root=tmp_path, existing_node_types={"DebugNode"})
    try:
        assert not dlg.btn_ok.isEnabled()  # no name yet
        dlg.ed_name.setText("Edge Detect")
        assert dlg.ed_type.text() == "EdgeDetectNode" and dlg.ed_id.text() == "edge_detect"
        dlg.cmb_template.setCurrentIndex(dlg.cmb_template.findData("router"))
        assert dlg.sp_outputs.value() == 2 and dlg.sp_outputs.minimum() == 2

        dlg._add_param()
        dlg.ed_p_label.setText("Min score")
        assert dlg.ed_p_key.text() == "min_score"  # key follows the label
        dlg.ed_p_default.setText("0.7")
        dlg.ed_p_min.setText("0")
        dlg.ed_p_max.setText("1")
        dlg._refresh_outputs()
        assert dlg.errors() == [] and dlg.btn_ok.isEnabled()
        # Live preview = the real settings dialog with one field
        assert list(dlg._preview_dialog._field_widgets) == ["min_score"]
        assert "NODE_TYPE = 'EdgeDetectNode'" in dlg.txt_spec.toPlainText()  # generated, read-only
        assert dlg.txt_spec.isReadOnly() and not dlg.txt_code.isReadOnly()
        assert "class EdgeDetectNode" in dlg.txt_code.toPlainText()  # template follows the design
        assert "s.min_score" in dlg.txt_code.toPlainText()  # setting listed as a variable
        assert [p.key for p in dlg.out_ports] == ["ok", "ng"]  # routing template ports

        dlg._on_ok()
        folder = tmp_path / "edge_detect"
        assert dlg.result_folder == folder and (folder / "nodes.py").is_file()
        design = load_design(folder)
        assert design.template == "router" and design.outputs == 2
        assert design.params[0].name == "min_score" and design.params[0].default == 0.7
    finally:
        dlg.deleteLater()


def test_dialog_shows_errors_for_taken_node_type(qapp, tmp_path):
    from AiTawan.ui.node_builder_dialog import NodeBuilderDialog

    dlg = NodeBuilderDialog(plugin_root=tmp_path, existing_node_types={"EdgeDetectNode"})
    try:
        dlg.ed_name.setText("Edge Detect")
        dlg._refresh_outputs()
        assert "already used" in dlg.lbl_errors.text() and not dlg.btn_ok.isEnabled()
    finally:
        dlg.deleteLater()


def test_edit_dialog_keeps_identity_and_saves(qapp, tmp_path):
    from AiTawan.ui.node_builder_dialog import NodeBuilderDialog

    folder = create_plugin(NodeDesign(template="data", name="Counter", node_type="CounterNode",
                                      plugin_id="counter", category="Logic",
                                      params=[ParamSpec(name="limit", type="int", default=5)]), tmp_path)
    dlg = NodeBuilderDialog(plugin_root=tmp_path, existing_node_types={"CounterNode"},
                            folder=folder, design=load_design(folder))
    try:
        assert dlg.ed_type.isReadOnly() and dlg.ed_id.isReadOnly() and not dlg.cmb_template.isEnabled()
        assert dlg.errors() == []  # its own node type is not "taken"
        dlg.ed_name.setText("Counter v2")
        dlg.lst_params.setCurrentRow(0)
        dlg.ed_p_default.setText("9")
        dlg._on_ok()
        manifest = json.loads((folder / "plugin.json").read_text(encoding="utf-8"))
        assert manifest["name"] == "Counter v2" and manifest["builder"]["params"][0]["default"] == 9
    finally:
        dlg.deleteLater()


def test_scene_replace_node_specs_keeps_values_and_wires(qapp):
    from AiTawan.ui.canvas.canvas_scene import CanvasScene

    scene = CanvasScene(client=None)
    old = NodeSpec(node_type="RouterNode", name="Router", inputs=1, outputs=3,
                   params=[ParamSpec(name="limit", type="int", default=1),
                           ParamSpec(name="gone", type="str", default="x")])
    sink = NodeSpec(node_type="SinkNode", name="Sink", inputs=1, outputs=0)
    router = scene.add_node_item(old, QPointF(10, 20), node_id="r")
    router.spec.update_params({"limit": 7})
    a = scene.add_node_item(sink, QPointF(300, 0), node_id="a")
    b = scene.add_node_item(sink, QPointF(300, 200), node_id="b")
    scene.create_edge(router.output_ports[0], a.input_ports[0])
    scene.create_edge(router.output_ports[2], b.input_ports[0])

    new = NodeSpec(node_type="RouterNode", name="Router v2", inputs=1, outputs=2,
                   params=[ParamSpec(name="limit", type="int", default=1),
                           ParamSpec(name="extra", type="bool", default=True)])
    result = scene.replace_node_specs({"RouterNode": new})

    item = scene.nodes["r"]
    assert result["replaced"] == ["r"] and result["dropped_wires"] == [("r", "b")]
    assert item.spec.name == "Router v2" and len(item.output_ports) == 2
    assert item.spec.get_param_values() == {"limit": 7, "extra": True}
    assert item.pos() == QPointF(10, 20)
    wires = {(e.source_port.node.node_id, e.source_port.port_index, e.target_port.node.node_id)
             for e in scene.edges}
    assert wires == {("r", 0, "a")}  # the wire from output 3 is gone, never moved


def _window(tmp_path):
    from AiTawan.ui.main_window import MainWindow

    win = MainWindow(plugin_dir=str(tmp_path))
    real = win.client
    win.client = MagicMock()
    win.client.get_plugin_status.return_value = {"status": "ok", "plugins": []}
    return win, real


def test_reload_refused_while_flow_is_on(qapp, tmp_path):
    win, real = _window(tmp_path)
    try:
        win._flow_running = True
        assert win.reload_plugins() is False
        win.client.reload_plugins.assert_not_called()
    finally:
        win.close()
        real.stop()


def test_reload_updates_library_and_canvas(qapp, tmp_path):
    win, real = _window(tmp_path)
    try:
        v1 = {"node_type": "MyBoxNode", "name": "My Box", "category": "Logic", "origin": "plugin",
              "plugin_id": "my_box", "inputs": 1, "outputs": 1, "params": []}
        win.client.get_available_nodes.return_value = {"status": "ok", "nodes": [v1]}
        win.refresh_library_from_engine()
        win.scene.add_node_item(win.scene.known_specs["MyBoxNode"], QPointF(0, 0), node_id="n1")

        v2 = dict(v1, name="My Box v2", outputs=2)
        win.client.get_available_nodes.return_value = {"status": "ok", "nodes": [v2]}
        win.client.reload_plugins.return_value = {"status": "ok", "loaded": 1, "failed": 0, "disabled": 0}
        win._deployed_signature = "deployed"
        assert win.reload_plugins() is True
        assert win._deployed_signature is None  # deploy again on the next On
        assert win.scene.nodes["n1"].spec.name == "My Box v2"
        assert len(win.scene.nodes["n1"].output_ports) == 2
        assert "1 box(es) on the canvas updated" in win.lbl_status.text()

        # plugin removed: the library forgets it and the status bar names the box type
        win.client.get_available_nodes.return_value = {"status": "ok", "nodes": []}
        assert win.reload_plugins() is True
        assert win.plugin_tree.node_count() == 0
        assert "MyBoxNode" in win.lbl_status.text()
    finally:
        win.close()
        real.stop()


def test_switch_off_and_delete_plugin(qapp, tmp_path, monkeypatch):
    win, real = _window(tmp_path)
    try:
        folder = create_plugin(NodeDesign(template="blank", name="Tmp Box", node_type="TmpBoxNode",
                                          plugin_id="tmp_box", category="Logic"), tmp_path)
        win.client.get_available_nodes.return_value = {"status": "ok", "nodes": []}
        win.client.reload_plugins.return_value = {"status": "ok", "loaded": 0, "failed": 0, "disabled": 1}

        assert win.set_plugin_enabled("tmp_box", False) is True
        assert json.loads((folder / "plugin.json").read_text(encoding="utf-8"))["enabled"] is False

        import AiTawan.ui.main_window as mw

        warnings = []
        monkeypatch.setattr(win, "_warn", lambda title, text: warnings.append(text))
        monkeypatch.setattr(mw, "move_to_trash", lambda path: False)
        assert win.delete_plugin("tmp_box", confirm=False) is False
        assert folder.is_dir() and "Recycle Bin" in warnings[0]  # never deleted for good

        moved = []
        monkeypatch.setattr(mw, "move_to_trash", lambda path: moved.append(path) or True)
        assert win.delete_plugin("tmp_box", confirm=False) is True
        assert moved == [folder]
    finally:
        win.close()
        real.stop()


def test_removing_the_first_setting_selects_the_right_one(qapp, tmp_path):
    from AiTawan.ui.node_builder_dialog import NodeBuilderDialog

    design = NodeDesign(name="X", node_type="XNode", plugin_id="x_box", params=[
        ParamSpec(name="a", type="int", default=1, label="A"),
        ParamSpec(name="b", type="str", default="b", label="B"),
        ParamSpec(name="c", type="bool", default=True, label="C"),
    ])
    dlg = NodeBuilderDialog(plugin_root=tmp_path, design=design)
    try:
        dlg.lst_params.setCurrentRow(0)
        dlg._remove_param()
        assert [p.name for p in dlg.params] == ["b", "c"]
        assert dlg._current_param == 0 and dlg.ed_p_key.text() == "b"
        dlg.ed_p_label.setText("Bee")
        assert dlg.params[0].label == "Bee" and dlg.params[1].label == "C"

        # Esc / OK inside the live preview must not destroy it
        dlg._preview_dialog.done(0)
        dlg._refresh_outputs()
        assert list(dlg._preview_dialog._field_widgets) == ["b", "c"]
    finally:
        dlg.deleteLater()


def test_ports_tab_names_outputs(qapp, tmp_path):
    from AiTawan.ui.node_builder_dialog import NodeBuilderDialog

    dlg = NodeBuilderDialog(plugin_root=tmp_path)
    try:
        dlg.ed_name.setText("Edge Detect")  # image template, 1 output "result"
        dlg.sp_outputs.setValue(2)
        assert dlg.tbl_out.rowCount() == 2 and [p.key for p in dlg.out_ports] == ["result", "out_2"]
        dlg.tbl_out.item(1, 0).setText("original")
        dlg.tbl_out.item(1, 1).setText("Original")
        dlg.tbl_out.item(1, 2).setText("ภาพต้นฉบับ")
        combo = dlg.tbl_out.cellWidget(1, 3)
        combo.setCurrentIndex(combo.findData("original"))
        assert dlg.out_ports[1].model_dump() == {"key": "original", "label": "Original",
                                                 "description": "ภาพต้นฉบับ", "content": "original"}
        dlg._refresh_outputs()
        assert "return pack_outputs(result=msg, original=original)" in dlg.txt_code.toPlainText()
        codes = [dlg.lst_vars.item(i).data(Qt.UserRole) for i in range(dlg.lst_vars.count())]
        assert "return pack_outputs(original=msg)" in codes

        dlg.tbl_out.item(1, 0).setText("class")  # Python keyword: not a valid name
        assert "Output 2" in "\n".join(dlg.errors())
    finally:
        dlg.deleteLater()


def test_code_typed_in_the_dialog_is_saved(qapp, tmp_path):
    from AiTawan.ui.node_builder_dialog import NodeBuilderDialog

    dlg = NodeBuilderDialog(plugin_root=tmp_path)
    try:
        dlg.ed_name.setText("Counter")
        dlg.cmb_template.setCurrentIndex(dlg.cmb_template.findData("data"))
        dlg._refresh_outputs()
        code = dlg.txt_code.toPlainText().replace('{"keys_seen": sorted(msg.payload)}', '{"mine": 1}')
        dlg.txt_code.setPlainText(code)
        assert dlg.code_to_save() == code
        dlg.ed_name.setText("Counter 2")  # the template no longer overwrites typed code
        dlg._refresh_outputs()
        assert '{"mine": 1}' in dlg.txt_code.toPlainText()

        dlg.txt_code.setPlainText("def broken(:\n")
        dlg._on_ok()
        assert dlg.result_folder is None and "line 1" in dlg.lbl_code.text()  # not saved

        dlg.txt_code.setPlainText(code)
        dlg._on_ok()
        assert '{"mine": 1}' in (dlg.result_folder / "nodes.py").read_text(encoding="utf-8")
        assert dlg.result_node_type == "Counter2Node"
    finally:
        dlg.deleteLater()


def test_edit_dialog_saves_code_only_when_changed(qapp, tmp_path):
    from AiTawan.ui.node_builder_dialog import NodeBuilderDialog

    folder = create_plugin(NodeDesign(template="blank", name="Tmp", node_type="TmpNode", plugin_id="tmp_box",
                                      category="Logic"), tmp_path)
    original = (folder / "nodes.py").read_text(encoding="utf-8")
    dlg = NodeBuilderDialog(plugin_root=tmp_path, folder=folder, design=load_design(folder))
    try:
        assert dlg.txt_code.toPlainText() == original and dlg.code_to_save() is None
        dlg._on_ok()
        assert not (folder / "nodes.py.bak").exists()  # unchanged code is not rewritten
    finally:
        dlg.deleteLater()
    dlg = NodeBuilderDialog(plugin_root=tmp_path, folder=folder, design=load_design(folder))
    try:
        dlg.txt_code.setPlainText(original + "\n# changed\n")
        dlg._on_ok()
        assert (folder / "nodes.py").read_text(encoding="utf-8").endswith("# changed\n")
        assert (folder / "nodes.py.bak").read_text(encoding="utf-8") == original
    finally:
        dlg.deleteLater()


def test_new_box_is_selected_in_the_plugins_tab(qapp, tmp_path, monkeypatch):
    win, real = _window(tmp_path)
    try:
        spec = {"node_type": "NewBoxNode", "name": "New Box", "category": "Logic", "origin": "plugin",
                "plugin_id": "new_box", "inputs": 1, "outputs": 1}
        win.client.get_available_nodes.return_value = {"status": "ok", "nodes": [spec]}
        win.client.reload_plugins.return_value = {"status": "ok", "loaded": 1, "failed": 0, "disabled": 0}
        assert win.reload_plugins()
        assert win.show_plugin_box("NewBoxNode", "new_box") is True
        assert win.library_tabs.currentIndex() == 1
        assert win.plugin_tree.currentItem().text(0).endswith("New Box")

        warnings = []
        monkeypatch.setattr(win, "_warn", lambda title, text: warnings.append(text))
        win.plugin_statuses = {"bad_box": {"state": "failed", "errors": ["SyntaxError in nodes.py:3"]}}
        assert win.show_plugin_box("BadBoxNode", "bad_box") is False
        assert "failed" in warnings[0] and "nodes.py:3" in warnings[0]
    finally:
        win.close()
        real.stop()
