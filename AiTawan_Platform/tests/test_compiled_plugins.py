"""Compiled plugins: a module may be a compiled extension (.pyd / .so) instead of a .py file.

Release plugins are compiled with AiTawan_Installer\\plugins\\build_plugin.py (Nuitka). Here a tiny C extension is
built with the system C compiler when one exists (Linux CI); otherwise those tests are skipped and the build tool's
own check covers the real Nuitka output on Windows.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import sysconfig
import time
from pathlib import Path

import pytest

from AiTawan.core.node_registry import NodeRegistry
from AiTawan.core.plugin_loader import PluginLoader, extension_suffixes

SUFFIX = extension_suffixes()[0]


def write_manifest(folder: Path, pid: str, nodes=("CompiledNode",)) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "plugin.json").write_text(json.dumps({
        "id": pid, "name": pid, "version": "1.0.0", "sdk_version": ">=1.0,<2.0", "entry": "nodes",
        "nodes": list(nodes)}), encoding="utf-8")


def load(root: Path):
    registry = NodeRegistry()
    loader = PluginLoader(plugin_dir=root, registry=registry)
    loader.load_plugins()
    return registry, loader


def test_entry_compiled_for_another_python_is_reported(tmp_path):
    folder = tmp_path / "old_build"
    write_manifest(folder, "old_build")
    other = ".cp39-win32.pyd" if SUFFIX != ".cp39-win32.pyd" else ".cp38-win32.pyd"
    (folder / f"nodes{other}").write_bytes(b"MZ not really")
    _reg, loader = load(tmp_path)
    st = loader.statuses["old_build"]
    assert st.state == "failed"
    assert "compiled for another Python" in st.errors[0] and f"nodes{SUFFIX}" in st.errors[0]


def test_missing_entry_names_both_forms(tmp_path):
    write_manifest(tmp_path / "empty", "empty")
    _reg, loader = load(tmp_path)
    err = loader.statuses["empty"].errors[0]
    assert "nodes.py" in err and f"nodes{SUFFIX}" in err


def _any_extension_file() -> Path:
    for module in list(sys.modules.values()):
        file = getattr(module, "__file__", None) or ""
        if file.endswith(tuple(extension_suffixes())) and os.path.isfile(file):
            return Path(file)
    pytest.skip("no compiled module loaded in this Python")


def test_compiled_entry_is_imported(tmp_path):
    """A real compiled file named nodes<suffix> is imported by Python (here: a renamed extension -> its init
    function has another name, which proves the loader handed the compiled file to the import system)."""
    folder = tmp_path / "renamed"
    write_manifest(folder, "renamed")
    shutil.copy(_any_extension_file(), folder / f"nodes{SUFFIX}")
    _reg, loader = load(tmp_path)
    st = loader.statuses["renamed"]
    assert st.state == "failed" and "PyInit_nodes" in st.errors[0]


# --------------------------------------------------------------------------------------------------------------
# A real compiled plugin (C extension; needs a C compiler -> skipped on PCs without one)
# --------------------------------------------------------------------------------------------------------------
C_SOURCE = r"""
#include <Python.h>
static const char *CODE =
"from AiTawan.sdk import BaseNode, NodeMessage, NodeSpec\n"
"from .helper import TAG\n"
"class CompiledNode(BaseNode):\n"
"    @classmethod\n"
"    def define_spec(cls):\n"
"        return NodeSpec(node_type='CompiledNode', name='Compiled', inputs=1, outputs=1)\n"
"    async def process(self, msg):\n"
"        msg.payload['tag'] = TAG\n"
"        return msg\n";
static int exec_mod(PyObject *m) {
    PyObject *d = PyModule_GetDict(m);
    if (PyDict_GetItemString(d, "__builtins__") == NULL)
        PyDict_SetItemString(d, "__builtins__", PyEval_GetBuiltins());
    PyObject *r = PyRun_String(CODE, Py_file_input, d, d);
    if (r == NULL) return -1;
    Py_DECREF(r);
    return 0;
}
static PyModuleDef_Slot slots[] = {{Py_mod_exec, exec_mod}, {0, NULL}};
static struct PyModuleDef def = {PyModuleDef_HEAD_INIT, "nodes", NULL, 0, NULL, slots};
PyMODINIT_FUNC PyInit_nodes(void) { return PyModuleDef_Init(&def); }
"""


def _build_extension(out: Path) -> None:
    cc = shutil.which("cc") or shutil.which("gcc")
    include = sysconfig.get_paths().get("include", "")
    if sys.platform == "win32" or not cc or not os.path.isfile(os.path.join(include, "Python.h")):
        pytest.skip("no C compiler / Python headers (the build tool checks real Nuitka output instead)")
    src = out.parent / "nodes_src.c"
    src.write_text(C_SOURCE, encoding="utf-8")
    subprocess.run([cc, "-shared", "-fPIC", f"-I{include}", str(src), "-o", str(out)], check=True,
                   capture_output=True)
    src.unlink()


def test_compiled_plugin_loads_runs_and_warns(tmp_path):
    import asyncio

    from AiTawan.messages.schemas import NodeMessage

    folder = tmp_path / "compiled_demo"
    write_manifest(folder, "compiled_demo")
    _build_extension(folder / f"nodes{SUFFIX}")
    (folder / "helper.py").write_text("TAG = 'from helper.py'\n", encoding="utf-8")   # .py and compiled mixed
    (folder / "nodes.py").write_text("raise RuntimeError('source must not be imported')\n", encoding="utf-8")
    registry, loader = load(tmp_path)
    st = loader.statuses["compiled_demo"]
    assert st.state == "loaded", st.errors
    assert any("nodes.py is not used" in w for w in st.warnings)
    node = registry.get_class("CompiledNode")("n1")
    out = asyncio.run(node.process(NodeMessage()))
    assert out.payload["tag"] == "from helper.py"

    _reg2, loader2 = load(tmp_path)                       # Reload, file unchanged: fine
    assert loader2.statuses["compiled_demo"].state == "loaded"
    time.sleep(0.01)
    os.utime(folder / f"nodes{SUFFIX}")                   # a new build copied over it
    _reg3, loader3 = load(tmp_path)
    st3 = loader3.statuses["compiled_demo"]
    assert st3.state == "failed" and "restart AiTawan Platform" in st3.errors[0]
