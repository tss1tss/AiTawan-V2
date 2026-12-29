"""Compile an AiTawan Platform plugin so it ships WITHOUT source code (Nuitka -> .pyd).

    python build_plugin.py <plugin folder> [--out <folder>] [--python 3.12]
    python build_plugin.py <plugin folder> --check      (standard rules only - fast, no compiler needed)
    python build_plugin.py E:\\dev\\AiTawan_V2.0.0.0\\AiTawan_iCamera\\plugin\\icamera

Output: <out>\\<plugin id>\\   (default: dist\\plugins next to this script)
    plugin.json, icons\\, other data files      copied
    <module>.cp312-win_amd64.pyd               every .py of the plugin, compiled (C, no Python bytecode left)
    lib\\                                       copied as is (third-party pure-Python packages, not ours)

The platform loads .py and compiled modules the same way (AiTawan/core/plugin_loader.py), so a plugin can be developed
as .py and released compiled. Rules:
- build with the SAME Python minor version as AiTawan Platform (3.12): a .pyd only loads in that version
- each module is compiled under its final name aitawan_plugins.<id>.<module>, so relative imports keep working
- the output is checked in a separate process with the real plugin loader: every node in plugin.json must load;
  the build fails if any .py file of the plugin is left in the output
Needs: pip install nuitka (and a C compiler: Nuitka downloads one on first use with --assume-yes-for-downloads).
Platform source for the check: ..\\..\\AiTawan_Platform\\src or AITAWAN_PLATFORM_SRC.
"""

from __future__ import annotations

import argparse
import importlib.machinery
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "dist" / "plugins"
PLATFORM_SRC = Path(os.environ.get("AITAWAN_PLATFORM_SRC") or HERE.parents[1] / "AiTawan_Platform" / "src")
SKIP_DIRS = {"__pycache__", "tests", "lib", ".git", ".pytest_cache"}
PLUGIN_ROOT = "aitawan_plugins"


class BuildError(Exception):
    pass


def _modules(folder: Path) -> list[Path]:
    out = []
    for path in folder.rglob("*.py"):
        rel = path.relative_to(folder)
        if not set(rel.parts[:-1]) & SKIP_DIRS:
            out.append(rel)
    return sorted(out)


def _copy_data(src: Path, dst: Path) -> None:
    """Everything except our .py sources (and caches / tests)."""
    for path in src.rglob("*"):
        rel = path.relative_to(src)
        if set(rel.parts) & (SKIP_DIRS - {"lib"}) or path.is_dir():
            continue
        if path.suffix in (".py", ".pyc", ".pyd", ".so") and rel.parts[0] != "lib":
            continue
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)


def _compile(module_rel: Path, pkg_dir: Path, out_dir: Path) -> Path:
    """Compile one module of the staged package aitawan_plugins/<id>/ to <out_dir>/<rel>.<tag>.pyd."""
    source = pkg_dir / module_rel
    build = pkg_dir.parent.parent / "_nuitka"
    cmd = [sys.executable, "-m", "nuitka", "--module", str(source), f"--output-dir={build}",
           "--nofollow-imports", "--remove-output", "--no-pyi-file", "--assume-yes-for-downloads",
           "--python-flag=no_docstrings", "--quiet"]
    print(">>> nuitka", module_rel.as_posix(), flush=True)
    result = subprocess.run(cmd, cwd=str(pkg_dir.parent.parent))
    if result.returncode != 0:
        raise BuildError(f"Nuitka failed for {module_rel}")
    stem = module_rel.stem
    suffix = importlib.machinery.EXTENSION_SUFFIXES[0]           # e.g. .cp312-win_amd64.pyd
    built = [p for p in build.iterdir()
             if p.name.endswith(suffix) and (p.name.split(".")[0] == stem or f".{stem}." in p.name)]
    if not built:
        raise BuildError(f"Nuitka produced no {stem}{suffix} for {module_rel} in {build}")
    target = out_dir / module_rel.parent / (stem + suffix)       # the name Python looks for
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(built[0]), target)
    return target


VERIFY = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
from AiTawan.core.node_registry import NodeRegistry
from AiTawan.core.plugin_loader import PluginLoader
loader = PluginLoader(plugin_dir=sys.argv[2], registry=NodeRegistry())
loader.load_plugins()
st = loader.statuses[sys.argv[3]]
print(json.dumps({"state": st.state, "nodes": st.nodes, "errors": st.errors, "warnings": st.warnings}))
"""


def verify(out_plugin: Path, manifest: dict) -> None:
    left = [p for p in out_plugin.rglob("*.py") if "lib" not in p.relative_to(out_plugin).parts[:1]]
    if left:
        raise BuildError("source files left in the output: " + ", ".join(map(str, left)))
    if not (PLATFORM_SRC / "AiTawan").is_dir():
        raise BuildError(f"platform source not found at {PLATFORM_SRC} (set AITAWAN_PLATFORM_SRC) - "
                         "needed to check the compiled plugin")
    with tempfile.TemporaryDirectory() as tmp:        # a plugin folder holding only this plugin
        shutil.copytree(out_plugin, Path(tmp) / out_plugin.name)
        result = subprocess.run([sys.executable, "-c", VERIFY, str(PLATFORM_SRC), tmp, manifest["id"]],
                                capture_output=True, text=True)
    lines = [ln for ln in result.stdout.splitlines() if ln.startswith("{")]
    if result.returncode != 0 or not lines:
        raise BuildError(f"check failed:\n{result.stdout}\n{result.stderr}")
    st = json.loads(lines[-1])
    if st["state"] != "loaded" or sorted(st["nodes"]) != sorted(manifest.get("nodes", [])):
        raise BuildError(f"compiled plugin does not load: {st}")
    for w in st["warnings"]:
        print("  warning:", w)
    print(f"  check OK: {', '.join(st['nodes'])} loaded from compiled modules")


def _release_problems(plugin_dir: Path) -> list[str]:
    """The platform's own rule check (AiTawan.core.plugin_loader.release_problems)."""
    if not (PLATFORM_SRC / "AiTawan").is_dir():
        raise BuildError(f"platform source not found at {PLATFORM_SRC} (set AITAWAN_PLATFORM_SRC)")
    if str(PLATFORM_SRC) not in sys.path:
        sys.path.insert(0, str(PLATFORM_SRC))
    from AiTawan.core.plugin_loader import release_problems  # noqa: PLC0415

    return release_problems(plugin_dir)


def check(plugin_dir: Path) -> dict:
    """Standard rules (docs/PLUGIN_STANDARD.md). Returns the manifest; raises BuildError listing every problem."""
    plugin_dir = plugin_dir.resolve()
    manifest_path = plugin_dir / "plugin.json"
    if not manifest_path.is_file():
        raise BuildError(f"{plugin_dir} has no plugin.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    problems = []
    pid = manifest.get("id", "")
    if pid != plugin_dir.name:
        problems.append(f"plugin.json id '{pid}' must equal the folder name '{plugin_dir.name}'")
    if not _modules(plugin_dir):
        problems.append("no .py modules to compile")
    problems += _release_problems(plugin_dir)
    if problems:
        raise BuildError("the plugin does not follow the standard:\n  - " + "\n  - ".join(problems))
    return manifest


def build(plugin_dir: Path, out_root: Path = DEFAULT_OUT, python: str = "3.12") -> Path:
    plugin_dir = plugin_dir.resolve()
    running = f"{sys.version_info.major}.{sys.version_info.minor}"
    if running != python:
        raise BuildError(f"this is Python {running}; AiTawan Platform runs Python {python} - a .pyd only loads in "
                         f"the version it was built with (use the platform's build venv, or --python {running})")
    manifest = check(plugin_dir)
    pid = manifest["id"]
    modules = _modules(plugin_dir)

    out_plugin = out_root / pid
    if out_plugin.exists():
        shutil.rmtree(out_plugin)
    out_plugin.mkdir(parents=True)
    _copy_data(plugin_dir, out_plugin)
    released = {k: v for k, v in manifest.items() if k != "builder"}   # a compiled box is not editable
    (out_plugin / "plugin.json").write_text(json.dumps(released, indent=2, ensure_ascii=False) + "\n",
                                            encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="aitawan_plugin_") as tmp:
        root = Path(tmp) / "src" / PLUGIN_ROOT
        pkg = root / pid
        root.mkdir(parents=True)
        (root / "__init__.py").write_text("", encoding="utf-8")
        for rel in modules:
            target = pkg / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(plugin_dir / rel, target)
        for folder in {pkg / rel.parent for rel in modules} | {pkg}:   # packages, so Nuitka knows the full name
            init_file = folder / "__init__.py"
            if not init_file.exists():
                init_file.write_text("", encoding="utf-8")
        for rel in modules:
            if rel.name == "__init__.py":
                continue
            _compile(rel, pkg, out_plugin)
    verify(out_plugin, manifest)
    print(f"OK  {pid} {manifest.get('version', '')} -> {out_plugin}")
    return out_plugin


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("plugin", type=Path, help="plugin folder (with plugin.json)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"output root (default {DEFAULT_OUT})")
    ap.add_argument("--python", default="3.12", help="Python version of AiTawan Platform (default 3.12)")
    ap.add_argument("--check", action="store_true", help="only check the standard rules (no compiling)")
    args = ap.parse_args()
    try:
        if args.check:
            manifest = check(args.plugin)
            print(f"OK  {manifest['id']} follows the AiTawan plugin standard (ready to compile)")
        else:
            build(args.plugin, args.out, args.python)
    except BuildError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
