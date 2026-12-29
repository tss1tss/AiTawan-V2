"""Validating Plugin Loader for AiTawan-Platform (Plugin Architecture - Phase 1).

See docs/plugin-architecture.md. Plugin root defaults to C:\\AiTawan-Plugins.

Supported layouts
-----------------
1. Plugin package (recommended): one folder per plugin, folder name == id::

       C:\\AiTawan-Plugins\\rgb_to_grayscale\\
           plugin.json          # manifest (AiTawan.messages.plugin_manifest.PluginManifest)
           nodes.py             # entry module (manifest "entry"), may import sub-modules
                                # or COMPILED: nodes.cp312-win_amd64.pyd (Nuitka, see below)
           icons\\RgbToGrayscaleNode.svg
           lib\\                 # optional vendored pure-Python dependencies

2. Legacy single file (V1 compatibility): ``C:\\AiTawan-Plugins\\my_node.py``

Compiled plugins: any module of a plugin may be a compiled extension instead of a .py file
(AiTawan_Installer\\plugins\\build_plugin.py: Nuitka -> ``<name>.cp312-win_amd64.pyd``), so plugins can ship without
source code. Python imports them like .py modules (an extension wins over a .py of the same name). The tag must match
the platform's Python (cp312 = Python 3.12); a mismatch is reported clearly. A loaded compiled module cannot be
unloaded: when its file changes, Reload asks for a restart of the platform.

Pipeline per plugin: DISCOVER -> VALIDATE -> LOAD -> VERIFY -> REGISTER
- validation errors never propagate; they are recorded in a PluginStatus
  (``registry.plugin_statuses``, served to the UI via ``GetPluginStatus``)
- all-or-nothing: if any declared node fails verification, none of the
  plugin's nodes are registered
- each plugin is imported as its own package ``aitawan_plugins.<id>``, so
  modules with the same name in different plugins never collide
- node_type clashes with built-ins or other plugins are rejected (no silent
  override)
"""

from __future__ import annotations

import ast
import importlib
import importlib.machinery
import importlib.metadata
import importlib.util
import inspect
import json
import logging
import os
import platform
import sys
import types
from pathlib import Path
from typing import Any, Optional, Union

from pydantic import ValidationError

from AiTawan.core.base_node import BaseNode
from AiTawan.core.node_registry import NodeRegistry, global_node_registry
from AiTawan.messages.plugin_manifest import (
    MANIFEST_FILENAME,
    PluginManifest,
    PluginStatus,
    split_requirement,
    version_satisfies,
)
from AiTawan.messages.schemas import NodeSpec
from AiTawan.sdk.version import SDK_VERSION

logger = logging.getLogger(__name__)

DEFAULT_PLUGIN_DIR = Path(os.environ.get("AITAWAN_PLUGIN_DIR", "C:\\AiTawan-Plugins"))
PLUGIN_PACKAGE_ROOT = "aitawan_plugins"
SKIP_PREFIXES = ("_", ".")


class PluginLoadError(Exception):
    """A validation / loading problem of one plugin (recorded, never fatal)."""


def extension_suffixes() -> list[str]:
    """File endings of compiled modules this Python can import, e.g. ['.cp312-win_amd64.pyd', '.pyd']."""
    return list(importlib.machinery.EXTENSION_SUFFIXES)


def compiled_files(folder: Path) -> list[Path]:
    """Every compiled module (.pyd / .so) inside a plugin folder, whatever Python it was built for."""
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix in (".pyd", ".so"))


def _compiled_candidates(base: Path) -> list[Path]:
    """Compiled files for module ``base`` (any tag): nodes.pyd, nodes.cp311-win_amd64.pyd, ..."""
    if not base.parent.is_dir():
        return []
    return sorted(p for p in base.parent.iterdir()
                  if p.is_file() and p.suffix in (".pyd", ".so") and p.name.split(".", 1)[0] == base.name)


RELEASE_SKIP_DIRS = {"lib", "tests", "__pycache__"}
_SOURCE_READERS = {"getsource", "getsourcelines", "getsourcefile", "findsource"}


def release_problems(folder: Union[str, Path]) -> list[str]:
    """Why a plugin's .py code would NOT work once compiled (docs/PLUGIN_STANDARD.md, section "Rules").

    Checked before every release build (AiTawan_Installer\\plugins\\build_plugin.py) and by tests. Empty list = OK.
    """
    folder = Path(folder)
    problems: list[str] = []
    for path in sorted(folder.rglob("*.py")):
        rel = path.relative_to(folder)
        if set(rel.parts[:-1]) & RELEASE_SKIP_DIRS:
            continue
        where = rel.as_posix()
        if not all(part.isidentifier() for part in [*rel.parts[:-1], path.stem]):
            problems.append(f"{where}: file / folder names must be Python names (letters, digits, _)")
            continue
        try:
            text = path.read_text(encoding="utf-8-sig")
            tree = ast.parse(text, filename=str(path))
        except (OSError, SyntaxError, UnicodeDecodeError) as exc:
            problems.append(f"{where}: cannot be read / parsed ({exc})")
            continue
        if path.name == "__init__.py" and text.strip():
            problems.append(f"{where}: must be empty - put the code in a module (nodes.py, ...)")
        for node in ast.walk(tree):
            line = getattr(node, "lineno", 0)
            if (isinstance(node, ast.Attribute) and node.attr == "__doc__") or (
                    isinstance(node, ast.Name) and node.id == "__doc__"):
                problems.append(f"{where}:{line}: uses __doc__ - docstrings are removed when compiled; "
                                "use a normal string")
            elif isinstance(node, ast.Attribute) and node.attr in _SOURCE_READERS:
                problems.append(f"{where}:{line}: inspect.{node.attr}() - there is no source code in a release")
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                for name in names:
                    if name == "AiTawan.core" or name.startswith(("AiTawan.core.", "AiTawan.ui")):
                        problems.append(f"{where}:{line}: imports '{name}' - plugins use AiTawan.sdk only")
    return problems


class PluginLoader:
    """Discovers, validates and registers external node plugins."""

    def __init__(
        self,
        plugin_dir: Optional[Union[str, Path]] = None,
        registry: Optional[NodeRegistry] = None,
    ) -> None:
        self.plugin_dir = Path(plugin_dir) if plugin_dir else DEFAULT_PLUGIN_DIR
        self.registry = registry or global_node_registry
        self.loaded_classes: list[type[BaseNode]] = []
        self.statuses: dict[str, PluginStatus] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def ensure_plugin_dir_exists(self) -> bool:
        """Create plugin directory if missing, returning True on success."""
        try:
            self.plugin_dir.mkdir(parents=True, exist_ok=True)
            return True
        except Exception as exc:
            logger.warning(f"Could not create plugin directory '{self.plugin_dir}': {exc}")
            return False

    def load_plugins(self, directory: Optional[Union[str, Path]] = None) -> list[str]:
        """Scan the plugin directory and load every plugin it contains.

        Returns:
            Names of the successfully registered node CLASSES (all plugins).
            Per-plugin details are in ``self.statuses`` / ``registry.plugin_statuses``.
        """
        target_dir = Path(directory) if directory else self.plugin_dir
        if not target_dir.exists():
            logger.info(f"Plugin directory '{target_dir}' does not exist. Attempting creation.")
            try:
                target_dir.mkdir(parents=True, exist_ok=True)
            except Exception as exc:
                logger.warning(f"Unable to access or create plugin directory '{target_dir}': {exc}")
                return []

        loaded_names: list[str] = []
        for entry in sorted(target_dir.iterdir(), key=lambda p: p.name.lower()):
            if entry.name.startswith(SKIP_PREFIXES):
                continue
            if entry.is_dir() and (entry / MANIFEST_FILENAME).is_file():
                status, classes = self._load_package(entry)
            elif entry.is_file() and entry.suffix == ".py":
                status, classes = self._load_legacy_file(entry)
            else:
                continue
            self._record(status)
            loaded_names.extend(cls.__name__ for cls in classes)
        return loaded_names

    def unload_all(self) -> list[str]:
        """Forget every plugin: unregister its node types and drop its imported modules."""
        removed = self.registry.plugin_node_types()
        for node_type in removed:
            self.registry.unregister(node_type)
        self.registry.plugin_statuses.clear()
        self.statuses.clear()
        self.loaded_classes.clear()
        for name in [m for m in sys.modules
                     if m == PLUGIN_PACKAGE_ROOT or m.startswith(PLUGIN_PACKAGE_ROOT + ".")
                     or m.startswith("aitawan_plugin_")]:
            sys.modules.pop(name, None)
        importlib.invalidate_caches()  # see files written since the last import
        return removed

    def reload(self) -> dict[str, Any]:
        """Re-read the plugin folder from scratch (new, changed, disabled and deleted plugins).

        The caller makes sure no flow is running and that no node instance of the old classes is
        still used (the Engine clears its deployed flow first).
        """
        removed = self.unload_all()
        nodes = self.load_plugins()
        states = [st.state for st in self.statuses.values()]
        return {
            "removed_node_types": removed,
            "loaded_nodes": nodes,
            "loaded": states.count("loaded"),
            "failed": states.count("failed") + states.count("incompatible"),
            "disabled": states.count("disabled"),
        }

    def load_plugin(self, folder: Union[str, Path]) -> PluginStatus:
        """Load ONE plugin package folder (used by tests / tooling)."""
        status, _classes = self._load_package(Path(folder))
        self._record(status)
        return status

    # ------------------------------------------------------------------
    # Plugin packages (plugin.json)
    # ------------------------------------------------------------------

    def _load_package(self, folder: Path) -> tuple[PluginStatus, list[type[BaseNode]]]:
        status = PluginStatus(id=folder.name, path=str(folder), kind="package")
        try:
            # 1-2. DISCOVER + VALIDATE manifest
            manifest = self._read_manifest(folder, status)
            status.name, status.version = manifest.name, manifest.version

            if not manifest.enabled:
                status.state = "disabled"
                return status, []
            incompatible = self._compatibility_errors(manifest)
            if incompatible:
                status.state = "incompatible"
                status.errors.extend(incompatible)
                return status, []
            missing = self._requirement_errors(manifest, status)
            if missing:
                raise PluginLoadError("; ".join(missing))

            status.warnings.extend(self._scan_forbidden_imports(folder))
            status.warnings.extend(self._shadowed_sources(folder))

            # 3. LOAD (isolated package namespace)
            classes = self._import_package(manifest, folder)

            # 4. VERIFY (all-or-nothing)
            verified = self._verify_nodes(manifest, classes)

            # 5. REGISTER
            self.registry.unregister_plugin(manifest.id)  # clean re-load
            for cls in verified:
                self.registry.register(
                    cls,
                    origin="plugin",
                    source_dir=folder,
                    plugin_id=manifest.id,
                    category=self._category_for(cls, manifest.category),
                )
            self.loaded_classes.extend(verified)
            status.nodes = [cls.define_spec().node_type for cls in verified]
            status.state = "loaded"
            return status, verified
        except PluginLoadError as exc:
            status.state = "failed"
            status.errors.append(str(exc))
        except Exception as exc:  # anything unexpected inside plugin code
            status.state = "failed"
            status.errors.append(f"{type(exc).__name__}: {exc}")
        return status, []

    def _read_manifest(self, folder: Path, status: PluginStatus) -> PluginManifest:
        path = folder / MANIFEST_FILENAME
        try:
            raw = json.loads(path.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError as exc:
            raise PluginLoadError(
                f"{MANIFEST_FILENAME}: invalid JSON (line {exc.lineno}, column {exc.colno}): {exc.msg}"
            ) from None
        except OSError as exc:
            raise PluginLoadError(f"{MANIFEST_FILENAME}: cannot read ({exc})") from None
        if not isinstance(raw, dict):
            raise PluginLoadError(f"{MANIFEST_FILENAME}: must contain a JSON object")
        status.name = str(raw.get("name", ""))
        status.version = str(raw.get("version", ""))
        try:
            manifest = PluginManifest(**raw)
        except ValidationError as exc:
            problems = [
                f"'{'.'.join(str(p) for p in err['loc']) or 'manifest'}': {err['msg']}"
                for err in exc.errors()
            ]
            raise PluginLoadError(f"{MANIFEST_FILENAME} invalid - " + "; ".join(problems)) from None
        if manifest.id != folder.name:
            raise PluginLoadError(
                f"{MANIFEST_FILENAME}: id '{manifest.id}' must equal the folder name '{folder.name}'"
            )
        return manifest

    @staticmethod
    def _compatibility_errors(manifest: PluginManifest) -> list[str]:
        errors: list[str] = []
        if not version_satisfies(SDK_VERSION, manifest.sdk_version):
            errors.append(
                f"requires AiTawan SDK {manifest.sdk_version}, but this platform provides {SDK_VERSION}"
            )
        if manifest.python_requires and not version_satisfies(
            platform.python_version(), manifest.python_requires
        ):
            errors.append(
                f"requires Python {manifest.python_requires}, running {platform.python_version()}"
            )
        if manifest.isolation != "in_process":
            errors.append(
                f"isolation '{manifest.isolation}' is not available yet (planned for Phase 3); "
                "use \"in_process\""
            )
        return errors

    @staticmethod
    def _requirement_errors(manifest: PluginManifest, status: PluginStatus) -> list[str]:
        errors: list[str] = []
        for requirement in manifest.requirements:
            dist, spec = split_requirement(requirement)
            try:
                installed = importlib.metadata.version(dist)
            except importlib.metadata.PackageNotFoundError:
                module_guess = dist.replace("-", "_").lower()
                if importlib.util.find_spec(module_guess) is not None:
                    status.warnings.append(
                        f"requirement '{requirement}': module found but version unknown"
                    )
                    continue
                errors.append(f"missing requirement '{requirement}' (not installed)")
                continue
            if not version_satisfies(installed, spec):
                errors.append(f"requirement '{requirement}' not met (installed {dist} {installed})")
        return errors

    @staticmethod
    def _scan_forbidden_imports(folder: Path) -> list[str]:
        """Warn when plugin code imports Engine internals instead of AiTawan.sdk."""
        warnings: list[str] = []
        for py_file in folder.rglob("*.py"):
            if "lib" in py_file.relative_to(folder).parts[:1]:
                continue
            try:
                tree = ast.parse(py_file.read_text(encoding="utf-8-sig"), filename=str(py_file))
            except (SyntaxError, OSError, UnicodeDecodeError):
                continue  # real syntax errors surface during import with a clear message
            for node in ast.walk(tree):
                names: list[str] = []
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names = [node.module]
                for name in names:
                    if name == "AiTawan.core" or name.startswith(("AiTawan.core.", "AiTawan.ui")):
                        warnings.append(
                            f"{py_file.name}:{node.lineno} imports '{name}' - use 'AiTawan.sdk' "
                            "(Engine internals may change without notice)"
                        )
        return warnings

    def _import_package(self, manifest: PluginManifest, folder: Path) -> list[type[BaseNode]]:
        """Import the plugin as package ``aitawan_plugins.<id>`` and collect node classes."""
        root = sys.modules.get(PLUGIN_PACKAGE_ROOT)
        if root is None:
            root = types.ModuleType(PLUGIN_PACKAGE_ROOT)
            root.__path__ = []  # type: ignore[attr-defined]
            sys.modules[PLUGIN_PACKAGE_ROOT] = root

        pkg_name = f"{PLUGIN_PACKAGE_ROOT}.{manifest.id}"
        self._purge_modules(pkg_name)

        lib_dir = folder / "lib"
        if lib_dir.is_dir() and str(lib_dir) not in sys.path:
            sys.path.append(str(lib_dir))

        try:
            init_file = folder / "__init__.py"
            if init_file.is_file():
                spec = importlib.util.spec_from_file_location(
                    pkg_name, init_file, submodule_search_locations=[str(folder)]
                )
                if spec is None or spec.loader is None:
                    raise PluginLoadError("cannot create import spec for __init__.py")
                package = importlib.util.module_from_spec(spec)
                sys.modules[pkg_name] = package
                spec.loader.exec_module(package)
            else:
                package = types.ModuleType(pkg_name)
                package.__path__ = [str(folder)]  # type: ignore[attr-defined]
                package.__package__ = pkg_name
                sys.modules[pkg_name] = package

            self._check_compiled_unchanged(folder)
            if manifest.entry not in ("__init__", ""):
                self._check_entry(manifest.entry, folder)
                importlib.import_module(f"{pkg_name}.{manifest.entry}")
            self._remember_compiled(pkg_name)
        except PluginLoadError:
            self._purge_modules(pkg_name)
            raise
        except SyntaxError as exc:
            self._purge_modules(pkg_name)
            where = f"{Path(exc.filename).name}:{exc.lineno}" if exc.filename else f"line {exc.lineno}"
            raise PluginLoadError(f"SyntaxError in {where}: {exc.msg}") from None
        except Exception as exc:
            self._purge_modules(pkg_name)
            raise PluginLoadError(f"import failed: {type(exc).__name__}: {exc}") from None

        classes: dict[str, type[BaseNode]] = {}
        for mod_name, module in list(sys.modules.items()):
            if module is None or not (mod_name == pkg_name or mod_name.startswith(pkg_name + ".")):
                continue
            for _attr, obj in inspect.getmembers(module, inspect.isclass):
                if (
                    issubclass(obj, BaseNode)
                    and obj is not BaseNode
                    and not inspect.isabstract(obj)
                    and str(obj.__module__).startswith(pkg_name)
                ):
                    classes[f"{obj.__module__}.{obj.__qualname__}"] = obj
        return list(classes.values())

    def _verify_nodes(
        self, manifest: PluginManifest, classes: list[type[BaseNode]]
    ) -> list[type[BaseNode]]:
        by_type: dict[str, type[BaseNode]] = {}
        errors: list[str] = []
        for cls in classes:
            try:
                spec = cls.define_spec()
                if not isinstance(spec, NodeSpec):
                    raise TypeError("define_spec() must return a NodeSpec")
            except Exception as exc:
                errors.append(f"{cls.__name__}.define_spec() failed: {exc}")
                continue
            if spec.node_type in by_type:
                errors.append(f"node_type '{spec.node_type}' is defined twice")
                continue
            by_type[spec.node_type] = cls

        declared, found = set(manifest.nodes), set(by_type)
        for missing in sorted(declared - found):
            errors.append(f"declared node '{missing}' was not found in the plugin code")
        for extra in sorted(found - declared):
            errors.append(f"node '{extra}' is not declared in {MANIFEST_FILENAME} \"nodes\"")

        for node_type in sorted(declared & found):
            owner = self.registry.plugin_of(node_type)
            if self.registry.is_registered(node_type) and owner != manifest.id:
                who = f"plugin '{owner}'" if owner else "a built-in node"
                errors.append(f"node_type '{node_type}' clashes with {who}")
                continue
            cls = by_type[node_type]
            try:  # smoke test: can the node be created with default params?
                probe = cls(node_id=f"__plugin_check_{manifest.id}__")
                probe.dispose()
            except Exception as exc:
                errors.append(f"'{node_type}' cannot be created with default settings: {exc}")

        if errors:
            raise PluginLoadError("; ".join(errors))
        return [by_type[nt] for nt in manifest.nodes]

    @staticmethod
    def _category_for(cls: type[BaseNode], manifest_category: Optional[str]) -> Optional[str]:
        spec_category = cls.define_spec().category
        if spec_category in ("Core", "", None):
            return manifest_category or "Plugins"
        return None  # keep the category the node declares

    # -- compiled modules ------------------------------------------------------
    # path -> modification time of every compiled module imported in this process (shared by all loaders:
    # the process cannot unload them)
    _loaded_compiled: dict[str, float] = {}

    @staticmethod
    def _check_entry(entry: str, folder: Path) -> None:
        """The entry module exists as .py, as a package folder, or compiled for THIS Python."""
        base = folder.joinpath(*entry.split("."))
        if base.with_suffix(".py").is_file() or base.is_dir():
            return
        if any(base.parent.joinpath(base.name + suffix).is_file() for suffix in extension_suffixes()):
            return
        wanted = base.name + extension_suffixes()[0]
        others = _compiled_candidates(base)
        if others:
            raise PluginLoadError(
                f"entry module '{entry}' is compiled for another Python or system "
                f"({', '.join(p.name for p in others)}); this platform runs Python "
                f"{platform.python_version()} and needs '{wanted}' - rebuild the plugin with build_plugin.py"
            )
        raise PluginLoadError(
            f"entry module '{entry}' not found (expected {entry.replace('.', os.sep)}.py or {wanted})"
        )

    @classmethod
    def _check_compiled_unchanged(cls, folder: Path) -> None:
        for path in compiled_files(folder):
            key = str(path.resolve())
            if key in cls._loaded_compiled:
                try:
                    changed = path.stat().st_mtime != cls._loaded_compiled[key]
                except OSError:
                    changed = True
                if changed:
                    raise PluginLoadError(
                        f"compiled module {path.name} changed after it was loaded - restart AiTawan Platform "
                        "to load the new version (compiled modules cannot be reloaded while running)"
                    )

    @classmethod
    def _remember_compiled(cls, pkg_name: str) -> None:
        suffixes = tuple(extension_suffixes())
        for name, module in list(sys.modules.items()):
            if module is None or not (name == pkg_name or name.startswith(pkg_name + ".")):
                continue
            file = getattr(module, "__file__", None) or ""
            if file.endswith(suffixes):
                try:
                    cls._loaded_compiled[str(Path(file).resolve())] = Path(file).stat().st_mtime
                except OSError:
                    pass

    @staticmethod
    def _shadowed_sources(folder: Path) -> list[str]:
        """Warnings for x.py files hidden by a compiled x.<tag>.pyd next to them (Python imports the compiled one)."""
        out = []
        for path in compiled_files(folder):
            if any(path.name.endswith(sfx) for sfx in extension_suffixes()):
                source = path.with_name(path.name.split(".", 1)[0] + ".py")
                if source.is_file():
                    out.append(f"{source.name} is not used: the compiled {path.name} next to it is imported")
        return out

    @staticmethod
    def _purge_modules(pkg_name: str) -> None:
        for name in [m for m in sys.modules if m == pkg_name or m.startswith(pkg_name + ".")]:
            sys.modules.pop(name, None)

    # ------------------------------------------------------------------
    # Legacy single-file plugins
    # ------------------------------------------------------------------

    def _load_legacy_file(self, file_path: Path) -> tuple[PluginStatus, list[type[BaseNode]]]:
        plugin_id = file_path.stem
        status = PluginStatus(
            id=plugin_id, name=plugin_id, path=str(file_path), kind="legacy_file"
        )
        status.warnings.append(
            "legacy single-file plugin: add a plugin.json folder layout (docs/plugin-architecture.md)"
        )
        try:
            classes = self._load_from_file(file_path)
            registered: list[type[BaseNode]] = []
            for cls in classes:
                spec = cls.define_spec()
                owner = self.registry.plugin_of(spec.node_type)
                if self.registry.is_registered(spec.node_type) and owner != plugin_id:
                    who = f"plugin '{owner}'" if owner else "a built-in node"
                    status.errors.append(f"node_type '{spec.node_type}' clashes with {who}")
                    continue
                self.registry.register(
                    cls,
                    origin="plugin",
                    source_dir=file_path.parent,
                    plugin_id=plugin_id,
                    category=self._category_for(cls, None),
                )
                registered.append(cls)
                self.loaded_classes.append(cls)
                logger.info(f"Loaded plugin node '{cls.__name__}' from {file_path.name}")
            status.nodes = [c.define_spec().node_type for c in registered]
            status.state = "loaded" if registered or not status.errors else "failed"
            return status, registered
        except Exception as exc:
            status.state = "failed"
            status.errors.append(f"{type(exc).__name__}: {exc}")
            return status, []

    def _load_from_file(self, file_path: Path) -> list[type[BaseNode]]:
        """Import a python file dynamically and find BaseNode subclasses."""
        module_name = f"aitawan_plugin_{file_path.stem}"
        spec = importlib.util.spec_from_file_location(module_name, str(file_path))
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load module spec from {file_path}")

        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        found_classes: list[type[BaseNode]] = []
        for _name, obj in inspect.getmembers(module, inspect.isclass):
            if issubclass(obj, BaseNode) and obj is not BaseNode:
                # Ensure the class was defined in this module
                if obj.__module__ == module_name:
                    found_classes.append(obj)
        return found_classes

    # ------------------------------------------------------------------

    def _record(self, status: PluginStatus) -> None:
        self.statuses[status.id] = status
        self.registry.plugin_statuses[status.id] = status
        if status.state == "loaded":
            logger.info(
                f"Plugin '{status.id}' {status.version} loaded: {', '.join(status.nodes) or '-'}"
            )
        elif status.state == "disabled":
            logger.info(f"Plugin '{status.id}' is disabled (plugin.json \"enabled\": false)")
        else:
            logger.warning(f"Plugin '{status.id}' {status.state}: {' | '.join(status.errors)}")
        for warning in status.warnings:
            logger.info(f"Plugin '{status.id}' warning: {warning}")


__all__ = ["PluginLoader", "PluginLoadError", "DEFAULT_PLUGIN_DIR", "PLUGIN_PACKAGE_ROOT"]
