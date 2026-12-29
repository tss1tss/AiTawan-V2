"""Run INSIDE a built runtime (``build\\runtime\\<id>\\python.exe verify_runtime.py --lock ...``).

Checks that the runtime is isolated, that every locked package imports with the locked version, and
(``--gpu``) that CUDA works. Exit code 0 = OK. Standard library only (plus the packages under test).
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata as md
import json
import sys
from pathlib import Path

# distribution name -> module to import (only where they differ or where import matters)
IMPORT_NAMES = {
    "torch": "torch", "torchvision": "torchvision", "numpy": "numpy", "pillow": "PIL", "pydantic": "pydantic",
    "pyside6": "PySide6.QtCore", "pyzmq": "zmq", "onnx": "onnx", "onnxruntime": "onnxruntime",
    "cryptography": "cryptography.hazmat.primitives.ciphers.aead",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lock", required=True, type=Path)
    ap.add_argument("--gpu", action="store_true")
    args = ap.parse_args()
    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    problems: list[str] = []
    root = Path(sys.executable).resolve().parent

    # 1. isolation: nothing on sys.path outside the runtime (except our ..\app folder)
    app = (root.parent / "app").resolve()
    for p in sys.path:
        if not p:
            continue
        rp = Path(p).resolve()
        if not (rp == root or root in rp.parents or rp == app):
            problems.append(f"sys.path escapes the runtime: {p}")

    # 2. every locked distribution present with the locked version
    for w in lock["wheels"]:
        try:
            got = md.version(w["name"])
        except md.PackageNotFoundError:
            problems.append(f"{w['name']}: not installed")
            continue
        if got != w["version"]:
            problems.append(f"{w['name']}: version {got} != lock {w['version']}")

    # 3. imports
    for dist, module in IMPORT_NAMES.items():
        if any(w["name"] == dist for w in lock["wheels"]):
            try:
                importlib.import_module(module)
            except Exception as exc:  # noqa: BLE001 - report every failure
                problems.append(f"import {module}: {type(exc).__name__}: {exc}")

    # 4. torch basics
    try:
        import torch

        x = torch.randn(64, 64)
        float((x @ x).sum())
        print(f"torch {torch.__version__} cuda={torch.version.cuda} cudnn={torch.backends.cudnn.version()}")
        if args.gpu:
            if not torch.cuda.is_available():
                problems.append("--gpu: torch.cuda.is_available() is False on the build PC")
            else:
                y = torch.randn(512, 512, device="cuda")
                float((y @ y).sum().item())
                print(f"GPU OK: {torch.cuda.get_device_name(0)}")
    except Exception as exc:  # noqa: BLE001
        problems.append(f"torch test: {type(exc).__name__}: {exc}")

    print(f"python {sys.version.split()[0]} at {root}")
    for p in problems:
        print(f"[FAIL] {p}")
    print("verify: OK" if not problems else f"verify: {len(problems)} problem(s)")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
