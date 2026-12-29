"""``doctor``: is this PC ready to train? Every failed check says what to do (Thai).

Runs inside the embedded runtime (``runtime\\python.exe -m aitawan_setup doctor``) right after
installation and from the Help menu of the trainer. Works even when PyTorch cannot be imported.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from aitawan_setup.manifest import read_manifest, verify_manifest
from aitawan_setup.models import default_models_dir, load_catalog, verify_catalog

# Minimum NVIDIA driver per CUDA major version (NVIDIA "CUDA minor version compatibility" table).
MIN_DRIVER_FOR_CUDA_MAJOR = {12: 525, 13: 580}
RECOMMENDED_VRAM_GB = 8.0
MIN_FREE_DISK_GB = 20.0


@dataclass
class Check:
    key: str
    status: str          # ok | warn | fail | skip
    title: str
    detail: str = ""
    fix: str = ""


def runtime_root() -> Path:
    return Path(sys.executable).resolve().parent


def _nvidia_smi() -> dict | None:
    exe = shutil.which("nvidia-smi")
    if exe is None and os.name == "nt":
        cand = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe"
        exe = str(cand) if cand.is_file() else None
    if exe is None:
        return None
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        out = subprocess.run([exe, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=15, creationflags=flags)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0 or not out.stdout.strip():
        return None
    name, driver, mem = [x.strip() for x in out.stdout.strip().splitlines()[0].split(",")[:3]]
    return {"name": name, "driver": driver, "memory_mb": float(mem) if mem.replace(".", "").isdigit() else None}


def parse_driver_major(version: str) -> int | None:
    try:
        return int(version.split(".")[0])
    except (ValueError, IndexError):
        return None


def check_driver(smi: dict | None, cuda_version: str | None) -> Check:
    if smi is None:
        return Check("driver", "fail", "NVIDIA driver", "nvidia-smi not found or no NVIDIA GPU",
                     "ติดตั้ง NVIDIA driver จากเว็บไซต์ NVIDIA ให้ตรงกับรุ่นการ์ดจอ แล้วรีสตาร์ทเครื่อง")
    major = parse_driver_major(smi["driver"])
    need = None
    if cuda_version:
        need = MIN_DRIVER_FOR_CUDA_MAJOR.get(int(cuda_version.split(".")[0]))
    detail = f"{smi['name']} · driver {smi['driver']}"
    if need is not None and (major is None or major < need):
        return Check("driver", "fail", "NVIDIA driver", f"{detail} (runtime ใช้ CUDA {cuda_version} ต้องการ ≥ {need})",
                     f"อัปเดต NVIDIA driver เป็นเวอร์ชัน {need} ขึ้นไป แล้วรีสตาร์ทเครื่อง")
    return Check("driver", "ok", "NVIDIA driver", detail)


def check_torch(expected: dict | None) -> tuple[list[Check], dict]:
    info: dict = {}
    try:
        import torch  # noqa: PLC0415 - heavy import only here
    except Exception as exc:  # noqa: BLE001 - report any import failure (missing DLL, VC++ ...)
        return [Check("torch", "fail", "PyTorch", f"import failed: {exc}",
                      "ติดตั้ง Microsoft Visual C++ Redistributable (x64) แล้วลองใหม่ ถ้ายังไม่ได้ให้ติดตั้ง "
                      "AiTawan Trainer ใหม่ (runtime อาจเสีย)")], info
    checks = []
    info["torch"] = torch.__version__
    info["cuda"] = torch.version.cuda
    if expected and expected.get("torch") and not str(torch.__version__).startswith(expected["torch"]):
        checks.append(Check("torch", "warn", "PyTorch", f"{torch.__version__} (manifest {expected['torch']})",
                            "runtime ไม่ตรงกับที่ติดตั้ง ติดตั้ง AiTawan Trainer ใหม่"))
    else:
        checks.append(Check("torch", "ok", "PyTorch", f"{torch.__version__} · CUDA {torch.version.cuda}"))
    if not torch.cuda.is_available():
        checks.append(Check("cuda", "fail", "CUDA", "torch.cuda.is_available() = False",
                            "ตรวจว่ามีการ์ด NVIDIA และ driver ผ่าน (ข้อ NVIDIA driver) แล้วรีสตาร์ทเครื่อง"))
        return checks, info
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / 1024 ** 3
    info.update(gpu=props.name, vram_gb=round(vram_gb, 1), capability=f"{props.major}.{props.minor}")
    try:
        a = torch.randn(256, 256, device="cuda")
        float((a @ a).sum().item())
        torch.cuda.synchronize()
        checks.append(Check("cuda", "ok", "CUDA", f"{props.name} · compute {props.major}.{props.minor} · test OK"))
    except Exception as exc:  # noqa: BLE001
        checks.append(Check("cuda", "fail", "CUDA", f"GPU test failed: {exc}",
                            "อัปเดต NVIDIA driver แล้วรีสตาร์ทเครื่อง"))
    if vram_gb + 0.25 < RECOMMENDED_VRAM_GB:
        checks.append(Check("vram", "warn", "VRAM", f"{vram_gb:.1f} GB",
                            f"preset ถูกออกแบบสำหรับ {RECOMMENDED_VRAM_GB:.0f} GB ระบบจะลด batch ให้อัตโนมัติ"))
    else:
        checks.append(Check("vram", "ok", "VRAM", f"{vram_gb:.1f} GB"))
    return checks, info


def check_vc_runtime() -> Check:
    if os.name != "nt":
        return Check("vcredist", "skip", "Visual C++ Runtime", "not Windows")
    import winreg  # noqa: PLC0415

    try:
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64",
                             0, winreg.KEY_READ | winreg.KEY_WOW64_64KEY)
        installed, _ = winreg.QueryValueEx(key, "Installed")
        version, _ = winreg.QueryValueEx(key, "Version")
    except OSError:
        return Check("vcredist", "fail", "Visual C++ Runtime", "not installed",
                     "ติดตั้ง vc_redist.x64.exe (อยู่ในโฟลเดอร์ packs ของชุดติดตั้ง)")
    return Check("vcredist", "ok" if installed == 1 else "fail", "Visual C++ Runtime", str(version))


def check_disk(paths: list[Path]) -> list[Check]:
    out = []
    seen = set()
    for p in paths:
        anchor = Path(p).anchor or str(p)
        if anchor in seen:
            continue
        seen.add(anchor)
        probe = Path(p)
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        free_gb = shutil.disk_usage(probe).free / 1024 ** 3
        status = "ok" if free_gb >= MIN_FREE_DISK_GB else "warn"
        out.append(Check("disk", status, f"พื้นที่ว่าง {anchor}", f"{free_gb:.0f} GB",
                         "" if status == "ok" else f"ควรมีพื้นที่ว่างอย่างน้อย {MIN_FREE_DISK_GB:.0f} GB "
                                                   "สำหรับ checkpoint และ cache"))
    return out


def run_doctor(runtime_dir: Path | None = None, models_dir: Path | None = None, *, deep: bool = False,
               gpu: bool = True) -> tuple[list[Check], dict]:
    runtime_dir = Path(runtime_dir or runtime_root())
    models_dir = Path(models_dir or default_models_dir())
    checks: list[Check] = []
    info: dict = {"python": sys.version.split()[0], "os": platform.platform(), "runtime_dir": str(runtime_dir),
                  "models_dir": str(models_dir)}

    is_win64 = os.name == "nt" and platform.machine().lower() in ("amd64", "x86_64")
    checks.append(Check("os", "ok" if is_win64 else "warn", "Windows 64-bit", platform.platform(),
                        "" if is_win64 else "AiTawan Trainer รองรับ Windows 10/11 64-bit"))

    manifest = None
    mpath = runtime_dir / "runtime-manifest.json"
    if mpath.is_file():
        manifest = read_manifest(mpath)
        info["runtime_id"] = manifest.get("runtime_id")
        res = verify_manifest(runtime_dir, manifest, deep=deep)
        checks.append(Check("runtime", "ok" if res.ok else "fail",
                            "Runtime (Python + PyTorch)", f"{manifest.get('runtime_id')} · {res.summary()}",
                            "" if res.ok else "ไฟล์ runtime ไม่ครบหรือเสีย ติดตั้ง AiTawan Trainer ใหม่ (Repair)"))
    else:
        checks.append(Check("runtime", "warn", "Runtime (Python + PyTorch)", f"no manifest at {mpath}",
                            "รันจาก source/dev environment (ไม่ใช่ชุดติดตั้ง) ข้ามการตรวจนี้ได้"))

    checks.append(check_vc_runtime())
    cuda_expected = (manifest or {}).get("cuda")
    if gpu:
        checks.append(check_driver(_nvidia_smi(), cuda_expected))
        tchecks, tinfo = check_torch({"torch": (manifest or {}).get("torch")} if manifest else None)
        checks.extend(tchecks)
        info.update(tinfo)

    cat = load_catalog(models_dir)
    problems = verify_catalog(cat, deep=deep)
    if not cat.entries and not problems:
        checks.append(Check("models", "fail", "Model Pack", f"no model pack in {models_dir}",
                            "ติดตั้ง AiTawan Trainer ใหม่และเลือก Model Pack \"DINOv2 small+base\""))
    else:
        checks.append(Check("models", "ok" if not problems else "fail", "Model Pack",
                            f"{len(cat.entries)} model(s): {', '.join(sorted(cat.entries))}"
                            + (f" · {'; '.join(problems[:5])}" if problems else ""),
                            "" if not problems else "ติดตั้ง Model Pack ใหม่ (Repair)"))
    checks.extend(check_disk([runtime_dir, models_dir]))
    return checks, info


STATUS_MARK = {"ok": "[ OK ]", "warn": "[WARN]", "fail": "[FAIL]", "skip": "[SKIP]"}


def format_checks(checks: list[Check], info: dict) -> str:
    lines = ["AiTawan Trainer - Doctor", ""]
    for c in checks:
        lines.append(f"{STATUS_MARK[c.status]} {c.title}: {c.detail}")
        if c.fix and c.status in ("warn", "fail"):
            lines.append(f"        -> {c.fix}")
    fails = sum(c.status == "fail" for c in checks)
    warns = sum(c.status == "warn" for c in checks)
    lines += ["", f"Result: {'READY' if not fails else 'NOT READY'} ({fails} fail, {warns} warning)"]
    return "\n".join(lines)


def to_json(checks: list[Check], info: dict) -> str:
    return json.dumps({"info": info, "checks": [asdict(c) for c in checks],
                       "ready": not any(c.status == "fail" for c in checks)}, ensure_ascii=False, indent=2)
