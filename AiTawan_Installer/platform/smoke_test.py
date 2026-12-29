"""Post-build smoke test for AiTawan Platform (run on the build PC after build_exe.py).

    python smoke_test.py                       # tests dist\\AiTawan-Platform\\AiTawan-Platform.exe
    python smoke_test.py --exe "C:\\Program Files\\AiTawan-Platform\\AiTawan-Platform.exe"
    python smoke_test.py --source              # same checks against python run_app.py of the source

Checks (all against the REAL executable):
  1. --self-test: Qt + SVG, bundled icons, SDK, plugin runtime libs, main window, ONNX Runtime bundled
     (+ with AITAWAN_TEST_AIMODEL=<file.aimodel>: the model runs with ONNX Runtime CPU, and CUDA if available)
  2. Headless Engine starts on free ports and answers GetStatus
  3. Plugins: example "rgb_to_grayscale" loads, a broken plugin is reported (not a crash)
  4. GetAvailableNodes: built-ins + plugin node, icon files exist
  5. DeployFlow: valid flow accepted, self-loop refused
  6. End-to-end image: Trigger -> RGB to Grayscale -> Debug on a real frame
  7. Shutdown releases both ports

Exit code 0 = all passed. Needs the dev environment (pyzmq, numpy) on the build PC.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import HERE, SOURCE_ROOT  # noqa: E402

PROJECT_ROOT = SOURCE_ROOT
sys.path.insert(0, str(PROJECT_ROOT / "src"))

DEFAULT_EXE = HERE / "dist" / "AiTawan-Platform" / "AiTawan-Platform.exe"
EXAMPLE_PLUGIN = PROJECT_ROOT / "examples" / "plugins" / "rgb_to_grayscale"

results: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str = "") -> bool:
    results.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{(' - ' + detail) if detail else ''}", flush=True)
    return ok


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def port_free(port: int) -> bool:
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


class Client:
    def __init__(self, rep_port: int, pub_port: int) -> None:
        import zmq

        self.zmq = zmq
        self.ctx = zmq.Context()
        self.rep_ep = f"tcp://127.0.0.1:{rep_port}"
        self.sub = self.ctx.socket(zmq.SUB)
        self.sub.setsockopt(zmq.LINGER, 0)
        self.sub.connect(f"tcp://127.0.0.1:{pub_port}")
        self.sub.subscribe(b"node_status")
        self._new_req()

    def _new_req(self) -> None:
        self.req = self.ctx.socket(self.zmq.REQ)
        self.req.setsockopt(self.zmq.LINGER, 0)
        self.req.connect(self.rep_ep)

    def call(self, payload: dict, timeout_ms: int = 3000) -> dict | None:
        self.req.send_json(payload)
        if self.req.poll(timeout_ms):
            return self.req.recv_json()
        self.req.close()
        self._new_req()
        return None

    def wait_status(self, node_id: str, predicate, timeout: float = 10.0) -> dict | None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.sub.poll(200):
                _topic, raw = self.sub.recv_multipart()
                event = json.loads(raw)
                if event.get("node_id") == node_id and predicate(event):
                    return event
        return None

    def close(self) -> None:
        self.req.close()
        self.sub.close()
        self.ctx.term()


def make_broken_plugin(plugin_dir: Path) -> None:
    broken = plugin_dir / "broken_example"
    broken.mkdir()
    (broken / "plugin.json").write_text(json.dumps({
        "id": "broken_example", "name": "Broken Example", "version": "0.0.1",
        "sdk_version": ">=1.0,<2.0", "nodes": ["BrokenNode"],
    }), encoding="utf-8")
    (broken / "nodes.py").write_text("import this_module_does_not_exist\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    parser.add_argument("--source", action="store_true", help="test python run_app.py instead of the exe")
    args = parser.parse_args()

    if args.source:
        base_cmd = [sys.executable, str(PROJECT_ROOT / "run_app.py")]
        target = "source (run_app.py)"
    else:
        if not args.exe.is_file():
            print(f"Executable not found: {args.exe}\nBuild first: python build_exe.py")
            return 1
        base_cmd = [str(args.exe)]
        target = str(args.exe)
    print(f"Smoke test target: {target}\n")

    work = Path(tempfile.mkdtemp(prefix="aitawan-smoke-"))
    env = dict(os.environ, AITAWAN_LOG_DIR=str(work / "logs"), QT_QPA_PLATFORM="offscreen")

    # 1. Self-test --------------------------------------------------------
    try:
        proc = subprocess.run(base_cmd + ["--self-test"], env=env, timeout=180,
                              capture_output=True, text=True)
        report_file = work / "logs" / "selftest-report.txt"
        report = report_file.read_text(encoding="utf-8") if report_file.exists() else proc.stdout
        record("Self-test (Qt, SVG, icons, SDK, plugin libraries)", proc.returncode == 0,
               report.strip().replace("\n", " | ")[:400])
        ai_line = next((ln for ln in report.splitlines() if "AI model nodes" in ln), "")
        record("ONNX Runtime bundled (CPU + CUDA providers)",
               bool(re.search(r"onnxruntime \d", ai_line)) and "CPUExecutionProvider" in ai_line
               and "CUDAExecutionProvider" in ai_line, ai_line.strip()[:300])
    except subprocess.TimeoutExpired:
        record("Self-test", False, "timed out")

    # 1b. A real .aimodel (set AITAWAN_TEST_AIMODEL=<file>; recommended before every release) ----------
    aimodel = os.environ.get("AITAWAN_TEST_AIMODEL")
    if aimodel:
        for backend in ("ONNX Runtime (CPU)", "ONNX Runtime (CUDA)"):
            out = work / f"checkmodel-{backend.split('(')[1][:-1].lower()}.json"
            try:
                subprocess.run(base_cmd + ["--check-model", aimodel, "--backend", backend, "--out", str(out)],
                               env=env, timeout=300, capture_output=True, text=True)
                res = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {"error": "no result file"}
            except (subprocess.TimeoutExpired, ValueError) as exc:
                res = {"error": str(exc)}
            ok = bool(res.get("ok"))
            detail = (f"{res.get('task')} {res.get('runtime')} on {res.get('device')}, "
                      f"{(res.get('result') or {}).get('time_ms')} ms") if ok else str(res.get("error"))[:300]
            if backend.endswith("(CUDA)") and not ok:
                print(f"[INFO] {backend} not usable on this build PC: {detail} "
                      "(needs CUDA 12 + cuDNN 9 DLLs on PATH; customers need the same)", flush=True)
                continue
            record(f"Run {Path(aimodel).name} with {backend}", ok, detail)
    else:
        print("[INFO] AITAWAN_TEST_AIMODEL not set - real model check skipped "
              "(set it to a .aimodel file before a release build)", flush=True)

    # 2-7. Headless engine ---------------------------------------------------
    plugin_dir = work / "plugins"
    plugin_dir.mkdir()
    shutil.copytree(EXAMPLE_PLUGIN, plugin_dir / EXAMPLE_PLUGIN.name)
    make_broken_plugin(plugin_dir)
    rep_port, pub_port = free_port(), free_port()
    engine = subprocess.Popen(
        base_cmd + ["--engine-only", "--rep-port", str(rep_port), "--pub-port", str(pub_port),
                    "--plugin-dir", str(plugin_dir)],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    client = None
    try:
        client = Client(rep_port, pub_port)
        status = None
        deadline = time.time() + 60
        while time.time() < deadline and status is None:
            status = client.call({"command": "GetStatus"}, 1000)
        record("Headless Engine answers GetStatus", bool(status and status.get("status") == "ok"))

        plugins: dict = {}
        deadline = time.time() + 60
        while time.time() < deadline:
            resp = client.call({"command": "GetPluginStatus"}) or {}
            plugins = {p["id"]: p for p in resp.get("plugins", [])}
            if {"rgb_to_grayscale", "broken_example"} <= set(plugins):
                break
            time.sleep(0.5)
        gray_state = plugins.get("rgb_to_grayscale", {}).get("state")
        record("Example plugin 'rgb_to_grayscale' loaded", gray_state == "loaded",
               "; ".join(plugins.get("rgb_to_grayscale", {}).get("errors", [])) or str(gray_state))
        broken = plugins.get("broken_example", {})
        record("Broken plugin reported, Engine still running",
               broken.get("state") == "failed" and engine.poll() is None,
               "; ".join(broken.get("errors", []))[:200])

        nodes = {n["node_type"]: n for n in (client.call({"command": "GetAvailableNodes"}) or {}).get("nodes", [])}
        builtin_ok = {"TriggerNode", "DebugNode", "CameraInputNode", "PythonScriptNode", "ImageSlideNode",
                      "ClassificationModelNode", "ObjectDetectionModelNode"} <= set(nodes)
        gray = nodes.get("RgbToGrayscaleNode", {})
        icon_ok = bool(gray.get("icon")) and Path(gray["icon"]).is_file()
        record("Node list: built-ins + plugin node with icon", builtin_ok and icon_ok,
               f"{len(nodes)} node types, plugin icon={gray.get('icon')}")

        flow_nodes = [
            {"node_id": "trig", "node_type": "TriggerNode"},
            {"node_id": "gray", "node_type": "RgbToGrayscaleNode"},
            {"node_id": "dbg", "node_type": "DebugNode"},
        ]
        bad = client.call({"command": "DeployFlow", "nodes": flow_nodes,
                           "edges": [{"source": "dbg", "target": "dbg"}]}) or {}
        record("Self-loop deploy refused", bad.get("status") == "error" and "self-loop" in bad.get("error", ""))
        good = client.call({"command": "DeployFlow", "nodes": flow_nodes, "edges": [
            {"source": "trig", "target": "gray"}, {"source": "gray", "target": "dbg"}]}) or {}
        record("Valid flow deployed", good.get("status") == "ok", str(good.get("error", "")))

        # End-to-end image through the plugin
        import numpy as np

        from AiTawan.sdk import images

        frame = np.zeros((32, 48, 3), dtype=np.uint8)
        frame[:, :] = (0, 0, 255)  # pure red in BGR -> BT.601 gray 76
        src = images.write(frame, name=images.block_name_for("__smoke__", "input"))
        client.call({"command": "StartFlow"})
        time.sleep(0.2)
        inject = client.call({"command": "InjectMessage", "node_id": "trig", "payload": {}, "img": src}) or {}
        event = client.wait_status("dbg", lambda e: bool((e.get("data") or {}).get("img")), 15)
        value = None
        if event:
            out = images.read(event["data"]["img"])
            value = int(out.reshape(-1)[0])
        record("End-to-end: Trigger -> RGB to Grayscale -> Debug", inject.get("status") == "ok" and value == 76,
               f"gray value={value} (expected 76)")
        images.release(src)
        client.call({"command": "StopFlow"})
    finally:
        if client is not None:
            client.close()
        engine.terminate()
        try:
            engine.wait(10)
        except subprocess.TimeoutExpired:
            engine.kill()
        deadline = time.time() + 10
        while time.time() < deadline and not (port_free(rep_port) and port_free(pub_port)):
            time.sleep(0.2)
        record("Ports released after shutdown", port_free(rep_port) and port_free(pub_port))

    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed. Logs: {work / 'logs'}")
    if not failed:
        shutil.rmtree(work, ignore_errors=True)
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
