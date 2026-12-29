"""SDK 1.2 core pieces used by database boxes: BaseNode.emit, connection profiles, TestConnection."""

import asyncio
import sys
import threading

import pytest

from AiTawan.core.base_node import BaseNode, NodeUserError
from AiTawan.core.engine import EngineScheduler
from AiTawan.messages import connection_profiles as cp
from AiTawan.messages.schemas import NodeMessage, NodeSpec, ParamSpec
from AiTawan.sdk import SDK_VERSION, connections
from AiTawan.sdk.testing import capture_emits


# ------------------------------------------------------------------ emit
class _Later(BaseNode):
    """process() returns nothing; the result is sent later from a thread with self.emit()."""

    @classmethod
    def define_spec(cls) -> NodeSpec:
        return NodeSpec(node_type="_Later", name="Later", inputs=1, outputs=2)

    async def process(self, msg):
        def work():
            self.emit([None, NodeMessage(payload={"later": msg.payload.get("n")})])
        threading.Thread(target=work).start()
        return None


class _Sink(BaseNode):
    @classmethod
    def define_spec(cls) -> NodeSpec:
        return NodeSpec(node_type="_Sink", name="Sink", inputs=1, outputs=0)

    def __init__(self, node_id, **kw):
        super().__init__(node_id, **kw)
        self.got = []

    async def process(self, msg):
        self.got.append(msg.payload)
        return None


def test_sdk_version_is_1_2():
    assert tuple(int(x) for x in SDK_VERSION.split(".")[:2]) >= (1, 2)


def test_emit_from_thread_reaches_only_the_chosen_output():
    async def scenario():
        eng = EngineScheduler()
        later, out1, out2 = _Later("l"), _Sink("s1"), _Sink("s2")
        for n in (later, out1, out2):
            eng.add_node(n)
        eng.add_edge("l", "s1", 0)
        eng.add_edge("l", "s2", 1)
        eng.activate()
        eng.inject_message("l", NodeMessage(payload={"n": 7}))
        for _ in range(100):
            await asyncio.sleep(0.01)
            if out2.got:
                break
        await eng.stop()
        return out1.got, out2.got

    got1, got2 = asyncio.run(scenario())
    assert got1 == []
    assert got2 and got2[0]["later"] == 7 and "timestamp" in got2[0]


def test_emit_is_dropped_when_off_or_not_deployed():
    node = _Later("x")
    assert node.emit(NodeMessage()) is False            # not deployed

    async def scenario():
        eng = EngineScheduler()
        eng.add_node(node)
        assert node.emit(NodeMessage()) is False        # deployed, flow Off
        eng.activate()
        with pytest.raises(NodeUserError):
            node.emit("not a message")                  # same check as process()
        assert node.emit(NodeMessage()) is True
        await eng.stop()
        eng.remove_node("x")
        assert node.emit(NodeMessage()) is False        # removed

    asyncio.run(scenario())


def test_capture_emits_helper():
    node = _Later("c")
    sent = capture_emits(node)
    assert node.emit([NodeMessage(payload={"a": 1}), None]) is True
    assert sent[0][0].payload["a"] == 1 and sent[0][1] is None


# ------------------------------------------------------------------ profiles
@pytest.fixture
def profile_file(tmp_path, monkeypatch):
    path = tmp_path / "db" / "connections.json"
    monkeypatch.setenv(cp.ENV_OVERRIDE, str(path))
    return path


def _pg(name="line1_pg", password="s3cret ไทย"):
    return cp.ConnectionProfile(name=name, kind="postgres", host="10.0.0.5", port=5433, database="factory",
                                user="aitawan", password=password, options={"sslmode": "prefer"})


def test_profiles_round_trip_and_password_not_in_clear(profile_file):
    cp.save_profiles({"line1_pg": _pg()})
    text = profile_file.read_text(encoding="utf-8")
    assert "s3cret" not in text and "aitawan" in text
    assert ("dpapi:" in text) == (sys.platform == "win32")
    loaded = cp.get_profile("line1_pg", kind="postgres")
    assert loaded.password == "s3cret ไทย" and loaded.port == 5433 and loaded.database == "factory"
    assert cp.profile_names("postgres") == ["line1_pg"]
    assert cp.profile_names("mongodb") == []
    assert cp.load_profiles(decrypt=False)["line1_pg"].password == ""


def test_profile_errors_are_readable(profile_file):
    with pytest.raises(cp.ProfileError, match="No connection selected"):
        cp.get_profile("")
    with pytest.raises(cp.ProfileError, match="does not exist on this PC"):
        cp.get_profile("nope")
    with pytest.raises(cp.ProfileError, match="1-64 characters"):
        cp.save_profiles({"bad name": _pg("bad name")})
    profile_file.parent.mkdir(parents=True, exist_ok=True)
    profile_file.write_text("{broken", encoding="utf-8")
    assert cp.profile_names() == []                      # dropdowns never crash
    with pytest.raises(cp.ProfileError, match="invalid JSON"):
        cp.load_profiles()


def test_unreadable_password_explains_what_to_do(profile_file):
    cp.save_profiles({"p": _pg("p")})
    text = profile_file.read_text(encoding="utf-8")
    import json
    data = json.loads(text)
    data["profiles"]["p"]["password"] = "dpapi:AAAA" if sys.platform == "win32" else "b64:%%%"
    profile_file.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(cp.ProfileError, match="Enter the password again"):
        cp.get_profile("p")


def test_fingerprint_changes_with_connection_settings():
    a, b = _pg(), _pg()
    assert a.fingerprint() == b.fingerprint()
    b.password = "other"
    assert a.fingerprint() != b.fingerprint()
    assert "password" not in a.public_dict()


# ------------------------------------------------------------------ TestConnection command
def test_test_connection_command_uses_registered_tester(profile_file):
    from AiTawan.core.zmq_server import ZmqServer

    async def ask(profile):
        return await ZmqServer._test_connection(None, {"profile": profile})

    connections.register_tester("postgres", lambda p: f"Connected to {p.host}:{p.port} as {p.user}")
    resp = asyncio.run(ask(_pg().model_dump()))
    assert resp == {"status": "ok", "message": "Connected to 10.0.0.5:5433 as aitawan"}

    def failing(p):
        raise RuntimeError("password authentication failed")
    connections.register_tester("postgres", failing)
    resp = asyncio.run(ask(_pg().model_dump()))
    assert resp["status"] == "error" and "password authentication failed" in resp["error"]


def test_select_options_from_connections(profile_file):
    pytest.importorskip("PySide6")
    from AiTawan.ui.settings.settings_dialog import SettingsDialog

    cp.save_profiles({"a_pg": _pg("a_pg"), "b_pg": _pg("b_pg")})
    param = ParamSpec(name="connection", type="select", default="", options_from="connections:postgres")
    assert SettingsDialog.select_options(param, "") == ["", "a_pg", "b_pg"]
    assert SettingsDialog.select_options(param, "other_pc") == ["", "a_pg", "b_pg", "other_pc"]
    plain = ParamSpec(name="mode", type="select", options=["x", "y"], default="x")
    assert SettingsDialog.select_options(plain, "x") == ["x", "y"]
