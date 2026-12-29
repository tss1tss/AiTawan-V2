"""The encrypted .aimodel container (no torch needed)."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("cryptography")

from aitawan_trainer.aimodel_format import MAGIC, AimodelError, pack, read_header, unpack  # noqa: E402


def _pkg():
    return pack({"task": "detect", "classes": ["a", "b"], "title": "ทดสอบ"},
                {"model.json": json.dumps({"x": 1}).encode(), "model.onnx": bytes(range(256)) * 50})


def test_roundtrip_and_readable_header():
    data = _pkg()
    assert data.startswith(MAGIC)
    head = read_header(data)
    assert head["task"] == "detect" and head["title"] == "ทดสอบ" and head["files"] == ["model.json", "model.onnx"]
    h, files = unpack(data)
    assert h == head and files["model.onnx"] == bytes(range(256)) * 50 and json.loads(files["model.json"]) == {"x": 1}
    assert bytes(range(256)) * 2 not in data                     # weights are not stored in clear


@pytest.mark.parametrize("where", ["header", "body", "truncate", "magic"])
def test_damage_is_detected(where):
    data = bytearray(_pkg())
    n = int.from_bytes(data[8:12], "little")
    if where == "header":                                      # change the task without touching the checksum
        h = json.loads(data[12:12 + n])
        h["task"] = "classify"
        hb = json.dumps(h, ensure_ascii=False, sort_keys=True).encode()
        data = MAGIC + len(hb).to_bytes(4, "little") + hb + data[12 + n:]
        code = "TAMPERED"
    elif where == "body":
        data[-40] ^= 1
        code = "CORRUPT"
    elif where == "truncate":
        data = data[:-100]
        code = "CORRUPT"
    else:
        data[0:8] = b"PK\x03\x04abcd"
        code = "NOT_AIMODEL"
    with pytest.raises(AimodelError) as e:
        unpack(bytes(data))
    assert e.value.code == code


def test_body_rehashed_after_edit_is_still_rejected():
    import hashlib

    data = bytearray(_pkg())
    n = int.from_bytes(data[8:12], "little")
    h = json.loads(data[12:12 + n])
    body = bytearray(data[12 + n:])
    body[30] ^= 0xFF
    h["payload_sha256"] = hashlib.sha256(bytes(body)).hexdigest()
    hb = json.dumps(h, ensure_ascii=False, sort_keys=True).encode()
    with pytest.raises(AimodelError) as e:
        unpack(MAGIC + len(hb).to_bytes(4, "little") + hb + bytes(body))
    assert e.value.code == "TAMPERED"


def test_payload_rules():
    with pytest.raises(ValueError):
        pack({}, {"model.onnx": b"x"})
    with pytest.raises(ValueError):
        pack({}, {"model.json": b"{}", "evil.py": b""})
