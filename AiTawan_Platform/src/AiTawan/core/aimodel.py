"""``.aimodel``: one encrypted file that carries a model trained with AiTawan Trainer.

The same module exists in AiTawan Trainer (``aitawan_trainer/aimodel_format.py``); keep both copies identical
except for the module docstring. Format details are documented there and in docs/ai-model-nodes.md.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import struct
import zipfile

MAGIC = b"AIMODEL\x00"
FORMAT = "aitawan-aimodel/1"
KEY_ID = 1
_MASK = bytes.fromhex("5c3b0f9e2a6d47b18e01d3c47a9f6e25b3c80d17e94a26f05b1d8c73e2a49f60")
_KEYS = {1: bytes.fromhex("22acf73ddac9787902ee9506be608042a1c8fe9831e4b5603dc5094f61c1788f")}   # masked
PAYLOAD_FILES = ("model.json", "model.onnx", "model.ts")


class AimodelError(Exception):
    """``code``: NOT_AIMODEL, CORRUPT, TAMPERED, UNSUPPORTED, NO_CRYPTO."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _key(key_id: int) -> bytes:
    masked = _KEYS.get(key_id)
    if masked is None:
        raise AimodelError("UNSUPPORTED", f"model file uses key {key_id}, this program knows keys {sorted(_KEYS)} "
                                          "- update the program")
    return bytes(a ^ b for a, b in zip(masked, _MASK, strict=True))


def _aesgcm(key: bytes):
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM  # noqa: PLC0415
    except ImportError as exc:
        raise AimodelError("NO_CRYPTO", "the 'cryptography' package is not installed (pip install cryptography)") \
            from exc
    return AESGCM(key)


def pack(header: dict, files: dict[str, bytes]) -> bytes:
    """Build the bytes of a .aimodel. ``files`` keys must be in PAYLOAD_FILES; model.json is required."""
    unknown = set(files) - set(PAYLOAD_FILES)
    if unknown or "model.json" not in files:
        raise ValueError(f"payload must contain model.json and only {PAYLOAD_FILES}, got {sorted(files)}")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name in PAYLOAD_FILES:
            if name in files:
                z.writestr(name, files[name])
    nonce = os.urandom(12)
    head = dict(header)
    head.update({"format": FORMAT, "key_id": KEY_ID, "cipher": "AES-256-GCM", "files": sorted(files)})
    head.pop("payload_sha256", None)
    sealed = _aesgcm(_key(KEY_ID)).encrypt(nonce, buf.getvalue(), MAGIC + _aad_header(head))
    head["payload_sha256"] = hashlib.sha256(nonce + sealed).hexdigest()      # not authenticated: computed last
    head_bytes = json.dumps(head, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return MAGIC + struct.pack("<I", len(head_bytes)) + head_bytes + nonce + sealed


def _aad_header(head: dict) -> bytes:
    """The header as authenticated: everything except payload_sha256 (which is computed afterwards)."""
    h = {k: v for k, v in head.items() if k != "payload_sha256"}
    return json.dumps(h, ensure_ascii=False, sort_keys=True).encode("utf-8")


def read_header(data: bytes) -> dict:
    """The readable header (no key needed). Raises AimodelError."""
    if len(data) < 12 or data[:8] != MAGIC:
        raise AimodelError("NOT_AIMODEL", "not an .aimodel file")
    (n,) = struct.unpack("<I", data[8:12])
    if n <= 0 or 12 + n > len(data):
        raise AimodelError("CORRUPT", "the file is truncated or damaged (header)")
    try:
        head = json.loads(data[12:12 + n].decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise AimodelError("CORRUPT", "the file is damaged (header is not readable)") from None
    if not isinstance(head, dict) or head.get("format") != FORMAT:
        fmt = head.get("format") if isinstance(head, dict) else "?"
        raise AimodelError("UNSUPPORTED", f"unsupported model format {fmt} - update the program")
    return head


def unpack(data: bytes) -> tuple[dict, dict[str, bytes]]:
    """(header, {file name: bytes}). Raises AimodelError: NOT_AIMODEL / CORRUPT / TAMPERED / UNSUPPORTED."""
    head = read_header(data)
    (n,) = struct.unpack("<I", data[8:12])
    body = data[12 + n:]
    if len(body) < 12 + 16:
        raise AimodelError("CORRUPT", "the file is truncated or damaged (no model data)")
    if hashlib.sha256(body).hexdigest() != head.get("payload_sha256"):
        raise AimodelError("CORRUPT", "the file is damaged or incomplete (checksum mismatch) - copy it again")
    try:
        key = _key(int(head.get("key_id", 0)))
    except (TypeError, ValueError):
        raise AimodelError("CORRUPT", "the file is damaged (key id)") from None
    try:
        from cryptography.exceptions import InvalidTag  # noqa: PLC0415
    except ImportError as exc:
        raise AimodelError("NO_CRYPTO", "the 'cryptography' package is not installed (pip install cryptography)") \
            from exc
    try:
        plain = _aesgcm(key).decrypt(body[:12], body[12:], MAGIC + _aad_header(head))
    except InvalidTag:
        raise AimodelError("TAMPERED", "the model file was modified or was not created by AiTawan Trainer") from None
    try:
        with zipfile.ZipFile(io.BytesIO(plain)) as z:
            files = {name: z.read(name) for name in z.namelist() if name in PAYLOAD_FILES}
    except zipfile.BadZipFile:
        raise AimodelError("CORRUPT", "the model data is damaged") from None
    if "model.json" not in files:
        raise AimodelError("CORRUPT", "the model file has no model.json")
    return head, files
