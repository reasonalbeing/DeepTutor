"""Storage codec for ``messages.metadata_json`` (local patch P-045).

An assistant message stores a full ``model_turn`` snapshot (system prompt, tool
schemas, the whole context it was sent). Those snapshots compress extremely
well, so anything at or above ``MIN_BYTES`` is written as zstd + base85 behind
an ASCII marker. The payload is pure ASCII, so the column stays TEXT and old
rows (plain JSON) keep reading unchanged.

Deliberately *not* used for ``turn_events.metadata_json``: the trace preview
queries call ``json_extract`` on those rows in SQL, which a compressed blob
would defeat.
"""

from __future__ import annotations

import base64
import json
from typing import Any

PREFIX = "~zst1:"
MIN_BYTES = 4096

try:  # pragma: no cover - optional at runtime
    import zstandard as _zstd
except Exception:  # pragma: no cover - keeps the store usable without it
    _zstd = None


def _json_dumps(value: Any) -> str:
    # Mirrors the store's own dumps: a stray non-serializable object must
    # degrade to its repr rather than kill persistence of the whole turn.
    return json.dumps(value, ensure_ascii=False, default=str)


def encode(value: Any, *, compress: bool = True) -> str:
    payload = _json_dumps(value if value is not None else {})
    if not compress or _zstd is None or len(payload) < MIN_BYTES:
        return payload
    try:
        packed = _zstd.ZstdCompressor(level=3).compress(payload.encode("utf-8"))
    except Exception:  # pragma: no cover - fall back to plain JSON
        return payload
    return PREFIX + base64.b85encode(packed).decode("ascii")


def decode(value: Any, default: Any = None) -> Any:
    if value is None or value == "":
        return default
    if isinstance(value, memoryview):
        value = value.tobytes()
    if isinstance(value, (bytes, bytearray)):
        try:
            value = bytes(value).decode("utf-8")
        except UnicodeDecodeError:
            return default
    if not isinstance(value, str):
        return value
    if value.startswith(PREFIX):
        if _zstd is None:
            return default
        try:
            packed = base64.b85decode(value[len(PREFIX) :].encode("ascii"))
            return json.loads(_zstd.ZstdDecompressor().decompress(packed).decode("utf-8"))
        except Exception:
            return default
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return default


__all__ = ["PREFIX", "MIN_BYTES", "encode", "decode"]
