"""Tests for the ``messages.metadata_json`` storage codec (P-045).

Covers the round-trip through the zstd+base85 marker format, the plain-JSON
paths (small payloads, ``compress=False``, no ``zstandard``), legacy rows and
corrupt payloads.
"""

import json

import pytest

from deeptutor.services.session import metadata_codec as metadata_codec_module
from deeptutor.services.session.metadata_codec import (
    MIN_BYTES,
    PREFIX,
    decode,
    encode,
)


def _large_metadata() -> dict:
    """A ``model_turn``-shaped snapshot well above ``MIN_BYTES``.

    Mirrors the real payload: a long system prompt, nested tool schemas, plus
    Chinese text, quotes and newlines. The repeated tool schemas keep it
    realistic and highly compressible, like an actual captured turn.
    """
    system_prompt = (
        "你是一位耐心的 DeepTutor 导师。请用中文解释「导数」的几何意义。\n"
        "回答时必须保留引号：双引号 \"与单引号 '都不能被转义丢失。\n"
        "如果学生追问，请给出一个具体例子，并说明每一步的理由。\n"
    ) * 40
    tool_schema = {
        "type": "function",
        "function": {
            "name": "rag_search",
            "description": "在学生的知识库中检索相关段落，返回带出处的片段。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索关键词，例如「极限 定义」"},
                    "top_k": {"type": "integer", "default": 5},
                },
                "required": ["query"],
            },
        },
    }
    return {
        "model": "step-5-preview",
        "role": "assistant",
        "model_turn": {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "请解释导数的几何意义，并给出一个例子。"},
            ],
            "tools": [dict(tool_schema, index=i) for i in range(12)],
            "options": {"temperature": 0.2, "max_tokens": 4096, "stream": True},
            "notes": ["第一层", ["第二层", {"第三层": ["中文", '引号"', "换行\n"]}]],
        },
    }


def test_roundtrip_large_payload_compresses_to_ascii_marker():
    metadata = _large_metadata()
    plain = encode(metadata, compress=False)

    # Precondition: the payload is actually over the compression threshold.
    assert len(plain) > MIN_BYTES

    encoded = encode(metadata)

    assert encoded.startswith(PREFIX)
    assert encoded.isascii()
    assert decode(encoded) == metadata

    # Deep comparison of the decoded object too, not just the top level dict.
    decoded = decode(encoded)
    assert json.dumps(decoded, ensure_ascii=False, sort_keys=True) == json.dumps(
        metadata, ensure_ascii=False, sort_keys=True
    )

    assert len(encoded) < len(plain) * 0.6


def test_small_payload_stays_plain_json():
    metadata = {"role": "assistant", "content": "小对象", "nested": {"items": [1, 2, 3]}}

    encoded = encode(metadata)

    assert len(encode(metadata, compress=False)) < MIN_BYTES
    assert not encoded.startswith(PREFIX)
    assert encoded.startswith("{")
    assert json.loads(encoded) == metadata
    assert decode(encoded) == metadata


def test_compress_false_keeps_plain_json_for_large_payload():
    metadata = _large_metadata()

    encoded = encode(metadata, compress=False)

    assert len(encoded) > MIN_BYTES
    assert not encoded.startswith(PREFIX)
    assert encoded.startswith("{")
    assert json.loads(encoded) == metadata
    assert decode(encoded) == metadata


def test_decode_legacy_plain_json_and_empty_values():
    legacy = '{"role": "assistant", "content": "旧数据\\n第二行", "model": "glm-test"}'
    assert decode(legacy) == {
        "role": "assistant",
        "content": "旧数据\n第二行",
        "model": "glm-test",
    }

    sentinel = object()
    assert decode("", sentinel) is sentinel
    assert decode(None, sentinel) is sentinel


def test_decode_corrupt_prefixed_payload_returns_default():
    sentinel = object()

    assert decode(PREFIX + "garbage", sentinel) is sentinel
    # Valid base85 that is not a zstd frame must also degrade, not raise.
    assert decode(PREFIX + "AAAA", sentinel) is sentinel


def test_decode_accepts_ascii_bytes():
    metadata = _large_metadata()
    encoded = encode(metadata)

    assert decode(encoded.encode("ascii")) == metadata
    assert decode(bytearray(encoded.encode("ascii"))) == metadata


def test_encode_falls_back_to_plain_json_without_zstandard(monkeypatch):
    metadata = _large_metadata()
    compressed = encode(metadata)
    assert compressed.startswith(PREFIX)

    monkeypatch.setattr(metadata_codec_module, "_zstd", None)

    encoded = encode(metadata, compress=True)

    assert not encoded.startswith(PREFIX)
    assert encoded.startswith("{")
    assert json.loads(encoded) == metadata
    assert decode(encoded) == metadata
