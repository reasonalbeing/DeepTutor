"""P-046: content-addressed ``model_turn.system`` / ``.tools`` blobs.

Synchronous tests only: the store's public API is async, but every code path
under test here is a ``*_sync`` method, so no event loop is needed.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from deeptutor.services.session.sqlite_store import SQLiteSessionStore


def _system_prompt() -> str:
    # Realistic-ish prompt: long, and richly varied — unlike a single sentence
    # repeated N times, zstd cannot collapse this to a few hundred bytes, which
    # is exactly why per-row storage of it is expensive.
    lines = [
        f"Rule {index}: when the learner asks about topic_{index % 97}, answer with "
        f"definition_{index * 7 % 211} and cite source_{index * 13 % 307}."
        for index in range(120)
    ]
    return "\n".join(lines)


def _tools() -> list[dict[str, object]]:
    return [
        {
            "type": "function",
            "function": {
                "name": f"tool_{index}",
                "description": (
                    f"Tool number {index} performs action_{index * 11 % 401} on "
                    f"entity_{index * 17 % 503}."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": f"Look up identifier_{index * 19 % 601}",
                        },
                        "limit": {
                            "type": "integer",
                            "description": f"Return at most {index % 20 + 1} rows",
                        },
                    },
                    "required": ["query"],
                },
            },
        }
        for index in range(40)
    ]


def _model_turn(turn_index: int, system: str, tools: list[dict[str, object]]) -> dict:
    return {
        "version": 1,
        "route": "chat",
        "request_fingerprint": f"fingerprint-{turn_index}",
        "system": system,
        "tools": tools,
        "messages": [{"role": "user", "content": f"question {turn_index}"}],
    }


def _make_store(tmp_path: Path) -> SQLiteSessionStore:
    return SQLiteSessionStore(tmp_path / "chat_history.db")


def _stored_metadata_json(store: SQLiteSessionStore, message_id: int) -> str:
    with store._connect() as conn:
        row = conn.execute(
            "SELECT metadata_json FROM messages WHERE id = ?", (message_id,)
        ).fetchone()
    return str(row["metadata_json"])


def test_assistant_model_turn_payloads_are_deduplicated(tmp_path: Path) -> None:
    from deeptutor.services.session.metadata_codec import encode as encode_metadata

    store = _make_store(tmp_path)
    session_id = store._create_session_sync("dedup")["id"]
    system = _system_prompt()
    tools = _tools()

    message_ids: list[int] = []
    baseline_lengths: list[int] = []
    for index in range(3):
        metadata = {"model_turn": _model_turn(index, system, tools)}
        baseline_lengths.append(len(encode_metadata(metadata, compress=True)))
        message_ids.append(
            store._add_message_sync(
                session_id,
                "assistant",
                f"answer {index}",
                metadata=metadata,
            )
        )

    with store._connect() as conn:
        blob_count = conn.execute("SELECT COUNT(*) FROM message_metadata_blobs").fetchone()[0]
    # One row for ``system`` and one for ``tools`` — shared by all three messages.
    assert blob_count == 2

    for message_id, baseline in zip(message_ids, baseline_lengths):
        stored = _stored_metadata_json(store, message_id)
        # Only the ref digests remain in the row — the 20 KB prompt and tool
        # schemas live once in ``message_metadata_blobs``.
        assert len(stored) < baseline / 2
        assert "system_ref" in stored
        assert "tools_ref" in stored
        assert "cite source_" not in stored


def test_reads_restore_model_turn_exactly_and_hide_refs(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    session_id = store._create_session_sync("roundtrip")["id"]
    system = _system_prompt()
    tools = _tools()

    for index in range(2):
        store._add_message_sync(
            session_id,
            "assistant",
            f"answer {index}",
            metadata={"model_turn": _model_turn(index, system, tools)},
        )

    for messages in (
        store._get_messages_sync(session_id),
        store._get_messages_for_context_sync(session_id),
    ):
        assert len(messages) == 2
        for index, message in enumerate(messages):
            model_turn = message["metadata"]["model_turn"]
            assert model_turn["system"] == system
            assert model_turn["tools"] == tools
            assert model_turn["messages"] == [{"role": "user", "content": f"question {index}"}]
            assert model_turn["route"] == "chat"
            assert model_turn["request_fingerprint"] == f"fingerprint-{index}"
            assert "system_ref" not in model_turn
            assert "tools_ref" not in model_turn
            assert "system" in model_turn
            assert "tools" in model_turn

    # ``conn=None`` (the lazy path) must resolve just as well.
    with store._connect() as conn:
        row = conn.execute(
            "SELECT id, session_id, role, content, capability, events_json, "
            "attachments_json, metadata_json, created_at, parent_message_id "
            "FROM messages ORDER BY id ASC LIMIT 1"
        ).fetchone()
        lazily = store._serialize_message(row)
    assert lazily["metadata"]["model_turn"]["system"] == system
    assert lazily["metadata"]["model_turn"]["tools"] == tools
    assert "system_ref" not in lazily["metadata"]["model_turn"]


def test_message_without_model_turn_is_untouched(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    session_id = store._create_session_sync("plain")["id"]

    user_id = store._add_message_sync(
        session_id,
        "user",
        "hello",
        metadata={"client_submission_id": "abc", "attachments": []},
    )
    assistant_id = store._add_message_sync(
        session_id,
        "assistant",
        "hi",
        metadata={"usage": {"total_tokens": 12}},
    )

    messages = store._get_messages_sync(session_id)
    by_id = {message["id"]: message for message in messages}
    assert by_id[user_id]["metadata"] == {"client_submission_id": "abc", "attachments": []}
    assert by_id[assistant_id]["metadata"] == {"usage": {"total_tokens": 12}}

    with store._connect() as conn:
        blob_count = conn.execute("SELECT COUNT(*) FROM message_metadata_blobs").fetchone()[0]
    assert blob_count == 0


def test_legacy_plain_json_metadata_still_reads(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    session_id = store._create_session_sync("legacy")["id"]

    legacy_metadata = {
        "model_turn": {
            "version": 1,
            "route": "chat",
            "system": "legacy system prompt",
            "tools": [{"name": "legacy_tool"}],
            "messages": [{"role": "user", "content": "old"}],
        }
    }
    with sqlite3.connect(store.db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO messages (
                session_id, role, content, capability, events_json,
                attachments_json, metadata_json, created_at, parent_message_id
            ) VALUES (?, 'assistant', 'legacy answer', '', '[]', '[]', ?, ?, NULL)
            """,
            (session_id, json.dumps(legacy_metadata), 1.0),
        )
        legacy_id = int(cursor.lastrowid)
        conn.commit()

    messages = store._get_messages_sync(session_id)
    legacy = next(message for message in messages if message["id"] == legacy_id)
    assert legacy["metadata"] == legacy_metadata

    context = store._get_messages_for_context_sync(session_id)
    assert context[0]["metadata"] == legacy_metadata
