"""Store-level round trip for compressed message metadata (P-045).

The session store compresses large assistant snapshots; readers must get the
original dict back, while user rows stay plain JSON because
``client_submission_id`` is matched with ``json_extract`` in SQL.
"""

from __future__ import annotations

import json
import sqlite3

import pytest

from deeptutor.services.session.metadata_codec import PREFIX
from deeptutor.services.session.sqlite_store import SQLiteSessionStore

pytestmark = pytest.mark.asyncio


def _big_metadata(tag: str) -> dict:
    return {
        "model_turn": {
            "version": 2,
            "system": ("你是助教。请用中文回答。" * 400) + tag,
            "messages": [
                {"role": "user", "content": f"问题 {i} " + "内容" * 40} for i in range(60)
            ],
        },
        "provider_response_state": {"reasoning_content": "思考过程" * 500},
        "note": tag,
    }


async def test_large_assistant_metadata_is_compressed_and_restored(tmp_path) -> None:
    store = SQLiteSessionStore(tmp_path / "chat_history.db")
    session = await store.ensure_session(None)
    original = _big_metadata("assistant")
    raw_json = json.dumps(original, ensure_ascii=False)
    assert len(raw_json) >= 4096

    message_id = await store.add_message(
        session_id=session["id"],
        role="assistant",
        content="答案",
        metadata=original,
    )

    with sqlite3.connect(store.db_path) as conn:
        stored = conn.execute(
            "SELECT metadata_json FROM messages WHERE id = ?", (message_id,)
        ).fetchone()[0]
    assert stored.startswith(PREFIX)
    assert stored.isascii()
    assert len(stored) < len(raw_json) * 0.5

    messages = await store.get_messages(session["id"])
    restored = next(m for m in messages if m["id"] == message_id)
    assert restored["metadata"] == original


async def test_small_user_metadata_stays_plain_json(tmp_path) -> None:
    store = SQLiteSessionStore(tmp_path / "chat_history.db")
    session = await store.ensure_session(None)
    # Even a huge user payload must stay plain: it is queried with json_extract.
    big_user_meta = {"client_submission_id": "sub-1", "blob": "x" * 20_000}

    message_id = await store.add_message(
        session_id=session["id"],
        role="user",
        content="问题",
        metadata=big_user_meta,
    )

    with sqlite3.connect(store.db_path) as conn:
        row = conn.execute(
            "SELECT metadata_json, json_valid(metadata_json) FROM messages WHERE id = ?",
            (message_id,),
        ).fetchone()
    assert not row[0].startswith(PREFIX)
    assert row[1] == 1

    messages = await store.get_messages(session["id"])
    restored = next(m for m in messages if m["id"] == message_id)
    assert restored["metadata"] == big_user_meta


async def test_legacy_plain_json_assistant_row_still_reads(tmp_path) -> None:
    store = SQLiteSessionStore(tmp_path / "chat_history.db")
    session = await store.ensure_session(None)
    legacy = {"model_turn": {"version": 1, "system": "old"}, "legacy": True}
    with sqlite3.connect(store.db_path) as conn:
        cur = conn.execute(
            "INSERT INTO messages (session_id, role, content, metadata_json, created_at)"
            " VALUES (?, 'assistant', 'old answer', ?, 1000.0)",
            (session["id"], json.dumps(legacy, ensure_ascii=False)),
        )
        message_id = int(cur.lastrowid)
        conn.commit()

    messages = await store.get_messages(session["id"])
    restored = next(m for m in messages if m["id"] == message_id)
    assert restored["metadata"] == legacy
