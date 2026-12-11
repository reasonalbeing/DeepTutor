"""Token-delta coalescing before persistence (local patch P-044).

A long answer used to write one ``turn_events`` row per streamed token. Those
rows carried an identical ~366-byte metadata shell, so ~90% of the table was
packaging. The runtime now merges consecutive thinking/content deltas *before*
a seq is assigned; readers (replay, ``resume_turn{afterSeq}``, the settled
transcript) must see exactly the same text.
"""

from __future__ import annotations

import pytest

from deeptutor.core.stream import StreamEvent, StreamEventType
from deeptutor.services.session.sqlite_store import SQLiteSessionStore
from deeptutor.services.session.turn_runtime import TurnRuntimeManager, _TurnExecution
from deeptutor.services.session.turns import lifecycle as lifecycle_module

pytestmark = pytest.mark.asyncio


async def _new_execution(tmp_path):
    store = SQLiteSessionStore(tmp_path / "chat_history.db")
    runtime = TurnRuntimeManager(store)
    session = await store.ensure_session(None)
    turn = await store.create_turn(session["id"], capability="chat")
    execution = _TurnExecution(
        turn_id=turn["id"],
        session_id=session["id"],
        capability="chat",
        payload={},
    )
    return store, runtime, execution


async def _stop_background_flush(execution: _TurnExecution) -> None:
    task = execution.flush_task
    if task is not None and not task.done():
        task.cancel()
        with pytest.raises(BaseException):
            await task


def _delta(text: str, *, call_id: str = "call-1", kind: str = "agent_loop_round") -> StreamEvent:
    return StreamEvent(
        type=StreamEventType.CONTENT,
        source="chat",
        stage="responding",
        content=text,
        metadata={"call_id": call_id, "call_kind": kind},
    )


async def test_token_deltas_persist_as_few_rows_and_keep_every_character(tmp_path) -> None:
    store, runtime, execution = await _new_execution(tmp_path)
    chunks = [f"t{i} " for i in range(2000)]

    for chunk in chunks:
        await runtime._publish_live_event(execution, _delta(chunk))
    await runtime._flush_buffered_events(execution)
    await _stop_background_flush(execution)

    persisted = await store.get_turn_events(execution.turn_id)
    # Coalescing must cut rows by an order of magnitude, never lose text...
    assert len(persisted) < 20
    assert "".join(event["content"] for event in persisted) == "".join(chunks)
    # ...and keep the seq space strictly monotonic.
    seqs = [event["seq"] for event in persisted]
    assert seqs == sorted(seqs)
    assert len(seqs) == len(set(seqs))
    assert all(event["type"] == "content" for event in persisted)


async def test_resume_after_seq_replays_exactly_the_missing_suffix(tmp_path) -> None:
    store, runtime, execution = await _new_execution(tmp_path)
    chunks = [f"w{i} " for i in range(1200)]
    for chunk in chunks:
        await runtime._publish_live_event(execution, _delta(chunk))
    await runtime._flush_buffered_events(execution)
    await _stop_background_flush(execution)

    persisted = await store.get_turn_events(execution.turn_id)
    assert len(persisted) >= 3  # otherwise the resume assertion is trivial

    # A tablet that already rendered up to ``mid`` must receive the rest once,
    # with no overlap and no hole.
    mid = persisted[len(persisted) // 2]["seq"]
    rendered = "".join(event["content"] for event in persisted if event["seq"] <= mid)
    resumed = await store.get_turn_events(execution.turn_id, after_seq=mid)
    assert rendered + "".join(event["content"] for event in resumed) == "".join(chunks)
    assert all(event["seq"] > mid for event in resumed)


async def test_segment_breaks_when_call_identity_changes(tmp_path) -> None:
    store, runtime, execution = await _new_execution(tmp_path)

    for i in range(50):
        await runtime._publish_live_event(execution, _delta(f"a{i} ", call_id="call-a"))
    for i in range(50):
        await runtime._publish_live_event(execution, _delta(f"b{i} ", call_id="call-b"))
    await runtime._flush_buffered_events(execution)
    await _stop_background_flush(execution)

    persisted = await store.get_turn_events(execution.turn_id)
    assert [event["metadata"].get("call_id") for event in persisted] == ["call-a", "call-b"]
    assert persisted[0]["content"] == "".join(f"a{i} " for i in range(50))
    assert persisted[1]["content"] == "".join(f"b{i} " for i in range(50))


async def test_non_delta_event_flushes_the_pending_segment_in_order(tmp_path) -> None:
    store, runtime, execution = await _new_execution(tmp_path)

    await runtime._publish_live_event(execution, _delta("before-1 "))
    await runtime._publish_live_event(execution, _delta("before-2 "))
    await runtime._publish_live_event(
        execution,
        StreamEvent(
            type=StreamEventType.TOOL_CALL,
            source="chat",
            stage="responding",
            content="rag",
            metadata={"call_id": "tool-1"},
        ),
    )
    await runtime._publish_live_event(execution, _delta("after-1 "))
    await runtime._flush_buffered_events(execution)
    await _stop_background_flush(execution)

    persisted = await store.get_turn_events(execution.turn_id)
    assert [event["type"] for event in persisted] == ["content", "tool_call", "content"]
    assert persisted[0]["content"] == "before-1 before-2 "
    assert persisted[2]["content"] == "after-1 "


async def test_done_flushes_the_pending_segment(tmp_path) -> None:
    store, runtime, execution = await _new_execution(tmp_path)

    await runtime._publish_live_event(execution, _delta("tail-1 "))
    await runtime._publish_live_event(execution, _delta("tail-2 "))
    await runtime._publish_live_event(
        execution,
        StreamEvent(type=StreamEventType.DONE, source="chat", metadata={}),
    )
    await _stop_background_flush(execution)

    persisted = await store.get_turn_events(execution.turn_id)
    assert [event["type"] for event in persisted] == ["content", "done"]
    assert persisted[0]["content"] == "tail-1 tail-2 "


async def test_coalescing_can_be_disabled_with_the_env_switch(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(lifecycle_module, "_DELTA_COALESCE_ENABLED", False)
    store, runtime, execution = await _new_execution(tmp_path)

    for i in range(10):
        await runtime._publish_live_event(execution, _delta(f"x{i} "))
    await runtime._flush_buffered_events(execution)
    await _stop_background_flush(execution)

    persisted = await store.get_turn_events(execution.turn_id)
    assert [event["content"] for event in persisted] == [f"x{i} " for i in range(10)]
