"""A repeated lesson packet must not move the request prefix it already sits in.

Every model request in a mastery turn re-delivers the current source packet.
Removing it and appending it again on every round changes the bytes of every
later message, so the next request can no longer reuse what the previous one
sent. These tests pin the placement contract: identical bytes stay where they
are, real changes are replaced at the tail, and the archive boundary only moves
when a packet that belonged to saved history is actually removed.
"""

from copy import deepcopy
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from deeptutor.capabilities.mastery.pipeline import MasteryLoopPipeline
from deeptutor.learning import lesson_evidence, policy, storage


def packet(label):
    return "VERIFIED ACTIVE LESSON SOURCE PACKET\n" + json.dumps(
        {"id": label, "coverage": {"missing": ""}}, ensure_ascii=False
    )


def markers(messages):
    return [index for index, message in enumerate(messages) if message.get("_lesson_packet")]


def contents(messages):
    return [message["content"] for message in messages]


@pytest.fixture
def mastery(monkeypatch):
    progress = SimpleNamespace(book_id="path", modules=[object()], lesson_evidence={})
    store = SimpleNamespace(
        load=Mock(return_value=progress),
        get_topic=Mock(return_value=SimpleNamespace(metadata=None)),
    )
    evidence = {"evidence": {"id": "packet-one", "sources": []}}
    monkeypatch.setattr(storage, "LearningStore", lambda: store)
    monkeypatch.setattr(
        policy, "next_objective", lambda _: SimpleNamespace(knowledge_point_id="kp")
    )
    monkeypatch.setattr(lesson_evidence, "selected_scope", lambda *args: {"selected": ["b.pdf"]})
    monkeypatch.setattr(
        lesson_evidence, "cached_lesson", lambda *args, **kwargs: evidence["evidence"]
    )
    monkeypatch.setattr(lesson_evidence, "lesson_context", lambda item: packet(item["id"]))
    monkeypatch.setattr(
        lesson_evidence, "image_message", lambda sources: {"role": "user", "content": "pixels"}
    )
    pipeline = MasteryLoopPipeline.__new__(MasteryLoopPipeline)
    pipeline.llm_config = None
    pipeline._lesson_pixels = None
    pipeline._model_turn_start = 0
    return SimpleNamespace(
        pipeline=pipeline,
        evidence=evidence,
        context=SimpleNamespace(metadata={"mastery_path_id": "path"}),
    )


@pytest.mark.asyncio
async def test_identical_packet_keeps_its_position_between_rounds(mastery):
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "Teach this objective"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call"}]},
        {"role": "tool", "tool_call_id": "call", "content": "tool result"},
    ]
    mastery.pipeline._model_turn_start = 1
    metadata_before = deepcopy(mastery.context.metadata)
    first = await mastery.pipeline.prepare_model_request(
        mastery.context, SimpleNamespace(), messages
    )
    delivered = markers(messages)
    first_request = deepcopy(messages)

    messages.extend(
        [
            {"role": "assistant", "content": "", "tool_calls": [{"id": "call2"}]},
            {"role": "tool", "tool_call_id": "call2", "content": "second result"},
        ]
    )
    second = await mastery.pipeline.prepare_model_request(
        mastery.context, SimpleNamespace(), messages
    )

    assert len(delivered) == 1
    assert markers(messages) == delivered
    # Everything the earlier request sent is still a byte-identical prefix.
    for sent, current in zip(first_request, messages):
        assert json.dumps(sent, sort_keys=True) == json.dumps(current, sort_keys=True)
    assert messages[1]["content"] == "Teach this objective"
    assert first and second and first[0]["content"] == second[0]["content"] == "pixels"
    assert mastery.pipeline._model_turn_start == 1
    # Packet delivery reads the request's state and never rewrites it.
    assert mastery.context.metadata == metadata_before


@pytest.mark.asyncio
async def test_changed_packet_replaces_instead_of_stacking(mastery):
    messages = [
        {"role": "user", "content": "Continue"},
        {"role": "assistant", "content": "Earlier explanation"},
    ]
    mastery.pipeline._model_turn_start = 1
    await mastery.pipeline.prepare_model_request(mastery.context, SimpleNamespace(), messages)

    mastery.evidence["evidence"] = {"id": "packet-two", "sources": []}
    await mastery.pipeline.prepare_model_request(mastery.context, SimpleNamespace(), messages)

    assert markers(messages) == [len(messages) - 1]
    assert "packet-two" in messages[-1]["content"]
    assert packet("packet-one") not in contents(messages)


@pytest.mark.asyncio
async def test_historical_identical_packet_stays_put_and_keeps_the_boundary(mastery):
    messages = [
        {"role": "user", "content": "Earlier question"},
        {"role": "user", "content": packet("packet-one"), "_lesson_packet": True},
        {"role": "assistant", "content": "Earlier answer"},
        {"role": "user", "content": "New question"},
    ]
    mastery.pipeline._model_turn_start = 3

    await mastery.pipeline.prepare_model_request(mastery.context, SimpleNamespace(), messages)

    assert markers(messages) == [1]
    assert mastery.pipeline._model_turn_start == 3
    assert messages[3]["content"] == "New question"


@pytest.mark.asyncio
async def test_changed_historical_packet_moves_boundary_and_lands_at_the_tail(mastery):
    messages = [
        {"role": "user", "content": "Earlier question"},
        {"role": "user", "content": packet("packet-one"), "_lesson_packet": True},
        {"role": "assistant", "content": "Earlier answer"},
        {"role": "user", "content": "New question"},
    ]
    mastery.pipeline._model_turn_start = 3
    mastery.evidence["evidence"] = {"id": "packet-two", "sources": []}

    await mastery.pipeline.prepare_model_request(mastery.context, SimpleNamespace(), messages)

    assert markers(messages) == [len(messages) - 1]
    assert mastery.pipeline._model_turn_start == 2
    assert contents(messages).count("New question") == 1


@pytest.mark.asyncio
async def test_diagnostic_packet_is_not_reappended_each_round(mastery):
    mastery.evidence["evidence"] = None
    messages = [{"role": "user", "content": "Teach anyway"}]
    mastery.pipeline._model_turn_start = 1
    await mastery.pipeline.prepare_model_request(mastery.context, SimpleNamespace(), messages)
    delivered = markers(messages)
    notice = messages[delivered[0]]["content"]

    messages.append({"role": "assistant", "content": "", "tool_calls": [{"id": "next"}]})
    await mastery.pipeline.prepare_model_request(mastery.context, SimpleNamespace(), messages)

    assert markers(messages) == delivered
    assert messages[delivered[0]]["content"] == notice
    assert messages[0]["content"] == "Teach anyway"


@pytest.mark.asyncio
async def test_changed_diagnostic_replaces_the_previous_notice(mastery, monkeypatch):
    mastery.evidence["evidence"] = None
    messages = [{"role": "user", "content": "Teach anyway"}]
    mastery.pipeline._model_turn_start = 1
    await mastery.pipeline.prepare_model_request(mastery.context, SimpleNamespace(), messages)
    first = messages[markers(messages)[0]]["content"]

    monkeypatch.setattr(
        policy, "next_objective", lambda _: SimpleNamespace(knowledge_point_id="other")
    )
    await mastery.pipeline.prepare_model_request(mastery.context, SimpleNamespace(), messages)

    assert markers(messages) == [len(messages) - 1]
    assert messages[-1]["content"] != first
    assert '"knowledge_point_id": "other"' in messages[-1]["content"]


@pytest.mark.asyncio
async def test_duplicate_packets_collapse_to_the_tail(mastery):
    messages = [
        {"role": "user", "content": "Earlier question"},
        {"role": "user", "content": packet("packet-one"), "_lesson_packet": True},
        {"role": "user", "content": "Middle question"},
        {"role": "user", "content": packet("packet-one"), "_lesson_packet": True},
    ]
    mastery.pipeline._model_turn_start = 3

    await mastery.pipeline.prepare_model_request(mastery.context, SimpleNamespace(), messages)

    assert markers(messages) == [len(messages) - 1]
    assert mastery.pipeline._model_turn_start == 2
    assert messages[1]["content"] == "Middle question"
    assert contents(messages).count(packet("packet-one")) == 1


@pytest.mark.asyncio
async def test_text_only_route_still_drops_a_stale_packet(mastery, monkeypatch):
    messages = [
        {"role": "user", "content": "Text-only subject"},
        {"role": "user", "content": packet("packet-one"), "_lesson_packet": True},
    ]
    mastery.pipeline._model_turn_start = 1
    monkeypatch.setattr(lesson_evidence, "selected_scope", lambda *args: {})

    assert (
        await mastery.pipeline.prepare_model_request(mastery.context, SimpleNamespace(), messages)
        == []
    )

    assert markers(messages) == []
    assert mastery.pipeline._model_turn_start == 1
    assert messages[0]["content"] == "Text-only subject"
