"""P-058 请求接线：模拟模型，不访问真实教材、配置或模型。"""

import json

import pytest

from deeptutor.agents.chat.agentic_pipeline import AgenticChatPipeline
from deeptutor.capabilities.mastery.pipeline import MasteryLoopPipeline
from deeptutor.core.context import UnifiedContext
from deeptutor.core.tool_protocol import ToolResult
from tests.agents.chat.test_agent_loop import (
    _Registry,
    _ScriptedChatClient,
    _isolated_runtime,
    _llm_chunk,
    _run,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("review", [False, True])
async def test_projection_preserves_raw_results_and_completion_diagnostics(monkeypatch, review):
    body = json.dumps({"evidence": "unique evidence " * 200})

    class Registry(_Registry):
        def get(self, name):
            return None

        async def execute(self, name, **kwargs):
            self.executed.append({"name": name, "kwargs": kwargs})
            return ToolResult(content=body, success=True)

    cache = {
        "wire_api": "responses",
        "explicit_cache_options_sent": False,
        "reason": "no_durable_breakpoint",
    }
    client = _ScriptedChatClient(
        [
            [
                _llm_chunk(
                    tool_calls=[{"id": "a", "name": "web_search", "arguments": '{"query":"one"}'}],
                    finish_reason="tool_calls",
                )
            ],
            [
                _llm_chunk(
                    tool_calls=[{"id": "b", "name": "web_search", "arguments": '{"query":"two"}'}],
                    finish_reason="tool_calls",
                )
            ],
            [
                _llm_chunk(
                    content="Answer",
                    finish_reason="stop",
                    provider_specific_fields={"prompt_cache_diagnostics": cache},
                    usage={
                        "prompt_tokens": 1000,
                        "completion_tokens": 10,
                        "prompt_tokens_details": {"cached_tokens": 700},
                    },
                )
            ],
        ]
    )
    pipeline = (MasteryLoopPipeline if review else AgenticChatPipeline)(language="en")
    pipeline.registry = Registry()
    monkeypatch.setattr(pipeline, "_compose_enabled_tools", lambda _: ["web_search"])
    monkeypatch.setattr(pipeline, "_build_openai_client", lambda: client)
    context = UnifiedContext(
        session_id="s",
        user_message="Search",
        active_capability="mastery_path" if review else None,
        metadata={"mastery_mode": review, "mastery_session_mode": "review", "mastery_path_id": ""},
    )
    events = await _run(pipeline, context)
    sent = [m for m in client.calls[-1]["messages"] if m["role"] == "tool"]
    assert sent[0]["content"] == body
    assert json.loads(sent[1]["content"])["$same_tool_result"]["tool_call_id"] == "a"
    raw = [m for m in context.runtime.model_turn["messages"] if m["role"] == "tool"]
    assert [m["content"] for m in raw] == [body, body]
    completed = [
        e.metadata
        for e in events
        if e.metadata.get("call_state") == "complete" and "request_profile" in e.metadata
    ]
    assert completed[-1]["cache_read_input_tokens"] == 700
    assert completed[-1]["prompt_cache_diagnostics"] == cache
    assert completed[-1]["request_profile"]["mode"] == ("review" if review else "chat")
    assert completed[-1]["tool_result_projection"]["duplicate_results_omitted"] == 1
    assert body not in str(completed[-1]["request_profile"])
    assert not any(
        "request_profile" in e.metadata
        for e in events
        if e.metadata.get("trace_kind") == "llm_chunk"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("review", [False, True])
async def test_guard_runs_before_reference_generation(monkeypatch, review):
    """The real request path guards first, so a snipped anchor is never referenced.

    Two identical long tool results land in one request. The window guard
    replaces the oldest with its snip marker; the projector that runs next must
    see that marker, keep the later result complete and emit no reference — a
    reference to a body the model can no longer read would dangle.
    """
    from deeptutor.agents.loop import agent_loop as agent_loop_mod
    from deeptutor.agents.loop.tool_result_projection import project_tool_results_for_model

    body = "complete evidence " * 100

    class Registry(_Registry):
        def get(self, name):
            return None

        async def execute(self, name, **kwargs):
            self.executed.append({"name": name, "kwargs": kwargs})
            return ToolResult(content=body, success=True)

    client = _ScriptedChatClient(
        [
            [
                _llm_chunk(
                    tool_calls=[{"id": "a", "name": "web_search", "arguments": '{"query":"one"}'}],
                    finish_reason="tool_calls",
                )
            ],
            [
                _llm_chunk(
                    tool_calls=[{"id": "b", "name": "web_search", "arguments": '{"query":"two"}'}],
                    finish_reason="tool_calls",
                )
            ],
            [_llm_chunk(content="Answer", finish_reason="stop")],
        ]
    )
    pipeline = (MasteryLoopPipeline if review else AgenticChatPipeline)(language="en")
    pipeline.registry = Registry()
    monkeypatch.setattr(pipeline, "_compose_enabled_tools", lambda _: ["web_search"])
    monkeypatch.setattr(pipeline, "_build_openai_client", lambda: client)

    order = []
    guard_saw = []
    projection_saw = []
    marker = pipeline._tool_result_snip_marker()

    async def recording_guard(messages, stream, **kwargs):
        tool_messages = [m for m in messages if m.get("role") == "tool"]
        order.append("guard")
        guard_saw.append([m.get("content") for m in tool_messages])
        if len(tool_messages) > 1:
            # Emulate the window-pressure branch: the oldest result goes first.
            tool_messages[0]["content"] = marker

    def recording_projection(messages):
        order.append("project")
        projection_saw.append([m.get("content") for m in messages if m.get("role") == "tool"])
        return project_tool_results_for_model(messages)

    monkeypatch.setattr(pipeline, "_guard_context_window", recording_guard)
    monkeypatch.setattr(agent_loop_mod, "project_tool_results_for_model", recording_projection)

    context = UnifiedContext(
        session_id="s",
        user_message="Search",
        active_capability="mastery_path" if review else None,
        metadata={
            "mastery_mode": review,
            "mastery_session_mode": "review",
            "mastery_path_id": "",
        },
    )
    events = await _run(pipeline, context)

    # Every real request runs the guard and then the projector, in that order.
    assert order == ["guard", "project"] * client.call_count
    # The guard is handed both complete bodies; snipping is its own action.
    assert guard_saw[-1] == [body, body]
    # The projector runs after the snip and sees the marker instead of the anchor.
    assert projection_saw[-1] == [marker, body]

    sent = [m for m in client.calls[-1]["messages"] if m["role"] == "tool"]
    assert [m["content"] for m in sent] == [marker, body]
    # The later result keeps its complete body; nothing points at the snipped one.
    assert sent[-1]["content"] == body
    assert not any("$same_tool_result" in str(m.get("content")) for m in sent)

    # Snipping is request-local: the durable model turn still holds both raw results.
    raw = [m for m in context.runtime.model_turn["messages"] if m["role"] == "tool"]
    assert [m["content"] for m in raw] == [body, body]

    completed = [
        e.metadata
        for e in events
        if e.metadata.get("call_state") == "complete" and "request_profile" in e.metadata
    ]
    assert completed[-1]["tool_result_projection"]["duplicate_results_omitted"] == 0
    assert completed[-1]["tool_result_projection"]["chars_saved"] == 0
    assert completed[-1]["request_profile"]["snapshot_tags_aligned"] is True
    assert completed[-1]["request_profile"]["mode"] == ("review" if review else "chat")
