"""P-060: conversation compaction runs on the background task model.

Two things are asserted here that a mocked ``_summarize`` cannot show:

* the real ``BaseAgent.stream_llm`` path (only the provider's ``llm_stream``
  is faked) sends the task model, endpoint and key — not the conversation's;
* when the task model cannot be resolved, compaction fails closed and no model
  is called at all, instead of silently running on the chat model.

No network, no real provider, no user settings: every test pins a temporary
catalog and fakes ``deeptutor.agents.base_agent.llm_stream``.
"""

from __future__ import annotations

import json
import re
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from deeptutor.services.config import model_catalog as model_catalog_module
from deeptutor.services.config.model_catalog import ModelCatalogService
from deeptutor.services.llm import config as llm_config_module
from deeptutor.services.llm.config import (
    LLMConfig,
    clear_llm_config_cache,
    get_llm_config,
)
from deeptutor.services.model_selection import tasks as tasks_module
from deeptutor.services.model_selection.tasks import (
    TaskKind,
    TaskModelUnavailable,
    strict_task_llm_scope,
)
from deeptutor.services.session.context_builder import (
    ContextBuilder,
    summary_error_tag,
)

TASK_MODEL = "task-model"
CHAT_MODEL = "chat-model"


class _FakePathService:
    def __init__(self, root: Path) -> None:
        self._root = root

    def get_settings_file(self, name: str) -> Path:
        return self._root / "settings" / f"{name}.json"


def _pin_catalog(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    task: dict[str, Any] | None = None,
    chat_model: str = CHAT_MODEL,
) -> ModelCatalogService:
    """Point every catalog reader at a tmp catalog with distinct chat/task models."""
    fake = _FakePathService(tmp_path)
    monkeypatch.setattr(model_catalog_module, "get_path_service", lambda: fake)
    service = ModelCatalogService(path=fake.get_settings_file("model_catalog"))
    catalog = service.load()
    catalog["services"]["llm"]["profiles"] = [
        {
            "id": "llm-1",
            "name": "OpenAI",
            "binding": "openai",
            "base_url": "https://chat.invalid/v1",
            "api_key": "sk-chat-test",
            "models": [{"id": "chat-m", "model": chat_model}],
        }
    ]
    catalog["services"]["llm"]["active_profile_id"] = "llm-1"
    catalog["services"]["llm"]["active_model_id"] = "chat-m"
    task_service = catalog["services"]["task"]
    task_service.update(
        {
            "profiles": [
                {
                    "id": "task-1",
                    "name": "OpenAI",
                    "binding": "openai",
                    "base_url": "https://task.invalid/v1",
                    "api_key": "sk-task-test",
                    "models": [
                        {"id": "task-m", "model": TASK_MODEL},
                        {"id": "task-nano", "model": "task-nano"},
                    ],
                }
            ],
            "active_profile_id": "task-1",
            "active_model_id": "task-m",
        }
    )
    if task:
        task_service.update(task)
    service.save(catalog)
    monkeypatch.setattr(
        ModelCatalogService, "get_instance", classmethod(lambda cls, path=None: service)
    )
    clear_llm_config_cache()
    return service


@pytest.fixture(autouse=True)
def _clear_llm_cache():
    clear_llm_config_cache()
    yield
    clear_llm_config_cache()


@pytest.fixture(autouse=True)
def _offline_agent(monkeypatch: pytest.MonkeyPatch):
    import deeptutor.agents.base_agent as base_agent

    monkeypatch.setattr(
        base_agent, "get_agent_params", lambda _module: {"temperature": 0.2, "max_tokens": 1024}
    )
    yield


@contextmanager
def _chat_scope(model: str = CHAT_MODEL):
    """Stand in for the turn's own scope; the wrapper must restore it."""
    token = llm_config_module.set_scoped_llm_config(LLMConfig(model=model, api_key="sk-chat-test"))
    try:
        yield
    finally:
        llm_config_module.reset_scoped_llm_config(token)


def _fake_stream(monkeypatch: pytest.MonkeyPatch, handler):
    """Patch the provider-level stream while keeping BaseAgent.stream_llm real."""
    import deeptutor.agents.base_agent as base_agent

    calls: list[dict[str, Any]] = []

    async def _stream(**kwargs):
        calls.append(
            {
                **kwargs,
                "scoped_model": get_llm_config().model,
            }
        )
        async for chunk in handler(kwargs, len(calls)):
            yield chunk

    monkeypatch.setattr(base_agent, "llm_stream", _stream)
    return calls


def _yield(marker: str = "SUMMARY"):
    async def handler(_kwargs, _call):
        yield marker

    return handler


def _store(messages: list[dict[str, Any]], *, summary: str = "", up_to: int = 0) -> AsyncMock:
    store = AsyncMock()
    store.get_session = AsyncMock(
        return_value={
            "id": "s1",
            "compressed_summary": summary,
            "summary_up_to_msg_id": up_to,
        }
    )
    store.get_messages_for_context = AsyncMock(return_value=messages)
    store.update_summary = AsyncMock()
    return store


def _cfg(*, window: int = 1000, max_tokens: int = 512, effort: str | None = None) -> Any:
    return SimpleNamespace(
        model=CHAT_MODEL,
        max_tokens=max_tokens,
        context_window=window,
        reasoning_effort=effort,
        binding="openai",
    )


def _old_and_recent() -> list[dict[str, Any]]:
    """One oversized old exchange plus a small recent one (auto compaction)."""
    return [
        {"id": 1, "role": "user", "content": "OLD_QUESTION " + "alpha " * 400},
        {"id": 2, "role": "assistant", "content": "OLD_ANSWER " + "beta " * 400},
        {"id": 3, "role": "user", "content": "recent question"},
        {"id": 4, "role": "assistant", "content": "recent answer"},
    ]


def _manual_messages() -> list[dict[str, Any]]:
    """History inside the plan whose oldest exchange still needs folding."""
    return [
        {"id": 1, "role": "user", "content": "OLD_QUESTION " + "alpha " * 150},
        {"id": 2, "role": "assistant", "content": "OLD_ANSWER " + "beta " * 150},
        {"id": 3, "role": "user", "content": "recent question"},
        {"id": 4, "role": "assistant", "content": "recent answer"},
    ]


# ---------------------------------------------------------------------------
# strict scope itself
# ---------------------------------------------------------------------------


async def test_strict_scope_installs_task_model_and_restores_chat_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pin_catalog(tmp_path, monkeypatch)

    with _chat_scope():
        with strict_task_llm_scope(TaskKind.CONTEXT_SUMMARY) as config:
            assert config.model == TASK_MODEL
            assert config.get_api_key() == "sk-task-test"
            assert config.effective_url == "https://task.invalid/v1"
            assert get_llm_config().model == TASK_MODEL
        assert get_llm_config().model == CHAT_MODEL


def _make_unavailable(service: ModelCatalogService, case: str) -> None:
    catalog = service.load()
    task = catalog["services"]["task"]
    if case == "inherit":
        task["mode"] = "inherit"
    elif case == "unconfigured":
        task["profiles"] = []
        task["active_profile_id"] = None
        task["active_model_id"] = None
    elif case == "invalid_override":
        task["overrides"] = {"context_summary": {"mode": "reference"}}
    elif case == "missing_pinned_model":
        task["overrides"] = {
            "context_summary": {
                "mode": "profiles",
                "active_profile_id": "task-1",
                "active_model_id": "retired-model",
            }
        }
    else:  # pragma: no cover - guard against a typo in the parametrization
        raise AssertionError(case)
    service.save(catalog)


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("inherit", "inherit"),
        ("unconfigured", "unconfigured"),
        ("invalid_override", "invalid_override"),
        ("missing_pinned_model", "unconfigured"),
    ],
)
async def test_strict_scope_fails_closed_without_leaking_credentials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    reason: str,
) -> None:
    service = _pin_catalog(tmp_path, monkeypatch)
    _make_unavailable(service, case)

    with _chat_scope():
        with pytest.raises(TaskModelUnavailable) as raised:
            with strict_task_llm_scope(TaskKind.CONTEXT_SUMMARY):
                pytest.fail("an unavailable task model must not open the scope")
        assert raised.value.reason == reason
        assert raised.value.kind == str(TaskKind.CONTEXT_SUMMARY)
        assert "sk-task-test" not in str(raised.value)
        assert "task.invalid" not in str(raised.value)
        assert "chat-model" not in str(raised.value)
        # the caller's chat scope is untouched by a failed activation
        assert get_llm_config().model == CHAT_MODEL


async def test_strict_scope_fails_closed_when_catalog_is_unreadable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _pin_catalog(tmp_path, monkeypatch)

    def boom() -> dict[str, Any]:
        raise RuntimeError("catalog on fire: sk-task-test https://task.invalid/v1")

    monkeypatch.setattr(service, "load", boom)

    with pytest.raises(TaskModelUnavailable) as raised:
        with strict_task_llm_scope(TaskKind.CONTEXT_SUMMARY):
            pytest.fail("an unreadable catalog must not open the scope")
    assert raised.value.reason == "catalog_unreadable"
    assert "sk-task-test" not in str(raised.value)


def test_task_kind_is_registered_for_the_settings_page() -> None:
    groups = {spec.kind: spec.group for spec in tasks_module.TASK_KINDS}
    assert groups[TaskKind.CONTEXT_SUMMARY] == "chat"
    assert "context_summary" in {entry["id"] for entry in tasks_module.task_kind_payload()}


def test_summary_error_tag_names_the_routing_failure() -> None:
    assert (
        summary_error_tag(TaskModelUnavailable(TaskKind.CONTEXT_SUMMARY, "unconfigured"))
        == "task_model_unavailable"
    )


# ---------------------------------------------------------------------------
# real BaseAgent.stream_llm — automatic and manual compaction
# ---------------------------------------------------------------------------


async def test_auto_compaction_streams_on_task_model_and_keeps_chat_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pin_catalog(tmp_path, monkeypatch)
    calls = _fake_stream(monkeypatch, _yield("SUMMARY FROM TASK MODEL"))
    store = _store(_old_and_recent())
    builder = ContextBuilder(store=store)
    cfg = _cfg()
    expected_budget = builder._summary_budget(builder._history_budget(cfg), cfg)

    with _chat_scope():
        result = await builder.build(session_id="s1", llm_config=cfg)
        assert get_llm_config().model == CHAT_MODEL  # restored after the call

    assert result.compacted is True
    assert result.summary_failed is False
    assert result.conversation_summary == "SUMMARY FROM TASK MODEL"
    store.update_summary.assert_awaited_once_with("s1", "SUMMARY FROM TASK MODEL", 2)

    assert len(calls) == 1
    call = calls[0]
    assert call["model"] == TASK_MODEL
    assert call["api_key"] == "sk-task-test"
    assert call["base_url"] == "https://task.invalid/v1"
    assert call["scoped_model"] == TASK_MODEL
    # P-049 budget still comes from the chat config, not the task model.
    assert call["max_tokens"] == expected_budget == 512

    traced = [event.metadata or {} for event in result.events]
    assert any(meta.get("task_model") == TASK_MODEL for meta in traced)
    assert any(meta.get("task_provider") for meta in traced)
    assert any(meta.get("model") == TASK_MODEL for meta in traced)


async def test_manual_compact_runs_on_task_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pin_catalog(tmp_path, monkeypatch)
    calls = _fake_stream(monkeypatch, _yield("MANUAL SUMMARY"))
    store = _store(_manual_messages())
    builder = ContextBuilder(store=store)

    with _chat_scope():
        result = await builder.build(session_id="s1", llm_config=_cfg(), compact=True)
        assert get_llm_config().model == CHAT_MODEL

    assert result.compacted is True
    assert result.conversation_summary == "MANUAL SUMMARY"
    assert [call["model"] for call in calls] == [TASK_MODEL]
    assert calls[0]["api_key"] == "sk-task-test"
    store.update_summary.assert_awaited_once_with("s1", "MANUAL SUMMARY", 1)


async def test_thinking_off_retry_stays_on_task_model_and_restores_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pin_catalog(tmp_path, monkeypatch)

    async def handler(kwargs: dict[str, Any], call: int):
        if call == 1:
            kwargs["outcome"].finish_reason = "length"
            yield "cut summary"
        else:
            yield "RETRIED SUMMARY"

    calls = _fake_stream(monkeypatch, handler)
    store = _store(_old_and_recent())
    builder = ContextBuilder(store=store)

    with _chat_scope():
        result = await builder.build(session_id="s1", llm_config=_cfg(effort="high"))
        assert get_llm_config().model == CHAT_MODEL

    assert result.compacted is True
    assert result.conversation_summary == "RETRIED SUMMARY"
    assert len(calls) == 2
    assert [call["model"] for call in calls] == [TASK_MODEL, TASK_MODEL]
    assert [call["reasoning_effort"] for call in calls] == ["low", "none"]
    store.update_summary.assert_awaited_once_with("s1", "RETRIED SUMMARY", 2)


async def test_stream_exception_restores_chat_scope_and_keeps_watermark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pin_catalog(tmp_path, monkeypatch)

    async def handler(_kwargs: dict[str, Any], _call: int):
        raise RuntimeError("provider down")
        yield ""  # pragma: no cover

    calls = _fake_stream(monkeypatch, handler)
    store = _store(_old_and_recent(), summary="PRIOR SUMMARY", up_to=0)
    builder = ContextBuilder(store=store)

    with _chat_scope():
        result = await builder.build(session_id="s1", llm_config=_cfg())
        assert get_llm_config().model == CHAT_MODEL

    assert len(calls) == 1
    assert calls[0]["model"] == TASK_MODEL
    assert result.summary_failed is True
    assert result.summary_error == "error"
    assert result.conversation_summary == "PRIOR SUMMARY"
    store.update_summary.assert_not_called()


# ---------------------------------------------------------------------------
# fail-closed: zero model calls, no watermark movement
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case", ["inherit", "unconfigured", "catalog_unreadable", "invalid_override"]
)
async def test_missing_task_model_makes_no_model_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    service = _pin_catalog(tmp_path, monkeypatch)
    if case == "catalog_unreadable":
        monkeypatch.setattr(
            service, "load", lambda: (_ for _ in ()).throw(RuntimeError("unreadable"))
        )
    else:
        _make_unavailable(service, case)
    calls = _fake_stream(monkeypatch, _yield("SHOULD NOT RUN"))
    store = _store(_old_and_recent(), summary="PRIOR SUMMARY", up_to=0)
    builder = ContextBuilder(store=store)

    with _chat_scope():
        result = await builder.build(session_id="s1", llm_config=_cfg())
        assert get_llm_config().model == CHAT_MODEL

    assert calls == []
    assert result.compacted is False
    assert result.summary_failed is True
    assert result.summary_error == "task_model_unavailable"
    assert result.conversation_summary == "PRIOR SUMMARY"
    store.update_summary.assert_not_called()


# ---------------------------------------------------------------------------
# per-kind pin and mastery's super() path
# ---------------------------------------------------------------------------


async def test_per_kind_pin_routes_compaction_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pin_catalog(
        tmp_path,
        monkeypatch,
        task={
            "overrides": {
                "context_summary": {
                    "mode": "profiles",
                    "active_profile_id": "task-1",
                    "active_model_id": "task-nano",
                }
            }
        },
    )
    calls = _fake_stream(monkeypatch, _yield("PINNED SUMMARY"))
    store = _store(_old_and_recent())
    builder = ContextBuilder(store=store)

    with _chat_scope():
        result = await builder.build(session_id="s1", llm_config=_cfg())

    assert result.conversation_summary == "PINNED SUMMARY"
    assert [call["model"] for call in calls] == ["task-nano"]

    # The silent scope used by the other task kinds is unchanged.
    with tasks_module.task_llm_scope(TaskKind.SESSION_TITLE) as other:
        assert other is not None and other.model == TASK_MODEL


async def test_mastery_memory_compaction_uses_the_task_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``MasteryContextBuilder._summarize`` reaches the same strict scope via super()."""
    from deeptutor.capabilities.mastery.memory import MasteryContextBuilder, archive_id
    from deeptutor.services.session.model_history import history_groups

    _pin_catalog(tmp_path, monkeypatch)
    seen: list[dict[str, Any]] = []
    rows = [
        {"id": 1, "role": "user", "content": "I confuse A with B."},
        {"id": 2, "role": "assistant", "content": "We tried a different explanation."},
    ]
    expected = sorted(
        archive_id(group) for group in history_groups(rows) if group and "id" in group[-1]
    )

    async def handler(kwargs: dict[str, Any], _call: int):
        prompt = str(kwargs.get("prompt") or "")
        ids = sorted(set(re.findall(r"hs-tutor-\d+", prompt)))
        seen.append({"model": kwargs.get("model"), "ids": ids})
        payload = {
            "version": 1,
            "covered_archive_ids": ids,
            "learner_state": [{"note": "Learner confused A with B.", "archive_ids": ids}],
            "preferences": [],
            "open_items": [],
            "teaching_history": [],
            "source_anchors": [],
        }
        yield json.dumps(payload)

    calls = _fake_stream(monkeypatch, handler)
    builder = MasteryContextBuilder(_store(rows))

    with _chat_scope():
        text, _events = await builder._summarize(
            session_id="s1",
            language="en",
            source_text="original",
            summary_budget=4096,
            replay_request={"rows": rows, "messages": [], "tools": []},
        )
        assert get_llm_config().model == CHAT_MODEL

    assert len(calls) == 1
    assert calls[0]["model"] == TASK_MODEL
    assert calls[0]["api_key"] == "sk-task-test"
    assert seen and seen[0]["ids"] == expected
    assert json.loads(text)["version"] == 1
