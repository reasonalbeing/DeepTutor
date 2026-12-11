"""P-058: 显式 prompt cache 的无正文诊断（本地补丁）。

诊断只回答「这一轮显式缓存到底有没有真的发出去」：字段全部是数字/布尔/
固定枚举，取自最终 build 的 body 与 provider 实例状态；不得包含消息正文、
端点、密钥或模型输出，也不得改变 body、回退或发送内容。

测试全部用 ``__new__`` 构造 provider，不建客户端、不发网络请求。
"""

from __future__ import annotations

import copy
from typing import Any

import pytest

from deeptutor.services.llm.provider_core.openai_compat_provider import (
    OpenAICompatProvider,
)

# 用于泄漏检查的哨兵：正文里出现它们，诊断里一旦出现就是泄漏。
_SENTINELS = ("SENTINEL", "secret-question", "sk-test-", "api.openai.com", "http")

_ALLOWED_REASONS = {
    "explicit_sent",
    "disabled_after_rejection",
    "model_unsupported",
    "sdk_unsupported",
    "binding_unsupported",
    "no_durable_breakpoint",
}

_EXPECTED_KEYS = {
    "wire_api",
    "model_supports_explicit",
    "sdk_supports_explicit",
    "explicit_cache_disabled_after_rejection",
    "explicit_cache_options_sent",
    "breakpoint_count",
    "reason",
}


class _Spec:
    """Minimal provider spec stand-in (only ``name`` is read)."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.strip_model_prefix = False


def _provider(
    *,
    spec_name: str = "openai",
    base_url: str | None = "https://api.openai.com/v1",
    model: str = "gpt-6.1-terra",
    sdk_supports: bool = True,
    rejected_models: set[str] | None = None,
) -> OpenAICompatProvider:
    provider = OpenAICompatProvider.__new__(OpenAICompatProvider)
    provider._spec = _Spec(spec_name)
    provider._effective_base = base_url
    provider._prompt_cache_options_supported = sdk_supports
    provider._responses_without_prompt_cache_models = set(rejected_models or ())
    provider._provider_name = spec_name
    provider.default_model = model
    return provider


def _body(
    model: str = "gpt-6.1-terra",
    *,
    with_options: bool = True,
    breakpoints: int = 1,
) -> dict[str, Any]:
    """A realistic Responses body with durable history + trailing current turn."""

    history: list[dict[str, Any]] = []
    for index in range(breakpoints):
        block: dict[str, Any] = {
            "type": "input_text",
            "text": f"secret-question {index}",
        }
        if with_options:
            block["prompt_cache_breakpoint"] = {"mode": "explicit"}
        history.append(
            {"role": "user", "content": [block]},
        )
    body: dict[str, Any] = {
        "model": model,
        "instructions": "SENTINEL system prompt",
        "input": [
            *history,
            {
                "role": "user",
                "content": [{"type": "input_text", "text": "SENTINEL current"}],
            },
        ],
        "max_output_tokens": 256,
        "store": False,
        "stream": True,
    }
    if with_options:
        body["prompt_cache_options"] = {"mode": "explicit", "ttl": "30m"}
    return body


def _diagnose(provider: OpenAICompatProvider, body: dict[str, Any]) -> dict[str, Any]:
    return provider._prompt_cache_diagnostics(body)


def test_explicit_cache_sent_is_reported() -> None:
    provider = _provider()
    body = _body(breakpoints=2)

    diagnostics = _diagnose(provider, body)

    assert set(diagnostics) == _EXPECTED_KEYS
    assert diagnostics["wire_api"] == "responses"
    assert diagnostics["model_supports_explicit"] is True
    assert diagnostics["sdk_supports_explicit"] is True
    assert diagnostics["explicit_cache_disabled_after_rejection"] is False
    assert diagnostics["explicit_cache_options_sent"] is True
    assert diagnostics["breakpoint_count"] == 2
    assert diagnostics["reason"] == "explicit_sent"


def test_no_durable_breakpoint_is_reported() -> None:
    # First turn: model/sdk/binding all pass, but nothing durable to mark.
    provider = _provider()
    body = _body(with_options=False)

    diagnostics = _diagnose(provider, body)

    assert diagnostics["model_supports_explicit"] is True
    assert diagnostics["sdk_supports_explicit"] is True
    assert diagnostics["explicit_cache_options_sent"] is False
    assert diagnostics["breakpoint_count"] == 0
    assert diagnostics["reason"] == "no_durable_breakpoint"


# When one of the gates is closed the body builder never adds the fields, so
# these cases build a body with no breakpoints/options — exactly what is sent.


def test_non_native_binding_is_reported() -> None:
    provider = _provider(spec_name="deepseek", base_url="https://api.deepseek.com")
    body = _body(with_options=False)

    diagnostics = _diagnose(provider, body)

    assert diagnostics["model_supports_explicit"] is True
    assert diagnostics["sdk_supports_explicit"] is True
    assert diagnostics["explicit_cache_options_sent"] is False
    assert diagnostics["breakpoint_count"] == 0
    assert diagnostics["reason"] == "binding_unsupported"


def test_sdk_without_support_is_reported() -> None:
    provider = _provider(sdk_supports=False)
    body = _body(with_options=False)

    diagnostics = _diagnose(provider, body)

    assert diagnostics["sdk_supports_explicit"] is False
    assert diagnostics["explicit_cache_options_sent"] is False
    assert diagnostics["reason"] == "sdk_unsupported"


def test_model_without_support_is_reported() -> None:
    provider = _provider(model="gpt-5.5")
    body = _body(model="gpt-5.5", with_options=False)

    diagnostics = _diagnose(provider, body)

    assert diagnostics["model_supports_explicit"] is False
    assert diagnostics["explicit_cache_options_sent"] is False
    assert diagnostics["reason"] == "model_unsupported"


def test_rejected_model_reports_the_effective_request() -> None:
    # The instance already fell back once: the wire body is stripped even
    # though ``body`` here still carries the fields that were built.
    provider = _provider(rejected_models={"gpt-6.1-terra"})
    body = _body(breakpoints=3)

    diagnostics = _diagnose(provider, body)

    assert diagnostics["explicit_cache_disabled_after_rejection"] is True
    assert diagnostics["explicit_cache_options_sent"] is False
    assert diagnostics["breakpoint_count"] == 0
    assert diagnostics["reason"] == "disabled_after_rejection"


@pytest.mark.parametrize(
    "provider_kwargs",
    [
        {},
        {"sdk_supports": False},
        {"spec_name": "deepseek", "base_url": "https://api.deepseek.com"},
        {"model": "gpt-5.5"},
        {"rejected_models": {"gpt-6.1-terra"}},
    ],
    ids=["supported", "sdk", "binding", "model", "rejected"],
)
def test_diagnostics_do_not_mutate_the_body(
    provider_kwargs: dict[str, Any],
) -> None:
    model = provider_kwargs.get("model", "gpt-6.1-terra")
    provider = _provider(**provider_kwargs)
    body = _body(model=model, breakpoints=2)
    snapshot = copy.deepcopy(body)

    _diagnose(provider, body)

    assert body == snapshot


def test_diagnostics_leak_no_body_endpoint_or_key_material() -> None:
    providers = [
        _provider(),
        _provider(sdk_supports=False),
        _provider(spec_name="deepseek", base_url="https://api.deepseek.com"),
        _provider(model="gpt-5.5"),
        _provider(rejected_models={"gpt-6.1-terra"}),
    ]
    body = _body(breakpoints=2)

    for provider in providers:
        diagnostics = _diagnose(provider, body)
        for key, value in diagnostics.items():
            assert isinstance(value, (bool, int, str)), key
            assert not isinstance(value, float), key
            if isinstance(value, str):
                assert key != "reason" or value in _ALLOWED_REASONS
                assert value == "responses" or value in _ALLOWED_REASONS, key
                for sentinel in _SENTINELS:
                    assert sentinel not in value, (key, sentinel)


def test_rejection_fallback_body_is_unchanged_by_diagnostics() -> None:
    provider = _provider(rejected_models={"gpt-6.1-terra"})
    body = _body(breakpoints=2)

    before = provider._responses_body_without_prompt_cache(copy.deepcopy(body))
    _diagnose(provider, body)
    after = provider._responses_body_without_prompt_cache(copy.deepcopy(body))

    # Diagnosing never rewrites what the fallback would send.
    assert after == before
    assert "prompt_cache_options" not in after
    assert all(
        "prompt_cache_breakpoint" not in block
        for item in after["input"]
        for block in item.get("content", [])
    )
    # And the diagnostic matches that stripped body.
    assert _diagnose(provider, body)["breakpoint_count"] == 0
