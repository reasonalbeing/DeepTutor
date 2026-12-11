"""Build budgeted conversation history for unified chat sessions."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
import os
import re
from typing import Any, Awaitable, Callable

from deeptutor.agents.base_agent import BaseAgent
from deeptutor.core.stream import StreamEvent, StreamEventType
from deeptutor.core.trace import build_trace_metadata, merge_trace_metadata, new_call_id
from deeptutor.services.llm.config import LLMConfig
from deeptutor.services.llm.context_window import (
    coerce_positive_int,
    resolve_effective_context_window,
)
from deeptutor.services.llm.image_replay import deduplicate_user_images

# [local patch: P-052] used to retry an empty summary with thinking switched off
from deeptutor.services.llm.reasoning_params import thinking_off_effort_for
from deeptutor.services.llm.types import StreamOutcome
from deeptutor.services.model_selection.tasks import (
    TaskKind,
    TaskModelUnavailable,
    strict_task_llm_scope,
)
from deeptutor.services.prompt import get_prompt_manager
from deeptutor.services.prompt.language import language_label

from .ask_user_trace import (
    extract_ask_user_clarification_blocks,
    extract_ask_user_clarifications,
)
from .model_history import (
    SUMMARY_SNAPSHOT_NAME,
    history_groups,
    model_turn,
    replay_history,
    summary_snapshot,
)
from .protocol import SessionStoreProtocol
from .provider_response_state import normalize_provider_response_state
from .token_encoding import get_local_encoding

logger = logging.getLogger(__name__)

#: When the summarizer's output lands within this fraction of its hard token
#: cap, assume the provider cut it mid-sentence and trim the partial tail.
TRUNCATION_GUARD_RATIO = 0.95

# Ratio-only budgets become impractical for models with very large context
# windows: a 1M-token window would otherwise reserve hundreds of thousands of
# tokens for chat history and ask the summarizer for a six-figure response.
# Keep the rolling-summary strategy, but bound its history plan, summary
# output, and raw-rebuild eligibility threshold. The summary ceiling is also
# constrained by the active generation limit when that setting is lower.
MAX_HISTORY_PLAN_TOKENS = 262_144
MAX_SUMMARY_OUTPUT_TOKENS = 32_768
MAX_RAW_REBUILD_TOKENS = 262_144

# [local patch: P-049] Unified compaction policy for every workspace mode:
#
# * history may occupy half of the model window, capped at 256K tokens
#   (a 1M window compacts at 25%, a 256K window at 50%);
# * the rolling summary targets 8% of the history plan, capped at 32K;
# * after compaction the verbatim tail keeps at most four complete exchanges
#   and never more than 10% of the window.
#
# The same numbers drive automatic and manual (`/compact`) compaction.
HISTORY_BUDGET_RATIO = 0.50
SUMMARY_BUDGET_RATIO = 0.08
SUMMARY_BUDGET_MIN_TOKENS = 2_048
KEEP_RECENT_WINDOW_RATIO = 0.10
KEEP_RECENT_MAX_TURNS = 4

logger = logging.getLogger(__name__)


# Planning allowance per image, not provider-reported usage. Counting encoded
# image bytes as text can exhaust the entire history budget on one screenshot.
# Reserve nonzero headroom for vision while keeping it independent of PNG/JPEG
# compression and URL length. Apply request projection before counting so only
# images retained in the request consume this allowance; references remain text.
IMAGE_CONTEXT_TOKEN_ESTIMATE = 4096


# The summarizer's scratchpad has to be removed defensively: a custom
# OpenAI-compatible route can emit the model's reasoning inline instead of on a
# separate reasoning channel, and the observed output *began* with the drafting
# monologue under an unclosed tag. ``clean_thinking_tags`` removes an unclosed
# block through end of text, which here would have discarded the entire
# summary, so the tag is only trusted when it is closed.
_CLOSED_THINK_RE = re.compile(
    r"<\s*think(?:ing)?\b[^>]*>.*?<\s*/\s*think(?:ing)?\s*>", re.DOTALL | re.IGNORECASE
)
_OPEN_THINK_RE = re.compile(r"^<\s*think(?:ing)?\b[^>]*>", re.IGNORECASE | re.DOTALL)
_SUMMARY_SECTION_RE = re.compile(r"(?m)^[ \t]{0,3}#{1,6}[ \t]")
_MIN_SALVAGED_CHARS = 200

# [local patch: P-065] A summary retry after an output-cap cut must not repeat
# the same oversized source. This instruction makes the bounded retry focus on
# compact, coverage-preserving notes instead of restating the material that
# already filled the generation budget. It deliberately keeps the original
# multi-section schema and imposes no per-exchange entry or word cap: one note
# may cite several exchanges only when that merges genuinely repeated evidence.
_COMPACT_RETRY_INSTRUCTION = (
    "COMPACT RETRY AFTER OUTPUT OVERFLOW. The previous attempt reached the model's "
    "output limit before finishing this summary. Return the same required JSON "
    "object with the same sections and archive coverage. Be concise, but do not "
    "drop concrete learning evidence, unresolved items, the learner's latest "
    "corrections, source anchors, or still-relevant prior notes. A note may cite "
    "several exchanges when it genuinely merges repeated evidence; do not merge "
    "distinct misconceptions, preferences, questions or sources. Do not restate "
    "course material, tool schemas, file listings or raw tool output. Keep the "
    "whole object well under {target_tokens} tokens."
)


def sanitize_summary(text: str) -> str:
    """Drop a leaked reasoning scratchpad without ever losing the summary.

    A summary is replayed on every later turn until the next compaction, so
    scratchpad that leaks into it is paid for on every request — and, because
    the scratchpad is written first, it also eats the summarizer's generation
    budget and truncates the real content.
    """
    raw = (text or "").strip()
    if not raw:
        return ""
    cleaned = _CLOSED_THINK_RE.sub("", raw).strip()
    match = _OPEN_THINK_RE.match(cleaned)
    if match is None:
        return cleaned
    body = cleaned[match.end() :]
    # The tag was never closed: cut at the first heading the summarizer was
    # told to emit, and accept the cut only when a real body survives it.
    section = _SUMMARY_SECTION_RE.search(body)
    if section is not None and len(body) - section.start() >= _MIN_SALVAGED_CHARS:
        return body[section.start() :].strip()
    # Unstructured output: drop the marker itself rather than the content.
    return _OPEN_THINK_RE.sub("", cleaned).replace("</think>", "").strip() or raw


def count_tokens(text: str) -> int:
    """Estimate token count with a locally verified tiktoken when available.

    The encoding comes from :func:`token_encoding.get_local_encoding`, which
    never starts a download, never blocks, and only ever hands back a
    ``cl100k_base`` built from locally hash-verified ranks (acquired in the
    background): while that is pending, or with a cold, disabled or corrupt
    cache, this stays on the chars/4 heuristic instead of letting
    ``get_encoding`` hang the event loop on a no-timeout CDN fetch (#2522).
    """
    if not text:
        return 0
    encoding = get_local_encoding()
    if encoding is None:
        return max(1, len(text) // 4)
    try:
        return len(encoding.encode(text))
    except Exception:
        return max(1, len(text) // 4)


def _count_model_context_tokens(value: Any) -> int:
    """Measure a temporary accounting view; never alter the replay payload.

    Keep all text, tool arguments/results and provider replay state in the
    existing serialized-text estimate. Only recognized multimodal image blocks
    use a separate allowance; their encoded bytes/URLs are not language tokens.
    This is a context-planning heuristic, not an exact vision billing counter.
    """
    image_count = 0

    def accounting_view(item: Any) -> Any:
        nonlocal image_count
        if isinstance(item, dict):
            kind = item.get("type")
            is_image = (
                (kind == "image_url" and "image_url" in item)
                or (kind == "input_image" and ("image_url" in item or "file_id" in item))
                or (kind == "image" and "source" in item)
            )
            if is_image:
                image_count += 1
                return {"type": "image"}
            return {key: accounting_view(child) for key, child in item.items()}
        if isinstance(item, list):
            return [accounting_view(child) for child in item]
        return item

    serialized = json.dumps(accounting_view(value), ensure_ascii=False)
    return count_tokens(serialized) + image_count * IMAGE_CONTEXT_TOKEN_ESTIMATE


def _count_projected_model_tokens(replay: list[dict[str, Any]]) -> int:
    projected_tokens = _count_model_context_tokens(deduplicate_user_images(replay))
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug(
            "History budget: raw_replay_tokens=%d projected_replay_tokens=%d",
            _count_model_context_tokens(replay),
            projected_tokens,
        )
    return projected_tokens


def trim_incomplete_tail(text: str) -> str:
    """Drop the trailing partial line from output that hit a hard token cap.

    A summary cut mid-sentence would otherwise be persisted as-is; losing the
    last line is cheaper than carrying a corrupted entry forward.
    """
    lines = text.rstrip().split("\n")
    if len(lines) > 1:
        return "\n".join(lines[:-1]).rstrip()
    return text.rstrip()


# [local patch: P-056] Compaction notices are durable rows written for the UI
# (the frontend renders them from ``metadata.kind == "compaction"``). They are
# not conversation: feeding a system row like "对话历史已压缩（自动）" back to the
# model would inject a status line into the prompt on every later turn, so every
# prompt-assembly path skips them.
COMPACTION_NOTICE_KIND = "compaction"


def is_compaction_notice(message: dict[str, Any]) -> bool:
    """[local patch: P-056] True for a UI-only compaction notice row."""
    metadata = message.get("metadata")
    return isinstance(metadata, dict) and metadata.get("kind") == COMPACTION_NOTICE_KIND


def expand_message_context(message: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand one stored row into its true assistant/user chronology."""
    # [local patch: P-056] never expand a compaction notice into the prompt
    if is_compaction_notice(message):
        return []
    role = str(message.get("role", "user"))
    content = str(message.get("content", "") or "")
    blocks = extract_ask_user_clarification_blocks(message)
    if role != "assistant" or not blocks:
        return [{"role": role, "content": content}] if content.strip() else []

    expanded: list[dict[str, str]] = []
    cursor = 0
    for raw_offset, clarification in blocks:
        offset = min(len(content), max(cursor, raw_offset))
        prefix = content[cursor:offset]
        if prefix.strip():
            expanded.append({"role": "assistant", "content": prefix})
        expanded.append({"role": "user", "content": clarification})
        cursor = offset
    suffix = content[cursor:]
    if suffix.strip():
        expanded.append({"role": "assistant", "content": suffix})
    return expanded


def format_messages_as_transcript(messages: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    role_map = {
        "user": "User",
        "assistant": "Assistant",
        "system": "System",
    }
    for item in messages:
        # [local patch: P-056] skip UI-only compaction notices
        if is_compaction_notice(item):
            continue
        for expanded in expand_message_context(item):
            content = expanded["content"].strip()
            role = role_map.get(expanded["role"], "User")
            lines.append(f"{role}: {content}")
    return "\n\n".join(lines)


def build_history_text(history: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for item in history:
        # [local patch: P-056] skip UI-only compaction notices
        if is_compaction_notice(item):
            continue
        role = str(item.get("role", "user"))
        content = str(item.get("content", "") or "").strip()
        if not content:
            continue
        if role == "system":
            lines.append(f"Conversation summary:\n{content}")
        elif role == "assistant":
            lines.append(f"Assistant: {content}")
        else:
            lines.append(f"User: {content}")
    return "\n\n".join(lines)


def _provider_response_state_tokens(message: dict[str, Any]) -> int:
    metadata = message.get("metadata")
    state = normalize_provider_response_state(
        metadata.get("provider_response_state") if isinstance(metadata, dict) else None
    )
    if state is None:
        return 0
    try:
        serialized = json.dumps(state, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError):
        serialized = str(state)
    return count_tokens(serialized)


@dataclass
class ContextBuildResult:
    conversation_history: list[dict[str, Any]]
    conversation_summary: str
    context_text: str
    events: list[StreamEvent]
    token_count: int
    budget: int
    model_history: list[dict[str, Any]] | None = None
    previous_model_turn: dict[str, Any] | None = None
    history_sources: dict[str, str] = field(default_factory=dict)
    # [local patch: P-049] True when this build condensed history on demand.
    compacted: bool = False
    # [local patch: P-052] True when summarization returned nothing or raised;
    # the turn then degrades to a bounded history without advancing the watermark.
    summary_failed: bool = False
    # [local patch: P-052] Whole exchanges popped from the degraded history.
    dropped_turns: int = 0
    # [local patch: P-056] Token estimate of the history this build started
    # from (``count_tokens`` over the request projection, not provider usage).
    # Persisted in the compaction notice only as an estimate.
    tokens_before: int = 0
    # [local patch: P-056] Short failure tag ("truncated" / "timeout" /
    # "transport" / "empty" / "error") when summarization failed; "" otherwise.
    summary_error: str = ""


class _ContextSummaryAgent(BaseAgent):
    """Small helper agent for compressing older conversation turns."""

    def __init__(self, language: str = "en") -> None:
        super().__init__(
            module_name="chat",
            agent_name="context_summary_agent",
            language=language,
        )

    async def process(self, *_args, **_kwargs) -> dict[str, Any]:
        raise NotImplementedError


class HistoryBudgetExceeded(ValueError):
    """Retained history cannot fit without cutting a complete exchange."""

    error_code = "history_budget_exceeded"
    retryable = False

    def __init__(self, token_count: int, budget: int) -> None:
        self.token_count = token_count
        self.budget = budget
        super().__init__(
            f"Retained conversation history exceeds its budget ({token_count} estimated tokens "
            f"for a {budget}-token plan). Start a new conversation or shorten the oversized "
            "earlier exchange. Stored messages have been preserved."
        )


# [local patch: P-056] Raised by a summarizer that treats an output-cap finish as
# a failure instead of a partial success (the mastery memory builder does). It
# lives here, not in ``capabilities/mastery/memory.py``, so the shared summarize
# retry can catch it without importing the capability (that module imports this
# one, so the old location made a circular import).
class MemoryTruncated(ValueError):
    """The provider cut the summarization off at its output limit."""

    error_code = "memory_truncated"
    retryable = True


def summary_error_tag(exc: BaseException) -> str:
    """[local patch: P-056] Short, stable failure tag for the compaction notice."""
    # [local patch: P-060] fail-closed task routing has its own tag: it is not a
    # provider error and must not be retried on the chat model.
    if isinstance(exc, TaskModelUnavailable):
        return "task_model_unavailable"
    if isinstance(exc, MemoryTruncated):
        return "truncated"
    name = type(exc).__name__.lower()
    text = str(exc).lower()
    if "truncat" in name or "truncat" in text:
        return "truncated"
    if "timeout" in name or "timed out" in text or "timeout" in text:
        return "timeout"
    if "paused" in name or "create outcome is unknown" in text:
        # [local patch: P-056] a paused create is a transport failure upstream
        return "transport"
    if any(key in name for key in ("connection", "transport", "readerror", "remoteprotocol")):
        return "transport"
    if any(key in text for key in ("connection", "transport", "read error", "peer closed")):
        return "transport"
    return "error"


class ContextBuilder:
    """Construct history against a bounded plan plus optional summary trace.

    Older whole exchanges can be omitted from the request. If the remaining
    exchange still exceeds the plan, fail explicitly and preserve stored data.
    """

    def __init__(
        self,
        store: SessionStoreProtocol,
        history_budget_ratio: float = HISTORY_BUDGET_RATIO,
        summary_target_ratio: float = SUMMARY_BUDGET_RATIO,
    ) -> None:
        self.store = store
        # [local patch: P-049] both ratios are overridable for tests, but the
        # defaults are the unified policy constants above.
        self.history_budget_ratio = history_budget_ratio
        self.summary_target_ratio = summary_target_ratio

    def _effective_context_window(self, llm_config: LLMConfig) -> int:
        return resolve_effective_context_window(
            context_window=getattr(llm_config, "context_window", None),
            model=str(getattr(llm_config, "model", "") or ""),
            max_tokens=getattr(llm_config, "max_tokens", None),
        )

    def _history_budget(self, llm_config: LLMConfig) -> int:
        effective_context_window = self._effective_context_window(llm_config)
        ratio_budget = max(256, int(effective_context_window * self.history_budget_ratio))
        return min(ratio_budget, MAX_HISTORY_PLAN_TOKENS)

    def _summary_budget(self, budget: int, llm_config: LLMConfig | None = None) -> int:
        # [local patch: P-049] target 8% of the history plan (floor 2K), capped
        # at 32K and at the model's generation limit.
        ratio_budget = max(SUMMARY_BUDGET_MIN_TOKENS, int(budget * self.summary_target_ratio))
        output_cap = MAX_SUMMARY_OUTPUT_TOKENS
        if llm_config is not None:
            generation_limit = coerce_positive_int(getattr(llm_config, "max_tokens", None))
            if generation_limit is not None:
                output_cap = min(output_cap, generation_limit)
        return min(ratio_budget, output_cap)

    def _recent_budget(self, llm_config: LLMConfig) -> int:
        # [local patch: P-049] the verbatim tail is bounded by the window, not
        # by the history plan: at most 10% of the model window.
        window = self._effective_context_window(llm_config)
        return max(256, int(window * KEEP_RECENT_WINDOW_RATIO))

    def _rebuild_source_budget(self, llm_config: LLMConfig) -> int:
        # A raw prefix is eligible for drift-free rebuild up to this threshold;
        # beyond it we degrade to fold-in (existing summary + new turns).
        ratio_budget = max(1024, self._effective_context_window(llm_config) // 2)
        return min(ratio_budget, MAX_RAW_REBUILD_TOKENS)

    def _build_history(self, summary: str, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        history: list[dict[str, Any]] = []
        cleaned_summary = summary.strip()
        if cleaned_summary:
            history.append({"role": "system", "content": cleaned_summary})
        for item in messages:
            expanded_start = len(history)
            for expanded in expand_message_context(item):
                if expanded["role"] in {"user", "assistant"}:
                    history.append(expanded)
            if item.get("role") != "assistant":
                continue
            metadata = item.get("metadata")
            provider_state = normalize_provider_response_state(
                metadata.get("provider_response_state") if isinstance(metadata, dict) else None
            )
            if provider_state is None:
                continue
            for expanded in reversed(history[expanded_start:]):
                if expanded.get("role") == "assistant" and expanded.get("content"):
                    expanded["_provider_response_state"] = provider_state
                    break
        return history

    async def _append_event(
        self,
        events: list[StreamEvent],
        event: StreamEvent,
        on_event: Callable[[StreamEvent], Awaitable[None]] | None = None,
    ) -> None:
        events.append(event)
        if on_event is not None:
            await on_event(event)

    def _select_recent_messages(
        self,
        messages: list[dict[str, Any]],
        recent_budget: int,
        route: dict[str, str] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        groups = history_groups(messages)
        if any(model_turn(row) is not None for row in messages):
            # Rebuild each group once, then find the longest fitting suffix.
            # Images are shared across turns: adding per-group costs overcounts
            # repeats, while replaying every growing tail is quadratic work.
            replay_groups = [replay_history(group, route=route) for group in groups]
            start, end = 0, len(groups) - 1
            while start < end:
                middle = (start + end) // 2
                candidate = [message for group in replay_groups[middle:] for message in group]
                if _count_projected_model_tokens(candidate) <= recent_budget:
                    end = middle
                else:
                    start = middle + 1
            # [local patch: P-049] cap the verbatim tail at four exchanges; the
            # newest full turn always survives even past the token budget.
            start = max(start, len(groups) - KEEP_RECENT_MAX_TURNS)
            cutoff = sum(len(group) for group in groups[:start])
            return messages[:cutoff], messages[cutoff:]

        selected: list[dict[str, Any]] = []
        total = 0
        selected_groups = 0
        for group in reversed(groups):
            if selected_groups >= KEEP_RECENT_MAX_TURNS:
                break
            tokens = 0
            for item in group:
                content = str(item.get("content", "") or "")
                clarification = extract_ask_user_clarifications(item)
                tokens += count_tokens(f"{content}\n{clarification}" if clarification else content)
                tokens += _provider_response_state_tokens(item)
            if selected and total + tokens > recent_budget:
                break
            selected[0:0] = group
            total += tokens
            selected_groups += 1
        cutoff = len(messages) - len(selected)
        return messages[:cutoff], selected

    def _model_tokens(
        self,
        messages: list[dict[str, Any]],
        summary: str = "",
        route: dict[str, str] | None = None,
    ) -> int:
        if any(model_turn(row) is not None for row in messages):
            replayed = replay_history(messages, route=route)
            tokens = _count_projected_model_tokens(replayed)
            # The answer loop appends the summary as a trailing snapshot, but
            # only when it differs from the revision already replayed with the
            # history. Count what the request will actually carry.
            pending = summary_snapshot(summary)
            previous_summary = next(
                (
                    item.get("content")
                    for item in reversed(replayed)
                    if item.get("_context_snapshot") == SUMMARY_SNAPSHOT_NAME
                ),
                None,
            )
            if pending is not None and previous_summary != pending["content"]:
                tokens += _count_model_context_tokens(pending)
            return tokens
        return count_tokens(build_history_text(self._build_history(summary, messages))) + sum(
            _provider_response_state_tokens(row) for row in messages
        )

    def _check_history_budget(self, token_count: int, budget: int) -> None:
        """Validate the final plan; exact-recall builders can defer until projection."""
        if token_count > budget:
            raise HistoryBudgetExceeded(token_count, budget)

    async def _summarize(
        self,
        *,
        session_id: str,
        language: str,
        source_text: str,
        summary_budget: int,
        generation_budget: int | None = None,
        on_event: Callable[[StreamEvent], Awaitable[None]] | None = None,
        replay_request: dict[str, Any] | None = None,
        retry_effort: str | None = None,
        # [local patch: P-065] bounded retry controls shared with the mastery
        # builder, which owns the source projection, coverage invariant and
        # post-stream validation.
        first_effort: str | None = "low",
        retry_truncation: bool = True,
        retry_source: Callable[[], str | None] | None = None,
        postprocess_summary: Callable[[str], str] | None = None,
    ) -> tuple[str, list[StreamEvent]]:
        """[local patch: P-060] Compaction runs on the background task model.

        Automatic compaction (``build`` over budget) and manual ``/compact``
        both arrive here, and the mastery builder reaches this method through
        ``super()``. Entering the strict scope before the summary agent is
        constructed is what makes the whole call — prompt replay, first stream,
        thinking-off retry — use that model; the scope's ``finally`` restores
        the caller's chat scope. A missing or broken task model raises
        ``TaskModelUnavailable`` and nothing is sent to any model.

        [local patch: P-065] ``retry_truncation=False`` lets the mastery builder
        suppress a same-input output-cap retry. ``retry_source`` supplies a
        smaller focused source for one retry inside the same stage, and
        ``postprocess_summary`` runs the mastery coverage/reference/size gate
        before the stage reports success, so a rejected summary cannot look
        like a successful compaction to the UI.
        """
        if not source_text.strip():
            return "", []
        with strict_task_llm_scope(TaskKind.CONTEXT_SUMMARY) as task_config:
            return await self._summarize_on_task_model(
                session_id=session_id,
                language=language,
                source_text=source_text,
                summary_budget=summary_budget,
                generation_budget=generation_budget,
                on_event=on_event,
                replay_request=replay_request,
                retry_effort=retry_effort,
                first_effort=first_effort,
                retry_truncation=retry_truncation,
                retry_source=retry_source,
                postprocess_summary=postprocess_summary,
                task_config=task_config,
            )

    async def _summarize_on_task_model(
        self,
        *,
        session_id: str,
        language: str,
        source_text: str,
        summary_budget: int,
        generation_budget: int | None = None,
        on_event: Callable[[StreamEvent], Awaitable[None]] | None = None,
        replay_request: dict[str, Any] | None = None,
        retry_effort: str | None = None,
        first_effort: str | None = "low",
        retry_truncation: bool = True,
        retry_source: Callable[[], str | None] | None = None,
        postprocess_summary: Callable[[str], str] | None = None,
        task_config: LLMConfig,
    ) -> tuple[str, list[StreamEvent]]:
        events: list[StreamEvent] = []
        if not source_text.strip():
            return "", events

        # The instruction targets ~80% of the hard cap so the model's own
        # length control — not the max_tokens cut — is the binding limit.
        target_tokens = max(1, int(summary_budget * 0.8))
        base_system_prompt = self._summary_instruction(language)
        # [local patch: P-065] Only the bounded retry gets this focus. The
        # first attempt is unchanged, so a normal summary is never made terser
        # by this patch.
        focus_system_prompt = f"{base_system_prompt}\n\n" + _COMPACT_RETRY_INSTRUCTION.format(
            target_tokens=target_tokens
        )

        def _system_prompt(focus: bool) -> str:
            return focus_system_prompt if focus else base_system_prompt

        def _user_prompt(material: str) -> str:
            # The summary is replayed as a system row on every later turn, so
            # the language it is written in keeps steering the answer long
            # after the turns it condensed have scrolled out. Unstated, a
            # summary of a foreign-language session comes back in the default
            # language and the reply follows it — #1511's drift "after a few
            # rounds".
            if language.startswith("zh"):
                return (
                    f"请基于下面的材料更新摘要，总长度不超过 {target_tokens} tokens。\n\n{material}"
                )
            return (
                "Update the summary using the material below. "
                f"Keep the total under {target_tokens} tokens.\n\n{material}"
            )

        agent = _ContextSummaryAgent(language=language)
        trace_meta = build_trace_metadata(
            call_id=new_call_id("context-summary"),
            phase="summarize_context",
            label="Summarize context",
            call_kind="llm_summarization",
            trace_id=session_id,
            # [local patch: P-060] durable evidence of which model actually ran
            # the summary, independent of the conversation's own model.
            task_model=task_config.model,
            task_provider=task_config.provider_name,
        )

        async def _trace_bridge(update: dict[str, Any]) -> None:
            if str(update.get("event", "")) != "llm_call":
                return
            state = str(update.get("state", "running"))
            metadata = {
                key: value
                for key, value in update.items()
                if key not in {"event", "state", "response", "chunk"}
            }
            if state == "running":
                await self._append_event(
                    events,
                    StreamEvent(
                        type=StreamEventType.PROGRESS,
                        source="context_builder",
                        stage="summarize_context",
                        content="Compressing conversation history...",
                        metadata=merge_trace_metadata(
                            metadata,
                            {"trace_kind": "call_status", "call_state": "running"},
                        ),
                    ),
                    on_event,
                )
            elif state == "complete":
                response = str(update.get("response", "") or "")
                if response:
                    await self._append_event(
                        events,
                        StreamEvent(
                            type=StreamEventType.CONTENT,
                            source="context_builder",
                            stage="summarize_context",
                            content=response,
                            metadata=merge_trace_metadata(
                                metadata,
                                {"trace_kind": "llm_output"},
                            ),
                        ),
                        on_event,
                    )
                await self._append_event(
                    events,
                    StreamEvent(
                        type=StreamEventType.PROGRESS,
                        source="context_builder",
                        stage="summarize_context",
                        content="",
                        metadata=merge_trace_metadata(
                            metadata,
                            {"trace_kind": "call_status", "call_state": "complete"},
                        ),
                    ),
                    on_event,
                )
            elif state == "error":
                await self._append_event(
                    events,
                    StreamEvent(
                        type=StreamEventType.ERROR,
                        source="context_builder",
                        stage="summarize_context",
                        content=str(update.get("response", "") or "Context summarization failed."),
                        metadata=merge_trace_metadata(metadata, {"call_state": "error"}),
                    ),
                    on_event,
                )

        agent.set_trace_callback(_trace_bridge)
        await self._append_event(
            events,
            StreamEvent(
                type=StreamEventType.STAGE_START,
                source="context_builder",
                stage="summarize_context",
                metadata=trace_meta,
            ),
            on_event,
        )
        try:

            async def _one_call(
                effort: str | None, *, material: str, focus: bool = False
            ) -> tuple[str, bool]:
                # [local patch: P-052] One summarization stream; tools stay
                # mounted on the replay so cache identity, not execution, holds.
                # [local patch: P-056] returns ``(text, truncated)`` so the
                # caller can retry an output-cap cut, not only an empty reply.
                call_system_prompt = _system_prompt(focus)
                call_user_prompt = _user_prompt(material)
                replay_kwargs: dict[str, Any] = {}
                if replay_request is not None and not focus:
                    # Reuse the conversation's warm prefix; only the instruction
                    # is new. Tools are present for cache identity, never executed.
                    instruction = (
                        f"{call_system_prompt}\n\nSummarize the conversation above in at most "
                        f"{target_tokens} tokens. Output only the summary; do not call tools."
                    )
                    replay_kwargs = {
                        "messages": deduplicate_user_images(
                            [
                                *replay_request["messages"],
                                {"role": "user", "content": instruction},
                            ]
                        ),
                        "tools": replay_request.get("tools"),
                    }
                _chunks: list[str] = []
                outcome = StreamOutcome()
                async for _c in agent.stream_llm(
                    user_prompt=call_user_prompt,
                    system_prompt=call_system_prompt,
                    max_tokens=generation_budget or summary_budget,
                    stage="summarize_context",
                    trace_meta=trace_meta,
                    outcome=outcome,
                    reasoning_effort=effort,
                    **replay_kwargs,
                ):
                    _chunks.append(_c)
                if outcome.finish_reason == "error":
                    raise RuntimeError("Context summarization stream failed")
                # ``_finalize_summary`` may raise ``MemoryTruncated`` (mastery
                # keeps JSON atomic); that is a truncation, not "no text".
                text = self._finalize_summary(
                    sanitize_summary("".join(_chunks)), summary_budget, outcome
                )
                return text, outcome.truncated

            # [local patch: P-052] A reasoning model can spend its whole
            # generation budget thinking and return no text at all. Retry once
            # with thinking turned off before treating it as a failure.
            # [local patch: P-056] The same retry also covers an output-cap
            # truncation (``stop_reason=length``): a truncated JSON/prose summary
            # is unusable, and thinking is what ate the budget.
            # [local patch: P-057] Start compaction at "low" thinking. The
            # first call used to inherit the conversation's global level
            # (usually "high"); a 62K-102K prompt at that level can stay
            # silent past the provider idle guard, which pauses the stream
            # and fails the whole compaction. Summaries need coverage of the
            # material, not deep reasoning.
            # [local patch: P-065] ``retry_truncation=False`` lets the mastery
            # builder replace an identical output-cap retry with a smaller,
            # focused source. An empty reply still gets the P-052 retry because
            # it is a different failure. The focused retry lives inside this
            # stage, so the whole compaction has one start/end pair.
            summary = ""
            truncated = False
            retried = False
            retry_reason = ""
            try:
                summary, truncated = await _one_call(first_effort, material=source_text)
            except MemoryTruncated:
                truncated = True
            if retry_effort and not truncated and not summary.strip():
                retried = True
                retry_reason = "empty"
                try:
                    summary, truncated = await _one_call(retry_effort, material=source_text)
                except MemoryTruncated:
                    summary, truncated = "", True
            elif retry_effort and truncated and retry_truncation:
                retried = True
                retry_reason = "truncated"
                try:
                    summary, truncated = await _one_call(retry_effort, material=source_text)
                except MemoryTruncated:
                    summary, truncated = "", True
            if truncated and retry_source is not None:
                focused = retry_source()
                if (
                    focused
                    and focused.strip()
                    and focused != source_text
                    and len(focused) < len(source_text)
                ):
                    retried = True
                    retry_reason = "truncated"
                    # [local patch: P-065] This is an attempt diagnostic, not a
                    # final failure: no summary_failed metadata, no second stage.
                    await self._append_event(
                        events,
                        StreamEvent(
                            type=StreamEventType.PROGRESS,
                            source="context_builder",
                            stage="summarize_context",
                            content=(
                                "Compaction hit the output limit; retrying once with a "
                                "focused source."
                            ),
                            metadata=merge_trace_metadata(
                                trace_meta,
                                {
                                    "trace_kind": "compaction_retry",
                                    "retry_reason": "truncated",
                                    "summary_failed": False,
                                },
                            ),
                        ),
                        on_event,
                    )
                    truncated = False
                    summary = ""
                    try:
                        summary, truncated = await _one_call(
                            retry_effort or "none", material=focused, focus=True
                        )
                    except MemoryTruncated:
                        summary, truncated = "", True
            if truncated:
                # [local patch: P-056] Still cut at the cap after the bounded
                # retry: fall through to the single ERROR path below and let the
                # caller degrade to a bounded history for this turn only.
                raise MemoryTruncated("Context summarization was truncated at the output cap")
            if not summary.strip():
                # [local patch: P-052] Surface the empty result to the UI; the
                # caller degrades to bounded history. stage_end follows below.
                # [local patch: P-056] remember why, for the compaction notice.
                self._summary_failure_reason = "empty"
                await self._append_event(
                    events,
                    StreamEvent(
                        type=StreamEventType.ERROR,
                        source="context_builder",
                        stage="summarize_context",
                        content="Context summarization returned no text.",
                        metadata=merge_trace_metadata(
                            trace_meta,
                            {
                                "summary_failed": True,
                                "retried": retried,
                                "retry_reason": retry_reason or "empty",
                            },
                        ),
                    ),
                    on_event,
                )
                return "", events
            if postprocess_summary is not None:
                # [local patch: P-065] Coverage, reference and retained-size
                # validation belongs to this stage's success: a rejected
                # summary must reach the final ERROR path, not look successful.
                summary = postprocess_summary(summary)
            return summary, events
        except Exception as exc:
            # [local patch: P-052] Report the failure as an ERROR before
            # stage_end so the UI can mark this stage failed.
            await self._append_event(
                events,
                StreamEvent(
                    type=StreamEventType.ERROR,
                    source="context_builder",
                    stage="summarize_context",
                    content="Context summarization failed.",
                    metadata=merge_trace_metadata(
                        trace_meta,
                        {
                            "summary_failed": True,
                            "retried": retried,
                            "retry_reason": retry_reason,
                        },
                    ),
                ),
                on_event,
            )
            # [local patch: P-065] Keep the final stage events on the exception
            # so ``build()`` can return them even though it degrades. Without
            # this, a caller that does not pass ``on_event`` (notably manual
            # compaction) loses the only ERROR that says the compaction failed.
            try:
                setattr(exc, "summary_events", events)
            except Exception:
                pass
            raise
        finally:
            await self._append_event(
                events,
                StreamEvent(
                    type=StreamEventType.STAGE_END,
                    source="context_builder",
                    stage="summarize_context",
                    metadata=trace_meta,
                ),
                on_event,
            )

    def _finalize_summary(self, summary: str, summary_budget: int, outcome: StreamOutcome) -> str:
        """Legacy prose summaries can trim a partial final sentence."""
        if count_tokens(summary) >= int(summary_budget * TRUNCATION_GUARD_RATIO):
            return trim_incomplete_tail(summary)
        return summary

    def _summary_instruction(self, language: str) -> str:
        """The summary task's policy, independently of a tutor's large prompt."""
        prompts = get_prompt_manager().load_prompts("chat", "context_summary_agent", language)
        system_prompt = prompts.get("system")
        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise ValueError("Context summary system prompt is not configured")
        return system_prompt.format(summary_language=language_label(language)).strip()

    async def build(
        self,
        *,
        session_id: str,
        llm_config: LLMConfig,
        language: str = "en",
        on_event: Callable[[StreamEvent], Awaitable[None]] | None = None,
        leaf_message_id: int | None = None,
        compact: bool = False,
    ) -> ContextBuildResult:
        session = await self.store.get_session(session_id)
        # When ``leaf_message_id`` is given (edit-branch turn), only the
        # ancestor path of that message is included in context — sibling
        # branches at any depth are excluded.
        messages = await self.store.get_messages_for_context(
            session_id, leaf_message_id=leaf_message_id
        )
        # [local patch: P-056] Compaction notices are durable UI rows, not
        # conversation. Dropping them here keeps them out of the summary, the
        # verbatim tail, the transcript and the replayed model history.
        messages = [message for message in messages if not is_compaction_notice(message)]
        if session is None:
            return ContextBuildResult([], "", "", [], 0, self._history_budget(llm_config))

        budget = self._history_budget(llm_config)
        summary_budget = self._summary_budget(budget, llm_config)
        # [local patch: P-052] If the conversation itself carries a thinking
        # level, an empty summary is most likely the model burning its whole
        # generation budget on reasoning. Prepare an explicit "thinking off"
        # effort for a single retry.
        current_effort = (getattr(llm_config, "reasoning_effort", None) or "").strip().lower()
        retry_effort: str | None = None
        if current_effort and current_effort not in {"none", "minimal", "minimum"}:
            retry_effort = thinking_off_effort_for(llm_config.binding, llm_config.model)
        # [local patch: P-049] Manual `/compact` and automatic compaction share
        # the same tail plan (<=4 whole exchanges, <=10% of the model window).
        recent_budget = self._recent_budget(llm_config)

        stored_summary = str(session.get("compressed_summary", "") or "").strip()
        summary_up_to_msg_id = session.get("summary_up_to_msg_id", 0) or 0
        # Branch guard: the watermark must sit on this turn's ancestor chain.
        # After an edit-branch switch it may point into a sibling branch — the
        # stored summary would then carry content this branch never saw.
        # Discard both and rebuild from this branch's own messages.
        summary_position = next(
            (
                index
                for index, item in enumerate(messages)
                if summary_up_to_msg_id and str(item.get("id")) == str(summary_up_to_msg_id)
            ),
            None,
        )
        if summary_up_to_msg_id and summary_position is None:
            stored_summary = ""
            summary_up_to_msg_id = 0
        unsummarized = (
            messages[summary_position + 1 :] if summary_position is not None else messages
        )

        binding = getattr(llm_config, "binding", None)
        route = (
            {"provider": binding, "model": llm_config.model} if isinstance(binding, str) else None
        )
        if os.getenv("DEEPTUTOR_CHAT_ENGINE") == "typescript-native":
            from deeptutor.runtime.ts_engine.config import compatibility_reason

            if not compatibility_reason(llm_config):
                from .native_history import build_native_history

                return await build_native_history(
                    self,
                    session_id=session_id,
                    llm_config=llm_config,
                    language=language,
                    messages=messages,
                    unsummarized=unsummarized,
                    summary=stored_summary,
                    route=route,
                    on_event=on_event,
                )
        current_history = self._build_history(stored_summary, unsummarized)
        current_tokens = self._model_tokens(unsummarized, stored_summary, route)
        previous_model_turn = next(
            (record for row in reversed(messages) if (record := model_turn(row)) is not None),
            None,
        )
        # [local patch: P-049] A manual compact ignores the budget gate so an
        # on-demand request always folds history once, not only when full.
        if current_tokens <= budget and not compact:
            return ContextBuildResult(
                conversation_history=current_history,
                conversation_summary=stored_summary,
                context_text=build_history_text(current_history),
                events=[],
                token_count=current_tokens,
                budget=budget,
                model_history=replay_history(unsummarized, stored_summary, route),
                previous_model_turn=previous_model_turn,
                compacted=False,
                # [local patch: P-052] full history fits; nothing failed or dropped
                summary_failed=False,
                dropped_turns=0,
            )

        older_unsummarized, recent_messages = self._select_recent_messages(
            unsummarized, recent_budget, route=route
        )
        # Everything not retained verbatim: previously summarized messages
        # plus the older unsummarized turns.
        prefix_messages = messages[: len(messages) - len(recent_messages)]
        # [local patch: P-049] Nothing can be folded (the whole history already
        # fits the verbatim tail): keep the existing summary untouched instead
        # of re-summarizing it into itself.
        if compact and not prefix_messages:
            return ContextBuildResult(
                conversation_history=current_history,
                conversation_summary=stored_summary,
                context_text=build_history_text(current_history),
                events=[],
                token_count=current_tokens,
                budget=budget,
                model_history=replay_history(unsummarized, stored_summary, route),
                previous_model_turn=previous_model_turn,
                compacted=False,
                # [local patch: P-052] full history fits; nothing failed or dropped
                summary_failed=False,
                dropped_turns=0,
                # [local patch: P-056] nothing to fold; manual /compact notice
                tokens_before=current_tokens,
            )
        prefix_transcript = format_messages_as_transcript(prefix_messages)

        # Anti-drift: while the raw prefix still fits the rebuild budget,
        # re-summarize from the original messages instead of folding the
        # previous summary into itself — summary-of-summary loses detail
        # monotonically. Only beyond that budget degrade to fold-in.
        rebuild_from_raw = bool(prefix_transcript) and count_tokens(
            prefix_transcript
        ) <= self._rebuild_source_budget(llm_config)
        merge_parts: list[str] = []
        if rebuild_from_raw:
            merge_parts.append(f"Conversation history to summarize:\n{prefix_transcript}")
        else:
            if stored_summary:
                merge_parts.append(f"Existing summary:\n{stored_summary}")
            older_transcript = format_messages_as_transcript(older_unsummarized)
            if older_transcript:
                merge_parts.append(f"Older turns to fold in:\n{older_transcript}")
        if not merge_parts and recent_messages:
            merge_parts.append(format_messages_as_transcript(recent_messages))

        summarize_ok = True
        # [local patch: P-056] short failure tag carried into the compaction notice
        summary_error = ""
        # [local patch: P-049] Only a summary actually written back counts as a
        # compaction; degraded turns never advance the watermark.
        compacted = False
        replay_request = None
        if (
            previous_model_turn
            and older_unsummarized
            and isinstance(previous_model_turn.get("system"), str)
        ):
            # The current retained prefix is authoritative once model turns
            # exist; legacy sessions keep their raw-transcript rebuild path.
            replay_request = {
                "messages": [
                    {"role": "system", "content": previous_model_turn["system"]},
                    *[
                        {key: value for key, value in message.items() if key != "_context_snapshot"}
                        for message in replay_history(older_unsummarized, stored_summary, route)
                    ],
                ],
                "tools": previous_model_turn.get("tools"),
                "rows": older_unsummarized,
            }
            pending_summary = summary_snapshot(stored_summary)
            if pending_summary is not None and not any(
                message.get("content") == pending_summary["content"]
                for message in replay_request["messages"]
            ):
                replay_request["messages"].append(
                    {
                        key: value
                        for key, value in pending_summary.items()
                        if key != "_context_snapshot"
                    }
                )
        try:
            self._summary_rows = older_unsummarized
            self._summary_prior = stored_summary
            # [local patch: P-056] do not reuse a tag from an earlier build
            self._summary_failure_reason = ""
            summary_kwargs: dict[str, Any] = (
                {"replay_request": replay_request} if replay_request else {}
            )
            # [local patch: P-052] let the summarizer retry once without thinking
            summary_kwargs["retry_effort"] = retry_effort
            new_summary, events = await self._summarize(
                session_id=session_id,
                language=language,
                source_text="\n\n".join(part for part in merge_parts if part.strip()),
                summary_budget=summary_budget,
                on_event=on_event,
                **summary_kwargs,
            )
        except Exception as exc:
            summarize_ok = False
            new_summary = ""
            # [local patch: P-065] Preserve the final stage ERROR/STAGE_END for
            # callers that rely on the returned events instead of the live
            # callback (manual compaction has no on_event).
            events = list(getattr(exc, "summary_events", []) or [])
            # [local patch: P-056] classify why, for the durable notice
            summary_error = summary_error_tag(exc)
            # Keep private transcript/provider details out of diagnostics.
            logger.warning(
                "Context condensation failed (%s); bounding recent history without advancing its watermark",
                type(exc).__name__,
            )
        else:
            # [local patch: P-056] ``_summarize`` reports an empty result without
            # raising; keep that distinguishable from a transport failure.
            if not new_summary:
                summary_error = getattr(self, "_summary_failure_reason", "empty") or "empty"

        if summarize_ok and new_summary:
            # Advance the watermark only on a successful summarize — never
            # past turns that were not actually folded in.
            up_to_msg_id = summary_up_to_msg_id
            if prefix_messages:
                up_to_msg_id = prefix_messages[-1].get("id", 0) or 0
            await self.store.update_summary(session_id, new_summary, up_to_msg_id)
            stored_summary = new_summary
            retained_rows = recent_messages
            # [local patch: P-049]
            compacted = True
        else:
            # Degrade for this turn only: keep the stale summary and as many
            # unsummarized turns as fit; nothing is marked as summarized, so
            # the next turn retries with the full material.
            retained_rows = unsummarized
        # [local patch: P-052] A failed summary is surfaced to the UI, but the
        # history plan stays the hard bound: the user chose the 262,144 budget
        # over a window-sized degraded cap.
        summary_failed = not (summarize_ok and bool(new_summary))
        cap = budget
        dropped_turns = 0
        retained_groups = history_groups(retained_rows)
        while (
            len(retained_groups) > 1
            and self._model_tokens(retained_rows, stored_summary, route) > cap
        ):
            retained_groups.pop(0)
            dropped_turns += 1
            retained_rows = [row for group in retained_groups for row in group]
        final_tokens = self._model_tokens(retained_rows, stored_summary, route)
        self._check_history_budget(final_tokens, cap)
        final_history = self._build_history(stored_summary, retained_rows)

        final_text = build_history_text(final_history)
        return ContextBuildResult(
            conversation_history=final_history,
            conversation_summary=stored_summary,
            context_text=final_text,
            events=events,
            token_count=final_tokens,
            budget=budget,
            model_history=replay_history(retained_rows, stored_summary, route),
            previous_model_turn=previous_model_turn,
            compacted=compacted,
            # [local patch: P-052]
            summary_failed=summary_failed,
            dropped_turns=dropped_turns,
            # [local patch: P-056] estimate of the history this build started
            # from (``count_tokens`` over the request projection, not usage).
            tokens_before=current_tokens,
            summary_error=summary_error if summary_failed else "",
        )


__all__ = [
    "COMPACTION_NOTICE_KIND",
    "ContextBuildResult",
    "ContextBuilder",
    "HistoryBudgetExceeded",
    "MemoryTruncated",
    "TRUNCATION_GUARD_RATIO",
    "build_history_text",
    "count_tokens",
    "format_messages_as_transcript",
    "extract_ask_user_clarifications",
    "is_compaction_notice",
    "summary_error_tag",
    "trim_incomplete_tail",
]
