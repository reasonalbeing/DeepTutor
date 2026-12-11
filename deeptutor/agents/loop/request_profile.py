"""请求组成诊断：复用已有 token 估算，只记录计数、身份和内容哈希。"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from typing import Any


# [local patch: P-064] Numeric-only payload accounting for the lesson packet and
# the mastery_status fields that P-063 may share. Values are measured, never
# kept: no text, no ids, no hashes.
_MASTERY_PAYLOAD_FIELDS = ("next", "teaching_plan", "pending_interaction")
_SHARED_REFERENCE_KEY = "$mastery_same_value"


def _payload_field_chars(payload: dict[str, Any]) -> dict[str, dict[str, int]]:
    """Count the measurable fields of one parsed mastery_status payload."""
    counts: dict[str, dict[str, int]] = {}
    for field in _MASTERY_PAYLOAD_FIELDS:
        if field not in payload:
            continue
        value = payload[field]
        try:
            chars = len(json.dumps(value, ensure_ascii=False))
        except (TypeError, ValueError):
            continue
        entry = counts.setdefault(field, {"occurrences": 0, "chars": 0, "shared_references": 0})
        entry["occurrences"] += 1
        entry["chars"] += chars
        # P-063 replaces an exactly repeated value with a locator object. Count
        # that representation, never the pointer it names.
        if isinstance(value, dict) and set(value) == {_SHARED_REFERENCE_KEY}:
            entry["shared_references"] += 1
    return counts


def _parse_mastery_payload(content: Any, *, snapshot: bool) -> dict[str, Any] | None:
    """Parse a payload safely; anything unexpected contributes nothing."""
    if not isinstance(content, str):
        return None
    if snapshot:
        try:
            from deeptutor.services.session.model_history import (
                _MASTERY_SNAPSHOT_NOTICE,
            )

            if content.startswith(_MASTERY_SNAPSHOT_NOTICE):
                content = content[len(_MASTERY_SNAPSHOT_NOTICE) :]
        except ImportError:
            pass
    try:
        payload = json.loads(content)
    except (ValueError, TypeError):
        return None
    return payload if isinstance(payload, dict) else None


def _merge_payload_field_chars(target: dict[str, dict[str, int]], payload: dict[str, Any]) -> None:
    """Add one parsed payload's numeric field counts to ``target``."""
    for field, counts in _payload_field_chars(payload).items():
        entry = target.setdefault(field, {"occurrences": 0, "chars": 0, "shared_references": 0})
        for key, value in counts.items():
            entry[key] += value


# [local patch: P-058]
def request_profile(
    pipeline, context, messages, tool_schemas, fingerprint, tagged_messages
) -> dict[str, Any]:
    """诊断失败不能阻止请求；估算与真实 provider usage 分开记录。"""
    try:
        by_role: Counter[str] = Counter()
        by_bucket: Counter[str] = Counter()
        tool_chars: Counter[str] = Counter()
        tool_tokens: Counter[str] = Counter()
        names: dict[str, str] = {}
        # [local patch: P-064] Numeric payload accounting only.
        mastery_payload_chars: dict[str, dict[str, dict[str, int]]] = {
            "tool_result": {},
            "status_snapshot": {},
        }
        lesson_packet_messages = 0
        lesson_packet_chars = 0
        history_end = int(getattr(pipeline, "_model_turn_start", 0))
        tags_aligned = len(tagged_messages) == len(messages)
        for index, (message, measured) in enumerate(
            zip(messages, fingerprint["messages"])
        ):
            role = str(message.get("role") or "unknown")
            tokens = int(measured["tokens"])
            by_role[role] += tokens
            tag = tagged_messages[index] if tags_aligned else {}
            snapshot = tag.get("_context_snapshot")
            if role == "system":
                bucket = "system"
            elif tag.get("_lesson_packet"):
                bucket = "lesson_packet"
            elif snapshot == "mastery_status_snapshot":
                bucket = "mastery_snapshot"
            elif snapshot == "conversation_summary":
                bucket = "summary"
            elif snapshot == "tools":
                bucket = "tool_manifest"
            elif snapshot:
                bucket = "runtime_snapshot"
            else:
                bucket = ("history_" if index < history_end else "turn_") + role
            by_bucket[bucket] += tokens
            content = message.get("content")
            if tag.get("_lesson_packet"):
                lesson_packet_messages += 1
                if isinstance(content, str):
                    lesson_packet_chars += len(content)
            elif snapshot == "mastery_status_snapshot":
                payload = _parse_mastery_payload(content, snapshot=True)
                if payload is not None:
                    _merge_payload_field_chars(mastery_payload_chars["status_snapshot"], payload)
            if role == "assistant":
                names = {
                    call["id"]: str(
                        (call.get("function") or {}).get("name") or "unknown"
                    )
                    for call in message.get("tool_calls") or []
                    if isinstance(call, dict) and isinstance(call.get("id"), str)
                }
            if role == "tool":
                name = str(
                    message.get("name")
                    or names.get(message.get("tool_call_id"))
                    or "unknown"
                )
                tool_chars[name] += len(content) if isinstance(content, str) else 0
                tool_tokens[name] += tokens
                if name == "mastery_status":
                    payload = _parse_mastery_payload(content, snapshot=False)
                    if payload is not None:
                        _merge_payload_field_chars(mastery_payload_chars["tool_result"], payload)
        for field_counts in mastery_payload_chars.values():
            for field in _MASTERY_PAYLOAD_FIELDS:
                field_counts.setdefault(
                    field, {"occurrences": 0, "chars": 0, "shared_references": 0}
                )
        schema_tokens = pipeline._tool_schema_tokens(tool_schemas)
        system_hashes = [
            m["hash"] for m in fingerprint["messages"] if m.get("role") == "system"
        ]
        mode = context.metadata.get("mastery_session_mode", "study")
        mastery = (
            bool(context.metadata.get("mastery_mode"))
            or context.active_capability == "mastery_path"
        )
        return {
            "session_id": context.session_id,
            "turn_id": context.runtime.turn_id,
            "feature": context.active_capability or "chat",
            "mode": mode
            if mastery and mode in {"outline", "study", "review"}
            else "chat",
            "message_count": len(messages),
            "tokens_by_role": dict(by_role),
            "tokens_by_bucket": dict(by_bucket),
            "tool_schema_tokens": schema_tokens,
            "total_tokens_estimate": sum(by_role.values()) + schema_tokens,
            "tool_result_chars_by_name": dict(tool_chars),
            "tool_result_tokens_by_name": dict(tool_tokens),
            "system_sha256": hashlib.sha256(
                json.dumps(system_hashes).encode()
            ).hexdigest(),
            "tool_schema_sha256": fingerprint["tools"],
            "snapshot_tags_aligned": tags_aligned,
            # P-064: payload characters only, split so tool results and the
            # current-turn snapshot are attributable separately.
            "payload_chars": {
                "lesson_packet": {
                    "messages": lesson_packet_messages,
                    "chars": lesson_packet_chars,
                },
                "mastery_status": {
                    "tool_result": mastery_payload_chars["tool_result"],
                    "status_snapshot": mastery_payload_chars["status_snapshot"],
                },
            },
        }
    except Exception:
        return {"diagnostics_error": True}
