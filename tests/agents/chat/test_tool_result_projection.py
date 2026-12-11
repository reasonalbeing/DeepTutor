"""P-058: exact complete tool outputs are shared only within one user turn."""

from __future__ import annotations

import copy
import json

from deeptutor.agents.loop.tool_result_projection import (
    project_tool_results_for_model,
)

LONG = "A" * 600
NOTE_KEY = "$same_tool_result"


def _assistant(*calls: tuple[str, str]) -> dict:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": "{}"},
            }
            for call_id, name in calls
        ],
    }


def _tool(call_id: str, content, name: str | None = None) -> dict:
    message = {"role": "tool", "tool_call_id": call_id, "content": content}
    if name is not None:
        message["name"] = name
    return message


def _user(text: str = "question") -> dict:
    return {"role": "user", "content": text}


def _tool_contents(messages: list[dict]) -> list:
    return [m["content"] for m in messages if m.get("role") == "tool"]


def _reference(content: str) -> tuple[str, int]:
    payload = json.loads(content)
    assert set(payload) == {NOTE_KEY, "note"}
    reference = payload[NOTE_KEY]
    assert reference["tool_results_back"] >= 1
    return reference["tool_call_id"], reference["tool_results_back"]


def _restore_tool_contents(messages: list[dict]) -> list[str]:
    """Decode references back to the anchor's full content."""
    restored: list[str] = []
    anchors: list[tuple[str, str]] = []
    for message in messages:
        if message.get("role") == "user":
            anchors = []
            continue
        if message.get("role") != "tool" or not isinstance(message.get("content"), str):
            continue
        content = message["content"]
        call_id = message.get("tool_call_id")
        if NOTE_KEY in content:
            anchor_id, back = _reference(content)
            index = len(anchors) - back
            assert index >= 0
            assert anchors[index][0] == anchor_id
            restored.append(anchors[index][1])
            anchors.append((call_id, anchors[index][1]))
        else:
            restored.append(content)
            anchors.append((call_id, content))
    return restored


def test_original_messages_and_nested_content_are_untouched():
    messages = [
        _user(),
        _assistant(("a1", "read_file")),
        _tool("a1", LONG),
        _assistant(("a2", "read_file")),
        _tool("a2", LONG),
    ]
    original = copy.deepcopy(messages)

    projected, _ = project_tool_results_for_model(messages)

    assert messages == original
    assert projected is not messages
    assert projected[0] is not messages[0]
    # Shallow copies keep the nested tool_calls payload by reference.
    assert projected[1]["tool_calls"] is messages[1]["tool_calls"]
    assert projected[1]["tool_calls"] == original[1]["tool_calls"]


def test_standard_tool_messages_without_name_share_and_ids_stay_unchanged():
    messages = [
        _user(),
        _assistant(("a1", "read_file")),
        _tool("a1", LONG),
        _assistant(("a2", "read_file")),
        _tool("a2", LONG),
    ]

    projected, _ = project_tool_results_for_model(messages)

    assert _tool_contents(projected) == [LONG, projected[4]["content"]]
    assert projected[2]["content"] == LONG
    assert _reference(projected[4]["content"]) == ("a1", 1)
    assert [m["tool_call_id"] for m in projected if m.get("role") == "tool"] == [
        "a1",
        "a2",
    ]
    call_ids = [call["id"] for message in projected for call in (message.get("tool_calls") or [])]
    assert call_ids == ["a1", "a2"]


def test_same_text_from_different_tools_is_not_shared():
    messages = [
        _user(),
        _assistant(("a1", "read_file"), ("a2", "read_source")),
        _tool("a1", LONG),
        _tool("a2", LONG),
    ]

    projected, stats = project_tool_results_for_model(messages)

    assert _tool_contents(projected) == [LONG, LONG]
    assert stats["duplicate_results_omitted"] == 0


def test_different_text_is_not_shared():
    messages = [
        _user(),
        _assistant(("a1", "read_file")),
        _tool("a1", LONG + "x"),
        _assistant(("a2", "read_file")),
        _tool("a2", LONG + "y"),
    ]

    projected, stats = project_tool_results_for_model(messages)

    assert _tool_contents(projected) == [LONG + "x", LONG + "y"]
    assert stats["duplicate_results_omitted"] == 0


def test_short_text_is_not_shared():
    messages = [
        _user(),
        _assistant(("a1", "read_file")),
        _tool("a1", "short"),
        _assistant(("a2", "read_file")),
        _tool("a2", "short"),
    ]

    projected, stats = project_tool_results_for_model(messages)

    assert _tool_contents(projected) == ["short", "short"]
    assert stats["duplicate_results_omitted"] == 0


def test_multimodal_list_results_are_not_shared_or_modified():
    payload = [{"type": "text", "text": LONG}]
    other_payload = [{"type": "text", "text": LONG}]
    messages = [
        _user(),
        _assistant(("l1", "read_file")),
        _tool("l1", payload),
        _assistant(("l2", "read_file")),
        _tool("l2", other_payload),
    ]

    projected, stats = project_tool_results_for_model(messages)

    assert projected[2]["content"] is payload
    assert projected[4]["content"] is other_payload
    assert _tool_contents(projected) == [payload, other_payload]
    assert stats["duplicate_results_omitted"] == 0
    assert stats["chars_before"] == 0
    assert stats["chars_after"] == 0


def test_results_before_the_first_user_are_not_shared():
    messages = [
        _assistant(("a1", "read_file")),
        _tool("a1", LONG),
        _assistant(("a2", "read_file")),
        _tool("a2", LONG),
    ]

    projected, stats = project_tool_results_for_model(messages)

    assert _tool_contents(projected) == [LONG, LONG]
    assert stats["duplicate_results_omitted"] == 0
    assert stats["chars_before"] == len(LONG) * 2
    assert stats["chars_after"] == len(LONG) * 2


def test_missing_call_id_is_not_shared():
    messages = [
        _user(),
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{}"},
                }
            ],
        },
        _tool("a1", LONG),
        _assistant(("a2", "read_file")),
        _tool("a2", LONG),
    ]

    projected, stats = project_tool_results_for_model(messages)

    assert _tool_contents(projected) == [LONG, LONG]
    assert stats["duplicate_results_omitted"] == 0


def test_duplicate_call_ids_in_one_batch_are_ambiguous_and_not_shared():
    messages = [
        _user(),
        _assistant(("dup", "read_file"), ("dup", "read_file")),
        _tool("dup", LONG),
        _tool("dup", LONG),
    ]

    projected, stats = project_tool_results_for_model(messages)

    assert _tool_contents(projected) == [LONG, LONG]
    assert stats["duplicate_results_omitted"] == 0


def test_conflicting_message_name_is_preserved_even_with_a_valid_anchor():
    messages = [
        _user(),
        _assistant(("a1", "read_file")),
        _tool("a1", LONG, name="read_source"),
        _assistant(("a2", "read_file")),
        _tool("a2", LONG),
        _assistant(("a3", "read_file")),
        _tool("a3", LONG, name="read_source"),
    ]

    projected, stats = project_tool_results_for_model(messages)

    assert _tool_contents(projected) == [LONG, LONG, LONG]
    assert stats["duplicate_results_omitted"] == 0


def test_existing_reference_marker_is_preserved_and_never_becomes_an_anchor():
    marked = (
        '{"$same_tool_result":{"tool_call_id":"old","tool_results_back":1},'
        '"note":"' + "x" * 600 + '"}'
    )
    messages = [
        _user(),
        _assistant(("a1", "read_file")),
        _tool("a1", marked),
        _assistant(("a2", "read_file")),
        _tool("a2", marked),
    ]

    projected, stats = project_tool_results_for_model(messages)

    assert _tool_contents(projected) == [marked, marked]
    assert stats["duplicate_results_omitted"] == 0


def test_three_identical_results_all_reference_the_first_complete_anchor():
    messages = [
        _user(),
        _assistant(("a1", "read_file")),
        _tool("a1", LONG),
        _assistant(("a2", "read_file")),
        _tool("a2", LONG),
        _assistant(("a3", "read_file")),
        _tool("a3", LONG),
    ]

    projected, _ = project_tool_results_for_model(messages)

    assert projected[2]["content"] == LONG
    assert _reference(projected[4]["content"]) == ("a1", 1)
    assert _reference(projected[6]["content"]) == ("a1", 2)
    assert _restore_tool_contents(projected) == [LONG, LONG, LONG]


def test_two_user_turns_share_independently():
    messages = [
        _user("first"),
        _assistant(("a1", "read_file")),
        _tool("a1", LONG),
        _assistant(("a2", "read_file")),
        _tool("a2", LONG),
        _user("second"),
        _assistant(("b1", "read_file")),
        _tool("b1", LONG),
        _assistant(("b2", "read_file")),
        _tool("b2", LONG),
    ]

    projected, _ = project_tool_results_for_model(messages)

    assert projected[2]["content"] == LONG
    assert _reference(projected[4]["content"]) == ("a1", 1)
    assert projected[7]["content"] == LONG
    assert _reference(projected[9]["content"]) == ("b1", 1)


def test_appending_a_user_turn_does_not_change_the_old_projection_prefix():
    base = [
        _user("first"),
        _assistant(("a1", "read_file")),
        _tool("a1", LONG),
        _assistant(("a2", "read_file")),
        _tool("a2", LONG),
    ]
    first_projection, _ = project_tool_results_for_model(base)

    appended = base + [
        _user("second"),
        _assistant(("b1", "read_file")),
        _tool("b1", LONG),
        _assistant(("b2", "read_file")),
        _tool("b2", LONG),
    ]
    second_projection, _ = project_tool_results_for_model(appended)

    assert second_projection[: len(first_projection)] == first_projection
    assert _reference(second_projection[9]["content"]) == ("b1", 1)


def test_reused_call_id_across_batches_is_resolved_by_back_offset():
    messages = [
        _user(),
        _assistant(("same", "read_file")),
        _tool("same", LONG),
        _assistant(("same", "read_file")),
        _tool("same", LONG),
        _assistant(("same", "read_file")),
        _tool("same", LONG),
    ]

    projected, _ = project_tool_results_for_model(messages)

    assert projected[2]["content"] == LONG
    assert _reference(projected[4]["content"]) == ("same", 1)
    assert _reference(projected[6]["content"]) == ("same", 2)
    assert _restore_tool_contents(projected) == [LONG, LONG, LONG]


def test_workspace_list_100_entries_stays_complete():
    payload = {"entries": [{"path": f"file-{i}.md", "size": i} for i in range(100)]}
    content = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    messages = [
        _user(),
        _assistant(("w1", "workspace_list")),
        _tool("w1", content),
    ]

    projected, stats = project_tool_results_for_model(messages)

    assert projected[2]["content"] == content
    decoded = json.loads(projected[2]["content"])
    assert len(decoded["entries"]) == 100
    assert stats["duplicate_results_omitted"] == 0
    assert stats["chars_saved"] == 0


def test_duplicate_long_workspace_list_results_stay_complete():
    payload = {"entries": [{"path": f"file-{i}.md", "size": i} for i in range(100)]}
    content = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    assert len(content) >= 512
    messages = [
        _user(),
        _assistant(("w1", "workspace_list")),
        _tool("w1", content),
        _assistant(("w2", "workspace_list")),
        _tool("w2", content),
    ]

    projected, stats = project_tool_results_for_model(messages)

    assert _tool_contents(projected) == [content, content]
    assert stats["duplicate_results_omitted"] == 0
    assert stats["chars_after"] == len(content) * 2


def test_stats_are_numeric_and_measure_only_tool_strings():
    messages = [
        _user(),
        _assistant(("a1", "read_file")),
        _tool("a1", LONG),
        _assistant(("a2", "read_file")),
        _tool("a2", LONG),
    ]

    projected, stats = project_tool_results_for_model(messages)

    replacement = projected[4]["content"]
    assert set(stats) == {
        "duplicate_results_omitted",
        "chars_before",
        "chars_after",
        "chars_saved",
    }
    assert all(isinstance(value, int) for value in stats.values())
    assert stats["duplicate_results_omitted"] == 1
    assert stats["chars_before"] == len(LONG) * 2
    assert stats["chars_after"] == len(LONG) + len(replacement)
    assert stats["chars_saved"] == len(LONG) - len(replacement)
    assert stats["chars_saved"] > 0


def test_projection_is_idempotent_and_does_not_chain_references():
    messages = [
        _user(),
        _assistant(("a1", "read_file")),
        _tool("a1", LONG),
        _assistant(("a2", "read_file")),
        _tool("a2", LONG),
        _assistant(("a3", "read_file")),
        _tool("a3", LONG),
    ]

    first, _ = project_tool_results_for_model(messages)
    second, stats = project_tool_results_for_model(first)

    assert second == first
    assert stats["duplicate_results_omitted"] == 0
    assert _reference(second[4]["content"]) == ("a1", 1)
    assert _reference(second[6]["content"]) == ("a1", 2)


def test_workspace_list_duplicates_are_preserved_while_other_tools_share():
    """workspace_list 重复结果原样保留；其他工具仍去重，偏移按所有工具消息计数。"""
    messages = [
        _user(),
        _assistant(("w1", "workspace_list")),
        _tool("w1", LONG),
        _assistant(("w2", "workspace_list")),
        _tool("w2", LONG),
        _assistant(("r1", "read_file")),
        _tool("r1", LONG),
        _assistant(("w3", "workspace_list")),
        _tool("w3", LONG),
        _assistant(("r2", "read_file")),
        _tool("r2", LONG),
    ]
    original = copy.deepcopy(messages)

    projected, stats = project_tool_results_for_model(messages)

    assert messages == original
    contents = _tool_contents(projected)
    assert contents[:4] == [LONG, LONG, LONG, LONG]
    anchor_id, back = _reference(contents[4])
    assert anchor_id == "r1"
    # r1 是本轮第 3 条 tool 消息，r2 是第 5 条；中间的 w3 也计入偏移。
    assert back == 2
    assert stats["duplicate_results_omitted"] == 1
    assert stats["chars_after"] == len(LONG) * 4 + len(contents[4])
