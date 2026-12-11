from copy import deepcopy
import json

from deeptutor.capabilities.mastery.history import share_mastery_history
from deeptutor.services.session.model_history import _MASTERY_SNAPSHOT_NOTICE, normalize_model_turn


def exchange(call_id, name, payload):
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": '{"reason":"learner requested a change"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": call_id,
            "name": name,
            "content": json.dumps(payload, ensure_ascii=False),
        },
    ]


def large_state():
    return {
        "name": "Course",
        "modules": [
            {"id": "m1", "objective": "Learner confused A with B. " * 90},
            {"id": "m2", "objective": "Explain using the successful example. " * 90},
        ],
    }


def expand_shared(messages):
    """Every reference must resolve directly to a full inline value."""
    payloads = {}
    for message in messages:
        if message.get("role") == "tool":
            try:
                payloads[("tool_call_id", message["tool_call_id"])] = json.loads(message["content"])
            except ValueError:
                pass
        if message.get("_context_snapshot") == "mastery_status_snapshot":
            payloads[("snapshot", "mastery_status_snapshot")] = json.loads(
                message["content"][len(_MASTERY_SNAPSHOT_NOTICE) :]
            )

    def expand(value):
        if isinstance(value, dict):
            if set(value) == {"$mastery_same_value"}:
                ref = value["$mastery_same_value"]
                kind = "snapshot" if "snapshot" in ref else "tool_call_id"
                target = payloads[(kind, ref[kind])]
                for part in ref["pointer"].split("/")[1:]:
                    key = part.replace("~1", "/").replace("~0", "~")
                    target = target[int(key)] if isinstance(target, list) else target[key]
                assert "$mastery_same_value" not in json.dumps(target)
                return target
            return {key: expand(child) for key, child in value.items()}
        if isinstance(value, list):
            return [expand(child) for child in value]
        return value

    return {key: expand(value) for key, value in payloads.items()}


def test_exact_reconstruction_preserves_unique_old_state_and_all_dialogue():
    original_map = large_state()
    revised_map = deepcopy(original_map)
    revised_map["modules"][0]["objective"] = "An earlier misconception was corrected. " * 90
    messages = [
        {"role": "user", "content": "I still confuse A and B; that explanation did not help."},
        *exchange("build", "mastery_build", {"map": original_map, "status": "built"}),
        *exchange("revise", "mastery_revise", {"map": revised_map, "progress_reset": ["m1"]}),
        *exchange("status", "mastery_status", {"map": revised_map, "path_id": "p"}),
        {"role": "assistant", "content": "Here is the explanation that helped you."},
    ]
    before = deepcopy(messages)
    expected = expand_shared(before)
    share_mastery_history(messages, len(messages))
    assert expand_shared(messages) == expected
    assert len(json.dumps(messages)) < len(json.dumps(before)) * 0.65
    assert [m for m in messages if m["role"] != "tool"] == [
        m for m in before if m["role"] != "tool"
    ]
    assert normalize_model_turn({"version": 1, "messages": messages}) is not None
    assert json.loads(messages[4]["content"])["progress_reset"] == ["m1"]


def test_appending_repeated_state_preserves_the_projected_request_prefix() -> None:
    """Repeated state must not change the bytes of an earlier request prefix."""
    messages = []
    previous = []
    for index in range(5):
        messages.extend(exchange(f"status{index}", "mastery_status", {"map": large_state()}))
        projected = deepcopy(messages)
        share_mastery_history(projected, len(projected))
        assert json.dumps(projected[: len(previous)], ensure_ascii=False) == json.dumps(
            previous, ensure_ascii=False
        )
        assert expand_shared(projected) == expand_shared(messages)
        previous = projected


def test_adding_a_current_snapshot_preserves_the_projected_history_prefix() -> None:
    """A transient runtime snapshot must not replace a historical full value."""
    payload = {"path_id": "p", "map": large_state()}
    history = exchange("old", "mastery_status", payload)
    previous = deepcopy(history)
    share_mastery_history(previous, len(previous))
    snapshot = {
        "role": "user",
        "content": _MASTERY_SNAPSHOT_NOTICE + json.dumps(payload),
        "_context_snapshot": "mastery_status_snapshot",
    }
    projected = deepcopy([*history, snapshot])
    share_mastery_history(projected, len(history))
    assert projected[: len(history)] == previous
    assert projected[-1] == snapshot
    assert expand_shared(projected) == expand_shared([*history, snapshot])


def test_current_snapshot_and_current_tool_results_are_full_anchors_only():
    payload = {"path_id": "p", "map": large_state()}
    messages = exchange("old", "mastery_status", payload) + exchange(
        "old2", "mastery_status", payload
    )
    boundary = len(messages)
    messages += [
        {
            "role": "user",
            "content": _MASTERY_SNAPSHOT_NOTICE + json.dumps(payload),
            "_context_snapshot": "mastery_status_snapshot",
        },
        {"role": "user", "content": "Actual question"},
        *exchange("current", "mastery_status", payload),
    ]
    original = deepcopy(messages)
    share_mastery_history(messages, boundary)
    assert messages[boundary:] == original[boundary:]
    assert expand_shared(messages) == expand_shared(original)
    assert messages[1] == original[1]
    assert "$mastery_same_value" in messages[3]["content"]


def test_sources_grades_answers_unknown_fields_and_tools_are_not_projected():
    evidence = {"map": large_state(), "source_quotes": "Keep exact source words. " * 90}
    messages = [
        *exchange("rag", "rag", evidence),
        *exchange("answer", "ask_user", evidence),
        *exchange("grade", "mastery_grade", evidence),
        *exchange("state", "mastery_status", evidence),
        *exchange("state2", "mastery_status", evidence),
    ]
    original = deepcopy(messages)
    share_mastery_history(messages, len(messages))
    assert messages[:6] == original[:6]
    assert json.loads(messages[7]["content"])["source_quotes"] == evidence["source_quotes"]


def test_ambiguous_call_ids_and_malformed_state_are_left_untouched():
    messages = [
        *exchange("duplicate", "mastery_status", {"map": large_state()}),
        *exchange("duplicate", "mastery_status", {"map": large_state()}),
        *exchange("broken", "mastery_status", {"map": large_state()}),
    ]
    messages[-1]["content"] = '{"map": malformed}'
    original = deepcopy(messages)
    share_mastery_history(messages, len(messages))
    assert messages == original


def test_no_reference_chains_and_json_pointer_special_keys():
    payload = {"map": {"a/b~c": large_state()}}
    messages = [m for i in range(4) for m in exchange(f"s{i}", "mastery_status", payload)]
    original = deepcopy(messages)
    share_mastery_history(messages, len(messages))
    assert expand_shared(messages) == expand_shared(original)
    assert messages[1] == original[1]
    once = deepcopy(messages)
    share_mastery_history(messages, len(messages))
    assert messages == once


def test_similar_but_different_values_are_not_merged():
    messages = [
        *exchange("a", "mastery_profile", {"learner_profile": {"difficulty": "A" * 900}}),
        *exchange("b", "mastery_profile", {"learner_profile": {"difficulty": "B" * 900}}),
    ]
    original = deepcopy(messages)
    share_mastery_history(messages, len(messages))
    assert messages == original


def test_json_pointer_escaping_resolves_partial_sharing():
    common = {"detail": "Keep this exact explanation. " * 100}
    first = {"map": {"a/b~c": common, "revision_note": "before"}}
    second = {"map": {"a/b~c": common, "revision_note": "after"}}
    messages = exchange("first", "mastery_status", first) + exchange(
        "second", "mastery_status", second
    )
    original = deepcopy(messages)
    share_mastery_history(messages, len(messages))
    assert "/map/a~1b~0c" in messages[3]["content"]
    assert expand_shared(messages) == expand_shared(original)


def test_current_round_projection_is_disposable_and_preserves_changed_state():
    from deeptutor.capabilities.mastery.pipeline import MasteryLoopPipeline

    pipeline = MasteryLoopPipeline.__new__(MasteryLoopPipeline)
    state = large_state()
    changed = deepcopy(state)
    changed["modules"][0]["objective"] = "A distinct new objective. " * 90
    messages = (
        exchange("before", "mastery_status", {"map": state})
        + exchange("same", "mastery_status", {"map": state})
        + exchange("changed", "mastery_status", {"map": changed})
    )
    original = deepcopy(messages)
    projected = pipeline.project_model_request(messages)
    assert messages == original
    assert expand_shared(projected) == expand_shared(original)
    assert projected[1] == original[1]
    assert "$mastery_same_value" in projected[3]["content"]


# [local patch: P-063] teaching_plan / pending_interaction field sharing.
def plan_state(note):
    """A large plan view whose text differs for every ``note``."""
    return {
        "mode": "guided",
        "course": {"overview": f"{note} course overview. " * 8},
        "modules": {
            f"m{mi}": {"strategy": f"{note} module {mi} strategy. " * 5, "minutes": 45}
            for mi in range(5)
        },
        "points": {
            f"p{i}": {
                "summary": f"{note} summary for objective {i}. " * 4,
                "depth": "apply",
                "mastery_criteria": f"{note} criteria for objective {i}. " * 3,
            }
            for i in range(60)
        },
        "updated_at": 1700000000.0,
    }


def pending_state(note):
    """A large pending interaction whose text differs for every ``note``."""
    return {
        "question_id": "q-1",
        "status": "pending",
        "answers": {f"c{i}": f"{note} learner reply {i} kept verbatim" for i in range(12)},
        "remaining_question_ids": [f"c{i}" for i in range(12)],
        "instruction": f"{note} instruction text kept verbatim. " * 8,
        "session_id": "session-1",
    }


def status_payload(note):
    return {
        "path_id": "p",
        "map": large_state(),
        "teaching_plan": plan_state(note),
        "pending_interaction": pending_state(note),
    }


def tool_payloads(messages):
    return {
        message["tool_call_id"]: json.loads(message["content"])
        for message in messages
        if message.get("role") == "tool"
    }


def test_identical_teaching_plan_and_pending_interaction_are_shared():
    payload = status_payload("same")
    messages = [
        message
        for index in range(5)
        for message in exchange(f"state{index}", "mastery_status", payload)
    ]
    original = deepcopy(messages)
    share_mastery_history(messages, len(messages))

    assert expand_shared(messages) == expand_shared(original)
    projected = tool_payloads(messages)
    # The earliest value stays a full anchor; exact repeats become references.
    assert projected["state0"]["teaching_plan"] == plan_state("same")
    assert projected["state0"]["pending_interaction"] == pending_state("same")
    for index in range(1, 5):
        assert set(projected[f"state{index}"]["teaching_plan"]) == {"$mastery_same_value"}
        assert set(projected[f"state{index}"]["pending_interaction"]) == {"$mastery_same_value"}


def test_changed_teaching_plan_or_pending_interaction_keeps_full_value_and_new_anchor():
    messages = (
        exchange("first", "mastery_status", status_payload("base"))
        + exchange("changed", "mastery_status", status_payload("changed"))
        + exchange("repeat", "mastery_status", status_payload("changed"))
    )
    original = deepcopy(messages)
    share_mastery_history(messages, len(messages))

    assert expand_shared(messages) == expand_shared(original)
    projected = tool_payloads(messages)
    # A changed plan / pending question is never collapsed onto the stale value.
    assert projected["changed"]["teaching_plan"] == plan_state("changed")
    assert projected["changed"]["pending_interaction"] == pending_state("changed")
    # Repeating the new value references that new full anchor, not the old one.
    assert projected["repeat"]["teaching_plan"]["$mastery_same_value"]["tool_call_id"] == "changed"
    assert (
        projected["repeat"]["pending_interaction"]["$mastery_same_value"]["tool_call_id"]
        == "changed"
    )


# [local patch: P-063] `next` field sharing inside mastery_status payloads.
def next_step(note, *, action="answer_pending", gate="qualitative"):
    """A large ``next`` view mirroring ``NextStep.to_dict``."""
    return {
        "action": action,
        "module_id": "m1",
        "module_name": "Fractions",
        "section_id": "s1",
        "section_name": "Part-whole",
        "knowledge_point_id": "m1k1",
        "knowledge_point_name": "Equivalent fractions",
        "knowledge_point_type": "conceptual",
        "status": "learning",
        "gate": gate,
        "mastery": 0.25,
        "threshold": 0.8,
        "reason": f"{note} reason kept verbatim for the tutor. " * 8,
        "forgetting_risk": 0.1,
        "pending_prompt": f"{note} pending prompt kept verbatim. " * 8,
        "pending_question": {
            "question_id": "q-1",
            "prompt": f"{note} learner-visible question. " * 8,
            "question_type": "free_text",
            "options": [],
        },
        "session_id": "session-1",
    }


def next_payload(note, **next_kwargs):
    return {"path_id": "p", "map": large_state(), "next": next_step(note, **next_kwargs)}


def test_identical_large_next_is_shared_and_expands_to_the_same_value():
    payload = next_payload("same")
    messages = [
        message
        for index in range(4)
        for message in exchange(f"state{index}", "mastery_status", payload)
    ]
    original = deepcopy(messages)
    share_mastery_history(messages, len(messages))

    assert expand_shared(messages) == expand_shared(original)
    projected = tool_payloads(messages)
    # The earliest value stays a full anchor; exact repeats become references.
    assert projected["state0"]["next"] == next_step("same")
    for index in range(1, 4):
        assert projected[f"state{index}"]["next"] == {
            "$mastery_same_value": {"tool_call_id": "state0", "pointer": "/next"}
        }


def test_changed_next_gate_action_or_pending_question_keeps_full_value_and_new_anchor():
    base = next_payload("base")
    gate_changed = next_payload("base", gate="quantitative")
    action_changed = next_payload("base", action="review")
    question_changed = next_payload("base")
    question_changed["next"]["pending_question"] = {
        "question_id": "q-2",
        "prompt": "A different learner-visible question. " * 8,
        "question_type": "free_text",
        "options": [],
    }
    messages = (
        exchange("base", "mastery_status", base)
        + exchange("gate", "mastery_status", gate_changed)
        + exchange("action", "mastery_status", action_changed)
        + exchange("question", "mastery_status", question_changed)
        + exchange("repeat", "mastery_status", question_changed)
    )
    original = deepcopy(messages)
    share_mastery_history(messages, len(messages))

    expanded = expand_shared(messages)
    assert expanded == expand_shared(original)
    # A changed gate / action / pending question is never collapsed onto the stale value.
    assert expanded[("tool_call_id", "gate")]["next"] == gate_changed["next"]
    assert expanded[("tool_call_id", "action")]["next"] == action_changed["next"]
    assert expanded[("tool_call_id", "question")]["next"] == question_changed["next"]
    projected = tool_payloads(messages)
    # Repeating the new value references that new full anchor, not the old one.
    assert projected["repeat"]["next"] == {
        "$mastery_same_value": {"tool_call_id": "question", "pointer": "/next"}
    }


def test_small_next_is_below_the_sharing_threshold_and_stays_inline():
    small = {"action": "complete", "gate": "qualitative", "reason": "Path complete."}
    assert len(json.dumps(small, ensure_ascii=False, sort_keys=True)) < 512
    messages = [
        message
        for index in range(3)
        for message in exchange(f"small{index}", "mastery_status", {"path_id": "p", "next": small})
    ]
    original = deepcopy(messages)
    share_mastery_history(messages, len(messages))
    assert messages == original


def test_current_snapshot_and_current_next_stay_full_while_history_references_resolve():
    payload = {"path_id": "p", "next": next_step("same")}
    history = exchange("old", "mastery_status", payload) + exchange(
        "old2", "mastery_status", payload
    )
    boundary = len(history)
    snapshot = {
        "role": "user",
        "content": _MASTERY_SNAPSHOT_NOTICE + json.dumps(payload),
        "_context_snapshot": "mastery_status_snapshot",
    }
    messages = history + [snapshot] + exchange("current", "mastery_status", payload)
    original = deepcopy(messages)
    share_mastery_history(messages, boundary)

    # Current runtime state is an anchor only: it stays byte-identical.
    assert messages[boundary:] == original[boundary:]
    assert expand_shared(messages) == expand_shared(original)
    # The historical repeat still resolves through the unchanged history.
    assert "$mastery_same_value" in messages[3]["content"]
    assert expand_shared(messages)[("tool_call_id", "old2")]["next"] == next_step("same")


def test_project_model_request_shares_large_next_without_touching_raw_input():
    from deeptutor.capabilities.mastery.pipeline import MasteryLoopPipeline

    pipeline = MasteryLoopPipeline.__new__(MasteryLoopPipeline)
    payload = {"path_id": "p", "next": next_step("same")}
    messages = exchange("before", "mastery_status", payload) + exchange(
        "same", "mastery_status", payload
    )
    original = deepcopy(messages)
    projected = pipeline.project_model_request(messages)

    assert messages == original
    assert expand_shared(projected) == expand_shared(original)
    assert projected[1] == original[1]
    assert "$mastery_same_value" in projected[3]["content"]
