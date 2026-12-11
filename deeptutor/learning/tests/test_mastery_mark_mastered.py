"""The learner's own mastery claim is a tool, not a quiz detour.

``mastery_mark_mastered`` exists because the engine always had three mastery
sources (``system`` / ``inherited`` / ``learner``) and only two of them had a
way in: the assessed gate needs a quiz or an explanation, inheritance comes
from splitting an outline. A learner who already knows a point — or simply asks
to skip it — had no supported move, so the tutor had no honest way to record a
sentence the learner had just said out loud.

These tests pin the two things that make the tool safe: it writes a *claim*
(never evidence, never a gate pass) but still enters the ordinary review
rotation on the same first interval a just-passed point gets, and it can be
withdrawn — removing that schedule with it.
"""

from __future__ import annotations

import json

import pytest

from deeptutor.capabilities.mastery.mode import MODES, OUTLINE, tool_is_allowed
from deeptutor.learning.policy import (
    find_knowledge_point,
    is_assessed_mastered,
    is_mastered,
    mastery_source,
)
from deeptutor.learning.storage import LearningStore
from deeptutor.tools.mastery_tool import MasteryBuildTool, MasteryMarkMasteredTool


@pytest.fixture
def path_id(tmp_path, monkeypatch):
    def _init(self, root_arg=None):
        from pathlib import Path

        self._root = Path(tmp_path) / "learning"
        self._root.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(LearningStore, "__init__", _init)
    return "test_path"


async def _build(path_id) -> list[dict]:
    payload = json.loads(
        (
            await MasteryBuildTool().execute(
                _mastery_path_id=path_id,
                _mastery_session_mode=OUTLINE,
                path_name="动力气象",
                modules=[
                    {
                        "name": "基本方程组",
                        "objective": "写出旋转坐标系下的控制方程组",
                        "knowledge_points": [
                            {"name": "科里奥利力", "type": "concept"},
                            {"name": "连续方程", "type": "procedure"},
                        ],
                    }
                ],
            )
        ).content
    )
    return payload["map"]["modules"][0]["knowledge_points"]


def _point(path_id: str, kp_id: str):
    progress = LearningStore().load(path_id)
    assert progress is not None
    kp, _module_id, _module_name = find_knowledge_point(progress, kp_id)
    assert kp is not None
    return progress, kp


async def _mark(path_id: str, kp_id: str, **kwargs):
    return await MasteryMarkMasteredTool().execute(
        _mastery_path_id=path_id,
        _mastery_session_mode=OUTLINE,
        knowledge_point_id=kp_id,
        **kwargs,
    )


@pytest.mark.asyncio
async def test_marking_records_a_claim_and_writes_no_evidence(path_id):
    points = await _build(path_id)
    kp_id = points[0]["id"]

    result = await _mark(path_id, kp_id, note="本科气象学过")

    assert result.success is True
    payload = json.loads(result.content)
    assert payload["knowledge_point_id"] == kp_id
    assert payload["mastered"] is True
    assert payload["mastery_source"] == "learner"
    assert payload["override_note"] == "本科气象学过"

    progress, kp = _point(path_id, kp_id)
    assert is_mastered(progress, kp)
    # No assessment was taken: every evidence channel stays empty.
    assert is_assessed_mastered(progress, kp) is False
    assert progress.quiz_attempts == []
    assert progress.learning_evidence == []
    assert progress.mastery_levels == {}
    assert progress.qualitative_mastery == {}
    assert progress.feynman_explanations == {}
    # …but the point is in the ordinary review rotation, not parked.
    assert kp_id in progress.repetition_states
    assert [t.knowledge_point_id for t in progress.review_queue] == [kp_id]
    assert payload["review_scheduled"] is True
    assert payload["review_due_at"] == progress.repetition_states[kp_id].next_review_at


@pytest.mark.asyncio
async def test_the_review_schedule_is_the_one_a_just_passed_point_gets(path_id):
    """Marking must not invent a second scheduling rule.

    Same initial state for the knowledge type, advanced once as a successful
    retrieval — exactly what ``mastery_grade`` / ``mastery_assess`` leave behind
    when they clear a gate.
    """
    from deeptutor.learning.review_strategy import scheduler_for_progress

    points = await _build(path_id)
    kp_id = points[1]["id"]  # procedure
    await _mark(path_id, kp_id)

    progress, kp = _point(path_id, kp_id)
    scheduler = scheduler_for_progress(progress)
    expected = scheduler.schedule_next(
        scheduler.get_initial_state(kp.type, desired_retention=progress.desired_retention),
        kp.type,
        True,
    )
    actual = progress.repetition_states[kp_id]
    assert actual.interval_index == expected.interval_index
    assert actual.stability == pytest.approx(expected.stability)
    assert actual.desired_retention == pytest.approx(expected.desired_retention)
    assert actual.next_review_at > __import__("time").time()
    # It is eligible for a review sitting, which only mastered points are.
    from deeptutor.learning.policy import reviewable_tasks

    assert kp_id in {task.knowledge_point_id for task in reviewable_tasks(progress)}


@pytest.mark.asyncio
async def test_the_claim_advances_the_route_to_the_next_objective(path_id):
    points = await _build(path_id)
    payload = json.loads((await _mark(path_id, points[0]["id"])).content)
    assert payload["next"]["knowledge_point_id"] == points[1]["id"]


@pytest.mark.asyncio
async def test_it_defaults_to_the_current_next_objective(path_id):
    points = await _build(path_id)
    payload = json.loads(
        (
            await MasteryMarkMasteredTool().execute(
                _mastery_path_id=path_id,
                _mastery_session_mode=OUTLINE,
            )
        ).content
    )
    assert payload["knowledge_point_id"] == points[0]["id"]
    assert payload["mastery_source"] == "learner"


@pytest.mark.asyncio
async def test_withdrawing_the_claim_returns_the_objective_to_its_gate(path_id):
    points = await _build(path_id)
    kp_id = points[0]["id"]
    await _mark(path_id, kp_id, note="可能记混了")

    # A model that sends the flag as a string must not be read as truthy.
    payload = json.loads((await _mark(path_id, kp_id, mastered="false")).content)

    assert payload["mastered"] is False
    assert payload["mastery_source"] == ""
    assert payload["override_note"] == ""
    assert payload["review_scheduled"] is False
    progress, kp = _point(path_id, kp_id)
    assert is_mastered(progress, kp) is False
    assert kp_id not in progress.learner_mastery_overrides
    # The schedule the mark created goes with it.
    assert kp_id not in progress.repetition_states
    assert progress.review_queue == []


@pytest.mark.asyncio
async def test_withdrawing_a_claim_does_not_hide_mastery_it_did_not_grant(path_id):
    """Clearing a claim must report the mastery that remains, not deny it."""
    from deeptutor.learning.models import QuizAttempt

    points = await _build(path_id)
    kp_id = points[1]["id"]  # procedure: the assessed gate is the score
    progress = LearningStore().load(path_id)
    assert progress is not None
    progress.mastery_levels[kp_id] = 1.0
    progress.quiz_attempts.append(
        QuizAttempt(
            question_id=f"q-{kp_id}",
            knowledge_point_id=kp_id,
            module_id=progress.modules[0].id,
            is_correct=True,
        )
    )
    LearningStore().save(progress)

    payload = json.loads((await _mark(path_id, kp_id, mastered=False)).content)
    # Nothing to withdraw — the call is still a success, and it says why.
    assert payload["mastered"] is True
    assert payload["mastery_source"] == "system"
    assert "other grounds" in payload["instruction"]


@pytest.mark.asyncio
async def test_an_unknown_objective_is_refused(path_id):
    await _build(path_id)
    result = await _mark(path_id, "no_such_point")
    assert result.success is False
    assert "Unknown objective" in result.content


@pytest.mark.asyncio
async def test_an_unbuilt_path_is_refused():
    result = await MasteryMarkMasteredTool().execute(
        _mastery_path_id="test_path",
        _mastery_session_mode=OUTLINE,
    )
    assert result.success is False
    assert "mastery_build" in result.content


def test_the_claim_is_available_in_every_mode():
    """A fact about the learner's own knowledge does not depend on the sitting."""
    for mode in MODES:
        assert tool_is_allowed("mastery_mark_mastered", mode), mode
