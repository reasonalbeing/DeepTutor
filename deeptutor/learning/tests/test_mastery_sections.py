"""Chapter -> section -> knowledge point, and inherited mastery across a split.

These cover the two product invariants that the engine must not lose:

* chapters and sections organise only; every gate and review task is still
  keyed by one knowledge point, and neither sections nor points are capped;
* a split child of a mastered objective is mastered through an independent
  ``inherited_mastery`` authority, so its first answer cannot erase the gate,
  while no attempt, evidence or review row is copied onto it.
"""

from __future__ import annotations

import time

import pytest
from pydantic import ValidationError

from deeptutor.capabilities.mastery.tools import (
    _parse_modules,
    _plan_module_revision,
    _revise_points,
)
from deeptutor.learning import policy
from deeptutor.learning.models import (
    ErrorRecord,
    ErrorType,
    InheritedMastery,
    KnowledgePoint,
    KnowledgeType,
    LearningEvidence,
    LearningModule,
    LearningProgress,
    LearningSection,
    QuizAttempt,
    RepetitionState,
    ReviewTask,
)
from deeptutor.learning.outline_split import (
    ObjectiveSplitBlocked,
    ObjectiveSplitError,
    SplitChild,
    apply_objective_split,
    plan_objective_split,
)
from deeptutor.learning.service import LearningService
from deeptutor.learning.storage import LearningStore
from deeptutor.learning.topic_generation import (
    TopicGenerationError,
    materialize_modules,
)


def _point(kp_id: str, name: str, module_id: str = "m0", section_id: str = "s0") -> KnowledgePoint:
    return KnowledgePoint(
        id=kp_id,
        name=name,
        type=KnowledgeType.CONCEPT,
        module_id=module_id,
        section_id=section_id,
    )


def _progress() -> LearningProgress:
    module = LearningModule(
        id="m0",
        name="Chapter",
        order=0,
        objective="Assess every mechanism separately",
        sections=[LearningSection(id="s0", name="Mechanisms", order=0)],
        knowledge_points=[
            _point("kp_source", "A coarse objective"),
            _point("kp_other", "An unrelated objective"),
        ],
    )
    return LearningProgress(book_id="path", modules=[module])


def _mastered(progress: LearningProgress, kp_id: str = "kp_source", *, qualitative=False) -> None:
    kp_type = KnowledgeType.CONCEPT if qualitative else KnowledgeType.PROCEDURE
    for module in progress.modules:
        for kp in module.knowledge_points:
            if kp.id == kp_id:
                kp.type = kp_type
    progress.knowledge_types[kp_id] = kp_type
    if qualitative:
        progress.qualitative_mastery[kp_id] = True
        progress.mastery_levels[kp_id] = 1.0
    else:
        progress.mastery_levels[kp_id] = 1.0


def _with_history(progress: LearningProgress, kp_id: str = "kp_source") -> None:
    now = time.time()
    progress.quiz_attempts.append(
        QuizAttempt(
            question_id="q1",
            knowledge_point_id=kp_id,
            module_id="m0",
            is_correct=True,
            timestamp=now,
        )
    )
    progress.learning_evidence.append(
        LearningEvidence(
            question_id="q1",
            knowledge_point_id=kp_id,
            assessment_type="quiz",
            result="correct",
            timestamp=now,
        )
    )
    progress.repetition_states[kp_id] = RepetitionState(
        next_review_at=now + 86400,
        last_scheduled_at=now,
        desired_retention=0.9,
    )
    progress.review_queue.append(
        ReviewTask(
            id="task1",
            knowledge_point_id=kp_id,
            knowledge_type=KnowledgeType.PROCEDURE,
            due_at=now + 86400,
            priority=1,
            state=progress.repetition_states[kp_id],
        )
    )


# --- model and serialization shape ----------------------------------------


def test_legacy_outline_without_sections_still_loads() -> None:
    module = LearningModule(
        id="legacy",
        name="Legacy chapter",
        order=0,
        knowledge_points=[
            KnowledgePoint(
                id="kp0", name="Old point", type=KnowledgeType.CONCEPT, module_id="legacy"
            )
        ],
    )
    assert module.sections == []
    progress = LearningProgress(book_id="legacy", modules=[module])
    summary = policy.map_summary(progress)
    assert summary["modules"][0]["sections"] == []
    assert summary["modules"][0]["knowledge_points"][0]["section_id"] == ""
    assert summary["counts"]["total"] == 1


def test_section_membership_rejects_dangling_and_duplicate_section_ids() -> None:
    with pytest.raises(ValidationError, match="unknown sections"):
        LearningModule(
            id="m",
            name="M",
            order=0,
            sections=[LearningSection(id="s0", name="One", order=0)],
            knowledge_points=[_point("kp", "Point", module_id="m", section_id="missing")],
        )
    with pytest.raises(ValidationError, match="section ids must be unique"):
        LearningModule(
            id="m",
            name="M",
            order=0,
            sections=[
                LearningSection(id="s0", name="One", order=0),
                LearningSection(id="s0", name="Two", order=1),
            ],
        )


def test_map_summary_aggregates_sections_without_double_counting() -> None:
    progress = _progress()
    _mastered(progress)

    summary = policy.map_summary(progress)
    module = summary["modules"][0]
    section = module["sections"][0]

    assert summary["counts"]["total"] == 2
    assert module["total"] == 2
    assert section["total"] == 2
    assert section["mastered"] == 1
    assert section["status"] == "learning"
    # The flat mirror and the section view are the same two points, not four.
    assert {kp["id"] for kp in section["knowledge_points"]} == {
        kp["id"] for kp in module["knowledge_points"]
    }


def test_next_objective_stays_at_the_knowledge_point_level() -> None:
    progress = _progress()
    step = policy.next_objective(progress)
    assert step.knowledge_point_id == "kp_source"
    assert step.section_name == "Mechanisms"
    assert step.section_id == "s0"
    assert step.action in {"probe", "teach"}


def test_parser_groups_sections_and_keeps_more_than_seven_points() -> None:
    raw = [
        {
            "name": "Chapter",
            "objective": "One ability",
            "sections": [
                {
                    "name": "First",
                    "knowledge_points": [
                        {"name": f"Point {index}", "type": "concept"} for index in range(9)
                    ],
                },
                {"name": "Second", "knowledge_points": [{"name": "Last point"}]},
            ],
        }
    ]
    modules, error = _parse_modules(raw, "path", 0)
    assert error is None
    module = modules[0]
    assert [section.name for section in module.sections] == ["First", "Second"]
    assert len(module.knowledge_points) == 10
    assert {kp.section_id for kp in module.knowledge_points} == {
        module.sections[0].id,
        module.sections[1].id,
    }


def test_chapter_cap_remains_while_section_and_point_caps_are_gone() -> None:
    raw = [
        {
            "name": f"Region {index}",
            "knowledge_points": [{"name": f"Point {index}", "type": "concept"}],
        }
        for index in range(9)
    ]
    with pytest.raises(TopicGenerationError, match="at most 8 regions"):
        materialize_modules("topic", raw, strict=True)

    one_chapter = [
        {
            "name": "Chapter",
            "sections": [
                {
                    "name": f"Section {section}",
                    "knowledge_points": [
                        {"name": f"Point {section}-{point}", "type": "concept"}
                        for point in range(12)
                    ],
                }
                for section in range(4)
            ],
        }
    ]
    modules = materialize_modules("topic", one_chapter, strict=True)
    assert len(modules) == 1
    assert len(modules[0].sections) == 4
    assert len(modules[0].knowledge_points) == 48


# --- inherited mastery across a real split -------------------------------------


def test_split_inherits_mastery_without_copying_history() -> None:
    progress = _progress()
    _mastered(progress)
    _with_history(progress)
    attempts_before = len(progress.quiz_attempts)
    evidence_before = len(progress.learning_evidence)

    plan = plan_objective_split(
        progress,
        "kp_source",
        [
            SplitChild(name="A coarse objective", type=KnowledgeType.PROCEDURE, keep_id=True),
            SplitChild(name="First mechanism", type=KnowledgeType.PROCEDURE),
            SplitChild(name="Second mechanism", type=KnowledgeType.PROCEDURE),
        ],
    )
    assert len(plan.inherited) == 2
    assert "kp_source" not in plan.inherited
    assert plan.new_review_count == 2
    assert plan.warnings == []

    report = apply_objective_split(progress, plan)

    assert report["keep_id"] == "kp_source"
    assert len(progress.quiz_attempts) == attempts_before
    assert len(progress.learning_evidence) == evidence_before
    assert [kp.id for kp in progress.modules[0].knowledge_points] == [
        "kp_source",
        "kp_source_split1",
        "kp_source_split2",
        "kp_other",
    ]
    # The keep child owns its original mastery; no self-inheritance record.
    assert "kp_source" not in progress.inherited_mastery
    for kp_id in report["child_ids"]:
        kp = next(kp for kp in progress.modules[0].knowledge_points if kp.id == kp_id)
        assert policy.is_mastered(progress, kp)
        assert policy.objective_status(progress, kp) == "mastered"
        assert policy.display_mastery(progress, kp) > 0
        if kp_id != "kp_source":
            assert progress.inherited_mastery[kp_id].source_point_id == "kp_source"
    # The keep child owns the single original schedule; the other two get a
    # zero-count state anchored to the same due time, not copies of evidence.
    assert progress.repetition_states["kp_source"].review_count == 0
    for child in ("kp_source_split1", "kp_source_split2"):
        state = progress.repetition_states[child]
        assert state.review_count == 0
        assert state.lapse_count == 0
        assert state.next_review_at == progress.repetition_states["kp_source"].next_review_at
        assert state.last_scheduled_at is not None
    queued = {task.knowledge_point_id for task in progress.review_queue}
    assert {"kp_source", "kp_source_split1", "kp_source_split2"}.issubset(queued)


def test_first_answer_cannot_erase_inherited_mastery() -> None:
    progress = _progress()
    _mastered(progress)
    plan = plan_objective_split(
        progress,
        "kp_source",
        [
            SplitChild(name="A coarse objective", type=KnowledgeType.PROCEDURE, keep_id=True),
            SplitChild(name="First mechanism", type=KnowledgeType.PROCEDURE),
        ],
    )
    apply_objective_split(progress, plan)
    child_id = "kp_source_split1"

    service = LearningService.__new__(LearningService)
    service._apply_grade(
        progress,
        question_id="fresh-q",
        knowledge_point_id=child_id,
        module_id="m0",
        user_answer="wrong",
        expected_answer="right",
        question_type="short",
    )

    child = next(kp for kp in progress.modules[0].knowledge_points if kp.id == child_id)
    assert progress.mastery_levels[child_id] == 0.0
    assert child_id in progress.inherited_mastery
    assert policy.is_mastered(progress, child)
    assert policy.mastery_source(progress, child) == "inherited"
    assert policy.display_mastery(progress, child) > 0


def test_qualitative_mastery_is_inherited_too() -> None:
    progress = _progress()
    _mastered(progress, qualitative=True)
    plan = plan_objective_split(
        progress,
        "kp_source",
        [
            SplitChild(name="A coarse objective", type=KnowledgeType.CONCEPT, keep_id=True),
            SplitChild(name="An atomic idea", type=KnowledgeType.CONCEPT),
        ],
    )
    apply_objective_split(progress, plan)
    child = next(kp for kp in progress.modules[0].knowledge_points if kp.id.endswith("split1"))
    assert policy.is_mastered(progress, child)
    assert policy.display_mastery(progress, child) == 1.0


def test_split_of_unmastered_point_propagates_no_mastery() -> None:
    progress = _progress()
    plan = plan_objective_split(
        progress,
        "kp_source",
        [
            SplitChild(name="A coarse objective", type=KnowledgeType.CONCEPT, keep_id=True),
            SplitChild(name="A new detail"),
        ],
    )
    assert plan.inherited == {}
    assert plan.new_review_count == 0
    apply_objective_split(progress, plan)
    child = next(kp for kp in progress.modules[0].knowledge_points if kp.id.endswith("split1"))
    assert not policy.is_mastered(progress, child)
    assert policy.objective_status(progress, child) == "new"


def test_split_is_blocked_by_a_pending_question_and_by_repeating_itself() -> None:
    from deeptutor.learning.models import PendingQuestion

    progress = _progress()
    _mastered(progress)
    progress.pending_question = PendingQuestion(
        question_id="q-open",
        knowledge_point_id="kp_source",
        prompt="?",
        expected_answer="x",
    )
    with pytest.raises(ObjectiveSplitBlocked, match="unanswered question"):
        plan_objective_split(
            progress,
            "kp_source",
            [
                SplitChild(name="A coarse objective", type=KnowledgeType.PROCEDURE, keep_id=True),
                SplitChild(name="A detail"),
            ],
        )

    progress.pending_question = None
    plan = plan_objective_split(
        progress,
        "kp_source",
        [
            SplitChild(name="A coarse objective", type=KnowledgeType.PROCEDURE, keep_id=True),
            SplitChild(name="A detail"),
        ],
    )
    apply_objective_split(progress, plan)
    with pytest.raises(ObjectiveSplitBlocked, match="already split"):
        plan_objective_split(
            progress,
            "kp_source",
            [
                SplitChild(name="A coarse objective", type=KnowledgeType.PROCEDURE, keep_id=True),
                SplitChild(name="Yet another detail"),
            ],
        )


def test_split_requires_exactly_one_identity_keeper() -> None:
    progress = _progress()
    with pytest.raises(ObjectiveSplitError, match="Exactly one child"):
        plan_objective_split(
            progress,
            "kp_source",
            [SplitChild(name="A"), SplitChild(name="B")],
        )


def test_replace_modules_keeps_inheritance_for_surviving_points_only() -> None:
    progress = _progress()
    progress.inherited_mastery["kp_source"] = InheritedMastery(
        source_point_id="older", mastered=True, mastery=1.0
    )
    service = LearningService.__new__(LearningService)
    service.replace_modules(progress, [progress.modules[0].model_copy(deep=True)])
    assert "kp_source" in progress.inherited_mastery

    shorter = progress.modules[0].model_copy(
        deep=True,
        update={"knowledge_points": [_point("kp_other", "An unrelated objective")]},
    )
    service.replace_modules(progress, [shorter])
    assert progress.inherited_mastery == {}


def test_review_rows_carry_chapter_and_section_names() -> None:
    from deeptutor.api.routers.mastery_path import _review_queue

    progress = _progress()
    _mastered(progress)
    _with_history(progress)

    rows = _review_queue(progress)

    assert rows
    row = next(item for item in rows if item["knowledge_point_id"] == "kp_source")
    assert row["chapter_name"] == "Chapter"
    assert row["section_name"] == "Mechanisms"


def test_split_inherits_only_the_new_children_not_the_keep_point() -> None:
    progress = _progress()
    _mastered(progress)
    plan = plan_objective_split(
        progress,
        "kp_source",
        [
            SplitChild(name="A coarse objective", type=KnowledgeType.PROCEDURE, keep_id=True),
            SplitChild(name="First mechanism", type=KnowledgeType.PROCEDURE),
            SplitChild(name="Second mechanism", type=KnowledgeType.PROCEDURE),
        ],
    )

    # The keep child is not its own ancestor: writing an inheritance record for
    # it would let a later release erase mastery the learner actually earned.
    assert set(plan.inherited) == {"kp_source_split1", "kp_source_split2"}
    assert all(record.source_point_id == "kp_source" for record in plan.inherited.values())

    apply_objective_split(progress, plan)
    assert "kp_source" not in progress.inherited_mastery
    # Its original mastery survives untouched: the split did not move it.
    assert progress.mastery_levels["kp_source"] == 1.0


def test_inherited_child_reports_its_own_stage_not_independent_work() -> None:
    progress = _progress()
    _mastered(progress)
    _with_history(progress)
    plan = plan_objective_split(
        progress,
        "kp_source",
        [
            SplitChild(name="A coarse objective", type=KnowledgeType.PROCEDURE, keep_id=True),
            SplitChild(name="First mechanism", type=KnowledgeType.PROCEDURE),
        ],
    )
    apply_objective_split(progress, plan)
    child_id = "kp_source_split1"

    # No attempt or evidence of its own exists, so it is inherited — saying
    # "independently demonstrated" would contradict mastery_inherited.
    assert policy.learning_stage(progress, child_id) == "inherited_mastered"
    assert policy.mastery_source(progress, progress.modules[0].knowledge_points[1]) == "inherited"
    # The keep child still owns its real, independently earned attempt.
    assert policy.learning_stage(progress, "kp_source") == "independently_demonstrated"


def test_split_keep_child_may_be_renamed_and_regrouped() -> None:
    progress = _progress()
    _mastered(progress)
    _with_history(progress)
    progress.modules[0].sections.append(LearningSection(id="s1", name="Distinctions", order=1))
    plan = plan_objective_split(
        progress,
        "kp_source",
        [
            SplitChild(
                name="Conjunction and disjunction",
                type=KnowledgeType.PROCEDURE,
                section_id="s1",
                keep_id=True,
            ),
            SplitChild(name="Negation", type=KnowledgeType.PROCEDURE, section_id="s1"),
        ],
    )
    assert "kp_source" not in plan.inherited

    report = apply_objective_split(progress, plan)

    keep = next(kp for kp in progress.modules[0].knowledge_points if kp.id == "kp_source")
    # The keep child owns the id and its history — not the old coarse wording.
    assert report["keep_id"] == "kp_source"
    assert keep.name == "Conjunction and disjunction"
    assert keep.section_id == "s1"
    assert any(attempt.knowledge_point_id == "kp_source" for attempt in progress.quiz_attempts)
    assert any(event.knowledge_point_id == "kp_source" for event in progress.learning_evidence)
    assert policy.is_mastered(progress, keep)
    assert policy.display_mastery(progress, keep) > 0


def test_split_empty_section_means_unsectioned() -> None:
    progress = _progress()
    plan = plan_objective_split(
        progress,
        "kp_source",
        [
            SplitChild(name="A narrower objective", keep_id=True),
            SplitChild(name="Another narrower objective"),
        ],
    )

    apply_objective_split(progress, plan)

    keep = next(kp for kp in progress.modules[0].knowledge_points if kp.id == "kp_source")
    assert keep.name == "A narrower objective"
    assert keep.section_id == ""


def test_split_keep_child_must_keep_the_source_type() -> None:
    progress = _progress()

    with pytest.raises(ObjectiveSplitError, match="keep the source type"):
        plan_objective_split(
            progress,
            "kp_source",
            [
                SplitChild(name="A renamed keep", type=KnowledgeType.PROCEDURE, keep_id=True),
                SplitChild(name="A second child"),
            ],
        )


def _store_init_factory(root):
    def _init(self, root_arg=None):  # mirrors LearningStore.__init__ signature
        from pathlib import Path

        self._root = Path(root) / "learning"
        self._root.mkdir(parents=True, exist_ok=True)

    return _init


def test_learner_marking_inherited_point_unmastered_releases_it(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(LearningStore, "__init__", _store_init_factory(tmp_path))

    progress = _progress()
    _mastered(progress)
    plan = plan_objective_split(
        progress,
        "kp_source",
        [
            SplitChild(name="A coarse objective", type=KnowledgeType.PROCEDURE, keep_id=True),
            SplitChild(name="First mechanism", type=KnowledgeType.PROCEDURE),
        ],
    )
    apply_objective_split(progress, plan)
    learning = LearningStore()
    learning.save(progress)

    service = LearningService(learning)
    updated = service.set_learner_mastery_override(
        "path", "kp_source_split1", mastered=False, note="split was wrong"
    )

    child = next(kp for kp in updated.modules[0].knowledge_points if kp.id == "kp_source_split1")
    assert "kp_source_split1" not in updated.inherited_mastery
    assert updated.mastery_levels.get("kp_source_split1", 0.0) == 0.0
    assert policy.is_mastered(updated, child) is False
    assert policy.objective_status(updated, child) in {"new", "learning"}
    # The keep child is untouched by the sibling's release.
    assert policy.is_mastered(updated, updated.modules[0].knowledge_points[0]) is True


def test_learner_claim_supersedes_inherited_source(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(LearningStore, "__init__", _store_init_factory(tmp_path))

    progress = _progress()
    _mastered(progress)
    plan = plan_objective_split(
        progress,
        "kp_source",
        [
            SplitChild(name="A coarse objective", type=KnowledgeType.PROCEDURE, keep_id=True),
            SplitChild(name="First mechanism", type=KnowledgeType.PROCEDURE),
        ],
    )
    apply_objective_split(progress, plan)
    learning = LearningStore()
    learning.save(progress)

    updated = LearningService(learning).set_learner_mastery_override(
        "path", "kp_source_split1", mastered=True, note="I already know this"
    )

    child = next(kp for kp in updated.modules[0].knowledge_points if kp.id == "kp_source_split1")
    assert "kp_source_split1" not in updated.inherited_mastery
    assert policy.mastery_source(updated, child) == "learner"
    report = policy.objective_report(updated, "kp_source_split1")
    assert report is not None
    assert report["mastery_inherited"] is False
    assert report["mastered"] is True


def test_revise_refuses_a_point_with_earned_mastery() -> None:
    progress = _progress()
    _mastered(progress)
    _with_history(progress)
    module = next(m for m in progress.modules if m.id == "m0")

    _points, _sections, error, _resets, _rewrites = _revise_points(
        progress, module, {"remove": ["kp_source"]}
    )

    assert error is not None and "mastered" in error


def test_revise_rewrites_a_point_that_only_answered_wrong_and_cleans_it() -> None:
    progress = _progress()
    now = time.time()
    progress.mastery_levels["kp_other"] = 0.0
    progress.quiz_attempts.append(
        QuizAttempt(
            question_id="q-wrong",
            knowledge_point_id="kp_other",
            module_id="m0",
            is_correct=False,
            timestamp=now,
        )
    )
    progress.learning_evidence.append(
        LearningEvidence(
            question_id="q-wrong",
            knowledge_point_id="kp_other",
            assessment_type="quiz",
            result="incorrect",
            timestamp=now,
        )
    )
    progress.repetition_states["kp_other"] = RepetitionState(
        next_review_at=now + 86400,
        last_scheduled_at=now,
        desired_retention=0.9,
    )
    progress.review_queue.append(
        ReviewTask(
            id="task-other",
            knowledge_point_id="kp_other",
            knowledge_type=KnowledgeType.PROCEDURE,
            due_at=now + 86400,
            priority=1,
            state=progress.repetition_states["kp_other"],
        )
    )
    progress.error_records.append(
        ErrorRecord(
            id="error-other",
            question_id="q-wrong",
            knowledge_point_id="kp_other",
            module_id="m0",
            error_type=ErrorType.KNOWLEDGE_STRUCTURAL,
        )
    )

    applied, _targets, _revised, _sections, resets = _plan_module_revision(
        progress,
        {"m0": {"rewrite": [{"knowledge_point_id": "kp_other", "name": "Rewritten objective"}]}},
    )

    # A wrong attempt is practice, not proof: the rewrite goes through and the
    # learner is told which point's progress was reset.
    assert resets["m0"] == ["An unrelated objective"]
    LearningService.__new__(LearningService).replace_modules(progress, applied)
    assert all(attempt.knowledge_point_id != "kp_other" for attempt in progress.quiz_attempts)
    assert all(event.knowledge_point_id != "kp_other" for event in progress.learning_evidence)
    assert "kp_other" not in progress.repetition_states
    assert all(task.knowledge_point_id != "kp_other" for task in progress.review_queue)
    assert all(record.knowledge_point_id != "kp_other" for record in progress.error_records)


def test_revise_refuses_a_pure_inherited_child_until_it_is_released(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(LearningStore, "__init__", _store_init_factory(tmp_path))
    progress = _progress()
    _mastered(progress)
    _with_history(progress)
    plan = plan_objective_split(
        progress,
        "kp_source",
        [
            SplitChild(name="A coarse objective", type=KnowledgeType.PROCEDURE, keep_id=True),
            SplitChild(name="First mechanism", type=KnowledgeType.PROCEDURE),
        ],
    )
    apply_objective_split(progress, plan)
    learning = LearningStore()
    learning.save(progress)

    module = next(m for m in progress.modules if m.id == "m0")
    _points, _sections, error, _resets, _rewrites = _revise_points(
        progress, module, {"remove": ["kp_source_split1"]}
    )
    assert error is not None and "mastered" in error

    # The documented way out: the learner releases the inherited claim first,
    # then the point is ordinary unmastered content and can be removed.
    updated = LearningService(learning).set_learner_mastery_override(
        "path", "kp_source_split1", mastered=False, note="the split was wrong"
    )
    applied, _targets, _revised, _sections, _resets = _plan_module_revision(
        updated, {"m0": {"remove": ["kp_source_split1"]}}
    )
    remaining = {kp.id for module in applied for kp in module.knowledge_points}
    assert "kp_source_split1" not in remaining
    assert all(
        "kp_source_split1" not in kp.prerequisite_ids
        for module in applied
        for kp in module.knowledge_points
    )
    # The keep child, which owns real history, is still protected.
    current_module = next(m for m in updated.modules if m.id == "m0")
    _points, _sections, error, _resets, _rewrites = _revise_points(
        updated, current_module, {"remove": ["kp_source"]}
    )
    assert error is not None and "mastered" in error


# --- revise: sections are editable, counts are not capped ----------


def test_revise_adds_sections_and_points_without_a_seven_point_cap() -> None:
    progress = _progress()
    module = progress.modules[0]
    spec = {
        "add_sections": [{"name": "New section"}],
        "add": [{"name": f"Extra point {index}"} for index in range(8)],
    }
    points, sections, error, _resets, _rewritten = _revise_points(progress, module, spec)
    assert error is None
    assert len(points) == 2 + 8
    assert [section.name for section in sections] == ["Mechanisms", "New section"]
    assert all(point.section_id == "s0" for point in points[-8:])


def test_revise_refuses_to_delete_a_section_that_still_holds_mastered_work() -> None:
    progress = _progress()
    _mastered(progress)
    _points, _sections, error, _resets, _rewritten = _revise_points(
        progress,
        progress.modules[0],
        {"remove_sections": ["s0"]},
    )
    assert error is not None
    assert "cannot delete mastered work" in error


def test_revise_moves_a_point_to_a_new_section() -> None:
    progress = _progress()
    points, sections, error, _resets, _rewritten = _revise_points(
        progress,
        progress.modules[0],
        {
            "add_sections": [{"name": "Moved"}],
            "rewrite": [
                {
                    "knowledge_point_id": "kp_other",
                    "name": "An unrelated objective",
                    "section_id": "m0_s0",
                }
            ],
        },
    )
    assert error is None
    assert sections[1].name == "Moved"
    moved = next(point for point in points if point.name == "An unrelated objective")
    assert moved.section_id == sections[1].id
