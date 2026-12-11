"""Split one coarse mastery objective into independently assessed children.

This module is the engine contract behind the outline migration. It is a pure
in-memory plan/apply pair: the migration tool decides *whether* to write, this
code decides *what* a correct split means. It never touches a store.

The product rules it encodes:

* Knowledge points remain the only teaching / assessment / mastery / review
  unit. A split produces several atomic points, never a section with a gate.
* Exactly one child keeps the source id (``keep_id``). It therefore keeps the
  source's attempts, errors, learning evidence, question-bank links, repetition
  state and review task exactly where they are — nothing is copied or repointed.
  What it keeps is the identity and its history, not the old name or section: the
  keep child is renamed and regrouped like any other child, so one coarse
  objective can become several narrow ones instead of leaving one wide point
  behind under its original label.
* Every other child is a new id. When the source was mastered, each such child
  receives an :class:`~deeptutor.learning.models.InheritedMastery` authority.
  That is independent of ``mastery_levels``, so the child's first answer cannot
  erase it by recomputing a score from empty attempt history.
* A mastered non-keep child also gets its own ``RepetitionState`` with zero
  historical counts and the source's due-time anchors. It becomes reviewable on
  its own, without duplicating the source's evidence or inflating review counts.
* A source that was not mastered propagates no mastery. Its children start as
  new points (the keep child merely retains whatever history it already had).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time

from deeptutor.learning import policy
from deeptutor.learning.models import (
    InheritedMastery,
    KnowledgePoint,
    KnowledgeType,
    LearningModule,
    LearningProgress,
    RepetitionState,
)


class ObjectiveSplitError(ValueError):
    """A split that cannot be applied without losing or inventing state."""


class ObjectiveSplitBlocked(ObjectiveSplitError):
    """A split blocked by an outstanding question or an already-split source."""


@dataclass(frozen=True)
class SplitChild:
    """One requested child of a coarse objective.

    ``keep_id`` marks the one child that keeps the source's identity — and with
    it the source's attempts, evidence and review task — but not necessarily its
    name or section; both may change so the kept child becomes narrow too.
    Names are required because a child must be a concrete, independently
    assessable unit; ``id`` is used for the non-keep children (minted when
    omitted).
    """

    name: str
    type: KnowledgeType = KnowledgeType.CONCEPT
    section_id: str = ""
    keep_id: bool = False
    id: str = ""


@dataclass
class ObjectiveSplitPlan:
    source_id: str
    module_id: str
    keep_id: str
    children: list[KnowledgePoint]
    inherited: dict[str, InheritedMastery] = field(default_factory=dict)
    new_review_states: dict[str, RepetitionState] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def new_review_count(self) -> int:
        """How many independent review items the split adds (dry-run reports it)."""
        return len(self.new_review_states)


def _find_source(
    progress: LearningProgress, source_id: str
) -> tuple[LearningModule, KnowledgePoint, int]:
    for module in progress.modules:
        for index, point in enumerate(module.knowledge_points):
            if point.id == source_id:
                return module, point, index
    raise ObjectiveSplitError(f"Unknown objective {source_id!r} on this path")


def _reserved_ids(progress: LearningProgress) -> set[str]:
    ids = {kp.id for module in progress.modules for kp in module.knowledge_points}
    ids.update(progress.mastery_levels)
    ids.update(progress.knowledge_types)
    ids.update(progress.qualitative_mastery)
    ids.update(progress.repetition_states)
    ids.update(progress.inherited_mastery)
    ids.update(attempt.knowledge_point_id for attempt in progress.quiz_attempts)
    ids.update(record.knowledge_point_id for record in progress.error_records)
    ids.update(task.knowledge_point_id for task in progress.review_queue)
    ids.update(event.knowledge_point_id for event in progress.learning_evidence)
    ids.discard("")
    return ids


def _blocking_questions(progress: LearningProgress, source_id: str) -> list[str]:
    pending = progress.pending_question
    if pending is None:
        return []
    leaves = pending.questions or [pending]
    return [question.question_id for question in leaves if question.knowledge_point_id == source_id]


def plan_objective_split(
    progress: LearningProgress,
    source_id: str,
    children: list[SplitChild],
    *,
    now: float | None = None,
) -> ObjectiveSplitPlan:
    """Validate a split and compute the state it would create.

    Pure: ``progress`` is only read. Raises :class:`ObjectiveSplitBlocked` for an
    outstanding question on the source or an already-split source, so a caller
    cannot turn an unsafe migration into silent state loss.
    """
    moment = time.time() if now is None else now
    module, source, index = _find_source(progress, source_id)
    if len(children) < 2:
        raise ObjectiveSplitError("A split needs at least two children")

    if any(record.source_point_id == source_id for record in progress.inherited_mastery.values()):
        raise ObjectiveSplitBlocked(
            f"Objective {source_id!r} was already split; apply each split once"
        )

    blocking = _blocking_questions(progress, source_id)
    if blocking:
        raise ObjectiveSplitBlocked(
            "An unanswered question is still attached to this objective: " + ", ".join(blocking)
        )

    keep_children = [child for child in children if child.keep_id]
    if len(keep_children) != 1:
        raise ObjectiveSplitError("Exactly one child must keep the source id")
    keep_child = keep_children[0]
    # The keep child retains the source id and therefore its whole history. It
    # is not pinned to the old wording or grouping: a split exists to replace a
    # coarse label with narrower ones, so both are free to change.
    if keep_child.type != source.type:
        raise ObjectiveSplitError("The child that keeps the source id must keep the source type")

    section_ids = {section.id for section in module.sections}
    reserved = _reserved_ids(progress)
    planned: list[KnowledgePoint] = []
    used_ids: set[str] = set()
    for child_index, child in enumerate(children):
        name = child.name.strip()
        if len(name) < 2:
            raise ObjectiveSplitError("Every split child needs a name of at least two characters")
        if child.section_id and child.section_id not in section_ids:
            raise ObjectiveSplitError(
                f"Unknown section {child.section_id!r} in chapter {module.name!r}"
            )
        if child.keep_id:
            child_id = source.id
        elif child.id.strip():
            child_id = child.id.strip()
            if child_id in reserved or child_id in used_ids:
                raise ObjectiveSplitError(f"Split child id {child_id!r} is already in use")
        else:
            child_id = f"{source.id}_split{child_index}"
            suffix = 2
            while child_id in reserved or child_id in used_ids:
                child_id = f"{source.id}_split{child_index}_{suffix}"
                suffix += 1
        used_ids.add(child_id)
        planned.append(
            KnowledgePoint(
                id=child_id,
                name=name,
                type=child.type,
                module_id=module.id,
                # Empty means unsectioned, exactly as the caller asked. Nothing
                # is silently moved into the source section: a split may regroup
                # its children freely, including the one that keeps the id.
                section_id=child.section_id,
                # Children inherit the sequence and sources the plan copied
                # from the source; the keep child's own visual tasks are kept
                # too, because its history (and the tasks it already passed)
                # stays attached to the same id.
                prerequisite_ids=list(source.prerequisite_ids),
                topic_source_ids=list(source.topic_source_ids),
                required_visual_tasks=(list(source.required_visual_tasks) if child.keep_id else []),
            )
        )

    inherited: dict[str, InheritedMastery] = {}
    if policy.is_mastered(progress, source):
        assessed = policy.is_assessed_mastered(progress, source)
        mastery_source = "system" if assessed else "learner"
        snapshot = policy.display_mastery(progress, source)
        qualitative = bool(progress.qualitative_mastery.get(source.id, False))
        for child in planned:
            if child.id == source.id:
                # The child that keeps the old id already owns the original
                # mastery state (score, qualitative pass or learner claim).
                # Writing an inheritance record for it would make it its own
                # ancestor and let a later release erase earned evidence.
                continue
            inherited[child.id] = InheritedMastery(
                source_point_id=source.id,
                origin="split",
                mastered=True,
                mastery_source=mastery_source,
                mastery=snapshot,
                qualitative=qualitative,
                created_at=moment,
            )

    new_states: dict[str, RepetitionState] = {}
    warnings: list[str] = []
    parent_state = progress.repetition_states.get(source.id)
    if inherited:
        if parent_state is not None:
            for child in planned:
                if child.id == source.id:
                    continue
                new_states[child.id] = RepetitionState(
                    interval_index=0,
                    consecutive_correct=0,
                    consecutive_wrong=0,
                    next_review_at=parent_state.next_review_at,
                    difficulty=0.3,
                    stability=0.0,
                    retrievability=1.0,
                    desired_retention=parent_state.desired_retention,
                    review_count=0,
                    lapse_count=0,
                    last_review_at=None,
                    last_scheduled_at=(
                        parent_state.last_scheduled_at or parent_state.next_review_at
                    ),
                    scheduled_after_failure=False,
                )
        else:
            warnings.append(
                "The source objective had no repetition state; inherited children "
                "will not appear in the review queue until they gain their own evidence."
            )

    return ObjectiveSplitPlan(
        source_id=source.id,
        module_id=module.id,
        keep_id=source.id,
        children=planned,
        inherited=inherited,
        new_review_states=new_states,
        warnings=warnings,
    )


def apply_objective_split(progress: LearningProgress, plan: ObjectiveSplitPlan) -> dict:
    """Apply a validated plan to *progress* in memory and return a report.

    No attempt, error, learning-evidence or question-bank row is created or
    copied. The keep child reuses the source id, so every existing reference to
    that id remains valid, while its new name and section come from the plan —
    the point is renamed and regrouped, not merely relabelled back to the source.
    The other children carry only inherited mastery and their own zero-count
    review state.
    """
    module, _source, index = _find_source(progress, plan.source_id)
    if module.id != plan.module_id:
        raise ObjectiveSplitError(
            f"Objective {plan.source_id!r} moved to another chapter since planning"
        )
    for child in plan.children:
        progress.knowledge_types[child.id] = child.type

    # Replace the source object with the planned one. History is keyed by the
    # id, so the keep child's attempts/evidence/review rows stay attached even
    # though its name and section are the new ones.
    module.knowledge_points[index : index + 1] = list(plan.children)

    if plan.inherited:
        progress.inherited_mastery.update(plan.inherited)
    if plan.new_review_states:
        progress.repetition_states.update(plan.new_review_states)
        from deeptutor.learning.review_strategy import scheduler_for_progress

        progress.review_queue = scheduler_for_progress(progress).build_review_queue(progress)

    progress.updated_at = time.time()
    return {
        "source_point_id": plan.source_id,
        "keep_id": plan.keep_id,
        "child_ids": [child.id for child in plan.children],
        "inherited_mastery_count": len(plan.inherited),
        "new_review_state_count": len(plan.new_review_states),
        "review_queue_size": len(progress.review_queue),
        "warnings": list(plan.warnings),
    }


__all__ = [
    "ObjectiveSplitBlocked",
    "ObjectiveSplitError",
    "ObjectiveSplitPlan",
    "SplitChild",
    "apply_objective_split",
    "plan_objective_split",
]
