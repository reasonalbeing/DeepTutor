"""The teaching plan: what each objective covers and how far to take it.

[local patch: P-055] This module is a local addition on top of upstream 1.7.4.
Upstream has no course/lesson plan layer (verified against v1.7.5); the plan
here is deliberately separate from ``KnowledgePoint`` so it never bloats the
per-turn map, never invalidates lesson-evidence fingerprints, and can be
removed as one block on an upstream upgrade.

Semantics that must not drift:

* The plan is *input* to teaching, not an assessment. ``depth`` and
  ``mastery_criteria`` steer what the tutor explains; the engine's gate still
  decides mastery.
* A missing entry is normal. Old paths, freshly revised objectives and points
  added in conversation simply have no plan until the tutor writes one.
* Runtime learner feedback (``teaching_updates``) outranks the plan.
"""

from __future__ import annotations

import time
from typing import Any, Iterable

from deeptutor.learning.models import (
    KnowledgeType,
    LearningProgress,
    ModulePlan,
    PointPlan,
    TeachingPlan,
)

#: Bloom's revised six, in ascending order. ``recognize`` is the practical
#: floor for a mastery objective; ``create`` is the open-ended ceiling.
DEPTHS: tuple[str, ...] = (
    "recognize",
    "explain",
    "apply",
    "analyze",
    "evaluate",
    "create",
)

DEPTH_ALIASES: dict[str, str] = {
    "remember": "recognize",
    "recall": "recognize",
    "recognise": "recognize",
    "know": "recognize",
    "understand": "explain",
    "comprehend": "explain",
    "interpret": "explain",
    "describe": "explain",
    "use": "apply",
    "implement": "apply",
    "execute": "apply",
    "differentiate": "analyze",
    "compare": "analyze",
    "judge": "evaluate",
    "assess": "evaluate",
    "design": "create",
    "construct": "create",
    "识记": "recognize",
    "记忆": "recognize",
    "了解": "recognize",
    "知道": "recognize",
    "理解": "explain",
    "解释": "explain",
    "说明": "explain",
    "应用": "apply",
    "运用": "apply",
    "分析": "analyze",
    "评价": "evaluate",
    "评估": "evaluate",
    "创造": "create",
    "设计": "create",
}

#: Default depth per knowledge type. The engine already treats memory /
#: procedure as quantitative and concept / design as qualitative; the default
#: depth mirrors that split so a plan entry is useful even when the model only
#: gives a summary.
_TYPE_DEPTH: dict[str, str] = {
    KnowledgeType.MEMORY.value: "recognize",
    KnowledgeType.PROCEDURE.value: "apply",
    KnowledgeType.CONCEPT.value: "explain",
    KnowledgeType.DESIGN.value: "create",
}

_MAX_OVERVIEW = 300
_MAX_STRATEGY = 300
_MAX_COMPLETION = 200
_MAX_UNIT_STRATEGY = 200
_MAX_SUMMARY = 160
_MAX_CRITERIA = 160
_MAX_NOTE = 120
_MAX_ASSESSMENT_ITEMS = 6
_MAX_ASSESSMENT_ITEM = 120


def _clip(value: Any, limit: int) -> str:
    """Collapse whitespace and hard-cap a free-text field."""
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def _text_list(value: Any, *, limit: int, item_limit: int) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in value:
        text = _clip(item, item_limit)
        if text and text not in seen:
            seen.add(text)
            out.append(text)
        if len(out) >= limit:
            break
    return out


def normalize_depth(value: Any, fallback: str = "") -> str:
    text = str(value or "").strip().lower()
    if not text:
        return fallback if fallback in DEPTHS else ""
    if text in DEPTHS:
        return text
    return DEPTH_ALIASES.get(text, fallback if fallback in DEPTHS else "")


def depth_for_type(kp_type: Any) -> str:
    raw = getattr(kp_type, "value", kp_type)
    return _TYPE_DEPTH.get(str(raw or ""), "explain")


def normalize_point(raw: Any, *, kp_type: Any = None) -> PointPlan | None:
    """Read one model- or client-authored point plan; ``None`` when empty."""
    if isinstance(raw, str):
        raw = {"summary": raw}
    if not isinstance(raw, dict):
        return None
    summary = _clip(raw.get("summary") or raw.get("what") or raw.get("description"), _MAX_SUMMARY)
    criteria = _clip(
        raw.get("mastery_criteria") or raw.get("criteria") or raw.get("standard"),
        _MAX_CRITERIA,
    )
    note = _clip(raw.get("note") or raw.get("teaching_note"), _MAX_NOTE)
    depth = normalize_depth(raw.get("depth") or raw.get("bloom_level"), depth_for_type(kp_type))
    try:
        minutes = int(raw.get("minutes") or raw.get("estimated_minutes") or 0)
    except (TypeError, ValueError):
        minutes = 0
    minutes = max(0, min(240, minutes))
    if not summary and not criteria and not note:
        return None
    return PointPlan(
        summary=summary,
        depth=depth,
        mastery_criteria=criteria,
        note=note,
        minutes=minutes,
    )


def normalize_module(raw: Any) -> ModulePlan | None:
    if isinstance(raw, str):
        raw = {"strategy": raw}
    if not isinstance(raw, dict):
        return None
    strategy = _clip(
        raw.get("strategy") or raw.get("teaching_strategy") or raw.get("summary"),
        _MAX_UNIT_STRATEGY,
    )
    try:
        minutes = int(raw.get("minutes") or raw.get("estimated_minutes") or 0)
    except (TypeError, ValueError):
        minutes = 0
    minutes = max(0, min(600, minutes))
    if not strategy and not minutes:
        return None
    return ModulePlan(strategy=strategy, minutes=minutes)


def _course_fields(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    fields: dict[str, Any] = {
        "overview": _clip(raw.get("overview") or raw.get("description"), _MAX_OVERVIEW),
        "strategy": _clip(
            raw.get("strategy") or raw.get("overall_strategy") or raw.get("approach"),
            _MAX_STRATEGY,
        ),
        "completion": _clip(
            raw.get("completion")
            or raw.get("completion_criteria")
            or raw.get("graduation_criteria"),
            _MAX_COMPLETION,
        ),
    }
    assessment = _text_list(
        raw.get("assessment") or raw.get("assessment_methods"),
        limit=_MAX_ASSESSMENT_ITEMS,
        item_limit=_MAX_ASSESSMENT_ITEM,
    )
    if assessment:
        fields["assessment"] = assessment
    return {key: value for key, value in fields.items() if value}


def build_plan(
    course: Any = None,
    modules: dict[str, Any] | None = None,
    points: dict[str, Any] | None = None,
) -> TeachingPlan | None:
    """Build a plan from already-normalized or raw payloads."""
    plan = TeachingPlan(**_course_fields(course))
    for module_id, raw in (modules or {}).items():
        entry = raw if isinstance(raw, ModulePlan) else normalize_module(raw)
        if entry is not None:
            plan.modules[str(module_id)] = entry
    for kp_id, raw in (points or {}).items():
        entry = raw if isinstance(raw, PointPlan) else normalize_point(raw)
        if entry is not None:
            plan.points[str(kp_id)] = entry
    return plan if plan.has_content() else None


def merge_plan(
    base: TeachingPlan | None,
    *,
    course: Any = None,
    modules: dict[str, Any] | None = None,
    points: dict[str, Any] | None = None,
    drop_points: Iterable[str] = (),
    drop_modules: Iterable[str] = (),
) -> TeachingPlan:
    """Upsert semantics: a supplied entry replaces that entry whole."""
    plan = base.model_copy(deep=True) if base is not None else TeachingPlan()
    for key, value in _course_fields(course).items():
        setattr(plan, key, value)
    for module_id, raw in (modules or {}).items():
        entry = raw if isinstance(raw, ModulePlan) else normalize_module(raw)
        if entry is not None:
            plan.modules[str(module_id)] = entry
    for kp_id, raw in (points or {}).items():
        entry = raw if isinstance(raw, PointPlan) else normalize_point(raw)
        if entry is not None:
            plan.points[str(kp_id)] = entry
    for kp_id in drop_points:
        plan.points.pop(str(kp_id), None)
    for module_id in drop_modules:
        plan.modules.pop(str(module_id), None)
    plan.version = int(plan.version or 1) + 1
    plan.updated_at = time.time()
    return plan


def reconcile(plan: TeachingPlan | None, progress: LearningProgress) -> TeachingPlan | None:
    """Drop entries whose objective or module no longer exists."""
    if plan is None:
        return None
    module_ids = {module.id for module in progress.modules}
    point_ids = {point.id for module in progress.modules for point in module.knowledge_points}
    cleaned = plan.model_copy(deep=True)
    cleaned.modules = {
        module_id: entry for module_id, entry in cleaned.modules.items() if module_id in module_ids
    }
    cleaned.points = {kp_id: entry for kp_id, entry in cleaned.points.items() if kp_id in point_ids}
    return cleaned if cleaned.has_content() else None


def _point_type_map(progress: LearningProgress) -> dict[str, str]:
    return {
        point.id: str(getattr(point.type, "value", point.type))
        for module in progress.modules
        for point in module.knowledge_points
    }


def _entry_payload(entry: PointPlan, *, minimal: bool) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    if entry.summary:
        payload["summary"] = entry.summary
    if entry.depth:
        payload["depth"] = entry.depth
    if not minimal:
        if entry.mastery_criteria:
            payload["mastery_criteria"] = entry.mastery_criteria
        if entry.note:
            payload["note"] = entry.note
        if entry.minutes:
            payload["minutes"] = entry.minutes
    return payload


def plan_payload(
    plan: TeachingPlan | None,
    progress: LearningProgress,
    *,
    mode: str,
    point_ids: Iterable[str] = (),
    include_all_points: bool = False,
    minimal_all: bool = True,
) -> dict[str, Any] | None:
    """The plan view injected into a turn or returned to the dashboard.

    Full text is only ever expanded for the objectives this turn actually
    touches; an outline turn gets every objective as ``summary + depth`` so it
    can keep a rewrite consistent without paying for the whole plan.
    """
    if plan is None or not plan.has_content():
        return None
    valid_points = {point.id for module in progress.modules for point in module.knowledge_points}
    valid_modules = {module.id for module in progress.modules}
    module_of = {
        point.id: module.id for module in progress.modules for point in module.knowledge_points
    }
    selected = {str(kp_id) for kp_id in point_ids if str(kp_id) in valid_points}
    points: dict[str, Any] = {}
    if include_all_points:
        types = _point_type_map(progress)
        for kp_id, entry in plan.points.items():
            if kp_id not in valid_points:
                continue
            payload = _entry_payload(entry, minimal=minimal_all)
            payload.setdefault("depth", depth_for_type(types.get(kp_id)))
            points[kp_id] = payload
    else:
        for kp_id in selected:
            entry = plan.points.get(kp_id)
            if entry is not None:
                points[kp_id] = _entry_payload(entry, minimal=False)
    module_ids = valid_modules if include_all_points else {module_of[kp_id] for kp_id in selected}
    modules = {
        module_id: {
            key: value
            for key, value in {
                "strategy": entry.strategy,
                "minutes": entry.minutes,
            }.items()
            if value
        }
        for module_id, entry in plan.modules.items()
        if module_id in module_ids and entry.strategy
    }
    course = {
        key: value
        for key, value in {
            "overview": plan.overview,
            "strategy": plan.strategy,
            "assessment": plan.assessment,
            "completion": plan.completion,
        }.items()
        if value
    }
    if not course and not points and not modules:
        return None
    return {
        "mode": mode,
        "course": course,
        "modules": modules,
        "points": points,
        "updated_at": plan.updated_at,
    }


def point_context(plan: TeachingPlan | None, kp_id: str) -> dict[str, Any]:
    """Compact plan context for lesson preparation; empty when unplanned."""
    entry = plan.points.get(str(kp_id)) if plan is not None else None
    if entry is None:
        return {}
    return {
        key: value
        for key, value in {
            "summary": entry.summary,
            "depth": entry.depth,
            "mastery_criteria": entry.mastery_criteria,
            "note": entry.note,
        }.items()
        if value
    }


__all__ = [
    "DEPTHS",
    "build_plan",
    "depth_for_type",
    "merge_plan",
    "normalize_depth",
    "normalize_module",
    "normalize_point",
    "plan_payload",
    "point_context",
    "reconcile",
]
