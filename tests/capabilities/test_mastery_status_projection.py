"""P-059: the model-facing mastery map drops only a fully covered flat mirror.

The sectioned outline repeats every objective twice (``modules[].knowledge_points``
mirrors ``sections[].knowledge_points``). ``mastery_status`` content is read by the
model on nearly every turn, so the duplicate was pure input cost. These tests pin
the projection boundaries: fully covered mirrors disappear from content, the
complete payload survives on metadata, legacy/unsectioned modules keep their
mirror, no visible knowledge-point id is ever lost, the payload shrinks, and the
pre-loop snapshot still parses the projected content.
"""

from __future__ import annotations

import json

import pytest

from deeptutor.capabilities.mastery.loop import MasteryLoopCapability
from deeptutor.capabilities.mastery.tools import (
    MasteryStatusTool,
    _module_mirror_is_redundant,
    _project_status_map_for_model,
)
from deeptutor.core.context import UnifiedContext
from deeptutor.learning.models import (
    KnowledgePoint,
    LearningModule,
    LearningProgress,
    LearningSection,
)
from deeptutor.learning.service import LearningService
from deeptutor.learning.storage import LearningStore


def _sectioned_module() -> LearningModule:
    return LearningModule(
        id="m0",
        name="Sectioned chapter",
        order=0,
        sections=[
            LearningSection(id="m0s0", name="First section", order=0),
            LearningSection(id="m0s1", name="Second section", order=1),
        ],
        knowledge_points=[
            KnowledgePoint(
                id=f"m0kp{i}",
                name=f"Sectioned objective {i}",
                type="concept",
                module_id="m0",
                section_id="m0s0" if i < 2 else "m0s1",
            )
            for i in range(4)
        ],
    )


def _legacy_module() -> LearningModule:
    return LearningModule(
        id="m1",
        name="Legacy chapter",
        order=1,
        knowledge_points=[
            KnowledgePoint(
                id=f"m1kp{i}",
                name=f"Legacy objective {i}",
                type="procedure",
                module_id="m1",
            )
            for i in range(2)
        ],
    )


def _mixed_module() -> LearningModule:
    """A named section plus a legacy unsectioned point in the same module."""
    return LearningModule(
        id="m2",
        name="Mixed chapter",
        order=2,
        sections=[LearningSection(id="m2s0", name="Named section", order=0)],
        knowledge_points=[
            KnowledgePoint(
                id="m2kp0",
                name="Sectioned objective",
                type="concept",
                module_id="m2",
                section_id="m2s0",
            ),
            KnowledgePoint(
                id="m2kp1",
                name="Unsectioned legacy objective",
                type="concept",
                module_id="m2",
            ),
        ],
    )


def _install_path(tmp_path, monkeypatch, modules: list[LearningModule]) -> None:
    store = LearningStore(root=tmp_path)
    LearningService(store).save(LearningProgress(book_id="path", modules=modules))
    monkeypatch.setattr(
        "deeptutor.capabilities.mastery.tools._new_service",
        lambda: LearningService(store),
    )


def _visible_ids(map_payload: dict) -> set[str]:
    ids: set[str] = set()
    for module in map_payload["modules"]:
        for kp in module.get("knowledge_points") or []:
            ids.add(kp["id"])
        for section in module.get("sections") or []:
            for kp in section.get("knowledge_points") or []:
                ids.add(kp["id"])
    return ids


def _modules_by_id(map_payload: dict) -> dict[str, dict]:
    return {module["id"]: module for module in map_payload["modules"]}


@pytest.mark.asyncio
async def test_fully_covered_mirror_leaves_content_but_stays_on_metadata(tmp_path, monkeypatch):
    _install_path(tmp_path, monkeypatch, [_sectioned_module(), _legacy_module()])

    result = await MasteryStatusTool().execute(_mastery_path_id="path")
    assert result.success is True

    content = json.loads(result.content)
    metadata = result.metadata["mastery_status"]
    content_modules = _modules_by_id(content["map"])
    metadata_modules = _modules_by_id(metadata["map"])

    # Sectioned module: duplicate flat mirror removed from the model's view only.
    assert "knowledge_points" not in content_modules["m0"]
    assert [kp["id"] for kp in metadata_modules["m0"]["knowledge_points"]] == [
        "m0kp0",
        "m0kp1",
        "m0kp2",
        "m0kp3",
    ]
    # Every point is still visible to the model — under its named section.
    assert _visible_ids(content["map"]) == _visible_ids(metadata["map"])
    section_ids = {
        kp["id"]
        for section in content_modules["m0"]["sections"]
        for kp in section["knowledge_points"]
    }
    assert section_ids == {kp["id"] for kp in metadata_modules["m0"]["knowledge_points"]}

    # Legacy module with no sections keeps the mirror it has always had.
    assert [kp["id"] for kp in content_modules["m1"]["knowledge_points"]] == [
        "m1kp0",
        "m1kp1",
    ]

    # Counts are untouched by the projection.
    assert content["map"]["counts"] == metadata["map"]["counts"]


@pytest.mark.asyncio
async def test_unsectioned_point_keeps_the_whole_module_mirror(tmp_path, monkeypatch):
    _install_path(tmp_path, monkeypatch, [_mixed_module()])

    result = await MasteryStatusTool().execute(_mastery_path_id="path")
    module = _modules_by_id(json.loads(result.content)["map"])["m2"]

    # One uncovered (unsectioned) point is enough to retain the flat mirror, so
    # it is never hidden behind the implicit "" section.
    assert [kp["id"] for kp in module["knowledge_points"]] == ["m2kp0", "m2kp1"]
    assert _visible_ids(json.loads(result.content)["map"]) == {"m2kp0", "m2kp1"}


@pytest.mark.asyncio
async def test_projection_materially_shrinks_the_model_payload(tmp_path, monkeypatch):
    modules = [
        LearningModule(
            id=f"m{i}",
            name=f"Chapter {i}",
            order=i,
            sections=[LearningSection(id=f"m{i}s{s}", name=f"S{i}.{s}", order=s) for s in range(3)],
            knowledge_points=[
                KnowledgePoint(
                    id=f"m{i}s{s}kp{k}",
                    name=f"Objective {i}.{s}.{k} with a realistic curriculum-length title",
                    type="concept",
                    module_id=f"m{i}",
                    section_id=f"m{i}s{s}",
                )
                for s in range(3)
                for k in range(4)
            ],
        )
        for i in range(3)
    ]
    _install_path(tmp_path, monkeypatch, modules)

    result = await MasteryStatusTool().execute(_mastery_path_id="path")
    full_chars = len(json.dumps(result.metadata["mastery_status"], ensure_ascii=False))

    assert len(result.content) < full_chars * 0.8
    assert _visible_ids(json.loads(result.content)["map"]) == _visible_ids(
        result.metadata["mastery_status"]["map"]
    )


@pytest.mark.asyncio
async def test_snapshot_path_still_reads_the_projected_content(tmp_path, monkeypatch):
    _install_path(tmp_path, monkeypatch, [_sectioned_module(), _legacy_module()])
    context = UnifiedContext(
        metadata={
            "mastery_mode": True,
            "mastery_path_id": "path",
            "mastery_session_mode": "outline",
        }
    )

    block = await MasteryLoopCapability().pre_loop(context, None)
    assert block is not None
    snapshot = json.loads(block.content[block.content.index("{") :])
    modules = _modules_by_id(snapshot["map"])

    assert "knowledge_points" not in modules["m0"]
    assert _visible_ids(snapshot["map"]) == {
        "m0kp0",
        "m0kp1",
        "m0kp2",
        "m0kp3",
        "m1kp0",
        "m1kp1",
    }
    assert [kp["id"] for kp in modules["m1"]["knowledge_points"]] == ["m1kp0", "m1kp1"]


# ── pure/defensive helper behaviour ─────────────────────────────────────────


def test_projection_is_pure_and_defensive():
    payload = {
        "path_id": "p",
        "map": {
            "modules": [
                {
                    "id": "m0",
                    "sections": [
                        {
                            "id": "s0",
                            "knowledge_points": [{"id": "kp0"}, {"id": "kp1"}],
                        }
                    ],
                    "knowledge_points": [{"id": "kp0"}, {"id": "kp1"}],
                }
            ]
        },
    }
    before = json.dumps(payload, sort_keys=True)

    projected = _project_status_map_for_model(payload)

    assert projected is not payload
    assert json.dumps(payload, sort_keys=True) == before  # input never mutated
    assert "knowledge_points" not in projected["map"]["modules"][0]
    # Original map is untouched and still carries the full mirror.
    assert payload["map"]["modules"][0]["knowledge_points"] == [{"id": "kp0"}, {"id": "kp1"}]

    # Unexpected shapes pass straight through instead of raising.
    assert _project_status_map_for_model(None) is None
    assert _project_status_map_for_model([]) == []
    assert _project_status_map_for_model({"map": None}) == {"map": None}
    assert _module_mirror_is_redundant({"knowledge_points": "nope"}) is False
    assert _module_mirror_is_redundant({"knowledge_points": [{"id": "kp"}], "sections": []}) is (
        False
    )
    # An implicit "" section does not count as named coverage.
    assert (
        _module_mirror_is_redundant(
            {
                "knowledge_points": [{"id": "kp"}],
                "sections": [{"id": "", "knowledge_points": [{"id": "kp"}]}],
            }
        )
        is False
    )


def _module(points, sections) -> dict:
    return {"id": "m", "knowledge_points": points, "sections": sections}


def _section(section_id, points) -> dict:
    return {"id": section_id, "knowledge_points": points}


# Every malformed / ambiguous shape must keep the mirror (return False).
_MALFORMED_OR_AMBIGUOUS = {
    "flat-point-not-a-dict": _module(["kp0"], [_section("s0", [{"id": "kp0"}])]),
    "flat-point-missing-id": _module([{"name": "x"}], [_section("s0", [{}, {"id": "kp0"}])]),
    "flat-point-empty-id": _module([{"id": ""}], [_section("s0", [{"id": ""}])]),
    "flat-point-whitespace-id": _module([{"id": "  "}], [_section("s0", [{"id": "  "}])]),
    "flat-point-int-id": _module([{"id": 1}], [_section("s0", [{"id": 1}])]),
    "flat-point-unhashable-id": _module([{"id": ["kp"]}], [_section("s0", [{"id": ["kp"]}])]),
    "duplicate-flat-ids": _module(
        [{"id": "kp0"}, {"id": "kp0", "name": "second"}],
        [_section("s0", [{"id": "kp0"}])],
    ),
    "section-not-a-dict": _module([{"id": "kp0"}], ["s0"]),
    "section-id-int": _module([{"id": "kp0"}], [_section(1, [{"id": "kp0"}])]),
    "section-points-not-a-list": _module([{"id": "kp0"}], [{"id": "s0", "knowledge_points": None}]),
    "section-points-missing": _module([{"id": "kp0"}], [{"id": "s0"}]),
    "section-point-not-a-dict": _module([{"id": "kp0"}], [_section("s0", ["kp0"])]),
    "section-point-empty-id": _module([{"id": "kp0"}], [_section("s0", [{"id": ""}])]),
    "duplicate-covered-id-in-one-section": _module(
        [{"id": "kp0"}], [_section("s0", [{"id": "kp0"}, {"id": "kp0"}])]
    ),
    "duplicate-covered-id-across-sections": _module(
        [{"id": "kp0"}], [_section("s0", [{"id": "kp0"}]), _section("s1", [{"id": "kp0"}])]
    ),
    "extra-section-point-not-in-flat": _module(
        [{"id": "kp0"}], [_section("s0", [{"id": "kp0"}, {"id": "kp1"}])]
    ),
    "conflicting-point-payload": _module(
        [{"id": "kp0", "status": "new"}],
        [_section("s0", [{"id": "kp0", "status": "mastered"}])],
    ),
}


@pytest.mark.parametrize("module", _MALFORMED_OR_AMBIGUOUS.values(), ids=_MALFORMED_OR_AMBIGUOUS)
def test_malformed_or_ambiguous_mirrors_are_kept(module: dict):
    assert _module_mirror_is_redundant(module) is False

    payload = {"map": {"modules": [module]}}
    projected = _project_status_map_for_model(payload)

    # Projection leaves the unproven module untouched, so no id can go missing.
    assert projected["map"]["modules"][0]["knowledge_points"] == module["knowledge_points"]
    assert projected["map"]["modules"][0] == module


def test_equal_but_distinct_payloads_still_count_as_redundant():
    flat = [{"id": "kp0", "status": "new", "name": "Objective"}]
    section_points = [{"id": "kp0", "status": "new", "name": "Objective"}]

    assert flat[0] is not section_points[0]
    assert _module_mirror_is_redundant(_module(flat, [_section("s0", section_points)])) is True
