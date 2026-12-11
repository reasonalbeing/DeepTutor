"""The migrated-outline notice is mastery-only, versioned and not repeated."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from deeptutor.capabilities.mastery import notices


class _SessionStore:
    def __init__(self, preferences: dict):
        self._preferences = preferences

    async def get_session(self, session_id: str):
        return {"id": session_id, "preferences": self._preferences}


def _context(session_id: str = "ses_mastery", path_id: str = "path1"):
    return SimpleNamespace(session_id=session_id, metadata={"mastery_path_id": path_id})


@pytest.mark.asyncio
async def test_notice_is_attached_once_per_session_and_version(monkeypatch) -> None:
    notices.reset_announced_for_tests()
    monkeypatch.setattr(
        "deeptutor.services.session.get_session_store",
        lambda: _SessionStore({notices.OUTLINE_NOTICE_KEY: {"version": "v1"}}),
    )
    monkeypatch.setattr(
        "deeptutor.learning.storage.LearningStore.list_session_ids",
        lambda self, path_id: ["ses_mastery"],
    )

    first = _context()
    await notices.attach_outline_notice(first)
    assert first.metadata["mastery_outline_notice"]["version"] == "v1"

    repeated = _context()
    await notices.attach_outline_notice(repeated)
    assert "mastery_outline_notice" not in repeated.metadata

    new_version = _context()
    monkeypatch.setattr(
        "deeptutor.services.session.get_session_store",
        lambda: _SessionStore({notices.OUTLINE_NOTICE_KEY: {"version": "v2"}}),
    )
    await notices.attach_outline_notice(new_version)
    assert new_version.metadata["mastery_outline_notice"]["version"] == "v2"


@pytest.mark.asyncio
async def test_notice_requires_membership_and_respects_acknowledgement(monkeypatch) -> None:
    notices.reset_announced_for_tests()
    monkeypatch.setattr(
        "deeptutor.services.session.get_session_store",
        lambda: _SessionStore({notices.OUTLINE_NOTICE_KEY: {"version": "v1"}}),
    )
    monkeypatch.setattr(
        "deeptutor.learning.storage.LearningStore.list_session_ids",
        lambda self, path_id: ["another_session"],
    )
    outsider = _context(session_id="ses_chat")
    await notices.attach_outline_notice(outsider)
    assert "mastery_outline_notice" not in outsider.metadata

    monkeypatch.setattr(
        "deeptutor.learning.storage.LearningStore.list_session_ids",
        lambda self, path_id: ["ses_mastery"],
    )
    monkeypatch.setattr(
        "deeptutor.services.session.get_session_store",
        lambda: _SessionStore(
            {notices.OUTLINE_NOTICE_KEY: {"version": "v1", "acknowledged": True}}
        ),
    )
    acknowledged = _context()
    await notices.attach_outline_notice(acknowledged)
    assert "mastery_outline_notice" not in acknowledged.metadata


@pytest.mark.asyncio
async def test_a_session_without_the_preference_gets_nothing(monkeypatch) -> None:
    notices.reset_announced_for_tests()
    monkeypatch.setattr(
        "deeptutor.services.session.get_session_store",
        lambda: _SessionStore({"mastery_session_mode": "study"}),
    )
    context = _context()
    await notices.attach_outline_notice(context)
    assert "mastery_outline_notice" not in context.metadata


def test_prompt_assembler_adds_the_notice_block_only_when_present() -> None:
    import yaml
    from pathlib import Path

    from deeptutor.capabilities.mastery.pipeline import MasteryPromptAssembler

    root = Path(__file__).resolve().parents[3]
    prompts = yaml.safe_load(
        (
            root / "deeptutor" / "capabilities" / "mastery" / "prompts" / "en" / "mastery_loop.yaml"
        ).read_text(encoding="utf-8")
    )
    assembler = MasteryPromptAssembler(prompts=prompts, language="en")

    with_notice = _context()
    with_notice.metadata["mastery_session_mode"] = "study"
    with_notice.metadata["mastery_outline_notice"] = {"version": "v1"}
    blocks = assembler.foundation_blocks(with_notice)
    notice_blocks = [block for block in blocks if block.name == "mastery_outline_notice"]
    assert len(notice_blocks) == 1
    assert "v1" in notice_blocks[0].content

    without_notice = _context()
    without_notice.metadata["mastery_session_mode"] = "study"
    blocks = assembler.foundation_blocks(without_notice)
    assert all(block.name != "mastery_outline_notice" for block in blocks)


def test_both_mastery_prompt_packs_declare_the_notice() -> None:
    from pathlib import Path

    import yaml

    root = Path(__file__).resolve().parents[3]
    for language in ("zh", "en"):
        pack = yaml.safe_load(
            (
                root
                / "deeptutor"
                / "capabilities"
                / "mastery"
                / "prompts"
                / language
                / "mastery_loop.yaml"
            ).read_text(encoding="utf-8")
        )
        text = pack["notices"]["outline_migration"]
        assert "{version}" in text
        assert "section" in text.lower() or "节" in text
