"""ask_user answers count as the learner's words for mastery_profile evidence.

# [local patch: mastery-ask-user-evidence] An intake round asks through
``ask_user``; the answers are a reply, not ``context.user_message``. The
``on_user_resume`` hook keeps them so a quote taken from an answer survives the
profile tool's evidence check, while a reply that was never said still fails.
"""

import pytest

from deeptutor.capabilities.mastery.loop import MasteryLoopCapability
from deeptutor.capabilities.mastery.tools import MasteryProfileTool
from deeptutor.core.context import UnifiedContext
from deeptutor.learning.models import KnowledgePoint, LearningModule
from deeptutor.learning.service import LearningService
from deeptutor.learning.storage import LearningStore


def provision(tmp_path, monkeypatch):
    store = LearningStore(root=tmp_path)
    service = LearningService(store)
    service.replace_modules_for_path(
        "path",
        [
            LearningModule(
                id="m",
                name="Basics",
                order=0,
                knowledge_points=[
                    KnowledgePoint(id="p1", name="Boundary", module_id="m", type="concept")
                ],
            )
        ],
    )
    monkeypatch.setattr("deeptutor.capabilities.mastery.tools._new_service", lambda: service)
    return store, service


def intake_context():
    return UnifiedContext(
        user_message="Help me set up this course.",
        session_id="s1",
        metadata={"mastery_mode": True, "mastery_path_id": "path", "turn_id": "t1"},
    )


@pytest.mark.asyncio
async def test_resume_hook_joins_replies_into_learner_message():
    capability = MasteryLoopCapability()
    context = intake_context()

    await capability.on_user_resume(
        context,
        {"questions": [{"id": "q1", "prompt": "What is your background?"}]},
        reply_text="I want to learn about boundaries.",
        answers=[
            {"questionId": "q1", "text": "I am a complete beginner."},
            {"questionId": "q2", "text": "   "},
        ],
    )

    args = capability.augment_kwargs("mastery_profile", {}, context)
    assert args["_learner_message"].splitlines() == [
        "Help me set up this course.",
        "I want to learn about boundaries.",
        "I am a complete beginner.",
    ]
    # Blank answer text is dropped, never recorded as an empty quote.
    assert context.extension("mastery")["ask_user_replies"] == [
        "I want to learn about boundaries.",
        "I am a complete beginner.",
    ]


@pytest.mark.asyncio
async def test_resume_hook_appends_across_multiple_cards():
    capability = MasteryLoopCapability()
    context = intake_context()

    await capability.on_user_resume(
        context, {}, reply_text="", answers=[{"questionId": "q1", "text": "Two weeks."}]
    )
    await capability.on_user_resume(context, {}, reply_text="I prefer diagrams.", answers=None)

    args = capability.augment_kwargs("mastery_profile", {}, context)
    assert args["_learner_message"] == (
        "Help me set up this course.\nTwo weeks.\nI prefer diagrams."
    )


@pytest.mark.asyncio
async def test_without_ask_user_learner_message_is_just_user_message():
    capability = MasteryLoopCapability()
    context = intake_context()

    args = capability.augment_kwargs("mastery_profile", {}, context)
    assert args["_learner_message"] == "Help me set up this course."


@pytest.mark.asyncio
async def test_intake_answer_can_be_quoted_as_profile_evidence(tmp_path, monkeypatch):
    store, _service = provision(tmp_path, monkeypatch)
    capability = MasteryLoopCapability()
    context = intake_context()

    await capability.on_user_resume(
        context,
        {},
        reply_text="",
        answers=[{"questionId": "q1", "text": "I have never studied this before."}],
    )
    kwargs = capability.augment_kwargs(
        "mastery_profile",
        {
            "expected_revision": store.load("path").version,
            "teaching_updates": [
                {
                    "kind": "preference",
                    "op": "upsert",
                    "key": "pace",
                    "text": "Start from the very basics",
                    "basis": "learner_report",
                    "evidence": "never studied this before",
                }
            ],
        },
        context,
    )
    result = await MasteryProfileTool().execute(**kwargs)
    assert result.success, result.content
    assert (
        store.load("path").learner_profile.teaching_preferences["pace"].text
        == "Start from the very basics"
    )


@pytest.mark.asyncio
async def test_quote_nobody_said_is_still_rejected(tmp_path, monkeypatch):
    store, _service = provision(tmp_path, monkeypatch)
    capability = MasteryLoopCapability()
    context = intake_context()

    await capability.on_user_resume(
        context, {}, reply_text="", answers=[{"questionId": "q1", "text": "Two weeks."}]
    )
    kwargs = capability.augment_kwargs(
        "mastery_profile",
        {
            "expected_revision": store.load("path").version,
            "teaching_updates": [
                {
                    "kind": "preference",
                    "op": "upsert",
                    "key": "pace",
                    "text": "Start from the very basics",
                    "basis": "learner_report",
                    "evidence": "I already know all of this",
                }
            ],
        },
        context,
    )
    result = await MasteryProfileTool().execute(**kwargs)
    assert not result.success
    assert "evidence" in result.content
