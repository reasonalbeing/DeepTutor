"""Tests for teaching-evidence quote matching and the preference cap.

A faithful quote is compared by content, not surface typography: punctuation,
full-width/half-width forms, whitespace and case differences must not reject
it. The real incident this guards against: the learner said "首先肯定要先讲后测，
不能先测后讲", the tutor's quote changed punctuation and was rejected twice,
and on the third attempt the tutor dropped ``teaching_updates`` entirely, so
the preference was silently lost.
"""

import pytest

from deeptutor.learning.models import LearnerProfile, TeachingPreference
from deeptutor.learning.teaching import (
    TeachingUpdate,
    _normalize_quote,
    apply_teaching_updates,
    parse_teaching_updates,
)


def _preference(
    key: str, text: str = "prefers worked examples", evidence: str = "先讲后测"
) -> dict:
    return {
        "kind": "preference",
        "op": "upsert",
        "key": key,
        "text": text,
        "basis": "learner_report",
        "evidence": evidence,
    }


def _profile_with_preferences(count: int) -> LearnerProfile:
    profile = LearnerProfile()
    profile.teaching_preferences = {
        f"p{index}": TeachingPreference(text=f"preference {index}", evidence="先讲后测")
        for index in range(1, count + 1)
    }
    return profile


# ── Normalization ─────────────────────────────────────────────────────────


def test_normalize_quote_folds_typography_and_whitespace():
    assert _normalize_quote("  先讲 后测，\n不能先测后讲！") == _normalize_quote(
        "先讲后测, 不能先测后讲"
    )
    assert _normalize_quote("「ＡＢＣ」方法") == _normalize_quote("abc方法")
    assert _normalize_quote("，。！？…—") == ""


# ── Quote acceptance ──────────────────────────────────────────────────────


def test_punctuation_and_width_differences_pass():
    message = "请用「比喻」讲解，再给我一个例子。"
    updates = parse_teaching_updates(
        [
            {
                "kind": "observation",
                "op": "upsert",
                "key": "metaphor",
                "text": "metaphor first",
                "knowledge_point_id": "kp1",
                "basis": "learner_report",
                "strategy": "metaphor",
                "outcome": "helped",
                "evidence": '请用"比喻"讲解, 再给我一个 例子',
            }
        ],
        message,
    )
    assert updates[0].key == "metaphor"


def test_real_incident_quote_vs_paraphrase_passes():
    message = "首先肯定要先讲后测，不能先测后讲"
    # The tutor rewrote punctuation and used half-width commas.
    quote = "首先肯定要先讲后测,不能先测后讲。"
    updates = parse_teaching_updates(
        [
            {
                "kind": "preference",
                "op": "upsert",
                "key": "teach_before_quiz",
                "text": "讲解在前，测验在后",
                "basis": "learner_report",
                "evidence": quote,
            }
        ],
        message,
    )
    assert updates[0].evidence == quote


def test_whitespace_and_case_differences_pass():
    message = "Teach First 然后再测"
    updates = parse_teaching_updates(
        [
            {
                "kind": "preference",
                "op": "upsert",
                "key": "order",
                "text": "teach first",
                "basis": "learner_report",
                "evidence": "teach  first\n然后再测",
            }
        ],
        message,
    )
    assert updates[0].key == "order"


def test_missing_evidence_still_skips_validation():
    updates = parse_teaching_updates(
        [
            {
                "kind": "observation",
                "op": "upsert",
                "key": "hard",
                "text": "difficulty with limits",
                "knowledge_point_id": "kp1",
            }
        ],
        "not the quote at all",
    )
    assert updates[0].evidence == ""


# ── Rejection ─────────────────────────────────────────────────────────────


def test_punctuation_only_evidence_is_rejected():
    with pytest.raises(ValueError) as excinfo:
        parse_teaching_updates([_preference("p1", evidence="，。！？…")], "先讲后测")
    assert "evidence" in str(excinfo.value)


def test_unrelated_quote_is_rejected_with_retry_guidance():
    message = "首先肯定要先讲后测，不能先测后讲"
    with pytest.raises(ValueError) as excinfo:
        parse_teaching_updates([_preference("p1", evidence="我更喜欢做练习")], message)
    text = str(excinfo.value)
    assert "evidence" in text
    assert "不要为了避免报错而删掉 teaching_updates" in text
    assert "首先肯定要先讲后测，不能先测后讲" in text


# ── Preference cap ────────────────────────────────────────────────────────


def test_seventh_preference_is_accepted():
    profile = _profile_with_preferences(6)
    update = TeachingUpdate(**_preference("p7", text="seventh preference"))
    changed = apply_teaching_updates(profile, [update], set(), session_id="s1", turn_id="t1")
    assert len(changed["teaching_preferences"]) == 7
    assert "p7" in changed["teaching_preferences"]


def test_thirteenth_preference_is_rejected():
    profile = _profile_with_preferences(12)
    update = TeachingUpdate(**_preference("p13", text="thirteenth preference"))
    with pytest.raises(ValueError) as excinfo:
        apply_teaching_updates(profile, [update], set(), session_id="s1", turn_id="t1")
    assert "12 preferences" in str(excinfo.value)
