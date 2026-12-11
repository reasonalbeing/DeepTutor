"""Read-side of the one-time mastery outline change notice.

The migration tool writes a ``mastery_outline_notice`` preference onto every
session that is a member of a migrated mastery path. This module decides
whether *this* turn should carry that notice in its mastery-only prompt.

It deliberately does not touch ``workspace_instructions`` (which leaks into
ordinary chat) and never appends a historical ``role=system`` message (which
would be summarised as conversation material). The notice is a prompt block in
the mastery pack only, versioned so a conversation does not receive the same
notice twice in one running process. An explicit ``acknowledged`` flag in the
preference suppresses it permanently once the migration or UI sets it.
"""

from __future__ import annotations

import asyncio
import logging

logger = logging.getLogger(__name__)

OUTLINE_NOTICE_KEY = "mastery_outline_notice"
DEFAULT_OUTLINE_NOTICE_VERSION = "mastery-outline-sections-v1"

# (session id, version) already announced by this process. The transcript is
# never mutated, so this only prevents repeating the block in every later turn.
_ANNOUNCED: set[tuple[str, str]] = set()


def reset_announced_for_tests() -> None:
    _ANNOUNCED.clear()


async def attach_outline_notice(context) -> None:
    """Set ``context.metadata['mastery_outline_notice']`` when eligible.

    Eligibility requires all of: a session id, a resolved mastery path, the
    session being recorded as a member of that path, a preference written by the
    migration, and that version not yet announced in this process.
    """
    session_id = str(getattr(context, "session_id", "") or "").strip()
    path_id = str((getattr(context, "metadata", {}) or {}).get("mastery_path_id") or "").strip()
    if not session_id or not path_id:
        return
    try:
        from deeptutor.services.session import get_session_store

        session = await get_session_store().get_session(session_id)
    except Exception:
        logger.warning(
            "Could not read session %s for the outline notice", session_id, exc_info=True
        )
        return
    preferences = (session or {}).get("preferences") or {}
    notice = preferences.get(OUTLINE_NOTICE_KEY)
    if not isinstance(notice, dict):
        return
    if bool(notice.get("acknowledged")):
        return
    try:
        from deeptutor.learning.storage import LearningStore

        members = await asyncio.to_thread(LearningStore().list_session_ids, path_id)
    except Exception:
        logger.warning(
            "Could not verify mastery path membership for session %s", session_id, exc_info=True
        )
        return
    if session_id not in set(members):
        return
    version = str(notice.get("version") or DEFAULT_OUTLINE_NOTICE_VERSION).strip()
    key = (session_id, version)
    if key in _ANNOUNCED:
        return
    _ANNOUNCED.add(key)
    metadata = context.metadata
    metadata["mastery_outline_notice"] = {
        "version": version,
        "source_path": path_id,
    }


__all__ = [
    "DEFAULT_OUTLINE_NOTICE_VERSION",
    "OUTLINE_NOTICE_KEY",
    "attach_outline_notice",
    "reset_announced_for_tests",
]
