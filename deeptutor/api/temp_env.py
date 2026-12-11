"""[local patch: temp-dir-guard] Keep a usable temp directory for long-lived processes.

A backend started from a restricted shell (sandboxed terminal, service account,
a deleted ``%TEMP%``) can inherit a temp directory it cannot create files in.
SQLite then fails large ``ORDER BY`` / window-function queries with
``sqlite3.OperationalError: unable to open database file`` -- the same message as
a permission error on the database itself -- and parsing/OCR/Manim tooling
breaks in less obvious ways.

``ensure_usable_temp`` probes the inherited directory and, only when it cannot
be used, redirects ``TEMP``/``TMP``/``TMPDIR`` (plus ``tempfile.tempdir``) to a
directory under the runtime home. It is idempotent and cheap: the probe runs at
most once per process. Launchers should call it *before* copying ``os.environ``
so child processes (including the Node frontend) inherit the working value.
"""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)

_PROBE_NAME = ".deeptutor-temp-probe"
_ensured: Path | None = None
_attempted = False


def _usable(path: Path) -> bool:
    """True when ``path`` accepts a newly created file (typing a directory as a
    path, a read-only share, or an ACL denial all fail here)."""
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / f"{_PROBE_NAME}-{os.getpid()}"
        probe.write_text("x", encoding="utf-8")
        probe.unlink()
        return True
    except Exception:
        return False


def _candidates(project_root: Path | None) -> list[Path]:
    seen: list[Path] = []
    for name in ("TEMP", "TMP"):
        value = os.environ.get(name)
        if value:
            candidate = Path(value)
            if candidate not in seen:
                seen.append(candidate)
    if project_root is None:
        try:
            from deeptutor.runtime.home import get_runtime_home

            project_root = Path(get_runtime_home())
        except Exception:
            project_root = None
    if project_root is not None:
        fallback = Path(project_root) / "temp"
        if fallback not in seen:
            seen.append(fallback)
    if not seen:
        seen.append(Path(tempfile.gettempdir()))
    return seen


def ensure_usable_temp(project_root: Path | None = None) -> Path | None:
    """Return the temp directory in force, redirecting it when it is unusable."""
    global _ensured, _attempted
    if _attempted:
        return _ensured
    _attempted = True

    candidates = _candidates(project_root)
    for index, candidate in enumerate(candidates):
        if not _usable(candidate):
            continue
        if index and candidates:
            logger.warning(
                "Temp directory %s is not writable; using %s instead",
                candidates[0],
                candidate,
            )
        for name in ("TEMP", "TMP", "TMPDIR"):
            os.environ[name] = str(candidate)
        # tempfile caches its choice on first use; reset it so later callers
        # (sqlite3, parsing, OCR) see the working directory.
        tempfile.tempdir = str(candidate)
        _ensured = candidate
        return candidate

    logger.error("No writable temp directory found among %s", candidates)
    return None


def reset_for_tests() -> None:
    """Test hook: forget the one-shot probe result."""
    global _ensured, _attempted
    _ensured = None
    _attempted = False
