"""The temp-directory guard must run on every backend launch path."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from deeptutor.api import temp_env


def test_ensure_usable_temp_falls_back_when_environment_temp_is_unusable(
    tmp_path: Path, monkeypatch
) -> None:
    """[local patch: temp-dir-guard]

    A path that is a file cannot become a directory, so the probe must reject it
    and switch to ``<runtime home>/temp``. SQLite needs a creatable temp dir for
    large ORDER BY queries; without one it reports "unable to open database
    file".
    """
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x", encoding="utf-8")
    monkeypatch.setenv("TEMP", str(blocker))
    monkeypatch.setenv("TMP", str(blocker))
    monkeypatch.setenv("TMPDIR", str(blocker))
    monkeypatch.setattr(tempfile, "tempdir", str(blocker), raising=False)
    temp_env.reset_for_tests()

    try:
        chosen = temp_env.ensure_usable_temp(tmp_path / "home")
    finally:
        temp_env.reset_for_tests()

    assert chosen == tmp_path / "home" / "temp"
    assert (tmp_path / "home" / "temp").is_dir()
    handle = tempfile.mkstemp(dir=chosen, suffix=".probe")
    os.close(handle[0])
    Path(handle[1]).unlink()


def test_ensure_usable_temp_keeps_a_working_environment_temp(tmp_path: Path, monkeypatch) -> None:
    usable = tmp_path / "usable"
    usable.mkdir()
    monkeypatch.setenv("TEMP", str(usable))
    monkeypatch.setenv("TMP", str(usable))
    temp_env.reset_for_tests()

    try:
        assert temp_env.ensure_usable_temp(tmp_path / "home") == usable
    finally:
        temp_env.reset_for_tests()
