"""Async test support for the API test package.

The repository declares ``pytest-asyncio`` in its ``dev`` extra, but a plain
checkout does not need it: ``anyio`` is already present (a transitive
dependency of ``httpx``) and ships a pytest plugin. This module uses that
existing plugin so ``async def`` API tests run from the repository alone,
with no extra install and no command-line flags.

* ``pytest_addoption`` registers the one ini key that pytest-asyncio would
  otherwise own, so ``--strict-config`` (set in pyproject.toml) stays satisfied
  when that optional plugin is absent. The value is inert: anyio drives the loop.
* ``pytest_configure`` enables anyio's auto mode, which makes the plugin pick
  up every coroutine test in this package, including ones marked
  ``@pytest.mark.asyncio`` in files that are not edited here.
* ``anyio_backend`` pins the asyncio backend so each test runs once.
"""

from __future__ import annotations

import pytest


def pytest_addoption(parser):
    parser.addini(
        "asyncio_default_fixture_loop_scope",
        help=(
            "Accepted for compatibility with pytest-asyncio config; "
            "anyio drives the event loop here."
        ),
        default="function",
    )


def pytest_configure(config):
    config.option.anyio_mode = "auto"


@pytest.fixture
def anyio_backend():
    return "asyncio"
