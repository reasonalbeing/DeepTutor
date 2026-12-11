"""P-019: learning-index reads enabled sources concurrently and enumerates
workspace names once per request, without changing the JSON payload.

Concurrency is proven with a barrier that only releases when every enabled
reader has started, not with a wall-clock timing threshold.
"""

import asyncio
import json
from types import SimpleNamespace

import pytest

from deeptutor.api.routers import dashboard


@pytest.fixture
def index_env(monkeypatch):
    """Deterministic, I/O-free environment with all five sources enabled."""
    from deeptutor.api.routers import book, mastery_path, reading as reading_router
    from deeptutor.modules import catalog
    from deeptutor.multi_user import learning_access
    from deeptutor.services import session as session_service
    from deeptutor.services import workspace as workspace_pkg
    from deeptutor.services.session import organization
    from deeptutor.services.workspace import context as workspace_context

    state = SimpleNamespace(name_queries=0)

    # Open both gates so all five readers are launched. Patch the exact
    # predicate the endpoint calls, not the policy it happens to read.
    monkeypatch.setattr(catalog, "module_enabled", lambda name: True)
    monkeypatch.setattr(learning_access, "learning_surface_allowed", lambda surface: True)
    monkeypatch.setattr(dashboard, "get_session_store", lambda: object())
    monkeypatch.setattr(workspace_context, "current_workspace_id", lambda: "ws")

    def counted_list_workspaces():
        state.name_queries += 1
        return [{"workspace_id": "ws", "display_name": "Named"}]

    monkeypatch.setattr(
        workspace_pkg,
        "get_content_workspace_service",
        lambda: SimpleNamespace(list_workspaces=counted_list_workspaces),
    )

    async def books():
        return {"books": [{"id": "book"}]}

    async def mastery():
        return {"topics": [{"id": "topic"}]}

    async def collections(**_kwargs):
        return {"workspaces": [{"id": "collection"}]}

    async def watching(_store):
        return [{"id": "video", "preferences": {"workspace_mode": "immersive_watching"}}]

    class Store:
        async def list_notebook_navigation(self):
            return [{"id": "question"}]

    monkeypatch.setattr(book, "list_books", books)
    monkeypatch.setattr(mastery_path, "list_topics", mastery)
    monkeypatch.setattr(reading_router, "list_workspaces", collections)
    monkeypatch.setattr(organization, "list_all_sessions_snapshot", watching)
    monkeypatch.setattr(session_service, "get_sqlite_session_store", lambda: Store())
    return state


@pytest.mark.asyncio
async def test_enabled_sources_are_read_concurrently(index_env, monkeypatch):
    from deeptutor.api.routers import book, mastery_path, reading as reading_router
    from deeptutor.services.session import organization

    barrier = asyncio.Barrier(5)
    arrived = []

    async def gated(name, payload):
        arrived.append(name)
        # A deadlock guard, not a speed threshold: serial reads can never get
        # all five participants to the barrier and fail here.
        await asyncio.wait_for(barrier.wait(), timeout=2)
        return payload

    async def books():
        return await gated("books", {"books": [{"id": "book"}]})

    async def mastery():
        return await gated("mastery", {"topics": [{"id": "topic"}]})

    async def collections(**_kwargs):
        return await gated("reading", {"workspaces": [{"id": "collection"}]})

    async def watching(_store):
        return await gated("watching", [])

    class Store:
        async def list_notebook_navigation(self):
            return await gated("practice", [])

    monkeypatch.setattr(book, "list_books", books)
    monkeypatch.setattr(mastery_path, "list_topics", mastery)
    monkeypatch.setattr(reading_router, "list_workspaces", collections)
    monkeypatch.setattr(organization, "list_all_sessions_snapshot", watching)
    monkeypatch.setattr("deeptutor.services.session.get_sqlite_session_store", lambda: Store())

    result = await dashboard.get_learning_index()
    assert sorted(arrived) == ["books", "mastery", "practice", "reading", "watching"]
    assert result["failed"] == []


@pytest.mark.asyncio
async def test_one_failing_source_is_isolated(index_env, monkeypatch):
    from deeptutor.api.routers import book

    async def boom():
        raise RuntimeError("books store offline")

    monkeypatch.setattr(book, "list_books", boom)
    result = await dashboard.get_learning_index()
    assert result["failed"] == ["books"]
    assert result["sources"]["books"] == []
    assert result["sources"]["mastery"][0]["id"] == "topic"
    assert result["sources"]["practice"][0]["id"] == "question"


@pytest.mark.asyncio
async def test_payload_matches_serial_shape(index_env):
    result = await dashboard.get_learning_index()
    tagged = lambda ident: {
        "id": ident,
        "content_workspace_id": "ws",
        "content_workspace_name": "Named",
    }
    assert list(result["sources"]) == ["books", "mastery", "reading", "watching", "practice"]
    assert json.loads(json.dumps(result)) == {
        "sources": {
            "books": [tagged("book")],
            "mastery": [tagged("topic")],
            "reading": [tagged("collection")],
            "watching": [
                {
                    **tagged("video"),
                    "preferences": {"workspace_mode": "immersive_watching"},
                }
            ],
            "practice": [tagged("question")],
        },
        "failed": [],
    }


@pytest.mark.asyncio
async def test_permission_filtering_keeps_disabled_sources_empty(index_env, monkeypatch):
    from deeptutor.multi_user import learning_access

    # Only chat surfaces are allowed: books/reading/watching are gated off;
    # mastery and practice (both "chat") are the only readers that run.
    monkeypatch.setattr(
        learning_access, "learning_surface_allowed", lambda surface: surface == "chat"
    )
    result = await dashboard.get_learning_index()
    assert list(result["sources"]) == ["books", "mastery", "reading", "watching", "practice"]
    assert result["failed"] == []
    assert result["sources"]["books"] == []
    assert result["sources"]["reading"] == []
    assert result["sources"]["watching"] == []
    assert [row["id"] for row in result["sources"]["mastery"]] == ["topic"]
    assert [row["id"] for row in result["sources"]["practice"]] == ["question"]


@pytest.mark.asyncio
async def test_workspace_names_are_enumerated_once(index_env):
    result = await dashboard.get_learning_index()
    assert index_env.name_queries == 1
    for rows in result["sources"].values():
        for row in rows:
            assert row["content_workspace_id"] == "ws"
            assert row["content_workspace_name"] == "Named"


@pytest.mark.asyncio
async def test_shared_lookup_failure_falls_back_to_per_source_attempts(index_env, monkeypatch):
    from deeptutor.services import workspace as workspace_pkg

    calls = []

    def flaky_service():
        def list_workspaces():
            calls.append(1)
            # Shared lookup plus the first two sources hit a transient failure;
            # the remaining sources then recover on their own attempts.
            if len(calls) <= 3:
                raise RuntimeError("workspace catalog temporarily unavailable")
            return [{"workspace_id": "ws", "display_name": "Named"}]

        return SimpleNamespace(list_workspaces=list_workspaces)

    monkeypatch.setattr(workspace_pkg, "get_content_workspace_service", flaky_service)
    result = await dashboard.get_learning_index()

    assert len(calls) == 6
    assert result["failed"] == ["books", "mastery"]
    assert result["sources"]["books"] == result["sources"]["mastery"] == []
    assert [row["id"] for row in result["sources"]["reading"]] == ["collection"]
    assert result["sources"]["reading"][0]["content_workspace_name"] == "Named"


@pytest.mark.asyncio
async def test_workspace_context_is_read_once_per_request(index_env, monkeypatch):
    """The shared snapshot reads the ContextVar once, not once per source.

    ``test_workspace_names_are_enumerated_once`` counts catalog lookups; this
    test pins the *context* read itself. Every row must carry the single
    captured scope even though five readers fan out.
    """
    from deeptutor.services.workspace import context as workspace_context

    reads = []

    def counted_context():
        reads.append(1)
        return "ws"

    monkeypatch.setattr(workspace_context, "current_workspace_id", counted_context)

    result = await dashboard.get_learning_index()
    assert len(reads) == 1
    assert result["failed"] == []
    for rows in result["sources"].values():
        for row in rows:
            assert row["content_workspace_id"] == "ws"
            assert row["content_workspace_name"] == "Named"


@pytest.mark.asyncio
async def test_multiple_source_failures_keep_source_order(index_env, monkeypatch):
    """``failed`` follows source order, not the order readers happened to fail.

    The last source fails first and the first source fails last; a naive
    completion-ordered collection would produce the reverse list.
    """
    from deeptutor.api.routers import book, reading as reading_router
    from deeptutor.services import session as session_service

    async def fail_slow():
        await asyncio.sleep(0.05)
        raise RuntimeError("books offline")

    async def fail_medium():
        await asyncio.sleep(0.02)
        raise RuntimeError("reading offline")

    class FailingStore:
        async def list_notebook_navigation(self):
            # Fastest failure, but last source in the declared order.
            raise RuntimeError("practice offline")

    monkeypatch.setattr(book, "list_books", fail_slow)
    monkeypatch.setattr(reading_router, "list_workspaces", fail_medium)
    monkeypatch.setattr(session_service, "get_sqlite_session_store", lambda: FailingStore())

    result = await dashboard.get_learning_index()
    assert result["failed"] == ["books", "reading", "practice"]
    for kind in ("books", "reading", "practice"):
        assert result["sources"][kind] == []
    assert [row["id"] for row in result["sources"]["mastery"]] == ["topic"]
    assert [row["id"] for row in result["sources"]["watching"]] == ["video"]


@pytest.mark.asyncio
async def test_partial_gating_still_runs_enabled_readers_concurrently(
    index_env, monkeypatch
):
    """With only chat surfaces open, the two surviving readers still overlap.

    The barrier of two can only clear if mastery and practice are launched
    together; a gated-off reader that leaked into the gather would deadlock it.
    """
    from deeptutor.api.routers import mastery_path
    from deeptutor.multi_user import learning_access
    from deeptutor.services import session as session_service

    monkeypatch.setattr(
        learning_access, "learning_surface_allowed", lambda surface: surface == "chat"
    )

    barrier = asyncio.Barrier(2)
    arrived = []

    async def gated(name, payload):
        arrived.append(name)
        await asyncio.wait_for(barrier.wait(), timeout=2)
        return payload

    async def mastery():
        return await gated("mastery", {"topics": [{"id": "topic"}]})

    class Store:
        async def list_notebook_navigation(self):
            return await gated("practice", [{"id": "question"}])

    monkeypatch.setattr(mastery_path, "list_topics", mastery)
    monkeypatch.setattr(session_service, "get_sqlite_session_store", lambda: Store())

    result = await dashboard.get_learning_index()
    assert sorted(arrived) == ["mastery", "practice"]
    assert result["failed"] == []
    assert [row["id"] for row in result["sources"]["mastery"]] == ["topic"]
    assert [row["id"] for row in result["sources"]["practice"]] == ["question"]
    for kind in ("books", "reading", "watching"):
        assert result["sources"][kind] == []


@pytest.mark.asyncio
async def test_cancellation_propagates_to_all_sibling_readers(index_env, monkeypatch):
    """Cancelling the request leaves no orphaned sibling reader behind.

    Each reader records cancellation and re-raises. ``read_source`` catches
    only ``Exception`` (not ``CancelledError``), so gather must fan the cancel
    out to every child; all five must observe it before the task settles.
    """
    from deeptutor.api.routers import book, mastery_path, reading as reading_router
    from deeptutor.services import session as session_service
    from deeptutor.services.session import organization

    started = []
    cancelled = []
    all_started = asyncio.Event()

    def note_started(name):
        started.append(name)
        if len(started) == 5:
            all_started.set()

    async def blocking(name):
        note_started(name)
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.append(name)
            raise

    async def books():
        return await blocking("books")

    async def mastery():
        return await blocking("mastery")

    async def collections(**_kwargs):
        return await blocking("reading")

    async def watching(_store):
        return await blocking("watching")

    class Store:
        async def list_notebook_navigation(self):
            return await blocking("practice")

    monkeypatch.setattr(book, "list_books", books)
    monkeypatch.setattr(mastery_path, "list_topics", mastery)
    monkeypatch.setattr(reading_router, "list_workspaces", collections)
    monkeypatch.setattr(organization, "list_all_sessions_snapshot", watching)
    monkeypatch.setattr(session_service, "get_sqlite_session_store", lambda: Store())

    task = asyncio.create_task(dashboard.get_learning_index())
    await asyncio.wait_for(all_started.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    # Yield once so any straggler child cancellation callback can run.
    await asyncio.sleep(0)
    assert sorted(started) == ["books", "mastery", "practice", "reading", "watching"]
    assert sorted(cancelled) == ["books", "mastery", "practice", "reading", "watching"]
