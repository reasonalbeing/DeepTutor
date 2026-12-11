"""P-028 differential tests for ``_truncate_legacy_payloads``.

The oracle below is a verbatim copy of the pre-P-028 implementation.  Every
boundary event is run through both the oracle and the patched function; we
assert (a) the returned values are field-for-field equal, (b) neither
implementation mutates its source, and (c) the isolation range matches the
oracle (no-truncation -> same object; truncation -> isolated deep copy).

The micro-bench at the end is a SYNTHETIC measurement harness: it times both
implementations in the same process, on the same machine, over the same events.
It is not a production-benefit claim and asserts no fixed timing.
"""

from __future__ import annotations

import copy
import json
import statistics
import time
from typing import Any

from deeptutor.services.session import event_preview as ep
from deeptutor.services.session.event_preview import (
    MAX_LEGACY_EVENT_PAYLOAD_CHARS as MAX,
)
from deeptutor.services.session.event_preview import _TRUNCATION_NOTICE


# ---- oracle: verbatim pre-P-028 implementation -----------------------------
def _truncate_legacy_payloads_oracle(event: dict[str, Any]) -> dict[str, Any]:
    truncated = False
    bounded = copy.deepcopy(event)

    def cap(container: dict[str, Any], field: str) -> None:
        nonlocal truncated
        value = container.get(field)
        if isinstance(value, str) and len(value) > MAX:
            container[field] = value[:MAX] + _TRUNCATION_NOTICE
            truncated = True

    cap(bounded, "content")
    metadata = bounded.get("metadata")
    if isinstance(metadata, dict):
        tool_metadata = metadata.get("tool_metadata")
        if isinstance(tool_metadata, dict):
            cap(tool_metadata, "content")
            cap(tool_metadata, "answer")
    return bounded if truncated else event


def _over(n: int) -> str:
    return "x" * n


def _cases() -> list[tuple[str, dict[str, Any]]]:
    """Each entry: (name, event).  Covers every boundary named in the brief."""
    return [
        ("content_none", {"type": "tool_call", "content": None, "metadata": {}}),
        ("content_int", {"type": "tool_call", "content": 12345, "metadata": {}}),
        ("content_list", {"content": ["a", "b"], "metadata": {}}),
        ("content_dict", {"content": {"k": "v"}, "metadata": {}}),
        ("content_exact_threshold", {"content": _over(MAX), "metadata": {}}),
        ("content_over_by_one", {"content": _over(MAX + 1), "metadata": {}}),
        ("content_absent", {"type": "tool_call", "metadata": {}}),
        ("metadata_none", {"content": "short", "metadata": None}),
        ("metadata_str", {"content": "short", "metadata": "not-a-dict"}),
        ("metadata_list", {"content": "short", "metadata": [1, 2]}),
        ("tool_metadata_none", {"metadata": {"tool_metadata": None}}),
        ("tool_metadata_str", {"metadata": {"tool_metadata": "x"}}),
        ("tool_metadata_absent", {"metadata": {"summary": "ok"}}),
        ("tool_content_exact", {"metadata": {"tool_metadata": {"content": _over(MAX)}}}),
        ("tool_content_over_by_one", {"metadata": {"tool_metadata": {"content": _over(MAX + 1)}}}),
        ("tool_answer_exact", {"metadata": {"tool_metadata": {"answer": _over(MAX)}}}),
        ("tool_answer_over_by_one", {"metadata": {"tool_metadata": {"answer": _over(MAX + 1)}}}),
        (
            "content_and_answer_both_over",
            {
                "content": _over(MAX + 5),
                "metadata": {"tool_metadata": {"content": _over(MAX + 3), "answer": _over(MAX + 7)}},
            },
        ),
        (
            "content_over_tool_answer_short",
            {"content": _over(MAX + 1), "metadata": {"tool_metadata": {"answer": "short"}}},
        ),
        (
            "tool_content_over_content_short",
            {"content": "short", "metadata": {"tool_metadata": {"content": _over(MAX + 2)}}},
        ),
        (
            "other_nested_structures_untouched",
            {
                "content": "short",
                "metadata": {
                    "tool_metadata": {
                        "question": {"options": ["a", "b"], "nested": {"deep": [1, 2, 3]}}
                    },
                    "checklist": [{"done": True}],
                },
                "extra": {"deep": {"x": [1, 2]}},
            },
        ),
        ("no_truncatable_field", {"type": "done", "metadata": {"status": "completed"}}),
        (
            "overlong_non_truncatable_field",
            {"content": "short", "other_field": _over(MAX + 100), "metadata": {}},
        ),
        (
            "empty_event",
            {},
        ),
    ]


def _assert_no_shared_mutable(result: Any, source: Any, path: str = "$") -> None:
    """Recursively assert no mutable container is shared between two objects."""
    if isinstance(result, dict) and isinstance(source, dict):
        assert result is not source, f"shared dict at {path}"
        for key in result:
            if key in source:
                _assert_no_shared_mutable(result[key], source[key], f"{path}.{key}")
    elif isinstance(result, list) and isinstance(source, list):
        assert result is not source, f"shared list at {path}"
        for index, (a, b) in enumerate(zip(result, source)):
            _assert_no_shared_mutable(a, b, f"{path}[{index}]")
    elif isinstance(result, set) and isinstance(source, set):
        assert result is not source, f"shared set at {path}"


def test_differential_equivalence_all_boundaries() -> None:
    for name, event in _cases():
        snapshot = copy.deepcopy(event)
        source_old = copy.deepcopy(snapshot)
        source_new = copy.deepcopy(snapshot)

        old_result = _truncate_legacy_payloads_oracle(source_old)
        new_result = ep._truncate_legacy_payloads(source_new)

        # (a) returned values are field-for-field identical
        assert new_result == old_result, f"[{name}] returned values differ"
        # JSON shape also identical (no type surprises hidden by custom eq)
        assert json.dumps(new_result, default=str) == json.dumps(old_result, default=str), (
            f"[{name}] serialized values differ"
        )

        # (b) neither implementation mutates its source
        assert source_old == snapshot, f"[{name}] old implementation mutated source"
        assert source_new == snapshot, f"[{name}] new implementation mutated source"

        # (c) isolation range matches the oracle
        if old_result is source_old:
            # no truncation: both implementations return the very same object
            assert new_result is source_new, f"[{name}] expected same-object return"
        else:
            # truncation: both return an isolated deep copy; no mutable shared
            assert new_result is not source_new, f"[{name}] expected isolated copy"
            _assert_no_shared_mutable(new_result, source_new)


def test_no_truncation_skips_deepcopy_and_truncation_copies_once(monkeypatch) -> None:
    """Direct proof the wasted deepcopy is gone, and the needed one remains."""
    real_deepcopy = copy.deepcopy
    calls: list[int] = []

    def counting_deepcopy(value):
        calls.append(1)
        return real_deepcopy(value)

    monkeypatch.setattr(ep.copy, "deepcopy", counting_deepcopy)

    short = {"type": "tool_call", "content": "short", "metadata": {"nested": {"x": [1]}}}
    assert ep._truncate_legacy_payloads(short) is short
    assert calls == [], "no-truncation path must not deepcopy"

    long_event = {"content": _over(MAX + 1), "metadata": {"tool_metadata": {"answer": _over(MAX + 2)}}}
    result = ep._truncate_legacy_payloads(long_event)
    assert result is not long_event
    assert len(calls) == 1, "truncation path must deepcopy exactly once"
    assert result["content"] == _over(MAX) + _TRUNCATION_NOTICE
    assert result["metadata"]["tool_metadata"]["answer"] == _over(MAX) + _TRUNCATION_NOTICE
    assert long_event["content"] == _over(MAX + 1), "source must stay unmodified"


def test_p028_synthetic_microbench() -> None:
    """SYNTHETIC, same-process old-vs-new timing.  No fixed timing is asserted."""
    events = [
        {"type": "tool_call", "seq": seq, "content": f"call-{turn}-{seq}", "metadata": {"tool": "x"}}
        for turn in range(10)
        for seq in range(1_000)
    ]

    def measure(fn) -> float:
        samples: list[float] = []
        for _ in range(5):
            start = time.perf_counter()
            for event in events:
                fn(event)
            samples.append(time.perf_counter() - start)
        return statistics.median(samples)

    old_s = measure(_truncate_legacy_payloads_oracle)
    new_s = measure(ep._truncate_legacy_payloads)
    print(
        "\n[P-028 synthetic microbench] "
        f"events={len(events)} old={old_s * 1000:.1f}ms new={new_s * 1000:.1f}ms "
        f"speedup={old_s / new_s:.1f}x (same process/machine, no truncation needed)"
    )
    # Correctness under the benchmark's load: results equal.
    assert ep._truncate_legacy_payloads(events[0]) == _truncate_legacy_payloads_oracle(events[0])
