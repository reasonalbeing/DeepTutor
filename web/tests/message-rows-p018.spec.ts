/**
 * P-018 row-pairing regression + deterministic benchmark.
 *
 * [local patch: P-018]
 */
import { expect, it } from "vitest";
import { pairMessageRows } from "@/features/chat/messages/message-rows";
import type { StreamEvent } from "@/features/chat/model/protocol";

type Msg = { role: string; id: number; events?: StreamEvent[] };
const event = (type: string, metadata: Record<string, unknown> = {}): StreamEvent => ({
  type: type as StreamEvent["type"],
  timestamp: 0,
  content: "",
  metadata,
  source: "test",
  stage: "test",
});

function bruteForce(messages: Msg[]) {
  return messages.map((msg, index) => ({
    msg,
    originalIndex: index,
    pairedUserMessage: msg.role === "user"
      ? null
      : [...messages.slice(0, index)].reverse().find((m) => m.role === "user") ?? null,
  }));
}

it("pairs rows identically to the original slice/reverse/find, and precomputes consultation events", () => {
  const seq: Msg[] = [
    { role: "user", id: 1 },
    { role: "assistant", id: 2, events: [
      event("a", { trace_kind: "subagent_event" }),
      event("b"),
    ] },
    { role: "system", id: 3 },
    { role: "assistant", id: 4 },
    { role: "user", id: 5 },
    { role: "assistant", id: 6, events: [event("c")] },
  ];
  const entries = seq.map((msg, originalIndex) => ({ msg, originalIndex }));
  const rows = pairMessageRows<Msg>(entries);
  const expected = bruteForce(seq);
  expect(rows.map((r) => r.pairedUserMessage?.id ?? null))
    .toEqual(expected.map((r) => r.pairedUserMessage?.id ?? null));
  expect(rows[0].consultationEvents).toHaveLength(1);
  expect(rows[0].consultationEvents[0].type).toBe("a");
  expect(rows[4].consultationEvents).toHaveLength(0);
});

it("keeps row references stable for unchanged messages", () => {
  const entries: { msg: Msg; originalIndex: number }[] = [
    { msg: { role: "user", id: 1 }, originalIndex: 0 },
    { msg: { role: "assistant", id: 2, events: [event("x", { trace_kind: "subagent_event" })] }, originalIndex: 1 },
  ];
  const a = pairMessageRows<Msg>(entries);
  expect(a[0].msg).toBe(entries[0].msg);
  expect(a[1].pairedUserMessage?.id).toBe(1);
  expect(a[0].consultationEvents).toHaveLength(1);
});

it("keeps consultationEvents identity stable when the row list is rebuilt with unchanged source events", () => {
  // ChatStateAdapter clones `messages` on every streamed delta, so the row
  // list is rebuilt constantly. Unchanged assistant events must still yield
  // the SAME filtered array, otherwise the memoized handler churns.
  const events = [event("x", { trace_kind: "subagent_event" })];
  const entriesA: { msg: Msg; originalIndex: number }[] = [
    { msg: { role: "user", id: 1 }, originalIndex: 0 },
    { msg: { role: "assistant", id: 2, events }, originalIndex: 1 },
  ];
  const entriesB = entriesA.map((e) => ({ ...e }));
  const a = pairMessageRows(entriesA)[0].consultationEvents;
  const b = pairMessageRows(entriesB)[0].consultationEvents;
  expect(b).toBe(a);
  // A genuinely changed events array does get a new filtered array.
  const entriesC: { msg: Msg; originalIndex: number }[] = [
    { msg: { role: "user", id: 1 }, originalIndex: 0 },
    { msg: { role: "assistant", id: 2, events: [...events] }, originalIndex: 1 },
  ];
  expect(pairMessageRows(entriesC)[0].consultationEvents).not.toBe(a);
});

// [local patch: P-018] Invariants that make the identity WeakMap cache safe.
// The real producers (ChatStateAdapter STREAM_EVENT, the deep-research merge,
// and SET_MESSAGE_TRACE) all build a FRESH events array and assign a new
// message object; none mutate a stored events array in place. These tests pin
// that contract so a future producer cannot silently make the cache stale.
it("does not mutate the source events array or the message objects it pairs", () => {
  const first = event("first", { trace_kind: "subagent_event" });
  const second = event("second");
  const events = [first, second];
  const entries: { msg: Msg; originalIndex: number }[] = [
    { msg: { role: "user", id: 1 }, originalIndex: 0 },
    { msg: { role: "assistant", id: 2, events }, originalIndex: 1 },
  ];
  const before = JSON.stringify(entries);

  const rows = pairMessageRows<Msg>(entries);

  expect(rows[0].consultationEvents).toEqual([first]);
  expect(rows[0].consultationEvents).not.toBe(events);
  expect(events).toEqual([first, second]);
  expect(events).toHaveLength(2);
  expect(JSON.stringify(entries)).toBe(before);
});

it("reflects appended subagent events when the caller replaces the array (real streaming path)", () => {
  // This mirrors `events = [...(last?.events ?? []), action.event]` in
  // STREAM_EVENT. A WeakMap identity cache must recompute on each fresh array.
  // If instead a caller pushed into the same array, the cache would keep the
  // stale first result — which is exactly the invariant under test here.
  const base = event("base", { trace_kind: "subagent_event" });
  let events = [base];
  const previous = events;
  const makeEntries = (): { msg: Msg; originalIndex: number }[] => [
    { msg: { role: "user", id: 1 }, originalIndex: 0 },
    { msg: { role: "assistant", id: 2, events }, originalIndex: 1 },
  ];

  const first = pairMessageRows(makeEntries())[0].consultationEvents;
  expect(first.map((e) => e.type)).toEqual(["base"]);

  const added = event("added", { trace_kind: "subagent_event" });
  events = [...events, added]; // fresh array, not in-place
  const second = pairMessageRows(makeEntries())[0].consultationEvents;

  expect(second).not.toBe(first);
  expect(second.map((e) => e.type)).toEqual(["base", "added"]);
  expect(previous).toEqual([base]); // the earlier array was never mutated
});

it("benchmarks O(n) pairing against O(n^2) at 500 / 1000 rows", () => {
  for (const n of [500, 1000]) {
    const messages: Msg[] = [];
    for (let i = 0; i < n; i += 1) {
      messages.push(i % 2 === 0
        ? { role: "user", id: i }
        : { role: "assistant", id: i, events: [event("d", { trace_kind: "subagent_event" })] });
    }
    const entries = messages.map((msg, originalIndex) => ({ msg, originalIndex }));
    const reps = 20;
    const t0 = performance.now();
    for (let r = 0; r < reps; r += 1) pairMessageRows<Msg>(entries);
    const linear = (performance.now() - t0) / reps;
    const t1 = performance.now();
    for (let r = 0; r < reps; r += 1) bruteForce(messages);
    const quadratic = (performance.now() - t1) / reps;
    console.log(`[P-018 pairing] n=${n} linear=${linear.toFixed(3)}ms quadratic=${quadratic.toFixed(3)}ms ratio=${(quadratic / linear).toFixed(2)}x`);
    expect(pairMessageRows<Msg>(entries)).toHaveLength(n);
  }
});
