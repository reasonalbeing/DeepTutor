/**
 * P-024 regression: reference-stable / allocation-free derived data for the
 * message list. Every test compares against the ORIGINAL inline expression,
 * not against a restatement of the new implementation.
 *
 * [local patch: P-024]
 */
import { expect, it } from "vitest";
import {
  EMPTY_ATTACHMENTS,
  cumulativeUsageForRows,
  getAssistantFacts,
  nextDeepResearchIndex,
} from "@/features/chat/messages/message-rows";
import { cumulativeMessageUsage } from "@/features/chat/messages/usage-summary";
import { hasVisibleMarkdownContent } from "@/lib/markdown-display";
import type { StreamEvent } from "@/features/chat/model/protocol";
import type { MessageAttachment } from "@/features/chat/ChatStateAdapter";

const event = (
  type: string,
  metadata: Record<string, unknown> = {},
): StreamEvent => ({
  type: type as StreamEvent["type"],
  timestamp: 0,
  content: "",
  metadata,
  source: "test",
  stage: "test",
});

type Msg = {
  role: string;
  content: string;
  events?: StreamEvent[];
  attachments?: MessageAttachment[];
};

/** The exact expressions that used to live in ChatMessageList's render map. */
function originalFacts(msg: Msg) {
  const events = msg.events ?? [];
  const terminalError =
    [...events].reverse().find((e) =>
      e.type === "error" && Boolean(e.metadata?.turn_terminal),
    ) ?? (!hasVisibleMarkdownContent(msg.content)
      ? [...events].reverse().find((e) => e.type === "error")
      : undefined);
  return {
    hasMarkdown: hasVisibleMarkdownContent(msg.content),
    terminalError,
    stopped: terminalError?.metadata?.status === "cancelled" ||
      events.some((e) => e.type === "done" && e.metadata?.status === "cancelled"),
    emptyResponse: !hasVisibleMarkdownContent(msg.content) &&
      !msg.attachments?.length &&
      !events.some((e) =>
        ["result", "tool_call", "tool_result", "wait_for_input"].includes(e.type),
      ),
    terminalErrorRetryable: Boolean(
      (terminalError?.metadata as { retryable?: boolean } | undefined)?.retryable,
    ),
  };
}

it("P-024-2: assistant row facts match the original clone+reverse+some expressions", () => {
  const cases: Msg[] = [
    { role: "assistant", content: "plain answer" },
    { role: "assistant", content: "" },
    { role: "assistant", content: "", events: [event("error", { turn_terminal: true })] },
    {
      role: "assistant",
      content: "",
      events: [
        event("error", { turn_terminal: true, retryable: true }),
        event("error", { status: "cancelled" }),
      ],
    },
    { role: "assistant", content: "", events: [event("error", { status: "cancelled" })] },
    { role: "assistant", content: "", events: [event("done", { status: "cancelled" })] },
    { role: "assistant", content: "", events: [event("tool_call"), event("result")] },
    { role: "assistant", content: "answer", events: [event("error")] },
    { role: "assistant", content: "", attachments: [{ type: "document", filename: "a.pdf" }] },
    { role: "assistant", content: "", events: [event("wait_for_input"), event("tool_result")] },
  ];
  for (const msg of cases) {
    const facts = getAssistantFacts(msg);
    const expected = originalFacts(msg);
    expect(facts.hasMarkdown).toBe(expected.hasMarkdown);
    expect(facts.terminalError).toBe(expected.terminalError);
    expect(facts.stopped).toBe(expected.stopped);
    expect(facts.emptyResponse).toBe(expected.emptyResponse);
    expect(facts.terminalErrorRetryable).toBe(expected.terminalErrorRetryable);
  }
});

it("P-024-2: caches by message identity with an input guard, without mutating events", () => {
  const events = [event("result"), event("error", { turn_terminal: true })];
  const msg: Msg = { role: "assistant", content: "hello", events };
  const before = JSON.stringify(events);

  const first = getAssistantFacts(msg);
  expect(getAssistantFacts(msg)).toBe(first);
  expect(first.usage()).toBe(first.usage()); // memoised usage object
  expect(JSON.stringify(events)).toBe(before); // no clone needed, nothing mutated

  const replacedEvents: Msg = { ...msg, events: [...events, event("done")] };
  expect(getAssistantFacts(replacedEvents)).not.toBe(first);

  // In-place content change on the same object is caught by the guard.
  const inPlace: Msg = { role: "assistant", content: "a", events };
  const snapshot = getAssistantFacts(inPlace);
  inPlace.content = "b";
  expect(getAssistantFacts(inPlace)).not.toBe(snapshot);
});

it("P-024-3: nextDeepResearchIndex equals slice(i+1).findIndex for every row", () => {
  const bruteForce = (
    messages: { role: string; capability?: string }[],
  ): number[] =>
    messages.map((_, i) =>
      messages
        .slice(i + 1)
        .findIndex((m) => m.role === "assistant" && m.capability === "deep_research") === -1
        ? -1
        : i + 1 +
          messages
            .slice(i + 1)
            .findIndex((m) => m.role === "assistant" && m.capability === "deep_research"),
    );

  for (const pattern of [
    [],
    [{ role: "user" }],
    [{ role: "assistant", capability: "deep_research" }],
    [
      { role: "assistant", capability: "deep_research" },
      { role: "user" },
      { role: "assistant", capability: "deep_research" },
      { role: "assistant", capability: "chat" },
    ],
    [
      { role: "user" }, { role: "assistant", capability: "deep_research" },
      { role: "user" }, { role: "assistant", capability: "deep_research" },
      { role: "assistant", capability: "deep_research" }, { role: "user" },
    ],
  ]) {
    const next = nextDeepResearchIndex(pattern);
    expect(Array.from(next)).toEqual(bruteForce(pattern));
  }
});

it("P-024-4: cached prefix usage matches cumulativeMessageUsage exactly", () => {
  const usage = (n: number) => ({ total_tokens: n, total_calls: 1 });
  const rows: { msg: Msg; originalIndex: number }[] = [
    { msg: { role: "user", content: "q1" }, originalIndex: 0 },
    {
      msg: {
        role: "assistant",
        content: "a1",
        events: [
          event("result", { metadata: { usage_summary: usage(10) } }),
          event("done", {}),
        ],
      },
      originalIndex: 1,
    },
    { msg: { role: "user", content: "q2" }, originalIndex: 2 },
    {
      msg: {
        role: "assistant",
        content: "a2",
        events: [event("result", { metadata: { usage_summary: usage(20) } })],
      },
      originalIndex: 3,
    },
    { msg: { role: "assistant", content: "a3", events: [] }, originalIndex: 4 },
  ];

  const expected = cumulativeMessageUsage(rows.map((r) => r.msg));
  const actual = cumulativeUsageForRows(rows);
  expect(actual.size).toBe(expected.length);
  rows.forEach((row, i) => {
    expect(actual.get(row.originalIndex)).toEqual(expected[i]);
  });
});

it("P-024-1: the shared empty attachment array is really empty", () => {
  expect(EMPTY_ATTACHMENTS).toEqual([]);
  expect(EMPTY_ATTACHMENTS.length).toBe(0);
});

it("P-024-3: O(n) index build vs the old per-row slice+findIndex at 1000 rows", () => {
  const messages: { role: string; capability?: string }[] = [];
  for (let i = 0; i < 1000; i += 1) {
    messages.push(
      i % 10 === 0
        ? { role: "assistant", capability: "deep_research" }
        : { role: "user" },
    );
  }
  const reps = 50;
  const t0 = performance.now();
  for (let r = 0; r < reps; r += 1) nextDeepResearchIndex(messages);
  const linear = (performance.now() - t0) / reps;
  const t1 = performance.now();
  for (let r = 0; r < reps; r += 1) {
    messages.map((_, i) =>
      messages.slice(i + 1).findIndex(
        (m) => m.role === "assistant" && m.capability === "deep_research",
      ),
    );
  }
  const quadratic = (performance.now() - t1) / reps;
  console.log(
    `[P-024 index] linear=${linear.toFixed(3)}ms old=${quadratic.toFixed(3)}ms ratio=${(quadratic / linear).toFixed(2)}x`,
  );
  expect(nextDeepResearchIndex(messages)).toHaveLength(messages.length);
});
