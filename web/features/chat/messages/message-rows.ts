/**
 * Pure row-pairing helpers extracted from ChatMessageList for P-018.
 *
 * The original code did, for EVERY assistant row:
 *   [...visibleMessages.slice(0, index)].reverse().find(m => m.role === "user")
 * That is O(n^2) over a long conversation and allocates a new array on every
 * row on every render. A single forward pass yields the identical "most recent
 * preceding user message" with O(n) and no per-row allocation.
 *
 * [local patch: P-018]
 */

import type { StreamEvent } from "@/features/chat/model/protocol";
import type { MessageAttachment } from "@/features/chat/ChatStateAdapter";
import { hasVisibleMarkdownContent } from "@/lib/markdown-display";
import {
  combineUsage,
  messageUsage,
  type UsageSummary,
} from "./usage-summary";

// [local patch: P-024-1] One shared empty array for rows without attachments.
// `msg.attachments ?? []` allocated a fresh array on every render of every
// row, changing the props of memoised children and invalidating their own
// useMemo caches. No consumer mutates it, so sharing one is safe.
export const EMPTY_ATTACHMENTS: MessageAttachment[] = [];
const EMPTY_EVENTS: StreamEvent[] = [];

// [local patch: P-018] Identity cache keyed by the SOURCE events array. The
// row list is rebuilt on every streamed delta (messages array is cloned), so
// re-filtering every user row each time produced a fresh array and a fresh
// handler even when that row's assistant reply had not changed. Caching by
// source identity keeps the filtered array stable across unrelated deltas;
// WeakMap key means no retention once the source events are gone.
//
// INVARIANT (P-018 review): this cache is correct only because callers REPLACE
// an assistant message's `events` with a fresh array when that turn's events
// change — they never mutate a stored events array in place. Verified against
// every real producer: ChatStateAdapter `STREAM_EVENT` does
// `[...(last?.events ?? []), action.event]`; the deep-research merge does
// `[...(msg.events ?? []), ...(followup.events ?? [])]`; and `SET_MESSAGE_TRACE`
// assigns a fresh `events` array. An in-place `push`/`splice` on a cached source
// would leave `filtered` stale and hand out a handler bound to the old events.
// `tests/message-rows-p018.spec.ts` asserts the purity + fresh-array paths.
const consultationBySource = new WeakMap<object, StreamEvent[]>();
const consultationHandlerByEvents = new WeakMap<StreamEvent[], WeakMap<Function, () => void>>();

export function getConsultationHandler(
  events: StreamEvent[],
  onOpen: ((events: StreamEvent[]) => void) | undefined,
): (() => void) | undefined {
  if (!onOpen) return undefined;
  let handlers = consultationHandlerByEvents.get(events);
  if (!handlers) {
    handlers = new WeakMap();
    consultationHandlerByEvents.set(events, handlers);
  }
  let handler = handlers.get(onOpen);
  if (!handler) {
    handler = () => onOpen(events);
    handlers.set(onOpen, handler);
  }
  return handler;
}

export interface MessageRowPairing<M> {
  msg: M;
  originalIndex: number;
  pairedUserMessage: M | null;
  /** Subagent events carried by the NEXT assistant row; stable per row list. */
  consultationEvents: StreamEvent[];
}

/**
 * Pair each row with the most recent preceding user message, and precompute
 * the consultation events sourced from the following assistant row.
 *
 * Consultation events used to be rebuilt inside the render loop
 * (`filter(...)` on every user row, every render), producing a fresh array and
 * a fresh `() => onOpenConsultation(events)` closure that defeated the
 * `memo` on `UserMessage`. Precomputing them here makes both references stable
 * for as long as `messageRows` itself is stable.
 */
export function pairMessageRows<M extends { role: string; events?: StreamEvent[] }>(
  entries: readonly { msg: M; originalIndex: number }[],
): MessageRowPairing<M>[] {
  const rows: MessageRowPairing<M>[] = [];
  let lastUser: M | null = null;
  for (const { msg, originalIndex } of entries) {
    if (msg.role === "user") lastUser = msg;
    rows.push({
      msg,
      originalIndex,
      pairedUserMessage: msg.role === "user" ? null : lastUser,
      consultationEvents: [],
    });
  }
  for (let i = 0; i < rows.length - 1; i += 1) {
    if (rows[i].msg.role !== "user") continue;
    const next = rows[i + 1];
    if (next.msg.role !== "assistant" || !next.msg.events) continue;
    const source = next.msg.events;
    let filtered = consultationBySource.get(source);
    if (!filtered) {
      filtered = source.filter(
        (event) => event.metadata?.trace_kind === "subagent_event",
      );
      consultationBySource.set(source, filtered);
    }
    rows[i].consultationEvents = filtered; // [local patch: P-018]
  }
  return rows;
}

// ---------------------------------------------------------------------------
// P-024: per-message derived facts and the research-followup index.
// Both were computed inside ChatMessageList's render/map on every streamed
// delta. They depend only on one message (or one immutable message array), so
// they are cached here and reused until that input actually changes.
// ---------------------------------------------------------------------------

/** [local patch: P-024-2] The subset of a message the assistant-row chrome reads. */
export interface AssistantFactsMessage {
  role?: string;
  content: string;
  events?: StreamEvent[];
  attachments?: MessageAttachment[];
}

export interface AssistantFacts {
  /** Same value as hasVisibleMarkdownContent(msg.content). */
  hasMarkdown: boolean;
  /** Same event the old [...events].reverse().find(...) returned. */
  terminalError: StreamEvent | undefined;
  stopped: boolean;
  emptyResponse: boolean;
  terminalErrorRetryable: boolean;
  /** Lazily memoised messageUsage(msg.events) — only finished rows ask. */
  usage: () => UsageSummary | null;
}

interface AssistantFactsEntry {
  content: string;
  events: StreamEvent[] | undefined;
  attachments: MessageAttachment[] | undefined;
  facts: AssistantFacts;
}

// [local patch: P-024-2] Keyed by the message object; the three input
// identities are checked on every hit. ChatStateAdapter replaces the changed
// message object and its `events` array on a streamed delta, so settled rows
// are free; an in-place content/attachments change is detected too. The only
// unguarded case is an in-place mutation of the SAME events array — excluded
// by the same producer invariant documented for P-018 above.
const assistantFactsByMessage = new WeakMap<AssistantFactsMessage, AssistantFactsEntry>();

/**
 * [local patch: P-024-2] Derive every assistant-row fact in one backward scan.
 * The original code called hasVisibleMarkdownContent twice and cloned+
 * reversed `events` up to twice per row per render, plus two forward `some()`
 * scans. The reverse loop here walks the same array once, allocates nothing,
 * and returns the same values (see tests/message-rows-p024.spec.ts).
 */
export function getAssistantFacts(msg: AssistantFactsMessage): AssistantFacts {
  const cached = assistantFactsByMessage.get(msg);
  if (
    cached &&
    cached.content === msg.content &&
    cached.events === msg.events &&
    cached.attachments === msg.attachments
  ) {
    return cached.facts;
  }

  const events = msg.events ?? EMPTY_EVENTS;
  const hasMarkdown = hasVisibleMarkdownContent(msg.content);
  let terminalError: StreamEvent | undefined;
  let cancelledDone = false;
  let hasMaterialEvent = false;
  for (let idx = events.length - 1; idx >= 0; idx -= 1) {
    const event = events[idx];
    if (
      !terminalError &&
      event.type === "error" &&
      Boolean(event.metadata?.turn_terminal)
    ) {
      terminalError = event;
    }
    if (
      !cancelledDone &&
      event.type === "done" &&
      event.metadata?.status === "cancelled"
    ) {
      cancelledDone = true;
    }
    if (
      !hasMaterialEvent &&
      (event.type === "result" ||
        event.type === "tool_call" ||
        event.type === "tool_result" ||
        event.type === "wait_for_input")
    ) {
      hasMaterialEvent = true;
    }
  }
  // No terminal marker and no visible prose: the old code fell back to the
  // LAST plain error event. Keep the same fallback and the same order.
  if (!terminalError && !hasMarkdown) {
    for (let idx = events.length - 1; idx >= 0; idx -= 1) {
      if (events[idx].type === "error") {
        terminalError = events[idx];
        break;
      }
    }
  }

  const usageHolder: { value: UsageSummary | null; computed: boolean } = {
    value: null,
    computed: false,
  };
  const facts: AssistantFacts = {
    hasMarkdown,
    terminalError,
    stopped:
      terminalError?.metadata?.status === "cancelled" || cancelledDone,
    emptyResponse: !hasMarkdown && !msg.attachments?.length && !hasMaterialEvent,
    terminalErrorRetryable: Boolean(
      (terminalError?.metadata as { retryable?: boolean } | undefined)
        ?.retryable,
    ),
    usage: () => {
      if (!usageHolder.computed) {
        usageHolder.value = messageUsage(msg.events);
        usageHolder.computed = true;
      }
      return usageHolder.value;
    },
  };
  assistantFactsByMessage.set(msg, {
    content: msg.content,
    events: msg.events,
    attachments: msg.attachments,
    facts,
  });
  return facts;
}

/**
 * [local patch: P-024-3] For each index, the next deep_research assistant row
 * strictly after it, or -1. The old code did `visibleMessages.slice(i + 1)
 * .findIndex(...)` inside TWO separate useMemos — O(n²) with a fresh array per
 * research turn. One reverse pass gives both consumers exactly the row they
 * used to find. Int32Array keeps the per-row index allocation-free after this.
 */
export function nextDeepResearchIndex(
  messages: readonly { role: string; capability?: string }[],
): Int32Array {
  const next = new Int32Array(messages.length).fill(-1);
  let upcoming = -1;
  for (let idx = messages.length - 1; idx >= 0; idx -= 1) {
    next[idx] = upcoming;
    const msg = messages[idx];
    if (msg.role === "assistant" && msg.capability === "deep_research") {
      upcoming = idx;
    }
  }
  return next;
}

/**
 * [local patch: P-024-4] Prefix usage totals keyed by original row index.
 * Identical to cumulativeMessageUsage(messageRows.map(r => r.msg)), but reuses
 * the per-message memoised messageUsage result so a streamed delta no longer
 * rescans every settled row's events to rebuild the prefix map.
 */
export function cumulativeUsageForRows(
  rows: readonly { msg: AssistantFactsMessage; originalIndex: number }[],
): Map<number, UsageSummary> {
  const result = new Map<number, UsageSummary>();
  let running: UsageSummary = {};
  for (const row of rows) {
    const usage =
      row.msg.role === "assistant" ? getAssistantFacts(row.msg).usage() : null;
    if (usage) {
      running = { ...combineUsage([running, usage]), call_details: [] };
    }
    result.set(row.originalIndex, running);
  }
  return result;
}
