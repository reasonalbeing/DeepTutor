"use client";

import { useCallback, useEffect, useLayoutEffect, useRef } from "react";

interface AutoScrollOptions {
  hasMessages: boolean;
  isStreaming: boolean;
  composerHeight: number;
  messageCount: number;
  lastMessageContent?: string;
  lastEventCount?: number;
}

/** Follow layout changes until the reader intentionally leaves the live end.
 * Observe content size, not an arbitrary post-stream timeout: markdown, images
 * and disclosure animations can settle independently of the transport.
 * The scroll root must retain overflow-anchor: none to avoid competing writers.
 */
export function useChatAutoScroll({
  hasMessages, isStreaming, composerHeight, messageCount,
  lastMessageContent, lastEventCount,
}: AutoScrollOptions) {
  const containerRef = useRef<HTMLDivElement>(null);
  const endRef = useRef<HTMLDivElement>(null);
  const shouldAutoScrollRef = useRef(true);
  const positionRef = useRef({ top: 0, height: 0, viewport: 0 });
  // [local patch: P-027] A single in-flight frame for every pin source.
  // Safe: it only coalesces work that was already scheduled, and is cancelled
  // on unmount just like the old per-effect frame id.
  const rafRef = useRef(0);

  const rememberPosition = useCallback((container: HTMLDivElement) => {
    positionRef.current = {
      top: container.scrollTop,
      height: container.scrollHeight,
      viewport: container.clientHeight,
    };
  }, []);

  // [local patch: P-027] Read all geometry before the one scrollTop write.
  // The old pin wrote scrollTop and then called rememberPosition, which read
  // scrollHeight/scrollTop again in the same task — a forced synchronous
  // layout on every streamed token. Safe: `top` is the same clamped value the
  // browser produces and handleScroll already recomputes via Math.min, so the
  // follow/release decision is unchanged.
  const pinToBottom = useCallback(() => {
    const container = containerRef.current;
    if (!container) return;
    // READ phase — no DOM write has happened in this task yet.
    const height = container.scrollHeight;
    const viewport = container.clientHeight;
    // WRITE phase — no geometry is read afterwards.
    container.scrollTop = height;
    positionRef.current = {
      top: Math.max(0, height - viewport),
      height,
      viewport,
    };
  }, []);

  // [local patch: P-027] One rAF coalesces the observer/mutation signals that
  // arrive in a burst into a single pin. The follow flag is read at flush time,
  // exactly as the old ResizeObserver callback did. Safe: only redundant
  // frames are dropped; "follow only while at the live end" is still decided
  // by the same unchanged gesture logic, and the synchronous commit pin above
  // is untouched.
  const flush = useCallback(() => {
    rafRef.current = 0;
    const container = containerRef.current;
    if (!container) return;
    if (shouldAutoScrollRef.current) pinToBottom();
    else rememberPosition(container);
  }, [pinToBottom, rememberPosition]);

  const schedule = useCallback(() => {
    if (rafRef.current) return;
    rafRef.current = requestAnimationFrame(flush);
  }, [flush]);

  // [local patch: P-027] The synchronous pin boundary is deliberately kept:
  // existing behaviour (and the scroll regression tests) require the live end
  // to be in view immediately when a message/token commits. What changed is
  // the *body* of that pin — it now reads geometry once and writes once, with
  // no read after the write, instead of triggering a forced reflow per token.
  // Safe: same guard, same dependency set, same scrollTop, same follow flag.
  useLayoutEffect(() => {
    if (hasMessages && shouldAutoScrollRef.current) pinToBottom();
  }, [pinToBottom, hasMessages, isStreaming, messageCount,
    lastMessageContent, lastEventCount, composerHeight]);

  const handleScroll = useCallback(() => {
    const container = containerRef.current;
    if (!container) return;
    const previous = positionRef.current;
    // The browser clamps scrollTop when content shrinks. That is not a user
    // gesture. Growth never moves it (overflow-anchor: none), so whatever the
    // layout did, the position without the reader is at most the new maximum.
    // Comparing against that keeps a scrollbar drag during streaming, when the
    // reply grows between the drag and its scroll event, a gesture (#2072).
    const max = Math.max(0, container.scrollHeight - container.clientHeight);
    const expected = Math.min(previous.top, max);
    const remaining = container.scrollHeight - container.scrollTop - container.clientHeight;
    if (remaining < 80 && (shouldAutoScrollRef.current || container.scrollTop > expected + 4)) {
      shouldAutoScrollRef.current = true;
    }
    else if (container.scrollTop < expected - 4) shouldAutoScrollRef.current = false;
    rememberPosition(container);
  }, [rememberPosition]);

  useEffect(() => {
    if (!hasMessages) return;
    const container = containerRef.current;
    if (!container) return;
    // A scrollport's own box does not grow with scrollHeight. Observe its
    // content children too: main chat has a wrapper, PartnerChat has rows.
    const observed = new Set<Element>();
    const resize = new ResizeObserver(schedule);
    const observeContent = () => {
      const targets = new Set<Element>([container, ...container.children]);
      for (const target of observed) {
        if (!targets.has(target)) { resize.unobserve(target); observed.delete(target); }
      }
      for (const target of targets) {
        if (!observed.has(target)) { resize.observe(target); observed.add(target); }
      }
      schedule();
    };
    const mutations = new MutationObserver(observeContent);
    mutations.observe(container, { childList: true, subtree: true });
    container.addEventListener("load", schedule, true);
    observeContent();

    const release = () => { shouldAutoScrollRef.current = false; };
    const onWheel = (event: WheelEvent) => { if (event.deltaY < 0) release(); };
    let touchY = 0;
    const onTouchStart = (event: TouchEvent) => { touchY = event.touches[0]?.clientY ?? 0; };
    const onTouchMove = (event: TouchEvent) => {
      const y = event.touches[0]?.clientY ?? 0;
      if (y - touchY > 4) release();
      touchY = y;
    };
    const onKeyDown = (event: KeyboardEvent) => {
      const target = event.target;
      if (target instanceof Element && target.closest("input,textarea,[contenteditable='true']")) return;
      if (["ArrowUp", "PageUp", "Home"].includes(event.key) || (event.key === " " && event.shiftKey)) release();
    };
    const onPointerDown = (event: PointerEvent) => {
      // Opening a trace/citation is deliberate browsing, not late model output.
      // Sending/answering re-arms follow at the existing caller-owned boundary.
      const target = event.target;
      if (target instanceof Element && target.closest("button,a,summary,[role='button']")) release();
    };
    container.addEventListener("wheel", onWheel, { passive: true });
    container.addEventListener("touchstart", onTouchStart, { passive: true });
    container.addEventListener("touchmove", onTouchMove, { passive: true });
    container.addEventListener("keydown", onKeyDown);
    container.addEventListener("pointerdown", onPointerDown, true);
    return () => {
      resize.disconnect(); mutations.disconnect();
      container.removeEventListener("load", schedule, true);
      container.removeEventListener("wheel", onWheel);
      container.removeEventListener("touchstart", onTouchStart);
      container.removeEventListener("touchmove", onTouchMove);
      container.removeEventListener("keydown", onKeyDown);
      container.removeEventListener("pointerdown", onPointerDown, true);
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
    };
  }, [hasMessages, schedule]);

  const scrollToBottom = useCallback((_behavior: ScrollBehavior) => {
    void _behavior;
    pinToBottom();
  }, [pinToBottom]);

  return { containerRef, endRef, shouldAutoScrollRef, scrollToBottom, handleScroll };
}
