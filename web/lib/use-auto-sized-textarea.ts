/**
 * Auto-grow a controlled textarea so it fits its content from a single
 * line up to a fixed maximum, after which it scrolls. Sharing one hook
 * across composers keeps their sizing behavior identical — divergent
 * imperative implementations have previously caused subtle keystroke
 * bugs (e.g. height not shrinking after Backspace on a Shift+Enter
 * line).
 *
 * Measure an out-of-flow textarea instead of resetting the live field.
 * Even a temporary shrink can clamp a sibling chat's scrollTop; restoring
 * the field's height does not restore that position, so the next streamed
 * update pulls the messages back down and makes them jitter while typing.
 */

import { useCallback, useEffect, useLayoutEffect, useRef, type RefObject } from "react"; // [local patch: P-018] useEffect/useRef

const MEASUREMENT_STYLES = [
  "box-sizing", "width", "font-family", "font-size", "font-weight",
  "font-style", "font-stretch", "font-variant", "font-feature-settings",
  "font-variation-settings", "line-height", "letter-spacing", "word-spacing",
  "text-indent", "text-transform", "text-align", "direction", "tab-size",
  "white-space", "word-break", "overflow-wrap",
  "padding-top", "padding-right", "padding-bottom", "padding-left",
  "border-top-width", "border-right-width", "border-bottom-width",
  "border-left-width", "border-style",
] as const;

// [local patch: P-035] 宽度驱动的重测最小间隔。
const WIDTH_MEASURE_MIN_INTERVAL_MS = 150;
// [local patch: P-035] 上一轮测量超过这个耗时（ms）才认为"这次测量很贵"，
// 也只有那时才对宽度驱动的重测做节流。小文档（普通会话、单测环境）不受影响。
const SLOW_MEASURE_MS = 8;

function measureContentHeight(el: HTMLTextAreaElement): number {
  const doc = el.ownerDocument;
  const computed = doc.defaultView!.getComputedStyle(el);
  const mirror = doc.createElement("textarea");
  mirror.rows = el.rows;
  mirror.wrap = el.wrap;
  mirror.value = el.value;
  mirror.tabIndex = -1;
  mirror.setAttribute("aria-hidden", "true");
  for (const property of MEASUREMENT_STYLES) {
    mirror.style.setProperty(property, computed.getPropertyValue(property));
  }
  // No placeholder: wrapped hint text must not grow an empty composer.
  // Copy computed styles because a body-level mirror has different ancestors.
  Object.assign(mirror.style, {
    position: "fixed", left: "-10000px", top: "0", visibility: "hidden",
    height: "auto", minHeight: "0", maxHeight: "none",
    minWidth: "0", maxWidth: "none", overflow: "hidden",
    transition: "none", pointerEvents: "none",
  });
  doc.body.appendChild(mirror);
  try {
    return mirror.scrollHeight;
  } finally {
    mirror.remove();
  }
}

export interface AutoSizedTextareaOptions {
  /** Minimum height in pixels (clamps ``scrollHeight`` from below). */
  min?: number;
  /** Maximum height in pixels; beyond this the textarea scrolls. */
  max?: number;
}

export function useAutoSizedTextarea(
  ref: RefObject<HTMLTextAreaElement | null>,
  value: string,
  { min = 0, max = Number.POSITIVE_INFINITY }: AutoSizedTextareaOptions = {},
): void {
  // [local patch: P-035] 上一次镜像测量的实际耗时是否昂贵。
  const slowMeasureRef = useRef(false);
  const resize = useCallback(() => {
    const el = ref.current;
    if (!el) return;
    const startedAt = typeof performance !== "undefined" ? performance.now() : Date.now();
    const natural = measureContentHeight(el);
    const cost = (typeof performance !== "undefined" ? performance.now() : Date.now()) - startedAt;
    slowMeasureRef.current = cost > SLOW_MEASURE_MS;
    const bounded = Math.min(Math.max(natural, min), max);
    el.style.height = `${bounded}px`;
    el.style.overflowY = natural > max ? "auto" : "hidden";
  }, [ref, min, max]);

  // [local patch: P-018] A keystroke used to run `resize` in a layout effect,
  // i.e. append a mirror and read scrollHeight synchronously inside React's
  // commit. In a long conversation that read forces a full document layout on
  // every key (measured: 60 forced layouts per 60 keys in a 1000-row DOM).
  // Keep the FIRST measurement synchronous so the initial paint has the right
  // height, then coalesce every value-driven measurement into one rAF per
  // frame: a burst of IME/paste/undo/ordinary keys now shares one layout.
  // IME composition, paste, undo/redo and auto-height all still route through
  // `value`, so none of their semantics are changed — only their timing.
  const didInitialMeasureRef = useRef(false);
  const pendingFrameRef = useRef<number | null>(null);
  // [local patch: P-018] One scheduler for BOTH value changes and width
  // changes. A newer request cancels the pending frame, so bursts from either
  // source collapse into a single measurement per frame.
  const scheduleResize = useCallback(() => {
    if (typeof requestAnimationFrame === "undefined") {
      resize();
      return;
    }
    if (pendingFrameRef.current !== null) cancelAnimationFrame(pendingFrameRef.current);
    pendingFrameRef.current = requestAnimationFrame(() => {
      pendingFrameRef.current = null;
      resize();
    });
  }, [resize]);

  useLayoutEffect(() => {
    if (!didInitialMeasureRef.current) {
      didInitialMeasureRef.current = true;
      resize(); // first paint must already have the correct height
      return;
    }
    scheduleResize();
    // [local patch: P-023-5] `resize` is listed to satisfy exhaustive-deps;
    // it is stable unless ref/min/max change, and scheduleResize already
    // depends on it, so scheduling is unchanged. P-018's rAF coalescing and
    // synchronous first measurement are kept exactly as they were.
  }, [scheduleResize, resize, value]);

  useLayoutEffect(() => {
    const el = ref.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    let previousWidth: number | undefined;
    // [local patch: P-035] 宽度变化触发的测量做 150ms 尾随节流。
    // 背景（2026-11-28 实测，长会话 17k 节点）：打开会话后的二十几秒里，
    // 宽度连续变化会让这个观察者每帧都要求重测，而每次重测都要造一个 body 级
    // 镜像再读 scrollHeight —— 等于每秒十几次整页强制排版，长帧稳在每秒 2 帧、
    // 每帧约 45ms。节流后同样的宽度变化只换几次排版，尾随一次保证最终宽度会被
    // 正确测量（不是丢弃）。值与挂载触发的测量路径不变。
    let widthTimer: number | null = null;
    let lastWidthMeasureAt = 0;
    const requestWidthResize = (): void => {
      // [local patch: P-035] 只有上一次测量确实昂贵（长会话里的整页重排）才节流；
      // 小文档、单测环境走原来的立即路径，行为不变。
      if (!slowMeasureRef.current) {
        scheduleResize();
        return;
      }
      const now = typeof performance !== "undefined" ? performance.now() : Date.now();
      const since = now - lastWidthMeasureAt;
      if (since >= WIDTH_MEASURE_MIN_INTERVAL_MS) {
        lastWidthMeasureAt = now;
        scheduleResize();
        return;
      }
      if (widthTimer !== null) return;
      widthTimer = window.setTimeout(() => {
        widthTimer = null;
        lastWidthMeasureAt = performance.now();
        scheduleResize();
      }, WIDTH_MEASURE_MIN_INTERVAL_MS - since);
    };
    const observer = new ResizeObserver(([entry]) => {
      if (!entry) return;
      const width = entry.contentRect.width;
      // Ignore height notifications caused by our own measurement, but keep
      // track of hidden panels so reopening at the same width remeasures.
      if (width === previousWidth) return;
      previousWidth = width;
      if (width > 0) requestWidthResize(); // [local patch: P-018/P-035] rAF + 尾随节流
    });
    observer.observe(el);
    return () => {
      observer.disconnect();
      if (widthTimer !== null) window.clearTimeout(widthTimer);
    };
  }, [ref, scheduleResize]);

  // [local patch: P-018] never let a pending measurement outlive the field.
  useEffect(() => () => {
    if (pendingFrameRef.current !== null) {
      cancelAnimationFrame(pendingFrameRef.current);
      pendingFrameRef.current = null;
    }
  }, []);
}
