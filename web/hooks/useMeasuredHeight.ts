"use client";

import { useEffect, useRef, useState } from "react";

export function useMeasuredHeight<T extends HTMLElement>() {
  const ref = useRef<T>(null);
  const [height, setHeight] = useState(0);
  // [local patch: P-027] One in-flight frame and the last committed height.
  // Safe: both are bookkeeping only; the returned value is still the same
  // bounding-box height the caller already received.
  const rafRef = useRef(0);
  const lastHeightRef = useRef(0);

  useEffect(() => {
    const element = ref.current;
    if (!element || typeof ResizeObserver === "undefined") return;

    // [local patch: P-027] Coalesce the initial measure and every resize into
    // a single rAF, and skip React work when the height did not change. The old
    // code measured synchronously on mount and on each ResizeObserver callback,
    // interleaving a geometry read with the consumer's scrollTop write. Safe:
    // the value is still the element's bounding-box height; only when it is
    // read (one frame later) and redundant re-renders change, never content.
    const flush = () => {
      rafRef.current = 0;
      const next = element.getBoundingClientRect().height;
      if (next === lastHeightRef.current) return;
      lastHeightRef.current = next;
      setHeight(next);
    };
    const schedule = () => {
      if (rafRef.current) return;
      rafRef.current = requestAnimationFrame(flush);
    };
    schedule();

    const observer = new ResizeObserver(schedule);
    observer.observe(element);
    return () => {
      observer.disconnect();
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
    };
  }, []);

  return { ref, height };
}
