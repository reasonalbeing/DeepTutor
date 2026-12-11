import { useRef } from "react";
import { act, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { useAutoSizedTextarea } from "@/lib/use-auto-sized-textarea";

let notifyResize: ResizeObserverCallback;
const disconnect = vi.fn();
let contentHeight = 26;
// [local patch: P-018] deterministic rAF so the coalescing behaviour can be
// asserted synchronously in jsdom (real rAF is timing-dependent).
let rafQueue: Array<FrameRequestCallback | null> = [];
function flushFrames() {
  act(() => {
    const queued = rafQueue;
    rafQueue = [];
    for (const cb of queued) cb?.(0);
  });
}

function Input({ value = "", min = 28 }: { value?: string; min?: number }) {
  const ref = useRef<HTMLTextAreaElement>(null);
  useAutoSizedTextarea(ref, value, { min, max: 200 });
  return <textarea ref={ref} value={value} readOnly rows={1} placeholder="Ask about this material…" />;
}

function resize(width: number) {
  act(() => notifyResize(
    [{ contentRect: { width } } as ResizeObserverEntry],
    {} as ResizeObserver,
  ));
  flushFrames(); // [local patch: P-018] width changes are rAF-scheduled too
}

beforeEach(() => {
  contentHeight = 26;
  rafQueue = [];
  disconnect.mockClear();
  vi.stubGlobal("requestAnimationFrame", (cb: FrameRequestCallback) => {
    rafQueue.push(cb);
    return rafQueue.length - 1;
  });
  vi.stubGlobal("cancelAnimationFrame", (id: number) => { rafQueue[id] = null; });
  vi.stubGlobal("ResizeObserver", class {
    constructor(callback: ResizeObserverCallback) { notifyResize = callback; }
    observe() {}
    disconnect = disconnect;
  });
  vi.spyOn(HTMLElement.prototype, "scrollHeight", "get").mockImplementation(function (this: HTMLElement) {
    const field = this as HTMLTextAreaElement;
    // Browsers include a wrapping placeholder even when the value is empty.
    return !field.value && field.placeholder ? 520 : contentHeight;
  });
});

afterEach(() => vi.unstubAllGlobals());

it("keeps an empty field compact without losing its placeholder", () => {
  const { rerender } = render(<Input />);
  const input = screen.getByRole("textbox");
  expect(input).toHaveStyle({ height: "28px", overflowY: "hidden" });
  expect(input).toHaveAttribute("placeholder", "Ask about this material…");
  rerender(<Input min={64} />);
  flushFrames(); // [local patch: P-018] value-driven measurement now runs in rAF
  expect(input).toHaveStyle({ height: "64px" });
});

it("caps long input and shrinks again after sending or deleting it", () => {
  contentHeight = 520;
  const { rerender } = render(<Input value={"line\n".repeat(20)} />);
  const input = screen.getByRole("textbox");
  expect(input).toHaveStyle({ height: "200px", overflowY: "auto" });
  contentHeight = 26;
  rerender(<Input />);
  flushFrames(); // [local patch: P-018]
  expect(input).toHaveStyle({ height: "28px", overflowY: "hidden" });
});

it("remeasures wrapping when a sidebar changes width, but ignores height-only notifications", () => {
  contentHeight = 156;
  const { unmount } = render(<Input value="A question that wraps in a narrow sidebar" />);
  const input = screen.getByRole("textbox");
  resize(150);
  expect(input).toHaveStyle({ height: "156px" });
  contentHeight = 52;
  resize(400);
  expect(input).toHaveStyle({ height: "52px" });
  const measured = vi.spyOn(HTMLElement.prototype, "scrollHeight", "get");
  measured.mockClear();
  resize(400);
  expect(measured).not.toHaveBeenCalled();
  unmount();
  expect(disconnect).toHaveBeenCalledOnce();
});

it("remeasures after a hidden panel reopens at the same width", () => {
  const { rerender } = render(<Input value="Question" />);
  resize(400);
  resize(0);
  contentHeight = 0;
  rerender(<Input value={"Question\n".repeat(8)} />);
  flushFrames(); // [local patch: P-018]
  contentHeight = 208;
  resize(400);
  expect(screen.getByRole("textbox")).toHaveStyle({ height: "200px", overflowY: "auto" });
});

// [local patch: P-018] Multiple keystrokes in one frame must produce ONE
// measurement (the whole point of the change), while the final value still
// determines the height and IME/paste/undo all take the same path.
it("coalesces a burst of value changes into a single measurement per frame", () => {
  const measured = vi.spyOn(HTMLElement.prototype, "scrollHeight", "get");
  const { rerender } = render(<Input />);
  measured.mockClear();
  contentHeight = 40;
  rerender(<Input value="a" />);
  rerender(<Input value="ab" />);
  rerender(<Input value="abc" />);
  expect(measured).not.toHaveBeenCalled();
  flushFrames();
  expect(measured).toHaveBeenCalledTimes(1);
  expect(screen.getByRole("textbox")).toHaveStyle({ height: "40px" });
  // A later frame is still measured normally (height shrinks after clear).
  contentHeight = 26;
  rerender(<Input value="" />);
  flushFrames();
  expect(measured).toHaveBeenCalledTimes(2);
  expect(screen.getByRole("textbox")).toHaveStyle({ height: "28px" });
});

// [local patch: P-023-5] These two cases pin down why no "newline count"
// shortcut was added: wrapping changes height without changing newline count,
// and newline changes must still shrink back. P-018's measurement path is
// deliberately left intact, so both go through the same mirror measurement.
it("remeasures when wrapping changes but the newline count does not", () => {
  const { rerender } = render(<Input value="short" />);
  const input = screen.getByRole("textbox");
  expect(input).toHaveStyle({ height: "28px" });
  contentHeight = 78; // same single line, now wrapping into three rows
  rerender(<Input value="a long single line that wraps into three visual rows" />);
  flushFrames();
  expect(input).toHaveStyle({ height: "78px" });
});

it("remeasures in both directions when the newline count changes", () => {
  const { rerender } = render(<Input value="one" />);
  const input = screen.getByRole("textbox");
  contentHeight = 54;
  rerender(<Input value={"one\ntwo\nthree"} />);
  flushFrames();
  expect(input).toHaveStyle({ height: "54px" });
  contentHeight = 26;
  rerender(<Input value="one" />);
  flushFrames();
  expect(input).toHaveStyle({ height: "28px" });
});
