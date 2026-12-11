// [local patch: P-056] 压缩通知在对话流里的渲染契约：
// 1) kind="compaction" 的 system 行渲染成一条独立记录（token 数字 + 状态）；
// 2) 其它 system 行仍然不渲染；
// 3) 失败记录带重试按钮，回合进行中时禁用；
// 4) 压缩进行中state在消息流尾部可见，stage_end 后消失。
import { render, screen } from "@testing-library/react";
import { expect, it } from "vitest";

import { ChatMessageList } from "@/features/chat/messages";
import { initI18n } from "@/i18n/init";
import type { StreamEvent } from "@/features/chat/model/protocol";

initI18n("en");

const base = {
  onCopyAssistantMessage: async () => undefined,
  onRegenerateMessage: () => undefined,
};

const compactionRow = {
  id: 42,
  role: "system" as const,
  content: "对话历史已压缩（自动）",
  parentMessageId: 41,
  metadata: {
    kind: "compaction",
    auto: true,
    status: "ok",
    tokens_before: 12345,
    tokens_after: 2100,
    dropped_turns: 18,
    started_at: 1796710000.1,
    ended_at: 1796710030.2,
    reason: "",
  },
};

const failedRow = {
  id: 43,
  role: "system" as const,
  content: "对话历史压缩失败",
  parentMessageId: 41,
  metadata: {
    kind: "compaction",
    auto: false,
    status: "failed",
    tokens_before: 12345,
    tokens_after: null,
    dropped_turns: null,
    started_at: 1796710000.1,
    ended_at: 1796710030.2,
    reason: "llm_error",
  },
};

function compactionStageEvent(
  type: string,
  seq: number,
): StreamEvent {
  return {
    type,
    source: "context_builder",
    stage: "summarize_context",
    content: "",
    metadata: { call_kind: "llm_summarization" },
    timestamp: 1796710000 + seq,
    seq,
  } as unknown as StreamEvent;
}

it("renders a compaction notice with token figures and status", () => {
  const { container } = render(
    <ChatMessageList
      messages={[compactionRow]}
      isStreaming={false}
      {...base}
    />,
  );
  const notice = container.querySelector("[data-compaction-notice]");
  expect(notice).not.toBeNull();
  expect(notice?.getAttribute("data-compaction-status")).toBe("ok");
  expect(screen.getByText("History compacted")).toBeInTheDocument();
  // token 数字带分组，并且整体是"约…→…"的语义。
  expect(screen.getByText(/12,345/)).toBeInTheDocument();
  expect(screen.getByText(/2,100/)).toBeInTheDocument();
  expect(screen.getByText(/18 turns compressed/)).toBeInTheDocument();
  expect(screen.getByText("Auto")).toBeInTheDocument();
});

it("does not render a system row that is not a compaction notice", () => {
  const { container } = render(
    <ChatMessageList
      messages={[
        {
          id: 44,
          role: "system",
          content: "quiz follow-up context must stay hidden",
          parentMessageId: 41,
        },
      ]}
      isStreaming={false}
      {...base}
    />,
  );
  expect(container.querySelector("[data-compaction-notice]")).toBeNull();
  expect(
    screen.queryByText(/quiz follow-up context must stay hidden/),
  ).toBeNull();
});

it("offers a retry on a failed compaction, disabled while a turn runs", () => {
  const { container, rerender } = render(
    <ChatMessageList
      messages={[failedRow]}
      isStreaming={false}
      sessionId="session-1"
      {...base}
    />,
  );
  expect(screen.getByText("History compaction failed")).toBeInTheDocument();
  // reason 代码映射成文案，不把 llm_error 这种内部词直接摊给用户。
  expect(screen.getByText("The summary model call failed")).toBeInTheDocument();
  expect(screen.getByText("Manual")).toBeInTheDocument();
  const retry = screen.getByRole("button", { name: "Retry" });
  expect(retry).toBeEnabled();

  rerender(
    <ChatMessageList
      messages={[failedRow]}
      isStreaming
      sessionId="session-1"
      {...base}
    />,
  );
  expect(screen.getByRole("button", { name: "Retry" })).toBeDisabled();
  expect(
    screen.getByText("Available after the current turn finishes"),
  ).toBeInTheDocument();
  expect(container.querySelector("[data-compaction-status]")).not.toBeNull();
});

it("shows a live compaction status until the stage ends", () => {
  const runningRow = {
    id: 45,
    role: "assistant" as const,
    content: "",
    parentMessageId: 41,
    events: [
      compactionStageEvent("stage_start", 1),
      compactionStageEvent("progress", 2),
    ],
  };
  const { container, rerender } = render(
    <ChatMessageList messages={[runningRow]} isStreaming {...base} />,
  );
  expect(container.querySelector("[data-compaction-running]")).not.toBeNull();
  expect(
    screen.getByText("Compacting conversation history…"),
  ).toBeInTheDocument();

  rerender(
    <ChatMessageList
      messages={[
        {
          ...runningRow,
          events: [
            compactionStageEvent("stage_start", 1),
            compactionStageEvent("progress", 2),
            compactionStageEvent("stage_end", 3),
          ],
        },
      ]}
      isStreaming
      {...base}
    />,
  );
  expect(container.querySelector("[data-compaction-running]")).toBeNull();
});
