/**
 * [local patch: P-056] 对话历史压缩的读取、识别与格式化。
 *
 * 后端把每次压缩落成一条 `role="system"` 的消息，`metadata_json` 形如：
 * `{kind:"compaction", auto, status, tokens_before, tokens_after,
 *   dropped_turns, started_at, ended_at, reason}`。
 * 前端据此在对话流里画一条独立的分隔式通知（不是助手气泡），刷新后仍在，
 * 因为它来自落库消息而不是本地状态。
 *
 * 所有函数都是纯函数：解析对缺字段宽容（老数据/半成品行不会炸）、
 * 不认识的值一律降级成"不知道"，由组件决定隐藏哪一行。
 */

export const COMPACTION_NOTICE_KIND = "compaction";

export interface CompactionNotice {
  /** 自动压缩（后端自己触发）还是用户手动 `/compact`。 */
  auto: boolean;
  failed: boolean;
  /** 压缩前/后的上下文 token 数；后端可能是估算值，UI 上按"约"呈现。 */
  tokensBefore: number | null;
  tokensAfter: number | null;
  /** 被折叠进摘要的历史轮数。 */
  droppedTurns: number | null;
  startedAt: number | null;
  endedAt: number | null;
  /** 失败原因（成功时为空串）。未知代码原样展示。 */
  reason: string;
}

function finiteNumber(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

/** 读取压缩通知元数据；不是压缩通知时返回 null。 */
export function readCompactionNotice(
  metadata: Record<string, unknown> | null | undefined,
): CompactionNotice | null {
  if (!metadata || metadata.kind !== COMPACTION_NOTICE_KIND) return null;
  return {
    // 缺字段时按自动处理：手动压缩一定会带 auto:false。
    auto: metadata.auto !== false,
    failed: metadata.status === "failed",
    tokensBefore: finiteNumber(metadata.tokens_before),
    tokensAfter: finiteNumber(metadata.tokens_after),
    droppedTurns: finiteNumber(metadata.dropped_turns),
    startedAt: finiteNumber(metadata.started_at),
    endedAt: finiteNumber(metadata.ended_at),
    reason: typeof metadata.reason === "string" ? metadata.reason.trim() : "",
  };
}

/** 这条消息是不是"压缩通知"行。其它 system 消息仍然不渲染。 */
export function isCompactionNoticeMessage(message: {
  role?: string;
  metadata?: Record<string, unknown> | null;
}): boolean {
  return message.role === "system" && readCompactionNotice(message.metadata) !== null;
}

/** 只需要事件流里跟压缩相关的三个字段，因此不依赖完整的 StreamEvent 类型。 */
interface CompactionStageEvent {
  type?: string;
  source?: string;
  stage?: string;
}

/**
 * 这条消息的事件流是不是以"正在压缩"收尾。
 *
 * 压缩是同步阻塞的，但 `summarize_context` 阶段会实时推 stage_start /
 * progress / stage_end（失败时另有 error）。倒着找到最近一个该阶段的事件即可：
 * 它还是 start/progress 就说明还在压缩，是 stage_end 或 error 就说明已经结束。
 * 只读事件、不插入任何消息，所以不会因为多次 progress 事件重复出现。
 */
export function isCompactionRunning(
  events: readonly CompactionStageEvent[] | undefined,
): boolean {
  if (!events?.length) return false;
  for (let index = events.length - 1; index >= 0; index -= 1) {
    const event = events[index];
    if (
      event?.source !== "context_builder" ||
      event.stage !== "summarize_context"
    ) {
      continue;
    }
    return event.type !== "stage_end" && event.type !== "error";
  }
  return false;
}

/**
 * 失败原因代码 → 文案 key。后端目前没有固定词表，所以只覆盖最常见几种；
 * 命中不了的原样显示（宁可露出原始信息，也不要编一个更模糊的中文）。
 */
const REASON_KEYS: Record<string, string> = {
  llm_error: "The summary model call failed",
  model_error: "The summary model call failed",
  summary_failed: "The summary model call failed",
  summarizer_failed: "The summary model call failed",
  timeout: "The summary model timed out",
  timed_out: "The summary model timed out",
  empty_summary: "The summary came back empty",
  empty: "The summary came back empty",
  too_short: "There was not enough history to summarize",
  no_history: "There was not enough history to summarize",
  nothing_to_compact: "There was not enough history to summarize",
  save_failed: "The summary could not be saved",
  persist_failed: "The summary could not be saved",
};

export function compactionReasonKey(reason: string): string | null {
  const code = reason.trim().toLowerCase();
  return code ? REASON_KEYS[code] ?? null : null;
}

/** token 数字按界面语言分组（12,345 / 12 345），并夹住异常值。 */
export function formatCompactionTokens(
  value: number | null,
  language: string | undefined,
): string | null {
  if (value === null) return null;
  return new Intl.NumberFormat(language || undefined).format(
    Math.max(0, Math.round(value)),
  );
}

/** 压缩发生的时间，只要时刻（HH:mm）；没有时间戳时返回空串。 */
export function formatCompactionStamp(
  seconds: number | null | undefined,
  language: string | undefined,
): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) {
    return "";
  }
  try {
    return new Intl.DateTimeFormat(language || undefined, {
      hour: "2-digit",
      minute: "2-digit",
    }).format(new Date(seconds * 1000));
  } catch {
    return "";
  }
}
