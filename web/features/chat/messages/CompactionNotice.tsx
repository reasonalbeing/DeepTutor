"use client";

// [local patch: P-056] 对话历史压缩在对话流里的一条独立记录（分隔式通知卡片）。
//
// 为什么不是助手气泡：压缩是"对话本身发生的事"，不是模型说的话。所以这里用
// 两条细横线把一句小字夹在中间（像书里的场景分隔），一次会话里出现多条时能连读，
// 也不会跟上下两条真正的问答抢注意力。
//
// 为什么刷新后还在：这条记录来自后端落库的 `role="system"` 消息
// （metadata.kind === "compaction"），不是前端本地状态。

import { useCallback, useState } from "react";
import { AlertCircle, Loader2, Minimize2, RotateCcw } from "lucide-react";
import { useTranslation } from "react-i18next";

import { notify } from "@/lib/notifications";
import {
  compactionReasonKey,
  formatCompactionStamp,
  formatCompactionTokens,
  type CompactionNotice as CompactionNoticeData,
} from "@/lib/compaction-notice";
import { CompactionBusyError, compactSession } from "@/lib/session-api";

export interface CompactionNoticeProps {
  notice: CompactionNoticeData;
  /** 后端写的中文兜底文案；详细行没有可展示的数字时用它。 */
  fallbackText?: string;
  /** 消息创建时间（秒），没有 ended_at 时用它显示时刻。 */
  createdAt?: number;
  sessionId?: string | null;
  /** 当前会话有回合在跑：手动压缩会返回 409，按钮先禁用。 */
  busy?: boolean;
  /** 重试跑完后让上层重新拉一次会话，新的压缩记录才会出现在流里。 */
  onRetried?: () => void;
}

export function CompactionNotice({
  notice,
  fallbackText,
  createdAt,
  sessionId,
  busy = false,
  onRetried,
}: CompactionNoticeProps) {
  const { t, i18n } = useTranslation();
  const language = i18n.language;
  const [retrying, setRetrying] = useState(false);

  const stamp = formatCompactionStamp(
    notice.endedAt ?? notice.startedAt ?? createdAt,
    language,
  );
  const before = formatCompactionTokens(notice.tokensBefore, language);
  const after = formatCompactionTokens(notice.tokensAfter, language);
  const tokenLine =
    before !== null && after !== null
      ? t("About {{before}} → {{after}} tokens", { before, after })
      : "";
  const turnsLine =
    notice.droppedTurns !== null && notice.droppedTurns > 0
      ? t("{{turns}} turns compressed", {
          turns: formatCompactionTokens(notice.droppedTurns, language) ?? "",
        })
      : "";
  const reasonKey = compactionReasonKey(notice.reason);
  const reasonText = notice.reason
    ? reasonKey
      ? t(reasonKey)
      : notice.reason
    : "";
  // 数字一个都没有时退回后端那句兜底文案，行不会显得空。
  const detail = notice.failed
    ? reasonText || (fallbackText ?? "").trim()
    : [tokenLine, turnsLine].filter(Boolean).join(" · ") ||
      (fallbackText ?? "").trim();

  const handleRetry = useCallback(() => {
    if (!sessionId || retrying) return;
    setRetrying(true);
    void (async () => {
      try {
        const result = await compactSession(sessionId);
        if (result.summaryFailed) {
          notify(t("Compaction failed"), { tone: "error" });
        } else {
          notify(t("History compacted"));
        }
        onRetried?.();
      } catch (error) {
        notify(
          error instanceof CompactionBusyError
            ? t("Available after the current turn finishes")
            : t("Compaction failed"),
          { tone: "error" },
        );
      } finally {
        setRetrying(false);
      }
    })();
  }, [onRetried, retrying, sessionId, t]);

  const labelClass = notice.failed
    ? "text-[var(--destructive)]"
    : "text-[var(--muted-foreground)]";
  const Icon = notice.failed ? AlertCircle : Minimize2;

  return (
    <div
      role="note"
      data-compaction-notice="true"
      data-compaction-status={notice.failed ? "failed" : "ok"}
      className="flex w-full flex-col items-stretch gap-1 py-1"
    >
      <div className="flex items-center gap-2">
        <span
          aria-hidden="true"
          className="h-px flex-1 bg-[var(--border)]"
        />
        <div
          className={`flex min-w-0 items-center gap-1.5 text-[11.5px] leading-[1.5] ${labelClass}`}
        >
          <Icon aria-hidden="true" className="h-3 w-3 shrink-0 opacity-80" />
          <span className="truncate font-medium">
            {notice.failed
              ? t("History compaction failed")
              : t("History compacted")}
          </span>
          <span className="shrink-0 rounded-full border border-[var(--border)] px-1.5 py-px text-[10px] font-medium uppercase tracking-wide opacity-80">
            {notice.auto ? t("Auto") : t("Manual")}
          </span>
          {stamp ? (
            <span className="shrink-0 text-[10.5px] tabular-nums opacity-70">
              {stamp}
            </span>
          ) : null}
        </div>
        <span
          aria-hidden="true"
          className="h-px flex-1 bg-[var(--border)]"
        />
      </div>
      {detail || (notice.failed && sessionId) ? (
        <div
          className={`flex flex-wrap items-center justify-center gap-x-2 gap-y-1 text-[11px] leading-[1.5] ${labelClass}`}
        >
          {detail ? (
            <span className="min-w-0 text-center opacity-90">{detail}</span>
          ) : null}
          {notice.failed && sessionId ? (
            <>
              <button
                type="button"
                onClick={handleRetry}
                disabled={busy || retrying}
                title={
                  busy
                    ? t("Available after the current turn finishes")
                    : t("Retry")
                }
                className="inline-flex shrink-0 items-center gap-1 rounded-md border border-[var(--destructive)]/30 px-1.5 py-0.5 text-[11px] font-medium text-[var(--destructive)] transition-colors hover:bg-[var(--destructive)]/10 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {retrying ? (
                  <Loader2
                    aria-hidden="true"
                    className="h-3 w-3 animate-spin"
                  />
                ) : (
                  <RotateCcw aria-hidden="true" className="h-3 w-3" />
                )}
                {t("Retry")}
              </button>
              {busy ? (
                <span className="shrink-0 text-[10.5px] opacity-70">
                  {t("Available after the current turn finishes")}
                </span>
              ) : null}
            </>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}

export default CompactionNotice;
