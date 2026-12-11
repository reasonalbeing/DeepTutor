/**
 * [local patch: P-031] 会话列表窗口化：只保留末尾若干行在文档里。
 *
 * 背景（2026-11-27 实测）：一个长会话渲染出 115,577 个 DOM 节点，此后每次
 * 样式重算/布局要 50–900 ms，出帧从 166 帧/秒掉到 73 帧/秒，而 React 提交
 * 仍是 0.6 ms。也就是说慢的不是计算，是文档规模。
 *
 * 这里的取舍：**只按行数截断，从顶部收起**，因为
 *  - 追加/流式输出只会影响尾部，窗口天然包含尾部，自动滚动语义不变；
 *  - 顶部收起是"读者要看更早的内容"这个明确动作，可以给一个按钮，
 *    不需要凭空猜测滚动位置。
 *
 * 纯函数集中在这里，便于单测；DOM 侧的锚定补偿放在组件里。
 */

/** 首屏默认保留的末尾行数（一行 ≈ 一条消息，提问+回答算两行）。 */
export const CHAT_WINDOW_INITIAL_ROWS = 24;

/** 至少放多少行（下限，避免每次只补一点点导致滚动时连续触发）。 */
export const CHAT_WINDOW_STEP_ROWS = 24;

/** 一次最多放多少行（上限，避免一次把整段历史都铺进文档）。 */
export const CHAT_WINDOW_MAX_STEP_ROWS = 80;

/**
 * 距顶部多少像素以内就自动加载上一段。
 * 取"半屏"与最小值的较大者：读者还没真正顶到边框时内容就接上了，
 * 快速滚动也不会看见空白。
 */
export const CHAT_WINDOW_LOAD_THRESHOLD_PX = 160;
export const CHAT_WINDOW_LOAD_THRESHOLD_RATIO = 0.5;

/** 滚到接近顶部了吗（自动加载的触发条件）。 */
export function shouldLoadOlderRows(
  scrollTop: number,
  clientHeight: number,
  thresholdPx: number = CHAT_WINDOW_LOAD_THRESHOLD_PX,
): boolean {
  const runway = Math.max(thresholdPx, Math.round(clientHeight * CHAT_WINDOW_LOAD_THRESHOLD_RATIO));
  return scrollTop <= runway;
}

/**
 * 这次该补多少行。
 *
 * 判断依据是**实测的行高**：补进来的内容要盖过一屏半，读者才不会"滚一下、
 * 停一下、再滚一下"；同时用上下限夹住，避免行很矮时一次塞几百行。
 */
export function chatWindowStepRows(
  avgRowHeight: number,
  viewportHeight: number,
  floor: number = CHAT_WINDOW_STEP_ROWS,
  ceiling: number = CHAT_WINDOW_MAX_STEP_ROWS,
): number {
  if (!Number.isFinite(avgRowHeight) || avgRowHeight < 8 || viewportHeight <= 0) return floor;
  const need = Math.ceil((viewportHeight * 1.5) / avgRowHeight);
  return Math.min(ceiling, Math.max(floor, need));
}

/**
 * 顶部应当收起的行数。
 * 预算为 Infinity（或非有限值）时不收起任何行；预算过小时按下限处理。
 */
export function chatWindowStart(totalRows: number, budget: number | undefined): number {
  if (totalRows <= 0) return 0;
  if (budget === undefined || !Number.isFinite(budget)) return 0;
  const cap = Math.min(totalRows, Math.max(1, Math.floor(budget)));
  return Math.max(0, totalRows - cap);
}

/** 读者要求看更早的行时，下一次的预算。 */
export function nextChatWindowBudget(
  current: number | undefined,
  totalRows: number,
  step: number = CHAT_WINDOW_STEP_ROWS,
): number {
  const base =
    current === undefined || !Number.isFinite(current)
      ? totalRows
      : Math.min(totalRows, Math.max(1, Math.floor(current)));
  return Math.min(totalRows, base + step);
}

/** [local patch: P-031 fix] 单个窗口最多保留的行数。 */
export const CHAT_WINDOW_MAX_ROWS = 320;

/** [local patch: P-031 fix] 一段连续的行区间，`end` 为开区间。 */
export interface ChatWindowRange {
  start: number;
  end: number;
}

/** 末尾窗口：保留最后 `budget` 行，新消息总在窗口内。 */
export function chatWindowTail(
  totalRows: number,
  budget: number = CHAT_WINDOW_INITIAL_ROWS,
): ChatWindowRange {
  if (totalRows <= 0) return { start: 0, end: 0 };
  const cap = Math.min(totalRows, Math.max(1, Math.floor(budget)));
  return { start: totalRows - cap, end: totalRows };
}

/**
 * 以某一行为中心开窗：前后各 `before` / `after` 行。
 * 跳到大纲里的某一轮时用它，定位完成后就不会再把整段历史留在文档里。
 */
export function chatWindowAround(
  totalRows: number,
  anchorIndex: number,
  before: number = CHAT_WINDOW_INITIAL_ROWS,
  after: number = CHAT_WINDOW_INITIAL_ROWS,
): ChatWindowRange {
  if (totalRows <= 0) return { start: 0, end: 0 };
  const anchor = Math.min(Math.max(0, Math.floor(anchorIndex)), totalRows - 1);
  const start = Math.max(0, anchor - before);
  const end = Math.min(totalRows, anchor + after + 1);
  return clampChatWindow({ start, end }, totalRows, anchor);
}

/** 把窗口夹到文档范围内，并保证最多 `CHAT_WINDOW_MAX_ROWS` 行。 */
export function clampChatWindow(
  range: ChatWindowRange,
  totalRows: number,
  anchor?: number,
): ChatWindowRange {
  let start = Math.max(0, Math.min(Math.floor(range.start), totalRows));
  let end = Math.max(start, Math.min(Math.floor(range.end), totalRows));
  if (end - start <= CHAT_WINDOW_MAX_ROWS) return { start, end };
  const center = anchor ?? Math.floor((start + end) / 2);
  start = Math.max(0, center - Math.floor(CHAT_WINDOW_MAX_ROWS / 2));
  end = Math.min(totalRows, start + CHAT_WINDOW_MAX_ROWS);
  start = Math.max(0, end - CHAT_WINDOW_MAX_ROWS);
  return { start, end };
}

/** 向一侧多放一段，超出上限时从另一侧收回。 */
export function extendChatWindow(
  range: ChatWindowRange,
  totalRows: number,
  step: number,
  direction: "up" | "down",
): ChatWindowRange {
  const next = { start: range.start, end: range.end };
  if (direction === "up") next.start = Math.max(0, next.start - step);
  else next.end = Math.min(totalRows, next.end + step);
  return clampChatWindow(
    next,
    totalRows,
    direction === "up" ? next.start : next.end - 1,
  );
}

/**
 * 找到元素所在的可滚动祖先。
 * 顶部插入内容后要把 scrollTop 加上高度差，才不会把读者正在看的那一行顶走。
 */
export function findScrollParent(el: HTMLElement | null): HTMLElement | null {
  let node: HTMLElement | null = el?.parentElement ?? null;
  while (node) {
    const style = window.getComputedStyle(node);
    const overflowY = style.overflowY;
    if (
      (overflowY === "auto" || overflowY === "scroll" || overflowY === "overlay") &&
      node.scrollHeight > node.clientHeight
    ) {
      return node;
    }
    node = node.parentElement;
  }
  return null;
}
