import { describe, expect, it } from 'vitest'
import {
  CHAT_WINDOW_INITIAL_ROWS,
  CHAT_WINDOW_MAX_ROWS,
  chatWindowAround,
  chatWindowTail,
  extendChatWindow,
} from '@/features/chat/messages/chat-window'

// [local patch: P-031 fix] 跳转不再把行预算设成 Infinity：窗口以目标行为中心
// 开一段，向上/向下扩展时最多保留 CHAT_WINDOW_MAX_ROWS 行，回到末尾收回尾窗。
describe('P-031 fix: anchored window', () => {
  it('opens around a far row instead of retaining the whole history', () => {
    const range = chatWindowAround(1000, 500, 24, 24)
    expect(range.start).toBe(476)
    expect(range.end).toBe(525)
    expect(range.end - range.start).toBe(49)
  })

  it('caps the window when extending upwards', () => {
    let range = chatWindowAround(1000, 500, 24, 24)
    for (let i = 0; i < 20; i += 1) {
      range = extendChatWindow(range, 1000, 24, 'up')
    }
    expect(range.end - range.start).toBeLessThanOrEqual(CHAT_WINDOW_MAX_ROWS)
    expect(range.start).toBeGreaterThanOrEqual(0)
    expect(range.end).toBeLessThanOrEqual(1000)
  })

  it('returns to the tail window near the end', () => {
    const range = chatWindowTail(1000)
    expect(range.start).toBe(1000 - CHAT_WINDOW_INITIAL_ROWS)
    expect(range.end).toBe(1000)
  })
})
