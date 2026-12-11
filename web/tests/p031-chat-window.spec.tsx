import { act, render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import { ChatMessageList } from '@/features/chat/messages'
import {
  CHAT_WINDOW_INITIAL_ROWS,
  CHAT_WINDOW_MAX_ROWS,
  CHAT_WINDOW_MAX_STEP_ROWS,
  CHAT_WINDOW_STEP_ROWS,
  chatWindowAround,
  chatWindowStart,
  chatWindowStepRows,
  chatWindowTail,
  extendChatWindow,
  findScrollParent,
  nextChatWindowBudget,
  shouldLoadOlderRows,
} from '@/features/chat/messages/chat-window'
import type { StreamEvent } from '@/features/chat/model/protocol'
import { initI18n } from '@/i18n/init'

initI18n('en')

// [local patch: P-031] 窗口化的纯函数与"只渲染末尾若干行"的行为护栏。
// 背景：2026-11-27 实测一个长会话渲染出 115,577 个 DOM 节点，出帧从
// 166 帧/秒掉到 73 帧/秒；截断到末尾 24 行后应只保留固定数量的行。
// 交互是"滚到接近顶部自动接上一段"，没有按钮。

/** 列表组件本身的 props 类型（组件未导出 ChatMessageItem）。 */
type ListMessage = {
  id: number
  role: 'user' | 'assistant'
  content: string
  parentMessageId: number | null
  events?: StreamEvent[]
  requestSnapshot?: {
    content: string
    enabledTools: string[]
    knowledgeBases: string[]
    language: string
  }
}

describe('chat window maths', () => {
  it('renders every row when the budget is absent or unbounded', () => {
    expect(chatWindowStart(120, undefined)).toBe(0)
    expect(chatWindowStart(120, Number.POSITIVE_INFINITY)).toBe(0)
    expect(chatWindowStart(120, Number.NaN)).toBe(0)
  })

  it('hides only what sits above the tail window', () => {
    expect(chatWindowStart(120, 24)).toBe(96)
    expect(chatWindowStart(120, 120)).toBe(0)
    expect(chatWindowStart(120, 500)).toBe(0)
    expect(chatWindowStart(10, 24)).toBe(0)
    expect(chatWindowStart(0, 24)).toBe(0)
  })

  it('grows by the requested step and never past the total', () => {
    expect(nextChatWindowBudget(24, 120)).toBe(24 + CHAT_WINDOW_STEP_ROWS)
    expect(nextChatWindowBudget(24, 120, 40)).toBe(64)
    expect(nextChatWindowBudget(96, 120, 40)).toBe(120)
    expect(nextChatWindowBudget(undefined, 120)).toBe(120)
    expect(nextChatWindowBudget(Number.POSITIVE_INFINITY, 120)).toBe(120)
  })

  it('triggers before the reader hits the very top', () => {
    // 视口 900px → 半屏 450px 的提前量。
    expect(shouldLoadOlderRows(0, 900)).toBe(true)
    expect(shouldLoadOlderRows(430, 900)).toBe(true)
    expect(shouldLoadOlderRows(451, 900)).toBe(false)
    // 矮视口时退回 160px 的最小提前量。
    expect(shouldLoadOlderRows(150, 200)).toBe(true)
    expect(shouldLoadOlderRows(200, 200)).toBe(false)
  })

  it('sizes one load by the measured row height', () => {
    // 一屏 900px、行高 60px → 需要 22.5 → 23 行，低于下限则取下限。
    expect(chatWindowStepRows(60, 900)).toBe(CHAT_WINDOW_STEP_ROWS)
    // 行高 20px → 需要 67.5 → 68 行。
    expect(chatWindowStepRows(20, 900)).toBe(68)
    // 行高很小也不许一次塞进整段历史。
    expect(chatWindowStepRows(4, 3000)).toBe(CHAT_WINDOW_STEP_ROWS)
    expect(chatWindowStepRows(1, 3000)).toBe(CHAT_WINDOW_STEP_ROWS)
    // 行很高时不会少于下限。
    expect(chatWindowStepRows(400, 900)).toBe(CHAT_WINDOW_STEP_ROWS)
    // 上限生效。
    expect(chatWindowStepRows(8, 3000)).toBe(CHAT_WINDOW_MAX_STEP_ROWS)
    // 量不到行高就退回默认值。
    expect(chatWindowStepRows(Number.NaN, 900)).toBe(CHAT_WINDOW_STEP_ROWS)
    expect(chatWindowStepRows(60, 0)).toBe(CHAT_WINDOW_STEP_ROWS)
  })

  it('finds no scroll parent when nothing above scrolls', () => {
    const outer = document.createElement('div')
    const inner = document.createElement('div')
    outer.appendChild(inner)
    document.body.appendChild(outer)
    expect(findScrollParent(inner)).toBeNull()
    outer.remove()
  })
})

function conversation(count: number): ListMessage[] {
  const messages: ListMessage[] = []
  for (let i = 0; i < count; i += 1) {
    const id = i + 1
    if (i % 2 === 0) {
      messages.push({
        id,
        role: 'user',
        content: `question-${id}`,
        // 链式父子关系：列表只沿最后一条消息的 parent 链回溯可见路径，
        // 用户消息若都挂 null 会被当成 200 个独立根，只剩最后两条可见。
        parentMessageId: id === 1 ? null : id - 1,
        requestSnapshot: {
          content: `question-${id}`,
          enabledTools: [],
          knowledgeBases: [],
          language: 'en',
        },
      })
    } else {
      messages.push({ id, role: 'assistant', content: `answer-${id}`, parentMessageId: id - 1 })
    }
  }
  return messages
}

function renderList(messages: ListMessage[], budget?: number) {
  return render(
    <ChatMessageList
      messages={messages}
      isStreaming={false}
      onCopyAssistantMessage={vi.fn()}
      onRegenerateMessage={vi.fn()}
      {...(budget === undefined ? {} : { rowBudget: budget })}
    />,
  )
}

function renderedIds(): string[] {
  return Array.from(document.querySelectorAll('[data-chat-message-id]')).map(
    (el) => el.getAttribute('data-chat-message-id') ?? '',
  )
}

describe('chat list windowing', () => {
  it('mounts only the tail window of a long conversation', () => {
    renderList(conversation(200))

    const ids = renderedIds()
    // 最新的一轮必须在文档里：流式输出与自动滚动都依赖它。
    expect(ids[ids.length - 1]).toBe('200')
    // 只挂载末尾窗口，最老的一轮被收起。
    expect(ids).toHaveLength(CHAT_WINDOW_INITIAL_ROWS)
    expect(screen.queryByText('question-1')).toBeNull()
  })

  it('keeps short conversations untouched', () => {
    renderList(conversation(4))

    expect(screen.getByText('question-1')).toBeInTheDocument()
    expect(screen.getByText('answer-4')).toBeInTheDocument()
    expect(renderedIds()).toHaveLength(4)
  })

  it('reveals exactly one more step when the window grows', () => {
    const messages = conversation(200)
    const { rerender } = renderList(messages)

    rerender(
      <ChatMessageList
        messages={messages}
        isStreaming={false}
        onCopyAssistantMessage={vi.fn()}
        onRegenerateMessage={vi.fn()}
        rowBudget={CHAT_WINDOW_INITIAL_ROWS + CHAT_WINDOW_STEP_ROWS}
      />,
    )

    expect(renderedIds()).toHaveLength(CHAT_WINDOW_INITIAL_ROWS + CHAT_WINDOW_STEP_ROWS)
  })

  // jsdom 里没有布局：把滚动容器的三个尺寸量手动定住，才能走真实的滚动分支。
  function mountInScroller(messages: ListMessage[], scrollTop: number) {
    const scroller = document.createElement('div')
    scroller.style.overflowY = 'auto'
    Object.defineProperty(scroller, 'scrollHeight', { value: 4000, configurable: true })
    Object.defineProperty(scroller, 'clientHeight', { value: 900, configurable: true })
    Object.defineProperty(scroller, 'scrollTop', {
      value: scrollTop,
      writable: true,
      configurable: true,
    })
    document.body.appendChild(scroller)
    const result = render(
      <ChatMessageList
        messages={messages}
        isStreaming={false}
        onCopyAssistantMessage={vi.fn()}
        onRegenerateMessage={vi.fn()}
      />,
      { container: scroller },
    )
    return { scroller, ...result }
  }

  it('appends one more step when the reader scrolls up into the load zone', async () => {
    const messages = conversation(200)
    const { scroller } = mountInScroller(messages, 0)

    expect(renderedIds()).toHaveLength(CHAT_WINDOW_INITIAL_ROWS)

    act(() => {
      scroller.scrollTop = 300
      scroller.dispatchEvent(new Event('scroll'))
    })

    expect(renderedIds()).toHaveLength(CHAT_WINDOW_INITIAL_ROWS + CHAT_WINDOW_STEP_ROWS)
    // 补进来的仍然包含最新一轮：尾部永远在窗口里。
    const ids = renderedIds()
    expect(ids[ids.length - 1]).toBe('200')
    expect(ids[0]).toBe(String(200 - (CHAT_WINDOW_INITIAL_ROWS + CHAT_WINDOW_STEP_ROWS) + 1))

    scroller.remove()
  })

  it('stays put while the reader is far from the top', () => {
    const messages = conversation(200)
    const { scroller } = mountInScroller(messages, 3000)

    act(() => {
      scroller.dispatchEvent(new Event('scroll'))
    })

    expect(renderedIds()).toHaveLength(CHAT_WINDOW_INITIAL_ROWS)
    scroller.remove()
  })

  it('ignores scroll events that do not come from its own scroller', () => {
    const messages = conversation(200)
    const { scroller } = mountInScroller(messages, 0)

    const other = document.createElement('div')
    document.body.appendChild(other)
    act(() => {
      other.dispatchEvent(new Event('scroll'))
    })

    expect(renderedIds()).toHaveLength(CHAT_WINDOW_INITIAL_ROWS)

    other.remove()
    scroller.remove()
  })

  it('honours a page-owned budget, including Infinity for a far jump', () => {
    const messages = conversation(200)
    const { rerender } = renderList(messages, Number.POSITIVE_INFINITY)
    expect(screen.getByText('question-1')).toBeInTheDocument()

    rerender(
      <ChatMessageList
        messages={messages}
        isStreaming={false}
        onCopyAssistantMessage={vi.fn()}
        onRegenerateMessage={vi.fn()}
        rowBudget={CHAT_WINDOW_INITIAL_ROWS}
      />,
    )
    expect(screen.queryByText('question-1')).toBeNull()
  })
})
