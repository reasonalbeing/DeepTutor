import { act, render, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { initI18n } from '@/i18n/init'
import type { ChatState } from '@/features/chat/ChatStateAdapter'

initI18n('en')

/**
 * P-025 regression coverage for ChatWorkspace's memo-child prop identities.
 * The page is mounted with its adapter mocked at the boundary and heavy leaf
 * surfaces replaced by capturing stubs, so the assertions target exactly the
 * props ChatWorkspace hands to the memoised ChatComposer / SessionViewerPanel.
 */

const fixture = vi.hoisted(() => ({
  adapter: {
    state: null as unknown as ChatState,
    setTools: vi.fn(),
    setCapability: vi.fn(),
    setKBs: vi.fn(),
    initializeKBs: vi.fn(),
    setLLMSelection: vi.fn(),
    setPersonaSelection: vi.fn(),
    setAnswerBy: vi.fn(),
    setResourceSelection: vi.fn(),
    setReplyLanguageOverride: vi.fn(() => Promise.resolve()),
    sendMessage: vi.fn(),
    queueMessage: vi.fn(),
    withdrawQueuedMessage: vi.fn(),
    cancelStreamingTurn: vi.fn(),
    submitUserReply: vi.fn(async () => true),
    regenerateLastMessage: vi.fn(),
    resendLastMessage: vi.fn(),
    deleteTurn: vi.fn(async () => ({
      detachedThreadIds: [] as string[],
      deletedMessageIds: [] as number[],
    })),
    editMessage: vi.fn(),
    switchBranch: vi.fn(),
    newSession: vi.fn(() => 'draft:general'),
    loadSession: vi.fn(async () => []),
    showCachedSession: vi.fn(() => false),
    loadMessageTrace: vi.fn(async () => undefined),
    releaseMessageTrace: vi.fn(),
    renameSessionTitle: vi.fn(async () => undefined),
    configureSession: vi.fn(),
  },
  routeSessionId: null as string | null,
  listKnowledgeBases: vi.fn(async (): Promise<Array<Record<string, unknown>>> => []),
  refreshLLMOptions: vi.fn(),
  composerProps: null as Record<string, any> | null,
  viewerProps: null as Record<string, any> | null,
  setActiveSessionId: vi.fn(),
  viewer: {
    openFileTab: vi.fn(),
    openWebTab: vi.fn(),
    openMarkdownNoteTab: vi.fn(),
    openQuizFollowupTab: vi.fn(),
    openSideChatTab: vi.fn(),
    openSideChatThread: vi.fn(),
    closeSideChatThread: vi.fn(),
    clearSideChatSource: vi.fn(),
    openGeogebraTab: vi.fn(),
    openSubagentTab: vi.fn(),
    focusActivityHome: vi.fn(),
  },
}))

vi.mock('@/features/chat/ChatStateAdapter', () => ({
  useChatStateAdapter: () => fixture.adapter,
}))

vi.mock('@/features/chat/controllers/useChatRouteSession', () => ({
  useChatRouteSession: () => ({
    sessionId: fixture.routeSessionId,
    router: { push: vi.fn(), replace: vi.fn() },
  }),
}))

vi.mock('next/navigation', async importOriginal => {
  const actual = await importOriginal<typeof import('next/navigation')>()
  return { ...actual, useSearchParams: () => new URLSearchParams('') }
})

vi.mock('next/dynamic', () => ({ default: () => () => null }))

vi.mock('@/components/chat/home/LazySessionViewerPanel', async () => {
  const { forwardRef, useImperativeHandle } = await import('react')
  return {
    default: forwardRef(function StubViewer(props: unknown, ref) {
      // Test-only capture stub: recording the props is the whole purpose.
      // eslint-disable-next-line react-hooks/immutability
      fixture.viewerProps = props as Record<string, any>
      useImperativeHandle(ref, () => fixture.viewer as never, [])
      return null
    }),
  }
})

vi.mock('@/features/capabilities/useCapabilityCatalog', () => ({
  useCapabilityCatalog: () => ({
    capabilities: [
      { value: '', label: 'Chat', description: '', allowedTools: [], defaultTools: [] },
    ],
    visibleCapabilities: [{ value: '', label: 'Chat', description: '', allowedTools: [] }],
    isLoading: false,
  }),
}))

vi.mock('@/context/AppShellContext', () => ({
  useAppShell: () => ({
    setActiveSessionId: fixture.setActiveSessionId,
    language: 'en',
  }),
}))

vi.mock('@/hooks/useChatWorkspaces', () => ({ useChatWorkspaces: () => ({ workspaces: [] }) }))
vi.mock('@/hooks/useComposerResources', () => ({ useComposerResources: () => ({ skills: [], mcp: [] }) }))
vi.mock('@/hooks/useLLMOptions', () => ({
  useLLMOptions: () => ({
    options: [],
    activeDefault: null,
    loading: false,
    error: '',
    refresh: fixture.refreshLLMOptions,
  }),
}))
vi.mock('@/hooks/useContextBudget', () => ({ useContextBudget: () => null }))

vi.mock('@/lib/session-api', () => ({
  fetchSessionAskHint: vi.fn(async () => ''),
  updateSessionOrganization: vi.fn(async () => ({})),
  getSessionOrganization: vi.fn(async (sessionId: string) => ({
    session_id: sessionId, title: '', preferences: {},
  })),
  deleteSession: vi.fn(async () => undefined),
  listSessionThreads: vi.fn(async () => []),
}))

vi.mock('@/features/knowledge/api/catalog', () => ({ listKnowledgeBases: fixture.listKnowledgeBases }))
vi.mock('@/lib/subagents-api', () => ({
  getSubagentSettings: vi.fn(async () => ({ consult_budget: 3 })),
}))
vi.mock('@/lib/tools-settings', () => ({
  getEnabledOptionalTools: vi.fn(async () => []),
  invalidateEnabledOptionalToolsCache: vi.fn(),
}))
vi.mock('@/lib/notifications', () => ({ notify: vi.fn() }))
vi.mock('@/lib/chat-export', () => ({ downloadChatMarkdown: vi.fn() }))

vi.mock('@/components/chat/home/ChatComposer', () => ({
  default: (props: Record<string, any>) => {
    fixture.composerProps = props
    return <div data-testid="composer" />
  },
}))

vi.mock('@/features/chat/messages', () => ({
  ChatMessageList: (props: Record<string, any>) => <div data-testid="message-list">{props.messages.length}</div>,
}))

vi.mock('@/components/chat/home/StarterSuggestions', () => ({ default: () => null }))
vi.mock('@/components/chat/home/TurnNavigator', () => ({ TurnNavigator: () => null }))
vi.mock('@/components/chat/preview/FilePreviewDrawer', () => ({ default: () => null }))

const { default: ChatWorkspace } = await import('@/features/chat/components/ChatWorkspace')

function emptyChatState(): ChatState {
  return {
    sessionKey: 'draft:general',
    sessionId: null,
    sessionTitle: '',
    enabledTools: [],
    activeCapability: '',
    workspaceMode: null,
    knowledgeBases: [],
    knowledgeBasesInitialized: true,
    llmSelection: null,
    masteryPathId: null,
    masterySessionMode: null,
    noteDocumentId: null,
    createTarget: null,
    workspaceId: null,
    personaSelection: '',
    answerBy: null,
    resourceSelection: { skills: [], mcp: [] },
    messages: [],
    isStreaming: false,
    currentStage: '',
    language: 'en',
    replyLanguageOverride: null,
    selectedBranches: {},
    lastTurnFailed: false,
    submissionFailed: false,
    submissionErrorMessage: '',
    submissionNoLlmAccess: false,
    submissionNeedsReview: false,
    submissionNotSaved: false,
    queuedMessages: [],
  }
}

function applyState(patch: Partial<ChatState>) {
  fixture.adapter.state = { ...fixture.adapter.state, ...patch }
}

function snapshot() {
  const c = fixture.composerProps!
  const v = fixture.viewerProps!
  return {
    onSelectAgent: c.onSelectAgent,
    onRefreshLLMOptions: c.onRefreshLLMOptions,
    onDraftTaskIdsChange: c.onDraftTaskIdsChange,
    inputHeader: c.inputHeader,
    inputFooter: c.inputFooter,
    onViewerClose: v.onClose,
    onViewerAutoOpen: v.onAutoOpen,
    onTaskDraftChange: v.onTaskDraftChange,
  }
}

describe('ChatWorkspace P-025 prop stability', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    fixture.routeSessionId = null
    fixture.listKnowledgeBases.mockResolvedValue([])
    fixture.composerProps = null
    fixture.viewerProps = null
    fixture.adapter.state = emptyChatState()
  })

  it('keeps memo-child props identical across a state-only re-render', async () => {
    const view = render(<ChatWorkspace />)
    await waitFor(() => expect(fixture.adapter.newSession).toHaveBeenCalled())
    await act(async () => { await Promise.resolve() })

    const before = snapshot()
    // An unrelated state change forces ChatWorkspace to render again without
    // touching any value the stabilized props actually read.
    applyState({ submissionErrorMessage: 'unrelated' })
    view.rerender(<ChatWorkspace />)
    const after = snapshot()

    expect(after.onSelectAgent).toBe(before.onSelectAgent)
    expect(after.onRefreshLLMOptions).toBe(before.onRefreshLLMOptions)
    expect(after.onDraftTaskIdsChange).toBe(before.onDraftTaskIdsChange)
    expect(after.inputHeader).toBe(before.inputHeader)
    expect(after.inputFooter).toBe(before.inputFooter)
    expect(after.onViewerClose).toBe(before.onViewerClose)
    expect(after.onViewerAutoOpen).toBe(before.onViewerAutoOpen)
    expect(after.onTaskDraftChange).toBe(before.onTaskDraftChange)
    view.unmount()
  })

  it('keeps the same props identical across a streamed message delta', async () => {
    const view = render(<ChatWorkspace />)
    await waitFor(() => expect(fixture.adapter.newSession).toHaveBeenCalled())

    applyState({
      sessionId: 's-1',
      messages: [{ id: 1, role: 'user', content: 'Explain photosynthesis' }],
    })
    view.rerender(<ChatWorkspace />)
    const before = snapshot()

    // A new messages array with the same deps is what a streamed delta does.
    applyState({
      messages: [
        { id: 1, role: 'user', content: 'Explain photosynthesis' },
        { id: 2, role: 'assistant', content: 'Plants convert', events: [] },
      ],
    })
    view.rerender(<ChatWorkspace />)
    const after = snapshot()

    expect(after.onSelectAgent).toBe(before.onSelectAgent)
    expect(after.onRefreshLLMOptions).toBe(before.onRefreshLLMOptions)
    expect(after.onDraftTaskIdsChange).toBe(before.onDraftTaskIdsChange)
    expect(after.inputHeader).toBe(before.inputHeader)
    expect(after.inputFooter).toBe(before.inputFooter)
    expect(after.onViewerClose).toBe(before.onViewerClose)
    expect(after.onViewerAutoOpen).toBe(before.onViewerAutoOpen)
    expect(after.onTaskDraftChange).toBe(before.onTaskDraftChange)
    view.unmount()
  })

  it('still runs the original agent-selection body', async () => {
    const view = render(<ChatWorkspace />)
    await waitFor(() => expect(fixture.adapter.newSession).toHaveBeenCalled())

    await act(async () => {
      fixture.composerProps!.onSelectAgent('agent-x')
    })

    // The moved arrow must keep clearing partner/answer mode and selecting
    // the agent exactly as before.
    expect(fixture.adapter.setKBs).toHaveBeenCalledWith(['agent-x'])
    expect(fixture.adapter.setAnswerBy).toHaveBeenCalledWith(null)
    view.unmount()
  })
})
