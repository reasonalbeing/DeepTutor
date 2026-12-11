/**
 * P-017 regression: streamed deltas must not invalidate stable memo props.
 *
 * `ChatMessageList` re-runs the three mastery collectors on every streamed
 * delta (they are memoised on `visibleMessages`, a new array each delta).
 * The collectors used to return a fresh empty Map/Set every time, so every
 * memoised `AssistantMessage` row saw changed props and re-rendered even in a
 * conversation with no mastery events at all. The collectors now return a
 * shared empty singleton while still building a fresh, updated collection
 * when real events exist.
 *
 * These are pure-logic and static-source checks running under plain Node (no
 * React renderer and no node_modules). They assert referential identity of
 * collector outputs as a *proxy* for memo stability — they do not render the
 * component tree and they do not measure a real render count.
 */
import assert from 'node:assert/strict'
import { readFileSync, readdirSync } from 'node:fs'
import path from 'node:path'
import test from 'node:test'

import type { StreamEvent } from '../features/chat/model/protocol'
import {
  collectMasteryAnswerRejections,
  collectMasteryGrades,
  collectMasterySkips,
} from '../lib/mastery-question'

const normalize = (value: string) => value.replace(/\s+/g, '')

function toolResult(metadata: Record<string, unknown>): StreamEvent {
  return {
    type: 'tool_result',
    source: 'chat',
    stage: 'responding',
    content: '',
    metadata: { tool_metadata: metadata },
    session_id: 'session-1',
    turn_id: 'turn-1',
    seq: 1,
    timestamp: 0,
  }
}

const gradeEvent = (questionId: string) =>
  toolResult({ mastery_grade: { result: { question_id: questionId, is_correct: true, learner_answer: 'A' } } })
const skipEvent = (questionId: string) =>
  toolResult({ mastery_skip_question: { skipped: true, question_id: questionId } })
const rejectEvent = (questionId: string) =>
  toolResult({ mastery_answer_rejected: { question_id: questionId } })

const history = { id: 1, role: 'assistant' as const, content: 'history', events: [] as StreamEvent[] }

test('P-017: empty mastery collections keep a single shared identity across message deltas', () => {
  // Two different arrays: the second is what a streamed delta produces.
  const before = [history]
  const after = [history, { ...history, id: 2, content: 'history, longer' }]

  for (const collect of [collectMasteryGrades, collectMasterySkips, collectMasteryAnswerRejections]) {
    const first = collect(before)
    const second = collect(after)
    assert.equal(first.size, 0)
    assert.strictEqual(second, first, 'empty collection identity must not change on a delta')
  }
})

test('P-017: real mastery events produce fresh, updated collections', () => {
  const empty = collectMasteryGrades([history])
  const graded = collectMasteryGrades([{ events: [gradeEvent('q1')] }])
  assert.notStrictEqual(graded, empty, 'a real grade must leave the empty singleton')
  assert.equal(graded.has('q1'), true)
  assert.equal(graded.get('q1')?.learnerAnswer, 'A')

  // A later grade must update again, not reuse an earlier non-empty cache.
  const gradedLater = collectMasteryGrades([
    { events: [gradeEvent('q1'), gradeEvent('q2')] },
  ])
  assert.notStrictEqual(gradedLater, graded)
  assert.equal(gradedLater.has('q2'), true)

  assert.equal(collectMasterySkips([{ events: [skipEvent('q1')] }]).has('q1'), true)
  assert.equal(collectMasteryAnswerRejections([{ events: [rejectEvent('q1')] }]).has('q1'), true)
})

test('P-017: a collector that once saw events falls back to the same empty singleton when events disappear', () => {
  // The empty case must be stable regardless of whether that identity was
  // reached directly or after a non-empty collection had been built. Without
  // the shared singletons, dropping the events would mint a new empty
  // Map/Set and change the memo props again.
  const cases: Array<[
    (m: Array<{ events?: StreamEvent[] }>) => { size: number },
    StreamEvent,
  ]> = [
    [collectMasteryGrades, gradeEvent('q1')],
    [collectMasterySkips, skipEvent('q1')],
    [collectMasteryAnswerRejections, rejectEvent('q1')],
  ]

  for (const [collect, event] of cases) {
    const empty = collect([history])
    const withEvents = collect([{ events: [event] }])
    assert.notStrictEqual(withEvents, empty, 'start: a real event must leave the singleton')
    assert.ok(withEvents.size > 0)

    const afterEventsRemoved = collect([history])
    assert.strictEqual(
      afterEventsRemoved,
      empty,
      'once events disappear, the collector must return the original stable empty singleton',
    )
    assert.equal(afterEventsRemoved.size, 0)
  }
})

test('P-017: collector outputs keep referential identity across a stream delta (memo-stability proxy, not a render count)', () => {
  // Mirrors the ChatMessageList memo chain: `masteryGrades` and friends are
  // recomputed from `visibleMessages` on each delta, then passed to every
  // memoised AssistantMessage. If their identity changes, the memo is lost.
  // This asserts identity only; it does not render or count renders.
  const propsFor = (messages: Array<{ id?: number; role?: string; content?: string; events?: StreamEvent[] }>) => ({
    masteryGrades: collectMasteryGrades(messages),
    masterySkips: collectMasterySkips(messages),
    masteryAnswerRejections: collectMasteryAnswerRejections(messages),
  })

  const before = propsFor([history])
  const after = propsFor([
    history,
    { id: 2, role: 'assistant', content: 'a streamed reply so far', events: [] },
    { id: 3, role: 'assistant', content: 'and one more delta', events: [] },
  ])

  assert.strictEqual(after.masteryGrades, before.masteryGrades)
  assert.strictEqual(after.masterySkips, before.masterySkips)
  assert.strictEqual(after.masteryAnswerRejections, before.masteryAnswerRejections)
})

test('P-017: collectors do not cache by JSON.stringify', () => {
  const source = normalize(readFileSync(path.join(process.cwd(), 'lib/mastery-question.ts'), 'utf8'))
  assert.equal(source.includes('JSON.stringify('), false)
  assert.equal(source.includes('EMPTY_MASTERY_GRADES'), true)
  assert.equal(source.includes('EMPTY_MASTERY_SKIPS'), true)
  assert.equal(source.includes('EMPTY_MASTERY_ANSWER_REJECTIONS'), true)
})

test('P-017: every ChatMessageList call site passes memo-stable handlers', () => {
  // Each entry is [file, [prop -> handler], [declaration -> required deps]].
  // The dependency lists are what make the handler update when its inputs
  // change, so a missing dep is a (correctness) regression too.
  const callSites: Array<[string, Record<string, string>, Array<[string, string]>]> = [
    ['features/chat/components/ChatWorkspace.tsx', {
      onOpenConsultation: 'handleOpenConsultation',
      onChallengeMasteryQuestion: 'handleChallengeMasteryQuestion',
      onLoadMessageTrace: 'handleLoadMessageTrace',
      onReleaseMessageTrace: 'handleReleaseMessageTrace',
    }, [
      ['handleOpenConsultation', '[t]'],
      ['handleChallengeMasteryQuestion', '[handleSend,t]'],
      ['handleLoadMessageTrace', '[state.sessionId,loadMessageTrace]'],
      ['handleReleaseMessageTrace', '[state.sessionId,releaseMessageTrace]'],
    ]],
    ['components/space/learning/MasteryStudy.tsx', {
      onChallengeMasteryQuestion: 'handleChallengeMasteryQuestion',
      onLoadMessageTrace: 'handleLoadMessageTrace',
      onReleaseMessageTrace: 'handleReleaseMessageTrace',
    }, [
      ['handleChallengeMasteryQuestion', '[sendMessage,sessionError,sessionLoading,state.isStreaming,t]'],
      ['handleLoadMessageTrace', '[state.sessionId,loadMessageTrace]'],
      ['handleReleaseMessageTrace', '[state.sessionId,releaseMessageTrace]'],
    ]],
    ['components/reading/workspace/ReadingCompanion.tsx', {
      onLoadMessageTrace: 'handleLoadMessageTrace',
      onReleaseMessageTrace: 'handleReleaseMessageTrace',
    }, [
      ['handleLoadMessageTrace', '[state.sessionId,loadMessageTrace]'],
      ['handleReleaseMessageTrace', '[state.sessionId,releaseMessageTrace]'],
    ]],
    ['features/notes/components/NoteCompanion.tsx', {
      onCopyAssistantMessage: 'handleCopyAssistantMessage',
      onPreviewAttachment: 'handlePreviewAttachment',
      onLoadMessageTrace: 'handleLoadMessageTrace',
      onReleaseMessageTrace: 'handleReleaseMessageTrace',
    }, [
      ['handleCopyAssistantMessage', '[]'],
      ['handlePreviewAttachment', '[]'],
      ['handleLoadMessageTrace', '[state.sessionId,loadMessageTrace]'],
      ['handleReleaseMessageTrace', '[state.sessionId,releaseMessageTrace]'],
    ]],
  ]

  for (const [file, props, declarations] of callSites) {
    const source = normalize(readFileSync(path.join(process.cwd(), file), 'utf8'))
    for (const [prop, handler] of Object.entries(props)) {
      assert.equal(
        source.includes(`${prop}={${handler}}`),
        true,
        `${file}: ${prop} must be the stable ${handler}, not an inline arrow`,
      )
    }
    for (const [handler, deps] of declarations) {
      const declaration = `const${handler}=useCallback(`
      const start = source.indexOf(declaration)
      assert.notEqual(start, -1, `${file}: ${handler} must be declared with useCallback`)
      assert.equal(
        source.slice(start, start + 800).includes(deps),
        true,
        `${file}: ${handler} must depend on ${deps}`,
      )
    }
  }
})

// ── Dynamic static check (no hard-coded file list) ────────────────────────
// Discover every production ChatMessageList call site and assert none of them
// passes an inline arrow (or an inline `new Set(...)`) for a prop whose
// identity feeds memoised rows. This catches a new call site that the
// four-file list above would miss. The roots are the production source set
// already used by `npm run architecture:check` in package.json; within them
// the file discovery is fully dynamic.

const SOURCE_ROOTS = ['app', 'components', 'context', 'contracts', 'features', 'hooks', 'lib', 'shared']

function collectSourceFiles(out: string[] = []): string[] {
  for (const root of SOURCE_ROOTS) {
    const walk = (dir: string) => {
      for (const entry of readdirSync(dir, { withFileTypes: true })) {
        if (entry.isDirectory()) {
          walk(path.join(dir, entry.name))
        } else if (entry.name.endsWith('.tsx') || entry.name.endsWith('.ts')) {
          out.push(path.join(dir, entry.name))
        }
      }
    }
    walk(path.join(process.cwd(), root))
  }
  return out
}

// Props whose identity is used in memo comparison chains downstream.
const STABILITY_PROPS = [
  'onOpenConsultation', 'onChallengeMasteryQuestion', 'onLoadMessageTrace',
  'onReleaseMessageTrace', 'onCopyAssistantMessage', 'onPreviewAttachment',
  'availableKbNames',
]

/** True when `prop={` is immediately followed by an inline arrow expression. */
function passesInlineArrow(source: string, prop: string): boolean {
  const needle = `${prop}={`
  let from = 0
  for (;;) {
    const at = source.indexOf(needle, from)
    if (at === -1) return false
    const rest = source.slice(at + needle.length, at + needle.length + 160)
    // Source is whitespace-normalised: `()=>…`, `(x)=>…`, `x=>…` or their
    // async forms are the only inline function shapes used in these props.
    if (/^(async)?(\([^()]*\)|[A-Za-z_$][\w$]*)=>/.test(rest)) return true
    from = at + needle.length
  }
}

test('P-017: no production ChatMessageList call site passes an inline arrow for a stability-sensitive prop', () => {
  const callSites = collectSourceFiles()
    .map((file) => ({ file, source: normalize(readFileSync(file, 'utf8')) }))
    .filter(({ source }) => source.includes('<ChatMessageList'))

  assert.ok(
    callSites.length >= 4,
    `expected to discover at least 4 production ChatMessageList call sites, found ${callSites.length}`,
  )

  for (const { file, source } of callSites) {
    for (const prop of STABILITY_PROPS) {
      assert.equal(
        passesInlineArrow(source, prop),
        false,
        `${file}: ${prop} must be a stable handler/set, not an inline arrow`,
      )
    }
    // The MasteryStudy regression was specifically an inline `new Set(...)`.
    assert.equal(
      source.includes('availableKbNames={newSet('),
      false,
      `${file}: availableKbNames must be a memoised Set, not an inline new Set(...)`,
    )
  }
})
