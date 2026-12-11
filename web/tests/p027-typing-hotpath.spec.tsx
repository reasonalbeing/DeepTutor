import { readFileSync } from 'node:fs'
import path from 'node:path'
import { act, fireEvent, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { useChatAutoScroll } from '@/hooks/useChatAutoScroll'
import { useMeasuredHeight } from '@/hooks/useMeasuredHeight'

const read = (file: string) =>
  readFileSync(path.join(process.cwd(), file), 'utf8').replace(/\s+/g, '')

describe('P-027 source guards', () => {
  it('keeps the synchronous pin boundary but removes its read-after-write', () => {
    const src = read('hooks/useChatAutoScroll.ts')
    expect(src).toContain('[localpatch:P-027]')
    // Existing behaviour requires a pin on the same commit as a new token.
    // Keep that layout effect; only its body is reordered.
    expect(src).toContain('useLayoutEffect(()=>{if(hasMessages&&shouldAutoScrollRef.current)pinToBottom();}')
    // All pin sources share exactly one rAF coalescer (the observer path).
    expect((src.match(/requestAnimationFrame\(/g) || []).length).toBe(1)
    const pin = src.slice(src.indexOf('constpinToBottom'), src.indexOf('constflush'))
    expect(pin).not.toContain('rememberPosition(')
    expect(pin.indexOf('container.scrollTop=height'))
      .toBeLessThan(pin.indexOf('positionRef.current='))
  })

  it('defers measured height to one rAF with an unchanged-value guard', () => {
    const src = read('hooks/useMeasuredHeight.ts')
    expect(src).toContain('[localpatch:P-027]')
    expect(src).toContain('requestAnimationFrame(')
    expect(src).toContain('next===lastHeightRef.current')
    expect(src).not.toContain('updateHeight(')
    expect((src.match(/getBoundingClientRect\(/g) || []).length).toBe(1)
  })

  it('memoises MasteryStudy heavy derived work without losing P-017 markers', () => {
    const src = read('components/space/learning/MasteryStudy.tsx')
    expect(src).toContain('[localpatch:P-017]')
    expect(src).toContain('[localpatch:P-027]')
    expect(src).toContain('constsessionActivity=useMemo(')
    expect(src).toContain('onClose={closeViewer}')
    expect(src).toContain('onAutoOpen={openViewer}')
    expect(src).not.toContain('onClose={()=>setViewerOpen(false)}')
  })

  it('removes NoteEditor write-before-read and memoises its options', () => {
    const src = read('features/notes/components/NoteEditor.tsx')
    expect(src).toContain('[localpatch:P-027]')
    expect(src).toContain('consteditorOptions=useMemo(')
    expect(src).toContain('onChange={handleEditorChange}')
    expect(src).toContain('onSelectionChange={handleSelectionChange}')
    const effect = src.slice(
      src.indexOf('constroot=handleRoot.current'),
      src.indexOf('consteditor=useCreateBlockNote'),
    )
    // The final transform write must come after every geometry read (the
    // earlier write is only the early-return reset when no block DOM exists).
    expect(effect.lastIndexOf('root.style.transform='))
      .toBeGreaterThan(effect.indexOf('getBoundingClientRect('))
  })
})

describe('P-027 frame coalescing behaviour', () => {
  let frames: Map<number, FrameRequestCallback>
  let nextFrame: number
  let height: number
  let top: number
  let resizes: Array<() => void>

  beforeEach(() => {
    frames = new Map()
    nextFrame = 0
    height = 1000
    top = 0
    resizes = []
    vi.spyOn(Element.prototype, 'clientHeight', 'get').mockReturnValue(200)
    vi.spyOn(Element.prototype, 'scrollHeight', 'get').mockImplementation(() => height)
    vi.spyOn(Element.prototype, 'scrollTop', 'get').mockImplementation(() => top)
    vi.spyOn(Element.prototype, 'scrollTop', 'set').mockImplementation(value => {
      top = Math.max(0, Math.min(value, height - 200))
    })
    vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => {
      frames.set(++nextFrame, callback)
      return nextFrame
    })
    vi.stubGlobal('cancelAnimationFrame', (id: number) => frames.delete(id))
    vi.stubGlobal('ResizeObserver', class {
      callback: () => void
      constructor(callback: () => void) { this.callback = callback }
      observe() { resizes.push(this.callback) }
      unobserve() {}
      disconnect() { resizes = resizes.filter(callback => callback !== this.callback) }
    })
    vi.stubGlobal('MutationObserver', class {
      constructor(_callback: () => void) {}
      observe() {}
      disconnect() {}
    })
  })

  afterEach(() => {
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
  })

  function flush() {
    act(() => {
      const pending = [...frames.values()]
      frames.clear()
      pending.forEach(callback => callback(performance.now()))
    })
  }

  let following: { current: boolean }

  function Harness() {
    const { containerRef, shouldAutoScrollRef } = useChatAutoScroll({
      hasMessages: true, isStreaming: true, composerHeight: 0,
      messageCount: 2, lastMessageContent: 'abc',
    })
    following = shouldAutoScrollRef
    return <div ref={containerRef} />
  }

  it('pins on the same commit and coalesces repeated resize signals into one frame', () => {
    render(<Harness />)
    // Synchronous boundary: the live end is in view before any frame runs.
    expect(top).toBe(800)
    act(() => { resizes.forEach(callback => callback()); resizes.forEach(callback => callback()) })
    expect(frames.size).toBe(1)
    flush()
    expect(top).toBe(800)
    expect(following.current).toBe(true)
  })

  it('stops following after an upward gesture even when late content grows', () => {
    const view = render(<Harness />)
    expect(top).toBe(800)
    fireEvent.wheel(view.container.firstElementChild!, { deltaY: -120 })
    top = 200
    height = 1300
    act(() => resizes.forEach(callback => callback()))
    flush()
    expect(top).toBe(200)
    expect(following.current).toBe(false)
  })

  it('measures height on one frame and ignores unchanged resize callbacks', () => {
    const rect = vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect')
      .mockReturnValue({ height: 42 } as DOMRect)
    function Measured() {
      const { ref, height: measured } = useMeasuredHeight<HTMLDivElement>()
      return <div ref={ref} data-testid="measured">{measured}</div>
    }
    const { getByTestId } = render(<Measured />)
    expect(rect).not.toHaveBeenCalled()
    flush()
    expect(rect).toHaveBeenCalledTimes(1)
    expect(getByTestId('measured').textContent).toBe('42')
    act(() => { resizes.forEach(callback => callback()); resizes.forEach(callback => callback()) })
    expect(frames.size).toBe(1)
    flush()
    expect(rect).toHaveBeenCalledTimes(2)
    expect(getByTestId('measured').textContent).toBe('42')
  })
})
