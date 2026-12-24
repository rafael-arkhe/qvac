import type {
  CompletionEvent,
  CompletionError,
  CompletionStats,
  NormalizerConfig,
  StopReason,
  TokenLogprobs,
  ToolCall,
  ToolCallError
} from '@/schemas/index'
import { createHeldToolCalls } from '@/utils/held-tool-calls'
import {
  BUILTIN_THINKING,
  LEADING_SEPARATORS,
  MAX_TOOL_FRAME_CHARS,
  THINK_CLOSE,
  analyzeBareJsonSettlement,
  inspectBareJsonContent,
  type BareJsonProgress,
  type FrameSpec,
  type NormalizerState,
  type OpenObject
} from '@/utils/completion-normalizer-dialects'
import {
  buildCompletionDoneEvent,
  buildFramingConfig,
  classifyAfterThinkingTool,
  classifyAfterToolToken,
  evaluateToolFrameBuffer,
  findEarliestMarker,
  getToolCallKey,
  inspectContentFrameChunk,
  inspectThinkingFrameChunk,
  inspectToolFrameChunk,
  interleaveHeldCallEvents,
  isMarkupTail,
  namesDeclaredTool,
  normalizeThinkingChunk,
  scanRawThinking,
  splitToolHeader,
  stripContentDropTokens,
  takeLogprobs,
  trailingPartialMarkerLen,
  type ScoredToken
} from '@/utils/completion-normalizer-framing'

// Frozen public exports: MAX_TOOL_FRAME_CHARS, CompletionNormalizer, createCompletionNormalizer.
export { MAX_TOOL_FRAME_CHARS }
export type CompletionNormalizer = ReturnType<typeof createCompletionNormalizer>

export function createCompletionNormalizer(config: NormalizerConfig) {
  let seq = 0
  let state: NormalizerState = 'content'
  let rawText = ''
  const contentParts: string[] = []
  const thinkingParts: string[] = []

  // Tool frame: buffer keeps the open + close markers in place so
  // `parseToolCalls` can match its own dialect markers.
  let toolCallBuffer = ''
  // Length of a tool header kept ahead of the frame opener in the buffer.
  let toolFramePrefixLen = 0
  let activeToolFrame: FrameSpec | null = null
  let bareBodySeen = false

  // Only calls at the end of the turn are made: frames followed by more prose
  // were examples. Closed frames separated only by whitespace or protocol
  // tokens wait here together; visible text demotes them all, the turn end
  // or a frame that fails to parse makes them.
  const trailingCalls = createHeldToolCalls()
  const demotedToolCallKeys = new Set<string>()

  // Thinking frame: tracks which frame's close marker we're scanning for
  // (could be the built-in `<think>` or a dialect-specific frame like
  // Harmony's `<|channel|>analysis<|message|>...<|end|>`).
  let activeThinkingFrame: FrameSpec | null = null

  // Qwen-style templates open `<think>` in the prompt and the model sometimes
  // skips `</think>` before calling a tool. A call parsed inside the block is
  // held until what follows shows whether it was made or only quoted.
  let toolFrameOpenedInThinking = false
  let heldThinkingCalls: { raw: string; calls: ToolCall[] } | null = null
  // Index into `thinkingParts` where the current built-in block starts.
  let thinkingBlockStart = 0
  // Calls in the current block from the first one followed by more reasoning.
  // That kind was quoted if the block closes and made if the turn ends with it
  // open; calls made after it wait here so they are emitted in order.
  let deferredCalls: { call: ToolCall; made: boolean }[] = []
  let undecidedAnswerStart = 0

  // Content frame: inner streamed as it arrives; partial close tail buffered.
  let activeContentFrame: FrameSpec | null = null

  // The answer so far, held while it may be bare JSON calls.
  let bareJsonBuffer = ''
  let bareJsonOpenObject: OpenObject | null = null
  // How far `bareJsonBuffer` was scanned; reset whenever it is not only grown.
  let bareJsonScanned: BareJsonProgress | undefined
  // Bare calls were followed by reasoning: more bare calls may come after it.
  let bareJsonResumes = false
  // Reasoning not captured streams as text, `<think>` and all; the answer after
  // it can still be bare calls. Content parts that are only that reasoning:
  let rawThinkingParts = 0
  let rawThinkingOpen = false
  // That reasoning after held calls, by how many calls came before it: shown
  // between them once they are made, or in place if they turn out to be examples.
  let heldRawThinking: { after: number; text: string }[] = []

  // Set when a thinking frame closes before any content. Reasoning templates
  // put a blank line between the close marker and the answer; it belongs to
  // the framing, not the answer, so whitespace is dropped until the answer's
  // first visible character.
  let trimAfterThinking = false

  // The same framing whitespace sits inside a thinking frame (`<think>\n` ...
  // `\n</think>`). Leading whitespace is dropped and trailing whitespace held
  // back until more reasoning follows, so the close drops it. Both reset when a
  // frame opens; a later frame starts on a new line so frames don't run together.
  let trimThinkingStart = false
  let pendingThinkingWhitespace = ''

  // Trailing chars that could be a prefix of a watched marker, so markers
  // split across token pushes aren't missed by indexOf.
  let contentTail = ''
  let toolFramingTail = ''
  let thinkingFramingTail = ''
  let contentFramingTail = ''
  let afterThinkingToolTail = ''
  let afterToolTail = ''
  // Inside a `<think>` block shown as text after held calls.
  let afterToolThinking = false
  // Whitespace held after that block, shown before the next one beside it.
  let afterToolSpace = ''
  let toolHeaderTail = ''

  const streamedToolCallKeys = new Set<string>()

  const framing = buildFramingConfig(config)
  const {
    dialect,
    dialectSpec,
    toolFrames,
    envelopeCalls,
    contentDropTokens,
    toolHeader,
    markerToEntry,
    dropTokenSet,
    contentMarkers,
    toolOpeners,
    thinkTagsAreText
  } = framing
  let bareJsonPossible = framing.bareJsonEnabled
  // Off once the answer after the leading reasoning starts.
  let rawThinkingPasses = thinkTagsAreText

  function nextSeq() {
    return seq++
  }

  let unpushedScores: TokenLogprobs[] = []
  let scoredTokens: ScoredToken[] = []

  function dropLogprobs() {
    scoredTokens = []
  }

  function normalizeContent(text: string) {
    let normalized = stripContentDropTokens(text, contentDropTokens)
    if (trimAfterThinking) {
      normalized = normalized.trimStart()
      if (normalized) trimAfterThinking = false
    }
    return normalized
  }

  function pushContent(events: CompletionEvent[], text: string) {
    if (!text) return
    contentParts.push(text)
    const logprobs = takeLogprobs(scoredTokens, text)
    events.push({
      type: 'contentDelta',
      seq: nextSeq(),
      text,
      ...(logprobs.length > 0 && { logprobs })
    })
  }

  // Streams leading `<think>` blocks that are not thinking frames as text.
  // Returns the text after them, or '' while it is still reasoning.
  function passRawThinking(events: CompletionEvent[], text: string) {
    const scan = scanRawThinking(text, rawThinkingOpen)
    for (const chunk of scan.chunks) pushRawThinking(events, chunk)
    rawThinkingOpen = scan.rawThinkingOpen
    if (scan.pendingTail !== null) {
      bareJsonBuffer = scan.pendingTail
      bareJsonScanned = undefined
    }
    if (scan.done) rawThinkingPasses = false
    return scan.remainder
  }

  function pushRawThinking(events: CompletionEvent[], text: string) {
    if (!text) return
    if (trailingCalls.active) {
      trailingCalls.pad(text)
      const after = trailingCalls.size
      const last = heldRawThinking.at(-1)
      if (last?.after === after) last.text += text
      else heldRawThinking.push({ after, text })
      return
    }
    pushContent(events, text)
    rawThinkingParts = contentParts.length
  }

  // Whitespace after held calls stays with them; any other text makes them examples.
  function emitContent(events: CompletionEvent[], text: string) {
    let normalized = normalizeContent(text)
    if (!normalized) return
    if (bareJsonPossible && rawThinkingPasses && contentParts.length === rawThinkingParts) {
      const held = bareJsonBuffer
      bareJsonBuffer = ''
      bareJsonScanned = undefined
      normalized = passRawThinking(events, held + normalized)
      if (!normalized) return
    }
    if (bareJsonPossible) {
      const held = bareJsonBuffer + normalized
      const opensAnswer =
        bareJsonResumes || (contentParts.length === rawThinkingParts && !trailingCalls.active)
      const decision = inspectBareJsonContent({
        held,
        normalized,
        opensAnswer,
        openObject: bareJsonOpenObject,
        scanned: bareJsonScanned,
        tools: config.tools,
        envelopeCalls,
        bareJsonResumes,
        thinkTagsAreText
      })
      if (decision.kind === 'hold') {
        bareJsonBuffer = decision.buffer
        bareJsonScanned = decision.scanned
        bareJsonOpenObject = decision.openObject
        return
      }
      if (decision.kind === 'rawThinkingAfterCalls') {
        // Reasoning after calls, as text: the calls stay held across it.
        bareJsonBuffer = decision.callsBuffer
        bareJsonScanned = undefined
        const attempted = settleBareJsonCalls(events, false)
        bareJsonResumes = attempted || trailingCalls.active
        bareJsonPossible = bareJsonResumes
        rawThinkingPasses = true
        rawThinkingParts = contentParts.length
        return emitContent(events, decision.after)
      }
      bareJsonPossible = false
      bareJsonResumes = false
      bareJsonOpenObject = null
      bareJsonBuffer = ''
      bareJsonScanned = undefined
      normalized = decision.text
    }
    if (trailingCalls.active) {
      if (!normalized.trim()) return trailingCalls.pad(normalized)
      demoteTrailingCalls(events)
    }
    pushContent(events, normalized)
  }

  // Capture-gated: thinking frames may register even when `captureThinking`
  // is false (e.g. harmony's analysis channel, to strip markers from
  // `contentDelta`) — drop the inner here instead of buffering it.
  function emitThinking(events: CompletionEvent[], text: string) {
    dropLogprobs()
    const chunk = normalizeThinkingChunk(
      text,
      trimThinkingStart,
      thinkingParts.length > 0,
      pendingThinkingWhitespace
    )
    trimThinkingStart = chunk.trimThinkingStart
    pendingThinkingWhitespace = chunk.pendingThinkingWhitespace
    if (chunk.out !== null && config.captureThinking) {
      thinkingParts.push(chunk.out)
      events.push({ type: 'thinkingDelta', seq: nextSeq(), text: chunk.out })
    }
  }

  function emitToolError(events: CompletionEvent[], error: ToolCallError) {
    events.push({ type: 'toolError', seq: nextSeq(), error })
  }

  function emitStreamedToolCall(events: CompletionEvent[], call: ToolCall) {
    dropLogprobs()
    streamedToolCallKeys.add(getToolCallKey(call))
    events.push({ type: 'toolCall', seq: nextSeq(), call })
  }

  // A made call waits behind earlier undecided ones so the order is kept.
  function emitMadeCall(events: CompletionEvent[], call: ToolCall) {
    if (deferredCalls.length > 0) deferredCalls.push({ call, made: true })
    else emitStreamedToolCall(events, call)
  }

  function emitFinalToolCall(events: CompletionEvent[], call: ToolCall) {
    const key = getToolCallKey(call)
    if (streamedToolCallKeys.has(key) || demotedToolCallKeys.has(key)) return
    dropLogprobs()
    events.push({ type: 'toolCall', seq: nextSeq(), call })
  }

  // `prefix` keeps a tool header and its call name in the buffered call.
  function openToolFrame(marker: string, spec: FrameSpec, fromThinking: boolean, prefix = '') {
    toolCallBuffer = prefix + marker
    toolFramePrefixLen = prefix.length
    activeToolFrame = spec
    toolFrameOpenedInThinking = fromThinking
    bareBodySeen = false
    state = 'toolFraming'
  }

  // Every exit from a tool frame goes through here, so no frame state outlives it.
  function takeToolFrame() {
    const taken = {
      raw: toolCallBuffer + toolFramingTail,
      prefixLen: toolFramePrefixLen,
      frame: activeToolFrame,
      openedInThinking: toolFrameOpenedInThinking
    }
    toolCallBuffer = ''
    toolFramePrefixLen = 0
    toolFramingTail = ''
    activeToolFrame = null
    toolFrameOpenedInThinking = false
    return taken
  }

  function flushToolBuffer(events: CompletionEvent[], closed: boolean) {
    const { raw, prefixLen, frame, openedInThinking } = takeToolFrame()
    if (!frame) return

    const decision = evaluateToolFrameBuffer({
      raw,
      prefixLen,
      frame,
      openedInThinking,
      closed,
      tools: config.tools,
      dialect,
      dialectSpec
    })
    if (decision.kind === 'returnToThinking') return returnToThinking(events, decision.raw)
    if (decision.kind === 'emptyError') {
      releaseTrailingCalls(events)
      emitToolError(events, { code: 'PARSE_ERROR', message: 'Empty tool_call frame' })
      return
    }
    if (decision.kind === 'holdThinkingCalls') {
      heldThinkingCalls = { raw: decision.raw, calls: decision.calls }
      state = 'afterThinkingTool'
      return
    }
    if (decision.kind === 'bareAsContent') {
      if (decision.releaseTrailing) releaseTrailingCalls(events)
      emitContent(events, decision.raw)
      return
    }
    if (decision.kind === 'holdTrailingCalls') {
      trailingCalls.hold(decision.raw, decision.calls, decision.errors)
      state = 'afterTool'
      return
    }
    // A failed call attempt is not prose: the calls before it were made.
    releaseTrailingCalls(events)
    for (const call of decision.calls) emitMadeCall(events, call)
    for (const error of decision.errors) emitToolError(events, error)
    if (decision.fallbackContent !== null) emitContent(events, decision.fallbackContent)
  }

  function abandonToolFrame(events: CompletionEvent[]) {
    const { raw, frame, openedInThinking } = takeToolFrame()
    state = 'content'
    if (frame?.bare && openedInThinking) return returnToThinking(events, raw)
    if (frame?.bare) {
      if (namesDeclaredTool(raw, frame, config.tools)) releaseTrailingCalls(events)
      return emitContent(events, raw)
    }

    releaseTrailingCalls(events)
    emitToolError(events, {
      code: 'PARSE_ERROR',
      message: `Tool call frame exceeded ${MAX_TOOL_FRAME_CHARS} characters without a close marker`
    })
    emitContent(events, raw)
  }

  function getStateTail() {
    switch (state) {
      case 'content':
        return contentTail
      case 'thinkingFraming':
        return thinkingFramingTail
      case 'toolFraming':
        return toolFramingTail
      case 'contentFraming':
        return contentFramingTail
      case 'afterThinkingTool':
        return afterThinkingToolTail
      case 'afterTool':
        return afterToolTail
      case 'toolHeader':
        return toolHeaderTail
    }
  }

  // A bare opener not followed by `NAME>` was text; `rest` is what came after it.
  // The reasoning only mentioned a tool marker: the text goes back to `<think>`.
  function returnToThinking(events: CompletionEvent[], text: string) {
    trimThinkingStart = false
    emitThinking(events, text)
    activeThinkingFrame = BUILTIN_THINKING
    state = 'thinkingFraming'
  }

  function releaseBareOpener(events: CompletionEvent[], rest: string) {
    const { frame, openedInThinking } = takeToolFrame()
    const opener = frame?.open ?? ''
    if (openedInThinking) {
      returnToThinking(events, opener)
    } else {
      state = 'content'
      emitContent(events, opener)
    }
    return rest
  }

  // Held calls came before any reasoning block still open, so they go out directly.
  function releaseTrailingCalls(events: CompletionEvent[]) {
    const reasoning = heldRawThinking
    heldRawThinking = []
    afterToolSpace = ''
    const { calls, errors } = trailingCalls.take()
    for (const item of interleaveHeldCallEvents(calls, errors, reasoning)) {
      if (item.kind === 'error') emitToolError(events, item.error)
      else if (item.kind === 'text') pushContent(events, item.text)
      else emitStreamedToolCall(events, item.call)
    }
  }

  function demoteTrailingCalls(events: CompletionEvent[]) {
    heldRawThinking = []
    afterToolSpace = ''
    const { raw, calls } = trailingCalls.take()
    for (const call of calls) demotedToolCallKeys.add(getToolCallKey(call))
    pushContent(events, normalizeContent(raw))
  }

  // After a tool header in content: a call keeps its name in the tool frame,
  // anything else goes back to content without the header.
  function stepToolHeader(buf: string) {
    const named = splitToolHeader(buf, toolOpeners)
    if (named === 'pending') {
      toolHeaderTail = buf
      return ''
    }
    if (named) {
      const spec = markerToEntry.get(named.opener)!.spec
      openToolFrame(named.opener, spec, false, toolHeader + named.name)
      return named.rest
    }
    state = 'content'
    return buf
  }

  function stepAfterTool(events: CompletionEvent[], buf: string) {
    let rest = buf
    for (;;) {
      // Reasoning shown as text keeps the calls held, as it does for bare JSON.
      if (afterToolThinking) {
        const close = rest.indexOf(THINK_CLOSE)
        if (close === -1) {
          const keep = trailingPartialMarkerLen(rest, [THINK_CLOSE])
          pushRawThinking(events, rest.slice(0, rest.length - keep))
          afterToolTail = rest.slice(rest.length - keep)
          return ''
        }
        pushRawThinking(events, rest.slice(0, close + THINK_CLOSE.length))
        rest = rest.slice(close + THINK_CLOSE.length)
        afterToolThinking = false
      }
      // Whitespace joins the held group as it arrives, so it is never rescanned.
      const trimmed = rest.trimStart()
      const space = rest.slice(0, rest.length - trimmed.length)
      trailingCalls.pad(space)
      afterToolSpace += space
      rest = trimmed
      if (!trimmed) return ''

      const decision = classifyAfterToolToken(trimmed, framing)
      if (decision.kind === 'pending') {
        afterToolTail = rest
        return ''
      }
      if (decision.kind === 'openHeaderTool') {
        const spec = markerToEntry.get(decision.opener)!.spec
        openToolFrame(decision.opener, spec, false, toolHeader + decision.name)
        return decision.rest
      }
      if (decision.kind === 'skip') {
        rest = decision.rest
        continue
      }
      if (decision.kind === 'rawThinking') {
        // Already in the held text, so it joins only the reasoning shown with the calls.
        const last = heldRawThinking.at(-1)
        if (last?.after === trailingCalls.size) last.text += afterToolSpace
        afterToolSpace = ''
        afterToolThinking = true
        continue
      }
      if (decision.kind === 'openTool') {
        // The next frame joins the held group; the text after it decides them all.
        openToolFrame(decision.opener, markerToEntry.get(decision.opener)!.spec, false)
        return decision.rest
      }
      if (decision.kind === 'textFrame') {
        state = 'content'
        return rest
      }
      demoteTrailingCalls(events)
      state = 'content'
      return rest
    }
  }

  // Each step consumes what it can of `buf` in the current state and returns the rest.
  function stepToolFraming(events: CompletionEvent[], buf: string) {
    if (!activeToolFrame) {
      state = 'content'
      return buf
    }
    const decision = inspectToolFrameChunk(
      activeToolFrame,
      bareBodySeen,
      toolCallBuffer,
      toolFrameOpenedInThinking,
      buf
    )
    if (decision.kind === 'releaseBare') return releaseBareOpener(events, decision.rest)
    if (decision.kind === 'needBareBody') {
      toolCallBuffer += buf
      return ''
    }
    if (decision.bareConfirmed) {
      bareBodySeen = true
      toolCallBuffer = activeToolFrame.open
    }
    if (decision.kind === 'thinkClosed') {
      const { raw } = takeToolFrame()
      trimThinkingStart = false
      emitThinking(events, raw + decision.beforeClose)
      closeThinkingBlock(events)
      return decision.rest
    }
    if (decision.kind === 'frameClosed') {
      toolCallBuffer += decision.throughClose
      state = 'content'
      flushToolBuffer(events, true)
      return decision.rest
    }
    toolCallBuffer += decision.safe
    toolFramingTail = decision.tail
    if (toolCallBuffer.length > MAX_TOOL_FRAME_CHARS) abandonToolFrame(events)
    return ''
  }

  // A call made in reasoning after held calls means those were made too, first.
  function closeThinkingBlock(events: CompletionEvent[]) {
    if (deferredCalls.some((d) => d.made)) releaseTrailingCalls(events)
    for (const { call, made } of deferredCalls) if (made) emitStreamedToolCall(events, call)
    deferredCalls = []
    activeThinkingFrame = null
    // Held calls shown as examples would be the text before this block.
    trimAfterThinking = contentParts.length === 0 && !trailingCalls.active
    state = 'content'
  }

  function releaseHeldCalls(events: CompletionEvent[]) {
    const held = heldThinkingCalls
    heldThinkingCalls = null
    if (held?.calls.length) releaseTrailingCalls(events)
    for (const call of held?.calls ?? []) emitMadeCall(events, call)
  }

  // A held call was made if the turn ends, `</think>` closes the block, or
  // another call follows. Any other text means the reasoning quoted it.
  function stepAfterThinkingTool(events: CompletionEvent[], buf: string) {
    const decision = classifyAfterThinkingTool(buf, toolOpeners)
    if (decision.kind === 'marker') {
      releaseHeldCalls(events)
      if (decision.marker === BUILTIN_THINKING.close) {
        closeThinkingBlock(events)
      } else {
        openToolFrame(decision.marker, markerToEntry.get(decision.marker)!.spec, true)
      }
      return decision.rest
    }
    if (decision.kind === 'pending') {
      afterThinkingToolTail = buf
      return ''
    }
    const held = heldThinkingCalls
    heldThinkingCalls = null
    trimThinkingStart = false
    emitThinking(events, (held?.raw ?? '') + decision.leadingSpace)
    for (const call of held?.calls ?? []) deferredCalls.push({ call, made: false })
    undecidedAnswerStart = thinkingParts.length
    activeThinkingFrame = BUILTIN_THINKING
    state = 'thinkingFraming'
    return decision.rest
  }

  function stepThinkingFraming(events: CompletionEvent[], buf: string) {
    if (!activeThinkingFrame) {
      state = 'content'
      return buf
    }
    const decision = inspectThinkingFrameChunk(buf, activeThinkingFrame, toolOpeners)
    if (decision.kind === 'toolOpen') {
      emitThinking(events, decision.before)
      activeThinkingFrame = null
      openToolFrame(decision.marker, markerToEntry.get(decision.marker)!.spec, true)
      return decision.rest
    }
    if (decision.kind === 'frameEnd') {
      emitThinking(events, decision.before)
      closeThinkingBlock(events)
      return decision.rest
    }
    emitThinking(events, decision.safe)
    thinkingFramingTail = decision.tail
    return ''
  }

  function processSegment(events: CompletionEvent[], text: string) {
    let buf = getStateTail() + text

    contentTail = ''
    thinkingFramingTail = ''
    toolFramingTail = ''
    contentFramingTail = ''
    afterThinkingToolTail = ''
    afterToolTail = ''
    toolHeaderTail = ''

    while (buf.length > 0) {
      if (state === 'toolHeader') {
        buf = stepToolHeader(buf)
        continue
      }

      if (state === 'afterTool') {
        buf = stepAfterTool(events, buf)
        continue
      }

      if (state === 'toolFraming') {
        buf = stepToolFraming(events, buf)
        continue
      }

      if (state === 'thinkingFraming') {
        buf = stepThinkingFraming(events, buf)
        continue
      }

      if (state === 'afterThinkingTool') {
        buf = stepAfterThinkingTool(events, buf)
        continue
      }

      if (state === 'contentFraming') {
        if (!activeContentFrame) {
          state = 'content'
          continue
        }
        const decision = inspectContentFrameChunk(buf, activeContentFrame)
        if (decision.kind === 'frameEnd') {
          emitContent(events, decision.before)
          contentFramingTail = ''
          buf = decision.rest
          activeContentFrame = null
          state = 'content'
          continue
        }
        emitContent(events, decision.safe)
        contentFramingTail = decision.tail
        buf = ''
        continue
      }

      const hit = findEarliestMarker(buf, contentMarkers)
      if (hit) {
        emitContent(events, buf.slice(0, hit.idx))
        buf = buf.slice(hit.idx + hit.marker.length)
        // A marker inside a string of a held bare JSON call is part of the argument.
        if (bareJsonOpenObject?.inString) {
          emitContent(events, hit.marker)
          continue
        }
        // Held text goes out before the frame, and a call frame ends a bare-JSON answer.
        const opensCall =
          hit.marker === toolHeader || markerToEntry.get(hit.marker)?.kind === 'tool'
        // A separator held after earlier calls waits for the call it announces.
        const heldBody = bareJsonResumes
          ? bareJsonBuffer.replace(LEADING_SEPARATORS, '')
          : bareJsonBuffer.trim()
        if (heldBody || (bareJsonPossible && opensCall)) {
          const attempted = settleBareJsonCalls(events, false)
          // Reasoning may sit between bare calls, so one after it is still a call.
          bareJsonResumes = !opensCall && (attempted || trailingCalls.active)
          bareJsonPossible = bareJsonResumes
        } else if (
          bareJsonBuffer &&
          !bareJsonResumes &&
          !trailingCalls.active &&
          contentParts.length === rawThinkingParts
        ) {
          // Whitespace before a reasoning block stays before it; the answer after can still be calls.
          pushContent(events, bareJsonBuffer)
          bareJsonBuffer = ''
          bareJsonScanned = undefined
          rawThinkingParts = contentParts.length
        }

        if (hit.marker === toolHeader) {
          if (toolFrames.length > 0) state = 'toolHeader'
          continue
        }

        if (dropTokenSet.has(hit.marker)) {
          // Glue token between frames — strip and stay in content state.
          continue
        }

        const entry = markerToEntry.get(hit.marker)!
        // A content frame (Harmony's final channel) carries the answer itself,
        // so the trim carries into it; any other frame ends it.
        if (entry.kind !== 'content') trimAfterThinking = false
        if (entry.kind === 'tool') {
          openToolFrame(hit.marker, entry.spec, false)
        } else if (entry.kind === 'thinking') {
          activeThinkingFrame = entry.spec
          thinkingBlockStart = thinkingParts.length
          deferredCalls = []
          trimThinkingStart = true
          pendingThinkingWhitespace = ''
          state = 'thinkingFraming'
        } else {
          activeContentFrame = entry.spec
          state = 'contentFraming'
        }
        continue
      }

      const tailLen = trailingPartialMarkerLen(buf, contentMarkers)
      const safeLen = buf.length - tailLen
      emitContent(events, buf.slice(0, safeLen))
      contentTail = buf.slice(safeLen)
      buf = ''
    }
  }

  function push(token: string): CompletionEvent[] {
    const events: CompletionEvent[] = []
    rawText += token
    if (unpushedScores.length > 0) {
      scoredTokens.push({ text: token, logprobs: unpushedScores })
      unpushedScores = []
    }

    if (config.emitRawDeltas) {
      events.push({ type: 'rawDelta', seq: nextSeq(), text: token })
    }

    processSegment(events, token)
    return events
  }

  // Emits tail bytes held back while a marker might still be arriving.
  function drainTails(events: CompletionEvent[]) {
    if (state === 'content' && contentTail) {
      emitContent(events, contentTail)
      contentTail = ''
    } else if (state === 'thinkingFraming' && thinkingFramingTail) {
      emitThinking(events, thinkingFramingTail)
      thinkingFramingTail = ''
    } else if (state === 'toolFraming' && toolFramingTail) {
      toolCallBuffer += toolFramingTail
      toolFramingTail = ''
    } else if (state === 'contentFraming' && contentFramingTail) {
      emitContent(events, contentFramingTail)
      contentFramingTail = ''
    } else if (state === 'toolHeader') {
      if (toolHeaderTail) emitContent(events, toolHeaderTail)
      toolHeaderTail = ''
      state = 'content'
    }
  }

  // A frame still open at the end is parsed, or returned as text on error.
  function closeOpenFrames(events: CompletionEvent[], failed: boolean) {
    if (state === 'contentFraming') {
      activeContentFrame = null
    } else if (state === 'toolFraming' && activeToolFrame && !failed) {
      flushToolBuffer(events, false)
    } else if (state === 'toolFraming' && activeToolFrame) {
      const { raw, openedInThinking } = takeToolFrame()
      if (openedInThinking) emitThinking(events, raw)
      else emitContent(events, raw)
    }
  }

  // An answer that is only bare JSON calls made them; anything else was text.
  // At the end of the turn an object still open was cut off: the calls before
  // it were made, and one that opened as a call is reported like an open frame.
  // True when the held text was a call attempt: calls held or made, or an error.
  function settleBareJsonCalls(events: CompletionEvent[], failed: boolean, atEnd = false) {
    if (rawThinkingOpen) {
      // A partial close tag held inside reasoning shown as text.
      pushRawThinking(events, bareJsonBuffer)
      bareJsonBuffer = ''
      rawThinkingOpen = false
    }
    const raw = bareJsonBuffer
    const resumed = bareJsonResumes
    bareJsonBuffer = ''
    bareJsonScanned = undefined
    bareJsonPossible = false
    bareJsonResumes = false
    bareJsonOpenObject = null
    if (!raw) return false
    if (failed) {
      demoteTrailingCalls(events)
      pushContent(events, raw)
      return false
    }
    const body = resumed ? raw.replace(LEADING_SEPARATORS, '') : raw.trim()
    if (!body && trailingCalls.active) {
      trailingCalls.pad(raw)
      return false
    }
    const { scan, cutCall, cut, toolCalls, errors, reported, rest } = analyzeBareJsonSettlement(
      raw,
      config.tools,
      dialect,
      envelopeCalls,
      resumed,
      atEnd
    )
    // More of the turn follows: reasoning keeps the calls held, text after them
    // makes them examples.
    if (!atEnd && scan.kind === 'calls' && toolCalls.length > 0) {
      trailingCalls.hold(raw, toolCalls, errors)
      return true
    }
    // A call attempt after held calls means they were made; other text makes them examples.
    if (toolCalls.length > 0 || reported.length > 0 || cut) releaseTrailingCalls(events)
    else if (rest.trim()) demoteTrailingCalls(events)
    for (const call of toolCalls) emitStreamedToolCall(events, call)
    for (const error of reported) emitToolError(events, error)
    if (cutCall) {
      emitToolError(events, {
        code: 'PARSE_ERROR',
        message: 'Incomplete tool call at stream end',
        raw: raw.slice(scan.openAt)
      })
    }
    pushContent(events, rest)
    return toolCalls.length > 0 || reported.length > 0
  }

  // The turn ended with the calls still held: they were made, unless it failed.
  // Text held after them that is not markup was prose, so they were examples.
  function settleTrailingCalls(events: CompletionEvent[], failed: boolean) {
    if (state === 'afterTool') {
      const tail = afterToolTail
      afterToolTail = ''
      state = 'content'
      if (afterToolThinking) {
        // A partial close tag inside reasoning the turn left open.
        afterToolThinking = false
        pushRawThinking(events, tail)
      } else {
        const markup = isMarkupTail(tail, toolOpeners)
        if (failed || !markup) demoteTrailingCalls(events)
        if (!markup) emitContent(events, tail)
      }
    }
    if (failed) demoteTrailingCalls(events)
    else releaseTrailingCalls(events)
  }

  // The turn ended right after a call inside `<think>`: it was made, unless
  // the turn failed. A partial marker buffered after it stays reasoning.
  function settleHeldCalls(events: CompletionEvent[], failed: boolean) {
    if (!heldThinkingCalls) return
    if (failed) {
      emitThinking(events, heldThinkingCalls.raw + afterThinkingToolTail)
      heldThinkingCalls = null
    } else {
      releaseHeldCalls(events)
      if (afterThinkingToolTail.trim()) emitThinking(events, afterThinkingToolTail)
    }
    afterThinkingToolTail = ''
  }

  // The model stopped on its own inside the prompt-opened `<think>`: calls it
  // left there were made, and the reasoning after them, or the whole block
  // when the turn has no call at all, is the answer.
  function promoteOpenThinking(
    events: CompletionEvent[],
    callsLeftInBlock: boolean,
    finalCalls: ToolCall[]
  ) {
    if (contentParts.length > 0) return
    if (callsLeftInBlock) {
      emitContent(events, thinkingParts.slice(undecidedAnswerStart).join('').trim())
    } else if (streamedToolCallKeys.size + finalCalls.length === 0) {
      emitContent(events, thinkingParts.slice(thinkingBlockStart).join('').trim())
    }
  }

  function finish(opts?: {
    stats?: CompletionStats
    toolCalls?: ToolCall[]
    error?: CompletionError
    stopReason?: StopReason
  }): CompletionEvent[] {
    const events: CompletionEvent[] = []
    const failed = !!opts?.error
    const finalCalls = failed ? [] : (opts?.toolCalls ?? [])
    const naturalStop = opts?.stopReason === 'eos' || opts?.stopReason === 'stopSequence'

    drainTails(events)
    closeOpenFrames(events, failed)
    settleBareJsonCalls(events, failed, true)
    settleTrailingCalls(events, failed)
    settleHeldCalls(events, failed)
    // The block never closed, so every call left in it was made. A cancelled
    // turn says nothing about the ones the model had not confirmed.
    const cancelled = opts?.stopReason === 'cancelled'
    const leftInBlock = failed ? [] : deferredCalls.filter((d) => d.made || !cancelled)
    deferredCalls = []
    for (const { call } of leftInBlock) emitStreamedToolCall(events, call)
    if (activeThinkingFrame === BUILTIN_THINKING && naturalStop && !failed) {
      promoteOpenThinking(events, leftInBlock.length > 0, finalCalls)
    }
    activeThinkingFrame = null
    state = 'content'

    for (const call of finalCalls) emitFinalToolCall(events, call)

    if (opts?.stats) {
      events.push({ type: 'completionStats', seq: nextSeq(), stats: opts.stats })
    }

    events.push(buildCompletionDoneEvent(nextSeq(), rawText, opts))
    return events
  }

  // Arrives before its token; tokens that printed nothing share the next one's text.
  function logprobs(data: TokenLogprobs) {
    unpushedScores.push(data)
  }

  function getAccumulated() {
    return {
      rawText,
      contentText: contentParts.join(''),
      thinkingText: thinkingParts.length > 0 ? thinkingParts.join('') : undefined
    }
  }

  return { push, logprobs, finish, getAccumulated }
}
