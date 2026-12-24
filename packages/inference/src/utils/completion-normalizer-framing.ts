import type {
  CompletionError,
  CompletionEvent,
  NormalizerConfig,
  StopReason,
  TokenLogprobs,
  Tool,
  ToolCall,
  ToolCallError
} from '@/schemas/index'
import { parseToolCalls } from '@/utils/tools/index'
import { parsesToolCallsEnvelope } from '@/utils/tools/parser'
import { bareFunctionBodyStart, bareFunctionNameLength } from '@/utils/tools/parsers/qwen35'
import {
  BUILTIN_THINKING,
  DIALECT_SPECS,
  MAX_PENDING_PROTOCOL_TOKEN,
  MAX_TOOL_HEADER_NAME,
  PROTOCOL_TOKEN,
  ROLE_SUFFIX,
  THINK_CLOSE,
  THINK_OPEN,
  type Dialect,
  type DialectSpec,
  type FrameKind,
  type FrameSpec
} from '@/utils/completion-normalizer-dialects'

export type EarliestMatch = { idx: number; marker: string }

export type ScoredToken = { text: string; logprobs: TokenLogprobs[] }

export type ToolHeaderSplit = { name: string; opener: string; rest: string } | 'pending' | null

export type FramingConfig = {
  dialect: Dialect
  dialectSpec: DialectSpec
  toolFrames: readonly FrameSpec[]
  bareJsonEnabled: boolean
  envelopeCalls: boolean
  contentDropTokens: readonly string[]
  toolHeader: string | undefined
  markerToEntry: Map<string, { kind: FrameKind; spec: FrameSpec }>
  dropTokenSet: Set<string>
  contentMarkers: string[]
  toolOpeners: readonly string[]
  thinkTagsAreText: boolean
  textFrameOpeners: readonly string[]
}

export function buildFramingConfig(config: NormalizerConfig): FramingConfig {
  const toolsEnabled = config.tools.length > 0 && config.capabilities.toolCalling !== 'none'
  const useToolFraming = toolsEnabled && config.capabilities.toolCalling === 'textParse'
  // Register `<think>` only when both capability + capture opt in.
  // Dialect protocol markers always register; capture only gates emission.
  const useBuiltinThinkTags =
    config.captureThinking && config.capabilities.thinkingFraming === 'thinkTags'

  const dialect: Dialect = config.toolDialect ?? 'hermes'
  const dialectSpec = DIALECT_SPECS[dialect]

  const toolFrames: readonly FrameSpec[] = useToolFraming ? dialectSpec.toolFrames : []
  const bareJsonEnabled = useToolFraming && dialectSpec.bareJsonCalls === true
  // Held as calls only where the dialect's parsers read them.
  const envelopeCalls = parsesToolCallsEnvelope(dialect)
  const thinkingFrames: readonly FrameSpec[] = [
    ...(useBuiltinThinkTags ? [BUILTIN_THINKING] : []),
    ...(dialectSpec.thinkingFrames ?? [])
  ]
  const contentFrames: readonly FrameSpec[] = dialectSpec.contentFrames ?? []
  const dropTokens: readonly string[] = dialectSpec.dropTokens ?? []
  const contentDropTokens: readonly string[] = dialectSpec.contentDropTokens ?? []
  const toolHeader = dialectSpec.toolHeader

  const markerToEntry = new Map<string, { kind: FrameKind; spec: FrameSpec }>()
  const dropTokenSet = new Set<string>()
  const contentMarkers: string[] = []
  function registerFrames(frames: readonly FrameSpec[], kind: FrameKind) {
    for (const f of frames) {
      if (markerToEntry.has(f.open)) continue
      markerToEntry.set(f.open, { kind, spec: f })
      contentMarkers.push(f.open)
    }
  }
  registerFrames(toolFrames, 'tool')
  const toolOpeners: readonly string[] = toolFrames.map((f) => f.open)
  registerFrames(thinkingFrames, 'thinking')
  const thinkTagsAreText = !markerToEntry.has(THINK_OPEN)
  registerFrames(contentFrames, 'content')
  const textFrameOpeners = [...thinkingFrames, ...contentFrames].map((f) => f.open)
  for (const t of dropTokens) {
    if (markerToEntry.has(t) || dropTokenSet.has(t)) continue
    dropTokenSet.add(t)
    contentMarkers.push(t)
  }
  if (toolHeader) contentMarkers.push(toolHeader)

  return {
    dialect,
    dialectSpec,
    toolFrames,
    bareJsonEnabled,
    envelopeCalls,
    contentDropTokens,
    toolHeader,
    markerToEntry,
    dropTokenSet,
    contentMarkers,
    toolOpeners,
    thinkTagsAreText,
    textFrameOpeners
  }
}

// An unfinished bare block naming a declared tool is a cut-off call, not prose.
export function namesDeclaredTool(
  raw: string,
  frame: FrameSpec,
  tools: readonly { name: string }[]
) {
  const rest = raw.slice(frame.open.length)
  const nameLength = bareFunctionNameLength(rest)
  if (nameLength <= 0) return false
  const name = rest.slice(0, nameLength - 1).trim()
  return tools.some((tool) => tool.name === name)
}

export function findFrameEnd(buf: string, frame: FrameSpec) {
  const closeIdx = buf.indexOf(frame.close)
  const nextBlockIdx = frame.endsBefore ? buf.indexOf(frame.endsBefore) : -1
  if (nextBlockIdx >= 0 && (closeIdx < 0 || nextBlockIdx < closeIdx)) {
    return { idx: nextBlockIdx, resumeAt: nextBlockIdx }
  }
  if (closeIdx >= 0) return { idx: closeIdx, resumeAt: closeIdx + frame.close.length }
  return null
}

// Whether `text` ends inside a value, read in order as the parser reads pairs.
function endsInOpenValue(text: string, values: NonNullable<FrameSpec['skipValues']>) {
  let i = 0
  for (;;) {
    const open = text.indexOf(values.open, i)
    if (open < 0) return false
    i = open + values.open.length
    let keyEnd = open
    while (keyEnd > 0 && /\s/.test(text[keyEnd - 1]!)) keyEnd--
    if (!text.startsWith(values.after, keyEnd - values.after.length)) continue
    const close = text.indexOf(values.close, i)
    if (close < 0) return true
    i = close + values.close.length
  }
}

// The first close in `buf` outside a skipped value; `before` is the frame so far.
export function findToolFrameClose(frame: FrameSpec, before: string, buf: string) {
  const values = frame.skipValues
  let hit = buf.indexOf(frame.close)
  if (!values) return hit
  for (; hit >= 0; hit = buf.indexOf(frame.close, hit + 1)) {
    const text = before + buf.slice(0, hit)
    // Only a GLM body, which opens with the call name, has values: in JSON or
    // Qwen XML (`<function=…>`) value tags are text.
    const body = text.slice(text.indexOf(frame.open) + frame.open.length).trimStart()
    if (body.startsWith('{') || body.startsWith('<')) return hit
    if (!endsInOpenValue(body, values)) return hit
  }
  return -1
}

export function frameEndMarkers(frame: FrameSpec) {
  return frame.endsBefore ? [frame.close, frame.endsBefore] : [frame.close]
}

// What a turn can end on after a call without making it an example: nothing,
// a special token, or the start of another call.
export function isMarkupTail(tail: string, toolOpeners: readonly string[]) {
  const trimmed = tail.trim()
  return !trimmed || /^<[|｜]/.test(trimmed) || toolOpeners.some((m) => m.startsWith(trimmed))
}

// Leading whitespace of a token may have been trimmed from the content.
export function keptTokenText(token: string, rest: string): string | null {
  if (!token) return token
  const lead = token.length - token.trimStart().length
  for (let cut = 0; cut <= lead && cut < token.length; cut++) {
    const kept = token.slice(cut)
    if (rest.startsWith(kept) || kept.startsWith(rest)) return kept
  }
  return null
}

// Harmony's `final` can start the reply: a longer match after a dropped token wins,
// unless the tokens before it spell the reply themselves. Only a protocol marker
// sits between the two, so the search ends once more text than one has passed.
function framingSharesStart(scoredTokens: readonly ScoredToken[], rest: string, kept: string) {
  let next = -1
  let between = 0
  for (let i = 1; i < scoredTokens.length && between <= MAX_PENDING_PROTOCOL_TOKEN; i++) {
    if (keptTokenText(scoredTokens[i]!.text, rest) !== null) {
      next = i
      break
    }
    between += scoredTokens[i]!.text.length
  }
  if (next <= 1 || keptTokenText(scoredTokens[next]!.text, rest)!.length <= kept.length) {
    return false
  }
  let at = 0
  for (let i = 0; i < next && at < rest.length; i++) {
    const spelled = keptTokenText(scoredTokens[i]!.text, rest.slice(at))
    if (spelled === null) return true
    at += spelled.length
  }
  return false
}

// Content is raw text minus framing, so a scored token missing from it was framing.
export function takeLogprobs(scoredTokens: ScoredToken[], text: string) {
  const taken: TokenLogprobs[] = []
  let at = 0
  while (scoredTokens.length > 0 && at < text.length) {
    const rest = text.slice(at)
    const kept = keptTokenText(scoredTokens[0]!.text, rest)
    if (kept === null || framingSharesStart(scoredTokens, rest, kept)) {
      scoredTokens.shift()
      continue
    }
    const token = scoredTokens[0]!
    taken.push(...token.logprobs)
    if (kept.length > rest.length) {
      token.text = kept.slice(rest.length)
      token.logprobs = []
      break
    }
    at += kept.length
    scoredTokens.shift()
  }
  return taken
}

export function stripContentDropTokens(text: string, contentDropTokens: readonly string[]) {
  let normalized = text
  for (const token of contentDropTokens) {
    normalized = normalized.split(token).join('')
  }
  return normalized
}

export function getToolCallKey(call: ToolCall) {
  return `${call.name}:${JSON.stringify(call.arguments)}`
}

// Length of the longest suffix of `buf` that is also a prefix of any marker.
export function trailingPartialMarkerLen(buf: string, markers: readonly string[]) {
  if (markers.length === 0 || buf.length === 0) return 0
  const maxLen = Math.min(buf.length, markers.reduce((m, s) => Math.max(m, s.length), 0) - 1)
  for (let len = maxLen; len > 0; len--) {
    const suffix = buf.slice(buf.length - len)
    for (const m of markers) {
      if (m.startsWith(suffix)) return len
    }
  }
  return 0
}

export function findEarliestMarker(buf: string, markers: readonly string[]): EarliestMatch | null {
  let best: EarliestMatch | null = null
  for (const m of markers) {
    const i = buf.indexOf(m)
    if (i < 0) continue
    if (best === null || i < best.idx) best = { idx: i, marker: m }
  }
  return best
}

// Strip frame markers from a raw tool frame so callers can guard empty payloads.
export function extractFrameInner(raw: string, prefixLen: number, frame: FrameSpec) {
  let inner = raw.slice(prefixLen)
  if (inner.startsWith(frame.open)) inner = inner.slice(frame.open.length)
  if (inner.endsWith(frame.close)) {
    inner = inner.slice(0, inner.length - frame.close.length)
  }
  return inner
}

// What follows a tool header: a call name and a tool opener, a partial of
// that ('pending'), or anything else (null).
export function splitToolHeader(after: string, toolOpeners: readonly string[]): ToolHeaderSplit {
  const lt = after.indexOf('<')
  const name = lt < 0 ? after : after.slice(0, lt)
  // Whitespace around the name is allowed, as the full-text parser trims it.
  const bare = name.trim()
  if (/\s/.test(bare) || name.length > MAX_TOOL_HEADER_NAME) return null
  if (lt < 0) return 'pending'
  const tail = after.slice(lt)
  const opener = toolOpeners.find((m) => tail.startsWith(m))
  if (opener && bare) return { name, opener, rest: tail.slice(opener.length) }
  if (bare && toolOpeners.some((m) => m.startsWith(tail))) return 'pending'
  return null
}

export type NormalizedThinkingChunk = {
  out: string | null
  trimThinkingStart: boolean
  pendingThinkingWhitespace: string
}

export function normalizeThinkingChunk(
  text: string,
  trimStart: boolean,
  hasThinkingParts: boolean,
  pendingWhitespace: string
): NormalizedThinkingChunk {
  let normalized = text
  let nextTrimStart = trimStart
  if (nextTrimStart) {
    normalized = normalized.trimStart()
    if (!normalized) {
      return {
        out: null,
        trimThinkingStart: nextTrimStart,
        pendingThinkingWhitespace: pendingWhitespace
      }
    }
    nextTrimStart = false
    if (hasThinkingParts) normalized = '\n' + normalized
  }
  const body = normalized.trimEnd()
  if (!body) {
    return {
      out: null,
      trimThinkingStart: nextTrimStart,
      pendingThinkingWhitespace: pendingWhitespace + normalized
    }
  }
  return {
    out: pendingWhitespace + body,
    trimThinkingStart: nextTrimStart,
    pendingThinkingWhitespace: normalized.slice(body.length)
  }
}

export type RawThinkingScan = {
  chunks: string[]
  rawThinkingOpen: boolean
  pendingTail: string | null
  remainder: string
  done: boolean
}

// Scans leading `<think>` blocks that are not thinking frames as text.
export function scanRawThinking(text: string, initialOpen: boolean): RawThinkingScan {
  const chunks: string[] = []
  let rest = text
  let open = initialOpen
  for (;;) {
    if (open) {
      const close = rest.indexOf(THINK_CLOSE)
      if (close === -1) {
        const keep = trailingPartialMarkerLen(rest, [THINK_CLOSE])
        const safe = rest.slice(0, rest.length - keep)
        if (safe) chunks.push(safe)
        return {
          chunks,
          rawThinkingOpen: true,
          pendingTail: rest.slice(rest.length - keep),
          remainder: '',
          done: false
        }
      }
      chunks.push(rest.slice(0, close + THINK_CLOSE.length))
      rest = rest.slice(close + THINK_CLOSE.length)
      open = false
    }
    const start = rest.trimStart()
    if (start.length < THINK_OPEN.length && THINK_OPEN.startsWith(start)) {
      return {
        chunks,
        rawThinkingOpen: false,
        pendingTail: rest,
        remainder: '',
        done: false
      }
    }
    if (!start.startsWith(THINK_OPEN)) {
      return {
        chunks,
        rawThinkingOpen: false,
        pendingTail: null,
        remainder: rest,
        done: true
      }
    }
    open = true
  }
}

export type AfterToolDecision =
  | { kind: 'pending' }
  | { kind: 'openHeaderTool'; name: string; opener: string; rest: string }
  | { kind: 'skip'; rest: string }
  | { kind: 'rawThinking' }
  | { kind: 'openTool'; opener: string; rest: string }
  | { kind: 'textFrame' }
  | { kind: 'demote' }

export function classifyAfterToolToken(
  trimmed: string,
  framing: Pick<
    FramingConfig,
    'toolHeader' | 'thinkTagsAreText' | 'toolOpeners' | 'textFrameOpeners'
  >
): AfterToolDecision {
  const { toolHeader, thinkTagsAreText, toolOpeners, textFrameOpeners } = framing
  if (toolHeader && trimmed.startsWith(toolHeader)) {
    const named = splitToolHeader(trimmed.slice(toolHeader.length), toolOpeners)
    if (named === 'pending') return { kind: 'pending' }
    if (named) return { kind: 'openHeaderTool', ...named }
    // A reasoning or answer block: the checks below decide the calls.
    if (trimmed.startsWith(toolHeader + '<|')) {
      return { kind: 'skip', rest: trimmed.slice(toolHeader.length) }
    }
  }
  if (thinkTagsAreText && trimmed.startsWith(THINK_OPEN)) return { kind: 'rawThinking' }
  const opener = toolOpeners.find((m) => trimmed.startsWith(m))
  if (opener) return { kind: 'openTool', opener, rest: trimmed.slice(opener.length) }
  // Reasoning and answer frames go to the content path: reasoning keeps the
  // calls held, an answer is text after them.
  if (textFrameOpeners.some((m) => trimmed.startsWith(m))) return { kind: 'textFrame' }
  // A split opener (`<|channel|>comm…`) must not be taken for a protocol token.
  if (
    [...toolOpeners, ...textFrameOpeners].some((m) => m.startsWith(trimmed)) ||
    (thinkTagsAreText && THINK_OPEN.startsWith(trimmed))
  ) {
    return { kind: 'pending' }
  }
  const token = PROTOCOL_TOKEN.exec(trimmed)
  if (token) {
    const after = trimmed.slice(token[0].length)
    // `<|start|>` may still be followed by `assistant` in the next push.
    if (
      token[0].startsWith('<|') &&
      !token[0].endsWith(ROLE_SUFFIX) &&
      after.length < ROLE_SUFFIX.length &&
      ROLE_SUFFIX.startsWith(after)
    ) {
      return { kind: 'pending' }
    }
    return { kind: 'skip', rest: after }
  }
  if (trimmed[0] === '<' && !trimmed.includes('>') && trimmed.length < MAX_PENDING_PROTOCOL_TOKEN) {
    return { kind: 'pending' }
  }
  return { kind: 'demote' }
}

export type ToolFrameChunkDecision =
  | { kind: 'releaseBare'; rest: string }
  | { kind: 'needBareBody' }
  | { kind: 'thinkClosed'; bareConfirmed: boolean; beforeClose: string; rest: string }
  | { kind: 'frameClosed'; bareConfirmed: boolean; throughClose: string; rest: string }
  | { kind: 'buffer'; bareConfirmed: boolean; safe: string; tail: string }

export function inspectToolFrameChunk(
  frame: FrameSpec,
  bareBodySeen: boolean,
  toolCallBuffer: string,
  toolFrameOpenedInThinking: boolean,
  buf: string
): ToolFrameChunkDecision {
  let buffer = toolCallBuffer
  let chunk = buf
  let bareConfirmed = false

  // A bare opener frames a call only once `NAME>` and the start of a body
  // follow; until then it is held, and anything else streams as text.
  if (frame.bare && !bareBodySeen) {
    const rest = buffer.slice(frame.open.length) + chunk
    const nameLength = bareFunctionNameLength(rest)
    const bodyStart = nameLength > 0 ? bareFunctionBodyStart(rest.slice(nameLength)) : 0
    if (nameLength < 0 || bodyStart < 0) return { kind: 'releaseBare', rest }
    if (nameLength === 0 || bodyStart === 0) return { kind: 'needBareBody' }
    bareConfirmed = true
    buffer = frame.open
    chunk = rest
  }

  const close = frame.close
  const hit = findToolFrameClose(frame, buffer, chunk)

  // `</think>` before the frame closes: the reasoning only mentioned the
  // opener, so the buffered text goes back to reasoning.
  const thinkClose = toolFrameOpenedInThinking ? chunk.indexOf(BUILTIN_THINKING.close) : -1
  if (thinkClose >= 0 && (hit < 0 || thinkClose < hit)) {
    return {
      kind: 'thinkClosed',
      bareConfirmed,
      beforeClose: chunk.slice(0, thinkClose),
      rest: chunk.slice(thinkClose + BUILTIN_THINKING.close.length)
    }
  }

  if (hit >= 0) {
    return {
      kind: 'frameClosed',
      bareConfirmed,
      throughClose: chunk.slice(0, hit + close.length),
      rest: chunk.slice(hit + close.length)
    }
  }

  const tailLen = trailingPartialMarkerLen(
    chunk,
    toolFrameOpenedInThinking ? [close, BUILTIN_THINKING.close] : [close]
  )
  const safeLen = chunk.length - tailLen
  return {
    kind: 'buffer',
    bareConfirmed,
    safe: chunk.slice(0, safeLen),
    tail: chunk.slice(safeLen)
  }
}

export type AfterThinkingToolDecision =
  | { kind: 'marker'; marker: string; rest: string }
  | { kind: 'pending' }
  | { kind: 'text'; leadingSpace: string; rest: string }

export function classifyAfterThinkingTool(
  buf: string,
  toolOpeners: readonly string[]
): AfterThinkingToolDecision {
  const rest = buf.trimStart()
  const markers = [BUILTIN_THINKING.close, ...toolOpeners]
  const marker = markers.find((m) => rest.startsWith(m))
  if (marker) return { kind: 'marker', marker, rest: rest.slice(marker.length) }
  if (markers.some((m) => m.startsWith(rest))) return { kind: 'pending' }
  return { kind: 'text', leadingSpace: buf.slice(0, buf.length - rest.length), rest }
}

export type ThinkingFrameChunkDecision =
  | { kind: 'toolOpen'; before: string; marker: string; rest: string }
  | { kind: 'frameEnd'; before: string; rest: string }
  | { kind: 'buffer'; safe: string; tail: string }

export function inspectThinkingFrameChunk(
  buf: string,
  frame: FrameSpec,
  toolOpeners: readonly string[]
): ThinkingFrameChunkDecision {
  const builtin = frame === BUILTIN_THINKING
  const end = findFrameEnd(buf, frame)
  const toolOpen = builtin ? findEarliestMarker(buf, toolOpeners) : null
  if (toolOpen && (!end || toolOpen.idx < end.idx)) {
    return {
      kind: 'toolOpen',
      before: buf.slice(0, toolOpen.idx),
      marker: toolOpen.marker,
      rest: buf.slice(toolOpen.idx + toolOpen.marker.length)
    }
  }
  if (end) {
    return {
      kind: 'frameEnd',
      before: buf.slice(0, end.idx),
      rest: buf.slice(end.resumeAt)
    }
  }
  const tailLen = trailingPartialMarkerLen(buf, [
    ...frameEndMarkers(frame),
    ...(builtin ? toolOpeners : [])
  ])
  const safeLen = buf.length - tailLen
  return {
    kind: 'buffer',
    safe: buf.slice(0, safeLen),
    tail: buf.slice(safeLen)
  }
}

export type ContentFrameChunkDecision =
  | { kind: 'frameEnd'; before: string; rest: string }
  | { kind: 'buffer'; safe: string; tail: string }

export function inspectContentFrameChunk(buf: string, frame: FrameSpec): ContentFrameChunkDecision {
  const end = findFrameEnd(buf, frame)
  if (end) {
    return {
      kind: 'frameEnd',
      before: buf.slice(0, end.idx),
      rest: buf.slice(end.resumeAt)
    }
  }
  const tailLen = trailingPartialMarkerLen(buf, frameEndMarkers(frame))
  const safeLen = buf.length - tailLen
  return {
    kind: 'buffer',
    safe: buf.slice(0, safeLen),
    tail: buf.slice(safeLen)
  }
}

export type HeldCallInterleavedItem =
  | { kind: 'call'; call: ToolCall }
  | { kind: 'error'; error: ToolCallError }
  | { kind: 'text'; text: string }

// Orders held calls, per-frame errors, and raw reasoning shown between them.
export function interleaveHeldCallEvents(
  calls: readonly ToolCall[],
  errors: readonly { after: number; error: ToolCallError }[],
  reasoning: readonly { after: number; text: string }[]
): HeldCallInterleavedItem[] {
  const ordered: HeldCallInterleavedItem[] = []
  let shown = 0
  let reported = 0
  // A frame's failed calls follow its parsed ones, and come before reasoning after it.
  function catchUp(upTo: number) {
    for (;;) {
      const error = errors[reported]
      const text = reasoning[shown]
      if (error && error.after <= upTo && (!text || error.after <= text.after)) {
        ordered.push({ kind: 'error', error: error.error })
        reported++
      } else if (text && text.after <= upTo) {
        ordered.push({ kind: 'text', text: text.text })
        shown++
      } else return
    }
  }
  for (const [i, call] of calls.entries()) {
    catchUp(i)
    ordered.push({ kind: 'call', call })
  }
  catchUp(Infinity)
  return ordered
}

export type ToolFrameFlushDecision =
  | { kind: 'returnToThinking'; raw: string }
  | { kind: 'emptyError' }
  | { kind: 'holdThinkingCalls'; raw: string; calls: ToolCall[] }
  | { kind: 'bareAsContent'; raw: string; releaseTrailing: boolean }
  | { kind: 'holdTrailingCalls'; raw: string; calls: ToolCall[]; errors: ToolCallError[] }
  | {
      kind: 'emit'
      calls: ToolCall[]
      errors: ToolCallError[]
      fallbackContent: string | null
    }

export function evaluateToolFrameBuffer(opts: {
  raw: string
  prefixLen: number
  frame: FrameSpec
  openedInThinking: boolean
  closed: boolean
  tools: Tool[]
  dialect: Dialect
  dialectSpec: DialectSpec
}): ToolFrameFlushDecision {
  const { raw, prefixLen, frame, openedInThinking, closed, tools, dialect, dialectSpec } = opts
  // Empty-payload guard. Strip frame markers and check the inner is
  // non-empty; surface a toolError on empty payloads so the literal
  // markers don't leak into contentDelta.
  const inner = extractFrameInner(raw, prefixLen, frame)
  if (inner.trim().length === 0) {
    if (openedInThinking) return { kind: 'returnToThinking', raw }
    return { kind: 'emptyError' }
  }

  const { toolCalls, errors } = parseToolCalls(raw, tools, dialect)

  if (openedInThinking) {
    if (toolCalls.length === 0) return { kind: 'returnToThinking', raw }
    if (closed) return { kind: 'holdThinkingCalls', raw, calls: toolCalls }
  }

  if (frame.bare && toolCalls.length === 0 && errors.length === 0) {
    return {
      kind: 'bareAsContent',
      raw,
      releaseTrailing: !closed && namesDeclaredTool(raw, frame, tools)
    }
  }

  // Where the template does not end the turn at a call, a wrapped call is made
  // as soon as it closes. A bare block is always held: it may be an example.
  const holdCalls = frame.bare || dialectSpec.callEndsTurn
  if (closed && toolCalls.length > 0 && !openedInThinking && holdCalls) {
    return { kind: 'holdTrailingCalls', raw, calls: toolCalls, errors }
  }

  if (toolCalls.length > 0) {
    return { kind: 'emit', calls: toolCalls, errors, fallbackContent: null }
  }

  const resolvedErrors: ToolCallError[] =
    errors.length > 0
      ? errors
      : [
          {
            code: 'PARSE_ERROR',
            message: closed
              ? 'Failed to parse tool call from framed region'
              : 'Incomplete tool call frame at stream end',
            raw
          }
        ]
  return { kind: 'emit', calls: [], errors: resolvedErrors, fallbackContent: raw }
}

export function buildCompletionDoneEvent(
  seq: number,
  rawText: string,
  opts?: { error?: CompletionError; stopReason?: StopReason }
): CompletionEvent {
  const raw = { fullText: rawText }
  if (opts?.error) {
    return { type: 'completionDone', seq, stopReason: 'error', error: opts.error, raw }
  }
  if (opts?.stopReason) {
    return { type: 'completionDone', seq, stopReason: opts.stopReason, raw }
  }
  return { type: 'completionDone', seq, raw }
}
