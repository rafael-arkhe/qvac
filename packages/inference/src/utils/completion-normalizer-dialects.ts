import type { NormalizerConfig, Tool } from '@/schemas/index'
import { parseToolCalls } from '@/utils/tools/index'
import { BARE_FUNCTION_CLOSE, BARE_FUNCTION_OPEN } from '@/utils/tools/parsers/qwen35'
import {
  INKLING_END,
  INKLING_HEADER,
  INKLING_THINKING,
  INKLING_TOOL_JSON
} from '@/utils/tools/parsers/inkling'
import {
  CALL_FIRST_KEYS,
  calledToolName,
  decodeJsonStringBody,
  isBrokenJsonCall,
  isValidToolCall,
  jsonObjectEnd,
  opensLikeCall,
  skipScalarEntry,
  withObjectArguments
} from '@/utils/tools/shared'

// Shared internal contract types for completion normalization.
export type NormalizerState =
  | 'content'
  | 'thinkingFraming'
  | 'toolFraming'
  | 'contentFraming'
  | 'afterThinkingTool'
  | 'afterTool'
  | 'toolHeader'

export type FrameSpec = {
  open: string
  close: string
  // An opener that is also ordinary text: it frames a call only once a valid
  // `NAME>` follows, and a frame that recovers nothing is returned as text.
  bare?: boolean
  endsBefore?: string
  // Values written unescaped, markup and all: a close inside one is text. A
  // value opens only right after `after`, so a stray value tag is text.
  skipValues?: { open: string; close: string; after: string }
}

// Always-stripped protocol markers emitted by the model's chat template.
// The capture-gated `<think>` convention lives separately (BUILTIN_THINKING).
export type DialectSpec = {
  // Tool-call frames — parsed via `parseToolCalls(_, dialect)`.
  toolFrames: readonly FrameSpec[]
  // Reasoning frames stripped unconditionally; inner emitted as
  // `thinkingDelta` when `captureThinking` is true.
  thinkingFrames?: readonly FrameSpec[]
  // Content-unwrap frames — inner streamed as `contentDelta`; trailing
  // partial-close tail buffered until resolved.
  contentFrames?: readonly FrameSpec[]
  // Standalone glue tokens stripped without state transition.
  dropTokens?: readonly string[]
  // Markers too short to register without stealing longer split markers.
  contentDropTokens?: readonly string[]
  // The template ends the turn at a call, so text after one makes it an example.
  callEndsTurn?: boolean
  // Calls may come as bare JSON with no frame (`{"name": …, "parameters": …}`,
  // Llama 3.x). An answer that opens with `{` is held until it turns out not
  // to be one.
  bareJsonCalls?: boolean
  // A block header whose call name sits between it and the tool opener
  // (`<|message_model|>NAME<|content_invoke_tool_json|>`). The name is held
  // and goes into the tool frame when a call follows; the header never
  // reaches content.
  toolHeader?: string
}

export type Dialect = NonNullable<NormalizerConfig['toolDialect']>

export type FrameKind = 'tool' | 'thinking' | 'content'

export type BareJsonProgress = { at: number; calls: number }

// `textAt`: where text after complete calls starts.
export type BareJsonScan = {
  kind: 'calls' | 'pending' | 'undecided' | 'text'
  openAt: number
  textAt?: number
  // Where the last finished call ends, and the calls up to there: a later scan
  // of the same text, grown at the end, resumes there.
  scanned: BareJsonProgress
}

// Bracket depth of an object still open, kept as text arrives so a long call
// is rescanned only once it closes. Counts like `jsonObjectEnd`.
// `start`: where it opens in the held text.
export type OpenObject = { start: number; depth: number; inString: boolean; escaped: boolean }

export const MAX_TOOL_FRAME_CHARS = 1_048_576

const BARE_FUNCTION_FRAME: FrameSpec = {
  open: BARE_FUNCTION_OPEN,
  close: BARE_FUNCTION_CLOSE,
  bare: true
}

// Special-token-shaped markers a template emits after a call (`<|tool_response>`,
// `<|start|>assistant`); they say nothing about whether the call was made.
export const PROTOCOL_TOKEN =
  /^(?:<\|[^<>\s]{0,40}>(?:assistant)?|<[^<>\s|]{1,40}\|>|<｜[^<>]{0,40}>)/
export const MAX_PENDING_PROTOCOL_TOKEN = 48
export const ROLE_SUFFIX = 'assistant'

// Longest call name held after a tool header before it is released as text.
export const MAX_TOOL_HEADER_NAME = 128

// V4.1 puts a space after the DSML token: `<｜DSML｜ invoke name=…>`. Every
// wrapper the parser reads is framed, so its calls are not demoted as text.
const DSML_GAPS = ['', ' ']
const DSML_BLOCK_FRAMES: readonly FrameSpec[] = DSML_GAPS.flatMap((gap) =>
  ['tool_calls', 'function_calls', 'calls'].map((block) => ({
    open: `<｜DSML｜${gap}${block}>`,
    close: `</｜DSML｜${gap}${block}>`
  }))
)
const DSML_INVOKE_FRAMES: readonly FrameSpec[] = DSML_GAPS.flatMap((gap) =>
  [' ', '\n', '\t', '\r'].map((sep) => ({
    open: `<｜DSML｜${gap}invoke${sep}`,
    close: `</｜DSML｜${gap}invoke>`
  }))
)

// GLM writes argument values unescaped, so a close inside one is text. Hermes
// shares the frame because its chain parses GLM calls too.
const TOOL_CALL_FRAME: FrameSpec = {
  open: '<tool_call>',
  close: '</tool_call>',
  skipValues: { open: '<arg_value>', close: '</arg_value>', after: '</arg_key>' }
}

export const DIALECT_SPECS: Record<Dialect, DialectSpec> = {
  hermes: {
    toolFrames: [TOOL_CALL_FRAME, BARE_FUNCTION_FRAME],
    bareJsonCalls: true
  },
  json: {
    toolFrames: [],
    bareJsonCalls: true
  },
  pythonic: {
    toolFrames: [
      { open: '<|tool_call_start|>', close: '<|tool_call_end|>' },
      {
        open: '<|start_header_id|>tool_call<|end_header_id|>',
        close: '<|eot_id|>'
      }
    ]
  },
  harmony: {
    toolFrames: [{ open: '<|channel|>commentary to=functions.', close: '<|call|>' }],
    thinkingFrames: [{ open: '<|channel|>analysis<|message|>', close: '<|end|>' }],
    contentFrames: [
      { open: '<|channel|>final<|message|>', close: '<|return|>' },
      { open: '<|channel|>assistant<|message|>', close: '<|end|>' }
    ],
    // Role headers and stray Harmony control tokens between frames.
    dropTokens: [
      '<|message|>',
      '<|end|>',
      '<|start|>assistant',
      '<|start|>system',
      '<|start|>user',
      '<|return|>'
    ],
    contentDropTokens: ['<|channel|>'],
    callEndsTurn: true
  },
  qwen35: {
    // Same <tool_call>…</tool_call> framing as hermes; inner content is XML.
    toolFrames: [{ open: '<tool_call>', close: '</tool_call>' }, BARE_FUNCTION_FRAME],
    callEndsTurn: true
  },
  gemma4: {
    toolFrames: [{ open: '<|tool_call>', close: '<tool_call|>' }],
    thinkingFrames: [{ open: '<|channel>thought', close: '<channel|>' }],
    callEndsTurn: true
  },
  dsml: {
    toolFrames: [...DSML_BLOCK_FRAMES, ...DSML_INVOKE_FRAMES],
    callEndsTurn: true,
    // The fallback chain reads bare JSON calls, so they must not stream as text.
    bareJsonCalls: true
  },
  glm: {
    // Same <tool_call>…</tool_call> framing as hermes; inner is key/value pairs.
    toolFrames: [TOOL_CALL_FRAME],
    callEndsTurn: true,
    bareJsonCalls: true
  },
  inkling: {
    toolFrames: [{ open: INKLING_TOOL_JSON, close: INKLING_END }],
    thinkingFrames: [{ open: INKLING_THINKING, close: INKLING_END, endsBefore: INKLING_HEADER }],
    contentFrames: [
      { open: '<|content_text|>', close: INKLING_END, endsBefore: INKLING_HEADER },
      { open: '<|content_invoke_tool_text|>', close: INKLING_END, endsBefore: INKLING_HEADER },
      { open: '<|content_tool_error|>', close: INKLING_END, endsBefore: INKLING_HEADER }
    ],
    dropTokens: [INKLING_END, '<|content_model_end_sampling|>'],
    toolHeader: INKLING_HEADER,
    callEndsTurn: true
  }
}

// Capture-gated reasoning marker — the generic `<think>...</think>`
// convention used by reasoning-tuned models. When the gate is off the
// markers pass through into `contentDelta` unchanged (preserves the
// pre-dialect behavior).
export const THINK_OPEN = '<think>'
export const THINK_CLOSE = '</think>'
export const BUILTIN_THINKING: FrameSpec = { open: THINK_OPEN, close: THINK_CLOSE }

// Leading whitespace and call separators, as text that follows earlier calls has.
export const LEADING_SEPARATORS = /^[\s;,]+/

function isDeclaredCall(value: unknown, tools: readonly Tool[]) {
  const item = withObjectArguments(value, tools)
  return isValidToolCall(item) && tools.some((tool) => tool.name === item.name)
}

// A complete JSON object that is a call to a declared tool, or, when the
// dialect parses `envelopes`, a `{"tool_calls": […]}` holding one. The parser
// makes an envelope's declared calls and reports the rest beside them.
function isDeclaredJsonCall(raw: string, tools: readonly Tool[], envelopes: boolean) {
  try {
    const item: unknown = JSON.parse(raw)
    if (envelopes && item && typeof item === 'object' && 'tool_calls' in item) {
      const calls = item.tool_calls
      return Array.isArray(calls) && calls.some((c) => isDeclaredCall(c, tools))
    }
    return opensLikeCall(raw) && isDeclaredCall(item, tools)
  } catch {
    return false
  }
}

// Longer than any tool name or call key: an unfinished one this long is text.
const MAX_CALL_HEAD = 256
const STRING_BODY = '(?:[^"\\\\]|\\\\.)*'
const FIRST_KEY = new RegExp(`^\\{\\s*"(${STRING_BODY})"\\s*:\\s*`)
// A partial string may end on the backslash of an escape still arriving.
const PARTIAL_FIRST_KEY = new RegExp(`^\\{\\s*(?:"(${STRING_BODY})(\\\\|"\\s*)?)?$`)

// Whether a first key still arriving can be a call's. One with an escape in it
// is decided once it is whole.
function partialKeyCanBeCall(obj: string, envelopes: boolean) {
  const partial = PARTIAL_FIRST_KEY.exec(obj)
  if (!partial) return false
  const [, body, tail] = partial
  if (body === undefined || body.includes('\\') || tail === '\\') return true
  const keys = [...CALL_FIRST_KEYS].filter((k) => envelopes || k !== 'tool_calls')
  return tail ? keys.includes(body) : keys.some((k) => k.startsWith(body))
}

const STRING_VALUE = new RegExp(`^"(${STRING_BODY})"`)
// A scalar value, possibly unfinished, and the space before its comma.
const PARTIAL_SCALAR = new RegExp(
  `^(?:"${STRING_BODY}(?:\\\\|"\\s*)?|[-+\\d.eE]+\\s*|[a-z]+\\s*)?$`
)
const PARTIAL_STRING_VALUE = new RegExp(`^(?:"${STRING_BODY}\\\\?)?$`)

// What the start of an unclosed object says: 'ok' when it opens like a call to
// a declared tool, 'text' when it cannot be one, 'undecided' until then.
function checkOpenCallHead(obj: string, tools: readonly { name: string }[], envelopes: boolean) {
  const key = FIRST_KEY.exec(obj)
  if (!key) {
    return partialKeyCanBeCall(obj, envelopes) && obj.length < MAX_CALL_HEAD ? 'undecided' : 'text'
  }
  const keyName = decodeJsonStringBody(key[1]!)
  if (!CALL_FIRST_KEYS.has(keyName) || (keyName === 'tool_calls' && !envelopes)) return 'text'
  const rest = obj.slice(key[0].length)
  if (keyName === 'id') {
    // The key after an `id` decides, by the same rules.
    const next = skipScalarEntry(obj)
    if (next !== null) return checkOpenCallHead(next, tools, envelopes)
    return PARTIAL_SCALAR.test(rest) && obj.length < MAX_CALL_HEAD ? 'undecided' : 'text'
  }
  if (keyName !== 'name' && keyName !== 'type') return 'ok'
  const value = STRING_VALUE.exec(rest)
  if (value) {
    // Compared decoded, as the parser will read it (`"get_weather"`).
    const text = decodeJsonStringBody(value[1]!)
    const isCall =
      keyName === 'type' ? text === 'function' : tools.some((tool) => tool.name === text)
    return isCall ? 'ok' : 'text'
  }
  return PARTIAL_STRING_VALUE.test(rest) && rest.length < MAX_CALL_HEAD ? 'undecided' : 'text'
}

// Whether text that opens an answer is bare JSON calls: 'calls' when it is only
// calls to declared tools, well-formed or not, separated by whitespace, `;` or
// `,`; 'pending' while an open object, starting at `openAt`, starts like a
// call; 'undecided' while not even that is known; 'text' otherwise. Text that
// `followsCalls` may open with a separator.
export function scanBareJsonCalls(
  text: string,
  tools: readonly Tool[],
  envelopes: boolean,
  followsCalls = false,
  from: BareJsonProgress = { at: 0, calls: 0 }
): BareJsonScan {
  let calls = from.calls
  let i = from.at
  let scanned = from
  while (i < text.length) {
    const ch = text[i]!
    if (/\s/.test(ch) || ((calls > 0 || followsCalls) && (ch === ';' || ch === ','))) {
      i++
      continue
    }
    if (ch !== '{') {
      return { kind: 'text', openAt: -1, scanned, ...(calls > 0 && { textAt: i }) }
    }
    const end = jsonObjectEnd(text, i)
    if (end === -1) {
      if (text.length - i > MAX_TOOL_FRAME_CHARS) return { kind: 'text', openAt: -1, scanned }
      const head = checkOpenCallHead(text.slice(i), tools, envelopes)
      return { kind: head === 'ok' ? 'pending' : head, openAt: i, scanned }
    }
    const object = text.slice(i, end)
    if (!isDeclaredJsonCall(object, tools, envelopes) && !isBrokenJsonCall(object, tools)) {
      return { kind: 'text', openAt: -1, scanned }
    }
    calls++
    i = end
    scanned = { at: end, calls }
  }
  return { kind: calls > 0 ? 'calls' : 'undecided', openAt: -1, scanned }
}

// Feeds `text` in; false once the object closes.
export function advanceOpenObject(open: OpenObject, text: string) {
  for (const ch of text) {
    if (open.escaped) open.escaped = false
    else if (open.inString) {
      if (ch === '\\') open.escaped = true
      else if (ch === '"') open.inString = false
    } else if (ch === '"') open.inString = true
    else if (ch === '{' || ch === '[') open.depth++
    else if (ch === '}' || ch === ']') {
      open.depth--
      if (open.depth <= 0) return false
    }
  }
  return true
}

export function trackOpenObject(text: string, start: number): OpenObject {
  const open: OpenObject = { start, depth: 0, inString: false, escaped: false }
  advanceOpenObject(open, text.slice(start))
  return open
}

export function analyzeBareJsonSettlement(
  raw: string,
  tools: Tool[],
  dialect: Dialect,
  envelopeCalls: boolean,
  resumed: boolean,
  atEnd: boolean
) {
  const scan = scanBareJsonCalls(raw, tools, envelopeCalls, resumed)
  // An object opening with `"type": "function"` is held before its name
  // arrives; one naming an undeclared tool was text, as a closed one is.
  const cutName =
    atEnd && scan.kind === 'pending' ? calledToolName(raw.slice(scan.openAt)) : undefined
  const cutCall = cutName !== undefined && tools.some((tool) => tool.name === cutName)
  const cut =
    atEnd && scan.openAt >= 0 && scan.kind !== 'text' && (cutName === undefined || cutCall)
  const made = cut ? raw.slice(0, scan.openAt) : raw
  // The parser reads calls from the start of the text, so a separator left by
  // the calls before the reasoning comes off first.
  const callText = resumed ? made.replace(LEADING_SEPARATORS, '') : made
  const { toolCalls, errors } = callText.trim()
    ? parseToolCalls(callText, tools, dialect)
    : { toolCalls: [], errors: [] }
  // A call that failed beside made ones still reports its error.
  const madeKind = cut ? scanBareJsonCalls(made, tools, envelopeCalls, resumed).kind : scan.kind
  const reported = toolCalls.length > 0 || madeKind === 'calls' ? errors : []
  const rest = toolCalls.length > 0 ? raw.slice(made.length) : raw
  return { scan, cutCall, cut, toolCalls, errors, reported, rest }
}

export type BareJsonContentDecision =
  | {
      kind: 'hold'
      buffer: string
      scanned: BareJsonProgress | undefined
      openObject: OpenObject | null
    }
  | { kind: 'rawThinkingAfterCalls'; callsBuffer: string; after: string }
  | { kind: 'plainText'; text: string }

export function inspectBareJsonContent(opts: {
  held: string
  normalized: string
  opensAnswer: boolean
  openObject: OpenObject | null
  scanned: BareJsonProgress | undefined
  tools: readonly Tool[]
  envelopeCalls: boolean
  bareJsonResumes: boolean
  thinkTagsAreText: boolean
}): BareJsonContentDecision {
  const {
    held,
    normalized,
    opensAnswer,
    openObject,
    tools,
    envelopeCalls,
    bareJsonResumes,
    thinkTagsAreText
  } = opts
  let nextScanned = opts.scanned
  let nextOpenObject = openObject
  const stillOpen =
    openObject !== null &&
    held.length - openObject.start <= MAX_TOOL_FRAME_CHARS &&
    advanceOpenObject(openObject, normalized)
  let scan: BareJsonScan['kind'] = 'text'
  if (opensAnswer && stillOpen) scan = 'pending'
  else if (opensAnswer) {
    const result = scanBareJsonCalls(held, tools, envelopeCalls, bareJsonResumes, nextScanned)
    nextScanned = result.scanned
    scan = result.kind
    nextOpenObject = result.kind === 'pending' ? trackOpenObject(held, result.openAt) : null
    const after = result.textAt === undefined ? '' : held.slice(result.textAt)
    if (
      thinkTagsAreText &&
      after &&
      (after.startsWith(THINK_OPEN) || THINK_OPEN.startsWith(after))
    ) {
      if (!after.startsWith(THINK_OPEN)) {
        return { kind: 'hold', buffer: held, scanned: nextScanned, openObject: nextOpenObject }
      }
      return { kind: 'rawThinkingAfterCalls', callsBuffer: held.slice(0, result.textAt), after }
    }
  }
  if (scan !== 'text') {
    return { kind: 'hold', buffer: held, scanned: nextScanned, openObject: nextOpenObject }
  }
  return { kind: 'plainText', text: held }
}
