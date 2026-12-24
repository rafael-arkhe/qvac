import { createHash, timingSafeEqual } from 'node:crypto'
import {
  createServer,
  request as httpRequest,
  type IncomingMessage,
  type ServerResponse
} from 'node:http'

import {
  PluginActionGateDeniedError,
  createPluginActionGate,
  hashActionPayload,
  type PluginActionGate
} from '@qvac/ai-sdk-provider/action-gate'

import type { HostLogger } from './host-logger.js'
import {
  flattenMessages,
  makeThinkSplitter,
  transformSSEChunk,
  type ChatCompletionBody,
  type ImageInput,
  type SSEChunk,
  type SplitResult,
  type ThinkSplitter
} from './shim.js'

export type ActionGateReason =
  | 'ALLOWED'
  | 'AGENCY_THRESHOLD_EXCEEDED'
  | 'INVALID_CONTEXT'
  | 'INVALID_POLICY'
  | 'UNKNOWN_ACTION'
  | 'GATE_ERROR'

export interface ActionContext {
  readonly action: string
  readonly origin: string
  readonly actorId: string
  readonly agencyLevel?: number | undefined
  readonly sessionId?: string | undefined
  readonly requestId?: string | undefined
  readonly metadata?: Readonly<Record<string, unknown>> | undefined
}

export interface AgencyThresholdPolicy {
  readonly policyId: string
  readonly maxAgencyLevel: number
  readonly operationLevels: Readonly<Record<string, number>>
  readonly defaultUnknownActionLevel?: number | undefined
  readonly requireValidContext?: boolean | undefined
}

export interface ActionReceipt {
  readonly version: '1'
  readonly receiptId: string
  readonly issuedAt: string
  readonly policyId: string
  readonly decision: 'allow' | 'deny'
  readonly reason: ActionGateReason
  readonly action: string
  readonly origin: string
  readonly actorId: string
  readonly sessionId?: string | undefined
  readonly requestId?: string | undefined
  readonly agencyLevel: number
  readonly maxAgencyLevel: number
  readonly contextDigest: string
  readonly receiptHash: string
}

export interface GateDecision {
  readonly allowed: boolean
  readonly reason: ActionGateReason
  readonly receipt: ActionReceipt
}

export interface ActionGateProtocol {
  readonly policy: AgencyThresholdPolicy
  evaluate(context: ActionContext): GateDecision
  verifyReceipt(receipt: ActionReceipt): boolean
}

export const DEFAULT_OPENCODE_AGENCY_THRESHOLD_POLICY: AgencyThresholdPolicy = Object.freeze({
  policyId: 'qvac.opencode.action-gate.v1',
  maxAgencyLevel: 2,
  operationLevels: Object.freeze({
    'opencode.observe': 0,
    'opencode.chat.completions': 1,
    'opencode.request': 1,
    'opencode.chat.tools': 2,
    'opencode.mutate': 3
  }),
  defaultUnknownActionLevel: 4,
  requireValidContext: true
})

const OPENCODE_VALID_REASONS: ReadonlySet<string> = new Set<ActionGateReason>([
  'ALLOWED',
  'AGENCY_THRESHOLD_EXCEEDED',
  'INVALID_CONTEXT',
  'INVALID_POLICY',
  'UNKNOWN_ACTION',
  'GATE_ERROR'
])
const OPENCODE_HEX_64 = /^[0-9a-f]{64}$/
let openCodeReceiptCounter = 0

function normalizeCanonical(value: unknown): unknown {
  if (value === null || typeof value !== 'object') return value
  if (Array.isArray(value)) return value.map((item) => normalizeCanonical(item))
  const record = value as Record<string, unknown>
  const sorted: Record<string, unknown> = {}
  for (const key of Object.keys(record).sort()) {
    const entry = record[key]
    if (entry !== undefined) sorted[key] = normalizeCanonical(entry)
  }
  return sorted
}

function sha256Hex(payload: string): string {
  return createHash('sha256').update(payload, 'utf8').digest('hex')
}

function isNonEmptyString(value: unknown): value is string {
  return typeof value === 'string' && value.trim().length > 0
}

function isValidLevel(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0
}

function computeOpenCodeReceiptHash(receipt: Omit<ActionReceipt, 'receiptHash'>): string {
  return sha256Hex(
    JSON.stringify(
      normalizeCanonical({
        version: receipt.version,
        receiptId: receipt.receiptId,
        issuedAt: receipt.issuedAt,
        policyId: receipt.policyId,
        decision: receipt.decision,
        reason: receipt.reason,
        action: receipt.action,
        origin: receipt.origin,
        actorId: receipt.actorId,
        sessionId: receipt.sessionId,
        requestId: receipt.requestId,
        agencyLevel: receipt.agencyLevel,
        maxAgencyLevel: receipt.maxAgencyLevel,
        contextDigest: receipt.contextDigest
      })
    )
  )
}

function createOpenCodeReceipt(params: {
  readonly policyId: string
  readonly decision: 'allow' | 'deny'
  readonly reason: ActionGateReason
  readonly action: string
  readonly origin: string
  readonly actorId: string
  readonly sessionId?: string | undefined
  readonly requestId?: string | undefined
  readonly agencyLevel: number
  readonly maxAgencyLevel: number
  readonly metadata?: Readonly<Record<string, unknown>> | undefined
}): ActionReceipt {
  const safeAgencyLevel = isValidLevel(params.agencyLevel) ? params.agencyLevel : 4
  const safeMaxAgencyLevel = isValidLevel(params.maxAgencyLevel) ? params.maxAgencyLevel : 0
  const safePolicyId = isNonEmptyString(params.policyId) ? params.policyId : 'invalid-policy'
  const safeAction = isNonEmptyString(params.action) ? params.action : 'invalid-action'
  const safeOrigin = isNonEmptyString(params.origin) ? params.origin : 'invalid-origin'
  const safeActorId = isNonEmptyString(params.actorId) ? params.actorId : 'invalid-actor'

  const contextDigest = sha256Hex(
    JSON.stringify(
      normalizeCanonical({
        action: safeAction,
        origin: safeOrigin,
        actorId: safeActorId,
        sessionId: params.sessionId,
        requestId: params.requestId,
        agencyLevel: safeAgencyLevel,
        metadata: params.metadata
      })
    )
  )
  openCodeReceiptCounter += 1
  const base: Omit<ActionReceipt, 'receiptHash'> = {
    version: '1',
    receiptId: `rcpt_${Date.now().toString(36)}_${openCodeReceiptCounter.toString(36)}_${contextDigest.slice(0, 12)}`,
    issuedAt: new Date().toISOString(),
    policyId: safePolicyId,
    decision: params.decision,
    reason: params.reason,
    action: safeAction,
    origin: safeOrigin,
    actorId: safeActorId,
    ...(params.sessionId !== undefined ? { sessionId: params.sessionId } : {}),
    ...(params.requestId !== undefined ? { requestId: params.requestId } : {}),
    agencyLevel: safeAgencyLevel,
    maxAgencyLevel: safeMaxAgencyLevel,
    contextDigest
  }
  return Object.freeze({ ...base, receiptHash: computeOpenCodeReceiptHash(base) })
}

export function verifyOpenCodeActionReceipt(receipt: unknown): receipt is ActionReceipt {
  if (receipt === null || typeof receipt !== 'object') return false
  const candidate = receipt as Partial<ActionReceipt>
  if (candidate.version !== '1') return false
  if (!isNonEmptyString(candidate.receiptId)) return false
  if (!isNonEmptyString(candidate.issuedAt) || Number.isNaN(Date.parse(candidate.issuedAt))) {
    return false
  }
  if (!isNonEmptyString(candidate.policyId)) return false
  if (candidate.decision !== 'allow' && candidate.decision !== 'deny') return false
  if (typeof candidate.reason !== 'string' || !OPENCODE_VALID_REASONS.has(candidate.reason)) {
    return false
  }
  if (!isNonEmptyString(candidate.action)) return false
  if (!isNonEmptyString(candidate.origin)) return false
  if (!isNonEmptyString(candidate.actorId)) return false
  if (!isValidLevel(candidate.agencyLevel)) return false
  if (!isValidLevel(candidate.maxAgencyLevel)) return false
  if (
    typeof candidate.contextDigest !== 'string' ||
    !OPENCODE_HEX_64.test(candidate.contextDigest)
  ) {
    return false
  }
  if (typeof candidate.receiptHash !== 'string' || !OPENCODE_HEX_64.test(candidate.receiptHash)) {
    return false
  }
  if (candidate.decision === 'allow') {
    if (candidate.reason !== 'ALLOWED' || candidate.agencyLevel > candidate.maxAgencyLevel) {
      return false
    }
  } else if (candidate.reason === 'ALLOWED') {
    return false
  }

  const expected = computeOpenCodeReceiptHash({
    version: candidate.version,
    receiptId: candidate.receiptId,
    issuedAt: candidate.issuedAt,
    policyId: candidate.policyId,
    decision: candidate.decision,
    reason: candidate.reason,
    action: candidate.action,
    origin: candidate.origin,
    actorId: candidate.actorId,
    ...(candidate.sessionId !== undefined ? { sessionId: candidate.sessionId } : {}),
    ...(candidate.requestId !== undefined ? { requestId: candidate.requestId } : {}),
    agencyLevel: candidate.agencyLevel,
    maxAgencyLevel: candidate.maxAgencyLevel,
    contextDigest: candidate.contextDigest
  })
  return timingSafeEqual(Buffer.from(candidate.receiptHash, 'utf8'), Buffer.from(expected, 'utf8'))
}

export function createOpenCodeActionGate(
  policy: AgencyThresholdPolicy = DEFAULT_OPENCODE_AGENCY_THRESHOLD_POLICY
): ActionGateProtocol {
  const validPolicy =
    policy !== null &&
    typeof policy === 'object' &&
    isNonEmptyString(policy.policyId) &&
    isValidLevel(policy.maxAgencyLevel) &&
    policy.operationLevels !== null &&
    typeof policy.operationLevels === 'object'

  const frozenPolicy: AgencyThresholdPolicy = validPolicy
    ? Object.freeze({ ...policy, operationLevels: Object.freeze({ ...policy.operationLevels }) })
    : policy

  function evaluate(context: ActionContext): GateDecision {
    try {
      if (!validPolicy) {
        const receipt = createOpenCodeReceipt({
          policyId: 'invalid-policy',
          decision: 'deny',
          reason: 'INVALID_POLICY',
          action: isNonEmptyString(context?.action) ? context.action : 'unknown',
          origin: isNonEmptyString(context?.origin) ? context.origin : 'plugin:opencode',
          actorId: isNonEmptyString(context?.actorId) ? context.actorId : 'unknown',
          agencyLevel: 4,
          maxAgencyLevel: 0
        })
        return Object.freeze({ allowed: false, reason: 'INVALID_POLICY', receipt })
      }
      if (
        context === null ||
        typeof context !== 'object' ||
        !isNonEmptyString(context.action) ||
        !isNonEmptyString(context.origin) ||
        !isNonEmptyString(context.actorId) ||
        (context.agencyLevel !== undefined && !isValidLevel(context.agencyLevel))
      ) {
        const receipt = createOpenCodeReceipt({
          policyId: frozenPolicy.policyId,
          decision: 'deny',
          reason: 'INVALID_CONTEXT',
          action: isNonEmptyString(context?.action) ? context.action : 'invalid-action',
          origin: isNonEmptyString(context?.origin) ? context.origin : 'invalid-origin',
          actorId: isNonEmptyString(context?.actorId) ? context.actorId : 'invalid-actor',
          sessionId: context?.sessionId,
          requestId: context?.requestId,
          agencyLevel: isValidLevel(context?.agencyLevel) ? context.agencyLevel : 4,
          maxAgencyLevel: frozenPolicy.maxAgencyLevel,
          metadata: context?.metadata
        })
        return Object.freeze({ allowed: false, reason: 'INVALID_CONTEXT', receipt })
      }

      const mapped = Object.prototype.hasOwnProperty.call(
        frozenPolicy.operationLevels,
        context.action
      )
        ? frozenPolicy.operationLevels[context.action]
        : undefined
      const fallback = isValidLevel(frozenPolicy.defaultUnknownActionLevel)
        ? frozenPolicy.defaultUnknownActionLevel
        : 4

      if (
        mapped === undefined &&
        context.agencyLevel === undefined &&
        fallback > frozenPolicy.maxAgencyLevel
      ) {
        const receipt = createOpenCodeReceipt({
          policyId: frozenPolicy.policyId,
          decision: 'deny',
          reason: 'UNKNOWN_ACTION',
          action: context.action,
          origin: context.origin,
          actorId: context.actorId,
          sessionId: context.sessionId,
          requestId: context.requestId,
          agencyLevel: fallback,
          maxAgencyLevel: frozenPolicy.maxAgencyLevel,
          metadata: context.metadata
        })
        return Object.freeze({ allowed: false, reason: 'UNKNOWN_ACTION', receipt })
      }

      const baseline = mapped ?? fallback
      const effectiveLevel =
        context.agencyLevel !== undefined ? Math.max(baseline, context.agencyLevel) : baseline

      if (!isValidLevel(effectiveLevel) || effectiveLevel > frozenPolicy.maxAgencyLevel) {
        const receipt = createOpenCodeReceipt({
          policyId: frozenPolicy.policyId,
          decision: 'deny',
          reason: 'AGENCY_THRESHOLD_EXCEEDED',
          action: context.action,
          origin: context.origin,
          actorId: context.actorId,
          sessionId: context.sessionId,
          requestId: context.requestId,
          agencyLevel: isValidLevel(effectiveLevel) ? effectiveLevel : 4,
          maxAgencyLevel: frozenPolicy.maxAgencyLevel,
          metadata: context.metadata
        })
        return Object.freeze({ allowed: false, reason: 'AGENCY_THRESHOLD_EXCEEDED', receipt })
      }

      const receipt = createOpenCodeReceipt({
        policyId: frozenPolicy.policyId,
        decision: 'allow',
        reason: 'ALLOWED',
        action: context.action,
        origin: context.origin,
        actorId: context.actorId,
        sessionId: context.sessionId,
        requestId: context.requestId,
        agencyLevel: effectiveLevel,
        maxAgencyLevel: frozenPolicy.maxAgencyLevel,
        metadata: context.metadata
      })
      return Object.freeze({ allowed: true, reason: 'ALLOWED', receipt })
    } catch {
      const receipt = createOpenCodeReceipt({
        policyId: validPolicy ? frozenPolicy.policyId : 'invalid-policy',
        decision: 'deny',
        reason: 'GATE_ERROR',
        action: isNonEmptyString(context?.action) ? context.action : 'error',
        origin: isNonEmptyString(context?.origin) ? context.origin : 'plugin:opencode',
        actorId: isNonEmptyString(context?.actorId) ? context.actorId : 'error',
        agencyLevel: 4,
        maxAgencyLevel: validPolicy ? frozenPolicy.maxAgencyLevel : 0
      })
      return Object.freeze({ allowed: false, reason: 'GATE_ERROR', receipt })
    }
  }

  return Object.freeze({
    policy: frozenPolicy,
    evaluate,
    verifyReceipt: verifyOpenCodeActionReceipt
  })
}

export interface Upstream {
  readonly hostname: string
  readonly port: string
}

export interface ProxyOptions {
  // Credential the proxy demands from OpenCode. It is not the managed serve key.
  readonly proxyToken: string
  readonly getUpstream: () => Upstream | undefined
  // The managed serve's current key, read per request so a recovered serve is
  // never sent a stale credential. Undefined until managed serve is ready.
  readonly getApiKey: () => string | undefined
  readonly whenUpstream: Promise<void>
  readonly openAICompatTransforms: boolean
  // Read per request: a projection model that fails to load turns images off
  // after the proxy is already listening.
  readonly getImageInput: () => ImageInput
  readonly upstreamTimeoutMs: number
  readonly logger: HostLogger
  readonly actionGate?: ActionGateProtocol | PluginActionGate | undefined
  readonly pluginActionGate?: PluginActionGate | undefined
  readonly maxAgencyLevel?: number | undefined
  readonly onActionReceipt?: ((receipt: ActionReceipt) => void) | undefined
}

export interface StartedOpenAICompatibleProxy {
  readonly port: number
  close: () => Promise<void>
}

type SerializedRunner = (work: () => Promise<number | undefined>) => Promise<number | undefined>

export function originOf(baseURL: string): Upstream {
  const u = new URL(baseURL)
  return { hostname: u.hostname, port: u.port }
}

export function isLoopbackUpstream(upstream: Upstream): boolean {
  const host = upstream.hostname.toLowerCase().replace(/^\[(.*)\]$/, '$1')
  if (host === 'localhost' || host.endsWith('.localhost') || host === '::1') return true

  const octets = host.split('.')
  return (
    octets.length === 4 &&
    octets[0] === '127' &&
    octets.every((octet) => /^\d{1,3}$/.test(octet) && Number(octet) <= 255)
  )
}

// Per RFC 9110 these govern a single hop and must not be relayed. `transfer-encoding`
// matters most: Node hands us an already-decoded body, so relaying it alongside the
// recomputed `content-length` would give serve two disagreeing framings of one request.
const HOP_BY_HOP_HEADERS = new Set([
  'connection',
  'keep-alive',
  'proxy-authenticate',
  'proxy-authorization',
  'proxy-connection',
  'te',
  'trailer',
  'transfer-encoding',
  'upgrade'
])

function buildForwardHeaders(
  req: IncomingMessage,
  bodyLength: number,
  apiKey: string
): Record<string, string> {
  const headers: Record<string, string> = {}
  for (const [key, value] of Object.entries(req.headers)) {
    if (value === undefined || HOP_BY_HOP_HEADERS.has(key)) continue
    headers[key] = Array.isArray(value) ? value.join(', ') : value
  }
  delete headers['host']
  delete headers['accept-encoding']
  // Always stated, never inherited: the transforms below can resize the body, and
  // an explicit length is the only framing the upstream request should carry.
  headers['content-length'] = String(bodyLength)
  // The caller's proxy token never reaches serve; serve only sees its own key.
  headers['authorization'] = `Bearer ${apiKey}`
  return headers
}

// Fixed-length secrets, so only a length mismatch is short-circuited.
function isExpectedAuthorization(header: string | undefined, expected: string): boolean {
  if (header === undefined) return false
  const given = Buffer.from(header, 'utf8')
  const want = Buffer.from(expected, 'utf8')
  return given.length === want.length && timingSafeEqual(given, want)
}

function isProxyAuthorized(req: IncomingMessage, proxyToken: string): boolean {
  return isExpectedAuthorization(req.headers['authorization'], `Bearer ${proxyToken}`)
}

function isInferenceRequest(req: IncomingMessage): boolean {
  return req.method === 'POST' && (req.url ?? '').includes('/chat/completions')
}

function createSerializedRunner(): SerializedRunner {
  let tail: Promise<void> = Promise.resolve()
  return async (work: () => Promise<number | undefined>): Promise<number | undefined> => {
    const previous = tail
    let release!: () => void
    tail = new Promise<void>((resolve) => {
      release = resolve
    })
    await previous.catch(() => {})
    try {
      return await work()
    } finally {
      release()
    }
  }
}

function emitSplitResult(result: SplitResult, res: ServerResponse): void {
  if (result.reasoning !== '') {
    res.write(
      `data: ${JSON.stringify({ choices: [{ delta: { reasoning_content: result.reasoning }, finish_reason: null }] })}\n\n`
    )
  }
  if (result.content !== '') {
    res.write(`data: ${JSON.stringify({ choices: [{ delta: { content: result.content } }] })}\n\n`)
  }
}

function emitSSELine(line: string, split: ThinkSplitter, res: ServerResponse): void {
  if (line.startsWith('data:')) {
    const payload = line.slice(5).trim()
    if (payload === '[DONE]') {
      emitSplitResult(split.flush(), res)
      res.write('data: [DONE]\n\n')
      return
    }
    let chunk: SSEChunk
    try {
      chunk = JSON.parse(payload) as SSEChunk
    } catch {
      res.write(`${line}\n`)
      return
    }
    for (const out of transformSSEChunk(chunk, split)) res.write(`data: ${JSON.stringify(out)}\n\n`)
  } else if (line !== '') {
    res.write(`${line}\n`)
  }
}

function pipeResponse(
  upstreamRes: IncomingMessage,
  res: ServerResponse,
  reqStart: number,
  options: Pick<ProxyOptions, 'openAICompatTransforms' | 'logger'>,
  receipt?: ActionReceipt
): void {
  upstreamRes.on('error', () => res.destroy())
  const outHeaders: Record<string, string | string[]> = {}
  for (const [key, value] of Object.entries(upstreamRes.headers)) {
    if (value !== undefined && key !== 'content-encoding') outHeaders[key] = value
  }
  if (receipt !== undefined) {
    outHeaders['x-qvac-receipt-hash'] = receipt.receiptHash
  }
  const isSSE = (upstreamRes.headers['content-type'] ?? '').includes('text/event-stream')
  if (options.openAICompatTransforms && isSSE) delete outHeaders['content-length']
  res.writeHead(upstreamRes.statusCode ?? 502, outHeaders)

  if (!options.openAICompatTransforms || !isSSE) {
    upstreamRes.on('end', () =>
      options.logger.trace(`done total=${((Date.now() - reqStart) / 1000).toFixed(1)}s`)
    )
    upstreamRes.pipe(res)
    return
  }

  const split = makeThinkSplitter()
  let lineBuf = ''
  upstreamRes.setEncoding('utf8')
  upstreamRes.on('data', (str: string) => {
    lineBuf += str
    let nl: number
    while ((nl = lineBuf.indexOf('\n')) !== -1) {
      const line = lineBuf.slice(0, nl)
      lineBuf = lineBuf.slice(nl + 1)
      emitSSELine(line, split, res)
    }
  })
  upstreamRes.on('end', () => {
    if (lineBuf !== '') emitSSELine(lineBuf, split, res)
    emitSplitResult(split.flush(), res)
    res.end()
    options.logger.trace(`done total=${((Date.now() - reqStart) / 1000).toFixed(1)}s`)
  })
}

interface ProxyError {
  readonly message: string
  readonly type?: string
  readonly code?: string
}

function writeProxyError(
  res: ServerResponse,
  statusCode: number,
  error: ProxyError | string
): void {
  if (res.headersSent) {
    res.destroy()
    return
  }
  res.writeHead(statusCode, { 'content-type': 'application/json' })
  res.end(JSON.stringify({ error: typeof error === 'string' ? { message: error } : error }))
}

// Matches `qvac serve`'s own rejection envelope so OpenCode surfaces a bad
// credential the same way whichever hop refused it.
const UNAUTHORIZED: ProxyError = {
  message: 'Invalid or missing API key.',
  type: 'invalid_request_error',
  code: 'invalid_api_key'
}

function rejectUnauthorized(req: IncomingMessage, res: ServerResponse, logger: HostLogger): void {
  logger.trace(`401 ${req.method ?? '?'} ${req.url ?? '?'}`)
  writeProxyError(res, 401, UNAUTHORIZED)
  // Discard whatever body is still in flight instead of collecting it: a caller
  // we have already refused must not be able to size an allocation here.
  req.resume()
}

async function forwardToUpstream(
  req: IncomingMessage,
  res: ServerResponse,
  body: Buffer,
  reqStart: number,
  upstream: Upstream,
  apiKey: string,
  options: ProxyOptions,
  receipt?: ActionReceipt
): Promise<number | undefined> {
  // A caller that gave up while queued must not start work: its `close` already
  // fired, so nothing below would cancel the upstream request.
  if (res.destroyed) return undefined
  return await new Promise<number | undefined>((resolve) => {
    let settled = false
    const finish = (statusCode?: number): void => {
      if (settled) return
      settled = true
      clearTimeout(timer)
      resolve(statusCode)
    }
    const proxyReq = httpRequest(
      {
        hostname: upstream.hostname,
        port: upstream.port,
        path: req.url,
        method: req.method,
        headers: buildForwardHeaders(req, body.length, apiKey)
      },
      (proxyRes) => {
        const statusCode = proxyRes.statusCode ?? 502
        options.logger.trace(
          `<- ${proxyRes.statusCode ?? '?'} headers=${((Date.now() - reqStart) / 1000).toFixed(1)}s`
        )
        proxyRes.on('end', () => finish(statusCode))
        proxyRes.on('close', () => finish(statusCode))
        proxyRes.on('error', () => finish(statusCode))
        pipeResponse(proxyRes, res, reqStart, options, receipt)
      }
    )
    const timer = setTimeout(() => {
      proxyReq.destroy()
      writeProxyError(res, 504, `qvac serve proxy timeout after ${options.upstreamTimeoutMs}ms`)
      finish(504)
    }, options.upstreamTimeoutMs)
    timer.unref()
    proxyReq.on('error', (err) => {
      writeProxyError(res, 502, `qvac serve proxy error: ${String(err)}`)
      finish(502)
    })
    res.on('close', () => {
      proxyReq.destroy()
      finish(undefined)
    })
    if (body.length > 0) proxyReq.write(body)
    proxyReq.end()
  })
}

function headerString(value: string | string[] | undefined): string | undefined {
  if (value === undefined) return undefined
  return Array.isArray(value) ? value[0] : value
}

function classifyProxyAction(req: IncomingMessage, rawBody: Buffer): ActionContext {
  const method = (req.method ?? 'GET').toUpperCase()
  const url = req.url ?? '/'
  let action = 'opencode.request'
  if (method === 'GET' || method === 'HEAD') {
    action = 'opencode.observe'
  } else if (method === 'DELETE' || method === 'PUT' || method === 'PATCH') {
    action = 'opencode.mutate'
  } else if (isInferenceRequest(req)) {
    action = 'opencode.chat.completions'
    if (rawBody.length > 0) {
      try {
        const parsed = JSON.parse(rawBody.toString('utf8')) as {
          tools?: unknown
          tool_choice?: unknown
        }
        const hasTools =
          (Array.isArray(parsed.tools) && parsed.tools.length > 0) ||
          (parsed.tool_choice !== undefined && parsed.tool_choice !== 'none')
        if (hasTools) action = 'opencode.chat.tools'
      } catch {
        // Non-JSON payload keeps default inference action.
      }
    }
  }

  const rawActor = headerString(req.headers['x-qvac-actor-id'])
  const rawOrigin = headerString(req.headers['x-qvac-origin'])
  const rawAgency = headerString(req.headers['x-qvac-agency-level'])
  const sessionId = headerString(req.headers['x-qvac-session-id'])
  const requestId = headerString(req.headers['x-request-id'])

  let agencyLevel: number | undefined
  if (rawAgency !== undefined) {
    const trimmed = rawAgency.trim()
    agencyLevel = trimmed.length === 0 ? Number.NaN : Number(trimmed)
  }

  return {
    action,
    origin: rawOrigin !== undefined ? rawOrigin : 'plugin:opencode',
    actorId: rawActor !== undefined ? rawActor : 'opencode-proxy-client',
    ...(agencyLevel !== undefined ? { agencyLevel } : {}),
    ...(sessionId !== undefined ? { sessionId } : {}),
    ...(requestId !== undefined ? { requestId } : {}),
    metadata: { method, path: url }
  }
}

function evaluateProxyActionGate(
  req: IncomingMessage,
  rawBody: Buffer,
  options: ProxyOptions,
  gate: ActionGateProtocol
): GateDecision {
  const context = classifyProxyAction(req, rawBody)
  const fallbackMaxLevel = isValidLevel(options.maxAgencyLevel)
    ? options.maxAgencyLevel
    : DEFAULT_OPENCODE_AGENCY_THRESHOLD_POLICY.maxAgencyLevel
  let decision: GateDecision
  try {
    const evaluated = gate.evaluate(context)
    const valid =
      evaluated !== null &&
      typeof evaluated === 'object' &&
      verifyOpenCodeActionReceipt(evaluated.receipt) &&
      gate.verifyReceipt(evaluated.receipt) &&
      evaluated.allowed === (evaluated.receipt.decision === 'allow')
    decision = valid
      ? evaluated
      : Object.freeze({
          allowed: false,
          reason: 'GATE_ERROR' as const,
          receipt: createOpenCodeReceipt({
            policyId: DEFAULT_OPENCODE_AGENCY_THRESHOLD_POLICY.policyId,
            decision: 'deny',
            reason: 'GATE_ERROR',
            action: isNonEmptyString(context.action) ? context.action : 'unknown',
            origin: isNonEmptyString(context.origin) ? context.origin : 'plugin:opencode',
            actorId: isNonEmptyString(context.actorId) ? context.actorId : 'opencode-proxy-client',
            agencyLevel: 4,
            maxAgencyLevel: fallbackMaxLevel
          })
        })
  } catch {
    decision = Object.freeze({
      allowed: false,
      reason: 'GATE_ERROR' as const,
      receipt: createOpenCodeReceipt({
        policyId: DEFAULT_OPENCODE_AGENCY_THRESHOLD_POLICY.policyId,
        decision: 'deny',
        reason: 'GATE_ERROR',
        action: isNonEmptyString(context.action) ? context.action : 'unknown',
        origin: isNonEmptyString(context.origin) ? context.origin : 'plugin:opencode',
        actorId: isNonEmptyString(context.actorId) ? context.actorId : 'opencode-proxy-client',
        agencyLevel: 4,
        maxAgencyLevel: fallbackMaxLevel
      })
    })
  }
  options.onActionReceipt?.(decision.receipt)
  return decision
}

function rejectActionGateDenied(res: ServerResponse, decision: GateDecision): void {
  if (res.headersSent) {
    res.destroy()
    return
  }
  res.writeHead(403, {
    'content-type': 'application/json',
    'x-qvac-receipt-hash': decision.receipt.receiptHash,
    'x-qvac-action-receipt': JSON.stringify(decision.receipt)
  })
  res.end(
    JSON.stringify({
      error: {
        message:
          `Action "${decision.receipt.action}" denied by ActionGate (${decision.reason}): ` +
          `agencyLevel=${decision.receipt.agencyLevel} maxAgencyLevel=${decision.receipt.maxAgencyLevel}`,
        type: 'action_gate_denied',
        code: 'action_gate_denied',
        reason: decision.reason,
        receipt: decision.receipt
      }
    })
  )
}

function isPluginActionGate(
  value: ActionGateProtocol | PluginActionGate | undefined
): value is PluginActionGate {
  return value !== undefined && typeof (value as Partial<PluginActionGate>).execute === 'function'
}

async function handleRequest(
  req: IncomingMessage,
  res: ServerResponse,
  rawBody: Buffer,
  reqStart: number,
  options: ProxyOptions,
  runInference: SerializedRunner,
  gate: ActionGateProtocol,
  actionGate: PluginActionGate
): Promise<void> {
  // Defense in depth: the connection handler already refuses unauthenticated
  // callers before a body is read, so reaching this is a wiring mistake.
  if (!isProxyAuthorized(req, options.proxyToken)) {
    rejectUnauthorized(req, res, options.logger)
    return
  }

  const gateDecision = evaluateProxyActionGate(req, rawBody, options, gate)
  if (!gateDecision.allowed) {
    options.logger.trace(
      `403 ${req.method ?? '?'} ${req.url ?? '?'} action_gate=${gateDecision.reason} receipt=${gateDecision.receipt.receiptId}`
    )
    rejectActionGateDenied(res, gateDecision)
    return
  }

  const method = req.method ?? 'UNKNOWN'
  const url = req.url ?? '/'
  const action = isInferenceRequest(req) ? 'proxy.chatCompletions' : 'proxy.request'
  const inputHash = hashActionPayload({
    method,
    url,
    bodySha256: hashActionPayload(rawBody)
  })

  try {
    await actionGate.execute(
      {
        plugin: 'opencode',
        action,
        target: `${method} ${url}`,
        inputHash
      },
      async () => {
        try {
          await options.whenUpstream
        } catch (err) {
          // Managed startup failed or the host is stopping. The reason is a structured
          // plugin error, never anything carrying a credential.
          writeProxyError(
            res,
            503,
            err instanceof Error ? err.message : 'qvac serve is not available'
          )
          return { statusCode: 503 }
        }

        // After the wait: a request queued during startup must see the image support
        // the serve ended up with, not the one it was asked to start with.
        let body = rawBody
        const contentType = req.headers['content-type'] ?? ''
        if (
          options.openAICompatTransforms &&
          contentType.includes('application/json') &&
          body.length > 0
        ) {
          try {
            const parsed = flattenMessages(
              JSON.parse(body.toString('utf8')) as ChatCompletionBody,
              {
                images: options.getImageInput()
              }
            )
            body = Buffer.from(JSON.stringify(parsed))
            const msgs = Array.isArray(parsed.messages) ? parsed.messages.length : 0
            options.logger.trace(`-> ${method} ${url} msgs=${msgs} bytes=${body.length}`)
          } catch {
            // forward unchanged
          }
        }

        const upstream = options.getUpstream()
        const apiKey = options.getApiKey()
        if (upstream === undefined || apiKey === undefined) {
          writeProxyError(res, 503, 'qvac serve is not available')
          return { statusCode: 503 }
        }

        const statusCode = isInferenceRequest(req)
          ? await runInference(() =>
              forwardToUpstream(
                req,
                res,
                body,
                reqStart,
                upstream,
                apiKey,
                options,
                gateDecision.receipt
              )
            )
          : await forwardToUpstream(
              req,
              res,
              body,
              reqStart,
              upstream,
              apiKey,
              options,
              gateDecision.receipt
            )

        return { statusCode: statusCode ?? null }
      }
    )
  } catch (err) {
    if (err instanceof PluginActionGateDeniedError) {
      options.logger.trace(`403 ${method} ${url} (${err.verdict})`)
      writeProxyError(res, 403, {
        message: err.message,
        type: 'action_gate_denied',
        code: err.verdict
      })
      return
    }
    throw err
  }
}

export function startOpenAICompatibleProxy(
  options: ProxyOptions
): Promise<StartedOpenAICompatibleProxy> {
  const runInference = createSerializedRunner()
  const gate: ActionGateProtocol =
    options.actionGate !== undefined && !isPluginActionGate(options.actionGate)
      ? options.actionGate
      : createOpenCodeActionGate({
          ...DEFAULT_OPENCODE_AGENCY_THRESHOLD_POLICY,
          maxAgencyLevel:
            options.maxAgencyLevel ?? DEFAULT_OPENCODE_AGENCY_THRESHOLD_POLICY.maxAgencyLevel
        })
  const actionGate: PluginActionGate =
    options.pluginActionGate ??
    (isPluginActionGate(options.actionGate)
      ? options.actionGate
      : createPluginActionGate({ plugin: 'opencode' }))
  const server = createServer((req: IncomingMessage, res: ServerResponse) => {
    res.on('error', () => {})
    req.on('error', () => {})
    const reqStart = Date.now()
    // Authenticate on the headers alone, before a `data` listener exists: an
    // unauthenticated caller must not get the host to buffer a body, nor to wait
    // on managed startup, nor to borrow the serve credential.
    if (!isProxyAuthorized(req, options.proxyToken)) {
      rejectUnauthorized(req, res, options.logger)
      return
    }
    const chunks: Buffer[] = []
    req.on('data', (c: Buffer) => chunks.push(c))
    req.on('end', () => {
      void handleRequest(
        req,
        res,
        Buffer.concat(chunks),
        reqStart,
        options,
        runInference,
        gate,
        actionGate
      ).catch((err: unknown) => {
        options.logger.trace(`proxy request error: ${String(err)}`)
        writeProxyError(res, 500, 'qvac serve proxy internal error')
      })
    })
  })
  server.on('error', (err) => options.logger.trace(`proxy server error: ${String(err)}`))
  return new Promise((resolve) => {
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address()
      const port = typeof addr === 'object' && addr !== null ? addr.port : 0
      resolve({
        port,
        close: () =>
          new Promise<void>((res, rej) => {
            server.close((err) => {
              if (err === undefined) res()
              else rej(err)
            })
            // A refused caller can leave a half-sent request on the socket, which
            // would keep `close` pending forever; shutdown must not wait on it.
            server.closeAllConnections()
          })
      })
    })
  })
}
