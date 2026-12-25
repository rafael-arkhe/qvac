import { timingSafeEqual } from 'node:crypto'
import {
  createServer,
  request as httpRequest,
  type IncomingMessage,
  type ServerResponse
} from 'node:http'

import {
  createActionGate,
  enforceActionGate,
  verifyActionReceipt,
  type ActionContext,
  type ActionGate,
  type ActionGateOptions,
  type ActionGateProtocol,
  type ActionGateReason,
  type ActionReceipt,
  type AgencyThresholdPolicy,
  type GateDecision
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

export type {
  ActionContext,
  ActionGate,
  ActionGateOptions,
  ActionGateProtocol,
  ActionGateReason,
  ActionReceipt,
  AgencyThresholdPolicy,
  GateDecision
}

export interface ProxyToolBlockedPayload {
  readonly error: {
    readonly message: string
    readonly type: 'action_gate_denied'
    readonly code: 'action_gate_denied'
    readonly reason: ActionGateReason
    readonly toolName: string
    readonly receipt: ActionReceipt
  }
}

export const DEFAULT_OPENCODE_AGENCY_THRESHOLD_POLICY: AgencyThresholdPolicy = Object.freeze({
  policyId: 'qvac.opencode.action-gate.v1',
  maxAgencyLevel: 2,
  operationLevels: Object.freeze({
    'opencode.observe': 0,
    'opencode.chat.completions': 1,
    'opencode.request': 1,
    'opencode.host.startManagedServe': 1,
    'opencode.chat.tools': 2,
    'opencode.chat.tool_call': 2,
    'opencode.plugin.invoke': 2,
    'opencode.host.startManagedServe.tools': 2,
    'opencode.mutate': 3
  }),
  defaultUnknownActionLevel: 4,
  requireValidContext: true
})

export const verifyOpenCodeActionReceipt = verifyActionReceipt

export function createOpenCodeActionGate(
  policy: AgencyThresholdPolicy = DEFAULT_OPENCODE_AGENCY_THRESHOLD_POLICY,
  options?: ActionGateOptions
): ActionGate {
  return createActionGate(policy, options)
}

export interface Upstream {
  readonly hostname: string
  readonly port: string
}

export const DEFAULT_MAX_REQUEST_BODY_BYTES = 16 * 1024 * 1024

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
  readonly maxRequestBodyBytes?: number | undefined
  readonly logger: HostLogger
  readonly actionGate?: ActionGateProtocol | undefined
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

const PAYLOAD_TOO_LARGE: ProxyError = {
  message: 'Request body exceeds maximum allowed size.',
  type: 'invalid_request_error',
  code: 'payload_too_large'
}

function rejectUnauthorized(req: IncomingMessage, res: ServerResponse, logger: HostLogger): void {
  logger.trace(`401 ${req.method ?? '?'} ${req.url ?? '?'}`)
  writeProxyError(res, 401, UNAUTHORIZED)
  // Discard whatever body is still in flight instead of collecting it: a caller
  // we have already refused must not be able to size an allocation here.
  req.resume()
}

function resolveMaxRequestBodyBytes(maxRequestBodyBytes: number | undefined): number {
  if (maxRequestBodyBytes === undefined) return DEFAULT_MAX_REQUEST_BODY_BYTES
  if (!Number.isSafeInteger(maxRequestBodyBytes) || maxRequestBodyBytes <= 0) {
    throw new RangeError('maxRequestBodyBytes must be a positive safe integer')
  }
  return maxRequestBodyBytes
}

function parseContentLength(header: string | undefined): number | undefined {
  if (header === undefined) return undefined
  const trimmed = header.trim()
  if (!/^\d+$/.test(trimmed)) return undefined
  const parsed = Number(trimmed)
  return Number.isSafeInteger(parsed) ? parsed : undefined
}

function rejectPayloadTooLarge(
  req: IncomingMessage,
  res: ServerResponse,
  logger: HostLogger
): void {
  logger.trace(`413 ${req.method ?? '?'} ${req.url ?? '?'}`)
  req.pause()
  if (res.headersSent) {
    res.destroy()
    req.destroy()
    return
  }
  res.writeHead(413, {
    'content-type': 'application/json',
    connection: 'close'
  })
  res.end(JSON.stringify({ error: PAYLOAD_TOO_LARGE }), () => {
    req.destroy()
  })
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
  return enforceActionGate(gate, context, options.onActionReceipt)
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

async function handleRequest(
  req: IncomingMessage,
  res: ServerResponse,
  rawBody: Buffer,
  reqStart: number,
  options: ProxyOptions,
  runInference: SerializedRunner,
  gate: ActionGateProtocol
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

  try {
    await options.whenUpstream
  } catch (err) {
    // Managed startup failed or the host is stopping. The reason is a structured
    // plugin error, never anything carrying a credential.
    writeProxyError(res, 503, err instanceof Error ? err.message : 'qvac serve is not available')
    return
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
      const parsed = flattenMessages(JSON.parse(body.toString('utf8')) as ChatCompletionBody, {
        images: options.getImageInput()
      })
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
    return
  }

  if (isInferenceRequest(req)) {
    await runInference(() =>
      forwardToUpstream(req, res, body, reqStart, upstream, apiKey, options, gateDecision.receipt)
    )
  } else {
    await forwardToUpstream(
      req,
      res,
      body,
      reqStart,
      upstream,
      apiKey,
      options,
      gateDecision.receipt
    )
  }
}

export function startOpenAICompatibleProxy(
  options: ProxyOptions
): Promise<StartedOpenAICompatibleProxy> {
  const maxRequestBodyBytes = resolveMaxRequestBodyBytes(options.maxRequestBodyBytes)
  const runInference = createSerializedRunner()
  const gate: ActionGateProtocol =
    options.actionGate ??
    createOpenCodeActionGate({
      ...DEFAULT_OPENCODE_AGENCY_THRESHOLD_POLICY,
      maxAgencyLevel:
        options.maxAgencyLevel ?? DEFAULT_OPENCODE_AGENCY_THRESHOLD_POLICY.maxAgencyLevel
    })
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
    const declaredLength = parseContentLength(req.headers['content-length'])
    if (declaredLength !== undefined && declaredLength > maxRequestBodyBytes) {
      rejectPayloadTooLarge(req, res, options.logger)
      return
    }
    const chunks: Buffer[] = []
    let totalBytes = 0
    let exceeded = false
    req.on('data', (c: Buffer) => {
      if (exceeded) return
      totalBytes += c.length
      if (totalBytes > maxRequestBodyBytes) {
        exceeded = true
        chunks.length = 0
        rejectPayloadTooLarge(req, res, options.logger)
        return
      }
      chunks.push(c)
    })
    req.on('end', () => {
      if (exceeded) return
      void handleRequest(
        req,
        res,
        Buffer.concat(chunks, totalBytes),
        reqStart,
        options,
        runInference,
        gate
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
