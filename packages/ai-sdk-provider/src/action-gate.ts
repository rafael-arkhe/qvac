import { createHash, randomUUID } from 'node:crypto'

export type PluginId = 'openclaw' | 'opencode'

export type ActionGateVerdict = 'ALLOWED' | 'REJECTED_POLICY' | 'REJECTED_INDETERMINATE'

export type ActionGateOutcome = 'ok' | 'error' | 'blocked'

export interface PluginActionRequest {
  readonly plugin: PluginId
  readonly action: string
  readonly target?: string | undefined
  readonly inputHash: string
  readonly metadata?: Readonly<Record<string, unknown>> | undefined
}

export interface PluginActionDecision {
  readonly verdict: ActionGateVerdict
  readonly reason?: string | undefined
  readonly policyId?: string | undefined
}

export interface PluginActionReceipt {
  readonly receiptVersion: '1'
  readonly receiptId: string
  readonly plugin: PluginId
  readonly action: string
  readonly target?: string | undefined
  readonly verdict: ActionGateVerdict
  readonly outcome: ActionGateOutcome
  readonly inputHash: string
  readonly outputHash?: string | undefined
  readonly policyId?: string | undefined
  readonly reason?: string | undefined
  readonly timestamp: string
  readonly durationMs: number
  readonly receiptHash: string
}

export type PluginActionReceiptSink = (receipt: PluginActionReceipt) => void

export type PluginActionEvaluator = (
  request: PluginActionRequest
) => PluginActionDecision | Promise<PluginActionDecision>

export interface PluginActionGateOptions {
  readonly plugin: PluginId
  readonly evaluate?: PluginActionEvaluator | undefined
  readonly onReceipt?: PluginActionReceiptSink | undefined
  readonly now?: (() => number) | undefined
}

export interface PluginActionExecutionResult<T> {
  readonly result: T
  readonly receipt: PluginActionReceipt
}

export interface PluginActionGate {
  readonly plugin: PluginId
  evaluate(request: PluginActionRequest): Promise<PluginActionDecision>
  execute<T>(
    request: PluginActionRequest,
    invoke: () => Promise<T> | T
  ): Promise<PluginActionExecutionResult<T>>
  getReceipts(): readonly PluginActionReceipt[]
}

const VALID_VERDICTS: ReadonlySet<string> = new Set<ActionGateVerdict>([
  'ALLOWED',
  'REJECTED_POLICY',
  'REJECTED_INDETERMINATE'
])

export class PluginActionGateDeniedError extends Error {
  readonly verdict: Exclude<ActionGateVerdict, 'ALLOWED'>
  readonly receipt: PluginActionReceipt
  readonly policyId: string | undefined
  readonly reason: string | undefined

  constructor(receipt: PluginActionReceipt) {
    const verdict = receipt.verdict === 'ALLOWED' ? 'REJECTED_INDETERMINATE' : receipt.verdict
    const detail = receipt.reason ? `: ${receipt.reason}` : ''
    super(
      `FAIL_CLOSED: ActionGate denied ${receipt.plugin}/${receipt.action} (${verdict})${detail}`
    )
    this.name = 'PluginActionGateDeniedError'
    this.verdict = verdict
    this.receipt = receipt
    this.policyId = receipt.policyId
    this.reason = receipt.reason
  }
}

function canonicalize(value: unknown, seen: WeakSet<object>): unknown {
  if (value === null || value === undefined) return null
  if (typeof value === 'boolean' || typeof value === 'number' || typeof value === 'string') {
    return value
  }
  if (typeof value === 'bigint') return value.toString()
  if (Buffer.isBuffer(value)) {
    return { __type: 'Buffer', base64: value.toString('base64') }
  }
  if (value instanceof Uint8Array) {
    return { __type: 'Uint8Array', base64: Buffer.from(value).toString('base64') }
  }
  if (value instanceof Date) return value.toISOString()
  if (typeof value !== 'object') return String(value)
  if (seen.has(value)) return '[Circular]'
  seen.add(value)
  if (Array.isArray(value)) {
    return value.map((item) => canonicalize(item, seen))
  }
  const sorted: Record<string, unknown> = {}
  const record = value as Record<string, unknown>
  for (const key of Object.keys(record).sort()) {
    const entry = record[key]
    if (entry !== undefined) sorted[key] = canonicalize(entry, seen)
  }
  return sorted
}

export function hashActionPayload(payload: unknown): string {
  const hash = createHash('sha256')
  if (Buffer.isBuffer(payload) || payload instanceof Uint8Array) {
    hash.update(payload)
    return hash.digest('hex')
  }
  const encoded = JSON.stringify(canonicalize(payload, new WeakSet())) ?? 'null'
  hash.update(encoded, 'utf8')
  return hash.digest('hex')
}

export type PluginActionReceiptBody = Omit<PluginActionReceipt, 'receiptHash'>

export function computePluginActionReceiptHash(receipt: PluginActionReceiptBody): string {
  return hashActionPayload({
    receiptVersion: receipt.receiptVersion,
    receiptId: receipt.receiptId,
    plugin: receipt.plugin,
    action: receipt.action,
    target: receipt.target ?? null,
    verdict: receipt.verdict,
    outcome: receipt.outcome,
    inputHash: receipt.inputHash,
    outputHash: receipt.outputHash ?? null,
    policyId: receipt.policyId ?? null,
    reason: receipt.reason ?? null,
    timestamp: receipt.timestamp,
    durationMs: receipt.durationMs
  })
}

function formatErrorMessage(err: unknown): string {
  if (err instanceof Error) return err.message
  return String(err)
}

function buildReceipt(body: PluginActionReceiptBody): PluginActionReceipt {
  return {
    ...body,
    receiptHash: computePluginActionReceiptHash(body)
  }
}

export function createPluginActionGate(options: PluginActionGateOptions): PluginActionGate {
  const now = options.now ?? Date.now
  const receipts: PluginActionReceipt[] = []

  function record(receipt: PluginActionReceipt): void {
    receipts.push(receipt)
    options.onReceipt?.(receipt)
  }

  async function evaluate(request: PluginActionRequest): Promise<PluginActionDecision> {
    if (request.plugin !== options.plugin) {
      return {
        verdict: 'REJECTED_POLICY',
        policyId: 'plugin-boundary',
        reason: `FAIL_CLOSED: plugin mismatch (expected ${options.plugin}, got ${request.plugin})`
      }
    }
    if (options.evaluate === undefined) {
      return { verdict: 'ALLOWED', policyId: 'default-allow' }
    }
    try {
      const decision = await options.evaluate(request)
      if (
        decision === null ||
        typeof decision !== 'object' ||
        typeof decision.verdict !== 'string' ||
        !VALID_VERDICTS.has(decision.verdict)
      ) {
        return {
          verdict: 'REJECTED_INDETERMINATE',
          policyId: 'fail-closed',
          reason: 'FAIL_CLOSED: evaluator returned an invalid decision'
        }
      }
      return decision
    } catch (err) {
      return {
        verdict: 'REJECTED_INDETERMINATE',
        policyId: 'fail-closed',
        reason: `FAIL_CLOSED: evaluator error (${formatErrorMessage(err)})`
      }
    }
  }

  async function execute<T>(
    request: PluginActionRequest,
    invoke: () => Promise<T> | T
  ): Promise<PluginActionExecutionResult<T>> {
    const startedAt = now()
    const receiptId = randomUUID()
    const decision = await evaluate(request)

    if (decision.verdict !== 'ALLOWED') {
      const finishedAt = now()
      const receipt = buildReceipt({
        receiptVersion: '1',
        receiptId,
        plugin: request.plugin,
        action: request.action,
        ...(request.target !== undefined ? { target: request.target } : {}),
        verdict: decision.verdict,
        outcome: 'blocked',
        inputHash: request.inputHash,
        ...(decision.policyId !== undefined ? { policyId: decision.policyId } : {}),
        ...(decision.reason !== undefined ? { reason: decision.reason } : {}),
        timestamp: new Date(finishedAt).toISOString(),
        durationMs: Math.max(0, finishedAt - startedAt)
      })
      record(receipt)
      throw new PluginActionGateDeniedError(receipt)
    }

    try {
      const result = await invoke()
      const finishedAt = now()
      const receipt = buildReceipt({
        receiptVersion: '1',
        receiptId,
        plugin: request.plugin,
        action: request.action,
        ...(request.target !== undefined ? { target: request.target } : {}),
        verdict: 'ALLOWED',
        outcome: 'ok',
        inputHash: request.inputHash,
        outputHash: hashActionPayload(result),
        ...(decision.policyId !== undefined ? { policyId: decision.policyId } : {}),
        ...(decision.reason !== undefined ? { reason: decision.reason } : {}),
        timestamp: new Date(finishedAt).toISOString(),
        durationMs: Math.max(0, finishedAt - startedAt)
      })
      record(receipt)
      return { result, receipt }
    } catch (err) {
      const finishedAt = now()
      const receipt = buildReceipt({
        receiptVersion: '1',
        receiptId,
        plugin: request.plugin,
        action: request.action,
        ...(request.target !== undefined ? { target: request.target } : {}),
        verdict: 'ALLOWED',
        outcome: 'error',
        inputHash: request.inputHash,
        ...(decision.policyId !== undefined ? { policyId: decision.policyId } : {}),
        reason: formatErrorMessage(err),
        timestamp: new Date(finishedAt).toISOString(),
        durationMs: Math.max(0, finishedAt - startedAt)
      })
      record(receipt)
      throw err
    }
  }

  return {
    plugin: options.plugin,
    evaluate,
    execute,
    getReceipts: () => [...receipts]
  }
}
