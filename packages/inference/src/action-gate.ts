// Fail-closed ActionGate protocol, explicit AgencyThreshold policy, and
// verifiable ActionReceipt contract for inference dispatch and adapters.

import { sha256 } from '@noble/hashes/sha2.js'

/**
 * Discrete agency levels ordered by blast radius:
 * - `0`: observe (read-only metadata, readiness, health)
 * - `1`: infer (model execution, embeddings, transcription, translation)
 * - `2`: act (tool-calling, agentic orchestration, RPC server control)
 * - `3`: mutate (cache/storage deletion, suspension, token mutation)
 * - `4`: privileged (reserved above default threshold; blocked unless explicitly raised)
 */
export type AgencyLevel = 0 | 1 | 2 | 3 | 4

export const AGENCY_LEVEL = {
  OBSERVE: 0,
  INFER: 1,
  ACT: 2,
  MUTATE: 3,
  PRIVILEGED: 4
} as const satisfies Record<string, AgencyLevel>

export type ActionGateReason =
  | 'ALLOWED'
  | 'AGENCY_THRESHOLD_EXCEEDED'
  | 'INVALID_CONTEXT'
  | 'INVALID_POLICY'
  | 'UNKNOWN_ACTION'
  | 'GATE_ERROR'

const VALID_REASONS: ReadonlySet<string> = new Set<ActionGateReason>([
  'ALLOWED',
  'AGENCY_THRESHOLD_EXCEEDED',
  'INVALID_CONTEXT',
  'INVALID_POLICY',
  'UNKNOWN_ACTION',
  'GATE_ERROR'
])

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

export interface OrchestrateActionGateOptions {
  readonly actionGate?: ActionGateProtocol | undefined
  readonly onActionReceipt?: ((receipt: ActionReceipt) => void) | undefined
  readonly actorId?: string | undefined
  readonly origin?: string | undefined
}

export const DEFAULT_OPERATION_AGENCY_LEVELS: Readonly<Record<string, number>> = Object.freeze({
  // Level 0: observe (read-only)
  heartbeat: AGENCY_LEVEL.OBSERVE,
  state: AGENCY_LEVEL.OBSERVE,
  getReadiness: AGENCY_LEVEL.OBSERVE,
  watchReadiness: AGENCY_LEVEL.OBSERVE,
  getRuntimeCapabilities: AGENCY_LEVEL.OBSERVE,
  getSystemResources: AGENCY_LEVEL.OBSERVE,
  getModelInfo: AGENCY_LEVEL.OBSERVE,
  getLoadedModelInfo: AGENCY_LEVEL.OBSERVE,
  getSessionUsage: AGENCY_LEVEL.OBSERVE,
  modelRegistryList: AGENCY_LEVEL.OBSERVE,
  modelRegistrySearch: AGENCY_LEVEL.OBSERVE,
  modelRegistryGetModel: AGENCY_LEVEL.OBSERVE,
  assessModelFit: AGENCY_LEVEL.OBSERVE,
  calcTokens: AGENCY_LEVEL.OBSERVE,
  discoverRpcServers: AGENCY_LEVEL.OBSERVE,
  loggingStream: AGENCY_LEVEL.OBSERVE,

  // Level 1: infer (model lifecycle, inference, embeddings, media)
  loadModel: AGENCY_LEVEL.INFER,
  unloadModel: AGENCY_LEVEL.INFER,
  downloadAsset: AGENCY_LEVEL.INFER,
  openSession: AGENCY_LEVEL.INFER,
  closeSession: AGENCY_LEVEL.INFER,
  mintSessionToken: AGENCY_LEVEL.INFER,
  cancel: AGENCY_LEVEL.INFER,
  vectorIndex: AGENCY_LEVEL.INFER,
  embed: AGENCY_LEVEL.INFER,
  embedBatch: AGENCY_LEVEL.INFER,
  decide: AGENCY_LEVEL.INFER,
  rerank: AGENCY_LEVEL.INFER,
  estimateDisparity: AGENCY_LEVEL.INFER,
  estimateObjectPose: AGENCY_LEVEL.INFER,
  segmentImage: AGENCY_LEVEL.INFER,
  completionStream: AGENCY_LEVEL.INFER,
  batchCompletionStream: AGENCY_LEVEL.INFER,
  transcribe: AGENCY_LEVEL.INFER,
  transcribeStream: AGENCY_LEVEL.INFER,
  bciTranscribe: AGENCY_LEVEL.INFER,
  bciTranscribeStream: AGENCY_LEVEL.INFER,
  translate: AGENCY_LEVEL.INFER,
  textToSpeech: AGENCY_LEVEL.INFER,
  textToSpeechStream: AGENCY_LEVEL.INFER,
  ocrStream: AGENCY_LEVEL.INFER,
  diffusionStream: AGENCY_LEVEL.INFER,
  audioGenStream: AGENCY_LEVEL.INFER,
  audioEditStream: AGENCY_LEVEL.INFER,
  audioUnderstand: AGENCY_LEVEL.INFER,
  videoStream: AGENCY_LEVEL.INFER,
  upscaleStream: AGENCY_LEVEL.INFER,
  worldStepStream: AGENCY_LEVEL.INFER,
  worldSceneStream: AGENCY_LEVEL.INFER,
  classify: AGENCY_LEVEL.INFER,
  vla: AGENCY_LEVEL.INFER,

  // Level 2: act (agentic orchestration, tool execution, plugin invocation, finetuning, RPC servers)
  completionOrchestrate: AGENCY_LEVEL.ACT,
  toolCallback: AGENCY_LEVEL.ACT,
  pluginInvoke: AGENCY_LEVEL.ACT,
  pluginInvokeStream: AGENCY_LEVEL.ACT,
  finetune: AGENCY_LEVEL.ACT,
  startRpcServer: AGENCY_LEVEL.ACT,
  stopRpcServer: AGENCY_LEVEL.ACT,

  // Level 3: mutate (destructive/state-changing host operations)
  deleteCache: AGENCY_LEVEL.MUTATE,
  cleanupStorage: AGENCY_LEVEL.MUTATE,
  suspend: AGENCY_LEVEL.MUTATE,
  resume: AGENCY_LEVEL.MUTATE,
  setHuggingFaceToken: AGENCY_LEVEL.MUTATE
})

export const DEFAULT_AGENCY_THRESHOLD_POLICY: AgencyThresholdPolicy = Object.freeze({
  policyId: 'qvac.action-gate.default.v1',
  maxAgencyLevel: AGENCY_LEVEL.INFER,
  operationLevels: DEFAULT_OPERATION_AGENCY_LEVELS,
  defaultUnknownActionLevel: AGENCY_LEVEL.PRIVILEGED,
  requireValidContext: true
})

const HEX_64 = /^[0-9a-f]{64}$/
let receiptCounter = 0

function bytesToHex(bytes: Uint8Array): string {
  let out = ''
  for (let i = 0; i < bytes.length; i++) {
    out += bytes[i]!.toString(16).padStart(2, '0')
  }
  return out
}

function encodeUtf8(text: string): Uint8Array {
  const bytes: number[] = []
  for (let i = 0; i < text.length; i++) {
    let codePoint = text.charCodeAt(i)
    if (codePoint >= 0xd800 && codePoint <= 0xdbff && i + 1 < text.length) {
      const low = text.charCodeAt(i + 1)
      if (low >= 0xdc00 && low <= 0xdfff) {
        codePoint = ((codePoint - 0xd800) << 10) + (low - 0xdc00) + 0x10000
        i++
      }
    }
    if (codePoint <= 0x7f) {
      bytes.push(codePoint)
    } else if (codePoint <= 0x7ff) {
      bytes.push(0xc0 | (codePoint >> 6), 0x80 | (codePoint & 0x3f))
    } else if (codePoint <= 0xffff) {
      bytes.push(
        0xe0 | (codePoint >> 12),
        0x80 | ((codePoint >> 6) & 0x3f),
        0x80 | (codePoint & 0x3f)
      )
    } else {
      bytes.push(
        0xf0 | (codePoint >> 18),
        0x80 | ((codePoint >> 12) & 0x3f),
        0x80 | ((codePoint >> 6) & 0x3f),
        0x80 | (codePoint & 0x3f)
      )
    }
  }
  return new Uint8Array(bytes)
}

function sha256Hex(payload: string): string {
  return bytesToHex(sha256(encodeUtf8(payload)))
}

function constantTimeEqualHex(a: string, b: string): boolean {
  if (a.length !== b.length) return false
  let diff = 0
  for (let i = 0; i < a.length; i++) {
    diff |= a.charCodeAt(i) ^ b.charCodeAt(i)
  }
  return diff === 0
}

function normalizeForCanonicalJson(value: unknown): unknown {
  if (value === null || typeof value !== 'object') return value
  if (Array.isArray(value)) return value.map((item) => normalizeForCanonicalJson(item))
  const record = value as Record<string, unknown>
  const sorted: Record<string, unknown> = {}
  const keys = Object.keys(record).sort()
  for (const key of keys) {
    const entry = record[key]
    if (entry !== undefined) sorted[key] = normalizeForCanonicalJson(entry)
  }
  return sorted
}

export function canonicalStringify(value: unknown): string {
  return JSON.stringify(normalizeForCanonicalJson(value))
}

function isNonEmptyString(value: unknown): value is string {
  return typeof value === 'string' && value.trim().length > 0
}

function isValidLevel(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0
}

function isValidPolicy(policy: unknown): policy is AgencyThresholdPolicy {
  if (policy === null || typeof policy !== 'object') return false
  const candidate = policy as Partial<AgencyThresholdPolicy>
  if (!isNonEmptyString(candidate.policyId)) return false
  if (!isValidLevel(candidate.maxAgencyLevel)) return false
  if (candidate.operationLevels === null || typeof candidate.operationLevels !== 'object') {
    return false
  }
  return true
}

export function computeContextDigest(context: {
  readonly action: string
  readonly origin: string
  readonly actorId: string
  readonly sessionId?: string | undefined
  readonly requestId?: string | undefined
  readonly agencyLevel: number
  readonly metadata?: Readonly<Record<string, unknown>> | undefined
}): string {
  return sha256Hex(
    canonicalStringify({
      action: context.action,
      origin: context.origin,
      actorId: context.actorId,
      sessionId: context.sessionId,
      requestId: context.requestId,
      agencyLevel: context.agencyLevel,
      metadata: context.metadata
    })
  )
}

export function computeReceiptHash(receipt: Omit<ActionReceipt, 'receiptHash'>): string {
  return sha256Hex(
    canonicalStringify({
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
}

function nextReceiptId(contextDigest: string): string {
  receiptCounter += 1
  return `rcpt_${Date.now().toString(36)}_${receiptCounter.toString(36)}_${contextDigest.slice(0, 12)}`
}

export function createActionReceipt(params: {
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
  const safeAgencyLevel = isValidLevel(params.agencyLevel)
    ? params.agencyLevel
    : AGENCY_LEVEL.PRIVILEGED
  const safeMaxAgencyLevel = isValidLevel(params.maxAgencyLevel) ? params.maxAgencyLevel : 0
  const safePolicyId = isNonEmptyString(params.policyId) ? params.policyId : 'invalid-policy'
  const safeAction = isNonEmptyString(params.action) ? params.action : 'invalid-action'
  const safeOrigin = isNonEmptyString(params.origin) ? params.origin : 'invalid-origin'
  const safeActorId = isNonEmptyString(params.actorId) ? params.actorId : 'invalid-actor'

  const contextDigest = computeContextDigest({
    action: safeAction,
    origin: safeOrigin,
    actorId: safeActorId,
    sessionId: params.sessionId,
    requestId: params.requestId,
    agencyLevel: safeAgencyLevel,
    metadata: params.metadata
  })

  const base: Omit<ActionReceipt, 'receiptHash'> = {
    version: '1',
    receiptId: nextReceiptId(contextDigest),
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

  return Object.freeze({
    ...base,
    receiptHash: computeReceiptHash(base)
  })
}

export function verifyActionReceipt(receipt: unknown): receipt is ActionReceipt {
  if (receipt === null || typeof receipt !== 'object') return false
  const candidate = receipt as Partial<ActionReceipt>
  if (candidate.version !== '1') return false
  if (!isNonEmptyString(candidate.receiptId)) return false
  if (!isNonEmptyString(candidate.issuedAt) || Number.isNaN(Date.parse(candidate.issuedAt))) {
    return false
  }
  if (!isNonEmptyString(candidate.policyId)) return false
  if (candidate.decision !== 'allow' && candidate.decision !== 'deny') return false
  if (typeof candidate.reason !== 'string' || !VALID_REASONS.has(candidate.reason)) return false
  if (!isNonEmptyString(candidate.action)) return false
  if (!isNonEmptyString(candidate.origin)) return false
  if (!isNonEmptyString(candidate.actorId)) return false
  if (!isValidLevel(candidate.agencyLevel)) return false
  if (!isValidLevel(candidate.maxAgencyLevel)) return false
  if (typeof candidate.contextDigest !== 'string' || !HEX_64.test(candidate.contextDigest)) {
    return false
  }
  if (typeof candidate.receiptHash !== 'string' || !HEX_64.test(candidate.receiptHash)) {
    return false
  }
  if (candidate.decision === 'allow') {
    if (candidate.reason !== 'ALLOWED') return false
    if (candidate.agencyLevel > candidate.maxAgencyLevel) return false
  } else if (candidate.reason === 'ALLOWED') {
    return false
  }

  const expectedHash = computeReceiptHash({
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

  return constantTimeEqualHex(candidate.receiptHash, expectedHash)
}

export class ActionGateDeniedError extends Error {
  readonly code = 'ACTION_GATE_DENIED'
  readonly decision: GateDecision
  readonly receipt: ActionReceipt

  constructor(decision: GateDecision, message?: string) {
    const defaultMessage =
      `Action "${decision.receipt.action}" denied by ActionGate (${decision.reason}): ` +
      `agencyLevel=${decision.receipt.agencyLevel} maxAgencyLevel=${decision.receipt.maxAgencyLevel} ` +
      `receipt=${decision.receipt.receiptId}`
    super(message ?? defaultMessage)
    this.name = 'ActionGateDeniedError'
    this.decision = decision
    this.receipt = decision.receipt
  }
}

export function createActionGate(
  policy: AgencyThresholdPolicy = DEFAULT_AGENCY_THRESHOLD_POLICY
): ActionGateProtocol {
  const frozenPolicy: AgencyThresholdPolicy = isValidPolicy(policy)
    ? Object.freeze({
        ...policy,
        operationLevels: Object.freeze({ ...policy.operationLevels })
      })
    : policy

  function deny(
    reason: ActionGateReason,
    fields: {
      readonly action: string
      readonly origin: string
      readonly actorId: string
      readonly sessionId?: string | undefined
      readonly requestId?: string | undefined
      readonly agencyLevel: number
      readonly maxAgencyLevel: number
      readonly metadata?: Readonly<Record<string, unknown>> | undefined
    }
  ): GateDecision {
    const receipt = createActionReceipt({
      policyId: isValidPolicy(frozenPolicy) ? frozenPolicy.policyId : 'invalid-policy',
      decision: 'deny',
      reason,
      ...fields
    })
    return Object.freeze({ allowed: false, reason, receipt })
  }

  function evaluate(context: ActionContext): GateDecision {
    try {
      if (!isValidPolicy(frozenPolicy)) {
        return deny('INVALID_POLICY', {
          action: isNonEmptyString(context?.action) ? context.action : 'unknown',
          origin: isNonEmptyString(context?.origin) ? context.origin : 'unknown',
          actorId: isNonEmptyString(context?.actorId) ? context.actorId : 'unknown',
          agencyLevel: AGENCY_LEVEL.PRIVILEGED,
          maxAgencyLevel: 0
        })
      }

      if (context === null || typeof context !== 'object') {
        return deny('INVALID_CONTEXT', {
          action: 'missing',
          origin: 'missing',
          actorId: 'missing',
          agencyLevel: AGENCY_LEVEL.PRIVILEGED,
          maxAgencyLevel: frozenPolicy.maxAgencyLevel
        })
      }

      const validContext =
        isNonEmptyString(context.action) &&
        isNonEmptyString(context.origin) &&
        isNonEmptyString(context.actorId) &&
        (context.agencyLevel === undefined || isValidLevel(context.agencyLevel))

      if (!validContext) {
        return deny('INVALID_CONTEXT', {
          action: isNonEmptyString(context.action) ? context.action : 'invalid-action',
          origin: isNonEmptyString(context.origin) ? context.origin : 'invalid-origin',
          actorId: isNonEmptyString(context.actorId) ? context.actorId : 'invalid-actor',
          sessionId: context.sessionId,
          requestId: context.requestId,
          agencyLevel: isValidLevel(context.agencyLevel)
            ? context.agencyLevel
            : AGENCY_LEVEL.PRIVILEGED,
          maxAgencyLevel: frozenPolicy.maxAgencyLevel,
          metadata: context.metadata
        })
      }

      const mappedLevel = Object.prototype.hasOwnProperty.call(
        frozenPolicy.operationLevels,
        context.action
      )
        ? frozenPolicy.operationLevels[context.action]
        : undefined

      if (mappedLevel === undefined && context.agencyLevel === undefined) {
        const fallback = frozenPolicy.defaultUnknownActionLevel
        const unknownLevel = isValidLevel(fallback) ? fallback : AGENCY_LEVEL.PRIVILEGED
        if (unknownLevel > frozenPolicy.maxAgencyLevel) {
          return deny('UNKNOWN_ACTION', {
            action: context.action,
            origin: context.origin,
            actorId: context.actorId,
            sessionId: context.sessionId,
            requestId: context.requestId,
            agencyLevel: unknownLevel,
            maxAgencyLevel: frozenPolicy.maxAgencyLevel,
            metadata: context.metadata
          })
        }
      }

      const baselineLevel =
        mappedLevel !== undefined
          ? mappedLevel
          : isValidLevel(frozenPolicy.defaultUnknownActionLevel)
            ? frozenPolicy.defaultUnknownActionLevel
            : AGENCY_LEVEL.PRIVILEGED

      // Fail-closed: an explicit caller-provided agencyLevel can raise the required
      // level, never lower an operation below its policy baseline.
      const effectiveLevel =
        context.agencyLevel !== undefined
          ? Math.max(baselineLevel, context.agencyLevel)
          : baselineLevel

      if (!isValidLevel(effectiveLevel) || effectiveLevel > frozenPolicy.maxAgencyLevel) {
        return deny('AGENCY_THRESHOLD_EXCEEDED', {
          action: context.action,
          origin: context.origin,
          actorId: context.actorId,
          sessionId: context.sessionId,
          requestId: context.requestId,
          agencyLevel: isValidLevel(effectiveLevel) ? effectiveLevel : AGENCY_LEVEL.PRIVILEGED,
          maxAgencyLevel: frozenPolicy.maxAgencyLevel,
          metadata: context.metadata
        })
      }

      const receipt = createActionReceipt({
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
      return deny('GATE_ERROR', {
        action: isNonEmptyString(context?.action) ? context.action : 'error',
        origin: isNonEmptyString(context?.origin) ? context.origin : 'error',
        actorId: isNonEmptyString(context?.actorId) ? context.actorId : 'error',
        agencyLevel: AGENCY_LEVEL.PRIVILEGED,
        maxAgencyLevel: isValidPolicy(frozenPolicy) ? frozenPolicy.maxAgencyLevel : 0
      })
    }
  }

  return Object.freeze({
    policy: frozenPolicy,
    evaluate,
    verifyReceipt: verifyActionReceipt
  })
}

const MAX_RECEIPT_HISTORY = 256
const defaultActionGate: ActionGateProtocol = createActionGate(DEFAULT_AGENCY_THRESHOLD_POLICY)
let activeActionGate: ActionGateProtocol = defaultActionGate
const actionReceipts: ActionReceipt[] = []

export function recordActionReceipt(
  receipt: ActionReceipt,
  onActionReceipt?: (receipt: ActionReceipt) => void
): void {
  actionReceipts.push(receipt)
  if (actionReceipts.length > MAX_RECEIPT_HISTORY) {
    actionReceipts.splice(0, actionReceipts.length - MAX_RECEIPT_HISTORY)
  }
  onActionReceipt?.(receipt)
}

export function getActionGate(): ActionGateProtocol {
  return activeActionGate
}

export function setActionGate(gate: ActionGateProtocol): void {
  if (
    gate === null ||
    typeof gate !== 'object' ||
    typeof gate.evaluate !== 'function' ||
    typeof gate.verifyReceipt !== 'function'
  ) {
    throw new TypeError('ActionGate must implement ActionGateProtocol')
  }
  activeActionGate = gate
}

export function resetActionGate(): void {
  activeActionGate = defaultActionGate
}

export function getLastActionReceipt(): ActionReceipt | undefined {
  return actionReceipts[actionReceipts.length - 1]
}

export function getActionReceipts(): readonly ActionReceipt[] {
  return [...actionReceipts]
}

export function clearActionReceipts(): void {
  actionReceipts.length = 0
}

function failClosedGateDecision(
  context: ActionContext,
  policyId: string,
  maxAgencyLevel: number,
  defaultOrigin: string
): GateDecision {
  const receipt = createActionReceipt({
    policyId,
    decision: 'deny',
    reason: 'GATE_ERROR',
    action: typeof context.action === 'string' && context.action ? context.action : 'unknown',
    origin: typeof context.origin === 'string' && context.origin ? context.origin : defaultOrigin,
    actorId: typeof context.actorId === 'string' && context.actorId ? context.actorId : 'unknown',
    sessionId: context.sessionId,
    requestId: context.requestId,
    agencyLevel:
      typeof context.agencyLevel === 'number' &&
      Number.isFinite(context.agencyLevel) &&
      context.agencyLevel >= 0
        ? context.agencyLevel
        : AGENCY_LEVEL.PRIVILEGED,
    maxAgencyLevel,
    metadata: context.metadata
  })
  return Object.freeze({ allowed: false, reason: 'GATE_ERROR', receipt })
}

export function enforceActionGate(
  gate: ActionGateProtocol,
  context: ActionContext,
  options?: {
    readonly onActionReceipt?: ((receipt: ActionReceipt) => void) | undefined
    readonly defaultOrigin?: string | undefined
  }
): ActionReceipt {
  const defaultOrigin = options?.defaultOrigin ?? 'qvac:action-gate'
  const fallbackPolicyId =
    typeof gate?.policy?.policyId === 'string' && gate.policy.policyId
      ? gate.policy.policyId
      : DEFAULT_AGENCY_THRESHOLD_POLICY.policyId
  const fallbackMaxLevel =
    typeof gate?.policy?.maxAgencyLevel === 'number' &&
    Number.isFinite(gate.policy.maxAgencyLevel) &&
    gate.policy.maxAgencyLevel >= 0
      ? gate.policy.maxAgencyLevel
      : 0

  let decision: GateDecision
  try {
    if (
      gate === null ||
      typeof gate !== 'object' ||
      typeof gate.evaluate !== 'function' ||
      typeof gate.verifyReceipt !== 'function'
    ) {
      decision = failClosedGateDecision(context, fallbackPolicyId, fallbackMaxLevel, defaultOrigin)
    } else {
      const evaluated = gate.evaluate(context)
      const receiptValid =
        evaluated !== null &&
        typeof evaluated === 'object' &&
        verifyActionReceipt(evaluated.receipt) &&
        gate.verifyReceipt(evaluated.receipt) &&
        evaluated.allowed === (evaluated.receipt.decision === 'allow') &&
        (!evaluated.allowed || evaluated.receipt.action === context.action)
      decision = receiptValid
        ? evaluated
        : failClosedGateDecision(context, fallbackPolicyId, fallbackMaxLevel, defaultOrigin)
    }
  } catch {
    decision = failClosedGateDecision(context, fallbackPolicyId, fallbackMaxLevel, defaultOrigin)
  }

  recordActionReceipt(decision.receipt, options?.onActionReceipt)
  if (!decision.allowed) {
    throw new ActionGateDeniedError(decision)
  }
  return decision.receipt
}
