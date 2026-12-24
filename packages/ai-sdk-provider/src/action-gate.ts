// Canonical fail-closed ActionGate, explicit AgencyThresholdPolicy, and
// verifiable ActionReceipt contract shared across QVAC plugins.
// The canonical JSON + SHA-256 receipt format is byte-for-byte compatible
// with `verifyActionReceipt` in `@qvac/inference/action-gate`.

import { createHash, timingSafeEqual } from 'node:crypto'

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

export type ActionReceiptSink = (receipt: ActionReceipt) => void

export interface ActionGateProtocol {
  readonly policy: AgencyThresholdPolicy
  evaluate(context: ActionContext): GateDecision
  verifyReceipt(receipt: ActionReceipt): boolean
}

export interface ActionGateExecutionResult<T> {
  readonly result: T
  readonly receipt: ActionReceipt
}

export interface ActionGate extends ActionGateProtocol {
  execute<T>(
    context: ActionContext,
    invoke: () => Promise<T> | T
  ): Promise<ActionGateExecutionResult<T>>
  getReceipts(): readonly ActionReceipt[]
}

export interface ActionGateOptions {
  readonly onReceipt?: ActionReceiptSink | undefined
}

const HEX_64 = /^[0-9a-f]{64}$/
let receiptCounter = 0

function normalizeForCanonicalJson(value: unknown): unknown {
  if (value === null || typeof value !== 'object') return value
  if (Array.isArray(value)) return value.map((item) => normalizeForCanonicalJson(item))
  const record = value as Record<string, unknown>
  const sorted: Record<string, unknown> = {}
  for (const key of Object.keys(record).sort()) {
    const entry = record[key]
    if (entry !== undefined) sorted[key] = normalizeForCanonicalJson(entry)
  }
  return sorted
}

export function canonicalStringify(value: unknown): string {
  return JSON.stringify(normalizeForCanonicalJson(value))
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

  receiptCounter += 1
  const base: Omit<ActionReceipt, 'receiptHash'> = {
    version: '1',
    receiptId: `rcpt_${Date.now().toString(36)}_${receiptCounter.toString(36)}_${contextDigest.slice(0, 12)}`,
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
    if (candidate.reason !== 'ALLOWED' || candidate.agencyLevel > candidate.maxAgencyLevel) {
      return false
    }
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

  return timingSafeEqual(
    Buffer.from(candidate.receiptHash, 'utf8'),
    Buffer.from(expectedHash, 'utf8')
  )
}

export class ActionGateDeniedError extends Error {
  readonly code = 'ACTION_GATE_DENIED'
  readonly decision: GateDecision
  readonly receipt: ActionReceipt
  readonly reason: ActionGateReason
  readonly policyId: string

  constructor(decision: GateDecision, message?: string) {
    const defaultMessage =
      `FAIL_CLOSED: Action "${decision.receipt.action}" denied by ActionGate (${decision.reason}): ` +
      `agencyLevel=${decision.receipt.agencyLevel} maxAgencyLevel=${decision.receipt.maxAgencyLevel} ` +
      `receipt=${decision.receipt.receiptId}`
    super(message ?? defaultMessage)
    this.name = 'ActionGateDeniedError'
    this.decision = decision
    this.receipt = decision.receipt
    this.reason = decision.reason
    this.policyId = decision.receipt.policyId
  }
}

export function enforceActionGate(
  gate: ActionGateProtocol,
  context: ActionContext,
  onReceipt?: ActionReceiptSink
): GateDecision {
  const fallbackPolicyId = isValidPolicy(gate?.policy) ? gate.policy.policyId : 'invalid-policy'
  const fallbackMaxLevel = isValidPolicy(gate?.policy) ? gate.policy.maxAgencyLevel : 0

  let decision: GateDecision
  try {
    const evaluated = gate.evaluate(context)
    const valid =
      evaluated !== null &&
      typeof evaluated === 'object' &&
      verifyActionReceipt(evaluated.receipt) &&
      gate.verifyReceipt(evaluated.receipt) &&
      evaluated.allowed === (evaluated.receipt.decision === 'allow')
    decision = valid
      ? evaluated
      : Object.freeze({
          allowed: false,
          reason: 'GATE_ERROR' as const,
          receipt: createActionReceipt({
            policyId: fallbackPolicyId,
            decision: 'deny',
            reason: 'GATE_ERROR',
            action: isNonEmptyString(context?.action) ? context.action : 'unknown',
            origin: isNonEmptyString(context?.origin) ? context.origin : 'unknown',
            actorId: isNonEmptyString(context?.actorId) ? context.actorId : 'unknown',
            agencyLevel: AGENCY_LEVEL.PRIVILEGED,
            maxAgencyLevel: fallbackMaxLevel
          })
        })
  } catch {
    decision = Object.freeze({
      allowed: false,
      reason: 'GATE_ERROR' as const,
      receipt: createActionReceipt({
        policyId: fallbackPolicyId,
        decision: 'deny',
        reason: 'GATE_ERROR',
        action: isNonEmptyString(context?.action) ? context.action : 'unknown',
        origin: isNonEmptyString(context?.origin) ? context.origin : 'unknown',
        actorId: isNonEmptyString(context?.actorId) ? context.actorId : 'unknown',
        agencyLevel: AGENCY_LEVEL.PRIVILEGED,
        maxAgencyLevel: fallbackMaxLevel
      })
    })
  }

  onReceipt?.(decision.receipt)
  return decision
}

export async function executeWithActionGate<T>(
  gate: ActionGateProtocol,
  context: ActionContext,
  invoke: () => Promise<T> | T,
  onReceipt?: ActionReceiptSink
): Promise<ActionGateExecutionResult<T>> {
  const decision = enforceActionGate(gate, context, onReceipt)
  if (!decision.allowed) {
    throw new ActionGateDeniedError(decision)
  }
  const result = await invoke()
  return { result, receipt: decision.receipt }
}

export function createActionGate(
  policy: AgencyThresholdPolicy,
  options: ActionGateOptions = {}
): ActionGate {
  const validPolicy = isValidPolicy(policy)
  const frozenPolicy: AgencyThresholdPolicy = validPolicy
    ? Object.freeze({ ...policy, operationLevels: Object.freeze({ ...policy.operationLevels }) })
    : policy

  const receipts: ActionReceipt[] = []

  function record(receipt: ActionReceipt): void {
    receipts.push(receipt)
    options.onReceipt?.(receipt)
  }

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
      policyId: validPolicy ? frozenPolicy.policyId : 'invalid-policy',
      decision: 'deny',
      reason,
      ...fields
    })
    record(receipt)
    return Object.freeze({ allowed: false, reason, receipt })
  }

  function evaluate(context: ActionContext): GateDecision {
    try {
      if (!validPolicy) {
        return deny('INVALID_POLICY', {
          action: isNonEmptyString(context?.action) ? context.action : 'unknown',
          origin: isNonEmptyString(context?.origin) ? context.origin : 'unknown',
          actorId: isNonEmptyString(context?.actorId) ? context.actorId : 'unknown',
          agencyLevel: AGENCY_LEVEL.PRIVILEGED,
          maxAgencyLevel: 0
        })
      }

      if (
        context === null ||
        typeof context !== 'object' ||
        !isNonEmptyString(context.action) ||
        !isNonEmptyString(context.origin) ||
        !isNonEmptyString(context.actorId) ||
        (context.agencyLevel !== undefined && !isValidLevel(context.agencyLevel))
      ) {
        return deny('INVALID_CONTEXT', {
          action: isNonEmptyString(context?.action) ? context.action : 'invalid-action',
          origin: isNonEmptyString(context?.origin) ? context.origin : 'invalid-origin',
          actorId: isNonEmptyString(context?.actorId) ? context.actorId : 'invalid-actor',
          sessionId: context?.sessionId,
          requestId: context?.requestId,
          agencyLevel: isValidLevel(context?.agencyLevel)
            ? context.agencyLevel
            : AGENCY_LEVEL.PRIVILEGED,
          maxAgencyLevel: frozenPolicy.maxAgencyLevel,
          metadata: context?.metadata
        })
      }

      const mapped = Object.prototype.hasOwnProperty.call(
        frozenPolicy.operationLevels,
        context.action
      )
        ? frozenPolicy.operationLevels[context.action]
        : undefined
      const fallback = isValidLevel(frozenPolicy.defaultUnknownActionLevel)
        ? frozenPolicy.defaultUnknownActionLevel
        : AGENCY_LEVEL.PRIVILEGED

      if (
        mapped === undefined &&
        context.agencyLevel === undefined &&
        fallback > frozenPolicy.maxAgencyLevel
      ) {
        return deny('UNKNOWN_ACTION', {
          action: context.action,
          origin: context.origin,
          actorId: context.actorId,
          sessionId: context.sessionId,
          requestId: context.requestId,
          agencyLevel: fallback,
          maxAgencyLevel: frozenPolicy.maxAgencyLevel,
          metadata: context.metadata
        })
      }

      const baseline = mapped ?? fallback
      const effectiveLevel =
        context.agencyLevel !== undefined ? Math.max(baseline, context.agencyLevel) : baseline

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
      record(receipt)
      return Object.freeze({ allowed: true, reason: 'ALLOWED', receipt })
    } catch {
      return deny('GATE_ERROR', {
        action: isNonEmptyString(context?.action) ? context.action : 'error',
        origin: isNonEmptyString(context?.origin) ? context.origin : 'error',
        actorId: isNonEmptyString(context?.actorId) ? context.actorId : 'error',
        agencyLevel: AGENCY_LEVEL.PRIVILEGED,
        maxAgencyLevel: validPolicy ? frozenPolicy.maxAgencyLevel : 0
      })
    }
  }

  const gate: ActionGate = Object.freeze({
    policy: frozenPolicy,
    evaluate,
    verifyReceipt: verifyActionReceipt,
    execute: <T>(context: ActionContext, invoke: () => Promise<T> | T) =>
      executeWithActionGate(gate, context, invoke),
    getReceipts: () => [...receipts]
  })

  return gate
}
