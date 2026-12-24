// Fail-closed ActionGate protocol, explicit AgencyThreshold policy, and
// verifiable ActionReceipt contract for inference dispatch and adapters.

/**
 * Discrete agency levels ordered by blast radius:
 * - `0`: observe (read-only metadata, readiness, health)
 * - `1`: infer (model execution, embeddings, transcription, translation)
 * - `2`: act (tool-calling, agentic orchestration, RPC server control)
 * - `3`: mutate (cache/storage deletion, suspension, token mutation)
 * - `4`: privileged (reserved above default threshold; blocked unless explicitly raised)
 */
export type AgencyLevel = 0 | 1 | 2 | 3 | 4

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
