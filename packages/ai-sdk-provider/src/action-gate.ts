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
