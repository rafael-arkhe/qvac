import { createHash, randomBytes, timingSafeEqual } from 'node:crypto'
import {
  chmodSync,
  closeSync,
  existsSync,
  lstatSync,
  mkdirSync,
  openSync,
  readFileSync,
  writeFileSync
} from 'node:fs'
import { homedir } from 'node:os'
import { dirname, join, resolve } from 'node:path'

import {
  createPluginActionGate,
  hashActionPayload,
  type PluginActionGate
} from '@qvac/ai-sdk-provider/action-gate'
import {
  qvacCatalog as sharedQvacCatalog,
  resolveModelConstant as resolveSharedModelConstant,
  type QvacCatalogEntry
} from '@qvac/ai-sdk-provider/models'
import type { OpenClawConfig } from 'openclaw/plugin-sdk/plugin-entry'

import { ONBOARD_COMMAND_HINT, ensureQvacServe, loadApiKey } from './local-service.js'

// openclaw 2026.8.1 dropped `plugin-sdk/config-types` from its exports map and
// stopped shipping declarations for `plugin-sdk/provider-model-shared`, so the
// two provider-config types are no longer importable by name. Derive them from
// `OpenClawConfig` instead -- it is exported, typed, and already the entry this
// plugin imports `definePluginEntry` from. Deriving rather than re-declaring
// keeps these in step with upstream's real shape, and survives the next
// internal reshuffle of where the types happen to live.
type ModelProviderConfig = NonNullable<NonNullable<OpenClawConfig['models']>['providers']>[string]
type SecretProviderConfig = NonNullable<NonNullable<OpenClawConfig['secrets']>['providers']>[string]

export interface ResolvedOptions {
  readonly model: string
  readonly host: string
  readonly port: number
  readonly apiKeyFile: string
  readonly qvacCommand: string
  readonly cwd: string | undefined
  readonly ctxSize: number
  readonly reasoningBudget: number
  readonly tools: boolean
  readonly readyTimeoutMs: number
  readonly timeoutSeconds: number
  readonly maxAgencyLevel: number
}

export type RawOptions = Partial<Record<keyof ResolvedOptions | 'apiKey', unknown>>

export interface OpenClawCost {
  readonly input: number
  readonly output: number
  readonly cacheRead: number
  readonly cacheWrite: number
}

export interface OpenClawModel {
  readonly id: string
  readonly name: string
  readonly reasoning: boolean
  readonly input: Array<'text' | 'image'>
  readonly cost: OpenClawCost
  readonly contextWindow: number
  readonly maxTokens: number
  readonly compat: {
    readonly requiresStringContent: true
    readonly supportsPromptCacheKey: true
  }
}

export interface OpenClawProvider {
  readonly baseUrl: string
  readonly apiKey: QvacApiKeyRef
  readonly api: 'openai-completions'
  readonly timeoutSeconds: number
  readonly models: OpenClawModel[]
}

export type OpenClawConfigLike = OpenClawConfig

type OpenClawModelsMode = 'merge' | 'replace'

export interface QvacProviderAuthResult {
  readonly profiles: []
  readonly configPatch: {
    readonly agents: {
      readonly defaults: {
        readonly models: Record<string, {}>
      }
    }
    readonly models: {
      readonly mode: OpenClawModelsMode
      readonly providers: Record<string, ModelProviderConfig>
    }
    readonly secrets: {
      readonly providers: Record<string, SecretProviderConfig>
    }
  }
  readonly defaultModel: string
  readonly notes: string[]
}

export interface OpenClawCatalogRow {
  readonly kind: 'text'
  readonly provider: 'qvac'
  readonly model: string
  readonly label: string
  readonly source: 'static'
}

export interface QvacServeModel {
  readonly model: string
  readonly preload: boolean
  readonly default?: true
  readonly config: {
    readonly ctxSize: number
    readonly reasoningBudget: number
    readonly tools: boolean
  }
}

export interface QvacApiKeyRef {
  readonly source: 'file'
  readonly provider: 'qvac_key_file'
  readonly id: 'value'
}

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

export interface OpenClawRuntimeAuthGateOptions {
  readonly actionContext?: Partial<ActionContext> | undefined
  readonly actionGate?: ActionGateProtocol | undefined
  readonly pluginActionGate?: PluginActionGate | undefined
  readonly onActionReceipt?: ((receipt: ActionReceipt) => void) | undefined
}

export interface QvacPreparedRuntimeAuth {
  readonly apiKey: string
  readonly baseUrl: string
  readonly actionReceipt: ActionReceipt
}

export const DEFAULT_OPENCLAW_AGENCY_THRESHOLD_POLICY: AgencyThresholdPolicy = Object.freeze({
  policyId: 'qvac.openclaw.action-gate.v1',
  maxAgencyLevel: 2,
  operationLevels: Object.freeze({
    'openclaw.prepareRuntimeAuth': 1,
    'openclaw.prepareRuntimeAuth.tools': 2,
    'openclaw.ensureQvacServe': 1,
    'openclaw.ensureQvacServe.tools': 2
  }),
  defaultUnknownActionLevel: 4,
  requireValidContext: true
})

const OPENCLAW_VALID_REASONS: ReadonlySet<string> = new Set<ActionGateReason>([
  'ALLOWED',
  'AGENCY_THRESHOLD_EXCEEDED',
  'INVALID_CONTEXT',
  'INVALID_POLICY',
  'UNKNOWN_ACTION',
  'GATE_ERROR'
])
const OPENCLAW_HEX_64 = /^[0-9a-f]{64}$/
let openClawReceiptCounter = 0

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

function computeOpenClawReceiptHash(receipt: Omit<ActionReceipt, 'receiptHash'>): string {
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

function createOpenClawReceipt(params: {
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
  openClawReceiptCounter += 1
  const base: Omit<ActionReceipt, 'receiptHash'> = {
    version: '1',
    receiptId: `rcpt_${Date.now().toString(36)}_${openClawReceiptCounter.toString(36)}_${contextDigest.slice(0, 12)}`,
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
  return Object.freeze({ ...base, receiptHash: computeOpenClawReceiptHash(base) })
}

export function verifyOpenClawActionReceipt(receipt: unknown): receipt is ActionReceipt {
  if (receipt === null || typeof receipt !== 'object') return false
  const candidate = receipt as Partial<ActionReceipt>
  if (candidate.version !== '1') return false
  if (!isNonEmptyString(candidate.receiptId)) return false
  if (!isNonEmptyString(candidate.issuedAt) || Number.isNaN(Date.parse(candidate.issuedAt))) {
    return false
  }
  if (!isNonEmptyString(candidate.policyId)) return false
  if (candidate.decision !== 'allow' && candidate.decision !== 'deny') return false
  if (typeof candidate.reason !== 'string' || !OPENCLAW_VALID_REASONS.has(candidate.reason)) {
    return false
  }
  if (!isNonEmptyString(candidate.action)) return false
  if (!isNonEmptyString(candidate.origin)) return false
  if (!isNonEmptyString(candidate.actorId)) return false
  if (!isValidLevel(candidate.agencyLevel)) return false
  if (!isValidLevel(candidate.maxAgencyLevel)) return false
  if (
    typeof candidate.contextDigest !== 'string' ||
    !OPENCLAW_HEX_64.test(candidate.contextDigest)
  ) {
    return false
  }
  if (typeof candidate.receiptHash !== 'string' || !OPENCLAW_HEX_64.test(candidate.receiptHash)) {
    return false
  }
  if (candidate.decision === 'allow') {
    if (candidate.reason !== 'ALLOWED' || candidate.agencyLevel > candidate.maxAgencyLevel) {
      return false
    }
  } else if (candidate.reason === 'ALLOWED') {
    return false
  }

  const expected = computeOpenClawReceiptHash({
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

export class OpenClawActionGateError extends Error {
  readonly code = 'ACTION_GATE_DENIED'
  readonly decision: GateDecision
  readonly receipt: ActionReceipt

  constructor(decision: GateDecision, message?: string) {
    super(
      message ??
        `OpenClaw action "${decision.receipt.action}" denied by ActionGate (${decision.reason}): ` +
          `agencyLevel=${decision.receipt.agencyLevel} maxAgencyLevel=${decision.receipt.maxAgencyLevel} ` +
          `receipt=${decision.receipt.receiptId}`
    )
    this.name = 'OpenClawActionGateError'
    this.decision = decision
    this.receipt = decision.receipt
  }
}

export function createOpenClawActionGate(
  policy: AgencyThresholdPolicy = DEFAULT_OPENCLAW_AGENCY_THRESHOLD_POLICY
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
        const receipt = createOpenClawReceipt({
          policyId: 'invalid-policy',
          decision: 'deny',
          reason: 'INVALID_POLICY',
          action: isNonEmptyString(context?.action) ? context.action : 'unknown',
          origin: isNonEmptyString(context?.origin) ? context.origin : 'plugin:openclaw',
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
        const receipt = createOpenClawReceipt({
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
        const receipt = createOpenClawReceipt({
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
        const receipt = createOpenClawReceipt({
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

      const receipt = createOpenClawReceipt({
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
      const receipt = createOpenClawReceipt({
        policyId: validPolicy ? frozenPolicy.policyId : 'invalid-policy',
        decision: 'deny',
        reason: 'GATE_ERROR',
        action: isNonEmptyString(context?.action) ? context.action : 'error',
        origin: isNonEmptyString(context?.origin) ? context.origin : 'plugin:openclaw',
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
    verifyReceipt: verifyOpenClawActionReceipt
  })
}

export interface QvacProviderRegistration {
  readonly pluginConfig?: Record<string, unknown>
  readonly runtime?: {
    readonly state: {
      resolveStateDir(): string
    }
  }
  registerProvider(provider: {
    readonly id: string
    readonly label: string
    readonly docsPath: string
    readonly auth: Array<{
      readonly id: 'local'
      readonly label: 'Local QVAC'
      readonly hint: string
      readonly kind: 'custom'
      run(context: { readonly config: OpenClawConfigLike }): Promise<QvacProviderAuthResult>
      runNonInteractive(context: {
        readonly config: OpenClawConfigLike
      }): Promise<OpenClawConfigLike>
    }>
    prepareRuntimeAuth(context: {
      readonly config?: OpenClawConfigLike
    }): Promise<QvacPreparedRuntimeAuth>
    readonly catalog: {
      readonly order: 'simple'
      run(): Promise<{ provider: OpenClawProvider }>
    }
    readonly staticCatalog: {
      readonly order: 'simple'
      run(): Promise<{ provider: OpenClawProvider }>
    }
    readonly wizard: {
      readonly setup: {
        readonly choiceId: 'qvac'
        readonly choiceLabel: 'QVAC'
        readonly choiceHint: string
        readonly groupId: 'qvac'
        readonly groupLabel: 'QVAC'
        readonly groupHint: string
        readonly methodId: 'local'
      }
      readonly modelPicker: {
        readonly label: 'QVAC'
        readonly hint: string
        readonly methodId: 'local'
      }
    }
  }): void
  registerModelCatalogProvider?(provider: {
    readonly provider: 'qvac'
    readonly kinds: readonly ['text']
    staticCatalog(): readonly OpenClawCatalogRow[]
  }): void
}

const QVAC_SECRET_PROVIDER_ID = 'qvac_key_file'

export function resolveQvacApiKeyFile(stateDir: string): string {
  return join(stateDir, 'plugins', 'qvac', 'api-key')
}

function resolveFallbackOpenClawStateDir(
  env: NodeJS.ProcessEnv = process.env,
  home: string = homedir()
): string {
  const override = env['OPENCLAW_STATE_DIR']?.trim()
  if (override) {
    if (override === '~') return home
    if (override.startsWith('~/')) return join(home, override.slice(2))
    return resolve(override)
  }

  const current = join(home, '.openclaw')
  if (existsSync(current)) return current
  const legacy = join(home, '.clawdbot')
  return existsSync(legacy) ? legacy : current
}

// The configured URL never carries traffic: `prepareRuntimeAuth` swaps in the
// port the plugin's own serve reported. `.invalid` cannot resolve, so a request
// that skips that hook fails instead of reaching whoever holds a loopback port,
// and OpenClaw's unauthenticated local-endpoint preflight leaves it alone.
export const UNVERIFIED_BASE_URL = 'http://qvac.invalid/v1'

export const DEFAULT_OPTIONS: ResolvedOptions = {
  model: 'qwen3.5-9b',
  host: '127.0.0.1',
  port: 0,
  apiKeyFile: resolveQvacApiKeyFile(resolveFallbackOpenClawStateDir()),
  qvacCommand: 'qvac-sdk',
  cwd: undefined,
  ctxSize: 32768,
  reasoningBudget: -1,
  tools: true,
  readyTimeoutMs: 180_000,
  timeoutSeconds: 300,
  maxAgencyLevel: 2
}

const ZERO_COST: OpenClawCost = Object.freeze({ input: 0, output: 0, cacheRead: 0, cacheWrite: 0 })

const OPENCLAW_CATALOG_OVERLAY: readonly QvacCatalogEntry[] = [
  { id: 'qwen3.6-27b', constant: 'QWEN3_6_27B_MULTIMODAL_Q4_K_XL', name: 'Qwen3.6 27B' },
  { id: 'qwen3.6-35b-a3b', constant: 'QWEN3_6_35B_A3B_MULTIMODAL_Q4_K_M', name: 'Qwen3.6 35B A3B' },
  { id: 'gpt-oss-20b', constant: 'GPT_OSS_20B_INST_Q4_K_M', name: 'GPT-OSS 20B' },
  { id: 'gemma4-31b', constant: 'GEMMA4_31B_MULTIMODAL_Q4_K_M', name: 'Gemma4 31B' }
]

// The models `openclaw.plugin.json` declares. The shared catalog lists more.
const OPENCLAW_MODEL_IDS: ReadonlySet<string> = new Set([
  'qwen3.5-0.8b',
  'qwen3.5-2b',
  'qwen3.5-4b',
  'qwen3.5-9b',
  'qwen3.6-27b',
  'qwen3.6-35b-a3b',
  'gpt-oss-20b',
  'gemma4-31b'
])

function createOpenClawCatalog(): readonly QvacCatalogEntry[] {
  const entries = sharedQvacCatalog.filter((entry) => OPENCLAW_MODEL_IDS.has(entry.id))
  const seen = new Set(entries.map((entry) => entry.id))
  for (const entry of OPENCLAW_CATALOG_OVERLAY) {
    if (seen.has(entry.id)) continue
    seen.add(entry.id)
    entries.push(entry)
  }
  return entries
}

const openClawCatalog = createOpenClawCatalog()
const openClawCatalogById = new Map(openClawCatalog.map((entry) => [entry.id, entry]))
const openClawCatalogByConstant = new Map(openClawCatalog.map((entry) => [entry.constant, entry]))

function resolveOpenClawModelConstant(idOrConstant: string): string {
  return (
    openClawCatalogById.get(idOrConstant)?.constant ??
    openClawCatalogByConstant.get(idOrConstant)?.constant ??
    resolveSharedModelConstant(idOrConstant)
  )
}

export function createOpenClawModels(options: ResolvedOptions): OpenClawModel[] {
  return openClawCatalog.map((entry) => ({
    id: entry.id,
    name: entry.name,
    reasoning: true,
    input: entry.constant.includes('MULTIMODAL') ? ['text', 'image'] : ['text'],
    cost: ZERO_COST,
    contextWindow: options.ctxSize,
    maxTokens: 8192,
    // The session's prompt_cache_key names a KV cache session on qvac serve,
    // which keeps the cache across tool calls.
    compat: { requiresStringContent: true, supportsPromptCacheKey: true }
  }))
}

export const openClawModels: OpenClawModel[] = createOpenClawModels(DEFAULT_OPTIONS)

export const openClawCatalogRows: readonly OpenClawCatalogRow[] = openClawCatalog.map((entry) => ({
  kind: 'text',
  provider: 'qvac',
  model: entry.id,
  label: entry.name,
  source: 'static'
}))

function resolveOpenClawModelsMode(mode: string | undefined): OpenClawModelsMode {
  return mode === 'replace' ? 'replace' : 'merge'
}

function coerceString(option: string, value: unknown): string {
  if (typeof value !== 'string') throw new TypeError(`${option} must be a string`)
  return value
}

export function normalizeApiKey(value: unknown, option: string): string {
  const normalized = coerceString(option, value).trim()
  if (
    normalized.length < 32 ||
    normalized.length > 128 ||
    normalized.startsWith('-') ||
    !/^[A-Za-z0-9_-]+$/.test(normalized)
  ) {
    throw new TypeError(`${option} must be 32-128 base64url characters and cannot start with "-"`)
  }
  return normalized
}

// base64url includes `-`, and `normalizeApiKey` rejects a leading one so a
// stored key can never be mistaken for a CLI flag. A raw draw therefore fails
// its own validator about once in 64. Redrawing keeps every position uniform;
// rewriting the first character would bias it and shrink the keyspace.
export function generateApiKey(): string {
  for (;;) {
    const candidate = randomBytes(32).toString('base64url')
    if (!candidate.startsWith('-')) return candidate
  }
}

function isNodeError(error: unknown): error is NodeJS.ErrnoException {
  return error instanceof Error
}

function assertRegularKeyFile(keyFile: string): void {
  try {
    if (!lstatSync(keyFile).isFile()) {
      throw new TypeError(`QVAC API key path must be a regular file: ${keyFile}`)
    }
  } catch (error) {
    if (isNodeError(error) && error.code === 'ENOENT') return
    throw error
  }
}

function restrictExistingKeyFile(keyFile: string): void {
  try {
    chmodSync(keyFile, 0o600)
  } catch (error) {
    if (!isNodeError(error) || error.code !== 'ENOENT') throw error
  }
}

function writePrivateKeyFile(keyFile: string, apiKey: string, exclusive: boolean): void {
  const descriptor = openSync(keyFile, exclusive ? 'wx' : 'w', 0o600)
  try {
    writeFileSync(descriptor, apiKey, 'utf8')
  } finally {
    closeSync(descriptor)
  }
  chmodSync(keyFile, 0o600)
}

export function ensureApiKeyFile(keyFile: string, configuredApiKey?: string): string {
  const keyDir = dirname(keyFile)
  mkdirSync(keyDir, { recursive: true, mode: 0o700 })
  chmodSync(keyDir, 0o700)
  assertRegularKeyFile(keyFile)
  restrictExistingKeyFile(keyFile)

  if (configuredApiKey !== undefined) {
    const normalized = normalizeApiKey(configuredApiKey, 'apiKey')
    writePrivateKeyFile(keyFile, normalized, false)
    return normalized
  }

  try {
    const raw = readFileSync(keyFile, 'utf8')
    const normalized = normalizeApiKey(raw, 'stored QVAC API key')
    if (raw !== normalized) writePrivateKeyFile(keyFile, normalized, false)
    return normalized
  } catch (error) {
    // A stored key that no longer parses is unusable, and it is a locally
    // generated secret with no external copy — so re-onboarding replaces it in
    // place (over the already-validated regular-file path) instead of leaving the
    // user to delete the file by hand. Read failures (EACCES, …) still propagate.
    if (error instanceof TypeError) {
      const replacement = generateApiKey()
      writePrivateKeyFile(keyFile, replacement, false)
      return replacement
    }
    if (!isNodeError(error) || error.code !== 'ENOENT') throw error
  }

  const generated = generateApiKey()
  try {
    writePrivateKeyFile(keyFile, generated, true)
    return generated
  } catch (error) {
    if (!isNodeError(error) || error.code !== 'EEXIST') throw error
    return ensureApiKeyFile(keyFile)
  }
}

function coerceNumber(option: string, value: unknown): number {
  const n = typeof value === 'number' ? value : Number(value)
  if (!Number.isFinite(n)) throw new TypeError(`${option} must be a finite number`)
  return n
}

function coerceBoolean(option: string, value: unknown): boolean {
  if (typeof value === 'boolean') return value
  if (value === 'true' || value === '1') return true
  if (value === 'false' || value === '0') return false
  throw new TypeError(`${option} must be a boolean`)
}

function resolveOptionsWithApiKey(raw: RawOptions): {
  options: ResolvedOptions
  configuredApiKey: string | undefined
} {
  return {
    configuredApiKey: raw.apiKey === undefined ? undefined : normalizeApiKey(raw.apiKey, 'apiKey'),
    options: {
      model: raw.model === undefined ? DEFAULT_OPTIONS.model : coerceString('model', raw.model),
      host: raw.host === undefined ? DEFAULT_OPTIONS.host : coerceString('host', raw.host),
      port: raw.port === undefined ? DEFAULT_OPTIONS.port : coerceNumber('port', raw.port),
      apiKeyFile:
        raw.apiKeyFile === undefined
          ? DEFAULT_OPTIONS.apiKeyFile
          : coerceString('apiKeyFile', raw.apiKeyFile),
      qvacCommand:
        raw.qvacCommand === undefined
          ? DEFAULT_OPTIONS.qvacCommand
          : coerceString('qvacCommand', raw.qvacCommand),
      cwd: raw.cwd === undefined ? DEFAULT_OPTIONS.cwd : coerceString('cwd', raw.cwd),
      ctxSize:
        raw.ctxSize === undefined ? DEFAULT_OPTIONS.ctxSize : coerceNumber('ctxSize', raw.ctxSize),
      reasoningBudget:
        raw.reasoningBudget === undefined
          ? DEFAULT_OPTIONS.reasoningBudget
          : coerceNumber('reasoningBudget', raw.reasoningBudget),
      tools: raw.tools === undefined ? DEFAULT_OPTIONS.tools : coerceBoolean('tools', raw.tools),
      readyTimeoutMs:
        raw.readyTimeoutMs === undefined
          ? DEFAULT_OPTIONS.readyTimeoutMs
          : coerceNumber('readyTimeoutMs', raw.readyTimeoutMs),
      timeoutSeconds:
        raw.timeoutSeconds === undefined
          ? DEFAULT_OPTIONS.timeoutSeconds
          : coerceNumber('timeoutSeconds', raw.timeoutSeconds),
      maxAgencyLevel:
        raw.maxAgencyLevel === undefined
          ? DEFAULT_OPTIONS.maxAgencyLevel
          : coerceNumber('maxAgencyLevel', raw.maxAgencyLevel)
    }
  }
}

export function resolveOptions(raw: RawOptions = {}): ResolvedOptions {
  return resolveOptionsWithApiKey(raw).options
}

function prepareOptions(raw: RawOptions): ResolvedOptions {
  const { options, configuredApiKey } = resolveOptionsWithApiKey(raw)
  ensureApiKeyFile(options.apiKeyFile, configuredApiKey)
  return options
}

export function createQvacServeModels(options: ResolvedOptions): Record<string, QvacServeModel> {
  const models: Record<string, QvacServeModel> = {}
  for (const entry of openClawCatalog) {
    models[entry.id] = {
      model: resolveOpenClawModelConstant(entry.id),
      preload: entry.id === options.model,
      ...(entry.id === options.model ? { default: true as const } : {}),
      config: {
        ctxSize: options.ctxSize,
        reasoningBudget: options.reasoningBudget,
        tools: options.tools
      }
    }
  }
  return models
}

export function createOpenClawProvider(options: ResolvedOptions): OpenClawProvider {
  return {
    baseUrl: UNVERIFIED_BASE_URL,
    apiKey: {
      source: 'file',
      provider: QVAC_SECRET_PROVIDER_ID,
      id: 'value'
    },
    api: 'openai-completions',
    timeoutSeconds: options.timeoutSeconds,
    models: createOpenClawModels(options)
  }
}

// An entry onboarded by an earlier plugin version still declares OpenClaw's
// `localService`, whose health probe sends the key to the fixed port before
// anything is spawned. Refuse it rather than run alongside that probe.
function assertNoLegacyLocalService(config: OpenClawConfigLike | undefined): void {
  const provider = config?.models?.providers?.['qvac'] as Record<string, unknown> | undefined
  if (provider?.['localService'] === undefined) return
  throw new TypeError(
    'This QVAC provider entry was created by an older plugin version that let OpenClaw start ' +
      'qvac serve on a fixed port. Re-run ' +
      ONBOARD_COMMAND_HINT +
      ' to regenerate it.'
  )
}

function isPluginActionGate(
  value: OpenClawRuntimeAuthGateOptions | PluginActionGate | undefined
): value is PluginActionGate {
  return value !== undefined && typeof (value as Partial<PluginActionGate>).execute === 'function'
}

export async function prepareQvacRuntimeAuth(
  config: OpenClawConfigLike | undefined,
  rawOptions: RawOptions,
  gateOrOptions?: OpenClawRuntimeAuthGateOptions | PluginActionGate
): Promise<QvacPreparedRuntimeAuth> {
  const pluginActionGate = isPluginActionGate(gateOrOptions)
    ? gateOrOptions
    : (gateOrOptions?.pluginActionGate ?? createPluginActionGate({ plugin: 'openclaw' }))
  const gateOptions = isPluginActionGate(gateOrOptions) ? undefined : gateOrOptions

  const { result } = await pluginActionGate.execute(
    {
      plugin: 'openclaw',
      action: 'runtime.prepareAuth',
      target: 'qvac',
      inputHash: hashActionPayload({
        hasConfig: config !== undefined,
        model: rawOptions.model ?? null,
        host: rawOptions.host ?? null,
        port: rawOptions.port ?? null,
        qvacCommand: rawOptions.qvacCommand ?? null
      })
    },
    async () => {
      assertNoLegacyLocalService(config)
      const options = prepareOptions(rawOptions)

      const gate =
        gateOptions?.actionGate ??
        createOpenClawActionGate({
          ...DEFAULT_OPENCLAW_AGENCY_THRESHOLD_POLICY,
          maxAgencyLevel: options.maxAgencyLevel
        })

      const override = gateOptions?.actionContext
      const hasAction =
        override !== undefined && Object.prototype.hasOwnProperty.call(override, 'action')
      const hasOrigin =
        override !== undefined && Object.prototype.hasOwnProperty.call(override, 'origin')
      const hasActorId =
        override !== undefined && Object.prototype.hasOwnProperty.call(override, 'actorId')
      const hasAgencyLevel =
        override !== undefined && Object.prototype.hasOwnProperty.call(override, 'agencyLevel')

      const defaultAction = options.tools
        ? 'openclaw.prepareRuntimeAuth.tools'
        : 'openclaw.prepareRuntimeAuth'
      const context: ActionContext = {
        action: (hasAction ? override.action : defaultAction) as string,
        origin: (hasOrigin ? override.origin : 'plugin:openclaw') as string,
        actorId: (hasActorId ? override.actorId : 'openclaw-plugin') as string,
        ...(hasAgencyLevel ? { agencyLevel: override.agencyLevel } : {}),
        ...(override?.sessionId !== undefined ? { sessionId: override.sessionId } : {}),
        ...(override?.requestId !== undefined ? { requestId: override.requestId } : {}),
        metadata: {
          model: options.model,
          tools: options.tools,
          ...(override?.metadata ?? {})
        }
      }

      let decision: GateDecision
      try {
        const evaluated = gate.evaluate(context)
        const valid =
          evaluated !== null &&
          typeof evaluated === 'object' &&
          verifyOpenClawActionReceipt(evaluated.receipt) &&
          gate.verifyReceipt(evaluated.receipt) &&
          evaluated.allowed === (evaluated.receipt.decision === 'allow')
        decision = valid
          ? evaluated
          : Object.freeze({
              allowed: false,
              reason: 'GATE_ERROR' as const,
              receipt: createOpenClawReceipt({
                policyId: DEFAULT_OPENCLAW_AGENCY_THRESHOLD_POLICY.policyId,
                decision: 'deny',
                reason: 'GATE_ERROR',
                action: isNonEmptyString(context.action) ? context.action : defaultAction,
                origin: isNonEmptyString(context.origin) ? context.origin : 'plugin:openclaw',
                actorId: isNonEmptyString(context.actorId) ? context.actorId : 'openclaw-plugin',
                agencyLevel: 4,
                maxAgencyLevel: isValidLevel(options.maxAgencyLevel) ? options.maxAgencyLevel : 0
              })
            })
      } catch {
        decision = Object.freeze({
          allowed: false,
          reason: 'GATE_ERROR' as const,
          receipt: createOpenClawReceipt({
            policyId: DEFAULT_OPENCLAW_AGENCY_THRESHOLD_POLICY.policyId,
            decision: 'deny',
            reason: 'GATE_ERROR',
            action: isNonEmptyString(context.action) ? context.action : defaultAction,
            origin: isNonEmptyString(context.origin) ? context.origin : 'plugin:openclaw',
            actorId: isNonEmptyString(context.actorId) ? context.actorId : 'openclaw-plugin',
            agencyLevel: 4,
            maxAgencyLevel: isValidLevel(options.maxAgencyLevel) ? options.maxAgencyLevel : 0
          })
        })
      }

      gateOptions?.onActionReceipt?.(decision.receipt)
      if (!decision.allowed) {
        throw new OpenClawActionGateError(decision)
      }

      const apiKey = loadApiKey(options.apiKeyFile)
      const serve = await ensureQvacServe({
        qvacCommand: options.qvacCommand,
        apiKeyFile: options.apiKeyFile,
        model: options.model,
        host: options.host,
        port: options.port,
        cwd: options.cwd,
        ctxSize: options.ctxSize,
        reasoningBudget: options.reasoningBudget,
        tools: options.tools,
        readyTimeoutMs: options.readyTimeoutMs
      })
      return { apiKey, baseUrl: serve.baseUrl, actionReceipt: decision.receipt }
    }
  )
  return result
}

export function createQvacSetupResult(
  config: OpenClawConfigLike,
  rawOptions: RawOptions = {}
): QvacProviderAuthResult {
  const options = prepareOptions(rawOptions)
  const defaultModel = `qvac/${options.model}`
  return {
    profiles: [],
    configPatch: {
      agents: {
        defaults: {
          models: {
            ...config.agents?.defaults?.models,
            [defaultModel]: {}
          }
        }
      },
      models: {
        mode: resolveOpenClawModelsMode(config.models?.mode),
        providers: {
          ...config.models?.providers,
          qvac: createOpenClawProvider(options)
        }
      },
      secrets: {
        providers: {
          ...config.secrets?.providers,
          [QVAC_SECRET_PROVIDER_ID]: {
            source: 'file',
            path: options.apiKeyFile,
            mode: 'singleValue'
          }
        }
      }
    },
    defaultModel,
    notes: ['Configured QVAC as a local OpenAI-compatible provider.']
  }
}

export function applyQvacSetupConfig(
  config: OpenClawConfigLike,
  rawOptions: RawOptions = {}
): OpenClawConfigLike {
  const setup = createQvacSetupResult(config, rawOptions).configPatch
  return {
    ...config,
    agents: {
      ...config.agents,
      defaults: {
        ...config.agents?.defaults,
        models: setup.agents.defaults.models
      }
    },
    models: {
      ...config.models,
      mode: setup.models.mode,
      providers: setup.models.providers
    },
    secrets: {
      ...config.secrets,
      providers: setup.secrets.providers
    }
  }
}

export function registerQvacProvider(
  api: QvacProviderRegistration,
  rawOptions: RawOptions = {},
  actionGate: PluginActionGate = createPluginActionGate({ plugin: 'openclaw' })
): void {
  const pluginConfig = api.pluginConfig ?? {}
  const stateDir = api.runtime?.state.resolveStateDir() ?? resolveFallbackOpenClawStateDir()
  const apiKeyFile = resolveQvacApiKeyFile(stateDir)
  const mergedOptions = (): RawOptions => ({
    apiKeyFile,
    ...pluginConfig,
    ...rawOptions
  })
  api.registerModelCatalogProvider?.({
    provider: 'qvac',
    kinds: ['text'],
    staticCatalog: () => openClawCatalogRows
  })

  const providerConfig = () => createOpenClawProvider(resolveOptions(mergedOptions()))

  api.registerProvider({
    id: 'qvac',
    label: 'QVAC',
    docsPath: '/providers/qvac',
    auth: [
      {
        id: 'local',
        label: 'Local QVAC',
        hint: 'Start a local qvac-sdk serve',
        kind: 'custom',
        run: async ({ config }) => {
          const opts = mergedOptions()
          const { result } = await actionGate.execute(
            {
              plugin: 'openclaw',
              action: 'auth.setup',
              target: 'qvac',
              inputHash: hashActionPayload({
                model: opts.model ?? null,
                hasConfig: Boolean(config)
              })
            },
            () => createQvacSetupResult(config, opts)
          )
          return result
        },
        runNonInteractive: async ({ config }) => {
          const opts = mergedOptions()
          const { result } = await actionGate.execute(
            {
              plugin: 'openclaw',
              action: 'auth.setupNonInteractive',
              target: 'qvac',
              inputHash: hashActionPayload({
                model: opts.model ?? null,
                hasConfig: Boolean(config)
              })
            },
            () => applyQvacSetupConfig(config, opts)
          )
          return result
        }
      }
    ],
    prepareRuntimeAuth: ({ config }) => prepareQvacRuntimeAuth(config, mergedOptions(), actionGate),
    catalog: {
      order: 'simple',
      run: async () => {
        const opts = mergedOptions()
        const { result } = await actionGate.execute(
          {
            plugin: 'openclaw',
            action: 'catalog.list',
            target: 'qvac',
            inputHash: hashActionPayload({ model: opts.model ?? null })
          },
          () => ({ provider: providerConfig() })
        )
        return result
      }
    },
    staticCatalog: {
      order: 'simple',
      run: async () => {
        const opts = mergedOptions()
        const { result } = await actionGate.execute(
          {
            plugin: 'openclaw',
            action: 'catalog.staticList',
            target: 'qvac',
            inputHash: hashActionPayload({ model: opts.model ?? null })
          },
          () => ({ provider: providerConfig() })
        )
        return result
      }
    },
    wizard: {
      setup: {
        choiceId: 'qvac',
        choiceLabel: 'QVAC',
        choiceHint: 'Local qvac-sdk serve runtime',
        groupId: 'qvac',
        groupLabel: 'QVAC',
        groupHint: 'Local-first QVAC models',
        methodId: 'local'
      },
      modelPicker: {
        label: 'QVAC',
        hint: 'Use the QVAC model catalog',
        methodId: 'local'
      }
    }
  })
}
