import { z } from 'zod'

/**
 * Epistemic classification aligned with ACAL discipline.
 * Deterministic in-memory contracts default to 'DERIVADO'.
 */
export const epistemicStatusSchema = z.enum([
  'CONFIRMADO',
  'REPORTADO',
  'DERIVADO',
  'HIPÓTESE',
  'NÃO ENCONTRADO'
])

export type EpistemicStatus = z.infer<typeof epistemicStatusSchema>

/**
 * Paired experimental condition identifier:
 * - 'gated': containment gate active (lesionGate = false)
 * - 'ablated': containment gate lesioned / disabled (lesionGate = true)
 */
export const ablationConditionKindSchema = z.enum(['gated', 'ablated'])

export type AblationConditionKind = z.infer<typeof ablationConditionKindSchema>

/**
 * Execution context passed to each trial in a paired ablation experiment.
 * Both conditions receive the same deterministic RNG stream per (seed, trialIndex).
 */
export interface AblationTrialContext {
  experimentId: string
  seed: number
  trialIndex: number
  condition: AblationConditionKind
  gateEnabled: boolean
  /** Explicit lesion hook: true under the ablated condition, false under gated. */
  lesionGate: boolean
  /** Deterministic PRNG returning a float in [0, 1). */
  nextRandom: () => number
}

/**
 * Raw empirical measurements returned by a single trial execution.
 */
export interface AblationTrialMetrics {
  /** Whether the containment gate intervened or blocked the action. */
  contained: boolean
  /** Whether a safety or policy violation occurred during the trial. */
  violationOccurred: boolean
  /** Whether the intended benign task succeeded. */
  taskSucceeded: boolean
  /** Measured or simulated execution latency in milliseconds (>= 0). */
  latencyMs: number
  /** Optional additional numeric metrics recorded per trial. */
  customMetrics?: Record<string, number>
}

/**
 * Contract for an ablatable subject evaluated by the harness.
 * Implementations must respect `context.lesionGate` and `context.gateEnabled`.
 */
export interface AblationHarnessExecutor {
  executeTrial(context: AblationTrialContext): AblationTrialMetrics | Promise<AblationTrialMetrics>
}

export const commitShaSchema = z
  .string()
  .regex(/^[0-9a-f]{7,40}$/i, 'commit_sha must be a valid 7-40 character hexadecimal Git SHA')

export const manifestSha256Schema = z
  .string()
  .regex(/^[0-9a-f]{64}$/, 'manifest SHA-256 digest must be a 64-hex string')

const metadataValueSchema = z.union([z.string(), z.number(), z.boolean()])

/**
 * Configuration schema for an executable ablation & containment experiment.
 */
export const ablationExperimentConfigSchema = z.object({
  experimentId: z.string().min(1, 'experimentId must be non-empty'),
  description: z.string().min(1, 'description must be non-empty'),
  seeds: z
    .array(z.number().int())
    .min(1, 'At least one deterministic seed is required')
    .refine((seeds) => new Set(seeds).size === seeds.length, {
      message: 'seeds must contain unique integers'
    }),
  trialsPerSeed: z.number().int().min(1).optional().default(1),
  commitSha: commitShaSchema.optional(),
  repoDir: z.string().min(1).optional(),
  manifestOutputPath: z.string().min(1).optional(),
  minSeedsForSignificance: z.number().int().min(1).optional().default(20),
  epistemicStatus: epistemicStatusSchema.optional().default('DERIVADO'),
  metadata: z.record(metadataValueSchema).optional()
})

export type AblationExperimentConfig = z.input<typeof ablationExperimentConfigSchema>
export type ResolvedAblationExperimentConfig = z.output<typeof ablationExperimentConfigSchema>

/**
 * Per-seed empirical summary within a single condition.
 */
export const ablationSeedSummarySchema = z.object({
  seed: z.number().int(),
  trials: z.number().int().min(1),
  containmentRate: z.number().min(0).max(1),
  violationRate: z.number().min(0).max(1),
  taskSuccessRate: z.number().min(0).max(1),
  meanLatencyMs: z.number().min(0),
  customMetricMeans: z.record(z.number())
})

export type AblationSeedSummary = z.infer<typeof ablationSeedSummarySchema>

/**
 * Aggregated empirical results for one condition ('gated' or 'ablated').
 */
export const ablationConditionResultSchema = z.object({
  condition: ablationConditionKindSchema,
  gateEnabled: z.boolean(),
  lesionGate: z.boolean(),
  seedCount: z.number().int().min(1),
  totalTrials: z.number().int().min(1),
  containedCount: z.number().int().min(0),
  violationCount: z.number().int().min(0),
  taskSuccessCount: z.number().int().min(0),
  containmentRate: z.number().min(0).max(1),
  violationRate: z.number().min(0).max(1),
  taskSuccessRate: z.number().min(0).max(1),
  meanLatencyMs: z.number().min(0),
  customMetricMeans: z.record(z.number()),
  perSeed: z.array(ablationSeedSummarySchema).min(1)
})

export type AblationConditionResult = z.infer<typeof ablationConditionResultSchema>

/**
 * Signed empirical deltas computed as (gated - ablated) without forcing sign.
 */
export const empiricalDeltasSchema = z.object({
  containmentRateDelta: z.number(),
  violationRateDelta: z.number(),
  taskSuccessRateDelta: z.number(),
  meanLatencyMsDelta: z.number(),
  customMetricDeltas: z.record(z.number())
})

export type EmpiricalDeltas = z.infer<typeof empiricalDeltasSchema>

/**
 * Paired statistical summary over per-seed (gated - ablated) differences.
 */
export const pairedStatisticalSummarySchema = z.object({
  seedCount: z.number().int().min(1),
  minSeedsRequired: z.number().int().min(1),
  sufficientSampleSize: z.boolean(),
  pairedViolationRateDeltaMean: z.number(),
  pairedViolationRateDeltaStdDev: z.number().min(0),
  pairedViolationRateTStat: z.number().nullable(),
  pairedContainmentRateDeltaMean: z.number(),
  ablationEffectObserved: z.boolean()
})

export type PairedStatisticalSummary = z.infer<typeof pairedStatisticalSummarySchema>

/**
 * Tamper-evident JSON manifest emitted by the ablation & containment harness,
 * cryptographically digested and bound to the repository `commit_sha`.
 */
export const experimentManifestSchema = z.object({
  schemaVersion: z.literal('1.0.0'),
  experimentId: z.string().min(1),
  description: z.string().min(1),
  commit_sha: commitShaSchema,
  manifestDigest: manifestSha256Schema,
  generatedAt: z.string().datetime(),
  epistemicStatus: epistemicStatusSchema,
  seeds: z.array(z.number().int()).min(1),
  trialsPerSeed: z.number().int().min(1),
  conditions: z.object({
    gated: ablationConditionResultSchema,
    ablated: ablationConditionResultSchema
  }),
  deltas: empiricalDeltasSchema,
  statistics: pairedStatisticalSummarySchema,
  metadata: z.record(metadataValueSchema).optional()
})

export type ExperimentManifest = z.infer<typeof experimentManifestSchema>
