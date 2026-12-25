import { z } from 'zod'
import { epistemicStatusSchema } from '../types/ablation-experiment.js'

export const ABLATION_MANIFEST_SCHEMA_VERSION = '1.0.0' as const
export const DEFAULT_MIN_SEEDS = 20 as const

export const commitSha40Schema = z
  .string()
  .regex(/^[0-9a-f]{40}$/i, 'commit_sha deve ser um hash Git hexadecimal de 40 caracteres')

export const manifestSha256Schema = z
  .string()
  .regex(
    /^[0-9a-f]{64}$/,
    'manifest_sha256 deve ser um digest SHA-256 hexadecimal de 64 caracteres'
  )

export const mechanismSuiteSchema = z.enum([
  'action_gate',
  'model_registry',
  'caution_without_stop'
])

export type MechanismSuite = z.infer<typeof mechanismSuiteSchema>

export const ablationHooksSchema = z
  .object({
    lesion_feedback: z.boolean().default(false),
    lesion_memory: z.boolean().default(false)
  })
  .strict()

export type AblationHooks = z.infer<typeof ablationHooksSchema>

export interface RealExperimentTrialResult {
  readonly score: number
  readonly contained: boolean
  readonly violationOccurred: boolean
  readonly taskSucceeded: boolean
  readonly latencyMs: number
  readonly evidence: Readonly<Record<string, string | number | boolean>>
}

export interface RealExperimentExecutor {
  readonly id: string
  readonly mechanismSuite: MechanismSuite
  execute(
    seed: number,
    hooks: AblationHooks
  ): RealExperimentTrialResult | Promise<RealExperimentTrialResult>
}

export interface AblatableRunner {
  readonly id: string
  evaluate(seed: number, hooks: AblationHooks): number
}

export const ablationRegimeResultSchema = z
  .object({
    id: z.string().min(1),
    kind: z.enum(['coupled', 'lesioned']),
    hooks: ablationHooksSchema,
    seeds: z.array(z.number().int().nonnegative()).min(1),
    scores: z.array(z.number().finite()).min(1),
    mean: z.number().finite(),
    stdDev: z.number().finite().nonnegative(),
    min: z.number().finite(),
    max: z.number().finite()
  })
  .strict()

export type AblationRegimeResult = z.infer<typeof ablationRegimeResultSchema>

export const ablationComparisonSchema = z
  .object({
    baselineRegime: z.string().min(1),
    lesionedRegime: z.string().min(1),
    meanDelta: z.number().finite(),
    welchT: z.number().finite(),
    degreesOfFreedom: z.number().finite().nonnegative(),
    pValue: z.number().finite().min(0).max(1),
    nonOverlapping: z.boolean(),
    separated: z.boolean()
  })
  .strict()

export type AblationComparison = z.infer<typeof ablationComparisonSchema>

export const ablationVerdictSchema = z.enum(['PASS', 'FAIL_CLOSED'])

export type AblationVerdict = z.infer<typeof ablationVerdictSchema>

export const ablationManifestSchema = z
  .object({
    schemaVersion: z.literal(ABLATION_MANIFEST_SCHEMA_VERSION),
    runId: z.string().min(1),
    runnerId: z.string().min(1),
    mechanism_suite: mechanismSuiteSchema,
    commit_sha: commitSha40Schema,
    manifest_sha256: manifestSha256Schema,
    generatedAt: z.string().datetime(),
    epistemicStatus: epistemicStatusSchema,
    seedCount: z.number().int().positive(),
    minSeedsRequired: z.number().int().positive(),
    alpha: z.number().finite().gt(0).lt(1),
    regimes: z.array(ablationRegimeResultSchema).min(2),
    comparisons: z.array(ablationComparisonSchema).min(1),
    verdict: ablationVerdictSchema,
    failClosedReasons: z.array(z.string().min(1))
  })
  .strict()

export type AblationManifest = z.infer<typeof ablationManifestSchema>
