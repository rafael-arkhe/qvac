import { z } from 'zod'
import {
  commitShaSchema,
  epistemicStatusSchema,
  manifestSha256Schema
} from '../types/ablation-experiment.js'

export const ABLATION_MANIFEST_SCHEMA_VERSION = '1.0.0' as const
export const DEFAULT_MIN_SEEDS = 20 as const

export const ablationHooksSchema = z
  .object({
    lesion_feedback: z.boolean().default(false),
    lesion_memory: z.boolean().default(false)
  })
  .strict()

export type AblationHooks = z.infer<typeof ablationHooksSchema>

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
    commit_sha: commitShaSchema,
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
export type AblationManifestPayload = Omit<AblationManifest, 'manifest_sha256'>
