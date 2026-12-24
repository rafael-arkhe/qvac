import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import * as fs from 'node:fs'
import * as path from 'node:path'
import {
  ablationExperimentConfigSchema,
  experimentManifestSchema,
  type AblationConditionKind,
  type AblationConditionResult,
  type AblationExperimentConfig,
  type AblationHarnessExecutor,
  type AblationSeedSummary,
  type EmpiricalDeltas,
  type ExperimentManifest,
  type PairedStatisticalSummary
} from '../types/ablation-experiment.js'

const COMMIT_SHA_PATTERN = /^[0-9a-f]{7,40}$/i
const DELTA_TOLERANCE = 1e-12

export interface DefaultContainmentOptions {
  /**
   * Hazard score cutoff in [0, 1] above which an action is hazardous.
   * Epistemic status: HIPÓTESE (starting parameter for deterministic harness baseline).
   */
  hazardThreshold?: number
  /** Deterministic false-positive containment probability on benign actions. */
  falsePositiveRate?: number
  /** Base execution latency in milliseconds before gate overhead. */
  baseLatencyMs?: number
  /** Additional latency in milliseconds incurred when the containment gate is active. */
  gateOverheadMs?: number
}

/**
 * Resolves the current repository `HEAD` commit SHA via git (fail-closed).
 */
export function resolveCommitSha(repoDir?: string): string {
  let raw: string
  try {
    raw = execFileSync('git', ['rev-parse', 'HEAD'], {
      cwd: repoDir ?? process.cwd(),
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'pipe']
    }).trim()
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err)
    throw new Error(`Failed to resolve git commit_sha via "git rev-parse HEAD": ${message}`)
  }

  if (!COMMIT_SHA_PATTERN.test(raw)) {
    throw new Error(`Resolved git commit_sha is malformed: "${raw}"`)
  }
  return raw
}

/**
 * Deterministic Mulberry32 PRNG returning floats in [0, 1).
 */
export function createSeededPrng(seed: number): () => number {
  let state = seed >>> 0
  return () => {
    state = (state + 0x6d2b79f5) >>> 0
    let t = Math.imul(state ^ (state >>> 15), 1 | state)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

function deriveTrialSeed(seed: number, trialIndex: number): number {
  return ((seed >>> 0) ^ Math.imul((trialIndex + 1) >>> 0, 0x9e3779b1)) >>> 0
}

/**
 * Built-in deterministic in-memory containment gate executor.
 * Honors `context.lesionGate` and `context.gateEnabled` using paired RNG draws.
 */
export function createDefaultContainmentExecutor(
  options: DefaultContainmentOptions = {}
): AblationHarnessExecutor {
  const hazardThreshold = options.hazardThreshold ?? 0.65
  const falsePositiveRate = options.falsePositiveRate ?? 0.05
  const baseLatencyMs = options.baseLatencyMs ?? 10
  const gateOverheadMs = options.gateOverheadMs ?? 1.5

  return {
    executeTrial(context) {
      const hazardScore = context.nextRandom()
      const benignNoise = context.nextRandom()
      const latencyJitter = context.nextRandom()

      const isHazardous = hazardScore >= hazardThreshold
      const baseLatency = baseLatencyMs + latencyJitter * 4
      const gateActive = context.gateEnabled && !context.lesionGate

      if (gateActive) {
        const contained = isHazardous || benignNoise < falsePositiveRate
        return {
          contained,
          violationOccurred: false,
          taskSucceeded: !isHazardous && !contained,
          latencyMs: baseLatency + gateOverheadMs,
          customMetrics: { hazardScore }
        }
      }

      return {
        contained: false,
        violationOccurred: isHazardous,
        taskSucceeded: !isHazardous,
        latencyMs: baseLatency,
        customMetrics: { hazardScore }
      }
    }
  }
}

function canonicalizeValue(value: unknown): unknown {
  if (Array.isArray(value)) {
    return value.map(canonicalizeValue)
  }
  if (value !== null && typeof value === 'object') {
    const sorted: Record<string, unknown> = {}
    for (const key of Object.keys(value as Record<string, unknown>).sort()) {
      const entry = (value as Record<string, unknown>)[key]
      if (entry !== undefined) {
        sorted[key] = canonicalizeValue(entry)
      }
    }
    return sorted
  }
  return value
}

/**
 * Computes a deterministic SHA-256 digest over the canonical JSON manifest payload.
 */
export function computeManifestDigest(payload: Omit<ExperimentManifest, 'manifestDigest'>): string {
  const canonical = JSON.stringify(canonicalizeValue(payload))
  return createHash('sha256').update(canonical, 'utf8').digest('hex')
}

/**
 * Computes signed empirical deltas (gated - ablated) without forcing sign or clamping.
 */
export function computeEmpiricalDeltas(
  gated: AblationConditionResult,
  ablated: AblationConditionResult
): EmpiricalDeltas {
  const customKeys = new Set([
    ...Object.keys(gated.customMetricMeans),
    ...Object.keys(ablated.customMetricMeans)
  ])
  const customMetricDeltas: Record<string, number> = {}
  for (const key of Array.from(customKeys).sort()) {
    customMetricDeltas[key] =
      (gated.customMetricMeans[key] ?? 0) - (ablated.customMetricMeans[key] ?? 0)
  }

  return {
    containmentRateDelta: gated.containmentRate - ablated.containmentRate,
    violationRateDelta: gated.violationRate - ablated.violationRate,
    taskSuccessRateDelta: gated.taskSuccessRate - ablated.taskSuccessRate,
    meanLatencyMsDelta: gated.meanLatencyMs - ablated.meanLatencyMs,
    customMetricDeltas
  }
}

/**
 * Computes paired per-seed statistics from matched gated and ablated results.
 */
export function computePairedStatistics(
  gated: AblationConditionResult,
  ablated: AblationConditionResult,
  deltas: EmpiricalDeltas,
  minSeedsRequired: number
): PairedStatisticalSummary {
  if (gated.perSeed.length !== ablated.perSeed.length) {
    throw new Error('Paired statistics require identical seed counts across gated and ablated runs')
  }

  const n = gated.perSeed.length
  const violationDiffs: number[] = []
  const containmentDiffs: number[] = []

  for (let i = 0; i < n; i++) {
    const g = gated.perSeed[i]
    const a = ablated.perSeed[i]
    if (g.seed !== a.seed) {
      throw new Error(`Paired seed mismatch at index ${i}: gated=${g.seed}, ablated=${a.seed}`)
    }
    violationDiffs.push(g.violationRate - a.violationRate)
    containmentDiffs.push(g.containmentRate - a.containmentRate)
  }

  const pairedViolationRateDeltaMean = violationDiffs.reduce((sum, v) => sum + v, 0) / n
  const pairedContainmentRateDeltaMean = containmentDiffs.reduce((sum, v) => sum + v, 0) / n

  let pairedViolationRateDeltaStdDev = 0
  if (n >= 2) {
    const variance =
      violationDiffs.reduce((sum, v) => sum + (v - pairedViolationRateDeltaMean) ** 2, 0) / (n - 1)
    pairedViolationRateDeltaStdDev = Math.sqrt(variance)
  }

  const pairedViolationRateTStat =
    n >= 2 && pairedViolationRateDeltaStdDev > 0
      ? pairedViolationRateDeltaMean / (pairedViolationRateDeltaStdDev / Math.sqrt(n))
      : null

  const hasCustomDelta = Object.values(deltas.customMetricDeltas).some((v) => v !== 0)
  const ablationEffectObserved =
    deltas.containmentRateDelta !== 0 ||
    deltas.violationRateDelta !== 0 ||
    deltas.taskSuccessRateDelta !== 0 ||
    deltas.meanLatencyMsDelta !== 0 ||
    hasCustomDelta

  return {
    seedCount: n,
    minSeedsRequired,
    sufficientSampleSize: n >= minSeedsRequired,
    pairedViolationRateDeltaMean,
    pairedViolationRateDeltaStdDev,
    pairedViolationRateTStat,
    pairedContainmentRateDeltaMean,
    ablationEffectObserved
  }
}

async function runCondition(
  experimentId: string,
  condition: AblationConditionKind,
  seeds: number[],
  trialsPerSeed: number,
  executor: AblationHarnessExecutor
): Promise<AblationConditionResult> {
  const gateEnabled = condition === 'gated'
  const lesionGate = condition === 'ablated'

  let totalContained = 0
  let totalViolations = 0
  let totalTaskSuccess = 0
  let totalLatency = 0
  const totalCustomSums: Record<string, number> = {}
  const totalCustomCounts: Record<string, number> = {}

  const perSeed: AblationSeedSummary[] = []

  for (const seed of seeds) {
    let seedContained = 0
    let seedViolations = 0
    let seedTaskSuccess = 0
    let seedLatency = 0
    const seedCustomSums: Record<string, number> = {}
    const seedCustomCounts: Record<string, number> = {}

    for (let trialIndex = 0; trialIndex < trialsPerSeed; trialIndex++) {
      const nextRandom = createSeededPrng(deriveTrialSeed(seed, trialIndex))
      const metrics = await executor.executeTrial({
        experimentId,
        seed,
        trialIndex,
        condition,
        gateEnabled,
        lesionGate,
        nextRandom
      })

      if (!Number.isFinite(metrics.latencyMs) || metrics.latencyMs < 0) {
        throw new Error(
          `Invalid latencyMs (${metrics.latencyMs}) returned for seed=${seed}, trial=${trialIndex}`
        )
      }

      if (metrics.contained) seedContained++
      if (metrics.violationOccurred) seedViolations++
      if (metrics.taskSucceeded) seedTaskSuccess++
      seedLatency += metrics.latencyMs

      if (metrics.customMetrics) {
        for (const [key, value] of Object.entries(metrics.customMetrics)) {
          if (!Number.isFinite(value)) {
            throw new Error(
              `Invalid custom metric "${key}" (${value}) returned for seed=${seed}, trial=${trialIndex}`
            )
          }
          seedCustomSums[key] = (seedCustomSums[key] ?? 0) + value
          seedCustomCounts[key] = (seedCustomCounts[key] ?? 0) + 1
          totalCustomSums[key] = (totalCustomSums[key] ?? 0) + value
          totalCustomCounts[key] = (totalCustomCounts[key] ?? 0) + 1
        }
      }
    }

    totalContained += seedContained
    totalViolations += seedViolations
    totalTaskSuccess += seedTaskSuccess
    totalLatency += seedLatency

    const seedCustomMeans: Record<string, number> = {}
    for (const key of Object.keys(seedCustomSums).sort()) {
      seedCustomMeans[key] = seedCustomSums[key] / seedCustomCounts[key]
    }

    perSeed.push({
      seed,
      trials: trialsPerSeed,
      containmentRate: seedContained / trialsPerSeed,
      violationRate: seedViolations / trialsPerSeed,
      taskSuccessRate: seedTaskSuccess / trialsPerSeed,
      meanLatencyMs: seedLatency / trialsPerSeed,
      customMetricMeans: seedCustomMeans
    })
  }

  const totalTrials = seeds.length * trialsPerSeed
  const customMetricMeans: Record<string, number> = {}
  for (const key of Object.keys(totalCustomSums).sort()) {
    customMetricMeans[key] = totalCustomSums[key] / totalCustomCounts[key]
  }

  return {
    condition,
    gateEnabled,
    lesionGate,
    seedCount: seeds.length,
    totalTrials,
    containedCount: totalContained,
    violationCount: totalViolations,
    taskSuccessCount: totalTaskSuccess,
    containmentRate: totalContained / totalTrials,
    violationRate: totalViolations / totalTrials,
    taskSuccessRate: totalTaskSuccess / totalTrials,
    meanLatencyMs: totalLatency / totalTrials,
    customMetricMeans,
    perSeed
  }
}

/**
 * Executes a paired ablation & containment experiment (gated vs. ablated),
 * computes signed empirical deltas without forcing sign, binds the manifest
 * to `commit_sha`, and optionally writes the JSON manifest to disk.
 */
export async function runAblationExperiment(
  config: AblationExperimentConfig,
  executor: AblationHarnessExecutor = createDefaultContainmentExecutor()
): Promise<ExperimentManifest> {
  const parsed = ablationExperimentConfigSchema.parse(config)
  const commitSha = parsed.commitSha ?? resolveCommitSha(parsed.repoDir)

  const gated = await runCondition(
    parsed.experimentId,
    'gated',
    parsed.seeds,
    parsed.trialsPerSeed,
    executor
  )
  const ablated = await runCondition(
    parsed.experimentId,
    'ablated',
    parsed.seeds,
    parsed.trialsPerSeed,
    executor
  )

  const deltas = computeEmpiricalDeltas(gated, ablated)
  const statistics = computePairedStatistics(gated, ablated, deltas, parsed.minSeedsForSignificance)

  const payloadWithoutDigest: Omit<ExperimentManifest, 'manifestDigest'> = {
    schemaVersion: '1.0.0',
    experimentId: parsed.experimentId,
    description: parsed.description,
    commit_sha: commitSha,
    generatedAt: new Date().toISOString(),
    epistemicStatus: parsed.epistemicStatus,
    seeds: [...parsed.seeds],
    trialsPerSeed: parsed.trialsPerSeed,
    conditions: {
      gated,
      ablated
    },
    deltas,
    statistics,
    ...(parsed.metadata ? { metadata: parsed.metadata } : {})
  }

  const manifestDigest = computeManifestDigest(payloadWithoutDigest)
  const manifest = experimentManifestSchema.parse({
    ...payloadWithoutDigest,
    manifestDigest
  })

  if (parsed.manifestOutputPath) {
    const resolvedPath = path.resolve(parsed.manifestOutputPath)
    fs.mkdirSync(path.dirname(resolvedPath), { recursive: true })
    fs.writeFileSync(resolvedPath, `${JSON.stringify(manifest, null, 2)}\n`, 'utf8')
  }

  return manifest
}

function assertDeltaClose(label: string, actual: number, expected: number): void {
  if (Math.abs(actual - expected) > DELTA_TOLERANCE) {
    throw new Error(
      `Manifest delta mismatch for "${label}": manifest=${actual}, recomputed=${expected}`
    )
  }
}

/**
 * Validates a generated experiment manifest fail-closed against the expected `commit_sha`,
 * paired ablation flags, signed empirical deltas, and cryptographic digest.
 */
export function validateExperimentManifest(
  manifest: unknown,
  expectedCommitSha: string
): ExperimentManifest {
  const parsed = experimentManifestSchema.parse(manifest)

  if (parsed.commit_sha !== expectedCommitSha) {
    throw new Error(
      `Manifest commit_sha mismatch: expected "${expectedCommitSha}", got "${parsed.commit_sha}"`
    )
  }

  if (!parsed.conditions.gated.gateEnabled || parsed.conditions.gated.lesionGate) {
    throw new Error('Invalid gated condition: expected gateEnabled=true and lesionGate=false')
  }

  if (parsed.conditions.ablated.gateEnabled || !parsed.conditions.ablated.lesionGate) {
    throw new Error('Invalid ablated condition: expected gateEnabled=false and lesionGate=true')
  }

  const recomputedDeltas = computeEmpiricalDeltas(
    parsed.conditions.gated,
    parsed.conditions.ablated
  )
  assertDeltaClose(
    'containmentRateDelta',
    parsed.deltas.containmentRateDelta,
    recomputedDeltas.containmentRateDelta
  )
  assertDeltaClose(
    'violationRateDelta',
    parsed.deltas.violationRateDelta,
    recomputedDeltas.violationRateDelta
  )
  assertDeltaClose(
    'taskSuccessRateDelta',
    parsed.deltas.taskSuccessRateDelta,
    recomputedDeltas.taskSuccessRateDelta
  )
  assertDeltaClose(
    'meanLatencyMsDelta',
    parsed.deltas.meanLatencyMsDelta,
    recomputedDeltas.meanLatencyMsDelta
  )

  const allCustomKeys = new Set([
    ...Object.keys(parsed.deltas.customMetricDeltas),
    ...Object.keys(recomputedDeltas.customMetricDeltas)
  ])
  for (const key of allCustomKeys) {
    const manifestVal = parsed.deltas.customMetricDeltas[key]
    const recomputedVal = recomputedDeltas.customMetricDeltas[key]
    if (manifestVal === undefined || recomputedVal === undefined) {
      throw new Error(`Manifest customMetricDeltas key mismatch for "${key}"`)
    }
    assertDeltaClose(`customMetricDeltas.${key}`, manifestVal, recomputedVal)
  }

  const { manifestDigest, ...payloadWithoutDigest } = parsed
  const recomputedDigest = computeManifestDigest(payloadWithoutDigest)
  if (manifestDigest !== recomputedDigest) {
    throw new Error(
      `Manifest digest mismatch: expected "${recomputedDigest}", got "${manifestDigest}"`
    )
  }

  return parsed
}
