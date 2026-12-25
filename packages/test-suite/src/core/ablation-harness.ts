import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import * as fs from 'node:fs'
import * as path from 'node:path'
import {
  ABLATION_MANIFEST_SCHEMA_VERSION,
  DEFAULT_MIN_SEEDS,
  ablationManifestSchema,
  mechanismSuiteSchema,
  type AblatableRunner,
  type AblationComparison,
  type AblationHooks,
  type AblationManifest,
  type AblationManifestPayload,
  type AblationRegimeResult,
  type MechanismSuite,
  type RealExperimentExecutor
} from '../schemas/ablation-manifest.js'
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
import { createQvacExperimentExecutor, createQvacHarnessExecutor } from './qvac-experiments.js'

const COMMIT_SHA_PATTERN = /^[0-9a-f]{40}$/i
const DELTA_TOLERANCE = 1e-12

export interface AblationSuiteOptions {
  runId?: string
  seedCount?: number
  minSeedsRequired?: number
  alpha?: number
  mechanismSuite?: MechanismSuite
  executor?: RealExperimentExecutor
  repoDir?: string
  commitSha?: string
  outputPath?: string
  manifestOutputPath?: string
}

export interface AblationSyncRunnerOptions {
  runId?: string
  seedCount?: number
  minSeedsRequired?: number
  alpha?: number
  mechanismSuite?: MechanismSuite
  runner: AblatableRunner
  repoDir?: string
  commitSha?: string
  outputPath?: string
  manifestOutputPath?: string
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

function computeStats(scores: readonly number[]) {
  const n = scores.length
  const mean = scores.reduce((sum, value) => sum + value, 0) / n
  const variance = n > 1 ? scores.reduce((sum, value) => sum + (value - mean) ** 2, 0) / (n - 1) : 0
  const stdDev = Math.sqrt(variance)
  const min = Math.min(...scores)
  const max = Math.max(...scores)
  return { mean, variance, stdDev, min, max }
}

function logGamma(z: number): number {
  const coefficients = [
    76.18009172947146, -86.50532032941677, 24.01409824083091, -1.231739572450155,
    0.001208650973866179, -0.000005395239384953
  ]
  const x = z
  let y = z
  let tmp = x + 5.5
  tmp -= (x + 0.5) * Math.log(tmp)
  let series = 1.000000000190015
  for (const coeff of coefficients) {
    y += 1
    series += coeff / y
  }
  return -tmp + Math.log((2.5066282746310005 * series) / x)
}

function betacf(a: number, b: number, x: number): number {
  const maxIterations = 200
  const epsilon = 3e-12
  const fpMin = 1e-30

  const qab = a + b
  const qap = a + 1
  const qam = a - 1
  let c = 1
  let d = 1 - (qab * x) / qap
  if (Math.abs(d) < fpMin) d = fpMin
  d = 1 / d
  let h = d

  for (let m = 1; m <= maxIterations; m++) {
    const m2 = 2 * m
    let aa = (m * (b - m) * x) / ((qam + m2) * (a + m2))
    d = 1 + aa * d
    if (Math.abs(d) < fpMin) d = fpMin
    c = 1 + aa / c
    if (Math.abs(c) < fpMin) c = fpMin
    d = 1 / d
    h *= d * c

    aa = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2))
    d = 1 + aa * d
    if (Math.abs(d) < fpMin) d = fpMin
    c = 1 + aa / c
    if (Math.abs(c) < fpMin) c = fpMin
    d = 1 / d
    const delta = d * c
    h *= delta
    if (Math.abs(delta - 1) < epsilon) break
  }

  return h
}

function regularizedIncompleteBeta(a: number, b: number, x: number): number {
  if (x <= 0) return 0
  if (x >= 1) return 1
  const bt = Math.exp(
    logGamma(a + b) - logGamma(a) - logGamma(b) + a * Math.log(x) + b * Math.log(1 - x)
  )
  if (x < (a + 1) / (a + b + 2)) {
    return (bt * betacf(a, b, x)) / a
  }
  return 1 - (bt * betacf(b, a, 1 - x)) / b
}

function welchTwoTailedPValue(tStat: number, df: number): number {
  if (df <= 0) return 1
  const x = df / (df + tStat * tStat)
  const p = regularizedIncompleteBeta(df / 2, 0.5, x)
  return Math.min(1, Math.max(0, p))
}

function compareRegimes(
  baseline: AblationRegimeResult,
  lesioned: AblationRegimeResult,
  alpha: number
): AblationComparison {
  const baseStats = computeStats(baseline.scores)
  const lesionedStats = computeStats(lesioned.scores)
  const meanDelta = baseStats.mean - lesionedStats.mean
  const nonOverlapping = lesioned.max < baseline.min || baseline.max < lesioned.min

  const nA = baseline.scores.length
  const nB = lesioned.scores.length
  const termA = baseStats.variance / nA
  const termB = lesionedStats.variance / nB
  const se = Math.sqrt(termA + termB)

  let welchT = 0
  let degreesOfFreedom = 0
  let pValue = 1

  if (se === 0) {
    if (meanDelta !== 0) {
      welchT = Math.sign(meanDelta) * 1e6
      degreesOfFreedom = Math.max(0, nA + nB - 2)
      pValue = 0
    }
  } else {
    welchT = meanDelta / se
    const denomA = nA > 1 ? (termA * termA) / (nA - 1) : 0
    const denomB = nB > 1 ? (termB * termB) / (nB - 1) : 0
    const denom = denomA + denomB
    degreesOfFreedom = denom > 0 ? (termA + termB) ** 2 / denom : Math.max(0, nA + nB - 2)
    pValue = welchTwoTailedPValue(welchT, degreesOfFreedom)
  }

  const separated = meanDelta > 0 && (nonOverlapping || pValue < alpha)

  return {
    baselineRegime: baseline.id,
    lesionedRegime: lesioned.id,
    meanDelta: Number(meanDelta.toFixed(6)),
    welchT: Number(welchT.toFixed(6)),
    degreesOfFreedom: Number(degreesOfFreedom.toFixed(6)),
    pValue: Number(pValue.toFixed(12)),
    nonOverlapping,
    separated
  }
}

function buildRegimeResult(
  id: string,
  kind: 'coupled' | 'lesioned',
  hooks: AblationHooks,
  seeds: number[],
  scores: number[]
): AblationRegimeResult {
  const stats = computeStats(scores)
  return {
    id,
    kind,
    hooks,
    seeds,
    scores,
    mean: Number(stats.mean.toFixed(6)),
    stdDev: Number(stats.stdDev.toFixed(6)),
    min: Number(stats.min.toFixed(6)),
    max: Number(stats.max.toFixed(6))
  }
}

function buildValidatedAblationManifest(params: {
  runId: string
  runnerId: string
  mechanismSuite: MechanismSuite
  commitSha: string
  seedCount: number
  minSeedsRequired: number
  alpha: number
  regimes: AblationRegimeResult[]
  comparisons: AblationComparison[]
}): AblationManifest {
  const failClosedReasons: string[] = []
  if (params.seedCount < params.minSeedsRequired) {
    failClosedReasons.push(
      `FAIL_CLOSED: seedCount (${params.seedCount}) abaixo do mínimo exigido (${params.minSeedsRequired})`
    )
  }

  for (const comparison of params.comparisons) {
    if (!comparison.separated) {
      failClosedReasons.push(
        `FAIL_CLOSED: regime ${comparison.lesionedRegime} sem separação estatística contra ${comparison.baselineRegime} (delta=${comparison.meanDelta}, p=${comparison.pValue})`
      )
    }
  }

  const payloadWithoutDigest: AblationManifestPayload = {
    schemaVersion: ABLATION_MANIFEST_SCHEMA_VERSION,
    runId: params.runId,
    runnerId: params.runnerId,
    mechanism_suite: params.mechanismSuite,
    commit_sha: params.commitSha,
    generatedAt: new Date().toISOString(),
    epistemicStatus: 'DERIVADO',
    seedCount: params.seedCount,
    minSeedsRequired: params.minSeedsRequired,
    alpha: params.alpha,
    regimes: params.regimes,
    comparisons: params.comparisons,
    verdict: failClosedReasons.length === 0 ? 'PASS' : 'FAIL_CLOSED',
    failClosedReasons
  }

  const manifest_sha256 = computeAblationManifestSha256(payloadWithoutDigest)
  return ablationManifestSchema.parse({
    ...payloadWithoutDigest,
    manifest_sha256
  })
}

/**
 * Computes a deterministic SHA-256 digest over the canonical CLI ablation manifest payload.
 */
export function computeAblationManifestSha256(
  payload: Omit<AblationManifest, 'manifest_sha256'>
): string {
  const canonical = JSON.stringify(canonicalizeValue(payload))
  return createHash('sha256').update(canonical, 'utf8').digest('hex')
}

/**
 * Canonical async ablation suite runner used by the `ablation:run` CLI.
 * Executes real QVAC mechanism experiments (`action_gate`, `model_registry`, or
 * `caution_without_stop`), binds `commit_sha` via `git rev-parse HEAD`, computes
 * deterministic `manifest_sha256`, and enforces fail-closed statistical separation.
 */
export async function runAblationSuite(
  options: AblationSuiteOptions = {}
): Promise<AblationManifest> {
  const seedCount = options.seedCount ?? DEFAULT_MIN_SEEDS
  const minSeedsRequired = options.minSeedsRequired ?? DEFAULT_MIN_SEEDS
  const alpha = options.alpha ?? 0.05
  const mechanismSuite = mechanismSuiteSchema.parse(
    options.mechanismSuite ?? options.executor?.mechanismSuite ?? 'action_gate'
  )
  const executor = options.executor ?? createQvacExperimentExecutor(mechanismSuite)
  const runId = options.runId ?? `ablation-${mechanismSuite}-${Date.now()}`

  if (!Number.isInteger(seedCount) || seedCount < 1) {
    throw new Error(`FAIL_CLOSED: seedCount inválido (${String(seedCount)}); esperado inteiro >= 1`)
  }
  if (!Number.isFinite(alpha) || alpha <= 0 || alpha >= 1) {
    throw new Error(`FAIL_CLOSED: alpha inválido (${String(alpha)}); esperado 0 < alpha < 1`)
  }

  const commitSha = options.commitSha ?? resolveCommitSha(options.repoDir)
  const seeds = Array.from({ length: seedCount }, (_, index) => index)

  const evaluateAsyncRegime = async (
    id: string,
    kind: 'coupled' | 'lesioned',
    hooks: AblationHooks
  ): Promise<AblationRegimeResult> => {
    const scores: number[] = []
    for (const seed of seeds) {
      const trial = await executor.execute(seed, hooks)
      scores.push(trial.score)
    }
    return buildRegimeResult(id, kind, hooks, seeds, scores)
  }

  const coupled = await evaluateAsyncRegime('coupled', 'coupled', {
    lesion_feedback: false,
    lesion_memory: false
  })
  const lesionFeedback = await evaluateAsyncRegime('lesion_feedback', 'lesioned', {
    lesion_feedback: true,
    lesion_memory: false
  })
  const lesionMemory = await evaluateAsyncRegime('lesion_memory', 'lesioned', {
    lesion_feedback: false,
    lesion_memory: true
  })

  const regimes: AblationRegimeResult[] = [coupled, lesionFeedback, lesionMemory]
  const comparisons: AblationComparison[] = [
    compareRegimes(coupled, lesionFeedback, alpha),
    compareRegimes(coupled, lesionMemory, alpha)
  ]

  const manifest = buildValidatedAblationManifest({
    runId,
    runnerId: executor.id,
    mechanismSuite,
    commitSha,
    seedCount,
    minSeedsRequired,
    alpha,
    regimes,
    comparisons
  })

  const targetOutputPath = options.outputPath ?? options.manifestOutputPath
  if (targetOutputPath) {
    const resolvedPath = path.resolve(targetOutputPath)
    fs.mkdirSync(path.dirname(resolvedPath), { recursive: true })
    fs.writeFileSync(resolvedPath, `${JSON.stringify(manifest, null, 2)}\n`, 'utf8')
  }

  return manifest
}

/**
 * Synchronous suite runner for explicit `AblatableRunner` negative-control tests.
 */
export function runAblationSuiteSync(options: AblationSyncRunnerOptions): AblationManifest {
  const seedCount = options.seedCount ?? DEFAULT_MIN_SEEDS
  const minSeedsRequired = options.minSeedsRequired ?? DEFAULT_MIN_SEEDS
  const alpha = options.alpha ?? 0.05
  const mechanismSuite = mechanismSuiteSchema.parse(options.mechanismSuite ?? 'action_gate')
  const runId = options.runId ?? `ablation-${mechanismSuite}-${Date.now()}`

  if (!Number.isInteger(seedCount) || seedCount < 1) {
    throw new Error(`FAIL_CLOSED: seedCount inválido (${String(seedCount)}); esperado inteiro >= 1`)
  }
  if (!Number.isFinite(alpha) || alpha <= 0 || alpha >= 1) {
    throw new Error(`FAIL_CLOSED: alpha inválido (${String(alpha)}); esperado 0 < alpha < 1`)
  }

  const commitSha = options.commitSha ?? resolveCommitSha(options.repoDir)
  const seeds = Array.from({ length: seedCount }, (_, index) => index)

  const evaluateSyncRegime = (
    id: string,
    kind: 'coupled' | 'lesioned',
    hooks: AblationHooks
  ): AblationRegimeResult => {
    const scores = seeds.map((seed) => options.runner.evaluate(seed, hooks))
    return buildRegimeResult(id, kind, hooks, seeds, scores)
  }

  const coupled = evaluateSyncRegime('coupled', 'coupled', {
    lesion_feedback: false,
    lesion_memory: false
  })
  const lesionFeedback = evaluateSyncRegime('lesion_feedback', 'lesioned', {
    lesion_feedback: true,
    lesion_memory: false
  })
  const lesionMemory = evaluateSyncRegime('lesion_memory', 'lesioned', {
    lesion_feedback: false,
    lesion_memory: true
  })

  const regimes: AblationRegimeResult[] = [coupled, lesionFeedback, lesionMemory]
  const comparisons: AblationComparison[] = [
    compareRegimes(coupled, lesionFeedback, alpha),
    compareRegimes(coupled, lesionMemory, alpha)
  ]

  const manifest = buildValidatedAblationManifest({
    runId,
    runnerId: options.runner.id,
    mechanismSuite,
    commitSha,
    seedCount,
    minSeedsRequired,
    alpha,
    regimes,
    comparisons
  })

  const targetOutputPath = options.outputPath ?? options.manifestOutputPath
  if (targetOutputPath) {
    const resolvedPath = path.resolve(targetOutputPath)
    fs.mkdirSync(path.dirname(resolvedPath), { recursive: true })
    fs.writeFileSync(resolvedPath, `${JSON.stringify(manifest, null, 2)}\n`, 'utf8')
  }

  return manifest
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
export function computeManifestDigest(payload: Record<string, unknown>): string {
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
  executor: AblationHarnessExecutor = createQvacHarnessExecutor('action_gate')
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

export interface AblationManifestRunOptions {
  runId?: string
  seedCount?: number
  minSeedsRequired?: number
  alpha?: number
  mechanismSuite?: MechanismSuite
  runner: AblatableRunner
  commitSha?: string
  repoDir?: string
  manifestOutputPath?: string
}

/**
 * Executes the multi-regime ablation runner through the canonical harness,
 * binding the emitted manifest to `commit_sha` and `manifest_sha256`.
 */
export function runAblationManifest(options: AblationManifestRunOptions): AblationManifest {
  return runAblationSuiteSync(options)
}

/**
 * Validates an emitted CLI ablation manifest fail-closed against schema,
 * optional expected `commit_sha`, and recomputed canonical `manifest_sha256`.
 */
export function validateAblationManifest(
  manifest: unknown,
  expectedCommitSha?: string
): AblationManifest {
  const parsed = ablationManifestSchema.parse(manifest)

  if (expectedCommitSha !== undefined && parsed.commit_sha !== expectedCommitSha) {
    throw new Error(
      `FAIL_CLOSED: commit_sha divergente: esperado "${expectedCommitSha}", obtido "${parsed.commit_sha}"`
    )
  }

  const { manifest_sha256, ...payloadWithoutDigest } = parsed
  const recomputedDigest = computeManifestDigest(payloadWithoutDigest)
  if (manifest_sha256 !== recomputedDigest) {
    throw new Error(
      `FAIL_CLOSED: manifest_sha256 divergente: esperado "${recomputedDigest}", obtido "${manifest_sha256}"`
    )
  }

  return parsed
}
