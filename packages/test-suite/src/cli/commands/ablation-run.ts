import * as fs from 'node:fs'
import * as path from 'node:path'
import {
  ABLATION_MANIFEST_SCHEMA_VERSION,
  DEFAULT_MIN_SEEDS,
  ablationManifestSchema,
  type AblatableRunner,
  type AblationComparison,
  type AblationHooks,
  type AblationManifest,
  type AblationRegimeResult
} from '../../schemas/ablation-manifest.js'

export interface AblationRunOptions {
  runId?: string
  seedCount?: number
  minSeedsRequired?: number
  alpha?: number
  runner?: AblatableRunner
}

export interface AblationCliOptions {
  output: string
  seeds?: string
  alpha?: string
  runId?: string
}

function mulberry32(seed: number): () => number {
  let state = seed >>> 0
  return () => {
    state = (state + 0x6d2b79f5) >>> 0
    let t = Math.imul(state ^ (state >>> 15), 1 | state)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

export const defaultAblatableRunner: AblatableRunner = {
  id: 'qvac-test-suite-deterministic-ablation-v1',
  evaluate(seed: number, hooks: AblationHooks): number {
    const rng = mulberry32(seed + 1)
    const noise = (rng() - 0.5) * 0.08
    const feedbackGain = hooks.lesion_feedback ? 0 : 0.28
    const memoryGain = hooks.lesion_memory ? 0 : 0.22
    return Number((0.4 + feedbackGain + memoryGain + noise).toFixed(6))
  }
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

function evaluateRegime(
  runner: AblatableRunner,
  id: string,
  kind: 'coupled' | 'lesioned',
  hooks: AblationHooks,
  seeds: number[]
): AblationRegimeResult {
  const scores = seeds.map((seed) => runner.evaluate(seed, hooks))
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

export function runAblation(options: AblationRunOptions = {}): AblationManifest {
  const seedCount = options.seedCount ?? DEFAULT_MIN_SEEDS
  const minSeedsRequired = options.minSeedsRequired ?? DEFAULT_MIN_SEEDS
  const alpha = options.alpha ?? 0.05
  const runner = options.runner ?? defaultAblatableRunner
  const runId = options.runId ?? `ablation-${Date.now()}`

  if (!Number.isInteger(seedCount) || seedCount < 1) {
    throw new Error(`FAIL_CLOSED: seedCount inválido (${String(seedCount)}); esperado inteiro >= 1`)
  }
  if (!Number.isFinite(alpha) || alpha <= 0 || alpha >= 1) {
    throw new Error(`FAIL_CLOSED: alpha inválido (${String(alpha)}); esperado 0 < alpha < 1`)
  }

  const seeds = Array.from({ length: seedCount }, (_, index) => index)

  const coupled = evaluateRegime(
    runner,
    'coupled',
    'coupled',
    { lesion_feedback: false, lesion_memory: false },
    seeds
  )
  const lesionFeedback = evaluateRegime(
    runner,
    'lesion_feedback',
    'lesioned',
    { lesion_feedback: true, lesion_memory: false },
    seeds
  )
  const lesionMemory = evaluateRegime(
    runner,
    'lesion_memory',
    'lesioned',
    { lesion_feedback: false, lesion_memory: true },
    seeds
  )

  const regimes: AblationRegimeResult[] = [coupled, lesionFeedback, lesionMemory]
  const comparisons: AblationComparison[] = [
    compareRegimes(coupled, lesionFeedback, alpha),
    compareRegimes(coupled, lesionMemory, alpha)
  ]

  const failClosedReasons: string[] = []
  if (seedCount < minSeedsRequired) {
    failClosedReasons.push(
      `FAIL_CLOSED: seedCount (${seedCount}) abaixo do mínimo exigido (${minSeedsRequired})`
    )
  }

  for (const comparison of comparisons) {
    if (!comparison.separated) {
      failClosedReasons.push(
        `FAIL_CLOSED: regime ${comparison.lesionedRegime} sem separação estatística contra ${comparison.baselineRegime} (delta=${comparison.meanDelta}, p=${comparison.pValue})`
      )
    }
  }

  const manifest: AblationManifest = {
    schemaVersion: ABLATION_MANIFEST_SCHEMA_VERSION,
    runId,
    runnerId: runner.id,
    generatedAt: new Date().toISOString(),
    epistemicStatus: 'DERIVADO',
    seedCount,
    minSeedsRequired,
    alpha,
    regimes,
    comparisons,
    verdict: failClosedReasons.length === 0 ? 'PASS' : 'FAIL_CLOSED',
    failClosedReasons
  }

  return ablationManifestSchema.parse(manifest)
}

// lunte-disable-next-line require-await
export async function ablationRun(options: AblationCliOptions) {
  try {
    const seedCount = options.seeds !== undefined ? Number(options.seeds) : DEFAULT_MIN_SEEDS
    const alpha = options.alpha !== undefined ? Number(options.alpha) : 0.05

    const manifest = runAblation({
      runId: options.runId,
      seedCount,
      alpha
    })

    const outputPath = path.resolve(options.output)
    fs.mkdirSync(path.dirname(outputPath), { recursive: true })
    fs.writeFileSync(outputPath, `${JSON.stringify(manifest, null, 2)}\n`, 'utf-8')

    console.log(`Manifesto de ablação gravado em: ${outputPath}`)
    console.log(
      `Veredito: ${manifest.verdict} (τ=${manifest.epistemicStatus}, seeds=${manifest.seedCount}/${manifest.minSeedsRequired})`
    )

    if (manifest.verdict === 'FAIL_CLOSED') {
      for (const reason of manifest.failClosedReasons) {
        console.error(reason)
      }
      process.exitCode = 1
    }
  } catch (error: unknown) {
    const message = error instanceof Error ? error.message : String(error)
    console.error('Falha na execução da ablação:', message)
    process.exit(1)
  }
}
