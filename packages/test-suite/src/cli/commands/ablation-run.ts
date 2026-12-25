import * as path from 'node:path'
import { createSeededPrng, runAblationManifest } from '../../core/ablation-harness.js'
import {
  DEFAULT_MIN_SEEDS,
  type AblatableRunner,
  type AblationHooks,
  type AblationManifest
} from '../../schemas/ablation-manifest.js'

export interface AblationRunOptions {
  runId?: string
  seedCount?: number
  minSeedsRequired?: number
  alpha?: number
  runner?: AblatableRunner
  commitSha?: string
  repoDir?: string
  manifestOutputPath?: string
}

export interface AblationCliOptions {
  output: string
  seeds?: string
  alpha?: string
  runId?: string
}

export const defaultAblatableRunner: AblatableRunner = {
  id: 'qvac-test-suite-deterministic-ablation-v1',
  evaluate(seed: number, hooks: AblationHooks): number {
    const rng = createSeededPrng(seed + 1)
    const noise = (rng() - 0.5) * 0.08
    const feedbackGain = hooks.lesion_feedback ? 0 : 0.28
    const memoryGain = hooks.lesion_memory ? 0 : 0.22
    return Number((0.4 + feedbackGain + memoryGain + noise).toFixed(6))
  }
}

export function runAblation(options: AblationRunOptions = {}): AblationManifest {
  return runAblationManifest({
    ...options,
    runner: options.runner ?? defaultAblatableRunner
  })
}

// lunte-disable-next-line require-await
export async function ablationRun(options: AblationCliOptions) {
  try {
    const seedCount = options.seeds !== undefined ? Number(options.seeds) : DEFAULT_MIN_SEEDS
    const alpha = options.alpha !== undefined ? Number(options.alpha) : 0.05
    const outputPath = path.resolve(options.output)

    const manifest = runAblation({
      runId: options.runId,
      seedCount,
      alpha,
      manifestOutputPath: outputPath
    })

    console.log(`Manifesto de ablação gravado em: ${outputPath}`)
    console.log(
      `Veredito: ${manifest.verdict} (τ=${manifest.epistemicStatus}, seeds=${manifest.seedCount}/${manifest.minSeedsRequired}, commit_sha=${manifest.commit_sha}, manifest_sha256=${manifest.manifest_sha256})`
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
