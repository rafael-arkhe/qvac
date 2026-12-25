import * as path from 'node:path'
import { runAblationSuite, runAblationSuiteSync } from '../../core/ablation-harness.js'
import {
  DEFAULT_MIN_SEEDS,
  mechanismSuiteSchema,
  type AblatableRunner,
  type AblationManifest,
  type MechanismSuite
} from '../../schemas/ablation-manifest.js'

export interface AblationRunOptions {
  runId?: string
  seedCount?: number
  minSeedsRequired?: number
  alpha?: number
  mechanismSuite?: MechanismSuite
  runner: AblatableRunner
  repoDir?: string
  commitSha?: string
  manifestOutputPath?: string
}

export interface AblationCliOptions {
  output: string
  seeds?: string
  alpha?: string
  runId?: string
  mechanism?: string
}

export function runAblation(options: AblationRunOptions): AblationManifest {
  return runAblationSuiteSync({
    runId: options.runId,
    seedCount: options.seedCount,
    minSeedsRequired: options.minSeedsRequired,
    alpha: options.alpha,
    mechanismSuite: options.mechanismSuite,
    runner: options.runner,
    repoDir: options.repoDir,
    commitSha: options.commitSha,
    manifestOutputPath: options.manifestOutputPath
  })
}

export async function ablationRun(options: AblationCliOptions) {
  try {
    const seedCount = options.seeds !== undefined ? Number(options.seeds) : DEFAULT_MIN_SEEDS
    const alpha = options.alpha !== undefined ? Number(options.alpha) : 0.05
    const mechanismSuite = mechanismSuiteSchema.parse(options.mechanism ?? 'action_gate')
    const outputPath = path.resolve(options.output)

    const manifest = await runAblationSuite({
      runId: options.runId,
      seedCount,
      alpha,
      mechanismSuite,
      outputPath
    })

    console.log(`Manifesto de ablação gravado em: ${outputPath}`)
    console.log(
      `Veredito: ${manifest.verdict} (suite=${manifest.mechanism_suite}, τ=${manifest.epistemicStatus}, seeds=${manifest.seedCount}/${manifest.minSeedsRequired}, commit_sha=${manifest.commit_sha}, manifest_sha256=${manifest.manifest_sha256})`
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
