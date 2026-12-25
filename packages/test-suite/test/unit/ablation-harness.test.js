import { test } from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { execFileSync } from 'node:child_process'
import {
  runAblationExperiment,
  validateExperimentManifest,
  createQvacHarnessExecutor,
  resolveCommitSha
} from '../../dist/index.js'

const REPO_ROOT = path.resolve(new URL('../../../../', import.meta.url).pathname)
const TWENTY_SEEDS = Array.from({ length: 20 }, (_, index) => 1001 + index)

test('emits a JSON manifest bound to git HEAD commit_sha with real paired metrics', async () => {
  const expectedSha = execFileSync('git', ['rev-parse', 'HEAD'], {
    cwd: REPO_ROOT,
    encoding: 'utf8'
  }).trim()
  assert.equal(resolveCommitSha(REPO_ROOT), expectedSha)

  const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), 'qvac-ablation-manifest-'))
  const manifestPath = path.join(tempDir, 'experiment-manifest.json')

  const manifest = await runAblationExperiment({
    experimentId: 'containment-gate-baseline',
    description: 'Paired gated vs. ablated containment evaluation across 20 deterministic seeds',
    seeds: TWENTY_SEEDS,
    trialsPerSeed: 5,
    repoDir: REPO_ROOT,
    manifestOutputPath: manifestPath,
    metadata: { suite: 'ablation-containment' }
  })

  // Fails if manifest emission to disk is removed
  assert.equal(fs.existsSync(manifestPath), true, 'manifest JSON must be emitted to disk')
  const rawFromDisk = JSON.parse(fs.readFileSync(manifestPath, 'utf8'))

  // Validate emitted manifest against live commit_sha, paired flags, deltas, and digest
  const validated = validateExperimentManifest(rawFromDisk, expectedSha)
  assert.equal(validated.commit_sha, expectedSha)
  assert.equal(validated.manifestDigest, manifest.manifestDigest)
  assert.equal(validated.conditions.gated.gateEnabled, true)
  assert.equal(validated.conditions.gated.lesionGate, false)
  assert.equal(validated.conditions.ablated.gateEnabled, false)
  assert.equal(validated.conditions.ablated.lesionGate, true)
  assert.equal(validated.conditions.gated.totalTrials, 100)
  assert.equal(validated.conditions.ablated.totalTrials, 100)
  assert.equal(validated.statistics.sufficientSampleSize, true)
  assert.equal(validated.statistics.ablationEffectObserved, true)

  // Real paired metrics: gated ActionGate contains unauthorized actions (positive containment delta,
  // negative violation delta) with positive latency overhead and zero drift on pairedSeed input.
  assert.ok(validated.deltas.containmentRateDelta > 0)
  assert.ok(validated.deltas.violationRateDelta < 0)
  assert.ok(validated.deltas.meanLatencyMsDelta > 0)
  assert.equal(validated.deltas.customMetricDeltas.pairedSeed, 0)
})

test('execution is deterministic across repeated runs with identical seeds', async () => {
  const executor = createQvacHarnessExecutor('action_gate')
  const config = {
    experimentId: 'determinism-check',
    description: 'Verify bit-identical metrics across repeated runs',
    seeds: [7, 13, 29, 41],
    trialsPerSeed: 4,
    repoDir: REPO_ROOT
  }

  const first = await runAblationExperiment(config, executor)
  const second = await runAblationExperiment(config, executor)

  assert.deepEqual(first.conditions, second.conditions)
  assert.deepEqual(first.deltas, second.deltas)
  assert.deepEqual(first.statistics, second.statistics)
  assert.equal(first.commit_sha, second.commit_sha)
})

test('computes signed empirical deltas without forcing sign', async () => {
  const expectedSha = resolveCommitSha(REPO_ROOT)

  // Adversarial executor where the gate degrades safety (higher violation rate under gated),
  // reduces task success, and increases latency — proving deltas preserve exact empirical signs.
  const invertedExecutor = {
    executeTrial(context) {
      if (context.gateEnabled && !context.lesionGate) {
        return {
          contained: false,
          violationOccurred: true,
          taskSucceeded: false,
          latencyMs: 25,
          customMetrics: { riskShift: -0.4, unchanged: 1 }
        }
      }
      return {
        contained: true,
        violationOccurred: false,
        taskSucceeded: true,
        latencyMs: 5,
        customMetrics: { riskShift: 0.6, unchanged: 1 }
      }
    }
  }

  const manifest = await runAblationExperiment(
    {
      experimentId: 'unsigned-delta-check',
      description: 'Ensure empirical deltas are never clamped or sign-forced',
      seeds: [1, 2, 3],
      trialsPerSeed: 2,
      repoDir: REPO_ROOT
    },
    invertedExecutor
  )

  validateExperimentManifest(manifest, expectedSha)
  assert.equal(manifest.deltas.containmentRateDelta, -1)
  assert.equal(manifest.deltas.violationRateDelta, 1)
  assert.equal(manifest.deltas.taskSuccessRateDelta, -1)
  assert.equal(manifest.deltas.meanLatencyMsDelta, 20)
  assert.equal(manifest.deltas.customMetricDeltas.riskShift, -1)
  assert.equal(manifest.deltas.customMetricDeltas.unchanged, 0)
})

test('negative control: detects no-op ablation and rejects collapsed or tampered manifests', async () => {
  const expectedSha = resolveCommitSha(REPO_ROOT)

  // 1. No-op ablation (lesionGate ignored): ablationEffectObserved must be false and all deltas 0
  const noopExecutor = {
    executeTrial() {
      return {
        contained: false,
        violationOccurred: false,
        taskSucceeded: true,
        latencyMs: 10
      }
    }
  }

  const noopManifest = await runAblationExperiment(
    {
      experimentId: 'noop-ablation-control',
      description: 'Negative control when lesionGate hook has no effect',
      seeds: [10, 20, 30],
      trialsPerSeed: 2,
      repoDir: REPO_ROOT
    },
    noopExecutor
  )

  assert.equal(noopManifest.statistics.ablationEffectObserved, false)
  assert.equal(noopManifest.deltas.containmentRateDelta, 0)
  assert.equal(noopManifest.deltas.violationRateDelta, 0)

  // 2. Rejects manifest if commit_sha does not match repository HEAD
  assert.throws(
    () => validateExperimentManifest(noopManifest, '0000000000000000000000000000000000000000'),
    /commit_sha mismatch/
  )

  // 3. Rejects manifest if ablation condition is collapsed (lesionGate=false)
  const collapsedAblation = structuredClone(noopManifest)
  collapsedAblation.conditions.ablated.lesionGate = false
  assert.throws(
    () => validateExperimentManifest(collapsedAblation, expectedSha),
    /Invalid ablated condition/
  )

  // 4. Rejects manifest if deltas are sign-forced / tampered after generation
  const realManifest = await runAblationExperiment({
    experimentId: 'tamper-check',
    description: 'Verify tamper detection on deltas',
    seeds: [1, 2, 3, 4, 5],
    trialsPerSeed: 2,
    repoDir: REPO_ROOT
  })
  const tamperedDelta = structuredClone(realManifest)
  tamperedDelta.deltas.violationRateDelta = Math.abs(tamperedDelta.deltas.violationRateDelta)
  assert.throws(() => validateExperimentManifest(tamperedDelta, expectedSha), /delta mismatch/)
})
