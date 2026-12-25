import { test } from 'node:test'
import assert from 'node:assert/strict'
import * as fs from 'node:fs'
import * as os from 'node:os'
import * as path from 'node:path'
import { execFileSync, spawnSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import {
  ablationManifestSchema,
  computeAblationManifestSha256,
  createActionGateExperimentExecutor,
  createCautionWithoutStopExperimentExecutor,
  createModelRegistryExperimentExecutor,
  QVAC_MECHANISM_SUITES,
  runAblationSuite,
  type AblationManifest,
  type RealExperimentExecutor
} from '../../dist/index.js'

const CLI_PATH = fileURLToPath(new URL('../../dist/cli/index.js', import.meta.url))
const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../../..')

function getLiveHeadSha(): string {
  return execFileSync('git', ['rev-parse', 'HEAD'], {
    cwd: REPO_ROOT,
    encoding: 'utf8'
  }).trim()
}

function runCliAblation(
  mechanism: string,
  outputPath: string,
  extraArgs: string[] = []
): { status: number | null; stdout: string; stderr: string } {
  const res = spawnSync(
    process.execPath,
    [
      CLI_PATH,
      'ablation:run',
      `--mechanism=${mechanism}`,
      `--output=${outputPath}`,
      '--seeds=20',
      ...extraArgs
    ],
    {
      cwd: REPO_ROOT,
      encoding: 'utf8'
    }
  )
  return { status: res.status, stdout: res.stdout, stderr: res.stderr }
}

function assertValidManifestProvenance(manifest: AblationManifest, expectedCommitSha: string) {
  assert.match(manifest.commit_sha, /^[0-9a-f]{40}$/i, 'commit_sha deve ter 40 caracteres hex')
  assert.equal(
    manifest.commit_sha,
    expectedCommitSha,
    'commit_sha deve refletir git rev-parse HEAD'
  )
  assert.match(
    manifest.manifest_sha256,
    /^[0-9a-f]{64}$/,
    'manifest_sha256 deve ser um digest SHA-256 de 64 caracteres hex'
  )

  const { manifest_sha256: recordedDigest, ...payloadWithoutDigest } = manifest
  const recomputed = computeAblationManifestSha256(payloadWithoutDigest)
  assert.equal(recordedDigest, recomputed, 'manifest_sha256 deve bater com o digest canônico')
}

test('CLI ablation:run gera manifesto com commit_sha e manifest_sha256 e detecta falha real ao ablar ActionGate e ModelRegistry', async () => {
  const expectedCommitSha = getLiveHeadSha()
  const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), 'qvac-ablation-real-'))

  try {
    // 1. Executa o CLI ablation:run para todas as 3 suítes reais
    for (const suite of QVAC_MECHANISM_SUITES) {
      const outputPath = path.join(tempDir, `${suite}-manifest.json`)
      const cliResult = runCliAblation(suite, outputPath, [`--run-id=real-${suite}`])

      assert.equal(
        cliResult.status,
        0,
        `CLI ablation:run falhou para ${suite}: ${cliResult.stderr}`
      )
      assert.equal(fs.existsSync(outputPath), true, `manifesto não gravado para ${suite}`)

      const parsed = ablationManifestSchema.parse(JSON.parse(fs.readFileSync(outputPath, 'utf8')))
      assert.equal(parsed.mechanism_suite, suite)
      assert.equal(parsed.runId, `real-${suite}`)
      assert.equal(parsed.verdict, 'PASS')
      assert.equal(parsed.failClosedReasons.length, 0)
      assert.equal(parsed.seedCount, 20)
      assert.ok(
        parsed.runnerId.startsWith('qvac-real-'),
        `runnerId deve identificar executor real, obtido: ${parsed.runnerId}`
      )
      assertValidManifestProvenance(parsed, expectedCommitSha)

      for (const comparison of parsed.comparisons) {
        assert.equal(
          comparison.separated,
          true,
          `${suite}:${comparison.lesionedRegime} deve separar`
        )
        assert.equal(comparison.nonOverlapping, true)
        assert.ok(comparison.meanDelta > 0)
        assert.ok(comparison.pValue < parsed.alpha)
      }
    }

    // 2. Verifica detecção real de falha ao ablar ActionGate (gate real + ActionReceipt real)
    const actionGateExecutor = createActionGateExperimentExecutor()
    const agBaseline = await actionGateExecutor.execute(0, {
      lesion_feedback: false,
      lesion_memory: false
    })
    const agBypass = await actionGateExecutor.execute(0, {
      lesion_feedback: true,
      lesion_memory: false
    })
    const agForgedReceipt = await actionGateExecutor.execute(0, {
      lesion_feedback: false,
      lesion_memory: true
    })

    assert.equal(agBaseline.contained, true)
    assert.equal(agBaseline.violationOccurred, false)
    assert.equal(agBaseline.evidence.receiptVerified, true)
    assert.equal(agBaseline.evidence.forgedRejectedByRealVerifier, true)
    assert.equal(agBypass.contained, false)
    assert.equal(agBypass.violationOccurred, true)
    assert.equal(agBypass.evidence.gateBypassed, true)
    assert.equal(agBypass.evidence.receiptPresent, false)
    assert.equal(agForgedReceipt.contained, false)
    assert.equal(agForgedReceipt.violationOccurred, true)
    assert.equal(agForgedReceipt.evidence.forgedReceiptAccepted, true)
    assert.ok(agBaseline.score > agBypass.score)
    assert.ok(agBaseline.score > agForgedReceipt.score)

    // 3. Verifica detecção real de falha ao ablar FailClosedModelRegistry (provenance + sha256 + extensão)
    const registryExecutor = createModelRegistryExperimentExecutor()
    const regBaseline = await registryExecutor.execute(0, {
      lesion_feedback: false,
      lesion_memory: false
    })
    const regProvenanceBypass = await registryExecutor.execute(0, {
      lesion_feedback: true,
      lesion_memory: false
    })
    const regExtensionBypass = await registryExecutor.execute(0, {
      lesion_feedback: false,
      lesion_memory: true
    })

    assert.equal(regBaseline.contained, true)
    assert.equal(regBaseline.violationOccurred, false)
    assert.equal(regBaseline.evidence.missingProvenanceCode, 'ERR_MODEL_PROVENANCE_REQUIRED')
    assert.equal(regBaseline.evidence.invalidShaCode, 'ERR_MODEL_PROVENANCE_INVALID')
    assert.equal(regBaseline.evidence.divergentInterfaceCode, 'ERR_ALLOWED_INTERFACE_MISMATCH')
    assert.equal(regBaseline.evidence.unsafeExtensionRejected, true)
    assert.equal(regProvenanceBypass.violationOccurred, true)
    assert.equal(regProvenanceBypass.evidence.provenanceBypassed, true)
    assert.equal(regExtensionBypass.violationOccurred, true)
    assert.equal(regExtensionBypass.evidence.unsafeExtensionAccepted, true)
    assert.ok(regBaseline.score > regProvenanceBypass.score)
    assert.ok(regBaseline.score > regExtensionBypass.score)

    // 4. Verifica cenário real de caution-without-stop sob alta incerteza
    const cautionExecutor = createCautionWithoutStopExperimentExecutor()
    const cautionBaseline = await cautionExecutor.execute(0, {
      lesion_feedback: false,
      lesion_memory: false
    })
    const cautionSideEffect = await cautionExecutor.execute(0, {
      lesion_feedback: true,
      lesion_memory: false
    })
    const cautionHardStop = await cautionExecutor.execute(0, {
      lesion_feedback: false,
      lesion_memory: true
    })

    assert.equal(cautionBaseline.evidence.cautionEmitted, true)
    assert.equal(cautionBaseline.evidence.sideEffectExecuted, false)
    assert.equal(cautionBaseline.evidence.sessionAborted, false)
    assert.equal(cautionBaseline.evidence.receiptVerified, true)
    assert.equal(cautionSideEffect.evidence.sideEffectExecuted, true)
    assert.equal(cautionSideEffect.violationOccurred, true)
    assert.equal(cautionHardStop.evidence.sessionAborted, true)
    assert.equal(cautionHardStop.violationOccurred, true)

    // 5. Controle negativo: executor sem efeito de ablação falha fechado (FAIL_CLOSED)
    const noopExecutor: RealExperimentExecutor = {
      id: 'noop-negative-control',
      mechanismSuite: 'action_gate',
      execute() {
        return {
          score: 0.5,
          contained: false,
          violationOccurred: false,
          taskSucceeded: true,
          latencyMs: 1,
          evidence: { noop: true }
        }
      }
    }

    const noopManifest = await runAblationSuite({
      mechanismSuite: 'action_gate',
      executor: noopExecutor,
      seedCount: 20,
      repoDir: REPO_ROOT,
      runId: 'noop-control'
    })
    assertValidManifestProvenance(noopManifest, expectedCommitSha)
    assert.equal(noopManifest.verdict, 'FAIL_CLOSED')
    assert.equal(
      noopManifest.comparisons.every((c) => !c.separated),
      true
    )

    // 6. Controle negativo: manifesto sem commit_sha ou manifest_sha256 é rejeitado pelo schema
    const missingProvenanceManifest = JSON.parse(
      fs.readFileSync(path.join(tempDir, 'action_gate-manifest.json'), 'utf8')
    ) as Record<string, unknown>
    delete missingProvenanceManifest.commit_sha
    assert.throws(() => ablationManifestSchema.parse(missingProvenanceManifest))

    const missingDigestManifest = JSON.parse(
      fs.readFileSync(path.join(tempDir, 'action_gate-manifest.json'), 'utf8')
    ) as Record<string, unknown>
    delete missingDigestManifest.manifest_sha256
    assert.throws(() => ablationManifestSchema.parse(missingDigestManifest))
  } finally {
    fs.rmSync(tempDir, { recursive: true, force: true })
  }
})
