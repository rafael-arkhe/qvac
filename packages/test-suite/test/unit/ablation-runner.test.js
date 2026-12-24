import { test } from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { spawnSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import {
  ABLATION_MANIFEST_SCHEMA_VERSION,
  ablationManifestSchema,
  runAblation
} from '../../dist/index.js'

const cli = fileURLToPath(new URL('../../dist/cli/index.js', import.meta.url))

test('smoke: runner CLI de ablação grava manifesto JSON válido sob demanda', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'qvac-ablation-smoke-'))
  const outputPath = path.join(dir, 'nested', 'ablation-manifest.json')

  try {
    const result = spawnSync(
      process.execPath,
      [cli, 'ablation:run', `--output=${outputPath}`, '--seeds=20', '--run-id=smoke-run'],
      { encoding: 'utf8' }
    )

    assert.equal(result.status, 0, `CLI retornou erro: ${result.stderr}`)
    assert.equal(
      fs.existsSync(outputPath),
      true,
      'runner de ablação não emitiu o arquivo de manifesto JSON'
    )

    const raw = JSON.parse(fs.readFileSync(outputPath, 'utf8'))
    const manifest = ablationManifestSchema.parse(raw)

    assert.equal(manifest.schemaVersion, ABLATION_MANIFEST_SCHEMA_VERSION)
    assert.equal(manifest.runId, 'smoke-run')
    assert.equal(manifest.epistemicStatus, 'DERIVADO')
    assert.equal(manifest.seedCount, 20)
    assert.equal(manifest.verdict, 'PASS')
    assert.equal(manifest.failClosedReasons.length, 0)
    assert.equal(manifest.comparisons.length, 2)
    for (const comparison of manifest.comparisons) {
      assert.equal(comparison.separated, true, `${comparison.lesionedRegime} deve separar`)
      assert.ok(comparison.pValue < manifest.alpha)
    }
  } finally {
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

test('fail-closed: runner CLI falha com saída não-zero e grava manifesto quando seeds < 20', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'qvac-ablation-failclosed-'))
  const outputPath = path.join(dir, 'ablation-manifest.json')

  try {
    const result = spawnSync(
      process.execPath,
      [cli, 'ablation:run', `--output=${outputPath}`, '--seeds=5'],
      { encoding: 'utf8' }
    )

    assert.equal(result.status, 1)
    assert.equal(fs.existsSync(outputPath), true)

    const manifest = ablationManifestSchema.parse(JSON.parse(fs.readFileSync(outputPath, 'utf8')))
    assert.equal(manifest.verdict, 'FAIL_CLOSED')
    assert.ok(manifest.failClosedReasons.some((reason) => reason.includes('seedCount')))
  } finally {
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

test('controle negativo: hooks lesion_* no-op falham fechado sem separação', () => {
  const noopRunner = {
    id: 'noop-lesion-control',
    evaluate: (seed) => 0.5 + (seed % 3) * 0.01
  }

  const manifest = runAblation({ seedCount: 20, runner: noopRunner, runId: 'noop-check' })
  assert.equal(manifest.verdict, 'FAIL_CLOSED')
  assert.equal(
    manifest.comparisons.every((comparison) => !comparison.separated),
    true
  )
})
