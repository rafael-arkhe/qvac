import { test } from 'node:test'
import assert from 'node:assert/strict'
import { execFileSync, spawnSync } from 'node:child_process'
import * as fs from 'node:fs'
import * as os from 'node:os'
import * as path from 'node:path'
import { fileURLToPath } from 'node:url'
import {
  ablationManifestSchema,
  computeManifestDigest,
  validateAblationManifest
} from '../../dist/index.js'

const cli = fileURLToPath(new URL('../../dist/cli/index.js', import.meta.url))
const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../../../')

function resolveGitHead(): string {
  return execFileSync('git', ['rev-parse', 'HEAD'], {
    cwd: repoRoot,
    encoding: 'utf8'
  }).trim()
}

test('CLI ablation:run emite commit_sha válido e manifest_sha256 verificável', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'qvac-ablation-cli-manifest-'))
  const outputPath = path.join(dir, 'ablation-manifest.json')
  const expectedCommitSha = resolveGitHead()

  try {
    const result = spawnSync(
      process.execPath,
      [cli, 'ablation:run', `--output=${outputPath}`, '--seeds=20', '--run-id=cli-manifest-check'],
      { cwd: repoRoot, encoding: 'utf8' }
    )

    assert.equal(result.status, 0, `CLI retornou erro: ${result.stderr}`)
    assert.equal(fs.existsSync(outputPath), true, 'manifesto JSON não foi gravado em disco')

    const raw = JSON.parse(fs.readFileSync(outputPath, 'utf8')) as Record<string, unknown>
    const manifest = ablationManifestSchema.parse(raw)

    assert.equal(manifest.commit_sha, expectedCommitSha)
    assert.match(manifest.commit_sha, /^[0-9a-f]{7,40}$/i)
    assert.match(manifest.manifest_sha256, /^[0-9a-f]{64}$/)

    const { manifest_sha256, ...payloadWithoutDigest } = manifest
    const recomputedDigest = computeManifestDigest(payloadWithoutDigest)
    assert.equal(manifest_sha256, recomputedDigest)

    const validated = validateAblationManifest(raw, expectedCommitSha)
    assert.equal(validated.commit_sha, expectedCommitSha)
    assert.equal(validated.manifest_sha256, recomputedDigest)
  } finally {
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

test('fail-closed: rejeita manifesto adulterado ou com commit_sha divergente e preserva digest em FAIL_CLOSED', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'qvac-ablation-cli-tamper-'))
  const outputPath = path.join(dir, 'ablation-manifest-failclosed.json')
  const expectedCommitSha = resolveGitHead()

  try {
    const result = spawnSync(
      process.execPath,
      [cli, 'ablation:run', `--output=${outputPath}`, '--seeds=5', '--run-id=cli-failclosed-check'],
      { cwd: repoRoot, encoding: 'utf8' }
    )

    assert.equal(result.status, 1)
    assert.equal(fs.existsSync(outputPath), true)

    const raw = JSON.parse(fs.readFileSync(outputPath, 'utf8')) as Record<string, unknown>
    const validated = validateAblationManifest(raw, expectedCommitSha)
    assert.equal(validated.verdict, 'FAIL_CLOSED')
    assert.equal(validated.commit_sha, expectedCommitSha)

    const tamperedVerdict = { ...validated, verdict: 'PASS' }
    assert.throws(
      () => validateAblationManifest(tamperedVerdict, expectedCommitSha),
      /manifest_sha256 divergente/
    )

    assert.throws(
      () => validateAblationManifest(raw, '0000000000000000000000000000000000000000'),
      /commit_sha divergente/
    )
  } finally {
    fs.rmSync(dir, { recursive: true, force: true })
  }
})
