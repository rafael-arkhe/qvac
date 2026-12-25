'use strict'

const assert = require('node:assert/strict')
const fs = require('node:fs')
const os = require('node:os')
const path = require('node:path')
const test = require('node:test')

const {
  FIT_PROCESS_PROTOCOL_VERSION,
  encodeFitProcessRequest,
  encodeFitLlamaProcessRequest,
  resolveFitProcessRunnerPath,
  formatRegistryFitMetadata,
  toCanonicalRegistryFitMetadata
} = require('../../process')

test('resolves the runner with Node-native absolute path semantics', () => {
  const resolved = resolveFitProcessRunnerPath()

  assert.equal(resolved, require.resolve('../../process-runner.js'))
  assert.equal(path.isAbsolute(resolved), true)
  assert.equal(path.basename(resolved), 'process-runner.js')
})

test('loads without resolving the runner so unsupported hosts can opt out first', () => {
  const scratch = fs.mkdtempSync(path.join(os.tmpdir(), 'model-fit-process-'))
  try {
    const isolated = path.join(scratch, 'process.js')
    fs.copyFileSync(require.resolve('../../process.js'), isolated)

    const loaded = require(isolated)

    assert.equal(loaded.FIT_PROCESS_PROTOCOL_VERSION, FIT_PROCESS_PROTOCOL_VERSION)
    assert.throws(() => loaded.resolveFitProcessRunnerPath(), { code: 'MODULE_NOT_FOUND' })
  } finally {
    fs.rmSync(scratch, { recursive: true, force: true })
  }
})

test('formatRegistryFitMetadata produces deterministic canonical registry metadata', () => {
  const fitA = {
    status: 0,
    fits: true,
    reason: 'fits',
    nGpuLayers: 32,
    nCtx: 4096,
    nBatch: 512,
    nUbatch: 256,
    tensorSplit: [1, 0],
    buftOverrides: [
      { pattern: 'blk.2.*', bufferType: 'CPU' },
      { pattern: 'blk.1.*', bufferType: 'CUDA0' }
    ],
    splitMode: 1,
    mainGpu: 0,
    typeK: 1,
    typeV: 1,
    flashAttnType: 0,
    maxDevices: 4,
    nDevices: 2,
    nGpuDevices: 1
  }
  const fitB = {
    nGpuDevices: 1,
    nDevices: 2,
    maxDevices: 4,
    flashAttnType: 0,
    typeV: 1,
    typeK: 1,
    mainGpu: 0,
    splitMode: 1,
    buftOverrides: [
      { bufferType: 'CUDA0', pattern: 'blk.1.*' },
      { bufferType: 'CPU', pattern: 'blk.2.*' }
    ],
    tensorSplit: [1, 0],
    nUbatch: 256,
    nBatch: 512,
    nCtx: 4096,
    nGpuLayers: 32,
    reason: 'fits',
    fits: true,
    status: 0
  }

  const envA = formatRegistryFitMetadata(fitA)
  const envB = formatRegistryFitMetadata(fitB)
  assert.equal(envA.canonicalJson, envB.canonicalJson)
  assert.deepEqual(envA.fitMetadata, envB.fitMetadata)
  assert.equal(envA.fitMetadata.schemaVersion, 1)
  assert.equal(envA.fitMetadata.plan.buftOverrides[0].pattern, 'blk.1.*')
})

test('toCanonicalRegistryFitMetadata fails closed on malformed fit results', () => {
  assert.throws(() => toCanonicalRegistryFitMetadata(null), TypeError)
  assert.throws(
    () =>
      toCanonicalRegistryFitMetadata({
        status: 0,
        fits: true,
        reason: 'fits',
        maxDevices: 1,
        nDevices: 1,
        nGpuDevices: 0
      }),
    TypeError
  )
})

test('encodeFitProcessRequest and encodeFitLlamaProcessRequest reject unsafe serialization extensions with UNSAFE_MODEL_FORMAT', () => {
  for (const ext of ['.pkl', '.pickle', '.pt', '.pth', '.ckpt', '.bin']) {
    const modelPath = `/models/weights${ext}`
    assert.throws(
      () => encodeFitProcessRequest({ modelPath }),
      (err) => err instanceof TypeError && err.code === 'UNSAFE_MODEL_FORMAT'
    )
    assert.throws(
      () => encodeFitLlamaProcessRequest('completion', { modelPath, params: {} }),
      (err) => err instanceof TypeError && err.code === 'UNSAFE_MODEL_FORMAT'
    )
  }
})
