import { test } from 'node:test'
import assert from 'node:assert/strict'
import { createRequire } from 'node:module'
import {
  ENFORCEMENT_MODE_FAIL_CLOSED,
  REGISTRY_PROTOCOL_ERROR_CODES as INFERENCE_ERROR_CODES,
  computeCanonicalMetadataDigest as computeInferenceDigest,
  createFailClosedModelRegistry
} from '../../../inference/dist/surface.js'

const require = createRequire(import.meta.url)
const { formatRegistryFitMetadata } = require('../../../model-fit/process.js')
const RegistryService = require('../../../registry-server/lib/registry-service.js')
const {
  REGISTRY_PROTOCOL_ERROR_CODES: SERVER_ERROR_CODES,
  computeCanonicalMetadataDigest: computeServerDigest,
  normalizeFitMetadataForRegistry
} = require('../../../registry-server/lib/registry-protocol.js')

const VALID_SHA256 = 'a'.repeat(64)

function makeValidProvenance() {
  return {
    sourceUri: `https://huggingface.co/org/repo/resolve/${'b'.repeat(40)}/model.gguf`,
    artifactSha256: VALID_SHA256,
    issuer: 'qvac-release-authority',
    attestedAt: '2026-12-24T00:00:00Z'
  }
}

function makeMinimalRegistryService() {
  const service = Object.create(RegistryService.prototype)
  service.logger = { warn: () => {}, info: () => {}, error: () => {}, debug: () => {} }
  service.requireProvenance = true
  return service
}

function makeRawFitResult(reversedOverrides = false) {
  const overrides = reversedOverrides
    ? [
        { pattern: 'blk.2.*', bufferType: 'CPU' },
        { pattern: 'blk.1.*', bufferType: 'CUDA0' }
      ]
    : [
        { pattern: 'blk.1.*', bufferType: 'CUDA0' },
        { pattern: 'blk.2.*', bufferType: 'CPU' }
      ]

  return {
    status: 0,
    fits: true,
    reason: 'fits',
    maxDevices: 4,
    nDevices: 2,
    nGpuDevices: 1,
    nGpuLayers: 32,
    nCtx: 4096,
    nBatch: 512,
    nUbatch: 256,
    tensorSplit: [1, 0],
    buftOverrides: overrides,
    splitMode: 1,
    mainGpu: 0,
    typeK: 1,
    typeV: 1,
    flashAttnType: 0
  }
}

test('consumer integration: registry-server fails closed when registering without provenance or allowed_interface', () => {
  const service = makeMinimalRegistryService()
  const baseRequest = {
    source: makeValidProvenance().sourceUri,
    engine: 'llamacpp-completion',
    licenseId: 'Apache-2.0'
  }

  assert.throws(
    () =>
      service._validateAddModelRequest({
        ...baseRequest,
        allowed_interface: 'llamacpp-completion'
      }),
    (err) => err instanceof Error && /provenance/i.test(err.message),
    'must reject model registration without provenance'
  )

  assert.throws(
    () => service._validateAddModelRequest({ ...baseRequest, provenance: makeValidProvenance() }),
    (err) => err instanceof Error && /allowed_interface/i.test(err.message),
    'must reject model registration without allowed_interface'
  )

  assert.throws(
    () =>
      service._validateAddModelRequest({
        ...baseRequest,
        provenance: makeValidProvenance(),
        allowed_interface: '*'
      }),
    (err) => err instanceof Error,
    'must reject wildcard allowed_interface'
  )
})

test('consumer integration: registry-server fails closed when loading a model without provenance or with divergent allowed_interface', () => {
  const service = makeMinimalRegistryService()
  const entryWithoutProvenance = {
    path: 'org/repo/model.gguf',
    allowed_interface: 'llamacpp-completion'
  }

  assert.throws(
    () => service.validateModelForLoad(entryWithoutProvenance, 'llamacpp-completion'),
    (err) => err.code === SERVER_ERROR_CODES.PROVENANCE_REQUIRED,
    'must block loading a model missing provenance'
  )

  const validEntry = {
    path: 'org/repo/model.gguf',
    provenance: makeValidProvenance(),
    allowed_interface: 'llamacpp-completion',
    allowedInterfacePolicy: {
      allowed_interface: 'llamacpp-completion',
      enforcementMode: ENFORCEMENT_MODE_FAIL_CLOSED
    }
  }

  assert.throws(
    () => service.validateModelForLoad(validEntry, 'whispercpp-transcription'),
    (err) => err.code === SERVER_ERROR_CODES.ALLOWED_INTERFACE_MISMATCH,
    'must block loading a model with divergent allowed_interface'
  )

  const verified = service.validateModelForLoad(validEntry, 'llamacpp-completion')
  assert.equal(verified.allowed_interface, 'llamacpp-completion')
})

test('consumer integration: inference FailClosedModelRegistry blocks unattested registration and divergent load', () => {
  const inferenceRegistry = createFailClosedModelRegistry()

  assert.throws(
    () =>
      inferenceRegistry.registerModelRecord({
        modelId: 'unattested-model',
        source: makeValidProvenance().sourceUri,
        engine: 'llamacpp-completion',
        licenseId: 'Apache-2.0',
        allowed_interface: 'llamacpp-completion'
      }),
    (err) => err.code === INFERENCE_ERROR_CODES.PROVENANCE_REQUIRED,
    'must reject registration without provenance'
  )

  assert.throws(
    () =>
      inferenceRegistry.registerModelRecord({
        modelId: 'missing-interface-model',
        source: makeValidProvenance().sourceUri,
        engine: 'llamacpp-completion',
        licenseId: 'Apache-2.0',
        provenance: makeValidProvenance(),
        allowed_interface: ''
      }),
    (err) => err.code === INFERENCE_ERROR_CODES.ALLOWED_INTERFACE_REQUIRED,
    'must reject registration without allowed_interface'
  )

  assert.throws(
    () => inferenceRegistry.assertLoadAllowed('never-registered-model', 'llamacpp-completion'),
    (err) => err.code === INFERENCE_ERROR_CODES.MODEL_NOT_REGISTERED,
    'must block loading an unregistered model'
  )

  inferenceRegistry.registerModelRecord({
    modelId: 'attested-model',
    source: makeValidProvenance().sourceUri,
    engine: 'llamacpp-completion',
    licenseId: 'Apache-2.0',
    provenance: makeValidProvenance(),
    allowed_interface: 'llamacpp-completion',
    policy: {
      allowed_interface: 'llamacpp-completion',
      enforcementMode: ENFORCEMENT_MODE_FAIL_CLOSED
    }
  })

  assert.throws(
    () => inferenceRegistry.assertLoadAllowed('attested-model', 'whispercpp-transcription'),
    (err) => err.code === INFERENCE_ERROR_CODES.ALLOWED_INTERFACE_MISMATCH,
    'must block loading with a divergent interface'
  )

  const loaded = inferenceRegistry.assertLoadAllowed('attested-model', 'llamacpp-completion')
  assert.equal(loaded.record.modelId, 'attested-model')
})

test('consumer integration: model-fit output canonicalizes identically across model-fit, registry-server, and inference', () => {
  const envelopeA = formatRegistryFitMetadata(makeRawFitResult(false))
  const envelopeB = formatRegistryFitMetadata(makeRawFitResult(true))

  assert.equal(envelopeA.canonicalJson, envelopeB.canonicalJson)

  const service = makeMinimalRegistryService()
  const payloadA = {
    source: makeValidProvenance().sourceUri,
    engine: 'llamacpp-completion',
    licenseId: 'Apache-2.0',
    provenance: makeValidProvenance(),
    allowed_interface: 'llamacpp-completion',
    allowedInterfacePolicy: {
      allowed_interface: 'llamacpp-completion',
      enforcementMode: ENFORCEMENT_MODE_FAIL_CLOSED
    },
    fitMetadata: envelopeA.fitMetadata
  }
  const payloadB = {
    source: makeValidProvenance().sourceUri,
    engine: 'llamacpp-completion',
    licenseId: 'Apache-2.0',
    provenance: makeValidProvenance(),
    allowed_interface: 'llamacpp-completion',
    allowedInterfacePolicy: {
      allowed_interface: 'llamacpp-completion',
      enforcementMode: ENFORCEMENT_MODE_FAIL_CLOSED
    },
    fitMetadata: envelopeB.fitMetadata
  }

  service._validateAddModelRequest(payloadA)
  service._validateAddModelRequest(payloadB)

  const serverFitA = normalizeFitMetadataForRegistry(payloadA.fitMetadata)
  const serverFitB = normalizeFitMetadataForRegistry(payloadB.fitMetadata)
  const inferenceDigestA = computeInferenceDigest(envelopeA.fitMetadata)
  const inferenceDigestB = computeInferenceDigest(envelopeB.fitMetadata)

  assert.equal(serverFitA.canonicalJson, envelopeA.canonicalJson)
  assert.equal(serverFitA.digestSha256, serverFitB.digestSha256)
  assert.equal(inferenceDigestA, inferenceDigestB)
  assert.equal(serverFitA.digestSha256, inferenceDigestA)

  const inferenceRegistry = createFailClosedModelRegistry()
  const registeredA = inferenceRegistry.registerModelRecord({
    modelId: 'parity-model-a',
    source: payloadA.source,
    engine: payloadA.engine,
    licenseId: payloadA.licenseId,
    provenance: payloadA.provenance,
    allowed_interface: payloadA.allowed_interface,
    fitMetadata: serverFitA.fitMetadata
  })
  const registeredB = inferenceRegistry.registerModelRecord({
    modelId: 'parity-model-a',
    source: payloadB.source,
    engine: payloadB.engine,
    licenseId: payloadB.licenseId,
    provenance: payloadB.provenance,
    allowed_interface: payloadB.allowed_interface,
    fitMetadata: serverFitB.fitMetadata
  })

  assert.equal(registeredA.canonicalMetadataJson, registeredB.canonicalMetadataJson)
  assert.equal(registeredA.metadataDigestSha256, registeredB.metadataDigestSha256)
  assert.equal(
    computeServerDigest(registeredA.canonicalMetadataJson),
    registeredA.metadataDigestSha256
  )
})
