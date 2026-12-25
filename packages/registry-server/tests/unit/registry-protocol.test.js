'use strict'

const test = require('brittle')
const RegistryService = require('../../lib/registry-service')
const {
  REGISTRY_PROTOCOL_ERROR_CODES,
  UNSAFE_ARTIFACT_EXTENSIONS,
  failClosedAddModelRequestSchema,
  canonicalizeMetadata,
  computeCanonicalMetadataDigest,
  validateModelProvenance,
  validateAllowedInterface,
  normalizeFitMetadataForRegistry,
  createRegistryProtocol
} = require('../../lib/registry-protocol')

const VALID_SHA256 = 'a'.repeat(64)

const VALID_PROVENANCE = {
  sourceUri: 'https://huggingface.co/org/repo/resolve/' + 'b'.repeat(40) + '/model.gguf',
  artifactSha256: VALID_SHA256,
  issuer: 'qvac-release-authority',
  attestedAt: '2026-12-24T00:00:00Z'
}

const VALID_POLICY = {
  allowed_interface: 'llamacpp-completion',
  enforcementMode: 'fail-closed'
}

const VALID_FIT_METADATA = {
  schemaVersion: 1,
  status: 0,
  fits: true,
  reason: 'fits',
  deviceInventory: {
    maxDevices: 4,
    nDevices: 2,
    nGpuDevices: 1
  },
  plan: {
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
    flashAttnType: 0
  }
}

function createMinimalService(opts = {}) {
  const service = Object.create(RegistryService.prototype)
  service.logger = { warn: () => {}, info: () => {}, error: () => {}, debug: () => {} }
  service.requireProvenance = opts.requireProvenance !== false
  return service
}

test('failClosedAddModelRequestSchema rejects missing provenance or allowed_interface', (t) => {
  const base = {
    source: VALID_PROVENANCE.sourceUri,
    engine: 'llamacpp-completion',
    licenseId: 'Apache-2.0'
  }

  t.absent(failClosedAddModelRequestSchema.safeParse(base).success, 'rejects missing both')
  t.absent(
    failClosedAddModelRequestSchema.safeParse({ ...base, provenance: VALID_PROVENANCE }).success,
    'rejects missing allowed_interface'
  )
  t.absent(
    failClosedAddModelRequestSchema.safeParse({
      ...base,
      allowed_interface: 'llamacpp-completion'
    }).success,
    'rejects missing provenance'
  )
  t.ok(
    failClosedAddModelRequestSchema.safeParse({
      ...base,
      provenance: VALID_PROVENANCE,
      allowed_interface: 'llamacpp-completion',
      allowedInterfacePolicy: VALID_POLICY,
      fitMetadata: VALID_FIT_METADATA
    }).success,
    'accepts valid fail-closed registration payload'
  )
})

function assertThrows(t, fn, message) {
  let threw = false
  try {
    fn()
  } catch {
    threw = true
  }
  t.ok(threw, message)
}

test('RegistryService._validateAddModelRequest fails closed on missing provenance or divergent allowed_interface', (t) => {
  const service = createMinimalService()

  assertThrows(
    t,
    () => {
      service._validateAddModelRequest({
        source: VALID_PROVENANCE.sourceUri,
        engine: 'llamacpp-completion',
        licenseId: 'Apache-2.0',
        allowed_interface: 'llamacpp-completion'
      })
    },
    'rejects missing provenance'
  )

  assertThrows(
    t,
    () => {
      service._validateAddModelRequest({
        source: VALID_PROVENANCE.sourceUri,
        engine: 'llamacpp-completion',
        licenseId: 'Apache-2.0',
        provenance: VALID_PROVENANCE,
        allowed_interface: 'llamacpp-embedding',
        allowedInterfacePolicy: VALID_POLICY
      })
    },
    'rejects divergent allowed_interface vs policy'
  )

  assertThrows(
    t,
    () => {
      service._validateAddModelRequest(
        {
          source: VALID_PROVENANCE.sourceUri,
          engine: 'llamacpp-completion',
          licenseId: 'Apache-2.0',
          provenance: VALID_PROVENANCE,
          allowed_interface: 'llamacpp-completion'
        },
        { expectedInterface: 'llamacpp-embedding' }
      )
    },
    'rejects divergent expectedInterface'
  )

  service._validateAddModelRequest(
    {
      source: VALID_PROVENANCE.sourceUri,
      engine: 'llamacpp-completion',
      licenseId: 'Apache-2.0',
      provenance: VALID_PROVENANCE,
      allowed_interface: 'llamacpp-completion',
      allowedInterfacePolicy: VALID_POLICY,
      fitMetadata: VALID_FIT_METADATA
    },
    { expectedInterface: 'llamacpp-completion' }
  )
  t.pass('accepts valid registration')
})

test('RegistryService.validateModelForLoad blocks missing provenance and interface mismatch', (t) => {
  const service = createMinimalService()

  assertThrows(
    t,
    () =>
      service.validateModelForLoad(
        { allowed_interface: 'llamacpp-completion' },
        'llamacpp-completion'
      ),
    'rejects missing provenance on load'
  )

  assertThrows(
    t,
    () =>
      service.validateModelForLoad(
        {
          provenance: VALID_PROVENANCE,
          allowed_interface: 'llamacpp-completion',
          allowedInterfacePolicy: VALID_POLICY
        },
        'whispercpp-transcription'
      ),
    'rejects divergent interface on load'
  )

  const verified = service.validateModelForLoad(
    {
      provenance: VALID_PROVENANCE,
      allowed_interface: 'llamacpp-completion',
      allowedInterfacePolicy: VALID_POLICY
    },
    'llamacpp-completion'
  )
  t.is(verified.allowed_interface, 'llamacpp-completion')
  t.is(verified.provenance.artifactSha256, VALID_SHA256)
})

test('RegistryService._buildModelEntry attaches deterministic canonicalMetadata and digest', (t) => {
  const service = createMinimalService()
  const sourceInfo = { path: 'org/repo/model.gguf', protocol: 'hf' }
  const metadata = { checksum: VALID_SHA256 }
  const pointer = { blockOffset: 0, blockLength: 1, byteOffset: 0, byteLength: 1024 }
  const blobsCoreKey = Buffer.alloc(32, 1)

  const entryA = service._buildModelEntry(
    {
      source: VALID_PROVENANCE.sourceUri,
      engine: 'llamacpp-completion',
      licenseId: 'Apache-2.0',
      tags: ['b', 'a'],
      provenance: VALID_PROVENANCE,
      allowed_interface: 'llamacpp-completion',
      allowedInterfacePolicy: VALID_POLICY,
      fitMetadata: VALID_FIT_METADATA
    },
    sourceInfo,
    metadata,
    pointer,
    blobsCoreKey
  )

  const entryB = service._buildModelEntry(
    {
      allowed_interface: 'llamacpp-completion',
      licenseId: 'Apache-2.0',
      engine: 'llamacpp-completion',
      source: VALID_PROVENANCE.sourceUri,
      tags: ['a', 'b'],
      fitMetadata: {
        ...VALID_FIT_METADATA,
        plan: {
          ...VALID_FIT_METADATA.plan,
          buftOverrides: [...VALID_FIT_METADATA.plan.buftOverrides].reverse()
        }
      },
      allowedInterfacePolicy: {
        enforcementMode: 'fail-closed',
        allowed_interface: 'llamacpp-completion'
      },
      provenance: {
        attestedAt: VALID_PROVENANCE.attestedAt,
        issuer: VALID_PROVENANCE.issuer,
        artifactSha256: VALID_SHA256.toUpperCase(),
        sourceUri: VALID_PROVENANCE.sourceUri
      }
    },
    sourceInfo,
    metadata,
    pointer,
    blobsCoreKey
  )

  t.is(entryA.canonicalMetadata, entryB.canonicalMetadata)
  t.is(entryA.metadataDigestSha256, entryB.metadataDigestSha256)
  t.is(entryA.fitMetadata.plan.buftOverrides[0].pattern, 'blk.1.*')
})

test('registry protocol canonicalization, fit normalization, and assertLoadAllowed', (t) => {
  const digestA = computeCanonicalMetadataDigest(canonicalizeMetadata({ z: 1, a: { d: 2, c: 3 } }))
  const digestB = computeCanonicalMetadataDigest(canonicalizeMetadata({ a: { c: 3, d: 2 }, z: 1 }))
  t.is(digestA, digestB)

  const normalized = normalizeFitMetadataForRegistry({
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
    buftOverrides: [
      { pattern: 'blk.2.*', bufferType: 'CPU' },
      { pattern: 'blk.1.*', bufferType: 'CUDA0' }
    ],
    splitMode: 1,
    mainGpu: 0,
    typeK: 1,
    typeV: 1,
    flashAttnType: 0
  })
  t.is(normalized.fitMetadata.schemaVersion, 1)
  t.is(normalized.fitMetadata.plan.buftOverrides[0].pattern, 'blk.1.*')

  const protocol = createRegistryProtocol()
  assertThrows(t, () => validateModelProvenance(undefined), 'rejects undefined provenance')
  assertThrows(
    t,
    () => validateAllowedInterface('*', 'llamacpp-completion'),
    'rejects wildcard interface'
  )

  protocol.registerModelRecord({
    modelId: 'model-1',
    source: VALID_PROVENANCE.sourceUri,
    engine: 'llamacpp-completion',
    licenseId: 'Apache-2.0',
    provenance: VALID_PROVENANCE,
    allowed_interface: 'llamacpp-completion',
    policy: VALID_POLICY,
    fitMetadata: normalized.fitMetadata
  })

  const loaded = protocol.assertLoadAllowed('model-1', 'llamacpp-completion')
  t.is(loaded.record.allowed_interface, 'llamacpp-completion')

  try {
    protocol.assertLoadAllowed('model-1', 'llamacpp-embedding')
    t.fail('expected mismatch error')
  } catch (err) {
    t.is(err.code, REGISTRY_PROTOCOL_ERROR_CODES.ALLOWED_INTERFACE_MISMATCH)
  }
})

test('registry protocol rejects unsafe artifact serialization extensions fail-closed', (t) => {
  t.alike(UNSAFE_ARTIFACT_EXTENSIONS, ['.pkl', '.pickle', '.pt', '.pth', '.ckpt', '.bin'])
  const protocol = createRegistryProtocol()

  for (const ext of UNSAFE_ARTIFACT_EXTENSIONS) {
    const unsafeUri = `https://huggingface.co/org/repo/resolve/${'b'.repeat(40)}/model${ext}`

    try {
      validateModelProvenance({ ...VALID_PROVENANCE, sourceUri: unsafeUri })
      t.fail(`expected validateModelProvenance to reject ${ext}`)
    } catch (err) {
      t.is(err.code, REGISTRY_PROTOCOL_ERROR_CODES.UNSAFE_ARTIFACT_FORMAT)
    }

    t.absent(
      failClosedAddModelRequestSchema.safeParse({
        source: unsafeUri,
        engine: 'llamacpp-completion',
        licenseId: 'Apache-2.0',
        provenance: VALID_PROVENANCE,
        allowed_interface: 'llamacpp-completion'
      }).success,
      `failClosedAddModelRequestSchema rejects ${ext} source`
    )

    try {
      protocol.registerModelRecord({
        modelId: `unsafe-${ext}`,
        source: unsafeUri,
        engine: 'llamacpp-completion',
        licenseId: 'Apache-2.0',
        provenance: VALID_PROVENANCE,
        allowed_interface: 'llamacpp-completion',
        policy: VALID_POLICY
      })
      t.fail(`expected registerModelRecord to reject ${ext}`)
    } catch (err) {
      t.is(err.code, REGISTRY_PROTOCOL_ERROR_CODES.UNSAFE_ARTIFACT_FORMAT)
    }
  }
})
