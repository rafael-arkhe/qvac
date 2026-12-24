import test from 'brittle'
import {
  ENFORCEMENT_MODE_FAIL_CLOSED,
  REGISTRY_PROTOCOL_ERROR_CODES,
  RegistryProtocolError,
  canonicalizeMetadata,
  computeCanonicalMetadataDigest,
  createFailClosedModelRegistry,
  enforceModelLoadWithProtocol,
  isFailClosedRegistryEnforcementEnabled,
  modelProvenanceRegistry,
  setFailClosedRegistryEnforcement,
  type AllowedInterfacePolicy,
  type ModelProvenanceRecord,
  type ModelRegistryRegistrationRecord
} from '@/registry'

const VALID_SHA = 'a'.repeat(64)

function makeValidProvenance(
  overrides: Partial<ModelProvenanceRecord> = {}
): ModelProvenanceRecord {
  return {
    sourceUri: 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF',
    artifactSha256: VALID_SHA,
    issuer: 'qvac-release-attestor',
    attestedAt: '2026-01-15T00:00:00Z',
    revision: 'main',
    ...overrides
  }
}

function makeValidRecord(
  overrides: Partial<ModelRegistryRegistrationRecord> = {}
): ModelRegistryRegistrationRecord {
  return {
    modelId: 'qwen-2.5-0.5b-q8',
    source: 'hf://Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q8_0.gguf',
    engine: 'llamacpp-completion',
    licenseId: 'apache-2.0',
    provenance: makeValidProvenance(),
    allowed_interface: 'llm',
    ...overrides
  }
}

function assertProtocolError(
  t: { fail: (msg?: string) => void; is: (a: unknown, b: unknown, msg?: string) => void },
  fn: () => void,
  expectedCode: string,
  label: string
) {
  try {
    fn()
    t.fail(`Expected ${expectedCode} (${label})`)
  } catch (err) {
    t.is(err instanceof RegistryProtocolError, true, `${label}: instanceof RegistryProtocolError`)
    t.is((err as RegistryProtocolError).code, expectedCode, `${label}: error code`)
  }
}

test('registerModelRecord rejects missing or invalid provenance (fail-closed)', (t) => {
  const reg = createFailClosedModelRegistry()

  const withoutProvenance = makeValidRecord() as unknown as Record<string, unknown>
  delete withoutProvenance['provenance']
  assertProtocolError(
    t,
    () => reg.registerModelRecord(withoutProvenance as unknown as ModelRegistryRegistrationRecord),
    REGISTRY_PROTOCOL_ERROR_CODES.PROVENANCE_REQUIRED,
    'missing provenance'
  )

  assertProtocolError(
    t,
    () =>
      reg.registerModelRecord(
        makeValidRecord({
          provenance: makeValidProvenance({ artifactSha256: 'not-a-sha256' })
        })
      ),
    REGISTRY_PROTOCOL_ERROR_CODES.PROVENANCE_INVALID,
    'malformed sha256'
  )

  assertProtocolError(
    t,
    () =>
      reg.registerModelRecord(
        makeValidRecord({
          provenance: makeValidProvenance({ attestedAt: 'not-a-date' })
        })
      ),
    REGISTRY_PROTOCOL_ERROR_CODES.PROVENANCE_INVALID,
    'invalid timestamp'
  )
})

test('registerModelRecord rejects missing, wildcard, or non-fail-closed allowed_interface', (t) => {
  const reg = createFailClosedModelRegistry()

  assertProtocolError(
    t,
    () => reg.registerModelRecord(makeValidRecord({ allowed_interface: '' })),
    REGISTRY_PROTOCOL_ERROR_CODES.ALLOWED_INTERFACE_REQUIRED,
    'empty allowed_interface'
  )

  assertProtocolError(
    t,
    () => reg.registerModelRecord(makeValidRecord({ allowed_interface: '*' })),
    REGISTRY_PROTOCOL_ERROR_CODES.ALLOWED_INTERFACE_REQUIRED,
    'wildcard allowed_interface'
  )

  assertProtocolError(
    t,
    () =>
      reg.registerModelRecord(
        makeValidRecord({
          policy: {
            allowed_interface: 'llm',
            enforcementMode: 'permissive' as unknown as typeof ENFORCEMENT_MODE_FAIL_CLOSED
          }
        })
      ),
    REGISTRY_PROTOCOL_ERROR_CODES.ALLOWED_INTERFACE_REQUIRED,
    'non-fail-closed policy'
  )
})

test('assertLoadAllowed blocks unregistered models and divergent allowed_interface', (t) => {
  const reg = createFailClosedModelRegistry()

  assertProtocolError(
    t,
    () => reg.assertLoadAllowed('unregistered-model', 'llm'),
    REGISTRY_PROTOCOL_ERROR_CODES.MODEL_NOT_REGISTERED,
    'unregistered model'
  )

  const policy: AllowedInterfacePolicy = {
    allowed_interface: 'llm',
    allowedCapabilities: ['llm-embedding'],
    enforcementMode: ENFORCEMENT_MODE_FAIL_CLOSED
  }
  reg.registerModelRecord(makeValidRecord({ policy }))

  const loadedLlm = reg.assertLoadAllowed('qwen-2.5-0.5b-q8', 'llm')
  t.is(loadedLlm.record.modelId, 'qwen-2.5-0.5b-q8')
  t.is(loadedLlm.record.allowed_interface, 'llm')

  const loadedEmbedding = reg.assertLoadAllowed('qwen-2.5-0.5b-q8', 'llm-embedding')
  t.is(loadedEmbedding.record.modelId, 'qwen-2.5-0.5b-q8')

  assertProtocolError(
    t,
    () => reg.assertLoadAllowed('qwen-2.5-0.5b-q8', 'whisper'),
    REGISTRY_PROTOCOL_ERROR_CODES.ALLOWED_INTERFACE_MISMATCH,
    'divergent interface'
  )
})

test('canonicalizeMetadata and digest are deterministic across key and buftOverrides order', (t) => {
  const metaA = { z: 1, a: { c: 3, b: 2 }, list: [1, 2, 3] }
  const metaB = { list: [1, 2, 3], a: { b: 2, c: 3 }, z: 1 }

  t.is(canonicalizeMetadata(metaA), canonicalizeMetadata(metaB))
  t.is(computeCanonicalMetadataDigest(metaA), computeCanonicalMetadataDigest(metaB))
  t.is(computeCanonicalMetadataDigest(metaA).length, 64)

  const regA = createFailClosedModelRegistry()
  const regB = createFailClosedModelRegistry()

  const fitA = {
    schemaVersion: 1 as const,
    status: 0 as const,
    fits: true,
    reason: 'fits',
    deviceInventory: { maxDevices: 1, nDevices: 1, nGpuDevices: 1 },
    plan: {
      nGpuLayers: 32,
      nCtx: 4096,
      nBatch: 512,
      nUbatch: 512,
      tensorSplit: [1],
      buftOverrides: [
        { pattern: 'blk.10.ffn', bufferType: 'CPU' },
        { pattern: 'blk.2.ffn', bufferType: 'CPU' }
      ],
      splitMode: 1,
      mainGpu: 0,
      typeK: 1,
      typeV: 1,
      flashAttnType: 1
    }
  }
  const fitB = {
    ...fitA,
    plan: {
      ...fitA.plan,
      buftOverrides: [
        { pattern: 'blk.2.ffn', bufferType: 'CPU' },
        { pattern: 'blk.10.ffn', bufferType: 'CPU' }
      ]
    }
  }

  const recA = regA.registerModelRecord(makeValidRecord({ fitMetadata: fitA }))
  const recB = regB.registerModelRecord(makeValidRecord({ fitMetadata: fitB }))

  t.is(recA.canonicalMetadataJson, recB.canonicalMetadataJson)
  t.is(recA.metadataDigestSha256, recB.metadataDigestSha256)
})

test('enforceModelLoadWithProtocol enforces fail-closed mode and registered allowed_interface', (t) => {
  modelProvenanceRegistry.clear()
  setFailClosedRegistryEnforcement(false)
  t.is(isFailClosedRegistryEnforcementEnabled(), false)

  // When enforcement is disabled and model is not registered, legacy behavior is preserved
  t.is(enforceModelLoadWithProtocol('unregistered-legacy', 'llm'), null)

  // When enforcement is enabled, unregistered models fail closed
  setFailClosedRegistryEnforcement(true)
  t.is(isFailClosedRegistryEnforcementEnabled(), true)
  assertProtocolError(
    t,
    () => enforceModelLoadWithProtocol('unregistered-strict', 'llm'),
    REGISTRY_PROTOCOL_ERROR_CODES.MODEL_NOT_REGISTERED,
    'strict unregistered load'
  )

  // Once registered, matching canonical interface (and its normalized alias) succeeds; divergent interface fails closed
  modelProvenanceRegistry.registerModelRecord(
    makeValidRecord({ modelId: 'attested-llm', allowed_interface: 'llamacpp-completion' })
  )
  const verified = enforceModelLoadWithProtocol('attested-llm', 'llm')
  t.is(verified?.record.modelId, 'attested-llm')
  const verifiedCanonical = enforceModelLoadWithProtocol('attested-llm', 'llamacpp-completion')
  t.is(verifiedCanonical?.record.modelId, 'attested-llm')

  assertProtocolError(
    t,
    () => enforceModelLoadWithProtocol('attested-llm', 'whisper'),
    REGISTRY_PROTOCOL_ERROR_CODES.ALLOWED_INTERFACE_MISMATCH,
    'strict divergent load'
  )

  // Even if strict flag is off, registered models still enforce their allowed_interface
  setFailClosedRegistryEnforcement(false)
  assertProtocolError(
    t,
    () => enforceModelLoadWithProtocol('attested-llm', 'whisper'),
    REGISTRY_PROTOCOL_ERROR_CODES.ALLOWED_INTERFACE_MISMATCH,
    'registered model divergent load'
  )

  modelProvenanceRegistry.clear()
})
