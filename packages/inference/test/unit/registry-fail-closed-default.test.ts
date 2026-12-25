import test from 'brittle'
import {
  REGISTRY_PROTOCOL_ERROR_CODES,
  RegistryProtocolError,
  UNSAFE_ARTIFACT_EXTENSIONS,
  enforceModelLoadWithProtocol,
  isFailClosedRegistryEnforcementEnabled,
  modelProvenanceRegistry,
  type ModelRegistryRegistrationRecord
} from '@/registry'
import { processRegistryModel } from '@/handlers/registry'
import { DEFAULT_DOWNLOAD_SECURITY_OPTIONS } from '@/handlers/load-model/types'
import type { QVACModelEntry } from '@qvac/registry-client'

const VALID_SHA = 'd'.repeat(64)

function makeValidRecord(
  overrides: Partial<ModelRegistryRegistrationRecord> = {}
): ModelRegistryRegistrationRecord {
  return {
    modelId: 'qwen-2.5-0.5b-q8.gguf',
    source: 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/model.gguf',
    engine: 'llamacpp-completion',
    licenseId: 'Apache-2.0',
    provenance: {
      sourceUri: 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/model.gguf',
      artifactSha256: VALID_SHA,
      issuer: 'qvac-release-attestor',
      attestedAt: '2026-12-24T00:00:00Z'
    },
    allowed_interface: 'llamacpp-completion',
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

test('ModelRegistry bloqueia registro sem provenance, sem sha256 ou com extensão .pkl por padrão (failClosedRegistryEnforcement=true)', (t) => {
  modelProvenanceRegistry.clear()

  // Default enforcement must be fail-closed without needing an explicit toggle
  t.is(
    isFailClosedRegistryEnforcementEnabled(),
    true,
    'failClosedRegistryEnforcement defaults to true'
  )
  t.is(DEFAULT_DOWNLOAD_SECURITY_OPTIONS.requireHttpChecksum, true)
  t.is(DEFAULT_DOWNLOAD_SECURITY_OPTIONS.requireSecureTransport, true)

  // Unregistered models fail closed by default
  assertProtocolError(
    t,
    () => enforceModelLoadWithProtocol('unregistered-model.gguf', 'llm'),
    REGISTRY_PROTOCOL_ERROR_CODES.MODEL_NOT_REGISTERED,
    'unregistered model blocked by default'
  )

  // Missing provenance is rejected
  const withoutProvenance = makeValidRecord() as unknown as Record<string, unknown>
  delete withoutProvenance['provenance']
  assertProtocolError(
    t,
    () =>
      modelProvenanceRegistry.registerModelRecord(
        withoutProvenance as unknown as ModelRegistryRegistrationRecord
      ),
    REGISTRY_PROTOCOL_ERROR_CODES.PROVENANCE_REQUIRED,
    'missing provenance blocked'
  )

  // Missing sha256 in processRegistryModel must not fall back to ''
  const missingShaModel = {
    path: 'hf/org/repo/model.gguf',
    source: 'hf',
    engine: 'llamacpp-completion',
    license: 'Apache-2.0',
    name: 'model',
    sizeBytes: 1234,
    tags: []
  } as unknown as QVACModelEntry
  t.is(
    processRegistryModel(missingShaModel),
    null,
    'processRegistryModel rejects entry missing sha256 instead of falling back to empty string'
  )

  // All unsafe serialization extensions are blocked deterministically with UNSAFE_MODEL_FORMAT
  t.alike(UNSAFE_ARTIFACT_EXTENSIONS, ['.pkl', '.pickle', '.pt', '.pth', '.ckpt', '.bin'])
  for (const ext of UNSAFE_ARTIFACT_EXTENSIONS) {
    assertProtocolError(
      t,
      () =>
        modelProvenanceRegistry.registerModelRecord(
          makeValidRecord({
            source: `https://example.com/weights${ext}`
          })
        ),
      REGISTRY_PROTOCOL_ERROR_CODES.UNSAFE_MODEL_FORMAT,
      `registerModelRecord blocks source ${ext}`
    )

    assertProtocolError(
      t,
      () =>
        modelProvenanceRegistry.registerModelRecord(
          makeValidRecord({
            provenance: {
              ...makeValidRecord().provenance,
              sourceUri: `https://example.com/weights${ext}?download=1`
            }
          })
        ),
      REGISTRY_PROTOCOL_ERROR_CODES.UNSAFE_MODEL_FORMAT,
      `registerModelRecord blocks provenance.sourceUri ${ext}`
    )

    assertProtocolError(
      t,
      () => enforceModelLoadWithProtocol(`/tmp/model${ext}`, 'llm'),
      REGISTRY_PROTOCOL_ERROR_CODES.UNSAFE_MODEL_FORMAT,
      `enforceModelLoadWithProtocol blocks modelId ${ext}`
    )

    const unsafeEntry = {
      ...missingShaModel,
      path: `hf/org/repo/model${ext}`,
      sha256: VALID_SHA
    } as unknown as QVACModelEntry
    t.is(processRegistryModel(unsafeEntry), null, `processRegistryModel blocks ${ext}`)
  }

  modelProvenanceRegistry.clear()
})
