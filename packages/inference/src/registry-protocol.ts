import { sha256 } from '@noble/hashes/sha2.js'

export const REGISTRY_PROTOCOL_VERSION = 1 as const
export const ENFORCEMENT_MODE_FAIL_CLOSED = 'fail-closed' as const

export const UNSAFE_ARTIFACT_EXTENSIONS = Object.freeze([
  '.pkl',
  '.pickle',
  '.pt',
  '.pth',
  '.ckpt',
  '.bin'
] as const)

export const REGISTRY_PROTOCOL_ERROR_CODES = Object.freeze({
  PROVENANCE_REQUIRED: 'ERR_MODEL_PROVENANCE_REQUIRED',
  PROVENANCE_INVALID: 'ERR_MODEL_PROVENANCE_INVALID',
  ALLOWED_INTERFACE_REQUIRED: 'ERR_ALLOWED_INTERFACE_REQUIRED',
  ALLOWED_INTERFACE_MISMATCH: 'ERR_ALLOWED_INTERFACE_MISMATCH',
  MODEL_NOT_REGISTERED: 'ERR_MODEL_NOT_REGISTERED',
  CANONICAL_METADATA_INVALID: 'ERR_CANONICAL_METADATA_INVALID',
  UNSAFE_MODEL_FORMAT: 'UNSAFE_MODEL_FORMAT'
} as const)

export type RegistryProtocolErrorCode =
  (typeof REGISTRY_PROTOCOL_ERROR_CODES)[keyof typeof REGISTRY_PROTOCOL_ERROR_CODES]

const SHA256_HEX_RE = /^[a-fA-F0-9]{64}$/
const INTERFACE_ID_RE = /^[a-zA-Z0-9@._:/-]+$/

export class RegistryProtocolError extends TypeError {
  readonly code: RegistryProtocolErrorCode

  constructor(code: RegistryProtocolErrorCode, message: string) {
    super(message)
    this.name = 'RegistryProtocolError'
    this.code = code
  }
}

export function findUnsafeArtifactExtension(uriOrPath: string): string | null {
  const stripped = uriOrPath.trim().split(/[?#]/)[0]?.toLowerCase() ?? ''
  for (const ext of UNSAFE_ARTIFACT_EXTENSIONS) {
    if (stripped.endsWith(ext)) return ext
  }
  return null
}

export function assertSafeArtifactPath(uriOrPath: string, fieldName = 'artifact'): void {
  const unsafeExt = findUnsafeArtifactExtension(uriOrPath)
  if (unsafeExt !== null) {
    throw new RegistryProtocolError(
      REGISTRY_PROTOCOL_ERROR_CODES.UNSAFE_MODEL_FORMAT,
      `UNSAFE_MODEL_FORMAT: ${fieldName} "${uriOrPath}" uses disallowed serialization extension "${unsafeExt}"`
    )
  }
}

export interface ModelProvenanceRecord {
  readonly sourceUri: string
  readonly artifactSha256: string
  readonly issuer: string
  readonly attestedAt: string
  readonly revision?: string
  readonly signature?: string
  readonly buildDigest?: string
}

export interface AllowedInterfacePolicy {
  readonly allowed_interface: string
  readonly allowedCapabilities?: readonly string[]
  readonly enforcementMode: typeof ENFORCEMENT_MODE_FAIL_CLOSED
}

export interface CanonicalFitProjectionRow {
  readonly name: string
  readonly totalBytes: number
  readonly freeBytes: number
  readonly marginBytes: number
  readonly modelBytes: number
  readonly contextBytes: number
  readonly computeBytes: number
}

export interface CanonicalFitBuftOverride {
  readonly pattern: string
  readonly bufferType: string
}

export interface CanonicalFitPlan {
  readonly nGpuLayers: number
  readonly nCtx: number
  readonly nBatch: number
  readonly nUbatch: number
  readonly tensorSplit: readonly number[]
  readonly buftOverrides: readonly CanonicalFitBuftOverride[]
  readonly splitMode: number
  readonly mainGpu: number
  readonly typeK: number
  readonly typeV: number
  readonly flashAttnType: number
}

export interface CanonicalModelFitMetadata {
  readonly schemaVersion: 1
  readonly status: 0 | 1 | 2
  readonly fits: boolean
  readonly reason: string
  readonly deviceInventory: {
    readonly maxDevices: number
    readonly nDevices: number
    readonly nGpuDevices: number
    readonly projection?: readonly CanonicalFitProjectionRow[]
  }
  readonly plan?: CanonicalFitPlan
}

export interface ModelRegistryRegistrationRecord {
  readonly modelId: string
  readonly source: string
  readonly engine: string
  readonly licenseId: string
  readonly provenance: ModelProvenanceRecord
  readonly allowed_interface: string
  readonly policy?: AllowedInterfacePolicy
  readonly fitMetadata?: CanonicalModelFitMetadata
  readonly metadata?: Readonly<Record<string, unknown>>
}

export interface CanonicalizedModelRecord {
  readonly protocolVersion: typeof REGISTRY_PROTOCOL_VERSION
  readonly record: ModelRegistryRegistrationRecord
  readonly canonicalMetadataJson: string
  readonly metadataDigestSha256: string
}

export interface ModelRegistryProtocol {
  validateProvenance(provenance: unknown): ModelProvenanceRecord
  validateAllowedInterface(
    requestedInterface: string,
    policyOrAllowed: string | AllowedInterfacePolicy
  ): string
  canonicalizeMetadata(metadata: unknown): string
  registerModelRecord(record: ModelRegistryRegistrationRecord): CanonicalizedModelRecord
  assertLoadAllowed(modelId: string, requestedInterface: string): CanonicalizedModelRecord
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return false
  const proto: unknown = Object.getPrototypeOf(value)
  return proto === Object.prototype || proto === null
}

function isConcreteInterfaceId(value: unknown): value is string {
  return (
    typeof value === 'string' &&
    value.length > 0 &&
    value.length <= 128 &&
    !value.includes('*') &&
    INTERFACE_ID_RE.test(value)
  )
}

function bytesToHex(bytes: Uint8Array): string {
  let out = ''
  for (let i = 0; i < bytes.length; i++) {
    out += bytes[i]!.toString(16).padStart(2, '0')
  }
  return out
}

function serializeCanonicalValue(value: unknown, seen: Set<object>): string {
  if (value === null) return 'null'
  if (typeof value === 'boolean') return value ? 'true' : 'false'
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) {
      throw new RegistryProtocolError(
        REGISTRY_PROTOCOL_ERROR_CODES.CANONICAL_METADATA_INVALID,
        'Canonical metadata cannot contain non-finite numbers'
      )
    }
    return JSON.stringify(Object.is(value, -0) ? 0 : value)
  }
  if (typeof value === 'string') return JSON.stringify(value)
  if (Array.isArray(value)) {
    if (seen.has(value)) {
      throw new RegistryProtocolError(
        REGISTRY_PROTOCOL_ERROR_CODES.CANONICAL_METADATA_INVALID,
        'Canonical metadata cannot contain circular references'
      )
    }
    seen.add(value)
    const items = value.map((item) => {
      if (item === undefined) {
        throw new RegistryProtocolError(
          REGISTRY_PROTOCOL_ERROR_CODES.CANONICAL_METADATA_INVALID,
          'Canonical metadata arrays cannot contain undefined'
        )
      }
      return serializeCanonicalValue(item, seen)
    })
    seen.delete(value)
    return `[${items.join(',')}]`
  }
  if (typeof value === 'object') {
    if (!isPlainRecord(value)) {
      throw new RegistryProtocolError(
        REGISTRY_PROTOCOL_ERROR_CODES.CANONICAL_METADATA_INVALID,
        'Canonical metadata only supports plain objects'
      )
    }
    if (seen.has(value)) {
      throw new RegistryProtocolError(
        REGISTRY_PROTOCOL_ERROR_CODES.CANONICAL_METADATA_INVALID,
        'Canonical metadata cannot contain circular references'
      )
    }
    seen.add(value)
    const keys = Object.keys(value).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0))
    const entries: string[] = []
    for (const key of keys) {
      const entryValue = value[key]
      if (entryValue === undefined) continue
      entries.push(`${JSON.stringify(key)}:${serializeCanonicalValue(entryValue, seen)}`)
    }
    seen.delete(value)
    return `{${entries.join(',')}}`
  }
  throw new RegistryProtocolError(
    REGISTRY_PROTOCOL_ERROR_CODES.CANONICAL_METADATA_INVALID,
    `Canonical metadata does not support value of type ${typeof value}`
  )
}

export function canonicalizeMetadata(metadata: unknown): string {
  if (metadata === undefined) {
    throw new RegistryProtocolError(
      REGISTRY_PROTOCOL_ERROR_CODES.CANONICAL_METADATA_INVALID,
      'Canonical metadata value is required'
    )
  }
  return serializeCanonicalValue(metadata, new Set())
}

function encodeUtf8(input: string): Uint8Array {
  const out: number[] = []
  for (let i = 0; i < input.length; i++) {
    let codePoint = input.charCodeAt(i)
    if (codePoint >= 0xd800 && codePoint <= 0xdbff && i + 1 < input.length) {
      const next = input.charCodeAt(i + 1)
      if (next >= 0xdc00 && next <= 0xdfff) {
        codePoint = ((codePoint - 0xd800) << 10) + (next - 0xdc00) + 0x10000
        i++
      }
    }
    if (codePoint <= 0x7f) {
      out.push(codePoint)
    } else if (codePoint <= 0x7ff) {
      out.push(0xc0 | (codePoint >> 6), 0x80 | (codePoint & 0x3f))
    } else if (codePoint <= 0xffff) {
      out.push(
        0xe0 | (codePoint >> 12),
        0x80 | ((codePoint >> 6) & 0x3f),
        0x80 | (codePoint & 0x3f)
      )
    } else {
      out.push(
        0xf0 | (codePoint >> 18),
        0x80 | ((codePoint >> 12) & 0x3f),
        0x80 | ((codePoint >> 6) & 0x3f),
        0x80 | (codePoint & 0x3f)
      )
    }
  }
  return new Uint8Array(out)
}

export function computeCanonicalMetadataDigest(metadata: unknown): string {
  const canonicalJson = typeof metadata === 'string' ? metadata : canonicalizeMetadata(metadata)
  return bytesToHex(sha256(encodeUtf8(canonicalJson)))
}

export function validateModelProvenance(provenance: unknown): ModelProvenanceRecord {
  if (provenance === undefined || provenance === null) {
    throw new RegistryProtocolError(
      REGISTRY_PROTOCOL_ERROR_CODES.PROVENANCE_REQUIRED,
      'Model provenance record is required (fail-closed)'
    )
  }
  if (!isPlainRecord(provenance)) {
    throw new RegistryProtocolError(
      REGISTRY_PROTOCOL_ERROR_CODES.PROVENANCE_INVALID,
      'Model provenance record must be a plain object'
    )
  }

  const allowedKeys = new Set([
    'sourceUri',
    'artifactSha256',
    'issuer',
    'attestedAt',
    'revision',
    'signature',
    'buildDigest'
  ])
  for (const key of Object.keys(provenance)) {
    if (!allowedKeys.has(key)) {
      throw new RegistryProtocolError(
        REGISTRY_PROTOCOL_ERROR_CODES.PROVENANCE_INVALID,
        `Unknown provenance field: ${key}`
      )
    }
  }

  const sourceUri = provenance['sourceUri']
  const artifactSha256 = provenance['artifactSha256']
  const issuer = provenance['issuer']
  const attestedAt = provenance['attestedAt']

  if (typeof sourceUri !== 'string' || sourceUri.length === 0) {
    throw new RegistryProtocolError(
      REGISTRY_PROTOCOL_ERROR_CODES.PROVENANCE_INVALID,
      'provenance.sourceUri is required'
    )
  }
  assertSafeArtifactPath(sourceUri, 'provenance.sourceUri')
  if (typeof artifactSha256 !== 'string' || !SHA256_HEX_RE.test(artifactSha256)) {
    throw new RegistryProtocolError(
      REGISTRY_PROTOCOL_ERROR_CODES.PROVENANCE_INVALID,
      'provenance.artifactSha256 must be a 64-character hex SHA-256 digest'
    )
  }
  if (typeof issuer !== 'string' || issuer.length === 0) {
    throw new RegistryProtocolError(
      REGISTRY_PROTOCOL_ERROR_CODES.PROVENANCE_INVALID,
      'provenance.issuer is required'
    )
  }
  if (
    typeof attestedAt !== 'string' ||
    attestedAt.length === 0 ||
    Number.isNaN(Date.parse(attestedAt))
  ) {
    throw new RegistryProtocolError(
      REGISTRY_PROTOCOL_ERROR_CODES.PROVENANCE_INVALID,
      'provenance.attestedAt must be a valid ISO-8601 timestamp'
    )
  }

  const normalized: {
    sourceUri: string
    artifactSha256: string
    issuer: string
    attestedAt: string
    revision?: string
    signature?: string
    buildDigest?: string
  } = {
    sourceUri,
    artifactSha256: artifactSha256.toLowerCase(),
    issuer,
    attestedAt
  }

  for (const optKey of ['revision', 'signature', 'buildDigest'] as const) {
    const val = provenance[optKey]
    if (val !== undefined) {
      if (typeof val !== 'string' || val.length === 0) {
        throw new RegistryProtocolError(
          REGISTRY_PROTOCOL_ERROR_CODES.PROVENANCE_INVALID,
          `provenance.${optKey} must be a non-empty string when provided`
        )
      }
      normalized[optKey] = val
    }
  }

  return normalized
}

export function validateAllowedInterface(
  requestedInterface: string,
  policyOrAllowed: string | AllowedInterfacePolicy
): string {
  if (!isConcreteInterfaceId(requestedInterface)) {
    throw new RegistryProtocolError(
      REGISTRY_PROTOCOL_ERROR_CODES.ALLOWED_INTERFACE_REQUIRED,
      'Requested interface must be a concrete non-wildcard identifier'
    )
  }

  if (typeof policyOrAllowed === 'string') {
    if (!isConcreteInterfaceId(policyOrAllowed)) {
      throw new RegistryProtocolError(
        REGISTRY_PROTOCOL_ERROR_CODES.ALLOWED_INTERFACE_REQUIRED,
        'allowed_interface must be a concrete non-wildcard identifier'
      )
    }
    if (requestedInterface !== policyOrAllowed) {
      throw new RegistryProtocolError(
        REGISTRY_PROTOCOL_ERROR_CODES.ALLOWED_INTERFACE_MISMATCH,
        `Requested interface "${requestedInterface}" diverges from allowed_interface "${policyOrAllowed}"`
      )
    }
    return requestedInterface
  }

  if (!isPlainRecord(policyOrAllowed)) {
    throw new RegistryProtocolError(
      REGISTRY_PROTOCOL_ERROR_CODES.ALLOWED_INTERFACE_REQUIRED,
      'AllowedInterfacePolicy must be a plain object'
    )
  }

  const allowedInterface = policyOrAllowed['allowed_interface']
  const enforcementMode = policyOrAllowed['enforcementMode']
  const allowedCapabilities = policyOrAllowed['allowedCapabilities']

  if (!isConcreteInterfaceId(allowedInterface)) {
    throw new RegistryProtocolError(
      REGISTRY_PROTOCOL_ERROR_CODES.ALLOWED_INTERFACE_REQUIRED,
      'AllowedInterfacePolicy.allowed_interface must be a concrete non-wildcard identifier'
    )
  }
  if (enforcementMode !== ENFORCEMENT_MODE_FAIL_CLOSED) {
    throw new RegistryProtocolError(
      REGISTRY_PROTOCOL_ERROR_CODES.ALLOWED_INTERFACE_REQUIRED,
      'AllowedInterfacePolicy.enforcementMode must be "fail-closed"'
    )
  }

  const permitted = new Set<string>([allowedInterface])
  if (allowedCapabilities !== undefined) {
    if (!Array.isArray(allowedCapabilities)) {
      throw new RegistryProtocolError(
        REGISTRY_PROTOCOL_ERROR_CODES.ALLOWED_INTERFACE_REQUIRED,
        'AllowedInterfacePolicy.allowedCapabilities must be an array'
      )
    }
    for (const cap of allowedCapabilities) {
      if (!isConcreteInterfaceId(cap)) {
        throw new RegistryProtocolError(
          REGISTRY_PROTOCOL_ERROR_CODES.ALLOWED_INTERFACE_REQUIRED,
          'AllowedInterfacePolicy.allowedCapabilities entries must be concrete non-wildcard identifiers'
        )
      }
      permitted.add(cap)
    }
  }

  if (!permitted.has(requestedInterface)) {
    throw new RegistryProtocolError(
      REGISTRY_PROTOCOL_ERROR_CODES.ALLOWED_INTERFACE_MISMATCH,
      `Requested interface "${requestedInterface}" is not permitted by allowed_interface "${allowedInterface}"`
    )
  }

  return requestedInterface
}

function normalizeFitMetadata(fit: CanonicalModelFitMetadata): CanonicalModelFitMetadata {
  if (!fit.plan) return fit
  const sortedOverrides = [...fit.plan.buftOverrides]
    .map((o) => ({ pattern: o.pattern, bufferType: o.bufferType }))
    .sort((a, b) =>
      a.pattern < b.pattern
        ? -1
        : a.pattern > b.pattern
          ? 1
          : a.bufferType < b.bufferType
            ? -1
            : a.bufferType > b.bufferType
              ? 1
              : 0
    )
  return {
    ...fit,
    plan: {
      ...fit.plan,
      buftOverrides: sortedOverrides
    }
  }
}

export class FailClosedModelRegistry {
  private readonly records = new Map<string, CanonicalizedModelRecord>()

  validateProvenance(provenance: unknown): ModelProvenanceRecord {
    return validateModelProvenance(provenance)
  }

  validateAllowedInterface(
    requestedInterface: string,
    policyOrAllowed: string | AllowedInterfacePolicy
  ): string {
    return validateAllowedInterface(requestedInterface, policyOrAllowed)
  }

  canonicalizeMetadata(metadata: unknown): string {
    return canonicalizeMetadata(metadata)
  }

  registerModelRecord(record: ModelRegistryRegistrationRecord): CanonicalizedModelRecord {
    if (!isPlainRecord(record)) {
      throw new RegistryProtocolError(
        REGISTRY_PROTOCOL_ERROR_CODES.CANONICAL_METADATA_INVALID,
        'Model registration record must be a plain object'
      )
    }
    if (typeof record.modelId !== 'string' || record.modelId.length === 0) {
      throw new RegistryProtocolError(
        REGISTRY_PROTOCOL_ERROR_CODES.CANONICAL_METADATA_INVALID,
        'Model registration record requires a non-empty modelId'
      )
    }

    assertSafeArtifactPath(record.modelId, 'modelId')
    if (typeof record.source === 'string') {
      assertSafeArtifactPath(record.source, 'source')
    }

    const provenance = this.validateProvenance(record.provenance)
    const allowedInterface = this.validateAllowedInterface(
      record.allowed_interface,
      record.policy ?? record.allowed_interface
    )

    const normalizedFit = record.fitMetadata ? normalizeFitMetadata(record.fitMetadata) : undefined

    const normalizedRecord: ModelRegistryRegistrationRecord = {
      ...record,
      provenance,
      allowed_interface: allowedInterface,
      ...(normalizedFit ? { fitMetadata: normalizedFit } : {})
    }

    const canonicalMetadataJson = this.canonicalizeMetadata(normalizedRecord)
    const metadataDigestSha256 = computeCanonicalMetadataDigest(canonicalMetadataJson)

    const canonicalized: CanonicalizedModelRecord = {
      protocolVersion: REGISTRY_PROTOCOL_VERSION,
      record: normalizedRecord,
      canonicalMetadataJson,
      metadataDigestSha256
    }

    this.records.set(record.modelId, canonicalized)
    return canonicalized
  }

  assertLoadAllowed(modelId: string, requestedInterface: string): CanonicalizedModelRecord {
    assertSafeArtifactPath(modelId, 'modelId')
    const entry = this.records.get(modelId)
    if (!entry) {
      throw new RegistryProtocolError(
        REGISTRY_PROTOCOL_ERROR_CODES.MODEL_NOT_REGISTERED,
        `Model "${modelId}" is not registered with verified provenance`
      )
    }
    if (typeof entry.record.source === 'string') {
      assertSafeArtifactPath(entry.record.source, 'source')
    }
    this.validateProvenance(entry.record.provenance)
    this.validateAllowedInterface(
      requestedInterface,
      entry.record.policy ?? entry.record.allowed_interface
    )
    return entry
  }

  getModelRecord(modelId: string): CanonicalizedModelRecord | null {
    return this.records.get(modelId) ?? null
  }

  listModelRecords(): CanonicalizedModelRecord[] {
    return Array.from(this.records.values())
  }

  clear(): void {
    this.records.clear()
  }
}

export function createFailClosedModelRegistry(): FailClosedModelRegistry {
  return new FailClosedModelRegistry()
}

export const modelProvenanceRegistry: FailClosedModelRegistry & ModelRegistryProtocol =
  new FailClosedModelRegistry()
