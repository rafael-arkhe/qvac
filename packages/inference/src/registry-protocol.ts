export const REGISTRY_PROTOCOL_VERSION = 1 as const
export const ENFORCEMENT_MODE_FAIL_CLOSED = 'fail-closed' as const

export const REGISTRY_PROTOCOL_ERROR_CODES = Object.freeze({
  PROVENANCE_REQUIRED: 'ERR_MODEL_PROVENANCE_REQUIRED',
  PROVENANCE_INVALID: 'ERR_MODEL_PROVENANCE_INVALID',
  ALLOWED_INTERFACE_REQUIRED: 'ERR_ALLOWED_INTERFACE_REQUIRED',
  ALLOWED_INTERFACE_MISMATCH: 'ERR_ALLOWED_INTERFACE_MISMATCH',
  MODEL_NOT_REGISTERED: 'ERR_MODEL_NOT_REGISTERED',
  CANONICAL_METADATA_INVALID: 'ERR_CANONICAL_METADATA_INVALID'
} as const)

export type RegistryProtocolErrorCode =
  (typeof REGISTRY_PROTOCOL_ERROR_CODES)[keyof typeof REGISTRY_PROTOCOL_ERROR_CODES]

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
