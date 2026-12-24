'use strict'

const { z } = require('zod')

const REGISTRY_PROTOCOL_VERSION = 1
const ENFORCEMENT_MODE_FAIL_CLOSED = 'fail-closed'

const REGISTRY_PROTOCOL_ERROR_CODES = Object.freeze({
  PROVENANCE_REQUIRED: 'ERR_MODEL_PROVENANCE_REQUIRED',
  PROVENANCE_INVALID: 'ERR_MODEL_PROVENANCE_INVALID',
  ALLOWED_INTERFACE_REQUIRED: 'ERR_ALLOWED_INTERFACE_REQUIRED',
  ALLOWED_INTERFACE_MISMATCH: 'ERR_ALLOWED_INTERFACE_MISMATCH',
  MODEL_NOT_REGISTERED: 'ERR_MODEL_NOT_REGISTERED',
  CANONICAL_METADATA_INVALID: 'ERR_CANONICAL_METADATA_INVALID'
})

const SHA256_HEX_RE = /^[a-fA-F0-9]{64}$/
const INTERFACE_ID_RE = /^[a-zA-Z0-9@._:/-]+$/

/**
 * @typedef {Object} ModelProvenanceRecord
 * @property {string} sourceUri
 * @property {string} artifactSha256
 * @property {string} issuer
 * @property {string} attestedAt
 * @property {string} [revision]
 * @property {string} [signature]
 * @property {string} [buildDigest]
 */

/**
 * @typedef {Object} AllowedInterfacePolicy
 * @property {string} allowed_interface
 * @property {string[]} [allowedCapabilities]
 * @property {'fail-closed'} enforcementMode
 */

/**
 * @typedef {Object} ModelRegistryProtocol
 * @property {(provenance: unknown) => ModelProvenanceRecord} validateProvenance
 * @property {(requestedInterface: string, policyOrAllowed: string | AllowedInterfacePolicy) => string} validateAllowedInterface
 * @property {(metadata: unknown) => string} canonicalizeMetadata
 * @property {(record: Record<string, unknown>) => Record<string, unknown>} registerModelRecord
 * @property {(modelId: string, requestedInterface: string) => Record<string, unknown>} assertLoadAllowed
 */

const allowedInterfaceIdentifierSchema = z
  .string()
  .min(1, 'allowed_interface is required')
  .max(128, 'allowed_interface exceeds maximum length')
  .refine(
    (value) => !value.includes('*') && INTERFACE_ID_RE.test(value),
    'allowed_interface must be a concrete non-wildcard interface identifier'
  )

const modelProvenanceRecordSchema = z
  .object({
    sourceUri: z.string().min(1, 'provenance.sourceUri is required'),
    artifactSha256: z
      .string()
      .regex(SHA256_HEX_RE, 'provenance.artifactSha256 must be a 64-character hex SHA-256 digest'),
    issuer: z.string().min(1, 'provenance.issuer is required'),
    attestedAt: z
      .string()
      .min(1, 'provenance.attestedAt is required')
      .refine((value) => !Number.isNaN(Date.parse(value)), {
        message: 'provenance.attestedAt must be a valid ISO-8601 timestamp'
      }),
    revision: z.string().min(1).optional(),
    signature: z.string().min(1).optional(),
    buildDigest: z.string().min(1).optional()
  })
  .strict()

const allowedInterfacePolicySchema = z
  .object({
    allowed_interface: allowedInterfaceIdentifierSchema,
    allowedCapabilities: z.array(allowedInterfaceIdentifierSchema).optional(),
    enforcementMode: z.literal(ENFORCEMENT_MODE_FAIL_CLOSED)
  })
  .strict()

const canonicalFitProjectionRowSchema = z
  .object({
    name: z.string().min(1),
    totalBytes: z.number().finite(),
    freeBytes: z.number().finite(),
    marginBytes: z.number().finite(),
    modelBytes: z.number().finite(),
    contextBytes: z.number().finite(),
    computeBytes: z.number().finite()
  })
  .strict()

const canonicalFitBuftOverrideSchema = z
  .object({
    pattern: z.string(),
    bufferType: z.string()
  })
  .strict()

const canonicalFitPlanSchema = z
  .object({
    nGpuLayers: z.number().finite(),
    nCtx: z.number().finite(),
    nBatch: z.number().finite(),
    nUbatch: z.number().finite(),
    tensorSplit: z.array(z.number().finite()),
    buftOverrides: z.array(canonicalFitBuftOverrideSchema),
    splitMode: z.number().finite(),
    mainGpu: z.number().finite(),
    typeK: z.number().finite(),
    typeV: z.number().finite(),
    flashAttnType: z.number().finite()
  })
  .strict()

const canonicalFitMetadataSchema = z
  .object({
    schemaVersion: z.literal(1),
    status: z.union([z.literal(0), z.literal(1), z.literal(2)]),
    fits: z.boolean(),
    reason: z.string().min(1),
    deviceInventory: z
      .object({
        maxDevices: z.number().finite(),
        nDevices: z.number().finite(),
        nGpuDevices: z.number().finite(),
        projection: z.array(canonicalFitProjectionRowSchema).optional()
      })
      .strict(),
    plan: canonicalFitPlanSchema.optional()
  })
  .strict()

module.exports = {
  REGISTRY_PROTOCOL_VERSION,
  ENFORCEMENT_MODE_FAIL_CLOSED,
  REGISTRY_PROTOCOL_ERROR_CODES,
  SHA256_HEX_RE,
  INTERFACE_ID_RE,
  allowedInterfaceIdentifierSchema,
  modelProvenanceRecordSchema,
  allowedInterfacePolicySchema,
  canonicalFitProjectionRowSchema,
  canonicalFitBuftOverrideSchema,
  canonicalFitPlanSchema,
  canonicalFitMetadataSchema
}
