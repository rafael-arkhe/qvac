'use strict'

const crypto = require('crypto')
const { z } = require('zod')
const { baseModelFields } = require('./model-schema')

const REGISTRY_PROTOCOL_VERSION = 1
const ENFORCEMENT_MODE_FAIL_CLOSED = 'fail-closed'

const REGISTRY_PROTOCOL_ERROR_CODES = Object.freeze({
  PROVENANCE_REQUIRED: 'ERR_MODEL_PROVENANCE_REQUIRED',
  PROVENANCE_INVALID: 'ERR_MODEL_PROVENANCE_INVALID',
  ALLOWED_INTERFACE_REQUIRED: 'ERR_ALLOWED_INTERFACE_REQUIRED',
  ALLOWED_INTERFACE_MISMATCH: 'ERR_ALLOWED_INTERFACE_MISMATCH',
  MODEL_NOT_REGISTERED: 'ERR_MODEL_NOT_REGISTERED',
  CANONICAL_METADATA_INVALID: 'ERR_CANONICAL_METADATA_INVALID',
  UNSAFE_ARTIFACT_FORMAT: 'ERR_UNSAFE_ARTIFACT_FORMAT'
})

const UNSAFE_ARTIFACT_EXTENSIONS = Object.freeze([
  '.pkl',
  '.pickle',
  '.pt',
  '.pth',
  '.ckpt',
  '.bin'
])

function findUnsafeArtifactExtension(artifactUri) {
  if (typeof artifactUri !== 'string') return null
  const trimmed = artifactUri.trim()
  if (!trimmed) return null

  let targetPath = trimmed
  try {
    const parsed = new URL(trimmed)
    targetPath = parsed.pathname
  } catch {
    targetPath = trimmed.split(/[?#]/)[0]
  }

  let decodedPath = targetPath
  try {
    decodedPath = decodeURIComponent(targetPath)
  } catch {
    decodedPath = targetPath
  }

  const candidates = [targetPath.toLowerCase(), decodedPath.toLowerCase()]
  for (const candidate of candidates) {
    for (const ext of UNSAFE_ARTIFACT_EXTENSIONS) {
      if (candidate.endsWith(ext)) {
        return ext
      }
    }
  }
  return null
}

function hasUnsafeArtifactExtension(artifactUri) {
  return findUnsafeArtifactExtension(artifactUri) !== null
}

function assertSafeArtifactUri(artifactUri, fieldName = 'source') {
  const unsafeExt = findUnsafeArtifactExtension(artifactUri)
  if (unsafeExt) {
    throw new RegistryProtocolError(
      REGISTRY_PROTOCOL_ERROR_CODES.UNSAFE_ARTIFACT_FORMAT,
      `${fieldName} uses disallowed unsafe serialization format "${unsafeExt}" (fail-closed)`
    )
  }
  return artifactUri
}

const SHA256_HEX_RE = /^[a-fA-F0-9]{64}$/
const INTERFACE_ID_RE = /^[a-zA-Z0-9@._:/-]+$/

class RegistryProtocolError extends TypeError {
  constructor(code, message) {
    super(message)
    this.name = 'RegistryProtocolError'
    this.code = code
  }
}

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
    sourceUri: z
      .string()
      .trim()
      .min(1, 'provenance.sourceUri is required')
      .refine(
        (value) => !hasUnsafeArtifactExtension(value),
        (value) => ({
          message: `provenance.sourceUri uses disallowed unsafe serialization format "${findUnsafeArtifactExtension(value)}"`
        })
      ),
    artifactSha256: z
      .string()
      .trim()
      .regex(SHA256_HEX_RE, 'provenance.artifactSha256 must be a 64-character hex SHA-256 digest'),
    issuer: z.string().trim().min(1, 'provenance.issuer is required'),
    attestedAt: z
      .string()
      .trim()
      .min(1, 'provenance.attestedAt is required')
      .refine((value) => !Number.isNaN(Date.parse(value)), {
        message: 'provenance.attestedAt must be a valid ISO-8601 timestamp'
      }),
    revision: z.string().trim().min(1).optional(),
    signature: z.string().trim().min(1).optional(),
    buildDigest: z.string().trim().min(1).optional()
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

function _serializeCanonicalValue(value, seen) {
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
      return _serializeCanonicalValue(item, seen)
    })
    seen.delete(value)
    return `[${items.join(',')}]`
  }
  if (typeof value === 'object') {
    const proto = Object.getPrototypeOf(value)
    if (proto !== Object.prototype && proto !== null) {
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
    const entries = []
    for (const key of keys) {
      const entryValue = value[key]
      if (entryValue === undefined) continue
      entries.push(`${JSON.stringify(key)}:${_serializeCanonicalValue(entryValue, seen)}`)
    }
    seen.delete(value)
    return `{${entries.join(',')}}`
  }
  throw new RegistryProtocolError(
    REGISTRY_PROTOCOL_ERROR_CODES.CANONICAL_METADATA_INVALID,
    `Canonical metadata does not support value of type ${typeof value}`
  )
}

function canonicalizeMetadata(metadata) {
  if (metadata === undefined) {
    throw new RegistryProtocolError(
      REGISTRY_PROTOCOL_ERROR_CODES.CANONICAL_METADATA_INVALID,
      'Canonical metadata value is required'
    )
  }
  return _serializeCanonicalValue(metadata, new Set())
}

function computeCanonicalMetadataDigest(metadata) {
  const canonicalJson = typeof metadata === 'string' ? metadata : canonicalizeMetadata(metadata)
  return crypto.createHash('sha256').update(canonicalJson, 'utf8').digest('hex')
}

function validateModelProvenance(provenance) {
  if (provenance === undefined || provenance === null) {
    throw new RegistryProtocolError(
      REGISTRY_PROTOCOL_ERROR_CODES.PROVENANCE_REQUIRED,
      'Model provenance record is required (fail-closed)'
    )
  }
  if (typeof provenance === 'object' && typeof provenance.sourceUri === 'string') {
    assertSafeArtifactUri(provenance.sourceUri, 'provenance.sourceUri')
  }
  const parsed = modelProvenanceRecordSchema.safeParse(provenance)
  if (!parsed.success) {
    const issues = parsed.error.issues.map((i) => `${i.path.join('.')}: ${i.message}`)
    throw new RegistryProtocolError(
      REGISTRY_PROTOCOL_ERROR_CODES.PROVENANCE_INVALID,
      `Invalid model provenance record: ${issues.join('; ')}`
    )
  }
  return {
    ...parsed.data,
    artifactSha256: parsed.data.artifactSha256.toLowerCase()
  }
}

function validateAllowedInterface(requestedInterface, policyOrAllowed) {
  const reqCheck = allowedInterfaceIdentifierSchema.safeParse(requestedInterface)
  if (!reqCheck.success) {
    throw new RegistryProtocolError(
      REGISTRY_PROTOCOL_ERROR_CODES.ALLOWED_INTERFACE_REQUIRED,
      'Requested interface must be a concrete non-wildcard identifier'
    )
  }

  if (typeof policyOrAllowed === 'string') {
    const allowedCheck = allowedInterfaceIdentifierSchema.safeParse(policyOrAllowed)
    if (!allowedCheck.success) {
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

  const policyCheck = allowedInterfacePolicySchema.safeParse(policyOrAllowed)
  if (!policyCheck.success) {
    const issues = policyCheck.error.issues.map((i) => `${i.path.join('.')}: ${i.message}`)
    throw new RegistryProtocolError(
      REGISTRY_PROTOCOL_ERROR_CODES.ALLOWED_INTERFACE_REQUIRED,
      `Invalid AllowedInterfacePolicy: ${issues.join('; ')}`
    )
  }

  const policy = policyCheck.data
  const permitted = new Set([policy.allowed_interface, ...(policy.allowedCapabilities || [])])
  if (!permitted.has(requestedInterface)) {
    throw new RegistryProtocolError(
      REGISTRY_PROTOCOL_ERROR_CODES.ALLOWED_INTERFACE_MISMATCH,
      `Requested interface "${requestedInterface}" is not permitted by allowed_interface "${policy.allowed_interface}"`
    )
  }
  return requestedInterface
}

function _sortBuftOverrides(overrides) {
  return overrides
    .map((item) => ({ pattern: item.pattern, bufferType: item.bufferType }))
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
}

function normalizeFitMetadataForRegistry(fitInput) {
  if (!fitInput || typeof fitInput !== 'object' || Array.isArray(fitInput)) {
    throw new RegistryProtocolError(
      REGISTRY_PROTOCOL_ERROR_CODES.CANONICAL_METADATA_INVALID,
      'fitMetadata must be an object'
    )
  }

  let candidate = fitInput
  if (!('schemaVersion' in fitInput) && 'maxDevices' in fitInput) {
    const deviceInventory = {
      maxDevices: fitInput.maxDevices,
      nDevices: fitInput.nDevices,
      nGpuDevices: fitInput.nGpuDevices
    }
    if (fitInput.projection !== undefined) {
      deviceInventory.projection = fitInput.projection
    }
    candidate = {
      schemaVersion: 1,
      status: fitInput.status,
      fits: fitInput.fits,
      reason: fitInput.reason,
      deviceInventory
    }
    if (fitInput.status === 0) {
      candidate.plan = {
        nGpuLayers: fitInput.nGpuLayers,
        nCtx: fitInput.nCtx,
        nBatch: fitInput.nBatch,
        nUbatch: fitInput.nUbatch,
        tensorSplit: fitInput.tensorSplit,
        buftOverrides: Array.isArray(fitInput.buftOverrides)
          ? _sortBuftOverrides(fitInput.buftOverrides)
          : fitInput.buftOverrides,
        splitMode: fitInput.splitMode,
        mainGpu: fitInput.mainGpu,
        typeK: fitInput.typeK,
        typeV: fitInput.typeV,
        flashAttnType: fitInput.flashAttnType
      }
    }
  } else if (candidate.plan && Array.isArray(candidate.plan.buftOverrides)) {
    candidate = {
      ...candidate,
      plan: {
        ...candidate.plan,
        buftOverrides: _sortBuftOverrides(candidate.plan.buftOverrides)
      }
    }
  }

  const parsed = canonicalFitMetadataSchema.safeParse(candidate)
  if (!parsed.success) {
    const issues = parsed.error.issues.map((i) => `${i.path.join('.')}: ${i.message}`)
    throw new RegistryProtocolError(
      REGISTRY_PROTOCOL_ERROR_CODES.CANONICAL_METADATA_INVALID,
      `Invalid canonical fit metadata: ${issues.join('; ')}`
    )
  }

  const fitMetadata = parsed.data
  const canonicalJson = canonicalizeMetadata(fitMetadata)
  const digestSha256 = computeCanonicalMetadataDigest(canonicalJson)
  return { fitMetadata, canonicalJson, digestSha256 }
}

function createRegistryProtocol() {
  const records = new Map()

  return {
    validateProvenance: validateModelProvenance,
    validateAllowedInterface,
    canonicalizeMetadata,
    registerModelRecord(record) {
      if (!record || typeof record !== 'object' || Array.isArray(record)) {
        throw new RegistryProtocolError(
          REGISTRY_PROTOCOL_ERROR_CODES.CANONICAL_METADATA_INVALID,
          'Model registration record must be an object'
        )
      }
      if (typeof record.modelId !== 'string' || record.modelId.length === 0) {
        throw new RegistryProtocolError(
          REGISTRY_PROTOCOL_ERROR_CODES.CANONICAL_METADATA_INVALID,
          'Model registration record requires a non-empty modelId'
        )
      }

      if (typeof record.source === 'string') {
        assertSafeArtifactUri(record.source, 'source')
      }

      const provenance = validateModelProvenance(record.provenance)
      const allowedInterface = validateAllowedInterface(
        record.allowed_interface,
        record.policy || record.allowed_interface
      )

      const normalizedFit = record.fitMetadata
        ? normalizeFitMetadataForRegistry(record.fitMetadata).fitMetadata
        : undefined

      const normalizedRecord = {
        ...record,
        provenance,
        allowed_interface: allowedInterface,
        ...(normalizedFit ? { fitMetadata: normalizedFit } : {})
      }

      const canonicalMetadataJson = canonicalizeMetadata(normalizedRecord)
      const metadataDigestSha256 = computeCanonicalMetadataDigest(canonicalMetadataJson)

      const canonicalized = {
        protocolVersion: REGISTRY_PROTOCOL_VERSION,
        record: normalizedRecord,
        canonicalMetadataJson,
        metadataDigestSha256
      }

      records.set(record.modelId, canonicalized)
      return canonicalized
    },
    assertLoadAllowed(modelId, requestedInterface) {
      const entry = records.get(modelId)
      if (!entry) {
        throw new RegistryProtocolError(
          REGISTRY_PROTOCOL_ERROR_CODES.MODEL_NOT_REGISTERED,
          `Model "${modelId}" is not registered with verified provenance`
        )
      }
      validateModelProvenance(entry.record.provenance)
      validateAllowedInterface(
        requestedInterface,
        entry.record.policy || entry.record.allowed_interface
      )
      return entry
    },
    getModelRecord(modelId) {
      return records.get(modelId) || null
    },
    clear() {
      records.clear()
    }
  }
}

const failClosedAddModelRequestSchema = z
  .object({
    ...baseModelFields,
    source: baseModelFields.source.refine(
      (value) => !hasUnsafeArtifactExtension(value),
      (value) => ({
        message: `source uses disallowed unsafe serialization format "${findUnsafeArtifactExtension(value)}"`
      })
    ),
    provenance: modelProvenanceRecordSchema,
    allowed_interface: allowedInterfaceIdentifierSchema,
    allowedInterfacePolicy: allowedInterfacePolicySchema.optional(),
    fitMetadata: canonicalFitMetadataSchema.optional(),
    skipExisting: z.boolean().optional()
  })
  .strict()

module.exports = {
  REGISTRY_PROTOCOL_VERSION,
  ENFORCEMENT_MODE_FAIL_CLOSED,
  REGISTRY_PROTOCOL_ERROR_CODES,
  UNSAFE_ARTIFACT_EXTENSIONS,
  findUnsafeArtifactExtension,
  hasUnsafeArtifactExtension,
  assertSafeArtifactUri,
  SHA256_HEX_RE,
  INTERFACE_ID_RE,
  RegistryProtocolError,
  allowedInterfaceIdentifierSchema,
  modelProvenanceRecordSchema,
  allowedInterfacePolicySchema,
  canonicalFitProjectionRowSchema,
  canonicalFitBuftOverrideSchema,
  canonicalFitPlanSchema,
  canonicalFitMetadataSchema,
  failClosedAddModelRequestSchema,
  canonicalizeMetadata,
  computeCanonicalMetadataDigest,
  validateModelProvenance,
  validateAllowedInterface,
  normalizeFitMetadataForRegistry,
  createRegistryProtocol
}
