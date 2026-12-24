'use strict'

const { z } = require('zod')
const { baseModelFields } = require('./model-schema')

const ALLOWED_INTERFACES = Object.freeze(['http', 'rpc', 'sdk', 'cli', 'mcp', 'local'])

const PROVENANCE_DIGEST_PATTERN = /^(sha256|blake3):[a-f0-9]{64}$/i

const provenanceSchema = z
  .object({
    source: z.string().trim().min(1, 'provenance.source is required').max(512),
    digest: z
      .string()
      .trim()
      .regex(
        PROVENANCE_DIGEST_PATTERN,
        'provenance.digest must be a sha256:<64-hex> or blake3:<64-hex> digest'
      ),
    signature: z.string().trim().min(1).max(8192).optional(),
    attestation: z.string().trim().min(1).max(8192).optional()
  })
  .strict()

const allowedInterfaceSchema = z.enum(ALLOWED_INTERFACES)

const httpRegistrationPayloadSchema = z
  .object({
    ...baseModelFields,
    skipExisting: z.boolean().optional(),
    provenance: provenanceSchema,
    allowed_interface: allowedInterfaceSchema
  })
  .strict()

function isPlainObject(value) {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

function resolveAllowedInterfaces(allowedInterfaces) {
  if (allowedInterfaces === undefined) {
    return new Set(ALLOWED_INTERFACES)
  }

  if (!Array.isArray(allowedInterfaces) || allowedInterfaces.length === 0) {
    throw new TypeError('allowedInterfaces must be a non-empty array of supported interfaces')
  }

  const valid = new Set(ALLOWED_INTERFACES)
  const resolved = new Set()

  for (const iface of allowedInterfaces) {
    if (typeof iface !== 'string' || !valid.has(iface)) {
      throw new TypeError(`Unsupported interface in allowedInterfaces: ${String(iface)}`)
    }
    resolved.add(iface)
  }

  return resolved
}

function validateHttpRegistrationPayload(payload, opts = {}) {
  if (!isPlainObject(payload)) {
    return {
      ok: false,
      statusCode: 400,
      code: 'ERR_INVALID_REGISTRATION_PAYLOAD',
      message: 'Registration payload must be a JSON object',
      issues: ['payload: Expected object']
    }
  }

  if (
    payload.provenance === undefined ||
    payload.provenance === null ||
    (isPlainObject(payload.provenance) && Object.keys(payload.provenance).length === 0)
  ) {
    return {
      ok: false,
      statusCode: 403,
      code: 'ERR_PROVENANCE_REQUIRED',
      message: 'Model registration requires verifiable provenance',
      issues: ['provenance: Required']
    }
  }

  const allowedSet = resolveAllowedInterfaces(opts.allowedInterfaces)

  if (typeof payload.allowed_interface === 'string' && !allowedSet.has(payload.allowed_interface)) {
    return {
      ok: false,
      statusCode: 403,
      code: 'ERR_INTERFACE_NOT_ALLOWED',
      message: `Interface "${payload.allowed_interface}" is not allowed for model registration`,
      issues: [`allowed_interface: Interface "${payload.allowed_interface}" is not allowed`]
    }
  }

  const parsed = httpRegistrationPayloadSchema.safeParse(payload)
  if (!parsed.success) {
    const issues = parsed.error.issues.map((issue) => {
      const prefix = issue.path.length > 0 ? `${issue.path.join('.')}: ` : ''
      return `${prefix}${issue.message}`
    })

    return {
      ok: false,
      statusCode: 400,
      code: 'ERR_INVALID_REGISTRATION_PAYLOAD',
      message: issues.join('; '),
      issues
    }
  }

  return {
    ok: true,
    data: parsed.data
  }
}

module.exports = {
  ALLOWED_INTERFACES,
  PROVENANCE_DIGEST_PATTERN,
  provenanceSchema,
  allowedInterfaceSchema,
  httpRegistrationPayloadSchema,
  resolveAllowedInterfaces,
  validateHttpRegistrationPayload
}
