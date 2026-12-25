'use strict'

const test = require('brittle')
const {
  ALLOWED_INTERFACES,
  httpRegistrationPayloadSchema,
  validateHttpRegistrationPayload
} = require('../../lib/http-registration-schema')

const VALID_SHA256 = 'a'.repeat(64)

const VALID_HTTP_PAYLOAD = {
  source: 'https://huggingface.co/org/repo/resolve/abc123/model.gguf',
  engine: '@qvac/llm-llamacpp',
  licenseId: 'Apache-2.0',
  provenance: {
    sourceUri: 'https://huggingface.co/org/repo/resolve/abc123/model.gguf',
    artifactSha256: VALID_SHA256,
    issuer: 'qvac-release-authority',
    attestedAt: '2026-12-24T00:00:00Z'
  },
  allowed_interface: 'http'
}

test('validateHttpRegistrationPayload accepts valid payload with provenance and allowed_interface', (t) => {
  const result = validateHttpRegistrationPayload({
    ...VALID_HTTP_PAYLOAD,
    provenance: {
      sourceUri: 'https://huggingface.co/org/repo/resolve/abc123/model.gguf',
      artifactSha256: 'b'.repeat(64),
      issuer: 'qvac-release-authority',
      attestedAt: '2026-12-24T00:00:00Z',
      revision: 'abc123',
      signature: 'sig-v1-deadbeef',
      buildDigest: 'build-digest-1'
    },
    allowed_interface: 'sdk',
    skipExisting: true
  })

  t.ok(result.ok)
  t.is(result.data.allowed_interface, 'sdk')
  t.is(
    result.data.provenance.sourceUri,
    'https://huggingface.co/org/repo/resolve/abc123/model.gguf'
  )
})

test('validateHttpRegistrationPayload rejects missing, null, or empty provenance with 403', (t) => {
  const missing = { ...VALID_HTTP_PAYLOAD }
  delete missing.provenance

  for (const [label, payload] of [
    ['missing', missing],
    ['null', { ...VALID_HTTP_PAYLOAD, provenance: null }],
    ['empty object', { ...VALID_HTTP_PAYLOAD, provenance: {} }]
  ]) {
    const result = validateHttpRegistrationPayload(payload)
    t.absent(result.ok, `rejects ${label} provenance`)
    t.is(result.statusCode, 403, `${label} provenance returns 403`)
    t.is(result.code, 'ERR_PROVENANCE_REQUIRED', `${label} returns ERR_PROVENANCE_REQUIRED`)
  }
})

test('validateHttpRegistrationPayload rejects malformed provenance fields with 400', (t) => {
  const badDigest = validateHttpRegistrationPayload({
    ...VALID_HTTP_PAYLOAD,
    provenance: {
      sourceUri: 'https://huggingface.co/org/repo/resolve/abc123/model.gguf',
      artifactSha256: 'md5:1234',
      issuer: 'qvac-release-authority',
      attestedAt: '2026-12-24T00:00:00Z'
    }
  })
  t.absent(badDigest.ok)
  t.is(badDigest.statusCode, 400)
  t.is(badDigest.code, 'ERR_INVALID_REGISTRATION_PAYLOAD')

  const emptySource = validateHttpRegistrationPayload({
    ...VALID_HTTP_PAYLOAD,
    provenance: {
      sourceUri: '',
      artifactSha256: VALID_SHA256,
      issuer: 'qvac-release-authority',
      attestedAt: '2026-12-24T00:00:00Z'
    }
  })
  t.absent(emptySource.ok)
  t.is(emptySource.statusCode, 400)

  const unknownField = validateHttpRegistrationPayload({
    ...VALID_HTTP_PAYLOAD,
    provenance: {
      sourceUri: 'https://huggingface.co/org/repo/resolve/abc123/model.gguf',
      artifactSha256: VALID_SHA256,
      issuer: 'qvac-release-authority',
      attestedAt: '2026-12-24T00:00:00Z',
      extra: 'nope'
    }
  })
  t.absent(unknownField.ok)
  t.is(unknownField.statusCode, 400)
})

test('validateHttpRegistrationPayload rejects disallowed allowed_interface with 403', (t) => {
  const unknownIface = validateHttpRegistrationPayload({
    ...VALID_HTTP_PAYLOAD,
    allowed_interface: 'untrusted-shell'
  })
  t.absent(unknownIface.ok)
  t.is(unknownIface.statusCode, 403)
  t.is(unknownIface.code, 'ERR_INTERFACE_NOT_ALLOWED')

  const restrictedIface = validateHttpRegistrationPayload(
    {
      ...VALID_HTTP_PAYLOAD,
      allowed_interface: 'cli'
    },
    { allowedInterfaces: ['http', 'rpc'] }
  )
  t.absent(restrictedIface.ok)
  t.is(restrictedIface.statusCode, 403)
  t.is(restrictedIface.code, 'ERR_INTERFACE_NOT_ALLOWED')
})

test('validateHttpRegistrationPayload rejects missing or non-string allowed_interface with 400', (t) => {
  const missing = { ...VALID_HTTP_PAYLOAD }
  delete missing.allowed_interface

  const missingResult = validateHttpRegistrationPayload(missing)
  t.absent(missingResult.ok)
  t.is(missingResult.statusCode, 400)
  t.is(missingResult.code, 'ERR_INVALID_REGISTRATION_PAYLOAD')

  const nonStringResult = validateHttpRegistrationPayload({
    ...VALID_HTTP_PAYLOAD,
    allowed_interface: ['http']
  })
  t.absent(nonStringResult.ok)
  t.is(nonStringResult.statusCode, 400)
})

test('validateHttpRegistrationPayload rejects non-object payloads and unknown top-level keys with 400', (t) => {
  for (const invalid of [null, 'text', 42, []]) {
    const result = validateHttpRegistrationPayload(invalid)
    t.absent(result.ok)
    t.is(result.statusCode, 400)
  }

  const extra = validateHttpRegistrationPayload({
    ...VALID_HTTP_PAYLOAD,
    unexpected: true
  })
  t.absent(extra.ok)
  t.is(extra.statusCode, 400)
})

test('httpRegistrationPayloadSchema exposes strict Zod schema and all ALLOWED_INTERFACES', (t) => {
  t.ok(ALLOWED_INTERFACES.length > 0)
  for (const iface of ALLOWED_INTERFACES) {
    const parsed = httpRegistrationPayloadSchema.safeParse({
      ...VALID_HTTP_PAYLOAD,
      allowed_interface: iface
    })
    t.ok(parsed.success, `accepts interface ${iface}`)
  }
})
