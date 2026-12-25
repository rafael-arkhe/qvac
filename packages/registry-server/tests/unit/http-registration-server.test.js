'use strict'

const test = require('brittle')
const crypto = require('crypto')
const http = require('http')
const HttpRegistrationServer = require('../../lib/http-registration-server')
const { failClosedAddModelRequestSchema } = require('../../lib/registry-protocol')

const noopLogger = {
  info() {},
  debug() {},
  error() {},
  warn() {}
}

const TEST_AUTH_TOKEN = 'test-registry-bearer-token-32bytes'
const TEST_HMAC_SECRET = 'test-registry-hmac-secret-32bytes'
const AUTH_HEADERS = { Authorization: `Bearer ${TEST_AUTH_TOKEN}` }

const VALID_SHA256 = 'a'.repeat(64)

const VALID_PAYLOAD = {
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

function createStubRegistryService() {
  const calls = []
  return {
    calls,
    // lunte-disable-next-line require-await
    async addModel(modelEntry, opts) {
      calls.push({ modelEntry, opts })
      // Mirror RegistryService._validateAddModelRequest (requireProvenance=true default)
      // so any missing/mismatched provenance or allowed_interface fails loudly.
      failClosedAddModelRequestSchema.parse(modelEntry)
      return {
        path: 'hf/org/repo/model.gguf',
        source: 'hf'
      }
    }
  }
}

function signHmacHeaders({
  method = 'POST',
  reqPath = '/models',
  body,
  secret = TEST_HMAC_SECRET,
  timestamp = Math.floor(Date.now() / 1000)
}) {
  const rawBody = typeof body === 'string' ? body : JSON.stringify(body)
  const signature = crypto
    .createHmac('sha256', secret)
    .update(`${timestamp}.${method}.${reqPath}.${rawBody}`)
    .digest('hex')

  return {
    'X-Qvac-Timestamp': String(timestamp),
    'X-Qvac-Signature': `sha256=${signature}`
  }
}

function httpRequest(port, method, reqPath, body, extraHeaders = {}) {
  return new Promise((resolve, reject) => {
    const serialized =
      body === undefined ? null : typeof body === 'string' ? body : JSON.stringify(body)

    const headers = {}
    if (serialized !== null) {
      headers['Content-Type'] = 'application/json'
      headers['Content-Length'] = Buffer.byteLength(serialized)
    }
    Object.assign(headers, extraHeaders)

    const req = http.request(
      {
        hostname: '127.0.0.1',
        port,
        path: reqPath,
        method,
        headers
      },
      (res) => {
        let raw = ''
        res.on('data', (chunk) => {
          raw += chunk
        })
        res.on('end', () => {
          let json = null
          try {
            json = JSON.parse(raw)
          } catch {
            json = null
          }
          resolve({ status: res.statusCode, headers: res.headers, raw, json })
        })
      }
    )

    req.on('error', reject)
    if (serialized !== null) {
      req.write(serialized)
    }
    req.end()
  })
}

test('HTTP POST /models rejects missing or invalid Bearer token with 401 and fails closed without authToken', async (t) => {
  const service = createStubRegistryService()
  const server = new HttpRegistrationServer(service, {
    port: 0,
    logger: noopLogger,
    authToken: TEST_AUTH_TOKEN
  })
  await server.ready()

  try {
    const resNoAuth = await httpRequest(server.port, 'POST', '/models', VALID_PAYLOAD)
    t.is(resNoAuth.status, 401, 'missing Authorization header returns HTTP 401')
    t.is(resNoAuth.json.error, 'ERR_UNAUTHORIZED')
    t.is(resNoAuth.headers['www-authenticate'], 'Bearer')

    const resWrongToken = await httpRequest(server.port, 'POST', '/models', VALID_PAYLOAD, {
      Authorization: 'Bearer wrong-token'
    })
    t.is(resWrongToken.status, 401, 'wrong Bearer token returns HTTP 401')
    t.is(resWrongToken.json.error, 'ERR_UNAUTHORIZED')

    const resBadScheme = await httpRequest(server.port, 'POST', '/models', VALID_PAYLOAD, {
      Authorization: `Basic ${TEST_AUTH_TOKEN}`
    })
    t.is(resBadScheme.status, 401, 'non-Bearer Authorization scheme returns HTTP 401')
    t.is(resBadScheme.json.error, 'ERR_UNAUTHORIZED')

    t.is(service.calls.length, 0, 'addModel is never invoked for unauthenticated requests')
  } finally {
    await server.close()
  }

  const failClosedServer = new HttpRegistrationServer(service, {
    port: 0,
    logger: noopLogger
  })
  await failClosedServer.ready()
  try {
    const resFailClosed = await httpRequest(
      failClosedServer.port,
      'POST',
      '/models',
      VALID_PAYLOAD,
      AUTH_HEADERS
    )
    t.is(resFailClosed.status, 401, 'server without authToken fails closed with HTTP 401')
    t.is(resFailClosed.json.error, 'ERR_UNAUTHORIZED')
    t.is(service.calls.length, 0)
  } finally {
    await failClosedServer.close()
  }
})

test('HTTP POST /models verifies HMAC-SHA256 signatures and rejects tampered or expired requests', async (t) => {
  const service = createStubRegistryService()
  const server = new HttpRegistrationServer(service, {
    port: 0,
    logger: noopLogger,
    hmacSecret: TEST_HMAC_SECRET
  })
  await server.ready()

  try {
    const validHeaders = signHmacHeaders({ body: VALID_PAYLOAD })
    const resOk = await httpRequest(server.port, 'POST', '/models', VALID_PAYLOAD, validHeaders)
    t.is(resOk.status, 201, 'valid HMAC signature returns HTTP 201')
    t.is(service.calls.length, 1)

    const tamperedBody = { ...VALID_PAYLOAD, skipExisting: true }
    const resTampered = await httpRequest(
      server.port,
      'POST',
      '/models',
      tamperedBody,
      validHeaders
    )
    t.is(resTampered.status, 401, 'tampered body with reused signature returns HTTP 401')
    t.is(resTampered.json.error, 'ERR_UNAUTHORIZED')

    const expiredHeaders = signHmacHeaders({
      body: VALID_PAYLOAD,
      timestamp: Math.floor(Date.now() / 1000) - 600
    })
    const resExpired = await httpRequest(
      server.port,
      'POST',
      '/models',
      VALID_PAYLOAD,
      expiredHeaders
    )
    t.is(resExpired.status, 401, 'expired HMAC timestamp returns HTTP 401')
    t.is(resExpired.json.error, 'ERR_UNAUTHORIZED')

    const badSigHeaders = signHmacHeaders({ body: VALID_PAYLOAD, secret: 'wrong-secret' })
    const resBadSig = await httpRequest(
      server.port,
      'POST',
      '/models',
      VALID_PAYLOAD,
      badSigHeaders
    )
    t.is(resBadSig.status, 401, 'invalid HMAC secret returns HTTP 401')
    t.is(resBadSig.json.error, 'ERR_UNAUTHORIZED')

    t.is(service.calls.length, 1, 'rejected HMAC requests never invoke addModel')
  } finally {
    await server.close()
  }
})

test('HTTP POST /models enforces Origin/CSRF and JSON Content-Type checks', async (t) => {
  const service = createStubRegistryService()
  const server = new HttpRegistrationServer(service, {
    port: 0,
    logger: noopLogger,
    authToken: TEST_AUTH_TOKEN,
    allowedOrigins: ['https://trusted.qvac.local']
  })
  await server.ready()

  try {
    const resEvilOrigin = await httpRequest(server.port, 'POST', '/models', VALID_PAYLOAD, {
      ...AUTH_HEADERS,
      Origin: 'https://evil.example'
    })
    t.is(resEvilOrigin.status, 403, 'untrusted Origin returns HTTP 403')
    t.is(resEvilOrigin.json.error, 'ERR_FORBIDDEN_ORIGIN')

    const resCrossSite = await httpRequest(server.port, 'POST', '/models', VALID_PAYLOAD, {
      ...AUTH_HEADERS,
      'Sec-Fetch-Site': 'cross-site'
    })
    t.is(resCrossSite.status, 403, 'Sec-Fetch-Site: cross-site returns HTTP 403')
    t.is(resCrossSite.json.error, 'ERR_FORBIDDEN_ORIGIN')

    const resTextPlain = await httpRequest(
      server.port,
      'POST',
      '/models',
      JSON.stringify(VALID_PAYLOAD),
      {
        ...AUTH_HEADERS,
        'Content-Type': 'text/plain'
      }
    )
    t.is(resTextPlain.status, 415, 'non-JSON Content-Type returns HTTP 415')
    t.is(resTextPlain.json.error, 'ERR_UNSUPPORTED_MEDIA_TYPE')
    t.is(service.calls.length, 0, 'CSRF/origin/content-type rejections never invoke addModel')

    const resAllowedOrigin = await httpRequest(server.port, 'POST', '/models', VALID_PAYLOAD, {
      ...AUTH_HEADERS,
      Origin: 'https://trusted.qvac.local'
    })
    t.is(resAllowedOrigin.status, 201, 'explicitly allowed Origin succeeds with valid auth')
    t.is(service.calls.length, 1)
  } finally {
    await server.close()
  }
})

test('HTTP POST /models rejects cross-site Origin header with 403 and allows same-origin loopback', async (t) => {
  const service = createStubRegistryService()
  const server = new HttpRegistrationServer(service, {
    port: 0,
    logger: noopLogger,
    authToken: TEST_AUTH_TOKEN
  })
  await server.ready()

  try {
    const resCrossSite = await httpRequest(server.port, 'POST', '/models', VALID_PAYLOAD, {
      ...AUTH_HEADERS,
      Origin: 'https://evil.example'
    })
    t.is(resCrossSite.status, 403, 'cross-site Origin returns HTTP 403')
    t.is(resCrossSite.json.error, 'ERR_FORBIDDEN_ORIGIN')
    t.is(service.calls.length, 0, 'addModel is not invoked for cross-site Origin')

    const resNullOrigin = await httpRequest(server.port, 'POST', '/models', VALID_PAYLOAD, {
      ...AUTH_HEADERS,
      Origin: 'null'
    })
    t.is(resNullOrigin.status, 403, 'null Origin returns HTTP 403')
    t.is(resNullOrigin.json.error, 'ERR_FORBIDDEN_ORIGIN')
    t.is(service.calls.length, 0)

    const resSameOrigin = await httpRequest(server.port, 'POST', '/models', VALID_PAYLOAD, {
      ...AUTH_HEADERS,
      Origin: `http://127.0.0.1:${server.port}`
    })
    t.is(resSameOrigin.status, 201, 'same-origin loopback request succeeds')
    t.is(service.calls.length, 1)
  } finally {
    await server.close()
  }
})

// lunte-disable-next-line require-await
test('HttpRegistrationServer rejects non-loopback bind without authToken', async (t) => {
  const service = createStubRegistryService()

  try {
    // eslint-disable-next-line no-new
    new HttpRegistrationServer(service, {
      host: '0.0.0.0',
      port: 0,
      logger: noopLogger
    })
    t.fail('binding to 0.0.0.0 without authToken should throw')
  } catch (err) {
    t.ok(/authToken/i.test(err.message), 'binding to 0.0.0.0 without authToken throws')
  }

  try {
    // eslint-disable-next-line no-new
    new HttpRegistrationServer(service, {
      host: '192.168.1.10',
      port: 0,
      logger: noopLogger,
      allowUnauthenticatedLoopback: true
    })
    t.fail('binding to non-loopback host should ignore allowUnauthenticatedLoopback and throw')
  } catch (err) {
    t.ok(
      /authToken/i.test(err.message),
      'binding to non-loopback host ignores allowUnauthenticatedLoopback and throws'
    )
  }
})

test('HTTP POST /models rejects models without provenance with 403 and never invokes addModel', async (t) => {
  const service = createStubRegistryService()
  const server = new HttpRegistrationServer(service, {
    port: 0,
    logger: noopLogger,
    authToken: TEST_AUTH_TOKEN
  })
  await server.ready()

  try {
    const withoutProvenance = { ...VALID_PAYLOAD }
    delete withoutProvenance.provenance

    const resMissing = await httpRequest(
      server.port,
      'POST',
      '/models',
      withoutProvenance,
      AUTH_HEADERS
    )
    t.is(resMissing.status, 403, 'missing provenance returns HTTP 403')
    t.is(resMissing.json.error, 'ERR_PROVENANCE_REQUIRED')
    t.is(service.calls.length, 0, 'addModel is not called when provenance is missing')

    const resEmpty = await httpRequest(
      server.port,
      'POST',
      '/models',
      {
        ...VALID_PAYLOAD,
        provenance: {}
      },
      AUTH_HEADERS
    )
    t.is(resEmpty.status, 403, 'empty provenance returns HTTP 403')
    t.is(resEmpty.json.error, 'ERR_PROVENANCE_REQUIRED')
    t.is(service.calls.length, 0, 'addModel is not called when provenance is empty')
  } finally {
    await server.close()
  }
})

test('HTTP POST /models rejects malformed provenance and missing allowed_interface with 400', async (t) => {
  const service = createStubRegistryService()
  const server = new HttpRegistrationServer(service, {
    port: 0,
    logger: noopLogger,
    authToken: TEST_AUTH_TOKEN
  })
  await server.ready()

  try {
    const resBadDigest = await httpRequest(
      server.port,
      'POST',
      '/models',
      {
        ...VALID_PAYLOAD,
        provenance: {
          ...VALID_PAYLOAD.provenance,
          artifactSha256: 'invalid-digest'
        }
      },
      AUTH_HEADERS
    )
    t.is(resBadDigest.status, 400, 'malformed provenance digest returns HTTP 400')
    t.is(resBadDigest.json.error, 'ERR_INVALID_REGISTRATION_PAYLOAD')
    t.is(service.calls.length, 0)

    const withoutInterface = { ...VALID_PAYLOAD }
    delete withoutInterface.allowed_interface

    const resMissingIface = await httpRequest(
      server.port,
      'POST',
      '/models',
      withoutInterface,
      AUTH_HEADERS
    )
    t.is(resMissingIface.status, 400, 'missing allowed_interface returns HTTP 400')
    t.is(resMissingIface.json.error, 'ERR_INVALID_REGISTRATION_PAYLOAD')
    t.is(service.calls.length, 0)
  } finally {
    await server.close()
  }
})

test('HTTP POST /models rejects disallowed allowed_interface with 403', async (t) => {
  const service = createStubRegistryService()
  const server = new HttpRegistrationServer(service, {
    port: 0,
    logger: noopLogger,
    authToken: TEST_AUTH_TOKEN,
    allowedInterfaces: ['http', 'sdk']
  })
  await server.ready()

  try {
    const resUnknown = await httpRequest(
      server.port,
      'POST',
      '/models',
      {
        ...VALID_PAYLOAD,
        allowed_interface: 'untrusted'
      },
      AUTH_HEADERS
    )
    t.is(resUnknown.status, 403, 'unknown allowed_interface returns HTTP 403')
    t.is(resUnknown.json.error, 'ERR_INTERFACE_NOT_ALLOWED')
    t.is(service.calls.length, 0)

    const resRestricted = await httpRequest(
      server.port,
      'POST',
      '/models',
      {
        ...VALID_PAYLOAD,
        allowed_interface: 'cli'
      },
      AUTH_HEADERS
    )
    t.is(resRestricted.status, 403, 'policy-excluded allowed_interface returns HTTP 403')
    t.is(resRestricted.json.error, 'ERR_INTERFACE_NOT_ALLOWED')
    t.is(service.calls.length, 0)
  } finally {
    await server.close()
  }
})

test('HTTP POST /models accepts valid payload and forwards canonical provenance/allowed_interface to RegistryService.addModel', async (t) => {
  const service = createStubRegistryService()
  const server = new HttpRegistrationServer(service, {
    port: 0,
    logger: noopLogger,
    authToken: TEST_AUTH_TOKEN
  })
  await server.ready()

  try {
    const res = await httpRequest(
      server.port,
      'POST',
      '/models',
      {
        ...VALID_PAYLOAD,
        skipExisting: true
      },
      AUTH_HEADERS
    )

    t.is(res.status, 201, 'valid registration returns HTTP 201')
    t.is(res.json.success, true)
    t.is(res.json.model.path, 'hf/org/repo/model.gguf')
    t.is(res.json.allowed_interface, 'http')
    t.is(res.json.provenance.artifactSha256, VALID_SHA256)

    t.is(service.calls.length, 1, 'addModel called exactly once')
    t.is(service.calls[0].opts.skipExisting, true)
    t.alike(
      service.calls[0].modelEntry.provenance,
      VALID_PAYLOAD.provenance,
      'provenance is forwarded to RegistryService.addModel'
    )
    t.is(
      service.calls[0].modelEntry.allowed_interface,
      'http',
      'allowed_interface is forwarded to RegistryService.addModel'
    )
  } finally {
    await server.close()
  }
})

test('HTTP POST /models rejects unsafe artifact formats (.pkl, .pt, .ckpt, .bin) with 400 without invoking addModel', async (t) => {
  const service = createStubRegistryService()
  const server = new HttpRegistrationServer(service, {
    port: 0,
    logger: noopLogger,
    authToken: TEST_AUTH_TOKEN
  })
  await server.ready()

  try {
    for (const ext of ['.pkl', '.pt', '.ckpt', '.bin']) {
      const res = await httpRequest(
        server.port,
        'POST',
        '/models',
        {
          ...VALID_PAYLOAD,
          source: `https://huggingface.co/org/repo/resolve/abc123/model${ext}`,
          provenance: {
            ...VALID_PAYLOAD.provenance,
            sourceUri: `https://huggingface.co/org/repo/resolve/abc123/model${ext}`
          }
        },
        AUTH_HEADERS
      )
      t.is(res.status, 400, `${ext} returns HTTP 400`)
      t.is(res.json.error, 'ERR_UNSAFE_ARTIFACT_FORMAT')
    }
    t.is(service.calls.length, 0, 'addModel is never invoked for unsafe artifact formats')
  } finally {
    await server.close()
  }
})

test('HTTP registration server handles invalid JSON, oversized payload, wrong method, and unknown path', async (t) => {
  const service = createStubRegistryService()
  const server = new HttpRegistrationServer(service, {
    port: 0,
    logger: noopLogger,
    authToken: TEST_AUTH_TOKEN,
    maxBodyBytes: 128
  })
  await server.ready()

  try {
    const resBadJson = await httpRequest(server.port, 'POST', '/models', '{invalid', AUTH_HEADERS)
    t.is(resBadJson.status, 400)
    t.is(resBadJson.json.error, 'ERR_INVALID_JSON')

    const resTooLarge = await httpRequest(
      server.port,
      'POST',
      '/models',
      'x'.repeat(256),
      AUTH_HEADERS
    )
    t.is(resTooLarge.status, 413)
    t.is(resTooLarge.json.error, 'ERR_PAYLOAD_TOO_LARGE')

    const resMethod = await httpRequest(server.port, 'GET', '/models', undefined, AUTH_HEADERS)
    t.is(resMethod.status, 405)
    t.is(resMethod.headers.allow, 'POST')

    const resNotFound = await httpRequest(server.port, 'GET', '/unknown', undefined, AUTH_HEADERS)
    t.is(resNotFound.status, 404)

    t.is(service.calls.length, 0)
  } finally {
    await server.close()
  }
})
