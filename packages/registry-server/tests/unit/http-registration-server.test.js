'use strict'

const test = require('brittle')
const http = require('http')
const HttpRegistrationServer = require('../../lib/http-registration-server')
const { addModelRequestSchema } = require('../../lib/model-schema')

const noopLogger = {
  info() {},
  debug() {},
  error() {},
  warn() {}
}

const VALID_DIGEST = 'sha256:' + 'a'.repeat(64)
const TEST_AUTH_TOKEN = 'test-registration-bearer-token-0123456789'

const VALID_PAYLOAD = {
  source: 'https://huggingface.co/org/repo/resolve/abc123/model.gguf',
  engine: '@qvac/llm-llamacpp',
  licenseId: 'Apache-2.0',
  provenance: {
    source: 'https://huggingface.co/org/repo',
    digest: VALID_DIGEST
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
      // Mirror RegistryService._validateAddModelRequest so leaking HTTP-only
      // fields into addModel would fail loudly.
      addModelRequestSchema.parse(modelEntry)
      return {
        path: 'hf/org/repo/model.gguf',
        source: 'hf'
      }
    }
  }
}

function httpRequest(port, method, reqPath, body, extraHeaders = {}) {
  return new Promise((resolve, reject) => {
    const serialized =
      body === undefined ? null : typeof body === 'string' ? body : JSON.stringify(body)

    const headers = { ...extraHeaders }
    if (serialized !== null) {
      headers['Content-Type'] = 'application/json'
      headers['Content-Length'] = Buffer.byteLength(serialized)
    }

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

const AUTH_HEADERS = { Authorization: `Bearer ${TEST_AUTH_TOKEN}` }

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
          source: 'https://huggingface.co/org/repo',
          digest: 'invalid-digest'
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

test('HTTP POST /models accepts valid payload and isolates provenance/allowed_interface at HTTP layer', async (t) => {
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
    t.is(res.json.provenance.digest, VALID_DIGEST)

    t.is(service.calls.length, 1, 'addModel called exactly once')
    t.is(service.calls[0].opts.skipExisting, true)
    t.absent(
      Object.hasOwn(service.calls[0].modelEntry, 'provenance'),
      'provenance is not leaked to RegistryService.addModel'
    )
    t.absent(
      Object.hasOwn(service.calls[0].modelEntry, 'allowed_interface'),
      'allowed_interface is not leaked to RegistryService.addModel'
    )
  } finally {
    await server.close()
  }
})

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
