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

function httpRequest(port, method, reqPath, body) {
  return new Promise((resolve, reject) => {
    const serialized =
      body === undefined ? null : typeof body === 'string' ? body : JSON.stringify(body)

    const headers = {}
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

test('HTTP POST /models rejects models without provenance with 403 and never invokes addModel', async (t) => {
  const service = createStubRegistryService()
  const server = new HttpRegistrationServer(service, { port: 0, logger: noopLogger })
  await server.ready()

  try {
    const withoutProvenance = { ...VALID_PAYLOAD }
    delete withoutProvenance.provenance

    const resMissing = await httpRequest(server.port, 'POST', '/models', withoutProvenance)
    t.is(resMissing.status, 403, 'missing provenance returns HTTP 403')
    t.is(resMissing.json.error, 'ERR_PROVENANCE_REQUIRED')
    t.is(service.calls.length, 0, 'addModel is not called when provenance is missing')

    const resEmpty = await httpRequest(server.port, 'POST', '/models', {
      ...VALID_PAYLOAD,
      provenance: {}
    })
    t.is(resEmpty.status, 403, 'empty provenance returns HTTP 403')
    t.is(resEmpty.json.error, 'ERR_PROVENANCE_REQUIRED')
    t.is(service.calls.length, 0, 'addModel is not called when provenance is empty')
  } finally {
    await server.close()
  }
})

test('HTTP POST /models rejects malformed provenance and missing allowed_interface with 400', async (t) => {
  const service = createStubRegistryService()
  const server = new HttpRegistrationServer(service, { port: 0, logger: noopLogger })
  await server.ready()

  try {
    const resBadDigest = await httpRequest(server.port, 'POST', '/models', {
      ...VALID_PAYLOAD,
      provenance: {
        source: 'https://huggingface.co/org/repo',
        digest: 'invalid-digest'
      }
    })
    t.is(resBadDigest.status, 400, 'malformed provenance digest returns HTTP 400')
    t.is(resBadDigest.json.error, 'ERR_INVALID_REGISTRATION_PAYLOAD')
    t.is(service.calls.length, 0)

    const withoutInterface = { ...VALID_PAYLOAD }
    delete withoutInterface.allowed_interface

    const resMissingIface = await httpRequest(server.port, 'POST', '/models', withoutInterface)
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
    allowedInterfaces: ['http', 'sdk']
  })
  await server.ready()

  try {
    const resUnknown = await httpRequest(server.port, 'POST', '/models', {
      ...VALID_PAYLOAD,
      allowed_interface: 'untrusted'
    })
    t.is(resUnknown.status, 403, 'unknown allowed_interface returns HTTP 403')
    t.is(resUnknown.json.error, 'ERR_INTERFACE_NOT_ALLOWED')
    t.is(service.calls.length, 0)

    const resRestricted = await httpRequest(server.port, 'POST', '/models', {
      ...VALID_PAYLOAD,
      allowed_interface: 'cli'
    })
    t.is(resRestricted.status, 403, 'policy-excluded allowed_interface returns HTTP 403')
    t.is(resRestricted.json.error, 'ERR_INTERFACE_NOT_ALLOWED')
    t.is(service.calls.length, 0)
  } finally {
    await server.close()
  }
})

test('HTTP POST /models accepts valid payload and isolates provenance/allowed_interface at HTTP layer', async (t) => {
  const service = createStubRegistryService()
  const server = new HttpRegistrationServer(service, { port: 0, logger: noopLogger })
  await server.ready()

  try {
    const res = await httpRequest(server.port, 'POST', '/models', {
      ...VALID_PAYLOAD,
      skipExisting: true
    })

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

test('HTTP registration server handles invalid JSON, oversized payload, wrong method, and unknown path', async (t) => {
  const service = createStubRegistryService()
  const server = new HttpRegistrationServer(service, {
    port: 0,
    logger: noopLogger,
    maxBodyBytes: 128
  })
  await server.ready()

  try {
    const resBadJson = await httpRequest(server.port, 'POST', '/models', '{invalid')
    t.is(resBadJson.status, 400)
    t.is(resBadJson.json.error, 'ERR_INVALID_JSON')

    const resTooLarge = await httpRequest(server.port, 'POST', '/models', 'x'.repeat(256))
    t.is(resTooLarge.status, 413)
    t.is(resTooLarge.json.error, 'ERR_PAYLOAD_TOO_LARGE')

    const resMethod = await httpRequest(server.port, 'GET', '/models')
    t.is(resMethod.status, 405)
    t.is(resMethod.headers.allow, 'POST')

    const resNotFound = await httpRequest(server.port, 'GET', '/unknown')
    t.is(resNotFound.status, 404)

    t.is(service.calls.length, 0)
  } finally {
    await server.close()
  }
})
