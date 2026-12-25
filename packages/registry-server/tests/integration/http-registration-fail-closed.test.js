'use strict'

const test = require('brittle')
const http = require('http')
const HttpRegistrationServer = require('../../lib/http-registration-server')
const RegistryService = require('../../lib/registry-service')
const { UNSAFE_ARTIFACT_EXTENSIONS } = require('../../lib/registry-protocol')

const noopLogger = {
  info() {},
  debug() {},
  error() {},
  warn() {}
}

const TEST_AUTH_TOKEN = 'test-fail-closed-bearer-token-32bytes'
const AUTH_HEADERS = { Authorization: `Bearer ${TEST_AUTH_TOKEN}` }
const VALID_SHA256 = 'c'.repeat(64)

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

function createFailClosedRegistryService() {
  const service = Object.create(RegistryService.prototype)
  service.logger = noopLogger
  service.requireProvenance = true
  const persisted = []
  service.persisted = persisted

  // Exercise the real RegistryService._validateAddModelRequest fail-closed gate
  // (requireProvenance = true) and persist the validated model entry.
  // lunte-disable-next-line require-await
  service.addModel = async function addModel(modelEntry, opts = {}) {
    this._validateAddModelRequest(modelEntry, opts)
    persisted.push({ modelEntry, opts })
    return {
      path: 'hf/org/repo/model.gguf',
      source: 'hf'
    }
  }

  return service
}

function postModels(port, body, extraHeaders = {}) {
  return new Promise((resolve, reject) => {
    const serialized = JSON.stringify(body)
    const req = http.request(
      {
        hostname: '127.0.0.1',
        port,
        path: '/models',
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Content-Length': Buffer.byteLength(serialized),
          ...AUTH_HEADERS,
          ...extraHeaders
        }
      },
      (res) => {
        let raw = ''
        res.on('data', (chunk) => {
          raw += chunk
        })
        res.on('end', () => {
          resolve({ status: res.statusCode, json: JSON.parse(raw) })
        })
      }
    )
    req.on('error', reject)
    req.write(serialized)
    req.end()
  })
}

test('POST /models persiste provenance e allowed_interface via RegistryService e rejeita .pkl/.pt/.ckpt com 400', async (t) => {
  const service = createFailClosedRegistryService()
  const server = new HttpRegistrationServer(service, {
    port: 0,
    logger: noopLogger,
    authToken: TEST_AUTH_TOKEN
  })
  await server.ready()

  try {
    const okRes = await postModels(server.port, VALID_PAYLOAD)
    t.is(okRes.status, 201, 'valid canonical provenance registration succeeds with 201')
    t.is(service.persisted.length, 1, 'RegistryService.addModel persisted exactly one entry')
    t.alike(
      service.persisted[0].modelEntry.provenance,
      VALID_PAYLOAD.provenance,
      'canonical provenance is preserved into RegistryService.addModel'
    )
    t.is(
      service.persisted[0].modelEntry.allowed_interface,
      'http',
      'allowed_interface is preserved into RegistryService.addModel'
    )

    t.alike(
      UNSAFE_ARTIFACT_EXTENSIONS,
      ['.pkl', '.pickle', '.pt', '.pth', '.ckpt', '.bin'],
      'UNSAFE_ARTIFACT_EXTENSIONS lists all blocked serialization formats'
    )

    for (const ext of UNSAFE_ARTIFACT_EXTENSIONS) {
      const unsafeUrl = `https://huggingface.co/org/repo/resolve/abc123/weights${ext}`
      const resSource = await postModels(server.port, {
        ...VALID_PAYLOAD,
        source: unsafeUrl
      })
      t.is(resSource.status, 400, `rejects unsafe source extension ${ext} with HTTP 400`)
      t.is(
        resSource.json.error,
        'UNSAFE_MODEL_FORMAT',
        `returns UNSAFE_MODEL_FORMAT for source ${ext}`
      )

      const resProvenance = await postModels(server.port, {
        ...VALID_PAYLOAD,
        provenance: {
          ...VALID_PAYLOAD.provenance,
          sourceUri: `${unsafeUrl}?download=true`
        }
      })
      t.is(
        resProvenance.status,
        400,
        `rejects unsafe provenance.sourceUri extension ${ext} with HTTP 400`
      )
      t.is(
        resProvenance.json.error,
        'UNSAFE_MODEL_FORMAT',
        `returns UNSAFE_MODEL_FORMAT for provenance.sourceUri ${ext}`
      )
    }

    t.is(
      service.persisted.length,
      1,
      'rejected unsafe artifact requests never invoke RegistryService.addModel'
    )
  } finally {
    await server.close()
  }
})
