'use strict'

const test = require('brittle')
const http = require('http')
const fs = require('fs').promises
const path = require('path')
const Corestore = require('corestore')
const Hyperswarm = require('hyperswarm')

const HttpRegistrationServer = require('../../lib/http-registration-server')
const RegistryService = require('../../lib/registry-service')
const RegistryConfig = require('../../lib/config')
const { AUTOBASE_NAMESPACE } = require('../../shared/constants')
const { createTempStorage } = require('../helpers/test-utils')
const { buildGguf } = require('../helpers/gguf-fixture')

const noopLogger = {
  info() {},
  debug() {},
  error() {},
  warn() {}
}

const TEST_AUTH_TOKEN = 'integration-test-bearer-token-32bytes'
const AUTH_HEADERS = { Authorization: `Bearer ${TEST_AUTH_TOKEN}` }
const VALID_SHA256 = 'a'.repeat(64)

function httpPostJson(port, reqPath, body, extraHeaders = {}) {
  return new Promise((resolve, reject) => {
    const serialized = JSON.stringify(body)
    const req = http.request(
      {
        hostname: '127.0.0.1',
        port,
        path: reqPath,
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Content-Length': Buffer.byteLength(serialized),
          ...extraHeaders
        }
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
    req.write(serialized)
    req.end()
  })
}

async function createRealRegistryFixture(t) {
  const basePath = await createTempStorage(t)
  const tempStorage = await createTempStorage(t)
  const store = new Corestore(basePath)
  await store.ready()

  const swarm = new Hyperswarm({ bootstrap: [] })
  const config = new RegistryConfig({
    logger: noopLogger,
    tempStorage
  })

  // requireProvenance defaults to true (fail-closed)
  const service = new RegistryService(store.namespace(AUTOBASE_NAMESPACE), swarm, config, {
    logger: noopLogger,
    ackInterval: 5,
    skipStorageCheck: true
  })
  await service.ready()

  const artifactDir = await createTempStorage(t)
  const ggufFixturePath = path.join(artifactDir, 'model.gguf')
  await fs.writeFile(ggufFixturePath, buildGguf().buffer)

  const downloadCalls = []
  service._downloadArtifact = async (sourceInfo, localPath) => {
    downloadCalls.push(sourceInfo)
    await fs.copyFile(ggufFixturePath, localPath)
    return localPath
  }

  const server = new HttpRegistrationServer(service, {
    port: 0,
    logger: noopLogger,
    authToken: TEST_AUTH_TOKEN
  })
  await server.ready()

  return {
    service,
    server,
    store,
    swarm,
    downloadCalls,
    async close() {
      await server.close()
      if (service.opened) await service.close()
      await swarm.destroy().catch(() => {})
      await store.close().catch(() => {})
    }
  }
}

test('POST /models accepts canonical model with provenance and rejects .pkl/.pt with 400', async (t) => {
  const fixture = await createRealRegistryFixture(t)

  try {
    t.is(
      fixture.service.requireProvenance,
      true,
      'RegistryService defaults to requireProvenance=true'
    )

    const canonicalPayload = {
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

    const resOk = await httpPostJson(fixture.server.port, '/models', canonicalPayload, AUTH_HEADERS)
    t.is(resOk.status, 201, 'canonical payload with provenance succeeds with HTTP 201')
    t.is(resOk.json.success, true)
    t.is(resOk.json.allowed_interface, 'http')
    t.is(resOk.json.provenance.artifactSha256, VALID_SHA256)
    t.is(
      fixture.downloadCalls.length,
      1,
      'artifact download invoked once for valid canonical model'
    )

    await fixture.service.base.update()
    const stored = await fixture.service.getModelByKey({
      path: resOk.json.model.path,
      source: resOk.json.model.source
    })
    t.ok(stored, 'registered model is persisted in RegistryService')
    t.is(stored.engine, '@qvac/llm-llamacpp')

    // Reject unsafe serialization formats (.pkl, .pickle, .pt, .pth, .ckpt, .bin) with 400
    for (const unsafeUrl of [
      'https://huggingface.co/org/repo/resolve/abc123/model.pkl',
      'https://huggingface.co/org/repo/resolve/abc123/model.pt',
      'https://huggingface.co/org/repo/resolve/abc123/model.pickle',
      'https://huggingface.co/org/repo/resolve/abc123/model.pth',
      'https://huggingface.co/org/repo/resolve/abc123/model.ckpt',
      'https://huggingface.co/org/repo/resolve/abc123/model.bin',
      'https://huggingface.co/org/repo/resolve/abc123/model.PKL?download=true'
    ]) {
      const resUnsafe = await httpPostJson(
        fixture.server.port,
        '/models',
        {
          ...canonicalPayload,
          source: unsafeUrl,
          provenance: {
            ...canonicalPayload.provenance,
            sourceUri: unsafeUrl
          }
        },
        AUTH_HEADERS
      )
      t.is(resUnsafe.status, 400, `rejects unsafe artifact ${unsafeUrl} with HTTP 400`)
      t.is(resUnsafe.json.error, 'ERR_UNSAFE_ARTIFACT_FORMAT')
    }

    // Reject legacy { source, digest } provenance format with 400
    const resLegacy = await httpPostJson(
      fixture.server.port,
      '/models',
      {
        ...canonicalPayload,
        provenance: {
          source: 'https://huggingface.co/org/repo',
          digest: 'sha256:' + VALID_SHA256
        }
      },
      AUTH_HEADERS
    )
    t.is(resLegacy.status, 400, 'rejects legacy { source, digest } provenance with HTTP 400')
    t.is(resLegacy.json.error, 'ERR_INVALID_REGISTRATION_PAYLOAD')

    t.is(
      fixture.downloadCalls.length,
      1,
      'rejected requests never trigger artifact download or registration'
    )
  } finally {
    await fixture.close()
  }
})
