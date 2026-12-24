import assert from 'node:assert/strict'
import { createServer, type IncomingMessage, type ServerResponse } from 'node:http'
import { test } from 'node:test'

import {
  PluginActionGateDeniedError,
  computePluginActionReceiptHash,
  createPluginActionGate,
  type PluginActionReceipt
} from '@qvac/ai-sdk-provider/action-gate'

import type { HostLogger } from '../src/host-logger.ts'
import { startManagedServeHost, type ManagedServeHandle } from '../src/host-runtime.ts'
import type { ManagedServeHostConfig } from '../src/managed-serve-config.ts'
import type { HostListening } from '../src/managed-serve-handshake.ts'
import { startOpenAICompatibleProxy } from '../src/openai-compatible-proxy.ts'

const PROXY_TOKEN = 'p'.repeat(43)
const SERVE_KEY = 's'.repeat(43)

const quietLogger: HostLogger = {
  log: () => {},
  trace: () => {},
  error: () => {}
}

function assertValidReceipt(receipt: PluginActionReceipt): void {
  assert.equal(receipt.receiptVersion, '1')
  assert.equal(receipt.plugin, 'opencode')
  assert.ok(receipt.receiptId.length > 0)
  assert.equal(receipt.inputHash.length, 64)
  const { receiptHash, ...body } = receipt
  assert.equal(receiptHash, computePluginActionReceiptHash(body))
}

function startUpstreamStub(): Promise<{
  readonly port: number
  readonly baseURL: string
  readonly hits: Array<{ method: string; url: string }>
  close: () => Promise<void>
}> {
  const hits: Array<{ method: string; url: string }> = []
  const server = createServer((req: IncomingMessage, res: ServerResponse) => {
    hits.push({ method: req.method ?? '', url: req.url ?? '' })
    req.resume()
    res.writeHead(200, { 'content-type': 'application/json' })
    res.end(JSON.stringify({ ok: true }))
  })
  return new Promise((resolve) => {
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address()
      assert.ok(typeof addr === 'object' && addr !== null)
      resolve({
        port: addr.port,
        baseURL: `http://127.0.0.1:${addr.port}/v1`,
        hits,
        close: () =>
          new Promise<void>((res, rej) => {
            server.close((err) => {
              if (err === undefined) res()
              else rej(err)
            })
          })
      })
    })
  })
}

function hostConfig(overrides: Partial<ManagedServeHostConfig> = {}): ManagedServeHostConfig {
  return {
    modelId: 'qwen3.5-0.8b',
    modelName: 'Qwen 3.5 0.8B',
    ctxSize: 4096,
    reasoningBudget: 0,
    tools: true,
    projectionModel: undefined,
    openAICompatTransforms: true,
    readyTimeoutMs: 30_000,
    upstreamTimeoutMs: 5_000,
    debug: false,
    logFile: undefined,
    serveBinPath: undefined,
    ...overrides
  }
}

test('opencode proxy intercepts requests and emits a verified receipt per invocation', async () => {
  const upstream = await startUpstreamStub()
  const receipts: PluginActionReceipt[] = []
  const gate = createPluginActionGate({
    plugin: 'opencode',
    onReceipt: (receipt) => receipts.push(receipt)
  })
  const proxy = await startOpenAICompatibleProxy({
    proxyToken: PROXY_TOKEN,
    getUpstream: () => ({ hostname: '127.0.0.1', port: String(upstream.port) }),
    getApiKey: () => SERVE_KEY,
    whenUpstream: Promise.resolve(),
    openAICompatTransforms: true,
    getImageInput: () => 'off',
    upstreamTimeoutMs: 5_000,
    logger: quietLogger,
    actionGate: gate
  })

  try {
    const modelsRes = await fetch(`http://127.0.0.1:${proxy.port}/v1/models`, {
      headers: { authorization: `Bearer ${PROXY_TOKEN}` }
    })
    assert.equal(modelsRes.status, 200)

    const chatRes = await fetch(`http://127.0.0.1:${proxy.port}/v1/chat/completions`, {
      method: 'POST',
      headers: {
        authorization: `Bearer ${PROXY_TOKEN}`,
        'content-type': 'application/json'
      },
      body: JSON.stringify({ model: 'qwen3.5-0.8b', messages: [{ role: 'user', content: 'hi' }] })
    })
    assert.equal(chatRes.status, 200)

    assert.equal(upstream.hits.length, 2)
    assert.equal(receipts.length, 2)
    assert.deepEqual(
      receipts.map((r) => r.action),
      ['proxy.request', 'proxy.chatCompletions']
    )
    for (const receipt of receipts) {
      assertValidReceipt(receipt)
      assert.equal(receipt.verdict, 'ALLOWED')
      assert.equal(receipt.outcome, 'ok')
      assert.ok(receipt.outputHash !== undefined && receipt.outputHash.length === 64)
    }
  } finally {
    await proxy.close()
    await upstream.close()
  }
})

test('opencode proxy fails closed with 403 and never hits upstream when ActionGate denies', async () => {
  const upstream = await startUpstreamStub()
  const receipts: PluginActionReceipt[] = []
  const gate = createPluginActionGate({
    plugin: 'opencode',
    evaluate: (request) => {
      if (request.action === 'proxy.chatCompletions') {
        return {
          verdict: 'REJECTED_POLICY',
          policyId: 'deny-inference',
          reason: 'inference blocked by policy'
        }
      }
      return { verdict: 'ALLOWED', policyId: 'allow-read' }
    },
    onReceipt: (receipt) => receipts.push(receipt)
  })
  const proxy = await startOpenAICompatibleProxy({
    proxyToken: PROXY_TOKEN,
    getUpstream: () => ({ hostname: '127.0.0.1', port: String(upstream.port) }),
    getApiKey: () => SERVE_KEY,
    whenUpstream: Promise.resolve(),
    openAICompatTransforms: true,
    getImageInput: () => 'off',
    upstreamTimeoutMs: 5_000,
    logger: quietLogger,
    actionGate: gate
  })

  try {
    const res = await fetch(`http://127.0.0.1:${proxy.port}/v1/chat/completions`, {
      method: 'POST',
      headers: {
        authorization: `Bearer ${PROXY_TOKEN}`,
        'content-type': 'application/json'
      },
      body: JSON.stringify({ model: 'qwen3.5-0.8b', messages: [{ role: 'user', content: 'hi' }] })
    })
    assert.equal(res.status, 403)
    const body = (await res.json()) as {
      error: { type: string; code: string; message: string }
    }
    assert.equal(body.error.type, 'action_gate_denied')
    assert.equal(body.error.code, 'REJECTED_POLICY')

    // Upstream must NEVER receive a denied invocation.
    assert.equal(upstream.hits.length, 0)
    assert.equal(receipts.length, 1)
    assertValidReceipt(receipts[0]!)
    assert.equal(receipts[0]!.verdict, 'REJECTED_POLICY')
    assert.equal(receipts[0]!.outcome, 'blocked')
  } finally {
    await proxy.close()
    await upstream.close()
  }
})

test('opencode proxy fails closed with REJECTED_INDETERMINATE when evaluator throws', async () => {
  const upstream = await startUpstreamStub()
  const receipts: PluginActionReceipt[] = []
  const gate = createPluginActionGate({
    plugin: 'opencode',
    evaluate: () => {
      throw new Error('policy backend unreachable')
    },
    onReceipt: (receipt) => receipts.push(receipt)
  })
  const proxy = await startOpenAICompatibleProxy({
    proxyToken: PROXY_TOKEN,
    getUpstream: () => ({ hostname: '127.0.0.1', port: String(upstream.port) }),
    getApiKey: () => SERVE_KEY,
    whenUpstream: Promise.resolve(),
    openAICompatTransforms: true,
    getImageInput: () => 'off',
    upstreamTimeoutMs: 5_000,
    logger: quietLogger,
    actionGate: gate
  })

  try {
    const res = await fetch(`http://127.0.0.1:${proxy.port}/v1/models`, {
      headers: { authorization: `Bearer ${PROXY_TOKEN}` }
    })
    assert.equal(res.status, 403)
    const body = (await res.json()) as { error: { code: string } }
    assert.equal(body.error.code, 'REJECTED_INDETERMINATE')
    assert.equal(upstream.hits.length, 0)
    assert.equal(receipts.length, 1)
    assertValidReceipt(receipts[0]!)
    assert.equal(receipts[0]!.verdict, 'REJECTED_INDETERMINATE')
    assert.equal(receipts[0]!.outcome, 'blocked')
  } finally {
    await proxy.close()
    await upstream.close()
  }
})

test('opencode host runtime propagates ActionGate to startup and proxy invocations', async () => {
  const upstream = await startUpstreamStub()
  const receipts: PluginActionReceipt[] = []
  const handshakes: HostListening[] = []
  const gate = createPluginActionGate({
    plugin: 'opencode',
    onReceipt: (receipt) => receipts.push(receipt)
  })

  const host = await startManagedServeHost({
    config: hostConfig(),
    logger: quietLogger,
    emitHandshake: (listening) => handshakes.push(listening),
    startManagedServe: (): Promise<ManagedServeHandle> =>
      Promise.resolve({
        apiKey: SERVE_KEY,
        baseURL: upstream.baseURL,
        port: upstream.port,
        pid: 4242,
        close: () => Promise.resolve()
      }),
    actionGate: gate
  })

  try {
    await host.whenManaged
    const listening = handshakes[0]
    assert.ok(listening)

    const res = await fetch(`${listening.baseURL}/models`, {
      headers: { authorization: `Bearer ${listening.proxyToken}` }
    })
    assert.equal(res.status, 200)

    assert.deepEqual(
      receipts.map((r) => r.action),
      ['host.startManagedServe', 'proxy.request']
    )
    for (const receipt of receipts) {
      assertValidReceipt(receipt)
      assert.equal(receipt.verdict, 'ALLOWED')
      assert.equal(receipt.outcome, 'ok')
    }
  } finally {
    await host.stop('test')
    await upstream.close()
  }
})

test('opencode host runtime blocks startManagedServe fail-closed when ActionGate denies startup', async () => {
  let startCalled = false
  const receipts: PluginActionReceipt[] = []
  const gate = createPluginActionGate({
    plugin: 'opencode',
    evaluate: (request) => {
      if (request.action === 'host.startManagedServe') {
        return {
          verdict: 'REJECTED_POLICY',
          policyId: 'deny-host-start',
          reason: 'managed serve startup denied'
        }
      }
      return { verdict: 'ALLOWED' }
    },
    onReceipt: (receipt) => receipts.push(receipt)
  })

  const host = await startManagedServeHost({
    config: hostConfig({ projectionModel: 'MMPROJ_TEST' }),
    logger: quietLogger,
    emitHandshake: () => {},
    startManagedServe: () => {
      startCalled = true
      return Promise.reject(new Error('must not be called'))
    },
    actionGate: gate
  })

  try {
    await assert.rejects(
      () => host.whenManaged,
      (err: unknown) => {
        assert.ok(err instanceof PluginActionGateDeniedError)
        assert.equal(err.verdict, 'REJECTED_POLICY')
        return true
      }
    )
    assert.equal(startCalled, false)
    assert.equal(receipts.length, 1)
    assertValidReceipt(receipts[0]!)
    assert.equal(receipts[0]!.action, 'host.startManagedServe')
    assert.equal(receipts[0]!.outcome, 'blocked')
  } finally {
    await host.stop('test')
  }
})
