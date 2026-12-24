import assert from 'node:assert/strict'
import { createServer, type IncomingMessage, type ServerResponse } from 'node:http'
import { test } from 'node:test'

import {
  ActionGateDeniedError,
  verifyActionReceipt,
  type ActionGateProtocol,
  type ActionReceipt
} from '@qvac/ai-sdk-provider/action-gate'

import type { HostLogger } from '../src/host-logger.ts'
import { startManagedServeHost, type ManagedServeHandle } from '../src/host-runtime.ts'
import type { ManagedServeHostConfig } from '../src/managed-serve-config.ts'
import type { HostListening } from '../src/managed-serve-handshake.ts'
import {
  DEFAULT_OPENCODE_AGENCY_THRESHOLD_POLICY,
  createOpenCodeActionGate,
  startOpenAICompatibleProxy,
  verifyOpenCodeActionReceipt
} from '../src/openai-compatible-proxy.ts'

const PROXY_TOKEN = 'p'.repeat(43)
const SERVE_KEY = 's'.repeat(43)

const quietLogger: HostLogger = {
  log: () => {},
  trace: () => {},
  error: () => {}
}

function assertValidReceipt(receipt: ActionReceipt): void {
  assert.equal(receipt.version, '1')
  assert.equal(receipt.origin, 'plugin:opencode')
  assert.ok(receipt.receiptId.length > 0)
  assert.equal(receipt.contextDigest.length, 64)
  assert.equal(receipt.receiptHash.length, 64)
  assert.equal(verifyActionReceipt(receipt), true)
  assert.equal(verifyOpenCodeActionReceipt(receipt), true)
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

test('opencode proxy intercepts requests and emits a verified canonical receipt per invocation', async () => {
  const upstream = await startUpstreamStub()
  const receipts: ActionReceipt[] = []
  const gate = createOpenCodeActionGate(DEFAULT_OPENCODE_AGENCY_THRESHOLD_POLICY, {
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
      ['opencode.observe', 'opencode.chat.completions']
    )
    for (const receipt of receipts) {
      assertValidReceipt(receipt)
      assert.equal(receipt.decision, 'allow')
      assert.equal(receipt.reason, 'ALLOWED')
    }
    assert.equal(modelsRes.headers.get('x-qvac-receipt-hash'), receipts[0]?.receiptHash)
    assert.equal(chatRes.headers.get('x-qvac-receipt-hash'), receipts[1]?.receiptHash)
  } finally {
    await proxy.close()
    await upstream.close()
  }
})

test('opencode proxy fails closed with 403 and never hits upstream when AgencyThreshold denies', async () => {
  const upstream = await startUpstreamStub()
  const receipts: ActionReceipt[] = []
  const gate = createOpenCodeActionGate(
    {
      ...DEFAULT_OPENCODE_AGENCY_THRESHOLD_POLICY,
      policyId: 'deny-inference',
      maxAgencyLevel: 0
    },
    { onReceipt: (receipt) => receipts.push(receipt) }
  )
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
      error: { type: string; code: string; reason: string; receipt: ActionReceipt }
    }
    assert.equal(body.error.type, 'action_gate_denied')
    assert.equal(body.error.code, 'action_gate_denied')
    assert.equal(body.error.reason, 'AGENCY_THRESHOLD_EXCEEDED')
    assertValidReceipt(body.error.receipt)

    // Upstream must NEVER receive a denied invocation.
    assert.equal(upstream.hits.length, 0)
    assert.equal(receipts.length, 1)
    assertValidReceipt(receipts[0]!)
    assert.equal(receipts[0]!.policyId, 'deny-inference')
    assert.equal(receipts[0]!.decision, 'deny')
    assert.equal(receipts[0]!.reason, 'AGENCY_THRESHOLD_EXCEEDED')
  } finally {
    await proxy.close()
    await upstream.close()
  }
})

test('opencode proxy fails closed with GATE_ERROR when custom ActionGate evaluator throws', async () => {
  const upstream = await startUpstreamStub()
  const receipts: ActionReceipt[] = []
  const throwingGate: ActionGateProtocol = {
    policy: DEFAULT_OPENCODE_AGENCY_THRESHOLD_POLICY,
    evaluate() {
      throw new Error('policy backend unreachable')
    },
    verifyReceipt: verifyActionReceipt
  }
  const proxy = await startOpenAICompatibleProxy({
    proxyToken: PROXY_TOKEN,
    getUpstream: () => ({ hostname: '127.0.0.1', port: String(upstream.port) }),
    getApiKey: () => SERVE_KEY,
    whenUpstream: Promise.resolve(),
    openAICompatTransforms: true,
    getImageInput: () => 'off',
    upstreamTimeoutMs: 5_000,
    logger: quietLogger,
    actionGate: throwingGate,
    onActionReceipt: (receipt) => receipts.push(receipt)
  })

  try {
    const res = await fetch(`http://127.0.0.1:${proxy.port}/v1/models`, {
      headers: { authorization: `Bearer ${PROXY_TOKEN}` }
    })
    assert.equal(res.status, 403)
    const body = (await res.json()) as {
      error: { code: string; reason: string; receipt: ActionReceipt }
    }
    assert.equal(body.error.code, 'action_gate_denied')
    assert.equal(body.error.reason, 'GATE_ERROR')
    assert.equal(upstream.hits.length, 0)
    assert.equal(receipts.length, 1)
    assertValidReceipt(receipts[0]!)
    assert.equal(receipts[0]!.decision, 'deny')
    assert.equal(receipts[0]!.reason, 'GATE_ERROR')
  } finally {
    await proxy.close()
    await upstream.close()
  }
})

test('opencode host runtime propagates unified ActionGate to startup and proxy invocations', async () => {
  const upstream = await startUpstreamStub()
  const receipts: ActionReceipt[] = []
  const handshakes: HostListening[] = []
  const gate = createOpenCodeActionGate(DEFAULT_OPENCODE_AGENCY_THRESHOLD_POLICY, {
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
      ['opencode.host.startManagedServe.tools', 'opencode.observe']
    )
    for (const receipt of receipts) {
      assertValidReceipt(receipt)
      assert.equal(receipt.decision, 'allow')
      assert.equal(receipt.reason, 'ALLOWED')
    }
  } finally {
    await host.stop('test')
    await upstream.close()
  }
})

test('opencode host runtime blocks startManagedServe fail-closed when AgencyThreshold denies startup', async () => {
  let startCalled = false
  const receipts: ActionReceipt[] = []
  const gate = createOpenCodeActionGate(
    {
      ...DEFAULT_OPENCODE_AGENCY_THRESHOLD_POLICY,
      policyId: 'deny-host-start',
      maxAgencyLevel: 1
    },
    { onReceipt: (receipt) => receipts.push(receipt) }
  )

  const host = await startManagedServeHost({
    config: hostConfig({ tools: true, projectionModel: 'MMPROJ_TEST' }),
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
        assert.ok(err instanceof ActionGateDeniedError)
        assert.equal(err.reason, 'AGENCY_THRESHOLD_EXCEEDED')
        assert.equal(err.policyId, 'deny-host-start')
        assertValidReceipt(err.receipt)
        return true
      }
    )
    assert.equal(startCalled, false)
    assert.equal(receipts.length, 1)
    assertValidReceipt(receipts[0]!)
    assert.equal(receipts[0]!.action, 'opencode.host.startManagedServe.tools')
    assert.equal(receipts[0]!.decision, 'deny')
    assert.equal(receipts[0]!.reason, 'AGENCY_THRESHOLD_EXCEEDED')
  } finally {
    await host.stop('test')
  }
})
