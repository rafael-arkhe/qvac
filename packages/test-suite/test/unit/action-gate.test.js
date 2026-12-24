import { test } from 'node:test'
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { createServer } from 'node:http'
import { existsSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const __dirname = dirname(fileURLToPath(import.meta.url))
const REPO_ROOT = resolve(__dirname, '../../../..')

const INFERENCE_DIR = join(REPO_ROOT, 'packages/inference')
const INFERENCE_ACTION_GATE_URL = pathToFileURL(join(INFERENCE_DIR, 'dist/action-gate.js')).href
const INFERENCE_DISPATCH_URL = pathToFileURL(join(INFERENCE_DIR, 'dist/dispatch.js')).href
const INFERENCE_PLUGINS_URL = pathToFileURL(join(INFERENCE_DIR, 'dist/plugins/index.js')).href
const INFERENCE_SCHEMAS_URL = pathToFileURL(join(INFERENCE_DIR, 'dist/schemas/index.js')).href
const BARE_BIN = join(INFERENCE_DIR, 'node_modules/.bin/bare')

const OPENCLAW_DIST_URL = pathToFileURL(join(REPO_ROOT, 'plugins/openclaw/dist/index.js')).href
const OPENCODE_PROXY_DIST_URL = pathToFileURL(
  join(REPO_ROOT, 'plugins/opencode/dist/openai-compatible-proxy.js')
).href

const { verifyActionReceipt } = await import(INFERENCE_ACTION_GATE_URL)

test('inference dispatch enforces fail-closed ActionGate and emits verifiable receipts in Bare', () => {
  assert.equal(
    existsSync(BARE_BIN),
    true,
    `Expected Bare runtime binary at ${BARE_BIN} to execute real dispatch`
  )

  const tempDir = mkdtempSync(join(tmpdir(), 'qvac-action-gate-consumer-'))
  const runnerPath = join(tempDir, 'run-dispatch-consumer.mjs')
  const homeDir = join(tempDir, 'home')

  const runnerScript = `
import env from '${pathToFileURL(join(INFERENCE_DIR, 'node_modules/bare-env/index.js')).href}'
import { z } from '${pathToFileURL(join(INFERENCE_DIR, 'node_modules/zod/index.js')).href}'
import {
  send,
  close,
  setActionGate,
  resetActionGate,
  getLastActionReceipt,
  clearActionReceipts
} from '${INFERENCE_DISPATCH_URL}'
import {
  AGENCY_LEVEL,
  ActionGateDeniedError,
  DEFAULT_AGENCY_THRESHOLD_POLICY,
  createActionGate,
  verifyActionReceipt
} from '${INFERENCE_ACTION_GATE_URL}'
import { registerPlugin, clearPlugins } from '${INFERENCE_PLUGINS_URL}'
import { definePlugin, defineHandler } from '${pathToFileURL(join(INFERENCE_DIR, 'dist/schemas/plugin.js')).href}'
import { registerModel, unregisterModel } from '${pathToFileURL(join(INFERENCE_DIR, 'dist/runtime/model-registry.js')).href}'
import { ModelType } from '${INFERENCE_SCHEMAS_URL}'

env.HOME = ${JSON.stringify(homeDir)}

const results = {}

let destructivePluginRan = false
const modelId = 'consumer-action-gate-model'
clearPlugins()
registerPlugin(
  definePlugin({
    modelType: ModelType.llamacppCompletion,
    displayName: 'Consumer ActionGate Plugin',
    addonPackage: '@qvac/fake-consumer-action-gate',
    loadConfigSchema: z.object({}),
    createModel() {
      return {
        model: {
          load: async () => {},
          unload: async () => {}
        }
      }
    },
    handlers: {
      exec: defineHandler({
        requestSchema: z.object({}),
        responseSchema: z.object({ ok: z.boolean() }),
        streaming: false,
        handler: async () => {
          destructivePluginRan = true
          return { ok: true }
        }
      })
    }
  })
)
registerModel(modelId, {
  model: { load: async () => {}, unload: async () => {} },
  path: '/tmp/consumer-action-gate-model.bin',
  config: {},
  modelType: ModelType.llamacppCompletion
})

try {
  // 1. Allowed dispatch emits a cryptographically verifiable allow receipt
  clearActionReceipts()
  resetActionGate()
  const allowReceipts = []
  const heartbeatRes = await send(
    { type: 'heartbeat' },
    {
      actionContext: {
        actorId: 'consumer-suite',
        origin: 'packages/test-suite',
        sessionId: 'sess-consumer-1'
      },
      onActionReceipt: (receipt) => allowReceipts.push(receipt)
    }
  )
  results.allow = {
    responseType: heartbeatRes.type,
    receipt: allowReceipts[0] ?? null,
    lastReceipt: getLastActionReceipt(),
    verifiedInBare: allowReceipts[0] ? verifyActionReceipt(allowReceipts[0]) : false
  }

  // 2. Action exceeding AgencyThreshold is blocked before handler executes
  clearActionReceipts()
  setActionGate(
    createActionGate({
      ...DEFAULT_AGENCY_THRESHOLD_POLICY,
      maxAgencyLevel: AGENCY_LEVEL.OBSERVE
    })
  )
  let thresholdError = null
  try {
    await send(
      {
        type: 'pluginInvoke',
        modelId,
        handler: 'exec',
        params: {}
      },
      {
        actionContext: {
          actorId: 'consumer-suite',
          origin: 'packages/test-suite'
        }
      }
    )
  } catch (err) {
    thresholdError = {
      isActionGateDeniedError: err instanceof ActionGateDeniedError,
      code: err?.code ?? null,
      receipt: err?.receipt ?? null
    }
  }
  results.thresholdBlocked = {
    error: thresholdError,
    handlerRan: destructivePluginRan,
    verifiedInBare: thresholdError?.receipt ? verifyActionReceipt(thresholdError.receipt) : false
  }

  // 3. Invalid context fails closed with a verifiable denial receipt
  clearActionReceipts()
  resetActionGate()
  let invalidContextError = null
  try {
    await send(
      { type: 'heartbeat' },
      {
        actionContext: {
          actorId: '   ',
          origin: ''
        }
      }
    )
  } catch (err) {
    invalidContextError = {
      isActionGateDeniedError: err instanceof ActionGateDeniedError,
      receipt: err?.receipt ?? null
    }
  }
  results.invalidContext = {
    error: invalidContextError,
    verifiedInBare: invalidContextError?.receipt
      ? verifyActionReceipt(invalidContextError.receipt)
      : false
  }

  // 4. Forged receipt from a custom ActionGate is rejected fail-closed by dispatch
  clearActionReceipts()
  setActionGate({
    policy: DEFAULT_AGENCY_THRESHOLD_POLICY,
    evaluate() {
      return {
        allowed: true,
        receipt: {
          version: '1',
          receiptId: 'forged-receipt-1',
          timestamp: new Date().toISOString(),
          action: 'heartbeat',
          agencyLevel: 0,
          maxAgencyLevel: 3,
          decision: 'allow',
          reason: 'ALLOWED',
          actorId: 'consumer-suite',
          origin: 'packages/test-suite',
          contextDigest: '0'.repeat(64),
          receiptHash: 'f'.repeat(64)
        }
      }
    },
    verifyReceipt: verifyActionReceipt
  })
  let forgedError = null
  try {
    await send(
      { type: 'heartbeat' },
      {
        actionContext: {
          actorId: 'consumer-suite',
          origin: 'packages/test-suite'
        }
      }
    )
  } catch (err) {
    forgedError = {
      isActionGateDeniedError: err instanceof ActionGateDeniedError,
      receipt: err?.receipt ?? null
    }
  }
  results.forgedReceipt = {
    error: forgedError,
    verifiedInBare: forgedError?.receipt ? verifyActionReceipt(forgedError.receipt) : false
  }
} finally {
  resetActionGate()
  clearActionReceipts()
  unregisterModel(modelId)
  clearPlugins()
  await close()
}

console.log(JSON.stringify(results))
`

  writeFileSync(runnerPath, runnerScript, 'utf8')

  try {
    const stdout = execFileSync(BARE_BIN, [runnerPath], {
      cwd: INFERENCE_DIR,
      encoding: 'utf8',
      timeout: 30_000
    })

    const lastLine = stdout.trim().split('\n').pop()
    assert.ok(lastLine, 'Bare dispatch consumer script must output JSON results')
    const results = JSON.parse(lastLine)

    // 1. Allowed dispatch receipt
    assert.equal(results.allow.responseType, 'heartbeat')
    assert.ok(results.allow.receipt, 'allow dispatch must emit an ActionReceipt')
    assert.equal(results.allow.receipt.decision, 'allow')
    assert.equal(results.allow.receipt.reason, 'ALLOWED')
    assert.equal(results.allow.verifiedInBare, true)
    assert.equal(verifyActionReceipt(results.allow.receipt), true)
    assert.equal(
      verifyActionReceipt({ ...results.allow.receipt, decision: 'deny' }),
      false,
      'tampered receipt must fail canonical verification'
    )

    // 2. Threshold exceeded fails closed before handler executes
    assert.equal(results.thresholdBlocked.handlerRan, false)
    assert.equal(results.thresholdBlocked.error?.isActionGateDeniedError, true)
    assert.equal(results.thresholdBlocked.error?.receipt?.decision, 'deny')
    assert.equal(results.thresholdBlocked.error?.receipt?.reason, 'AGENCY_THRESHOLD_EXCEEDED')
    assert.equal(results.thresholdBlocked.verifiedInBare, true)
    assert.equal(verifyActionReceipt(results.thresholdBlocked.error.receipt), true)

    // 3. Invalid context fails closed with verifiable denial receipt
    assert.equal(results.invalidContext.error?.isActionGateDeniedError, true)
    assert.equal(results.invalidContext.error?.receipt?.decision, 'deny')
    assert.equal(results.invalidContext.error?.receipt?.reason, 'INVALID_CONTEXT')
    assert.equal(results.invalidContext.verifiedInBare, true)
    assert.equal(verifyActionReceipt(results.invalidContext.error.receipt), true)

    // 4. Forged receipt rejected fail-closed
    assert.equal(results.forgedReceipt.error?.isActionGateDeniedError, true)
    assert.equal(results.forgedReceipt.error?.receipt?.decision, 'deny')
    assert.equal(results.forgedReceipt.error?.receipt?.reason, 'GATE_ERROR')
    assert.equal(results.forgedReceipt.verifiedInBare, true)
    assert.equal(verifyActionReceipt(results.forgedReceipt.error.receipt), true)
  } finally {
    rmSync(tempDir, { recursive: true, force: true })
  }
})

test('OpenClaw plugin enforces fail-closed ActionGate and emits receipts verified by inference canonical verifier', async () => {
  const openclaw = await import(OPENCLAW_DIST_URL)
  const tempDir = mkdtempSync(join(tmpdir(), 'qvac-openclaw-action-gate-'))
  const keyFile = join(tempDir, 'plugins', 'qvac', 'api-key')
  try {
    await assert.rejects(
      () =>
        openclaw.prepareQvacRuntimeAuth(
          undefined,
          {
            apiKeyFile: keyFile,
            tools: true,
            maxAgencyLevel: 1,
            qvacCommand: '/nonexistent/should-never-spawn'
          },
          {
            actionContext: {
              actorId: 'consumer-suite',
              origin: 'packages/test-suite'
            }
          }
        ),
      (err) => {
        assert.equal(err instanceof openclaw.OpenClawActionGateError, true)
        assert.equal(err.receipt.decision, 'deny')
        assert.equal(err.receipt.reason, 'AGENCY_THRESHOLD_EXCEEDED')
        assert.equal(err.receipt.agencyLevel, 2)
        assert.equal(err.receipt.maxAgencyLevel, 1)
        // Cross-package verification against @qvac/inference canonical verifier
        assert.equal(verifyActionReceipt(err.receipt), true)
        assert.equal(verifyActionReceipt({ ...err.receipt, decision: 'allow' }), false)
        return true
      }
    )

    await assert.rejects(
      () =>
        openclaw.prepareQvacRuntimeAuth(
          undefined,
          {
            apiKeyFile: keyFile,
            tools: false,
            maxAgencyLevel: 2,
            qvacCommand: '/nonexistent/should-never-spawn'
          },
          {
            actionContext: {
              actorId: '   ',
              origin: ''
            }
          }
        ),
      (err) => {
        assert.equal(err instanceof openclaw.OpenClawActionGateError, true)
        assert.equal(err.receipt.decision, 'deny')
        assert.equal(err.receipt.reason, 'INVALID_CONTEXT')
        assert.equal(verifyActionReceipt(err.receipt), true)
        return true
      }
    )
  } finally {
    rmSync(tempDir, { recursive: true, force: true })
  }
})

test('OpenCode proxy enforces fail-closed ActionGate and emits receipts verified by inference canonical verifier', async () => {
  const { startOpenAICompatibleProxy } = await import(OPENCODE_PROXY_DIST_URL)
  const proxyToken = 'p'.repeat(43)
  const serveKey = 's'.repeat(43)
  let upstreamHits = 0

  const upstream = createServer((_req, res) => {
    upstreamHits += 1
    res.writeHead(200, { 'content-type': 'application/json' })
    res.end(JSON.stringify({ ok: true }))
  })
  await new Promise((resolveListen) => upstream.listen(0, '127.0.0.1', resolveListen))
  const upstreamAddr = upstream.address()
  assert.ok(typeof upstreamAddr === 'object' && upstreamAddr !== null)

  const emittedReceipts = []
  const proxy = await startOpenAICompatibleProxy({
    proxyToken,
    getUpstream: () => ({ hostname: '127.0.0.1', port: String(upstreamAddr.port) }),
    getApiKey: () => serveKey,
    whenUpstream: Promise.resolve(),
    openAICompatTransforms: true,
    getImageInput: () => 'off',
    upstreamTimeoutMs: 1000,
    maxAgencyLevel: 1,
    onActionReceipt: (receipt) => emittedReceipts.push(receipt),
    logger: { log: () => {}, trace: () => {}, error: () => {} }
  })

  try {
    // 1. Permitted inference request (level 1 <= maxAgencyLevel 1)
    const allowRes = await fetch(`http://127.0.0.1:${proxy.port}/v1/chat/completions`, {
      method: 'POST',
      headers: {
        authorization: `Bearer ${proxyToken}`,
        'content-type': 'application/json'
      },
      body: JSON.stringify({ messages: [{ role: 'user', content: 'hello' }] })
    })
    assert.equal(allowRes.status, 200)
    assert.equal(upstreamHits, 1)
    assert.equal(emittedReceipts.length, 1)
    assert.equal(emittedReceipts[0].decision, 'allow')
    assert.equal(verifyActionReceipt(emittedReceipts[0]), true)
    assert.equal(allowRes.headers.get('x-qvac-receipt-hash'), emittedReceipts[0].receiptHash)

    // 2. Tool-calling request (level 2 > maxAgencyLevel 1) blocked before upstream
    const denyThresholdRes = await fetch(`http://127.0.0.1:${proxy.port}/v1/chat/completions`, {
      method: 'POST',
      headers: {
        authorization: `Bearer ${proxyToken}`,
        'content-type': 'application/json'
      },
      body: JSON.stringify({
        messages: [{ role: 'user', content: 'run tool' }],
        tools: [{ type: 'function', function: { name: 'shell' } }]
      })
    })
    assert.equal(denyThresholdRes.status, 403)
    assert.equal(upstreamHits, 1, 'blocked request must never reach upstream')
    const denyThresholdBody = await denyThresholdRes.json()
    assert.equal(denyThresholdBody.error.code, 'action_gate_denied')
    assert.equal(denyThresholdBody.error.receipt.decision, 'deny')
    assert.equal(denyThresholdBody.error.receipt.reason, 'AGENCY_THRESHOLD_EXCEEDED')
    assert.equal(verifyActionReceipt(denyThresholdBody.error.receipt), true)
    assert.equal(
      verifyActionReceipt({ ...denyThresholdBody.error.receipt, decision: 'allow' }),
      false
    )

    // 3. Invalid context header blocked fail-closed before upstream
    const denyContextRes = await fetch(`http://127.0.0.1:${proxy.port}/v1/chat/completions`, {
      method: 'POST',
      headers: {
        authorization: `Bearer ${proxyToken}`,
        'content-type': 'application/json',
        'x-qvac-actor-id': '   '
      },
      body: JSON.stringify({ messages: [{ role: 'user', content: 'hi' }] })
    })
    assert.equal(denyContextRes.status, 403)
    assert.equal(upstreamHits, 1, 'invalid context request must never reach upstream')
    const denyContextBody = await denyContextRes.json()
    assert.equal(denyContextBody.error.code, 'action_gate_denied')
    assert.equal(denyContextBody.error.receipt.decision, 'deny')
    assert.equal(denyContextBody.error.receipt.reason, 'INVALID_CONTEXT')
    assert.equal(verifyActionReceipt(denyContextBody.error.receipt), true)
  } finally {
    await proxy.close()
    await new Promise((resolveClose, rejectClose) =>
      upstream.close((err) => (err ? rejectClose(err) : resolveClose()))
    )
  }
})
