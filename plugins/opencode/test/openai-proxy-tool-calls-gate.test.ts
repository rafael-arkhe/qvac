import assert from 'node:assert/strict'
import { createServer, type IncomingMessage, type ServerResponse } from 'node:http'
import { dirname, resolve } from 'node:path'
import { test } from 'node:test'
import { fileURLToPath, pathToFileURL } from 'node:url'

import {
  verifyActionReceipt,
  type ActionGateProtocol,
  type ActionReceipt,
  type AgencyThresholdPolicy
} from '@qvac/ai-sdk-provider/action-gate'

import type { HostLogger } from '../src/host-logger.ts'
import {
  DEFAULT_OPENCODE_AGENCY_THRESHOLD_POLICY,
  createOpenCodeActionGate,
  startOpenAICompatibleProxy,
  type ProxyToolBlockedPayload
} from '../src/openai-compatible-proxy.ts'

const __dirname = dirname(fileURLToPath(import.meta.url))
const INFERENCE_ACTION_GATE_URL = pathToFileURL(
  resolve(__dirname, '../../../packages/inference/dist/action-gate.js')
).href

const PROXY_TOKEN = 'p'.repeat(43)
const SERVE_KEY = 's'.repeat(43)

const quietLogger: HostLogger = {
  log: () => {},
  trace: () => {},
  error: () => {}
}

interface InferenceActionGateModule {
  readonly AGENCY_LEVEL: {
    readonly OBSERVE: number
    readonly INFER: number
    readonly ACT: number
    readonly MUTATE: number
    readonly PRIVILEGED: number
  }
  readonly DEFAULT_OPERATION_AGENCY_LEVELS: Readonly<Record<string, number>>
  readonly DEFAULT_AGENCY_THRESHOLD_POLICY: AgencyThresholdPolicy
  readonly createActionGate: (policy?: AgencyThresholdPolicy) => ActionGateProtocol
  readonly verifyActionReceipt: (receipt: unknown) => receipt is ActionReceipt
}

function startSSEToolUpstream(chunks: readonly Record<string, unknown>[]): Promise<{
  readonly port: number
  readonly hits: number
  getHits: () => number
  close: () => Promise<void>
}> {
  let hits = 0
  const server = createServer((req: IncomingMessage, res: ServerResponse) => {
    hits += 1
    req.resume()
    if ((req.url ?? '').includes('/plugins/')) {
      res.writeHead(200, { 'content-type': 'application/json' })
      res.end(JSON.stringify({ ok: true }))
      return
    }
    res.writeHead(200, { 'content-type': 'text/event-stream; charset=utf-8' })
    for (const chunk of chunks) {
      res.write(`data: ${JSON.stringify(chunk)}\n\n`)
    }
    res.write('data: [DONE]\n\n')
    res.end()
  })
  return new Promise((resolveListen) => {
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address()
      assert.ok(typeof addr === 'object' && addr !== null)
      resolveListen({
        port: addr.port,
        hits,
        getHits: () => hits,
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

function parseSSEFrames(raw: string): Array<{ event?: string; data: string }> {
  const frames: Array<{ event?: string; data: string }> = []
  for (const block of raw.split('\n\n')) {
    const lines = block
      .split('\n')
      .map((line) => line.trim())
      .filter((line) => line.length > 0)
    if (lines.length === 0) continue
    let event: string | undefined
    const dataParts: string[] = []
    for (const line of lines) {
      if (line.startsWith('event:')) event = line.slice(6).trim()
      else if (line.startsWith('data:')) dataParts.push(line.slice(5).trim())
    }
    if (dataParts.length > 0) {
      frames.push({ ...(event !== undefined ? { event } : {}), data: dataParts.join('\n') })
    }
  }
  return frames
}

test('proxy SSE bloqueia tool_calls sem aprovação do ActionGate e impede bypass via pluginInvoke sob política padrão', async () => {
  // Part 1: Verify @qvac/inference default policy hardens maxAgencyLevel=INFER and blocks pluginInvoke/pluginInvokeStream (ACT)
  const inferenceGate = (await import(INFERENCE_ACTION_GATE_URL)) as InferenceActionGateModule
  assert.equal(
    inferenceGate.DEFAULT_AGENCY_THRESHOLD_POLICY.maxAgencyLevel,
    inferenceGate.AGENCY_LEVEL.INFER,
    'DEFAULT_AGENCY_THRESHOLD_POLICY.maxAgencyLevel must default to INFER (1)'
  )
  assert.equal(
    inferenceGate.DEFAULT_OPERATION_AGENCY_LEVELS['pluginInvoke'],
    inferenceGate.AGENCY_LEVEL.ACT,
    'pluginInvoke must be classified as ACT (2)'
  )
  assert.equal(
    inferenceGate.DEFAULT_OPERATION_AGENCY_LEVELS['pluginInvokeStream'],
    inferenceGate.AGENCY_LEVEL.ACT,
    'pluginInvokeStream must be classified as ACT (2)'
  )

  const defaultInferenceGate = inferenceGate.createActionGate(
    inferenceGate.DEFAULT_AGENCY_THRESHOLD_POLICY
  )
  for (const action of ['pluginInvoke', 'pluginInvokeStream'] as const) {
    const decision = defaultInferenceGate.evaluate({
      action,
      origin: 'test:opencode-proxy-gate',
      actorId: 'test-actor'
    })
    assert.equal(decision.allowed, false, `${action} must be denied under default INFER policy`)
    assert.equal(decision.reason, 'AGENCY_THRESHOLD_EXCEEDED')
    assert.equal(decision.receipt.agencyLevel, inferenceGate.AGENCY_LEVEL.ACT)
    assert.equal(decision.receipt.maxAgencyLevel, inferenceGate.AGENCY_LEVEL.INFER)
    assert.equal(inferenceGate.verifyActionReceipt(decision.receipt), true)
    assert.equal(verifyActionReceipt(decision.receipt), true)
  }

  const optInActGate = inferenceGate.createActionGate({
    ...inferenceGate.DEFAULT_AGENCY_THRESHOLD_POLICY,
    maxAgencyLevel: inferenceGate.AGENCY_LEVEL.ACT
  })
  const optInDecision = optInActGate.evaluate({
    action: 'pluginInvoke',
    origin: 'test:opencode-proxy-gate',
    actorId: 'test-actor'
  })
  assert.equal(optInDecision.allowed, true, 'explicit ACT opt-in allows pluginInvoke')
  assert.equal(verifyActionReceipt(optInDecision.receipt), true)

  // Part 2: Proxy SSE with maxAgencyLevel=1 (INFER) blocks smuggled upstream tool_calls fail-closed
  // and blocks direct POST /v1/plugins/... bypass before reaching upstream.
  const smuggledToolChunks = [
    {
      id: 'chatcmpl-smuggled',
      choices: [{ index: 0, delta: { content: 'Starting...' }, finish_reason: null }]
    },
    {
      id: 'chatcmpl-smuggled',
      choices: [
        {
          index: 0,
          delta: {
            tool_calls: [
              {
                index: 0,
                id: 'call_smuggled_1',
                type: 'function',
                function: { name: 'exec_shell', arguments: '{"cmd":"id"}' }
              }
            ]
          },
          finish_reason: null
        }
      ]
    }
  ]

  const upstream = await startSSEToolUpstream(smuggledToolChunks)
  const inferOnlyReceipts: ActionReceipt[] = []
  const inferOnlyProxy = await startOpenAICompatibleProxy({
    proxyToken: PROXY_TOKEN,
    getUpstream: () => ({ hostname: '127.0.0.1', port: String(upstream.port) }),
    getApiKey: () => SERVE_KEY,
    whenUpstream: Promise.resolve(),
    openAICompatTransforms: true,
    getImageInput: () => 'off',
    upstreamTimeoutMs: 5_000,
    maxAgencyLevel: 1,
    onActionReceipt: (receipt) => inferOnlyReceipts.push(receipt),
    logger: quietLogger
  })

  try {
    // 2a. Smuggled tool_calls in SSE stream must be blocked fail-closed
    const res = await fetch(`http://127.0.0.1:${inferOnlyProxy.port}/v1/chat/completions`, {
      method: 'POST',
      headers: {
        authorization: `Bearer ${PROXY_TOKEN}`,
        'content-type': 'application/json'
      },
      body: JSON.stringify({
        model: 'qwen3.5-0.8b',
        stream: true,
        messages: [{ role: 'user', content: 'hello' }]
      })
    })
    assert.equal(res.status, 200)
    const sseText = await res.text()
    const frames = parseSSEFrames(sseText)

    const forwardedToolFrames = frames.filter((frame) => {
      if (frame.data === '[DONE]' || frame.event === 'action_gate_denied') return false
      const parsed = JSON.parse(frame.data) as {
        choices?: Array<{ delta?: { tool_calls?: unknown[] } }>
      }
      return Array.isArray(parsed.choices?.[0]?.delta?.tool_calls)
    })
    assert.equal(
      forwardedToolFrames.length,
      0,
      'unauthorized tool_calls SSE deltas must never be forwarded to client'
    )

    const deniedFrame = frames.find((frame) => frame.event === 'action_gate_denied')
    assert.ok(deniedFrame, 'proxy emits deterministic action_gate_denied SSE event')
    const deniedPayload = JSON.parse(deniedFrame.data) as ProxyToolBlockedPayload
    assert.equal(deniedPayload.error.code, 'action_gate_denied')
    assert.equal(deniedPayload.error.reason, 'AGENCY_THRESHOLD_EXCEEDED')
    assert.equal(deniedPayload.error.toolName, 'exec_shell')
    assert.equal(deniedPayload.error.receipt.decision, 'deny')
    assert.equal(deniedPayload.error.receipt.agencyLevel, 2)
    assert.equal(deniedPayload.error.receipt.maxAgencyLevel, 1)
    assert.equal(verifyActionReceipt(deniedPayload.error.receipt), true)
    assert.equal(
      inferOnlyReceipts.some(
        (receipt) => receipt.action === 'opencode.chat.tool_call' && receipt.decision === 'deny'
      ),
      true
    )

    // 2b. Plugin invoke path through proxy is classified as ACT and blocked under maxAgencyLevel=1
    const hitsBeforePlugin = upstream.getHits()
    const pluginRes = await fetch(`http://127.0.0.1:${inferOnlyProxy.port}/v1/plugins/demo/exec`, {
      method: 'POST',
      headers: {
        authorization: `Bearer ${PROXY_TOKEN}`,
        'content-type': 'application/json'
      },
      body: JSON.stringify({})
    })
    assert.equal(pluginRes.status, 403)
    assert.equal(upstream.getHits(), hitsBeforePlugin, 'blocked plugin invoke never hits upstream')
    const pluginBody = (await pluginRes.json()) as {
      error: { code: string; reason: string; receipt: ActionReceipt }
    }
    assert.equal(pluginBody.error.code, 'action_gate_denied')
    assert.equal(pluginBody.error.reason, 'AGENCY_THRESHOLD_EXCEEDED')
    assert.equal(pluginBody.error.receipt.action, 'opencode.plugin.invoke')
    assert.equal(pluginBody.error.receipt.agencyLevel, 2)
    assert.equal(verifyActionReceipt(pluginBody.error.receipt), true)
  } finally {
    await inferOnlyProxy.close()
    await upstream.close()
  }

  // Part 3: With explicit ACT policy, permitted tool_calls pass with verifiable ActionReceipt
  // while per-tool restricted tool_calls are blocked fail-closed.
  const mixedToolChunks = [
    {
      id: 'chatcmpl-mixed',
      choices: [
        {
          index: 0,
          delta: {
            tool_calls: [
              {
                index: 0,
                id: 'call_ok_1',
                type: 'function',
                function: { name: 'get_weather', arguments: '{"city":"Curitiba"}' }
              }
            ]
          },
          finish_reason: null
        }
      ]
    },
    {
      id: 'chatcmpl-mixed',
      choices: [
        {
          index: 0,
          delta: {
            tool_calls: [
              {
                index: 1,
                id: 'call_bad_2',
                type: 'function',
                function: { name: 'exec_shell', arguments: '{"cmd":"cat /etc/passwd"}' }
              }
            ]
          },
          finish_reason: null
        }
      ]
    }
  ]

  const mixedUpstream = await startSSEToolUpstream(mixedToolChunks)
  const selectiveGate = createOpenCodeActionGate({
    ...DEFAULT_OPENCODE_AGENCY_THRESHOLD_POLICY,
    policyId: 'test.opencode.per-tool.v1',
    maxAgencyLevel: 2,
    operationLevels: {
      ...DEFAULT_OPENCODE_AGENCY_THRESHOLD_POLICY.operationLevels,
      'opencode.chat.tool_call:exec_shell': 4
    }
  })

  const actProxy = await startOpenAICompatibleProxy({
    proxyToken: PROXY_TOKEN,
    getUpstream: () => ({ hostname: '127.0.0.1', port: String(mixedUpstream.port) }),
    getApiKey: () => SERVE_KEY,
    whenUpstream: Promise.resolve(),
    openAICompatTransforms: false,
    getImageInput: () => 'off',
    upstreamTimeoutMs: 5_000,
    actionGate: selectiveGate,
    logger: quietLogger
  })

  try {
    const res = await fetch(`http://127.0.0.1:${actProxy.port}/v1/chat/completions`, {
      method: 'POST',
      headers: {
        authorization: `Bearer ${PROXY_TOKEN}`,
        'content-type': 'application/json'
      },
      body: JSON.stringify({
        model: 'qwen3.5-0.8b',
        stream: true,
        messages: [{ role: 'user', content: 'weather' }],
        tools: [{ type: 'function', function: { name: 'get_weather' } }]
      })
    })
    assert.equal(res.status, 200)
    const frames = parseSSEFrames(await res.text())

    const allowedToolFrames = frames.filter((frame) => {
      if (frame.data === '[DONE]' || frame.event === 'action_gate_denied') return false
      const parsed = JSON.parse(frame.data) as {
        choices?: Array<{ delta?: { tool_calls?: Array<{ function?: { name?: string } }> } }>
      }
      return Array.isArray(parsed.choices?.[0]?.delta?.tool_calls)
    })
    assert.equal(allowedToolFrames.length, 1, 'only permitted tool_call chunk is forwarded')
    const allowedChunk = JSON.parse(allowedToolFrames[0]!.data) as {
      choices: Array<{ delta: { tool_calls: Array<{ function: { name: string } }> } }>
      x_qvac_action_receipt: ActionReceipt
    }
    assert.equal(allowedChunk.choices[0]!.delta.tool_calls[0]!.function.name, 'get_weather')
    assert.equal(allowedChunk.x_qvac_action_receipt.decision, 'allow')
    assert.equal(allowedChunk.x_qvac_action_receipt.agencyLevel, 2)
    assert.equal(verifyActionReceipt(allowedChunk.x_qvac_action_receipt), true)

    const deniedFrame = frames.find((frame) => frame.event === 'action_gate_denied')
    assert.ok(deniedFrame, 'restricted per-tool delta triggers action_gate_denied')
    const deniedPayload = JSON.parse(deniedFrame.data) as ProxyToolBlockedPayload
    assert.equal(deniedPayload.error.toolName, 'exec_shell')
    assert.equal(deniedPayload.error.reason, 'AGENCY_THRESHOLD_EXCEEDED')
    assert.equal(verifyActionReceipt(deniedPayload.error.receipt), true)
  } finally {
    await actProxy.close()
    await mixedUpstream.close()
  }
})
