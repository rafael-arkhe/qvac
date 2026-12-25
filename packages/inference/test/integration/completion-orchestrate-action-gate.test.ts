import test from 'brittle'
import { z } from 'zod'
import env from 'bare-env'
import os from 'bare-os'
import path from 'bare-path'
import Buffer from 'bare-buffer'
import {
  AGENCY_LEVEL,
  ActionGateDeniedError,
  DEFAULT_AGENCY_THRESHOLD_POLICY,
  DEFAULT_OPERATION_AGENCY_LEVELS,
  createActionGate,
  verifyActionReceipt,
  type ActionContext,
  type ActionGateProtocol,
  type ActionReceipt
} from '@/action-gate'
import { clearActionReceipts, close, duplex, resetActionGate, setActionGate } from '@/dispatch'
import { orchestrateCompletion } from '@/handlers/completion-orchestrate'
import { clearPlugins, registerPlugin } from '@/plugins/registry'
import { registerModel, unregisterModel, type AnyModel } from '@/runtime/model-registry'
import {
  ModelType,
  completionOrchestrateResponseSchema,
  type CompletionOrchestrateRequest,
  type CompletionOrchestrateResponse,
  type CompletionStreamRequest,
  type CompletionStreamResponse
} from '@/schemas/index'

env['HOME'] = path.join(os.tmpdir(), `qvac-inference-action-gate-test-${os.pid()}`)

function baseRequest(overrides: Partial<CompletionOrchestrateRequest> = {}) {
  return {
    type: 'completionOrchestrate',
    modelId: 'm-action-gate',
    requestId: 'req-action-gate-1',
    history: [{ role: 'user', content: 'run tools' }],
    stream: true,
    ...overrides
  } as CompletionOrchestrateRequest
}

function doneChunk(events: CompletionStreamResponse['events']): CompletionStreamResponse {
  return { type: 'completionStream', events, done: true }
}

function contentTurn(text: string): CompletionStreamResponse {
  return doneChunk([
    { type: 'contentDelta', seq: 0, text },
    { type: 'completionDone', seq: 1, stopReason: 'eos', raw: { fullText: text } }
  ])
}

function multiToolTurn(
  calls: readonly { id: string; name: string; arguments: Record<string, unknown> }[]
): CompletionStreamResponse {
  return doneChunk([
    ...calls.map((call, seq) => ({ type: 'toolCall' as const, seq, call })),
    {
      type: 'completionDone',
      seq: calls.length,
      stopReason: 'eos',
      raw: { fullText: calls.map((c) => `<call ${c.name}>`).join('') }
    }
  ])
}

async function collect(
  generator: AsyncGenerator<CompletionOrchestrateResponse>
): Promise<CompletionOrchestrateResponse[]> {
  const frames: CompletionOrchestrateResponse[] = []
  for await (const frame of generator) frames.push(frame)
  return frames
}

test('pluginInvoke e pluginInvokeStream sao reclassificados para ACT mantendo maxAgencyLevel MUTATE', (t) => {
  t.is(
    DEFAULT_OPERATION_AGENCY_LEVELS['pluginInvoke'],
    AGENCY_LEVEL.ACT,
    'pluginInvoke requires AGENCY_LEVEL.ACT'
  )
  t.is(
    DEFAULT_OPERATION_AGENCY_LEVELS['pluginInvokeStream'],
    AGENCY_LEVEL.ACT,
    'pluginInvokeStream requires AGENCY_LEVEL.ACT'
  )
  t.is(
    DEFAULT_OPERATION_AGENCY_LEVELS['toolCallback'],
    AGENCY_LEVEL.ACT,
    'toolCallback requires AGENCY_LEVEL.ACT'
  )
  t.is(
    DEFAULT_AGENCY_THRESHOLD_POLICY.maxAgencyLevel,
    AGENCY_LEVEL.MUTATE,
    'DEFAULT_AGENCY_THRESHOLD_POLICY.maxAgencyLevel remains MUTATE for consumer compatibility'
  )
})

test('completionOrchestrate exige aprovação do ActionGate e anexa ActionReceipt em cada toolCallback', async (t) => {
  clearActionReceipts()
  resetActionGate()

  const evaluatedContexts: ActionContext[] = []
  const observedReceipts: ActionReceipt[] = []
  const baseGate = createActionGate(DEFAULT_AGENCY_THRESHOLD_POLICY)
  const spyGate: ActionGateProtocol = {
    policy: baseGate.policy,
    evaluate(context) {
      evaluatedContexts.push(context)
      return baseGate.evaluate(context)
    },
    verifyReceipt: baseGate.verifyReceipt
  }

  let turn = 0
  async function* runTurn(_request: CompletionStreamRequest) {
    turn++
    if (turn === 1) {
      yield multiToolTurn([
        { id: 'call-1', name: 'get_weather', arguments: { city: 'Sao Paulo' } },
        { id: 'call-2', name: 'get_time', arguments: { tz: 'America/Sao_Paulo' } }
      ])
    } else {
      yield contentTurn('24C, 15:00.')
    }
  }

  const reader = {
    async waitFor(callId: string) {
      if (callId === 'call-1') return { callId, result: { temp: 24 } }
      if (callId === 'call-2') return { callId, result: { time: '15:00' } }
      throw new Error(`unexpected callId ${callId}`)
    }
  }

  try {
    const frames = await collect(
      orchestrateCompletion(baseRequest(), runTurn, reader, {
        actionGate: spyGate,
        onActionReceipt: (receipt) => observedReceipts.push(receipt)
      })
    )

    const callbacks = frames.filter((frame) => frame.toolCallback !== undefined)
    t.is(callbacks.length, 2, 'emits one toolCallback frame per model tool call')
    t.is(evaluatedContexts.length, 2, 'ActionGate evaluated every toolCallback individually')
    t.is(observedReceipts.length, 2, 'onActionReceipt received one receipt per toolCallback')

    for (let i = 0; i < callbacks.length; i++) {
      const frame = callbacks[i]!
      const parsed = completionOrchestrateResponseSchema.parse(frame)
      const receipt = parsed.toolCallback!.actionReceipt
      t.ok(verifyActionReceipt(receipt), `callback #${i + 1} carries a verifiable ActionReceipt`)
      t.is(receipt.decision, 'allow')
      t.is(receipt.reason, 'ALLOWED')
      t.is(receipt.action, 'toolCallback')
      t.is(receipt.agencyLevel, AGENCY_LEVEL.ACT)
      t.is(receipt.requestId, 'req-action-gate-1')
      t.is(receipt.receiptHash, observedReceipts[i]!.receiptHash)
    }

    t.not(
      callbacks[0]!.toolCallback!.actionReceipt.contextDigest,
      callbacks[1]!.toolCallback!.actionReceipt.contextDigest,
      'each toolCallback receipt is bound to its distinct tool call context'
    )

    // Negative test: schema rejects toolCallback without actionReceipt
    t.absent(
      completionOrchestrateResponseSchema.safeParse({
        type: 'completionOrchestrate',
        turn: 0,
        toolCallback: { callId: 'call-x', name: 'get_weather', arguments: {} }
      }).success,
      'toolCallback contract requires actionReceipt'
    )
  } finally {
    resetActionGate()
    clearActionReceipts()
  }
})

test('completionOrchestrate bloqueia toolCallback fail-closed quando ActionGate nega', async (t) => {
  clearActionReceipts()
  resetActionGate()

  const inferOnlyGate = createActionGate({
    ...DEFAULT_AGENCY_THRESHOLD_POLICY,
    policyId: 'test.infer-only.v1',
    maxAgencyLevel: AGENCY_LEVEL.INFER
  })

  let waitCalled = 0
  async function* runTurn(_request: CompletionStreamRequest) {
    yield multiToolTurn([{ id: 'call-blocked', name: 'delete_files', arguments: { path: '/' } }])
  }
  const reader = {
    async waitFor(callId: string) {
      waitCalled++
      return { callId, result: 'should-not-run' }
    }
  }

  const emittedFrames: CompletionOrchestrateResponse[] = []
  let caught: unknown
  try {
    for await (const frame of orchestrateCompletion(baseRequest(), runTurn, reader, {
      actionGate: inferOnlyGate
    })) {
      emittedFrames.push(frame)
    }
  } catch (error) {
    caught = error
  } finally {
    resetActionGate()
    clearActionReceipts()
  }

  t.ok(caught instanceof ActionGateDeniedError, 'throws ActionGateDeniedError when denied')
  const denied = caught as ActionGateDeniedError
  t.is(denied.decision.allowed, false)
  t.is(denied.decision.reason, 'AGENCY_THRESHOLD_EXCEEDED')
  t.is(denied.receipt.action, 'toolCallback')
  t.is(denied.receipt.agencyLevel, AGENCY_LEVEL.ACT)
  t.is(denied.receipt.maxAgencyLevel, AGENCY_LEVEL.INFER)
  t.ok(verifyActionReceipt(denied.receipt), 'denial receipt is cryptographically valid')
  t.is(
    emittedFrames.some((frame) => frame.toolCallback !== undefined),
    false,
    'no toolCallback frame is emitted when ActionGate denies'
  )
  t.is(waitCalled, 0, 'reader.waitFor is never called for a denied toolCallback')
})

test('completionOrchestrate falha fechado diante de ActionReceipt forjado no ActionGate', async (t) => {
  clearActionReceipts()
  resetActionGate()

  const forgedGate: ActionGateProtocol = {
    policy: DEFAULT_AGENCY_THRESHOLD_POLICY,
    evaluate: () => ({
      allowed: true,
      reason: 'ALLOWED',
      receipt: {
        version: '1',
        receiptId: 'forged-tool-callback',
        issuedAt: new Date().toISOString(),
        policyId: 'forged',
        decision: 'allow',
        reason: 'ALLOWED',
        action: 'toolCallback',
        origin: 'forged',
        actorId: 'forged',
        agencyLevel: AGENCY_LEVEL.ACT,
        maxAgencyLevel: AGENCY_LEVEL.MUTATE,
        contextDigest: '0'.repeat(64),
        receiptHash: '0'.repeat(64)
      }
    }),
    verifyReceipt: () => true
  }

  let waitCalled = 0
  async function* runTurn(_request: CompletionStreamRequest) {
    yield multiToolTurn([{ id: 'call-forged', name: 'exec_cmd', arguments: { cmd: 'id' } }])
  }
  const reader = {
    async waitFor(callId: string) {
      waitCalled++
      return { callId, result: 'should-not-run' }
    }
  }

  const emittedFrames: CompletionOrchestrateResponse[] = []
  let caught: unknown
  try {
    for await (const frame of orchestrateCompletion(baseRequest(), runTurn, reader, {
      actionGate: forgedGate
    })) {
      emittedFrames.push(frame)
    }
  } catch (error) {
    caught = error
  } finally {
    resetActionGate()
    clearActionReceipts()
  }

  t.ok(caught instanceof ActionGateDeniedError, 'forged receipt triggers ActionGateDeniedError')
  const denied = caught as ActionGateDeniedError
  t.is(denied.decision.reason, 'GATE_ERROR')
  t.ok(verifyActionReceipt(denied.receipt), 'fallback denial receipt is cryptographically valid')
  t.is(
    emittedFrames.some((frame) => frame.toolCallback !== undefined),
    false,
    'no toolCallback frame is emitted for a forged receipt'
  )
  t.is(waitCalled, 0, 'reader.waitFor is never called for a forged receipt')
})

test('duplex completionOrchestrate anexa ActionReceipt verificavel em toolCallback de ponta a ponta', async (t) => {
  clearPlugins()
  clearActionReceipts()
  resetActionGate()

  let turn = 0
  registerPlugin({
    modelType: ModelType.llamacppCompletion,
    displayName: 'ActionGate test completion',
    addonPackage: '@qvac/test-addon',
    loadConfigSchema: z.object({}),
    createModel() {
      return { model: { load: async function () {} } }
    },
    handlers: {
      completionStream: {
        requestSchema: z.any() as z.ZodType,
        responseSchema: z.any() as z.ZodType,
        streaming: true,
        handler: async function* () {
          turn++
          yield turn === 1
            ? multiToolTurn([
                { id: 'duplex-call-1', name: 'get_weather', arguments: { city: 'Rio' } }
              ])
            : contentTurn('30C.')
        }
      }
    }
  })

  registerModel('m-duplex-action-gate', {
    model: {} as unknown as AnyModel,
    path: '/tmp/m-duplex-action-gate.gguf',
    config: {},
    modelType: ModelType.llamacppCompletion
  })
  setActionGate(createActionGate(DEFAULT_AGENCY_THRESHOLD_POLICY))

  try {
    const session = await duplex(baseRequest({ modelId: 'm-duplex-action-gate' }))
    const frames: CompletionOrchestrateResponse[] = []
    let buffer = ''

    for await (const chunk of session.responseStream) {
      buffer += typeof chunk === 'string' ? chunk : Buffer.from(chunk).toString('utf8')
      let nl: number
      while ((nl = buffer.indexOf('\n')) !== -1) {
        const line = buffer.slice(0, nl).trim()
        buffer = buffer.slice(nl + 1)
        if (!line) continue
        const frame = completionOrchestrateResponseSchema.parse(JSON.parse(line))
        frames.push(frame)
        if (frame.toolCallback) {
          session.requestStream.write(
            Buffer.from(
              JSON.stringify({ callId: frame.toolCallback.callId, result: { temp: 30 } }) + '\n',
              'utf8'
            )
          )
        }
      }
    }
    session.requestStream.end()

    const callbacks = frames.filter((frame) => frame.toolCallback !== undefined)
    t.is(callbacks.length, 1, 'duplex emitted one mediated toolCallback')
    const receipt = callbacks[0]!.toolCallback!.actionReceipt
    t.ok(verifyActionReceipt(receipt), 'duplex toolCallback carries a verifiable ActionReceipt')
    t.is(receipt.action, 'toolCallback')
    t.is(receipt.agencyLevel, AGENCY_LEVEL.ACT)
    t.is(frames.at(-1)?.done, true, 'duplex orchestration completed cleanly')
  } finally {
    unregisterModel('m-duplex-action-gate')
    resetActionGate()
    clearActionReceipts()
    await close()
    clearPlugins()
  }
})
