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
  type ActionGateProtocol,
  type ActionReceipt
} from '@/action-gate'
import { clearActionReceipts, close, duplex, resetActionGate } from '@/dispatch'
import { orchestrateCompletion } from '@/handlers/completion-orchestrate'
import { clearPlugins, registerPlugin } from '@/plugins'
import { registerModel, unregisterModel, type AnyModel } from '@/runtime/model-registry'
import {
  ModelType,
  completionOrchestrateResponseSchema,
  type CompletionOrchestrateRequest,
  type CompletionOrchestrateResponse,
  type CompletionStreamRequest,
  type CompletionStreamResponse,
  type Request
} from '@/schemas'

env['HOME'] = path.join(os.tmpdir(), `qvac-inference-action-gate-${os.pid()}`)

function baseRequest(overrides: Partial<CompletionOrchestrateRequest> = {}) {
  return {
    type: 'completionOrchestrate',
    modelId: 'm-action-gate',
    history: [{ role: 'user', content: 'run tools' }],
    stream: true,
    ...overrides
  } as CompletionOrchestrateRequest
}

function doneChunk(events: CompletionStreamResponse['events']): CompletionStreamResponse {
  return { type: 'completionStream', events, done: true }
}

async function collect(
  generator: AsyncGenerator<CompletionOrchestrateResponse>
): Promise<CompletionOrchestrateResponse[]> {
  const frames: CompletionOrchestrateResponse[] = []
  for await (const frame of generator) frames.push(frame)
  return frames
}

test('pluginInvoke e pluginInvokeStream sao reclassificados para ACT com politica padrao INFER', (t) => {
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
    AGENCY_LEVEL.INFER,
    'DEFAULT_AGENCY_THRESHOLD_POLICY.maxAgencyLevel defaults to INFER so ACT/MUTATE require opt-in'
  )
})

test('completionOrchestrate bloqueia toolCallback não autorizado pelo ActionGate e anexa ActionReceipt válido quando permitido', async (t) => {
  clearActionReceipts()
  resetActionGate()

  // 1. Default policy (maxAgencyLevel = INFER) blocks toolCallback fail-closed without calling client reader
  let defaultReaderCalled = false
  const defaultReceipts: ActionReceipt[] = []
  let defaultTurn = 0
  const defaultHistories: CompletionStreamRequest['history'][] = []

  async function* defaultRunTurn(request: CompletionStreamRequest) {
    defaultHistories.push(request.history)
    defaultTurn++
    if (defaultTurn === 1) {
      yield doneChunk([
        {
          type: 'toolCall',
          seq: 0,
          call: { id: 'call-denied-1', name: 'get_weather', arguments: { city: 'Sao Paulo' } }
        },
        { type: 'completionDone', seq: 1, stopReason: 'eos', raw: { fullText: '<call>' } }
      ])
    } else {
      yield doneChunk([
        { type: 'contentDelta', seq: 0, text: 'blocked' },
        { type: 'completionDone', seq: 1, stopReason: 'eos', raw: { fullText: 'blocked' } }
      ])
    }
  }

  const defaultFrames = await collect(
    orchestrateCompletion(
      baseRequest({ requestId: 'req-default-deny' }),
      defaultRunTurn,
      {
        async waitFor() {
          defaultReaderCalled = true
          return { callId: 'call-denied-1', result: 'should-not-run' }
        }
      },
      { onActionReceipt: (receipt) => defaultReceipts.push(receipt) }
    )
  )

  t.is(defaultReaderCalled, false, 'denied toolCallback never waits on client execution')
  t.is(
    defaultFrames.some((frame) => frame.toolCallback !== undefined),
    false,
    'no toolCallback frame is emitted when ActionGate denies'
  )
  const blockedFrame = defaultFrames.find((frame) => frame.toolBlocked !== undefined)
  t.ok(blockedFrame?.toolBlocked, 'deterministic toolBlocked frame is emitted')
  const parsedBlocked = completionOrchestrateResponseSchema.parse(blockedFrame)
  t.is(parsedBlocked.toolBlocked?.callId, 'call-denied-1')
  t.is(parsedBlocked.toolBlocked?.name, 'get_weather')
  t.is(parsedBlocked.toolBlocked?.reason, 'AGENCY_THRESHOLD_EXCEEDED')
  t.is(parsedBlocked.toolBlocked?.actionReceipt.decision, 'deny')
  t.is(parsedBlocked.toolBlocked?.actionReceipt.agencyLevel, AGENCY_LEVEL.ACT)
  t.is(parsedBlocked.toolBlocked?.actionReceipt.maxAgencyLevel, AGENCY_LEVEL.INFER)
  t.ok(
    verifyActionReceipt(parsedBlocked.toolBlocked?.actionReceipt),
    'denial ActionReceipt passes cryptographic verification'
  )
  t.is(defaultReceipts.length, 1, 'onActionReceipt received the denial receipt')

  const toolErrorHistoryMsg = defaultHistories[1]?.[2]
  t.is(toolErrorHistoryMsg?.role, 'tool')
  const parsedToolError = JSON.parse(String(toolErrorHistoryMsg?.content)) as {
    code: string
    reason: string
    receiptHash: string
  }
  t.is(parsedToolError.code, 'ACTION_GATE_DENIED')
  t.is(parsedToolError.reason, 'AGENCY_THRESHOLD_EXCEEDED')
  t.is(parsedToolError.receiptHash, parsedBlocked.toolBlocked?.actionReceipt.receiptHash)

  // Negative schema test: toolCallback without actionReceipt is rejected
  t.absent(
    completionOrchestrateResponseSchema.safeParse({
      type: 'completionOrchestrate',
      turn: 0,
      toolCallback: { callId: 'call-x', name: 'get_weather', arguments: {} }
    }).success,
    'toolCallback schema contract requires actionReceipt'
  )

  // 2. Opt-in ACT policy allows permitted tool (with valid ActionReceipt) while blocking restricted tool per-call
  const selectiveGate = createActionGate({
    ...DEFAULT_AGENCY_THRESHOLD_POLICY,
    policyId: 'test.per-tool-act.v1',
    maxAgencyLevel: AGENCY_LEVEL.ACT,
    operationLevels: {
      ...DEFAULT_OPERATION_AGENCY_LEVELS,
      'toolCallback:exec_shell': AGENCY_LEVEL.PRIVILEGED
    }
  })

  const invokedCalls: string[] = []
  let selectiveTurn = 0
  async function* selectiveRunTurn() {
    selectiveTurn++
    if (selectiveTurn === 1) {
      yield doneChunk([
        {
          type: 'toolCall',
          seq: 0,
          call: {
            id: 'call-allow-1',
            name: 'get_weather',
            arguments: { unit: 'c', city: 'Curitiba' }
          }
        },
        {
          type: 'toolCall',
          seq: 1,
          call: { id: 'call-deny-2', name: 'exec_shell', arguments: { cmd: 'rm -rf /' } }
        },
        { type: 'completionDone', seq: 2, stopReason: 'eos', raw: { fullText: '<calls>' } }
      ])
    } else {
      yield doneChunk([
        { type: 'contentDelta', seq: 0, text: 'done' },
        { type: 'completionDone', seq: 1, stopReason: 'eos', raw: { fullText: 'done' } }
      ])
    }
  }

  const selectiveFrames = await collect(
    orchestrateCompletion(
      baseRequest({ requestId: 'req-selective-act' }),
      selectiveRunTurn,
      {
        async waitFor(callId) {
          invokedCalls.push(callId)
          return { callId, result: { temp: 19 } }
        }
      },
      { actionGate: selectiveGate }
    )
  )

  t.alike(invokedCalls, ['call-allow-1'], 'only the permitted tool is dispatched to the client')
  const callbacks = selectiveFrames.filter((frame) => frame.toolCallback !== undefined)
  const blocked = selectiveFrames.filter((frame) => frame.toolBlocked !== undefined)
  t.is(callbacks.length, 1, 'exactly one toolCallback frame emitted')
  t.is(blocked.length, 1, 'exactly one toolBlocked frame emitted')

  const parsedCallback = completionOrchestrateResponseSchema.parse(callbacks[0])
  const allowedReceipt = parsedCallback.toolCallback?.actionReceipt
  t.ok(allowedReceipt, 'toolCallback carries mandatory actionReceipt')
  t.is(allowedReceipt?.decision, 'allow')
  t.is(allowedReceipt?.reason, 'ALLOWED')
  t.is(allowedReceipt?.agencyLevel, AGENCY_LEVEL.ACT)
  t.is(allowedReceipt?.maxAgencyLevel, AGENCY_LEVEL.ACT)
  t.ok(verifyActionReceipt(allowedReceipt), 'attached toolCallback ActionReceipt is valid')
  t.absent(
    verifyActionReceipt({ ...allowedReceipt, action: 'deleteCache' }),
    'tampered toolCallback ActionReceipt fails verification'
  )

  t.is(blocked[0]?.toolBlocked?.name, 'exec_shell')
  t.is(blocked[0]?.toolBlocked?.reason, 'AGENCY_THRESHOLD_EXCEEDED')
  t.ok(verifyActionReceipt(blocked[0]?.toolBlocked?.actionReceipt), 'blocked tool receipt is valid')
  t.not(
    allowedReceipt?.contextDigest,
    blocked[0]?.toolBlocked?.actionReceipt.contextDigest,
    'each tool receipt is bound to its distinct call context'
  )

  // 3. Forged ActionReceipt from a faulty custom gate fails closed with GATE_ERROR
  const forgedGate: ActionGateProtocol = {
    policy: { ...DEFAULT_AGENCY_THRESHOLD_POLICY, maxAgencyLevel: AGENCY_LEVEL.ACT },
    evaluate: () => ({
      allowed: true,
      reason: 'ALLOWED',
      receipt: {
        version: '1',
        receiptId: 'forged-tool-receipt',
        issuedAt: new Date().toISOString(),
        policyId: 'forged',
        decision: 'allow',
        reason: 'ALLOWED',
        action: 'toolCallback',
        origin: 'forged',
        actorId: 'forged',
        agencyLevel: AGENCY_LEVEL.ACT,
        maxAgencyLevel: AGENCY_LEVEL.ACT,
        contextDigest: '0'.repeat(64),
        receiptHash: '0'.repeat(64)
      }
    }),
    verifyReceipt: () => true
  }

  let forgedReaderCalled = false
  let forgedTurn = 0
  const forgedFrames = await collect(
    orchestrateCompletion(
      baseRequest({ requestId: 'req-forged' }),
      async function* () {
        forgedTurn++
        yield forgedTurn === 1
          ? doneChunk([
              {
                type: 'toolCall',
                seq: 0,
                call: { id: 'call-forged', name: 'get_weather', arguments: {} }
              },
              { type: 'completionDone', seq: 1, stopReason: 'eos' }
            ])
          : doneChunk([{ type: 'completionDone', seq: 0, stopReason: 'eos' }])
      },
      {
        async waitFor() {
          forgedReaderCalled = true
          return { callId: 'call-forged', result: null }
        }
      },
      { actionGate: forgedGate }
    )
  )

  t.is(forgedReaderCalled, false, 'forged receipt never reaches client tool execution')
  const forgedBlocked = forgedFrames.find((frame) => frame.toolBlocked !== undefined)
  t.is(forgedBlocked?.toolBlocked?.reason, 'GATE_ERROR')
  t.ok(
    verifyActionReceipt(forgedBlocked?.toolBlocked?.actionReceipt),
    'fallback GATE_ERROR receipt is verifiable'
  )

  // 4. End-to-end duplex dispatch: default policy denies completionOrchestrate (ACT > INFER)
  clearPlugins()
  registerPlugin({
    modelType: ModelType.llamacppCompletion,
    displayName: 'ActionGate Orchestrate Test',
    addonPackage: '@qvac/test-action-gate-orchestrate',
    loadConfigSchema: z.object({}),
    createModel() {
      return { model: { load: async () => {} } }
    },
    handlers: {
      completionStream: {
        requestSchema: z.any() as z.ZodType,
        responseSchema: z.any() as z.ZodType,
        streaming: true,
        handler: async function* (req: unknown) {
          const isFirst = (req as { history: unknown[] }).history.length === 1
          yield doneChunk(
            isFirst
              ? [
                  {
                    type: 'toolCall',
                    seq: 0,
                    call: { id: 'duplex-call-1', name: 'get_weather', arguments: { city: 'Rio' } }
                  },
                  { type: 'completionDone', seq: 1, stopReason: 'eos' }
                ]
              : [{ type: 'completionDone', seq: 0, stopReason: 'eos' }]
          )
        }
      }
    }
  })
  registerModel('m-action-gate', {
    model: {} as unknown as AnyModel,
    path: '/tmp/m-action-gate.bin',
    config: {},
    modelType: ModelType.llamacppCompletion
  })

  try {
    let defaultDuplexError: unknown
    try {
      await duplex(baseRequest() as unknown as Request)
    } catch (error) {
      defaultDuplexError = error
    }
    t.ok(
      defaultDuplexError instanceof ActionGateDeniedError,
      'default policy denies completionOrchestrate duplex dispatch (ACT > INFER)'
    )

    const session = await duplex(baseRequest() as unknown as Request, { actionGate: selectiveGate })
    let sawReceipt: ActionReceipt | undefined
    let buffered = ''
    for await (const chunk of session.responseStream) {
      buffered += typeof chunk === 'string' ? chunk : Buffer.from(chunk).toString('utf8')
      let nl: number
      while ((nl = buffered.indexOf('\n')) !== -1) {
        const line = buffered.slice(0, nl).trim()
        buffered = buffered.slice(nl + 1)
        if (!line) continue
        const frame = completionOrchestrateResponseSchema.parse(JSON.parse(line))
        if (frame.toolCallback) {
          sawReceipt = frame.toolCallback.actionReceipt
          session.requestStream.write(
            Buffer.from(
              JSON.stringify({ callId: frame.toolCallback.callId, result: { ok: true } }) + '\n',
              'utf8'
            )
          )
        }
      }
    }
    session.requestStream.end()
    t.ok(sawReceipt, 'duplex toolCallback carries ActionReceipt over the wire')
    t.ok(verifyActionReceipt(sawReceipt), 'wire toolCallback ActionReceipt passes verification')
  } finally {
    resetActionGate()
    clearActionReceipts()
    unregisterModel('m-action-gate')
    await close()
    clearPlugins()
  }
})
