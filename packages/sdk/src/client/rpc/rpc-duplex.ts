import type RPC from 'bare-rpc'
import {
  PROFILING_TRAILER_KEY,
  nowMs,
  shouldIncludeServerBreakdown,
  shouldIncludeResourceGauges,
  generateId as createProfileId,
  createProfilingMeta,
  createProfilingDisabledMeta,
  injectProfilingMetaIntoObject,
  extractProfilingMeta,
  recordFailure,
  type Request,
  type RPCOptions
} from '@qvac/inference/surface'
import { withTimeout } from '@/utils/withTimeout'
import { getClientLogger, summarizeRequest } from '@/logging'
import { createDuplexSession, getWorkerLifeSignal } from '#rpc'
import { createClientStreamTimings, recordClientStreamEvents } from './profiling'

const logger = getClientLogger()

export interface DuplexWritable {
  write(chunk: Uint8Array): void
  end(): void
  destroy(): void
}

export interface DuplexReadable extends AsyncIterable<Buffer | string> {
  destroy(): void
}

export interface DuplexSession {
  requestStream: DuplexWritable
  responseStream: DuplexReadable
}

export interface DuplexPreparedContext {
  profilingEnabled: boolean
  signalDisable: boolean
}

export interface DuplexContext {
  stampSession<T extends Request>(request: T, options?: RPCOptions): T | Promise<T>
  stampDeadline<T extends Request>(request: T, options?: RPCOptions): T
  assertStampedSessionUsable(request: Request, options: RPCOptions | undefined): void
  getConnectedRpc(options: RPCOptions | undefined): RPC | undefined
  prepareRPCContext(
    requestType: Request['type'],
    perCallProfiling: RPCOptions['profiling'] | undefined,
    rpc?: RPC
  ): Promise<DuplexPreparedContext>
  parseRequest<T extends Request>(request: T): Request
  getNextCommandId(): number
  iterateTransport<T>(
    source: AsyncGenerator<T>,
    options: RPCOptions | undefined,
    lifeSignal?: AbortSignal | null
  ): AsyncGenerator<T>
}

function isPromise<T>(value: T | Promise<T>): value is Promise<T> {
  return value instanceof Promise
}

/** The two streams of a duplex request over a connection to another process's runtime. */
function connectionDuplex(rpc: RPC, payload: string, commandId: number) {
  const req = rpc.request(commandId)
  const requestStream = req.createRequestStream()
  const responseStream = req.createResponseStream({ encoding: 'utf-8' })
  // As the worker hosts do: an error of the request stream reaches the consumer
  // through the response stream instead of being thrown uncaught.
  requestStream.on('error', (error: unknown) => responseStream.destroy(error as Error))
  requestStream.write(payload, 'utf-8')
  return { requestStream, responseStream }
}

// bare-rpc's own teardown can destroy the duplex streams with the raw
// transport error before the worker-life-signal's onAbort handler (in
// `createDuplexSession`) gets to destroy them with the classified one —
// same race as the plain reply/stream paths above, so route consumption
// through the same remap.
function toAsyncGenerator<T>(iterable: AsyncIterable<T>): AsyncGenerator<T> {
  return (async function* () {
    yield* iterable
  })()
}

function withTransportDuplex(
  raw: DuplexReadable,
  options: RPCOptions | undefined,
  lifeSignal: AbortSignal | null,
  iterateTransport: DuplexContext['iterateTransport']
): DuplexReadable {
  const generator = iterateTransport(toAsyncGenerator(raw), options, lifeSignal)
  return {
    [Symbol.asyncIterator]() {
      return generator[Symbol.asyncIterator]()
    },
    destroy() {
      raw.destroy()
    }
  }
}

type OpenDuplex = (
  payload: string,
  commandId: number
) => ReturnType<typeof createDuplexSession> | ReturnType<typeof connectionDuplex>

export async function duplex<T extends Request>(
  input: T,
  options: RPCOptions | undefined,
  context: DuplexContext
): Promise<DuplexSession> {
  const stamped = context.stampSession(context.stampDeadline(input, options), options)
  const request = isPromise(stamped) ? await stamped : stamped
  context.assertStampedSessionUsable(request, options)
  const connectedRpc = context.getConnectedRpc(options)
  const ctx = await context.prepareRPCContext(request.type, options?.profiling, connectedRpc)
  const openDuplex: OpenDuplex = connectedRpc
    ? (payload, commandId) => connectionDuplex(connectedRpc, payload, commandId)
    : createDuplexSession

  if (!ctx.profilingEnabled) {
    return duplexBase(request, ctx.signalDisable, openDuplex, context, options)
  }
  return duplexProfiled(request, openDuplex, context, options)
}

async function duplexBase<T extends Request>(
  request: T,
  signalDisable: boolean,
  openDuplex: OpenDuplex,
  context: DuplexContext,
  options?: RPCOptions
): Promise<DuplexSession> {
  const parsedRequest = context.parseRequest(request)
  logger.debug('RPC Client duplex:', summarizeRequest(request))

  const payloadObj = signalDisable
    ? injectProfilingMetaIntoObject(parsedRequest, createProfilingDisabledMeta())
    : parsedRequest
  const payload = JSON.stringify(payloadObj)
  // Taken before the session opens: a close or crash meanwhile ends it. With no
  // worker then, the session's own worker is the one it answers to.
  const lifeSignal = getWorkerLifeSignal()
  const sessionPromise = Promise.resolve(openDuplex(payload, context.getNextCommandId()))
  const session = await withTimeout(sessionPromise, options?.timeout)
  return {
    requestStream: session.requestStream,
    responseStream: withTransportDuplex(
      session.responseStream as DuplexReadable,
      options,
      lifeSignal ?? getWorkerLifeSignal(),
      context.iterateTransport
    )
  }
}

async function duplexProfiled<T extends Request>(
  request: T,
  openDuplex: OpenDuplex,
  context: DuplexContext,
  options: RPCOptions = {}
): Promise<DuplexSession> {
  const requestType = request.type
  const profileId = createProfileId()
  const includeServer = shouldIncludeServerBreakdown(options?.profiling)
  const includeResources = shouldIncludeResourceGauges(options?.profiling)
  const timings = createClientStreamTimings(profileId, requestType)

  let session: Awaited<ReturnType<typeof createDuplexSession>>
  // Taken before the session opens: a close or crash meanwhile ends it. With no
  // worker then, the session's own worker is the one it answers to.
  const lifeSignal = getWorkerLifeSignal()

  try {
    const zodStart = nowMs()
    const parsedRequest = context.parseRequest(request)
    timings.requestZodValidationMs = nowMs() - zodStart

    logger.debug('RPC Client duplex:', summarizeRequest(request))

    const requestMeta = createProfilingMeta(profileId, includeServer, includeResources)
    const requestWithMeta = injectProfilingMetaIntoObject(parsedRequest, requestMeta)

    const stringifyStart = nowMs()
    const payload = JSON.stringify(requestWithMeta)
    timings.requestStringifyMs = nowMs() - stringifyStart

    timings.sendStart = nowMs()
    const sessionPromise = Promise.resolve(openDuplex(payload, context.getNextCommandId()))
    session = await withTimeout(sessionPromise, options?.timeout)
  } catch (error) {
    const base = {
      ts: nowMs(),
      op: timings.requestType,
      kind: 'rpc' as const,
      profileId: timings.profileId
    }
    recordFailure(base, timings.requestStart, error)
    throw error
  }

  let profilingMeta: ReturnType<typeof extractProfilingMeta> = undefined

  const rawReadable = withTransportDuplex(
    session.responseStream as DuplexReadable,
    options,
    lifeSignal ?? getWorkerLifeSignal(),
    context.iterateTransport
  )

  async function* profiledResponseStream(): AsyncGenerator<string> {
    let lineBuffer = ''
    try {
      for await (const chunk of rawReadable) {
        const chunkTime = nowMs()
        if (timings.firstChunkAt === undefined) {
          timings.firstChunkAt = chunkTime
        }
        timings.lastChunkAt = chunkTime

        lineBuffer += chunk.toString()
        const lines = lineBuffer.split('\n')
        lineBuffer = lines.pop() || ''

        const outputParts: string[] = []

        for (const line of lines) {
          if (!line.trim()) continue
          let parsed: Record<string, unknown>
          try {
            parsed = JSON.parse(line) as Record<string, unknown>
          } catch {
            outputParts.push(line)
            continue
          }

          const chunkMeta = extractProfilingMeta(parsed)
          if (chunkMeta) {
            profilingMeta = chunkMeta
          }

          if (parsed[PROFILING_TRAILER_KEY] === true) {
            continue
          }

          // Yield original line — consumer's Zod .parse() strips profiling keys
          outputParts.push(line)
        }

        if (outputParts.length > 0) {
          timings.chunkCount += outputParts.length
          // Yield strings (not Buffer) — RN/Hermes has no global `Buffer`; consumers call `.toString()` either way.
          yield outputParts.join('\n') + '\n'
        }
      }

      if (lineBuffer.trim()) {
        timings.chunkCount++
        yield lineBuffer + '\n'
      }
    } catch (error) {
      if (timings.requestEnd === undefined) {
        const base = {
          ts: nowMs(),
          op: timings.requestType,
          kind: 'rpc' as const,
          profileId: timings.profileId
        }
        recordFailure(base, timings.requestStart, error)
      }
      throw error
    } finally {
      if (timings.chunkCount > 0) {
        timings.requestEnd = nowMs()
        recordClientStreamEvents(timings, profilingMeta)
      }
    }
  }

  const generator = profiledResponseStream()
  const wrappedResponseStream: DuplexReadable = {
    [Symbol.asyncIterator]() {
      return generator[Symbol.asyncIterator]()
    },
    destroy() {
      rawReadable.destroy()
    }
  }

  return {
    requestStream: session.requestStream,
    responseStream: wrappedResponseStream
  }
}
