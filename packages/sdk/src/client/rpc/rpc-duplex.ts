import type RPC from 'bare-rpc'
import type { Request, RPCOptions } from '@qvac/inference/surface'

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
