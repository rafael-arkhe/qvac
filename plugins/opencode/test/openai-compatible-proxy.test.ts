import assert from 'node:assert/strict'
import {
  createServer,
  request as httpRequest,
  type IncomingMessage,
  type ServerResponse
} from 'node:http'
import { test } from 'node:test'

import type { HostLogger } from '../src/host-logger.ts'
import {
  DEFAULT_MAX_REQUEST_BODY_BYTES,
  startOpenAICompatibleProxy,
  verifyOpenCodeActionReceipt,
  type ActionReceipt,
  type ProxyOptions,
  type Upstream
} from '../src/openai-compatible-proxy.ts'

const logger: HostLogger = {
  log: () => {},
  trace: () => {},
  error: () => {}
}

// Distinct secrets so a test can tell which credential reached which hop.
const PROXY_TOKEN = 'p'.repeat(43)
const SERVE_KEY = 's'.repeat(43)

interface StartedServer {
  readonly port: number
  close: () => Promise<void>
}

interface TestResponse {
  readonly statusCode: number
  readonly body: string
  readonly headers: Record<string, string | string[] | undefined>
}

function readBody(req: IncomingMessage): Promise<Buffer> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = []
    req.on('data', (chunk: Buffer) => chunks.push(chunk))
    req.on('end', () => resolve(Buffer.concat(chunks)))
    req.on('error', reject)
  })
}

function startServer(
  handler: (req: IncomingMessage, res: ServerResponse) => void
): Promise<StartedServer> {
  const server = createServer(handler)
  return new Promise((resolve) => {
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address()
      assert.ok(typeof addr === 'object' && addr !== null)
      resolve({
        port: addr.port,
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

// Every proxy in these tests is authenticated: `proxyToken` guards the inbound
// hop and `getApiKey` supplies the upstream credential.
function startProxy(
  overrides: Partial<ProxyOptions>
): ReturnType<typeof startOpenAICompatibleProxy> {
  return startOpenAICompatibleProxy({
    proxyToken: PROXY_TOKEN,
    getUpstream: () => undefined,
    getApiKey: () => SERVE_KEY,
    whenUpstream: Promise.resolve(),
    openAICompatTransforms: true,
    getImageInput: () => 'off',
    upstreamTimeoutMs: 1000,
    logger,
    ...overrides
  })
}

// `authorization: null` omits the header entirely; anything else is sent as-is.
function postJson(
  port: number,
  path: string,
  body: unknown,
  authorization: string | null = `Bearer ${PROXY_TOKEN}`,
  extraHeaders?: Record<string, string>
): Promise<TestResponse> {
  const raw = JSON.stringify(body)
  const headers: Record<string, string> = {
    'content-type': 'application/json',
    'content-length': String(Buffer.byteLength(raw)),
    ...extraHeaders
  }
  if (authorization !== null) headers['authorization'] = authorization
  return new Promise((resolve, reject) => {
    const req = httpRequest(
      {
        hostname: '127.0.0.1',
        port,
        path,
        method: 'POST',
        headers
      },
      (res) => {
        const chunks: Buffer[] = []
        res.on('data', (chunk: Buffer) => chunks.push(chunk))
        res.on('end', () =>
          resolve({
            statusCode: res.statusCode ?? 0,
            body: Buffer.concat(chunks).toString('utf8'),
            headers: res.headers
          })
        )
        res.on('error', reject)
      }
    )
    req.on('error', reject)
    req.write(raw)
    req.end()
  })
}

// Announces a large body but sends only its first chunk, then resolves on the
// response. A proxy that buffers the body before authenticating can never
// answer this request, because the request never ends.
function postUnfinishedBody(
  port: number,
  path: string,
  authorization: string
): Promise<TestResponse> {
  const chunk = 'x'.repeat(1024)
  return new Promise((resolve, reject) => {
    const req = httpRequest(
      {
        hostname: '127.0.0.1',
        port,
        path,
        method: 'POST',
        headers: {
          'content-type': 'application/json',
          'content-length': String(chunk.length * 1024),
          authorization
        }
      },
      (res) => {
        const chunks: Buffer[] = []
        res.on('data', (c: Buffer) => chunks.push(c))
        res.on('end', () => {
          req.destroy()
          resolve({
            statusCode: res.statusCode ?? 0,
            body: Buffer.concat(chunks).toString('utf8'),
            headers: res.headers
          })
        })
        res.on('error', reject)
      }
    )
    // Abandoning a half-sent request raises here; the response is what matters.
    req.on('error', () => {})
    req.write(chunk)
  })
}

function postRaw(port: number, path: string, body: string): Promise<TestResponse> {
  return new Promise((resolve, reject) => {
    const req = httpRequest(
      {
        hostname: '127.0.0.1',
        port,
        path,
        method: 'POST',
        headers: {
          'content-type': 'application/json',
          'content-length': String(Buffer.byteLength(body)),
          authorization: `Bearer ${PROXY_TOKEN}`
        }
      },
      (res) => {
        const chunks: Buffer[] = []
        res.on('data', (chunk: Buffer) => chunks.push(chunk))
        res.on('end', () =>
          resolve({
            statusCode: res.statusCode ?? 0,
            body: Buffer.concat(chunks).toString('utf8'),
            headers: res.headers
          })
        )
        res.on('error', reject)
      }
    )
    req.on('error', reject)
    req.write(body)
    req.end()
  })
}

test('proxy rejects a request with no authorization before touching the upstream', async () => {
  let upstreamHits = 0
  const upstreamServer = await startServer((_req, res) => {
    upstreamHits += 1
    res.writeHead(200, { 'content-type': 'application/json' })
    res.end(JSON.stringify({ ok: true }))
  })
  const proxy = await startProxy({
    getUpstream: () => ({ hostname: '127.0.0.1', port: String(upstreamServer.port) })
  })
  try {
    const res = await postJson(proxy.port, '/v1/models', {}, null)
    assert.equal(res.statusCode, 401)
    assert.deepEqual(JSON.parse(res.body), {
      error: {
        message: 'Invalid or missing API key.',
        type: 'invalid_request_error',
        code: 'invalid_api_key'
      }
    })
    assert.equal(upstreamHits, 0)
  } finally {
    await proxy.close()
    await upstreamServer.close()
  }
})

test('proxy rejects a wrong proxy token without reaching the upstream', async () => {
  let upstreamHits = 0
  const upstreamServer = await startServer((_req, res) => {
    upstreamHits += 1
    res.writeHead(200, { 'content-type': 'application/json' })
    res.end(JSON.stringify({ ok: true }))
  })
  const proxy = await startProxy({
    getUpstream: () => ({ hostname: '127.0.0.1', port: String(upstreamServer.port) })
  })
  try {
    for (const authorization of [
      `Bearer ${SERVE_KEY}`,
      `Bearer ${PROXY_TOKEN}x`,
      `Bearer ${'p'.repeat(42)}`,
      PROXY_TOKEN,
      `bearer ${PROXY_TOKEN}`,
      `Basic ${PROXY_TOKEN}`
    ]) {
      const res = await postJson(
        proxy.port,
        '/v1/chat/completions',
        { messages: [] },
        authorization
      )
      assert.equal(res.statusCode, 401, `expected 401 for ${authorization}`)
      assert.match(res.body, /invalid_api_key/)
    }
    assert.equal(upstreamHits, 0)
  } finally {
    await proxy.close()
    await upstreamServer.close()
  }
})

test(
  'proxy rejects an unauthenticated request while the upstream is still starting',
  { timeout: 5_000 },
  async () => {
    // A never-resolving readiness promise: a 401 must not wait on managed startup.
    const proxy = await startProxy({ whenUpstream: new Promise<void>(() => {}) })
    try {
      const res = await postJson(proxy.port, '/v1/models', {}, 'Bearer nope')
      assert.equal(res.statusCode, 401)
    } finally {
      await proxy.close()
    }
  }
)

// The rejection has to happen in the connection handler, not after the body is
// assembled: an unauthenticated caller must not be able to make the host buffer
// a body-sized allocation for a request it has already refused.
test(
  'proxy rejects an unauthorized request before reading its body',
  { timeout: 5_000 },
  async () => {
    let upstreamHits = 0
    const upstreamServer = await startServer((_req, res) => {
      upstreamHits += 1
      res.writeHead(200)
      res.end()
    })
    const proxy = await startProxy({
      getUpstream: () => ({ hostname: '127.0.0.1', port: String(upstreamServer.port) })
    })
    try {
      const res = await postUnfinishedBody(proxy.port, '/v1/chat/completions', 'Bearer nope')
      assert.equal(res.statusCode, 401)
      assert.match(res.body, /invalid_api_key/)
      assert.equal(upstreamHits, 0)
    } finally {
      await proxy.close()
      await upstreamServer.close()
    }
  }
)

test('proxy swaps the caller token for the live managed serve key upstream', async () => {
  let forwardedAuthorization: string | undefined
  const upstreamServer = await startServer((req, res) => {
    forwardedAuthorization = req.headers.authorization
    res.writeHead(200, { 'content-type': 'application/json' })
    res.end(JSON.stringify({ ok: true }))
  })
  let serveKey = SERVE_KEY
  const proxy = await startProxy({
    getUpstream: () => ({ hostname: '127.0.0.1', port: String(upstreamServer.port) }),
    getApiKey: () => serveKey
  })
  try {
    const res = await postJson(proxy.port, '/v1/models', {})
    assert.equal(res.statusCode, 200)
    assert.equal(forwardedAuthorization, `Bearer ${SERVE_KEY}`)

    // A recovery-time key rotation is picked up on the next request, not cached.
    serveKey = 'r'.repeat(43)
    await postJson(proxy.port, '/v1/models', {})
    assert.equal(forwardedAuthorization, `Bearer ${'r'.repeat(43)}`)
  } finally {
    await proxy.close()
    await upstreamServer.close()
  }
})

test('proxy fails closed when no managed serve key is available', async () => {
  let upstreamHits = 0
  const upstreamServer = await startServer((_req, res) => {
    upstreamHits += 1
    res.writeHead(200)
    res.end()
  })
  const proxy = await startProxy({
    getUpstream: () => ({ hostname: '127.0.0.1', port: String(upstreamServer.port) }),
    getApiKey: () => undefined
  })
  try {
    const res = await postJson(proxy.port, '/v1/models', {})
    assert.equal(res.statusCode, 503)
    assert.equal(upstreamHits, 0)
  } finally {
    await proxy.close()
    await upstreamServer.close()
  }
})

test('proxy flattens OpenCode array message content before forwarding', async () => {
  let forwarded: unknown
  const upstreamServer = await startServer((req, res) => {
    void readBody(req).then((body) => {
      forwarded = JSON.parse(body.toString('utf8'))
      res.writeHead(200, { 'content-type': 'application/json' })
      res.end(JSON.stringify({ ok: true }))
    })
  })
  let upstream: Upstream | undefined = { hostname: '127.0.0.1', port: String(upstreamServer.port) }
  const proxy = await startProxy({ getUpstream: () => upstream })
  try {
    const res = await postJson(proxy.port, '/v1/chat/completions', {
      messages: [{ role: 'user', content: [{ type: 'text', text: 'hi' }] }]
    })
    assert.equal(res.statusCode, 200)
    assert.deepEqual(forwarded, { messages: [{ role: 'user', content: 'hi' }] })
  } finally {
    upstream = undefined
    await proxy.close()
    await upstreamServer.close()
  }
})

test('proxy forwards a user image as parts only when the model reads images', async () => {
  const forwarded: unknown[] = []
  const upstreamServer = await startServer((req, res) => {
    void readBody(req).then((body) => {
      forwarded.push(JSON.parse(body.toString('utf8')))
      res.writeHead(200, { 'content-type': 'application/json' })
      res.end(JSON.stringify({ ok: true }))
    })
  })
  const upstream = { hostname: '127.0.0.1', port: String(upstreamServer.port) }
  const image = { type: 'image_url', image_url: { url: 'data:image/png;base64,iVBORw0KGgo=' } }
  const content = [{ type: 'text', text: 'what is this?' }, image]
  const textOnly = await startProxy({ getUpstream: () => upstream })
  const vision = await startProxy({ getUpstream: () => upstream, getImageInput: () => 'on' })
  try {
    await postJson(textOnly.port, '/v1/chat/completions', { messages: [{ role: 'user', content }] })
    await postJson(vision.port, '/v1/chat/completions', { messages: [{ role: 'user', content }] })
    assert.deepEqual(forwarded, [
      { messages: [{ role: 'user', content: 'what is this?' }] },
      { messages: [{ role: 'user', content }] }
    ])
  } finally {
    await textOnly.close()
    await vision.close()
    await upstreamServer.close()
  }
})

test('proxy passes through non-SSE upstream responses', async () => {
  const upstreamServer = await startServer((_req, res) => {
    res.writeHead(202, { 'content-type': 'application/json' })
    res.end(JSON.stringify({ value: '<think>not streamed</think>' }))
  })
  const proxy = await startProxy({
    getUpstream: () => ({ hostname: '127.0.0.1', port: String(upstreamServer.port) })
  })
  try {
    const res = await postJson(proxy.port, '/v1/models', {})
    assert.equal(res.statusCode, 202)
    assert.equal(res.body, JSON.stringify({ value: '<think>not streamed</think>' }))
  } finally {
    await proxy.close()
    await upstreamServer.close()
  }
})

test('proxy passes SSE through unchanged when compatibility transforms are disabled', async () => {
  const payload =
    'data: {"choices":[{"delta":{"content":"<think>why</think>answer"}}]}\n\ndata: [DONE]\n\n'
  const upstreamServer = await startServer((_req, res) => {
    res.writeHead(200, { 'content-type': 'text/event-stream' })
    res.end(payload)
  })
  const proxy = await startProxy({
    getUpstream: () => ({ hostname: '127.0.0.1', port: String(upstreamServer.port) }),
    openAICompatTransforms: false
  })
  try {
    const res = await postJson(proxy.port, '/v1/chat/completions', { messages: [] })
    assert.equal(res.statusCode, 200)
    assert.equal(res.body, payload)
  } finally {
    await proxy.close()
    await upstreamServer.close()
  }
})

test('proxy splits reasoning from SSE content when compatibility transforms are enabled', async () => {
  const upstreamServer = await startServer((_req, res) => {
    res.writeHead(200, { 'content-type': 'text/event-stream' })
    res.end(
      'data: {"choices":[{"delta":{"content":"<think>why</think>answer"}}]}\n\ndata: [DONE]\n\n'
    )
  })
  const proxy = await startProxy({
    getUpstream: () => ({ hostname: '127.0.0.1', port: String(upstreamServer.port) })
  })
  try {
    const res = await postJson(proxy.port, '/v1/chat/completions', { messages: [] })
    assert.equal(res.statusCode, 200)
    assert.match(res.body, /"reasoning_content":"why"/)
    assert.match(res.body, /"content":"answer"/)
    assert.doesNotMatch(res.body, /<think>/)
    assert.match(res.body, /data: \[DONE\]/)
  } finally {
    await proxy.close()
    await upstreamServer.close()
  }
})

test('proxy handles think tags split across SSE chunks end to end', async () => {
  const upstreamServer = await startServer((_req, res) => {
    res.writeHead(200, { 'content-type': 'text/event-stream' })
    res.write('data: {"choices":[{"delta":{"content":"before <thi"}}]}\n\n')
    res.write('data: {"choices":[{"delta":{"content":"nk>secret</think>after"}}]}\n\n')
    res.end('data: [DONE]\n\n')
  })
  const proxy = await startProxy({
    getUpstream: () => ({ hostname: '127.0.0.1', port: String(upstreamServer.port) })
  })
  try {
    const res = await postJson(proxy.port, '/v1/chat/completions', { messages: [] })
    assert.equal(res.statusCode, 200)
    assert.match(res.body, /"content":"before "/)
    assert.match(res.body, /"reasoning_content":"secret"/)
    assert.match(res.body, /"content":"after"/)
    assert.match(res.body, /data: \[DONE\]/)
  } finally {
    await proxy.close()
    await upstreamServer.close()
  }
})

test('proxy returns 503 when the upstream is not available after startup', async () => {
  const proxy = await startProxy({ getUpstream: () => undefined })
  try {
    const res = await postJson(proxy.port, '/v1/models', {})
    assert.equal(res.statusCode, 503)
  } finally {
    await proxy.close()
  }
})

test('proxy returns 502 when the upstream connection fails', async () => {
  const upstreamServer = await startServer((_req, res) => {
    res.writeHead(200)
    res.end()
  })
  const port = upstreamServer.port
  await upstreamServer.close()
  const proxy = await startProxy({
    getUpstream: () => ({ hostname: '127.0.0.1', port: String(port) })
  })
  try {
    const res = await postJson(proxy.port, '/v1/models', {})
    assert.equal(res.statusCode, 502)
  } finally {
    await proxy.close()
  }
})

test('proxy times out wedged upstream requests', async () => {
  const upstreamServer = await startServer(() => {})
  const proxy = await startProxy({
    getUpstream: () => ({ hostname: '127.0.0.1', port: String(upstreamServer.port) }),
    upstreamTimeoutMs: 20
  })
  try {
    const res = await postJson(proxy.port, '/v1/chat/completions', { messages: [] })
    assert.equal(res.statusCode, 504)
  } finally {
    await proxy.close()
    await upstreamServer.close()
  }
})

test('proxy does not forward a request whose caller left while it was queued', async () => {
  let forwarded = 0
  const upstreamServer = await startServer((_req, res) => {
    forwarded++
    res.writeHead(200, { 'content-type': 'application/json' })
    res.end('{}')
  })
  let ready!: () => void
  const whenUpstream = new Promise<void>((resolve) => {
    ready = resolve
  })
  const proxy = await startProxy({
    getUpstream: () => ({ hostname: '127.0.0.1', port: String(upstreamServer.port) }),
    whenUpstream
  })
  try {
    const abandon = new AbortController()
    const abandoned = fetch(`http://127.0.0.1:${proxy.port}/v1/chat/completions`, {
      method: 'POST',
      headers: { authorization: `Bearer ${PROXY_TOKEN}`, 'content-type': 'application/json' },
      body: JSON.stringify({ messages: [] }),
      signal: abandon.signal
    })
    await new Promise((resolve) => setTimeout(resolve, 50))
    abandon.abort()
    await assert.rejects(abandoned)
    await new Promise((resolve) => setTimeout(resolve, 50))
    ready()

    const res = await postJson(proxy.port, '/v1/chat/completions', { messages: [] })
    assert.equal(res.statusCode, 200)
    assert.equal(forwarded, 1)
  } finally {
    await proxy.close()
    await upstreamServer.close()
  }
})

test('proxy forwards malformed JSON bodies unchanged', async () => {
  let forwarded = ''
  const upstreamServer = await startServer((req, res) => {
    void readBody(req).then((body) => {
      forwarded = body.toString('utf8')
      res.writeHead(200, { 'content-type': 'application/json' })
      res.end(JSON.stringify({ ok: true }))
    })
  })
  const proxy = await startProxy({
    getUpstream: () => ({ hostname: '127.0.0.1', port: String(upstreamServer.port) })
  })
  try {
    const res = await postRaw(proxy.port, '/v1/chat/completions', '{ not-json')
    assert.equal(res.statusCode, 200)
    assert.equal(forwarded, '{ not-json')
  } finally {
    await proxy.close()
    await upstreamServer.close()
  }
})

test('proxy serializes chat completion requests', async () => {
  let active = 0
  let maxActive = 0
  const upstreamServer = await startServer((req, res) => {
    void readBody(req).then(() => {
      active += 1
      maxActive = Math.max(maxActive, active)
      setTimeout(() => {
        active -= 1
        res.writeHead(200, { 'content-type': 'application/json' })
        res.end(JSON.stringify({ ok: true }))
      }, 25)
    })
  })
  const proxy = await startProxy({
    getUpstream: () => ({ hostname: '127.0.0.1', port: String(upstreamServer.port) })
  })
  try {
    const [a, b] = await Promise.all([
      postJson(proxy.port, '/v1/chat/completions', { messages: [] }),
      postJson(proxy.port, '/v1/chat/completions', { messages: [] })
    ])
    assert.equal(a.statusCode, 200)
    assert.equal(b.statusCode, 200)
    assert.equal(maxActive, 1)
  } finally {
    await proxy.close()
    await upstreamServer.close()
  }
})

test('proxy flushes final partial think-tag text before SSE done', async () => {
  const upstreamServer = await startServer((_req, res) => {
    res.writeHead(200, { 'content-type': 'text/event-stream' })
    res.write('data: {"choices":[{"delta":{"content":"hello <thi"}}]}\n\n')
    res.end('data: [DONE]\n\n')
  })
  const proxy = await startProxy({
    getUpstream: () => ({ hostname: '127.0.0.1', port: String(upstreamServer.port) })
  })
  try {
    const res = await postJson(proxy.port, '/v1/chat/completions', { messages: [] })
    assert.equal(res.statusCode, 200)
    assert.match(res.body, /"content":"hello "/)
    assert.match(res.body, /"content":"<thi"/)
    assert.match(res.body, /data: \[DONE\]/)
  } finally {
    await proxy.close()
    await upstreamServer.close()
  }
})

function postChunked(port: number, path: string, chunks: string[]): Promise<TestResponse> {
  return new Promise((resolve, reject) => {
    const req = httpRequest(
      {
        hostname: '127.0.0.1',
        port,
        path,
        method: 'POST',
        headers: {
          'content-type': 'application/json',
          'transfer-encoding': 'chunked',
          authorization: `Bearer ${PROXY_TOKEN}`
        }
      },
      (res) => {
        const out: Buffer[] = []
        res.on('data', (chunk: Buffer) => out.push(chunk))
        res.on('end', () => {
          req.destroy()
          resolve({
            statusCode: res.statusCode ?? 0,
            body: Buffer.concat(out).toString('utf8'),
            headers: res.headers
          })
        })
        res.on('error', reject)
      }
    )
    req.on('error', () => {})
    for (const chunk of chunks) req.write(chunk)
    req.end()
  })
}

test('proxy emits a verifiable allow ActionReceipt and receipt hash header for permitted requests', async () => {
  const receipts: ActionReceipt[] = []
  const upstreamServer = await startServer((_req, res) => {
    res.writeHead(200, { 'content-type': 'application/json' })
    res.end(JSON.stringify({ ok: true }))
  })
  const proxy = await startProxy({
    getUpstream: () => ({ hostname: '127.0.0.1', port: String(upstreamServer.port) }),
    maxAgencyLevel: 2,
    onActionReceipt: (receipt) => receipts.push(receipt)
  })
  try {
    const res = await postJson(proxy.port, '/v1/chat/completions', {
      messages: [{ role: 'user', content: 'hello' }]
    })
    assert.equal(res.statusCode, 200)
    assert.equal(receipts.length, 1)
    assert.equal(receipts[0]?.decision, 'allow')
    assert.equal(receipts[0]?.agencyLevel, 1)
    assert.equal(verifyOpenCodeActionReceipt(receipts[0]!), true)
    assert.equal(res.headers['x-qvac-receipt-hash'], receipts[0]?.receiptHash)
  } finally {
    await proxy.close()
    await upstreamServer.close()
  }
})

test('proxy ActionGate blocks requests above AgencyThreshold with a verifiable denial receipt before touching upstream', async () => {
  let upstreamHits = 0
  const receipts: ActionReceipt[] = []
  const upstreamServer = await startServer((_req, res) => {
    upstreamHits += 1
    res.writeHead(200, { 'content-type': 'application/json' })
    res.end(JSON.stringify({ ok: true }))
  })
  const proxy = await startProxy({
    getUpstream: () => ({ hostname: '127.0.0.1', port: String(upstreamServer.port) }),
    maxAgencyLevel: 1,
    onActionReceipt: (receipt) => receipts.push(receipt)
  })
  try {
    const res = await postJson(proxy.port, '/v1/chat/completions', {
      messages: [{ role: 'user', content: 'run tool' }],
      tools: [{ type: 'function', function: { name: 'exec' } }]
    })
    assert.equal(res.statusCode, 403)
    assert.equal(upstreamHits, 0)
    const parsed = JSON.parse(res.body) as {
      error: { code: string; receipt: ActionReceipt }
    }
    assert.equal(parsed.error.code, 'action_gate_denied')
    assert.equal(parsed.error.receipt.decision, 'deny')
    assert.equal(parsed.error.receipt.reason, 'AGENCY_THRESHOLD_EXCEEDED')
    assert.equal(parsed.error.receipt.agencyLevel, 2)
    assert.equal(parsed.error.receipt.maxAgencyLevel, 1)
    assert.equal(verifyOpenCodeActionReceipt(parsed.error.receipt), true)
    assert.equal(res.headers['x-qvac-receipt-hash'], parsed.error.receipt.receiptHash)
    assert.equal(receipts.length, 1)
    assert.equal(receipts[0]?.receiptHash, parsed.error.receipt.receiptHash)
  } finally {
    await proxy.close()
    await upstreamServer.close()
  }
})

test('proxy ActionGate fails closed on invalid context headers with a verifiable denial receipt', async () => {
  let upstreamHits = 0
  const upstreamServer = await startServer((_req, res) => {
    upstreamHits += 1
    res.writeHead(200, { 'content-type': 'application/json' })
    res.end(JSON.stringify({ ok: true }))
  })
  const proxy = await startProxy({
    getUpstream: () => ({ hostname: '127.0.0.1', port: String(upstreamServer.port) }),
    maxAgencyLevel: 2
  })
  try {
    const res = await postJson(
      proxy.port,
      '/v1/chat/completions',
      { messages: [{ role: 'user', content: 'hi' }] },
      `Bearer ${PROXY_TOKEN}`,
      { 'x-qvac-actor-id': '   ' }
    )
    assert.equal(res.statusCode, 403)
    assert.equal(upstreamHits, 0)
    const parsed = JSON.parse(res.body) as {
      error: { code: string; receipt: ActionReceipt }
    }
    assert.equal(parsed.error.code, 'action_gate_denied')
    assert.equal(parsed.error.receipt.decision, 'deny')
    assert.equal(parsed.error.receipt.reason, 'INVALID_CONTEXT')
    assert.equal(verifyOpenCodeActionReceipt(parsed.error.receipt), true)
    assert.equal(verifyOpenCodeActionReceipt({ ...parsed.error.receipt, decision: 'allow' }), false)
  } finally {
    await proxy.close()
    await upstreamServer.close()
  }
})

test('proxy rejects invalid maxRequestBodyBytes configuration on startup', async () => {
  assert.ok(DEFAULT_MAX_REQUEST_BODY_BYTES > 0)
  for (const invalid of [0, -1, Number.NaN, Number.POSITIVE_INFINITY, 1.5]) {
    await assert.rejects(
      async () => {
        const proxy = await startProxy({ maxRequestBodyBytes: invalid })
        await proxy.close()
      },
      RangeError,
      `expected RangeError for maxRequestBodyBytes=${String(invalid)}`
    )
  }
})

test(
  'proxy rejects oversized Content-Length requests with 413 before reading the body or reaching upstream',
  { timeout: 5_000 },
  async () => {
    let upstreamHits = 0
    const upstreamServer = await startServer((_req, res) => {
      upstreamHits += 1
      res.writeHead(200, { 'content-type': 'application/json' })
      res.end(JSON.stringify({ ok: true }))
    })
    const proxy = await startProxy({
      getUpstream: () => ({ hostname: '127.0.0.1', port: String(upstreamServer.port) }),
      maxRequestBodyBytes: 64
    })
    try {
      const res = await postUnfinishedBody(
        proxy.port,
        '/v1/chat/completions',
        `Bearer ${PROXY_TOKEN}`
      )
      assert.equal(res.statusCode, 413)
      const parsed = JSON.parse(res.body) as {
        error: { type: string; code: string; message: string }
      }
      assert.equal(parsed.error.type, 'invalid_request_error')
      assert.equal(parsed.error.code, 'payload_too_large')
      assert.equal(upstreamHits, 0)
    } finally {
      await proxy.close()
      await upstreamServer.close()
    }
  }
)

test('proxy rejects oversized chunked requests with 413 without reaching upstream', async () => {
  let upstreamHits = 0
  const upstreamServer = await startServer((_req, res) => {
    upstreamHits += 1
    res.writeHead(200, { 'content-type': 'application/json' })
    res.end(JSON.stringify({ ok: true }))
  })
  const proxy = await startProxy({
    getUpstream: () => ({ hostname: '127.0.0.1', port: String(upstreamServer.port) }),
    maxRequestBodyBytes: 32
  })
  try {
    const res = await postChunked(proxy.port, '/v1/chat/completions', [
      '{"messages":[{"role":"user",',
      '"content":"this exceeds 32 bytes"}]}'
    ])
    assert.equal(res.statusCode, 413)
    assert.match(res.body, /payload_too_large/)
    assert.equal(upstreamHits, 0)
  } finally {
    await proxy.close()
    await upstreamServer.close()
  }
})

test('proxy allows a request whose body size matches maxRequestBodyBytes exactly', async () => {
  let upstreamHits = 0
  const upstreamServer = await startServer((req, res) => {
    void readBody(req).then(() => {
      upstreamHits += 1
      res.writeHead(200, { 'content-type': 'application/json' })
      res.end(JSON.stringify({ ok: true }))
    })
  })
  const exactPayload = JSON.stringify({ messages: [] })
  const exactBytes = Buffer.byteLength(exactPayload)
  const proxy = await startProxy({
    getUpstream: () => ({ hostname: '127.0.0.1', port: String(upstreamServer.port) }),
    maxRequestBodyBytes: exactBytes
  })
  try {
    const okRes = await postRaw(proxy.port, '/v1/chat/completions', exactPayload)
    assert.equal(okRes.statusCode, 200)
    assert.equal(upstreamHits, 1)

    const tooBigRes = await postRaw(proxy.port, '/v1/chat/completions', `${exactPayload} `)
    assert.equal(tooBigRes.statusCode, 413)
    assert.equal(upstreamHits, 1)
  } finally {
    await proxy.close()
    await upstreamServer.close()
  }
})

test('proxy returns 401 before checking maxRequestBodyBytes for unauthenticated callers', async () => {
  const proxy = await startProxy({ maxRequestBodyBytes: 8 })
  try {
    const res = await postJson(
      proxy.port,
      '/v1/chat/completions',
      { messages: [{ role: 'user', content: 'larger than 8 bytes' }] },
      'Bearer wrong-token'
    )
    assert.equal(res.statusCode, 401)
    assert.match(res.body, /invalid_api_key/)
  } finally {
    await proxy.close()
  }
})
