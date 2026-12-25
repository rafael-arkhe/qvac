'use strict'

const test = require('brittle')
const http = require('http')
const dns = require('dns')
const tls = require('tls')
const fs = require('fs').promises
const path = require('path')
const { createTempStorage } = require('../helpers/test-utils')
const { downloadHuggingFace } = require('../../lib/hf-downloader')

const payload = Buffer.concat([Buffer.alloc(16384, 'a'), Buffer.alloc(49152, 'b')])
const logger = { info() {}, warn() {} }

test('HF download resumes a dropped HTTP body without repeating the prefix', async (t) => {
  const requests = []
  const warnings = []
  const fixture = await createDownload(t, (req, res) => {
    requests.push({ range: req.headers.range, ifRange: req.headers['if-range'] })
    if (requests.length === 1) return dropBody(res)
    sendRemainder(res)
  })

  await downloadHuggingFace({
    ...fixture,
    logger: { info() {}, warn: (data) => warnings.push(data) }
  })

  t.alike(await fs.readFile(fixture.localPath), payload)
  t.alike(requests, [
    { range: undefined, ifRange: undefined },
    { range: 'bytes=16384-', ifRange: '"fixture-v1"' }
  ])
  t.is(warnings[0].code, 'UND_ERR_SOCKET')
  t.is(warnings[0].bytesDownloaded, 16384)
  t.is(warnings[0].expectedBytes, 65536)
  await t.exception(fs.stat(`${fixture.localPath}.incomplete`), /ENOENT/)
})

test('HF download replaces the partial file when a server ignores Range', async (t) => {
  let requests = 0
  const replacement = Buffer.alloc(65536, 'c')
  const fixture = await createDownload(t, (req, res) => {
    if (++requests === 1) return dropBody(res)
    res.writeHead(200, { 'Content-Length': replacement.length, ETag: '"fixture-v2"' })
    res.end(replacement)
  })

  await downloadHuggingFace({ ...fixture, logger })

  t.is(requests, 2)
  t.alike(await fs.readFile(fixture.localPath), replacement)
})

for (const [name, headers] of [
  ['wrong offset', { 'Content-Range': 'bytes 0-49151/65536', ETag: '"fixture-v1"' }],
  ['wrong total', { 'Content-Range': 'bytes 16384-65535/65537', ETag: '"fixture-v1"' }],
  ['missing range', { ETag: '"fixture-v1"' }],
  ['changed validator', { 'Content-Range': 'bytes 16384-65535/65536', ETag: '"fixture-v2"' }]
]) {
  test(`HF download never publishes a resumed body with ${name}`, async (t) => {
    let requests = 0
    const fixture = await createDownload(t, (req, res) => {
      if (++requests === 1) return dropBody(res)
      res.writeHead(206, { 'Content-Length': 49152, ...headers })
      res.end(payload.subarray(16384))
    })

    await t.exception(downloadHuggingFace({ ...fixture, logger }), /range|validator/i)
    await t.exception(fs.stat(fixture.localPath), /ENOENT/)
    t.is((await fs.stat(`${fixture.localPath}.incomplete`)).size, 16384)
  })
}

for (const etag of ['W/"fixture-v1"', 'unquoted-validator']) {
  test(`HF download restarts safely with a non-strong ETag ${etag}`, async (t) => {
    const ranges = []
    const fixture = await createDownload(t, (req, res) => {
      ranges.push(req.headers.range)
      if (ranges.length === 1) return dropBody(res, { ETag: etag })
      res.writeHead(200, { 'Content-Length': payload.length })
      res.end(payload)
    })

    await downloadHuggingFace({ ...fixture, logger })

    t.alike(ranges, [undefined, undefined])
    t.alike(await fs.readFile(fixture.localPath), payload)
  })
}

test('HF download retries exhausted fetch TypeErrors as an operational error with its cause', async (t) => {
  let requests = 0
  const fixture = await createDownload(t, (req, res) => {
    requests++
    if (req.headers.range) {
      res.writeHead(206, {
        'Content-Length': 49152,
        'Content-Range': 'bytes 16384-65535/65536',
        ETag: '"fixture-v1"'
      })
      res.flushHeaders()
      setTimeout(() => res.destroy(), 20)
    } else {
      dropBody(res)
    }
  })

  try {
    await downloadHuggingFace({ ...fixture, logger })
    t.fail('Expected download failure')
  } catch (err) {
    t.absent(err instanceof TypeError)
    t.ok(err.cause instanceof TypeError)
    t.is(err.code, 'UND_ERR_SOCKET')
    t.is(err.cause.cause.code, 'UND_ERR_SOCKET')
  }
  t.is(requests, 3)
  await t.exception(fs.stat(fixture.localPath), /ENOENT/)
})

test('HF download does not retry permanent HTTP failures', async (t) => {
  let requests = 0
  const fixture = await createDownload(t, (req, res) => {
    requests++
    res.writeHead(403)
    res.end('Forbidden')
  })

  await t.exception(downloadHuggingFace({ ...fixture, logger }), /403/)
  t.is(requests, 1)
  await t.exception(fs.stat(fixture.localPath), /ENOENT/)
})

test('HF download returns DNS failures as operational errors without retrying', async (t) => {
  const storage = await createTempStorage(t)
  const originalLookup = dns.lookup
  let lookups = 0
  dns.lookup = (hostname, options, callback) => {
    if (hostname !== 'registry-download.invalid') return originalLookup(hostname, options, callback)
    lookups++
    const err = Object.assign(new Error('getaddrinfo ENOTFOUND registry-download.invalid'), {
      code: 'ENOTFOUND'
    })
    process.nextTick(callback, err)
  }

  try {
    await downloadHuggingFace({
      url: 'https://registry-download.invalid/model.gguf',
      localPath: path.join(storage, 'model.gguf'),
      logger
    })
    t.fail('Expected DNS failure')
  } catch (err) {
    t.absent(err instanceof TypeError)
    t.is(err.code, 'ENOTFOUND')
    t.ok(err.cause instanceof TypeError)
    t.is(err.cause?.cause?.code, 'ENOTFOUND')
  } finally {
    dns.lookup = originalLookup
  }
  t.is(lookups, 1, 'permanent DNS failure is not retried')
})

test('HF download returns TLS handshake failures as operational errors without retrying', async (t) => {
  const storage = await createTempStorage(t)
  // A server with no certificate rejects the handshake before any HTTP data.
  const server = tls.createServer()
  let handshakes = 0
  server.on('tlsClientError', () => handshakes++)
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve))
  t.teardown(() => new Promise((resolve) => server.close(resolve)))

  try {
    await downloadHuggingFace({
      url: `https://127.0.0.1:${server.address().port}/model.gguf`,
      localPath: path.join(storage, 'model.gguf'),
      logger
    })
    t.fail('Expected TLS failure')
  } catch (err) {
    t.absent(err instanceof TypeError)
    t.ok(/^ERR_(SSL|TLS)_/.test(err.code))
    t.ok(err.cause instanceof TypeError)
    t.is(err.code, err.cause?.cause?.code, 'preserves the original TLS error code')
  }
  t.is(handshakes, 1, 'permanent TLS failure is not retried')
})

test('HF download preserves invalid request arguments as programming errors', async (t) => {
  const storage = await createTempStorage(t)
  try {
    await downloadHuggingFace({
      url: 'not a URL',
      localPath: path.join(storage, 'model.gguf'),
      logger
    })
    t.fail('Expected programming error')
  } catch (err) {
    t.ok(err instanceof TypeError)
    t.is(err.cause.code, 'ERR_INVALID_URL')
  }
})

test('HF download strips Authorization header when redirected across origins', async (t) => {
  const seenAuth = { origin: [], cdn: [] }
  const cdn = await createDownload(t, (req, res) => {
    seenAuth.cdn.push(req.headers.authorization)
    res.writeHead(200, { 'Content-Length': payload.length, ETag: '"cdn-v1"' })
    res.end(payload)
  })
  const origin = await createDownload(t, (req, res) => {
    seenAuth.origin.push(req.headers.authorization)
    res.writeHead(302, { Location: cdn.url })
    res.end()
  })

  await downloadHuggingFace({
    url: origin.url,
    localPath: origin.localPath,
    accessToken: 'hf_secret_token_123',
    logger
  })

  t.alike(seenAuth.origin, ['Bearer hf_secret_token_123'], 'initial hop receives Bearer token')
  t.alike(seenAuth.cdn, [undefined], 'cross-origin redirect strips Authorization header')
  t.alike(await fs.readFile(origin.localPath), payload)
})

test('HF download blocks HTTPS to HTTP downgrade redirect without retrying', async (t) => {
  const storage = await createTempStorage(t)
  let fetchCalls = 0
  // lunte-disable-next-line require-await
  const stubFetch = async () => {
    fetchCalls++
    return new Response(null, {
      status: 302,
      headers: { Location: 'http://cdn.huggingface.co/model.gguf' }
    })
  }

  try {
    await downloadHuggingFace({
      url: 'https://huggingface.co/org/repo/resolve/main/model.gguf',
      localPath: path.join(storage, 'model.gguf'),
      accessToken: 'hf_secret_token_123',
      logger,
      fetch: stubFetch
    })
    t.fail('Expected HTTPS to HTTP downgrade to be rejected')
  } catch (err) {
    t.is(err.code, 'ERR_HTTPS_DOWNGRADE', 'throws ERR_HTTPS_DOWNGRADE on protocol downgrade')
  }

  t.is(fetchCalls, 1, 'downgraded redirect is never followed or retried')
})

test('HF download rejects plaintext non-loopback redirects without retrying', async (t) => {
  let requests = 0
  const fixture = await createDownload(t, (req, res) => {
    requests++
    res.writeHead(302, { Location: 'http://example.com/downgraded.gguf' })
    res.end()
  })

  try {
    await downloadHuggingFace({ ...fixture, logger })
    t.fail('Expected insecure redirect rejection')
  } catch (err) {
    t.ok(
      err.code === 'ERR_INSECURE_URL' || err.code === 'ERR_HTTPS_DOWNGRADE',
      `rejected with security error code (${err.code})`
    )
  }
  t.is(requests, 1, 'security rejection is not retried')
  await t.exception(fs.stat(fixture.localPath), /ENOENT/)
})

for (const [label, targetUrl] of [
  ['AWS/GCP/Azure IPv4 metadata', 'http://169.254.169.254/latest/meta-data/'],
  ['HTTPS IPv4 link-local', 'https://169.254.169.254/model.gguf'],
  ['IPv6 link-local', 'https://[fe80::1]/model.gguf'],
  ['IPv4-mapped IPv6 metadata', 'https://[::ffff:169.254.169.254]/model.gguf'],
  ['GCP metadata hostname', 'https://metadata.google.internal/computeMetadata/v1/']
]) {
  test(`HF download blocks SSRF target (${label}) directly and via redirect without retrying`, async (t) => {
    const storage = await createTempStorage(t)
    try {
      await downloadHuggingFace({
        url: targetUrl,
        localPath: path.join(storage, 'direct.gguf'),
        logger
      })
      t.fail(`Expected SSRF rejection for ${targetUrl}`)
    } catch (err) {
      t.is(err.code, 'ERR_SSRF_BLOCKED', 'direct SSRF target rejected with ERR_SSRF_BLOCKED')
    }

    let redirectRequests = 0
    const fixture = await createDownload(t, (req, res) => {
      redirectRequests++
      res.writeHead(302, { Location: targetUrl })
      res.end()
    })

    try {
      await downloadHuggingFace({ ...fixture, logger })
      t.fail(`Expected redirect SSRF rejection for ${targetUrl}`)
    } catch (err) {
      t.is(err.code, 'ERR_SSRF_BLOCKED', 'redirect to SSRF target rejected with ERR_SSRF_BLOCKED')
    }
    t.is(redirectRequests, 1, 'SSRF redirect rejection is not retried')
  })
}

test('HF download blocks DNS resolution to link-local metadata IP without retrying', async (t) => {
  const storage = await createTempStorage(t)
  const originalLookup = dns.lookup
  let lookups = 0
  dns.lookup = (hostname, options, callback) => {
    if (hostname !== 'ssrf-rebinding.invalid') {
      return originalLookup(hostname, options, callback)
    }
    lookups++
    const cb = typeof options === 'function' ? options : callback
    if (typeof options === 'object' && options?.all) {
      process.nextTick(cb, null, [{ address: '169.254.169.254', family: 4 }])
    } else {
      process.nextTick(cb, null, '169.254.169.254', 4)
    }
  }

  try {
    await downloadHuggingFace({
      url: 'https://ssrf-rebinding.invalid/model.gguf',
      localPath: path.join(storage, 'model.gguf'),
      logger
    })
    t.fail('Expected DNS SSRF rejection')
  } catch (err) {
    t.is(
      err.code,
      'ERR_SSRF_BLOCKED',
      'DNS resolution to metadata IP rejected with ERR_SSRF_BLOCKED'
    )
  } finally {
    dns.lookup = originalLookup
  }
  t.is(lookups, 1, 'DNS SSRF failure is not retried')
})

test('HF download rejects redirect loops past the maximum hop count without retrying', async (t) => {
  let requests = 0
  const fixture = await createDownload(t, (req, res) => {
    requests++
    res.writeHead(302, { Location: '/model.gguf' })
    res.end()
  })

  try {
    await downloadHuggingFace({ ...fixture, logger })
    t.fail('Expected redirect loop rejection')
  } catch (err) {
    t.is(err.code, 'ERR_TOO_MANY_REDIRECTS')
  }
  t.ok(requests <= 21, 'stops after MAX_REDIRECTS hops without retrying the download')
})

async function createDownload(t, handler) {
  const storage = await createTempStorage(t)
  const server = http.createServer(handler)
  server.on('clientError', (err, socket) => socket.destroy())
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve))
  t.teardown(async () => {
    server.closeAllConnections()
    await new Promise((resolve) => server.close(resolve))
  })
  return {
    url: `http://127.0.0.1:${server.address().port}/model.gguf`,
    localPath: path.join(storage, 'model.gguf')
  }
}

function dropBody(res, headers = {}) {
  res.writeHead(200, { 'Content-Length': payload.length, ETag: '"fixture-v1"', ...headers })
  res.flushHeaders()
  res.write(payload.subarray(0, 16384))
  setTimeout(() => res.destroy(), 20)
}

function sendRemainder(res) {
  res.writeHead(206, {
    'Content-Length': 49152,
    'Content-Range': 'bytes 16384-65535/65536',
    ETag: '"fixture-v1"'
  })
  res.end(payload.subarray(16384))
}
