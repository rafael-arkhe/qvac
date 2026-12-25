'use strict'

const dns = require('dns')
const fs = require('fs')
const net = require('net')
const { Readable } = require('stream')
const { ReadableStream } = require('stream/web')
const { pipeline } = require('stream/promises')
const { Agent, fetch, Request } = require('undici')

const MAX_ATTEMPTS = 3
const MAX_REDIRECTS = 5
const BACKOFF_MS = 3000
const PROGRESS_INTERVAL_MS = 30000
const ERR_INSECURE_REDIRECT = 'ERR_INSECURE_REDIRECT'
const REDIRECT_STATUSES = new Set([301, 302, 303, 307, 308])
const BLOCKED_HOSTNAMES = new Set(['metadata.google.internal', 'metadata.goog'])
const TRANSIENT_CODES = new Set([
  'ECONNRESET',
  'ECONNREFUSED',
  'ETIMEDOUT',
  'EAI_AGAIN',
  'UND_ERR_SOCKET',
  'UND_ERR_CONNECT_TIMEOUT',
  'UND_ERR_BODY_TIMEOUT',
  'UND_ERR_HEADERS_TIMEOUT'
])

function insecureRedirectError(message) {
  const err = new Error(message)
  err.code = ERR_INSECURE_REDIRECT
  return err
}

function normalizeHost(hostname) {
  return String(hostname || '')
    .trim()
    .toLowerCase()
    .replace(/^\[|\]$/g, '')
    .split('%')[0]
}

function isBlockedIpv4(ip, { allowLoopback }) {
  const parts = ip.split('.').map(Number)
  if (parts.length !== 4 || parts.some((n) => !Number.isInteger(n) || n < 0 || n > 255)) {
    return true
  }
  const [a, b] = parts
  if (a === 0) return true
  if (a === 10) return true
  if (a === 100 && b >= 64 && b <= 127) return true
  if (a === 127) return !allowLoopback
  if (a === 169 && b === 254) return true
  if (a === 172 && b >= 16 && b <= 31) return true
  if (a === 192 && b === 168) return true
  if (a >= 224) return true
  return false
}

function isBlockedIp(ip, { allowLoopback }) {
  const normalized = normalizeHost(ip)
  const family = net.isIP(normalized)
  if (family === 4) {
    return isBlockedIpv4(normalized, { allowLoopback })
  }
  if (family !== 6) return false

  if (normalized === '::' || normalized === '0:0:0:0:0:0:0:0') return true
  if (normalized === '::1' || normalized === '0:0:0:0:0:0:0:1') return !allowLoopback
  if (normalized.startsWith('::ffff:')) {
    const mapped = normalized.slice(7)
    if (net.isIP(mapped) === 4) return isBlockedIpv4(mapped, { allowLoopback })
    const hexMatch = /^([0-9a-f]{1,4}):([0-9a-f]{1,4})$/.exec(mapped)
    if (hexMatch) {
      const hi = parseInt(hexMatch[1], 16)
      const lo = parseInt(hexMatch[2], 16)
      const ipv4 = `${hi >> 8}.${hi & 0xff}.${lo >> 8}.${lo & 0xff}`
      return isBlockedIpv4(ipv4, { allowLoopback })
    }
    return true
  }
  if (/^fe[89ab]/.test(normalized)) return true
  if (/^f[cd]/.test(normalized)) return true
  if (/^ff/.test(normalized)) return true
  return false
}

function isLoopbackHostname(hostname) {
  const normalized = normalizeHost(hostname)
  if (normalized === 'localhost' || normalized === '::1') return true
  if (net.isIP(normalized) === 4) return normalized.startsWith('127.')
  if (normalized.startsWith('::ffff:')) {
    const mapped = normalized.slice(7)
    if (net.isIP(mapped) === 4) return mapped.startsWith('127.')
    const hexMatch = /^([0-9a-f]{1,4}):([0-9a-f]{1,4})$/.exec(mapped)
    if (hexMatch) return parseInt(hexMatch[1], 16) >> 8 === 127
  }
  return false
}

function validateUrlSecurity(targetUrl, { previousUrl, allowLoopback }) {
  if (targetUrl.protocol !== 'https:' && targetUrl.protocol !== 'http:') {
    throw insecureRedirectError(
      `HuggingFace download blocked unsupported protocol ${targetUrl.protocol}`
    )
  }
  if (previousUrl && previousUrl.protocol === 'https:' && targetUrl.protocol !== 'https:') {
    throw insecureRedirectError('HuggingFace download blocked HTTPS to HTTP downgrade redirect')
  }

  const host = normalizeHost(targetUrl.hostname)
  if (BLOCKED_HOSTNAMES.has(host)) {
    throw insecureRedirectError(`HuggingFace download blocked metadata host ${host}`)
  }
  if (!allowLoopback && host === 'localhost') {
    throw insecureRedirectError('HuggingFace download blocked loopback redirect target')
  }
  if (net.isIP(host) !== 0 && isBlockedIp(host, { allowLoopback })) {
    throw insecureRedirectError(`HuggingFace download blocked unsafe target IP ${host}`)
  }
}

function createSafeLookup({ allowLoopback }) {
  return (hostname, options, callback) => {
    const cb = typeof options === 'function' ? options : callback
    const opts = typeof options === 'function' ? {} : options
    dns.lookup(hostname, opts, (err, address, family) => {
      if (err) return cb(err)
      if (Array.isArray(address)) {
        for (const entry of address) {
          if (isBlockedIp(entry.address, { allowLoopback })) {
            return cb(
              insecureRedirectError(
                `HuggingFace download blocked resolved unsafe IP ${entry.address}`
              )
            )
          }
        }
        return cb(null, address)
      }
      if (isBlockedIp(address, { allowLoopback })) {
        return cb(
          insecureRedirectError(`HuggingFace download blocked resolved unsafe IP ${address}`)
        )
      }
      return cb(null, address, family)
    })
  }
}

function isTransientHfDownloadError(err) {
  if (!err) return false
  if (err.code === ERR_INSECURE_REDIRECT || err.cause?.code === ERR_INSECURE_REDIRECT) {
    return false
  }
  if (typeof err.statusCode === 'number') {
    return err.statusCode === 429 || err.statusCode >= 500
  }
  if (TRANSIENT_CODES.has(err.code || err.cause?.code)) return true
  const message = `${err.message || ''} ${err.cause?.message || ''}`.toLowerCase()
  return message.includes('terminated') || message.includes('socket hang up')
}

async function fetchWithManualRedirects({
  url,
  accessToken,
  offset,
  validator,
  dispatcher,
  allowLoopback,
  fetchImpl
}) {
  let currentUrl = url
  let previousParsed = null
  let sendAuth = Boolean(accessToken)

  for (let redirectCount = 0; ; redirectCount++) {
    const headers = { 'Accept-Encoding': 'identity' }
    if (sendAuth) headers.Authorization = `Bearer ${accessToken}`
    if (offset > 0) {
      headers.Range = `bytes=${offset}-`
      headers['If-Range'] = validator
    }

    // Invalid URLs or headers are programming errors, not failed I/O.
    const request = new Request(currentUrl, { headers, redirect: 'manual' })
    const currentParsed = new URL(request.url)
    validateUrlSecurity(currentParsed, { previousUrl: previousParsed, allowLoopback })

    let response
    try {
      response = await fetchImpl(request, { dispatcher })
    } catch (err) {
      throw downloadFailure(err)
    }

    if (!REDIRECT_STATUSES.has(response.status)) {
      return response
    }

    await response.body?.cancel().catch(() => {})

    if (redirectCount >= MAX_REDIRECTS) {
      throw insecureRedirectError(
        `HuggingFace download exceeded maximum redirects (${MAX_REDIRECTS})`
      )
    }

    const location = response.headers.get('location')
    if (!location) {
      throw insecureRedirectError(
        `HuggingFace download redirect (${response.status}) missing Location header`
      )
    }

    const nextParsed = new URL(location, currentParsed)
    validateUrlSecurity(nextParsed, { previousUrl: currentParsed, allowLoopback })

    if (nextParsed.origin !== currentParsed.origin) {
      sendAuth = false
    }

    previousParsed = currentParsed
    currentUrl = nextParsed.href
  }
}

async function downloadHuggingFace({
  url,
  localPath,
  accessToken,
  logger,
  fetch: fetchImpl = fetch
}) {
  let initialParsedUrl = null
  try {
    initialParsedUrl = new URL(url)
  } catch {
    // Let Request() throw the canonical TypeError with cause.code = ERR_INVALID_URL.
  }
  const allowLoopback = initialParsedUrl ? isLoopbackHostname(initialParsedUrl.hostname) : false

  // Keep sockets local to this ingest; a parked connection from an earlier
  // download can have been silently closed by the CDN.
  const dispatcher = new Agent({
    keepAliveTimeout: 30000,
    keepAliveMaxTimeout: 30000,
    connect: {
      timeout: 30000,
      lookup: createSafeLookup({ allowLoopback })
    }
  })
  const incomplete = `${localPath}.incomplete`
  let validator = null
  let expectedBytes = null
  let bytesDownloaded = 0

  try {
    for (let attempt = 1; attempt <= MAX_ATTEMPTS; attempt++) {
      const startedAt = Date.now()
      let lastProgressAt = startedAt
      let response
      const progress = () => ({
        attempt,
        bytesDownloaded,
        expectedBytes,
        elapsedMs: Date.now() - startedAt,
        lastProgressAgeMs: Date.now() - lastProgressAt
      })
      let timer

      try {
        logger.info({ url, ...progress() }, 'Downloading from HuggingFace')
        timer = setInterval(() => {
          logger.info(progress(), 'HuggingFace download progress')
        }, PROGRESS_INTERVAL_MS)
        timer.unref()

        // An ETag is required to avoid joining bytes from different revisions.
        const offset = validator && bytesDownloaded < expectedBytes ? bytesDownloaded : 0
        response = await fetchWithManualRedirects({
          url,
          accessToken,
          offset,
          validator,
          dispatcher,
          allowLoopback,
          fetchImpl
        })
        if (!response.ok) {
          const err = new Error(`HuggingFace download returned HTTP ${response.status}`)
          err.statusCode = response.status
          throw err
        }
        const encoding = response.headers.get('content-encoding')
        if (encoding && encoding !== 'identity') {
          throw new Error(
            'HuggingFace download returned an encoded body; cannot validate byte ranges'
          )
        }

        const length = parseSize(response.headers.get('content-length'))
        if (response.status === 206 && offset > 0) {
          const range = /^bytes (\d+)-(\d+)\/(\d+)$/.exec(
            response.headers.get('content-range') || ''
          )
          if (
            !range ||
            Number(range[1]) !== offset ||
            Number(range[2]) !== expectedBytes - 1 ||
            Number(range[3]) !== expectedBytes ||
            (length !== null && length !== expectedBytes - offset)
          ) {
            throw new Error('HuggingFace download returned an invalid resume range')
          }
          if (response.headers.get('etag') !== validator) {
            throw new Error('HuggingFace download returned a changed resume validator')
          }
        } else if (response.status === 200) {
          // If-Range returns 200 when the representation changed or Range is
          // unsupported. Replace the partial file rather than appending it.
          bytesDownloaded = 0
          expectedBytes = length
          const etag = response.headers.get('etag')
          validator = etag && /^"[^\"]*"$/.test(etag) ? etag : null
        } else {
          throw new Error(
            `HuggingFace download returned an unexpected range status ${response.status}`
          )
        }

        await pipeline(
          Readable.fromWeb(responseBodyStream(response.body)),
          async function* trackProgress(source) {
            for await (const chunk of source) {
              bytesDownloaded += chunk.length
              lastProgressAt = Date.now()
              if (expectedBytes !== null && bytesDownloaded > expectedBytes) {
                throw new Error('HuggingFace download exceeded its expected size')
              }
              yield chunk
            }
          },
          fs.createWriteStream(incomplete, { flags: response.status === 206 ? 'a' : 'w' })
        )
        if (expectedBytes !== null && bytesDownloaded !== expectedBytes) {
          const err = new Error('HuggingFace download ended before its expected size')
          err.code = 'ECONNRESET'
          throw err
        }
        await fs.promises.rename(incomplete, localPath)
        logger.info(progress(), 'HuggingFace download completed')
        return localPath
      } catch (err) {
        const partial = await fs.promises.stat(incomplete).catch((statErr) => {
          if (statErr.code !== 'ENOENT') throw statErr
          return null
        })
        bytesDownloaded = partial?.size || 0
        const transient = isTransientHfDownloadError(err)
        const code = err.code || err.cause?.code
        const cause = err.cause?.cause || err.cause
        logger.warn(
          {
            url,
            ...progress(),
            maxAttempts: MAX_ATTEMPTS,
            transient,
            code,
            statusCode: err.statusCode,
            error: err.message,
            cause: cause?.message,
            socketBytesRead: cause?.socket?.bytesRead,
            socketBytesWritten: cause?.socket?.bytesWritten
          },
          'HuggingFace download attempt failed'
        )

        if (!transient || attempt === MAX_ATTEMPTS) {
          throw err
        }
      } finally {
        clearInterval(timer)
        await response?.body?.cancel().catch(() => {})
      }
      await new Promise((resolve) => setTimeout(resolve, BACKOFF_MS * attempt))
    }
  } finally {
    await dispatcher.destroy()
  }
}

function downloadFailure(cause) {
  if (cause?.code === ERR_INSECURE_REDIRECT) return cause
  if (cause?.cause?.code === ERR_INSECURE_REDIRECT) return cause.cause
  // RPC treats TypeError as fatal, including Undici's operational failures.
  const failure = new Error('HuggingFace download failed', { cause })
  failure.code = cause.code || cause.cause?.code
  return failure
}

function responseBodyStream(body) {
  const reader = body.getReader()
  return new ReadableStream({
    async pull(controller) {
      let chunk
      try {
        chunk = await reader.read()
      } catch (err) {
        reader.releaseLock()
        controller.error(downloadFailure(err))
        return
      }
      if (chunk.done) {
        reader.releaseLock()
        controller.close()
      } else {
        controller.enqueue(chunk.value)
      }
    },
    cancel(reason) {
      return reader.cancel(reason).finally(() => reader.releaseLock())
    }
  })
}

function parseSize(value) {
  if (value === null) return null
  const size = Number(value)
  if (!/^\d+$/.test(value) || !Number.isSafeInteger(size)) {
    throw new Error('HuggingFace download returned an invalid content length')
  }
  return size
}

module.exports = {
  downloadHuggingFace,
  isTransientHfDownloadError,
  ERR_INSECURE_REDIRECT,
  MAX_REDIRECTS
}
