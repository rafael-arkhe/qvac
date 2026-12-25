'use strict'

const crypto = require('crypto')
const http = require('http')
const net = require('net')
const ReadyResource = require('ready-resource')
const {
  ALLOWED_INTERFACES,
  resolveAllowedInterfaces,
  validateHttpRegistrationPayload
} = require('./http-registration-schema')
const { REGISTRY_PROTOCOL_ERROR_CODES, RegistryProtocolError } = require('./registry-protocol')

const DEFAULT_PORT = 9211
const DEFAULT_HOST = '127.0.0.1'
const DEFAULT_MAX_BODY_BYTES = 64 * 1024
const DEFAULT_HMAC_MAX_SKEW_SECONDS = 300
const HMAC_HEX_PATTERN = /^[a-f0-9]{64}$/i

const ERR_UNAUTHORIZED = 'ERR_UNAUTHORIZED'
const ERR_FORBIDDEN_ORIGIN = 'ERR_FORBIDDEN_ORIGIN'

function timingSafeStringEqual(a, b) {
  if (typeof a !== 'string' || typeof b !== 'string') return false
  const digestA = crypto.createHash('sha256').update(a, 'utf8').digest()
  const digestB = crypto.createHash('sha256').update(b, 'utf8').digest()
  return crypto.timingSafeEqual(digestA, digestB) && a.length === b.length
}

function normalizeOptionalSecret(value, name) {
  if (value === undefined || value === null) return null
  if (typeof value !== 'string' || value.trim().length === 0) {
    throw new TypeError(`${name} must be a non-empty string`)
  }
  return value.trim()
}

function isLoopbackHost(host) {
  if (typeof host !== 'string') return false
  const normalized = host
    .trim()
    .toLowerCase()
    .replace(/^\[|\]$/g, '')
  if (!normalized) return false
  if (normalized === 'localhost' || normalized === '::1' || normalized === '0:0:0:0:0:0:0:1') {
    return true
  }
  if (normalized.startsWith('::ffff:')) {
    const mapped = normalized.slice(7)
    if (net.isIP(mapped) === 4) return mapped.startsWith('127.')
    const hexMatch = /^([0-9a-f]{1,4}):([0-9a-f]{1,4})$/.exec(mapped)
    if (hexMatch) {
      const hi = parseInt(hexMatch[1], 16)
      return hi >> 8 === 127
    }
    return false
  }
  return net.isIP(normalized) === 4 && normalized.startsWith('127.')
}

function resolveAllowedOrigins(allowedOrigins) {
  if (allowedOrigins === undefined || allowedOrigins === null) return null
  if (!Array.isArray(allowedOrigins)) {
    throw new TypeError('allowedOrigins must be an array of origin strings')
  }

  const resolved = new Set()
  for (const origin of allowedOrigins) {
    if (typeof origin !== 'string' || origin.trim().length === 0) {
      throw new TypeError(`Invalid origin in allowedOrigins: ${String(origin)}`)
    }
    const parsed = new URL(origin)
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      throw new TypeError(`Unsupported origin protocol in allowedOrigins: ${origin}`)
    }
    resolved.add(parsed.origin)
  }

  return resolved
}

class HttpRegistrationServer extends ReadyResource {
  constructor(registryService, opts = {}) {
    super()

    if (!registryService || typeof registryService.addModel !== 'function') {
      throw new TypeError('HttpRegistrationServer requires a registryService with addModel()')
    }

    this._service = registryService
    this._port = opts.port ?? DEFAULT_PORT
    this._host = opts.host || DEFAULT_HOST
    this._logger = opts.logger || console
    this._maxBodyBytes = opts.maxBodyBytes ?? DEFAULT_MAX_BODY_BYTES
    this._allowedInterfaces = Array.from(resolveAllowedInterfaces(opts.allowedInterfaces))
    this._authToken = normalizeOptionalSecret(
      opts.authToken ?? opts.bearerToken ?? process.env.QVAC_REGISTRY_HTTP_AUTH_TOKEN,
      'authToken'
    )
    this._hmacSecret = normalizeOptionalSecret(
      opts.hmacSecret ?? process.env.QVAC_REGISTRY_HTTP_HMAC_SECRET,
      'hmacSecret'
    )
    this._hmacMaxSkewSeconds = opts.hmacMaxSkewSeconds ?? DEFAULT_HMAC_MAX_SKEW_SECONDS
    this._allowedOrigins = resolveAllowedOrigins(opts.allowedOrigins)
    this._allowUnauthenticatedLoopback = opts.allowUnauthenticatedLoopback === true

    if (!this._authToken && !this._hmacSecret && !isLoopbackHost(this._host)) {
      throw new TypeError(
        'HttpRegistrationServer requires authToken or hmacSecret when binding to a non-loopback host'
      )
    }

    this._server = null
  }

  get port() {
    const address = this._server?.address()
    return address && typeof address === 'object' ? address.port : this._port
  }

  async _open() {
    this._server = http.createServer((req, res) => {
      this._handleRequest(req, res).catch((err) => {
        this._logger.error({ err }, 'HttpRegistrationServer: unhandled request error')
        if (!res.headersSent) {
          this._sendJson(res, 500, {
            error: 'ERR_INTERNAL_SERVER_ERROR',
            message: 'Internal server error'
          })
        }
      })
    })

    await new Promise((resolve, reject) => {
      this._server.once('error', reject)
      this._server.listen(this._port, this._host, () => {
        this._server.removeListener('error', reject)
        this._logger.info(
          {
            host: this._host,
            port: this.port,
            allowedInterfaces: this._allowedInterfaces
          },
          'HttpRegistrationServer: listening'
        )
        resolve()
      })
    })
  }

  async _close() {
    if (!this._server) return

    await new Promise((resolve) => {
      this._server.close(() => {
        this._logger.info('HttpRegistrationServer: closed')
        resolve()
      })
    })
    this._server = null
  }

  async _handleRequest(req, res) {
    const pathname = new URL(req.url || '/', 'http://127.0.0.1').pathname

    if (pathname === '/models') {
      if (req.method !== 'POST') {
        this._sendJson(
          res,
          405,
          {
            error: 'ERR_METHOD_NOT_ALLOWED',
            message: 'Only POST is supported on /models'
          },
          { Allow: 'POST' }
        )
        return
      }

      await this._handleRegisterModel(req, res, pathname)
      return
    }

    this._sendJson(res, 404, {
      error: 'ERR_NOT_FOUND',
      message: 'Not found'
    })
  }

  _checkOriginAndCsrf(req) {
    const originHeader = req.headers.origin
    if (originHeader !== undefined) {
      if (typeof originHeader !== 'string' || originHeader.trim().toLowerCase() === 'null') {
        return {
          ok: false,
          statusCode: 403,
          code: ERR_FORBIDDEN_ORIGIN,
          message: 'Cross-origin model registration request is forbidden'
        }
      }

      let parsed
      try {
        parsed = new URL(originHeader)
      } catch {
        return {
          ok: false,
          statusCode: 403,
          code: ERR_FORBIDDEN_ORIGIN,
          message: 'Cross-origin model registration request is forbidden'
        }
      }

      if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
        return {
          ok: false,
          statusCode: 403,
          code: ERR_FORBIDDEN_ORIGIN,
          message: 'Cross-origin model registration request is forbidden'
        }
      }

      if (this._allowedOrigins !== null) {
        if (!this._allowedOrigins.has(parsed.origin)) {
          return {
            ok: false,
            statusCode: 403,
            code: ERR_FORBIDDEN_ORIGIN,
            message: 'Cross-origin model registration request is forbidden'
          }
        }
      } else {
        const expectedPort = this.port
        const originPort = Number(parsed.port || (parsed.protocol === 'https:' ? 443 : 80))
        const sameOriginLoopback =
          parsed.protocol === 'http:' &&
          isLoopbackHost(parsed.hostname) &&
          originPort === expectedPort
        if (!sameOriginLoopback) {
          return {
            ok: false,
            statusCode: 403,
            code: ERR_FORBIDDEN_ORIGIN,
            message: 'Cross-origin model registration request is forbidden'
          }
        }
      }
    }

    const fetchSite =
      typeof req.headers['sec-fetch-site'] === 'string'
        ? req.headers['sec-fetch-site'].trim().toLowerCase()
        : null

    if (fetchSite === 'cross-site') {
      return {
        ok: false,
        statusCode: 403,
        code: ERR_FORBIDDEN_ORIGIN,
        message: 'Cross-site model registration request is forbidden'
      }
    }

    return { ok: true }
  }

  _checkJsonContentType(req) {
    const rawContentType = req.headers['content-type']
    if (typeof rawContentType !== 'string') {
      return false
    }
    const mediaType = rawContentType.split(';')[0].trim().toLowerCase()
    return mediaType === 'application/json'
  }

  _verifyBearerAuth(req) {
    if (!this._authToken) return false
    const authHeader = req.headers.authorization
    if (typeof authHeader !== 'string') return false
    const match = /^Bearer\s+(\S+)$/i.exec(authHeader.trim())
    if (!match) return false
    return timingSafeStringEqual(match[1], this._authToken)
  }

  _hasHmacHeaders(req) {
    return (
      typeof req.headers['x-qvac-signature'] === 'string' &&
      typeof req.headers['x-qvac-timestamp'] === 'string'
    )
  }

  _verifyHmacAuth(req, pathname, rawBody) {
    if (!this._hmacSecret) return false
    const timestampHeader = req.headers['x-qvac-timestamp']
    const signatureHeader = req.headers['x-qvac-signature']
    if (typeof timestampHeader !== 'string' || typeof signatureHeader !== 'string') {
      return false
    }

    if (!/^\d+$/.test(timestampHeader.trim())) return false
    const timestamp = Number(timestampHeader.trim())
    if (!Number.isSafeInteger(timestamp)) return false

    const nowSeconds = Math.floor(Date.now() / 1000)
    if (Math.abs(nowSeconds - timestamp) > this._hmacMaxSkewSeconds) {
      return false
    }

    const trimmedSig = signatureHeader.trim()
    const hexSig = trimmedSig.toLowerCase().startsWith('sha256=') ? trimmedSig.slice(7) : trimmedSig
    if (!HMAC_HEX_PATTERN.test(hexSig)) return false

    const expected = crypto
      .createHmac('sha256', this._hmacSecret)
      .update(`${timestamp}.${req.method}.${pathname}.${rawBody}`)
      .digest()
    const provided = Buffer.from(hexSig, 'hex')

    return provided.length === expected.length && crypto.timingSafeEqual(provided, expected)
  }

  async _handleRegisterModel(req, res, pathname) {
    const originCheck = this._checkOriginAndCsrf(req)
    if (!originCheck.ok) {
      this._logger.warn(
        { statusCode: originCheck.statusCode, code: originCheck.code },
        'HttpRegistrationServer: rejected cross-origin request'
      )
      this._sendJson(res, originCheck.statusCode, {
        error: originCheck.code,
        message: originCheck.message
      })
      return
    }

    if (!this._checkJsonContentType(req)) {
      this._sendJson(res, 415, {
        error: 'ERR_UNSUPPORTED_MEDIA_TYPE',
        message: 'Content-Type must be application/json'
      })
      return
    }

    const unauthenticatedLoopbackAllowed =
      !this._authToken &&
      !this._hmacSecret &&
      this._allowUnauthenticatedLoopback &&
      isLoopbackHost(this._host)

    // Fail closed if no authentication mechanism is configured.
    if (!this._authToken && !this._hmacSecret && !unauthenticatedLoopbackAllowed) {
      this._logger.warn(
        { statusCode: 401, code: ERR_UNAUTHORIZED },
        'HttpRegistrationServer: rejecting request because no authToken or hmacSecret is configured'
      )
      this._sendJson(
        res,
        401,
        {
          error: ERR_UNAUTHORIZED,
          message: 'Authentication is required for model registration'
        },
        { 'WWW-Authenticate': 'Bearer' }
      )
      return
    }

    const bearerAuthenticated = unauthenticatedLoopbackAllowed || this._verifyBearerAuth(req)
    const hasHmac = this._hmacSecret !== null && this._hasHmacHeaders(req)

    if (!bearerAuthenticated && !hasHmac) {
      this._logger.warn(
        { statusCode: 401, code: ERR_UNAUTHORIZED },
        'HttpRegistrationServer: rejected unauthorized request'
      )
      this._sendJson(
        res,
        401,
        {
          error: ERR_UNAUTHORIZED,
          message: 'Valid Bearer token or HMAC signature is required'
        },
        { 'WWW-Authenticate': 'Bearer' }
      )
      return
    }

    let rawBody
    try {
      rawBody = await this._readRawBody(req)
    } catch (err) {
      if (err.code === 'ERR_PAYLOAD_TOO_LARGE') {
        this._sendJson(res, 413, {
          error: err.code,
          message: err.message
        })
        return
      }

      this._sendJson(res, 400, {
        error: 'ERR_INVALID_JSON',
        message: 'Request body must be valid JSON'
      })
      return
    }

    if (!bearerAuthenticated && !this._verifyHmacAuth(req, pathname, rawBody)) {
      this._sendJson(
        res,
        401,
        {
          error: ERR_UNAUTHORIZED,
          message: 'Invalid or expired HMAC signature'
        },
        { 'WWW-Authenticate': 'Bearer' }
      )
      return
    }

    let payload
    if (!rawBody.trim()) {
      this._sendJson(res, 400, {
        error: 'ERR_INVALID_JSON',
        message: 'Request body must be valid JSON'
      })
      return
    }

    try {
      payload = JSON.parse(rawBody)
    } catch {
      this._sendJson(res, 400, {
        error: 'ERR_INVALID_JSON',
        message: 'Request body must be valid JSON'
      })
      return
    }

    const validation = validateHttpRegistrationPayload(payload, {
      allowedInterfaces: this._allowedInterfaces
    })

    if (!validation.ok) {
      this._logger.warn(
        {
          statusCode: validation.statusCode,
          code: validation.code,
          issues: validation.issues
        },
        'HttpRegistrationServer: model registration rejected'
      )

      this._sendJson(res, validation.statusCode, {
        error: validation.code,
        message: validation.message,
        issues: validation.issues
      })
      return
    }

    const { skipExisting = false, ...modelEntry } = validation.data

    try {
      const result = await this._service.addModel(modelEntry, { skipExisting })
      this._sendJson(res, 201, {
        success: true,
        model: {
          path: result.path,
          source: result.source
        },
        provenance: modelEntry.provenance,
        allowed_interface: modelEntry.allowed_interface
      })
    } catch (err) {
      if (err instanceof RegistryProtocolError) {
        const statusCode =
          err.code === REGISTRY_PROTOCOL_ERROR_CODES.PROVENANCE_REQUIRED ||
          err.code === REGISTRY_PROTOCOL_ERROR_CODES.ALLOWED_INTERFACE_MISMATCH
            ? 403
            : 400
        this._logger.warn(
          { statusCode, code: err.code, message: err.message },
          'HttpRegistrationServer: registry protocol rejected model registration'
        )
        this._sendJson(res, statusCode, {
          error: err.code,
          message: err.message
        })
        return
      }

      this._logger.error({ err }, 'HttpRegistrationServer: failed to register model')
      this._sendJson(res, 500, {
        error: 'ERR_REGISTRATION_FAILED',
        message: 'Failed to register model'
      })
    }
  }

  _readRawBody(req) {
    return new Promise((resolve, reject) => {
      const chunks = []
      let totalBytes = 0
      let settled = false

      req.on('data', (chunk) => {
        if (settled) return
        totalBytes += chunk.length
        if (totalBytes > this._maxBodyBytes) {
          settled = true
          const err = new Error(`Request body exceeds ${this._maxBodyBytes} bytes`)
          err.code = 'ERR_PAYLOAD_TOO_LARGE'
          req.resume()
          reject(err)
          return
        }
        chunks.push(chunk)
      })

      req.on('error', (err) => {
        if (settled) return
        settled = true
        reject(err)
      })

      req.on('end', () => {
        if (settled) return
        settled = true
        resolve(Buffer.concat(chunks).toString('utf8'))
      })
    })
  }

  _sendJson(res, statusCode, body, extraHeaders = {}) {
    const serialized = JSON.stringify(body)
    res.writeHead(statusCode, {
      'Content-Type': 'application/json; charset=utf-8',
      'Content-Length': Buffer.byteLength(serialized),
      ...extraHeaders
    })
    res.end(serialized)
  }
}

HttpRegistrationServer.ALLOWED_INTERFACES = ALLOWED_INTERFACES
HttpRegistrationServer.ERR_UNAUTHORIZED = ERR_UNAUTHORIZED
HttpRegistrationServer.ERR_FORBIDDEN_ORIGIN = ERR_FORBIDDEN_ORIGIN

module.exports = HttpRegistrationServer
