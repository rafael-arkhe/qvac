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

const DEFAULT_PORT = 9211
const DEFAULT_HOST = '127.0.0.1'
const DEFAULT_MAX_BODY_BYTES = 64 * 1024

const ERR_UNAUTHORIZED = 'ERR_UNAUTHORIZED'
const ERR_FORBIDDEN_ORIGIN = 'ERR_FORBIDDEN_ORIGIN'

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
  if (allowedOrigins === undefined) return null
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

function hashToken(token) {
  return crypto.createHash('sha256').update(token, 'utf8').digest()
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
    this._allowedOrigins = resolveAllowedOrigins(opts.allowedOrigins)
    this._allowUnauthenticatedLoopback = opts.allowUnauthenticatedLoopback === true

    if (opts.authToken !== undefined) {
      if (typeof opts.authToken !== 'string' || opts.authToken.trim().length === 0) {
        throw new TypeError('HttpRegistrationServer authToken must be a non-empty string')
      }
      this._authTokenDigest = hashToken(opts.authToken)
    } else {
      if (!isLoopbackHost(this._host)) {
        throw new TypeError(
          'HttpRegistrationServer requires authToken when binding to a non-loopback host'
        )
      }
      this._authTokenDigest = null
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

      await this._handleRegisterModel(req, res)
      return
    }

    this._sendJson(res, 404, {
      error: 'ERR_NOT_FOUND',
      message: 'Not found'
    })
  }

  _isOriginAllowed(req) {
    const originHeader = req.headers.origin
    if (originHeader === undefined) return true
    if (typeof originHeader !== 'string' || originHeader === 'null') return false

    let parsed
    try {
      parsed = new URL(originHeader)
    } catch {
      return false
    }

    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return false
    if (this._allowedOrigins !== null) {
      return this._allowedOrigins.has(parsed.origin)
    }

    const expectedPort = this.port
    const originPort = Number(parsed.port || (parsed.protocol === 'https:' ? 443 : 80))
    return (
      parsed.protocol === 'http:' && isLoopbackHost(parsed.hostname) && originPort === expectedPort
    )
  }

  _isAuthorized(req) {
    if (!this._authTokenDigest) {
      return this._allowUnauthenticatedLoopback && isLoopbackHost(this._host)
    }

    const authHeader = req.headers.authorization
    if (typeof authHeader !== 'string') return false

    const match = /^Bearer\s+([^\s]+)$/i.exec(authHeader.trim())
    if (!match) return false

    const providedDigest = hashToken(match[1])
    return crypto.timingSafeEqual(providedDigest, this._authTokenDigest)
  }

  async _handleRegisterModel(req, res) {
    if (!this._isOriginAllowed(req)) {
      this._logger.warn(
        { statusCode: 403, code: ERR_FORBIDDEN_ORIGIN },
        'HttpRegistrationServer: rejected cross-origin request'
      )
      this._sendJson(res, 403, {
        error: ERR_FORBIDDEN_ORIGIN,
        message: 'Cross-origin model registration request is forbidden'
      })
      return
    }

    if (!this._isAuthorized(req)) {
      this._logger.warn(
        { statusCode: 401, code: ERR_UNAUTHORIZED },
        'HttpRegistrationServer: rejected unauthorized request'
      )
      this._sendJson(
        res,
        401,
        {
          error: ERR_UNAUTHORIZED,
          message: 'Valid Bearer authentication token is required'
        },
        { 'WWW-Authenticate': 'Bearer' }
      )
      return
    }

    let payload
    try {
      payload = await this._readJsonBody(req)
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

    // Keep provenance and allowed_interface isolated to the HTTP boundary so
    // RegistryService / model-fit / inference/registry.ts remain decoupled.
    const {
      provenance,
      allowed_interface: allowedInterface,
      skipExisting = false,
      ...modelEntry
    } = validation.data

    try {
      const result = await this._service.addModel(modelEntry, { skipExisting })
      this._sendJson(res, 201, {
        success: true,
        model: {
          path: result.path,
          source: result.source
        },
        provenance,
        allowed_interface: allowedInterface
      })
    } catch (err) {
      this._logger.error({ err }, 'HttpRegistrationServer: failed to register model')
      this._sendJson(res, 500, {
        error: 'ERR_REGISTRATION_FAILED',
        message: 'Failed to register model'
      })
    }
  }

  _readJsonBody(req) {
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

        const raw = Buffer.concat(chunks).toString('utf8')
        if (!raw.trim()) {
          reject(new SyntaxError('Empty JSON body'))
          return
        }

        try {
          resolve(JSON.parse(raw))
        } catch (err) {
          reject(err)
        }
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
