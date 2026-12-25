'use strict'

const dns = require('dns')
const { Agent, fetch, Request } = require('undici')

const MAX_REDIRECTS = 20
const REDIRECT_STATUSES = Object.freeze(new Set([301, 302, 303, 307, 308]))

const SAFE_FETCH_ERROR_CODES = Object.freeze({
  INSECURE_URL: 'ERR_INSECURE_URL',
  HTTPS_DOWNGRADE: 'ERR_HTTPS_DOWNGRADE',
  SSRF_BLOCKED: 'ERR_SSRF_BLOCKED',
  TOO_MANY_REDIRECTS: 'ERR_TOO_MANY_REDIRECTS',
  INVALID_REDIRECT: 'ERR_INVALID_REDIRECT'
})

const SAFE_FETCH_ERROR_CODE_SET = new Set(Object.values(SAFE_FETCH_ERROR_CODES))

const IPV4_REGEX = /^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/
const METADATA_HOSTNAMES = new Set([
  'metadata.google.internal',
  'metadata.goog',
  'metadata.azure.internal',
  'instance-data'
])

const CREDENTIAL_HEADERS = [
  'authorization',
  'Authorization',
  'cookie',
  'Cookie',
  'proxy-authorization',
  'Proxy-Authorization'
]

function createSecurityError(code, message, cause) {
  const err = cause ? new Error(message, { cause }) : new Error(message)
  err.code = code
  return err
}

function stripBrackets(host) {
  return host.startsWith('[') && host.endsWith(']') ? host.slice(1, -1) : host
}

function normalizeHost(host) {
  if (typeof host !== 'string') return ''
  return stripBrackets(host.trim().toLowerCase()).replace(/\.$/, '')
}

function parseIpv4(host) {
  const m = IPV4_REGEX.exec(host)
  if (!m) return null
  const octets = m.slice(1).map(Number)
  if (octets.some((octet) => octet > 255)) return null
  return octets
}

function extractMappedIpv4(host) {
  const matchDotted = /^(?:::ffff:|0:0:0:0:0:ffff:)(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})$/.exec(host)
  if (matchDotted) return parseIpv4(matchDotted[1])

  const matchHex = /^(?:::ffff:|0:0:0:0:0:ffff:)([0-9a-f]{1,4}):([0-9a-f]{1,4})$/.exec(host)
  if (matchHex) {
    const hi = parseInt(matchHex[1], 16)
    const lo = parseInt(matchHex[2], 16)
    return [(hi >> 8) & 0xff, hi & 0xff, (lo >> 8) & 0xff, lo & 0xff]
  }

  return null
}

function isLoopbackHost(host) {
  const h = normalizeHost(host)
  if (h === 'localhost' || h === '::1' || h === '0:0:0:0:0:0:0:1') return true
  const ipv4 = parseIpv4(h) || extractMappedIpv4(h)
  return ipv4 !== null && ipv4[0] === 127
}

function isLinkLocalOrMetadataIpv4(octets) {
  const [a, b, c, d] = octets
  // 169.254.0.0/16 (link-local, AWS/GCP/Azure IMDS 169.254.169.254, ECS 169.254.170.2)
  if (a === 169 && b === 254) return true
  // 100.100.100.200 (Alibaba Cloud metadata)
  if (a === 100 && b === 100 && c === 100 && d === 200) return true
  return false
}

function isLinkLocalOrMetadataHost(host) {
  const h = normalizeHost(host)
  if (!h) return false
  if (METADATA_HOSTNAMES.has(h)) return true

  const ipv4 = parseIpv4(h) || extractMappedIpv4(h)
  if (ipv4) return isLinkLocalOrMetadataIpv4(ipv4)

  // IPv6 link-local fe80::/10 (fe80..febf)
  if (/^fe[89ab][0-9a-f]:/.test(h)) return true
  // AWS IPv6 IMDSv2 fd00:ec2::254
  if (h === 'fd00:ec2::254' || h === 'fd00:0ec2::254') return true

  return false
}

function isPrivateOrReservedIp(ip) {
  const h = normalizeHost(ip)
  if (!h) return false
  if (isLinkLocalOrMetadataHost(h)) return true

  const ipv4 = parseIpv4(h) || extractMappedIpv4(h)
  if (ipv4) {
    const [a, b] = ipv4
    if (a === 0) return true // 0.0.0.0/8 unspecified
    if (a === 10) return true // 10.0.0.0/8 RFC1918
    if (a === 172 && b >= 16 && b <= 31) return true // 172.16.0.0/12 RFC1918
    if (a === 192 && b === 168) return true // 192.168.0.0/16 RFC1918
    if (a === 100 && b >= 64 && b <= 127) return true // 100.64.0.0/10 CGNAT
    if (a >= 224) return true // 224.0.0.0/4 multicast & reserved
    return false
  }

  if (h === '::' || h === '0:0:0:0:0:0:0:0') return true
  // IPv6 ULA fc00::/7 (fc00..fdff)
  if (/^f[cd][0-9a-f]{2}:/.test(h)) return true
  // IPv6 multicast ff00::/8
  if (/^ff[0-9a-f]{2}:/.test(h)) return true

  return false
}

function isSecureDownloadUrl(url, opts = {}) {
  const allowLoopbackHttp = opts.allowLoopbackHttp ?? true
  const blockPrivateIps = opts.blockPrivateIps ?? true

  let parsed
  try {
    parsed = typeof url === 'string' ? new URL(url) : url
  } catch {
    return false
  }

  if (parsed.protocol !== 'https:' && parsed.protocol !== 'http:') return false
  if (isLinkLocalOrMetadataHost(parsed.hostname)) return false
  if (blockPrivateIps && isPrivateOrReservedIp(parsed.hostname)) return false
  if (parsed.protocol === 'http:') {
    return allowLoopbackHttp && isLoopbackHost(parsed.hostname)
  }
  return true
}

function assertSafeHop(url, previous, opts = {}) {
  const enforceSecureTransport = opts.enforceSecureTransport ?? true
  const allowLoopbackHttp = opts.allowLoopbackHttp ?? true
  const blockPrivateIps = opts.blockPrivateIps ?? true

  if (url.protocol !== 'https:' && url.protocol !== 'http:') {
    throw createSecurityError(
      SAFE_FETCH_ERROR_CODES.INSECURE_URL,
      `Unsupported protocol "${url.protocol}" for ${url.href}`
    )
  }

  if (isLinkLocalOrMetadataHost(url.hostname)) {
    throw createSecurityError(
      SAFE_FETCH_ERROR_CODES.SSRF_BLOCKED,
      `Blocked request to link-local or metadata host: ${url.hostname}`
    )
  }

  if (blockPrivateIps && isPrivateOrReservedIp(url.hostname)) {
    throw createSecurityError(
      SAFE_FETCH_ERROR_CODES.SSRF_BLOCKED,
      `Blocked request to private or reserved IP: ${url.hostname}`
    )
  }

  if (previous && !isLoopbackHost(previous.hostname) && isLoopbackHost(url.hostname)) {
    throw createSecurityError(
      SAFE_FETCH_ERROR_CODES.SSRF_BLOCKED,
      `Blocked redirect from non-loopback host ${previous.hostname} to loopback host ${url.hostname}`
    )
  }

  if (enforceSecureTransport) {
    if (previous && previous.protocol === 'https:' && url.protocol === 'http:') {
      throw createSecurityError(
        SAFE_FETCH_ERROR_CODES.HTTPS_DOWNGRADE,
        `Blocked HTTPS-to-HTTP downgrade redirect from ${previous.origin} to ${url.origin}`
      )
    }

    if (url.protocol === 'http:' && !(allowLoopbackHttp && isLoopbackHost(url.hostname))) {
      throw createSecurityError(
        SAFE_FETCH_ERROR_CODES.INSECURE_URL,
        `Plaintext HTTP is only allowed for loopback hosts: ${url.href}`
      )
    }
  }
}

function createSafeLookup(opts = {}) {
  const blockPrivateIps = opts.blockPrivateIps ?? true

  return (hostname, options, callback) => {
    const cb = typeof options === 'function' ? options : callback
    const lookupOptions = typeof options === 'function' ? undefined : options
    const allowLoopback = isLoopbackHost(hostname)

    const onResolved = (err, addressOrList, family) => {
      if (err) {
        cb(err)
        return
      }

      const addresses = Array.isArray(addressOrList)
        ? addressOrList.map((entry) => entry.address)
        : [addressOrList]

      for (const addr of addresses) {
        if (isLinkLocalOrMetadataHost(addr)) {
          cb(
            createSecurityError(
              SAFE_FETCH_ERROR_CODES.SSRF_BLOCKED,
              `DNS resolution for ${hostname} returned blocked link-local/metadata IP ${addr}`
            )
          )
          return
        }
        if (blockPrivateIps && isPrivateOrReservedIp(addr)) {
          cb(
            createSecurityError(
              SAFE_FETCH_ERROR_CODES.SSRF_BLOCKED,
              `DNS resolution for ${hostname} returned blocked private/reserved IP ${addr}`
            )
          )
          return
        }
        if (!allowLoopback && isLoopbackHost(addr)) {
          cb(
            createSecurityError(
              SAFE_FETCH_ERROR_CODES.SSRF_BLOCKED,
              `DNS resolution for ${hostname} returned blocked loopback IP ${addr}`
            )
          )
          return
        }
      }

      if (Array.isArray(addressOrList)) {
        cb(null, addressOrList)
      } else {
        cb(null, addressOrList, family)
      }
    }

    if (lookupOptions === undefined) {
      dns.lookup(hostname, onResolved)
    } else {
      dns.lookup(hostname, lookupOptions, onResolved)
    }
  }
}

function createSafeDispatcher(opts = {}) {
  const { blockPrivateIps = true, connect = {}, ...agentOpts } = opts
  return new Agent({
    ...agentOpts,
    connect: {
      ...connect,
      lookup: createSafeLookup({ blockPrivateIps })
    }
  })
}

function stripCrossOriginCredentials(headers) {
  for (const name of CREDENTIAL_HEADERS) {
    delete headers[name]
  }
}

function unwrapSafeFetchError(err) {
  if (!err) return null
  if (SAFE_FETCH_ERROR_CODE_SET.has(err.code)) return err
  if (err.cause && SAFE_FETCH_ERROR_CODE_SET.has(err.cause.code)) return err.cause
  if (err.cause?.cause && SAFE_FETCH_ERROR_CODE_SET.has(err.cause.cause.code)) {
    return err.cause.cause
  }
  return null
}

async function safeFetch(input, opts = {}) {
  const method = opts.method ?? 'GET'
  const headers = { ...(opts.headers ?? {}) }
  const maxRedirects = opts.maxRedirects ?? MAX_REDIRECTS
  const fetchImpl = opts.fetch ?? fetch
  const policy = {
    enforceSecureTransport: opts.enforceSecureTransport ?? true,
    allowLoopbackHttp: opts.allowLoopbackHttp ?? true,
    blockPrivateIps: opts.blockPrivateIps ?? true
  }

  // Construct the initial Request up front so invalid URLs or headers surface
  // as native programming errors (TypeError with ERR_INVALID_URL cause).
  let request = new Request(input, { method, headers })
  let current = new URL(request.url)
  let previous = null
  let redirects = 0

  const ownedDispatcher = opts.dispatcher ? null : createSafeDispatcher(policy)
  const dispatcher = opts.dispatcher || ownedDispatcher

  try {
    for (;;) {
      assertSafeHop(current, previous, policy)

      let response
      try {
        response = await fetchImpl(request, {
          dispatcher,
          redirect: 'manual',
          signal: opts.signal
        })
      } catch (err) {
        const securityErr = unwrapSafeFetchError(err)
        if (securityErr) throw securityErr
        throw err
      }

      const location = response.headers.get('location')
      if (location !== null && REDIRECT_STATUSES.has(response.status)) {
        await response.body?.cancel().catch(() => {})

        if (redirects >= maxRedirects) {
          throw createSecurityError(
            SAFE_FETCH_ERROR_CODES.TOO_MANY_REDIRECTS,
            `Too many redirects (exceeded ${maxRedirects}) while fetching ${current.href}`
          )
        }
        redirects++

        let next
        try {
          next = new URL(location, current)
        } catch (err) {
          throw createSecurityError(
            SAFE_FETCH_ERROR_CODES.INVALID_REDIRECT,
            `Invalid redirect location "${location}" from ${current.href}`,
            err
          )
        }

        if (next.protocol !== current.protocol || next.host !== current.host) {
          stripCrossOriginCredentials(headers)
        }

        previous = current
        current = next
        request = new Request(current.href, { method, headers })
        continue
      }

      return {
        response,
        finalUrl: current.href,
        redirected: redirects > 0
      }
    }
  } finally {
    if (ownedDispatcher) {
      await ownedDispatcher.destroy().catch(() => {})
    }
  }
}

module.exports = {
  MAX_REDIRECTS,
  REDIRECT_STATUSES,
  SAFE_FETCH_ERROR_CODES,
  isLoopbackHost,
  isLinkLocalOrMetadataHost,
  isPrivateOrReservedIp,
  isSecureDownloadUrl,
  assertSafeHop,
  createSafeDispatcher,
  safeFetch
}
