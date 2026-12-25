// Transport and integrity rules for HTTP model downloads.
//
// Unverified bring-your-own HTTP sources are trusted on transport alone, so the
// transport must actually protect the bytes: plaintext http:// gives a network
// attacker a silent swap of the model, and an https:// URL that redirects to
// http:// (SSL-stripping) reopens the same hole. Loopback never touches the
// network, so it is exempt. Hugging Face is the one source that also ships an
// integrity hash (the Hub's SHA-256, surfaced as the X-Linked-Etag header on
// the resolve response before the CDN redirect), which we verify downloads
// against.

import { SHA256_HEX } from '@/utils/checksum'

const HUGGING_FACE_HOSTS = new Set(['huggingface.co', 'hf.co'])
const METADATA_HOSTNAMES = new Set([
  'metadata.google.internal',
  'metadata.goog',
  'metadata.azure.internal',
  'instance-data'
])

export type HeaderBag = Record<string, string | string[] | number | undefined>

function stripBrackets(host: string): string {
  return host.startsWith('[') && host.endsWith(']') ? host.slice(1, -1) : host
}

function normalizeHost(host: string): string {
  return stripBrackets(host.trim().toLowerCase()).replace(/\.$/, '')
}

const IPV4_REGEX = /^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/

function parseIpv4(host: string): [number, number, number, number] | null {
  const m = IPV4_REGEX.exec(host)
  if (!m) return null
  const a = Number(m[1])
  const b = Number(m[2])
  const c = Number(m[3])
  const d = Number(m[4])
  if (a > 255 || b > 255 || c > 255 || d > 255) return null
  return [a, b, c, d]
}

function extractMappedIpv4(host: string): [number, number, number, number] | null {
  const matchDotted = /^(?:::ffff:|0:0:0:0:0:ffff:)(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})$/.exec(host)
  if (matchDotted?.[1]) return parseIpv4(matchDotted[1])

  const matchHex = /^(?:::ffff:|0:0:0:0:0:ffff:)([0-9a-f]{1,4}):([0-9a-f]{1,4})$/.exec(host)
  if (matchHex?.[1] && matchHex[2]) {
    const hi = parseInt(matchHex[1], 16)
    const lo = parseInt(matchHex[2], 16)
    return [(hi >> 8) & 0xff, hi & 0xff, (lo >> 8) & 0xff, lo & 0xff]
  }

  return null
}

export function isLoopbackHost(host: string): boolean {
  const h = normalizeHost(host)
  if (h === 'localhost' || h === '::1' || h === '0:0:0:0:0:0:0:1') return true
  // Match the 127.0.0.0/8 block as an actual IPv4 address, not a string prefix:
  // `127.0.0.1.evil.com` and `127.example.com` are registrable domains, not loopback.
  const ipv4 = parseIpv4(h) ?? extractMappedIpv4(h)
  return ipv4 !== null && ipv4[0] === 127
}

/**
 * Whether `host` targets a link-local address or cloud instance metadata
 * endpoint (169.254.0.0/16, fe80::/10, fd00:ec2::254, 100.100.100.200,
 * IPv4-mapped IPv6 equivalents, or well-known metadata hostnames).
 */
export function isLinkLocalOrMetadataHost(host: string): boolean {
  const h = normalizeHost(host)
  if (!h) return false
  if (METADATA_HOSTNAMES.has(h)) return true

  const ipv4 = parseIpv4(h) ?? extractMappedIpv4(h)
  if (ipv4) {
    const [a, b, c, d] = ipv4
    if (a === 169 && b === 254) return true
    if (a === 100 && b === 100 && c === 100 && d === 200) return true
    return false
  }

  if (/^fe[89ab][0-9a-f]:/.test(h)) return true
  if (h === 'fd00:ec2::254' || h === 'fd00:0ec2::254') return true

  return false
}

export function isHuggingFaceHost(host: string): boolean {
  return HUGGING_FACE_HOSTS.has(host.trim().toLowerCase())
}

/**
 * Whether a request to `url` may carry the owner's Hugging Face access token:
 * only `huggingface.co` itself over HTTPS. Not `hf.co`, whose links redirect
 * there, and not the hosts the Hub redirects a file download to.
 */
export function acceptsHuggingFaceToken(url: URL): boolean {
  return url.protocol === 'https:' && url.hostname.toLowerCase() === 'huggingface.co'
}

/**
 * Whether an HTTP(S) URL may be used for a model download. Link-local and
 * cloud metadata targets are always rejected; HTTPS is otherwise allowed, and
 * plaintext HTTP is only allowed for loopback. Other schemes return false.
 */
export function isSecureDownloadUrl(url: string | URL): boolean {
  let parsed: URL
  try {
    parsed = typeof url === 'string' ? new URL(url) : url
  } catch {
    return false
  }
  if (isLinkLocalOrMetadataHost(parsed.hostname)) return false
  if (parsed.protocol === 'https:') return true
  if (parsed.protocol === 'http:') return isLoopbackHost(parsed.hostname)
  return false
}

function firstHeaderValue(headers: HeaderBag, name: string): string | undefined {
  const value = headers[name] ?? headers[name.toLowerCase()]
  const raw = Array.isArray(value) ? value[0] : value
  return raw === undefined ? undefined : String(raw)
}

function normalizeEtag(raw: string): string {
  let value = raw.trim()
  if (value.startsWith('W/')) value = value.slice(2).trim()
  if (value.length >= 2 && value.startsWith('"') && value.endsWith('"')) {
    value = value.slice(1, -1)
  }
  return value
}

/**
 * Extract the Hugging Face Hub SHA-256 from a response's headers, if present.
 * The Hub publishes it as `X-Linked-Etag` (and `ETag` for LFS files) — the
 * content SHA-256 for LFS-backed files. A non-LFS file yields a git blob
 * SHA-1 (40 hex) or a CDN etag instead; those are not SHA-256 and return
 * undefined so the caller treats the download as unverifiable.
 */
export function extractHubSha256(headers: HeaderBag): string | undefined {
  const raw = firstHeaderValue(headers, 'x-linked-etag') ?? firstHeaderValue(headers, 'etag')
  if (!raw) return undefined
  const value = normalizeEtag(raw)
  return SHA256_HEX.test(value) ? value.toLowerCase() : undefined
}
