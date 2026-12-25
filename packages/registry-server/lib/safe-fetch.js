'use strict'

/**
 * Shared safeFetch interface contract for QVAC registry-server.
 *
 * Derived from `packages/inference/src/handlers/load-model/safe-fetch.ts` and
 * `packages/inference/src/utils/url-security.ts`, extended with link-local,
 * cloud metadata, and private IP SSRF blocking for server-side downloads.
 *
 * @typedef {Object} SafeFetchPolicy
 * @property {boolean} [enforceSecureTransport=true]
 *   Reject non-loopback plaintext HTTP and HTTPS->HTTP downgrades.
 * @property {boolean} [allowLoopbackHttp=true]
 *   Allow http:// only for loopback hosts (127.0.0.0/8, localhost, ::1) when
 *   the request did not originate from a non-loopback or HTTPS hop.
 * @property {boolean} [blockPrivateIps=true]
 *   Block RFC1918, ULA, CGNAT, and unspecified IP ranges in addition to
 *   link-local and cloud metadata addresses.
 * @property {number} [maxRedirects=20]
 *   Maximum number of manual redirect hops before failing with ERR_TOO_MANY_REDIRECTS.
 *
 * @typedef {SafeFetchPolicy & {
 *   method?: string,
 *   headers?: Record<string, string>,
 *   dispatcher?: import('undici').Dispatcher,
 *   signal?: AbortSignal
 * }} SafeFetchOptions
 *
 * @typedef {Object} SafeFetchResult
 * @property {import('undici').Response} response
 * @property {string} finalUrl
 * @property {boolean} redirected
 */

const MAX_REDIRECTS = 20
const REDIRECT_STATUSES = Object.freeze(new Set([301, 302, 303, 307, 308]))

const SAFE_FETCH_ERROR_CODES = Object.freeze({
  INSECURE_URL: 'ERR_INSECURE_URL',
  HTTPS_DOWNGRADE: 'ERR_HTTPS_DOWNGRADE',
  SSRF_BLOCKED: 'ERR_SSRF_BLOCKED',
  TOO_MANY_REDIRECTS: 'ERR_TOO_MANY_REDIRECTS',
  INVALID_REDIRECT: 'ERR_INVALID_REDIRECT'
})

function notImplemented(name) {
  const err = new Error(`safe-fetch contract method not implemented: ${name}`)
  err.code = 'ERR_NOT_IMPLEMENTED'
  throw err
}

/** @param {string} _host @returns {boolean} */
function isLoopbackHost(_host) {
  notImplemented('isLoopbackHost')
}

/** @param {string} _host @returns {boolean} */
function isLinkLocalOrMetadataHost(_host) {
  notImplemented('isLinkLocalOrMetadataHost')
}

/** @param {string} _ip @returns {boolean} */
function isPrivateOrReservedIp(_ip) {
  notImplemented('isPrivateOrReservedIp')
}

/** @param {string | URL} _url @param {SafeFetchPolicy} [_opts] @returns {boolean} */
function isSecureDownloadUrl(_url, _opts) {
  notImplemented('isSecureDownloadUrl')
}

/** @param {URL} _url @param {URL | null} _previous @param {SafeFetchPolicy} [_opts] @returns {void} */
function assertSafeHop(_url, _previous, _opts) {
  notImplemented('assertSafeHop')
}

/** @param {Object} [_opts] @returns {import('undici').Agent} */
function createSafeDispatcher(_opts) {
  notImplemented('createSafeDispatcher')
}

/** @param {string} _input @param {SafeFetchOptions} [_opts] @returns {Promise<SafeFetchResult>} */
// lunte-disable-next-line require-await
async function safeFetch(_input, _opts) {
  notImplemented('safeFetch')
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
