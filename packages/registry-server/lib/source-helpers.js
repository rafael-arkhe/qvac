'use strict'

function ensureUrl(source) {
  if (typeof source !== 'string' || source.trim().length === 0) {
    throw new TypeError('source must be a non-empty string')
  }
  return source.trim()
}

function normalizePath(value) {
  return value.replace(/^\/+/, '')
}

function hasControlChars(value) {
  for (let i = 0; i < value.length; i++) {
    const code = value.charCodeAt(i)
    if (code <= 0x1f || code === 0x7f) return true
  }
  return false
}

function isSafeFilenameSegment(value) {
  if (typeof value !== 'string' || value.length === 0) return false
  if (value === '.' || value === '..') return false
  if (value.includes('/') || value.includes('\\')) return false
  if (hasControlChars(value)) return false
  return true
}

function validateSafeFilename(filename, source, { checkDecoded = false } = {}) {
  if (!isSafeFilenameSegment(filename)) {
    throw new TypeError(`Invalid filename in source URL: ${source}`)
  }

  if (checkDecoded) {
    let decoded
    try {
      decoded = decodeURIComponent(filename)
    } catch {
      throw new TypeError(`Invalid filename in source URL: ${source}`)
    }
    if (!isSafeFilenameSegment(decoded)) {
      throw new TypeError(`Invalid filename in source URL: ${source}`)
    }
  }

  return filename
}

function parseCanonicalSource(source) {
  const trimmed = ensureUrl(source)

  if (hasControlChars(trimmed)) {
    throw new TypeError(`Invalid filename in source URL: ${trimmed}`)
  }

  if (trimmed.startsWith('s3://')) {
    const url = new URL(trimmed)
    const bucket = url.hostname || null
    const key = normalizePath(url.pathname)
    const filename = validateSafeFilename(key.split('/').pop(), trimmed, { checkDecoded: true })
    return {
      canonicalUrl: trimmed,
      path: key,
      filename,
      protocol: 's3',
      bucket,
      key
    }
  }

  const url = new URL(trimmed)
  const pathname = normalizePath(url.pathname)
  // Decode URL-encoded path components (e.g., %C3%A3 -> ã)
  const decodedPathname = decodeURIComponent(pathname)

  if (url.protocol === 'https:' && url.hostname === 'huggingface.co') {
    const filename = validateSafeFilename(decodedPathname.split('/').pop(), trimmed)
    return {
      canonicalUrl: trimmed,
      path: decodedPathname,
      filename,
      protocol: 'hf'
    }
  }

  throw new TypeError(
    `Unsupported source URL: ${trimmed}. Supported protocols: s3://, https://huggingface.co/`
  )
}

/**
 * Resolve the S3 bucket for a parsed source.
 * If the source already contains a bucket, returns as-is.
 * Otherwise injects the bucket from the provided value.
 * @param {object} sourceInfo - Result from parseCanonicalSource
 * @param {string} bucket - Bucket name to inject when source has none
 * @returns {object} sourceInfo with resolved bucket
 */
function resolveS3Bucket(sourceInfo, bucket) {
  if (sourceInfo.protocol !== 's3') return sourceInfo
  if (sourceInfo.bucket) return sourceInfo

  if (!bucket) {
    throw new Error(
      'QVAC_S3_BUCKET is not set. S3 source URLs require a bucket name. Set QVAC_S3_BUCKET in .env or environment.'
    )
  }

  return {
    ...sourceInfo,
    bucket,
    canonicalUrl: `s3://${bucket}/${sourceInfo.key}`
  }
}

module.exports = {
  parseCanonicalSource,
  resolveS3Bucket
}
