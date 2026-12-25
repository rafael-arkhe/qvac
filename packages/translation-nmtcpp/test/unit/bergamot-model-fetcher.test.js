/**
 * Tests for bergamot-model-fetcher BCP 47 language code normalization.
 *
 * Firefox Remote Settings uses BCP 47 tags (`zh-Hans`); QVAC and Mozilla's
 * `firefox-translations-models` repo use ISO 639-1 short codes (`zh`). The
 * filter that selects Firefox records for download had been failing silently
 * for Chinese pairs because `zh !== 'zh-Hans'`.
 */

const test = require('brittle')
const fs = require('bare-fs')
const os = require('bare-os')
const path = require('bare-path')
const {
  normalizeBcp47Lang,
  getBergamotFileNames,
  resolveBergamotDestPath,
  resolveSafeModelDestPath,
  sha256Hex,
  downloadBergamotFromFirefox,
  DEFAULT_MAX_FILE_BYTES
} = require('../../lib/bergamot-model-fetcher')

function makeTempDir(prefix) {
  const dir = path.join(
    os.tmpdir(),
    `${prefix}-${Date.now()}-${Math.random().toString(16).slice(2)}`
  )
  fs.mkdirSync(dir, { recursive: true })
  return dir
}

function makePayload(byte, size = 2048) {
  const buf = Buffer.alloc(size, byte)
  return buf
}

function makeResponse(payload, headers = {}) {
  const normalized = new Map(Object.entries(headers).map(([k, v]) => [k.toLowerCase(), String(v)]))
  return {
    ok: true,
    status: 200,
    headers: {
      get(name) {
        return normalized.get(name.toLowerCase()) ?? null
      }
    },
    arrayBuffer() {
      return Promise.resolve(
        payload.buffer.slice(payload.byteOffset, payload.byteOffset + payload.byteLength)
      )
    },
    json() {
      return Promise.resolve(JSON.parse(payload.toString('utf8')))
    }
  }
}

function makeRecordsResponse(records) {
  const raw = Buffer.from(JSON.stringify({ data: records }), 'utf8')
  return makeResponse(raw)
}

function makeStubFetch(records, payloadsByLocation) {
  return (url) => {
    if (url.includes('/translations-models/records')) {
      return Promise.resolve({
        ok: true,
        status: 200,
        json: () => Promise.resolve({ data: records }),
        arrayBuffer: () => Promise.resolve(new ArrayBuffer(0))
      })
    }
    const loc = Object.keys(payloadsByLocation).find((k) => url.endsWith(`/${k}`))
    if (!loc) {
      return Promise.resolve({
        ok: false,
        status: 404,
        json: () => Promise.resolve({}),
        arrayBuffer: () => Promise.resolve(new ArrayBuffer(0))
      })
    }
    const buf = payloadsByLocation[loc]
    return Promise.resolve({
      ok: true,
      status: 200,
      headers: {
        get: (name) => (name.toLowerCase() === 'content-length' ? String(buf.byteLength) : null)
      },
      json: () => Promise.resolve({}),
      arrayBuffer: () =>
        Promise.resolve(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength))
    })
  }
}

test('normalizeBcp47Lang maps zh to zh-Hans for Firefox Remote Settings', (t) => {
  t.is(normalizeBcp47Lang('zh'), 'zh-Hans')
})

test('normalizeBcp47Lang returns unmapped codes unchanged', (t) => {
  for (const lang of ['en', 'es', 'fr', 'ja', 'ko', 'ar', 'th', 'vi', 'no', 'nb', 'nn']) {
    t.is(normalizeBcp47Lang(lang), lang)
  }
})

test('getBergamotFileNames builds the CJK split-vocab filenames for zh target', (t) => {
  const names = getBergamotFileNames('en', 'zh')
  t.is(names.modelName, 'model.enzh.intgemm.alphas.bin')
  t.is(names.lexName, 'lex.50.50.enzh.s2t.bin')
  t.is(names.srcVocabName, 'srcvocab.enzh.spm')
  t.is(names.dstVocabName, 'trgvocab.enzh.spm')
})

test('getBergamotFileNames uses single vocab for non-CJK targets', (t) => {
  const names = getBergamotFileNames('en', 'fr')
  t.is(names.srcVocabName, 'vocab.enfr.spm')
  t.is(names.dstVocabName, 'vocab.enfr.spm')
})

test('resolveBergamotDestPath and resolveSafeModelDestPath reject path traversal and unsafe filenames', (t) => {
  const destDir = path.resolve('/tmp/bergamot-safe-dir')
  const unsafeNames = [
    '',
    '.',
    '..',
    '../outside.bin',
    '../../etc/passwd',
    'sub/dir/model.bin',
    'sub\\dir\\model.bin',
    '/etc/passwd',
    'model\0.bin'
  ]
  for (const name of unsafeNames) {
    t.exception(
      () => resolveBergamotDestPath(destDir, name),
      `rejects unsafe filename: ${JSON.stringify(name)}`
    )
    t.exception(
      () => resolveSafeModelDestPath(destDir, name),
      `resolveSafeModelDestPath rejects: ${JSON.stringify(name)}`
    )
  }

  const safe = resolveBergamotDestPath(destDir, 'model.enfr.intgemm.alphas.bin')
  t.is(safe, path.join(destDir, 'model.enfr.intgemm.alphas.bin'))
  t.is(
    resolveSafeModelDestPath(destDir, 'model.enfr.intgemm.alphas.bin'),
    path.resolve(destDir, 'model.enfr.intgemm.alphas.bin')
  )
})

test('downloadBergamotFromFirefox rejects path traversal and absolute filenames without writing outside destDir', async (t) => {
  const root = makeTempDir('bergamot-traversal')
  const destDir = path.join(root, 'models')
  const escapedTarget = path.join(root, 'pwned.bin')
  const payload = makePayload(0x41)

  let downloadCalls = 0
  const mockFetch = (url) => {
    if (url.includes('/records')) {
      return Promise.resolve(
        makeRecordsResponse([
          {
            fromLang: 'en',
            toLang: 'fr',
            name: '../pwned.bin',
            attachment: {
              location: 'main/translations-models/model.bin',
              filename: 'model.enfr.intgemm.alphas.bin',
              hash: 'a'.repeat(64),
              size: payload.length
            }
          }
        ])
      )
    }
    downloadCalls += 1
    return Promise.resolve(makeResponse(payload))
  }

  try {
    await t.exception(
      () => downloadBergamotFromFirefox('en', 'fr', destDir, { fetch: mockFetch }),
      /unsafe|traversal/i,
      'rejects traversal filename in record.name'
    )
    t.is(downloadCalls, 0, 'does not fetch attachment when filename is unsafe')
    t.absent(fs.existsSync(escapedTarget), 'no file written outside destDir')

    for (const badName of ['../escape.bin', '/etc/passwd']) {
      const fetch = makeStubFetch(
        [
          {
            fromLang: 'en',
            toLang: 'fr',
            name: badName,
            attachment: { location: 'attachments/model.bin', filename: badName }
          }
        ],
        { 'attachments/model.bin': payload }
      )
      await t.exception(
        () => downloadBergamotFromFirefox('en', 'fr', destDir, { fetch }),
        `rejects malicious filename ${badName}`
      )
      t.absent(fs.existsSync(path.join(root, 'escape.bin')), 'did not write outside destDir')
    }
  } finally {
    fs.rmSync(root, { recursive: true, force: true })
  }
})

test('downloadBergamotFromFirefox rejects unsafe attachment.location values', async (t) => {
  const root = makeTempDir('bergamot-location')
  const destDir = path.join(root, 'models')
  const payload = makePayload(0x42)

  let downloadCalls = 0
  const mockFetch = (url) => {
    if (url.includes('/records')) {
      return Promise.resolve(
        makeRecordsResponse([
          {
            fromLang: 'en',
            toLang: 'fr',
            name: 'model.enfr.intgemm.alphas.bin',
            attachment: {
              location: '../../evil.bin',
              hash: 'b'.repeat(64),
              size: payload.length
            }
          }
        ])
      )
    }
    downloadCalls += 1
    return Promise.resolve(makeResponse(payload))
  }

  try {
    await t.exception(
      () => downloadBergamotFromFirefox('en', 'fr', destDir, { fetch: mockFetch }),
      /unsafe|location/i,
      'rejects traversal in attachment.location'
    )
    t.is(downloadCalls, 0, 'does not fetch unsafe attachment.location')
  } finally {
    fs.rmSync(root, { recursive: true, force: true })
  }
})

test('downloadBergamotFromFirefox fails closed when attachment hash is missing or mismatched', async (t) => {
  const root = makeTempDir('bergamot-sha256')
  const destDir = path.join(root, 'models')
  const payload = makePayload(0x55)

  try {
    const missingHashFetch = (url) => {
      if (url.includes('/records')) {
        return Promise.resolve(
          makeRecordsResponse([
            {
              fromLang: 'en',
              toLang: 'fr',
              name: 'model.enfr.intgemm.alphas.bin',
              attachment: {
                location: 'main/translations-models/model.bin',
                size: payload.length
              }
            }
          ])
        )
      }
      return Promise.resolve(makeResponse(payload))
    }

    await t.exception(
      () => downloadBergamotFromFirefox('en', 'fr', destDir, { fetch: missingHashFetch }),
      /sha-?256|hash/i,
      'rejects missing attachment.hash'
    )

    const wrongHashFetch = (url) => {
      if (url.includes('/records')) {
        return Promise.resolve(
          makeRecordsResponse([
            {
              fromLang: 'en',
              toLang: 'fr',
              name: 'model.enfr.intgemm.alphas.bin',
              attachment: {
                location: 'main/translations-models/model.bin',
                hash: '0'.repeat(64),
                size: payload.length
              }
            }
          ])
        )
      }
      return Promise.resolve(makeResponse(payload))
    }

    await t.exception(
      () => downloadBergamotFromFirefox('en', 'fr', destDir, { fetch: wrongHashFetch }),
      /sha-?256|mismatch/i,
      'rejects mismatched SHA-256 hash'
    )
    t.absent(
      fs.existsSync(path.join(destDir, 'model.enfr.intgemm.alphas.bin')),
      'tampered file is not persisted on disk'
    )
  } finally {
    fs.rmSync(root, { recursive: true, force: true })
  }
})

test('downloadBergamotFromFirefox enforces maxFileBytes and maxBytes cap on metadata, headers, and body', async (t) => {
  const root = makeTempDir('bergamot-cap')
  const destDir = path.join(root, 'models')
  const oversized = makePayload(0x33, 4096)

  try {
    t.ok(DEFAULT_MAX_FILE_BYTES > 0, 'exports positive default cap')

    await t.exception.all(
      () =>
        downloadBergamotFromFirefox('en', 'fr', destDir, {
          fetch: () => Promise.resolve(makeRecordsResponse([])),
          maxFileBytes: 0
        }),
      /maxFileBytes/i,
      'rejects non-positive maxFileBytes'
    )

    let downloadCalls = 0
    const metadataCapFetch = (url) => {
      if (url.includes('/records')) {
        return Promise.resolve(
          makeRecordsResponse([
            {
              fromLang: 'en',
              toLang: 'fr',
              name: 'model.enfr.intgemm.alphas.bin',
              attachment: {
                location: 'main/translations-models/model.bin',
                hash: 'a'.repeat(64),
                size: 4096
              }
            }
          ])
        )
      }
      downloadCalls += 1
      return Promise.resolve(makeResponse(oversized))
    }

    await t.exception(
      () =>
        downloadBergamotFromFirefox('en', 'fr', destDir, {
          fetch: metadataCapFetch,
          maxFileBytes: 2048
        }),
      /exceeds|limit|maxFileBytes/i,
      'rejects attachment.size exceeding maxFileBytes before fetching'
    )
    t.is(downloadCalls, 0, 'does not download when attachment.size exceeds maxFileBytes')

    const headerCapFetch = (url) => {
      if (url.includes('/records')) {
        return Promise.resolve(
          makeRecordsResponse([
            {
              fromLang: 'en',
              toLang: 'fr',
              name: 'model.enfr.intgemm.alphas.bin',
              attachment: {
                location: 'main/translations-models/model.bin',
                hash: 'a'.repeat(64)
              }
            }
          ])
        )
      }
      return Promise.resolve(makeResponse(oversized, { 'content-length': 4096 }))
    }

    await t.exception(
      () =>
        downloadBergamotFromFirefox('en', 'fr', destDir, {
          fetch: headerCapFetch,
          maxFileBytes: 2048
        }),
      /exceeds|limit|maxFileBytes/i,
      'rejects content-length exceeding maxFileBytes'
    )

    const bodyCapFetch = (url) => {
      if (url.includes('/records')) {
        return Promise.resolve(
          makeRecordsResponse([
            {
              fromLang: 'en',
              toLang: 'fr',
              name: 'model.enfr.intgemm.alphas.bin',
              attachment: {
                location: 'main/translations-models/model.bin',
                hash: 'a'.repeat(64)
              }
            }
          ])
        )
      }
      return Promise.resolve(makeResponse(oversized))
    }

    await t.exception(
      () =>
        downloadBergamotFromFirefox('en', 'fr', destDir, {
          fetch: bodyCapFetch,
          maxFileBytes: 2048
        }),
      /exceeds|limit|maxFileBytes/i,
      'rejects downloaded payload exceeding maxFileBytes'
    )

    const maxBytesFetch = makeStubFetch(
      [
        {
          fromLang: 'en',
          toLang: 'fr',
          name: 'model.enfr.intgemm.alphas.bin',
          attachment: {
            location: 'attachments/model.bin',
            filename: 'model.enfr.intgemm.alphas.bin',
            hash: sha256Hex(oversized)
          }
        }
      ],
      { 'attachments/model.bin': oversized }
    )
    await t.exception(
      () =>
        downloadBergamotFromFirefox('en', 'fr', destDir, { fetch: maxBytesFetch, maxBytes: 1024 }),
      /exceeds|limit|maxFileBytes/i,
      'rejects oversized artifact via maxBytes alias'
    )

    t.absent(
      fs.existsSync(path.join(destDir, 'model.enfr.intgemm.alphas.bin')),
      'oversized file is not written to disk'
    )
  } finally {
    fs.rmSync(root, { recursive: true, force: true })
  }
})

test('downloadBergamotFromFirefox verifies SHA-256 and writes valid files atomically within maxFileBytes', async (t) => {
  const root = makeTempDir('bergamot-valid')
  const destDir = path.join(root, 'models')
  const modelBytes = makePayload(0x61, 2048)
  const vocabBytes = makePayload(0x62, 1536)

  try {
    const modelHash = sha256Hex(modelBytes)
    const vocabHash = sha256Hex(vocabBytes)
    t.is(modelHash.length, 64, 'sha256Hex returns 64-char hex digest')
    t.is(
      sha256Hex(Buffer.from('abc')),
      'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad',
      'sha256Hex matches FIPS 180-4 test vector'
    )

    const mockFetch = (url) => {
      if (url.includes('/records')) {
        return Promise.resolve(
          makeRecordsResponse([
            {
              fromLang: 'en',
              toLang: 'fr',
              name: 'model.enfr.intgemm.alphas.bin',
              attachment: {
                location: 'main/translations-models/model.enfr.intgemm.alphas.bin',
                hash: modelHash,
                size: modelBytes.length
              }
            },
            {
              fromLang: 'en',
              toLang: 'fr',
              name: 'vocab.enfr.spm',
              attachment: {
                location: 'main/translations-models/vocab.enfr.spm',
                hash: vocabHash,
                size: vocabBytes.length
              }
            }
          ])
        )
      }
      if (url.endsWith('vocab.enfr.spm')) return Promise.resolve(makeResponse(vocabBytes))
      return Promise.resolve(makeResponse(modelBytes))
    }

    const resultDir = await downloadBergamotFromFirefox('en', 'fr', destDir, {
      fetch: mockFetch,
      maxFileBytes: 4096
    })
    t.is(resultDir, destDir)
    t.alike(fs.readFileSync(path.join(destDir, 'model.enfr.intgemm.alphas.bin')), modelBytes)
    t.alike(fs.readFileSync(path.join(destDir, 'vocab.enfr.spm')), vocabBytes)
  } finally {
    fs.rmSync(root, { recursive: true, force: true })
  }
})
