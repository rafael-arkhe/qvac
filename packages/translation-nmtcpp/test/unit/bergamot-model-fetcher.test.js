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
  resolveSafeModelDestPath,
  downloadBergamotFromFirefox
} = require('../../lib/bergamot-model-fetcher')

function makeTempDir(prefix) {
  const base = path.join(
    os.tmpdir(),
    `${prefix}-${Date.now()}-${Math.random().toString(16).slice(2)}`
  )
  fs.mkdirSync(base, { recursive: true })
  return base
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

test('resolveSafeModelDestPath rejects traversal, absolute, separator, empty, and NUL filenames', (t) => {
  const destDir = path.resolve('/tmp/bergamot-models')
  const unsafe = [
    '',
    '.',
    '..',
    '../escape.bin',
    '/etc/passwd',
    'sub/model.bin',
    'sub\\model.bin',
    'model\0.bin'
  ]
  for (const bad of unsafe) {
    t.exception(() => resolveSafeModelDestPath(destDir, bad), `rejects ${JSON.stringify(bad)}`)
  }
  t.is(
    resolveSafeModelDestPath(destDir, 'model.enfr.intgemm.alphas.bin'),
    path.resolve(destDir, 'model.enfr.intgemm.alphas.bin')
  )
})

test('downloadBergamotFromFirefox rejects traversal and absolute filenames', async (t) => {
  const root = makeTempDir('bergamot-traversal')
  const destDir = path.join(root, 'models')
  const payload = Buffer.alloc(2048, 0x61)

  try {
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

test('downloadBergamotFromFirefox rejects SHA-256 hash mismatch and does not write file', async (t) => {
  const root = makeTempDir('bergamot-sha')
  const destDir = path.join(root, 'models')
  const payload = Buffer.alloc(2048, 0x42)
  const wrongHash = '0'.repeat(64)

  try {
    const fetch = makeStubFetch(
      [
        {
          fromLang: 'en',
          toLang: 'fr',
          name: 'model.enfr.intgemm.alphas.bin',
          attachment: {
            location: 'attachments/model.bin',
            filename: 'model.enfr.intgemm.alphas.bin',
            hash: wrongHash
          }
        }
      ],
      { 'attachments/model.bin': payload }
    )
    await t.exception(
      () => downloadBergamotFromFirefox('en', 'fr', destDir, { fetch }),
      'rejects SHA-256 mismatch'
    )
    t.absent(
      fs.existsSync(path.join(destDir, 'model.enfr.intgemm.alphas.bin')),
      'destination file not written on hash mismatch'
    )
  } finally {
    fs.rmSync(root, { recursive: true, force: true })
  }
})

test('downloadBergamotFromFirefox rejects artifact exceeding maxBytes', async (t) => {
  const root = makeTempDir('bergamot-size')
  const destDir = path.join(root, 'models')
  const payload = Buffer.alloc(4096, 0x43)

  try {
    const fetch = makeStubFetch(
      [
        {
          fromLang: 'en',
          toLang: 'fr',
          name: 'model.enfr.intgemm.alphas.bin',
          attachment: {
            location: 'attachments/model.bin',
            filename: 'model.enfr.intgemm.alphas.bin'
          }
        }
      ],
      { 'attachments/model.bin': payload }
    )
    await t.exception(
      () => downloadBergamotFromFirefox('en', 'fr', destDir, { fetch, maxBytes: 1024 }),
      'rejects oversized artifact'
    )
    t.absent(
      fs.existsSync(path.join(destDir, 'model.enfr.intgemm.alphas.bin')),
      'destination file not written on size limit error'
    )
  } finally {
    fs.rmSync(root, { recursive: true, force: true })
  }
})

test('downloadBergamotFromFirefox writes files atomically when filename, size, and SHA-256 match', async (t) => {
  const root = makeTempDir('bergamot-ok')
  const destDir = path.join(root, 'models')
  const modelBytes = Buffer.from('abc')
  // SHA-256("abc") = ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad
  const abcSha256 = 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'
  const vocabBytes = Buffer.from('abc')

  try {
    const fetch = makeStubFetch(
      [
        {
          fromLang: 'en',
          toLang: 'fr',
          name: 'model.enfr.intgemm.alphas.bin',
          attachment: {
            location: 'attachments/model.bin',
            filename: 'model.enfr.intgemm.alphas.bin',
            hash: abcSha256
          }
        },
        {
          fromLang: 'en',
          toLang: 'fr',
          name: 'vocab.enfr.spm',
          attachment: {
            location: 'attachments/vocab.spm',
            filename: 'vocab.enfr.spm',
            hash: abcSha256
          }
        }
      ],
      {
        'attachments/model.bin': modelBytes,
        'attachments/vocab.spm': vocabBytes
      }
    )

    const outDir = await downloadBergamotFromFirefox('en', 'fr', destDir, {
      fetch,
      maxBytes: 1024
    })
    t.is(outDir, destDir)
    t.alike(fs.readFileSync(path.join(destDir, 'model.enfr.intgemm.alphas.bin')), modelBytes)
    t.alike(fs.readFileSync(path.join(destDir, 'vocab.enfr.spm')), vocabBytes)
  } finally {
    fs.rmSync(root, { recursive: true, force: true })
  }
})
