'use strict'

const test = require('brittle')
const OcrGgml = require('../..').OcrGgml
const { ERR_CODES, QvacErrorAddonOcrGgml } = require('../..')
const { MIN_MAIN_GPU_INDEX, MAX_MAIN_GPU_INDEX } = require('@qvac/ocr-ggml/lib/main-gpu')

async function captureRejection(fn) {
  try {
    await fn()
  } catch (err) {
    return err
  }
  return null
}

test('OcrGgml constructor exposes initial state', (t) => {
  const ocr = new OcrGgml({
    params: {
      pathDetector: 'unused',
      pathRecognizer: 'unused',
      langList: ['en']
    }
  })

  t.alike(ocr.getState(), {
    configLoaded: false,
    weightsLoaded: false,
    destroyed: false
  })
})

test('OcrGgml.load rejects when pathDetector is missing', async (t) => {
  const ocr = new OcrGgml({
    params: {
      pathRecognizer: '/tmp/recognizer.gguf',
      langList: ['en']
    }
  })

  const err = await captureRejection(() => ocr.load())
  t.ok(err, 'load() rejected')
  t.ok(err instanceof QvacErrorAddonOcrGgml, 'rejection is a QvacErrorAddonOcrGgml')
  t.is(
    err && err.code,
    ERR_CODES.MISSING_REQUIRED_PARAMETER,
    'error.code is MISSING_REQUIRED_PARAMETER'
  )
})

test('OcrGgml.load rejects when pathRecognizer is missing', async (t) => {
  const ocr = new OcrGgml({
    params: {
      pathDetector: '/tmp/detector.gguf',
      langList: ['en']
    }
  })

  const err = await captureRejection(() => ocr.load())
  t.ok(err, 'load() rejected')
  t.ok(err instanceof QvacErrorAddonOcrGgml, 'rejection is a QvacErrorAddonOcrGgml')
  t.is(
    err && err.code,
    ERR_CODES.MISSING_REQUIRED_PARAMETER,
    'error.code is MISSING_REQUIRED_PARAMETER'
  )
})

test('OcrGgml.load rejects when langList is empty', async (t) => {
  const ocr = new OcrGgml({
    params: {
      pathDetector: '/tmp/detector.gguf',
      pathRecognizer: '/tmp/recognizer.gguf',
      langList: []
    }
  })

  const err = await captureRejection(() => ocr.load())
  t.ok(err, 'load() rejected')
  t.ok(err instanceof QvacErrorAddonOcrGgml, 'rejection is a QvacErrorAddonOcrGgml')
  t.is(
    err && err.code,
    ERR_CODES.MISSING_REQUIRED_PARAMETER,
    'error.code is MISSING_REQUIRED_PARAMETER'
  )
})

test('OcrGgml.getModelKey returns deterministic key', (t) => {
  t.is(OcrGgml.getModelKey(), 'ocr-ggml')
})

function fakeAddon(overrides = {}) {
  return {
    activate: async () => {},
    getBackendInfo: () => null,
    destroy: async () => {},
    cancel: async () => {},
    ...overrides
  }
}

test('OcrGgml.load defers language validation to the native pipeline', async (t) => {
  const created = []
  const ocr = new OcrGgml({
    params: {
      pathDetector: 'unused',
      pathRecognizer: 'unused',
      langList: ['fr']
    }
  })
  ocr._createAddon = (configurationParams) => {
    created.push(configurationParams)
    return fakeAddon()
  }

  await ocr.load()

  t.is(created.length, 1, 'addon was created')
  t.alike(created[0].langList, ['fr'], 'Latin-only langList is forwarded unmodified')
  t.alike(ocr.getState(), {
    configLoaded: true,
    weightsLoaded: true,
    destroyed: false
  })

  await ocr.unload()
})

test('OcrGgml.load allows omitting langList for the doctr pipeline', async (t) => {
  const created = []
  const ocr = new OcrGgml({
    params: {
      pathDetector: 'unused',
      pathRecognizer: 'unused',
      pipelineType: 'doctr'
    }
  })
  ocr._createAddon = (configurationParams) => {
    created.push(configurationParams)
    return fakeAddon()
  }

  await ocr.load()

  t.is(created.length, 1, 'addon was created')
  t.alike(
    created[0].langList,
    ['en'],
    'internal placeholder langList is forwarded to the native addon'
  )
  t.alike(ocr.getState(), {
    configLoaded: true,
    weightsLoaded: true,
    destroyed: false
  })

  await ocr.unload()
})

test('OcrGgml.load forwards an explicit doctr langList unmodified', async (t) => {
  const created = []
  const ocr = new OcrGgml({
    params: {
      pathDetector: 'unused',
      pathRecognizer: 'unused',
      pipelineType: 'doctr',
      langList: ['de']
    }
  })
  ocr._createAddon = (configurationParams) => {
    created.push(configurationParams)
    return fakeAddon()
  }

  await ocr.load()
  t.alike(created[0].langList, ['de'])
  await ocr.unload()
})

test('OcrGgml.load still requires langList for the easyocr pipeline', async (t) => {
  const ocr = new OcrGgml({
    params: {
      pathDetector: '/tmp/detector.gguf',
      pathRecognizer: '/tmp/recognizer.gguf'
    }
  })

  const err = await captureRejection(() => ocr.load())
  t.ok(err, 'load() rejected')
  t.ok(err instanceof QvacErrorAddonOcrGgml, 'rejection is a QvacErrorAddonOcrGgml')
  t.is(
    err && err.code,
    ERR_CODES.MISSING_REQUIRED_PARAMETER,
    'error.code is MISSING_REQUIRED_PARAMETER'
  )
})

test('OcrGgml.load rejects an explicit empty langList for the doctr pipeline', async (t) => {
  const ocr = new OcrGgml({
    params: {
      pathDetector: '/tmp/detector.gguf',
      pathRecognizer: '/tmp/recognizer.gguf',
      pipelineType: 'doctr',
      langList: []
    }
  })

  const err = await captureRejection(() => ocr.load())
  t.ok(err, 'load() rejected')
  t.is(
    err && err.code,
    ERR_CODES.MISSING_REQUIRED_PARAMETER,
    'error.code is MISSING_REQUIRED_PARAMETER'
  )
})

test('OcrGgml.load maps native language failures to UNSUPPORTED_LANGUAGE', async (t) => {
  const ocr = new OcrGgml({
    params: {
      pathDetector: 'unused',
      pathRecognizer: 'unused',
      langList: ['en']
    }
  })
  ocr._createAddon = () => {
    throw new Error('Received unsupported languages for the OCR addon: [xx]')
  }

  const err = await captureRejection(() => ocr.load())
  t.ok(err instanceof QvacErrorAddonOcrGgml, 'rejection is a QvacErrorAddonOcrGgml')
  t.is(err && err.code, ERR_CODES.UNSUPPORTED_LANGUAGE, 'error.code is UNSUPPORTED_LANGUAGE')
  t.ok(String(err && err.message).includes('unsupported languages'), 'native message is preserved')
  t.is(ocr.addon, null, 'no addon handle is retained')
})

test('OcrGgml.load maps language-compatibility failures to UNSUPPORTED_LANGUAGE', async (t) => {
  const ocr = new OcrGgml({
    params: {
      pathDetector: 'unused',
      pathRecognizer: 'unused',
      langList: ['th', 'fr']
    }
  })
  ocr._createAddon = () => {
    throw new Error('Thai is only compatible with English, try langList=["th","en"]')
  }

  const err = await captureRejection(() => ocr.load())
  t.is(err && err.code, ERR_CODES.UNSUPPORTED_LANGUAGE, 'error.code is UNSUPPORTED_LANGUAGE')
})

test('OcrGgml.load wraps other native creation failures as FAILED_TO_LOAD_WEIGHTS', async (t) => {
  const ocr = new OcrGgml({
    params: {
      pathDetector: 'unused',
      pathRecognizer: 'unused',
      langList: ['en']
    }
  })
  ocr._createAddon = () => {
    throw new Error('gguf_init_from_file: failed to open GGUF file')
  }

  const err = await captureRejection(() => ocr.load())
  t.ok(err instanceof QvacErrorAddonOcrGgml, 'rejection is a QvacErrorAddonOcrGgml')
  t.is(err && err.code, ERR_CODES.FAILED_TO_LOAD_WEIGHTS, 'error.code is FAILED_TO_LOAD_WEIGHTS')
  t.ok(String(err && err.message).includes('failed to open'), 'native message is preserved')
  t.is(ocr.addon, null, 'no addon handle is retained')
})

test('OcrGgml.load destroys the addon when activation fails', async (t) => {
  let destroyed = 0
  const ocr = new OcrGgml({
    params: {
      pathDetector: 'unused',
      pathRecognizer: 'unused',
      langList: ['en']
    }
  })
  ocr._createAddon = () =>
    fakeAddon({
      activate: async () => {
        throw new Error('activation boom')
      },
      destroy: async () => {
        destroyed++
      }
    })

  const err = await captureRejection(() => ocr.load())
  t.ok(err, 'load() rejected')
  t.is(err && err.message, 'activation boom', 'the activation error propagates')
  t.is(destroyed, 1, 'the failed addon instance was destroyed')
  t.is(ocr.addon, null, 'no addon handle is retained')
  t.alike(ocr.getState(), {
    configLoaded: false,
    weightsLoaded: false,
    destroyed: false
  })
})

test('OcrGgml.load surfaces the activation error even when cleanup fails', async (t) => {
  const ocr = new OcrGgml({
    params: {
      pathDetector: 'unused',
      pathRecognizer: 'unused',
      langList: ['en']
    }
  })
  ocr._createAddon = () =>
    fakeAddon({
      activate: async () => {
        throw new Error('activation boom')
      },
      destroy: async () => {
        throw new Error('destroy boom')
      }
    })

  const err = await captureRejection(() => ocr.load())
  t.is(err && err.message, 'activation boom', 'the original activation error wins')
  t.is(ocr.addon, null, 'no addon handle is retained')
})

test('OcrGgml.load forwards shared selectors and preserves legacy GPU indices', async (t) => {
  for (const key of ['main-gpu', 'main_gpu', 'gpuDevice']) {
    const values =
      key === 'gpuDevice'
        ? [0, 2]
        : [
            0,
            2,
            -1,
            '0',
            '+2',
            '-1',
            'dedicated',
            'integrated',
            'DEDICATED',
            'Integrated',
            MIN_MAIN_GPU_INDEX,
            MAX_MAIN_GPU_INDEX,
            String(MIN_MAIN_GPU_INDEX),
            String(MAX_MAIN_GPU_INDEX)
          ]
    for (const value of values) {
      let forwarded
      const ocr = new OcrGgml({
        params: {
          pathDetector: 'unused',
          pathRecognizer: 'unused',
          langList: ['en'],
          backendDevice: 'vulkan',
          [key]: value
        }
      })
      ocr._createAddon = (config) => {
        forwarded = config
        return fakeAddon()
      }
      await ocr.load()
      t.is(forwarded[key], value, `${key}: ${value} reaches the native selector`)
      t.is(forwarded.backendDevice, 'vulkan')
      await ocr.unload()
    }
  }
})

test('OcrGgml.load rejects invalid or conflicting shared selectors before loading models', async (t) => {
  const invalid = [
    null,
    true,
    false,
    0.5,
    NaN,
    Infinity,
    '1junk',
    ' 1',
    '1.5',
    String(MAX_MAIN_GPU_INDEX + 1),
    String(MIN_MAIN_GPU_INDEX - 1),
    'gpu',
    '',
    {},
    [],
    MAX_MAIN_GPU_INDEX + 1,
    MIN_MAIN_GPU_INDEX - 1
  ]
  const cases = [
    ...['main-gpu', 'main_gpu'].flatMap((key) => invalid.map((value) => ({ [key]: value }))),
    { 'main-gpu': 0, main_gpu: 0 },
    { 'main-gpu': 0, gpuDevice: 0 },
    { main_gpu: 'dedicated', gpuDevice: 1 }
  ]
  for (const selectors of cases) {
    let created = false
    const ocr = new OcrGgml({
      params: {
        pathDetector: 'unused',
        pathRecognizer: 'unused',
        langList: ['en'],
        ...selectors
      }
    })
    ocr._createAddon = () => {
      created = true
      return fakeAddon()
    }
    const err = await captureRejection(() => ocr.load())
    t.ok(err instanceof TypeError, 'invalid selector rejected')
    t.is(created, false, 'native model creation was not attempted')
  }
})

test('OcrGgml advertises buffer input support', (t) => {
  const ocr = new OcrGgml({
    params: {
      pathDetector: 'unused',
      pathRecognizer: 'unused',
      langList: ['en']
    }
  })
  t.is(OcrGgml.supportsBufferInput, true, 'static supportsBufferInput is true')
  t.is(ocr.supportsBufferInput, true, 'instance supportsBufferInput is true')
})

test('OcrGgml.run accepts in-memory PNG and JPEG buffers without reading from disk', async (t) => {
  const pngBuffer = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])
  const jpegBuffer = Buffer.from([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10])

  for (const [label, buf] of [
    ['PNG', pngBuffer],
    ['JPEG', jpegBuffer]
  ]) {
    const jobs = []
    const ocr = new OcrGgml({
      params: {
        pathDetector: 'unused',
        pathRecognizer: 'unused',
        langList: ['en']
      },
      opts: { stats: true }
    })

    ocr._readImage = () => {
      throw new Error('_readImage must not be called when buffer is provided')
    }
    ocr.addon = {
      runJob: async (job) => {
        jobs.push(job)
        ocr._addonOutputCallback(ocr.addon, 'Output', [
          [
            [
              [0, 0],
              [10, 0],
              [10, 10],
              [0, 10]
            ],
            label,
            0.95
          ]
        ])
        ocr._addonOutputCallback(ocr.addon, 'JobEnded', { totalTime: 0.1 })
        return true
      },
      cancel: async () => {}
    }

    const response = await ocr.run({ buffer: buf, options: { paragraph: true } })
    const result = await response.await()

    t.is(jobs.length, 1, `${label}: runJob called once`)
    t.is(jobs[0].type, 'image', `${label}: job type is image`)
    t.is(jobs[0].input.isEncoded, true, `${label}: encoded buffer forwarded directly`)
    t.ok(Buffer.isBuffer(jobs[0].input.data), `${label}: input.data is a Buffer`)
    t.alike(jobs[0].input.data, buf, `${label}: exact bytes forwarded`)
    t.alike(jobs[0].options, { paragraph: true }, `${label}: options forwarded`)
    t.is(result[0][0][1], label, `${label}: output returned`)
  }
})

test('OcrGgml.run decodes in-memory BMP buffers to raw pixels', async (t) => {
  // Minimal valid 1x1 24-bit BMP (14-byte file header + 40-byte DIB header + 4-byte padded row)
  const bmp = Buffer.alloc(14 + 40 + 4)
  bmp.write('BM', 0)
  bmp.writeUInt32LE(bmp.length, 2)
  bmp.writeUInt32LE(54, 10) // pixelDataOffset
  bmp.writeUInt32LE(40, 14) // infoHeaderSize
  bmp.writeInt32LE(1, 18) // width
  bmp.writeInt32LE(1, 22) // height
  bmp.writeUInt16LE(1, 26) // planes
  bmp.writeUInt16LE(24, 28) // bitsPerPixel
  bmp[54] = 0x11
  bmp[55] = 0x22
  bmp[56] = 0x33

  const jobs = []
  const ocr = new OcrGgml({
    params: {
      pathDetector: 'unused',
      pathRecognizer: 'unused',
      langList: ['en']
    }
  })
  ocr._readImage = () => {
    throw new Error('_readImage must not be called for BMP buffer')
  }
  ocr.addon = {
    runJob: async (job) => {
      jobs.push(job)
      ocr._addonOutputCallback(ocr.addon, 'JobEnded', null)
      return true
    },
    cancel: async () => {}
  }

  const response = await ocr.run({ buffer: bmp })
  await response.await()

  t.is(jobs.length, 1, 'runJob called once')
  t.is(jobs[0].input.width, 1)
  t.is(jobs[0].input.height, 1)
  t.is(jobs[0].input.bitsPerPixel, 24)
  t.alike(jobs[0].input.data, Buffer.from([0x11, 0x22, 0x33]))
})

test('OcrGgml.run rejects invalid or unsupported in-memory buffers', async (t) => {
  const ocr = new OcrGgml({
    params: {
      pathDetector: 'unused',
      pathRecognizer: 'unused',
      langList: ['en']
    }
  })
  ocr.addon = {
    runJob: async () => true,
    cancel: async () => {}
  }

  const shortErr = await captureRejection(() => ocr.run({ buffer: Buffer.from([0x89, 0x50]) }))
  t.ok(shortErr instanceof QvacErrorAddonOcrGgml, 'short buffer throws QvacErrorAddonOcrGgml')
  t.is(shortErr && shortErr.code, ERR_CODES.INVALID_IMAGE_OR_INSUFFICIENT_DATA)

  const gifBuffer = Buffer.from([0x47, 0x49, 0x46, 0x38, 0x39, 0x61])
  const gifErr = await captureRejection(() => ocr.run({ buffer: gifBuffer }))
  t.ok(gifErr instanceof QvacErrorAddonOcrGgml, 'GIF buffer throws QvacErrorAddonOcrGgml')
  t.is(gifErr && gifErr.code, ERR_CODES.UNSUPPORTED_IMAGE_FORMAT)
})
