import test from 'brittle'
import { promises as fsPromises } from 'bare-fs'
import path from 'bare-path'
import Buffer from 'bare-buffer'
import { ocr, type OCRRunInput } from '@/plugins/builtin/ggml-ocr/ops/ocr-stream'
import { registerModel, unregisterModel, type AnyModel } from '@/runtime/model-registry'
import { ModelType } from '@/schemas/index'
import { getCacheDir } from '@/utils/index'
import { ImageFileNotFoundError } from '@/errors/index'

const PNG_SAMPLE_BYTES = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x01])
const PNG_SAMPLE_BASE64 = PNG_SAMPLE_BYTES.toString('base64')

function makeMockOcrModel(options: {
  supportsBufferInput?: boolean
  onRun: (input: OCRRunInput) => Promise<void> | void
  blocks?: unknown[]
  stats?: { detectionTime?: number; recognitionTime?: number; totalTime?: number }
  shouldReject?: Error
}): AnyModel & { supportsBufferInput?: boolean } {
  const model: AnyModel & { supportsBufferInput?: boolean } = {
    ...(options.supportsBufferInput !== undefined && {
      supportsBufferInput: options.supportsBufferInput
    }),
    load: async () => {},
    unload: async () => {},
    pause: async () => {},
    run: async (...args: unknown[]) => {
      const input = args[0] as OCRRunInput
      await options.onRun(input)
      if (options.shouldReject) {
        throw options.shouldReject
      }
      const response = {
        onUpdate: (callback: (data: unknown) => unknown[]) => ({
          await: async () => {
            if (options.blocks) {
              callback(options.blocks)
            }
          }
        }),
        ...(options.stats && { stats: options.stats })
      }
      return response as unknown as Awaited<ReturnType<AnyModel['run']>>
    }
  }
  return model
}

async function collectOcr(gen: ReturnType<typeof ocr>) {
  const batches: unknown[] = []
  let next = await gen.next()
  while (!next.done) {
    batches.push(next.value.blocks)
    next = await gen.next()
  }
  return { batches, result: next.value }
}

test('ocr: base64 passes { buffer } directly without creating files in getCacheDir("tmp") when addon announces buffer support', async (t) => {
  const modelId = `ocr-buffer-direct-${Date.now()}`
  const tmpDir = getCacheDir('tmp')
  const beforeFiles = new Set(await fsPromises.readdir(tmpDir))

  const receivedInputs: OCRRunInput[] = []
  let filesCreatedDuringRun: string[] = []

  const model = makeMockOcrModel({
    supportsBufferInput: true,
    onRun: async (input) => {
      receivedInputs.push(input)
      const currentFiles = await fsPromises.readdir(tmpDir)
      filesCreatedDuringRun = currentFiles.filter((f) => !beforeFiles.has(f))
    },
    blocks: [
      [
        [
          [0, 0],
          [10, 0],
          [10, 10],
          [0, 10]
        ],
        'direct-buffer',
        0.99
      ]
    ],
    stats: { detectionTime: 0.1, recognitionTime: 0.2, totalTime: 0.3 }
  })

  registerModel(modelId, {
    model,
    path: '/models/recognizer.gguf',
    config: {},
    modelType: ModelType.ggmlOcr
  })

  try {
    const { batches, result } = await collectOcr(
      ocr({
        modelId,
        image: { type: 'base64', value: PNG_SAMPLE_BASE64 },
        options: { paragraph: true }
      })
    )

    t.is(receivedInputs.length, 1, 'model.run called once')
    const runInput = receivedInputs[0]!
    t.ok(Buffer.isBuffer(runInput.buffer), 'model.run received Buffer directly')
    t.ok(
      runInput.buffer !== undefined && Buffer.compare(runInput.buffer, PNG_SAMPLE_BYTES) === 0,
      'Buffer bytes match decoded base64'
    )
    t.is(runInput.path, undefined, 'no file path passed when buffer is used')
    t.alike(runInput.options, { paragraph: true }, 'options forwarded')
    t.alike(filesCreatedDuringRun, [], 'no temp file created in getCacheDir("tmp") during run')

    const afterFiles = await fsPromises.readdir(tmpDir)
    const remainingNewFiles = afterFiles.filter((f) => !beforeFiles.has(f))
    t.alike(remainingNewFiles, [], 'no temp file left in getCacheDir("tmp") after run')

    t.is(batches.length, 1)
    t.alike(batches[0], [{ text: 'direct-buffer', bbox: [0, 0, 10, 10], confidence: 0.99 }])
    t.alike(result.stats, { detectionTime: 0.1, recognitionTime: 0.2, totalTime: 0.3 })
  } finally {
    unregisterModel(modelId)
  }
})

test('ocr: base64 falls back to async fsPromises temp file and cleans up when addon lacks buffer support', async (t) => {
  const modelId = `ocr-async-fallback-${Date.now()}`
  const tmpDir = getCacheDir('tmp')

  let capturedInput: OCRRunInput | undefined
  let capturedFileBytes: Buffer | undefined

  const model = makeMockOcrModel({
    onRun: async (input) => {
      capturedInput = input
      if (input.path) {
        capturedFileBytes = await fsPromises.readFile(input.path, { encoding: 'buffer' })
      }
    },
    blocks: [
      [
        [
          [1, 2],
          [5, 2],
          [5, 6],
          [1, 6]
        ],
        'fallback-file',
        0.88
      ]
    ]
  })

  registerModel(modelId, {
    model,
    path: '/models/recognizer.gguf',
    config: {},
    modelType: ModelType.ggmlOcr
  })

  try {
    const { batches } = await collectOcr(
      ocr({
        modelId,
        image: { type: 'base64', value: PNG_SAMPLE_BASE64 }
      })
    )

    t.ok(capturedInput, 'model.run was invoked')
    t.is(capturedInput?.buffer, undefined, 'buffer is not passed in fallback mode')
    t.is(typeof capturedInput?.path, 'string', 'temp file path is passed in fallback mode')
    t.ok(capturedInput?.path?.startsWith(tmpDir), 'temp file is created inside getCacheDir("tmp")')
    t.ok(
      capturedFileBytes !== undefined && Buffer.compare(capturedFileBytes, PNG_SAMPLE_BYTES) === 0,
      'temp file contains exact decoded bytes'
    )
    t.alike(batches[0], [{ text: 'fallback-file', bbox: [1, 2, 5, 6], confidence: 0.88 }])

    let stillExists = true
    try {
      await fsPromises.access(capturedInput!.path!)
    } catch {
      stillExists = false
    }
    t.is(stillExists, false, 'temp file is cleaned up asynchronously after run')
  } finally {
    unregisterModel(modelId)
  }
})

test('ocr: base64 fallback cleans up temp file asynchronously when model.run rejects', async (t) => {
  const modelId = `ocr-async-fallback-err-${Date.now()}`
  let capturedPath: string | undefined

  const model = makeMockOcrModel({
    onRun: (input) => {
      capturedPath = input.path
    },
    shouldReject: new Error('native ocr failure')
  })

  registerModel(modelId, {
    model,
    path: '/models/recognizer.gguf',
    config: {},
    modelType: ModelType.ggmlOcr
  })

  try {
    await t.exception(
      () =>
        collectOcr(
          ocr({
            modelId,
            image: { type: 'base64', value: PNG_SAMPLE_BASE64 }
          })
        ),
      /native ocr failure/,
      'propagates model.run error'
    )

    t.is(typeof capturedPath, 'string', 'temp file was created before model.run rejected')
    let stillExists = true
    try {
      await fsPromises.access(capturedPath!)
    } catch {
      stillExists = false
    }
    t.is(stillExists, false, 'temp file is removed in finally even after rejection')
  } finally {
    unregisterModel(modelId)
  }
})

test('ocr: filePath checks existence asynchronously and throws ImageFileNotFoundError when missing', async (t) => {
  const modelId = `ocr-filepath-async-${Date.now()}`
  const tmpDir = getCacheDir('tmp')
  const existingPath = path.join(tmpDir, `ocr-existing-${Date.now()}.png`)
  await fsPromises.writeFile(existingPath, PNG_SAMPLE_BYTES)

  const receivedInputs: OCRRunInput[] = []
  const model = makeMockOcrModel({
    supportsBufferInput: true,
    onRun: (input) => {
      receivedInputs.push(input)
    },
    blocks: [{ text: 'from-file', bbox: [0, 0, 4, 4], confidence: 0.9 }]
  })

  registerModel(modelId, {
    model,
    path: '/models/recognizer.gguf',
    config: {},
    modelType: ModelType.ggmlOcr
  })

  try {
    const { batches } = await collectOcr(
      ocr({
        modelId,
        image: { type: 'filePath', value: existingPath }
      })
    )

    t.is(receivedInputs.length, 1)
    t.is(receivedInputs[0]?.path, existingPath, 'filePath is forwarded as path')
    t.is(receivedInputs[0]?.buffer, undefined, 'filePath does not pass buffer')
    t.alike(batches[0], [{ text: 'from-file', bbox: [0, 0, 4, 4], confidence: 0.9 }])

    let caught: unknown
    try {
      await collectOcr(
        ocr({
          modelId,
          image: { type: 'filePath', value: path.join(tmpDir, 'does-not-exist-ocr.png') }
        })
      )
    } catch (err) {
      caught = err
    }
    t.ok(caught instanceof ImageFileNotFoundError, 'missing file throws ImageFileNotFoundError')
  } finally {
    unregisterModel(modelId)
    try {
      await fsPromises.unlink(existingPath)
    } catch {
      // ignore
    }
  }
})
