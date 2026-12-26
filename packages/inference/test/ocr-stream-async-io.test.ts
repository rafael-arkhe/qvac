import test from 'brittle'
import fs, { promises as fsPromises } from 'bare-fs'
import path from 'bare-path'
import Buffer from 'bare-buffer'
import { ocr } from '@/plugins/builtin/ggml-ocr/ops/ocr-stream'
import { registerModel, unregisterModel } from '@/runtime/model-registry'
import { ModelType } from '@/schemas/index'
import { ImageFileNotFoundError } from '@/errors/index'
import { getCacheDir } from '@/utils/index'

let modelCounter = 0

function nextModelId(prefix: string): string {
  modelCounter += 1
  return `${prefix}-${modelCounter}-${Date.now()}`
}

interface FsSpy {
  syncCalls: Array<{ op: 'writeFileSync' | 'accessSync' | 'unlinkSync'; target: string }>
  asyncCalls: Array<{ op: 'writeFile' | 'access' | 'unlink'; target: string }>
  restore: () => void
}

function spyOnBareFs(options: { delayMs?: number } = {}): FsSpy {
  const delayMs = options.delayMs ?? 0
  const syncCalls: FsSpy['syncCalls'] = []
  const asyncCalls: FsSpy['asyncCalls'] = []

  const origWriteFileSync = fs.writeFileSync
  const origAccessSync = fs.accessSync
  const origUnlinkSync = fs.unlinkSync
  const origWriteFile = fsPromises.writeFile
  const origAccess = fsPromises.access
  const origUnlink = fsPromises.unlink

  const defer = async () => {
    if (delayMs > 0) {
      await new Promise<void>((resolve) => setTimeout(resolve, delayMs))
    }
  }

  fs.writeFileSync = ((...args: Parameters<typeof fs.writeFileSync>) => {
    syncCalls.push({ op: 'writeFileSync', target: String(args[0]) })
    return Reflect.apply(origWriteFileSync, fs, args)
  }) as typeof fs.writeFileSync

  fs.accessSync = ((...args: Parameters<typeof fs.accessSync>) => {
    syncCalls.push({ op: 'accessSync', target: String(args[0]) })
    return Reflect.apply(origAccessSync, fs, args)
  }) as typeof fs.accessSync

  fs.unlinkSync = ((...args: Parameters<typeof fs.unlinkSync>) => {
    syncCalls.push({ op: 'unlinkSync', target: String(args[0]) })
    return Reflect.apply(origUnlinkSync, fs, args)
  }) as typeof fs.unlinkSync

  fsPromises.writeFile = (async (...args: Parameters<typeof fsPromises.writeFile>) => {
    asyncCalls.push({ op: 'writeFile', target: String(args[0]) })
    await defer()
    return Reflect.apply(origWriteFile, fsPromises, args)
  }) as typeof fsPromises.writeFile

  fsPromises.access = (async (...args: Parameters<typeof fsPromises.access>) => {
    asyncCalls.push({ op: 'access', target: String(args[0]) })
    await defer()
    return Reflect.apply(origAccess, fsPromises, args)
  }) as typeof fsPromises.access

  fsPromises.unlink = (async (...args: Parameters<typeof fsPromises.unlink>) => {
    asyncCalls.push({ op: 'unlink', target: String(args[0]) })
    await defer()
    return Reflect.apply(origUnlink, fsPromises, args)
  }) as typeof fsPromises.unlink

  return {
    syncCalls,
    asyncCalls,
    restore: () => {
      fs.writeFileSync = origWriteFileSync
      fs.accessSync = origAccessSync
      fs.unlinkSync = origUnlinkSync
      fsPromises.writeFile = origWriteFile
      fsPromises.access = origAccess
      fsPromises.unlink = origUnlink
    }
  }
}

function registerMockOcrModel(
  modelId: string,
  runImpl: (input: { path: string; options?: unknown }) => Promise<unknown>
): void {
  registerModel(modelId, {
    model: {
      load: async () => {},
      run: runImpl as never,
      unload: async () => {},
      pause: async () => {}
    } as never,
    path: '/tmp/mock-ocr-recognizer.gguf',
    config: {},
    modelType: ModelType.ggmlOcr
  })
}

async function consumeOcr(
  gen: ReturnType<typeof ocr>
): Promise<{ chunks: Array<{ blocks: unknown[] }>; result: unknown }> {
  const chunks: Array<{ blocks: unknown[] }> = []
  for (;;) {
    const step = await gen.next()
    if (step.done) {
      return { chunks, result: step.value }
    }
    chunks.push(step.value)
  }
}

test('ocr uses non-blocking bare-fs promises for base64 write, filePath access, and temp cleanup', async (t) => {
  const modelId = nextModelId('ocr-async-io')
  const payload = Buffer.from('fake-png-bytes-for-ocr-async-test')
  const base64Value = payload.toString('base64')

  const seenPaths: string[] = []
  let fileExistedDuringRun = false
  let fileBytesMatched = false

  registerMockOcrModel(modelId, async ({ path: imagePath }) => {
    seenPaths.push(imagePath)
    fileExistedDuringRun = fs.existsSync(imagePath)
    if (fileExistedDuringRun) {
      fileBytesMatched = Buffer.compare(fs.readFileSync(imagePath) as Buffer, payload) === 0
    }
    return {
      onUpdate: (cb: (data: unknown) => unknown[]) => ({
        await: async () => {
          cb([{ text: 'hello ocr', bbox: [0, 0, 10, 10], confidence: 0.99 }])
          return undefined
        }
      }),
      stats: { detectionTime: 1, recognitionTime: 2, totalTime: 3 }
    }
  })

  const fixturePath = path.join(getCacheDir('tmp'), `ocr-fixture-${Date.now()}.png`)
  await fsPromises.writeFile(fixturePath, payload)

  const spy = spyOnBareFs({ delayMs: 15 })
  try {
    // 1. base64 input: writeFile + unlink must be async and must not block event loop timers
    let base64TimerFiredDuringIo = false
    const base64Timer = setTimeout(() => {
      base64TimerFiredDuringIo = true
    }, 5)

    const base64Out = await consumeOcr(
      ocr({
        modelId,
        image: { type: 'base64', value: base64Value }
      })
    )
    clearTimeout(base64Timer)

    t.ok(
      base64TimerFiredDuringIo,
      'event loop timer fires while base64 async fs operations are in flight'
    )
    t.ok(fileExistedDuringRun, 'temp file exists on disk when model.run() is invoked')
    t.ok(fileBytesMatched, 'temp file contains decoded base64 payload')
    t.is(base64Out.chunks.length, 1, 'yields normalized OCR block chunk')
    t.is(seenPaths.length, 1, 'model.run() invoked once for base64 input')

    const tempPath = seenPaths[0]!
    t.absent(fs.existsSync(tempPath), 'temp file is removed after base64 ocr completes')
    t.alike(
      spy.asyncCalls.map((c) => c.op),
      ['writeFile', 'unlink'],
      'base64 flow uses fsPromises.writeFile and fsPromises.unlink'
    )
    t.is(spy.syncCalls.length, 0, 'base64 flow performs zero synchronous bare-fs calls')

    // 2. filePath input: access must be async and must not block event loop timers
    spy.asyncCalls.length = 0
    spy.syncCalls.length = 0

    let filePathTimerFiredDuringIo = false
    const filePathTimer = setTimeout(() => {
      filePathTimerFiredDuringIo = true
    }, 5)

    const filePathOut = await consumeOcr(
      ocr({
        modelId,
        image: { type: 'filePath', value: fixturePath }
      })
    )
    clearTimeout(filePathTimer)

    t.ok(
      filePathTimerFiredDuringIo,
      'event loop timer fires while filePath async access is in flight'
    )
    t.is(filePathOut.chunks.length, 1, 'yields normalized OCR block chunk for filePath input')
    t.is(seenPaths[1], fixturePath, 'passes caller filePath directly to model.run()')
    t.ok(fs.existsSync(fixturePath), 'does not delete caller-owned filePath')
    t.alike(
      spy.asyncCalls.map((c) => c.op),
      ['access'],
      'filePath flow uses fsPromises.access'
    )
    t.is(spy.syncCalls.length, 0, 'filePath flow performs zero synchronous bare-fs calls')
  } finally {
    spy.restore()
    unregisterModel(modelId)
    try {
      await fsPromises.unlink(fixturePath)
    } catch {
      // Ignore fixture cleanup errors
    }
  }
})

test('ocr throws ImageFileNotFoundError fail-closed via async access when filePath does not exist', async (t) => {
  const modelId = nextModelId('ocr-missing-file')
  let runCalled = false

  registerMockOcrModel(modelId, async () => {
    runCalled = true
    throw new Error('model.run() must not be called for a missing image file')
  })

  const missingPath = path.join(getCacheDir('tmp'), `ocr-does-not-exist-${Date.now()}.png`)
  const spy = spyOnBareFs()

  try {
    let caught: unknown
    try {
      await consumeOcr(
        ocr({
          modelId,
          image: { type: 'filePath', value: missingPath }
        })
      )
    } catch (error: unknown) {
      caught = error
    }

    t.ok(caught instanceof ImageFileNotFoundError, 'throws ImageFileNotFoundError on missing file')
    t.absent(runCalled, 'fails closed before invoking model.run()')
    t.alike(
      spy.asyncCalls.map((c) => c.op),
      ['access'],
      'checks file existence with fsPromises.access'
    )
    t.is(spy.syncCalls.length, 0, 'performs zero synchronous bare-fs calls on missing filePath')
  } finally {
    spy.restore()
    unregisterModel(modelId)
  }
})

test('ocr cleans up temporary base64 file via async unlink even when model.run() fails', async (t) => {
  const modelId = nextModelId('ocr-run-failure-cleanup')
  const boom = new Error('simulated native OCR failure')
  let capturedTempPath: string | null = null

  registerMockOcrModel(modelId, async ({ path: imagePath }) => {
    capturedTempPath = imagePath
    throw boom
  })

  const spy = spyOnBareFs()

  try {
    let caught: unknown
    try {
      await consumeOcr(
        ocr({
          modelId,
          image: { type: 'base64', value: Buffer.from('img').toString('base64') }
        })
      )
    } catch (error: unknown) {
      caught = error
    }

    t.is(caught, boom, 'propagates error from model.run()')
    t.ok(capturedTempPath !== null, 'temp file path was passed to model.run()')
    t.absent(
      fs.existsSync(capturedTempPath!),
      'temp file is removed after model.run() failure (no orphan left behind)'
    )
    t.alike(
      spy.asyncCalls.map((c) => c.op),
      ['writeFile', 'unlink'],
      'uses fsPromises.writeFile and fsPromises.unlink on failure path'
    )
    t.is(spy.syncCalls.length, 0, 'performs zero synchronous bare-fs calls on failure path')
  } finally {
    spy.restore()
    unregisterModel(modelId)
  }
})
