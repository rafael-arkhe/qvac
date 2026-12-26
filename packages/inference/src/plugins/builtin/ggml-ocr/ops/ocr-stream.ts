import { getModel } from '@/runtime/model-registry'
import { promises as fsPromises } from 'bare-fs'
import path from 'bare-path'
import Buffer from 'bare-buffer'
import { type OCROptions, type OCRParams, type OCRTextBlock, type OCRStats } from '@/schemas/index'
import { buildStreamResult, hasDefinedValues } from '@/profiling/model-execution'
import { getCacheDir } from '@/utils/index'
import { ImageFileNotFoundError, InvalidImageInputError } from '@/errors/index'
import { nowMs } from '@/profiling/index'

export interface OCRRunPathInput {
  path: string
  buffer?: undefined
  options?: OCROptions
}

export interface OCRRunBufferInput {
  buffer: Buffer
  path?: undefined
  options?: OCROptions
}

export type OCRRunInput = OCRRunPathInput | OCRRunBufferInput

export interface OCRModelCapabilities {
  supportsBufferInput?: boolean
}

function supportsBufferInput(model: unknown): boolean {
  if (!model || typeof model !== 'object') return false
  const candidate = model as OCRModelCapabilities & {
    constructor?: OCRModelCapabilities
  }
  return (
    candidate.supportsBufferInput === true || candidate.constructor?.supportsBufferInput === true
  )
}

interface OCRResponse {
  onUpdate: (callback: (data: unknown) => unknown[]) => {
    await: () => Promise<unknown>
  }
  stats?: {
    detectionTime?: number
    recognitionTime?: number
    totalTime?: number
  }
}

type Polygon = [number, number][]
type BBox = [number, number, number, number]

function polygonToBbox(polygon: Polygon): BBox {
  const xs = polygon.map((p) => p[0])
  const ys = polygon.map((p) => p[1])
  return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)]
}

function normalizeBlock(block: unknown): OCRTextBlock | null {
  if (block && typeof block === 'object' && !Array.isArray(block) && 'text' in block) {
    const obj = block as {
      text?: string
      bbox?: BBox
      confidence?: number
    }
    return {
      text: obj.text || '',
      ...(obj.bbox && { bbox: obj.bbox }),
      ...(obj.confidence !== undefined && { confidence: obj.confidence })
    }
  }

  // Addon format: [polygon, text, confidence] where polygon is [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
  if (Array.isArray(block) && block.length >= 2) {
    const blockArr = block as [unknown, unknown, unknown?]
    const [polygonOrBbox, text, confidence] = blockArr
    const textStr = typeof text === 'string' ? text : ''

    if (
      Array.isArray(polygonOrBbox) &&
      polygonOrBbox.length === 4 &&
      Array.isArray(polygonOrBbox[0]) &&
      polygonOrBbox[0].length === 2
    ) {
      return {
        text: textStr,
        bbox: polygonToBbox(polygonOrBbox as Polygon),
        ...(confidence !== undefined && { confidence: Number(confidence) })
      }
    }

    if (
      Array.isArray(polygonOrBbox) &&
      polygonOrBbox.length === 4 &&
      typeof polygonOrBbox[0] === 'number'
    ) {
      return {
        text: textStr,
        bbox: polygonOrBbox as BBox,
        ...(confidence !== undefined && { confidence: Number(confidence) })
      }
    }
  }

  return null
}

export async function* ocr(
  params: OCRParams
): AsyncGenerator<
  { blocks: OCRTextBlock[] },
  { modelExecutionMs: number; stats?: OCRStats },
  void
> {
  const model = getModel(params.modelId)

  let runInput: OCRRunInput
  let cleanupPath: string | null = null

  switch (params.image.type) {
    case 'base64': {
      const imageBuffer = Buffer.from(params.image.value, 'base64')
      if (supportsBufferInput(model)) {
        runInput = {
          buffer: imageBuffer,
          ...(params.options && { options: params.options })
        }
      } else {
        const tempDir = getCacheDir('tmp')
        const suffix = `${Date.now()}-${Math.random().toString(16).slice(2)}`
        const tempPath = path.join(tempDir, `ocr-${suffix}.png`)
        await fsPromises.writeFile(tempPath, imageBuffer)
        cleanupPath = tempPath
        runInput = {
          path: tempPath,
          ...(params.options && { options: params.options })
        }
      }
      break
    }
    case 'filePath': {
      const imagePath = params.image.value
      try {
        await fsPromises.access(imagePath)
      } catch (error: unknown) {
        throw new ImageFileNotFoundError(imagePath, error)
      }
      runInput = {
        path: imagePath,
        ...(params.options && { options: params.options })
      }
      break
    }
    default:
      throw new InvalidImageInputError()
  }

  try {
    const modelStart = nowMs()
    const response = (await model.run(runInput)) as unknown as OCRResponse

    const rawData: unknown[] = []
    await response
      .onUpdate((data: unknown) => {
        rawData.push(data)
        return []
      })
      .await()
    const modelExecutionMs = nowMs() - modelStart

    const blocks = rawData
      .flat(1)
      .map(normalizeBlock)
      .filter((b): b is OCRTextBlock => b !== null)

    if (blocks.length > 0) {
      yield { blocks }
    }

    const stats: OCRStats = {
      ...(response.stats?.detectionTime !== undefined && {
        detectionTime: response.stats.detectionTime
      }),
      ...(response.stats?.recognitionTime !== undefined && {
        recognitionTime: response.stats.recognitionTime
      }),
      ...(response.stats?.totalTime !== undefined && { totalTime: response.stats.totalTime })
    }

    return buildStreamResult(modelExecutionMs, hasDefinedValues(stats) ? stats : undefined)
  } finally {
    if (cleanupPath) {
      try {
        await fsPromises.unlink(cleanupPath)
      } catch {
        // Ignore cleanup errors
      }
    }
  }
}
