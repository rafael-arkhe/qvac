import { z } from 'zod'

import { QvacErrorRAG, ERR_CODES } from './errors.js'
import { CHUNKS, DOCUMENTS, type ChunkRecord, type DocumentRecord } from './db/records.js'
import { name } from './limits.js'
import { fromZodError } from './validation.js'
import type { HyperDBReader } from './db/db-types.js'
import type { ValidList, ValidRead } from './input.js'
import type {
  AsmDocumentMetadata,
  AsmRetirementMetadata,
  AsmUncertaintyMetadata,
  DocumentChunk,
  DocumentListPage,
  DocumentPage,
  DocumentSummary
} from './types.js'

export const ASM_METADATA_KEY = 'asm'

const unitInterval = z.number().finite().min(0).max(1)

export const asmUncertaintySchema = z
  .object({
    score: unitInterval,
    epistemic: unitInterval.optional(),
    aleatoric: unitInterval.optional(),
    source: name.optional(),
    updatedAt: name.optional()
  })
  .strict()

export const asmRetirementSchema = z
  .object({
    retired: z.literal(true),
    retiredAt: name,
    reason: name,
    supersededBy: name.optional(),
    candidateActId: name.optional()
  })
  .strict()

export const asmMetadataSchema = z
  .object({
    status: z.enum(['active', 'retired']),
    uncertainty: asmUncertaintySchema.optional(),
    retirement: asmRetirementSchema.optional()
  })
  .strict()
  .superRefine((value, ctx) => {
    if (value.status === 'retired' && value.retirement === undefined) {
      ctx.addIssue({
        code: 'custom',
        path: ['retirement'],
        message: 'retirement metadata is required when status is retired'
      })
    }
    if (value.status === 'active' && value.retirement !== undefined) {
      ctx.addIssue({
        code: 'custom',
        path: ['retirement'],
        message: 'retirement metadata is only allowed when status is retired'
      })
    }
  })

export function parseAsmUncertainty(
  input: unknown,
  prefix = 'uncertainty'
): AsmUncertaintyMetadata {
  const parsed = asmUncertaintySchema.safeParse(input)
  if (!parsed.success) throw fromZodError(ERR_CODES.INVALID_INPUT, parsed.error, prefix)
  return parsed.data
}

export function parseAsmRetirement(input: unknown, prefix = 'retirement'): AsmRetirementMetadata {
  const parsed = asmRetirementSchema.safeParse(input)
  if (!parsed.success) throw fromZodError(ERR_CODES.INVALID_INPUT, parsed.error, prefix)
  return parsed.data
}

export function parseAsmMetadata(input: unknown, prefix = ASM_METADATA_KEY): AsmDocumentMetadata {
  const parsed = asmMetadataSchema.safeParse(input)
  if (!parsed.success) throw fromZodError(ERR_CODES.INVALID_INPUT, parsed.error, prefix)
  return parsed.data
}

export function extractAsmMetadata(
  metadata: Record<string, unknown> | undefined
): AsmDocumentMetadata | undefined {
  if (!metadata || !(ASM_METADATA_KEY in metadata)) return undefined
  const parsed = asmMetadataSchema.safeParse(metadata[ASM_METADATA_KEY])
  return parsed.success ? parsed.data : undefined
}

export function isDocumentRetired(metadata: Record<string, unknown> | undefined): boolean {
  const asm = extractAsmMetadata(metadata)
  return asm?.status === 'retired' || asm?.retirement?.retired === true
}

export function withAsmMetadata(
  metadata: Record<string, unknown> | undefined,
  asm: AsmDocumentMetadata
): Record<string, unknown> {
  return {
    ...(metadata ?? {}),
    [ASM_METADATA_KEY]: parseAsmMetadata(asm)
  }
}

export function mergeUncertaintyMetadata(
  metadata: Record<string, unknown> | undefined,
  uncertainty: AsmUncertaintyMetadata
): { metadata: Record<string, unknown>; asm: AsmDocumentMetadata } {
  const validUncertainty = parseAsmUncertainty(uncertainty)
  const existing = extractAsmMetadata(metadata)
  const asm: AsmDocumentMetadata = existing
    ? { ...existing, uncertainty: validUncertainty }
    : { status: 'active', uncertainty: validUncertainty }
  return { metadata: withAsmMetadata(metadata, asm), asm }
}

export function markRetiredMetadata(
  metadata: Record<string, unknown> | undefined,
  retirement: AsmRetirementMetadata,
  uncertainty?: AsmUncertaintyMetadata
): { metadata: Record<string, unknown>; asm: AsmDocumentMetadata } {
  const validRetirement = parseAsmRetirement(retirement)
  const existing = extractAsmMetadata(metadata)
  const nextUncertainty =
    uncertainty !== undefined ? parseAsmUncertainty(uncertainty) : existing?.uncertainty
  const asm: AsmDocumentMetadata = {
    status: 'retired',
    ...(nextUncertainty ? { uncertainty: nextUncertainty } : {}),
    retirement: validRetirement
  }
  return { metadata: withAsmMetadata(metadata, asm), asm }
}

// One page of one generation, read from a single snapshot. Vectors stay out.
export async function readDocumentPage(
  reader: HyperDBReader,
  namespace: string,
  request: ValidRead
): Promise<DocumentPage> {
  const { documentId, generation, fromOrdinal, limit } = request
  const document = await reader.get<DocumentRecord>(DOCUMENTS, { namespace, documentId })
  if (!document) {
    if (generation !== undefined) {
      throw changed(`'${documentId}' in '${namespace}' was deleted`)
    }
    throw outOfScope(namespace, documentId)
  }
  if (generation !== undefined && generation !== document.generation) {
    throw changed(
      `'${documentId}' in '${namespace}' is at generation ${document.generation}, not ${generation}`
    )
  }

  const end = Math.min(document.chunkCount, fromOrdinal + limit)
  const chunks: DocumentChunk[] = []
  if (fromOrdinal < end) {
    const key = { namespace, documentId, generation: document.generation }
    const range = { gte: { ...key, ordinal: fromOrdinal }, lt: { ...key, ordinal: end } }
    for await (const chunk of reader.find<ChunkRecord>(CHUNKS, range)) {
      chunks.push({
        chunkId: chunk.chunkId,
        ordinal: chunk.ordinal,
        content: chunk.content,
        ...(chunk.metadataJson ? { metadataJson: chunk.metadataJson } : {})
      })
    }
  }
  const asm = extractAsmMetadata(document.metadata)
  return {
    namespace,
    documentId,
    generation: document.generation,
    chunkCount: document.chunkCount,
    ...(document.metadata ? { metadata: document.metadata } : {}),
    ...(asm ? { asm } : {}),
    chunks,
    nextOrdinal: end < document.chunkCount ? end : null
  }
}

// Without `documentIds`, every document in the namespace, in key order. With
// them, only those that exist, in the same order, so a bound handle never
// learns about the rest.
export async function listDocumentPage(
  reader: HyperDBReader,
  namespace: string,
  request: ValidList,
  documentIds?: string[]
): Promise<DocumentListPage> {
  const { after, limit } = request
  const found: DocumentRecord[] = []
  if (documentIds === undefined) {
    const range =
      after === undefined
        ? { gte: { namespace }, lte: { namespace } }
        : { gt: { namespace, documentId: after }, lte: { namespace } }
    for await (const document of reader.find<DocumentRecord>(DOCUMENTS, range, {
      limit: limit + 1
    })) {
      found.push(document)
    }
  } else {
    const ids = Array.from(new Set(documentIds))
      .filter((id) => after === undefined || compareKeys(id, after) > 0)
      .sort(compareKeys)
    for (const documentId of ids) {
      if (found.length > limit) break
      const document = await reader.get<DocumentRecord>(DOCUMENTS, { namespace, documentId })
      if (document) found.push(document)
    }
  }

  const page = found.slice(0, limit)
  return {
    documents: page.map(toSummary),
    next: found.length > limit ? page[page.length - 1].documentId : null
  }
}

function toSummary(document: DocumentRecord): DocumentSummary {
  const asm = extractAsmMetadata(document.metadata)
  return {
    documentId: document.documentId,
    generation: document.generation,
    chunkCount: document.chunkCount,
    revision: document.revision ?? 0,
    ...(document.metadata ? { metadata: document.metadata } : {}),
    ...(asm ? { asm } : {})
  }
}

// Code point order, which is the UTF-8 byte order HyperDB sorts keys in.
function compareKeys(a: string, b: string): number {
  const left = Array.from(a)
  const right = Array.from(b)
  for (let i = 0; i < Math.min(left.length, right.length); i++) {
    const diff = (left[i].codePointAt(0) ?? 0) - (right[i].codePointAt(0) ?? 0)
    if (diff !== 0) return diff
  }
  return left.length - right.length
}

// Same code and message as a document the namespace doesn't have, so a scoped
// handle can't tell an ungranted document from a missing one.
export function outOfScope(namespace: string, documentId: string): QvacErrorRAG {
  return new QvacErrorRAG({
    code: ERR_CODES.DOCUMENT_OUT_OF_SCOPE,
    adds: `'${documentId}' in '${namespace}'`
  })
}

function changed(message: string): QvacErrorRAG {
  return new QvacErrorRAG({ code: ERR_CODES.DOCUMENT_CHANGED, adds: message })
}
