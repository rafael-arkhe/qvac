import { QvacErrorRAG, ERR_CODES } from './errors.js'
import { READ_CONCURRENCY } from './limits.js'
import { CHUNKS, DOCUMENTS, type ChunkRecord, type DocumentRecord } from './db/records.js'
import type { HyperDBReader } from './db/db-types.js'
import type { ValidList, ValidRead } from './input.js'
import { extractMemoryEntry, isRetiredDocument, toAuditableMemoryEntry } from './memory.js'
import type {
  DocumentChunk,
  DocumentListPage,
  DocumentPage,
  DocumentSummary,
  MemoryAuditTrail
} from './types.js'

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
  const memory = extractMemoryEntry(document)
  return {
    namespace,
    documentId,
    generation: document.generation,
    chunkCount: document.chunkCount,
    ...(document.metadata ? { metadata: document.metadata } : {}),
    ...(memory ? { memory } : {}),
    chunks,
    nextOrdinal: end < document.chunkCount ? end : null
  }
}

// Reads the full auditable working memory record and all chunks of a document,
// including retired entries, so the audit trail remains recoverable.
export async function readMemoryAudit(
  reader: HyperDBReader,
  namespace: string,
  documentId: string
): Promise<MemoryAuditTrail> {
  const document = await reader.get<DocumentRecord>(DOCUMENTS, { namespace, documentId })
  if (!document) throw outOfScope(namespace, documentId)

  const key = { namespace, documentId, generation: document.generation }
  const chunks: DocumentChunk[] = []
  for await (const chunk of reader.find<ChunkRecord>(CHUNKS, { gte: key, lte: key })) {
    chunks.push({
      chunkId: chunk.chunkId,
      ordinal: chunk.ordinal,
      content: chunk.content,
      ...(chunk.metadataJson ? { metadataJson: chunk.metadataJson } : {})
    })
  }
  return {
    entry: toAuditableMemoryEntry(document),
    chunks,
    ...(document.metadata ? { metadata: document.metadata } : {})
  }
}

// Without `documentIds`, every active document in the namespace, in key order
// (or all documents including retired ones when `includeRetired` is true).
// With `documentIds`, only those that exist, in the same order, so a bound
// handle never learns about the rest.
export async function listDocumentPage(
  reader: HyperDBReader,
  namespace: string,
  request: ValidList,
  documentIds?: string[]
): Promise<DocumentListPage> {
  const { after, limit, includeRetired = false } = request
  const found: DocumentRecord[] = []
  if (documentIds === undefined) {
    const range =
      after === undefined
        ? { gte: { namespace }, lte: { namespace } }
        : { gt: { namespace, documentId: after }, lte: { namespace } }
    for await (const document of reader.find<DocumentRecord>(DOCUMENTS, range)) {
      if (!includeRetired && isRetiredDocument(document)) continue
      found.push(document)
      if (found.length > limit) break
    }
  } else {
    const ids = Array.from(new Set(documentIds))
      .filter((id) => after === undefined || compareKeys(id, after) > 0)
      .sort(compareKeys)
    let cursor = 0
    while (cursor < ids.length && found.length <= limit) {
      const batchSize = Math.min(limit + 1 - found.length, READ_CONCURRENCY)
      const batch = ids.slice(cursor, cursor + batchSize)
      cursor += batch.length
      const records = await Promise.all(
        batch.map((documentId) => reader.get<DocumentRecord>(DOCUMENTS, { namespace, documentId }))
      )
      for (const document of records) {
        if (!document) continue
        if (!includeRetired && isRetiredDocument(document)) continue
        found.push(document)
        if (found.length > limit) break
      }
    }
  }

  const page = found.slice(0, limit)
  return {
    documents: page.map(toSummary),
    next: found.length > limit ? page[page.length - 1].documentId : null
  }
}

function toSummary(document: DocumentRecord): DocumentSummary {
  const memory = extractMemoryEntry(document)
  return {
    documentId: document.documentId,
    generation: document.generation,
    chunkCount: document.chunkCount,
    revision: document.revision ?? 0,
    ...(document.metadata ? { metadata: document.metadata } : {}),
    ...(memory ? { memory } : {})
  }
}

// Code point order, which is the UTF-8 byte order HyperDB sorts keys in.
function compareKeys(a: string, b: string): number {
  let i = 0
  let j = 0
  while (i < a.length && j < b.length) {
    const left = a.codePointAt(i) ?? 0
    const right = b.codePointAt(j) ?? 0
    if (left !== right) return left - right
    i += left > 0xffff ? 2 : 1
    j += right > 0xffff ? 2 : 1
  }
  return a.length - i - (b.length - j)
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
