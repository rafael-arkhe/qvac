import { z } from 'zod'

import { QvacErrorRAG, ERR_CODES } from './errors.js'
import { fromZodError } from './validation.js'
import { isWellFormed, name } from './limits.js'
import type { DocumentRecord } from './db/records.js'

// Reserved key inside `DocumentRecord.metadata` holding the serialized ASM
// working memory envelope so HyperDB schemas and export/import streams remain
// backwards-compatible.
export const ASM_METADATA_KEY = '__asm'

export const EPISTEMIC_CLASSIFICATIONS = [
  'LEMMA',
  'PROOF',
  'PROPOSAL',
  'CONJECTURE',
  'REFUTED',
  'PENDING'
] as const

export type EpistemicClassification = (typeof EPISTEMIC_CLASSIFICATIONS)[number]

export type MemoryStatus = 'active' | 'retired'

export interface ConfidenceInterval {
  lower: number
  upper: number
  level?: number
}

export interface UncertaintyMetadata {
  confidence_interval: ConfidenceInterval
  uncertainty: number
  calibration_method?: string
  sample_size?: number
}

export interface MemoryProvenance {
  source: string
  recorded_at: string
  actor?: string
  receipt_id?: string
  parent_ids?: string[]
}

export interface MemoryRetirementRecord {
  document_id: string
  namespace: string
  generation: number
  retired_at: string
  reason: string
  superseded_by?: string
  retired_by?: string
  candidate_act_id?: string
}

export interface MemoryEntry {
  id: string
  namespace: string
  generation: number
  epistemic_classification: EpistemicClassification
  uncertainty: UncertaintyMetadata
  provenance: MemoryProvenance
  status: MemoryStatus
  superseded_by?: string
  retirement?: MemoryRetirementRecord
  retirement_history: MemoryRetirementRecord[]
}

export interface MemoryMetadataInput {
  epistemic_classification: EpistemicClassification
  uncertainty: UncertaintyMetadata
  provenance: MemoryProvenance
  status?: MemoryStatus
  superseded_by?: string
}

export interface RetireDocumentParams {
  namespace: string
  documentId: string
  reason: string
  superseded_by?: string
  retired_by?: string
  candidate_act_id?: string
}

export interface RetireDocumentResult {
  documentId: string
  generation: number
  revision: number
  status: 'retired'
  retirement: MemoryRetirementRecord
}

export interface ReadMemoryAuditParams {
  namespace: string
  documentId: string
}

export type ScopedReadMemoryAuditParams = Omit<ReadMemoryAuditParams, 'namespace'>

export interface StoredMemoryEnvelope {
  epistemic_classification: EpistemicClassification
  uncertainty: UncertaintyMetadata
  provenance: MemoryProvenance
  status: MemoryStatus
  superseded_by?: string
  retirement?: MemoryRetirementRecord
  retirement_history: MemoryRetirementRecord[]
}

const wellFormedString = z
  .string()
  .min(1)
  .refine(isWellFormed, 'must not contain lone UTF-16 surrogates')

const confidenceIntervalSchema = z
  .object({
    lower: z.number().finite().min(0).max(1),
    upper: z.number().finite().min(0).max(1),
    level: z.number().finite().gt(0).lte(1).optional()
  })
  .strict()
  .refine((value) => value.lower <= value.upper, {
    message: 'confidence_interval.lower must be <= confidence_interval.upper'
  })

export const uncertaintyMetadataSchema = z
  .object({
    confidence_interval: confidenceIntervalSchema,
    uncertainty: z.number().finite().min(0).max(1),
    calibration_method: wellFormedString.optional(),
    sample_size: z.number().int().positive().optional()
  })
  .strict()

export const memoryProvenanceSchema = z
  .object({
    source: wellFormedString,
    recorded_at: wellFormedString,
    actor: wellFormedString.optional(),
    receipt_id: wellFormedString.optional(),
    parent_ids: z.array(name).optional()
  })
  .strict()

export const memoryRetirementRecordSchema = z
  .object({
    document_id: name,
    namespace: name,
    generation: z.number().int().positive(),
    retired_at: wellFormedString,
    reason: wellFormedString,
    superseded_by: name.optional(),
    retired_by: wellFormedString.optional(),
    candidate_act_id: wellFormedString.optional()
  })
  .strict()

export const memoryMetadataInputSchema = z
  .object({
    epistemic_classification: z.enum(EPISTEMIC_CLASSIFICATIONS),
    uncertainty: uncertaintyMetadataSchema,
    provenance: memoryProvenanceSchema,
    status: z.enum(['active', 'retired']).optional(),
    superseded_by: name.optional()
  })
  .strict()

const storedMemoryEnvelopeSchema = z
  .object({
    epistemic_classification: z.enum(EPISTEMIC_CLASSIFICATIONS),
    uncertainty: uncertaintyMetadataSchema,
    provenance: memoryProvenanceSchema,
    status: z.enum(['active', 'retired']),
    superseded_by: name.optional(),
    retirement: memoryRetirementRecordSchema.optional(),
    retirement_history: z.array(memoryRetirementRecordSchema)
  })
  .strict()
  .superRefine((value, ctx) => {
    if (value.status === 'retired' && value.retirement === undefined) {
      ctx.addIssue({
        code: 'custom',
        path: ['retirement'],
        message: 'retirement record is required when status is retired'
      })
    }
    if (value.status === 'active' && value.retirement !== undefined) {
      ctx.addIssue({
        code: 'custom',
        path: ['retirement'],
        message: 'retirement record is only allowed when status is retired'
      })
    }
  })

export function parseStoredEnvelope(input: unknown, path = ASM_METADATA_KEY): StoredMemoryEnvelope {
  const parsed = storedMemoryEnvelopeSchema.safeParse(input)
  if (!parsed.success) throw fromZodError(ERR_CODES.INVALID_INPUT, parsed.error, path)
  return parsed.data
}

export function parseMemoryMetadata(input: unknown, path = 'memory'): MemoryMetadataInput {
  const parsed = memoryMetadataInputSchema.safeParse(input)
  if (!parsed.success) throw fromZodError(ERR_CODES.INVALID_INPUT, parsed.error, path)
  return parsed.data
}

export function attachMemoryMetadata(
  metadata: Record<string, unknown> | undefined,
  memory: MemoryMetadataInput,
  previousHistory: MemoryRetirementRecord[] = []
): Record<string, unknown> {
  const envelope: StoredMemoryEnvelope = {
    epistemic_classification: memory.epistemic_classification,
    uncertainty: memory.uncertainty,
    provenance: memory.provenance,
    status: memory.status ?? 'active',
    ...(memory.superseded_by !== undefined ? { superseded_by: memory.superseded_by } : {}),
    retirement_history: previousHistory
  }
  return {
    ...(metadata ?? {}),
    [ASM_METADATA_KEY]: envelope
  }
}

export function readStoredEnvelope(
  metadata: Record<string, unknown> | undefined
): StoredMemoryEnvelope | null {
  if (!metadata || !(ASM_METADATA_KEY in metadata)) return null
  const parsed = storedMemoryEnvelopeSchema.safeParse(metadata[ASM_METADATA_KEY])
  return parsed.success ? parsed.data : null
}

export function isRetiredDocument(document: Pick<DocumentRecord, 'metadata'>): boolean {
  const envelope = readStoredEnvelope(document.metadata)
  return envelope?.status === 'retired'
}

export function extractMemoryEntry(
  document: Pick<DocumentRecord, 'namespace' | 'documentId' | 'generation' | 'metadata'>
): MemoryEntry | undefined {
  const envelope = readStoredEnvelope(document.metadata)
  if (!envelope) return undefined
  return {
    id: document.documentId,
    namespace: document.namespace,
    generation: document.generation,
    epistemic_classification: envelope.epistemic_classification,
    uncertainty: envelope.uncertainty,
    provenance: envelope.provenance,
    status: envelope.status,
    ...(envelope.superseded_by !== undefined ? { superseded_by: envelope.superseded_by } : {}),
    ...(envelope.retirement !== undefined ? { retirement: envelope.retirement } : {}),
    retirement_history: envelope.retirement_history
  }
}

export function toAuditableMemoryEntry(
  document: Pick<
    DocumentRecord,
    'namespace' | 'documentId' | 'generation' | 'metadata' | 'updatedAt'
  >
): MemoryEntry {
  const existing = extractMemoryEntry(document)
  if (existing) return existing
  return {
    id: document.documentId,
    namespace: document.namespace,
    generation: document.generation,
    epistemic_classification: 'PENDING',
    uncertainty: {
      confidence_interval: { lower: 0, upper: 1 },
      uncertainty: 1
    },
    provenance: {
      source: 'unspecified',
      recorded_at: document.updatedAt.toISOString()
    },
    status: 'active',
    retirement_history: []
  }
}

export function buildRetiredMetadata(
  document: Pick<
    DocumentRecord,
    'namespace' | 'documentId' | 'generation' | 'metadata' | 'updatedAt'
  >,
  record: MemoryRetirementRecord
): Record<string, unknown> {
  const existing = readStoredEnvelope(document.metadata)
  if (existing?.status === 'retired') {
    throw new QvacErrorRAG({
      code: ERR_CODES.INVALID_INPUT,
      adds: `document '${document.documentId}' in '${document.namespace}' is already retired`
    })
  }
  const base: StoredMemoryEnvelope = existing ?? {
    epistemic_classification: 'PENDING',
    uncertainty: {
      confidence_interval: { lower: 0, upper: 1 },
      uncertainty: 1
    },
    provenance: {
      source: 'unspecified',
      recorded_at: document.updatedAt.toISOString()
    },
    status: 'active',
    retirement_history: []
  }
  const nextEnvelope: StoredMemoryEnvelope = {
    ...base,
    status: 'retired',
    ...(record.superseded_by !== undefined ? { superseded_by: record.superseded_by } : {}),
    retirement: record,
    retirement_history: [...base.retirement_history, record]
  }
  return {
    ...(document.metadata ?? {}),
    [ASM_METADATA_KEY]: nextEnvelope
  }
}
