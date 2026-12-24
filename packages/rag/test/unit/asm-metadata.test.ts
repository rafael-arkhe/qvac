import test from 'brittle'

import {
  ASM_METADATA_KEY,
  ERR_CODES,
  createRag,
  extractMemoryEntry,
  isRetiredDocument,
  type MemoryMetadataInput
} from '../../src/index.js'
import {
  CHUNKS,
  DOCUMENTS,
  NATIVE_IDS,
  TOMBSTONES,
  type ChunkRecord,
  type DocumentRecord,
  type NativeIdRecord,
  type TombstoneRecord
} from '../../src/db/records.js'
import { doc, inspect, openRag, rejectsWithCode, useScan } from './helpers.js'

function baseMemory(overrides: Partial<MemoryMetadataInput> = {}): MemoryMetadataInput {
  return {
    epistemic_classification: 'PROPOSAL',
    uncertainty: {
      confidence_interval: { lower: 0.55, upper: 0.85, level: 0.95 },
      uncertainty: 0.3,
      calibration_method: 'conformal'
    },
    provenance: {
      source: 'agent:asm',
      recorded_at: '2026-12-24T10:00:00.000Z',
      receipt_id: 'rcpt-asm-1'
    },
    ...overrides
  }
}

test('non-destructive ASM retirement preserves generation, chunks, native IDs and persists across reopen', async (t) => {
  const { rag, store, spaceId } = await openRag(t)
  await rag.ingest({
    namespace: 'ns',
    documents: [
      {
        ...doc('state-1', spaceId, [
          ['first chunk', [1, 0, 0]],
          ['second chunk', [0.8, 0.2, 0]]
        ]),
        metadata: { title: 'Working State 1' },
        memory: baseMemory({
          epistemic_classification: 'CONJECTURE',
          uncertainty: {
            confidence_interval: { lower: 0.25, upper: 0.65, level: 0.9 },
            uncertainty: 0.35,
            calibration_method: 'conformal'
          }
        })
      }
    ]
  })

  const retired = await rag.retireDocument({
    namespace: 'ns',
    documentId: 'state-1',
    reason: 'superseded by verified observation',
    superseded_by: 'state-2',
    candidate_act_id: 'act-001'
  })
  t.is(retired.generation, 1, 'retirement keeps generation')
  t.is(retired.status, 'retired')
  t.is(retired.retirement.superseded_by, 'state-2')
  t.is(retired.retirement.candidate_act_id, 'act-001')

  // Reading with the original generation must still succeed with all chunks intact.
  const page = await rag.readDocument({ namespace: 'ns', documentId: 'state-1', generation: 1 })
  t.is(page.generation, 1)
  t.is(page.chunkCount, 2)
  t.alike(
    page.chunks.map((chunk) => chunk.content),
    ['first chunk', 'second chunk'],
    'all chunks remain readable after retirement'
  )
  t.is(page.metadata?.title, 'Working State 1', 'existing user metadata is preserved')
  t.is(page.memory?.status, 'retired')
  t.is(page.memory?.superseded_by, 'state-2')
  t.is(page.memory?.retirement_history.length, 1)

  await rag.close()

  // Consumer guardrail: verify directly in HyperDB that persistence was non-destructive.
  const raw = await inspect(store, async (reader) => {
    const document = await reader.get<DocumentRecord>(DOCUMENTS, {
      namespace: 'ns',
      documentId: 'state-1'
    })
    const chunks = await reader
      .find<ChunkRecord>(CHUNKS, {
        gte: { namespace: 'ns', documentId: 'state-1', generation: 1 },
        lte: { namespace: 'ns', documentId: 'state-1', generation: 1 }
      })
      .toArray()
    const nativeIds = await reader
      .find<NativeIdRecord>(NATIVE_IDS, { gte: { namespace: 'ns' }, lte: { namespace: 'ns' } })
      .toArray()
    const tombstones = await reader
      .find<TombstoneRecord>(TOMBSTONES, { gte: { namespace: 'ns' }, lte: { namespace: 'ns' } })
      .toArray()
    return { document, chunks, nativeIds, tombstones }
  })
  t.ok(raw.document, 'document row still exists in HyperDB')
  t.is(raw.chunks.length, 2, 'chunk rows were not deleted')
  t.is(raw.nativeIds.length, 2, 'native ID rows were not deleted')
  t.is(raw.tombstones.length, 0, 'no tombstone was written for retired document')
  t.ok(raw.document && isRetiredDocument(raw.document), 'isRetiredDocument detects retired record')
  t.alike(
    raw.document ? extractMemoryEntry(raw.document) : undefined,
    page.memory,
    'ASM envelope persisted under canonical ASM_METADATA_KEY'
  )

  // Reopen confirms durability across restarts.
  const reopened = createRag({ corestore: store })
  await reopened.ready()
  t.teardown(() => reopened.close())
  const persisted = await reopened.readDocument({ namespace: 'ns', documentId: 'state-1' })
  t.alike(persisted.memory, page.memory, 'ASM metadata persists across reopen')
  const audit = await reopened.readMemoryAudit({ namespace: 'ns', documentId: 'state-1' })
  t.alike(audit.entry, page.memory, 'readMemoryAudit recovers full state after reopen')
})

for (const mode of ['index', 'scan'] as const) {
  test(`strict documentIds scope excludes retired entries by default and rejects missing IDs (${mode})`, async (t) => {
    if (mode === 'scan') useScan(t)
    const { rag, spaceId } = await openRag(t)
    await rag.ingest({
      namespace: 'ns',
      documents: [
        doc('retired-best', spaceId, [['retired top hit', [1, 0, 0]]]),
        doc('active-low', spaceId, [['active reliable hit', [0.5, 0, 0]]])
      ]
    })

    await rag.retireDocument({
      namespace: 'ns',
      documentId: 'retired-best',
      reason: 'outdated assumption',
      superseded_by: 'active-low'
    })

    const activeScope = await rag.search({
      scope: { namespace: 'ns', documentIds: ['retired-best', 'active-low'] },
      vector: [1, 0, 0],
      spaceId,
      k: 10
    })
    t.alike(
      activeScope.map((hit) => hit.documentId),
      ['active-low'],
      'strict scope filters out retired entries by default'
    )

    const auditScope = await rag.search({
      scope: { namespace: 'ns', documentIds: ['retired-best', 'active-low'] },
      vector: [1, 0, 0],
      spaceId,
      k: 10,
      includeRetired: true
    })
    t.alike(
      auditScope.map((hit) => hit.documentId),
      ['retired-best', 'active-low'],
      'strict scope recovers retired entries with includeRetired: true'
    )

    await rejectsWithCode(
      t,
      rag.search({
        scope: { namespace: 'ns', documentIds: ['missing'] },
        vector: [1, 0, 0],
        spaceId,
        k: 10
      }),
      ERR_CODES.DOCUMENT_OUT_OF_SCOPE,
      'strict scope still fails for missing document IDs'
    )
  })
}

test('raw ASM_METADATA_KEY envelope and empty retirement reason reject fail-closed', async (t) => {
  const { rag, spaceId } = await openRag(t)
  await rag.ingest({
    namespace: 'ns',
    documents: [doc('a', spaceId, [['content', [1, 0, 0]]])]
  })

  await rejectsWithCode(
    t,
    rag.ingest({
      namespace: 'ns',
      documents: [
        {
          ...doc('bad-asm', spaceId, [['x', [1, 0, 0]]]),
          metadata: { [ASM_METADATA_KEY]: { status: 'retired' } }
        }
      ]
    }),
    ERR_CODES.INVALID_INPUT,
    'invalid raw ASM envelope fails closed on ingest'
  )

  await rejectsWithCode(
    t,
    rag.ingest({
      namespace: 'ns',
      documents: [
        {
          ...doc('dup-asm', spaceId, [['x', [1, 0, 0]]]),
          metadata: { [ASM_METADATA_KEY]: {} },
          memory: baseMemory()
        }
      ]
    }),
    ERR_CODES.INVALID_INPUT,
    'specifying both memory and reserved ASM_METADATA_KEY fails closed'
  )

  await rejectsWithCode(
    t,
    rag.retireDocument({
      namespace: 'ns',
      documentId: 'a',
      reason: ''
    }),
    ERR_CODES.INVALID_INPUT,
    'empty retirement reason fails closed'
  )
})
