import test from 'brittle'

import { ERR_CODES, type MemoryMetadataInput, type SearchHit } from '../../src/index.js'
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

function memoryMeta(overrides: Partial<MemoryMetadataInput> = {}): MemoryMetadataInput {
  return {
    epistemic_classification: 'PROPOSAL',
    uncertainty: {
      confidence_interval: { lower: 0.72, upper: 0.91, level: 0.95 },
      uncertainty: 0.19,
      calibration_method: 'conformal-v1',
      sample_size: 42
    },
    provenance: {
      source: 'agent:working-memory',
      recorded_at: '2026-12-24T10:00:00.000Z',
      actor: 'planner-v1',
      receipt_id: 'rcpt-001'
    },
    ...overrides
  }
}

test('retiring a working memory entry excludes it from default search/list while preserving full audit trail (index path)', async (t) => {
  const { rag, store, spaceId } = await openRag(t)

  const memOld = {
    ...doc('mem-old', spaceId, [['legacy hypothesis about caching', [1, 0, 0]]]),
    metadata: { title: 'Legacy Hypothesis' },
    memory: memoryMeta({
      epistemic_classification: 'CONJECTURE',
      uncertainty: {
        confidence_interval: { lower: 0.4, upper: 0.65, level: 0.9 },
        uncertainty: 0.45
      },
      provenance: {
        source: 'experiment:exp-1',
        recorded_at: '2026-12-24T09:00:00.000Z',
        receipt_id: 'afir-exp-1'
      }
    })
  }
  const memNew = {
    ...doc('mem-new', spaceId, [['verified lemma about caching', [0.9, 0.1, 0]]]),
    metadata: { title: 'Verified Lemma' },
    memory: memoryMeta({
      epistemic_classification: 'LEMMA',
      uncertainty: {
        confidence_interval: { lower: 0.94, upper: 0.99, level: 0.95 },
        uncertainty: 0.04
      },
      provenance: {
        source: 'experiment:exp-2',
        recorded_at: '2026-12-24T10:30:00.000Z',
        receipt_id: 'afir-exp-2',
        parent_ids: ['mem-old']
      }
    })
  }

  await rag.ingest({ namespace: 'ns', documents: [memOld, memNew] })

  // Before retirement, both entries are searchable and carry ASM metadata.
  const beforeHits = await rag.search({
    scope: { namespace: 'ns' },
    vector: [1, 0, 0],
    spaceId,
    k: 5
  })
  t.alike(
    beforeHits.map((h) => h.documentId),
    ['mem-old', 'mem-new'],
    'both active entries appear before retirement'
  )
  t.is(beforeHits[0].memory?.epistemic_classification, 'CONJECTURE')
  t.is(beforeHits[0].memory?.status, 'active')
  t.alike(beforeHits[0].memory?.uncertainty.confidence_interval, {
    lower: 0.4,
    upper: 0.65,
    level: 0.9
  })

  // Non-destructively retire `mem-old` as superseded by `mem-new`.
  const retired = await rag.retireDocument({
    namespace: 'ns',
    documentId: 'mem-old',
    reason: 'Superseded by verified experimental lemma',
    superseded_by: 'mem-new',
    retired_by: 'action-gate:l3',
    candidate_act_id: 'act-retire-001'
  })
  t.is(retired.documentId, 'mem-old')
  t.is(retired.generation, 1)
  t.is(retired.status, 'retired')
  t.is(retired.retirement.superseded_by, 'mem-new')
  t.is(retired.retirement.candidate_act_id, 'act-retire-001')

  // Default search must exclude the retired entry even though its vector scores highest.
  const defaultHits = await rag.search({
    scope: { namespace: 'ns' },
    vector: [1, 0, 0],
    spaceId,
    k: 5
  })
  t.alike(
    defaultHits.map((h) => h.documentId),
    ['mem-new'],
    'default search filters out retired entry'
  )
  t.is(defaultHits[0].memory?.epistemic_classification, 'LEMMA')
  t.is(defaultHits[0].memory?.status, 'active')

  // Explicit scoped search on the retired document also returns empty by default.
  const scopedDefault = await rag.search({
    scope: { namespace: 'ns', documentIds: ['mem-old'] },
    vector: [1, 0, 0],
    spaceId,
    k: 5
  })
  t.alike(scopedDefault, [], 'default document-scoped search excludes retired entry')

  // Default listDocuments excludes retired entry.
  const activeList = await rag.listDocuments({ namespace: 'ns' })
  t.alike(
    activeList.documents.map((d) => d.documentId),
    ['mem-new'],
    'default listDocuments excludes retired entry'
  )

  // Audit search (`includeRetired: true`) recovers the retired entry with full ASM metadata.
  const auditHits: SearchHit[] = await rag.search({
    scope: { namespace: 'ns' },
    vector: [1, 0, 0],
    spaceId,
    k: 5,
    includeRetired: true
  })
  t.alike(
    auditHits.map((h) => h.documentId),
    ['mem-old', 'mem-new'],
    'includeRetired search recovers retired entry'
  )
  t.is(auditHits[0].memory?.status, 'retired')
  t.is(auditHits[0].memory?.superseded_by, 'mem-new')
  t.is(auditHits[0].memory?.retirement?.reason, 'Superseded by verified experimental lemma')
  t.is(auditHits[0].memory?.retirement_history.length, 1)

  // Audit list (`includeRetired: true`) includes both entries.
  const auditList = await rag.listDocuments({ namespace: 'ns', includeRetired: true })
  t.alike(
    auditList.documents.map((d) => [d.documentId, d.memory?.status]),
    [
      ['mem-new', 'active'],
      ['mem-old', 'retired']
    ],
    'includeRetired listDocuments returns retired entry'
  )

  // Audit trail API recovers full entry, provenance, uncertainty, retirement history, and chunks.
  const audit = await rag.readMemoryAudit({ namespace: 'ns', documentId: 'mem-old' })
  t.is(audit.entry.id, 'mem-old')
  t.is(audit.entry.status, 'retired')
  t.is(audit.entry.superseded_by, 'mem-new')
  t.is(audit.entry.epistemic_classification, 'CONJECTURE')
  t.is(audit.entry.uncertainty.uncertainty, 0.45)
  t.is(audit.entry.provenance.receipt_id, 'afir-exp-1')
  t.is(audit.entry.retirement_history.length, 1)
  t.is(audit.entry.retirement_history[0].candidate_act_id, 'act-retire-001')
  t.alike(
    audit.chunks.map((c) => c.content),
    ['legacy hypothesis about caching'],
    'retired entry chunks remain intact in audit trail'
  )

  // Scoped handle enforces the same default filtering and audit access.
  const handle = rag.scoped({ namespace: 'ns', documentIds: ['mem-old', 'mem-new'] })
  t.alike(
    (await handle.search({ vector: [1, 0, 0], spaceId, k: 5 })).map((h) => h.documentId),
    ['mem-new']
  )
  t.alike(
    (await handle.search({ vector: [1, 0, 0], spaceId, k: 5, includeRetired: true })).map(
      (h) => h.documentId
    ),
    ['mem-old', 'mem-new']
  )
  t.alike(
    (await handle.listDocuments()).documents.map((d) => d.documentId),
    ['mem-new']
  )
  t.alike(
    (await handle.listDocuments({ includeRetired: true })).documents.map((d) => d.documentId),
    ['mem-new', 'mem-old']
  )
  t.is((await handle.readDocument({ documentId: 'mem-old' })).memory?.status, 'retired')

  // Verify non-destructive storage at the raw HyperDB layer: no DELETE, no tombstone.
  await rag.close()
  const raw = await inspect(store, async (reader) => {
    const docRow = await reader.get<DocumentRecord>(DOCUMENTS, {
      namespace: 'ns',
      documentId: 'mem-old'
    })
    const chunkRows = await reader
      .find<ChunkRecord>(CHUNKS, {
        gte: { namespace: 'ns', documentId: 'mem-old', generation: 1 },
        lte: { namespace: 'ns', documentId: 'mem-old', generation: 1 }
      })
      .toArray()
    const nativeRows = await reader
      .find<NativeIdRecord>(NATIVE_IDS, {
        gte: { namespace: 'ns' },
        lte: { namespace: 'ns' }
      })
      .toArray()
    const tombstones = await reader
      .find<TombstoneRecord>(TOMBSTONES, {
        gte: { namespace: 'ns' },
        lte: { namespace: 'ns' }
      })
      .toArray()
    return { docRow, chunkRows, nativeRows, tombstones }
  })
  t.ok(raw.docRow !== null, 'DOCUMENTS row preserved on retirement')
  t.is(raw.chunkRows.length, 1, 'CHUNKS row preserved on retirement')
  t.is(raw.nativeRows.length, 2, 'NATIVE_IDS preserved for both active and retired entries')
  t.is(raw.tombstones.length, 0, 'no destructive tombstone created on retirement')
})

test('scan search path filters retired entries by default and recovers them with includeRetired', async (t) => {
  useScan(t)
  const { rag, spaceId } = await openRag(t)

  await rag.ingest({
    namespace: 'ns',
    documents: [
      {
        ...doc('m1', spaceId, [['top retired memory', [1, 0, 0]]]),
        memory: memoryMeta({ epistemic_classification: 'PROPOSAL' })
      },
      {
        ...doc('m2', spaceId, [['active memory', [0.8, 0.2, 0]]]),
        memory: memoryMeta({ epistemic_classification: 'PROOF' })
      }
    ]
  })

  await rag.retireDocument({
    namespace: 'ns',
    documentId: 'm1',
    reason: 'Refuted by new evidence',
    superseded_by: 'm2'
  })

  const active = await rag.search({
    scope: { namespace: 'ns' },
    vector: [1, 0, 0],
    spaceId,
    k: 1
  })
  t.alike(
    active.map((h) => h.documentId),
    ['m2'],
    'scan search skips retired top hit and fills k with active hit'
  )

  const withRetired = await rag.search({
    scope: { namespace: 'ns' },
    vector: [1, 0, 0],
    spaceId,
    k: 2,
    includeRetired: true
  })
  t.alike(
    withRetired.map((h) => h.documentId),
    ['m1', 'm2'],
    'scan search with includeRetired recovers retired hit'
  )
})

test('listDocuments pagination skips retired entries without returning short pages', async (t) => {
  const { rag, spaceId } = await openRag(t)
  await rag.ingest({
    namespace: 'ns',
    documents: [
      doc('d1', spaceId, [['one', [1, 0, 0]]]),
      doc('d2', spaceId, [['two', [0, 1, 0]]]),
      doc('d3', spaceId, [['three', [0, 0, 1]]]),
      doc('d4', spaceId, [['four', [1, 1, 0]]])
    ]
  })

  await rag.retireDocument({
    namespace: 'ns',
    documentId: 'd2',
    reason: 'Outdated entry'
  })

  const page1 = await rag.listDocuments({ namespace: 'ns', limit: 2 })
  t.alike(
    page1.documents.map((d) => d.documentId),
    ['d1', 'd3'],
    'page 1 fills full limit with active documents'
  )
  t.is(page1.next, 'd3')

  const page2 = await rag.listDocuments({ namespace: 'ns', after: page1.next!, limit: 2 })
  t.alike(
    page2.documents.map((d) => d.documentId),
    ['d4']
  )
  t.is(page2.next, null)
})

test('exportNamespace and importNamespace preserve retired working memory and audit trail', async (t) => {
  const source = await openRag(t)
  const target = await openRag(t, [])

  await source.rag.ingest({
    namespace: 'ns',
    documents: [
      {
        ...doc('mem-a', source.spaceId, [['archived belief', [1, 0, 0]]]),
        memory: memoryMeta({ epistemic_classification: 'CONJECTURE' })
      },
      {
        ...doc('mem-b', source.spaceId, [['current belief', [0.8, 0.2, 0]]]),
        memory: memoryMeta({ epistemic_classification: 'LEMMA' })
      }
    ]
  })
  await source.rag.retireDocument({
    namespace: 'ns',
    documentId: 'mem-a',
    reason: 'Superseded before export',
    superseded_by: 'mem-b'
  })

  const stream = source.rag.exportNamespace({ namespace: 'ns' })
  const imported = await target.rag.importNamespace({ namespace: 'ns', source: stream })
  t.is(imported.cancelled, false)
  t.is(imported.documents.length, 2)

  const activeHits = await target.rag.search({
    scope: { namespace: 'ns' },
    vector: [1, 0, 0],
    spaceId: source.spaceId,
    k: 5
  })
  t.alike(
    activeHits.map((h) => h.documentId),
    ['mem-b'],
    'imported retired entry remains filtered by default'
  )

  const audit = await target.rag.readMemoryAudit({ namespace: 'ns', documentId: 'mem-a' })
  t.is(audit.entry.status, 'retired')
  t.is(audit.entry.superseded_by, 'mem-b')
  t.is(audit.entry.retirement?.reason, 'Superseded before export')
})

test('ASM validation fails closed on invalid uncertainty, self-superseding, missing, or already-retired entries', async (t) => {
  const { rag, spaceId } = await openRag(t)

  await rejectsWithCode(
    t,
    rag.ingest({
      namespace: 'ns',
      documents: [
        {
          ...doc('bad-ci', spaceId, [['x', [1, 0, 0]]]),
          memory: memoryMeta({
            uncertainty: {
              confidence_interval: { lower: 0.9, upper: 0.2 },
              uncertainty: 0.1
            }
          })
        }
      ]
    }),
    ERR_CODES.INVALID_INPUT,
    'inverted confidence interval is rejected'
  )

  await rejectsWithCode(
    t,
    rag.ingest({
      namespace: 'ns',
      documents: [
        {
          ...doc('bad-unc', spaceId, [['x', [1, 0, 0]]]),
          memory: memoryMeta({
            uncertainty: {
              confidence_interval: { lower: 0.1, upper: 0.9 },
              uncertainty: 1.5
            }
          })
        }
      ]
    }),
    ERR_CODES.INVALID_INPUT,
    'out-of-range uncertainty is rejected'
  )

  await rag.ingest({
    namespace: 'ns',
    documents: [{ ...doc('valid', spaceId, [['x', [1, 0, 0]]]), memory: memoryMeta() }]
  })

  await rejectsWithCode(
    t,
    rag.retireDocument({
      namespace: 'ns',
      documentId: 'valid',
      reason: 'self cycle',
      superseded_by: 'valid'
    }),
    ERR_CODES.INVALID_INPUT,
    'self-superseding retirement is rejected'
  )

  await rejectsWithCode(
    t,
    rag.retireDocument({
      namespace: 'ns',
      documentId: 'missing',
      reason: 'not present'
    }),
    ERR_CODES.DOCUMENT_OUT_OF_SCOPE,
    'retiring a missing document fails closed'
  )

  await rag.retireDocument({
    namespace: 'ns',
    documentId: 'valid',
    reason: 'first retirement'
  })

  await rejectsWithCode(
    t,
    rag.retireDocument({
      namespace: 'ns',
      documentId: 'valid',
      reason: 'duplicate retirement'
    }),
    ERR_CODES.INVALID_INPUT,
    'retiring an already retired document fails closed'
  )
})
