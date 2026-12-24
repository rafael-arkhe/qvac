import test from 'brittle'

import {
  ASM_METADATA_KEY,
  ERR_CODES,
  createRag,
  extractAsmMetadata,
  isDocumentRetired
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

test('non-destructive uncertainty update and retirement preserve chunks, native IDs and generation', async (t) => {
  const { rag, store, spaceId } = await openRag(t)
  await rag.ingest({
    namespace: 'ns',
    documents: [
      {
        ...doc('state-1', spaceId, [
          ['first chunk', [1, 0, 0]],
          ['second chunk', [0.8, 0.2, 0]]
        ]),
        metadata: { title: 'Working State 1' }
      }
    ]
  })

  const updated = await rag.updateDocumentUncertainty({
    namespace: 'ns',
    documentId: 'state-1',
    uncertainty: {
      score: 0.35,
      epistemic: 0.25,
      aleatoric: 0.1,
      source: 'conformal',
      updatedAt: '2026-12-24T10:00:00.000Z'
    }
  })
  t.is(updated.generation, 1, 'uncertainty update keeps generation')
  t.is(updated.chunkCount, 2, 'uncertainty update keeps chunkCount')
  t.is(updated.asm.status, 'active')
  t.is(updated.asm.uncertainty?.score, 0.35)

  const retired = await rag.retireDocument({
    namespace: 'ns',
    documentId: 'state-1',
    reason: 'superseded by verified observation',
    retiredAt: '2026-12-24T10:05:00.000Z',
    supersededBy: 'state-2',
    candidateActId: 'act-001',
    uncertainty: { score: 0.72, epistemic: 0.65 }
  })
  t.is(retired.generation, 1, 'retirement keeps generation')
  t.is(retired.chunkCount, 2, 'retirement keeps chunkCount')
  t.ok(retired.revision > updated.revision, 'revision advances on metadata persistence')
  t.alike(retired.asm, {
    status: 'retired',
    uncertainty: { score: 0.72, epistemic: 0.65 },
    retirement: {
      retired: true,
      retiredAt: '2026-12-24T10:05:00.000Z',
      reason: 'superseded by verified observation',
      supersededBy: 'state-2',
      candidateActId: 'act-001'
    }
  })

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
  t.alike(page.asm, retired.asm, 'readDocument exposes parsed ASM metadata')
  t.ok(isDocumentRetired(page.metadata), 'isDocumentRetired detects retired document')

  const listed = await rag.listDocuments({ namespace: 'ns' })
  t.is(listed.documents.length, 1, 'retired document remains listed')
  t.alike(listed.documents[0].asm, retired.asm, 'listDocuments exposes parsed ASM metadata')

  // Export and import into a fresh namespace must succeed (contentHash stayed consistent).
  const exported: Uint8Array[] = []
  for await (const frame of rag.exportNamespace({ namespace: 'ns' })) exported.push(frame)
  const imported = await rag.importNamespace({
    namespace: 'replica',
    source: (async function* () {
      for (const frame of exported) yield frame
    })()
  })
  t.is(imported.documents.length, 1)
  t.is(imported.documents[0].status, 'created')
  const replicaPage = await rag.readDocument({ namespace: 'replica', documentId: 'state-1' })
  t.alike(replicaPage.asm, retired.asm, 'ASM metadata survives export/import')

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
  t.alike(
    extractAsmMetadata(raw.document?.metadata),
    retired.asm,
    'ASM metadata persisted under metadata.asm'
  )

  // Reopen confirms durability across restarts.
  const reopened = createRag({ corestore: store })
  await reopened.ready()
  t.teardown(() => reopened.close())
  const persisted = await reopened.readDocument({ namespace: 'ns', documentId: 'state-1' })
  t.alike(persisted.asm, retired.asm, 'ASM metadata persists across reopen')
})

for (const mode of ['index', 'scan'] as const) {
  test(`search keeps retired/uncertain hits by default and filters only when explicitly requested (${mode})`, async (t) => {
    if (mode === 'scan') useScan(t)
    const { rag, spaceId } = await openRag(t)
    await rag.ingest({
      namespace: 'ns',
      documents: [
        doc('retired-best', spaceId, [['retired top hit', [1, 0, 0]]]),
        doc('uncertain-mid', spaceId, [['uncertain mid hit', [0.8, 0, 0]]]),
        doc('active-low', spaceId, [['active reliable hit', [0.5, 0, 0]]]),
        doc('plain-doc', spaceId, [['plain document hit', [0.3, 0, 0]]])
      ]
    })

    await rag.retireDocument({
      namespace: 'ns',
      documentId: 'retired-best',
      reason: 'outdated assumption',
      uncertainty: { score: 0.2 }
    })
    await rag.updateDocumentUncertainty({
      namespace: 'ns',
      documentId: 'uncertain-mid',
      uncertainty: { score: 0.85 }
    })
    await rag.updateDocumentUncertainty({
      namespace: 'ns',
      documentId: 'active-low',
      uncertainty: { score: 0.2 }
    })

    // Default search without filter returns all documents including retired and high-uncertainty.
    const unfiltered = await rag.search({
      scope: { namespace: 'ns' },
      vector: [1, 0, 0],
      spaceId,
      k: 10
    })
    t.alike(
      unfiltered.map((hit) => hit.documentId),
      ['retired-best', 'uncertain-mid', 'active-low', 'plain-doc'],
      'default search without filter is unchanged'
    )

    // Explicit excludeRetired filter drops only retired documents.
    const activeOnly = await rag.search({
      scope: { namespace: 'ns' },
      vector: [1, 0, 0],
      spaceId,
      k: 10,
      filter: { excludeRetired: true }
    })
    t.alike(
      activeOnly.map((hit) => hit.documentId),
      ['uncertain-mid', 'active-low', 'plain-doc'],
      'excludeRetired filters out retired documents'
    )

    // Explicit maxUncertainty filter drops only documents above the threshold.
    const lowUncertainty = await rag.search({
      scope: { namespace: 'ns' },
      vector: [1, 0, 0],
      spaceId,
      k: 10,
      filter: { maxUncertainty: 0.4 }
    })
    t.alike(
      lowUncertainty.map((hit) => hit.documentId),
      ['retired-best', 'active-low', 'plain-doc'],
      'maxUncertainty filters out documents exceeding the threshold'
    )

    // Combined filter via scoped handle.
    const scoped = rag.scoped({ namespace: 'ns' })
    const combined = await scoped.search({
      vector: [1, 0, 0],
      spaceId,
      k: 10,
      filter: { excludeRetired: true, maxUncertainty: 0.4 }
    })
    t.alike(
      combined.map((hit) => hit.documentId),
      ['active-low', 'plain-doc'],
      'combined filter excludes both retired and high-uncertainty documents'
    )

    // Strict documentIds scope still rejects missing IDs while filtering existing retired ones.
    const filteredScope = await rag.search({
      scope: { namespace: 'ns', documentIds: ['retired-best', 'active-low'] },
      vector: [1, 0, 0],
      spaceId,
      k: 10,
      filter: { excludeRetired: true }
    })
    t.alike(
      filteredScope.map((hit) => hit.documentId),
      ['active-low']
    )
    await rejectsWithCode(
      t,
      rag.search({
        scope: { namespace: 'ns', documentIds: ['missing'] },
        vector: [1, 0, 0],
        spaceId,
        k: 10,
        filter: { excludeRetired: true }
      }),
      ERR_CODES.DOCUMENT_OUT_OF_SCOPE,
      'strict scope still fails for missing document IDs'
    )
  })
}

test('ASM metadata schema and search filter reject invalid inputs fail-closed', async (t) => {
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
    'retired status without retirement metadata'
  )

  await rejectsWithCode(
    t,
    rag.updateDocumentUncertainty({
      namespace: 'ns',
      documentId: 'a',
      uncertainty: { score: 1.5 }
    }),
    ERR_CODES.INVALID_INPUT,
    'uncertainty score above 1'
  )

  await rejectsWithCode(
    t,
    rag.retireDocument({
      namespace: 'ns',
      documentId: 'a',
      reason: ''
    }),
    ERR_CODES.INVALID_INPUT,
    'empty retirement reason'
  )

  await rejectsWithCode(
    t,
    rag.retireDocument({
      namespace: 'ns',
      documentId: 'missing',
      reason: 'not found'
    }),
    ERR_CODES.DOCUMENT_OUT_OF_SCOPE,
    'retiring unknown document fails closed'
  )

  await rejectsWithCode(
    t,
    rag.search({
      scope: { namespace: 'ns' },
      vector: [1, 0, 0],
      spaceId,
      k: 5,
      filter: { maxUncertainty: -0.1 }
    }),
    ERR_CODES.INVALID_INPUT,
    'negative maxUncertainty'
  )
})
