import assert from 'node:assert/strict'
import { test } from 'node:test'

import {
  PluginActionGateDeniedError,
  computePluginActionReceiptHash,
  createPluginActionGate,
  hashActionPayload,
  type PluginActionReceipt
} from '../src/action-gate.ts'

test('createPluginActionGate executes allowed action and emits a verifiable receipt', async () => {
  const emitted: PluginActionReceipt[] = []
  let tick = 1_700_000_000_000
  const gate = createPluginActionGate({
    plugin: 'openclaw',
    onReceipt: (receipt) => emitted.push(receipt),
    now: () => {
      const current = tick
      tick += 25
      return current
    }
  })

  const inputHash = hashActionPayload({ model: 'qwen3.5-9b' })
  const { result, receipt } = await gate.execute(
    {
      plugin: 'openclaw',
      action: 'runtime.prepareAuth',
      target: 'qvac',
      inputHash
    },
    () => ({ ok: true })
  )

  assert.deepEqual(result, { ok: true })
  assert.equal(emitted.length, 1)
  assert.deepEqual(gate.getReceipts(), emitted)
  assert.equal(receipt.receiptVersion, '1')
  assert.equal(receipt.plugin, 'openclaw')
  assert.equal(receipt.action, 'runtime.prepareAuth')
  assert.equal(receipt.target, 'qvac')
  assert.equal(receipt.verdict, 'ALLOWED')
  assert.equal(receipt.outcome, 'ok')
  assert.equal(receipt.inputHash, inputHash)
  assert.equal(receipt.outputHash, hashActionPayload({ ok: true }))
  assert.equal(receipt.durationMs, 25)

  const { receiptHash, ...body } = receipt
  assert.equal(receiptHash, computePluginActionReceiptHash(body))
})

test('createPluginActionGate fails closed on policy denial without invoking target', async () => {
  let invoked = false
  const emitted: PluginActionReceipt[] = []
  const gate = createPluginActionGate({
    plugin: 'opencode',
    evaluate: () => ({
      verdict: 'REJECTED_POLICY',
      policyId: 'deny-completions',
      reason: 'blocked by policy'
    }),
    onReceipt: (receipt) => emitted.push(receipt)
  })

  await assert.rejects(
    () =>
      gate.execute(
        {
          plugin: 'opencode',
          action: 'proxy.chatCompletions',
          inputHash: hashActionPayload({ prompt: 'hello' })
        },
        () => {
          invoked = true
          return 'should-not-run'
        }
      ),
    (err: unknown) => {
      assert.ok(err instanceof PluginActionGateDeniedError)
      assert.equal(err.verdict, 'REJECTED_POLICY')
      assert.equal(err.policyId, 'deny-completions')
      assert.equal(err.receipt.outcome, 'blocked')
      return true
    }
  )

  assert.equal(invoked, false)
  assert.equal(emitted.length, 1)
  assert.equal(emitted[0]?.outcome, 'blocked')
  assert.equal(emitted[0]?.verdict, 'REJECTED_POLICY')
})

test('createPluginActionGate fails closed with REJECTED_INDETERMINATE when evaluator throws', async () => {
  let invoked = false
  const gate = createPluginActionGate({
    plugin: 'openclaw',
    evaluate: () => {
      throw new Error('policy engine unavailable')
    }
  })

  await assert.rejects(
    () =>
      gate.execute(
        {
          plugin: 'openclaw',
          action: 'auth.setup',
          inputHash: hashActionPayload({})
        },
        () => {
          invoked = true
          return 'never'
        }
      ),
    (err: unknown) => {
      assert.ok(err instanceof PluginActionGateDeniedError)
      assert.equal(err.verdict, 'REJECTED_INDETERMINATE')
      assert.match(err.message, /FAIL_CLOSED/)
      return true
    }
  )

  assert.equal(invoked, false)
  assert.equal(gate.getReceipts().length, 1)
  assert.equal(gate.getReceipts()[0]?.verdict, 'REJECTED_INDETERMINATE')
  assert.equal(gate.getReceipts()[0]?.outcome, 'blocked')
})

test('createPluginActionGate fails closed on plugin boundary mismatch', async () => {
  let invoked = false
  const gate = createPluginActionGate({ plugin: 'openclaw' })

  await assert.rejects(
    () =>
      gate.execute(
        {
          plugin: 'opencode',
          action: 'proxy.request',
          inputHash: hashActionPayload({})
        },
        () => {
          invoked = true
          return 'never'
        }
      ),
    (err: unknown) => {
      assert.ok(err instanceof PluginActionGateDeniedError)
      assert.equal(err.verdict, 'REJECTED_POLICY')
      assert.equal(err.policyId, 'plugin-boundary')
      return true
    }
  )

  assert.equal(invoked, false)
})

test('createPluginActionGate emits an error receipt when the underlying invocation throws', async () => {
  const emitted: PluginActionReceipt[] = []
  const gate = createPluginActionGate({
    plugin: 'opencode',
    onReceipt: (receipt) => emitted.push(receipt)
  })

  await assert.rejects(
    () =>
      gate.execute(
        {
          plugin: 'opencode',
          action: 'host.startManagedServe',
          inputHash: hashActionPayload({ model: 'qwen3.5-9b' })
        },
        () => {
          throw new Error('serve crashed')
        }
      ),
    /serve crashed/
  )

  assert.equal(emitted.length, 1)
  assert.equal(emitted[0]?.verdict, 'ALLOWED')
  assert.equal(emitted[0]?.outcome, 'error')
  assert.equal(emitted[0]?.reason, 'serve crashed')
})

test('hashActionPayload is deterministic across object key orderings', () => {
  const a = hashActionPayload({ b: 2, a: { y: true, x: 'ok' } })
  const b = hashActionPayload({ a: { x: 'ok', y: true }, b: 2 })
  assert.equal(a, b)
})
