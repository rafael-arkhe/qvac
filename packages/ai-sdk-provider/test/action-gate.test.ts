import assert from 'node:assert/strict'
import { test } from 'node:test'

import {
  AGENCY_LEVEL,
  ActionGateDeniedError,
  canonicalStringify,
  createActionGate,
  executeWithActionGate,
  verifyActionReceipt,
  type ActionGateProtocol,
  type ActionReceipt,
  type AgencyThresholdPolicy
} from '../src/action-gate.ts'

const TEST_POLICY: AgencyThresholdPolicy = Object.freeze({
  policyId: 'qvac.test.action-gate.v1',
  maxAgencyLevel: AGENCY_LEVEL.ACT,
  operationLevels: Object.freeze({
    'plugin.observe': AGENCY_LEVEL.OBSERVE,
    'plugin.infer': AGENCY_LEVEL.INFER,
    'plugin.act': AGENCY_LEVEL.ACT,
    'plugin.mutate': AGENCY_LEVEL.MUTATE
  }),
  defaultUnknownActionLevel: AGENCY_LEVEL.PRIVILEGED,
  requireValidContext: true
})

test('createActionGate executes allowed action and emits a verifiable canonical ActionReceipt', async () => {
  const emitted: ActionReceipt[] = []
  const gate = createActionGate(TEST_POLICY, {
    onReceipt: (receipt) => emitted.push(receipt)
  })

  const { result, receipt } = await gate.execute(
    {
      action: 'plugin.infer',
      origin: 'plugin:openclaw',
      actorId: 'test-actor',
      metadata: { model: 'qwen3.5-9b' }
    },
    () => ({ ok: true })
  )

  assert.deepEqual(result, { ok: true })
  assert.equal(emitted.length, 1)
  assert.deepEqual(gate.getReceipts(), emitted)
  assert.equal(receipt.version, '1')
  assert.equal(receipt.policyId, TEST_POLICY.policyId)
  assert.equal(receipt.decision, 'allow')
  assert.equal(receipt.reason, 'ALLOWED')
  assert.equal(receipt.action, 'plugin.infer')
  assert.equal(receipt.origin, 'plugin:openclaw')
  assert.equal(receipt.actorId, 'test-actor')
  assert.equal(receipt.agencyLevel, AGENCY_LEVEL.INFER)
  assert.equal(receipt.maxAgencyLevel, AGENCY_LEVEL.ACT)
  assert.equal(verifyActionReceipt(receipt), true)
  assert.equal(verifyActionReceipt({ ...receipt, decision: 'deny' }), false)
})

test('createActionGate fails closed when agencyLevel exceeds AgencyThreshold without invoking target', async () => {
  let invoked = false
  const emitted: ActionReceipt[] = []
  const gate = createActionGate(
    { ...TEST_POLICY, maxAgencyLevel: AGENCY_LEVEL.INFER },
    { onReceipt: (receipt) => emitted.push(receipt) }
  )

  await assert.rejects(
    () =>
      gate.execute(
        {
          action: 'plugin.act',
          origin: 'plugin:opencode',
          actorId: 'test-actor'
        },
        () => {
          invoked = true
          return 'should-not-run'
        }
      ),
    (err: unknown) => {
      assert.ok(err instanceof ActionGateDeniedError)
      assert.equal(err.code, 'ACTION_GATE_DENIED')
      assert.equal(err.reason, 'AGENCY_THRESHOLD_EXCEEDED')
      assert.equal(err.receipt.decision, 'deny')
      assert.equal(err.receipt.agencyLevel, AGENCY_LEVEL.ACT)
      assert.equal(err.receipt.maxAgencyLevel, AGENCY_LEVEL.INFER)
      assert.equal(verifyActionReceipt(err.receipt), true)
      return true
    }
  )

  assert.equal(invoked, false)
  assert.equal(emitted.length, 1)
  assert.equal(emitted[0]?.decision, 'deny')
  assert.equal(emitted[0]?.reason, 'AGENCY_THRESHOLD_EXCEEDED')
})

test('createActionGate fails closed on invalid context and unknown action', async () => {
  let invoked = false
  const gate = createActionGate(TEST_POLICY)

  await assert.rejects(
    () =>
      gate.execute(
        {
          action: 'plugin.observe',
          origin: '',
          actorId: '   '
        },
        () => {
          invoked = true
          return 'never'
        }
      ),
    (err: unknown) => {
      assert.ok(err instanceof ActionGateDeniedError)
      assert.equal(err.reason, 'INVALID_CONTEXT')
      assert.equal(verifyActionReceipt(err.receipt), true)
      return true
    }
  )

  await assert.rejects(
    () =>
      gate.execute(
        {
          action: 'plugin.unregistered',
          origin: 'plugin:openclaw',
          actorId: 'test-actor'
        },
        () => {
          invoked = true
          return 'never'
        }
      ),
    (err: unknown) => {
      assert.ok(err instanceof ActionGateDeniedError)
      assert.equal(err.reason, 'UNKNOWN_ACTION')
      assert.equal(verifyActionReceipt(err.receipt), true)
      return true
    }
  )

  assert.equal(invoked, false)
})

test('executeWithActionGate fails closed with GATE_ERROR when custom gate throws or forges a receipt', async () => {
  let invoked = false
  const emitted: ActionReceipt[] = []

  const throwingGate: ActionGateProtocol = {
    policy: TEST_POLICY,
    evaluate() {
      throw new Error('policy engine unavailable')
    },
    verifyReceipt: verifyActionReceipt
  }

  await assert.rejects(
    () =>
      executeWithActionGate(
        throwingGate,
        { action: 'plugin.observe', origin: 'plugin:openclaw', actorId: 'test-actor' },
        () => {
          invoked = true
          return 'never'
        },
        (receipt) => emitted.push(receipt)
      ),
    (err: unknown) => {
      assert.ok(err instanceof ActionGateDeniedError)
      assert.equal(err.reason, 'GATE_ERROR')
      assert.match(err.message, /FAIL_CLOSED/)
      assert.equal(verifyActionReceipt(err.receipt), true)
      return true
    }
  )

  const forgedGate: ActionGateProtocol = {
    policy: TEST_POLICY,
    evaluate() {
      return {
        allowed: true,
        reason: 'ALLOWED',
        receipt: {
          version: '1',
          receiptId: 'forged-1',
          issuedAt: new Date().toISOString(),
          policyId: TEST_POLICY.policyId,
          decision: 'allow',
          reason: 'ALLOWED',
          action: 'plugin.observe',
          origin: 'plugin:openclaw',
          actorId: 'test-actor',
          agencyLevel: 0,
          maxAgencyLevel: 2,
          contextDigest: '0'.repeat(64),
          receiptHash: 'f'.repeat(64)
        }
      }
    },
    verifyReceipt: verifyActionReceipt
  }

  await assert.rejects(
    () =>
      executeWithActionGate(
        forgedGate,
        { action: 'plugin.observe', origin: 'plugin:openclaw', actorId: 'test-actor' },
        () => {
          invoked = true
          return 'never'
        },
        (receipt) => emitted.push(receipt)
      ),
    (err: unknown) => {
      assert.ok(err instanceof ActionGateDeniedError)
      assert.equal(err.reason, 'GATE_ERROR')
      assert.equal(verifyActionReceipt(err.receipt), true)
      return true
    }
  )

  assert.equal(invoked, false)
  assert.equal(emitted.length, 2)
})

test('canonicalStringify is deterministic across object key orderings', () => {
  const a = canonicalStringify({ b: 2, a: { y: true, x: 'ok' } })
  const b = canonicalStringify({ a: { x: 'ok', y: true }, b: 2 })
  assert.equal(a, b)
})
