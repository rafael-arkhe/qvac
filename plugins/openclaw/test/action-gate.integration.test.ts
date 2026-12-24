import assert from 'node:assert/strict'
import { existsSync, mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'

import {
  ActionGateDeniedError,
  verifyActionReceipt,
  type ActionGateProtocol,
  type ActionReceipt
} from '@qvac/ai-sdk-provider/action-gate'

import { stopQvacServe } from '../src/local-service.ts'
import {
  DEFAULT_OPENCLAW_AGENCY_THRESHOLD_POLICY,
  createOpenClawActionGate,
  registerQvacProvider,
  verifyOpenClawActionReceipt,
  type QvacProviderRegistration
} from '../src/provider-config.ts'
import { fakeQvacSkip, makeFakeQvac } from './helpers/fake-qvac.ts'

function assertValidReceipt(receipt: ActionReceipt): void {
  assert.equal(receipt.version, '1')
  assert.equal(receipt.origin, 'plugin:openclaw')
  assert.ok(receipt.receiptId.length > 0)
  assert.equal(receipt.contextDigest.length, 64)
  assert.equal(receipt.receiptHash.length, 64)
  assert.equal(verifyActionReceipt(receipt), true)
  assert.equal(verifyOpenClawActionReceipt(receipt), true)
  assert.equal(verifyActionReceipt({ ...receipt, decision: 'deny' }), receipt.decision === 'deny')
}

test('openclaw plugin intercepts every provider edge call and emits one verified canonical receipt per invocation', async (t) => {
  if (fakeQvacSkip) {
    t.skip('fake-qvac helper requires POSIX')
    return
  }

  const dir = mkdtempSync(join(tmpdir(), 'qvac-openclaw-gate-'))
  const fake = makeFakeQvac()
  const receipts: ActionReceipt[] = []
  const gate = createOpenClawActionGate(DEFAULT_OPENCLAW_AGENCY_THRESHOLD_POLICY, {
    onReceipt: (receipt) => receipts.push(receipt)
  })

  try {
    let registered: Parameters<QvacProviderRegistration['registerProvider']>[0] | undefined
    const api: QvacProviderRegistration = {
      pluginConfig: {
        qvacCommand: fake.command,
        readyTimeoutMs: 5000
      },
      runtime: {
        state: {
          resolveStateDir: () => dir
        }
      },
      registerProvider(provider) {
        registered = provider
      }
    }

    registerQvacProvider(api, {}, gate)
    assert.ok(registered)

    const authMethod = registered.auth[0]
    assert.ok(authMethod)

    await authMethod.run({ config: {} })
    await authMethod.runNonInteractive({ config: {} })
    await registered.catalog.run()
    await registered.staticCatalog.run()
    const runtimeAuth = await registered.prepareRuntimeAuth({ config: {} })
    assert.match(runtimeAuth.baseUrl, /^http:\/\/127\.0\.0\.1:\d+\/v1$/)
    assertValidReceipt(runtimeAuth.actionReceipt)

    assert.deepEqual(
      receipts.map((r) => r.action),
      [
        'openclaw.auth.setup',
        'openclaw.auth.setupNonInteractive',
        'openclaw.catalog.list',
        'openclaw.catalog.staticList',
        'openclaw.prepareRuntimeAuth.tools'
      ]
    )
    for (const receipt of receipts) {
      assertValidReceipt(receipt)
      assert.equal(receipt.decision, 'allow')
      assert.equal(receipt.reason, 'ALLOWED')
    }
  } finally {
    stopQvacServe()
    fake.cleanup()
    rmSync(dir, { recursive: true, force: true })
  }
})

test('openclaw plugin fails closed when AgencyThreshold denies prepareRuntimeAuth without writing key or starting serve', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'qvac-openclaw-gate-deny-'))
  const receipts: ActionReceipt[] = []
  const gate = createOpenClawActionGate(
    {
      ...DEFAULT_OPENCLAW_AGENCY_THRESHOLD_POLICY,
      policyId: 'block-serve-start',
      maxAgencyLevel: 1
    },
    { onReceipt: (receipt) => receipts.push(receipt) }
  )

  try {
    let registered: Parameters<QvacProviderRegistration['registerProvider']>[0] | undefined
    registerQvacProvider(
      {
        pluginConfig: {
          qvacCommand: '/nonexistent/qvac-command-must-not-run',
          tools: true
        },
        runtime: {
          state: {
            resolveStateDir: () => dir
          }
        },
        registerProvider(provider) {
          registered = provider
        }
      },
      {},
      gate
    )
    assert.ok(registered)

    await assert.rejects(
      () => registered!.prepareRuntimeAuth({ config: {} }),
      (err: unknown) => {
        assert.ok(err instanceof ActionGateDeniedError)
        assert.equal(err.reason, 'AGENCY_THRESHOLD_EXCEEDED')
        assert.equal(err.policyId, 'block-serve-start')
        assertValidReceipt(err.receipt)
        return true
      }
    )

    // Key file must not have been materialized because execution stopped at the gate.
    assert.equal(existsSync(join(dir, 'plugins', 'qvac', 'api-key')), false)
    assert.equal(receipts.length, 1)
    assertValidReceipt(receipts[0]!)
    assert.equal(receipts[0]!.action, 'openclaw.prepareRuntimeAuth.tools')
    assert.equal(receipts[0]!.decision, 'deny')
    assert.equal(receipts[0]!.reason, 'AGENCY_THRESHOLD_EXCEEDED')
  } finally {
    stopQvacServe()
    rmSync(dir, { recursive: true, force: true })
  }
})

test('openclaw plugin fails closed with GATE_ERROR when custom ActionGate evaluator throws', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'qvac-openclaw-gate-err-'))
  const throwingGate: ActionGateProtocol = {
    policy: DEFAULT_OPENCLAW_AGENCY_THRESHOLD_POLICY,
    evaluate() {
      throw new Error('evaluator crashed')
    },
    verifyReceipt: verifyActionReceipt
  }

  try {
    let registered: Parameters<QvacProviderRegistration['registerProvider']>[0] | undefined
    registerQvacProvider(
      {
        runtime: {
          state: {
            resolveStateDir: () => dir
          }
        },
        registerProvider(provider) {
          registered = provider
        }
      },
      {},
      throwingGate
    )
    assert.ok(registered)
    const authMethod = registered.auth[0]
    assert.ok(authMethod)

    await assert.rejects(
      () => authMethod.run({ config: {} }),
      (err: unknown) => {
        assert.ok(err instanceof ActionGateDeniedError)
        assert.equal(err.reason, 'GATE_ERROR')
        assert.equal(err.receipt.decision, 'deny')
        assertValidReceipt(err.receipt)
        return true
      }
    )

    assert.equal(existsSync(join(dir, 'plugins', 'qvac', 'api-key')), false)
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})
