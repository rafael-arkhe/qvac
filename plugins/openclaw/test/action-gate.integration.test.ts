import assert from 'node:assert/strict'
import { existsSync, mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'

import {
  PluginActionGateDeniedError,
  computePluginActionReceiptHash,
  createPluginActionGate,
  type PluginActionReceipt
} from '@qvac/ai-sdk-provider/action-gate'

import { stopQvacServe } from '../src/local-service.ts'
import { registerQvacProvider, type QvacProviderRegistration } from '../src/provider-config.ts'
import { fakeQvacSkip, makeFakeQvac } from './helpers/fake-qvac.ts'

function assertValidReceipt(receipt: PluginActionReceipt): void {
  assert.equal(receipt.receiptVersion, '1')
  assert.equal(receipt.plugin, 'openclaw')
  assert.ok(receipt.receiptId.length > 0)
  assert.ok(receipt.inputHash.length === 64)
  const { receiptHash, ...body } = receipt
  assert.equal(receiptHash, computePluginActionReceiptHash(body))
}

test('openclaw plugin intercepts every provider edge call and emits one verified receipt per invocation', async (t) => {
  if (fakeQvacSkip) {
    t.skip('fake-qvac helper requires POSIX')
    return
  }

  const dir = mkdtempSync(join(tmpdir(), 'qvac-openclaw-gate-'))
  const fake = makeFakeQvac()
  const receipts: PluginActionReceipt[] = []
  const gate = createPluginActionGate({
    plugin: 'openclaw',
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

    assert.deepEqual(
      receipts.map((r) => r.action),
      [
        'auth.setup',
        'auth.setupNonInteractive',
        'catalog.list',
        'catalog.staticList',
        'runtime.prepareAuth'
      ]
    )
    for (const receipt of receipts) {
      assertValidReceipt(receipt)
      assert.equal(receipt.verdict, 'ALLOWED')
      assert.equal(receipt.outcome, 'ok')
      assert.ok(receipt.outputHash !== undefined && receipt.outputHash.length === 64)
    }
  } finally {
    stopQvacServe()
    fake.cleanup()
    rmSync(dir, { recursive: true, force: true })
  }
})

test('openclaw plugin fails closed when ActionGate denies runtime.prepareAuth without starting serve', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'qvac-openclaw-gate-deny-'))
  const receipts: PluginActionReceipt[] = []
  const gate = createPluginActionGate({
    plugin: 'openclaw',
    evaluate: (request) => {
      if (request.action === 'runtime.prepareAuth') {
        return {
          verdict: 'REJECTED_POLICY',
          policyId: 'block-serve-start',
          reason: 'policy forbids local serve startup'
        }
      }
      return { verdict: 'ALLOWED', policyId: 'allow-other' }
    },
    onReceipt: (receipt) => receipts.push(receipt)
  })

  try {
    let registered: Parameters<QvacProviderRegistration['registerProvider']>[0] | undefined
    registerQvacProvider(
      {
        pluginConfig: {
          qvacCommand: '/nonexistent/qvac-command-must-not-run'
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
        assert.ok(err instanceof PluginActionGateDeniedError)
        assert.equal(err.verdict, 'REJECTED_POLICY')
        assert.equal(err.policyId, 'block-serve-start')
        return true
      }
    )

    // Key file must not have been materialized because execution stopped at the gate.
    assert.equal(existsSync(join(dir, 'plugins', 'qvac', 'api-key')), false)
    assert.equal(receipts.length, 1)
    assertValidReceipt(receipts[0]!)
    assert.equal(receipts[0]!.action, 'runtime.prepareAuth')
    assert.equal(receipts[0]!.verdict, 'REJECTED_POLICY')
    assert.equal(receipts[0]!.outcome, 'blocked')
  } finally {
    stopQvacServe()
    rmSync(dir, { recursive: true, force: true })
  }
})

test('openclaw plugin fails closed with REJECTED_INDETERMINATE when evaluator throws', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'qvac-openclaw-gate-err-'))
  const receipts: PluginActionReceipt[] = []
  const gate = createPluginActionGate({
    plugin: 'openclaw',
    evaluate: () => {
      throw new Error('evaluator crashed')
    },
    onReceipt: (receipt) => receipts.push(receipt)
  })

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
      gate
    )
    assert.ok(registered)
    const authMethod = registered.auth[0]
    assert.ok(authMethod)

    await assert.rejects(
      () => authMethod.run({ config: {} }),
      (err: unknown) => {
        assert.ok(err instanceof PluginActionGateDeniedError)
        assert.equal(err.verdict, 'REJECTED_INDETERMINATE')
        return true
      }
    )

    assert.equal(existsSync(join(dir, 'plugins', 'qvac', 'api-key')), false)
    assert.equal(receipts.length, 1)
    assertValidReceipt(receipts[0]!)
    assert.equal(receipts[0]!.verdict, 'REJECTED_INDETERMINATE')
    assert.equal(receipts[0]!.outcome, 'blocked')
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})
