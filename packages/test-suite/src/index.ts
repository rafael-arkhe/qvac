// Type exports
export type { QvacTestConfig } from './types/config.js'
export type { Expectation } from './schemas/expectations.js'
export type { TestDefinition, Step, CollectMode, SkipInfo } from './types/test-definition.js'
export { zodStepOperations } from './types/test-definition.js'
export type { ExternalConsumerConfig } from './types/config.js'
export type { TestExecutor, TestResult } from './core/consumer-base.js'
export type { TestHandler, TestExecutorConfig } from './types/test-handler.js'
export type { TestDefinitions, ExtractTest, HandlerFn } from './core/base-executor.js'
export type {
  EpistemicStatus,
  AblationConditionKind,
  AblationTrialContext,
  AblationTrialMetrics,
  AblationHarnessExecutor,
  AblationExperimentConfig,
  ResolvedAblationExperimentConfig,
  AblationSeedSummary,
  AblationConditionResult,
  EmpiricalDeltas,
  PairedStatisticalSummary,
  ExperimentManifest
} from './types/ablation-experiment.js'

// Schema exports (for validation)
export {
  commitShaSchema,
  manifestSha256Schema,
  epistemicStatusSchema,
  ablationConditionKindSchema,
  ablationExperimentConfigSchema,
  ablationSeedSummarySchema,
  ablationConditionResultSchema,
  empiricalDeltasSchema,
  pairedStatisticalSummarySchema,
  experimentManifestSchema
} from './types/ablation-experiment.js'
export { expectationSchema } from './schemas/expectations.js'
export {
  ABLATION_MANIFEST_SCHEMA_VERSION,
  DEFAULT_MIN_SEEDS,
  commitSha40Schema,
  mechanismSuiteSchema,
  ablationHooksSchema,
  ablationRegimeResultSchema,
  ablationComparisonSchema,
  ablationVerdictSchema,
  ablationManifestSchema
} from './schemas/ablation-manifest.js'
export type {
  MechanismSuite,
  AblationHooks,
  RealExperimentTrialResult,
  RealExperimentExecutor,
  AblatableRunner,
  AblationRegimeResult,
  AblationComparison,
  AblationVerdict,
  AblationManifest,
  AblationManifestPayload
} from './schemas/ablation-manifest.js'
export { runAblation } from './cli/commands/ablation-run.js'
export type { AblationRunOptions, AblationCliOptions } from './cli/commands/ablation-run.js'
export { mqttConnectionSchema } from './schemas/mqtt-config.js'
export { testDefinitionSchema, stepSchema } from './types/test-definition.js'
export { qvacTestConfigSchema } from './types/config.js'
export {
  consumerRegistrationSchema,
  testRequestSchema,
  testPrepareSchema,
  testStartSchema,
  testReloadSchema,
  testResultSchema,
  heartbeatSchema,
  queueEmptySchema,
  batchCompleteSchema,
  testQueueItemSchema,
  registerAckSchema,
  testAssignmentSchema
} from './schemas/messages.js'
export type { QueueEmpty, RegisterAck, TestPrepare, TestQueueItem } from './schemas/messages.js'

// Helper function exports
export { defineTests } from './core/define-tests.js'
export { defineConfig } from './types/config.js'

// Core exports
export {
  resolveCommitSha,
  createSeededPrng,
  computeManifestDigest,
  computeAblationManifestSha256,
  computeEmpiricalDeltas,
  computePairedStatistics,
  runAblationSuite,
  runAblationSuiteSync,
  runAblationExperiment,
  validateExperimentManifest,
  runAblationManifest,
  validateAblationManifest
} from './core/ablation-harness.js'
export type {
  AblationManifestRunOptions,
  AblationSuiteOptions,
  AblationSyncRunnerOptions
} from './core/ablation-harness.js'
export {
  QVAC_MECHANISM_SUITES,
  createActionGateExperimentExecutor,
  createModelRegistryExperimentExecutor,
  createCautionWithoutStopExperimentExecutor,
  createQvacExperimentExecutor,
  createQvacHarnessExecutor
} from './core/qvac-experiments.js'
export { BatchOrchestrator } from './core/batch-orchestrator.js'
export { ConsumerBase } from './core/consumer-base.js'
export { StepInterpreter, StepIncompleteError } from './core/step-interpreter.js'
export type { StepBindings } from './core/step-interpreter.js'
export { BridgeExecutor } from './core/bridge-executor.js'
export type { BridgeExecutorOptions } from './core/bridge-executor.js'
export { createExecutor } from './core/test-executor.js'
export {
  startNodeMemoryPoller,
  startDesktopMemoryPoller,
  type NodeMemoryPollerHandle,
  type NodeMemoryPollerOptions,
  type DesktopMemoryPollerHandle,
  type DesktopMemoryPollerOptions
} from './core/node-memory-poller.js'

// Executor base classes (desktop-compatible)
export { BaseExecutor, SkipExecutor } from './core/base-executor.js'

// Utility exports
export { findConfig, loadConfig } from './utils/config-loader.js'
export { loadTests } from './utils/test-loader.js'
export { selectTests, selectRunTests } from './utils/test-selection.js'
export type {
  SelectionOptions,
  Selection,
  RunSelectionOptions,
  RunSelection
} from './utils/test-selection.js'
export { matchesPlatform, getPlatformSkipReason } from './utils/platform-match.js'
export { ValidationHelpers, chainExpectation } from './utils/validation-helpers.js'
export {
  createMqttClient,
  buildMqttOptions,
  buildMqttConnectionConfig,
  logMqttConnectionSecurity
} from './utils/mqtt-connection.js'
export type { MqttConnectionConfig, CreateMqttClientOptions } from './utils/mqtt-connection.js'
