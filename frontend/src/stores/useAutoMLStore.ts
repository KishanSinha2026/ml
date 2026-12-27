import { create } from 'zustand';
import { api, API_BASE, type BackendCapabilities, type BackendHealth, type RealTrainResponse, type ClassificationCandidate } from '../services/apiClient';
import { DEFAULT_ALGORITHMS_BY_CATEGORY, getDefaultMetricForCategory, getSupportedMetricOrDefault } from '../services/capabilityCatalog';
import { inferSchemaFromRows } from '../utils/stats';
import type {
  AIRecommendation,
  AlgorithmId,
  ColumnPrepConfig,
  ColumnRole,
  ComputeProfileId,
  ConnectionRecord,
  DatasetRow,
  DeploymentRecord,
  EngineeredFeature,
  FeatureEngineeringSettings,
  GlobalPreprocessingSettings,
  ImbalanceMethod,
  JoinSpec,
  MLCategory,
  McpToolTrace,
  ModelCandidateResult,
  MonitoringAlert,
  OptimizationMetricId,
  PreparationMode,
  ProblemParadigm,
  RegisteredModelRecord,
  SchemaGroup,
  SimpleRole,
  SplitStrategy,
  TrainingRunSnapshot,
  WorkflowStageId,
  WorkspaceId,
} from '../types/automl';

export function getSupportedAlgorithmsForCategory(
  category: MLCategory,
  capabilities: BackendCapabilities | null | undefined,
  health: BackendHealth | null | undefined
): string[] {
  if (capabilities?.algorithms?.length) {
    const matched = capabilities.algorithms
      .filter((a) => a.available && a.problem_types.includes(category))
      .map((a) => a.id);
    if (matched.length > 0) return matched;
  }
  if (category === 'classification') return health?.supported_classifiers ?? [];
  if (category === 'regression') return health?.supported_algorithms ?? [];
  return [];
}

export type DataIntelligenceTab = 'eda' | 'correlation' | 'preprocessing' | 'feature-engineering';
export type ModelInspectTab = 'performance' | 'health' | 'explainability' | 'diagnostics' | 'improvement' | 'run-details';
export type ConfigSource = 'mcp' | 'manual' | 'default';

export interface ConfigFieldMeta<T = unknown> {
  value: T;
  source: ConfigSource;
  reason: string;
  contextFingerprint: string;
}

export interface McpCacheEntry {
  result: Record<string, unknown>;
  mode: string;
  latencyMs: number;
  summary: string;
  tool: string;
  fingerprint: string;
  cachedAt: number;
}

export const DISTANCE_OR_LINEAR_ALGORITHMS = new Set([
  'linear_regression', 'ridge', 'lasso', 'elastic_net', 'sgd_regressor',
  'logistic_regression', 'knn', 'svm',
  'kmeans', 'minibatch_kmeans', 'gmm', 'dbscan', 'agglomerative',
  'one_class_svm', 'lof', 'ridge_lag',
]);

export interface AutoMLStore {
  backendConnected: boolean;
  backendHealth: BackendHealth | null;
  backendCapabilities: BackendCapabilities | null;
  apiError: string | null;

  organization: string;
  projectName: string;
  activeWorkspace: WorkspaceId;
  activeStage: WorkflowStageId;
  dataIntelTab: DataIntelligenceTab;
  modelInspectTab: ModelInspectTab;
  workflowStatus: 'Draft' | 'Configuring' | 'Training' | 'Evaluated' | 'Champion Selected' | 'Deployed';
  draftSavedAt: string | null;
  aiDrawerOpen: boolean;

  connections: ConnectionRecord[];
  selectedConnectionId: string;
  discoveredSchemas: SchemaGroup[];

  selectedSchema: string;
  selectedTable: string;
  uploadedSnapshot?: { id: string; connection: string; schema: string; table: string };
  addedTables: string[];
  selectedDatasetColumns: string[];
  joins: JoinSpec[];
  rowFilterSql: string;
  customSqlMode: boolean;
  customSqlText: string;
  samplingStrategy: 'none' | 'random' | 'stratified' | 'head';
  sampleSize: number;
  datasetName: string;
  datasetDescription: string;
  datasetVersion: string;

  datasetRows: DatasetRow[];
  dataSeed: number;
  dataNoiseStd: number;
  dataMissingRate: number;
  dataOutlierRate: number;
  shuffleRows: boolean;

  regPreset: 'none' | 'moderate' | 'strong' | 'custom';
  regL1Alpha: number;
  regL2Lambda: number;
  elasticL1Ratio: number;
  treeMaxDepth: number;
  treeMinSamplesLeaf: number;
  treeSubsample: number;
  treeColsampleByTree: number;
  treeCcpAlpha: number;
  shuffleSplit: boolean;

  modelName: string;
  modelDescription: string;
  owner: string;
  businessDomain: string;
  department: string;
  visibility: 'Private' | 'Project' | 'Org';
  tags: string[];
  paradigm: ProblemParadigm;
  mlCategory: MLCategory;
  categoryLockedFromGeneric: boolean;
  targetColumn: string;
  entityIdColumn: string;
  timeColumn: string;
  itemColumn: string;
  columnRoles: Record<string, ColumnRole>;
  excludedColumns: string[];
  justifiedLeakageCols: string[];

  prepMode: PreparationMode;
  globalPrep: GlobalPreprocessingSettings;
  featureEng: FeatureEngineeringSettings;
  corrMethod: 'pearson' | 'spearman' | 'kendall' | 'cramers_v' | 'point_biserial' | 'mutual_info';
  corrThreshold: number;
  vifThreshold: number;
  showPositiveCorr: boolean;
  showNegativeCorr: boolean;
  prepConfigs: Record<string, ColumnPrepConfig>;
  removeDuplicates: boolean;
  imbalanceMethod: ImbalanceMethod;
  featureSelectionMethod: string;
  selectionK?: number;
  selectionThreshold?: number;
  fittedFeatures?: RealTrainResponse['preprocessing_summary'];
  mcpPrepAppliedKey: string | null;
  mcpPrepStatus: {
    key: string;
    mode: string;
    message: string;
    autoExcluded: string[];
    warnings: string[];
  } | null;
  mcpStepAppliedKeys: Partial<Record<number, string>>;
  mcpStepStatuses: Partial<Record<number, {
    key: string;
    tool: string;
    mode: string;
    latencyMs: number;
    summary: string;
    reasons: string[];
    warnings: string[];
  }>>;
  mcpRecommendedCandidate: {
    jobId: string;
    runId: string;
    name: string;
    metric: string;
    value: number;
    reason?: string;
  } | null;
  mcpAutoMode: boolean;
  configProvenance: Record<string, ConfigFieldMeta>;
  mcpRecommendationCache: Record<string, McpCacheEntry>;
  mcpGovernanceStatus: {
    modelId: string;
    modelName: string;
    version: string;
    eligible: boolean;
    reasons: string[];
    checks?: Record<string, boolean>;
  } | null;
  classificationRun?: { id: string; models: ClassificationCandidate[] };
  categoryRunResult?: { category: string; data: unknown } | null;
  featureSelectionPreset: 'max_perf' | 'balanced' | 'explainability' | 'minimal';
  pcaEnabled: boolean;
  pcaComponents: number;
  engineeredFeatures: EngineeredFeature[];

  trainingMode: 'quick' | 'guided' | 'advanced';
  selectedAlgorithms: AlgorithmId[];
  algoParams: Record<string, Record<string, number | string | boolean>>;
  splitStrategy: SplitStrategy;
  trainPct: number;
  valPct: number;
  testPct: number;
  cvFolds: number;
  optunaEnabled: boolean;
  optunaTrials: number;
  optimizationMetric: OptimizationMetricId;
  randomSeed: number;
  earlyStopping: boolean;
  timeoutSec: number;
  batchEnabled: boolean;
  batchSize: number;
  maxBatches: number;
  computeProfile: ComputeProfileId;
  customCpus: number;
  customMemoryGb: number;

  // Real async training job tracking
  isTraining: boolean;
  activeJobId: string | null;
  activeJobStage: string;
  activeJobProgress: number;
  activeJobStatus: 'idle' | 'queued' | 'running' | 'cancelling' | 'completed' | 'cancelled' | 'failed' | 'timed_out' | 'interrupted';
  trainingRunComplete: boolean;
  trainingElapsedMs: number;
  trainingLogs: string[];
  lastTrainError: string | null;

  leaderboardModels: ModelCandidateResult[];
  selectedModelId: string;
  rankingMetric: 'r2' | 'rmse' | 'mae' | 'cvMean';
  championPriority: 'performance' | 'balanced' | 'explainability' | 'latency' | 'low_resource';
  healthGapThreshold: number;
  healthLowScoreThreshold: number;
  biasVarianceIterations: number;
  decisionThreshold: number;
  championModelId: string | null;
  championFinalized: boolean;
  holdoutStatus: 'locked' | 'evaluating' | 'completed' | 'completed_pending_mlflow_sync' | 'failed';
  holdoutError: string;
  holdoutFingerprint: string;
  holdoutConsumed: boolean;
  finalTestEvaluated: boolean;
  finalTestMetrics: Record<string, unknown> & {
    n_rows?: number;
    note?: string;
    holdout_fingerprint?: string;
    mlflow_logged?: boolean;
    mlflow_sync_status?: string;
    mlflow_sync_error?: string;
    idempotent_replay?: boolean;
  } | null;

  recommendations: AIRecommendation[];
  mcpTraces: McpToolTrace[];
  stepLogs: Array<{ id: string; ts: string; stage: string; level: string; message: string }>;
  addStepLogs: (entries: Array<{ ts?: string; stage: string; level?: string; message: string }>) => void;
  clearStepLogs: (stage?: string) => void;
  setCategoryLockedFromGeneric: (locked: boolean) => void;
  experimentRuns: TrainingRunSnapshot[];
  registeredModels: RegisteredModelRecord[];
  deployments: DeploymentRecord[];
  alerts: MonitoringAlert[];
  psiThreshold: number;
  monitoringFrequency: 'Manual' | 'Hourly' | 'Daily' | 'Weekly';

  // Core backend sync actions
  connectBackend: () => Promise<void>;
  refreshConnections: () => Promise<void>;
  refreshExperiments: () => Promise<void>;
  refreshModels: () => Promise<void>;
  refreshDeployments: () => Promise<void>;
  refreshMonitoring: () => Promise<void>;
  refreshRecommendations: () => Promise<void>;
  refreshMcpTraces: () => Promise<void>;
  startJobPolling: (jobId: string) => void;
  executeRealTraining: (label?: string) => Promise<void>;
  cancelActiveTraining: () => Promise<void>;
  restoreDraft: () => boolean;
  applyUploadedDataset: (payload: {
    snapshot_id?: string;
    connection_id: string;
    schema_name: string;
    table_name: string;
    columns: string[];
    numeric_columns: string[];
    categorical_columns: string[];
    suggested_target: string;
    rows: DatasetRow[];
    filename: string;
  }) => Promise<void>;

  // Navigation & meta
  setOrganization: (org: string) => void;
  setProjectName: (name: string) => void;
  setWorkspaceAndStage: (ws: WorkspaceId, stage: WorkflowStageId) => void;
  setDataIntelTab: (tab: DataIntelligenceTab) => void;
  setModelInspectTab: (tab: ModelInspectTab) => void;
  setAiDrawerOpen: (open: boolean) => void;
  saveDraft: () => void;

  selectConnection: (id: string) => void;
  setSelectedSchema: (schema: string) => void;
  setSelectedTable: (table: string) => void;
  toggleAddedTable: (fullTable: string) => void;
  toggleDatasetColumn: (col: string) => void;
  addJoin: (join: JoinSpec) => void;
  removeJoin: (id: string) => void;
  setDatasetMeta: (patch: Partial<Pick<AutoMLStore, 'datasetName' | 'datasetDescription' | 'rowFilterSql' | 'customSqlMode' | 'customSqlText' | 'samplingStrategy' | 'sampleSize' | 'datasetVersion'>>) => void;
  setRegularization: (patch: Partial<Pick<AutoMLStore, 'regPreset' | 'regL1Alpha' | 'regL2Lambda' | 'elasticL1Ratio' | 'treeMaxDepth' | 'treeMinSamplesLeaf' | 'treeSubsample' | 'treeColsampleByTree' | 'treeCcpAlpha' | 'shuffleSplit'>>) => void;
  applyRegularizationPreset: (preset: 'none' | 'moderate' | 'strong') => void;

  setModelMeta: (patch: Partial<Pick<AutoMLStore, 'modelName' | 'modelDescription' | 'owner' | 'businessDomain' | 'department' | 'visibility' | 'tags' | 'entityIdColumn' | 'timeColumn' | 'itemColumn'>>) => void;
  setParadigm: (p: ProblemParadigm) => void;
  setMLCategory: (c: MLCategory) => void;
  setTargetColumn: (col: string) => void;
  setColumnRole: (col: string, role: ColumnRole) => void;
  setSimpleColumnRole: (col: string, simple: SimpleRole) => void;
  selectAllFeatures: () => void;
  toggleJustifyLeakage: (col: string) => void;

  setPrepMode: (mode: PreparationMode) => void;
  setGlobalPrep: (patch: Partial<GlobalPreprocessingSettings>) => void;
  setFeatureEng: (patch: Partial<FeatureEngineeringSettings>) => void;
  setCorrSettings: (patch: Partial<Pick<AutoMLStore, 'corrMethod' | 'corrThreshold' | 'vifThreshold' | 'showPositiveCorr' | 'showNegativeCorr'>>) => void;
  updateColumnPrep: (col: string, patch: Partial<ColumnPrepConfig>) => void;
  applyAllPrepRecommendations: () => void;
  resetPrepConfigs: () => void;
  setRemoveDuplicates: (v: boolean) => void;
  setImbalanceMethod: (m: ImbalanceMethod) => void;
  setFeatureSettings: (patch: Partial<Pick<AutoMLStore, 'featureSelectionMethod' | 'featureSelectionPreset' | 'pcaEnabled' | 'pcaComponents' | 'selectionK' | 'selectionThreshold'>>) => void;
  applyMcpPreprocessingConfig: (result: Record<string, unknown>, contextKey?: string, mode?: string) => void;
  setMcpAutoMode: (enabled: boolean) => void;
  recordConfigProvenance: (field: string, value: unknown, source: ConfigSource, reason?: string, fingerprint?: string) => void;
  cacheMcpResult: (cacheKey: string, entry: McpCacheEntry) => void;
  clearManualProvenance: (fields?: string[]) => void;
  applyMcpConfiguration: (
    step: WorkflowStageId,
    mlCategory: MLCategory,
    result: Record<string, unknown>,
    contextKey: string,
    mode?: string,
    latencyMs?: number,
    summary?: string,
    tool?: string,
    options?: { force?: boolean },
  ) => void;
  toggleEngineeredFeature: (id: string) => void;
  addEngineeredFeature: (feat: EngineeredFeature) => void;

  setTrainingSettings: (patch: Partial<Pick<AutoMLStore, 'trainingMode' | 'splitStrategy' | 'trainPct' | 'valPct' | 'testPct' | 'cvFolds' | 'optunaEnabled' | 'optunaTrials' | 'optimizationMetric' | 'randomSeed' | 'earlyStopping' | 'timeoutSec' | 'batchEnabled' | 'batchSize' | 'maxBatches' | 'computeProfile' | 'customCpus' | 'customMemoryGb'>>) => void;
  toggleAlgorithm: (id: AlgorithmId) => void;
  updateAlgoParam: (id: AlgorithmId, param: string, value: number | string | boolean) => void;
  actOnRecommendation: (id: string, action: 'accepted' | 'modified' | 'ignored') => void;

  setSelectedModelId: (id: string) => void;
  setRankingMetric: (m: AutoMLStore['rankingMetric']) => void;
  setChampionPriority: (p: AutoMLStore['championPriority']) => void;
  setHealthThresholds: (gap: number, low: number) => void;
  setBiasVarianceIterations: (n: number) => void;
  setDecisionThreshold: (t: number) => void;
  nominateChampion: (id: string, jobId?: string) => Promise<void>;
  finalizeChampion: (jobId?: string) => Promise<void>;
  refreshChampionState: (jobId?: string) => Promise<void>;
  rejectCandidate: (id: string) => void;
  runFinalTestEvaluation: (jobId?: string) => Promise<void>;
}

const DRAFT_KEY = 'provai.automl.draft.v1';
const ACTIVE_JOB_KEY = 'provai.automl.activeJobId';

const DEFAULT_PREP_CONFIGS: Record<string, ColumnPrepConfig> = {};
const DEFAULT_ROLES: Record<string, ColumnRole> = {};

const resetEvaluationContext = () => ({
  leaderboardModels: [] as ModelCandidateResult[],
  classificationRun: undefined,
  categoryRunResult: null,
  selectedModelId: '',
  championModelId: null,
  championFinalized: false,
  holdoutConsumed: false,
  holdoutStatus: 'locked' as const,
  holdoutError: '',
  holdoutFingerprint: '',
  finalTestEvaluated: false,
  finalTestMetrics: null,
  trainingRunComplete: false,
  activeJobId: null,
  activeJobStage: 'Idle',
  activeJobProgress: 0,
  activeJobStatus: 'idle' as const,
  lastTrainError: null,
  workflowStatus: 'Draft' as const,
  mcpRecommendedCandidate: null,
  mcpGovernanceStatus: null,
});

const resetDatasetContext = () => ({
  datasetRows: [] as DatasetRow[],
  selectedDatasetColumns: [] as string[],
  targetColumn: '',
  excludedColumns: [] as string[],
  columnRoles: {} as Record<string, ColumnRole>,
  prepConfigs: {} as Record<string, ColumnPrepConfig>,
  engineeredFeatures: [] as EngineeredFeature[],
  justifiedLeakageCols: [] as string[],
  uploadedSnapshot: undefined,
  fittedFeatures: undefined,
  mcpPrepAppliedKey: null,
  mcpPrepStatus: null,
  mcpStepAppliedKeys: {},
  mcpStepStatuses: {},
  mcpRecommendationCache: {},
  configProvenance: {},
  ...resetEvaluationContext(),
});

export function buildFeatureConfig(s: Pick<AutoMLStore, 'featureEng' | 'engineeredFeatures' | 'featureSelectionMethod' | 'selectionK' | 'selectionThreshold' | 'pcaEnabled' | 'pcaComponents' | 'corrThreshold'>) {
  return {
    ...s.featureEng,
    derived: s.engineeredFeatures,
    selection: s.featureSelectionMethod,
    k: s.selectionK,
    threshold: s.selectionThreshold ?? 0,
    pcaEnabled: s.pcaEnabled,
    pcaComponents: s.pcaComponents,
    corrThreshold: s.corrThreshold,
  };
}

export function buildDatasetConfig(
  s: Pick<AutoMLStore, 'selectedConnectionId' | 'selectedSchema' | 'selectedTable' | 'selectedDatasetColumns' | 'excludedColumns' | 'rowFilterSql' | 'customSqlMode' | 'customSqlText' | 'samplingStrategy' | 'sampleSize' | 'randomSeed'>,
  snapId?: string,
) {
  return {
    connection_id: s.selectedConnectionId,
    schema_name: s.selectedSchema,
    table_name: s.selectedTable,
    snapshot_id: snapId,
    selected_columns: s.selectedDatasetColumns,
    excluded_columns: s.excludedColumns,
    row_filter_sql: s.rowFilterSql,
    custom_sql: s.customSqlMode ? s.customSqlText : '',
    sampling_strategy: s.samplingStrategy,
    sample_size: s.samplingStrategy !== 'none' ? s.sampleSize : 0,
    random_seed: s.randomSeed,
  };
}

export function buildConfigFingerprint(
  s: Pick<AutoMLStore, 'uploadedSnapshot' | 'selectedConnectionId' | 'selectedSchema' | 'selectedTable' | 'mlCategory' | 'targetColumn' | 'selectedDatasetColumns' | 'excludedColumns' | 'globalPrep' | 'featureEng' | 'selectedAlgorithms' | 'rowFilterSql' | 'customSqlMode' | 'samplingStrategy'>,
): string {
  const snap = getActiveSnapshotId(s) || '';
  return JSON.stringify({
    snap,
    cat: s.mlCategory,
    target: s.targetColumn,
    cols: [...s.selectedDatasetColumns].sort(),
    excl: [...s.excludedColumns].sort(),
    gp: s.globalPrep,
    fe: s.featureEng,
    algos: [...s.selectedAlgorithms].sort(),
  });
}

function getActiveSnapshotId(s: Pick<AutoMLStore, 'uploadedSnapshot' | 'selectedConnectionId' | 'selectedSchema' | 'selectedTable' | 'rowFilterSql' | 'customSqlMode' | 'samplingStrategy'>): string | undefined {
  const snap = s.uploadedSnapshot;
  if (
    snap &&
    snap.connection === s.selectedConnectionId &&
    snap.schema === s.selectedSchema &&
    snap.table === s.selectedTable &&
    !s.rowFilterSql.trim() &&
    !s.customSqlMode &&
    s.samplingStrategy === 'none'
  ) {
    return snap.id;
  }
  return undefined;
}

let pollTimer: number | null = null;
let activePollGeneration = 0;
let onlineReconnectHandler: (() => void) | null = null;
let _isApplyingMcp = false;

function stopJobPolling() {
  activePollGeneration += 1;
  if (pollTimer !== null) {
    window.clearTimeout(pollTimer);
    pollTimer = null;
  }
  if (onlineReconnectHandler !== null) {
    window.removeEventListener('online', onlineReconnectHandler);
    onlineReconnectHandler = null;
  }
}

function persistActiveJobId(jobId: string | null) {
  try {
    if (jobId) sessionStorage.setItem(ACTIVE_JOB_KEY, jobId);
    else sessionStorage.removeItem(ACTIVE_JOB_KEY);
  } catch {
    // ignore storage errors
  }
}

export const useAutoMLStore = create<AutoMLStore>((set, get) => ({
  backendConnected: false,
  backendHealth: null,
  backendCapabilities: null,
  apiError: null,

  organization: 'Default Organization',
  projectName: 'AutoML Workspace',
  activeWorkspace: 'data-setup',
  activeStage: 1,
  dataIntelTab: 'eda',
  modelInspectTab: 'health',
  workflowStatus: 'Draft',
  draftSavedAt: null,
  aiDrawerOpen: false,

  // ZERO mock runtime records or hardcoded datasets — populated strictly from live backend APIs
  connections: [],
  selectedConnectionId: '',
  discoveredSchemas: [],

  selectedSchema: 'main',
  selectedTable: '',
  addedTables: [],
  selectedDatasetColumns: [],
  joins: [],
  rowFilterSql: '',
  customSqlMode: false,
  customSqlText: '',
  samplingStrategy: 'none',
  sampleSize: 0,
  datasetName: '',
  datasetDescription: '',
  datasetVersion: 'v1.0',

  datasetRows: [],
  dataSeed: 20261225,
  dataNoiseStd: 5.5,
  dataMissingRate: 0.025,
  dataOutlierRate: 0.018,
  shuffleRows: false,

  regPreset: 'moderate',
  regL1Alpha: 0.0,
  regL2Lambda: 3.0,
  elasticL1Ratio: 0.5,
  treeMaxDepth: 6,
  treeMinSamplesLeaf: 5,
  treeSubsample: 0.85,
  treeColsampleByTree: 0.85,
  treeCcpAlpha: 0.0,
  shuffleSplit: true,

  modelName: 'Untitled Experiment',
  modelDescription: '',
  owner: '',
  businessDomain: 'General',
  department: 'Analytics',
  visibility: 'Project',
  tags: [],
  paradigm: 'supervised',
  mlCategory: 'regression',
  targetColumn: '',
  entityIdColumn: '',
  timeColumn: '',
  itemColumn: '',
  columnRoles: DEFAULT_ROLES,
  excludedColumns: [],
  justifiedLeakageCols: [],

  prepMode: 'hybrid',
  globalPrep: {
    numericImputation: 'median',
    categoricalImputation: 'mode',
    categoricalEncoding: 'onehot',
    scaling: 'standard',
    outlierHandling: 'cap',
  },
  featureEng: {
    numericalTransformsEnabled: false,
    numericalTransformsMethod: 'none',
    featureInteractionsEnabled: false,
    featureInteractionsMethod: 'none',
    dateExtractionEnabled: false,
    dateExtractionMethod: 'none',
    featureSelectionEnabled: false,
    featureSelectionMethod: 'none',
    domainDerivedEnabled: false,
    domainDerivedMethod: 'none',
  },
  corrMethod: 'pearson',
  corrThreshold: 0.85,
  vifThreshold: 5,
  showPositiveCorr: true,
  showNegativeCorr: true,
  prepConfigs: DEFAULT_PREP_CONFIGS,
  removeDuplicates: true,
  imbalanceMethod: 'none',
  mcpPrepAppliedKey: null,
  mcpPrepStatus: null,
  mcpStepAppliedKeys: {},
  mcpStepStatuses: {},
  mcpAutoMode: true,
  configProvenance: {},
  mcpRecommendationCache: {},
  mcpRecommendedCandidate: null,
  mcpGovernanceStatus: null,
  featureSelectionMethod: 'manual',
  featureSelectionPreset: 'balanced',
  pcaEnabled: false,
  pcaComponents: 5,
  engineeredFeatures: [],

  trainingMode: 'guided',
  selectedAlgorithms: ['gradient_boosting', 'decision_tree', 'ridge', 'random_forest'],
  algoParams: {},
  splitStrategy: 'kfold',
  trainPct: 70,
  valPct: 15,
  testPct: 15,
  cvFolds: 5,
  optunaEnabled: false,
  optunaTrials: 20,
  optimizationMetric: 'r2',
  randomSeed: 42,
  earlyStopping: false,
  timeoutSec: 300,
  batchEnabled: true,
  batchSize: 5000,
  maxBatches: 5,
  computeProfile: 'small',
  customCpus: 2,
  customMemoryGb: 4,

  isTraining: false,
  activeJobId: null,
  activeJobStage: 'Idle',
  activeJobProgress: 0,
  activeJobStatus: 'idle',
  trainingRunComplete: false,
  trainingElapsedMs: 0,
  trainingLogs: [],
  lastTrainError: null,

  leaderboardModels: [],
  selectedModelId: '',
  rankingMetric: 'r2',
  championPriority: 'balanced',
  healthGapThreshold: 0.15,
  healthLowScoreThreshold: 0.25,
  biasVarianceIterations: 8,
  decisionThreshold: 0.5,
  championModelId: null,
  championFinalized: false,
  holdoutStatus: 'locked',
  holdoutError: '',
  holdoutFingerprint: '',
  holdoutConsumed: false,
  finalTestEvaluated: false,
  finalTestMetrics: null,

  recommendations: [],
  mcpTraces: [],
  stepLogs: [],
  categoryLockedFromGeneric: false,
  experimentRuns: [],
  registeredModels: [],
  deployments: [],
  alerts: [],
  psiThreshold: 0.2,
  monitoringFrequency: 'Daily',

  connectBackend: async () => {
    try {
      const [health, capsRes] = await Promise.all([
        api.health(),
        api.getCapabilities().catch(() => null),
      ]);
      set((s) => {
        const pool = getSupportedAlgorithmsForCategory(s.mlCategory, capsRes, health);
        const filtered = pool.length ? s.selectedAlgorithms.filter((a) => pool.includes(a)) : s.selectedAlgorithms;
        const defaults = (DEFAULT_ALGORITHMS_BY_CATEGORY[s.mlCategory] || []) as AlgorithmId[];
        const fallback = pool.length ? defaults.filter((a) => pool.includes(a)) : defaults;
        return {
          backendConnected: true,
          backendHealth: health,
          backendCapabilities: capsRes,
          apiError: null,
          selectedAlgorithms: pool.length && filtered.length === 0
            ? (fallback.length ? fallback : (pool.slice(0, 3) as AlgorithmId[]))
            : filtered,
          optimizationMetric: getSupportedMetricOrDefault(s.mlCategory, s.optimizationMetric, Boolean(s.targetColumn)),
        };
      });
    } catch (err) {
      set({
        backendConnected: false,
        backendHealth: null,
        backendCapabilities: null,
        apiError: `Backend unreachable at ${API_BASE} (${err instanceof Error ? err.message : String(err)})`,
      });
      return;
    }

    // Load each domain independently so a dataset issue never flags the server offline
    await Promise.allSettled([
      get().refreshConnections(),
      get().refreshExperiments(),
      get().refreshModels(),
      get().refreshDeployments(),
      get().refreshMonitoring(),
      get().refreshMcpTraces(),
    ]);

    // Resume polling if an active job was persisted prior to page refresh
    try {
      const savedJobId = sessionStorage.getItem(ACTIVE_JOB_KEY);
      if (savedJobId && !get().isTraining) {
        const st = await api.pollTraining(savedJobId);
        if (st.status === 'running' || st.status === 'queued' || st.status === 'cancelling') {
          set({ activeJobId: savedJobId, isTraining: true, activeJobStatus: st.status, activeJobStage: st.stage, activeJobProgress: st.progress, trainingLogs: st.logs, workflowStatus: 'Training' });
          get().startJobPolling(savedJobId);
        } else {
          persistActiveJobId(null);
        }
      }
    } catch {
      persistActiveJobId(null);
    }
  },

  refreshConnections: async () => {
    try {
      const res = await api.listConnections();
      set((s) => ({
        connections: res.connections,
        selectedConnectionId:
          res.connections.some((c) => c.id === s.selectedConnectionId)
            ? s.selectedConnectionId
            : res.connections[0]?.id || '',
      }));
    } catch (err) {
      set({ apiError: err instanceof Error ? err.message : String(err) });
    }
  },

  refreshExperiments: async () => {
    try {
      const res = await api.listExperiments();
      const current = get();
      const allMapped: TrainingRunSnapshot[] = res.runs.map((r) => ({
        id: r.id,
        label: r.label,
        createdAt: r.createdAt,
        experimentId: r.experimentId,
        parentRunId: r.parentRunId,
        connectionId: r.connectionId,
        schemaName: r.schemaName,
        tableName: r.tableName,
        snapshotId: r.snapshotId,
        problemType: r.problemType,
        targetColumn: r.targetColumn,
        timeColumn: r.timeColumn,
        userColumn: r.userColumn,
        itemColumn: r.itemColumn,
        optimizationMetric: r.optimizationMetric,
        holdoutStatus: r.holdoutStatus,
        datasetVersion: r.datasetVersion,
        featureCount: r.featureCount,
        excludedFeatures: r.excludedFeatures,
        validationStrategy: (r.validationStrategy || get().splitStrategy) as SplitStrategy,
        durationMs: r.durationMs,
        bestModel: r.bestModel,
        bestMetricName: r.bestMetricName,
        bestR2: r.bestR2,
        bestRmse: r.bestRmse,
        bestMae: r.bestMae,
        baselineR2:
          r.problemType === 'regression'
            ? (r.models as ModelCandidateResult[]).find((m) => m.isBaseline)?.r2 ?? null
            : null,
        generalizationGap: r.generalizationGap,
        cvStd: r.cvStd,
        hyperparameterNotes: `${r.engine} · ${r.hyperparameterNotes} · MLflow=${r.mlflowEnabled}`,
        isDemoReference: false,
        models: r.problemType === 'regression' ? (r.models as ModelCandidateResult[]) : [],
      }));

      // Context-aware run matching across all 6 categories (never treating non-classification as regression!)
      const activeSnap = getActiveSnapshotId(current);
      const matchingRuns = res.runs.filter((run) => {
        if (run.problemType !== current.mlCategory) return false;
        if (current.selectedConnectionId && run.connectionId && run.connectionId !== current.selectedConnectionId) return false;
        if (current.selectedSchema && run.schemaName && run.schemaName !== current.selectedSchema) return false;
        if (current.selectedTable && run.tableName !== current.selectedTable) return false;
        if (['regression', 'classification'].includes(current.mlCategory)) {
          return run.targetColumn === current.targetColumn;
        }
        if (current.mlCategory === 'forecasting') {
          return run.targetColumn === current.targetColumn && (!current.timeColumn || !run.timeColumn || run.timeColumn === current.timeColumn);
        }
        if (current.mlCategory === 'recommendation') {
          return (!current.entityIdColumn || !run.userColumn || run.userColumn === current.entityIdColumn) &&
                 (!current.itemColumn || !run.itemColumn || run.itemColumn === current.itemColumn);
        }
        return true;
      });

      const activeRun = current.activeJobId ? matchingRuns.find((r) => r.id === current.activeJobId) : undefined;
      const snapRun = activeSnap ? matchingRuns.find((r) => r.snapshotId === activeSnap) : undefined;
      // Never restore results from an unrelated snapshot when activeSnap is set!
      const selectedRun = activeSnap
        ? matchingRuns.find((r) => r.snapshotId === activeSnap && r.id === current.activeJobId) || snapRun
        : activeRun || matchingRuns[0];

      const clearedChampion = !selectedRun
        ? {
            championModelId: null,
            championFinalized: false,
            holdoutConsumed: false,
            holdoutStatus: 'locked' as const,
            holdoutError: '',
            holdoutFingerprint: '',
            holdoutEvaluatedAt: null,
            finalTestEvaluated: false,
            finalTestMetrics: null,
          }
        : {};

      switch (current.mlCategory) {
        case 'regression': {
          const models = (selectedRun?.models as ModelCandidateResult[] | undefined) ?? [];
          set((s) => ({
            experimentRuns: allMapped,
            leaderboardModels: models,
            classificationRun: undefined,
            categoryRunResult: null,
            selectedModelId: selectedRun && models.some((m) => m.id === s.selectedModelId) ? s.selectedModelId : models[0]?.id ?? '',
            trainingElapsedMs: selectedRun?.durationMs ?? 0,
            trainingRunComplete: Boolean(selectedRun),
            workflowStatus: selectedRun ? 'Evaluated' : s.isTraining ? 'Training' : 'Draft',
            ...clearedChampion,
          }));
          if (selectedRun?.id) await get().refreshChampionState(selectedRun.id);
          break;
        }
        case 'classification': {
          set((s) => ({
            experimentRuns: allMapped,
            leaderboardModels: [],
            classificationRun: selectedRun ? { id: selectedRun.id, models: selectedRun.models as ClassificationCandidate[] } : undefined,
            categoryRunResult: null,
            selectedModelId: '',
            trainingElapsedMs: selectedRun?.durationMs ?? 0,
            trainingRunComplete: Boolean(selectedRun),
            workflowStatus: selectedRun ? 'Evaluated' : s.isTraining ? 'Training' : 'Draft',
            ...clearedChampion,
          }));
          if (selectedRun?.id) await get().refreshChampionState(selectedRun.id);
          break;
        }
        default: {
          set((s) => ({
            experimentRuns: allMapped,
            leaderboardModels: [],
            classificationRun: undefined,
            selectedModelId: '',
            categoryRunResult: selectedRun
              ? {
                  category: current.mlCategory,
                  data: {
                    ...(selectedRun.rawPayload || {}),
                    job_id: selectedRun.id,
                    experiment_id: selectedRun.experimentId,
                    parent_run_id: selectedRun.parentRunId,
                    dataset_snapshot_id: selectedRun.snapshotId,
                    engine: selectedRun.engine,
                    optimization_metric: selectedRun.optimizationMetric,
                    duration_ms: selectedRun.durationMs,
                    models: selectedRun.models,
                  },
                }
              : null,
            trainingElapsedMs: selectedRun?.durationMs ?? 0,
            trainingRunComplete: Boolean(selectedRun),
            workflowStatus: selectedRun ? 'Evaluated' : s.isTraining ? 'Training' : 'Draft',
            ...clearedChampion,
          }));
          if (selectedRun?.id && (current.mlCategory === 'forecasting' || current.mlCategory === 'recommendation')) {
            await get().refreshChampionState(selectedRun.id);
          }
          break;
        }
      }
    } catch (err) {
      set({ apiError: err instanceof Error ? err.message : String(err) });
    }
  },

  refreshModels: async () => {
    try {
      const res = await api.listModels();
      set({ registeredModels: res.models });
    } catch {
      // handled cleanly by empty state
    }
  },

  refreshDeployments: async () => {
    try {
      const res = await api.listDeployments();
      set({ deployments: res.deployments });
    } catch {
      // handled cleanly
    }
  },

  refreshMonitoring: async () => {
    try {
      const res = await api.getMonitoring();
      set({ alerts: res.alerts, psiThreshold: res.config.psi_threshold, monitoringFrequency: res.config.frequency });
    } catch {
      // handled cleanly
    }
  },

  refreshRecommendations: async () => {
    const s = get();
    if (!s.selectedConnectionId || !s.selectedTable || !s.targetColumn) {
      set({ recommendations: [] });
      return;
    }
    try {
      const res = await api.getRecommendations({
        connection_id: s.selectedConnectionId,
        schema_name: s.selectedSchema,
        table_name: s.selectedTable,
        selected_columns: s.selectedDatasetColumns,
        target_column: s.targetColumn,
        excluded_columns: s.excludedColumns,
        training_job_id: s.experimentRuns[0]?.id || undefined,
      });
      set({ recommendations: res.recommendations });
    } catch {
      // leave empty honestly
    }
  },

  refreshMcpTraces: async () => {
    try {
      const res = await api.listMcpTraces();
      set({ mcpTraces: res.traces });
    } catch {
      // leave empty
    }
  },

  startJobPolling: (jobId: string) => {
    stopJobPolling();
    const myGen = activePollGeneration;
    persistActiveJobId(jobId);
    let consecutiveFailures = 0;
    let inFlight = false;

    const scheduleNext = (delayMs: number) => {
      if (myGen !== activePollGeneration) return;
      if (pollTimer !== null) {
        window.clearTimeout(pollTimer);
      }
      pollTimer = window.setTimeout(() => {
        void tick();
      }, delayMs);
    };

    const tick = async () => {
      if (myGen !== activePollGeneration || inFlight) return;
      if (get().activeJobId !== jobId) {
        stopJobPolling();
        return;
      }
      inFlight = true;
      try {
        const st = await api.pollTraining(jobId);
        if (myGen !== activePollGeneration || get().activeJobId !== jobId) return;
        const recovered = consecutiveFailures > 0;
        consecutiveFailures = 0;
        set((prev) => ({
          activeJobStage: st.stage,
          activeJobProgress: st.progress,
          activeJobStatus: st.status,
          trainingLogs: st.logs,
          lastTrainError: recovered ? null : prev.lastTrainError,
        }));
        const terminal =
          st.status === 'completed' ||
          st.status === 'failed' ||
          st.status === 'cancelled' ||
          st.status === 'timed_out' ||
          st.status === 'interrupted';
        if (terminal) {
          stopJobPolling();
          persistActiveJobId(null);
          const isOk = st.status === 'completed';
          const cat = get().mlCategory;
          set({
            isTraining: false,
            lastTrainError:
              st.error ||
              (st.status === 'timed_out'
                ? 'Training timed out.'
                : st.status === 'interrupted'
                  ? 'Training was interrupted by backend restart.'
                  : null),
            trainingRunComplete: isOk,
            fittedFeatures: st.result?.preprocessing_summary,
            categoryRunResult:
              isOk && ['clustering', 'anomaly_detection', 'forecasting', 'recommendation'].includes(cat) && st.result
                ? { category: cat, data: st.result }
                : get().categoryRunResult,
            workflowStatus: isOk ? 'Evaluated' : 'Draft',
          });
          if (isOk) {
            await Promise.all([
              get().refreshExperiments(),
              get().refreshRecommendations(),
              get().refreshMcpTraces(),
            ]);
          }
          return;
        }
        scheduleNext(750);
      } catch (err) {
        if (myGen !== activePollGeneration || get().activeJobId !== jobId) return;
        consecutiveFailures += 1;
        // Preserve last confirmed backend status; keep retrying with bounded backoff so polling auto-reconnects after network recovery.
        const delayMs = Math.min(30000, 1000 * Math.pow(2, Math.min(consecutiveFailures - 1, 5)));
        set({
          lastTrainError: `Temporary polling interruption (retry #${consecutiveFailures} in ${Math.round(delayMs / 1000)}s; backend job '${jobId}' status preserved as '${get().activeJobStatus}'): ${err instanceof Error ? err.message : String(err)}`,
        });
        scheduleNext(delayMs);
      } finally {
        inFlight = false;
      }
    };

    onlineReconnectHandler = () => {
      if (myGen !== activePollGeneration || get().activeJobId !== jobId) return;
      consecutiveFailures = 0;
      scheduleNext(100);
    };
    window.addEventListener('online', onlineReconnectHandler);
    scheduleNext(350);
  },

  executeRealTraining: async (label = 'ProvAI Live Training Run') => {
    const s = get();
    if (!s.backendConnected) {
      set({ lastTrainError: `Backend unavailable. Start FastAPI (${API_BASE}) before training.` });
      return;
    }
    if (['regression', 'classification', 'forecasting'].includes(s.mlCategory)) {
      if (!s.targetColumn || s.excludedColumns.includes(s.targetColumn)) {
        set({ lastTrainError: 'Select a valid non-excluded target column (Y) before training.' });
        return;
      }
    }
    stopJobPolling();
    set({
      isTraining: true,
      activeJobStatus: 'running',
      activeJobStage: 'Starting job...',
      activeJobProgress: 2,
      lastTrainError: null,
      workflowStatus: 'Training',
      trainingLogs: [],
    });

    try {
      const health = await api.health();
      if (health.training_dependency_error) throw new Error(health.training_dependency_error);
      const snapId = getActiveSnapshotId(s);
      const datasetConfig = buildDatasetConfig(s, snapId);
      const featureConfig = buildFeatureConfig(s);
      const classification = s.mlCategory === 'classification';

      if (s.mlCategory === 'forecasting' && (!s.timeColumn || !s.targetColumn)) {
        throw new Error('Forecasting requires both a Time column and a Target column.');
      }
      if (s.mlCategory === 'recommendation' && (!s.entityIdColumn || !s.itemColumn)) {
        throw new Error('Recommendation requires both a User ID column and an Item column.');
      }
      if (s.mlCategory === 'association_rules') {
        throw new Error('Use the Run Association Rules action for association rules mining.');
      }

      const allowedStrategies = ['kfold', 'stratified_kfold', 'group_kfold', 'repeated_kfold', 'timeseries_split'];
      if (['regression', 'classification'].includes(s.mlCategory) && !allowedStrategies.includes(s.splitStrategy)) {
        throw new Error(`Unsupported validation strategy '${s.splitStrategy}'.`);
      }

      const supported = getSupportedAlgorithmsForCategory(s.mlCategory, s.backendCapabilities, health);
      const unsupportedSelected = supported.length
        ? s.selectedAlgorithms.filter((a) => !supported.includes(a))
        : [];
      if (unsupportedSelected.length > 0) {
        throw new Error(
          `Unsupported algorithm(s) for '${s.mlCategory}': ${unsupportedSelected.join(', ')}. Supported: ${supported.join(', ')}.`
        );
      }
      const validAlgos: string[] = [...s.selectedAlgorithms];
      if (!validAlgos.length) {
        throw new Error(
          `No algorithms selected for '${s.mlCategory}'.${supported.length ? ` Choose from: ${supported.join(', ')}.` : ''}`
        );
      }

      const optMetric = getSupportedMetricOrDefault(s.mlCategory, s.optimizationMetric, Boolean(s.targetColumn));

      // Forward per-algorithm hyperparameters for EVERY selected algorithm (never first-algorithm-only!)
      const algorithmParams: Record<string, Record<string, number | string | boolean>> = Object.fromEntries(
        validAlgos.map((id) => [id, s.algoParams[id] || {}])
      );
      const findParam = (keys: string[]): number | undefined => {
        for (const id of validAlgos) {
          const params = s.algoParams[id];
          if (!params) continue;
          for (const k of keys) {
            const v = params[k];
            if (typeof v === 'number' && Number.isFinite(v)) return v;
          }
        }
        return undefined;
      };

      // Single unified async training lifecycle across all 6 ML categories!
      const startRes = await api.startTraining({
        ...datasetConfig,
        problem_type: s.mlCategory,
        classification,
        dataset_name: s.datasetName || s.selectedTable,
        target_column: s.targetColumn || '',
        label_column: s.mlCategory === 'anomaly_detection' ? (s.targetColumn || undefined) : undefined,
        prep_configs: s.prepConfigs,
        feature_engineering: featureConfig,
        algorithms: validAlgos,
        algorithm_params: algorithmParams,
        imbalance_method: s.imbalanceMethod,
        training_mode: s.trainingMode,
        cv_folds: s.cvFolds,
        validation_strategy: s.splitStrategy,
        group_column: s.entityIdColumn || '',
        user_column: s.mlCategory === 'recommendation' ? s.entityIdColumn : '',
        item_column: s.mlCategory === 'recommendation' ? s.itemColumn : '',
        rating_column: s.mlCategory === 'recommendation' ? (s.targetColumn || undefined) : undefined,
        time_column: s.timeColumn || '',
        n_clusters: findParam(['n_clusters', 'n_components']),
        contamination: findParam(['contamination', 'nu']),
        n_lags: findParam(['n_lags', 'lags']),
        horizon: findParam(['horizon']),
        top_k: findParam(['top_k', 'k']),
        n_factors: findParam(['n_factors', 'factors']),
        test_size: s.testPct / 100,
        val_size: s.valPct / 100,
        shuffle_split: s.shuffleSplit,
        remove_duplicates: s.removeDuplicates,
        optuna_enabled: s.optunaEnabled,
        optuna_trials: s.optunaTrials,
        optimization_metric: optMetric,
        timeout_sec: s.timeoutSec,
        batch_size: s.mlCategory === 'regression' && s.batchEnabled ? s.batchSize : 0,
        max_batches: s.mlCategory === 'regression' && s.batchEnabled ? s.maxBatches : 0,
        reg_l1_alpha: s.regL1Alpha,
        reg_l2_lambda: s.regL2Lambda,
        elastic_l1_ratio: s.elasticL1Ratio,
        tree_max_depth: s.treeMaxDepth,
        tree_min_samples_leaf: s.treeMinSamplesLeaf,
        tree_subsample: s.treeSubsample,
        tree_ccp_alpha: s.treeCcpAlpha,
        gap_threshold: s.healthGapThreshold,
        low_score_threshold: s.healthLowScoreThreshold,
        bv_iterations: s.biasVarianceIterations,
        dataset_version: s.datasetVersion,
        run_label: label,
      });

      set({ activeJobId: startRes.job_id });
      get().startJobPolling(startRes.job_id);
    } catch (err) {
      set({
        isTraining: false,
        activeJobStatus: 'failed',
        lastTrainError: err instanceof Error ? err.message : String(err),
      });
    }
  },

  cancelActiveTraining: async () => {
    const jobId = get().activeJobId;
    if (!jobId) return;
    try {
      await api.cancelTraining(jobId);
    } catch (err) {
      set({ lastTrainError: err instanceof Error ? err.message : String(err) });
    }
  },

  applyUploadedDataset: async (payload) => {
    const roles: Record<string, ColumnRole> = {};
    const prepConfigs: Record<string, ColumnPrepConfig> = {};
    const excluded: string[] = [];
    for (const c of payload.columns) {
      const lower = c.toLowerCase();
      if (c === payload.suggested_target) {
        roles[c] = 'Target';
      } else if (lower === 'id' || lower.endsWith('_id')) {
        roles[c] = 'Identifier';
        excluded.push(c);
      } else {
        roles[c] = 'Feature';
      }
      const isNum = payload.numeric_columns.includes(c);
      if (c !== payload.suggested_target) {
        prepConfigs[c] = {
          column: c,
          enabled: true,
          issue: isNum ? 'Numeric column' : 'Categorical column',
          imputation: isNum ? 'median' : 'mode',
          outlierMethod: 'iqr',
          outlierTreatment: 'keep',
          outlierParam: 1.5,
          encoding: isNum ? 'none' : 'onehot',
          scaling: isNum ? 'standard' : 'none',
          transform: 'none',
          aiRecommendation: isNum ? 'Median impute + StandardScaler' : 'Mode impute + One-hot encode',
          expectedImpact: isNum ? 'Stabilizes scaling & missing values' : 'Encodes categorical levels',
          accepted: true,
        };
      }
    }
    set({
      selectedConnectionId: payload.connection_id,
      selectedSchema: payload.schema_name,
      selectedTable: payload.table_name,
      fittedFeatures: undefined,
      uploadedSnapshot: payload.snapshot_id ? {
        id: payload.snapshot_id, connection: payload.connection_id, schema: payload.schema_name, table: payload.table_name,
      } : undefined,
      addedTables: [payload.table_name],
      selectedDatasetColumns: payload.columns,
      datasetName: payload.table_name,
      datasetDescription: `Uploaded CSV dataset: ${payload.filename}`,
      datasetVersion: 'v1.0',
      datasetRows: payload.rows,
      targetColumn: payload.suggested_target,
      columnRoles: roles,
      excludedColumns: excluded,
      prepConfigs,
      rowFilterSql: '',
      customSqlMode: false,
      samplingStrategy: 'none',
      sampleSize: payload.rows.length,
      activeJobId: null,
      activeJobStatus: 'idle',
      trainingRunComplete: false,
      trainingLogs: [],
      lastTrainError: null,
      leaderboardModels: [],
      selectedModelId: '',
      championModelId: null,
      championFinalized: false,
      holdoutStatus: 'locked',
      holdoutError: '',
      holdoutFingerprint: '',
      holdoutConsumed: false,
      finalTestEvaluated: false,
      finalTestMetrics: null,
      workflowStatus: 'Configuring',
    });
    await Promise.all([get().refreshConnections(), get().refreshRecommendations()]);
  },

  setOrganization: (organization) => set({ organization }),
  setCategoryLockedFromGeneric: (categoryLockedFromGeneric) => set({ categoryLockedFromGeneric }),
  addStepLogs: (entries) =>
    set((s) => {
      const nowTs = new Date().toTimeString().slice(0, 8);
      const added = entries.map((e, idx) => ({
        id: `${Date.now()}-${idx}-${Math.random().toString(36).slice(2, 6)}`,
        ts: e.ts || nowTs,
        stage: e.stage,
        level: e.level || 'INFO',
        message: e.message,
      }));
      return { stepLogs: [...s.stepLogs, ...added].slice(-250) };
    }),
  clearStepLogs: (stage) =>
    set((s) => ({
      stepLogs: stage ? s.stepLogs.filter((l) => l.stage !== stage) : [],
    })),
  setProjectName: (projectName) => set({ projectName }),
  setWorkspaceAndStage: (activeWorkspace, activeStage) => set({ activeWorkspace, activeStage }),
  setDataIntelTab: (dataIntelTab) => set({ dataIntelTab }),
  setModelInspectTab: (modelInspectTab) => set({ modelInspectTab }),
  setAiDrawerOpen: (aiDrawerOpen) => set({ aiDrawerOpen }),
  saveDraft: () => {
    const s = get();
    const draft = {
      version: 1,
      selectedConnectionId: s.selectedConnectionId,
      selectedSchema: s.selectedSchema,
      selectedTable: s.selectedTable,
      uploadedSnapshot: s.uploadedSnapshot,
      datasetName: s.datasetName,
      datasetVersion: s.datasetVersion,
      selectedDatasetColumns: s.selectedDatasetColumns,
      rowFilterSql: s.rowFilterSql,
      customSqlMode: s.customSqlMode,
      customSqlText: s.customSqlText,
      samplingStrategy: s.samplingStrategy,
      sampleSize: s.sampleSize,
      modelName: s.modelName,
      modelDescription: s.modelDescription,
      mlCategory: s.mlCategory,
      paradigm: s.paradigm,
      targetColumn: s.targetColumn,
      entityIdColumn: s.entityIdColumn,
      timeColumn: s.timeColumn,
      itemColumn: s.itemColumn,
      columnRoles: s.columnRoles,
      excludedColumns: s.excludedColumns,
      prepConfigs: s.prepConfigs,
      globalPrep: s.globalPrep,
      featureEng: s.featureEng,
      engineeredFeatures: s.engineeredFeatures,
      featureSelectionMethod: s.featureSelectionMethod,
      selectionK: s.selectionK,
      selectionThreshold: s.selectionThreshold,
      pcaEnabled: s.pcaEnabled,
      pcaComponents: s.pcaComponents,
      corrMethod: s.corrMethod,
      corrThreshold: s.corrThreshold,
      trainingMode: s.trainingMode,
      selectedAlgorithms: s.selectedAlgorithms,
      splitStrategy: s.splitStrategy,
      trainPct: s.trainPct,
      valPct: s.valPct,
      testPct: s.testPct,
      cvFolds: s.cvFolds,
      optunaEnabled: s.optunaEnabled,
      optunaTrials: s.optunaTrials,
      optimizationMetric: s.optimizationMetric,
      randomSeed: s.randomSeed,
      timeoutSec: s.timeoutSec,
      batchEnabled: s.batchEnabled,
      batchSize: s.batchSize,
      maxBatches: s.maxBatches,
      regL1Alpha: s.regL1Alpha,
      regL2Lambda: s.regL2Lambda,
      elasticL1Ratio: s.elasticL1Ratio,
      treeMaxDepth: s.treeMaxDepth,
      treeMinSamplesLeaf: s.treeMinSamplesLeaf,
      treeSubsample: s.treeSubsample,
      treeCcpAlpha: s.treeCcpAlpha,
      shuffleSplit: s.shuffleSplit,
      removeDuplicates: s.removeDuplicates,
    };
    try {
      localStorage.setItem(DRAFT_KEY, JSON.stringify(draft));
      set({
        draftSavedAt: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
        apiError: null,
      });
    } catch (err) {
      set({ apiError: `Failed to save draft: ${err instanceof Error ? err.message : String(err)}` });
    }
  },

  restoreDraft: () => {
    try {
      const raw = localStorage.getItem(DRAFT_KEY);
      if (!raw) return false;
      const d = JSON.parse(raw) as Record<string, unknown>;
      if (d.version !== 1 || !d.selectedConnectionId || !d.selectedTable) return false;
      set({
        selectedConnectionId: String(d.selectedConnectionId),
        selectedSchema: String(d.selectedSchema || 'main'),
        selectedTable: String(d.selectedTable),
        uploadedSnapshot: d.uploadedSnapshot as AutoMLStore['uploadedSnapshot'],
        datasetName: String(d.datasetName || ''),
        datasetVersion: String(d.datasetVersion || 'v1.0'),
        selectedDatasetColumns: Array.isArray(d.selectedDatasetColumns) ? d.selectedDatasetColumns as string[] : [],
        rowFilterSql: String(d.rowFilterSql || ''),
        customSqlMode: Boolean(d.customSqlMode),
        customSqlText: String(d.customSqlText || ''),
        samplingStrategy: (d.samplingStrategy as AutoMLStore['samplingStrategy']) || 'none',
        sampleSize: Number(d.sampleSize || 0),
        modelName: String(d.modelName || 'Untitled Experiment'),
        modelDescription: String(d.modelDescription || ''),
        mlCategory: (d.mlCategory as MLCategory) || 'regression',
        paradigm: (d.paradigm as ProblemParadigm) || 'supervised',
        targetColumn: String(d.targetColumn || ''),
        entityIdColumn: String(d.entityIdColumn || ''),
        timeColumn: String(d.timeColumn || ''),
        itemColumn: String(d.itemColumn || ''),
        columnRoles: (d.columnRoles as Record<string, ColumnRole>) || {},
        excludedColumns: Array.isArray(d.excludedColumns) ? d.excludedColumns as string[] : [],
        prepConfigs: (d.prepConfigs as Record<string, ColumnPrepConfig>) || {},
        globalPrep: (d.globalPrep as GlobalPreprocessingSettings) || get().globalPrep,
        featureEng: (d.featureEng as FeatureEngineeringSettings) || get().featureEng,
        engineeredFeatures: Array.isArray(d.engineeredFeatures) ? d.engineeredFeatures as EngineeredFeature[] : [],
        featureSelectionMethod: String(d.featureSelectionMethod || 'manual'),
        selectionK: typeof d.selectionK === 'number' ? d.selectionK : undefined,
        selectionThreshold: typeof d.selectionThreshold === 'number' ? d.selectionThreshold : undefined,
        pcaEnabled: Boolean(d.pcaEnabled),
        pcaComponents: Number(d.pcaComponents || 5),
        trainingMode: (d.trainingMode as AutoMLStore['trainingMode']) || 'guided',
        selectedAlgorithms: Array.isArray(d.selectedAlgorithms) ? d.selectedAlgorithms as AlgorithmId[] : get().selectedAlgorithms,
        splitStrategy: (d.splitStrategy as SplitStrategy) || 'kfold',
        cvFolds: Number(d.cvFolds || 5),
        randomSeed: Number(d.randomSeed || 42),
      });
      return true;
    } catch {
      return false;
    }
  },

  selectConnection: (connectionId) =>
    set((s) => {
      if (s.selectedConnectionId === connectionId) return s;
      if (s.isTraining) stopJobPolling(); // Safely detach UI without cancelling backend job
      return {
        ...resetDatasetContext(),
        isTraining: false,
        selectedConnectionId: connectionId,
        selectedSchema: '',
        selectedTable: '',
      };
    }),
  setSelectedSchema: (schema) =>
    set((s) => {
      if (s.selectedSchema === schema) return s;
      if (s.isTraining) stopJobPolling();
      return {
        ...resetDatasetContext(),
        isTraining: false,
        selectedSchema: schema,
        selectedTable: '',
      };
    }),
  setSelectedTable: (table) =>
    set((s) => {
      if (s.selectedTable === table) return s;
      if (s.isTraining) stopJobPolling();
      return {
        ...resetDatasetContext(),
        isTraining: false,
        selectedTable: table,
      };
    }),
  toggleAddedTable: (fullTable) =>
    set((s) => ({
      addedTables: s.addedTables.includes(fullTable)
        ? s.addedTables.length > 1 ? s.addedTables.filter((t) => t !== fullTable) : s.addedTables
        : [...s.addedTables, fullTable],
    })),
  toggleDatasetColumn: (col) =>
    set((s) => ({
      selectedDatasetColumns: s.selectedDatasetColumns.includes(col)
        ? s.selectedDatasetColumns.filter((c) => c !== col)
        : [...s.selectedDatasetColumns, col],
      uploadedSnapshot: undefined,
      ...resetEvaluationContext(),
    })),
  addJoin: (join) => set((s) => ({ joins: [...s.joins, join], uploadedSnapshot: undefined })),
  removeJoin: (id) => set((s) => ({ joins: s.joins.filter((j) => j.id !== id), uploadedSnapshot: undefined })),
  setDatasetMeta: (patch) =>
    set(() => {
      const invalidatesSnap =
        'rowFilterSql' in patch || 'customSqlMode' in patch || 'customSqlText' in patch || 'samplingStrategy' in patch || 'sampleSize' in patch;
      return invalidatesSnap ? { ...patch, uploadedSnapshot: undefined, ...resetEvaluationContext() } : patch;
    }),

  setRegularization: (patch) => set({ ...patch, regPreset: patch.regPreset ?? 'custom' }),
  applyRegularizationPreset: (preset) => {
    const map = {
      none: { regPreset: 'none' as const, regL1Alpha: 0, regL2Lambda: 0.1, elasticL1Ratio: 0.2, treeMaxDepth: 12, treeMinSamplesLeaf: 1, treeSubsample: 1.0, treeColsampleByTree: 1.0, treeCcpAlpha: 0.0 },
      moderate: { regPreset: 'moderate' as const, regL1Alpha: 0.5, regL2Lambda: 3.0, elasticL1Ratio: 0.5, treeMaxDepth: 6, treeMinSamplesLeaf: 5, treeSubsample: 0.85, treeColsampleByTree: 0.85, treeCcpAlpha: 0.0 },
      strong: { regPreset: 'strong' as const, regL1Alpha: 2.0, regL2Lambda: 12.0, elasticL1Ratio: 0.7, treeMaxDepth: 3, treeMinSamplesLeaf: 12, treeSubsample: 0.7, treeColsampleByTree: 0.7, treeCcpAlpha: 0.02 },
    };
    set(map[preset]);
  },

  setModelMeta: (patch) => set(patch),
  setParadigm: (paradigm) =>
    set((s) => {
      const nextCat: MLCategory = paradigm === 'supervised' ? 'regression' : 'clustering';
      const pool = getSupportedAlgorithmsForCategory(nextCat, s.backendCapabilities, s.backendHealth);
      const defs = (DEFAULT_ALGORITHMS_BY_CATEGORY[nextCat] || []) as AlgorithmId[];
      return {
        paradigm,
        mlCategory: nextCat,
        optimizationMetric: getDefaultMetricForCategory(nextCat, Boolean(s.targetColumn)),
        selectedAlgorithms: pool.length ? defs.filter((a) => pool.includes(a)) : defs,
        ...resetEvaluationContext(),
      };
    }),
  setMLCategory: (mlCategory) =>
    set((s) => {
      const pool = getSupportedAlgorithmsForCategory(mlCategory, s.backendCapabilities, s.backendHealth);
      const defs = (DEFAULT_ALGORITHMS_BY_CATEGORY[mlCategory] || []) as AlgorithmId[];
      const hasTarget = Boolean(s.targetColumn && !s.excludedColumns.includes(s.targetColumn));
      return {
        mlCategory,
        splitStrategy: mlCategory === 'classification' ? 'stratified_kfold' : mlCategory === 'forecasting' ? 'timeseries_split' : 'kfold',
        selectedAlgorithms: pool.length ? defs.filter((a) => pool.includes(a)) : defs,
        optimizationMetric: getDefaultMetricForCategory(mlCategory, hasTarget),
        paradigm: mlCategory === 'clustering' || mlCategory === 'anomaly_detection' || mlCategory === 'recommendation' || mlCategory === 'association_rules' ? 'unsupervised' : 'supervised',
        ...resetEvaluationContext(),
      };
    }),
  setTargetColumn: (targetColumn) =>
    set((s) => {
      const roles = { ...s.columnRoles };
      Object.keys(roles).forEach((k) => { if (roles[k] === 'Target') roles[k] = 'Feature'; });
      if (targetColumn) roles[targetColumn] = 'Target';
      return {
        targetColumn,
        columnRoles: roles,
        excludedColumns: s.excludedColumns.filter((c) => c !== targetColumn),
        ...(targetColumn !== s.targetColumn ? resetEvaluationContext() : {}),
      };
    }),
  setColumnRole: (col, role) =>
    set((s) => {
      const roles = { ...s.columnRoles };
      if (role === 'Target') Object.keys(roles).forEach((k) => { if (roles[k] === 'Target') roles[k] = 'Feature'; });
      roles[col] = role;
      const excludedColumns =
        role === 'Excluded' || role === 'Identifier'
          ? Array.from(new Set([...s.excludedColumns, col]))
          : s.excludedColumns.filter((c) => c !== col);
      const nextTarget =
        role === 'Target'
          ? col
          : s.targetColumn === col
            ? ''
            : s.targetColumn;
      return {
        columnRoles: roles,
        excludedColumns,
        targetColumn: nextTarget,
        ...(nextTarget !== s.targetColumn ? resetEvaluationContext() : {}),
      };
    }),
  setSimpleColumnRole: (col, simple) => get().setColumnRole(col, simple === 'Y' ? 'Target' : simple === 'X' ? 'Feature' : 'Excluded'),
  selectAllFeatures: () =>
    set((s) => {
      const roles = { ...s.columnRoles };
      const idCols: string[] = [];
      Object.keys(roles).forEach((k) => {
        if (k === s.targetColumn) return;
        const lower = k.toLowerCase();
        if (lower === 'id' || lower.endsWith('_id')) {
          roles[k] = 'Identifier';
          idCols.push(k);
        } else {
          roles[k] = 'Feature';
        }
      });
      return { columnRoles: roles, excludedColumns: idCols };
    }),
  toggleJustifyLeakage: (col) =>
    set((s) => ({
      justifiedLeakageCols: s.justifiedLeakageCols.includes(col) ? s.justifiedLeakageCols.filter((c) => c !== col) : [...s.justifiedLeakageCols, col],
    })),

  setPrepMode: (prepMode) => set({ prepMode }),
  setGlobalPrep: (patch) =>
    set((s) => {
      const nextGlobal = { ...s.globalPrep, ...patch };
      const inferred = inferSchemaFromRows(s.datasetRows);
      const kindMap = new Map(inferred.map((c) => [c.name, c.kind]));
      const nextPrep = { ...s.prepConfigs };
      const isColManual = (col: string, field: string) => s.configProvenance[`prepConfigs.${col}.${field}`]?.source === 'manual';
      Object.keys(nextPrep).forEach((col) => {
        const cur = nextPrep[col];
        const isNum = kindMap.has(col)
          ? kindMap.get(col) === 'numeric'
          : cur.issue.toLowerCase().includes('numeric') || cur.scaling !== 'none';
        // Protect individual manual column overrides from global configuration changes!
        nextPrep[col] = {
          ...cur,
          imputation: isColManual(col, 'imputation') ? cur.imputation : (isNum ? nextGlobal.numericImputation : nextGlobal.categoricalImputation),
          encoding: isColManual(col, 'encoding') ? cur.encoding : (isNum ? 'none' : nextGlobal.categoricalEncoding),
          scaling: isColManual(col, 'scaling') ? cur.scaling : (isNum ? nextGlobal.scaling : 'none'),
          outlierTreatment: isColManual(col, 'outlierTreatment') ? cur.outlierTreatment : (isNum ? nextGlobal.outlierHandling : 'keep'),
        };
      });
      return {
        globalPrep: nextGlobal,
        prepConfigs: nextPrep,
        fittedFeatures: undefined,
        ...(!_isApplyingMcp
          ? {
              configProvenance: {
                ...s.configProvenance,
                ...Object.fromEntries(
                  Object.keys(patch).map((k) => [
                    `globalPrep.${k}`,
                    { value: nextGlobal[k as keyof GlobalPreprocessingSettings], source: 'manual' as ConfigSource, reason: 'User override', contextFingerprint: buildConfigFingerprint(s) },
                  ]),
                ),
              },
            }
          : {}),
      };
    }),
  setFeatureEng: (patch) =>
    set((s) => {
      const nextFe = { ...s.featureEng, ...patch };
      const inferred = inferSchemaFromRows(s.datasetRows);
      const kindMap = new Map(inferred.map((c) => [c.name, c.kind]));
      const nextPrep = { ...s.prepConfigs };
      if ('numericalTransformsEnabled' in patch || 'numericalTransformsMethod' in patch) {
        const tx =
          nextFe.numericalTransformsEnabled && nextFe.numericalTransformsMethod === 'log1p'
            ? 'log1p'
            : 'none';
        Object.keys(nextPrep).forEach((col) => {
          const cur = nextPrep[col];
          const isNum = kindMap.has(col)
            ? kindMap.get(col) === 'numeric'
            : cur.issue.toLowerCase().includes('numeric') || cur.scaling !== 'none';
          if (isNum && s.configProvenance[`prepConfigs.${col}.transform`]?.source !== 'manual') {
            nextPrep[col] = { ...cur, transform: tx };
          }
        });
      }
      return {
        featureEng: nextFe,
        prepConfigs: nextPrep,
        fittedFeatures: undefined,
        ...(!_isApplyingMcp
          ? {
              configProvenance: {
                ...s.configProvenance,
                ...Object.fromEntries(
                  Object.keys(patch).map((k) => [
                    `featureEng.${k}`,
                    { value: nextFe[k as keyof FeatureEngineeringSettings], source: 'manual' as ConfigSource, reason: 'User override', contextFingerprint: buildConfigFingerprint(s) },
                  ]),
                ),
              },
            }
          : {}),
      };
    }),
  setCorrSettings: (patch) => set(patch),
  updateColumnPrep: (col, patch) =>
    set((s) => ({
      prepConfigs: { ...s.prepConfigs, [col]: { ...s.prepConfigs[col], ...patch } },
      ...(!_isApplyingMcp
        ? {
            configProvenance: {
              ...s.configProvenance,
              ...Object.fromEntries(
                Object.keys(patch).map((k) => [
                  `prepConfigs.${col}.${k}`,
                  { value: patch[k as keyof ColumnPrepConfig], source: 'manual' as ConfigSource, reason: 'User column override', contextFingerprint: buildConfigFingerprint(s) },
                ]),
              ),
            },
          }
        : {}),
    })),
  applyAllPrepRecommendations: () =>
    set((s) => {
      const idCols = Object.keys(s.columnRoles).filter((k) => {
        const lower = k.toLowerCase();
        return k !== s.targetColumn && (lower === 'id' || lower.endsWith('_id'));
      });
      return { excludedColumns: Array.from(new Set([...s.excludedColumns, ...idCols])) };
    }),
  resetPrepConfigs: () => set({ prepConfigs: DEFAULT_PREP_CONFIGS }),
  setRemoveDuplicates: (removeDuplicates) =>
    set((s) => ({
      removeDuplicates,
      ...(!_isApplyingMcp
        ? {
            configProvenance: {
              ...s.configProvenance,
              removeDuplicates: { value: removeDuplicates, source: 'manual' as ConfigSource, reason: 'User override', contextFingerprint: buildConfigFingerprint(s) },
            },
          }
        : {}),
    })),
  setImbalanceMethod: (imbalanceMethod) =>
    set((s) => ({
      imbalanceMethod,
      ...(!_isApplyingMcp
        ? {
            configProvenance: {
              ...s.configProvenance,
              imbalanceMethod: { value: imbalanceMethod, source: 'manual' as ConfigSource, reason: 'User override', contextFingerprint: buildConfigFingerprint(s) },
            },
          }
        : {}),
    })),
  setFeatureSettings: (patch) =>
    set((s) => ({
      ...patch,
      fittedFeatures: undefined,
      ...(!_isApplyingMcp
        ? {
            configProvenance: {
              ...s.configProvenance,
              ...Object.fromEntries(
                Object.keys(patch).map((k) => [
                  k,
                  { value: patch[k as keyof typeof patch], source: 'manual' as ConfigSource, reason: 'User override', contextFingerprint: buildConfigFingerprint(s) },
                ]),
              ),
            },
          }
        : {}),
    })),
  applyMcpPreprocessingConfig: (result, contextKey, mode = 'deterministic_service') => {
    const prevFlag = _isApplyingMcp;
    _isApplyingMcp = true;
    try {
    const rawCfg = (
      result && typeof result === 'object' && 'preprocessing_config' in result && result.preprocessing_config && typeof result.preprocessing_config === 'object'
        ? result.preprocessing_config
        : result
    ) as Record<string, unknown>;

    const gp = (rawCfg.global_prep && typeof rawCfg.global_prep === 'object' ? rawCfg.global_prep : {}) as Record<string, unknown>;
    const fe = (rawCfg.feature_eng && typeof rawCfg.feature_eng === 'object' ? rawCfg.feature_eng : {}) as Record<string, unknown>;
    const fs = (rawCfg.feature_selection && typeof rawCfg.feature_selection === 'object' ? rawCfg.feature_selection : {}) as Record<string, unknown>;
    const pca = (rawCfg.pca && typeof rawCfg.pca === 'object' ? rawCfg.pca : {}) as Record<string, unknown>;
    const colOverrides = (rawCfg.column_overrides && typeof rawCfg.column_overrides === 'object' ? rawCfg.column_overrides : {}) as Record<string, Record<string, unknown>>;

    const VALID_NUM_IMP = new Set(['median', 'mean', 'constant', 'none']);
    const VALID_CAT_IMP = new Set(['mode', 'constant', 'none']);
    const VALID_ENC = new Set(['onehot', 'ordinal', 'frequency', 'none']);
    const VALID_SCALE = new Set(['standard', 'minmax', 'robust', 'maxabs', 'none']);
    const VALID_OUT = new Set(['keep', 'cap', 'winsorize', 'trim']);
    const VALID_TX = new Set(['none', 'log1p', 'sqrt', 'power_sq', 'yeo_johnson']);
    const VALID_INTER = new Set(['none', 'products', 'ratios', 'poly2']);
    const VALID_DATE = new Set(['none', 'ymd', 'weekday', 'full_calendar']);
    const VALID_FE_SEL = new Set(['none', 'variance', 'correlation_filter', 'mutual_info', 'select_k_best']);
    const VALID_DOMAIN = new Set(['none', 'missing_count', 'row_stats', 'custom_ratio']);
    const VALID_SEL_METHOD = new Set(['manual', 'variance_threshold', 'select_k_best', 'mutual_info', 'rfe', 'lasso', 'tree_based', 'correlation_filter']);

    const prov = get().configProvenance;
    const isFieldManual = (field: string) => prov[field]?.source === 'manual';
    const fp = buildConfigFingerprint(get());
    const mcpMarks: Record<string, ConfigFieldMeta> = {};
    let updatedCount = 0;

    const gpPatch: Partial<GlobalPreprocessingSettings> = {};
    if (!isFieldManual('globalPrep.numericImputation') && typeof gp.numericImputation === 'string' && VALID_NUM_IMP.has(gp.numericImputation)) {
      gpPatch.numericImputation = gp.numericImputation as GlobalPreprocessingSettings['numericImputation'];
      mcpMarks['globalPrep.numericImputation'] = { value: gpPatch.numericImputation, source: 'mcp', reason: 'MCP preprocessing config', contextFingerprint: fp };
    }
    if (!isFieldManual('globalPrep.categoricalImputation') && typeof gp.categoricalImputation === 'string' && VALID_CAT_IMP.has(gp.categoricalImputation)) {
      gpPatch.categoricalImputation = gp.categoricalImputation as GlobalPreprocessingSettings['categoricalImputation'];
      mcpMarks['globalPrep.categoricalImputation'] = { value: gpPatch.categoricalImputation, source: 'mcp', reason: 'MCP preprocessing config', contextFingerprint: fp };
    }
    if (!isFieldManual('globalPrep.categoricalEncoding') && typeof gp.categoricalEncoding === 'string' && VALID_ENC.has(gp.categoricalEncoding)) {
      gpPatch.categoricalEncoding = gp.categoricalEncoding as GlobalPreprocessingSettings['categoricalEncoding'];
      mcpMarks['globalPrep.categoricalEncoding'] = { value: gpPatch.categoricalEncoding, source: 'mcp', reason: 'MCP preprocessing config', contextFingerprint: fp };
    }
    if (!isFieldManual('globalPrep.scaling') && typeof gp.scaling === 'string' && VALID_SCALE.has(gp.scaling)) {
      gpPatch.scaling = gp.scaling as GlobalPreprocessingSettings['scaling'];
      mcpMarks['globalPrep.scaling'] = { value: gpPatch.scaling, source: 'mcp', reason: 'Algorithm-aware MCP scaling', contextFingerprint: fp };
    }
    if (!isFieldManual('globalPrep.outlierHandling') && typeof gp.outlierHandling === 'string' && VALID_OUT.has(gp.outlierHandling)) {
      gpPatch.outlierHandling = gp.outlierHandling as GlobalPreprocessingSettings['outlierHandling'];
      mcpMarks['globalPrep.outlierHandling'] = { value: gpPatch.outlierHandling, source: 'mcp', reason: 'Category-aware MCP outlier policy', contextFingerprint: fp };
    }
    if (Object.keys(gpPatch).length > 0) {
      get().setGlobalPrep(gpPatch);
      updatedCount += Object.keys(gpPatch).length;
    }

    const fePatch: Partial<FeatureEngineeringSettings> = {};
    if (!isFieldManual('featureEng.numericalTransformsMethod') && typeof fe.numericalTransformsMethod === 'string' && VALID_TX.has(fe.numericalTransformsMethod)) {
      fePatch.numericalTransformsMethod = fe.numericalTransformsMethod as FeatureEngineeringSettings['numericalTransformsMethod'];
      fePatch.numericalTransformsEnabled = Boolean(fe.numericalTransformsEnabled) && fePatch.numericalTransformsMethod !== 'none';
      mcpMarks['featureEng.numericalTransformsMethod'] = { value: fePatch.numericalTransformsMethod, source: 'mcp', reason: 'MCP feature engineering', contextFingerprint: fp };
    }
    if (!isFieldManual('featureEng.featureInteractionsMethod') && typeof fe.featureInteractionsMethod === 'string' && VALID_INTER.has(fe.featureInteractionsMethod)) {
      fePatch.featureInteractionsMethod = fe.featureInteractionsMethod as FeatureEngineeringSettings['featureInteractionsMethod'];
      fePatch.featureInteractionsEnabled = Boolean(fe.featureInteractionsEnabled) && fePatch.featureInteractionsMethod !== 'none';
      mcpMarks['featureEng.featureInteractionsMethod'] = { value: fePatch.featureInteractionsMethod, source: 'mcp', reason: 'MCP feature engineering', contextFingerprint: fp };
    }
    if (!isFieldManual('featureEng.dateExtractionMethod') && typeof fe.dateExtractionMethod === 'string' && VALID_DATE.has(fe.dateExtractionMethod)) {
      fePatch.dateExtractionMethod = fe.dateExtractionMethod as FeatureEngineeringSettings['dateExtractionMethod'];
      fePatch.dateExtractionEnabled = Boolean(fe.dateExtractionEnabled) && fePatch.dateExtractionMethod !== 'none';
      mcpMarks['featureEng.dateExtractionMethod'] = { value: fePatch.dateExtractionMethod, source: 'mcp', reason: 'MCP feature engineering', contextFingerprint: fp };
    }
    if (!isFieldManual('featureEng.featureSelectionMethod') && typeof fe.featureSelectionMethod === 'string' && VALID_FE_SEL.has(fe.featureSelectionMethod)) {
      fePatch.featureSelectionMethod = fe.featureSelectionMethod as FeatureEngineeringSettings['featureSelectionMethod'];
      fePatch.featureSelectionEnabled = Boolean(fe.featureSelectionEnabled) && fePatch.featureSelectionMethod !== 'none';
      mcpMarks['featureEng.featureSelectionMethod'] = { value: fePatch.featureSelectionMethod, source: 'mcp', reason: 'MCP feature selection', contextFingerprint: fp };
    }
    if (!isFieldManual('featureEng.domainDerivedMethod') && typeof fe.domainDerivedMethod === 'string' && VALID_DOMAIN.has(fe.domainDerivedMethod)) {
      fePatch.domainDerivedMethod = fe.domainDerivedMethod as FeatureEngineeringSettings['domainDerivedMethod'];
      fePatch.domainDerivedEnabled = Boolean(fe.domainDerivedEnabled) && fePatch.domainDerivedMethod !== 'none';
      mcpMarks['featureEng.domainDerivedMethod'] = { value: fePatch.domainDerivedMethod, source: 'mcp', reason: 'MCP feature engineering', contextFingerprint: fp };
    }
    if (Object.keys(fePatch).length > 0) {
      get().setFeatureEng(fePatch);
      updatedCount += Object.keys(fePatch).length;
    }

    const fsPatch: Partial<Pick<AutoMLStore, 'featureSelectionMethod' | 'pcaEnabled' | 'pcaComponents' | 'selectionK' | 'selectionThreshold'>> = {};
    if (!isFieldManual('featureSelectionMethod') && typeof fs.method === 'string' && VALID_SEL_METHOD.has(fs.method)) {
      fsPatch.featureSelectionMethod = fs.method;
      mcpMarks['featureSelectionMethod'] = { value: fs.method, source: 'mcp', reason: 'MCP feature selection', contextFingerprint: fp };
    }
    if (!isFieldManual('selectionK') && typeof fs.selection_k === 'number' && Number.isFinite(fs.selection_k) && fs.selection_k >= 1) {
      fsPatch.selectionK = Math.floor(fs.selection_k);
    } else if (!isFieldManual('selectionK') && fs.selection_k === null) {
      fsPatch.selectionK = undefined;
    }
    if (!isFieldManual('selectionThreshold') && typeof fs.selection_threshold === 'number' && Number.isFinite(fs.selection_threshold)) {
      fsPatch.selectionThreshold = Math.max(0, fs.selection_threshold);
    }
    if (!isFieldManual('pcaEnabled') && typeof pca.enabled === 'boolean') {
      fsPatch.pcaEnabled = pca.enabled;
      mcpMarks['pcaEnabled'] = { value: pca.enabled, source: 'mcp', reason: 'MCP dimensionality reduction', contextFingerprint: fp };
    }
    if (!isFieldManual('pcaComponents') && typeof pca.components === 'number' && Number.isFinite(pca.components)) {
      fsPatch.pcaComponents = Math.min(5, Math.max(2, Math.round(pca.components)));
    }
    if (Object.keys(fsPatch).length > 0) {
      get().setFeatureSettings(fsPatch);
      updatedCount += Object.keys(fsPatch).length;
    }

    if (!isFieldManual('removeDuplicates') && typeof rawCfg.remove_duplicates === 'boolean') {
      get().setRemoveDuplicates(rawCfg.remove_duplicates);
      mcpMarks['removeDuplicates'] = { value: rawCfg.remove_duplicates, source: 'mcp', reason: 'Measured duplicates', contextFingerprint: fp };
      updatedCount += 1;
    }

    // Apply validated per-column overrides ONLY where not manually modified
    const curPreps = get().prepConfigs;
    Object.entries(colOverrides).forEach(([col, ov]) => {
      if (!ov || !curPreps[col]) return;
      const patch: Partial<ColumnPrepConfig> = {};
      if (!isFieldManual(`prepConfigs.${col}.imputation`) && typeof ov.imputation === 'string' && ['none', 'mean', 'median', 'mode', 'constant', 'knn', 'ffill', 'bfill', 'drop_rows', 'drop_column', 'missing_indicator'].includes(ov.imputation)) {
        patch.imputation = ov.imputation as ColumnPrepConfig['imputation'];
      }
      if (!isFieldManual(`prepConfigs.${col}.outlierTreatment`) && typeof ov.outlierTreatment === 'string' && ['keep', 'trim', 'cap', 'winsorize', 'transform', 'mark'].includes(ov.outlierTreatment)) {
        patch.outlierTreatment = ov.outlierTreatment as ColumnPrepConfig['outlierTreatment'];
      }
      if (!isFieldManual(`prepConfigs.${col}.encoding`) && typeof ov.encoding === 'string' && ['none', 'onehot', 'ordinal', 'frequency', 'target_oof', 'binary'].includes(ov.encoding)) {
        patch.encoding = ov.encoding as ColumnPrepConfig['encoding'];
      }
      if (!isFieldManual(`prepConfigs.${col}.scaling`) && typeof ov.scaling === 'string' && ['none', 'standard', 'minmax', 'robust', 'maxabs'].includes(ov.scaling)) {
        patch.scaling = ov.scaling as ColumnPrepConfig['scaling'];
      }
      if (!isFieldManual(`prepConfigs.${col}.transform`) && typeof ov.transform === 'string' && ['none', 'log1p', 'power', 'yeo_johnson', 'box_cox'].includes(ov.transform)) {
        patch.transform = ov.transform as ColumnPrepConfig['transform'];
      }
      if (Object.keys(patch).length > 0) {
        get().updateColumnPrep(col, patch);
        updatedCount += 1;
      }
    });

    // Auto-exclude ONLY confirmed leakage or invalid (constant) columns — never correlation alone!
    const targetCol = get().targetColumn;
    const rawAutoExclude = Array.isArray(rawCfg.auto_exclude_columns)
      ? rawCfg.auto_exclude_columns.filter((c): c is string => typeof c === 'string' && c.length > 0 && c !== targetCol)
      : [];
    const warnings = Array.isArray(rawCfg.review_warnings)
      ? rawCfg.review_warnings.filter((w): w is string => typeof w === 'string' && w.length > 0)
      : [];

    if (rawAutoExclude.length > 0) {
      set((s) => {
        const nextRoles = { ...s.columnRoles };
        const nextExcluded = new Set(s.excludedColumns);
        for (const col of rawAutoExclude) {
          if (col !== s.targetColumn && (col in nextRoles || s.datasetRows.some((r) => col in r))) {
            nextRoles[col] = 'Excluded';
            nextExcluded.add(col);
          }
        }
        return { columnRoles: nextRoles, excludedColumns: Array.from(nextExcluded) };
      });
    }

    set((prev) => ({
      configProvenance: { ...prev.configProvenance, ...mcpMarks },
      mcpPrepAppliedKey: contextKey || 'applied',
      mcpPrepStatus: {
        key: contextKey || 'applied',
        mode,
        message: updatedCount > 0 ? 'MCP recommended configuration applied.' : 'Manual overrides preserved; no fields overwritten.',
        autoExcluded: rawAutoExclude,
        warnings,
      },
      fittedFeatures: undefined,
    }));
    } finally {
      _isApplyingMcp = prevFlag;
    }
  },
  setMcpAutoMode: (mcpAutoMode) => set({ mcpAutoMode }),
  recordConfigProvenance: (field, value, source, reason = '', fingerprint = '') =>
    set((s) => ({
      configProvenance: {
        ...s.configProvenance,
        [field]: { value, source, reason, contextFingerprint: fingerprint },
      },
    })),
  cacheMcpResult: (cacheKey, entry) =>
    set((s) => ({
      mcpRecommendationCache: { ...s.mcpRecommendationCache, [cacheKey]: entry },
    })),
  clearManualProvenance: (fields) =>
    set((s) => {
      if (!fields || fields.length === 0) return { configProvenance: {} };
      const next = { ...s.configProvenance };
      for (const f of fields) delete next[f];
      return { configProvenance: next };
    }),
  applyMcpConfiguration: (
    step,
    mlCategory,
    result,
    contextKey,
    mode = 'deterministic_service',
    latencyMs = 0,
    summary = 'MCP configuration applied.',
    tool = '',
    options,
  ) => {
    const s = get();
    const prevFlag = _isApplyingMcp;
    _isApplyingMcp = true;
    try {
    const force = Boolean(options?.force);
    const fp = buildConfigFingerprint(s);
    const isManual = (field: string) => !force && s.configProvenance[field]?.source === 'manual';
    if (!s.mcpAutoMode && !force) {
      set((prev) => ({
        mcpStepAppliedKeys: { ...prev.mcpStepAppliedKeys, [step]: contextKey },
        mcpStepStatuses: {
          ...prev.mcpStepStatuses,
          [step]: { key: contextKey, tool, mode, latencyMs, summary: 'Manual mode active — MCP suggestions cached without overwriting fields.', reasons: [], warnings: [] },
        },
      }));
      return;
    }
    const reasons: string[] = [];
    const warnings: string[] = [];
    const VALID_STRATEGIES = new Set<SplitStrategy>(['kfold', 'stratified_kfold', 'group_kfold', 'repeated_kfold', 'timeseries_split']);
    const VALID_CATEGORIES = new Set<MLCategory>(['regression', 'classification', 'clustering', 'anomaly_detection', 'forecasting', 'recommendation']);
    const markMcp = (field: string, value: unknown, reason: string) => {
      set((prev) => ({
        configProvenance: {
          ...prev.configProvenance,
          [field]: { value, source: 'mcp', reason, contextFingerprint: fp },
        },
      }));
    };

    const recordStatus = () => {
      set((prev) => ({
        mcpStepAppliedKeys: { ...prev.mcpStepAppliedKeys, [step]: contextKey },
        mcpStepStatuses: {
          ...prev.mcpStepStatuses,
          [step]: {
            key: contextKey,
            tool,
            mode,
            latencyMs,
            summary,
            reasons,
            warnings,
          },
        },
      }));
    };

    if (step === 1) {
      const recCat = typeof result.ml_category === 'string' && VALID_CATEGORIES.has(result.ml_category as MLCategory)
        ? (result.ml_category as MLCategory)
        : undefined;
      if (recCat && !s.categoryLockedFromGeneric && !isManual('mlCategory') && recCat !== s.mlCategory) {
        get().setMLCategory(recCat);
        markMcp('mlCategory', recCat, 'MCP problem-type detection');
        reasons.push(`Selected ML category '${recCat.replace('_', ' ')}'.`);
      } else if (recCat) {
        reasons.push(isManual('mlCategory') ? `Preserved manual ML category '${s.mlCategory.replace('_', ' ')}'.` : `Confirmed ML category '${recCat.replace('_', ' ')}'.`);
      }
      if (Array.isArray(result.reasons)) {
        reasons.push(...result.reasons.filter((x): x is string => typeof x === 'string').slice(0, 3));
      }
      recordStatus();
      return;
    }

    if (step === 2) {
      const constCols = Array.isArray(result.constant_columns)
        ? result.constant_columns.filter((c): c is string => typeof c === 'string')
        : [];
      const rowCols = Object.keys(s.datasetRows[0] || {});
      if (s.selectedDatasetColumns.length === 0 && rowCols.length > 0) {
        const compatible = rowCols.filter((c) => !constCols.includes(c));
        set({ selectedDatasetColumns: compatible });
        reasons.push(`Selected ${compatible.length} compatible column(s).`);
      }
      if (typeof result.rows === 'number' && typeof result.columns === 'number') {
        reasons.push(`${result.rows.toLocaleString()} rows × ${result.columns} cols · ${Number(result.missing_cells || 0)} missing cells.`);
      }
      if (constCols.length > 0) warnings.push(`Constant column(s): ${constCols.join(', ')}`);
      recordStatus();
      return;
    }

    if (step === 3) {
      const strat = typeof result.recommended_strategy === 'string' && VALID_STRATEGIES.has(result.recommended_strategy as SplitStrategy)
        ? (result.recommended_strategy as SplitStrategy)
        : undefined;
      const folds = typeof result.recommended_cv_folds === 'number' && Number.isFinite(result.recommended_cv_folds)
        ? Math.max(2, Math.min(10, Math.round(result.recommended_cv_folds)))
        : undefined;
      const split = (result.recommended_split && typeof result.recommended_split === 'object' ? result.recommended_split : null) as Record<string, unknown> | null;
      const patch: Parameters<AutoMLStore['setTrainingSettings']>[0] = {};
      if (strat && !isManual('splitStrategy')) {
        patch.splitStrategy = mlCategory === 'forecasting' ? 'timeseries_split' : strat;
        markMcp('splitStrategy', patch.splitStrategy, String(result.reason || 'MCP validation strategy'));
      }
      if (folds && !isManual('cvFolds')) {
        patch.cvFolds = folds;
        markMcp('cvFolds', folds, 'MCP fold recommendation');
      }
      if (split && !isManual('splitRatios') && typeof split.train_pct === 'number' && typeof split.val_pct === 'number' && typeof split.test_pct === 'number') {
        patch.trainPct = split.train_pct;
        patch.valPct = split.val_pct;
        patch.testPct = split.test_pct;
        markMcp('splitRatios', split, 'MCP split ratios');
      }
      if (Object.keys(patch).length > 0) {
        get().setTrainingSettings(patch);
        reasons.push(`Applied ${patch.splitStrategy || s.splitStrategy} (${patch.cvFolds || s.cvFolds}-fold).`);
      }
      if (typeof result.reason === 'string') reasons.push(result.reason);
      recordStatus();
      return;
    }

    if (step === 4) {
      // Auto-exclude ONLY confirmed leakage / identifier / constant columns — NEVER correlation alone!
      const findings = Array.isArray(result.leakage_findings)
        ? (result.leakage_findings as Array<Record<string, unknown>>)
        : [];
      const autoExcluded: string[] = [];
      for (const f of findings) {
        const feat = String(f.feature || '');
        if (!feat || feat === s.targetColumn) continue;
        const ftype = String(f.type || '').toLowerCase();
        const sev = String(f.severity || '').toLowerCase();
        const metric = Number(f.metric || 0);
        const confirmed =
          ftype.includes('identifier') ||
          ftype.includes('id_column') ||
          ftype.includes('constant') ||
          ftype.includes('duplicate_target') ||
          ftype.includes('direct_leakage') ||
          ftype.includes('perfect') ||
          (ftype.includes('leakage') && metric >= 0.98 && sev === 'high');
        if (confirmed) {
          get().setColumnRole(feat, 'Excluded');
          autoExcluded.push(feat);
        } else {
          warnings.push(`Review '${feat}' (${String(f.type || 'association')}): ${String(f.message || 'domain check required')}`);
        }
      }
      const corrPairs = Array.isArray(result.high_correlation_pairs) ? result.high_correlation_pairs : [];
      if (corrPairs.length > 0) {
        warnings.push(`${corrPairs.length} high-correlation pair(s) flagged for review (not auto-excluded).`);
      }
      if (autoExcluded.length > 0) {
        reasons.push(`Auto-excluded confirmed leakage/invalid column(s): ${autoExcluded.join(', ')}.`);
      } else {
        reasons.push('No confirmed leakage or invalid columns auto-excluded.');
      }
      if (Array.isArray(result.recommended_algorithms) && result.recommended_algorithms.length > 0) {
        reasons.push(`Recommended for ${mlCategory.replace('_', ' ')}: ${(result.recommended_algorithms as string[]).join(', ')}.`);
      }
      recordStatus();
      return;
    }

    if (step === 5) {
      get().applyMcpPreprocessingConfig(result, contextKey, mode);
      const prepSt = get().mcpPrepStatus;
      if (prepSt?.autoExcluded.length) {
        reasons.push(`Auto-excluded confirmed invalid/leakage: ${prepSt.autoExcluded.join(', ')}.`);
      } else {
        reasons.push('Global preprocessing, transforms, feature selection & PCA configured.');
      }
      if (prepSt?.warnings.length) warnings.push(...prepSt.warnings);
      recordStatus();
      return;
    }

    if (step === 6) {
      const p = (result.parameters && typeof result.parameters === 'object' ? result.parameters : {}) as Record<string, unknown>;
      const supported = getSupportedAlgorithmsForCategory(mlCategory, s.backendCapabilities, s.backendHealth);
      const rawAlgos = Array.isArray(p.algorithms) ? p.algorithms.filter((x): x is string => typeof x === 'string') : [];
      const safeAlgos = rawAlgos.filter((id) => (supported.length ? supported.includes(id) : true));
      const hasLabel = Boolean(s.targetColumn && !s.excludedColumns.includes(s.targetColumn));
      const safeMetric = typeof p.optimization_metric === 'string'
        ? getSupportedMetricOrDefault(mlCategory, p.optimization_metric as OptimizationMetricId, hasLabel)
        : s.optimizationMetric;
      const patch: Parameters<AutoMLStore['setTrainingSettings']>[0] = {};
      if (!isManual('optimizationMetric')) {
        patch.optimizationMetric = safeMetric;
        markMcp('optimizationMetric', safeMetric, 'MCP category metric');
      }
      if (typeof p.split_strategy === 'string' && VALID_STRATEGIES.has(p.split_strategy as SplitStrategy) && !isManual('splitStrategy')) {
        patch.splitStrategy = mlCategory === 'forecasting' ? 'timeseries_split' : (p.split_strategy as SplitStrategy);
        markMcp('splitStrategy', patch.splitStrategy, 'MCP split strategy');
      }
      if (typeof p.cv_folds === 'number' && Number.isFinite(p.cv_folds) && !isManual('cvFolds')) {
        patch.cvFolds = Math.max(2, Math.min(10, Math.round(p.cv_folds)));
        markMcp('cvFolds', patch.cvFolds, 'Resource-aware CV folds');
      }
      if (!isManual('splitRatios') && typeof p.train_pct === 'number' && typeof p.val_pct === 'number' && typeof p.test_pct === 'number') {
        patch.trainPct = p.train_pct;
        patch.valPct = p.val_pct;
        patch.testPct = p.test_pct;
      }
      if (typeof p.optuna_enabled === 'boolean' && !isManual('optunaEnabled')) {
        patch.optunaEnabled = p.optuna_enabled && Boolean(s.backendHealth?.optuna_available ?? true);
        markMcp('optunaEnabled', patch.optunaEnabled, 'Resource-aware Optuna toggle');
      }
      if (typeof p.optuna_trials === 'number' && Number.isFinite(p.optuna_trials) && !isManual('optunaTrials')) {
        patch.optunaTrials = Math.max(2, Math.round(p.optuna_trials));
      }
      if (typeof p.timeout_sec === 'number' && Number.isFinite(p.timeout_sec) && !isManual('timeoutSec')) {
        patch.timeoutSec = Math.max(30, Math.round(p.timeout_sec));
      }
      if (Object.keys(patch).length > 0) get().setTrainingSettings(patch);
      if (
        !isManual('regularization') &&
        (typeof p.tree_max_depth === 'number' ||
          typeof p.tree_min_samples_leaf === 'number' ||
          typeof p.reg_l2_lambda === 'number' ||
          typeof p.tree_subsample === 'number')
      ) {
        get().setRegularization({
          regPreset: 'custom',
          ...(typeof p.tree_max_depth === 'number' ? { treeMaxDepth: p.tree_max_depth } : {}),
          ...(typeof p.tree_min_samples_leaf === 'number' ? { treeMinSamplesLeaf: p.tree_min_samples_leaf } : {}),
          ...(typeof p.reg_l2_lambda === 'number' ? { regL2Lambda: p.reg_l2_lambda } : {}),
          ...(typeof p.tree_subsample === 'number' ? { treeSubsample: p.tree_subsample } : {}),
        });
        markMcp('regularization', { depth: p.tree_max_depth, min_leaf: p.tree_min_samples_leaf, l2: p.reg_l2_lambda }, 'MCP regularization plan');
      }
      if (mlCategory === 'classification' && typeof p.imbalance_method === 'string' && !isManual('imbalanceMethod')) {
        const VALID_IMB = new Set<ImbalanceMethod>(['none', 'class_weight', 'oversample', 'undersample', 'smote', 'threshold']);
        if (VALID_IMB.has(p.imbalance_method as ImbalanceMethod)) {
          get().setImbalanceMethod(p.imbalance_method as ImbalanceMethod);
          markMcp('imbalanceMethod', p.imbalance_method, 'MCP class imbalance check');
        }
      }
      // Dependency-aware scaling check for selected algorithms
      if (!isManual('globalPrep.scaling') && safeAlgos.some((a) => DISTANCE_OR_LINEAR_ALGORITHMS.has(a)) && get().globalPrep.scaling === 'none') {
        get().setGlobalPrep({ scaling: 'standard' });
        markMcp('globalPrep.scaling', 'standard', 'Required for linear/distance/kernel candidates');
        reasons.push('Enabled standard scaling for linear/distance/kernel algorithms.');
      }
      if (safeAlgos.length > 0 && !isManual('selectedAlgorithms')) {
        set({ selectedAlgorithms: safeAlgos as AlgorithmId[], lastTrainError: null });
        markMcp('selectedAlgorithms', safeAlgos, 'MCP category algorithms');
        reasons.push(`Selected ${safeAlgos.length} algorithm(s): ${safeAlgos.join(', ')}.`);
      } else if (isManual('selectedAlgorithms')) {
        reasons.push(`Preserved manual algorithm selection (${s.selectedAlgorithms.join(', ')}).`);
      }
      if (Array.isArray(result.reasons)) {
        reasons.push(...result.reasons.filter((x): x is string => typeof x === 'string').slice(0, 3));
      }
      recordStatus();
      return;
    }

    if (step === 7) {
      // Highlight recommended candidate ONLY — never finalize champion or consume holdout automatically!
      const rec = (result.recommended_champion && typeof result.recommended_champion === 'object'
        ? result.recommended_champion
        : null) as Record<string, unknown> | null;
      if (rec && typeof rec.name === 'string') {
        const runId = String(rec.run_id || rec.model_run_id || '');
        const metric = String(rec.metric || '');
        const value = Number(rec.value);
        set({
          mcpRecommendedCandidate: {
            jobId: s.activeJobId || '',
            runId,
            name: rec.name,
            metric,
            value: Number.isFinite(value) ? value : 0,
            reason: typeof result.reason === 'string' ? result.reason : undefined,
          },
        });
        if (mlCategory === 'regression') {
          const match = s.leaderboardModels.find((m) => (runId && m.runId === runId) || m.name === rec.name);
          if (match) get().setSelectedModelId(match.id);
        }
        reasons.push(`Highlighted best candidate: ${rec.name}${metric && Number.isFinite(value) ? ` (${metric}=${value.toFixed(4)})` : ''}.`);
      }
      if (typeof result.health === 'string') {
        reasons.push(`Health: ${result.health}${result.explanation ? ` — ${String(result.explanation)}` : ''}`);
      }
      recordStatus();
      return;
    }

    if (step === 8) {
      // Populate eligibility status ONLY — never auto-approve or auto-deploy!
      const eligible = Boolean(result.eligible);
      const rs = Array.isArray(result.reasons) ? result.reasons.filter((x): x is string => typeof x === 'string') : [];
      const modelId = String(result.registered_model_id || '');
      const modelName = String(result.model_name || '');
      const version = String(result.version || '');
      set({
        mcpGovernanceStatus: {
          modelId,
          modelName,
          version,
          eligible,
          reasons: rs,
          checks: result.checks && typeof result.checks === 'object' ? (result.checks as Record<string, boolean>) : undefined,
        },
      });
      reasons.push(eligible ? 'Eligible for Production deployment.' : 'Not yet eligible for Production.');
      if (!eligible && rs.length > 0) warnings.push(...rs);
      recordStatus();
      return;
    }

    // Step 9 — Review
    if (typeof result.answer === 'string' && result.answer.trim()) {
      reasons.push(result.answer.trim().slice(0, 320));
    } else if (summary) {
      reasons.push(summary);
    }
    recordStatus();
    } finally {
      _isApplyingMcp = prevFlag;
    }
  },
  toggleEngineeredFeature: (id) =>
    set((s) => ({ engineeredFeatures: s.engineeredFeatures.map((f) => (f.id === id ? { ...f, enabled: !f.enabled } : f)), fittedFeatures: undefined })),
  addEngineeredFeature: (feat) => set((s) => ({ engineeredFeatures: [...s.engineeredFeatures, feat], fittedFeatures: undefined })),

  setTrainingSettings: (patch) =>
    set((s) => ({
      ...patch,
      ...(!_isApplyingMcp
        ? {
            configProvenance: {
              ...s.configProvenance,
              ...Object.fromEntries(
                Object.keys(patch).map((k) => {
                  const key = k === 'trainPct' || k === 'valPct' || k === 'testPct' ? 'splitRatios' : k;
                  return [key, { value: patch[k as keyof typeof patch], source: 'manual' as ConfigSource, reason: 'User override', contextFingerprint: buildConfigFingerprint(s) }];
                }),
              ),
            },
          }
        : {}),
    })),
  toggleAlgorithm: (id) =>
    set((s) => {
      const nextAlgos = s.selectedAlgorithms.includes(id)
        ? s.selectedAlgorithms.length > 1 ? s.selectedAlgorithms.filter((a) => a !== id) : s.selectedAlgorithms
        : [...s.selectedAlgorithms, id];
      return {
        selectedAlgorithms: nextAlgos,
        ...(!_isApplyingMcp
          ? {
              configProvenance: {
                ...s.configProvenance,
                selectedAlgorithms: { value: nextAlgos, source: 'manual' as ConfigSource, reason: 'User override', contextFingerprint: buildConfigFingerprint(s) },
              },
            }
          : {}),
      };
    }),
  updateAlgoParam: (id, param, value) =>
    set((s) => ({ algoParams: { ...s.algoParams, [id]: { ...(s.algoParams[id] || {}), [param]: value } } })),

  actOnRecommendation: (id, action) =>
    set((s) => {
      const targetRec = s.recommendations.find((r) => r.id === id);
      let nextExcluded = s.excludedColumns;
      let nextRoles = s.columnRoles;
      let nextPrep = s.prepConfigs;
      let nextDepth = s.treeMaxDepth;
      let nextLeaf = s.treeMinSamplesLeaf;

      if (action === 'accepted' && targetRec?.applyPayload) {
        const p = targetRec.applyPayload;
        if (p.type === 'exclude_column' && p.column) {
          nextExcluded = Array.from(new Set([...nextExcluded, p.column]));
          nextRoles = { ...nextRoles, [p.column]: 'Excluded' };
        } else if (p.type === 'set_imputation' && p.column && p.value) {
          nextPrep = { ...nextPrep, [p.column]: { ...nextPrep[p.column], imputation: p.value as ColumnPrepConfig['imputation'] } };
        } else if (p.type === 'set_outlier' && p.column && p.value) {
          nextPrep = { ...nextPrep, [p.column]: { ...nextPrep[p.column], outlierTreatment: p.value as ColumnPrepConfig['outlierTreatment'] } };
        } else if (p.type === 'set_max_depth' && p.value) {
          nextDepth = Number(p.value);
          nextLeaf = 5;
        }
      }
      return {
        recommendations: s.recommendations.map((r) => (r.id === id ? { ...r, status: action } : r)),
        excludedColumns: nextExcluded,
        columnRoles: nextRoles,
        prepConfigs: nextPrep,
        treeMaxDepth: nextDepth,
        treeMinSamplesLeaf: nextLeaf,
      };
    }),

  setSelectedModelId: (selectedModelId) => set({ selectedModelId }),
  setRankingMetric: (rankingMetric) => set({ rankingMetric }),
  setChampionPriority: (championPriority) => set({ championPriority }),
  setHealthThresholds: (healthGapThreshold, healthLowScoreThreshold) => set({ healthGapThreshold, healthLowScoreThreshold }),
  setBiasVarianceIterations: (biasVarianceIterations) => set({ biasVarianceIterations }),
  setDecisionThreshold: (decisionThreshold) => set({ decisionThreshold }),

  refreshChampionState: async (jobId) => {
    const s = get();
    const targetJobId =
      jobId ||
      s.activeJobId ||
      s.classificationRun?.id ||
      (s.categoryRunResult?.data as { job_id?: string } | undefined)?.job_id ||
      s.experimentRuns.find((r) => r.problemType === s.mlCategory)?.id;
    if (!targetJobId) return;
    try {
      const st = await api.getChampionState(targetJobId);
      const matched = st.champion
        ? s.leaderboardModels.find((m) => m.runId === st.champion?.model_run_id)
        : undefined;
      set({
        championModelId: matched?.id ?? st.champion?.model_run_id ?? null,
        championFinalized: st.finalized,
        holdoutStatus: st.holdout_status,
        holdoutError: st.holdout_error || '',
        holdoutFingerprint: st.holdout_fingerprint || '',
        holdoutConsumed: st.holdout_consumed,
        finalTestEvaluated: st.holdout_evaluated,
        finalTestMetrics: st.holdout_metrics,
        leaderboardModels: s.leaderboardModels.map((m) => ({
          ...m,
          isChampion: matched ? m.id === matched.id : false,
          approvalStatus: matched && m.id === matched.id ? 'Champion' : m.approvalStatus === 'Champion' ? 'Candidate' : m.approvalStatus,
        })),
      });
    } catch {
      // keep honest current state if backend unavailable
    }
  },

  nominateChampion: async (id, jobIdOverride) => {
    const s = get();
    const model = s.leaderboardModels.find((m) => m.id === id);
    const jobId = jobIdOverride || s.experimentRuns.find((r) => r.problemType === s.mlCategory && r.id === s.activeJobId)?.id || s.experimentRuns[0]?.id;
    if (!model || !jobId) return;
    try {
      await api.selectChampion({
        training_job_id: jobId,
        model_run_id: model.runId,
        model_name: model.name,
        priority: s.championPriority,
      });
      set({
        championModelId: id,
        championFinalized: false,
        holdoutStatus: 'locked',
        holdoutError: '',
        apiError: null,
        workflowStatus: 'Champion Selected',
        leaderboardModels: s.leaderboardModels.map((m) => ({
          ...m,
          isChampion: m.id === id,
          approvalStatus: m.id === id ? 'Champion' : m.approvalStatus === 'Champion' ? 'Candidate' : m.approvalStatus,
        })),
      });
      await get().refreshChampionState(jobId);
    } catch (err) {
      set({ apiError: err instanceof Error ? err.message : String(err) });
    }
  },

  finalizeChampion: async (jobIdOverride) => {
    const s = get();
    const model = s.leaderboardModels.find((m) => m.id === s.championModelId);
    const jobId = jobIdOverride || s.experimentRuns.find((r) => r.problemType === s.mlCategory && r.id === s.activeJobId)?.id || s.experimentRuns[0]?.id;
    if (!model || !jobId) return;
    try {
      const res = await api.finalizeChampion({
        training_job_id: jobId,
        model_run_id: model.runId,
      });
      set({
        championFinalized: res.finalized,
        holdoutStatus: res.holdout_status,
        holdoutConsumed: res.holdout_consumed,
        holdoutError: '',
        apiError: null,
      });
      await get().refreshChampionState(jobId);
    } catch (err) {
      set({ apiError: err instanceof Error ? err.message : String(err) });
    }
  },

  rejectCandidate: (id) =>
    set((s) => ({
      leaderboardModels: s.leaderboardModels.map((m) => (m.id === id ? { ...m, approvalStatus: 'Rejected', isChampion: false } : m)),
    })),

  runFinalTestEvaluation: async (jobIdOverride) => {
    const s = get();
    const model = s.leaderboardModels.find((m) => m.id === s.championModelId);
    const jobId = jobIdOverride || s.experimentRuns.find((r) => r.problemType === s.mlCategory && r.id === s.activeJobId)?.id || s.experimentRuns[0]?.id;
    if (!model || !jobId) return;
    set({ holdoutStatus: 'evaluating', holdoutError: '', apiError: null });
    try {
      const res = await api.evaluateHoldout(jobId, model.runId);
      set({
        finalTestEvaluated: true,
        holdoutConsumed: true,
        holdoutStatus: res.holdout_status || 'completed',
        holdoutFingerprint: res.holdout_fingerprint || '',
        holdoutError: '',
        finalTestMetrics: res,
        apiError: null,
      });
      await get().refreshChampionState(jobId);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      set({ holdoutStatus: 'failed', holdoutError: msg, apiError: msg });
    }
  },
}));
