import { create } from 'zustand';
import { api, API_BASE, type BackendHealth, type RealTrainResponse, type ClassificationCandidate } from '../services/apiClient';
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

export type DataIntelligenceTab = 'eda' | 'correlation' | 'preprocessing' | 'feature-engineering';
export type ModelInspectTab = 'performance' | 'health' | 'explainability' | 'diagnostics' | 'improvement' | 'run-details';

export interface AutoMLStore {
  backendConnected: boolean;
  backendHealth: BackendHealth | null;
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
  optimizationMetric: 'r2' | 'rmse' | 'mae' | 'neg_mse';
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
  activeJobStatus: 'idle' | 'running' | 'completed' | 'cancelled' | 'failed';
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
  holdoutStatus: 'locked' | 'evaluating' | 'completed' | 'failed';
  holdoutError: string;
  holdoutFingerprint: string;
  holdoutConsumed: boolean;
  finalTestEvaluated: boolean;
  finalTestMetrics: {
    r2: number;
    rmse: number;
    mae: number;
    n_rows?: number;
    note: string;
    holdout_fingerprint?: string;
    mlflow_logged?: boolean;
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
  executeRealTraining: (label?: string) => Promise<void>;
  cancelActiveTraining: () => Promise<void>;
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
  nominateChampion: (id: string) => Promise<void>;
  finalizeChampion: () => Promise<void>;
  refreshChampionState: (jobId?: string) => Promise<void>;
  rejectCandidate: (id: string) => void;
  runFinalTestEvaluation: () => Promise<void>;
}

const DEFAULT_PREP_CONFIGS: Record<string, ColumnPrepConfig> = {};

const DEFAULT_ROLES: Record<string, ColumnRole> = {};

let pollTimer: number | null = null;

export const useAutoMLStore = create<AutoMLStore>((set, get) => ({
  backendConnected: false,
  backendHealth: null,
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
      const health = await api.health();
      set((s) => {
        const pool = s.mlCategory === 'classification'
          ? (health.supported_classifiers ?? [])
          : s.mlCategory === 'regression'
            ? (health.supported_algorithms ?? [])
            : [];
        const filtered = pool.length ? s.selectedAlgorithms.filter((a) => pool.includes(a)) : s.selectedAlgorithms;
        const fallback = s.mlCategory === 'classification'
          ? (['logistic_regression', 'decision_tree', 'random_forest'] as AlgorithmId[])
          : s.mlCategory === 'regression'
            ? (['ridge', 'decision_tree', 'random_forest'] as AlgorithmId[])
            : s.selectedAlgorithms;
        return {
          backendConnected: true,
          backendHealth: health,
          apiError: null,
          selectedAlgorithms: pool.length && filtered.length === 0 ? fallback.filter((a) => pool.includes(a)) : filtered,
        };
      });
    } catch (err) {
      set({
        backendConnected: false,
        backendHealth: null,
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
      const classifier = res.runs.find(r => r.problemType === 'classification' &&
        r.tableName === current.selectedTable && r.targetColumn === current.targetColumn);
      const mappedRuns: TrainingRunSnapshot[] = res.runs.filter(r => r.problemType !== 'classification').map((r) => ({
        id: r.id,
        label: r.label,
        createdAt: r.createdAt,
        experimentId: r.experimentId,
        datasetVersion: r.datasetVersion,
        featureCount: r.featureCount,
        excludedFeatures: r.excludedFeatures,
        validationStrategy: get().splitStrategy,
        durationMs: r.durationMs,
        bestModel: r.bestModel,
        bestR2: r.bestR2,
        bestRmse: r.bestRmse,
        bestMae: r.bestMae,
        baselineR2: (r.models as ModelCandidateResult[]).find((m) => m.isBaseline)?.r2 ?? 0,
        generalizationGap: r.generalizationGap,
        cvStd: r.cvStd,
        hyperparameterNotes: `${r.engine} · ${r.hyperparameterNotes} · MLflow=${r.mlflowEnabled}`,
        isDemoReference: false,
        models: r.models as ModelCandidateResult[],
      }));
      const latest = current.mlCategory === 'classification' ? undefined : mappedRuns[0];
      const completed = current.mlCategory === 'classification' ? !!classifier : !!latest;
      set((s) => ({
        experimentRuns: mappedRuns,
        classificationRun: classifier ? { id: classifier.id, models: classifier.models as ClassificationCandidate[] } : undefined,
        leaderboardModels: latest?.models ?? [],
        selectedModelId: latest?.models?.some((m) => m.id === s.selectedModelId)
          ? s.selectedModelId
          : latest?.models?.[0]?.id ?? '',
        trainingElapsedMs: latest?.durationMs ?? 0,
        trainingRunComplete: completed,
        workflowStatus: completed ? 'Evaluated' : 'Draft',
      }));
      if (latest?.id) {
        await get().refreshChampionState(latest.id);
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

  executeRealTraining: async (label = 'ProvAI Live Training Run') => {
    const s = get();
    if (!s.backendConnected) {
      set({ lastTrainError: `Backend unavailable. Start FastAPI (${API_BASE}) before training.` });
      return;
    }
    if (pollTimer) {
      window.clearInterval(pollTimer);
      pollTimer = null;
    }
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
      const classification = s.mlCategory === 'classification';
      const snapshot = s.uploadedSnapshot;
      const snapId =
        snapshot &&
        snapshot.connection === s.selectedConnectionId &&
        snapshot.schema === s.selectedSchema &&
        snapshot.table === s.selectedTable &&
        !s.rowFilterSql.trim() &&
        !s.customSqlMode &&
        s.samplingStrategy === 'none'
          ? snapshot.id
          : undefined;

      // Category-aware dispatch for all 6 genuine ML categories
      if (s.mlCategory === 'clustering') {
        const res = await api.runClustering({
          connection_id: s.selectedConnectionId,
          schema_name: s.selectedSchema,
          table_name: s.selectedTable,
          snapshot_id: snapId,
          selected_columns: s.selectedDatasetColumns,
          excluded_columns: s.excludedColumns,
          algorithms: s.selectedAlgorithms.length ? s.selectedAlgorithms : undefined,
          n_clusters: 3,
          random_seed: s.randomSeed,
          optuna_enabled: s.optunaEnabled,
          optuna_trials: s.optunaTrials,
          prep_configs: s.prepConfigs,
          feature_engineering: {
            ...s.featureEng,
            derived: s.engineeredFeatures,
            selection: s.featureSelectionMethod,
          },
        });
        set({
          isTraining: false,
          activeJobId: res.job_id || '',
          activeJobStatus: 'completed',
          activeJobStage: 'Completed',
          activeJobProgress: 100,
          trainingRunComplete: true,
          workflowStatus: 'Evaluated',
          categoryRunResult: { category: 'clustering', data: res },
          trainingLogs: [`Clustering completed: job=${res.job_id || 'n/a'}, ${res.models.length} algorithm(s) across ${res.rows} rows (metric=${res.optimization_metric || 'silhouette'}, optuna=${s.optunaEnabled}, snapshot ${res.dataset_snapshot_id || 'auto'}).`],
        });
        return;
      }
      if (s.mlCategory === 'anomaly_detection') {
        const anomMetric = s.targetColumn && ['f1', 'pr_auc'].includes(s.optimizationMetric) ? s.optimizationMetric : undefined;
        const res = await api.runAnomaly({
          connection_id: s.selectedConnectionId,
          schema_name: s.selectedSchema,
          table_name: s.selectedTable,
          snapshot_id: snapId,
          selected_columns: s.selectedDatasetColumns,
          excluded_columns: s.excludedColumns,
          algorithms: s.selectedAlgorithms.length ? s.selectedAlgorithms : undefined,
          contamination: 0.05,
          random_seed: s.randomSeed,
          optuna_enabled: s.optunaEnabled,
          optuna_trials: s.optunaTrials,
          label_column: s.targetColumn || undefined,
          optimization_metric: anomMetric,
        });
        set({
          isTraining: false,
          activeJobId: res.job_id || '',
          activeJobStatus: 'completed',
          activeJobStage: 'Completed',
          activeJobProgress: 100,
          trainingRunComplete: true,
          workflowStatus: 'Evaluated',
          categoryRunResult: { category: 'anomaly_detection', data: res },
          trainingLogs: [`Anomaly detection completed: job=${res.job_id || 'n/a'}, ${res.models.length} algorithm(s) across ${res.rows} rows (metric=${res.optimization_metric || 'unsupervised_score_margin'}, labeled=${Boolean(res.labeled_evaluation)}, optuna=${s.optunaEnabled}).`],
        });
        return;
      }
      if (s.mlCategory === 'forecasting') {
        if (!s.timeColumn || !s.targetColumn) {
          throw new Error('Forecasting requires both a Time column and a Target column.');
        }
        const fcMetric = (['rmse', 'mae', 'smape'].includes(s.optimizationMetric) ? s.optimizationMetric : 'rmse') as 'rmse' | 'mae' | 'smape';
        const res = await api.runForecasting({
          connection_id: s.selectedConnectionId,
          schema_name: s.selectedSchema,
          table_name: s.selectedTable,
          snapshot_id: snapId,
          time_column: s.timeColumn,
          target_column: s.targetColumn,
          algorithms: s.selectedAlgorithms.length ? s.selectedAlgorithms : undefined,
          n_lags: 4,
          horizon: 3,
          cv_folds: Math.min(5, Math.max(2, s.cvFolds)),
          test_size: s.testPct / 100,
          random_seed: s.randomSeed,
          optuna_enabled: s.optunaEnabled,
          optuna_trials: s.optunaTrials,
          optimization_metric: fcMetric,
        });
        set({
          isTraining: false,
          activeJobId: res.job_id || '',
          activeJobStatus: 'completed',
          activeJobStage: 'Completed',
          activeJobProgress: 100,
          trainingRunComplete: true,
          workflowStatus: 'Evaluated',
          categoryRunResult: { category: 'forecasting', data: res },
          trainingLogs: [`Forecasting completed: job=${res.job_id || 'n/a'}, ${res.models.length} model(s), horizon=${res.horizon}, metric=${res.optimization_metric || fcMetric}, optuna=${s.optunaEnabled}, MLflow exp=${res.experiment_id}.`],
        });
        return;
      }
      if (s.mlCategory === 'recommendation') {
        if (!s.entityIdColumn || !s.itemColumn) {
          throw new Error('Recommendation requires both a User ID column and an Item column.');
        }
        const recMetric = (['ndcg_at_k', 'recall_at_k'].includes(s.optimizationMetric) ? s.optimizationMetric : 'ndcg_at_k') as 'ndcg_at_k' | 'recall_at_k';
        const res = await api.runRecommendation({
          connection_id: s.selectedConnectionId,
          schema_name: s.selectedSchema,
          table_name: s.selectedTable,
          snapshot_id: snapId,
          user_column: s.entityIdColumn,
          item_column: s.itemColumn,
          rating_column: s.targetColumn || undefined,
          algorithms: s.selectedAlgorithms.length ? s.selectedAlgorithms : undefined,
          top_k: 5,
          random_seed: s.randomSeed,
          optuna_enabled: s.optunaEnabled,
          optuna_trials: s.optunaTrials,
          optimization_metric: recMetric,
        });
        set({
          isTraining: false,
          activeJobId: res.job_id || '',
          activeJobStatus: 'completed',
          activeJobStage: 'Completed',
          activeJobProgress: 100,
          trainingRunComplete: true,
          workflowStatus: 'Evaluated',
          categoryRunResult: { category: 'recommendation', data: res },
          trainingLogs: [`Recommendation completed: job=${res.job_id || 'n/a'}, ${res.models.length} model(s), top_k=${res.top_k}, metric=${res.optimization_metric || recMetric}, optuna=${s.optunaEnabled}, MLflow exp=${res.experiment_id}.`],
        });
        return;
      }

      if (!classification && s.mlCategory !== 'regression') {
        throw new Error(`Unsupported ML category: ${s.mlCategory}`);
      }
      const supported = classification ? health.supported_classifiers : health.supported_algorithms;
      const allowedStrategies = ['kfold', 'stratified_kfold', 'group_kfold', 'repeated_kfold', 'timeseries_split'];
      if (!allowedStrategies.includes(s.splitStrategy)) {
        throw new Error(`Unsupported validation strategy '${s.splitStrategy}'.`);
      }
      let validAlgos: string[] = s.selectedAlgorithms.filter((a) => supported.includes(a));
      if (!validAlgos.length) {
        const defaults = classification
          ? ['logistic_regression', 'decision_tree', 'random_forest', 'gradient_boosting']
          : ['linear_regression', 'ridge', 'decision_tree', 'random_forest', 'gradient_boosting'];
        validAlgos = defaults.filter((a) => supported.includes(a));
        if (!validAlgos.length) validAlgos = supported.slice(0, 3);
        if (!validAlgos.length) {
          set({
            isTraining: false,
            activeJobStatus: 'failed',
            lastTrainError: `Unsupported or empty algorithm selection. Available: ${supported.join(', ')}`,
          });
          return;
        }
        set({ selectedAlgorithms: validAlgos as AlgorithmId[] });
      }

      const startRes = await api.startTraining({
        classification,
        snapshot_id: snapId,
        connection_id: s.selectedConnectionId,
        schema_name: s.selectedSchema,
        table_name: s.selectedTable,
        dataset_name: s.datasetName || s.selectedTable,
        selected_columns: s.selectedDatasetColumns,
        row_filter_sql: s.rowFilterSql,
        custom_sql: s.customSqlMode ? s.customSqlText : '',
        sample_size: s.samplingStrategy !== 'none' ? s.sampleSize : 0,
        target_column: s.targetColumn,
        excluded_columns: s.excludedColumns,
        prep_configs: s.prepConfigs,
        feature_engineering: {
          ...s.featureEng, derived: s.engineeredFeatures, selection: s.featureSelectionMethod,
          k: s.selectionK, threshold: s.selectionThreshold ?? 0,
          pcaEnabled: s.pcaEnabled, pcaComponents: s.pcaComponents, corrThreshold: s.corrThreshold,
        },
        algorithms: validAlgos,
        training_mode: s.trainingMode,
        cv_folds: s.cvFolds,
        validation_strategy: s.splitStrategy,
        group_column: s.entityIdColumn || '',
        time_column: s.timeColumn || '',
        test_size: s.testPct / 100,
        val_size: s.valPct / 100,
        random_seed: s.randomSeed,
        shuffle_split: s.shuffleSplit,
        remove_duplicates: s.removeDuplicates,
        optuna_enabled: s.optunaEnabled,
        optuna_trials: s.optunaTrials,
        optimization_metric: classification ? 'cv_f1_mean' : s.optimizationMetric,
        timeout_sec: s.timeoutSec,
        batch_size: !classification && s.batchEnabled ? s.batchSize : 0,
        max_batches: s.batchEnabled ? s.maxBatches : 0,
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

      pollTimer = window.setInterval(async () => {
        try {
          const st = await api.pollTraining(startRes.job_id);
          set({
            activeJobStage: st.stage,
            activeJobProgress: st.progress,
            activeJobStatus: st.status,
            trainingLogs: st.logs,
          });
          if (
            st.status === 'completed' ||
            st.status === 'failed' ||
            st.status === 'cancelled' ||
            (st.status as string) === 'timed_out'
          ) {
            if (pollTimer) {
              window.clearInterval(pollTimer);
              pollTimer = null;
            }
            set({
              isTraining: false,
              lastTrainError: st.error || ((st.status as string) === 'timed_out' ? 'Training timed out.' : null),
              trainingRunComplete: st.status === 'completed',
              fittedFeatures: st.result?.preprocessing_summary,
              workflowStatus: st.status === 'completed' ? 'Evaluated' : 'Draft',
            });
            if (st.status === 'completed') {
              await Promise.all([
                get().refreshExperiments(),
                get().refreshRecommendations(),
                get().refreshMcpTraces(),
              ]);
            }
          }
        } catch (err) {
          if (pollTimer) {
            window.clearInterval(pollTimer);
            pollTimer = null;
          }
          set({ isTraining: false, activeJobStatus: 'failed', lastTrainError: err instanceof Error ? err.message : String(err) });
        }
      }, 650);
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
  saveDraft: () => set({ draftSavedAt: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) }),

  selectConnection: (selectedConnectionId) => set({ selectedConnectionId }),
  setSelectedSchema: (selectedSchema) => set({ selectedSchema }),
  setSelectedTable: (selectedTable) => set({ selectedTable }),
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
    })),
  addJoin: (join) => set((s) => ({ joins: [...s.joins, join] })),
  removeJoin: (id) => set((s) => ({ joins: s.joins.filter((j) => j.id !== id) })),
  setDatasetMeta: (patch) => set(patch),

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
    set({
      paradigm,
      mlCategory: paradigm === 'supervised' ? 'regression' : 'clustering',
    }),
  setMLCategory: (mlCategory) =>
    set({
      mlCategory,
      splitStrategy: mlCategory === 'classification' ? 'stratified_kfold' : 'kfold',
      selectedAlgorithms: mlCategory === 'classification' ? ['logistic_regression', 'random_forest'] :
        mlCategory === 'regression' ? ['ridge', 'decision_tree', 'random_forest', 'gradient_boosting'] : [],
      paradigm: mlCategory === 'clustering' || mlCategory === 'anomaly_detection' || mlCategory === 'recommendation' ? 'unsupervised' : 'supervised',
    }),
  setTargetColumn: (targetColumn) =>
    set((s) => {
      const roles = { ...s.columnRoles };
      Object.keys(roles).forEach((k) => { if (roles[k] === 'Target') roles[k] = 'Feature'; });
      if (targetColumn) roles[targetColumn] = 'Target';
      return { targetColumn, columnRoles: roles, excludedColumns: s.excludedColumns.filter((c) => c !== targetColumn) };
    }),
  setColumnRole: (col, role) =>
    set((s) => {
      const roles = { ...s.columnRoles };
      if (role === 'Target') Object.keys(roles).forEach((k) => { if (roles[k] === 'Target') roles[k] = 'Feature'; });
      roles[col] = role;
      const excludedColumns = role === 'Excluded' || role === 'Identifier'
        ? Array.from(new Set([...s.excludedColumns, col]))
        : s.excludedColumns.filter((c) => c !== col);
      return { columnRoles: roles, excludedColumns, targetColumn: role === 'Target' ? col : s.targetColumn };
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
      Object.keys(nextPrep).forEach((col) => {
        const cur = nextPrep[col];
        const isNum = kindMap.has(col)
          ? kindMap.get(col) === 'numeric'
          : cur.issue.toLowerCase().includes('numeric') || cur.scaling !== 'none';
        nextPrep[col] = {
          ...cur,
          imputation: isNum ? nextGlobal.numericImputation : nextGlobal.categoricalImputation,
          encoding: isNum ? 'none' : nextGlobal.categoricalEncoding,
          scaling: isNum ? nextGlobal.scaling : 'none',
          outlierTreatment: isNum ? nextGlobal.outlierHandling : 'keep',
        };
      });
      return { globalPrep: nextGlobal, prepConfigs: nextPrep };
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
          if (isNum) nextPrep[col] = { ...cur, transform: tx };
        });
      }
      return { featureEng: nextFe, prepConfigs: nextPrep };
    }),
  setCorrSettings: (patch) => set(patch),
  updateColumnPrep: (col, patch) =>
    set((s) => ({ prepConfigs: { ...s.prepConfigs, [col]: { ...s.prepConfigs[col], ...patch } } })),
  applyAllPrepRecommendations: () =>
    set((s) => {
      const idCols = Object.keys(s.columnRoles).filter((k) => {
        const lower = k.toLowerCase();
        return k !== s.targetColumn && (lower === 'id' || lower.endsWith('_id'));
      });
      return { excludedColumns: Array.from(new Set([...s.excludedColumns, ...idCols])) };
    }),
  resetPrepConfigs: () => set({ prepConfigs: DEFAULT_PREP_CONFIGS }),
  setRemoveDuplicates: (removeDuplicates) => set({ removeDuplicates }),
  setImbalanceMethod: (imbalanceMethod) => set({ imbalanceMethod }),
  setFeatureSettings: (patch) => set(patch),
  toggleEngineeredFeature: (id) =>
    set((s) => ({ engineeredFeatures: s.engineeredFeatures.map((f) => (f.id === id ? { ...f, enabled: !f.enabled } : f)) })),
  addEngineeredFeature: (feat) => set((s) => ({ engineeredFeatures: [...s.engineeredFeatures, feat] })),

  setTrainingSettings: (patch) => set(patch),
  toggleAlgorithm: (id) =>
    set((s) => ({
      selectedAlgorithms: s.selectedAlgorithms.includes(id)
        ? s.selectedAlgorithms.length > 1 ? s.selectedAlgorithms.filter((a) => a !== id) : s.selectedAlgorithms
        : [...s.selectedAlgorithms, id],
    })),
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
    const targetJobId = jobId || s.experimentRuns[0]?.id;
    if (!targetJobId) return;
    try {
      const st = await api.getChampionState(targetJobId);
      const matched = st.champion
        ? s.leaderboardModels.find((m) => m.runId === st.champion?.model_run_id)
        : undefined;
      set({
        championModelId: matched?.id ?? null,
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

  nominateChampion: async (id) => {
    const s = get();
    const model = s.leaderboardModels.find((m) => m.id === id);
    const job = s.experimentRuns[0];
    if (!model || !job) return;
    try {
      await api.selectChampion({
        training_job_id: job.id,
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
    } catch (err) {
      set({ apiError: err instanceof Error ? err.message : String(err) });
    }
  },

  finalizeChampion: async () => {
    const s = get();
    const model = s.leaderboardModels.find((m) => m.id === s.championModelId);
    const job = s.experimentRuns[0];
    if (!model || !job) return;
    try {
      const res = await api.finalizeChampion({
        training_job_id: job.id,
        model_run_id: model.runId,
      });
      set({
        championFinalized: res.finalized,
        holdoutStatus: res.holdout_status,
        holdoutConsumed: res.holdout_consumed,
        holdoutError: '',
        apiError: null,
      });
    } catch (err) {
      set({ apiError: err instanceof Error ? err.message : String(err) });
    }
  },

  rejectCandidate: (id) =>
    set((s) => ({
      leaderboardModels: s.leaderboardModels.map((m) => (m.id === id ? { ...m, approvalStatus: 'Rejected', isChampion: false } : m)),
    })),

  runFinalTestEvaluation: async () => {
    const s = get();
    const model = s.leaderboardModels.find((m) => m.id === s.championModelId);
    const job = s.experimentRuns[0];
    if (!model || !job) return;
    set({ holdoutStatus: 'evaluating', holdoutError: '', apiError: null });
    try {
      const res = await api.evaluateHoldout(job.id, model.runId);
      set({
        finalTestEvaluated: true,
        holdoutConsumed: true,
        holdoutStatus: 'completed',
        holdoutFingerprint: res.holdout_fingerprint || '',
        holdoutError: '',
        finalTestMetrics: res,
        apiError: null,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      set({ holdoutStatus: 'failed', holdoutError: msg, apiError: msg });
    }
  },
}));
