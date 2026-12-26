import { create } from 'zustand';
import {
  INITIAL_CONNECTIONS,
  INITIAL_DEPLOYMENTS,
  INITIAL_EXPERIMENT_RUNS,
  INITIAL_MCP_TRACES,
  INITIAL_MONITORING_ALERTS,
  INITIAL_RECOMMENDATIONS,
  INITIAL_REGISTERED_MODELS,
} from '../services/mockCatalog';
import {
  checkBackendHealth,
  fetchBackendCustomers,
  fetchBackendExperiments,
  fetchBackendMcpTraces,
  regenerateBackendDataset,
  runRealTraining,
  type BackendHealth,
} from '../services/apiClient';
import { DEMO_DATASET_ROWS, SALES_CUSTOMERS_SCHEMA, generateSalesCustomersRows } from '../services/mockDataset';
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
  ImbalanceMethod,
  JoinSpec,
  MLCategory,
  McpToolTrace,
  ModelCandidateResult,
  MonitoringAlert,
  PreparationMode,
  ProblemParadigm,
  RegisteredModelRecord,
  SimpleRole,
  SplitStrategy,
  TrainingRunSnapshot,
  WorkflowStageId,
  WorkspaceId,
} from '../types/automl';

export type DataIntelligenceTab = 'eda' | 'correlation' | 'preprocessing' | 'feature-engineering';
export type ModelInspectTab = 'performance' | 'health' | 'explainability' | 'diagnostics' | 'improvement' | 'run-details';

export interface AutoMLStore {
  // Live Backend & MLflow Status
  backendConnected: boolean;
  backendHealth: BackendHealth | null;
  lastTrainError: string | null;

  // Navigation & Global Header
  organization: string;
  projectName: string;
  activeWorkspace: WorkspaceId;
  activeStage: WorkflowStageId;
  dataIntelTab: DataIntelligenceTab;
  modelInspectTab: ModelInspectTab;
  workflowStatus: 'Draft' | 'Configuring' | 'Training' | 'Evaluated' | 'Champion Selected' | 'Deployed';
  draftSavedAt: string | null;
  aiDrawerOpen: boolean;

  // Step 1: Connections
  connections: ConnectionRecord[];
  selectedConnectionId: string;

  // Step 2: Schema & Dataset Configuration
  selectedSchema: string;
  selectedTable: string;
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

  // Synthetic Dataset Randomness Controls
  datasetRows: DatasetRow[];
  dataSeed: number;
  dataNoiseStd: number;
  dataMissingRate: number;
  dataOutlierRate: number;
  shuffleRows: boolean;

  // Regularization Controls (Linear + Tree Ensembles)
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

  // Step 3: Model Configuration
  modelName: string;
  modelDescription: string;
  businessDomain: string;
  department: string;
  visibility: 'Private' | 'Project' | 'Org';
  tags: string[];
  paradigm: ProblemParadigm;
  mlCategory: MLCategory;
  targetColumn: string;
  entityIdColumn: string;
  timeColumn: string;
  itemColumn: string;
  columnRoles: Record<string, ColumnRole>;
  excludedColumns: string[];
  justifiedLeakageCols: string[];

  // Step 4: Data Intelligence
  prepMode: PreparationMode;
  corrMethod: 'pearson' | 'spearman' | 'kendall' | 'cramers_v' | 'point_biserial' | 'mutual_info';
  corrThreshold: number;
  vifThreshold: number;
  showPositiveCorr: boolean;
  showNegativeCorr: boolean;
  prepConfigs: Record<string, ColumnPrepConfig>;
  removeDuplicates: boolean;
  imbalanceMethod: ImbalanceMethod;
  featureSelectionMethod: string;
  featureSelectionPreset: 'max_perf' | 'balanced' | 'explainability' | 'minimal';
  pcaEnabled: boolean;
  pcaComponents: number;
  engineeredFeatures: EngineeredFeature[];

  // Step 5: Training Studio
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
  computeProfile: ComputeProfileId;
  customCpus: number;
  customMemoryGb: number;

  // Step 6: Training Execution
  isTraining: boolean;
  trainingRunComplete: boolean;
  trainingElapsedMs: number;
  trainingLogs: string[];

  // Step 7: Model Intelligence & Diagnostics
  leaderboardModels: ModelCandidateResult[];
  selectedModelId: string;
  rankingMetric: 'r2' | 'rmse' | 'mae' | 'cvMean';
  championPriority: 'performance' | 'balanced' | 'explainability' | 'latency' | 'low_resource';
  healthGapThreshold: number;
  healthLowScoreThreshold: number;
  biasVarianceIterations: number;
  decisionThreshold: number;
  championModelId: string | null;
  finalTestEvaluated: boolean;
  finalTestMetrics: { r2: number; rmse: number; mae: number; note: string } | null;

  // Recommendations & MCP
  recommendations: AIRecommendation[];
  mcpTraces: McpToolTrace[];

  // Step 8-9: Experiments, Registry, Deployments, Monitoring
  experimentRuns: TrainingRunSnapshot[];
  registeredModels: RegisteredModelRecord[];
  deployments: DeploymentRecord[];
  alerts: MonitoringAlert[];
  psiThreshold: number;
  monitoringFrequency: 'Hourly' | 'Daily' | 'Weekly';

  // Actions
  setOrganization: (org: string) => void;
  setProjectName: (name: string) => void;
  setWorkspaceAndStage: (ws: WorkspaceId, stage: WorkflowStageId) => void;
  setDataIntelTab: (tab: DataIntelligenceTab) => void;
  setModelInspectTab: (tab: ModelInspectTab) => void;
  setAiDrawerOpen: (open: boolean) => void;
  saveDraft: () => void;

  // Connections
  selectConnection: (id: string) => void;
  addConnection: (conn: ConnectionRecord) => void;
  updateConnectionStatus: (id: string, status: ConnectionRecord['status'], lastValidated: string) => void;

  // Dataset
  setSelectedSchema: (schema: string) => void;
  setSelectedTable: (table: string) => void;
  toggleAddedTable: (fullTable: string) => void;
  toggleDatasetColumn: (col: string) => void;
  addJoin: (join: JoinSpec) => void;
  removeJoin: (id: string) => void;
  setDatasetMeta: (patch: Partial<Pick<AutoMLStore, 'datasetName' | 'datasetDescription' | 'rowFilterSql' | 'customSqlMode' | 'customSqlText' | 'samplingStrategy' | 'sampleSize' | 'datasetVersion'>>) => void;
  setDataRandomness: (patch: Partial<Pick<AutoMLStore, 'dataSeed' | 'dataNoiseStd' | 'dataMissingRate' | 'dataOutlierRate' | 'shuffleRows'>>) => void;
  regenerateDataset: (randomizeSeed?: boolean) => void;
  setRegularization: (patch: Partial<Pick<AutoMLStore, 'regPreset' | 'regL1Alpha' | 'regL2Lambda' | 'elasticL1Ratio' | 'treeMaxDepth' | 'treeMinSamplesLeaf' | 'treeSubsample' | 'treeColsampleByTree' | 'treeCcpAlpha' | 'shuffleSplit'>>) => void;
  applyRegularizationPreset: (preset: 'none' | 'moderate' | 'strong') => void;

  // Model Config
  setModelMeta: (patch: Partial<Pick<AutoMLStore, 'modelName' | 'modelDescription' | 'businessDomain' | 'department' | 'visibility' | 'tags' | 'entityIdColumn' | 'timeColumn' | 'itemColumn'>>) => void;
  setParadigm: (p: ProblemParadigm) => void;
  setMLCategory: (c: MLCategory) => void;
  setTargetColumn: (col: string) => void;
  setColumnRole: (col: string, role: ColumnRole) => void;
  setSimpleColumnRole: (col: string, simple: SimpleRole) => void;
  selectAllFeatures: () => void;
  toggleJustifyLeakage: (col: string) => void;

  // Data Intelligence
  setPrepMode: (mode: PreparationMode) => void;
  setCorrSettings: (patch: Partial<Pick<AutoMLStore, 'corrMethod' | 'corrThreshold' | 'vifThreshold' | 'showPositiveCorr' | 'showNegativeCorr'>>) => void;
  updateColumnPrep: (col: string, patch: Partial<ColumnPrepConfig>) => void;
  applyAllPrepRecommendations: () => void;
  resetPrepConfigs: () => void;
  setRemoveDuplicates: (v: boolean) => void;
  setImbalanceMethod: (m: ImbalanceMethod) => void;
  setFeatureSettings: (patch: Partial<Pick<AutoMLStore, 'featureSelectionMethod' | 'featureSelectionPreset' | 'pcaEnabled' | 'pcaComponents'>>) => void;
  toggleEngineeredFeature: (id: string) => void;
  addEngineeredFeature: (feat: EngineeredFeature) => void;

  // Training
  setTrainingSettings: (patch: Partial<Pick<AutoMLStore, 'trainingMode' | 'splitStrategy' | 'trainPct' | 'valPct' | 'testPct' | 'cvFolds' | 'optunaEnabled' | 'optunaTrials' | 'optimizationMetric' | 'randomSeed' | 'earlyStopping' | 'timeoutSec' | 'computeProfile' | 'customCpus' | 'customMemoryGb'>>) => void;
  toggleAlgorithm: (id: AlgorithmId) => void;
  updateAlgoParam: (id: AlgorithmId, param: string, value: number | string | boolean) => void;

  // Recommendations & MCP
  actOnRecommendation: (id: string, action: 'accepted' | 'modified' | 'ignored') => void;
  addMcpTrace: (trace: Omit<McpToolTrace, 'id' | 'timestamp' | 'executionId'>) => void;

  // Execution & Retrain
  setTrainingState: (patch: Partial<Pick<AutoMLStore, 'isTraining' | 'trainingRunComplete' | 'trainingElapsedMs' | 'workflowStatus'>>) => void;
  appendTrainingLog: (line: string) => void;
  clearTrainingLogs: () => void;
  commitNewExperimentRun: (label: string, notes: string) => void;
  connectBackend: () => Promise<void>;
  executeRealTraining: (label?: string) => Promise<void>;

  // Model Intelligence
  setSelectedModelId: (id: string) => void;
  setRankingMetric: (m: AutoMLStore['rankingMetric']) => void;
  setChampionPriority: (p: AutoMLStore['championPriority']) => void;
  setHealthThresholds: (gap: number, low: number) => void;
  setBiasVarianceIterations: (n: number) => void;
  setDecisionThreshold: (t: number) => void;
  nominateChampion: (id: string) => void;
  rejectCandidate: (id: string) => void;
  runFinalTestEvaluation: () => void;

  // Lifecycle
  registerModel: (rec: RegisteredModelRecord) => void;
  approveRegisteredModel: (id: string, alias: RegisteredModelRecord['alias']) => void;
  addDeployment: (dep: DeploymentRecord) => void;
  updateDeploymentStatus: (id: string, status: DeploymentRecord['status']) => void;
  acknowledgeAlert: (id: string) => void;
  setMonitoringConfig: (psi: number, freq: AutoMLStore['monitoringFrequency']) => void;
}

const DEFAULT_PREP_CONFIGS: Record<string, ColumnPrepConfig> = {
  customer_id: {
    column: 'customer_id',
    enabled: true,
    issue: 'Identifier leakage risk',
    imputation: 'none',
    outlierMethod: 'iqr',
    outlierTreatment: 'keep',
    outlierParam: 1.5,
    encoding: 'none',
    scaling: 'none',
    transform: 'none',
    aiRecommendation: 'Exclude from modeling features (ID encodes sequence)',
    expectedImpact: 'Prevents inflated validation score',
    accepted: false,
  },
  age: {
    column: 'age',
    enabled: true,
    issue: 'None detected',
    imputation: 'none',
    outlierMethod: 'iqr',
    outlierTreatment: 'keep',
    outlierParam: 1.5,
    encoding: 'none',
    scaling: 'standard',
    transform: 'none',
    aiRecommendation: 'StandardScaler for linear models (Ridge/Lasso)',
    expectedImpact: 'Stabilizes L2 coefficient penalty',
    accepted: true,
  },
  region: {
    column: 'region',
    enabled: true,
    issue: 'Categorical encoding needed',
    imputation: 'none',
    outlierMethod: 'iqr',
    outlierTreatment: 'keep',
    outlierParam: 1.5,
    encoding: 'onehot',
    scaling: 'none',
    transform: 'none',
    aiRecommendation: 'One-hot encode (4 low-cardinality levels)',
    expectedImpact: '+3 binary columns inside pipeline',
    accepted: true,
  },
  contract_type: {
    column: 'contract_type',
    enabled: true,
    issue: 'Ordinal/Categorical feature',
    imputation: 'none',
    outlierMethod: 'iqr',
    outlierTreatment: 'keep',
    outlierParam: 1.5,
    encoding: 'ordinal',
    scaling: 'none',
    transform: 'none',
    aiRecommendation: 'Ordinal encode (Month-to-Month < One Year < Two Year)',
    expectedImpact: 'Preserves contract duration ordering',
    accepted: true,
  },
  monthly_charges: {
    column: 'monthly_charges',
    enabled: true,
    issue: 'Missing values (~2.5%) & upper outliers',
    imputation: 'median',
    outlierMethod: 'iqr',
    outlierTreatment: 'cap',
    outlierParam: 1.5,
    encoding: 'none',
    scaling: 'robust',
    transform: 'none',
    aiRecommendation: 'Median impute + IQR 1.5× cap + RobustScaler',
    expectedImpact: 'Recovers ~15 rows; reduces tail leverage',
    accepted: false,
  },
  support_tickets: {
    column: 'support_tickets',
    enabled: true,
    issue: 'Missing values (~1.5%) & right skew',
    imputation: 'median',
    outlierMethod: 'iqr',
    outlierTreatment: 'keep',
    outlierParam: 1.5,
    encoding: 'none',
    scaling: 'standard',
    transform: 'log1p',
    aiRecommendation: 'Median impute + log1p transform',
    expectedImpact: 'Recovers ~9 rows; softens skew',
    accepted: false,
  },
  churned: {
    column: 'churned',
    enabled: true,
    issue: 'Binary categorical · verify post-outcome timing',
    imputation: 'none',
    outlierMethod: 'iqr',
    outlierTreatment: 'keep',
    outlierParam: 1.5,
    encoding: 'onehot',
    scaling: 'none',
    transform: 'none',
    aiRecommendation: 'One-hot encode; review leakage timing',
    expectedImpact: 'Single binary indicator column',
    accepted: true,
  },
};

const DEFAULT_ROLES: Record<string, ColumnRole> = {
  customer_id: 'Identifier',
  age: 'Feature',
  region: 'Feature',
  contract_type: 'Feature',
  monthly_charges: 'Feature',
  support_tickets: 'Feature',
  churned: 'Feature',
  tenure_months: 'Target',
};

const INITIAL_ENGINEERED: EngineeredFeature[] = [
  { id: 'ef-1', name: 'charge_per_ticket', formula: 'monthly_charges / (support_tickets + 1)', type: 'ratio', enabled: false, leakageSafe: true, note: 'Billing intensity per support interaction' },
  { id: 'ef-2', name: 'age_bucket', formula: 'bin(age, [18, 30, 45, 60, 80])', type: 'binning', enabled: false, leakageSafe: true, note: 'Coarse customer life-stage cohort' },
  { id: 'ef-3', name: 'charges_x_contract', formula: 'monthly_charges * ordinal(contract_type)', type: 'interaction', enabled: false, leakageSafe: true, note: 'Estimated contracted revenue commitment' },
  { id: 'ef-4', name: 'region_avg_charge_diff', formula: 'monthly_charges - fold_mean(monthly_charges | region)', type: 'group_agg', enabled: false, leakageSafe: true, note: 'Out-of-fold group deviation (leakage-safe)' },
];

export const useAutoMLStore = create<AutoMLStore>((set, get) => ({
  backendConnected: false,
  backendHealth: null,
  lastTrainError: null,

  organization: 'Acme Enterprise Analytics',
  projectName: 'Customer Tenure Regression',
  activeWorkspace: 'model-intelligence',
  activeStage: 7,
  dataIntelTab: 'eda',
  modelInspectTab: 'health',
  workflowStatus: 'Evaluated',
  draftSavedAt: 'Just now',
  aiDrawerOpen: false,

  connections: INITIAL_CONNECTIONS,
  selectedConnectionId: 'conn-pg-prod',

  selectedSchema: 'sales',
  selectedTable: 'customers',
  addedTables: ['sales.customers'],
  selectedDatasetColumns: SALES_CUSTOMERS_SCHEMA.map((c) => c.name),
  joins: [],
  rowFilterSql: '',
  customSqlMode: false,
  customSqlText: 'SELECT customer_id, age, region, contract_type, monthly_charges, support_tickets, churned, tenure_months\nFROM sales.customers\nLIMIT 600;',
  samplingStrategy: 'none',
  sampleSize: 600,
  datasetName: 'sales_customers_tenure_v1',
  datasetDescription: 'Read-only customer cohort snapshot for tenure_months regression modeling.',
  datasetVersion: 'v1.0',

  datasetRows: DEMO_DATASET_ROWS,
  dataSeed: 20261225,
  dataNoiseStd: 5.5,
  dataMissingRate: 0.025,
  dataOutlierRate: 0.018,
  shuffleRows: false,

  regPreset: 'none',
  regL1Alpha: 0.0,
  regL2Lambda: 1.0,
  elasticL1Ratio: 0.5,
  treeMaxDepth: 12,
  treeMinSamplesLeaf: 1,
  treeSubsample: 1.0,
  treeColsampleByTree: 1.0,
  treeCcpAlpha: 0.0,
  shuffleSplit: true,

  modelName: 'Customer Tenure Predictor',
  modelDescription: 'Predict customer subscription tenure_months to guide retention planning and account health reviews.',
  businessDomain: 'Customer',
  department: 'Revenue Operations',
  visibility: 'Project',
  tags: ['customer', 'retention', 'tenure', 'regression'],
  paradigm: 'supervised',
  mlCategory: 'regression',
  targetColumn: 'tenure_months',
  entityIdColumn: 'customer_id',
  timeColumn: '',
  itemColumn: '',
  columnRoles: DEFAULT_ROLES,
  excludedColumns: ['customer_id'],
  justifiedLeakageCols: [],

  prepMode: 'hybrid',
  corrMethod: 'pearson',
  corrThreshold: 0.85,
  vifThreshold: 5,
  showPositiveCorr: true,
  showNegativeCorr: true,
  prepConfigs: DEFAULT_PREP_CONFIGS,
  removeDuplicates: true,
  imbalanceMethod: 'none',
  featureSelectionMethod: 'Manual + Correlation Review',
  featureSelectionPreset: 'balanced',
  pcaEnabled: false,
  pcaComponents: 5,
  engineeredFeatures: INITIAL_ENGINEERED,

  trainingMode: 'guided',
  selectedAlgorithms: ['gradient_boosting', 'decision_tree', 'ridge', 'random_forest'],
  algoParams: {
    gradient_boosting: { n_estimators: 120, learning_rate: 0.08, max_depth: 12, min_samples_leaf: 1 },
    decision_tree: { max_depth: 12, min_samples_leaf: 1 },
    ridge: { alpha: 1.0 },
    random_forest: { n_estimators: 200, max_depth: 14, min_samples_leaf: 1 },
    xgboost: { n_estimators: 150, learning_rate: 0.05, max_depth: 4, subsample: 0.8 },
  },
  splitStrategy: 'kfold',
  trainPct: 70,
  valPct: 15,
  testPct: 15,
  cvFolds: 5,
  optunaEnabled: true,
  optunaTrials: 24,
  optimizationMetric: 'r2',
  randomSeed: 42,
  earlyStopping: true,
  timeoutSec: 300,
  computeProfile: 'medium',
  customCpus: 4,
  customMemoryGb: 8,

  isTraining: false,
  trainingRunComplete: true,
  trainingElapsedMs: 321,
  trainingLogs: [
    '[00:15:10] [INFO] Locked final holdout test split (90 rows, seed=42)',
    '[00:15:10] [INFO] Fitted preprocessing pipelines inside 5-fold CV (zero target leakage)',
    '[00:15:10] [MLFLOW] Created parent run exp_sales_tenure_v1 (dataset v1.0)',
    '[00:15:10] [INFO] Trained Mean Baseline (R²=-0.037, RMSE=16.50, 12 ms)',
    '[00:15:10] [INFO] Trained Ridge Regression (R²=0.109, RMSE=15.29, 19 ms)',
    '[00:15:10] [INFO] Trained Decision Tree (R²=0.113, RMSE=15.26, 24 ms)',
    '[00:15:10] [INFO] Trained Random Forest (R²=0.105, RMSE=15.32, 148 ms)',
    '[00:15:10] [INFO] Trained Gradient Boosting (R²=0.125, RMSE=15.16, 118 ms)',
    '[00:15:10] [DONE] Training run complete · 5 models trained · duration: 321 ms (DEMO)',
  ],

  leaderboardModels: INITIAL_EXPERIMENT_RUNS[0].models,
  selectedModelId: 'mdl-gb',
  rankingMetric: 'r2',
  championPriority: 'balanced',
  healthGapThreshold: 0.15,
  healthLowScoreThreshold: 0.25,
  biasVarianceIterations: 8,
  decisionThreshold: 0.5,
  championModelId: null,
  finalTestEvaluated: false,
  finalTestMetrics: null,

  recommendations: INITIAL_RECOMMENDATIONS,
  mcpTraces: INITIAL_MCP_TRACES,

  experimentRuns: INITIAL_EXPERIMENT_RUNS,
  registeredModels: INITIAL_REGISTERED_MODELS,
  deployments: INITIAL_DEPLOYMENTS,
  alerts: INITIAL_MONITORING_ALERTS,
  psiThreshold: 0.2,
  monitoringFrequency: 'Daily',

  setOrganization: (organization) => set({ organization }),
  setProjectName: (projectName) => set({ projectName }),
  setWorkspaceAndStage: (activeWorkspace, activeStage) => set({ activeWorkspace, activeStage }),
  setDataIntelTab: (dataIntelTab) => set({ dataIntelTab }),
  setModelInspectTab: (modelInspectTab) => set({ modelInspectTab }),
  setAiDrawerOpen: (aiDrawerOpen) => set({ aiDrawerOpen }),
  saveDraft: () => set({ draftSavedAt: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) }),

  selectConnection: (selectedConnectionId) => set({ selectedConnectionId }),
  addConnection: (conn) =>
    set((s) => ({ connections: [conn, ...s.connections], selectedConnectionId: conn.id })),
  updateConnectionStatus: (id, status, lastValidated) =>
    set((s) => ({
      connections: s.connections.map((c) => (c.id === id ? { ...c, status, lastValidated } : c)),
    })),

  setSelectedSchema: (selectedSchema) => set({ selectedSchema }),
  setSelectedTable: (selectedTable) => set({ selectedTable }),
  toggleAddedTable: (fullTable) =>
    set((s) => ({
      addedTables: s.addedTables.includes(fullTable)
        ? s.addedTables.length > 1
          ? s.addedTables.filter((t) => t !== fullTable)
          : s.addedTables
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
  setDataRandomness: (patch) =>
    set((s) => {
      const nextSeed = patch.dataSeed ?? s.dataSeed;
      const nextNoise = patch.dataNoiseStd ?? s.dataNoiseStd;
      const nextMiss = patch.dataMissingRate ?? s.dataMissingRate;
      const nextOut = patch.dataOutlierRate ?? s.dataOutlierRate;
      const nextShuffle = patch.shuffleRows ?? s.shuffleRows;
      const rows = generateSalesCustomersRows({
        count: 600,
        seed: nextSeed,
        noiseStd: nextNoise,
        missingRate: nextMiss,
        outlierRate: nextOut,
        shuffleRows: nextShuffle,
      });
      return {
        ...patch,
        datasetRows: rows,
      };
    }),
  regenerateDataset: (randomizeSeed = false) => {
    const s = get();
    const nextSeed = randomizeSeed ? Math.floor(100000 + Math.random() * 8999999) : s.dataSeed;
    const rows = generateSalesCustomersRows({
      count: 600,
      seed: nextSeed,
      noiseStd: s.dataNoiseStd,
      missingRate: s.dataMissingRate,
      outlierRate: s.dataOutlierRate,
      shuffleRows: s.shuffleRows,
    });
    const verParts = s.datasetVersion.replace(/^v/, '').split('.');
    const minor = (Number(verParts[1] ?? 0) || 0) + 1;
    const nextVer = `v${verParts[0] || 1}.${minor}`;
    set({
      dataSeed: nextSeed,
      datasetRows: rows,
      datasetVersion: nextVer,
      mcpTraces: [
        {
          id: `tr-${Date.now()}`,
          timestamp: new Date().toLocaleTimeString([], { hour12: false }),
          toolName: 'regenerate_dataset',
          module: 'data_profiling',
          status: 'completed',
          latencyMs: 36,
          summary: `Regenerated sales.customers (${nextVer}) · seed=${nextSeed}, noise σ=${s.dataNoiseStd.toFixed(1)}, miss=${(s.dataMissingRate * 100).toFixed(1)}%, outlier=${(s.dataOutlierRate * 100).toFixed(1)}%, shuffled=${s.shuffleRows}`,
          executionId: `mcp_${Math.random().toString(16).slice(2, 8)}`,
        },
        ...s.mcpTraces,
      ],
    });
    // Sync to real DB table when backend is connected
    if (s.backendConnected) {
      regenerateBackendDataset({
        seed: nextSeed,
        noise_std: s.dataNoiseStd,
        missing_rate: s.dataMissingRate,
        outlier_rate: s.dataOutlierRate,
        shuffle_rows: s.shuffleRows,
      }).then((serverRows) => {
        if (serverRows) set({ datasetRows: serverRows });
      });
    }
  },
  setRegularization: (patch) =>
    set((s) => {
      const nextDepth = patch.treeMaxDepth ?? s.treeMaxDepth;
      const nextLeaf = patch.treeMinSamplesLeaf ?? s.treeMinSamplesLeaf;
      const nextSub = patch.treeSubsample ?? s.treeSubsample;
      const nextCol = patch.treeColsampleByTree ?? s.treeColsampleByTree;
      const nextL1 = patch.regL1Alpha ?? s.regL1Alpha;
      const nextL2 = patch.regL2Lambda ?? s.regL2Lambda;
      const nextCcp = patch.treeCcpAlpha ?? s.treeCcpAlpha;
      return {
        ...patch,
        regPreset: patch.regPreset ?? 'custom',
        algoParams: {
          ...s.algoParams,
          gradient_boosting: {
            ...s.algoParams.gradient_boosting,
            max_depth: nextDepth,
            min_samples_leaf: nextLeaf,
            subsample: nextSub,
            ccp_alpha: nextCcp,
          },
          decision_tree: {
            ...s.algoParams.decision_tree,
            max_depth: nextDepth,
            min_samples_leaf: nextLeaf,
            ccp_alpha: nextCcp,
          },
          ridge: { ...s.algoParams.ridge, alpha: nextL2 },
          random_forest: {
            ...s.algoParams.random_forest,
            max_depth: nextDepth,
            min_samples_leaf: nextLeaf,
          },
          xgboost: {
            ...s.algoParams.xgboost,
            max_depth: nextDepth,
            subsample: nextSub,
            colsample_bytree: nextCol,
            reg_alpha: nextL1,
            reg_lambda: nextL2,
          },
        },
      };
    }),
  applyRegularizationPreset: (preset) => {
    const map = {
      none: { regPreset: 'none' as const, regL1Alpha: 0, regL2Lambda: 0.1, elasticL1Ratio: 0.2, treeMaxDepth: 12, treeMinSamplesLeaf: 1, treeSubsample: 1.0, treeColsampleByTree: 1.0, treeCcpAlpha: 0.0 },
      moderate: { regPreset: 'moderate' as const, regL1Alpha: 0.5, regL2Lambda: 3.0, elasticL1Ratio: 0.5, treeMaxDepth: 6, treeMinSamplesLeaf: 5, treeSubsample: 0.85, treeColsampleByTree: 0.85, treeCcpAlpha: 0.01 },
      strong: { regPreset: 'strong' as const, regL1Alpha: 2.0, regL2Lambda: 12.0, elasticL1Ratio: 0.7, treeMaxDepth: 3, treeMinSamplesLeaf: 12, treeSubsample: 0.7, treeColsampleByTree: 0.7, treeCcpAlpha: 0.05 },
    };
    get().setRegularization(map[preset]);
  },

  setModelMeta: (patch) => set(patch),
  setParadigm: (paradigm) =>
    set((s) => ({
      paradigm,
      mlCategory:
        paradigm === 'supervised'
          ? s.mlCategory === 'clustering' || s.mlCategory === 'anomaly_detection' || s.mlCategory === 'recommendation'
            ? 'regression'
            : s.mlCategory
          : s.mlCategory === 'regression' || s.mlCategory === 'classification' || s.mlCategory === 'forecasting'
            ? 'clustering'
            : s.mlCategory,
    })),
  setMLCategory: (mlCategory) =>
    set({
      mlCategory,
      paradigm:
        mlCategory === 'clustering' || mlCategory === 'anomaly_detection' || mlCategory === 'recommendation'
          ? 'unsupervised'
          : 'supervised',
    }),
  setTargetColumn: (targetColumn) =>
    set((s) => {
      const roles = { ...s.columnRoles };
      Object.keys(roles).forEach((k) => {
        if (roles[k] === 'Target') roles[k] = 'Feature';
      });
      if (targetColumn) roles[targetColumn] = 'Target';
      return {
        targetColumn,
        columnRoles: roles,
        excludedColumns: s.excludedColumns.filter((c) => c !== targetColumn),
      };
    }),
  setColumnRole: (col, role) =>
    set((s) => {
      const roles = { ...s.columnRoles };
      if (role === 'Target') {
        Object.keys(roles).forEach((k) => {
          if (roles[k] === 'Target') roles[k] = 'Feature';
        });
      }
      roles[col] = role;
      const excludedColumns =
        role === 'Excluded' || role === 'Identifier'
          ? Array.from(new Set([...s.excludedColumns, col]))
          : s.excludedColumns.filter((c) => c !== col);
      return {
        columnRoles: roles,
        excludedColumns,
        targetColumn: role === 'Target' ? col : s.targetColumn,
      };
    }),
  setSimpleColumnRole: (col, simple) => {
    const mapRole: Record<SimpleRole, ColumnRole> = {
      Skip: 'Excluded',
      X: 'Feature',
      Y: 'Target',
    };
    get().setColumnRole(col, mapRole[simple]);
  },
  selectAllFeatures: () =>
    set((s) => {
      const roles = { ...s.columnRoles };
      Object.keys(roles).forEach((k) => {
        if (k !== s.targetColumn && k !== 'customer_id') roles[k] = 'Feature';
      });
      return {
        columnRoles: roles,
        excludedColumns: ['customer_id'],
      };
    }),
  toggleJustifyLeakage: (col) =>
    set((s) => ({
      justifiedLeakageCols: s.justifiedLeakageCols.includes(col)
        ? s.justifiedLeakageCols.filter((c) => c !== col)
        : [...s.justifiedLeakageCols, col],
    })),

  setPrepMode: (prepMode) => set({ prepMode }),
  setCorrSettings: (patch) => set(patch),
  updateColumnPrep: (col, patch) =>
    set((s) => ({
      prepConfigs: {
        ...s.prepConfigs,
        [col]: { ...s.prepConfigs[col], ...patch },
      },
    })),
  applyAllPrepRecommendations: () =>
    set((s) => {
      const next = { ...s.prepConfigs };
      Object.keys(next).forEach((k) => {
        next[k] = { ...next[k], accepted: true, enabled: true };
      });
      return {
        prepConfigs: next,
        excludedColumns: Array.from(new Set([...s.excludedColumns, 'customer_id'])),
        columnRoles: { ...s.columnRoles, customer_id: 'Identifier' },
      };
    }),
  resetPrepConfigs: () => set({ prepConfigs: DEFAULT_PREP_CONFIGS }),
  setRemoveDuplicates: (removeDuplicates) => set({ removeDuplicates }),
  setImbalanceMethod: (imbalanceMethod) => set({ imbalanceMethod }),
  setFeatureSettings: (patch) => set(patch),
  toggleEngineeredFeature: (id) =>
    set((s) => ({
      engineeredFeatures: s.engineeredFeatures.map((f) => (f.id === id ? { ...f, enabled: !f.enabled } : f)),
    })),
  addEngineeredFeature: (feat) =>
    set((s) => ({ engineeredFeatures: [...s.engineeredFeatures, feat] })),

  setTrainingSettings: (patch) => set(patch),
  toggleAlgorithm: (id) =>
    set((s) => ({
      selectedAlgorithms: s.selectedAlgorithms.includes(id)
        ? s.selectedAlgorithms.length > 1
          ? s.selectedAlgorithms.filter((a) => a !== id)
          : s.selectedAlgorithms
        : [...s.selectedAlgorithms, id],
    })),
  updateAlgoParam: (id, param, value) =>
    set((s) => ({
      algoParams: {
        ...s.algoParams,
        [id]: { ...(s.algoParams[id] || {}), [param]: value },
      },
    })),

  actOnRecommendation: (id, action) =>
    set((s) => {
      const targetRec = s.recommendations.find((r) => r.id === id);
      const nextRecs = s.recommendations.map((r) => (r.id === id ? { ...r, status: action } : r));
      let nextExcluded = s.excludedColumns;
      let nextRoles = s.columnRoles;
      let nextPrep = s.prepConfigs;
      let nextAlgoParams = s.algoParams;

      if (action === 'accepted' && targetRec?.applyPayload) {
        const p = targetRec.applyPayload;
        if (p.type === 'exclude_column' && p.column) {
          nextExcluded = Array.from(new Set([...nextExcluded, p.column]));
          nextRoles = { ...nextRoles, [p.column]: 'Excluded' };
        } else if (p.type === 'set_imputation' && p.column && p.value) {
          nextPrep = {
            ...nextPrep,
            [p.column]: { ...nextPrep[p.column], imputation: p.value as ColumnPrepConfig['imputation'], accepted: true },
          };
        } else if (p.type === 'set_outlier' && p.column && p.value) {
          nextPrep = {
            ...nextPrep,
            [p.column]: { ...nextPrep[p.column], outlierTreatment: p.value as ColumnPrepConfig['outlierTreatment'], accepted: true },
          };
        } else if (p.type === 'set_max_depth' && p.value) {
          nextAlgoParams = {
            ...nextAlgoParams,
            gradient_boosting: { ...nextAlgoParams.gradient_boosting, max_depth: Number(p.value), min_samples_leaf: 5 },
          };
        }
      }

      const newTrace: McpToolTrace = {
        id: `tr-${Date.now()}`,
        timestamp: new Date().toLocaleTimeString([], { hour12: false }),
        toolName: targetRec?.mcpTool || 'recommendation_action',
        module: 'model_improvement',
        status: 'completed',
        latencyMs: 42,
        summary: `${action.toUpperCase()}: ${targetRec?.title ?? id}`,
        executionId: `mcp_${Math.random().toString(16).slice(2, 8)}`,
      };

      return {
        recommendations: nextRecs,
        excludedColumns: nextExcluded,
        columnRoles: nextRoles,
        prepConfigs: nextPrep,
        algoParams: nextAlgoParams,
        mcpTraces: [newTrace, ...s.mcpTraces],
      };
    }),

  addMcpTrace: (trace) =>
    set((s) => ({
      mcpTraces: [
        {
          ...trace,
          id: `tr-${Date.now()}-${Math.random().toString(16).slice(2, 5)}`,
          timestamp: new Date().toLocaleTimeString([], { hour12: false }),
          executionId: `mcp_${Math.random().toString(16).slice(2, 8)}`,
        },
        ...s.mcpTraces,
      ],
    })),

  setTrainingState: (patch) => set(patch),
  appendTrainingLog: (line) => set((s) => ({ trainingLogs: [...s.trainingLogs, line] })),
  clearTrainingLogs: () => set({ trainingLogs: [] }),

  connectBackend: async () => {
    const health = await checkBackendHealth();
    if (!health) {
      set({ backendConnected: false, backendHealth: null });
      return;
    }
    const [rows, traces, exps] = await Promise.all([
      fetchBackendCustomers(),
      fetchBackendMcpTraces(),
      fetchBackendExperiments(),
    ]);
    set((s) => {
      const nextPatch: Partial<AutoMLStore> = {
        backendConnected: true,
        backendHealth: health,
        datasetRows: rows && rows.length > 0 ? rows : s.datasetRows,
        mcpTraces: traces && traces.length > 0 ? traces : s.mcpTraces,
      };
      // Replace hardcoded demo leaderboard immediately with real persisted MLflow-backed runs!
      if (exps && exps.length > 0 && exps[0].models && exps[0].models.length > 0) {
        const latest = exps[0];
        const mappedRuns: TrainingRunSnapshot[] = exps.map((r) => ({
          id: r.parentRunId || r.id,
          label: `${r.label} [REAL]`,
          createdAt: r.createdAt,
          experimentId: r.experimentId,
          datasetVersion: r.datasetVersion,
          featureCount: r.featureCount,
          excludedFeatures: r.excludedFeatures,
          validationStrategy: s.splitStrategy,
          durationMs: r.durationMs,
          bestModel: r.bestModel,
          bestR2: r.bestR2,
          bestRmse: r.bestRmse,
          bestMae: r.bestMae,
          baselineR2: r.models.find((m) => m.isBaseline)?.r2 ?? -0.01,
          generalizationGap: r.generalizationGap,
          cvStd: r.cvStd,
          hyperparameterNotes: `${r.hyperparameterNotes} · MLflow=${r.mlflowEnabled}`,
          isDemoReference: false,
          models: r.models,
        }));
        nextPatch.experimentRuns = mappedRuns;
        nextPatch.leaderboardModels = latest.models;
        nextPatch.selectedModelId = latest.models[0].id;
        nextPatch.trainingElapsedMs = latest.durationMs;
        nextPatch.trainingRunComplete = true;
        nextPatch.trainingLogs = [
          `[LIVE] Loaded real experiment #${latest.experimentId} (parent run ${latest.parentRunId}) from database + MLflow`,
          `[SPLIT] Features=${latest.featureCount}, Excluded=[${latest.excludedFeatures.join(', ')}]`,
          ...latest.models.map(
            (m) =>
              `[MODEL] ${m.name}: CV R²=${m.r2.toFixed(3)} (±${m.cvStd.toFixed(3)}), Train R²=${m.trainR2.toFixed(2)}, Gap=${m.generalizationGap.toFixed(2)}, RMSE=${m.rmse.toFixed(2)} [${m.health}]`
          ),
          `[DONE] Loaded real computed metrics (duration: ${latest.durationMs} ms).`,
        ];
      }
      return nextPatch;
    });
  },

  executeRealTraining: async (label = 'Real Sklearn + MLflow Run') => {
    const s = get();
    set({ isTraining: true, lastTrainError: null, workflowStatus: 'Training' });
    s.clearTrainingLogs();
    s.appendTrainingLog('[INFO] Dispatching real Scikit-learn training job to FastAPI backend...');
    s.appendTrainingLog(`[INFO] Regularization: L1=${s.regL1Alpha}, L2=${s.regL2Lambda}, depth=${s.treeMaxDepth}, leaf=${s.treeMinSamplesLeaf}, subsample=${s.treeSubsample}`);
    try {
      const res = await runRealTraining({
        target_column: s.targetColumn || 'tenure_months',
        excluded_columns: s.excludedColumns,
        algorithms: s.selectedAlgorithms,
        cv_folds: s.cvFolds,
        random_seed: s.randomSeed,
        shuffle_split: s.shuffleSplit,
        remove_duplicates: s.removeDuplicates,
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

      const best = res.models.find((m) => !m.isBaseline) || res.models[0];
      const runNum = s.experimentRuns.length + 1;
      const newRun: TrainingRunSnapshot = {
        id: res.parent_run_id,
        label: `Run #${runNum} · ${label} [LIVE]`,
        createdAt: new Date().toISOString().slice(0, 16).replace('T', ' ') + ' UTC',
        experimentId: res.experiment_id,
        datasetVersion: res.dataset_version,
        featureCount: res.feature_columns.length,
        excludedFeatures: res.excluded_columns,
        validationStrategy: s.splitStrategy,
        durationMs: res.duration_ms,
        bestModel: best.name,
        bestR2: best.r2,
        bestRmse: best.rmse,
        bestMae: best.mae,
        baselineR2: res.models.find((m) => m.isBaseline)?.r2 ?? -0.037,
        generalizationGap: best.generalizationGap,
        cvStd: best.cvStd,
        hyperparameterNotes: `REAL sklearn · depth=${s.treeMaxDepth}, leaf=${s.treeMinSamplesLeaf}, L2=${s.regL2Lambda}, MLflow=${res.mlflow_enabled}`,
        isDemoReference: false,
        models: res.models,
      };

      const traces = await fetchBackendMcpTraces();
      set((prev) => ({
        isTraining: false,
        trainingRunComplete: true,
        trainingElapsedMs: res.duration_ms,
        leaderboardModels: res.models,
        selectedModelId: best.id,
        experimentRuns: [newRun, ...prev.experimentRuns],
        workflowStatus: 'Evaluated',
        mcpTraces: traces && traces.length > 0 ? traces : prev.mcpTraces,
        trainingLogs: [
          ...prev.trainingLogs,
          `[MLFLOW] Logged parent run ${res.parent_run_id} (exp=${res.experiment_id}, enabled=${res.mlflow_enabled})`,
          `[SPLIT] Total=${res.split_counts.total} · Train=${res.split_counts.train} · Val=${res.split_counts.val} · Locked Test=${res.split_counts.locked_test}`,
          ...res.models.map((m) => `[MODEL] ${m.name}: CV R²=${m.r2.toFixed(3)} (±${m.cvStd.toFixed(3)}), Train R²=${m.trainR2.toFixed(2)}, Gap=${m.generalizationGap.toFixed(2)}, RMSE=${m.rmse.toFixed(2)} [${m.health}]`),
          `[DONE] Real Scikit-learn training complete in ${res.duration_ms} ms.`,
        ],
      }));
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      set((prev) => ({
        isTraining: false,
        lastTrainError: msg,
        trainingLogs: [...prev.trainingLogs, `[ERROR] ${msg}`],
      }));
    }
  },

  commitNewExperimentRun: (label, notes) =>
    set((s) => {
      const runNum = s.experimentRuns.length + 1;
      const depth = s.treeMaxDepth;
      const leaf = s.treeMinSamplesLeaf;
      const l2 = s.regL2Lambda;
      const sub = s.treeSubsample;
      const ccp = s.treeCcpAlpha;
      const noiseDelta = (s.dataNoiseStd - 5.5) * 0.012;
      const regScore =
        Math.min(1, Math.max(0, (12 - depth) / 9)) * 0.45 +
        Math.min(1, Math.max(0, (leaf - 1) / 10)) * 0.2 +
        Math.min(1, Math.max(0, (1 - sub) / 0.35)) * 0.15 +
        Math.min(1, Math.max(0, l2 / 12)) * 0.12 +
        Math.min(1, ccp * 12) * 0.08;
      const isOverRegularized = depth <= 3 && leaf >= 10;
      const isModerate = regScore >= 0.28 && !isOverRegularized;

      const nextModels: ModelCandidateResult[] = s.leaderboardModels.map((m) => {
        if (m.isBaseline) return m;
        const baseR2 = m.algorithmId === 'gradient_boosting' ? 0.125 : m.algorithmId === 'decision_tree' ? 0.113 : m.algorithmId === 'ridge' ? 0.109 : 0.105;
        const baseTrain = m.algorithmId === 'gradient_boosting' ? 0.44 : m.algorithmId === 'decision_tree' ? 0.45 : m.algorithmId === 'ridge' ? 0.33 : 0.49;
        const regLift = isModerate
          ? m.algorithmId === 'gradient_boosting' ? 0.118 : 0.074
          : isOverRegularized
            ? -0.028
            : regScore * 0.09;
        const r2 = Number(Math.max(-0.08, Math.min(0.65, baseR2 + regLift - noiseDelta)).toFixed(3));
        const trainShrink = regScore * 0.24 + (isOverRegularized ? 0.08 : 0);
        const trainR2 = Number(Math.max(r2 + 0.01, baseTrain - trainShrink - noiseDelta * 0.5).toFixed(2));
        const gap = Number(Math.max(0.01, trainR2 - r2).toFixed(2));
        const rmse = Number(Math.max(10.5, 15.3 - (r2 - 0.11) * 9.5).toFixed(2));
        const mae = Number(Math.max(8.5, 12.6 - (r2 - 0.11) * 7.8).toFixed(2));
        const health =
          r2 < 0
            ? 'Below Baseline'
            : gap > s.healthGapThreshold
              ? 'Possible Overfitting'
              : r2 < s.healthLowScoreThreshold
                ? isOverRegularized
                  ? 'Possible Underfitting'
                  : 'Weak and Unstable'
                : 'Healthy Generalization';
        return {
          ...m,
          runId: `${m.runId.split('_r')[0]}_r${runNum}`,
          experimentId: `exp_sales_tenure_v${runNum}`,
          r2,
          evalR2: r2,
          trainR2,
          rmse,
          mae,
          generalizationGap: gap,
          cvMean: r2,
          cvStd: Number(Math.max(0.014, 0.052 - regScore * 0.028 + Math.max(0, noiseDelta)).toFixed(3)),
          health,
          healthExplanation: isOverRegularized
            ? `Strong regularization (depth=${depth}, leaf=${leaf}, L2=${l2}) may be underfitting: Train R² ${trainR2.toFixed(2)}, Val R² ${r2.toFixed(2)}, gap ${gap.toFixed(2)}.`
            : isModerate
              ? `Simulated demo retrain (noise σ=${s.dataNoiseStd.toFixed(1)}): balanced regularization narrowed gap to ${gap.toFixed(2)} (depth=${depth}, leaf=${leaf}, L2=${l2}, sub=${sub}).`
              : `Simulated demo retrain (noise σ=${s.dataNoiseStd.toFixed(1)}, depth=${depth}, leaf=${leaf}, L2=${l2}).`,
          hyperparameters:
            m.algorithmId === 'gradient_boosting'
              ? { ...m.hyperparameters, max_depth: depth, min_samples_leaf: leaf, subsample: sub, ccp_alpha: ccp }
              : m.algorithmId === 'ridge'
                ? { ...m.hyperparameters, alpha: l2 }
                : m.algorithmId === 'decision_tree'
                  ? { ...m.hyperparameters, max_depth: depth, min_samples_leaf: leaf, ccp_alpha: ccp }
                  : { ...m.hyperparameters, max_depth: depth, min_samples_leaf: leaf },
        };
      });

      const best = [...nextModels].filter((m) => !m.isBaseline).sort((a, b) => b.r2 - a.r2)[0];
      const newRun: TrainingRunSnapshot = {
        id: `exp-run-v${runNum}`,
        label: `Run #${runNum} · ${label}`,
        createdAt: new Date().toISOString().slice(0, 16).replace('T', ' ') + ' UTC',
        experimentId: `exp_sales_tenure_v${runNum}`,
        datasetVersion: s.datasetVersion,
        featureCount: Object.values(s.columnRoles).filter((r) => r === 'Feature').length,
        excludedFeatures: s.excludedColumns,
        validationStrategy: s.splitStrategy,
        durationMs: isModerate ? 1180 : isOverRegularized ? 410 : 480,
        bestModel: best.name,
        bestR2: best.r2,
        bestRmse: best.rmse,
        bestMae: best.mae,
        baselineR2: -0.037,
        generalizationGap: best.generalizationGap,
        cvStd: best.cvStd,
        hyperparameterNotes: `${notes} · L1=${s.regL1Alpha}, L2=${l2}, depth=${depth}, leaf=${leaf}, sub=${sub}, σ=${s.dataNoiseStd}`,
        isDemoReference: true,
        models: nextModels,
      };
      return {
        experimentRuns: [newRun, ...s.experimentRuns],
        leaderboardModels: nextModels,
        selectedModelId: best.id,
        trainingElapsedMs: newRun.durationMs,
        trainingRunComplete: true,
        workflowStatus: 'Evaluated',
      };
    }),

  setSelectedModelId: (selectedModelId) => set({ selectedModelId }),
  setRankingMetric: (rankingMetric) => set({ rankingMetric }),
  setChampionPriority: (championPriority) => set({ championPriority }),
  setHealthThresholds: (healthGapThreshold, healthLowScoreThreshold) =>
    set({ healthGapThreshold, healthLowScoreThreshold }),
  setBiasVarianceIterations: (biasVarianceIterations) => set({ biasVarianceIterations }),
  setDecisionThreshold: (decisionThreshold) => set({ decisionThreshold }),
  nominateChampion: (id) =>
    set((s) => ({
      championModelId: id,
      workflowStatus: 'Champion Selected',
      leaderboardModels: s.leaderboardModels.map((m) => ({
        ...m,
        isChampion: m.id === id,
        approvalStatus: m.id === id ? 'Champion' : m.approvalStatus === 'Champion' ? 'Candidate' : m.approvalStatus,
      })),
    })),
  rejectCandidate: (id) =>
    set((s) => ({
      leaderboardModels: s.leaderboardModels.map((m) =>
        m.id === id ? { ...m, approvalStatus: 'Rejected', isChampion: false } : m
      ),
    })),
  runFinalTestEvaluation: () =>
    set((s) => {
      const champ = s.leaderboardModels.find((m) => m.id === (s.championModelId || s.selectedModelId));
      return {
        finalTestEvaluated: true,
        finalTestMetrics: {
          r2: Number(((champ?.r2 ?? 0.125) - 0.011).toFixed(3)),
          rmse: Number(((champ?.rmse ?? 15.16) + 0.24).toFixed(2)),
          mae: Number(((champ?.mae ?? 12.6) + 0.18).toFixed(2)),
          note: 'Simulated one-time locked holdout test evaluation (90 rows). Never use for hyperparameter tuning.',
        },
      };
    }),

  registerModel: (rec) => set((s) => ({ registeredModels: [rec, ...s.registeredModels] })),
  approveRegisteredModel: (id, alias) =>
    set((s) => ({
      registeredModels: s.registeredModels.map((m) =>
        m.id === id ? { ...m, approvalStatus: 'Approved', alias } : m
      ),
    })),
  addDeployment: (dep) => set((s) => ({ deployments: [dep, ...s.deployments], workflowStatus: 'Deployed' })),
  updateDeploymentStatus: (id, status) =>
    set((s) => ({ deployments: s.deployments.map((d) => (d.id === id ? { ...d, status } : d)) })),
  acknowledgeAlert: (id) =>
    set((s) => ({ alerts: s.alerts.map((a) => (a.id === id ? { ...a, status: 'Acknowledged' } : a)) })),
  setMonitoringConfig: (psiThreshold, monitoringFrequency) => set({ psiThreshold, monitoringFrequency }),
}));
