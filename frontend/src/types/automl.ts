export type WorkspaceId =
  | 'data-setup'
  | 'data-intelligence'
  | 'training-studio'
  | 'model-intelligence'
  | 'model-lifecycle';

export type WorkflowStageId = 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9;

export type ConnectorEngine =
  | 'postgresql'
  | 'mysql'
  | 'mariadb'
  | 'sqlserver'
  | 'oracle'
  | 'snowflake'
  | 'databricks'
  | 'bigquery'
  | 'redshift';

export interface ConnectionRecord {
  id: string;
  name: string;
  engine: ConnectorEngine;
  category: 'Relational' | 'Cloud Warehouse' | 'Lakehouse';
  environment: 'PROD' | 'STAGING' | 'DEV' | 'TESTING';
  host: string;
  database: string;
  status: 'healthy' | 'warning' | 'error';
  lastValidated: string;
  tablesCount: number;
  schemasCount: number;
  readOnly: boolean;
  details: Record<string, string | number | boolean>;
}

export interface SchemaColumn {
  name: string;
  dataType: 'INT' | 'FLOAT' | 'VARCHAR' | 'BOOLEAN' | 'DATE' | 'TIMESTAMP';
  nullable: boolean;
  isPrimaryKey?: boolean;
  isForeignKey?: boolean;
  isPii?: boolean;
  description?: string;
  uniqueCount: number;
  missingPct: number;
  sampleValues: string[];
}

export interface SchemaTable {
  name: string;
  schema: string;
  type: 'TABLE' | 'VIEW';
  rowCount: number;
  description: string;
  columns: SchemaColumn[];
}

export interface SchemaGroup {
  name: string;
  tables: SchemaTable[];
}

export interface JoinSpec {
  id: string;
  leftTable: string;
  rightTable: string;
  leftColumn: string;
  rightColumn: string;
  joinType: 'INNER' | 'LEFT' | 'RIGHT' | 'FULL';
  cardinalityWarning?: string;
}

export type ProblemParadigm = 'supervised' | 'unsupervised';
export type MLCategory =
  | 'regression'
  | 'classification'
  | 'forecasting'
  | 'clustering'
  | 'anomaly_detection'
  | 'recommendation'
  | 'association_rules';

export type ColumnRole =
  | 'Feature'
  | 'Target'
  | 'Identifier'
  | 'Time'
  | 'Group'
  | 'Sample Weight'
  | 'Excluded';

export type SimpleRole = 'Skip' | 'X' | 'Y';

export type PreparationMode = 'auto' | 'manual' | 'hybrid';

export type ImputationMethod =
  | 'none'
  | 'mean'
  | 'median'
  | 'mode'
  | 'constant'
  | 'knn'
  | 'ffill'
  | 'bfill'
  | 'drop_rows'
  | 'drop_column'
  | 'missing_indicator';

export type OutlierMethod = 'iqr' | 'zscore' | 'modified_zscore' | 'percentile';
export type OutlierTreatment = 'keep' | 'trim' | 'cap' | 'winsorize' | 'transform' | 'mark';
export type EncodingMethod = 'none' | 'onehot' | 'ordinal' | 'frequency' | 'target_oof' | 'binary';
export type ScalingMethod = 'none' | 'standard' | 'minmax' | 'robust' | 'maxabs';
export type TransformMethod = 'none' | 'log1p' | 'power' | 'yeo_johnson' | 'box_cox';
export type ImbalanceMethod = 'none' | 'class_weight' | 'oversample' | 'undersample' | 'smote' | 'threshold';

export interface ColumnPrepConfig {
  column: string;
  enabled: boolean;
  issue: string;
  imputation: ImputationMethod;
  constantValue?: string;
  outlierMethod: OutlierMethod;
  outlierTreatment: OutlierTreatment;
  outlierParam: number;
  encoding: EncodingMethod;
  scaling: ScalingMethod;
  transform: TransformMethod;
  aiRecommendation: string;
  expectedImpact: string;
  accepted: boolean;
}

export type NumericTransformFeOption = 'none' | 'log1p' | 'sqrt' | 'power_sq' | 'yeo_johnson';
export type InteractionFeOption = 'none' | 'products' | 'ratios' | 'poly2';
export type DateFeOption = 'none' | 'ymd' | 'weekday' | 'full_calendar';
export type FeatureSelectionFeOption = 'none' | 'variance' | 'correlation_filter' | 'mutual_info' | 'select_k_best';
export type DomainFeOption = 'none' | 'missing_count' | 'row_stats' | 'custom_ratio';

export interface FeatureEngineeringSettings {
  numericalTransformsEnabled: boolean;
  numericalTransformsMethod: NumericTransformFeOption;
  featureInteractionsEnabled: boolean;
  featureInteractionsMethod: InteractionFeOption;
  dateExtractionEnabled: boolean;
  dateExtractionMethod: DateFeOption;
  featureSelectionEnabled: boolean;
  featureSelectionMethod: FeatureSelectionFeOption;
  domainDerivedEnabled: boolean;
  domainDerivedMethod: DomainFeOption;
}

export interface GlobalPreprocessingSettings {
  numericImputation: 'median' | 'mean' | 'constant' | 'none';
  categoricalImputation: 'mode' | 'constant' | 'none';
  categoricalEncoding: 'onehot' | 'ordinal' | 'frequency' | 'none';
  scaling: 'standard' | 'minmax' | 'robust' | 'maxabs' | 'none';
  outlierHandling: 'keep' | 'cap' | 'winsorize' | 'trim';
}

export interface EngineeredFeature {
  id: string;
  name: string;
  formula: string;
  type: 'arithmetic' | 'ratio' | 'date' | 'binning' | 'interaction' | 'lag' | 'rolling' | 'group_agg';
  enabled: boolean;
  leakageSafe: boolean;
  note: string;
}

export interface DatasetRow {
  [key: string]: string | number | boolean | null;
}

export type OptimizationMetricId =
  | 'r2'
  | 'rmse'
  | 'mae'
  | 'neg_mse'
  | 'f1_weighted'
  | 'cv_f1_mean'
  | 'silhouette'
  | 'f1'
  | 'pr_auc'
  | 'unsupervised_score_margin'
  | 'smape'
  | 'ndcg_at_k'
  | 'recall_at_k';

export type AlgorithmId =
  | 'linear_regression'
  | 'ridge'
  | 'lasso'
  | 'elastic_net'
  | 'decision_tree'
  | 'random_forest'
  | 'gradient_boosting'
  | 'sgd_regressor'
  | 'xgboost'
  | 'lightgbm'
  | 'catboost'
  | 'logistic_regression'
  | 'svm'
  | 'knn'
  | 'naive_bayes'
  | 'kmeans'
  | 'minibatch_kmeans'
  | 'dbscan'
  | 'agglomerative'
  | 'gmm'
  | 'birch'
  | 'naive_last'
  | 'ridge_lag'
  | 'random_forest_lag'
  | 'gradient_boosting_lag'
  | 'arima'
  | 'sarima'
  | 'exp_smoothing'
  | 'prophet'
  | 'rf_lag'
  | 'xgb_lag'
  | 'lgbm_lag'
  | 'isolation_forest'
  | 'lof'
  | 'one_class_svm'
  | 'stat_anomaly'
  | 'popularity_baseline'
  | 'item_knn_cosine'
  | 'svd_matrix_factorization'
  | 'user_knn'
  | 'item_knn'
  | 'collab_filter'
  | 'svd'
  | 'als'
  | 'mean_baseline';

export interface AlgorithmCatalogItem {
  id: AlgorithmId;
  name: string;
  category: MLCategory;
  description: string;
  useCases: string;
  strengths: string[];
  limitations: string[];
  complexity: 'Low' | 'Medium' | 'High';
  explainability: 'High' | 'Medium' | 'Low';
  recommended: boolean;
  recommendationReason: string;
  defaultParams: Record<string, number | string | boolean>;
  needsScaling: boolean;
}

export type SplitStrategy =
  | 'random'
  | 'stratified'
  | 'group'
  | 'time'
  | 'kfold'
  | 'stratified_kfold'
  | 'group_kfold'
  | 'repeated_kfold'
  | 'timeseries_split'
  | 'timeseries_cv';

export type ComputeProfileId = 'small' | 'medium' | 'large' | 'custom';

export type ModelHealthStatus =
  | 'Healthy Generalization'
  | 'Possible Underfitting'
  | 'Possible Overfitting'
  | 'Weak and Unstable'
  | 'Below Baseline'
  | 'Insufficient Evidence'
  | 'High Validation Variability';

export interface ModelCandidateResult {
  id: string;
  runId: string;
  experimentId: string;
  algorithmId: AlgorithmId;
  name: string;
  isBaseline?: boolean;
  isChampion?: boolean;
  rank: number;
  r2: number;
  rmse: number;
  mae: number;
  mape: number;
  explainedVariance: number;
  maxError: number;
  trainR2: number;
  evalR2: number;
  cvMean: number;
  cvStd: number;
  generalizationGap: number;
  predictionCorr: number;
  health: ModelHealthStatus;
  healthExplanation: string;
  durationMs: number;
  modelSizeKb: number;
  latencyMs: number;
  hyperparameters: Record<string, string | number | boolean>;
  foldScores: number[];
  biasProxy: number;
  varianceProxy: number;
  predictionPoints?: Array<{ actual: number; predicted: number; residual: number }>;
  retrainSpread?: Array<{ iter: string; valR2: number }>;
  learningCurve?: Array<{ size: string; train: number; val: number }>;
  artifactPath?: string;
  featureImportances: Array<{
    feature: string;
    permutation: number | null;
    permutationStd: number | null;
    native: number | null;
    shap: number | null;
    coefficient?: number | null;
  }>;
  explainability?: {
    partition: string;
    problem_type: string;
    estimator: string;
    original_feature_count: number;
    transformed_feature_count: number;
    transformed_to_original?: Record<string, string>;
    methods: {
      permutation: { status: string; metric?: string; sample_count?: number; n_repeats?: number; reason?: string; features?: Array<{ feature: string; importance: number; std: number }> };
      native: { status: string; source_attribute?: string; estimator?: string; reason?: string; features?: Array<{ feature: string; importance: number }> };
      coefficients: { status: string; source_attribute?: string; estimator?: string; is_multiclass?: boolean; reason?: string; features?: Array<{ feature: string; importance: number; coefficient: number }> };
      shap: {
        status: string;
        explainer?: string | null;
        shap_version?: string;
        reason?: string;
        base_value?: number;
        eval_samples?: number;
        global?: Array<{ feature: string; mean_abs_shap: number }>;
        local_samples?: Array<{ sample_index: number; base_value: number; prediction: number | string; contributions: Array<{ feature: string; contribution: number }> }>;
      };
    };
  } | null;
  demoSource: boolean;
  approvalStatus: 'Candidate' | 'Nominated' | 'Champion' | 'Rejected';
}

export interface AIRecommendation {
  id: string;
  stage: WorkflowStageId;
  category: 'Data Quality' | 'Correlation' | 'Underfitting' | 'Overfitting' | 'Weak Predictive Signal' | 'Model Instability' | 'Configuration' | 'Leakage';
  severity: 'High' | 'Medium' | 'Low';
  title: string;
  detectedIssue: string;
  evidence: string;
  suggestedAction: string;
  expectedBenefit: string;
  tradeOff: string;
  affectedConfig: string;
  estimatedCost?: string;
  status: 'pending' | 'accepted' | 'modified' | 'ignored';
  mcpTool: string;
  configDiff?: Array<{
    key: string;
    before: string;
    after: string;
  }>;
  applyPayload?: {
    type: 'exclude_column' | 'set_imputation' | 'set_outlier' | 'set_max_depth' | 'set_min_samples_leaf' | 'set_cv' | 'set_target';
    column?: string;
    value?: string | number;
  };
}

export interface TrainingRunSnapshot {
  id: string;
  label: string;
  createdAt: string;
  experimentId: string;
  parentRunId?: string;
  connectionId?: string;
  schemaName?: string;
  tableName?: string;
  snapshotId?: string;
  problemType?: string;
  targetColumn?: string;
  timeColumn?: string;
  userColumn?: string;
  itemColumn?: string;
  optimizationMetric?: string;
  holdoutStatus?: string;
  datasetVersion: string;
  featureCount: number;
  excludedFeatures: string[];
  validationStrategy: SplitStrategy;
  durationMs: number;
  bestModel: string;
  bestMetricName?: string;
  bestR2: number | null;
  bestRmse: number | null;
  bestMae: number | null;
  baselineR2: number | null;
  generalizationGap: number;
  cvStd: number;
  hyperparameterNotes: string;
  isDemoReference: boolean;
  models: ModelCandidateResult[];
}

export interface McpToolTrace {
  id: string;
  timestamp: string;
  toolName: string;
  module: string;
  status: 'completed' | 'running' | 'warning';
  latencyMs: number;
  summary: string;
  executionId: string;
}

export interface RegisteredModelRecord {
  id: string;
  name: string;
  version: string;
  problemType?: string;
  metrics?: Record<string, number | null>;
  experimentId: string;
  trainingJobId?: string;
  runId: string;
  datasetVersion: string;
  algorithm: string;
  alias: '' | 'Candidate' | 'Champion' | 'Production' | string;
  aliases?: string[];
  mlflowSyncStatus?: string;
  mlflowSyncError?: string;
  approvalStatus: 'Pending Approval' | 'Approved' | 'Rejected' | 'Draft';
  owner: string;
  r2: number | null;
  rmse: number | null;
  mae: number | null;
  createdAt: string;
  tags: string[];
  limitations: string;
}

export interface DeploymentInputSchemaField {
  name?: string;
  type?: string;
  required?: boolean;
  [key: string]: unknown;
}

export interface DeploymentRecord {
  id: string;
  name: string;
  registeredModelId?: string;
  previousRegisteredModelId?: string;
  deploymentHistory?: Array<{
    registered_model_id: string;
    model_name: string;
    model_version: string;
    activated_at: string;
    action?: string;
  }>;
  modelName: string;
  modelVersion: string;
  environment: 'Production' | 'Staging' | 'Shadow';
  type: 'REST API' | 'Batch Inference' | 'Scheduled Job';
  status: 'Running' | 'Stopped' | 'Pending Approval' | 'Degraded' | 'Failed' | 'Unhealthy' | string;
  lastError?: string;
  servingMode?: string;
  requestsCount?: number;
  predictionsCount?: number;
  inputSchema?: string[];
  inputSchemaMeta?: DeploymentInputSchemaField[];
  inputExample?: Record<string, unknown> | null;
  computeProfile: ComputeProfileId;
  endpointUrl: string;
  requestsPerMin?: number;
  errorRate: number;
  p95LatencyMs: number;
  replicas: number;
  rateLimitRpm: number;
  timeoutSec: number;
  authMode: 'Bearer Token' | 'OAuth2 Client Credentials' | 'mTLS';
  createdAt: string;
}

export interface MonitoringAlert {
  id: string;
  severity: 'High' | 'Medium' | 'Low';
  metric: string;
  feature?: string;
  message: string;
  detectedAt: string;
  status: 'Open' | 'Acknowledged' | 'Resolved';
}
