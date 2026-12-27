import type {
  AIRecommendation,
  AlgorithmCatalogItem,
  ConnectionRecord,
  ConnectorEngine,
  DeploymentRecord,
  MLCategory,
  McpToolTrace,
  ModelCandidateResult,
  MonitoringAlert,
  RegisteredModelRecord,
  SchemaGroup,
  TrainingRunSnapshot,
} from '../types/automl';

export const SUPPORTED_REAL_ALGORITHMS = new Set([
  'gradient_boosting',
  'decision_tree',
  'ridge',
  'lasso',
  'elastic_net',
  'random_forest',
]);

export interface ConnectorDefinition {
  engine: ConnectorEngine;
  name: string;
  category: 'Relational' | 'Cloud Warehouse' | 'Lakehouse';
  badge: string;
  defaultPort?: number;
  description: string;
  fields: Array<{
    key: string;
    label: string;
    type: 'text' | 'number' | 'password' | 'select';
    placeholder?: string;
    required?: boolean;
    options?: string[];
    defaultValue?: string;
  }>;
}

export const CONNECTOR_DEFINITIONS: ConnectorDefinition[] = [
  {
    engine: 'postgresql',
    name: 'PostgreSQL',
    category: 'Relational',
    badge: 'PG',
    defaultPort: 5432,
    description: 'Enterprise OLTP & analytics databases with read-only role enforcement.',
    fields: [
      { key: 'name', label: 'Connection Name', type: 'text', placeholder: 'prod-db (PostgreSQL)', required: true },
      { key: 'host', label: 'Host', type: 'text', placeholder: 'pg-prod.internal.provai.io', required: true },
      { key: 'port', label: 'Port', type: 'number', defaultValue: '5432', required: true },
      { key: 'database', label: 'Database', type: 'text', placeholder: 'sales', required: true },
      { key: 'username', label: 'Username', type: 'text', placeholder: 'automl_readonly', required: true },
      { key: 'password', label: 'Password', type: 'password', placeholder: 'â€¢â€¢â€¢â€¢â€¢â€¢â€¢â€¢â€¢â€¢', required: true },
      { key: 'sslMode', label: 'SSL Mode', type: 'select', options: ['require', 'verify-full', 'verify-ca', 'prefer', 'disable'], defaultValue: 'require' },
      { key: 'timeout', label: 'Connection Timeout (s)', type: 'number', defaultValue: '30' },
    ],
  },
  {
    engine: 'databricks',
    name: 'Databricks',
    category: 'Lakehouse',
    badge: 'DBX',
    description: 'Unity Catalog SQL Warehouses and lakehouse feature tables.',
    fields: [
      { key: 'name', label: 'Connection Name', type: 'text', placeholder: 'lakehouse-prod (Databricks)', required: true },
      { key: 'hostname', label: 'Server Hostname', type: 'text', placeholder: 'adb-48291029.azuredatabricks.net', required: true },
      { key: 'httpPath', label: 'HTTP Path', type: 'text', placeholder: '/sql/1.0/warehouses/a93b82c1', required: true },
      { key: 'catalog', label: 'Catalog', type: 'text', placeholder: 'enterprise_prod', required: true },
      { key: 'authMethod', label: 'Authentication Method', type: 'select', options: ['Personal Access Token', 'OAuth M2M', 'OAuth U2M'], defaultValue: 'OAuth M2M' },
      { key: 'token', label: 'Access Token / Client Secret', type: 'password', placeholder: 'dapiâ€¢â€¢â€¢â€¢â€¢â€¢â€¢â€¢â€¢â€¢', required: true },
    ],
  },
  {
    engine: 'snowflake',
    name: 'Snowflake',
    category: 'Cloud Warehouse',
    badge: 'SF',
    description: 'Cloud data warehouse with role-based virtual warehouse isolation.',
    fields: [
      { key: 'name', label: 'Connection Name', type: 'text', placeholder: 'snowflake-analytics', required: true },
      { key: 'account', label: 'Account Identifier', type: 'text', placeholder: 'orgname-accountname', required: true },
      { key: 'warehouse', label: 'Warehouse', type: 'text', placeholder: 'AUTOML_WH_XS', required: true },
      { key: 'database', label: 'Database', type: 'text', placeholder: 'REVENUE_DW', required: true },
      { key: 'schema', label: 'Default Schema', type: 'text', placeholder: 'ANALYTICS' },
      { key: 'role', label: 'Role', type: 'text', placeholder: 'PROVAI_READER', required: true },
      { key: 'username', label: 'Username', type: 'text', placeholder: 'svc_provai', required: true },
      { key: 'password', label: 'Key Pair / Password', type: 'password', placeholder: 'â€¢â€¢â€¢â€¢â€¢â€¢â€¢â€¢â€¢â€¢', required: true },
    ],
  },
  {
    engine: 'mysql',
    name: 'MySQL',
    category: 'Relational',
    badge: 'MY',
    defaultPort: 3306,
    description: 'MySQL 8.x transactional read replicas for tabular modeling.',
    fields: [
      { key: 'name', label: 'Connection Name', type: 'text', placeholder: 'mysql-crm-replica', required: true },
      { key: 'host', label: 'Host', type: 'text', placeholder: 'mysql-ro.internal', required: true },
      { key: 'port', label: 'Port', type: 'number', defaultValue: '3306', required: true },
      { key: 'database', label: 'Database', type: 'text', placeholder: 'crm', required: true },
      { key: 'username', label: 'Username', type: 'text', placeholder: 'ro_user', required: true },
      { key: 'password', label: 'Password', type: 'password', placeholder: 'â€¢â€¢â€¢â€¢â€¢â€¢â€¢â€¢â€¢â€¢', required: true },
      { key: 'sslCa', label: 'SSL CA Mode', type: 'select', options: ['REQUIRED', 'VERIFY_IDENTITY', 'PREFERRED'], defaultValue: 'REQUIRED' },
    ],
  },
  {
    engine: 'mariadb',
    name: 'MariaDB',
    category: 'Relational',
    badge: 'MD',
    defaultPort: 3306,
    description: 'MariaDB Enterprise Server and ColumnStore read endpoints.',
    fields: [
      { key: 'name', label: 'Connection Name', type: 'text', placeholder: 'mariadb-ops', required: true },
      { key: 'host', label: 'Host', type: 'text', placeholder: 'maria-ro.internal', required: true },
      { key: 'port', label: 'Port', type: 'number', defaultValue: '3306', required: true },
      { key: 'database', label: 'Database', type: 'text', placeholder: 'operations', required: true },
      { key: 'username', label: 'Username', type: 'text', required: true },
      { key: 'password', label: 'Password', type: 'password', required: true },
    ],
  },
  {
    engine: 'sqlserver',
    name: 'Microsoft SQL Server',
    category: 'Relational',
    badge: 'SQL',
    defaultPort: 1433,
    description: 'SQL Server & Azure SQL Managed Instance read-only connectors.',
    fields: [
      { key: 'name', label: 'Connection Name', type: 'text', placeholder: 'mssql-finance', required: true },
      { key: 'host', label: 'Server Host', type: 'text', placeholder: 'sql-fin.corp.local', required: true },
      { key: 'port', label: 'Port', type: 'number', defaultValue: '1433', required: true },
      { key: 'database', label: 'Database', type: 'text', placeholder: 'FinanceDW', required: true },
      { key: 'authMode', label: 'Auth Mode', type: 'select', options: ['SQL Auth', 'Azure AD Service Principal', 'Windows Integrated'], defaultValue: 'SQL Auth' },
      { key: 'username', label: 'Username', type: 'text', required: true },
      { key: 'password', label: 'Password', type: 'password', required: true },
    ],
  },
  {
    engine: 'oracle',
    name: 'Oracle',
    category: 'Relational',
    badge: 'ORA',
    defaultPort: 1521,
    description: 'Oracle Database 19c/23ai using Service Name or TNS descriptor.',
    fields: [
      { key: 'name', label: 'Connection Name', type: 'text', placeholder: 'oracle-erp', required: true },
      { key: 'host', label: 'Host', type: 'text', placeholder: 'ora-erp.corp.local', required: true },
      { key: 'port', label: 'Port', type: 'number', defaultValue: '1521', required: true },
      { key: 'serviceName', label: 'Service Name', type: 'text', placeholder: 'ERPPROD_RO', required: true },
      { key: 'username', label: 'Username', type: 'text', required: true },
      { key: 'password', label: 'Password', type: 'password', required: true },
    ],
  },
  {
    engine: 'bigquery',
    name: 'BigQuery',
    category: 'Cloud Warehouse',
    badge: 'BQ',
    description: 'Google Cloud BigQuery datasets via scoped service account.',
    fields: [
      { key: 'name', label: 'Connection Name', type: 'text', placeholder: 'bq-growth', required: true },
      { key: 'projectId', label: 'GCP Project ID', type: 'text', placeholder: 'acme-analytics-prod', required: true },
      { key: 'dataset', label: 'Default Dataset', type: 'text', placeholder: 'growth_marts', required: true },
      { key: 'location', label: 'Location', type: 'select', options: ['US', 'EU', 'asia-south1', 'us-central1'], defaultValue: 'US' },
      { key: 'serviceAccount', label: 'Service Account JSON', type: 'password', placeholder: '{"type": "service_account", ...}', required: true },
    ],
  },
  {
    engine: 'redshift',
    name: 'Amazon Redshift',
    category: 'Cloud Warehouse',
    badge: 'RS',
    defaultPort: 5439,
    description: 'Amazon Redshift provisioned & serverless read clusters.',
    fields: [
      { key: 'name', label: 'Connection Name', type: 'text', placeholder: 'redshift-bi', required: true },
      { key: 'endpoint', label: 'Cluster Endpoint', type: 'text', placeholder: 'bi-prod.abc.us-east-1.redshift.amazonaws.com', required: true },
      { key: 'port', label: 'Port', type: 'number', defaultValue: '5439', required: true },
      { key: 'database', label: 'Database', type: 'text', placeholder: 'dev', required: true },
      { key: 'iamRole', label: 'IAM Role ARN (optional)', type: 'text', placeholder: 'arn:aws:iam::123456:role/ProvAIRead' },
      { key: 'username', label: 'Username', type: 'text', required: true },
      { key: 'password', label: 'Password', type: 'password', required: true },
    ],
  },
];

// Runtime collections start EMPTY â€” all records MUST come from the live backend API.
export const INITIAL_CONNECTIONS: ConnectionRecord[] = [];
export const DATABASE_SCHEMAS: SchemaGroup[] = [];
export const DEMO_LEADERBOARD_MODELS: ModelCandidateResult[] = [];
export const INITIAL_RECOMMENDATIONS: AIRecommendation[] = [];
export const INITIAL_EXPERIMENT_RUNS: TrainingRunSnapshot[] = [];
export const INITIAL_MCP_TRACES: McpToolTrace[] = [];
export const INITIAL_REGISTERED_MODELS: RegisteredModelRecord[] = [];
export const INITIAL_DEPLOYMENTS: DeploymentRecord[] = [];
export const INITIAL_MONITORING_ALERTS: MonitoringAlert[] = [];

export const ALGORITHM_CATALOG: AlgorithmCatalogItem[] = [
  // Regression
  { id: 'linear_regression', name: 'Linear Regression', category: 'regression', description: 'Ordinary least squares linear baseline with direct coefficient interpretation.', useCases: 'Quick interpretable baseline for linear relationships', strengths: ['Fast training', 'Fully interpretable coefficients'], limitations: ['Sensitive to multicollinearity & outliers'], complexity: 'Low', explainability: 'High', recommended: false, recommendationReason: 'Good reference linear check alongside Ridge.', defaultParams: { fit_intercept: true }, needsScaling: true },
  { id: 'ridge', name: 'Ridge Regression', category: 'regression', description: 'L2-regularized linear model that stabilizes correlated predictors.', useCases: 'Tabular regression with collinear features', strengths: ['Handles multicollinearity well', 'Low variance'], limitations: ['Linear boundary only', 'Does not zero out coefficients'], complexity: 'Low', explainability: 'High', recommended: true, recommendationReason: 'Strong regularized linear benchmark for 600-row dataset.', defaultParams: { alpha: 1.0 }, needsScaling: true },
  { id: 'lasso', name: 'Lasso', category: 'regression', description: 'L1-regularized regression performing implicit feature selection.', useCases: 'Sparse tabular regression', strengths: ['Eliminates irrelevant features'], limitations: ['Unstable among highly correlated pairs'], complexity: 'Low', explainability: 'High', recommended: false, recommendationReason: 'Consider when feature pruning is prioritized.', defaultParams: { alpha: 0.1 }, needsScaling: true },
  { id: 'elastic_net', name: 'Elastic Net', category: 'regression', description: 'Combines L1 and L2 regularization penalties.', useCases: 'Balanced sparsity and stability', strengths: ['Handles grouped correlated predictors'], limitations: ['Requires tuning l1_ratio'], complexity: 'Low', explainability: 'High', recommended: false, recommendationReason: 'Useful alternative to Ridge & Lasso.', defaultParams: { alpha: 0.2, l1_ratio: 0.5 }, needsScaling: true },
  { id: 'decision_tree', name: 'Decision Tree', category: 'regression', description: 'Single interpretable regression tree with axis-aligned splits.', useCases: 'Rule extraction & non-linear baselines', strengths: ['Easy rule visualization', 'No scaling needed'], limitations: ['Prone to high variance / overfitting'], complexity: 'Low', explainability: 'High', recommended: true, recommendationReason: 'Included for explainable rule diagnostics.', defaultParams: { max_depth: 12, min_samples_leaf: 1 }, needsScaling: false },
  { id: 'random_forest', name: 'Random Forest', category: 'regression', description: 'Bagged ensemble of decorrelated decision trees.', useCases: 'Robust non-linear tabular modeling', strengths: ['Strong out-of-box performance', 'Resistant to scaling'], limitations: ['Can overfit small datasets without depth limits'], complexity: 'Medium', explainability: 'Medium', recommended: true, recommendationReason: 'Reliable non-linear ensemble comparator.', defaultParams: { n_estimators: 200, max_depth: 10, min_samples_leaf: 2 }, needsScaling: false },
  { id: 'gradient_boosting', name: 'Gradient Boosting', category: 'regression', description: 'Sequential boosting ensemble minimizing residual squared error.', useCases: 'High-accuracy structured tabular data', strengths: ['Strong bias reduction', 'Handles mixed feature interactions'], limitations: ['Sensitive to learning rate & depth'], complexity: 'Medium', explainability: 'Medium', recommended: true, recommendationReason: 'Top candidate for mixed numeric/categorical signals.', defaultParams: { n_estimators: 120, learning_rate: 0.08, max_depth: 4, min_samples_leaf: 3 }, needsScaling: false },
  { id: 'xgboost', name: 'XGBoost', category: 'regression', description: 'Regularized gradient boosted trees with exact/hist splitting.', useCases: 'Enterprise tabular regression benchmarks', strengths: ['Built-in L1/L2 regularization', 'Handles missing values natively'], limitations: ['Needs careful tuning on small N'], complexity: 'High', explainability: 'Medium', recommended: true, recommendationReason: 'Adds explicit L1/L2 leaf regularization to curb overfitting.', defaultParams: { n_estimators: 150, learning_rate: 0.05, max_depth: 4, subsample: 0.8 }, needsScaling: false },
  { id: 'lightgbm', name: 'LightGBM', category: 'regression', description: 'Leaf-wise histogram gradient boosting optimized for speed.', useCases: 'Large tabular datasets & fast CV sweeps', strengths: ['Fast training', 'Low memory footprint'], limitations: ['Leaf-wise splits can overfit small datasets (<1k rows)'], complexity: 'Medium', explainability: 'Medium', recommended: false, recommendationReason: 'Use with min_child_samples constraint on 600 rows.', defaultParams: { n_estimators: 120, num_leaves: 15, min_child_samples: 20 }, needsScaling: false },
  { id: 'catboost', name: 'CatBoost', category: 'regression', description: 'Oblivious trees with native ordered categorical encoding.', useCases: 'Datasets rich in categorical features', strengths: ['Minimal encoding leakage', 'Strong default generalization'], limitations: ['Slightly slower CPU build on wide tables'], complexity: 'High', explainability: 'Medium', recommended: false, recommendationReason: 'Excellent for region/contract categoricals.', defaultParams: { iterations: 250, depth: 5, learning_rate: 0.05 }, needsScaling: false },

  // Classification
  { id: 'logistic_regression', name: 'Logistic Regression', category: 'classification', description: 'Linear probabilistic classifier with calibrated log-odds.', useCases: 'Churn, risk scoring, compliance models', strengths: ['Fast, interpretable odds ratios'], limitations: ['Linear decision boundary'], complexity: 'Low', explainability: 'High', recommended: true, recommendationReason: 'Standard calibrated baseline.', defaultParams: { C: 1.0 }, needsScaling: true },
  { id: 'decision_tree', name: 'Decision Tree', category: 'classification', description: 'Rule-based classification tree.', useCases: 'Transparent policy rules', strengths: ['Human-readable rules'], limitations: ['High variance'], complexity: 'Low', explainability: 'High', recommended: true, recommendationReason: 'Rule auditability.', defaultParams: { max_depth: 8 }, needsScaling: false },
  { id: 'random_forest', name: 'Random Forest', category: 'classification', description: 'Bagged tree ensemble for classification.', useCases: 'General-purpose tabular classification', strengths: ['Robust to noise'], limitations: ['Memory footprint'], complexity: 'Medium', explainability: 'Medium', recommended: true, recommendationReason: 'Strong ensemble baseline.', defaultParams: { n_estimators: 200 }, needsScaling: false },
  { id: 'gradient_boosting', name: 'Gradient Boosting', category: 'classification', description: 'Boosted trees optimizing log-loss.', useCases: 'High-precision ranking & scoring', strengths: ['Strong ROC-AUC'], limitations: ['Can overfit small classes'], complexity: 'Medium', explainability: 'Medium', recommended: true, recommendationReason: 'Top candidate.', defaultParams: { n_estimators: 120, max_depth: 3 }, needsScaling: false },
  { id: 'xgboost', name: 'XGBoost', category: 'classification', description: 'Regularized gradient boosted classifier.', useCases: 'Imbalanced & tabular classification', strengths: ['scale_pos_weight support'], limitations: ['Requires tuning'], complexity: 'High', explainability: 'Medium', recommended: true, recommendationReason: 'Strong tabular benchmark.', defaultParams: { n_estimators: 150, max_depth: 4 }, needsScaling: false },
  { id: 'lightgbm', name: 'LightGBM', category: 'classification', description: 'Fast leaf-wise GBDT classifier.', useCases: 'Large-scale classification', strengths: ['Very fast on CPU'], limitations: ['Sensitive on small N'], complexity: 'Medium', explainability: 'Medium', recommended: false, recommendationReason: 'Speed-oriented option.', defaultParams: { num_leaves: 15 }, needsScaling: false },
  { id: 'catboost', name: 'CatBoost', category: 'classification', description: 'Ordered boosting with native categorical support.', useCases: 'High-cardinality categorical classification', strengths: ['Out-of-box accuracy'], limitations: ['Heavier model size'], complexity: 'High', explainability: 'Medium', recommended: false, recommendationReason: 'Great categorical handling.', defaultParams: { iterations: 250 }, needsScaling: false },
  { id: 'svm', name: 'SVM', category: 'classification', description: 'Support Vector Machine with RBF/linear kernel.', useCases: 'Small-to-medium clean numeric datasets', strengths: ['Strong margin generalization'], limitations: ['Poor scaling on >20k rows'], complexity: 'High', explainability: 'Low', recommended: false, recommendationReason: 'Optional kernel comparator.', defaultParams: { C: 1.0, kernel: 'rbf' }, needsScaling: true },
  { id: 'knn', name: 'KNN', category: 'classification', description: 'Instance-based nearest neighbor classifier.', useCases: 'Local similarity baselines', strengths: ['Non-parametric'], limitations: ['Curse of dimensionality'], complexity: 'Low', explainability: 'Medium', recommended: false, recommendationReason: 'Baseline similarity check.', defaultParams: { n_neighbors: 7 }, needsScaling: true },
  { id: 'naive_bayes', name: 'Naive Bayes', category: 'classification', description: 'Probabilistic Gaussian/Bernoulli classifier.', useCases: 'Ultra-fast baseline screening', strengths: ['Tiny footprint, instant fit'], limitations: ['Conditional independence assumption'], complexity: 'Low', explainability: 'High', recommended: false, recommendationReason: 'Fast lower-bound check.', defaultParams: { var_smoothing: 1e-9 }, needsScaling: false },

  // Clustering
  { id: 'kmeans', name: 'K-Means', category: 'clustering', description: 'Centroid-based partitioning minimizing inertia.', useCases: 'Customer segmentation', strengths: ['Fast, scalable'], limitations: ['Assumes spherical clusters'], complexity: 'Low', explainability: 'High', recommended: true, recommendationReason: 'Default segmentation baseline.', defaultParams: { n_clusters: 4 }, needsScaling: true },
  { id: 'dbscan', name: 'DBSCAN', category: 'clustering', description: 'Density-based clustering with noise detection.', useCases: 'Arbitrary shapes & outlier groups', strengths: ['Auto-detects cluster count'], limitations: ['Sensitive to eps'], complexity: 'Medium', explainability: 'Medium', recommended: true, recommendationReason: 'Flags irregular noise clusters.', defaultParams: { eps: 0.5, min_samples: 5 }, needsScaling: true },
  { id: 'agglomerative', name: 'Agglomerative Clustering', category: 'clustering', description: 'Hierarchical bottom-up linkage clustering.', useCases: 'Taxonomy & segment trees', strengths: ['Produces dendrogram'], limitations: ['O(nÂ²) memory'], complexity: 'Medium', explainability: 'High', recommended: false, recommendationReason: 'Great for small cohorts.', defaultParams: { n_clusters: 4, linkage: 'ward' }, needsScaling: true },
  { id: 'gmm', name: 'Gaussian Mixture Model', category: 'clustering', description: 'Soft probabilistic clustering with elliptical covariances.', useCases: 'Overlapping customer personas', strengths: ['Membership probabilities'], limitations: ['Sensitive to initialization'], complexity: 'Medium', explainability: 'Medium', recommended: false, recommendationReason: 'Provides soft cluster scores.', defaultParams: { n_components: 4 }, needsScaling: true },
  { id: 'birch', name: 'BIRCH', category: 'clustering', description: 'Incremental tree-based clustering for large tables.', useCases: 'Memory-bounded clustering', strengths: ['Single-pass scan'], limitations: ['Numeric features only'], complexity: 'Low', explainability: 'Medium', recommended: false, recommendationReason: 'Efficient alternative.', defaultParams: { threshold: 0.5, n_clusters: 4 }, needsScaling: true },

  // Forecasting
  { id: 'arima', name: 'ARIMA', category: 'forecasting', description: 'Classical autoregressive integrated moving average.', useCases: 'Univariate stationary series', strengths: ['Statistically grounded'], limitations: ['Weak with multiple seasonalities'], complexity: 'Low', explainability: 'High', recommended: true, recommendationReason: 'Standard baseline.', defaultParams: { p: 1, d: 1, q: 1 }, needsScaling: false },
  { id: 'sarima', name: 'SARIMA', category: 'forecasting', description: 'Seasonal ARIMA with periodic differencing.', useCases: 'Monthly/weekly seasonal revenue', strengths: ['Explicit seasonal intervals'], limitations: ['Slow grid search'], complexity: 'Medium', explainability: 'High', recommended: true, recommendationReason: 'Captures seasonality.', defaultParams: { s: 12 }, needsScaling: false },
  { id: 'exp_smoothing', name: 'Exponential Smoothing', category: 'forecasting', description: 'Holt-Winters trend & seasonality smoothing.', useCases: 'Smooth business KPIs', strengths: ['Fast, resilient'], limitations: ['No exogenous regressors'], complexity: 'Low', explainability: 'High', recommended: true, recommendationReason: 'Reliable baseline.', defaultParams: { seasonal: 'add' }, needsScaling: false },
  { id: 'prophet', name: 'Prophet', category: 'forecasting', description: 'Additive trend, seasonality & holiday decomposition.', useCases: 'Executive revenue & demand forecasting', strengths: ['Handles missing days & holidays'], limitations: ['Can over-extrapolate trends'], complexity: 'Medium', explainability: 'High', recommended: true, recommendationReason: 'Strong business interpretability.', defaultParams: { seasonality_mode: 'additive' }, needsScaling: false },
  { id: 'rf_lag', name: 'Random Forest (Lag Features)', category: 'forecasting', description: 'Lag-engineered Random Forest regressor.', useCases: 'Exogenous multi-feature forecasting', strengths: ['Non-linear interactions'], limitations: ['No trend extrapolation'], complexity: 'Medium', explainability: 'Medium', recommended: false, recommendationReason: 'Useful with rich drivers.', defaultParams: { lags: 7 }, needsScaling: false },
  { id: 'xgb_lag', name: 'XGBoost (Lag Features)', category: 'forecasting', description: 'Gradient boosted lag-feature forecaster.', useCases: 'Multi-driver demand forecasting', strengths: ['High accuracy'], limitations: ['Requires careful CV'], complexity: 'High', explainability: 'Medium', recommended: true, recommendationReason: 'Top ML forecaster.', defaultParams: { lags: 14 }, needsScaling: false },
  { id: 'lgbm_lag', name: 'LightGBM (Lag Features)', category: 'forecasting', description: 'Fast histogram boosted lag forecaster.', useCases: 'Many concurrent series', strengths: ['Fast training'], limitations: ['Needs tuning'], complexity: 'Medium', explainability: 'Medium', recommended: false, recommendationReason: 'Scalable alternative.', defaultParams: { lags: 14 }, needsScaling: false },

  // Anomaly Detection
  { id: 'isolation_forest', name: 'Isolation Forest', category: 'anomaly_detection', description: 'Tree-based isolation scoring for outliers.', useCases: 'Fraud, billing & telemetry anomalies', strengths: ['Scales linearly', 'No labels needed'], limitations: ['Contamination hyperparameter sensitive'], complexity: 'Low', explainability: 'Medium', recommended: true, recommendationReason: 'Best general-purpose detector.', defaultParams: { contamination: 0.03 }, needsScaling: false },
  { id: 'lof', name: 'Local Outlier Factor', category: 'anomaly_detection', description: 'Local density deviation scoring.', useCases: 'Clustered anomaly detection', strengths: ['Finds local context anomalies'], limitations: ['Slow on large N'], complexity: 'Medium', explainability: 'Medium', recommended: true, recommendationReason: 'Strong complement to IF.', defaultParams: { n_neighbors: 20 }, needsScaling: true },
  { id: 'one_class_svm', name: 'One-Class SVM', category: 'anomaly_detection', description: 'Boundary-based novelty detector.', useCases: 'Clean reference-only anomaly checks', strengths: ['Sharp non-linear frontier'], limitations: ['Sensitive to scaling'], complexity: 'High', explainability: 'Low', recommended: false, recommendationReason: 'Optional strict boundary check.', defaultParams: { nu: 0.03 }, needsScaling: true },
  { id: 'stat_anomaly', name: 'Statistical Anomaly Detection', category: 'anomaly_detection', description: 'Robust MAD / Z-score univariate scoring.', useCases: 'KPI & billing guardrails', strengths: ['Instant, transparent thresholds'], limitations: ['Ignores feature interactions'], complexity: 'Low', explainability: 'High', recommended: true, recommendationReason: 'Explainable baseline.', defaultParams: { z_threshold: 3.5 }, needsScaling: false },

  // Recommendation
  { id: 'user_knn', name: 'User-based KNN', category: 'recommendation', description: 'Collaborative recommendations from similar users.', useCases: 'Small-to-medium user catalogs', strengths: ['Intuitive neighborhood rationale'], limitations: ['Cold-start sensitivity'], complexity: 'Low', explainability: 'High', recommended: true, recommendationReason: 'Interpretable collaborative baseline.', defaultParams: { k: 25 }, needsScaling: false },
  { id: 'item_knn', name: 'Item-based KNN', category: 'recommendation', description: 'Item-to-item similarity recommendations.', useCases: 'Cross-sell & product affinity', strengths: ['Stable item neighborhoods'], limitations: ['Popularity bias'], complexity: 'Low', explainability: 'High', recommended: true, recommendationReason: 'Strong stability for SaaS add-ons.', defaultParams: { k: 20 }, needsScaling: false },
  { id: 'collab_filter', name: 'Collaborative Filtering', category: 'recommendation', description: 'Matrix interaction baseline model.', useCases: 'Implicit interaction ranking', strengths: ['Balanced precision@K'], limitations: ['Needs interaction density'], complexity: 'Medium', explainability: 'Medium', recommended: true, recommendationReason: 'Core recommender candidate.', defaultParams: { factors: 32 }, needsScaling: false },
  { id: 'svd', name: 'SVD', category: 'recommendation', description: 'Truncated singular value decomposition factorization.', useCases: 'Explicit ratings & affinity prediction', strengths: ['Compact latent factors'], limitations: ['Cold-start needs fallback'], complexity: 'Medium', explainability: 'Low', recommended: true, recommendationReason: 'Accurate latent factorization.', defaultParams: { n_factors: 32 }, needsScaling: false },
  { id: 'als', name: 'ALS', category: 'recommendation', description: 'Alternating Least Squares for implicit feedback.', useCases: 'Large sparse click/order logs', strengths: ['Parallelizable CPU updates'], limitations: ['Tuning regularization'], complexity: 'High', explainability: 'Low', recommended: false, recommendationReason: 'Preferred for large sparse sets.', defaultParams: { factors: 48, reg: 0.05 }, needsScaling: false },
];

export const CATEGORY_META: Record<
  MLCategory,
  { label: string; paradigm: 'supervised' | 'unsupervised'; prompt: string; example: string; targetRequired: boolean }
> = {
  classification: {
    label: 'Classification',
    paradigm: 'supervised',
    prompt: 'Will something happen or not?',
    example: 'e.g. Which customers will churn?',
    targetRequired: true,
  },
  regression: {
    label: 'Regression',
    paradigm: 'supervised',
    prompt: 'How much, or how many?',
    example: 'e.g. Customer tenure_months or spend',
    targetRequired: true,
  },
  forecasting: {
    label: 'Forecasting',
    paradigm: 'supervised',
    prompt: 'What will happen over time?',
    example: "e.g. Next month's revenue",
    targetRequired: true,
  },
  clustering: {
    label: 'Clustering',
    paradigm: 'unsupervised',
    prompt: 'Which records group naturally?',
    example: 'e.g. Customer behavioral segments',
    targetRequired: false,
  },
  anomaly_detection: {
    label: 'Anomaly Detection',
    paradigm: 'unsupervised',
    prompt: 'Which records look unusual?',
    example: 'e.g. Billing spikes or fraud events',
    targetRequired: false,
  },
  recommendation: {
    label: 'Recommendation Systems',
    paradigm: 'unsupervised',
    prompt: 'What items fit each user?',
    example: 'e.g. Next best SaaS add-on',
    targetRequired: false,
  },
  association_rules: {
    label: 'Association Rules',
    paradigm: 'unsupervised',
    prompt: 'Which items or values occur together?',
    example: 'e.g. Co-occurring contract & support patterns (Apriori)',
    targetRequired: false,
  },
};
