import type {
  AIRecommendation,
  ConnectionRecord,
  DatasetRow,
  DeploymentRecord,
  McpToolTrace,
  ModelCandidateResult,
  MonitoringAlert,
  RegisteredModelRecord,
  SchemaGroup,
} from '../types/automl';

export const API_BASE =
  (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, '') ||
  'http://127.0.0.1:8008/api/v1';

export const MLFLOW_UI_BASE =
  (import.meta.env.VITE_MLFLOW_UI_URL as string | undefined)?.replace(/\/$/, '') ||
  'http://127.0.0.1:5000';

async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...(init?.headers || {}),
    },
  });
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`;
    try {
      const errBody = await res.json();
      msg = errBody.detail || JSON.stringify(errBody);
    } catch {
      const txt = await res.text();
      if (txt) msg = txt;
    }
    throw new Error(msg);
  }
  return (await res.json()) as T;
}

export interface BackendCapabilities {
  libraries: Record<string, { available: boolean; version: string | null; error: string }>;
  categories: Record<string, { available: boolean; serving_supported: boolean; optuna_supported?: boolean; optimization_metrics?: string[]; reason: string }>;
  algorithms: Array<{
    id: string;
    name: string;
    problem_types: string[];
    available: boolean;
    unavailability_reason: string;
    supports_incremental_training: boolean;
    supports_model_serving: boolean;
    supported_validation_strategies: string[];
  }>;
  serving_scope: string;
  unsupported_controls: string[];
}

export interface BackendHealth {
  status: string;
  database_url: string;
  mode: string;
  mcp_server_url: string;
  llm_provider: string;
  supported_algorithms: string[];
  supported_classifiers: string[];
  training_dependency_error?: string | null;
  sklearn_available: boolean;
  optuna_available: boolean;
  mlflow: {
    available: boolean;
    tracking_uri: string;
    experiment_name?: string;
    experiments_count?: number;
    error?: string;
  };
}

export interface TrainJobStatusResponse {
  job_id: string;
  status: 'queued' | 'running' | 'cancelling' | 'completed' | 'cancelled' | 'failed' | 'timed_out' | 'interrupted';
  stage: string;
  progress: number;
  logs: string[];
  error: string | null;
  result: RealTrainResponse | null;
}

export interface RealTrainResponse {
  preprocessing_summary?: { selected_features: string[]; output_features: string[]; pca_cumulative?: number[] };
  job_id?: string;
  experiment_id: string;
  parent_run_id: string;
  mlflow_enabled: boolean;
  mlflow_tracking_uri: string | null;
  engine: string;
  dataset_version: string;
  split_counts: { total: number; train: number; val: number; locked_test: number };
  feature_columns: string[];
  excluded_columns: string[];
  duration_ms: number;
  models: ModelCandidateResult[];
}

export interface ClassificationCandidate {
  name: string;
  runId: string;
  isBaseline: boolean;
  metrics: { cv_f1_mean: number; accuracy: number; f1: number };
}

export interface MonitoringResponse {
  problem_type?: string;
  category_monitoring?: {
    category: string;
    status: string;
    sample_size: number;
    metrics: Record<string, number | null>;
    alerts: Array<{ severity: string; metric: string; feature?: string; value: number; threshold: number; message: string }>;
    [key: string]: unknown;
  };
  config: {
    psi_threshold: number;
    ks_alpha: number;
    frequency: 'Manual' | 'Hourly' | 'Daily' | 'Weekly';
    last_status?: string;
    last_error?: string;
    mlflow_sync_status?: string;
    mlflow_sync_error?: string;
  };
  metrics: {
    prediction_volume: number;
    current_version_predictions?: number;
    current_version_requests?: number;
    lifetime_predictions?: number;
    lifetime_requests?: number;
    window_predictions?: number;
    window_requests?: number;
    window_records?: number;
    window_limit?: number;
    outcome_counts?: Record<string, number>;
    success_rate: number | null;
    error_rate: number | null;
    p50_latency_ms?: number | null;
    p95_latency_ms: number | null;
    p99_latency_ms?: number | null;
    max_psi: number | null;
  };
  mlflow?: {
    connected: boolean;
    experiment_id: string;
    run_id: string;
    model_name: string;
    model_version: string;
    run_url: string;
    reference_scope?: string;
    reference_warning?: string;
    training_metrics: Record<string, number>;
    artifacts: string[];
    execution_logs: string[];
  };
  recent_requests?: Array<{
    id: string;
    deployment_id: string;
    input: Record<string, unknown>;
    prediction: number | string | Record<string, unknown> | null;
    latency_ms: number;
    success: boolean;
    error: string;
    created_at: string;
  }>;
  drift: {
    status: string;
    message?: string;
    sample_warning?: string | null;
    reference_rows: number;
    current_rows: number;
    features: Array<{
      feature: string;
      type: string;
      psi: number;
      ks: number | null;
      ks_p_value: number | null;
      js: number;
      ref_missing_pct: number;
      cur_missing_pct: number;
      sample_size: number;
      status: string;
    }>;
    distribution_preview: Array<{ feature: string; bucket: string; ref: number; current: number }>;
    distributions_by_feature?: Record<string, Array<{ feature: string; bucket: string; ref: number; current: number }>>;
  };
  alerts: MonitoringAlert[];
}

export const api = {
  health: () => apiFetch<BackendHealth>('/health'),

  // Connections
  listConnections: () => apiFetch<{ connections: ConnectionRecord[] }>('/connections'),
  uploadCsv: async (file: File, tableName = '') => {
    const form = new FormData();
    form.append('file', file);
    if (tableName.trim()) form.append('table_name', tableName.trim());
    const res = await fetch(`${API_BASE}/connections/upload-csv`, {
      method: 'POST',
      body: form,
    });
    if (!res.ok) {
      let msg = `${res.status} ${res.statusText}`;
      try {
        const body = await res.json();
        msg = body.detail || msg;
      } catch {
        // ignore
      }
      throw new Error(msg);
    }
    return (await res.json()) as {
      snapshot_id: string;
      connection_id: string;
      schema_name: string;
      table_name: string;
      filename: string;
      rows_count: number;
      column_count: number;
      columns: string[];
      numeric_columns: string[];
      categorical_columns: string[];
      suggested_target: string;
      rows: DatasetRow[];
    };
  },
  testConnection: (payload: Record<string, unknown>) =>
    apiFetch<{ ok: boolean; latency_ms: number; schemas_count: number; tables_count: number; message: string }>(
      '/connections/test',
      { method: 'POST', body: JSON.stringify(payload) }
    ),
  createConnection: (payload: Record<string, unknown>) =>
    apiFetch<{ id: string; status: string; tables_count: number; schemas_count: number }>('/connections', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  testSavedConnection: (id: string) =>
    apiFetch<{ ok: boolean; latency_ms: number; schemas_count: number; tables_count: number }>(
      `/connections/${id}/test`,
      { method: 'POST' }
    ),
  discoverSchemas: (id: string) =>
    apiFetch<{ connection_id: string; schemas: SchemaGroup[] }>(`/connections/${id}/schemas`),

  // Datasets
  previewDataset: (connId: string, table: string, schema: string, limit = 50) =>
    apiFetch<{ rows: DatasetRow[]; columns: string[]; rows_count: number }>(
      `/datasets/${connId}/preview?table=${encodeURIComponent(table)}&schema=${encodeURIComponent(schema)}&limit=${limit}`
    ),
  createSnapshot: (payload: Record<string, unknown>) =>
    apiFetch<{ id: string; name: string; version: string; row_count: number; column_count: number }>(
      '/datasets/snapshots',
      { method: 'POST', body: JSON.stringify(payload) }
    ),

  featurePreview: (operation: 'validate-expression' | 'select' | 'pca-preview', payload: Record<string, unknown>) =>
    apiFetch<{ selected_features?: string[]; removed_features?: string[]; feature_scores?: Record<string, number | null>;
      original_count?: number; selected_count?: number; evidence?: string; duration_ms?: number;
      total_explained_pct?: number; valid?: boolean }>(
      `/automl/features/${operation}`, { method: 'POST', body: JSON.stringify(payload) }
    ),

  // Recommendations & Training
  featureAssociations: (payload: Record<string, unknown>) =>
    apiFetch<{ target_associations: { feature: string; score: number }[];
      high_correlation_pairs: { feature_a: string; feature_b: string }[] }>(
      '/automl/profile', { method: 'POST', body: JSON.stringify(payload) }
    ),
  getRecommendations: (payload: Record<string, unknown>) =>
    apiFetch<{ source: string; recommendations: AIRecommendation[] }>('/automl/recommendations', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  startTraining: (payload: Record<string, unknown>) =>
    apiFetch<{ job_id: string; status: string; engine: string }>('/automl/train/start', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  pollTraining: (jobId: string) => apiFetch<TrainJobStatusResponse>(`/automl/train/${jobId}`),
  cancelTraining: (jobId: string) =>
    apiFetch<{ job_id: string; status: string }>(`/automl/train/${jobId}/cancel`, { method: 'POST' }),
  retryTraining: (jobId: string) =>
    apiFetch<{ job_id: string; status: string; snapshot_id: string }>(`/automl/train/${jobId}/retry`, { method: 'POST' }),
  getCapabilities: () => apiFetch<BackendCapabilities>('/capabilities'),

  // Experiments & Champion
  listExperiments: () =>
    apiFetch<{
      runs: Array<{
        id: string;
        label: string;
        status: string;
        experimentId: string;
        parentRunId: string;
        connectionId?: string;
        schemaName?: string;
        snapshotId?: string;
        datasetVersion: string;
        featureCount: number;
        excludedFeatures: string[];
        durationMs: number;
        bestModel: string;
        bestMetricName?: string;
        optimizationMetric?: string;
        validationStrategy?: string;
        bestR2: number | null;
        bestRmse: number | null;
        bestMae: number | null;
        generalizationGap: number;
        cvStd: number;
        engine: string;
        hyperparameterNotes: string;
        mlflowEnabled: boolean;
        createdAt: string;
        problemType: string;
        targetColumn: string;
        tableName: string;
        timeColumn?: string;
        userColumn?: string;
        itemColumn?: string;
        holdoutStatus?: string;
        models: Array<ModelCandidateResult | ClassificationCandidate | Record<string, unknown>>;
        rawPayload?: Record<string, unknown>;
      }>;
    }>('/experiments'),
  getChampionState: (trainingJobId: string) =>
    apiFetch<{
      champion: {
        id: string;
        training_job_id: string;
        model_run_id: string;
        model_name: string;
        priority: string;
        status: string;
        approved_by: string;
      } | null;
      finalized: boolean;
      finalized_at?: string | null;
      holdout_status: 'locked' | 'evaluating' | 'completed' | 'completed_pending_mlflow_sync' | 'failed';
      holdout_evaluated: boolean;
      holdout_consumed: boolean;
      holdout_error: string;
      holdout_fingerprint: string;
      holdout_evaluated_at?: string | null;
      mlflow_sync_status?: string;
      mlflow_sync_error?: string;
      holdout_metrics: Record<string, unknown> | null;
    }>(`/automl/champion/${encodeURIComponent(trainingJobId)}`),
  selectChampion: (payload: { training_job_id: string; model_run_id: string; model_name: string; priority: string }) =>
    apiFetch<{ id: string; status: string; finalized: boolean; holdout_status: string }>('/automl/champion/select', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  finalizeChampion: (payload: { training_job_id: string; model_run_id: string }) =>
    apiFetch<{
      champion: { id: string; model_run_id: string; model_name: string; status: string } | null;
      finalized: boolean;
      holdout_status: 'locked' | 'evaluating' | 'completed' | 'completed_pending_mlflow_sync' | 'failed';
      holdout_consumed: boolean;
      idempotent_replay?: boolean;
    }>('/automl/champion/finalize', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  evaluateHoldout: (trainingJobId: string, modelRunId: string) =>
    apiFetch<Record<string, unknown> & {
      problem_type?: string;
      n_rows?: number;
      note?: string;
      holdout_status?: 'locked' | 'evaluating' | 'completed' | 'completed_pending_mlflow_sync' | 'failed';
      holdout_consumed?: boolean;
      holdout_fingerprint?: string;
      holdout_evaluated_at?: string;
      mlflow_logged?: boolean;
      mlflow_sync_status?: string;
      mlflow_sync_error?: string;
      idempotent_replay?: boolean;
    }>(
      `/automl/champion/evaluate-holdout?training_job_id=${encodeURIComponent(trainingJobId)}&model_run_id=${encodeURIComponent(modelRunId)}`,
      { method: 'POST' }
    ),

  // Registry
  listModels: () => apiFetch<{ models: RegisteredModelRecord[]; sync_errors?: Record<string, string> }>('/models'),
  registerModel: (payload: { training_job_id: string; run_id: string; model_name: string; alias: string }) =>
    apiFetch<{ id: string; name: string; version: string; alias: string; run_id: string }>('/models/register', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  approveModel: (modelId: string, decision: 'Approved' | 'Rejected' = 'Approved', notes = '') =>
    apiFetch<{ id: string; approval_status: string; approved_by: string }>(`/models/${modelId}/approve`, {
      method: 'POST',
      body: JSON.stringify({ alias: decision, notes }),
    }),
  getModelEligibility: (modelId: string) =>
    apiFetch<{
      model_id: string;
      name: string;
      version: string;
      eligible: boolean;
      checks: Record<string, boolean>;
      reasons: string[];
    }>(`/models/${modelId}/eligibility`),
  promoteModel: (modelId: string, alias: 'Candidate' | 'Champion' | 'Production', notes = '') =>
    apiFetch<{ id: string; alias: string; approval_status: string }>(`/models/${modelId}/promote`, {
      method: 'POST',
      body: JSON.stringify({ alias, notes }),
    }),

  // Deployments & Real Inference
  listDeployments: () => apiFetch<{ deployments: DeploymentRecord[] }>('/deployments'),
  createDeployment: (payload: {
    registered_model_id: string;
    name: string;
    environment: string;
    deployment_type: string;
    serving_mode?: 'mlflow_models_serve';
  }) =>
    apiFetch<{ id: string; status: string; endpoint_url: string; input_schema: string[] }>('/deployments', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  updateDeploymentStatus: (depId: string, status: 'Running' | 'Stopped') =>
    apiFetch<{ id: string; status: string }>(`/deployments/${depId}/status?status=${status}`, { method: 'POST' }),
  deleteDeployment: (depId: string) =>
    apiFetch<{ deleted: string; name: string }>(`/deployments/${depId}`, { method: 'DELETE' }),
  rollbackDeployment: (depId: string, registered_model_id: string) =>
    apiFetch<{ id: string; previous: string; current: string; status: string; model_uri: string }>(
      `/deployments/${depId}/rollback`,
      { method: 'POST', body: JSON.stringify({ registered_model_id }) }
    ),
  predict: (depId: string, features: Record<string, unknown>) =>
    apiFetch<{
      deployment_id: string;
      model: string;
      prediction: number | string | Record<string, number | string>;
      latency_ms: number;
      features_used: string[];
    }>(`/deployments/${depId}/predict`, { method: 'POST', body: JSON.stringify({ features }) }),

  predictBatch: (depId: string, records: Array<Record<string, unknown>>) =>
    apiFetch<{
      deployment_id: string;
      model: string;
      serving_scope: string;
      count: number;
      latency_ms: number;
      request_ids: string[];
      predictions: Array<number | string | Record<string, number | string>>;
    }>(`/deployments/${depId}/predict-batch`, { method: 'POST', body: JSON.stringify({ records }) }),

  // Monitoring
  getMonitoring: (deploymentId = '') =>
    apiFetch<MonitoringResponse>(`/monitoring${deploymentId ? `?deployment_id=${encodeURIComponent(deploymentId)}` : ''}`),
  recordFeedback: (depId: string, requestId: string, actualValue: number | string) =>
    apiFetch<{ status: string; request_id: string; actual_value: number | string }>(
      `/deployments/${encodeURIComponent(depId)}/feedback`,
      { method: 'POST', body: JSON.stringify({ request_id: requestId, actual_value: actualValue }) }
    ),
  saveMonitoringConfig: (payload: { deployment_id?: string; psi_threshold: number; ks_alpha: number; frequency: string }) =>
    apiFetch<{ status: string; deployment_id?: string }>('/monitoring/config', { method: 'POST', body: JSON.stringify(payload) }),
  runMonitoringCheck: (deploymentId = '') =>
    apiFetch<{ status: string; new_alerts: number; mlflow_sync_status?: string; mlflow_sync_error?: string }>(
      `/monitoring/run${deploymentId ? `?deployment_id=${encodeURIComponent(deploymentId)}` : ''}`,
      { method: 'POST' }
    ),
  ackAlert: (id: string) => apiFetch<{ id: string; status: string }>(`/monitoring/alerts/${id}/ack`, { method: 'POST' }),
  resolveAlert: (id: string) => apiFetch<{ id: string; status: string }>(`/monitoring/alerts/${id}/resolve`, { method: 'POST' }),

  // MCP Tools, Traces & Live LLM Copilot
  listMcpTools: () =>
    apiFetch<{
      llm: { configured: boolean; provider: string; model: string; base_url: string };
      mcp_server?: {
        url: string;
        reachable: boolean;
        protocol_initialized: boolean;
        transport: string;
        tool_count: number;
        execution_mode: 'mcp_transport' | 'deterministic_service';
        error?: string;
      };
      tools: Array<{ name: string; module: string; mode: string; requires_job: boolean; description: string }>;
    }>('/mcp/tools'),
  listMcpTraces: () => apiFetch<{ traces: McpToolTrace[] }>('/mcp/traces'),
  invokeTool: (toolName: string, args: Record<string, unknown> = {}) =>
    apiFetch<{ summary: string; execution_id: string; execution_mode: string; tool_name: string; latency_ms: number; result: unknown }>('/mcp/invoke', {
      method: 'POST',
      body: JSON.stringify({ tool_name: toolName, arguments: args }),
    }),
  askLlm: (payload: {
    connection_id: string;
    schema_name: string;
    table_name: string;
    target_column: string;
    training_job_id?: string;
    question: string;
  }) =>
    apiFetch<{ model: string; latency_ms: number; answer: string }>('/llm/ask', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  // Association Rules (MLflow is the authoritative model lifecycle platform — no GitHub export)
  runAssociationRules: (payload: {
    connection_id: string;
    schema_name: string;
    table_name: string;
    selected_columns: string[];
    excluded_columns: string[];
    min_support: number;
    min_confidence: number;
    min_lift: number;
  }) =>
    apiFetch<{
      algorithm: string;
      transactions: number;
      frequent_1_itemsets: number;
      rules_count: number;
      duration_ms: number;
      mlflow_logged: boolean;
      experiment_id: string;
      run_id: string;
      rules: Array<{ antecedent: string[]; consequent: string[]; support: number; confidence: number; lift: number; count: number }>;
    }>('/automl/association-rules', { method: 'POST', body: JSON.stringify(payload) }),
  runClustering: (payload: {
    connection_id: string;
    schema_name: string;
    table_name: string;
    snapshot_id?: string;
    selected_columns?: string[];
    excluded_columns?: string[];
    row_filter_sql?: string;
    custom_sql?: string;
    sampling_strategy?: string;
    sample_size?: number;
    algorithms?: string[];
    n_clusters?: number;
    random_seed?: number;
    optuna_enabled?: boolean;
    optuna_trials?: number;
    prep_configs?: Record<string, unknown>;
    feature_engineering?: Record<string, unknown>;
  }) =>
    apiFetch<{
      problem_type: string;
      engine: string;
      job_id?: string;
      experiment_id?: string;
      parent_run_id?: string;
      mlflow_enabled?: boolean;
      dataset_snapshot_id?: string;
      optimization_metric?: string;
      rows: number;
      duration_ms: number;
      models: Array<{ algorithmId: string; name: string; runId?: string; pyfuncUri?: string | null; pyfuncStatus?: string; silhouette?: number | null; metrics?: Record<string, number | null>; hyperparameters?: Record<string, unknown>; optunaTrials?: Array<{ number: number; params: Record<string, unknown>; score: number; metric: string }>; durationMs: number }>;
    }>('/automl/clustering/run', { method: 'POST', body: JSON.stringify(payload) }),
  runAnomaly: (payload: {
    connection_id: string;
    schema_name: string;
    table_name: string;
    snapshot_id?: string;
    selected_columns?: string[];
    excluded_columns?: string[];
    row_filter_sql?: string;
    custom_sql?: string;
    sampling_strategy?: string;
    sample_size?: number;
    algorithms?: string[];
    contamination?: number;
    random_seed?: number;
    optuna_enabled?: boolean;
    optuna_trials?: number;
    label_column?: string;
    optimization_metric?: string;
    prep_configs?: Record<string, unknown>;
    feature_engineering?: Record<string, unknown>;
  }) =>
    apiFetch<{
      problem_type: string;
      engine: string;
      job_id?: string;
      experiment_id?: string;
      parent_run_id?: string;
      mlflow_enabled?: boolean;
      dataset_snapshot_id?: string;
      optimization_metric?: string;
      labeled_evaluation?: boolean;
      rows: number;
      duration_ms: number;
      models: Array<{ algorithmId: string; name: string; runId?: string; pyfuncUri?: string | null; pyfuncStatus?: string; anomalies_detected: number; anomaly_rate_pct: number; score_mean: number; score_p95: number; objective_score?: number; hyperparameters?: Record<string, unknown>; optunaTrials?: Array<{ number: number; params: Record<string, unknown>; score: number; metric: string }>; durationMs: number }>;
    }>('/automl/anomaly/run', { method: 'POST', body: JSON.stringify(payload) }),
  runForecasting: (payload: {
    connection_id: string;
    schema_name: string;
    table_name: string;
    snapshot_id?: string;
    selected_columns?: string[];
    excluded_columns?: string[];
    row_filter_sql?: string;
    custom_sql?: string;
    sampling_strategy?: string;
    sample_size?: number;
    time_column: string;
    target_column: string;
    algorithms?: string[];
    n_lags?: number;
    horizon?: number;
    cv_folds: number;
    test_size?: number;
    random_seed?: number;
    optuna_enabled?: boolean;
    optuna_trials?: number;
    optimization_metric?: 'rmse' | 'mae' | 'smape';
    prep_configs?: Record<string, unknown>;
    feature_engineering?: Record<string, unknown>;
  }) =>
    apiFetch<{
      problem_type: string;
      engine: string;
      job_id?: string;
      experiment_id: string;
      parent_run_id: string;
      dataset_snapshot_id?: string;
      optimization_metric?: string;
      n_timestamps: number;
      horizon: number;
      duration_ms: number;
      models: Array<{ algorithmId: string; name: string; isBaseline: boolean; runId: string; pyfuncUri?: string | null; metrics: Record<string, number | null>; hyperparameters?: Record<string, unknown>; optunaTrials?: Array<{ number: number; params: Record<string, unknown>; score: number; metric: string }>; forecast: number[]; rank: number }>;
    }>('/automl/forecasting/run', { method: 'POST', body: JSON.stringify(payload) }),
  runRecommendation: (payload: {
    connection_id: string;
    schema_name: string;
    table_name: string;
    snapshot_id?: string;
    selected_columns?: string[];
    excluded_columns?: string[];
    row_filter_sql?: string;
    custom_sql?: string;
    sampling_strategy?: string;
    sample_size?: number;
    user_column: string;
    item_column: string;
    rating_column?: string;
    algorithms?: string[];
    top_k?: number;
    n_factors?: number;
    random_seed?: number;
    optuna_enabled?: boolean;
    optuna_trials?: number;
    optimization_metric?: 'ndcg_at_k' | 'recall_at_k';
    prep_configs?: Record<string, unknown>;
    feature_engineering?: Record<string, unknown>;
  }) =>
    apiFetch<{
      problem_type: string;
      engine: string;
      job_id?: string;
      experiment_id: string;
      parent_run_id: string;
      dataset_snapshot_id?: string;
      optimization_metric?: string;
      n_users: number;
      n_items: number;
      evaluated_users: number;
      top_k: number;
      duration_ms: number;
      models: Array<{ algorithmId: string; name: string; isBaseline: boolean; runId: string; pyfuncUri?: string | null; metrics: Record<string, number | null>; hyperparameters?: Record<string, unknown>; optunaTrials?: Array<{ number: number; params: Record<string, unknown>; score: number; metric: string }>; sample_recommendations?: Array<{ user: string; items: Array<{ item: string; score: number }> }>; rank: number }>;
    }>('/automl/recommendation/run', { method: 'POST', body: JSON.stringify(payload) }),

  // Real Validation, Preprocessing Preview & ProvAI Suggestion Chat
  runValidation: (payload: {
    connection_id: string;
    schema_name: string;
    table_name: string;
    snapshot_id?: string;
    selected_columns: string[];
    target_column?: string;
    excluded_columns: string[];
    ml_category: string;
    corr_method: string;
    corr_threshold: number;
  }) =>
    apiFetch<{
      checks: Array<{ id: string; title: string; detail: string; status: 'Pass' | 'Warning' | 'Blocking' }>;
      report: unknown;
      drift: { status?: string; features?: Array<{ feature: string; psi?: number; status?: string }> } | null;
      duration_ms: number;
      logs: Array<{ ts: string; stage: string; level: string; message: string }>;
    }>('/automl/validate', { method: 'POST', body: JSON.stringify(payload) }),

  previewPreprocessing: (payload: {
    connection_id: string;
    schema_name: string;
    table_name: string;
    snapshot_id?: string;
    selected_columns: string[];
    target_column?: string;
    excluded_columns: string[];
    prep_configs?: Record<string, unknown>;
    global_prep: Record<string, unknown>;
    feature_eng: Record<string, unknown>;
    feature_engineering?: Record<string, unknown>;
  }) =>
    apiFetch<{
      sampled_for_preview: boolean;
      duration_ms: number;
      before: { rows: number; columns: number; missing_cells: number; duplicates: number };
      after: { rows: number; columns: number; missing_cells: number; imputed_cells: number; outliers_capped: number; encoded_expansion: number };
      created_features: string[];
      dropped_features: string[];
      logs: Array<{ ts: string; stage: string; level: string; message: string }>;
    }>('/automl/preprocess/preview', { method: 'POST', body: JSON.stringify(payload) }),

  provaiChat: (payload: {
    connection_id: string;
    schema_name: string;
    table_name: string;
    selected_columns: string[];
    target_column?: string;
    excluded_columns: string[];
    training_job_id?: string;
    question: string;
  }) =>
    apiFetch<{
      execution_id: string;
      answer: string;
      source: string;
      model: string;
      latency_ms: number;
      suggestion: {
        paradigm: 'supervised' | 'unsupervised';
        problem_type: string;
        target_column: string;
        excluded_columns: string[];
        recommended_algorithms: string[];
        reason: string;
        train_pct: number;
        val_pct: number;
        test_pct: number;
        cv_folds: number;
        batch_enabled: boolean;
        batch_size: number;
        optuna_enabled: boolean;
        optuna_trials: number;
        quality_score: number;
        rows: number;
        columns: number;
        leakage_count: number;
      };
      logs: Array<{ ts: string; stage: string; level: string; message: string }>;
    }>('/provai/chat', { method: 'POST', body: JSON.stringify(payload) }),

  getModelExplainability: (trainingJobId: string, algorithmId: string) =>
    apiFetch<Record<string, unknown>>(
      `/automl/explain/${encodeURIComponent(trainingJobId)}/${encodeURIComponent(algorithmId)}`
    ),
};
