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

const API_BASE = 'http://127.0.0.1:8008/api/v1';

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

export interface BackendHealth {
  status: string;
  database_url: string;
  mode: string;
  mcp_server_url: string;
  llm_provider: string;
  supported_algorithms: string[];
  sklearn_available: boolean;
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
  status: 'running' | 'completed' | 'cancelled' | 'failed';
  stage: string;
  progress: number;
  logs: string[];
  error: string | null;
  result: RealTrainResponse | null;
}

export interface RealTrainResponse {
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

export interface MonitoringResponse {
  config: { psi_threshold: number; ks_alpha: number; frequency: 'Hourly' | 'Daily' | 'Weekly' };
  metrics: {
    prediction_volume: number;
    success_rate: number | null;
    error_rate: number | null;
    p95_latency_ms: number | null;
    max_psi: number | null;
  };
  drift: {
    status: string;
    message?: string;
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
  getSalesCustomers: () =>
    apiFetch<{ table: string; testing_environment: boolean; rows_count: number; columns: string[]; rows: DatasetRow[] }>(
      '/datasets/sales/customers'
    ),
  previewDataset: (connId: string, table: string, schema: string, limit = 50) =>
    apiFetch<{ rows: DatasetRow[]; columns: string[]; rows_count: number }>(
      `/datasets/${connId}/preview?table=${encodeURIComponent(table)}&schema=${encodeURIComponent(schema)}&limit=${limit}`
    ),
  regenerateTestingDataset: (payload: {
    seed: number;
    noise_std: number;
    missing_rate: number;
    outlier_rate: number;
    shuffle_rows: boolean;
  }) =>
    apiFetch<{ testing_environment: boolean; rows_count: number; seed: number; rows: DatasetRow[] }>(
      '/datasets/regenerate',
      { method: 'POST', body: JSON.stringify(payload) }
    ),
  createSnapshot: (payload: Record<string, unknown>) =>
    apiFetch<{ id: string; name: string; version: string; row_count: number; column_count: number }>(
      '/datasets/snapshots',
      { method: 'POST', body: JSON.stringify(payload) }
    ),

  // Recommendations & Training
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

  // Experiments & Champion
  listExperiments: () =>
    apiFetch<{
      runs: Array<{
        id: string;
        label: string;
        status: string;
        experimentId: string;
        parentRunId: string;
        datasetVersion: string;
        featureCount: number;
        excludedFeatures: string[];
        durationMs: number;
        bestModel: string;
        bestR2: number;
        bestRmse: number;
        bestMae: number;
        generalizationGap: number;
        cvStd: number;
        engine: string;
        hyperparameterNotes: string;
        mlflowEnabled: boolean;
        createdAt: string;
        models: ModelCandidateResult[];
      }>;
    }>('/experiments'),
  selectChampion: (payload: { training_job_id: string; model_run_id: string; model_name: string; priority: string }) =>
    apiFetch<{ id: string; status: string }>('/automl/champion/select', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  evaluateHoldout: (trainingJobId: string, modelRunId: string) =>
    apiFetch<{ r2: number; rmse: number; mae: number; n_rows: number; note: string }>(
      `/automl/champion/evaluate-holdout?training_job_id=${encodeURIComponent(trainingJobId)}&model_run_id=${encodeURIComponent(modelRunId)}`,
      { method: 'POST' }
    ),

  // Registry
  listModels: () => apiFetch<{ models: RegisteredModelRecord[] }>('/models'),
  registerModel: (payload: { training_job_id: string; run_id: string; model_name: string; alias: string }) =>
    apiFetch<{ id: string; name: string; version: string; alias: string; run_id: string }>('/models/register', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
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
    compute_profile: string;
  }) =>
    apiFetch<{ id: string; status: string; endpoint_url: string; input_schema: string[] }>('/deployments', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  updateDeploymentStatus: (depId: string, status: 'Running' | 'Stopped') =>
    apiFetch<{ id: string; status: string }>(`/deployments/${depId}/status?status=${status}`, { method: 'POST' }),
  predict: (depId: string, features: Record<string, unknown>) =>
    apiFetch<{
      deployment_id: string;
      model: string;
      prediction: Record<string, number>;
      latency_ms: number;
      features_used: string[];
    }>(`/deployments/${depId}/predict`, { method: 'POST', body: JSON.stringify({ features }) }),

  // Monitoring
  getMonitoring: (deploymentId = '') =>
    apiFetch<MonitoringResponse>(`/monitoring${deploymentId ? `?deployment_id=${encodeURIComponent(deploymentId)}` : ''}`),
  saveMonitoringConfig: (payload: { psi_threshold: number; ks_alpha: number; frequency: string }) =>
    apiFetch<{ status: string }>('/monitoring/config', { method: 'POST', body: JSON.stringify(payload) }),
  runMonitoringCheck: (deploymentId = '') =>
    apiFetch<{ status: string; new_alerts: number }>(`/monitoring/run${deploymentId ? `?deployment_id=${encodeURIComponent(deploymentId)}` : ''}`, {
      method: 'POST',
    }),
  ackAlert: (id: string) => apiFetch<{ id: string; status: string }>(`/monitoring/alerts/${id}/ack`, { method: 'POST' }),

  // MCP Traces
  listMcpTraces: () => apiFetch<{ traces: McpToolTrace[] }>('/mcp/traces'),
  invokeTool: (toolName: string, args: Record<string, unknown> = {}) =>
    apiFetch<{ execution_id: string; execution_mode: string; result: unknown }>('/mcp/invoke', {
      method: 'POST',
      body: JSON.stringify({ tool_name: toolName, arguments: args }),
    }),
};
