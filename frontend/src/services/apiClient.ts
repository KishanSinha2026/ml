import type { DatasetRow, ModelCandidateResult } from '../types/automl';

const API_BASE = 'http://127.0.0.1:8008/api/v1';

export interface BackendHealth {
  status: string;
  database_url: string;
  mode: string;
  mcp_server_url: string;
  llm_provider: string;
  mlflow: {
    available: boolean;
    tracking_uri: string;
    experiment_name?: string;
    experiments_count?: number;
    error?: string;
  };
}

export interface RealTrainResponse {
  experiment_id: string;
  parent_run_id: string;
  mlflow_enabled: boolean;
  mlflow_tracking_uri: string | null;
  dataset_version: string;
  split_counts: { total: number; train: number; val: number; locked_test: number };
  feature_columns: string[];
  excluded_columns: string[];
  duration_ms: number;
  optional_libraries_available: string[];
  models: ModelCandidateResult[];
}

export async function checkBackendHealth(): Promise<BackendHealth | null> {
  try {
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), 1800);
    const res = await fetch(`${API_BASE}/health`, { signal: controller.signal });
    window.clearTimeout(timer);
    if (!res.ok) return null;
    return (await res.json()) as BackendHealth;
  } catch {
    return null;
  }
}

export async function fetchBackendCustomers(): Promise<DatasetRow[] | null> {
  try {
    const res = await fetch(`${API_BASE}/datasets/sales/customers`);
    if (!res.ok) return null;
    const data = await res.json();
    return data.rows as DatasetRow[];
  } catch {
    return null;
  }
}

export async function regenerateBackendDataset(payload: {
  seed: number;
  noise_std: number;
  missing_rate: number;
  outlier_rate: number;
  shuffle_rows: boolean;
}): Promise<DatasetRow[] | null> {
  try {
    const res = await fetch(`${API_BASE}/datasets/regenerate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!res.ok) return null;
    const data = await res.json();
    return data.rows as DatasetRow[];
  } catch {
    return null;
  }
}

export async function runRealTraining(payload: {
  target_column: string;
  excluded_columns: string[];
  algorithms: string[];
  cv_folds: number;
  random_seed: number;
  shuffle_split: boolean;
  remove_duplicates: boolean;
  reg_l1_alpha: number;
  reg_l2_lambda: number;
  elastic_l1_ratio: number;
  tree_max_depth: number;
  tree_min_samples_leaf: number;
  tree_subsample: number;
  tree_ccp_alpha: number;
  gap_threshold: number;
  low_score_threshold: number;
  bv_iterations: number;
  dataset_version: string;
  run_label: string;
}): Promise<RealTrainResponse> {
  const res = await fetch(`${API_BASE}/automl/train`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    throw new Error(`Training API failed (${res.status}): ${await res.text()}`);
  }
  return (await res.json()) as RealTrainResponse;
}

export async function registerRealMlflowModel(runId: string, modelName: string, alias: string) {
  const res = await fetch(`${API_BASE}/models/register`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ run_id: runId, model_name: modelName, alias }),
  });
  if (!res.ok) {
    throw new Error(`MLflow registration failed: ${await res.text()}`);
  }
  return res.json();
}

export async function invokeBackendMcpTool(toolName: string, args: Record<string, unknown> = {}) {
  const res = await fetch(`${API_BASE}/mcp/invoke`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ tool_name: toolName, arguments: args }),
  });
  if (!res.ok) throw new Error(`MCP invoke failed: ${await res.text()}`);
  return res.json();
}

export async function fetchBackendMcpTraces() {
  try {
    const res = await fetch(`${API_BASE}/mcp/traces`);
    if (!res.ok) return null;
    const data = await res.json();
    return data.traces;
  } catch {
    return null;
  }
}

export async function fetchBackendExperiments() {
  try {
    const res = await fetch(`${API_BASE}/experiments`);
    if (!res.ok) return null;
    const data = await res.json();
    return data.runs as Array<{
      id: string;
      label: string;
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
      hyperparameterNotes: string;
      mlflowEnabled: boolean;
      createdAt: string;
      models: ModelCandidateResult[];
    }>;
  } catch {
    return null;
  }
}
