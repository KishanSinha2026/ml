import { useEffect, useState } from 'react';
import { Sparkles, Loader2, ChevronDown, ChevronUp, Check, AlertTriangle, Ban } from 'lucide-react';
import { Badge, Button } from './ui/primitives';
import { api } from '../services/apiClient';
import {
  ALGORITHM_CATALOG,
  METRIC_LABELS,
  getSupportedMetricOrDefault,
} from '../services/capabilityCatalog';
import { getSupportedAlgorithmsForCategory, useAutoMLStore } from '../stores/useAutoMLStore';
import type {
  AlgorithmId,
  MLCategory,
  OptimizationMetricId,
  SplitStrategy,
  WorkflowStageId,
} from '../types/automl';

interface SuggestionItem {
  label: string;
  detail?: string;
  tone?: 'info' | 'warn' | 'ok' | 'err';
  actionLabel?: string;
  onAction?: () => void;
}

interface StepSuggestionState {
  summary: string;
  mode: string;
  latencyMs: number;
  items: SuggestionItem[];
  applyAllLabel?: string;
  onApplyAll?: () => void;
  applied?: boolean;
}

const STEP_HINTS: Record<WorkflowStageId, { title: string; subtitle: string; toolLabel: string }> = {
  1: {
    title: 'Experiment Setup',
    subtitle: 'Check available backend ML engines or suggest problem type from your active dataset.',
    toolLabel: 'capabilities / auto_select',
  },
  2: {
    title: 'Data Source Profiling',
    subtitle: 'Run real metadata profiling, missingness, duplicates, and transparent quality score.',
    toolLabel: 'analyze_dataset_metadata',
  },
  3: {
    title: 'Validation Strategy',
    subtitle: 'Recommend cross-validation split strategy, folds, and holdout ratio.',
    toolLabel: 'recommend_validation_strategy',
  },
  4: {
    title: 'Feature & Leakage Check',
    subtitle: 'Scan for leakage signals, high-correlation pairs, and category recommendations.',
    toolLabel: 'detect_data_leakage',
  },
  5: {
    title: 'Preprocessing Plan',
    subtitle: 'Generate imputation, outlier, and scaling suggestions from measured column stats.',
    toolLabel: 'recommend_preprocessing_and_algorithms',
  },
  6: {
    title: 'Training Configuration',
    subtitle: 'Suggest valid algorithms, objective metric, CV folds, and Optuna budget for this category.',
    toolLabel: 'auto_select_training_parameters',
  },
  7: {
    title: 'Evaluation & Diagnostics',
    subtitle: 'Compare candidates, diagnose model health, and suggest regularization adjustments.',
    toolLabel: 'compare_models / diagnose_model_health',
  },
  8: {
    title: 'Governance & Readiness',
    subtitle: 'Check real backend production eligibility and blocking reasons for the selected version.',
    toolLabel: 'check_deployment_readiness',
  },
  9: {
    title: 'Review & Handoff',
    subtitle: 'Summarize quality, evaluation health, and deployment readiness before handoff.',
    toolLabel: 'llm_explain_and_advise',
  },
};

export function StepAiSuggestion({ stage }: { stage: WorkflowStageId }) {
  const {
    backendConnected,
    backendHealth,
    backendCapabilities,
    selectedConnectionId,
    selectedSchema,
    selectedTable,
    uploadedSnapshot,
    selectedDatasetColumns,
    excludedColumns,
    targetColumn,
    timeColumn,
    entityIdColumn,
    itemColumn,
    mlCategory,
    activeJobId,
    registeredModels,
    rowFilterSql,
    customSqlMode,
    samplingStrategy,
    setTrainingSettings,
    setRegularization,
    setColumnRole,
    setGlobalPrep,
    updateColumnPrep,
    addStepLogs,
    refreshMcpTraces,
  } = useAutoMLStore();

  const [expanded, setExpanded] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<StepSuggestionState | null>(null);

  const contextKey = `${stage}|${selectedConnectionId}|${selectedSchema}|${selectedTable}|${mlCategory}|${targetColumn}|${activeJobId || ''}|${registeredModels.length}`;

  useEffect(() => {
    setResult(null);
    setError(null);
    setExpanded(false);
  }, [contextKey]);

  const activeSnapshotId =
    uploadedSnapshot &&
    uploadedSnapshot.connection === selectedConnectionId &&
    uploadedSnapshot.schema === selectedSchema &&
    uploadedSnapshot.table === selectedTable &&
    !rowFilterSql.trim() &&
    !customSqlMode &&
    samplingStrategy === 'none'
      ? uploadedSnapshot.id
      : undefined;

  const baseArgs = {
    connection_id: selectedConnectionId,
    schema_name: selectedSchema,
    table_name: selectedTable,
    snapshot_id: activeSnapshotId,
    selected_columns: selectedDatasetColumns,
    excluded_columns: excludedColumns,
    target_column: targetColumn || '',
    time_column: timeColumn || undefined,
    user_column: entityIdColumn || undefined,
    item_column: itemColumn || undefined,
    ml_category: mlCategory,
    training_job_id: activeJobId || undefined,
  };

  const hint = STEP_HINTS[stage];

  const markApplied = (msg: string) => {
    setResult((prev) => (prev ? { ...prev, applied: true } : prev));
    addStepLogs([{ stage: hint.title, level: 'OK', message: msg }]);
  };

  const runSuggestion = async () => {
    if (!backendConnected) {
      setExpanded(true);
      setError('Backend is offline. Connect to FastAPI to fetch live ProvAI Suggestions.');
      return;
    }
    setExpanded(true);
    setLoading(true);
    setError(null);
    try {
      let next: StepSuggestionState | null = null;

      if (stage === 1) {
        if (selectedTable) {
          const res = await api.invokeTool('auto_select_training_parameters', baseArgs);
          const r = res.result as {
            rows: number;
            ml_category: MLCategory;
            parameters: { algorithms: string[]; optimization_metric: string; split_strategy: string };
            reasons: string[];
          };
          next = {
            summary: res.summary,
            mode: res.execution_mode,
            latencyMs: res.latency_ms,
            items: [
              { label: `Detected category: ${r.ml_category.replace('_', ' ')}`, detail: `Metric: ${METRIC_LABELS[r.parameters.optimization_metric] || r.parameters.optimization_metric} · Split: ${r.parameters.split_strategy}`, tone: 'ok' },
              ...r.reasons.slice(0, 4).map((rs) => ({ label: rs, tone: 'info' as const })),
            ],
            applyAllLabel: r.ml_category !== mlCategory ? `Switch to ${r.ml_category.replace('_', ' ')}` : undefined,
            onApplyAll: r.ml_category !== mlCategory
              ? () => {
                  useAutoMLStore.getState().setMLCategory(r.ml_category);
                  markApplied(`Switched ML category to ${r.ml_category} based on ProvAI Suggestion.`);
                }
              : undefined,
          };
        } else {
          const caps = backendCapabilities || (await api.getCapabilities());
          const availCats = Object.entries(caps.categories)
            .filter(([, v]) => v.available)
            .map(([k]) => k.replace('_', ' '));
          next = {
            summary: `${availCats.length} ML categories ready in active runtime`,
            mode: 'capabilities_registry',
            latencyMs: 1,
            items: [
              { label: 'Available categories', detail: availCats.join(', '), tone: 'ok' },
              { label: 'Next step', detail: 'Upload or select a dataset in Step 2 (Source) to unlock live profiling, leakage detection, and parameter recommendations.', tone: 'info' },
              { label: 'Serving scope', detail: caps.serving_scope, tone: 'info' },
            ],
          };
        }
      } else if (stage === 2) {
        if (!selectedTable) throw new Error('Upload or select a CSV dataset first to run metadata profiling.');
        const res = await api.invokeTool('analyze_dataset_metadata', baseArgs);
        const r = res.result as {
          rows: number;
          columns: number;
          duplicates: number;
          missing_cells: number;
          total_outliers?: number;
          quality_score?: { total?: number; note?: string };
          constant_columns?: string[];
          recommended_problem_type?: string;
        };
        next = {
          summary: res.summary,
          mode: res.execution_mode,
          latencyMs: res.latency_ms,
          items: [
            { label: `Dataset shape: ${r.rows?.toLocaleString()} rows × ${r.columns} cols`, detail: `Duplicates: ${r.duplicates} · Missing cells: ${r.missing_cells}`, tone: r.missing_cells > 0 || r.duplicates > 0 ? 'warn' : 'ok' },
            ...(r.quality_score?.total != null ? [{ label: `Quality score: ${r.quality_score.total}/100`, detail: r.quality_score.note, tone: (r.quality_score.total >= 80 ? 'ok' : 'warn') as 'ok' | 'warn' }] : []),
            ...(r.constant_columns && r.constant_columns.length > 0 ? [{ label: `Constant column(s): ${r.constant_columns.join(', ')}`, detail: 'Consider excluding these in Step 4.', tone: 'warn' as const }] : []),
            ...(r.recommended_problem_type ? [{ label: `Suggested paradigm/type: ${r.recommended_problem_type}`, tone: 'info' as const }] : []),
          ],
        };
      } else if (stage === 3) {
        if (!selectedTable) throw new Error('Select a dataset in Step 2 first.');
        const res = await api.invokeTool('recommend_validation_strategy', baseArgs);
        const r = res.result as {
          rows: number;
          recommended_strategy: SplitStrategy;
          recommended_cv_folds: number;
          recommended_split: { train_pct: number; val_pct: number; test_pct: number };
          reason: string;
        };
        next = {
          summary: res.summary,
          mode: res.execution_mode,
          latencyMs: res.latency_ms,
          items: [
            { label: `Strategy: ${r.recommended_strategy} (${r.recommended_cv_folds}-fold)`, detail: `Train/Val/Test: ${r.recommended_split.train_pct}% / ${r.recommended_split.val_pct}% / ${r.recommended_split.test_pct}%`, tone: 'ok' },
            { label: r.reason, tone: 'info' },
          ],
          applyAllLabel: 'Apply Split Strategy',
          onApplyAll: () => {
            setTrainingSettings({
              splitStrategy: r.recommended_strategy,
              cvFolds: r.recommended_cv_folds,
              trainPct: r.recommended_split.train_pct,
              valPct: r.recommended_split.val_pct,
              testPct: r.recommended_split.test_pct,
            });
            markApplied(`Applied ${r.recommended_strategy} (${r.recommended_cv_folds}-fold) from ProvAI Suggestion.`);
          },
        };
      } else if (stage === 4) {
        if (!selectedTable) throw new Error('Select a dataset in Step 2 first.');
        const [leakRes, recRes] = await Promise.all([
          api.invokeTool('detect_data_leakage', baseArgs),
          api.invokeTool('recommend_preprocessing_and_algorithms', baseArgs),
        ]);
        const leak = leakRes.result as {
          leakage_findings?: Array<{ feature: string; severity: string; type: string; metric?: number; message: string }>;
          high_correlation_pairs?: Array<{ col_a: string; col_b: string; value?: number }>;
        };
        const recs = recRes.result as { recommended_algorithms?: string[] };
        const findings = leak.leakage_findings || [];
        const items: SuggestionItem[] = findings.length > 0
          ? findings.slice(0, 6).map((f) => ({
              label: `[${f.severity}] ${f.feature} — ${f.type}`,
              detail: f.message,
              tone: 'warn' as const,
              actionLabel: excludedColumns.includes(f.feature) ? 'Excluded' : `Exclude ${f.feature}`,
              onAction: excludedColumns.includes(f.feature)
                ? undefined
                : () => {
                    setColumnRole(f.feature, 'Excluded');
                    markApplied(`Excluded flagged column '${f.feature}'.`);
                  },
            }))
          : [{ label: 'No leakage findings detected by the executed analysis.', tone: 'ok' }];
        if ((leak.high_correlation_pairs || []).length > 0) {
          items.push({
            label: `${leak.high_correlation_pairs!.length} high-correlation feature pair(s)`,
            detail: 'Review in Correlation tab before training linear models.',
            tone: 'info',
          });
        }
        if (recs.recommended_algorithms?.length) {
          items.push({
            label: `Suggested algorithms for ${mlCategory.replace('_', ' ')}`,
            detail: recs.recommended_algorithms.join(', '),
            tone: 'info',
          });
        }
        next = {
          summary: leakRes.summary,
          mode: leakRes.execution_mode,
          latencyMs: leakRes.latency_ms + recRes.latency_ms,
          items,
        };
      } else if (stage === 5) {
        if (!selectedTable) throw new Error('Select a dataset in Step 2 first.');
        const res = await api.invokeTool('recommend_preprocessing_and_algorithms', baseArgs);
        const r = res.result as {
          recommendations?: Array<{
            title: string;
            severity: string;
            evidence: string;
            suggestedAction: string;
            applyPayload?: { type: string; column?: string; value?: string };
          }>;
        };
        const recList = r.recommendations || [];
        next = {
          summary: res.summary,
          mode: res.execution_mode,
          latencyMs: res.latency_ms,
          items: recList.length > 0
            ? recList.slice(0, 6).map((rc) => {
                const payload = rc.applyPayload;
                let actionLabel: string | undefined;
                let onAction: (() => void) | undefined;
                if (payload?.type === 'set_imputation' && payload.column && payload.value) {
                  actionLabel = `Apply ${payload.value}`;
                  onAction = () => {
                    updateColumnPrep(payload.column!, { imputation: payload.value as 'median' | 'mean' | 'mode' | 'constant' });
                    markApplied(`Set imputation=${payload.value} on '${payload.column}'.`);
                  };
                } else if (payload?.type === 'set_outlier' && payload.column && payload.value) {
                  actionLabel = 'Cap IQR';
                  onAction = () => {
                    updateColumnPrep(payload.column!, { outlierTreatment: 'cap' });
                    markApplied(`Set outlier treatment=cap on '${payload.column}'.`);
                  };
                } else if (payload?.type === 'exclude_column' && payload.column) {
                  actionLabel = `Exclude ${payload.column}`;
                  onAction = () => {
                    setColumnRole(payload.column!, 'Excluded');
                    markApplied(`Excluded '${payload.column}' based on preprocessing advice.`);
                  };
                }
                return {
                  label: rc.title,
                  detail: `${rc.suggestedAction} (${rc.evidence})`,
                  tone: rc.severity === 'High' ? 'warn' : 'info',
                  actionLabel,
                  onAction,
                };
              })
            : [{ label: 'No extra preprocessing changes needed; default pipeline is clean.', tone: 'ok' }],
          applyAllLabel: 'Use Recommended Defaults',
          onApplyAll: () => {
            setGlobalPrep({ numericImputation: 'median', categoricalImputation: 'mode', outlierHandling: 'cap' });
            markApplied('Applied median/mode imputation and IQR capping defaults.');
          },
        };
      } else if (stage === 6) {
        if (!selectedTable) throw new Error('Select a dataset in Step 2 first.');
        const res = await api.invokeTool('auto_select_training_parameters', baseArgs);
        const r = res.result as {
          rows: number;
          parameters: {
            ml_category?: string;
            algorithms: string[];
            split_strategy: string;
            cv_folds: number;
            train_pct: number;
            val_pct: number;
            test_pct: number;
            tree_max_depth: number;
            tree_min_samples_leaf: number;
            reg_l2_lambda: number;
            tree_subsample: number;
            optuna_enabled: boolean;
            optuna_trials: number;
            timeout_sec: number;
            optimization_metric: string;
          };
          reasons: string[];
        };
        const p = r.parameters;
        const supported = getSupportedAlgorithmsForCategory(mlCategory, backendCapabilities, backendHealth);
        const catPool = ALGORITHM_CATALOG.filter((a) => a.category === (p.ml_category || mlCategory)).map((a) => a.id);
        const safeAlgos = p.algorithms.filter((id) =>
          supported.length ? supported.includes(id) : catPool.includes(id as AlgorithmId)
        );
        const hasLabel = Boolean(targetColumn && !excludedColumns.includes(targetColumn));
        const safeMetric = getSupportedMetricOrDefault(mlCategory, p.optimization_metric as OptimizationMetricId, hasLabel);
        next = {
          summary: res.summary,
          mode: res.execution_mode,
          latencyMs: res.latency_ms,
          items: [
            { label: `Algorithms: ${safeAlgos.join(', ') || p.algorithms.join(', ')}`, detail: `Metric: ${METRIC_LABELS[safeMetric] || safeMetric} · Split: ${p.split_strategy} (${p.cv_folds}-fold)`, tone: 'ok' },
            ...r.reasons.slice(0, 4).map((rs) => ({ label: rs, tone: 'info' as const })),
          ],
          applyAllLabel: 'Apply to Training Config',
          onApplyAll: () => {
            setTrainingSettings({
              splitStrategy: p.split_strategy as SplitStrategy,
              cvFolds: p.cv_folds,
              trainPct: p.train_pct,
              valPct: p.val_pct,
              testPct: p.test_pct,
              optunaEnabled: p.optuna_enabled,
              optunaTrials: p.optuna_trials,
              timeoutSec: p.timeout_sec,
              optimizationMetric: safeMetric,
            });
            setRegularization({
              regPreset: 'custom',
              treeMaxDepth: p.tree_max_depth,
              treeMinSamplesLeaf: p.tree_min_samples_leaf,
              regL2Lambda: p.reg_l2_lambda,
              treeSubsample: p.tree_subsample,
            });
            if (safeAlgos.length) {
              useAutoMLStore.setState({ selectedAlgorithms: safeAlgos as AlgorithmId[], lastTrainError: null });
            }
            markApplied(`Applied ProvAI Suggestion config for ${mlCategory} (${safeAlgos.join(', ')}).`);
          },
        };
      } else if (stage === 7) {
        if (!activeJobId) throw new Error('Run training in Step 6 first so ProvAI can evaluate your exact training job.');
        const [cmpRes, diagRes] = await Promise.all([
          api.invokeTool('compare_models_and_select_champion', { training_job_id: activeJobId, priority: 'balanced' }),
          api.invokeTool('diagnose_model_health', { training_job_id: activeJobId }),
        ]);
        const cmp = cmpRes.result as {
          recommended_champion?: { name: string; metric: string; value: number };
          reason?: string;
        };
        const diag = diagRes.result as {
          model_name?: string;
          health?: string;
          explanation?: string;
          recommendations?: Array<{ title: string; suggestedAction?: string }>;
        };
        const items: SuggestionItem[] = [];
        if (cmp.recommended_champion) {
          items.push({
            label: `Recommended champion: ${cmp.recommended_champion.name}`,
            detail: `${cmp.recommended_champion.metric} = ${cmp.recommended_champion.value}${cmp.reason ? ` · ${cmp.reason}` : ''}`,
            tone: 'ok',
          });
        }
        if (diag.health) {
          items.push({
            label: `Health check (${diag.model_name || 'top candidate'}): ${diag.health}`,
            detail: diag.explanation,
            tone: /overfit|underfit|weak|below/i.test(diag.health) ? 'warn' : 'ok',
          });
        }
        (diag.recommendations || []).slice(0, 3).forEach((rc) => {
          items.push({ label: rc.title, detail: rc.suggestedAction, tone: 'info' });
        });
        next = {
          summary: cmpRes.summary,
          mode: cmpRes.execution_mode,
          latencyMs: cmpRes.latency_ms + diagRes.latency_ms,
          items,
        };
      } else if (stage === 8) {
        const owningModel = registeredModels.find((m) => activeJobId && m.trainingJobId === activeJobId) || registeredModels[0];
        if (!owningModel) throw new Error('Register a model version first to check deployment readiness.');
        const res = await api.invokeTool('check_deployment_readiness', { registered_model_id: owningModel.id });
        const r = res.result as { eligible: boolean; reasons?: string[]; checks?: Record<string, boolean> };
        const items: SuggestionItem[] = [
          {
            label: `${owningModel.name} ${owningModel.version} — ${r.eligible ? 'Eligible for Production' : 'Not yet eligible for Production'}`,
            detail: owningModel.trainingJobId === activeJobId ? 'Owned by current active training job.' : 'Checked latest registered model version.',
            tone: r.eligible ? 'ok' : 'warn',
          },
          ...(r.reasons || []).map((reason) => ({ label: reason, tone: 'warn' as const })),
        ];
        if (r.eligible && (!r.reasons || r.reasons.length === 0)) {
          items.push({ label: 'All quality, approval, and serving checks passed.', tone: 'ok' });
        }
        next = {
          summary: res.summary,
          mode: res.execution_mode,
          latencyMs: res.latency_ms,
          items,
        };
      } else {
        // Stage 9: Review & Handoff
        if (!selectedTable) throw new Error('Select a dataset in Step 2 first.');
        try {
          const res = await api.invokeTool('llm_explain_and_advise', {
            ...baseArgs,
            question: `Provide a concise pre-deployment review summary for this ${mlCategory} experiment (${selectedTable}), including data quality, evaluation status, key risks, and recommended next action.`,
          });
          const r = res.result as { answer?: string };
          next = {
            summary: res.summary,
            mode: res.execution_mode,
            latencyMs: res.latency_ms,
            items: [{ label: r.answer || res.summary, tone: 'ok' }],
          };
        } catch {
          // Honest deterministic fallback when LLM key isn't configured
          const items: SuggestionItem[] = [];
          let mode = 'deterministic_service';
          let latencyMs = 0;
          if (activeJobId) {
            const diagRes = await api.invokeTool('diagnose_model_health', { training_job_id: activeJobId });
            mode = diagRes.execution_mode;
            latencyMs += diagRes.latency_ms;
            const d = diagRes.result as { model_name?: string; health?: string; explanation?: string };
            items.push({
              label: `Model health (${d.model_name || 'candidate'}): ${d.health || 'evaluated'}`,
              detail: d.explanation,
              tone: 'ok',
            });
          } else {
            items.push({ label: 'No completed training job linked yet.', detail: 'Complete Step 6 & Step 7 before deployment handoff.', tone: 'warn' });
          }
          const owningModel = registeredModels.find((m) => activeJobId && m.trainingJobId === activeJobId);
          if (owningModel) {
            const eligRes = await api.invokeTool('check_deployment_readiness', { registered_model_id: owningModel.id });
            latencyMs += eligRes.latency_ms;
            const e = eligRes.result as { eligible: boolean; reasons?: string[] };
            items.push({
              label: `Deployment readiness: ${e.eligible ? 'Ready' : 'Blocked'}`,
              detail: (e.reasons || []).join(' · ') || 'Eligible for local MLflow serving.',
              tone: e.eligible ? 'ok' : 'warn',
            });
          }
          next = {
            summary: `Deterministic review summary (${items.length} check${items.length === 1 ? '' : 's'}) — configure an LLM API key for narrative summaries.`,
            mode,
            latencyMs,
            items,
          };
        }
      }

      if (next) {
        setResult(next);
        addStepLogs([{ stage: hint.title, level: 'OK', message: `AI Suggestion (${next.mode}): ${next.summary}` }]);
        await refreshMcpTraces();
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setError(msg);
      addStepLogs([{ stage: hint.title, level: 'WARN', message: `AI Suggestion unavailable: ${msg}` }]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="bg-white border border-blue-200/80 rounded-[10px] px-4 py-2.5 shadow-subtle">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <Sparkles className="w-4 h-4 text-[#2563EB] shrink-0" />
          <div className="min-w-0">
            <div className="flex items-center gap-2 flex-wrap">
              <span className="text-[12.5px] font-semibold text-[#0F172A]">
                ProvAI Suggestion · Step {stage} ({hint.title})
              </span>
              {result && (
                <Badge tone={result.mode === 'mcp_transport' ? 'green' : 'blue'}>
                  {result.mode} · {result.latencyMs} ms
                </Badge>
              )}
              {result?.applied && <Badge tone="green">Applied</Badge>}
            </div>
            <p className="text-[11px] text-[#64748B] truncate">{hint.subtitle}</p>
          </div>
        </div>
        <div className="flex items-center gap-1.5 shrink-0">
          <Button
            variant="outline"
            size="xs"
            disabled={loading}
            onClick={() => void runSuggestion()}
            title={`Run existing ${hint.toolLabel} recommendation`}
          >
            {loading ? <Loader2 className="w-3 h-3 animate-spin" /> : <Sparkles className="w-3 h-3" />}
            {result ? 'Refresh Suggestion' : 'Get AI Suggestion'}
          </Button>
          {(result || error) && (
            <button
              type="button"
              onClick={() => setExpanded((e) => !e)}
              className="p-1 text-slate-400 hover:text-slate-700 rounded"
              title="Toggle suggestion details"
            >
              {expanded ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
            </button>
          )}
        </div>
      </div>

      {expanded && error && (
        <div className="mt-2.5 px-3 py-2 rounded-[8px] bg-amber-50 border border-amber-200 text-[11.5px] text-amber-900 flex items-start gap-2">
          <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5 text-amber-600" />
          <span>{error}</span>
        </div>
      )}

      {expanded && result && (
        <div className="mt-2.5 pt-2.5 border-t border-slate-100 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2 text-[11.5px]">
            <span className="font-medium text-[#0F172A]">{result.summary}</span>
            {result.onApplyAll && result.applyAllLabel && (
              <Button variant="primary" size="xs" onClick={result.onApplyAll}>
                <Check className="w-3 h-3" /> {result.applyAllLabel}
              </Button>
            )}
          </div>
          <div className="space-y-1.5">
            {result.items.map((item, idx) => (
              <div
                key={idx}
                className="flex flex-wrap items-start justify-between gap-2 px-2.5 py-1.5 rounded-[7px] bg-slate-50 border border-slate-200/80 text-[11.5px]"
              >
                <div className="min-w-0 flex-1">
                  <div className={item.tone === 'warn' ? 'text-amber-900 font-medium' : item.tone === 'ok' ? 'text-emerald-900 font-medium' : 'text-[#0F172A] font-medium'}>
                    {item.label}
                  </div>
                  {item.detail && <div className="text-[#64748B] text-[11px] mt-0.5 whitespace-pre-wrap">{item.detail}</div>}
                </div>
                {item.actionLabel && (
                  <Button
                    variant={item.onAction ? 'secondary' : 'ghost'}
                    size="xs"
                    disabled={!item.onAction}
                    onClick={item.onAction}
                  >
                    {!item.onAction ? <Ban className="w-3 h-3" /> : null}
                    {item.actionLabel}
                  </Button>
                )}
              </div>
            ))}
          </div>
          <div className="text-[10.5px] text-slate-400">
            Advisory only — manual selections are never overwritten unless you click an Apply button.
          </div>
        </div>
      )}
    </div>
  );
}
