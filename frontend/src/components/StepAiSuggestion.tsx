import { useEffect, useRef, useState } from 'react';
import { Sparkles, Loader2, ChevronDown, ChevronUp, AlertTriangle } from 'lucide-react';
import { Badge, Button } from './ui/primitives';
import { api } from '../services/apiClient';
import { buildConfigFingerprint, useAutoMLStore } from '../stores/useAutoMLStore';
import type { WorkflowStageId } from '../types/automl';

const STEP_META: Record<WorkflowStageId, { title: string; tool: string }> = {
  1: { title: 'Problem Definition', tool: 'auto_select_training_parameters' },
  2: { title: 'Data Source', tool: 'analyze_dataset_metadata' },
  3: { title: 'Validation', tool: 'recommend_validation_strategy' },
  4: { title: 'Features & Leakage', tool: 'detect_data_leakage' },
  5: { title: 'Preprocessing & FE', tool: 'recommend_preprocessing_and_algorithms' },
  6: { title: 'Training Configuration', tool: 'auto_select_training_parameters' },
  7: { title: 'Model Evaluation', tool: 'compare_models_and_select_champion' },
  8: { title: 'MLflow Governance', tool: 'check_deployment_readiness' },
  9: { title: 'Review & Handoff', tool: 'llm_explain_and_advise' },
};

export function StepAiSuggestion({ stage }: { stage: WorkflowStageId }) {
  const store = useAutoMLStore();
  const {
    backendConnected,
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
    customSqlText,
    samplingStrategy,
    sampleSize,
    selectedAlgorithms,
    mcpStepAppliedKeys,
    mcpStepStatuses,
    mcpRecommendationCache,
    configProvenance,
    applyMcpConfiguration,
    cacheMcpResult,
    addStepLogs,
    refreshMcpTraces,
  } = store;

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [expanded, setExpanded] = useState(false);
  const inflightKeyRef = useRef<string | null>(null);
  const requestSeqRef = useRef(0);
  const latestContextKeyRef = useRef<string>('');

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

  const owningModel =
    registeredModels.find((m) => activeJobId && m.trainingJobId === activeJobId) || registeredModels[0];

  const contextKey = JSON.stringify({
    stage,
    connectionId: selectedConnectionId,
    schema: selectedSchema,
    table: selectedTable,
    snapshotId: activeSnapshotId || '',
    category: mlCategory,
    target: targetColumn || '',
    timeColumn: timeColumn || '',
    userColumn: entityIdColumn || '',
    itemColumn: itemColumn || '',
    columns: [...selectedDatasetColumns].sort(),
    excluded: [...excludedColumns].sort(),
    rowFilterSql,
    customSqlText: customSqlMode ? customSqlText : '',
    samplingStrategy,
    sampleSize,
    algorithms: [...selectedAlgorithms].sort(),
    activeJobId: activeJobId || '',
    owningModelId: owningModel?.id || '',
  });

  const meta = STEP_META[stage];
  latestContextKeyRef.current = contextKey;
  const stepStatus = mcpStepStatuses[stage];

  // Invalidate any pending MCP request whenever workflow context changes
  useEffect(() => {
    const requestContext = contextKey;
    return () => {
      requestSeqRef.current += 1;
      if (inflightKeyRef.current === requestContext) {
        inflightKeyRef.current = null;
      }
    };
  }, [contextKey]);
  const hasCurrentStatus = Boolean(stepStatus && stepStatus.key === contextKey);
  const alreadyApplied = mcpStepAppliedKeys[stage] === contextKey;
  const hasManualOverride = Object.values(configProvenance).some((m) => m.source === 'manual');

  const canAutoRun = (): boolean => {
    if (!backendConnected) return false;
    if (stage === 1) return Boolean(selectedTable);
    if (stage >= 2 && stage <= 6) {
      if (!selectedTable) return false;
      if (stage === 6 && mlCategory === 'association_rules') return false;
      return true;
    }
    if (stage === 7) return Boolean(activeJobId);
    if (stage === 8) return Boolean(owningModel?.id);
    if (stage === 9) return Boolean(selectedTable);
    return false;
  };

  const executeMcp = async (force = false) => {
    if (!backendConnected) {
      if (force) setError('MCP unavailable.');
      return;
    }
    if (!force && (alreadyApplied || inflightKeyRef.current === contextKey)) return;
    if (!canAutoRun()) return;

    const fp = buildConfigFingerprint(useAutoMLStore.getState());
    const cacheKey = `${stage}:${meta.tool}:${fp}`;
    const cached = !force ? mcpRecommendationCache[cacheKey] : undefined;
    if (cached && cached.fingerprint === fp) {
      applyMcpConfiguration(stage, mlCategory, cached.result, contextKey, cached.mode, cached.latencyMs, cached.summary, cached.tool, { force });
      return;
    }

    const reqSeq = ++requestSeqRef.current;
    const requestContext = contextKey;
    inflightKeyRef.current = requestContext;
    setLoading(true);
    setError(null);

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
      selected_algorithms: selectedAlgorithms,
      training_job_id: activeJobId || undefined,
    };

    try {
      let merged: Record<string, unknown> = {};
      let mode = 'deterministic_service';
      let latencyMs = 0;
      let summary = 'MCP configuration applied.';

      if (stage === 4) {
        const [leakRes, recRes] = await Promise.all([
          api.invokeTool('detect_data_leakage', baseArgs),
          api.invokeTool('recommend_preprocessing_and_algorithms', baseArgs),
        ]);
        const leakObj = (leakRes.result || {}) as Record<string, unknown>;
        const recObj = (recRes.result || {}) as Record<string, unknown>;
        merged = { ...leakObj, recommended_algorithms: recObj.recommended_algorithms };
        mode = leakRes.execution_mode;
        latencyMs = leakRes.latency_ms + recRes.latency_ms;
        summary = leakRes.summary;
      } else if (stage === 7) {
        const [cmpRes, diagRes] = await Promise.all([
          api.invokeTool('compare_models_and_select_champion', { training_job_id: activeJobId, priority: 'balanced' }),
          api.invokeTool('diagnose_model_health', { training_job_id: activeJobId }),
        ]);
        merged = {
          ...(diagRes.result as Record<string, unknown>),
          ...(cmpRes.result as Record<string, unknown>),
        };
        mode = cmpRes.execution_mode;
        latencyMs = cmpRes.latency_ms + diagRes.latency_ms;
        summary = cmpRes.summary;
      } else if (stage === 8) {
        if (!owningModel) return;
        const res = await api.invokeTool('check_deployment_readiness', { registered_model_id: owningModel.id });
        merged = {
          ...(res.result as Record<string, unknown>),
          registered_model_id: owningModel.id,
          model_name: owningModel.name,
          version: owningModel.version,
        };
        mode = res.execution_mode;
        latencyMs = res.latency_ms;
        summary = res.summary;
      } else if (stage === 9) {
        try {
          const res = await api.invokeTool('llm_explain_and_advise', {
            ...baseArgs,
            question: `Provide a concise review summary for this ${mlCategory} experiment on ${selectedTable}, noting quality, evaluation status, and readiness.`,
          });
          merged = (res.result || {}) as Record<string, unknown>;
          mode = res.execution_mode;
          latencyMs = res.latency_ms;
          summary = res.summary;
        } catch {
          if (activeJobId) {
            const diagRes = await api.invokeTool('diagnose_model_health', { training_job_id: activeJobId });
            merged = (diagRes.result || {}) as Record<string, unknown>;
            mode = diagRes.execution_mode;
            latencyMs = diagRes.latency_ms;
            summary = diagRes.summary;
          } else {
            return;
          }
        }
      } else {
        const res = await api.invokeTool(meta.tool, baseArgs);
        merged = (res.result || {}) as Record<string, unknown>;
        mode = res.execution_mode;
        latencyMs = res.latency_ms;
        summary = res.summary;
      }

      // Discard stale out-of-order responses or responses from a previous context
      if (reqSeq !== requestSeqRef.current || latestContextKeyRef.current !== requestContext) return;

      cacheMcpResult(cacheKey, {
        result: merged,
        mode,
        latencyMs,
        summary,
        tool: meta.tool,
        fingerprint: fp,
        cachedAt: Date.now(),
      });
      applyMcpConfiguration(stage, mlCategory, merged, requestContext, mode, latencyMs, summary, meta.tool, { force });
      addStepLogs([{ stage: meta.title, level: 'OK', message: `MCP configuration applied (${mode}): ${summary}` }]);
      void refreshMcpTraces();
    } catch (err) {
      if (reqSeq !== requestSeqRef.current || latestContextKeyRef.current !== requestContext) return;
      const msg = err instanceof Error ? err.message : String(err);
      setError(msg);
      if (inflightKeyRef.current === requestContext) inflightKeyRef.current = null;
      addStepLogs([{ stage: meta.title, level: 'WARN', message: `MCP unavailable: ${msg}` }]);
    } finally {
      if (reqSeq === requestSeqRef.current && latestContextKeyRef.current === requestContext) setLoading(false);
    }
  };

  useEffect(() => {
    setExpanded(false);
    setError(null);
    if (!canAutoRun() || alreadyApplied) return;
    void executeMcp(false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [backendConnected, contextKey, alreadyApplied]);

  // Exact compact status labels
  const statusLabel = loading
    ? 'Analyzing configuration.'
    : error || !backendConnected
      ? 'MCP unavailable.'
      : hasCurrentStatus && stepStatus!.warnings.length > 0
        ? 'Configuration requires review.'
        : hasManualOverride && hasCurrentStatus
          ? 'Manually modified.'
          : hasCurrentStatus
            ? 'MCP configuration applied.'
            : `MCP Auto-Config · Step ${stage} (${meta.title})`;

  const reasonPreview = hasCurrentStatus
    ? stepStatus!.reasons[0] || stepStatus!.summary
    : !canAutoRun()
      ? stage === 7
        ? 'Complete Step 6 training to highlight the best candidate.'
        : stage === 8
          ? 'Register a model version to check deployment readiness.'
          : stage === 6 && mlCategory === 'association_rules'
            ? 'Configure Apriori support, confidence & lift below.'
            : 'Upload or select a dataset in Step 2 to enable MCP auto-configuration.'
      : '';

  return (
    <div className="bg-white border border-blue-200/80 rounded-[10px] px-4 py-2 shadow-subtle">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0 flex-1">
          {loading ? (
            <Loader2 className="w-3.5 h-3.5 animate-spin text-[#2563EB] shrink-0" />
          ) : (
            <Sparkles className="w-3.5 h-3.5 text-[#2563EB] shrink-0" />
          )}
          <div className="min-w-0 flex-1">
            <div className="flex items-center gap-2 flex-wrap">
              <span className="text-[12px] font-semibold text-[#0F172A]">{statusLabel}</span>
              {hasCurrentStatus && (
                <Badge tone={stepStatus!.mode === 'mcp_transport' ? 'green' : 'blue'}>
                  {stepStatus!.mode} · {stepStatus!.latencyMs} ms
                </Badge>
              )}
              {hasManualOverride && hasCurrentStatus && (
                <Badge tone="slate">Manual overrides kept</Badge>
              )}
              {hasCurrentStatus && stepStatus!.warnings.length > 0 && (
                <Badge tone="amber">{stepStatus!.warnings.length} review warning{stepStatus!.warnings.length === 1 ? '' : 's'}</Badge>
              )}
            </div>
            {reasonPreview && (
              <p className="text-[11px] text-[#64748B] truncate">{reasonPreview}</p>
            )}
          </div>
        </div>
        <div className="flex items-center gap-1.5 shrink-0">
          {canAutoRun() && (
            <Button
              variant="outline"
              size="xs"
              disabled={loading}
              onClick={() => void executeMcp(true)}
              title={`Re-run ${meta.tool} and overwrite manual overrides`}
            >
              {loading ? <Loader2 className="w-3 h-3 animate-spin" /> : <Sparkles className="w-3 h-3" />}
              Re-run MCP
            </Button>
          )}
          {hasCurrentStatus && (stepStatus!.reasons.length > 1 || stepStatus!.warnings.length > 0) && (
            <button
              type="button"
              onClick={() => setExpanded((e) => !e)}
              className="p-1 text-slate-400 hover:text-slate-700 rounded"
              title="Toggle MCP reasoning"
            >
              {expanded ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
            </button>
          )}
        </div>
      </div>

      {error && (
        <div className="mt-2 px-2.5 py-1.5 rounded-[7px] bg-amber-50 border border-amber-200 text-[11px] text-amber-900 flex items-center gap-1.5">
          <AlertTriangle className="w-3.5 h-3.5 shrink-0 text-amber-600" />
          <span className="truncate">{error}</span>
        </div>
      )}

      {expanded && hasCurrentStatus && (
        <div className="mt-2 pt-2 border-t border-slate-100 text-[11px] space-y-1">
          {stepStatus!.reasons.map((r, i) => (
            <div key={`r-${i}`} className="text-[#334155]">• {r}</div>
          ))}
          {stepStatus!.warnings.map((w, i) => (
            <div key={`w-${i}`} className="text-amber-800">⚠ {w}</div>
          ))}
          <div className="text-[10.5px] text-slate-400 pt-0.5">
            All populated fields remain editable; manual overrides are never overwritten unless you click Re-run MCP.
          </div>
        </div>
      )}
    </div>
  );
}
