import { useEffect, useRef, useState } from 'react';
import { Lock, Play, Cpu, Sparkles, Check, Shield, Loader2 } from 'lucide-react';
import { Badge, Button, Card, InfoBanner } from '../../components/ui/primitives';
import {
  ALGORITHM_CATALOG,
  OPTIMIZATION_METRICS_BY_CATEGORY,
  getSupportedMetricOrDefault,
} from '../../services/capabilityCatalog';
import { api } from '../../services/apiClient';
import { getSupportedAlgorithmsForCategory, useAutoMLStore } from '../../stores/useAutoMLStore';
import type { OptimizationMetricId, SplitStrategy } from '../../types/automl';
import { cn } from '../../utils/cn';

export function TrainingConfigStep({ onStartTraining }: { onStartTraining: () => void }) {
  const {
    mlCategory,
    datasetRows,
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
    backendConnected,
    backendHealth,
    backendCapabilities,
    lastTrainError,
    trainingMode,
    selectedAlgorithms,
    algoParams,
    splitStrategy,
    trainPct,
    valPct,
    testPct,
    cvFolds,
    optunaEnabled,
    optunaTrials,
    optimizationMetric,
    randomSeed,
    timeoutSec,
    batchEnabled,
    batchSize,
    maxBatches,
    regPreset,
    regL1Alpha,
    regL2Lambda,
    elasticL1Ratio,
    treeMaxDepth,
    treeMinSamplesLeaf,
    treeSubsample,
    treeColsampleByTree,
    treeCcpAlpha,
    shuffleSplit,
    experimentRuns,
    setTrainingSettings,
    toggleAlgorithm,
    updateAlgoParam,
    setRegularization,
    applyRegularizationPreset,
    refreshMcpTraces,
  } = useAutoMLStore();

  const [mcpSplitLoading, setMcpSplitLoading] = useState(false);
  const [mcpSplitNote, setMcpSplitNote] = useState<string | null>(null);
  const [mcpAutoLoading, setMcpAutoLoading] = useState(false);
  const [mcpAutoSummary, setMcpAutoSummary] = useState<{ rows: number; reasons: string[] } | null>(null);
  const [minSupport, setMinSupport] = useState(0.05);
  const [minConfidence, setMinConfidence] = useState(0.35);
  const [minLift, setMinLift] = useState(1.05);
  const [assocBusy, setAssocBusy] = useState(false);
  const [assocError, setAssocError] = useState<string | null>(null);
  const [assocResult, setAssocResult] = useState<{
    transactions: number;
    rules_count: number;
    duration_ms: number;
    mlflow_logged: boolean;
    experiment_id: string;
    run_id: string;
    rules: Array<{ antecedent: string[]; consequent: string[]; support: number; confidence: number; lift: number; count: number }>;
  } | null>(null);

  const handleRunAssociation = async () => {
    setAssocBusy(true);
    setAssocError(null);
    try {
      const res = await api.runAssociationRules({
        connection_id: selectedConnectionId,
        schema_name: selectedSchema,
        table_name: selectedTable,
        selected_columns: Object.keys(datasetRows[0] || {}),
        excluded_columns: [],
        min_support: minSupport,
        min_confidence: minConfidence,
        min_lift: minLift,
      });
      setAssocResult(res);
    } catch (err) {
      setAssocError(err instanceof Error ? err.message : String(err));
    } finally {
      setAssocBusy(false);
    }
  };

  const algorithms = ALGORITHM_CATALOG.filter((a) => a.category === mlCategory);
  const classification = mlCategory === 'classification';
  const supportedList = getSupportedAlgorithmsForCategory(mlCategory, backendCapabilities, backendHealth);
  const activeSupportedSelected = selectedAlgorithms.filter((id) => supportedList.includes(id));
  const metricOptions = OPTIMIZATION_METRICS_BY_CATEGORY[mlCategory] || [];
  const hasLabelColumn = Boolean(targetColumn && !excludedColumns.includes(targetColumn));
  const effectiveMetric = getSupportedMetricOrDefault(mlCategory, optimizationMetric, hasLabelColumn);
  const totalRows = datasetRows.length;
  const trainRows = Math.round((totalRows * trainPct) / 100);
  const valRows = Math.round((totalRows * valPct) / 100);
  const testRows = Math.max(0, totalRows - trainRows - valRows);
  const usesCv = splitStrategy.includes('cv') || splitStrategy.includes('kfold');
  const totalRuns = (activeSupportedSelected.length + 1) * (usesCv ? cvFolds : 1);
  const totalOptunaFits = optunaEnabled ? activeSupportedSelected.length * optunaTrials : 0;
  const baselineLabel =
    mlCategory === 'classification'
      ? 'Majority Class'
      : mlCategory === 'forecasting'
        ? 'Naive Forecast'
        : mlCategory === 'recommendation'
          ? 'Popularity Baseline'
          : mlCategory === 'clustering' || mlCategory === 'anomaly_detection'
            ? 'No target baseline'
            : 'Mean Regressor';

  const activeSnapshotId =
    uploadedSnapshot &&
    uploadedSnapshot.connection === selectedConnectionId &&
    uploadedSnapshot.schema === selectedSchema &&
    uploadedSnapshot.table === selectedTable
      ? uploadedSnapshot.id
      : undefined;

  const handleRecommendSplit = async () => {
    if (!backendConnected || !selectedTable || (!targetColumn && !['clustering', 'anomaly_detection', 'recommendation'].includes(mlCategory))) return;
    setMcpSplitLoading(true);
    setMcpSplitNote(null);
    try {
      const res = await api.invokeTool('recommend_validation_strategy', {
        connection_id: selectedConnectionId,
        schema_name: selectedSchema,
        table_name: selectedTable,
        snapshot_id: activeSnapshotId,
        selected_columns: selectedDatasetColumns,
        excluded_columns: excludedColumns,
        target_column: targetColumn,
        time_column: timeColumn || undefined,
        ml_category: mlCategory,
      });
      const r = res.result as {
        recommended_strategy: SplitStrategy;
        recommended_cv_folds: number;
        recommended_split: { train_pct: number; val_pct: number; test_pct: number };
        reason: string;
      };
      const strategy = String(r.recommended_strategy || 'kfold') as SplitStrategy;
      setTrainingSettings({
        splitStrategy: strategy,
        cvFolds: r.recommended_cv_folds,
        trainPct: r.recommended_split.train_pct,
        valPct: r.recommended_split.val_pct,
        testPct: r.recommended_split.test_pct,
      });
      setMcpSplitNote(`ProvAI Suggestion (${res.execution_mode}) applied ${strategy} (${r.recommended_cv_folds}-fold): ${r.reason}`);
      await refreshMcpTraces();
    } catch (err) {
      setMcpSplitNote(err instanceof Error ? err.message : String(err));
    } finally {
      setMcpSplitLoading(false);
    }
  };

  const handleMcpAutoConfigure = async () => {
    if (!backendConnected || !selectedTable) return;
    setMcpAutoLoading(true);
    setMcpAutoSummary(null);
    try {
      const res = await api.invokeTool('auto_select_training_parameters', {
        connection_id: selectedConnectionId,
        schema_name: selectedSchema,
        table_name: selectedTable,
        snapshot_id: activeSnapshotId,
        selected_columns: selectedDatasetColumns,
        excluded_columns: excludedColumns,
        target_column: targetColumn || '',
        ml_category: mlCategory,
        time_column: timeColumn || undefined,
        user_column: entityIdColumn || undefined,
        item_column: itemColumn || undefined,
        training_job_id: experimentRuns.find((r) => r.problemType === mlCategory && r.tableName === selectedTable)?.id || undefined,
      });
      const r = res.result as {
        rows: number;
        ml_category?: string;
        parameters: {
          ml_category?: string;
          algorithms: string[];
          split_strategy: string;
          cv_folds: number;
          train_pct: number;
          val_pct: number;
          test_pct: number;
          batch_enabled: boolean;
          batch_size: number;
          max_batches: number;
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
      const strategy = String(p.split_strategy || 'kfold') as SplitStrategy;
      const catPool = ALGORITHM_CATALOG.filter((a) => a.category === (p.ml_category || mlCategory)).map((a) => a.id);
      const safeAlgos = p.algorithms.filter((id) => (supportedList.length ? supportedList.includes(id) : catPool.includes(id as typeof selectedAlgorithms[number])));
      setTrainingSettings({
        splitStrategy: strategy,
        cvFolds: p.cv_folds,
        trainPct: p.train_pct,
        valPct: p.val_pct,
        testPct: p.test_pct,
        batchEnabled: p.batch_enabled,
        batchSize: p.batch_size,
        maxBatches: p.max_batches,
        optunaEnabled: p.optuna_enabled,
        optunaTrials: p.optuna_trials,
        timeoutSec: p.timeout_sec,
        optimizationMetric: getSupportedMetricOrDefault(mlCategory, p.optimization_metric as OptimizationMetricId, hasLabelColumn),
      });
      setRegularization({
        regPreset: 'custom',
        treeMaxDepth: p.tree_max_depth,
        treeMinSamplesLeaf: p.tree_min_samples_leaf,
        regL2Lambda: p.reg_l2_lambda,
        treeSubsample: p.tree_subsample,
      });
      if (safeAlgos.length) {
        useAutoMLStore.setState({ selectedAlgorithms: safeAlgos as typeof selectedAlgorithms, lastTrainError: null });
      }
      setMcpAutoSummary({ rows: r.rows, reasons: [...r.reasons, `Transport: ${res.execution_mode}. All selections remain editable.`] });
      await refreshMcpTraces();
    } catch (err) {
      setMcpSplitNote(err instanceof Error ? err.message : String(err));
    } finally {
      setMcpAutoLoading(false);
    }
  };

  // Automatically invoke MCP auto-select once per dataset/category when selection is empty or stale
  const autoKeyRef = useRef<string>('');
  useEffect(() => {
    if (!backendConnected || !selectedTable || mlCategory === 'association_rules') return;
    const key = `${selectedConnectionId}:${selectedTable}:${targetColumn}:${mlCategory}`;
    const validForCat = supportedList.length
      ? selectedAlgorithms.filter((id) => supportedList.includes(id))
      : selectedAlgorithms.filter((id) => algorithms.some((a) => a.id === id));
    if (validForCat.length === 0 && autoKeyRef.current !== key) {
      autoKeyRef.current = key;
      void handleMcpAutoConfigure();
    }
  }, [backendConnected, selectedConnectionId, selectedTable, targetColumn, mlCategory, supportedList.join(','), selectedAlgorithms.join(',')]);

  if (mlCategory === 'association_rules') {
    return (
      <div className="space-y-4">
        <Card className="p-6 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-[16px] font-semibold text-[#0F172A]">Association Rules Mining (Apriori — Unsupervised)</h2>
              <p className="text-[12.5px] text-[#64748B]">
                Discovers co-occurring column values across <strong>{selectedTable || 'dataset'}</strong> (no target column required) and logs rules + metrics to MLflow.
              </p>
            </div>
            <Button variant="primary" disabled={!backendConnected || assocBusy} onClick={handleRunAssociation}>
              {assocBusy ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
              {assocBusy ? 'Mining Rules...' : 'Run Association Rules'}
            </Button>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-[12.5px]">
            <div>
              <label className="block text-[11.5px] font-semibold text-[#475569] mb-1">Min Support</label>
              <input type="number" step={0.01} min={0.01} max={0.9} value={minSupport} onChange={(e) => setMinSupport(Number(e.target.value))} className="w-full px-3 py-1.5 border rounded-[7px] font-mono" />
            </div>
            <div>
              <label className="block text-[11.5px] font-semibold text-[#475569] mb-1">Min Confidence</label>
              <input type="number" step={0.05} min={0.05} max={1.0} value={minConfidence} onChange={(e) => setMinConfidence(Number(e.target.value))} className="w-full px-3 py-1.5 border rounded-[7px] font-mono" />
            </div>
            <div>
              <label className="block text-[11.5px] font-semibold text-[#475569] mb-1">Min Lift</label>
              <input type="number" step={0.05} min={0.5} max={20.0} value={minLift} onChange={(e) => setMinLift(Number(e.target.value))} className="w-full px-3 py-1.5 border rounded-[7px] font-mono" />
            </div>
          </div>

          {assocError && <InfoBanner tone="red">{assocError}</InfoBanner>}
          {assocResult && (
            <InfoBanner tone="green">
              Mined <strong>{assocResult.rules_count}</strong> rules across <strong>{assocResult.transactions}</strong> transactions in {assocResult.duration_ms} ms
              {assocResult.mlflow_logged ? ` · Logged to MLflow (Exp ${assocResult.experiment_id}, Run ${assocResult.run_id.slice(0, 10)})` : ''}.
            </InfoBanner>
          )}
        </Card>

        {assocResult && assocResult.rules.length > 0 && (
          <Card className="overflow-hidden">
            <div className="px-5 py-3 border-b border-[#E2E8F0] text-[13.5px] font-semibold text-[#0F172A]">
              Discovered Rules (ranked by Lift)
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-[12.5px]">
                <thead>
                  <tr className="bg-slate-50 border-b text-[11px] uppercase text-slate-500 font-semibold">
                    <th className="px-4 py-2.5">If (Antecedent)</th>
                    <th className="px-3 py-2.5">Then (Consequent)</th>
                    <th className="px-3 py-2.5 text-right">Support</th>
                    <th className="px-3 py-2.5 text-right">Confidence</th>
                    <th className="px-3 py-2.5 text-right">Lift</th>
                    <th className="px-4 py-2.5 text-right">Count</th>
                  </tr>
                </thead>
                <tbody>
                  {assocResult.rules.map((r, i) => (
                    <tr key={i} className="border-b last:border-b-0 border-slate-100">
                      <td className="px-4 py-2.5 font-mono text-[12px] text-[#0F172A]">{r.antecedent.join(' ∧ ')}</td>
                      <td className="px-3 py-2.5 font-mono text-[12px] text-[#2563EB] font-semibold">→ {r.consequent.join(' ∧ ')}</td>
                      <td className="px-3 py-2.5 text-right font-mono tabular-nums">{r.support.toFixed(3)}</td>
                      <td className="px-3 py-2.5 text-right font-mono tabular-nums">{(r.confidence * 100).toFixed(1)}%</td>
                      <td className="px-3 py-2.5 text-right font-mono font-bold text-[#16A34A] tabular-nums">{r.lift.toFixed(2)}×</td>
                      <td className="px-4 py-2.5 text-right font-mono text-[#64748B] tabular-nums">{r.count}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        )}
      </div>
    );
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-[16px] font-semibold text-[#0F172A]">Training Studio Configuration</h2>
          <p className="text-[12.5px] text-[#64748B]">
            Select algorithms, configure validation splits, keep the final test set locked, and set Optuna & CPU budgets.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <div className="inline-flex bg-slate-100 p-0.5 rounded-[7px] border border-[#E2E8F0]">
            {([
              { id: 'quick', label: 'Quick AutoML' },
              { id: 'guided', label: 'Guided AutoML' },
              { id: 'advanced', label: 'Advanced Training' },
            ] as const).map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => setTrainingSettings({ trainingMode: m.id })}
                className={cn(
                  'px-2.5 py-1 rounded-[5px] text-[11.5px] font-medium transition-colors',
                  trainingMode === m.id ? 'bg-white text-[#2563EB] shadow-subtle' : 'text-[#64748B]'
                )}
              >
                {m.label}
              </button>
            ))}
          </div>
          <Button
            variant="outline"
            size="sm"
            disabled={!backendConnected || mcpAutoLoading || !selectedTable}
            onClick={handleMcpAutoConfigure}
          >
            {mcpAutoLoading ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Sparkles className="w-3.5 h-3.5" />}
            Auto-Select (ProvAI Suggestion)
          </Button>
          <Button variant="primary" onClick={onStartTraining}>
            <Play className="w-3.5 h-3.5" /> Start Training Run
          </Button>
        </div>
      </div>

      {mcpAutoSummary && (
        <InfoBanner tone="green" className="space-y-1">
          <div className="font-semibold">
            ProvAI Suggestion Auto-Selected Training Parameters (for {mcpAutoSummary.rows.toLocaleString()} rows — review or adjust anytime before training):
          </div>
          <ul className="list-disc pl-5 text-[11.5px] space-y-0.5">
            {mcpAutoSummary.reasons.map((rs, i) => (
              <li key={i}>{rs}</li>
            ))}
          </ul>
        </InfoBanner>
      )}

      {/* Quick AutoML Banner */}
      {trainingMode === 'quick' && (
        <Card className="p-4 border-t-[3px] border-t-[#2563EB]">
          <div className="flex items-center gap-2 mb-3">
            <Sparkles className="w-4 h-4 text-[#2563EB]" />
            <h3 className="text-[13.5px] font-semibold">Quick AutoML Defaults</h3>
            <Badge tone="blue">ProvAI Suggestion</Badge>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
            <div>
              <label className="block text-[11.5px] font-medium text-slate-700 mb-1">Optimization Objective</label>
              <select
                value={effectiveMetric}
                onChange={(e) => setTrainingSettings({ optimizationMetric: e.target.value as OptimizationMetricId })}
                disabled={metricOptions.length === 0}
                className="w-full px-2.5 py-1.5 border rounded-[7px] text-[12.5px] bg-white disabled:bg-slate-50"
              >
                {metricOptions.map((opt) => {
                  const needsLabel = Boolean(opt.requiresLabelColumn && !hasLabelColumn);
                  return (
                    <option key={opt.id} value={opt.id} disabled={needsLabel}>
                      {opt.label}{needsLabel ? ' — set label column in Step 4' : ''}
                    </option>
                  );
                })}
              </select>
              {mlCategory === 'anomaly_detection' && !hasLabelColumn && (
                <div className="text-[10.5px] text-[#64748B] mt-1">
                  Assign a binary label column (Y) in Step 4 to unlock F1 / PR-AUC optimization.
                </div>
              )}
            </div>
            <div>
              <label className="block text-[11.5px] font-medium text-slate-700 mb-1">Training Budget (Timeout)</label>
              <select
                value={timeoutSec}
                onChange={(e) => setTrainingSettings({ timeoutSec: Number(e.target.value) })}
                className="w-full px-2.5 py-1.5 border rounded-[7px] text-[12.5px] bg-white"
              >
                <option value={120}>Fast (2 min)</option>
                <option value={300}>Balanced (5 min)</option>
                <option value={900}>Thorough (15 min)</option>
              </select>
            </div>
            <div>
              <label className="block text-[11.5px] font-medium text-slate-700 mb-1">Candidate Set</label>
              <div className="text-[12px] text-slate-700 bg-slate-50 border rounded-[7px] px-2.5 py-1.5">
                {activeSupportedSelected.length} {activeSupportedSelected.length === 1 ? 'algorithm' : 'algorithms'} + {baselineLabel}
              </div>
            </div>
          </div>
        </Card>
      )}

      {lastTrainError && (
        <InfoBanner tone="red">
          <strong>Training could not start:</strong> {lastTrainError}
        </InfoBanner>
      )}

      {/* Algorithm Selection Grid */}
      <div className="space-y-2.5">
        <div className="flex items-center justify-between flex-wrap gap-2">
          <h3 className="text-[13.5px] font-semibold text-[#0F172A]">
            Candidate Algorithms ({mlCategory.replace('_', ' ')}) · {activeSupportedSelected.length} selected + {baselineLabel}
          </h3>
          <Badge tone="green">Automatic Baseline Included</Badge>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-3">
          {algorithms.map((algo) => {
            const isSupported = supportedList.includes(algo.id);
            const selected = isSupported && selectedAlgorithms.includes(algo.id);
            const params = algoParams[algo.id] || algo.defaultParams;
            return (
              <Card
                key={algo.id}
                onClick={() => {
                  if (isSupported) toggleAlgorithm(algo.id);
                }}
                className={cn(
                  'p-3.5 transition-all relative',
                  !isSupported
                    ? 'opacity-55 cursor-not-allowed bg-slate-50 border-dashed'
                    : selected
                      ? 'cursor-pointer border-[#2563EB] ring-2 ring-blue-500/10 bg-white'
                      : 'cursor-pointer hover:border-slate-300 bg-slate-50/40'
                )}
                title={!isSupported ? `${algo.name} is not installed/enabled in the active backend engine.` : undefined}
              >
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <div className="flex items-center gap-1.5 flex-wrap">
                      <span className="text-[13px] font-semibold text-[#0F172A]">{algo.name}</span>
                      {!isSupported ? (
                        <Badge tone="slate">Not installed</Badge>
                      ) : (
                        algo.recommended && <Badge tone="blue">Recommended</Badge>
                      )}
                    </div>
                    <p className="text-[11.5px] text-[#64748B] mt-1">{algo.description}</p>
                  </div>
                  <span
                    className={cn(
                      'w-5 h-5 rounded-[5px] border flex items-center justify-center shrink-0 mt-0.5',
                      selected ? 'bg-[#2563EB] border-[#2563EB] text-white' : 'bg-white border-slate-300'
                    )}
                  >
                    {selected && <Check className="w-3.5 h-3.5" />}
                  </span>
                </div>

                <div className="flex items-center gap-1.5 flex-wrap mt-2.5 text-[10.5px]">
                  <Badge tone="slate">Complexity: {algo.complexity}</Badge>
                  <Badge tone={algo.explainability === 'High' ? 'green' : algo.explainability === 'Medium' ? 'amber' : 'red'}>
                    Explainability: {algo.explainability}
                  </Badge>
                  {algo.needsScaling && <Badge tone="purple">Scaled</Badge>}
                </div>

                <div className="mt-2 pt-2 border-t border-slate-100 text-[11px] space-y-1">
                  <div><strong className="text-emerald-700">Strength:</strong> {algo.strengths[0]}</div>
                  <div><strong className="text-amber-800">Limit:</strong> {algo.limitations[0]}</div>
                  <div className="text-slate-500 italic">{algo.recommendationReason}</div>
                </div>

                {/* Inline Hyperparameter Overrides in Advanced Mode */}
                {trainingMode === 'advanced' && selected && (
                  <div
                    className="mt-2.5 pt-2 border-t border-blue-100 grid grid-cols-2 gap-2"
                    onClick={(e) => e.stopPropagation()}
                  >
                    {Object.entries(params).map(([k, v]) => (
                      <div key={k}>
                        <label className="block text-[10px] font-mono text-slate-500">{k}</label>
                        <input
                          value={String(v)}
                          onChange={(e) => {
                            const raw = e.target.value;
                            const num = Number(raw);
                            updateAlgoParam(algo.id, k, raw !== '' && !Number.isNaN(num) ? num : raw);
                          }}
                          className="w-full px-1.5 py-1 border rounded text-[11px] font-mono bg-white"
                        />
                      </div>
                    ))}
                  </div>
                )}
              </Card>
            );
          })}
        </div>
      </div>

      {/* Data Split Visualization + Validation + Optuna */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        <Card className="xl:col-span-7 p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-[14px] font-semibold text-[#0F172A]">Data Split &amp; Validation Strategy</h3>
              <p className="text-[11.5px] text-[#64748B]">
                Live row allocation for <strong>{selectedTable || 'dataset'}</strong> ({totalRows.toLocaleString()} rows loaded).
              </p>
            </div>
            <div className="flex items-center gap-2">
              <Button
                variant="outline"
                size="xs"
                disabled={!backendConnected || mcpSplitLoading || !selectedTable || (!targetColumn && !['clustering', 'anomaly_detection', 'recommendation'].includes(mlCategory))}
                onClick={handleRecommendSplit}
              >
                {mcpSplitLoading ? <Loader2 className="w-3 h-3 animate-spin" /> : <Sparkles className="w-3 h-3" />}
                ProvAI Suggestion
              </Button>
              <Badge tone="amber">
                <Lock className="w-3 h-3" /> Holdout Test Set Locked
              </Badge>
            </div>
          </div>

          {mcpSplitNote && (
            <div className="px-3 py-2 rounded-[8px] bg-blue-50/70 border border-blue-200 text-[11.5px] text-blue-900">
              {mcpSplitNote}
            </div>
          )}

          {/* Crisp proportional split bar using real dataset row count */}
          <div className="space-y-1.5">
            <div className="h-9 w-full rounded-[8px] overflow-hidden flex border border-[#E2E8F0] text-[11.5px] font-semibold text-white">
              <div className="bg-[#2563EB] flex items-center justify-center px-1 truncate transition-all" style={{ width: `${trainPct}%` }}>
                Train {trainPct}% ({trainRows.toLocaleString()})
              </div>
              <div className="bg-[#64748B] flex items-center justify-center px-1 truncate transition-all" style={{ width: `${valPct}%` }}>
                Val {valPct}% ({valRows.toLocaleString()})
              </div>
              <div className="bg-[#0F172A] flex items-center justify-center gap-1 px-1 truncate transition-all" style={{ width: `${testPct}%` }}>
                <Lock className="w-3 h-3 shrink-0" /> Test {testPct}% ({testRows.toLocaleString()})
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
            <div>
              <label className="block text-[11.5px] font-medium text-[#475569] mb-1">Strategy</label>
              <select
                value={splitStrategy}
                onChange={(e) => setTrainingSettings({ splitStrategy: e.target.value as SplitStrategy })}
                className="w-full px-3 py-2 border border-[#E2E8F0] rounded-[8px] text-[12.5px] bg-white focus:outline-none focus:border-[#2563EB]"
              >
                <option disabled={classification} value="kfold">K-Fold Cross-Validation</option>
                <option value="stratified_kfold">Stratified K-Fold</option>
                <option value="group_kfold">Group K-Fold (requires Entity ID)</option>
                <option value="repeated_kfold">Repeated K-Fold</option>
                <option value="timeseries_split">Time-Series Split (requires Time col)</option>
              </select>
            </div>
            <div>
              <label className="block text-[11.5px] font-medium text-[#475569] mb-1">CV Folds</label>
              <input
                type="number"
                min={2}
                max={10}
                value={cvFolds}
                disabled={!usesCv}
                onChange={(e) => setTrainingSettings({ cvFolds: Math.max(2, Math.min(10, Number(e.target.value) || 5)) })}
                className="w-full px-3 py-2 border border-[#E2E8F0] rounded-[8px] text-[12.5px] font-mono disabled:opacity-50 focus:outline-none focus:border-[#2563EB]"
              />
            </div>
            <div>
              <label className="block text-[11.5px] font-medium text-[#475569] mb-1">Random Seed</label>
              <input
                type="number"
                value={randomSeed}
                onChange={(e) => setTrainingSettings({ randomSeed: Number(e.target.value) })}
                className="w-full px-3 py-2 border border-[#E2E8F0] rounded-[8px] text-[12.5px] font-mono focus:outline-none focus:border-[#2563EB]"
              />
            </div>
          </div>

          {/* Interactive Train / Val / Test sliders */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-[12px]">
            <div>
              <div className="flex justify-between mb-1">
                <span className="text-[#475569]">Train %</span>
                <span className="font-mono font-bold text-[#2563EB]">{trainPct}%</span>
              </div>
              <input
                type="range"
                min={50}
                max={85}
                value={trainPct}
                onChange={(e) => {
                  const t = Number(e.target.value);
                  const rem = 100 - t;
                  setTrainingSettings({ trainPct: t, valPct: Math.floor(rem / 2), testPct: rem - Math.floor(rem / 2) });
                }}
                className="w-full accent-[#2563EB]"
              />
            </div>
            <div>
              <div className="flex justify-between mb-1">
                <span className="text-[#475569]">Validation %</span>
                <span className="font-mono font-bold text-[#475569]">{valPct}%</span>
              </div>
              <input
                type="range"
                min={5}
                max={35}
                value={valPct}
                onChange={(e) => {
                  const v = Math.min(Number(e.target.value), 100 - testPct - 40);
                  setTrainingSettings({ valPct: v, trainPct: Math.max(40, 100 - v - testPct) });
                }}
                className="w-full accent-[#64748B]"
              />
            </div>
            <div>
              <div className="flex justify-between mb-1">
                <span className="text-[#475569]">Locked Test %</span>
                <span className="font-mono font-bold text-[#0F172A]">{testPct}%</span>
              </div>
              <input
                type="range"
                min={5}
                max={35}
                value={testPct}
                onChange={(e) => {
                  const ts = Math.min(Number(e.target.value), 100 - valPct - 40);
                  setTrainingSettings({ testPct: ts, trainPct: Math.max(40, 100 - valPct - ts) });
                }}
                className="w-full accent-[#0F172A]"
              />
            </div>
          </div>

          {/* Crisp 4-tile summary strip */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
            <div className="bg-slate-50 border border-[#E2E8F0] rounded-[8px] px-3 py-2">
              <div className="text-[10.5px] text-[#64748B]">Dev Pool</div>
              <div className="font-mono font-bold text-[#0F172A] text-[14px] tabular-nums">{(trainRows + valRows).toLocaleString()}</div>
            </div>
            <div className="bg-slate-50 border border-[#E2E8F0] rounded-[8px] px-3 py-2">
              <div className="text-[10.5px] text-[#64748B]">Locked Test</div>
              <div className="font-mono font-bold text-[#0F172A] text-[14px] tabular-nums">{testRows.toLocaleString()}</div>
            </div>
            <div className="bg-slate-50 border border-[#E2E8F0] rounded-[8px] px-3 py-2">
              <div className="text-[10.5px] text-[#64748B]">Est. Model Fits</div>
              <div className="font-mono font-bold text-[#2563EB] text-[14px] tabular-nums">
                {totalRuns}{totalOptunaFits > 0 ? ` + ${totalOptunaFits}` : ''}
              </div>
            </div>
            <div className="bg-slate-50 border border-[#E2E8F0] rounded-[8px] px-3 py-2">
              <div className="text-[10.5px] text-[#64748B]">Baseline Check</div>
              <div className="font-semibold text-[#16A34A] text-[12.5px] truncate">{baselineLabel}</div>
            </div>
          </div>

          <InfoBanner tone="blue">
            The final test split (<strong>{testRows.toLocaleString()} rows</strong>) remains strictly locked and untouched during preprocessing, cross-validation, and Optuna tuning until Champion Selection is approved.
          </InfoBanner>
        </Card>

        {/* Optuna & Compute Profiles */}
        <Card className="xl:col-span-5 p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-[13.5px] font-semibold text-[#0F172A]">Optuna Tuning & Compute</h3>
            <label className="inline-flex items-center gap-1.5 text-[12px] font-medium cursor-pointer">
              <input
                type="checkbox"
                disabled={!backendHealth?.optuna_available}
                checked={optunaEnabled}
                onChange={(e) => setTrainingSettings({ optunaEnabled: e.target.checked })}
              />
              Optuna Enabled
            </label>
          </div>

          <div className="grid grid-cols-2 gap-2.5 text-[12px]">
            <div>
              <label className="block text-[11px] text-slate-600 mb-1">Trials per model</label>
              <input
                type="number"
                disabled={!optunaEnabled}
                min={5}
                max={200}
                value={optunaTrials}
                onChange={(e) => setTrainingSettings({ optunaTrials: Number(e.target.value) })}
                className="w-full px-2 py-1.5 border rounded-[7px] font-mono disabled:opacity-50"
              />
            </div>
            <div>
              <label className="block text-[11px] text-slate-600 mb-1">Timeout (sec)</label>
              <input
                type="number"
                value={timeoutSec}
                onChange={(e) => setTrainingSettings({ timeoutSec: Number(e.target.value) })}
                className="w-full px-2 py-1.5 border rounded-[7px] font-mono"
              />
            </div>
          </div>

          <label className="inline-flex items-center gap-2 text-[12px] text-slate-700 cursor-pointer">
            <input
              type="checkbox"
              disabled checked={false}
              onChange={(e) => setTrainingSettings({ earlyStopping: e.target.checked })}
            />
            Early stopping and median pruning unavailable
          </label>

          {/* Batch-Wise Out-of-Core Training Controls */}
          <div className="pt-2.5 border-t border-slate-100 space-y-2">
            <div className="flex items-center justify-between">
              <label className="inline-flex items-center gap-2 text-[12px] font-semibold text-[#0F172A] cursor-pointer">
                <input
                  type="checkbox"
                  disabled={classification}
                  checked={!classification && batchEnabled}
                  onChange={(e) => setTrainingSettings({ batchEnabled: e.target.checked })}
                  className="accent-[#2563EB]"
                />
                Batch-Wise Training
              </label>
              <Badge tone={batchEnabled ? 'blue' : 'slate'}>
                {batchEnabled ? 'Logs per batch to MLflow' : 'Full dataset'}
              </Badge>
            </div>
            <div className="grid grid-cols-2 gap-2.5 text-[12px]">
              <div>
                <label className="block text-[11px] text-slate-600 mb-1">Batch Size (rows)</label>
                <select
                  disabled={!batchEnabled}
                  value={batchSize}
                  onChange={(e) => setTrainingSettings({ batchSize: Number(e.target.value) })}
                  className="w-full px-2 py-1.5 border rounded-[7px] bg-white font-mono disabled:opacity-50"
                >
                  <option value={500}>500</option>
                  <option value={1000}>1,000</option>
                  <option value={2000}>2,000</option>
                  <option value={5000}>5,000</option>
                  <option value={10000}>10,000</option>
                  <option value={25000}>25,000</option>
                </select>
              </div>
              <div>
                <label className="block text-[11px] text-slate-600 mb-1">Max Batches</label>
                <select
                  disabled={!batchEnabled}
                  value={maxBatches}
                  onChange={(e) => setTrainingSettings({ maxBatches: Number(e.target.value) })}
                  className="w-full px-2 py-1.5 border rounded-[7px] bg-white font-mono disabled:opacity-50"
                >
                  <option value={0}>All batches</option>
                  <option value={2}>2 batches</option>
                  <option value={3}>3 batches</option>
                  <option value={5}>5 batches</option>
                  <option value={10}>10 batches</option>
                  <option value={20}>20 batches</option>
                </select>
              </div>
            </div>
            {batchEnabled && (
              <div className="text-[11px] text-[#64748B]">
                Processes <strong>{maxBatches > 0 ? `up to ${(batchSize * maxBatches).toLocaleString()}` : 'all'}</strong> training rows sequentially in chunks of <strong>{batchSize.toLocaleString()}</strong>. Logs real <code>batch_val_r2</code> &amp; <code>batch_rmse</code> at each step in MLflow.
              </div>
            )}
          </div>

          <div className="pt-2 border-t border-slate-100">
            <div className="text-[11.5px] font-semibold text-slate-700 mb-1.5 flex items-center gap-1.5">
              <Cpu className="w-3.5 h-3.5 text-[#2563EB]" /> Execution Runtime
            </div>
            <p className="text-[11.5px] text-[#64748B] bg-slate-50 border border-slate-200 rounded-[7px] px-3 py-2">
              Local CPU execution (no GPU or custom replica/RAM allocation in this runtime). Resource quotas are managed by the host OS or container.
            </p>
          </div>
        </Card>
      </div>

      {/* Regularization & Randomness Controls */}
      <Card className="p-4 space-y-4 border-t-[3px] border-t-[#2563EB]">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-[13.5px] font-semibold text-[#0F172A] flex items-center gap-2">
              <Shield className="w-4 h-4 text-[#2563EB]" /> Regularization & Stochastic Randomness
            </h3>
            <p className="text-[11.5px] text-[#64748B]">
              Control L1/L2 penalties, tree complexity pruning, row/column subsampling, and reproducible random seeds.
            </p>
          </div>
          <div className="flex items-center gap-1.5">
            {([
              { id: 'none', label: 'Unregularized (Overfit)' },
              { id: 'moderate', label: 'Moderate (Balanced)' },
              { id: 'strong', label: 'Strong (High Bias)' },
            ] as const).map((p) => (
              <button
                key={p.id}
                type="button"
                onClick={() => applyRegularizationPreset(p.id)}
                className={cn(
                  'px-2.5 py-1 rounded-[6px] text-[11.5px] font-medium border transition-colors',
                  regPreset === p.id
                    ? 'bg-[#2563EB] text-white border-[#2563EB]'
                    : 'bg-white text-slate-600 border-[#E2E8F0] hover:bg-slate-50'
                )}
              >
                {p.label}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4 text-[12px]">
          {/* Linear Regularization */}
          <div className="bg-slate-50/70 border border-[#E2E8F0] rounded-[8px] p-3 space-y-2.5">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
              Linear Penalties (Ridge / Lasso / XGB)
            </div>
            <div>
              <div className="flex justify-between mb-0.5">
                <span className="text-slate-700">L1 Penalty (<code>reg_alpha</code>)</span>
                <span className="font-mono font-bold text-[#2563EB]">{regL1Alpha.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0}
                max={5}
                step={0.1}
                value={regL1Alpha}
                onChange={(e) => setRegularization({ regL1Alpha: Number(e.target.value) })}
                className="w-full"
              />
            </div>
            <div>
              <div className="flex justify-between mb-0.5">
                <span className="text-slate-700">L2 Penalty (<code>alpha / lambda</code>)</span>
                <span className="font-mono font-bold text-[#2563EB]">{regL2Lambda.toFixed(1)}</span>
              </div>
              <input
                type="range"
                min={0.1}
                max={20}
                step={0.1}
                value={regL2Lambda}
                onChange={(e) => setRegularization({ regL2Lambda: Number(e.target.value) })}
                className="w-full"
              />
            </div>
            <div>
              <div className="flex justify-between mb-0.5">
                <span className="text-slate-700">ElasticNet L1 Ratio</span>
                <span className="font-mono font-bold text-[#2563EB]">{elasticL1Ratio.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={elasticL1Ratio}
                onChange={(e) => setRegularization({ elasticL1Ratio: Number(e.target.value) })}
                className="w-full"
              />
            </div>
          </div>

          {/* Tree Regularization */}
          <div className="bg-slate-50/70 border border-[#E2E8F0] rounded-[8px] p-3 space-y-2.5">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
              Tree Complexity & Pruning
            </div>
            <div>
              <div className="flex justify-between mb-0.5">
                <span className="text-slate-700">Max Depth</span>
                <span className="font-mono font-bold text-[#2563EB]">{treeMaxDepth}</span>
              </div>
              <input
                type="range"
                min={2}
                max={16}
                step={1}
                value={treeMaxDepth}
                onChange={(e) => setRegularization({ treeMaxDepth: Number(e.target.value) })}
                className="w-full"
              />
            </div>
            <div>
              <div className="flex justify-between mb-0.5">
                <span className="text-slate-700">Min Samples Leaf</span>
                <span className="font-mono font-bold text-[#2563EB]">{treeMinSamplesLeaf}</span>
              </div>
              <input
                type="range"
                min={1}
                max={20}
                step={1}
                value={treeMinSamplesLeaf}
                onChange={(e) => setRegularization({ treeMinSamplesLeaf: Number(e.target.value) })}
                className="w-full"
              />
            </div>
            <div>
              <div className="flex justify-between mb-0.5">
                <span className="text-slate-700">Cost-Complexity (<code>ccp_alpha</code>)</span>
                <span className="font-mono font-bold text-[#2563EB]">{treeCcpAlpha.toFixed(3)}</span>
              </div>
              <input
                type="range"
                min={0}
                max={0.1}
                step={0.005}
                value={treeCcpAlpha}
                onChange={(e) => setRegularization({ treeCcpAlpha: Number(e.target.value) })}
                className="w-full"
              />
            </div>
          </div>

          {/* Stochastic Randomness */}
          <div className="bg-slate-50/70 border border-[#E2E8F0] rounded-[8px] p-3 space-y-2.5">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
              Subsampling & Data Randomness
            </div>
            <div>
              <div className="flex justify-between mb-0.5">
                <span className="text-slate-700">Row Subsample Ratio</span>
                <span className="font-mono font-bold text-[#2563EB]">{treeSubsample.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.5}
                max={1.0}
                step={0.05}
                value={treeSubsample}
                onChange={(e) => setRegularization({ treeSubsample: Number(e.target.value) })}
                className="w-full"
              />
            </div>
            <div>
              <div className="flex justify-between mb-0.5">
                <span className="text-slate-700">Feature Colsample (<code>colsample</code>)</span>
                <span className="font-mono font-bold text-[#2563EB]">{treeColsampleByTree.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.5}
                max={1.0}
                step={0.05}
                value={treeColsampleByTree}
                onChange={(e) => setRegularization({ treeColsampleByTree: Number(e.target.value) })}
                className="w-full"
              />
            </div>
            <div className="flex items-center justify-between pt-1">
              <label className="inline-flex items-center gap-1.5 cursor-pointer text-[11.5px]">
                <input
                  type="checkbox"
                  checked={shuffleSplit}
                  onChange={(e) => setRegularization({ shuffleSplit: e.target.checked })}
                />
                Shuffle split before CV
              </label>
            </div>
          </div>
        </div>
      </Card>
    </div>
  );
}
