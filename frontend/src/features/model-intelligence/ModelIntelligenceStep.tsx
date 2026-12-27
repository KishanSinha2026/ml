import { useMemo, useState } from 'react';
import { api } from '../../services/apiClient';
import {
  Trophy,
  Lock,
  ArrowRight,
  AlertTriangle,
  CheckCircle2,
  GitCompare,
  Sparkles,
  HeartPulse,
  LineChart as LineChartIcon,
  Stethoscope,
  FileCode2,
} from 'lucide-react';
import { Badge, Button, Card, InfoBanner, TabsBar } from '../../components/ui/primitives';
import { useAutoMLStore, type ModelInspectTab } from '../../stores/useAutoMLStore';
import {
  DiagnosticsInspectTab,
  ExplainabilityInspectTab,
  HealthInspectTab,
  ImprovementInspectTab,
  PerformanceInspectTab,
  RunDetailsInspectTab,
} from './ModelInspectTabs';
import { TrainedModelsTableV2 } from './TrainedModelsTableV2';
import { CategoryEvaluationPanel } from './CategoryEvaluationPanel';

export function ModelIntelligenceStep({
  onGoToLifecycle,
  onGoToExperiments,
}: {
  onGoToLifecycle: () => void;
  onGoToExperiments: () => void;
}) {
  const {
    leaderboardModels,
    classificationRun, refreshModels,
    categoryRunResult,
    selectedModelId,
    rankingMetric,
    championPriority,
    championModelId,
    championFinalized,
    holdoutStatus,
    holdoutError,
    holdoutFingerprint,
    holdoutConsumed,
    finalTestEvaluated,
    finalTestMetrics,
    modelInspectTab,
    trainingElapsedMs,
    selectedSchema,
    selectedTable,
    datasetRows,
    valPct,
    targetColumn,
    mlCategory,
    mcpRecommendedCandidate,
    setSelectedModelId,
    setRankingMetric,
    setChampionPriority,
    setModelInspectTab,
    nominateChampion,
    finalizeChampion,
    rejectCandidate,
    runFinalTestEvaluation,
    backendConnected,
    isTraining,
    executeRealTraining,
  } = useAutoMLStore();

  const holdoutApprox = Math.max(1, Math.round((datasetRows.length * (valPct || 15)) / 100));

  const [healthFilter, setHealthFilter] = useState<'all' | 'overfit' | 'healthy'>('all');

  const sortedModels = useMemo(() => {
    const filtered = leaderboardModels.filter((m) => {
      if (healthFilter === 'overfit') return m.health.includes('Overfitting') || m.health.includes('Weak');
      if (healthFilter === 'healthy') return m.health === 'Healthy Generalization';
      return true;
    });
    return [...filtered].sort((a, b) => {
      if (rankingMetric === 'rmse') return a.rmse - b.rmse;
      if (rankingMetric === 'mae') return a.mae - b.mae;
      return b[rankingMetric] - a[rankingMetric];
    });
  }, [leaderboardModels, rankingMetric, healthFilter]);

  const selectedModel =
    leaderboardModels.find((m) => m.id === selectedModelId) || leaderboardModels[0];
  const baseline = leaderboardModels.find((m) => m.isBaseline);
  const bestCandidate = [...leaderboardModels]
    .filter((m) => !m.isBaseline && m.approvalStatus !== 'Rejected')
    .sort((a, b) => {
      if (championPriority === 'latency') return a.latencyMs - b.latencyMs;
      if (championPriority === 'low_resource') return a.modelSizeKb - b.modelSizeKb;
      if (championPriority === 'balanced') return b.r2 - b.generalizationGap * 0.25 - (a.r2 - a.generalizationGap * 0.25);
      return b.r2 - a.r2;
    })[0];

  // Eligibility is governed by backend baseline/quality checks rather than a hardcoded R² > 0 literal.
  const meetsCriteria = Boolean(
    bestCandidate &&
    !bestCandidate.isBaseline &&
    bestCandidate.health !== 'Below Baseline' &&
    bestCandidate.health !== 'Insufficient Evidence' &&
    (baseline && typeof baseline.rmse === 'number' && typeof bestCandidate.rmse === 'number'
      ? bestCandidate.rmse < baseline.rmse
      : typeof bestCandidate.r2 === 'number' && Number.isFinite(bestCandidate.r2))
  );
  const [registration, setRegistration] = useState('');
  const [selectedClsRunId, setSelectedClsRunId] = useState<string>('');
  const [clsBusy, setClsBusy] = useState(false);

  if (
    mlCategory === 'clustering' ||
    mlCategory === 'anomaly_detection' ||
    mlCategory === 'forecasting' ||
    mlCategory === 'recommendation'
  ) {
    if (categoryRunResult && categoryRunResult.category === mlCategory) {
      return (
        <CategoryEvaluationPanel
          category={mlCategory}
          data={categoryRunResult.data as Record<string, unknown>}
          onRegistered={onGoToLifecycle}
        />
      );
    }
    return (
      <Card className="p-8 text-center space-y-3">
        <h2 className="text-[16px] font-semibold text-[#0F172A] capitalize">
          No {mlCategory.replace('_', ' ')} Run Yet
        </h2>
        <p className="text-[13px] text-[#64748B]">
          Execute a real backend {mlCategory.replace('_', ' ')} run to inspect metrics, Optuna trials, visualizations, and register models in MLflow.
        </p>
        <Button
          variant="primary"
          disabled={!backendConnected || isTraining}
          onClick={() => executeRealTraining(`ProvAI ${mlCategory} Run`)}
        >
          <Sparkles className="w-3.5 h-3.5" /> {isTraining ? 'Running...' : `Run ${mlCategory.replace('_', ' ')} Now`}
        </Button>
      </Card>
    );
  }

  if (mlCategory === 'classification') {
    const clsModels = classificationRun?.models || [];
    const activeCls =
      clsModels.find((m) => m.runId === selectedClsRunId) ||
      clsModels.find((m) => !m.isBaseline) ||
      clsModels[0];
    const activeClsExt = activeCls as (typeof activeCls & {
      metrics?: Record<string, number | string | null>;
      hyperparameters?: Record<string, unknown>;
      optunaTrials?: Array<{ number: number; params: Record<string, unknown>; score: number; metric: string }>;
      featureImportances?: Array<{ feature: string; permutation?: number | null; native?: number | null; coefficient?: number | null; shap?: number | null }>;
    }) | undefined;
    const register = async () => {
      if (!activeCls || !classificationRun) return;
      setRegistration('Registering…');
      try {
        const result = await api.registerModel({
          training_job_id: classificationRun.id,
          run_id: activeCls.runId,
          model_name: `${selectedTable}_${targetColumn}`.replace(/[^A-Za-z0-9_-]/g, '_'),
          alias: 'Candidate',
        });
        await refreshModels();
        setRegistration(`Registered ${result.name} ${result.version} (${result.alias})`);
      } catch (err) {
        setRegistration(String(err));
      }
    };
    const handleClsSelect = async () => {
      if (!activeCls || !classificationRun) return;
      setClsBusy(true);
      try {
        await api.selectChampion({
          training_job_id: classificationRun.id,
          model_run_id: activeCls.runId,
          model_name: activeCls.name,
          priority: championPriority,
        });
        await useAutoMLStore.getState().refreshChampionState(classificationRun.id);
        setRegistration(`Selected champion: ${activeCls.name}`);
      } catch (err) {
        setRegistration(err instanceof Error ? err.message : String(err));
      } finally {
        setClsBusy(false);
      }
    };
    const handleClsFinalize = async () => {
      if (!classificationRun) return;
      setClsBusy(true);
      try {
        const state = await api.getChampionState(classificationRun.id);
        const championRunId = state.champion?.model_run_id;
        if (!championRunId) {
          throw new Error('No persisted champion found for this job. Select a champion first.');
        }
        await api.finalizeChampion({ training_job_id: classificationRun.id, model_run_id: championRunId });
        await useAutoMLStore.getState().refreshChampionState(classificationRun.id);
        setRegistration(`Finalized champion: ${state.champion?.model_name || championRunId}`);
      } catch (err) {
        setRegistration(err instanceof Error ? err.message : String(err));
      } finally {
        setClsBusy(false);
      }
    };
    const handleClsEvaluateHoldout = async () => {
      if (!classificationRun) return;
      setClsBusy(true);
      try {
        const state = await api.getChampionState(classificationRun.id);
        const championRunId = state.champion?.model_run_id;
        if (!championRunId) {
          throw new Error('No persisted champion found for this job. Select and finalize a champion first.');
        }
        const res = await api.evaluateHoldout(classificationRun.id, championRunId);
        await useAutoMLStore.getState().refreshChampionState(classificationRun.id);
        setRegistration(`Holdout evaluated (n=${res.n_rows ?? '?'}): F1=${fNum(res.f1)}, Accuracy=${fNum(res.accuracy)}, ROC-AUC=${fNum(res.roc_auc)}`);
      } catch (err) {
        setRegistration(err instanceof Error ? err.message : String(err));
      } finally {
        setClsBusy(false);
      }
    };
    const fNum = (v: unknown) => (typeof v === 'number' && Number.isFinite(v) ? v.toFixed(4) : '—');
    return (
      <div className="space-y-4">
        <Card className="p-4 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-[16px] font-semibold text-[#0F172A]">Classification · Validation Leaderboard &amp; Explainability</h2>
            <p className="text-[12px] text-[#64748B] mt-0.5">
              Source › <span className="font-mono">{selectedSchema}.{selectedTable || '—'}</span> · Target: <code className="font-mono">{targetColumn || '—'}</code> · Validation partition only (holdout locked until finalization).
            </p>
          </div>
          {activeCls && !activeCls.isBaseline && (
            <div className="flex flex-wrap gap-1.5">
              <Button variant="secondary" size="xs" disabled={clsBusy || championFinalized || holdoutConsumed} onClick={handleClsSelect}>
                1. Select Champion
              </Button>
              <Button variant="secondary" size="xs" disabled={clsBusy || !championModelId || championFinalized || holdoutConsumed} onClick={handleClsFinalize}>
                2. Finalize
              </Button>
              <Button variant="secondary" size="xs" disabled={clsBusy || !championFinalized} onClick={handleClsEvaluateHoldout}>
                3. {holdoutConsumed ? 'View Holdout' : 'Evaluate Holdout'}
              </Button>
              <Button variant="primary" size="xs" disabled={registration === 'Registering…' || clsBusy} onClick={register}>
                Register in MLflow
              </Button>
            </div>
          )}
        </Card>
        {finalTestEvaluated && finalTestMetrics && (
          <InfoBanner tone="green">
            <strong>Final Holdout Results:</strong> F1 = <strong>{fNum(finalTestMetrics.f1)}</strong> · Precision = <strong>{fNum(finalTestMetrics.precision)}</strong> · Recall = <strong>{fNum(finalTestMetrics.recall)}</strong> · ROC-AUC = <strong>{fNum(finalTestMetrics.roc_auc)}</strong>
            {holdoutFingerprint && <> · SHA-256 <code>{holdoutFingerprint.slice(0, 12)}</code></>}
          </InfoBanner>
        )}
        {registration && <InfoBanner tone={registration.startsWith('Registered') ? 'green' : 'amber'}>{registration}</InfoBanner>}
        {!activeCls ? (
          <Card className="p-8 text-center text-[13px] text-[#64748B]">
            No completed classification run for this table and target.
          </Card>
        ) : (
          <>
            <Card className="overflow-hidden">
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-[12px]">
                  <thead>
                    <tr className="bg-slate-50 border-b text-[10.5px] uppercase text-slate-500 font-semibold">
                      <th className="px-3.5 py-2">Classifier</th>
                      <th className="px-3 py-2 text-right">CV Weighted F1</th>
                      <th className="px-3 py-2 text-right">Val F1</th>
                      <th className="px-3 py-2 text-right">Val Acc</th>
                      <th className="px-3 py-2 text-right">Balanced Acc</th>
                      <th className="px-3 py-2 text-right">MCC</th>
                      <th className="px-3 py-2 text-right">ROC-AUC</th>
                      <th className="px-3 py-2 text-right">Log Loss</th>
                      <th className="px-3 py-2 text-right">Optuna Trials</th>
                    </tr>
                  </thead>
                  <tbody>
                    {clsModels.map((m) => {
                      const mm = m.metrics as Record<string, number | string | null>;
                      const tr = (m as typeof m & { optunaTrials?: unknown[] }).optunaTrials?.length || 0;
                      return (
                        <tr
                          key={m.runId}
                          onClick={() => setSelectedClsRunId(m.runId)}
                          className={`border-b last:border-b-0 border-slate-100 cursor-pointer ${
                            m.runId === activeCls.runId ? 'bg-blue-50/70' : 'hover:bg-slate-50'
                          }`}
                        >
                          <td className="px-3.5 py-2.5 font-semibold text-[#0F172A]">
                            {m.name} {m.isBaseline && <Badge tone="slate">Baseline</Badge>}
                          </td>
                          <td className="px-3 py-2.5 text-right font-mono font-bold text-[#2563EB]">{fNum(mm.cv_f1_mean)}</td>
                          <td className="px-3 py-2.5 text-right font-mono">{fNum(mm.f1)}</td>
                          <td className="px-3 py-2.5 text-right font-mono">{fNum(mm.accuracy)}</td>
                          <td className="px-3 py-2.5 text-right font-mono">{fNum(mm.balanced_accuracy)}</td>
                          <td className="px-3 py-2.5 text-right font-mono">{fNum(mm.mcc)}</td>
                          <td className="px-3 py-2.5 text-right font-mono">{fNum(mm.roc_auc)}</td>
                          <td className="px-3 py-2.5 text-right font-mono">{fNum(mm.log_loss)}</td>
                          <td className="px-3 py-2.5 text-right font-mono">{tr}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </Card>
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <Card className="p-4 space-y-2">
                <h4 className="text-[13px] font-semibold">Feature Importances ({activeCls.name})</h4>
                {(activeClsExt?.featureImportances || []).length === 0 ? (
                  <p className="text-[12px] text-[#64748B]">No feature importances reported (baseline or unavailable).</p>
                ) : (
                  <div className="space-y-1.5 text-[11.5px] font-mono max-h-[220px] overflow-y-auto">
                    {(activeClsExt?.featureImportances || []).slice(0, 12).map((fi) => (
                      <div key={fi.feature} className="flex justify-between border-b last:border-b-0 border-slate-100 py-1">
                        <span className="truncate">{fi.feature}</span>
                        <span className="text-[#2563EB] font-semibold">
                          perm: {fNum(fi.permutation)} · coef: {fNum(fi.coefficient)} · native: {fNum(fi.native)}
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </Card>
              <Card className="p-4 space-y-2">
                <h4 className="text-[13px] font-semibold">Optuna Trials &amp; Best Hyperparameters</h4>
                <pre className="bg-slate-950 text-blue-100 p-2.5 rounded-[7px] font-mono text-[11px] overflow-x-auto">
                  {Object.keys(activeClsExt?.hyperparameters || {}).length > 0
                    ? JSON.stringify(activeClsExt?.hyperparameters, null, 2)
                    : '// Default estimator parameters'}
                </pre>
                {(activeClsExt?.optunaTrials || []).length > 0 && (
                  <div className="max-h-[140px] overflow-y-auto text-[11px] font-mono space-y-1 pt-1">
                    {(activeClsExt?.optunaTrials || []).map((t) => (
                      <div key={t.number} className="flex justify-between border-b border-slate-100 py-0.5">
                        <span>Trial #{t.number} ({t.metric})</span>
                        <span className="text-[#2563EB] font-semibold">{fNum(t.score)}</span>
                      </div>
                    ))}
                  </div>
                )}
              </Card>
            </div>
          </>
        )}
      </div>
    );
  }

  if (!selectedModel) {
    return (
      <Card className="p-8 text-center space-y-3">
        <h2 className="text-[16px] font-semibold text-[#0F172A]">No Trained Models Yet</h2>
        <p className="text-[13px] text-[#64748B]">
          No completed backend training run is available in the database. Run real training to populate the leaderboard, health diagnostics, and explainability views.
        </p>
        <Button
          variant="primary"
          disabled={!backendConnected || isTraining}
          onClick={() => executeRealTraining('ProvAI Initial Training Run')}
        >
          <Sparkles className="w-3.5 h-3.5" /> {isTraining ? 'Training...' : 'Run Real Training Now'}
        </Button>
      </Card>
    );
  }

  return (
    <div className="space-y-4">
      {/* Leaderboard Header */}
      <Card className="p-3.5 flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex items-center gap-2 flex-wrap">
            <h2 className="text-[16px] font-semibold text-[#0F172A]">Model Intelligence & Leaderboard</h2>
            {leaderboardModels.some((m) => !m.demoSource) ? (
              <Badge tone="green">LIVE · Scikit-learn + MLflow</Badge>
            ) : (
              <Badge tone="blue">{selectedTable || 'No Active Dataset'}</Badge>
            )}
          </div>
          <p className="text-[12px] text-[#64748B] mt-0.5">
            Source › <span className="font-mono">{selectedSchema}.{selectedTable || '—'}</span> · {mlCategory} · Target: <code className="font-mono">{targetColumn || '—'}</code> · Duration: {trainingElapsedMs} ms · Baseline R²: <span className="font-mono">{baseline ? baseline.r2.toFixed(3) : '—'}</span>
          </p>
        </div>
        <div className="flex items-center gap-2">
          {backendConnected && (
            <Button
              variant="secondary"
              size="sm"
              disabled={isTraining}
              onClick={() => executeRealTraining('Real Sklearn + MLflow Run')}
            >
              <Sparkles className="w-3.5 h-3.5 text-emerald-600" /> {isTraining ? 'Training...' : 'Run Real Sklearn + MLflow'}
            </Button>
          )}
          <Button variant="secondary" size="sm" onClick={onGoToExperiments}>
            <GitCompare className="w-3.5 h-3.5" /> Compare Experiments
          </Button>
          <Button variant="primary" size="sm" onClick={onGoToLifecycle}>
            Register & Deploy <ArrowRight className="w-3.5 h-3.5" />
          </Button>
        </div>
      </Card>

      {/* Leaderboard Controls + Trained Models Table V2 */}
      <div className="space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2 px-1">
          <div className="text-[12px] text-[#64748B]">
            All candidates use the same dataset version &amp; CV folds. Final holdout test set stays locked until Champion approval.
          </div>
          <div className="flex items-center gap-2">
            <select
              value={rankingMetric}
              onChange={(e) => setRankingMetric(e.target.value as typeof rankingMetric)}
              className="px-2.5 py-1.5 border border-[#E2E8F0] rounded-[7px] text-[12px] bg-white"
            >
              <option value="r2">Rank by Validation R²</option>
              <option value="rmse">Rank by RMSE (lower better)</option>
              <option value="mae">Rank by MAE (lower better)</option>
              <option value="cvMean">Rank by CV Mean</option>
            </select>
            <select
              value={healthFilter}
              onChange={(e) => setHealthFilter(e.target.value as typeof healthFilter)}
              className="px-2.5 py-1.5 border border-[#E2E8F0] rounded-[7px] text-[12px] bg-white"
            >
              <option value="all">All health states</option>
              <option value="overfit">Flagged (Overfit / Weak)</option>
              <option value="healthy">Healthy Generalization</option>
            </select>
          </div>
        </div>

        <TrainedModelsTableV2
          models={sortedModels}
          selectedModelId={selectedModel.id}
          championModelId={championModelId}
          titleLabel={`TRAINED MODELS — ${mlCategory.replace('_', ' ').toUpperCase()}${datasetRows.length > 0 ? ` (VALIDATION ~${holdoutApprox} ROWS)` : ''}`}
          onSelectModel={setSelectedModelId}
          onNominateChampion={championFinalized || holdoutConsumed ? undefined : nominateChampion}
        />
      </div>

      {/* Dynamic Model Inspection Workspace */}
      <div className="space-y-3">
        <div className="bg-white border border-[#E2E8F0] rounded-[10px] px-3 pt-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2 pb-2 px-1">
            <div className="flex items-center gap-2">
              <span className="text-[13.5px] font-semibold text-[#0F172A]">
                Inspecting: {selectedModel.name}
              </span>
              <span className="font-mono text-[11px] bg-slate-100 px-2 py-0.5 rounded text-slate-600">
                {selectedModel.runId}
              </span>
            </div>
            <div className="flex items-center gap-1.5">
              {!selectedModel.isBaseline && (
                <>
                  <Button
                    variant="primary"
                    size="xs"
                    disabled={championFinalized || holdoutConsumed}
                    onClick={() => nominateChampion(selectedModel.id)}
                  >
                    <Trophy className="w-3 h-3" /> {championModelId === selectedModel.id ? (championFinalized ? 'Champion Finalized' : 'Champion Selected') : 'Nominate Champion'}
                  </Button>
                  <Button variant="ghost" size="xs" onClick={() => rejectCandidate(selectedModel.id)}>
                    Reject
                  </Button>
                </>
              )}
            </div>
          </div>

          <TabsBar<ModelInspectTab>
            active={modelInspectTab}
            onChange={setModelInspectTab}
            tabs={[
              { id: 'performance', label: 'Performance', icon: <LineChartIcon className="w-3.5 h-3.5" /> },
              { id: 'health', label: 'Model Health', icon: <HeartPulse className="w-3.5 h-3.5" /> },
              { id: 'explainability', label: 'Explainability', icon: <Sparkles className="w-3.5 h-3.5" /> },
              { id: 'diagnostics', label: 'Diagnostics (Bias–Variance)', icon: <Stethoscope className="w-3.5 h-3.5" /> },
              { id: 'improvement', label: 'Improvement Plan', icon: <AlertTriangle className="w-3.5 h-3.5" /> },
              { id: 'run-details', label: 'Run Details', icon: <FileCode2 className="w-3.5 h-3.5" /> },
            ]}
          />
        </div>

        {modelInspectTab === 'performance' && <PerformanceInspectTab model={selectedModel} />}
        {modelInspectTab === 'health' && <HealthInspectTab model={selectedModel} />}
        {modelInspectTab === 'explainability' && <ExplainabilityInspectTab model={selectedModel} />}
        {modelInspectTab === 'diagnostics' && <DiagnosticsInspectTab model={selectedModel} />}
        {modelInspectTab === 'improvement' && (
          <ImprovementInspectTab onRetrain={() => setModelInspectTab('health')} />
        )}
        {modelInspectTab === 'run-details' && <RunDetailsInspectTab model={selectedModel} />}
      </div>

      {/* Champion Selection & Locked Final Test Evaluation Panel */}
      <Card className="p-4 border-t-[3px] border-t-[#0F172A] space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-[14px] font-semibold text-[#0F172A] flex items-center gap-2">
              <Trophy className="w-4 h-4 text-amber-500" /> Champion Selection & Final Test Gate
            </h3>
            <p className="text-[11.5px] text-[#64748B]">
              Human approval required before marking any candidate as Champion or evaluating the locked test set.
            </p>
          </div>
          <select
            value={championPriority}
            onChange={(e) => setChampionPriority(e.target.value as typeof championPriority)}
            className="px-2.5 py-1.5 border rounded-[7px] text-[12px] bg-white font-medium"
          >
            <option value="performance">Priority: Predictive Performance</option>
            <option value="balanced">Priority: Balanced (R² − gap penalty)</option>
            <option disabled value="explainability">Explainability ranking unavailable</option>
            <option value="latency">Priority: Low Latency</option>
            <option value="low_resource">Priority: Low Resource Usage</option>
          </select>
        </div>

        {!meetsCriteria && (
          <InfoBanner tone="red">
            <strong>Acceptance Policy Check:</strong> No candidate currently beats the baseline with sufficient validation evidence. Production eligibility is enforced by the backend after finalized holdout evaluation.
          </InfoBanner>
        )}

        <div className="grid grid-cols-1 md:grid-cols-3 gap-3 items-center bg-slate-50 border border-slate-200 rounded-[9px] p-3">
          <div>
            <div className="text-[10.5px] uppercase font-semibold text-slate-400">Priority-Ranked Candidate</div>
            <div className="text-[14px] font-semibold text-[#0F172A] mt-0.5 flex items-center gap-1.5 flex-wrap">
              <span>{bestCandidate?.name}</span>
              {mcpRecommendedCandidate && bestCandidate && (mcpRecommendedCandidate.runId === bestCandidate.runId || mcpRecommendedCandidate.name === bestCandidate.name) && (
                <Badge tone="blue">MCP Recommended</Badge>
              )}
            </div>
            <div className="text-[11.5px] font-mono text-slate-600">
              Val R² {bestCandidate?.r2.toFixed(3)} · Gap {bestCandidate?.generalizationGap.toFixed(2)} · {bestCandidate?.latencyMs} ms
            </div>
          </div>
          <div>
            <div className="text-[10.5px] uppercase font-semibold text-slate-400">Lifecycle &amp; Holdout Status</div>
            <div className="mt-1 flex flex-wrap gap-1.5">
              {championFinalized ? (
                <Badge tone="green"><CheckCircle2 className="w-3 h-3" /> Champion Finalized</Badge>
              ) : championModelId ? (
                <Badge tone="blue"><CheckCircle2 className="w-3 h-3" /> Champion Selected</Badge>
              ) : (
                <Badge tone="amber">Awaiting Selection</Badge>
              )}
              {holdoutStatus === 'completed' || holdoutConsumed ? (
                <Badge tone="green"><Lock className="w-3 h-3" /> Holdout Consumed</Badge>
              ) : holdoutStatus === 'evaluating' ? (
                <Badge tone="blue">Evaluating...</Badge>
              ) : holdoutStatus === 'failed' ? (
                <Badge tone="red">Evaluation Failed</Badge>
              ) : (
                <Badge tone="slate"><Lock className="w-3 h-3" /> Holdout Locked</Badge>
              )}
            </div>
          </div>
          <div className="flex flex-wrap gap-2 md:justify-end">
            <Button
              variant="secondary"
              size="sm"
              disabled={!bestCandidate || championFinalized || holdoutConsumed}
              onClick={() => bestCandidate && nominateChampion(bestCandidate.id)}
            >
              1. Select Champion
            </Button>
            <Button
              variant="secondary"
              size="sm"
              disabled={!championModelId || championFinalized || holdoutConsumed}
              onClick={() => void finalizeChampion()}
            >
              2. Finalize Champion
            </Button>
            <Button
              variant="primary"
              size="sm"
              disabled={!championFinalized || holdoutStatus === 'evaluating'}
              onClick={() => void runFinalTestEvaluation()}
            >
              <Lock className="w-3.5 h-3.5" /> {holdoutConsumed ? 'View Consumed Holdout Result' : '3. Evaluate Locked Holdout'}
            </Button>
          </div>
        </div>

        {holdoutStatus === 'failed' && holdoutError && (
          <InfoBanner tone="red">
            <strong>Holdout Evaluation Failed:</strong> {holdoutError}
          </InfoBanner>
        )}

        {finalTestEvaluated && finalTestMetrics && (
          <InfoBanner tone="green">
            <strong>Final Holdout Results{finalTestMetrics.idempotent_replay ? ' (Persisted Replay)' : ''}:</strong>{' '}
            R² = <strong>{typeof finalTestMetrics.r2 === 'number' ? finalTestMetrics.r2.toFixed(3) : 'Unavailable'}</strong> · RMSE = <strong>{typeof finalTestMetrics.rmse === 'number' ? finalTestMetrics.rmse.toFixed(2) : 'Unavailable'}</strong> · MAE = <strong>{typeof finalTestMetrics.mae === 'number' ? finalTestMetrics.mae.toFixed(2) : 'Unavailable'}</strong>
            {holdoutFingerprint && <> · SHA-256 <code>{holdoutFingerprint.slice(0, 12)}</code></>}
            {finalTestMetrics.mlflow_logged === false && <> · <em>MLflow sync pending{finalTestMetrics.mlflow_sync_error ? `: ${finalTestMetrics.mlflow_sync_error}` : ''}</em></>}
            {finalTestMetrics.mlflow_logged === true && <> · <em>Logged to MLflow holdout_* namespace</em></>}
            {finalTestMetrics.note ? ` — ${finalTestMetrics.note}` : ''}
          </InfoBanner>
        )}
      </Card>
    </div>
  );
}
