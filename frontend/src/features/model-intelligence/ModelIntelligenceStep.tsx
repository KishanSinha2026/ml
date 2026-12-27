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

  const meetsCriteria = (bestCandidate?.r2 ?? 0) >= 0.2;
  const [registration, setRegistration] = useState('');
  if (mlCategory === 'classification') {
    const winner = classificationRun?.models.find(m => !m.isBaseline);
    const register = async () => {
      if (!winner || !classificationRun) return;
      setRegistration('Registering…');
      try {
        const result = await api.registerModel({
          training_job_id: classificationRun.id, run_id: winner.runId,
          model_name: (selectedTable + '_' + targetColumn).replace(/[^A-Za-z0-9_-]/g, '_'),
          alias: 'Candidate',
        });
        await refreshModels();
        setRegistration(`Registered ${result.name} ${result.version}`);
      } catch (err) { setRegistration(String(err)); }
    };
    return <Card className="p-5 space-y-3">
      <h2 className="font-semibold">Classification · Stratified cross-validation</h2>
      {!winner ? <p>No completed classification run for this table and target.</p> : <>
        <table className="w-full text-left text-sm">
          <thead><tr><th>Classifier</th><th>CV weighted F1</th><th>Holdout accuracy</th><th>Holdout F1</th></tr></thead>
          <tbody>{classificationRun?.models.map(m => <tr key={m.runId}>
            <td>{m.name}</td><td>{m.metrics.cv_f1_mean}</td><td>{m.metrics.accuracy}</td><td>{m.metrics.f1}</td>
          </tr>)}</tbody>
        </table>
        <Button disabled={registration === 'Registering…'} onClick={register}>Register {winner.name} in MLflow</Button>
        <p role="status">{registration}</p>
      </>}
    </Card>;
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
            <strong>Acceptance Policy Check:</strong> No model currently meets the configured minimum R² acceptance criteria (0.20). Apply improvement recommendations to retrain, or explicitly approve an exception below.
          </InfoBanner>
        )}

        <div className="grid grid-cols-1 md:grid-cols-3 gap-3 items-center bg-slate-50 border border-slate-200 rounded-[9px] p-3">
          <div>
            <div className="text-[10.5px] uppercase font-semibold text-slate-400">Priority-Ranked Candidate</div>
            <div className="text-[14px] font-semibold text-[#0F172A] mt-0.5">{bestCandidate?.name}</div>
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
              onClick={finalizeChampion}
            >
              2. Finalize Champion
            </Button>
            <Button
              variant="primary"
              size="sm"
              disabled={!championFinalized || holdoutStatus === 'evaluating'}
              onClick={runFinalTestEvaluation}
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
            R² = <strong>{finalTestMetrics.r2.toFixed(3)}</strong> · RMSE = <strong>{finalTestMetrics.rmse.toFixed(2)}</strong> · MAE = <strong>{finalTestMetrics.mae.toFixed(2)}</strong>
            {holdoutFingerprint && <> · SHA-256 <code>{holdoutFingerprint.slice(0, 12)}</code></>}
            {finalTestMetrics.mlflow_logged === false && <> · <em>MLflow offline (persisted in DB only)</em></>}
            {finalTestMetrics.mlflow_logged === true && <> · <em>Logged to MLflow holdout_* namespace</em></>}
            {' — '}{finalTestMetrics.note}
          </InfoBanner>
        )}
      </Card>
    </div>
  );
}
