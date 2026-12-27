import { useState } from 'react';
import {
  BarChart,
  Bar,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from 'recharts';
import { PackageCheck, Sparkles, Trophy, AlertTriangle, FlaskConical } from 'lucide-react';
import { Badge, Button, Card, InfoBanner, MetricTile } from '../../components/ui/primitives';
import { api } from '../../services/apiClient';
import { useAutoMLStore } from '../../stores/useAutoMLStore';

type AnyModel = Record<string, unknown>;

export function CategoryEvaluationPanel({
  category,
  data,
  onRegistered,
}: {
  category: 'clustering' | 'anomaly_detection' | 'forecasting' | 'recommendation';
  data: Record<string, unknown>;
  onRegistered?: () => void;
}) {
  const { selectedTable, refreshModels, refreshChampionState, championModelId, championFinalized, holdoutConsumed, finalTestEvaluated, finalTestMetrics } = useAutoMLStore();
  const models = (Array.isArray(data.models) ? data.models : []) as AnyModel[];
  const [selectedIdx, setSelectedIdx] = useState(0);
  const [regBusy, setRegBusy] = useState(false);
  const [regMsg, setRegMsg] = useState<{ ok: boolean; msg: string } | null>(null);
  const supportsChampionHoldout = category === 'forecasting' || category === 'recommendation';

  if (models.length === 0) {
    return (
      <Card className="p-8 text-center text-[13px] text-[#64748B]">
        No {category.replace('_', ' ')} models returned from this run.
      </Card>
    );
  }

  const safeIdx = Math.min(selectedIdx, models.length - 1);
  const selected = models[safeIdx];
  const metrics = (selected.metrics && typeof selected.metrics === 'object' ? selected.metrics : {}) as Record<string, number | null>;
  const optunaTrials = (Array.isArray(selected.optunaTrials) ? selected.optunaTrials : []) as Array<{
    number: number;
    params: Record<string, unknown>;
    score: number;
    metric: string;
  }>;
  const bestParams = (selected.hyperparameters && typeof selected.hyperparameters === 'object'
    ? selected.hyperparameters
    : {}) as Record<string, unknown>;
  const jobId = String(data.job_id || '');
  const runId = String(selected.runId || '');
  const pyfuncStatus = String(selected.pyfuncStatus || (selected.pyfuncUri ? 'logged' : 'not_logged'));
  const isTransductive = pyfuncStatus === 'not_applicable_transductive';
  const canRegister = Boolean(jobId && runId && selected.pyfuncUri && !isTransductive);

  const handleRegister = async (alias: 'Candidate' | 'Champion') => {
    if (!canRegister) return;
    setRegBusy(true);
    setRegMsg(null);
    const modelName = `${(selectedTable || category).replace(/[^A-Za-z0-9_-]/g, '_')}_${category}_${String(selected.algorithmId || 'm')}`;
    try {
      const res = await api.registerModel({
        training_job_id: jobId,
        run_id: runId,
        model_name: modelName,
        alias,
      });
      await refreshModels();
      setRegMsg({ ok: true, msg: `Registered ${res.name} ${res.version} in MLflow (${res.alias}).` });
      onRegistered?.();
    } catch (err) {
      setRegMsg({ ok: false, msg: err instanceof Error ? err.message : String(err) });
    } finally {
      setRegBusy(false);
    }
  };

  const handleChampionAction = async (action: 'select' | 'finalize' | 'evaluate') => {
    if (!jobId) return;
    setRegBusy(true);
    setRegMsg(null);
    try {
      if (action === 'select') {
        if (!runId) return;
        await api.selectChampion({
          training_job_id: jobId,
          model_run_id: runId,
          model_name: String(selected.name || selected.algorithmId),
          priority: 'balanced',
        });
        await refreshChampionState(jobId);
        setRegMsg({ ok: true, msg: `Selected champion: ${String(selected.name || selected.algorithmId)}.` });
      } else if (action === 'finalize') {
        const state = await api.getChampionState(jobId);
        const championRunId = state.champion?.model_run_id;
        if (!championRunId) {
          throw new Error('No persisted champion found for this job. Select a champion first.');
        }
        await api.finalizeChampion({ training_job_id: jobId, model_run_id: championRunId });
        await refreshChampionState(jobId);
        setRegMsg({ ok: true, msg: `Finalized champion: ${state.champion?.model_name || championRunId}.` });
      } else {
        const state = await api.getChampionState(jobId);
        const championRunId = state.champion?.model_run_id;
        if (!championRunId) {
          throw new Error('No persisted champion found for this job. Select and finalize a champion first.');
        }
        const res = await api.evaluateHoldout(jobId, championRunId);
        await refreshChampionState(jobId);
        const summary = Object.entries(res)
          .filter(([k, v]) => typeof v === 'number' && Number.isFinite(v) && k !== 'n_rows')
          .slice(0, 4)
          .map(([k, v]) => `${k}=${Number(v).toFixed(4)}`)
          .join(', ');
        setRegMsg({ ok: true, msg: `Holdout evaluation complete (n=${res.n_rows ?? '?'}): ${summary}.` });
      }
    } catch (err) {
      setRegMsg({ ok: false, msg: err instanceof Error ? err.message : String(err) });
    } finally {
      setRegBusy(false);
    }
  };

  const clusterDistData =
    category === 'clustering' && selected.cluster_distribution && typeof selected.cluster_distribution === 'object'
      ? Object.entries(selected.cluster_distribution as Record<string, number>).map(([k, v]) => ({
          cluster: k === '-1' ? 'Noise (-1)' : `Cluster ${k}`,
          count: Number(v),
        }))
      : [];

  const forecastData =
    category === 'forecasting' && Array.isArray(selected.forecast)
      ? (selected.forecast as number[]).map((val, i) => ({ step: `t+${i + 1}`, value: Number(val) }))
      : [];

  const sampleRecs =
    category === 'recommendation' && Array.isArray(selected.sample_recommendations)
      ? (selected.sample_recommendations as Array<{ user: string; items: Array<{ item: string; score: number }> }>)
      : [];

  const fmt = (v: unknown, digits = 4) =>
    typeof v === 'number' && Number.isFinite(v) ? v.toFixed(digits) : '—';

  return (
    <div className="space-y-4">
      <Card className="p-4 flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex items-center gap-2 flex-wrap">
            <h2 className="text-[16px] font-semibold text-[#0F172A] capitalize">
              {category.replace('_', ' ')} Evaluation &amp; Registry
            </h2>
            <Badge tone="green">LIVE · {String(data.engine || 'scikit-learn')}</Badge>
            {Boolean(data.optimization_metric) && (
              <Badge tone="blue">Metric: {String(data.optimization_metric)}</Badge>
            )}
          </div>
          <p className="text-[12px] text-[#64748B] mt-0.5 font-mono">
            Job: {jobId || '—'} · Snapshot: {String(data.dataset_snapshot_id || '—')} · MLflow Exp: {String(data.experiment_id || '—')} · Duration: {String(data.duration_ms || 0)} ms
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {supportsChampionHoldout && !selected.isBaseline && (
            <>
              <Button variant="secondary" size="sm" disabled={regBusy || championFinalized || holdoutConsumed} onClick={() => handleChampionAction('select')}>
                1. Select Champion
              </Button>
              <Button variant="secondary" size="sm" disabled={regBusy || !championModelId || championFinalized || holdoutConsumed} onClick={() => handleChampionAction('finalize')}>
                2. Finalize
              </Button>
              <Button variant="secondary" size="sm" disabled={regBusy || !championFinalized} onClick={() => handleChampionAction('evaluate')}>
                3. {holdoutConsumed ? 'View Holdout' : 'Evaluate Holdout'}
              </Button>
            </>
          )}
          <Button variant="secondary" size="sm" disabled={!canRegister || regBusy} onClick={() => handleRegister('Candidate')}>
            <PackageCheck className="w-3.5 h-3.5" /> Register Candidate
          </Button>
          <Button variant="primary" size="sm" disabled={!canRegister || regBusy} onClick={() => handleRegister('Champion')}>
            <Trophy className="w-3.5 h-3.5" /> Register as Champion
          </Button>
        </div>
      </Card>

      {regMsg && <InfoBanner tone={regMsg.ok ? 'green' : 'red'}>{regMsg.msg}</InfoBanner>}
      {supportsChampionHoldout && finalTestEvaluated && finalTestMetrics && (
        <InfoBanner tone="green">
          <strong>Final Locked Holdout Results:</strong>{' '}
          {Object.entries(finalTestMetrics)
            .filter(([k, v]) => typeof v === 'number' && Number.isFinite(v) && k !== 'n_rows')
            .slice(0, 6)
            .map(([k, v]) => `${k}=${Number(v).toFixed(4)}`)
            .join(' · ')}
        </InfoBanner>
      )}
      {isTransductive && (
        <InfoBanner tone="amber">
          <span className="inline-flex items-center gap-1.5">
            <AlertTriangle className="w-3.5 h-3.5" />
            <strong>{String(selected.name)}</strong> is transductive (no out-of-sample <code>predict()</code>), so MLflow PyFunc packaging &amp; serving are honestly disabled.
          </span>
        </InfoBanner>
      )}
      {category === 'anomaly_detection' && Boolean(data.optimization_objective_note) && (
        <InfoBanner tone="blue">{String(data.optimization_objective_note)}</InfoBanner>
      )}

      {/* Ranked Leaderboard Table */}
      <Card className="overflow-hidden">
        <div className="px-4 py-2.5 border-b border-[#E2E8F0] flex items-center justify-between">
          <h3 className="text-[13px] font-semibold text-[#0F172A]">Ranked Candidates ({models.length})</h3>
          <span className="text-[11.5px] text-[#64748B]">Click a row to inspect metrics, Optuna trials &amp; register in MLflow</span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-[12px]">
            <thead>
              <tr className="bg-slate-50 border-b text-[10.5px] uppercase text-slate-500 font-semibold">
                <th className="px-3.5 py-2">Algorithm</th>
                <th className="px-3 py-2">MLflow PyFunc</th>
                {category === 'clustering' && (
                  <>
                    <th className="px-3 py-2 text-right">Clusters</th>
                    <th className="px-3 py-2 text-right">Silhouette</th>
                    <th className="px-3 py-2 text-right">Davies-Bouldin</th>
                    <th className="px-3 py-2 text-right">Calinski-Harabasz</th>
                    <th className="px-3 py-2 text-right">Noise %</th>
                  </>
                )}
                {category === 'anomaly_detection' && (
                  <>
                    <th className="px-3 py-2 text-right">Anomalies</th>
                    <th className="px-3 py-2 text-right">Rate %</th>
                    <th className="px-3 py-2 text-right">Score P95</th>
                    <th className="px-3 py-2 text-right">Objective ({String(selected.optimization_metric || '')})</th>
                    {Boolean(data.labeled_evaluation) && (
                      <>
                        <th className="px-3 py-2 text-right">F1</th>
                        <th className="px-3 py-2 text-right">PR-AUC</th>
                      </>
                    )}
                  </>
                )}
                {category === 'forecasting' && (
                  <>
                    <th className="px-3 py-2 text-right">CV RMSE</th>
                    <th className="px-3 py-2 text-right">CV MAE</th>
                    <th className="px-3 py-2 text-right">CV SMAPE %</th>
                    <th className="px-3 py-2 text-right">CV RMSE Std</th>
                    <th className="px-3 py-2 text-right">Holdout</th>
                  </>
                )}
                {category === 'recommendation' && (
                  <>
                    <th className="px-3 py-2 text-right">NDCG@K</th>
                    <th className="px-3 py-2 text-right">Recall@K</th>
                    <th className="px-3 py-2 text-right">Precision@K</th>
                    <th className="px-3 py-2 text-right">HitRate@K</th>
                    <th className="px-3 py-2 text-right">MAP@K</th>
                    <th className="px-3 py-2 text-right">Coverage</th>
                  </>
                )}
                <th className="px-3 py-2 text-right">Optuna Trials</th>
              </tr>
            </thead>
            <tbody>
              {models.map((m, idx) => {
                const mm = (m.metrics && typeof m.metrics === 'object' ? m.metrics : {}) as Record<string, number | null>;
                const trials = Array.isArray(m.optunaTrials) ? m.optunaTrials.length : 0;
                const status = String(m.pyfuncStatus || (m.pyfuncUri ? 'logged' : 'not_logged'));
                return (
                  <tr
                    key={String(m.algorithmId || idx)}
                    onClick={() => setSelectedIdx(idx)}
                    className={`border-b last:border-b-0 border-slate-100 cursor-pointer ${
                      idx === safeIdx ? 'bg-blue-50/70' : 'hover:bg-slate-50'
                    }`}
                  >
                    <td className="px-3.5 py-2.5 font-semibold text-[#0F172A]">
                      {String(m.name || m.algorithmId)}
                      {Boolean(m.isBaseline) && <span className="ml-1.5"><Badge tone="slate">Baseline</Badge></span>}
                    </td>
                    <td className="px-3 py-2.5">
                      <Badge tone={status === 'logged' ? 'green' : status === 'not_applicable_transductive' ? 'amber' : 'slate'}>
                        {status === 'logged' ? 'Packaged' : status === 'not_applicable_transductive' ? 'Transductive' : 'Not Logged'}
                      </Badge>
                    </td>
                    {category === 'clustering' && (
                      <>
                        <td className="px-3 py-2.5 text-right font-mono">{String(m.clusters_found ?? '—')}</td>
                        <td className="px-3 py-2.5 text-right font-mono font-bold text-[#2563EB]">{fmt(m.silhouette)}</td>
                        <td className="px-3 py-2.5 text-right font-mono">{fmt(m.davies_bouldin)}</td>
                        <td className="px-3 py-2.5 text-right font-mono">{fmt(m.calinski_harabasz, 2)}</td>
                        <td className="px-3 py-2.5 text-right font-mono">{fmt(m.noise_pct, 2)}%</td>
                      </>
                    )}
                    {category === 'anomaly_detection' && (
                      <>
                        <td className="px-3 py-2.5 text-right font-mono font-bold text-[#DC2626]">{String(m.anomalies_detected ?? '—')}</td>
                        <td className="px-3 py-2.5 text-right font-mono">{fmt(m.anomaly_rate_pct, 2)}%</td>
                        <td className="px-3 py-2.5 text-right font-mono">{fmt(m.score_p95)}</td>
                        <td className="px-3 py-2.5 text-right font-mono font-bold text-[#2563EB]">{fmt(m.objective_score)}</td>
                        {Boolean(data.labeled_evaluation) && (
                          <>
                            <td className="px-3 py-2.5 text-right font-mono">{fmt(mm.f1)}</td>
                            <td className="px-3 py-2.5 text-right font-mono">{fmt(mm.pr_auc)}</td>
                          </>
                        )}
                      </>
                    )}
                    {category === 'forecasting' && (
                      <>
                        <td className="px-3 py-2.5 text-right font-mono font-bold text-[#2563EB]">{fmt(mm.cv_rmse_mean)}</td>
                        <td className="px-3 py-2.5 text-right font-mono">{fmt(mm.cv_mae_mean)}</td>
                        <td className="px-3 py-2.5 text-right font-mono">{fmt(mm.cv_smape_mean, 2)}</td>
                        <td className="px-3 py-2.5 text-right font-mono">{fmt(mm.cv_rmse_std)}</td>
                        <td className="px-3 py-2.5 text-right"><Badge tone={holdoutConsumed ? 'green' : 'slate'}>{holdoutConsumed ? 'Evaluated' : 'Locked'}</Badge></td>
                      </>
                    )}
                    {category === 'recommendation' && (
                      <>
                        <td className="px-3 py-2.5 text-right font-mono font-bold text-[#2563EB]">{fmt(mm.ndcg_at_k)}</td>
                        <td className="px-3 py-2.5 text-right font-mono">{fmt(mm.recall_at_k)}</td>
                        <td className="px-3 py-2.5 text-right font-mono">{fmt(mm.precision_at_k)}</td>
                        <td className="px-3 py-2.5 text-right font-mono">{fmt(mm.hit_rate_at_k)}</td>
                        <td className="px-3 py-2.5 text-right font-mono">{fmt(mm.map_at_k)}</td>
                        <td className="px-3 py-2.5 text-right font-mono">{fmt(mm.catalog_coverage)}</td>
                      </>
                    )}
                    <td className="px-3 py-2.5 text-right font-mono">{trials}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Card>

      {/* Selected Candidate Details + Category Chart */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <Card className="lg:col-span-6 p-4 space-y-3">
          <h4 className="text-[13px] font-semibold text-[#0F172A] flex items-center gap-1.5">
            <FlaskConical className="w-4 h-4 text-[#2563EB]" />
            {category === 'clustering' && 'Cluster Size Distribution'}
            {category === 'anomaly_detection' && 'Anomaly Scoring Summary'}
            {category === 'forecasting' && 'Multi-Step Recursive Forecast'}
            {category === 'recommendation' && 'Sample Top-K User Recommendations'}
          </h4>

          {category === 'clustering' && clusterDistData.length > 0 && (
            <div className="h-[220px]">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={clusterDistData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                  <XAxis dataKey="cluster" tick={{ fontSize: 11 }} />
                  <YAxis tick={{ fontSize: 11 }} width={36} />
                  <Tooltip contentStyle={{ fontSize: 11 }} />
                  <Bar dataKey="count" fill="#2563EB" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}

          {category === 'anomaly_detection' && (
            <div className="grid grid-cols-2 gap-2.5">
              <MetricTile label="Anomalies Detected" value={String(selected.anomalies_detected ?? '—')} tone="error" />
              <MetricTile label="Anomaly Rate" value={`${fmt(selected.anomaly_rate_pct, 2)}%`} />
              <MetricTile label="Mean Anomaly Score" value={fmt(selected.score_mean)} />
              <MetricTile label="P95 Anomaly Score" value={fmt(selected.score_p95)} />
              {metrics.f1 !== undefined && <MetricTile label="Labeled F1" value={fmt(metrics.f1)} tone="accent" />}
              {metrics.pr_auc !== undefined && <MetricTile label="Labeled PR-AUC" value={fmt(metrics.pr_auc)} tone="accent" />}
            </div>
          )}

          {category === 'forecasting' && forecastData.length > 0 && (
            <div className="h-[220px]">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={forecastData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                  <XAxis dataKey="step" tick={{ fontSize: 11 }} />
                  <YAxis tick={{ fontSize: 11 }} width={46} domain={['auto', 'auto']} />
                  <Tooltip contentStyle={{ fontSize: 11 }} />
                  <Line type="monotone" dataKey="value" name="Forecast" stroke="#2563EB" strokeWidth={2.5} dot={{ r: 4 }} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}

          {category === 'recommendation' && (
            <div className="space-y-2 max-h-[240px] overflow-y-auto text-[12px]">
              <div className="text-[11px] text-[#64748B]">
                Cold-start policy: <code>{String(selected.cold_start_policy || 'popularity_fallback')}</code>
              </div>
              {sampleRecs.map((sr) => (
                <div key={sr.user} className="p-2.5 bg-slate-50 border border-slate-200 rounded-[7px]">
                  <div className="font-mono font-semibold text-[#0F172A] mb-1">User: {sr.user}</div>
                  <div className="flex flex-wrap gap-1.5">
                    {sr.items.map((it) => (
                      <span key={it.item} className="px-2 py-0.5 bg-white border border-slate-200 rounded font-mono text-[11px]">
                        {it.item} <span className="text-slate-400">({it.score.toFixed(2)})</span>
                      </span>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          )}
        </Card>

        {/* Optuna Trials & Best Hyperparameters */}
        <Card className="lg:col-span-6 p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h4 className="text-[13px] font-semibold text-[#0F172A] flex items-center gap-1.5">
              <Sparkles className="w-4 h-4 text-[#2563EB]" /> Optuna Tuning &amp; Best Parameters
            </h4>
            <Badge tone={optunaTrials.length > 0 ? 'green' : 'slate'}>
              {optunaTrials.length > 0 ? `${optunaTrials.length} trials` : 'Optuna off / default'}
            </Badge>
          </div>
          <pre className="bg-slate-950 text-blue-100 p-2.5 rounded-[7px] font-mono text-[11px] overflow-x-auto">
            {Object.keys(bestParams).length > 0 ? JSON.stringify(bestParams, null, 2) : '// Default estimator parameters'}
          </pre>
          {optunaTrials.length > 0 && (
            <div className="max-h-[170px] overflow-y-auto border border-[#E2E8F0] rounded-[7px]">
              <table className="w-full text-left border-collapse text-[11.5px]">
                <thead>
                  <tr className="bg-slate-50 border-b text-[10px] uppercase text-slate-500 font-semibold sticky top-0">
                    <th className="px-2.5 py-1.5">Trial</th>
                    <th className="px-2.5 py-1.5">Metric</th>
                    <th className="px-2.5 py-1.5 text-right">Score</th>
                    <th className="px-2.5 py-1.5">Params</th>
                  </tr>
                </thead>
                <tbody>
                  {optunaTrials.map((t) => (
                    <tr key={t.number} className="border-b last:border-b-0 border-slate-100">
                      <td className="px-2.5 py-1 font-mono">#{t.number}</td>
                      <td className="px-2.5 py-1 font-mono text-slate-600">{t.metric}</td>
                      <td className="px-2.5 py-1 text-right font-mono font-semibold text-[#2563EB]">{fmt(t.score)}</td>
                      <td className="px-2.5 py-1 font-mono text-[10.5px] text-slate-600 truncate max-w-[220px]">
                        {JSON.stringify(t.params)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Card>
      </div>
    </div>
  );
}
