import { useEffect, useRef, useState } from 'react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
  Legend,
  ReferenceLine,
  Cell,
} from 'recharts';
import { AlertTriangle, CheckCircle2, RefreshCw, ExternalLink, FlaskConical, Terminal } from 'lucide-react';
import { Badge, Button, Card, InfoBanner, MetricTile } from '../../components/ui/primitives';
import { api, type MonitoringResponse } from '../../services/apiClient';
import { useAutoMLStore } from '../../stores/useAutoMLStore';

export function MonitoringView({
  embedded = false,
  onTriggerRetrain,
}: {
  embedded?: boolean;
  onTriggerRetrain?: () => void;
}) {
  const { backendConnected, deployments, refreshMonitoring, refreshDeployments } = useAutoMLStore();
  const [selectedDepId, setSelectedDepId] = useState<string>('');
  const [data, setData] = useState<MonitoringResponse | null>(null);
  const [selectedFeature, setSelectedFeature] = useState<string>('');
  const [psiDraft, setPsiDraft] = useState<string>('0.20');
  const [savingCfg, setSavingCfg] = useState(false);
  const [saveMsg, setSaveMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [feedbackDraft, setFeedbackDraft] = useState<Record<string, string>>({});
  const [feedbackMsg, setFeedbackMsg] = useState<string | null>(null);
  const requestIdRef = useRef(0);
  const mcpDriftRef = useRef<string>('');

  // Auto-invoke existing analyze_model_drift MCP tool once per selected deployment to surface concise status
  useEffect(() => {
    if (!backendConnected || !selectedDepId || mcpDriftRef.current === selectedDepId) return;
    mcpDriftRef.current = selectedDepId;
    let cancelled = false;
    api
      .invokeTool('analyze_model_drift', { deployment_id: selectedDepId })
      .then((res) => {
        if (cancelled) return;
        setSaveMsg(`MCP drift check (${res.execution_mode}): ${res.summary}`);
      })
      .catch(() => {
        // Non-blocking
      });
    return () => {
      cancelled = true;
    };
  }, [backendConnected, selectedDepId]);

  const load = async (depId = selectedDepId) => {
    if (!backendConnected) return;
    const reqId = ++requestIdRef.current;
    try {
      const res = await api.getMonitoring(depId);
      if (reqId !== requestIdRef.current) return;
      setData(res);
      setPsiDraft(res.config.psi_threshold.toFixed(2));
      const featNames = res.drift.features.map((f) => f.feature);
      setSelectedFeature((prev) => (prev && featNames.includes(prev) ? prev : featNames[0] || ''));
      setError(null);
    } catch (err) {
      if (reqId !== requestIdRef.current) return;
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  useEffect(() => {
    if (!backendConnected) return;
    setData(null);
    setSelectedFeature('');
    setFeedbackMsg(null);
    refreshDeployments();
    void load(selectedDepId);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [backendConnected, selectedDepId]);

  const handleSubmitFeedback = async (depId: string, requestId: string) => {
    const raw = (feedbackDraft[requestId] || '').trim();
    if (!raw) return;
    const num = Number(raw);
    const val: number | string = Number.isFinite(num) && raw !== '' ? num : raw;
    try {
      await api.recordFeedback(depId, requestId, val);
      setFeedbackMsg(`Recorded ground-truth feedback for ${requestId}.`);
      setFeedbackDraft((p) => ({ ...p, [requestId]: '' }));
      await load(selectedDepId);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleRunCheck = async () => {
    setBusy(true);
    setError(null);
    try {
      await api.runMonitoringCheck(selectedDepId);
      await load(selectedDepId);
      await refreshMonitoring();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleAck = async (id: string) => {
    try {
      await api.ackAlert(id);
      await load(selectedDepId);
      await refreshMonitoring();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleSaveConfig = async (psiVal?: number, freqVal?: string) => {
    if (!data) return;
    const nextPsi = Math.max(0.05, Math.min(1.0, Number(psiVal ?? psiDraft) || 0.2));
    const nextFreq = freqVal ?? data.config.frequency;
    setSavingCfg(true);
    setSaveMsg(null);
    try {
      await api.saveMonitoringConfig({
        deployment_id: selectedDepId || undefined,
        psi_threshold: nextPsi,
        ks_alpha: data.config.ks_alpha,
        frequency: nextFreq,
      });
      await load(selectedDepId);
      setSaveMsg(`Saved (PSI ≥ ${nextPsi.toFixed(2)}, ${nextFreq})`);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSavingCfg(false);
    }
  };

  const handleResolve = async (id: string) => {
    try {
      await api.resolveAlert(id);
      await load(selectedDepId);
      await refreshMonitoring();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const activeDist =
    (selectedFeature && data?.drift.distributions_by_feature?.[selectedFeature]) ||
    data?.drift.distribution_preview ||
    [];

  return (
    <div className={embedded ? 'space-y-4' : 'p-6 space-y-5 max-w-[1440px] mx-auto w-full'}>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className={embedded ? 'text-[16px] font-bold text-[#0F172A]' : 'text-[22px] font-bold text-[#0F172A]'}>
            Model Monitoring &amp; Drift Analysis
          </h2>
          <p className="text-[12.5px] text-[#64748B]">
            Real PSI, SciPy KS-test, and Jensen–Shannon divergence comparing live inference logs against the reference dataset.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {deployments.length > 0 && (
            <select
              value={selectedDepId}
              onChange={(e) => setSelectedDepId(e.target.value)}
              className="px-3 py-1.5 bg-white border border-[#E2E8F0] rounded-[8px] text-[12.5px]"
            >
              <option value="">All deployments</option>
              {deployments.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name} ({d.modelName} v{d.modelVersion})
                </option>
              ))}
            </select>
          )}
          <Button variant="secondary" size="sm" disabled={!backendConnected || busy} onClick={handleRunCheck}>
            <RefreshCw className={`w-3.5 h-3.5 ${busy ? 'animate-spin' : ''}`} /> Run Drift Check
          </Button>
          {onTriggerRetrain && (
            <Button variant="primary" size="sm" onClick={onTriggerRetrain}>
              Start Controlled Retraining
            </Button>
          )}
        </div>
      </div>

      {!backendConnected && <InfoBanner tone="red">Backend unavailable. No mock monitoring metrics displayed.</InfoBanner>}
      {error && <InfoBanner tone="red">{error}</InfoBanner>}
      {saveMsg && <InfoBanner tone="green">{saveMsg}</InfoBanner>}
      {feedbackMsg && <InfoBanner tone="green">{feedbackMsg}</InfoBanner>}
      {data?.config.last_status === 'computed_pending_mlflow_sync' && (
        <InfoBanner tone="amber">
          <strong>MLflow Sync Pending:</strong> Monitoring metrics and alerts are persisted locally, but MLflow sync failed
          {data.config.mlflow_sync_error ? ` (${data.config.mlflow_sync_error})` : ''}. Click <strong>Run Drift Check</strong> to retry sync without duplicating alerts.
        </InfoBanner>
      )}

      {data && (
        <>
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3">
            <MetricTile
              label="Current Version / Lifetime"
              value={`${data.metrics.current_version_predictions ?? 0} / ${data.metrics.lifetime_predictions ?? data.metrics.prediction_volume}`}
              sub={
                data.metrics.window_predictions !== undefined
                  ? `Window: ${data.metrics.window_predictions} preds (${data.metrics.window_requests ?? data.metrics.window_predictions} reqs, max ${data.metrics.window_limit ?? 500})`
                  : `${data.drift.reference_rows.toLocaleString()} ref rows`
              }
            />
            <MetricTile
              label="Success Rate"
              value={data.metrics.success_rate !== null ? `${data.metrics.success_rate}%` : '—'}
              tone={data.metrics.success_rate === 100 ? 'success' : 'default'}
            />
            <MetricTile
              label="Error Rate"
              value={data.metrics.error_rate !== null ? `${data.metrics.error_rate}%` : '—'}
              tone={data.metrics.error_rate && data.metrics.error_rate > 0 ? 'error' : 'default'}
            />
            <MetricTile
              label="P95 Latency"
              value={data.metrics.p95_latency_ms !== null ? `${data.metrics.p95_latency_ms} ms` : '—'}
              sub={
                data.metrics.p50_latency_ms != null && data.metrics.p99_latency_ms != null
                  ? `P50 ${data.metrics.p50_latency_ms} · P99 ${data.metrics.p99_latency_ms} ms`
                  : undefined
              }
            />
            <MetricTile
              label="Max Feature PSI"
              value={data.metrics.max_psi !== null ? data.metrics.max_psi.toFixed(3) : '—'}
              tone={
                data.metrics.max_psi !== null && data.metrics.max_psi >= data.config.psi_threshold && data.drift.current_rows >= 10
                  ? 'error'
                  : 'default'
              }
              sub={`Threshold ${data.config.psi_threshold.toFixed(2)}`}
            />
          </div>

          {data.mlflow && data.mlflow.run_id && (
            <Card className="p-4 border-t-[3px] border-t-[#2563EB] space-y-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <FlaskConical className="w-4 h-4 text-[#2563EB]" />
                  <h4 className="text-[13.5px] font-semibold text-[#0F172A]">
                    Live MLflow Model &amp; Run Lineage
                  </h4>
                  <Badge tone={data.mlflow.connected ? 'green' : 'amber'}>
                    {data.mlflow.connected ? 'MLflow Connected' : 'MLflow Offline'}
                  </Badge>
                </div>
                {data.mlflow.run_url && (
                  <a
                    href={data.mlflow.run_url}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-[7px] bg-blue-50 text-[#2563EB] border border-blue-200 text-[12px] font-medium hover:bg-blue-100"
                  >
                    Open in MLflow <ExternalLink className="w-3 h-3" />
                  </a>
                )}
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-[12px]">
                <div>
                  <span className="text-[#64748B] text-[11px] block">Registered Model</span>
                  <span className="font-mono font-semibold text-[#0F172A]">
                    {data.mlflow.model_name} {data.mlflow.model_version.startsWith('v') ? data.mlflow.model_version : `v${data.mlflow.model_version}`}
                  </span>
                </div>
                <div>
                  <span className="text-[#64748B] text-[11px] block">Experiment / Run ID</span>
                  <span className="font-mono text-[#334155]">
                    Exp {data.mlflow.experiment_id} · {data.mlflow.run_id.slice(0, 10)}
                  </span>
                </div>
                <div>
                  <span className="text-[#64748B] text-[11px] block">MLflow Artifacts</span>
                  <span className="font-mono text-[#334155]">
                    {data.mlflow.artifacts.length > 0 ? data.mlflow.artifacts.join(', ') : '—'}
                  </span>
                </div>
                <div>
                  <span className="text-[#64748B] text-[11px] block">MLflow Training Metrics</span>
                  <span className="font-mono text-[#334155]">
                    {Object.keys(data.mlflow.training_metrics).length > 0
                      ? `R² ${(data.mlflow.training_metrics.best_cv_r2 ?? data.mlflow.training_metrics.cv_r2_mean ?? 0).toFixed(3)} · RMSE ${(data.mlflow.training_metrics.best_rmse ?? data.mlflow.training_metrics.rmse ?? 0).toFixed(2)}`
                      : 'None on parent run'}
                  </span>
                </div>
              </div>
            </Card>
          )}

          {data.category_monitoring && (
            <Card className="p-4 space-y-3 border-t-[3px] border-t-emerald-600">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h4 className="text-[13.5px] font-semibold text-[#0F172A] capitalize">
                  Category Monitoring · {data.category_monitoring.category.replace('_', ' ')}
                </h4>
                <Badge tone={data.category_monitoring.status === 'computed' ? 'green' : 'slate'}>
                  {data.category_monitoring.status} ({data.category_monitoring.sample_size} rows)
                </Badge>
              </div>
              {Object.keys(data.category_monitoring.metrics || {}).length === 0 ? (
                <p className="text-[12px] text-[#64748B]">
                  {String(data.category_monitoring.message || 'No live category-specific predictions logged yet.')}
                </p>
              ) : (
                <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2.5">
                  {Object.entries(data.category_monitoring.metrics).map(([k, v]) => (
                    <MetricTile
                      key={k}
                      label={k.replace(/_/g, ' ')}
                      value={typeof v === 'number' ? (Number.isInteger(v) ? String(v) : v.toFixed(4)) : '—'}
                    />
                  ))}
                </div>
              )}
              {Array.isArray(data.category_monitoring.top_items) && data.category_monitoring.top_items.length > 0 && (
                <div className="text-[12px]">
                  <span className="text-[#64748B] font-semibold mr-2">Top Recommended Items:</span>
                  {(data.category_monitoring.top_items as Array<[string, number]>).map(([item, cnt]) => (
                    <span key={item} className="inline-block mr-1.5 mb-1 px-2 py-0.5 bg-slate-100 rounded font-mono text-[11px]">
                      {item} ({cnt})
                    </span>
                  ))}
                </div>
              )}
              {Array.isArray(data.category_monitoring.latest_forecast) && data.category_monitoring.latest_forecast.length > 0 && (
                <div className="text-[12px] font-mono text-[#334155]">
                  Latest Forecast: [{(data.category_monitoring.latest_forecast as number[]).join(', ')}]
                </div>
              )}
            </Card>
          )}

          {data.drift.sample_warning && (
            <InfoBanner tone="amber">
              <strong>Low Sample Warning:</strong> {data.drift.sample_warning}
            </InfoBanner>
          )}

          {data.drift.status === 'insufficient_data' ? (
            <Card className="p-8 text-center text-[13px] text-[#64748B]">
              {data.drift.message || 'Collect live predictions to compute drift metrics.'}
            </Card>
          ) : (
            <>
              <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
                <Card className="xl:col-span-6 p-5 space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h4 className="text-[13.5px] font-semibold text-[#0F172A]">Feature Drift Scores (PSI vs Threshold)</h4>
                    <div className="flex items-center gap-1.5 text-[11.5px]">
                      <span className="text-[#64748B]">Threshold:</span>
                      <input
                        type="number"
                        step={0.05}
                        min={0.05}
                        max={1.0}
                        value={psiDraft}
                        onChange={(e) => setPsiDraft(e.target.value)}
                        className="w-16 px-2 py-1 border border-[#E2E8F0] rounded-[6px] font-mono text-[12px]"
                      />
                      <Button variant="secondary" size="xs" disabled={savingCfg} onClick={() => handleSaveConfig()}>
                        Save
                      </Button>
                    </div>
                  </div>
                  <div className="h-[240px]">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={data.drift.features} layout="vertical" margin={{ left: 10, right: 20 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                        <XAxis type="number" tick={{ fontSize: 11 }} />
                        <YAxis type="category" dataKey="feature" tick={{ fontSize: 11, fontFamily: 'monospace' }} width={115} />
                        <Tooltip contentStyle={{ fontSize: 11 }} />
                        <ReferenceLine x={data.config.psi_threshold} stroke="#DC2626" strokeDasharray="4 4" />
                        <Bar dataKey="psi" name="PSI" radius={[0, 4, 4, 0]}>
                          {data.drift.features.map((f, idx) => (
                            <Cell
                              key={idx}
                              fill={
                                f.status === 'Drift Detected'
                                  ? '#DC2626'
                                  : f.status === 'Watch'
                                    ? '#D97706'
                                    : f.status === 'Low Sample'
                                      ? '#94A3B8'
                                      : '#2563EB'
                              }
                            />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </Card>

                <Card className="xl:col-span-6 p-5 space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h4 className="text-[13.5px] font-semibold text-[#0F172A]">Reference vs Live Distribution</h4>
                    <select
                      value={selectedFeature}
                      onChange={(e) => setSelectedFeature(e.target.value)}
                      className="px-2.5 py-1 bg-white border border-[#E2E8F0] rounded-[7px] font-mono text-[12px]"
                    >
                      {data.drift.features.map((f) => (
                        <option key={f.feature} value={f.feature}>
                          {f.feature} ({f.type})
                        </option>
                      ))}
                    </select>
                  </div>
                  <div className="h-[240px]">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={activeDist}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                        <XAxis dataKey="bucket" tick={{ fontSize: 10 }} />
                        <YAxis unit="%" tick={{ fontSize: 10 }} width={38} />
                        <Tooltip contentStyle={{ fontSize: 11 }} />
                        <Legend wrapperStyle={{ fontSize: 11 }} />
                        <Bar dataKey="ref" name="Reference %" fill="#94A3B8" radius={[3, 3, 0, 0]} />
                        <Bar dataKey="current" name="Live %" fill="#2563EB" radius={[3, 3, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </Card>
              </div>

              {/* Statistical Breakdown Table */}
              <Card className="overflow-hidden">
                <div className="px-5 py-3 border-b border-[#E2E8F0] flex items-center justify-between">
                  <h4 className="text-[13.5px] font-semibold text-[#0F172A]">Statistical Drift Breakdown</h4>
                  <span className="text-[11.5px] text-[#64748B]">
                    {data.drift.current_rows} live rows vs {data.drift.reference_rows} reference rows
                  </span>
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-left border-collapse text-[12.5px]">
                    <thead>
                      <tr className="bg-slate-50 border-b border-[#E2E8F0] text-[11px] uppercase tracking-wider text-slate-500 font-semibold">
                        <th className="px-4 py-2.5">Feature</th>
                        <th className="px-3 py-2.5">Type</th>
                        <th className="px-3 py-2.5 text-right">PSI</th>
                        <th className="px-3 py-2.5 text-right">KS Stat</th>
                        <th className="px-3 py-2.5 text-right">KS p-val</th>
                        <th className="px-3 py-2.5 text-right">JS Div</th>
                        <th className="px-3 py-2.5 text-right">Ref Miss %</th>
                        <th className="px-3 py-2.5 text-right">Live Miss %</th>
                        <th className="px-3 py-2.5 text-right">Sample N</th>
                        <th className="px-4 py-2.5">Status</th>
                      </tr>
                    </thead>
                    <tbody>
                      {data.drift.features.map((f) => (
                        <tr
                          key={f.feature}
                          onClick={() => setSelectedFeature(f.feature)}
                          className="border-b last:border-b-0 border-slate-100 hover:bg-slate-50 cursor-pointer"
                        >
                          <td className="px-4 py-2.5 font-mono font-semibold text-[#0F172A]">{f.feature}</td>
                          <td className="px-3 py-2.5 text-[#64748B] capitalize">{f.type}</td>
                          <td className="px-3 py-2.5 text-right font-mono font-semibold tabular-nums">{f.psi.toFixed(3)}</td>
                          <td className="px-3 py-2.5 text-right font-mono tabular-nums">{f.ks !== null ? f.ks.toFixed(3) : '—'}</td>
                          <td className="px-3 py-2.5 text-right font-mono tabular-nums">{f.ks_p_value !== null ? f.ks_p_value.toFixed(4) : '—'}</td>
                          <td className="px-3 py-2.5 text-right font-mono tabular-nums">{f.js.toFixed(3)}</td>
                          <td className="px-3 py-2.5 text-right font-mono tabular-nums">{f.ref_missing_pct.toFixed(1)}%</td>
                          <td className="px-3 py-2.5 text-right font-mono tabular-nums">{f.cur_missing_pct.toFixed(1)}%</td>
                          <td className="px-3 py-2.5 text-right font-mono tabular-nums">{f.sample_size}</td>
                          <td className="px-4 py-2.5">
                            <Badge
                              tone={
                                f.status === 'Drift Detected'
                                  ? 'red'
                                  : f.status === 'Watch'
                                    ? 'amber'
                                    : f.status === 'Low Sample'
                                      ? 'slate'
                                      : 'green'
                              }
                            >
                              {f.status}
                            </Badge>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Card>
            </>
          )}

          <Card className="overflow-hidden">
            <div className="px-5 py-3 border-b border-[#E2E8F0] flex items-center justify-between">
              <h4 className="text-[13.5px] font-semibold text-[#0F172A]">Persisted Drift Alerts ({data.alerts.length})</h4>
              <select
                value={data.config.frequency}
                onChange={(e) => handleSaveConfig(data.config.psi_threshold, e.target.value)}
                className="px-2.5 py-1 border border-[#E2E8F0] rounded-[7px] text-[12px] bg-white"
              >
                <option>Manual</option>
                <option>Hourly</option>
                <option>Daily</option>
                <option>Weekly</option>
              </select>
            </div>
            {data.alerts.length === 0 ? (
              <div className="p-6 text-center text-[12.5px] text-[#64748B]">No drift alerts triggered.</div>
            ) : (
              <div className="divide-y divide-slate-100">
                {data.alerts.map((a) => (
                  <div key={a.id} className="px-5 py-3 flex flex-wrap items-center justify-between gap-2 text-[12.5px]">
                    <div className="flex items-start gap-2.5 min-w-0">
                      <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-[#D97706]" />
                      <div className="min-w-0">
                        <div className="flex items-center gap-1.5 flex-wrap">
                          <span className="font-semibold text-[#0F172A]">{a.metric}</span>
                          {a.feature && <code className="text-[11px] bg-slate-100 px-1.5 rounded font-mono">{a.feature}</code>}
                          <Badge tone={a.severity === 'High' ? 'red' : 'amber'}>{a.severity}</Badge>
                          <span className="text-[11px] text-slate-400">{a.detectedAt}</span>
                        </div>
                        <p className="text-[12px] text-[#64748B] mt-0.5">{a.message}</p>
                      </div>
                    </div>
                    {a.status === 'Open' ? (
                      <div className="flex gap-1.5">
                        <Button variant="secondary" size="xs" onClick={() => handleAck(a.id)}>
                          <CheckCircle2 className="w-3 h-3" /> Acknowledge
                        </Button>
                        <Button variant="outline" size="xs" onClick={() => handleResolve(a.id)}>
                          Resolve
                        </Button>
                      </div>
                    ) : (
                      <Badge tone="green">{a.status}</Badge>
                    )}
                  </div>
                ))}
              </div>
            )}
          </Card>

          {/* Recent Live Inference Request Logs */}
          {data.recent_requests && data.recent_requests.length > 0 && (
            <Card className="overflow-hidden">
              <div className="px-5 py-3 border-b border-[#E2E8F0] flex items-center justify-between">
                <h4 className="text-[13.5px] font-semibold text-[#0F172A]">
                  Recent Live Inference Requests ({data.recent_requests.length})
                </h4>
                <span className="text-[11.5px] text-[#64748B]">Source: live deployment endpoint logs</span>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-[12px]">
                  <thead>
                    <tr className="bg-slate-50 border-b border-[#E2E8F0] text-[10.5px] uppercase text-slate-500 font-semibold">
                      <th className="px-4 py-2">Timestamp</th>
                      <th className="px-3 py-2">Input Features</th>
                      <th className="px-3 py-2 text-right">Prediction</th>
                      <th className="px-3 py-2 text-right">Latency</th>
                      <th className="px-3 py-2">Ground Truth</th>
                      <th className="px-4 py-2">Status</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.recent_requests.map((r) => (
                      <tr key={r.id} className="border-b last:border-b-0 border-slate-100">
                        <td className="px-4 py-2 font-mono text-[11px] text-[#64748B] whitespace-nowrap">{r.created_at}</td>
                        <td className="px-3 py-2 font-mono text-[11px] text-[#334155] max-w-[300px] truncate">
                          {JSON.stringify(r.input)}
                        </td>
                        <td className="px-3 py-2 text-right font-mono font-semibold text-[#2563EB]">
                          {typeof r.prediction === 'number' ? r.prediction.toFixed(2) : r.prediction ? JSON.stringify(r.prediction) : '—'}
                        </td>
                        <td className="px-3 py-2 text-right font-mono text-[#64748B]">{r.latency_ms.toFixed(2)} ms</td>
                        <td className="px-3 py-2">
                          {r.success ? (
                            <div className="flex items-center gap-1">
                              <input
                                value={feedbackDraft[r.id] || ''}
                                onChange={(e) => setFeedbackDraft((p) => ({ ...p, [r.id]: e.target.value }))}
                                placeholder="actual"
                                className="w-20 px-1.5 py-0.5 border border-slate-200 rounded text-[11px] font-mono"
                              />
                              <Button variant="secondary" size="xs" disabled={!feedbackDraft[r.id]?.trim()} onClick={() => handleSubmitFeedback(r.deployment_id, r.id)}>
                                Save
                              </Button>
                            </div>
                          ) : '—'}
                        </td>
                        <td className="px-4 py-2">
                          <Badge tone={r.success ? 'green' : 'red'}>{r.success ? '200 OK' : 'Error'}</Badge>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>
          )}

          {/* Execution Logs linked to MLflow */}
          {data.mlflow && data.mlflow.execution_logs && data.mlflow.execution_logs.length > 0 && (
            <Card className="overflow-hidden">
              <div className="px-5 py-3 border-b border-[#E2E8F0] flex items-center justify-between">
                <h4 className="text-[13.5px] font-semibold text-[#0F172A] flex items-center gap-2">
                  <Terminal className="w-4 h-4 text-[#2563EB]" /> Run Execution Logs (synced to MLflow <code>logs/</code>)
                </h4>
              </div>
              <div className="bg-slate-950 text-emerald-300 font-mono text-[11.5px] p-4 max-h-[220px] overflow-y-auto space-y-1">
                {data.mlflow.execution_logs.map((line, i) => (
                  <div key={i}>{line}</div>
                ))}
              </div>
            </Card>
          )}
        </>
      )}
    </div>
  );
}
