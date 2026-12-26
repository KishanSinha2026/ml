import { useEffect, useState } from 'react';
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
} from 'recharts';
import { AlertTriangle, CheckCircle2, RefreshCw } from 'lucide-react';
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
  const { backendConnected, refreshMonitoring } = useAutoMLStore();
  const [data, setData] = useState<MonitoringResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const load = async () => {
    if (!backendConnected) return;
    try {
      const res = await api.getMonitoring();
      setData(res);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  useEffect(() => {
    load();
  }, [backendConnected]);

  const handleRunCheck = async () => {
    setBusy(true);
    try {
      await api.runMonitoringCheck();
      await load();
      await refreshMonitoring();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleAck = async (id: string) => {
    await api.ackAlert(id);
    await load();
    await refreshMonitoring();
  };

  const handleConfigChange = async (psi: number, freq: string) => {
    await api.saveMonitoringConfig({ psi_threshold: psi, ks_alpha: 0.05, frequency: freq });
    await load();
  };

  return (
    <div className={embedded ? 'space-y-4' : 'p-5 space-y-4 max-w-[1440px] mx-auto'}>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className={embedded ? 'text-[15px] font-semibold' : 'text-[18px] font-semibold'}>
            Model Monitoring & Drift Analysis (Real Inference Logs)
          </h2>
          <p className="text-[12.5px] text-[#64748B]">
            Real PSI, SciPy KS-test, and Jensen–Shannon divergence comparing live inference requests against the reference dataset.
          </p>
        </div>
        <div className="flex items-center gap-2">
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

      {data && (
        <>
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2.5">
            <MetricTile
              label="Prediction Volume"
              value={data.metrics.prediction_volume}
              sub="Live logged requests"
            />
            <MetricTile
              label="Success Rate"
              value={data.metrics.success_rate !== null ? `${data.metrics.success_rate}%` : '—'}
              tone={data.metrics.success_rate === 100 ? 'success' : 'default'}
            />
            <MetricTile
              label="Error Rate"
              value={data.metrics.error_rate !== null ? `${data.metrics.error_rate}%` : '—'}
            />
            <MetricTile
              label="P95 Latency"
              value={data.metrics.p95_latency_ms !== null ? `${data.metrics.p95_latency_ms} ms` : '—'}
            />
            <MetricTile
              label="Max Feature PSI"
              value={data.metrics.max_psi !== null ? data.metrics.max_psi.toFixed(3) : '—'}
              tone={
                data.metrics.max_psi !== null && data.metrics.max_psi >= data.config.psi_threshold
                  ? 'error'
                  : 'default'
              }
              sub={`Threshold ${data.config.psi_threshold.toFixed(2)}`}
            />
          </div>

          {data.drift.status === 'insufficient_data' ? (
            <Card className="p-8 text-center text-[13px] text-[#64748B]">
              <strong>Insufficient live inference data.</strong> Deploy a registered model and execute live predictions in <strong>Deployments</strong> to compute real PSI, KS-test, and JS divergence drift metrics.
            </Card>
          ) : (
            <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
              <Card className="xl:col-span-7 p-4">
                <div className="flex items-center justify-between mb-2">
                  <h4 className="text-[13px] font-semibold">Feature Drift Scores (PSI vs Threshold)</h4>
                  <div className="flex items-center gap-2 text-[11px]">
                    <span>PSI Threshold:</span>
                    <input
                      type="number"
                      step={0.05}
                      min={0.05}
                      max={0.5}
                      value={data.config.psi_threshold}
                      onChange={(e) => handleConfigChange(Number(e.target.value), data.config.frequency)}
                      className="w-14 px-1.5 py-0.5 border rounded font-mono"
                    />
                  </div>
                </div>
                <div className="h-[220px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={data.drift.features} layout="vertical" margin={{ left: 20, right: 20 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                      <XAxis type="number" tick={{ fontSize: 10 }} />
                      <YAxis type="category" dataKey="feature" tick={{ fontSize: 11, fontFamily: 'monospace' }} width={108} />
                      <Tooltip contentStyle={{ fontSize: 11 }} />
                      <ReferenceLine x={data.config.psi_threshold} stroke="#DC2626" strokeDasharray="4 4" />
                      <Bar dataKey="psi" name="PSI" fill="#2563EB" radius={[0, 4, 4, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </Card>

              <Card className="xl:col-span-5 p-4">
                <h4 className="text-[13px] font-semibold mb-2">
                  Reference vs Live Distribution ({data.drift.distribution_preview[0]?.feature || 'feature'})
                </h4>
                <div className="h-[220px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={data.drift.distribution_preview}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                      <XAxis dataKey="bucket" tick={{ fontSize: 10 }} />
                      <YAxis unit="%" tick={{ fontSize: 10 }} width={34} />
                      <Tooltip contentStyle={{ fontSize: 11 }} />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <Bar dataKey="ref" name="Reference %" fill="#94A3B8" radius={[3, 3, 0, 0]} />
                      <Bar dataKey="current" name="Live %" fill="#D97706" radius={[3, 3, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </Card>
            </div>
          )}

          <Card className="overflow-hidden">
            <div className="px-3.5 py-2.5 border-b border-[#E2E8F0] flex items-center justify-between">
              <h4 className="text-[13px] font-semibold">Persisted Drift Alerts ({data.alerts.length})</h4>
              <select
                value={data.config.frequency}
                onChange={(e) => handleConfigChange(data.config.psi_threshold, e.target.value)}
                className="px-2 py-1 border rounded text-[11.5px] bg-white"
              >
                <option>Hourly</option>
                <option>Daily</option>
                <option>Weekly</option>
              </select>
            </div>
            {data.alerts.length === 0 ? (
              <div className="p-6 text-center text-[12px] text-[#64748B]">No drift alerts triggered.</div>
            ) : (
              <div className="divide-y divide-slate-100">
                {data.alerts.map((a) => (
                  <div key={a.id} className="px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2 text-[12px]">
                    <div className="flex items-start gap-2.5 min-w-0">
                      <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-[#D97706]" />
                      <div className="min-w-0">
                        <div className="flex items-center gap-1.5 flex-wrap">
                          <span className="font-semibold text-[#0F172A]">{a.metric}</span>
                          {a.feature && <code className="text-[11px] bg-slate-100 px-1.5 rounded font-mono">{a.feature}</code>}
                          <Badge tone={a.severity === 'High' ? 'red' : 'amber'}>{a.severity}</Badge>
                          <span className="text-[11px] text-slate-400">{a.detectedAt}</span>
                        </div>
                        <p className="text-[11.5px] text-[#64748B] mt-0.5">{a.message}</p>
                      </div>
                    </div>
                    {a.status === 'Open' ? (
                      <Button variant="secondary" size="xs" onClick={() => handleAck(a.id)}>
                        <CheckCircle2 className="w-3 h-3" /> Acknowledge
                      </Button>
                    ) : (
                      <Badge tone="green">{a.status}</Badge>
                    )}
                  </div>
                ))}
              </div>
            )}
          </Card>
        </>
      )}
    </div>
  );
}
