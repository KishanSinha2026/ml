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
import { Badge, Button, Card, DemoBadge, MetricTile } from '../../components/ui/primitives';
import { useAutoMLStore } from '../../stores/useAutoMLStore';

const DRIFT_SERIES = [
  { feature: 'monthly_charges', psi: 0.24, ks: 0.19, js: 0.11, status: 'Drift Detected' },
  { feature: 'support_tickets', psi: 0.14, ks: 0.12, js: 0.06, status: 'Watch' },
  { feature: 'contract_type', psi: 0.06, ks: 0.05, js: 0.03, status: 'Stable' },
  { feature: 'region', psi: 0.04, ks: 0.03, js: 0.02, status: 'Stable' },
  { feature: 'age', psi: 0.03, ks: 0.04, js: 0.01, status: 'Stable' },
];

const DIST_COMPARE = [
  { bucket: '$20-40', ref: 18, current: 12 },
  { bucket: '$40-60', ref: 24, current: 19 },
  { bucket: '$60-80', ref: 28, current: 22 },
  { bucket: '$80-100', ref: 18, current: 24 },
  { bucket: '$100-120', ref: 9, current: 16 },
  { bucket: '$120+', ref: 3, current: 7 },
];

export function MonitoringView({
  embedded = false,
  onTriggerRetrain,
}: {
  embedded?: boolean;
  onTriggerRetrain?: () => void;
}) {
  const { alerts, acknowledgeAlert, psiThreshold, monitoringFrequency, setMonitoringConfig } =
    useAutoMLStore();

  return (
    <div className={embedded ? 'space-y-4' : 'p-5 space-y-4 max-w-[1440px] mx-auto'}>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <h2 className={embedded ? 'text-[15px] font-semibold' : 'text-[18px] font-semibold'}>
              Model Monitoring & Drift Analysis (Evidently)
            </h2>
            <DemoBadge />
          </div>
          <p className="text-[12.5px] text-[#64748B]">
            Ongoing PSI, KS-test, Jensen–Shannon divergence, and missing-rate tracking. Retraining never auto-replaces Production without approval.
          </p>
        </div>
        {onTriggerRetrain && (
          <Button variant="primary" size="sm" onClick={onTriggerRetrain}>
            <RefreshCw className="w-3.5 h-3.5" /> Start Controlled Retraining
          </Button>
        )}
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-2.5">
        <MetricTile label="Model Health" value="Watch" tone="warning" sub="1 drifted feature" />
        <MetricTile label="Prediction Volume" value="14,820" sub="Last 24h" />
        <MetricTile label="Success Rate" value="99.88%" tone="success" />
        <MetricTile label="Error Rate" value="0.12%" />
        <MetricTile label="P95 Latency" value="38 ms" />
        <MetricTile label="Max Feature PSI" value="0.24" tone="error" sub={`Threshold ${psiThreshold.toFixed(2)}`} />
      </div>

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
                value={psiThreshold}
                onChange={(e) => setMonitoringConfig(Number(e.target.value), monitoringFrequency)}
                className="w-14 px-1.5 py-0.5 border rounded font-mono"
              />
            </div>
          </div>
          <div className="h-[220px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={DRIFT_SERIES} layout="vertical" margin={{ left: 20, right: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                <XAxis type="number" domain={[0, 0.35]} tick={{ fontSize: 10 }} />
                <YAxis type="category" dataKey="feature" tick={{ fontSize: 11, fontFamily: 'monospace' }} width={108} />
                <Tooltip contentStyle={{ fontSize: 11 }} />
                <ReferenceLine x={psiThreshold} stroke="#DC2626" strokeDasharray="4 4" label={{ value: 'PSI Limit', fontSize: 10 }} />
                <Bar dataKey="psi" name="PSI" fill="#2563EB" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card className="xl:col-span-5 p-4">
          <h4 className="text-[13px] font-semibold mb-2">Reference vs Current: monthly_charges</h4>
          <div className="h-[220px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={DIST_COMPARE}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                <XAxis dataKey="bucket" tick={{ fontSize: 10 }} />
                <YAxis unit="%" tick={{ fontSize: 10 }} width={34} />
                <Tooltip contentStyle={{ fontSize: 11 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="ref" name="Reference %" fill="#94A3B8" radius={[3, 3, 0, 0]} />
                <Bar dataKey="current" name="Current %" fill="#D97706" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      {/* Monitoring Alerts */}
      <Card className="overflow-hidden">
        <div className="px-3.5 py-2.5 border-b border-[#E2E8F0] flex items-center justify-between">
          <h4 className="text-[13px] font-semibold">Drift & Performance Alerts</h4>
          <select
            value={monitoringFrequency}
            onChange={(e) => setMonitoringConfig(psiThreshold, e.target.value as typeof monitoringFrequency)}
            className="px-2 py-1 border rounded text-[11.5px] bg-white"
          >
            <option>Hourly</option>
            <option>Daily</option>
            <option>Weekly</option>
          </select>
        </div>
        <div className="divide-y divide-slate-100">
          {alerts.map((a) => (
            <div key={a.id} className="px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2 text-[12px]">
              <div className="flex items-start gap-2.5 min-w-0">
                <AlertTriangle className={`w-4 h-4 shrink-0 mt-0.5 ${a.severity === 'High' ? 'text-[#DC2626]' : 'text-[#D97706]'}`} />
                <div className="min-w-0">
                  <div className="flex items-center gap-1.5 flex-wrap">
                    <span className="font-semibold text-[#0F172A]">{a.metric}</span>
                    {a.feature && <code className="text-[11px] bg-slate-100 px-1.5 rounded font-mono">{a.feature}</code>}
                    <Badge tone={a.severity === 'High' ? 'red' : a.severity === 'Medium' ? 'amber' : 'slate'}>{a.severity}</Badge>
                    <span className="text-[11px] text-slate-400">{a.detectedAt}</span>
                  </div>
                  <p className="text-[11.5px] text-[#64748B] mt-0.5">{a.message}</p>
                </div>
              </div>
              {a.status === 'Open' ? (
                <Button variant="secondary" size="xs" onClick={() => acknowledgeAlert(a.id)}>
                  <CheckCircle2 className="w-3 h-3" /> Acknowledge
                </Button>
              ) : (
                <Badge tone="green">{a.status}</Badge>
              )}
            </div>
          ))}
        </div>
      </Card>
    </div>
  );
}
