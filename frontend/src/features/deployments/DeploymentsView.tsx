import { useState } from 'react';
import { Rocket, Play, Square, Send, Plus } from 'lucide-react';
import { Badge, Button, Card, Drawer, InfoBanner } from '../../components/ui/primitives';
import { api } from '../../services/apiClient';
import { useAutoMLStore } from '../../stores/useAutoMLStore';
import type { DeploymentRecord } from '../../types/automl';

export function DeploymentsView({ embedded = false }: { embedded?: boolean }) {
  const { deployments, registeredModels, datasetRows, backendConnected, refreshDeployments, refreshMonitoring } =
    useAutoMLStore();

  const [testDep, setTestDep] = useState<DeploymentRecord | null>(null);
  const [payloadText, setPayloadText] = useState('{}');
  const [testOutput, setTestOutput] = useState<string | null>(null);
  const [testError, setTestError] = useState<string | null>(null);
  const [feedback, setFeedback] = useState<{ ok: boolean; msg: string } | null>(null);
  const [busy, setBusy] = useState(false);

  const buildPayloadForDeployment = (dep: DeploymentRecord) => {
    const schemaCols = (dep as DeploymentRecord & { inputSchema?: string[] }).inputSchema || [];
    const sampleRow = datasetRows[0] || {};
    const sample: Record<string, unknown> = {};
    for (const col of schemaCols) {
      if (col in sampleRow && sampleRow[col] !== null && sampleRow[col] !== undefined) {
        sample[col] = sampleRow[col];
      } else {
        const lower = col.toLowerCase();
        if (lower.includes('date') || lower.includes('time')) {
          sample[col] = '05-02-2010';
        } else if (/(region|type|name|city|state|category|neighborhood|churned|flag_str)/.test(lower)) {
          sample[col] = 'value';
        } else {
          sample[col] = 0;
        }
      }
    }
    return JSON.stringify(sample, null, 2);
  };

  const handleDeployNew = async () => {
    const model = registeredModels[0];
    if (!model) {
      setFeedback({ ok: false, msg: 'No registered MLflow model found. Register a model first.' });
      return;
    }
    setBusy(true);
    setFeedback(null);
    try {
      const res = await api.createDeployment({
        registered_model_id: model.id,
        name: `${model.name}-${model.version}-staging`,
        environment: 'Staging',
        deployment_type: 'REST API',
        compute_profile: 'small',
      });
      await refreshDeployments();
      setFeedback({ ok: true, msg: `Deployed real REST inference endpoint: ${res.endpoint_url}` });
    } catch (err) {
      setFeedback({ ok: false, msg: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusy(false);
    }
  };

  const handleStatusToggle = async (id: string, status: 'Running' | 'Stopped') => {
    setFeedback(null);
    try {
      await api.updateDeploymentStatus(id, status);
      await refreshDeployments();
    } catch (err) {
      setFeedback({ ok: false, msg: err instanceof Error ? err.message : String(err) });
    }
  };

  const handleInvokeTest = async () => {
    if (!testDep) return;
    setTestOutput(null);
    setTestError(null);
    try {
      const parsed = JSON.parse(payloadText);
      const res = await api.predict(testDep.id, parsed);
      setTestOutput(JSON.stringify(res, null, 2));
      await refreshDeployments();
      await refreshMonitoring();
    } catch (err) {
      setTestError(err instanceof Error ? err.message : String(err));
    }
  };

  return (
    <div className={embedded ? 'space-y-4' : 'p-5 space-y-4 max-w-[1440px] mx-auto'}>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className={embedded ? 'text-[15px] font-semibold' : 'text-[18px] font-semibold'}>
            Model Deployments & Live Inference
          </h2>
          <p className="text-[12.5px] text-[#64748B]">
            Real REST inference served directly from persisted fitted model & preprocessor artifacts. Requests are validated and logged for drift monitoring.
          </p>
        </div>
        <Button variant="primary" size="sm" disabled={!backendConnected || registeredModels.length === 0 || busy} onClick={handleDeployNew}>
          <Plus className="w-3.5 h-3.5" /> {busy ? 'Deploying...' : 'Deploy Registered Model'}
        </Button>
      </div>

      {!backendConnected && <InfoBanner tone="red">Backend unavailable. No fake deployments shown.</InfoBanner>}
      {feedback && <InfoBanner tone={feedback.ok ? 'green' : 'red'}>{feedback.msg}</InfoBanner>}

      {deployments.length === 0 ? (
        <Card className="p-8 text-center text-[13px] text-[#64748B]">
          No deployments provisioned yet. Register a trained model in <strong>Model Registry</strong>, then deploy it here.
        </Card>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
          {deployments.map((dep) => (
            <Card key={dep.id} className="p-4 space-y-3">
              <div className="flex items-start justify-between gap-2">
                <div>
                  <div className="flex items-center gap-2">
                    <Rocket className="w-4 h-4 text-[#2563EB]" />
                    <h3 className="text-[13.5px] font-semibold text-[#0F172A]">{dep.name}</h3>
                  </div>
                  <div className="font-mono text-[11px] text-slate-500 mt-0.5">
                    {dep.modelName} ({dep.modelVersion}) · {dep.type}
                  </div>
                </div>
                <div className="flex items-center gap-1.5">
                  <Badge tone={dep.environment === 'Production' ? 'red' : 'blue'}>{dep.environment}</Badge>
                  <Badge tone={dep.status === 'Running' ? 'green' : 'slate'}>{dep.status}</Badge>
                </div>
              </div>

              <div className="bg-slate-50 border border-slate-200 rounded-[7px] px-2.5 py-1.5 font-mono text-[11px] text-slate-700 truncate">
                {dep.endpointUrl}
              </div>

              <div className="grid grid-cols-4 gap-2 text-[11.5px]">
                <div>
                  <div className="text-slate-400">Requests</div>
                  <div className="font-mono font-semibold">{(dep as DeploymentRecord & { requestsCount?: number }).requestsCount ?? 0}</div>
                </div>
                <div>
                  <div className="text-slate-400">P95 Latency</div>
                  <div className="font-mono font-semibold">{dep.p95LatencyMs} ms</div>
                </div>
                <div>
                  <div className="text-slate-400">Error Rate</div>
                  <div className="font-mono font-semibold">{dep.errorRate}%</div>
                </div>
                <div>
                  <div className="text-slate-400">Replicas</div>
                  <div className="font-mono font-semibold">{dep.replicas} ({dep.computeProfile})</div>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2 pt-2 border-t border-slate-100">
                <Button
                  variant="secondary"
                  size="xs"
                  onClick={() => {
                    setTestDep(dep);
                    setPayloadText(buildPayloadForDeployment(dep));
                    setTestOutput(null);
                    setTestError(null);
                  }}
                >
                  <Send className="w-3 h-3" /> Test Live Endpoint
                </Button>
                {dep.status !== 'Running' ? (
                  <Button variant="primary" size="xs" onClick={() => handleStatusToggle(dep.id, 'Running')}>
                    <Play className="w-3 h-3" /> Start
                  </Button>
                ) : (
                  <Button variant="ghost" size="xs" onClick={() => handleStatusToggle(dep.id, 'Stopped')}>
                    <Square className="w-3 h-3" /> Stop
                  </Button>
                )}
              </div>
            </Card>
          ))}
        </div>
      )}

      <Drawer
        open={Boolean(testDep)}
        onClose={() => setTestDep(null)}
        title={`Live Inference: ${testDep?.name ?? ''}`}
        subtitle={testDep?.endpointUrl}
      >
        <div className="space-y-3">
          {((testDep as (DeploymentRecord & { inputSchema?: string[] }) | null)?.inputSchema?.length ?? 0) > 0 && (
            <div className="space-y-1">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                Required Input Features
              </div>
              <div className="flex flex-wrap gap-1">
                {((testDep as DeploymentRecord & { inputSchema?: string[] }).inputSchema || []).map((col) => (
                  <span key={col} className="px-2 py-0.5 rounded bg-slate-100 border border-slate-200 font-mono text-[11px] text-slate-700">
                    {col}
                  </span>
                ))}
              </div>
            </div>
          )}
          <div>
            <label className="block text-[11.5px] font-semibold mb-1">JSON Input Payload (auto-generated from model schema)</label>
            <textarea
              value={payloadText}
              onChange={(e) => setPayloadText(e.target.value)}
              rows={9}
              className="w-full p-2.5 bg-slate-950 text-blue-100 font-mono text-[11.5px] rounded-[8px]"
            />
          </div>
          <Button variant="primary" size="sm" onClick={handleInvokeTest}>
            <Send className="w-3.5 h-3.5" /> Execute Real Prediction
          </Button>
          {testError && <InfoBanner tone="red">{testError}</InfoBanner>}
          {testOutput && (
            <div>
              <label className="block text-[11.5px] font-semibold mb-1">Real Model Response</label>
              <pre className="p-2.5 bg-emerald-950 text-emerald-200 font-mono text-[11.5px] rounded-[8px] overflow-x-auto">
                {testOutput}
              </pre>
            </div>
          )}
        </div>
      </Drawer>
    </div>
  );
}
