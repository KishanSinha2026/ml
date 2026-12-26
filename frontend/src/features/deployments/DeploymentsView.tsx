import { useState } from 'react';
import { Rocket, Play, Square, Send, Plus } from 'lucide-react';
import { Badge, Button, Card, DemoBadge, Drawer, InfoBanner } from '../../components/ui/primitives';
import { useAutoMLStore } from '../../stores/useAutoMLStore';
import type { DeploymentRecord } from '../../types/automl';

export function DeploymentsView({ embedded = false }: { embedded?: boolean }) {
  const { deployments, addDeployment, updateDeploymentStatus } = useAutoMLStore();
  const [testDep, setTestDep] = useState<DeploymentRecord | null>(null);
  const [payloadText, setPayloadText] = useState(
    JSON.stringify(
      { age: 39, region: 'North', contract_type: 'One Year', monthly_charges: 82.5, support_tickets: 2, churned: 'No' },
      null,
      2
    )
  );
  const [testOutput, setTestOutput] = useState<string | null>(null);

  const handleDeployNew = () => {
    addDeployment({
      id: `dep-${Date.now()}`,
      name: 'tenure-predictor-staging-api',
      modelName: 'sales_tenure_predictor',
      modelVersion: 'v1',
      environment: 'Staging',
      type: 'REST API',
      status: 'Pending Approval',
      computeProfile: 'small',
      endpointUrl: 'https://serving.provai.internal/v1/models/sales_tenure_predictor/v1/predict',
      requestsPerMin: 0,
      errorRate: 0,
      p95LatencyMs: 0,
      replicas: 1,
      rateLimitRpm: 300,
      timeoutSec: 30,
      authMode: 'Bearer Token',
      createdAt: new Date().toISOString().slice(0, 10),
    });
  };

  const handleInvokeTest = () => {
    setTestOutput(
      JSON.stringify(
        {
          model: `${testDep?.modelName}:${testDep?.modelVersion}`,
          prediction: { tenure_months_est: 28.4, unit: 'months' },
          latency_ms: 24,
          note: 'Simulated Phase 1 REST endpoint response',
        },
        null,
        2
      )
    );
  };

  return (
    <div className={embedded ? 'space-y-4' : 'p-5 space-y-4 max-w-[1440px] mx-auto'}>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <h2 className={embedded ? 'text-[15px] font-semibold' : 'text-[18px] font-semibold'}>
              Model Deployments & Serving
            </h2>
            <DemoBadge />
          </div>
          <p className="text-[12.5px] text-[#64748B]">
            REST API, batch inference, and scheduled scoring endpoints via MLflow Serving adapters.
          </p>
        </div>
        <Button variant="primary" size="sm" onClick={handleDeployNew}>
          <Plus className="w-3.5 h-3.5" /> New Staging Deployment
        </Button>
      </div>

      <InfoBanner tone="amber">
        Production deployments require explicit human approval. Use &ldquo;Test Endpoint&rdquo; to inspect request/response schemas safely.
      </InfoBanner>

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
                <Badge tone={dep.environment === 'Production' ? 'red' : dep.environment === 'Shadow' ? 'purple' : 'blue'}>
                  {dep.environment}
                </Badge>
                <Badge
                  tone={dep.status === 'Running' ? 'green' : dep.status === 'Pending Approval' ? 'amber' : 'slate'}
                >
                  {dep.status}
                </Badge>
              </div>
            </div>

            <div className="bg-slate-50 border border-slate-200 rounded-[7px] px-2.5 py-1.5 font-mono text-[11px] text-slate-700 truncate">
              {dep.endpointUrl}
            </div>

            <div className="grid grid-cols-4 gap-2 text-[11.5px]">
              <div>
                <div className="text-slate-400">RPM</div>
                <div className="font-mono font-semibold">{dep.requestsPerMin}</div>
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
              <Button variant="secondary" size="xs" onClick={() => { setTestDep(dep); setTestOutput(null); }}>
                <Send className="w-3 h-3" /> Test Endpoint
              </Button>
              {dep.status !== 'Running' ? (
                <Button variant="primary" size="xs" onClick={() => updateDeploymentStatus(dep.id, 'Running')}>
                  <Play className="w-3 h-3" /> Approve & Start
                </Button>
              ) : (
                <Button variant="ghost" size="xs" onClick={() => updateDeploymentStatus(dep.id, 'Stopped')}>
                  <Square className="w-3 h-3" /> Stop
                </Button>
              )}
              <span className="ml-auto text-[10.5px] text-slate-400">Auth: {dep.authMode}</span>
            </div>
          </Card>
        ))}
      </div>

      <Drawer
        open={Boolean(testDep)}
        onClose={() => setTestDep(null)}
        title={`Test Endpoint: ${testDep?.name ?? ''}`}
        subtitle={testDep?.endpointUrl}
      >
        <div className="space-y-3">
          <div>
            <label className="block text-[11.5px] font-semibold mb-1">JSON Input Payload</label>
            <textarea
              value={payloadText}
              onChange={(e) => setPayloadText(e.target.value)}
              rows={7}
              className="w-full p-2.5 bg-slate-950 text-blue-100 font-mono text-[11.5px] rounded-[8px]"
            />
          </div>
          <Button variant="primary" size="sm" onClick={handleInvokeTest}>
            <Send className="w-3.5 h-3.5" /> Send Test Prediction
          </Button>
          {testOutput && (
            <div>
              <label className="block text-[11.5px] font-semibold mb-1">Response</label>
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
