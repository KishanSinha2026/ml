import { useEffect, useRef, useState } from 'react';
import { Rocket, Play, Square, Send, Plus, RotateCcw, Trash2, X } from 'lucide-react';
import { Badge, Button, Card, Drawer, InfoBanner } from '../../components/ui/primitives';
import { api } from '../../services/apiClient';
import { useAutoMLStore } from '../../stores/useAutoMLStore';
import type { DeploymentRecord } from '../../types/automl';

export function DeploymentsView({ embedded = false }: { embedded?: boolean }) {
  const { deployments, registeredModels, backendConnected, refreshDeployments, refreshMonitoring } =
    useAutoMLStore();

  const [selectedModelId, setSelectedModelId] = useState<string>('');
  const [selectedEnv, setSelectedEnv] = useState<'Staging' | 'Production'>('Staging');
  const [testDep, setTestDep] = useState<DeploymentRecord | null>(null);
  const [batchMode, setBatchMode] = useState(false);
  const [payloadText, setPayloadText] = useState('{}');
  const [testOutput, setTestOutput] = useState<string | null>(null);
  const [testError, setTestError] = useState<string | null>(null);
  const [feedback, setFeedback] = useState<{ ok: boolean; msg: string } | null>(null);
  const [busy, setBusy] = useState(false);
  const [busyDepId, setBusyDepId] = useState<string | null>(null);
  const checkedModelRef = useRef<string>('');

  // Auto-populate deployment eligibility & safe environment default via existing MCP tool when selecting a model.
  // Never auto-deploys!
  useEffect(() => {
    if (!backendConnected || !selectedModelId || checkedModelRef.current === selectedModelId) return;
    checkedModelRef.current = selectedModelId;
    let cancelled = false;
    api
      .invokeTool('check_deployment_readiness', { registered_model_id: selectedModelId })
      .then((res) => {
        if (cancelled) return;
        const r = res.result as { eligible?: boolean; reasons?: string[] };
        if (r.eligible) {
          setFeedback({ ok: true, msg: `MCP (${res.execution_mode}): Model is eligible for Production deployment.` });
        } else {
          setSelectedEnv('Staging');
          setFeedback({ ok: true, msg: `MCP (${res.execution_mode}): Defaulted to Staging (${(r.reasons || []).join('; ') || 'not yet eligible for Production'}).` });
        }
      })
      .catch(() => {
        // Keep user control silently if check unavailable
      });
    return () => {
      cancelled = true;
    };
  }, [backendConnected, selectedModelId]);

  const buildPayloadForDeployment = (dep: DeploymentRecord, isBatch = false) => {
    const example = dep.inputExample;
    if (!example || typeof example !== 'object') {
      return '';
    }
    return JSON.stringify(isBatch ? [example] : example, null, 2);
  };

  const handleDeployNew = async () => {
    const model = registeredModels.find((m) => m.id === selectedModelId);
    if (!model) {
      setFeedback({ ok: false, msg: 'Explicitly select a registered MLflow model version before deploying.' });
      return;
    }
    setBusy(true);
    setFeedback(null);
    try {
      if (selectedEnv === 'Production') {
        const elig = await api.getModelEligibility(model.id);
        if (!elig.eligible) {
          setFeedback({ ok: false, msg: `Production eligibility blocked: ${elig.reasons.join('; ')}` });
          setBusy(false);
          return;
        }
      }
      const res = await api.createDeployment({
        registered_model_id: model.id,
        name: `${model.name}-${model.version}-${selectedEnv.toLowerCase()}`,
        environment: selectedEnv,
        deployment_type: 'REST API',
        serving_mode: 'mlflow_models_serve',
      });
      await refreshDeployments();
      setFeedback({ ok: true, msg: `Deployed real MLflow REST inference endpoint (${res.status}): ${res.endpoint_url}` });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setFeedback({ ok: false, msg: `${model.name} ${model.version}: ${msg}` });
    } finally {
      setBusy(false);
    }
  };

  const handleRollback = async (dep: DeploymentRecord, targetModelId: string) => {
    setBusyDepId(dep.id);
    setFeedback(null);
    try {
      const res = await api.rollbackDeployment(dep.id, targetModelId);
      await refreshDeployments();
      setFeedback({ ok: true, msg: `Rolled back ${dep.name}: ${res.previous} → ${res.current}` });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setFeedback({ ok: false, msg: `${dep.name} rollback: ${msg}` });
    } finally {
      setBusyDepId(null);
    }
  };

  const handleStatusToggle = async (dep: DeploymentRecord, status: 'Running' | 'Stopped') => {
    setBusyDepId(dep.id);
    setFeedback(null);
    try {
      await api.updateDeploymentStatus(dep.id, status);
      await refreshDeployments();
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setFeedback({ ok: false, msg: `${dep.name}: ${msg}` });
      await refreshDeployments();
    } finally {
      setBusyDepId(null);
    }
  };

  const handleDelete = async (dep: DeploymentRecord) => {
    setBusyDepId(dep.id);
    setFeedback(null);
    try {
      await api.deleteDeployment(dep.id);
      await refreshDeployments();
      setFeedback({ ok: true, msg: `Removed deployment ${dep.name}.` });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setFeedback({ ok: false, msg: `${dep.name}: ${msg}` });
    } finally {
      setBusyDepId(null);
    }
  };

  const handleInvokeTest = async () => {
    if (!testDep) return;
    setTestOutput(null);
    setTestError(null);
    try {
      const parsed = JSON.parse(payloadText);
      const res = batchMode
        ? await api.predictBatch(testDep.id, Array.isArray(parsed) ? parsed : [parsed])
        : await api.predict(testDep.id, parsed);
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
            Model Deployments &amp; Live Inference
          </h2>
          <p className="text-[12.5px] text-[#64748B]">
            Real MLflow PyFunc REST &amp; batch inference (`mlflow models serve`). Requests are validated against model signature and logged for drift monitoring.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {registeredModels.length > 0 && (
            <>
              <select
                value={selectedModelId}
                onChange={(e) => setSelectedModelId(e.target.value)}
                className="px-2.5 py-1.5 bg-white border border-[#E2E8F0] rounded-[7px] text-[12px] font-mono"
              >
                <option value="">Select model version...</option>
                {registeredModels.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name} {m.version} ({m.alias || 'no alias'})
                  </option>
                ))}
              </select>
              <select
                value={selectedEnv}
                onChange={(e) => setSelectedEnv(e.target.value as 'Staging' | 'Production')}
                className="px-2.5 py-1.5 bg-white border border-[#E2E8F0] rounded-[7px] text-[12px]"
              >
                <option value="Staging">Staging</option>
                <option value="Production">Production (gated)</option>
              </select>
            </>
          )}
          <Button variant="primary" size="sm" disabled={!backendConnected || !selectedModelId || busy} onClick={handleDeployNew}>
            <Plus className="w-3.5 h-3.5" /> {busy ? 'Deploying...' : 'Deploy Model'}
          </Button>
        </div>
      </div>

      {!backendConnected && <InfoBanner tone="red">Backend unavailable. No fake deployments shown.</InfoBanner>}
      {feedback && (
        <InfoBanner tone={feedback.ok ? 'green' : 'red'}>
          <div className="flex items-start justify-between gap-3">
            <span>{feedback.msg}</span>
            <button
              type="button"
              onClick={() => setFeedback(null)}
              className="shrink-0 opacity-70 hover:opacity-100"
              aria-label="Dismiss message"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        </InfoBanner>
      )}

      {deployments.length === 0 ? (
        <Card className="p-8 text-center text-[13px] text-[#64748B]">
          No deployments provisioned yet. Register a trained model in <strong>Model Registry</strong>, then deploy it here.
        </Card>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
          {deployments.map((dep) => {
            const prevModel = dep.previousRegisteredModelId
              ? registeredModels.find((m) => m.id === dep.previousRegisteredModelId && m.name === dep.modelName && m.version !== dep.modelVersion)
              : undefined;
            const depBusy = busyDepId === dep.id;
            const isLegacyServing = Boolean(dep.servingMode && dep.servingMode !== 'mlflow_models_serve');
            return (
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
                    <Badge tone={dep.status === 'Running' ? 'green' : String(dep.status) === 'Failed' ? 'red' : 'slate'}>{dep.status}</Badge>
                  </div>
                </div>

                <div className="bg-slate-50 border border-slate-200 rounded-[7px] px-2.5 py-1.5 font-mono text-[11px] text-slate-700 truncate">
                  {dep.endpointUrl}
                </div>

                {dep.lastError && dep.status !== 'Running' && (
                  <div className={`rounded-[7px] border px-2.5 py-1.5 text-[11.5px] ${String(dep.status) === 'Failed' ? 'bg-red-50 border-red-200 text-red-700' : 'bg-amber-50 border-amber-200 text-amber-800'}`}>
                    {dep.lastError}
                  </div>
                )}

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
                    <div className="text-slate-400">Serving runtime</div>
                    <div className="font-mono font-semibold">MLflow</div>
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-2 pt-2 border-t border-slate-100">
                  <Button
                    variant="secondary"
                    size="xs"
                    disabled={dep.status !== 'Running'}
                    title={dep.status !== 'Running' ? 'Start a healthy MLflow deployment to test live inference.' : undefined}
                    onClick={() => {
                      setTestDep(dep);
                      setBatchMode(false);
                      setPayloadText(buildPayloadForDeployment(dep, false));
                      setTestOutput(null);
                      setTestError(null);
                    }}
                  >
                    <Send className="w-3 h-3" /> Test Live Endpoint
                  </Button>
                  {prevModel && !isLegacyServing && (
                    <Button
                      variant="outline"
                      size="xs"
                      disabled={depBusy || busy}
                      onClick={() => handleRollback(dep, prevModel.id)}
                      title={`Rollback to previous deployed version ${prevModel.name} ${prevModel.version}`}
                    >
                      <RotateCcw className="w-3 h-3" /> Rollback → {prevModel.version}
                    </Button>
                  )}
                  {dep.status !== 'Running' ? (
                    <>
                      <Button
                        variant="primary"
                        size="xs"
                        disabled={isLegacyServing || depBusy || busy}
                        title={isLegacyServing ? 'Legacy shared-process deployment cannot be restarted; deploy a new MLflow PyFunc model.' : undefined}
                        onClick={() => handleStatusToggle(dep, 'Running')}
                      >
                        <Play className="w-3 h-3" /> {isLegacyServing ? 'Legacy' : depBusy ? 'Working...' : 'Start'}
                      </Button>
                      <Button
                        variant="ghost"
                        size="xs"
                        disabled={depBusy || busy}
                        onClick={() => handleDelete(dep)}
                        title="Remove this failed or legacy deployment card"
                      >
                        <Trash2 className="w-3 h-3" /> Remove
                      </Button>
                    </>
                  ) : (
                    <Button variant="ghost" size="xs" disabled={depBusy || busy} onClick={() => handleStatusToggle(dep, 'Stopped')}>
                      <Square className="w-3 h-3" /> Stop
                    </Button>
                  )}
                </div>
              </Card>
            );
          })}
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
          <div className="flex gap-2">
            <Button
              variant={!batchMode ? 'primary' : 'secondary'}
              size="xs"
              onClick={() => {
                setBatchMode(false);
                if (testDep) setPayloadText(buildPayloadForDeployment(testDep, false));
              }}
            >
              Single Predict
            </Button>
            <Button
              variant={batchMode ? 'primary' : 'secondary'}
              size="xs"
              onClick={() => {
                setBatchMode(true);
                if (testDep) setPayloadText(buildPayloadForDeployment(testDep, true));
              }}
            >
              Batch Predict
            </Button>
          </div>
          {!testDep?.inputExample && (
            <InfoBanner tone="amber">
              No saved MLflow input example is available for this deployment. Supply a valid JSON payload matching the required schema below.
            </InfoBanner>
          )}
          <div>
            <label className="block text-[11.5px] font-semibold mb-1">
              {batchMode ? 'JSON Array of Records (batch)' : 'JSON Input Payload (from saved MLflow input example)'}
            </label>
            <textarea
              value={payloadText}
              onChange={(e) => setPayloadText(e.target.value)}
              rows={9}
              placeholder={batchMode ? '[{ ... }]' : '{ ... }'}
              className="w-full p-2.5 bg-slate-950 text-blue-100 font-mono text-[11.5px] rounded-[8px]"
            />
          </div>
          <Button variant="primary" size="sm" onClick={handleInvokeTest}>
            <Send className="w-3.5 h-3.5" /> {batchMode ? 'Execute Batch Prediction' : 'Execute Real Prediction'}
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
