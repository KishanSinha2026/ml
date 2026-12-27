import { useState } from 'react';
import { PackageCheck, CheckCircle2, Plus, ShieldCheck, XCircle } from 'lucide-react';
import { Badge, Button, Card, InfoBanner } from '../../components/ui/primitives';
import { api } from '../../services/apiClient';
import { useAutoMLStore } from '../../stores/useAutoMLStore';
import type { RegisteredModelRecord } from '../../types/automl';

type ExtModel = RegisteredModelRecord & { problemType?: string; metrics?: Record<string, number | null> };

function formatPrimaryMetric(m: ExtModel): string {
  const mm = m.metrics || {};
  if (m.problemType === 'classification' && typeof mm.f1 === 'number') return `F1 ${mm.f1.toFixed(3)}`;
  if (m.problemType === 'clustering' && typeof mm.silhouette === 'number') return `Sil ${mm.silhouette.toFixed(3)}`;
  if (m.problemType === 'forecasting' && typeof mm.rmse === 'number') return `RMSE ${mm.rmse.toFixed(3)}`;
  if (m.problemType === 'recommendation' && typeof mm.ndcg_at_k === 'number') return `NDCG ${mm.ndcg_at_k.toFixed(3)}`;
  if (m.problemType === 'anomaly_detection') {
    if (typeof mm.f1 === 'number') return `F1 ${mm.f1.toFixed(3)}`;
    if (typeof mm.unsupervised_score_margin === 'number') return `Margin ${mm.unsupervised_score_margin.toFixed(2)}`;
  }
  return m.r2 != null ? `R² ${m.r2.toFixed(3)}` : 'N/A';
}

export function ModelRegistryView({ embedded = false }: { embedded?: boolean }) {
  const {
    registeredModels,
    leaderboardModels,
    selectedModelId,
    championModelId,
    activeJobId,
    mlCategory,
    experimentRuns,
    selectedTable,
    backendConnected,
    refreshModels,
  } = useAutoMLStore();

  const [busy, setBusy] = useState<string | null>(null);
  const [feedback, setFeedback] = useState<{ ok: boolean; msg: string } | null>(null);

  const selectedCandidate =
    leaderboardModels.find((m) => m.id === selectedModelId) ||
    leaderboardModels.find((m) => m.id === championModelId);
  const owningJob =
    (activeJobId ? experimentRuns.find((r) => r.id === activeJobId) : undefined) ||
    experimentRuns.find((r) => r.problemType === mlCategory && r.tableName === selectedTable);

  const handleRegisterCurrent = async () => {
    if (!selectedCandidate || !owningJob) {
      setFeedback({ ok: false, msg: 'Explicitly select a trained candidate model and its owning training job first.' });
      return;
    }
    setBusy('register');
    setFeedback(null);
    const dynamicModelName = `${(selectedTable || 'dataset').replace(/[^a-zA-Z0-9_]/g, '_')}_model`;
    try {
      const res = await api.registerModel({
        training_job_id: owningJob.id,
        run_id: selectedCandidate.runId,
        model_name: dynamicModelName,
        alias: 'Candidate',
      });
      await refreshModels();
      setFeedback({ ok: true, msg: `Registered ${res.name} ${res.version} in MLflow Model Registry (alias: ${res.alias || 'none'}).` });
    } catch (err) {
      setFeedback({ ok: false, msg: `Registration failed (nothing saved locally): ${err instanceof Error ? err.message : String(err)}` });
    } finally {
      setBusy(null);
    }
  };

  const handleApprove = async (id: string, decision: 'Approved' | 'Rejected') => {
    setBusy(id);
    setFeedback(null);
    try {
      await api.approveModel(id, decision, `${decision} via ProvAI Model Registry UI`);
      await refreshModels();
      setFeedback({ ok: decision === 'Approved', msg: `Model marked as ${decision} (audit record persisted).` });
    } catch (err) {
      setFeedback({ ok: false, msg: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusy(null);
    }
  };

  const handlePromote = async (id: string, alias: 'Champion' | 'Production') => {
    setBusy(id);
    setFeedback(null);
    try {
      if (alias === 'Production') {
        const elig = await api.getModelEligibility(id);
        if (!elig.eligible) {
          setFeedback({ ok: false, msg: `Production gate blocked: ${elig.reasons.join('; ')}` });
          setBusy(null);
          return;
        }
      }
      await api.promoteModel(id, alias, `Promoted in ProvAI UI -> ${alias}`);
      await refreshModels();
      setFeedback({ ok: true, msg: `Updated MLflow alias to ${alias} and logged approval audit record.` });
    } catch (err) {
      setFeedback({ ok: false, msg: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusy(null);
    }
  };

  return (
    <div className={embedded ? 'space-y-4' : 'p-5 space-y-4 max-w-[1440px] mx-auto'}>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className={embedded ? 'text-[15px] font-semibold' : 'text-[18px] font-semibold'}>
            MLflow Model Registry &amp; Governance
          </h2>
          <p className="text-[12.5px] text-[#64748B]">
            Real MLflow model versions, explicit approval workflow, and persistent aliases (Candidate, Champion, Production). No local record is ever created if MLflow fails.
          </p>
        </div>
        <Button
          variant="primary"
          size="sm"
          disabled={!backendConnected || !selectedCandidate || !owningJob || busy === 'register'}
          onClick={handleRegisterCurrent}
        >
          <Plus className="w-3.5 h-3.5" />
          {busy === 'register' ? 'Registering in MLflow...' : selectedCandidate ? `Register ${selectedCandidate.name}` : 'Select a trained candidate'}
        </Button>
      </div>

      {!backendConnected && (
        <InfoBanner tone="red">Backend unavailable. Start FastAPI and MLflow to manage registered models.</InfoBanner>
      )}
      {feedback && <InfoBanner tone={feedback.ok ? 'green' : 'red'}>{feedback.msg}</InfoBanner>}

      <InfoBanner tone="blue" className="flex items-center gap-2">
        <ShieldCheck className="w-4 h-4 shrink-0 text-blue-700" />
        <span>
          Production promotion enforces backend eligibility gates (completed training, immutable snapshot lineage, category evaluation, and explicit approval).
        </span>
      </InfoBanner>

      <Card className="overflow-hidden">
        {registeredModels.length === 0 ? (
          <div className="p-8 text-center text-[13px] text-[#64748B]">
            No models registered in MLflow yet. Train a model and click <strong>Register</strong> above.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-[12px]">
              <thead>
                <tr className="bg-slate-50 border-b text-[10.5px] uppercase text-slate-500 font-semibold">
                  <th className="px-3.5 py-2.5">Model / Version</th>
                  <th className="px-2.5 py-2.5">Category &amp; Algorithm</th>
                  <th className="px-2.5 py-2.5">Alias</th>
                  <th className="px-2.5 py-2.5">Approval</th>
                  <th className="px-2.5 py-2.5">Run &amp; Dataset</th>
                  <th className="px-2.5 py-2.5 text-right">Primary Metric</th>
                  <th className="px-2.5 py-2.5">Owner</th>
                  <th className="px-3 py-2.5 text-right">Actions</th>
                </tr>
              </thead>
              <tbody>
                {(registeredModels as ExtModel[]).map((m) => (
                  <tr key={m.id} className="border-b last:border-b-0 border-slate-100 hover:bg-blue-50/20">
                    <td className="px-3.5 py-2.5">
                      <div className="flex items-center gap-1.5 font-mono font-semibold text-[#0F172A]">
                        <PackageCheck className="w-3.5 h-3.5 text-[#2563EB]" />
                        {m.name} <Badge tone="slate">{m.version}</Badge>
                      </div>
                      <div className="text-[11px] text-slate-500 mt-0.5 line-clamp-1 max-w-[280px]">{m.limitations}</div>
                    </td>
                    <td className="px-2.5 py-2.5">
                      <div className="font-medium">{m.algorithm}</div>
                      {m.problemType && <div className="text-[10.5px] text-slate-500 capitalize">{m.problemType.replace('_', ' ')}</div>}
                    </td>
                    <td className="px-2.5 py-2.5">
                      <div className="flex flex-wrap gap-1">
                        {(m.aliases && m.aliases.length > 0 ? m.aliases : (m.alias ? [m.alias] : [])).map((al) => (
                          <Badge key={al} tone={al === 'Production' ? 'green' : al === 'Champion' ? 'blue' : 'slate'}>
                            {al}
                          </Badge>
                        ))}
                        {(!m.alias && (!m.aliases || m.aliases.length === 0)) && <Badge tone="slate">No alias</Badge>}
                      </div>
                      {m.mlflowSyncStatus === 'failed' && (
                        <div className="text-[10.5px] text-red-600 mt-0.5" title={m.mlflowSyncError}>Sync error</div>
                      )}
                    </td>
                    <td className="px-2.5 py-2.5">
                      <Badge tone={m.approvalStatus === 'Approved' ? 'green' : m.approvalStatus === 'Rejected' ? 'red' : 'amber'}>
                        {m.approvalStatus}
                      </Badge>
                    </td>
                    <td className="px-2.5 py-2.5 font-mono text-[11px] text-slate-500">
                      <div>{m.runId.slice(0, 12)}</div>
                      <div>dataset {m.datasetVersion}</div>
                    </td>
                    <td className="px-2.5 py-2.5 text-right font-mono font-bold text-[#2563EB]">{formatPrimaryMetric(m)}</td>
                    <td className="px-2.5 py-2.5 text-slate-600">{m.owner}</td>
                    <td className="px-3 py-2.5 text-right whitespace-nowrap space-x-1">
                      {m.approvalStatus !== 'Approved' && (
                        <Button variant="secondary" size="xs" disabled={busy === m.id} onClick={() => handleApprove(m.id, 'Approved')}>
                          <CheckCircle2 className="w-3 h-3 text-emerald-600" /> Approve
                        </Button>
                      )}
                      {m.approvalStatus === 'Pending Approval' && (
                        <Button variant="ghost" size="xs" disabled={busy === m.id} onClick={() => handleApprove(m.id, 'Rejected')}>
                          <XCircle className="w-3 h-3 text-red-600" /> Reject
                        </Button>
                      )}
                      {m.alias !== 'Champion' && m.alias !== 'Production' && (
                        <Button variant="secondary" size="xs" disabled={busy === m.id} onClick={() => handlePromote(m.id, 'Champion')}>
                          Champion
                        </Button>
                      )}
                      {m.alias !== 'Production' && (
                        <Button variant="outline" size="xs" disabled={busy === m.id} onClick={() => handlePromote(m.id, 'Production')}>
                          Promote Prod
                        </Button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </div>
  );
}
