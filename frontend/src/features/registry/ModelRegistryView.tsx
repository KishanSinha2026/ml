import { useState } from 'react';
import { PackageCheck, CheckCircle2, Plus, ShieldCheck } from 'lucide-react';
import { Badge, Button, Card, InfoBanner } from '../../components/ui/primitives';
import { api } from '../../services/apiClient';
import { useAutoMLStore } from '../../stores/useAutoMLStore';

export function ModelRegistryView({ embedded = false }: { embedded?: boolean }) {
  const {
    registeredModels,
    leaderboardModels,
    championModelId,
    experimentRuns,
    selectedTable,
    backendConnected,
    refreshModels,
  } = useAutoMLStore();

  const [busy, setBusy] = useState<string | null>(null);
  const [feedback, setFeedback] = useState<{ ok: boolean; msg: string } | null>(null);

  const champ = leaderboardModels.find((m) => m.id === championModelId) || leaderboardModels[0];
  const latestJob = experimentRuns[0];

  const handleRegisterCurrent = async () => {
    if (!champ || !latestJob) {
      setFeedback({ ok: false, msg: 'No real trained model run available to register. Complete a training run first.' });
      return;
    }
    setBusy('register');
    setFeedback(null);
    const dynamicModelName = `${(selectedTable || 'dataset').replace(/[^a-zA-Z0-9_]/g, '_')}_model`;
    try {
      const res = await api.registerModel({
        training_job_id: latestJob.id,
        run_id: champ.runId,
        model_name: dynamicModelName,
        alias: 'Candidate',
      });
      await refreshModels();
      setFeedback({ ok: true, msg: `Registered ${res.name} ${res.version} in MLflow Model Registry (alias: ${res.alias}).` });
    } catch (err) {
      setFeedback({ ok: false, msg: `Registration failed (nothing saved locally): ${err instanceof Error ? err.message : String(err)}` });
    } finally {
      setBusy(null);
    }
  };

  const handlePromote = async (id: string, alias: 'Champion' | 'Production') => {
    setBusy(id);
    setFeedback(null);
    try {
      await api.promoteModel(id, alias, `Approved in ProvAI UI -> ${alias}`);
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
            MLflow Model Registry & Governance
          </h2>
          <p className="text-[12.5px] text-[#64748B]">
            Real MLflow model versions and persistent aliases (Candidate, Champion, Production). No local record is ever created if MLflow fails.
          </p>
        </div>
        <Button
          variant="primary"
          size="sm"
          disabled={!backendConnected || !champ || !latestJob || busy === 'register'}
          onClick={handleRegisterCurrent}
        >
          <Plus className="w-3.5 h-3.5" />
          {busy === 'register' ? 'Registering in MLflow...' : champ ? `Register ${champ.name}` : 'Train a model first'}
        </Button>
      </div>

      {!backendConnected && (
        <InfoBanner tone="red">Backend unavailable. Start FastAPI and MLflow to manage registered models.</InfoBanner>
      )}
      {feedback && <InfoBanner tone={feedback.ok ? 'green' : 'red'}>{feedback.msg}</InfoBanner>}

      <InfoBanner tone="blue" className="flex items-center gap-2">
        <ShieldCheck className="w-4 h-4 shrink-0 text-blue-700" />
        <span>
          Every promotion updates the actual MLflow Registered Model alias and writes a persistent approval & audit log record.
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
                  <th className="px-2.5 py-2.5">Algorithm</th>
                  <th className="px-2.5 py-2.5">Alias</th>
                  <th className="px-2.5 py-2.5">Approval</th>
                  <th className="px-2.5 py-2.5">Run & Dataset</th>
                  <th className="px-2.5 py-2.5 text-right">CV R²</th>
                  <th className="px-2.5 py-2.5">Owner</th>
                  <th className="px-3 py-2.5 text-right">Actions</th>
                </tr>
              </thead>
              <tbody>
                {registeredModels.map((m) => (
                  <tr key={m.id} className="border-b last:border-b-0 border-slate-100 hover:bg-blue-50/20">
                    <td className="px-3.5 py-2.5">
                      <div className="flex items-center gap-1.5 font-mono font-semibold text-[#0F172A]">
                        <PackageCheck className="w-3.5 h-3.5 text-[#2563EB]" />
                        {m.name} <Badge tone="slate">{m.version}</Badge>
                      </div>
                      <div className="text-[11px] text-slate-500 mt-0.5 line-clamp-1 max-w-[280px]">{m.limitations}</div>
                    </td>
                    <td className="px-2.5 py-2.5 font-medium">{m.algorithm}</td>
                    <td className="px-2.5 py-2.5">
                      <Badge tone={m.alias === 'Production' ? 'green' : m.alias === 'Champion' ? 'blue' : 'slate'}>
                        {m.alias}
                      </Badge>
                    </td>
                    <td className="px-2.5 py-2.5">
                      <Badge tone={m.approvalStatus === 'Approved' ? 'green' : 'amber'}>
                        {m.approvalStatus}
                      </Badge>
                    </td>
                    <td className="px-2.5 py-2.5 font-mono text-[11px] text-slate-500">
                      <div>{m.runId.slice(0, 12)}</div>
                      <div>dataset {m.datasetVersion}</div>
                    </td>
                    <td className="px-2.5 py-2.5 text-right font-mono font-bold text-[#2563EB]">{m.r2?.toFixed(3) ?? 'N/A'}</td>
                    <td className="px-2.5 py-2.5 text-slate-600">{m.owner}</td>
                    <td className="px-3 py-2.5 text-right whitespace-nowrap space-x-1">
                      {m.alias !== 'Champion' && m.alias !== 'Production' && (
                        <Button variant="secondary" size="xs" disabled={busy === m.id} onClick={() => handlePromote(m.id, 'Champion')}>
                          <CheckCircle2 className="w-3 h-3" /> Promote Champion
                        </Button>
                      )}
                      {m.alias !== 'Production' && (
                        <Button variant="outline" size="xs" disabled={busy === m.id} onClick={() => handlePromote(m.id, 'Production')}>
                          Approve Prod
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
