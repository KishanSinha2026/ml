import { useEffect, useState } from 'react';
import { PackageCheck, CheckCircle2, Plus, ShieldCheck, GitBranch, UploadCloud } from 'lucide-react';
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
  const [gitInfo, setGitInfo] = useState<{ available: boolean; branch: string; commit: string; remote: string } | null>(null);
  const [exportResult, setExportResult] = useState<{ file_path: string; pushed: boolean; message: string; command: string } | null>(null);

  useEffect(() => {
    if (!backendConnected) return;
    api.getGitStatus().then(setGitInfo).catch(() => setGitInfo(null));
  }, [backendConnected]);

  const handleExportGithub = async (commitAndPush: boolean) => {
    const reg = registeredModels[0];
    const job = experimentRuns[0];
    if (!reg && !job) {
      setFeedback({ ok: false, msg: 'Train or register a model first before exporting to GitHub.' });
      return;
    }
    setBusy(commitAndPush ? 'push' : 'export');
    setFeedback(null);
    setExportResult(null);
    try {
      const res = await api.exportToGithub({
        registered_model_id: reg?.id,
        training_job_id: reg ? undefined : job?.id,
        commit_and_push: commitAndPush,
      });
      setExportResult(res);
      setFeedback({ ok: true, msg: res.message });
    } catch (err) {
      setFeedback({ ok: false, msg: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusy(null);
    }
  };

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
                    <td className="px-2.5 py-2.5 text-right font-mono font-bold text-[#2563EB]">{m.r2.toFixed(3)}</td>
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

      {/* Development: MLflow <-> GitHub Model Card & Tag Sync */}
      <Card className="p-5 space-y-3 border-t-[3px] border-t-[#0F172A]">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-[14px] font-semibold text-[#0F172A] flex items-center gap-2">
              <GitBranch className="w-4 h-4 text-[#2563EB]" /> Development · MLflow ↔ GitHub Export
            </h3>
            <p className="text-[12px] text-[#64748B]">
              MLflow records git commit/branch/repo tags on the run; this exports a secret-free model card JSON (<code>models/exported/</code>) so only reproducible metadata is pushed to GitHub — never <code>.env</code> or keys.
            </p>
          </div>
          {gitInfo?.available && (
            <Badge tone="blue">
              {gitInfo.branch} · {gitInfo.commit}
            </Badge>
          )}
        </div>

        {gitInfo?.available && (
          <div className="text-[11.5px] font-mono text-[#475569] bg-slate-50 border border-[#E2E8F0] rounded-[7px] px-3 py-1.5 truncate">
            remote: {gitInfo.remote}
          </div>
        )}

        <div className="flex flex-wrap items-center gap-2">
          <Button
            variant="secondary"
            size="sm"
            disabled={!backendConnected || busy === 'export' || (registeredModels.length === 0 && experimentRuns.length === 0)}
            onClick={() => handleExportGithub(false)}
          >
            <GitBranch className="w-3.5 h-3.5" />
            {busy === 'export' ? 'Exporting & Tagging...' : 'Export Model Card & Tag MLflow'}
          </Button>
          <Button
            variant="primary"
            size="sm"
            disabled={!backendConnected || !gitInfo?.available || busy === 'push' || (registeredModels.length === 0 && experimentRuns.length === 0)}
            onClick={() => handleExportGithub(true)}
          >
            <UploadCloud className="w-3.5 h-3.5" />
            {busy === 'push' ? 'Pushing Model Card...' : 'Export & Push Model Card to GitHub'}
          </Button>
        </div>

        {exportResult && (
          <div className="space-y-2">
            <div className="text-[12px] text-[#334155]">
              Exported file: <code className="font-mono font-semibold text-[#2563EB]">{exportResult.file_path}</code>
            </div>
            <pre className="p-2.5 bg-slate-950 text-emerald-300 font-mono text-[11px] rounded-[8px] overflow-x-auto">
              {exportResult.command}
            </pre>
          </div>
        )}
      </Card>
    </div>
  );
}
