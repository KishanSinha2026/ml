import { PackageCheck, CheckCircle2, Plus, ShieldCheck } from 'lucide-react';
import { Badge, Button, Card, DemoBadge, InfoBanner } from '../../components/ui/primitives';
import { registerRealMlflowModel } from '../../services/apiClient';
import { useAutoMLStore } from '../../stores/useAutoMLStore';

export function ModelRegistryView({ embedded = false }: { embedded?: boolean }) {
  const {
    registeredModels,
    leaderboardModels,
    championModelId,
    datasetVersion,
    backendConnected,
    registerModel,
    approveRegisteredModel,
  } = useAutoMLStore();

  const champ = leaderboardModels.find((m) => m.id === championModelId) || leaderboardModels[0];

  const handleRegisterCurrent = async () => {
    let realVersion = `v${registeredModels.filter((r) => r.name === 'sales_tenure_predictor').length + 1}`;
    if (backendConnected && !champ.demoSource) {
      try {
        const res = await registerRealMlflowModel(champ.runId, 'sales_tenure_predictor', 'Candidate');
        realVersion = `v${res.version}`;
      } catch {
        // Fallback to local ref if artifact missing
      }
    }
    registerModel({
      id: `reg-${Date.now()}`,
      name: 'sales_tenure_predictor',
      version: realVersion,
      experimentId: champ.experimentId,
      runId: champ.runId,
      datasetVersion,
      algorithm: champ.name,
      alias: 'Candidate',
      approvalStatus: 'Pending Approval',
      owner: 'Prateek S.',
      r2: champ.r2,
      rmse: champ.rmse,
      mae: champ.mae,
      createdAt: new Date().toISOString().slice(0, 10),
      tags: ['regression', 'mlflow', champ.demoSource ? 'demo-ref' : 'real-sklearn'],
      limitations: champ.healthExplanation,
    });
  };

  return (
    <div className={embedded ? 'space-y-4' : 'p-5 space-y-4 max-w-[1440px] mx-auto'}>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <h2 className={embedded ? 'text-[15px] font-semibold' : 'text-[18px] font-semibold'}>
              MLflow Model Registry & Governance
            </h2>
            <DemoBadge />
          </div>
          <p className="text-[12.5px] text-[#64748B]">
            Track aliases (Candidate, Champion, Production) with ProvAI enterprise approval checkpoints.
          </p>
        </div>
        <Button variant="primary" size="sm" onClick={handleRegisterCurrent}>
          <Plus className="w-3.5 h-3.5" /> Register Active Candidate ({champ.name})
        </Button>
      </div>

      <InfoBanner tone="blue" className="flex items-center gap-2">
        <ShieldCheck className="w-4 h-4 shrink-0 text-blue-700" />
        <span>
          MLflow manages model versions, signatures, and artifacts. ProvAI enforces organization-level <strong>approval workflows</strong> before Production promotion.
        </span>
      </InfoBanner>

      <Card className="overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-[12px]">
            <thead>
              <tr className="bg-slate-50 border-b text-[10.5px] uppercase text-slate-500 font-semibold">
                <th className="px-3.5 py-2.5">Model / Version</th>
                <th className="px-2.5 py-2.5">Algorithm</th>
                <th className="px-2.5 py-2.5">Alias</th>
                <th className="px-2.5 py-2.5">Approval</th>
                <th className="px-2.5 py-2.5">Run & Dataset</th>
                <th className="px-2.5 py-2.5 text-right">R² / Score</th>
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
                    <div>{m.runId}</div>
                    <div>dataset {m.datasetVersion}</div>
                  </td>
                  <td className="px-2.5 py-2.5 text-right font-mono font-bold text-[#2563EB]">{m.r2.toFixed(3)}</td>
                  <td className="px-2.5 py-2.5 text-slate-600">{m.owner}</td>
                  <td className="px-3 py-2.5 text-right whitespace-nowrap space-x-1">
                    {m.alias !== 'Champion' && m.alias !== 'Production' && (
                      <Button variant="secondary" size="xs" onClick={() => approveRegisteredModel(m.id, 'Champion')}>
                        <CheckCircle2 className="w-3 h-3" /> Promote Champion
                      </Button>
                    )}
                    {m.alias !== 'Production' && (
                      <Button variant="outline" size="xs" onClick={() => approveRegisteredModel(m.id, 'Production')}>
                        Approve Prod
                      </Button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}
