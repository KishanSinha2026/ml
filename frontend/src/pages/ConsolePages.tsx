import { useNavigate } from 'react-router-dom';
import {
  ArrowRight,
  Database,
  FolderKanban,
  Server,
  ShieldCheck,
  Sparkles,
  CheckCircle2,
  Cpu,
} from 'lucide-react';
import { Badge, Button, Card, DemoBadge, MetricTile } from '../components/ui/primitives';
import { useAutoMLStore } from '../stores/useAutoMLStore';

export function OverviewPage() {
  const navigate = useNavigate();
  const {
    connections,
    experimentRuns,
    registeredModels,
    deployments,
    alerts,
    setWorkspaceAndStage,
    leaderboardModels,
  } = useAutoMLStore();

  const openStage = (stage: 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9) => {
    const ws =
      stage <= 3
        ? 'data-setup'
        : stage === 4
          ? 'data-intelligence'
          : stage <= 6
            ? 'training-studio'
            : stage === 7
              ? 'model-intelligence'
              : 'model-lifecycle';
    setWorkspaceAndStage(ws, stage);
    navigate('/workspace');
  };

  return (
    <div className="p-5 space-y-4 max-w-[1440px] mx-auto">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <h1 className="text-[19px] font-semibold text-[#0F172A]">ProvAI AutoML Overview</h1>
            <DemoBadge />
          </div>
          <p className="text-[12.5px] text-[#64748B]">
            Intelligent, explainable enterprise AutoML — diagnose data leakage, overfitting, bias–variance, and drift in one workflow.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Button variant="secondary" onClick={() => openStage(4)}>
            Data Intelligence
          </Button>
          <Button variant="primary" onClick={() => openStage(7)}>
            <Sparkles className="w-3.5 h-3.5" /> Open Model Intelligence
          </Button>
        </div>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3">
        <MetricTile label="Connected Sources" value={connections.length} sub="Read-only verified" tone="accent" />
        <MetricTile label="Experiment Runs" value={experimentRuns.length} sub="MLflow tracked" />
        <MetricTile label="Registered Models" value={registeredModels.length} sub="1 in Production" />
        <MetricTile label="Active Deployments" value={deployments.filter((d) => d.status === 'Running').length} tone="success" />
        <MetricTile label="Open Drift Alerts" value={alerts.filter((a) => a.status === 'Open').length} tone="warning" />
      </div>

      {/* Active Demo Scenario Card */}
      <Card className="p-4 border-t-[3px] border-t-[#2563EB]">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <div className="text-[10.5px] font-semibold uppercase tracking-wider text-slate-400">
              Active Demonstration Workflow
            </div>
            <h2 className="text-[15px] font-semibold text-[#0F172A] mt-0.5">
              PostgreSQL › sales › customers — Tenure Regression (600 rows × 8 cols)
            </h2>
            <p className="text-[12px] text-[#64748B] mt-1">
              Target: <code className="font-mono">tenure_months</code> · Leading candidate: <strong>{leaderboardModels[0]?.name}</strong> (Val R² {leaderboardModels[0]?.r2.toFixed(3)}, Gap {leaderboardModels[0]?.generalizationGap.toFixed(2)} — flagged for overfitting review)
            </p>
          </div>
          <Button variant="primary" size="sm" onClick={() => openStage(1)}>
            Start From Step 1 <ArrowRight className="w-3.5 h-3.5" />
          </Button>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-5 gap-2 mt-4">
          {[
            { label: '1. Data Setup', desc: 'Connectors & Schema', stage: 1 as const },
            { label: '2. Data Intelligence', desc: 'EDA, Corr, Leakage', stage: 4 as const },
            { label: '3. Training Studio', desc: 'Optuna & CV Runner', stage: 5 as const },
            { label: '4. Model Intelligence', desc: 'Health & Bias–Variance', stage: 7 as const },
            { label: '5. Model Lifecycle', desc: 'Registry & Drift', stage: 8 as const },
          ].map((w) => (
            <button
              key={w.label}
              type="button"
              onClick={() => openStage(w.stage)}
              className="p-3 rounded-[8px] border border-[#E2E8F0] bg-slate-50/70 hover:bg-white hover:border-[#2563EB] text-left transition-colors"
            >
              <div className="text-[12.5px] font-semibold text-[#0F172A]">{w.label}</div>
              <div className="text-[11px] text-[#64748B] mt-0.5">{w.desc}</div>
            </button>
          ))}
        </div>
      </Card>

      {/* Architecture Readiness Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <Card className="p-4 space-y-2">
          <div className="flex items-center gap-2 text-[13.5px] font-semibold">
            <Cpu className="w-4 h-4 text-[#2563EB]" /> MCP & Deterministic ML Architecture
          </div>
          <p className="text-[12px] text-[#64748B]">
            React UI → FastAPI Backend → AI Orchestrator → MCP Client → AutoML MCP Server → Deterministic Python Services → MLflow / Evidently / Celery.
          </p>
          <div className="flex flex-wrap gap-1.5 pt-1">
            <Badge tone="blue">Scikit-learn</Badge>
            <Badge tone="blue">XGBoost</Badge>
            <Badge tone="blue">LightGBM</Badge>
            <Badge tone="blue">CatBoost</Badge>
            <Badge tone="slate">Optuna</Badge>
            <Badge tone="slate">SHAP</Badge>
            <Badge tone="green">MLflow</Badge>
            <Badge tone="amber">Evidently</Badge>
          </div>
        </Card>
        <Card className="p-4 space-y-2">
          <div className="flex items-center gap-2 text-[13.5px] font-semibold">
            <ShieldCheck className="w-4 h-4 text-[#16A34A]" /> Enterprise Governance Guardrails
          </div>
          <ul className="text-[12px] text-[#64748B] space-y-1">
            <li className="flex items-center gap-1.5"><CheckCircle2 className="w-3.5 h-3.5 text-emerald-600" /> Read-only source database access enforced</li>
            <li className="flex items-center gap-1.5"><CheckCircle2 className="w-3.5 h-3.5 text-emerald-600" /> No raw rows or credentials sent to LLMs</li>
            <li className="flex items-center gap-1.5"><CheckCircle2 className="w-3.5 h-3.5 text-emerald-600" /> Human approval required for Champion & Prod deploy</li>
          </ul>
        </Card>
      </div>
    </div>
  );
}

export function ProjectsPage() {
  const navigate = useNavigate();
  const { setWorkspaceAndStage, workflowStatus, datasetVersion } = useAutoMLStore();
  return (
    <div className="p-5 space-y-4 max-w-[1440px] mx-auto">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-[18px] font-semibold">AutoML Projects</h1>
          <p className="text-[12.5px] text-[#64748B]">Resume incomplete workflows or inspect active ML initiatives.</p>
        </div>
        <Button variant="primary" size="sm" onClick={() => { setWorkspaceAndStage('data-setup', 1); navigate('/workspace'); }}>
          + New AutoML Project
        </Button>
      </div>
      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
        {[
          { name: 'Customer Tenure Regression', source: 'sales.customers', type: 'Regression', status: workflowStatus, ver: datasetVersion, stage: 7 as const },
          { name: 'Subscription Churn Scorer', source: 'sales.customers', type: 'Classification', status: 'Deployed', ver: 'v2.4', stage: 9 as const },
        ].map((p) => (
          <Card key={p.name} className="p-4 flex items-center justify-between gap-3">
            <div>
              <div className="flex items-center gap-2">
                <FolderKanban className="w-4 h-4 text-[#2563EB]" />
                <span className="font-semibold text-[13.5px]">{p.name}</span>
                <Badge tone={p.status === 'Deployed' ? 'green' : 'blue'}>{p.status}</Badge>
              </div>
              <div className="text-[12px] text-[#64748B] mt-1 font-mono">{p.source} · {p.type} · {p.ver}</div>
            </div>
            <Button variant="secondary" size="xs" onClick={() => { setWorkspaceAndStage(p.stage === 9 ? 'model-lifecycle' : 'model-intelligence', p.stage); navigate('/workspace'); }}>
              Open Studio
            </Button>
          </Card>
        ))}
      </div>
    </div>
  );
}

export function DataAssetsPage() {
  const navigate = useNavigate();
  const { datasetName, datasetVersion, setWorkspaceAndStage } = useAutoMLStore();
  return (
    <div className="p-5 space-y-4 max-w-[1440px] mx-auto">
      <div className="flex items-center justify-between">
        <h1 className="text-[18px] font-semibold">Data Assets & Snapshots</h1>
        <Button variant="primary" size="sm" onClick={() => { setWorkspaceAndStage('data-setup', 2); navigate('/workspace'); }}>
          + Create Snapshot
        </Button>
      </div>
      <Card className="p-4">
        <table className="w-full text-left text-[12px]">
          <thead className="border-b text-[10.5px] uppercase text-slate-500 font-semibold">
            <tr>
              <th className="pb-2">Asset Name</th>
              <th className="pb-2">Source</th>
              <th className="pb-2">Version</th>
              <th className="pb-2">Dimensions</th>
              <th className="pb-2">Access</th>
            </tr>
          </thead>
          <tbody>
            <tr className="border-b border-slate-100">
              <td className="py-2.5 font-mono font-semibold flex items-center gap-1.5"><Database className="w-3.5 h-3.5 text-[#2563EB]" />{datasetName}</td>
              <td className="py-2.5 font-mono">prod-db.sales.customers</td>
              <td className="py-2.5 font-mono"><Badge tone="blue">{datasetVersion}</Badge></td>
              <td className="py-2.5 tabular-nums">600 rows × 8 cols</td>
              <td className="py-2.5"><Badge tone="green">Read-Only Snapshot</Badge></td>
            </tr>
          </tbody>
        </table>
      </Card>
    </div>
  );
}

export function TrainingJobsPage() {
  const navigate = useNavigate();
  const { experimentRuns, setWorkspaceAndStage } = useAutoMLStore();
  return (
    <div className="p-5 space-y-4 max-w-[1440px] mx-auto">
      <div className="flex items-center justify-between">
        <h1 className="text-[18px] font-semibold">Training Jobs (Celery CPU Workers)</h1>
        <Button variant="primary" size="sm" onClick={() => { setWorkspaceAndStage('training-studio', 6); navigate('/workspace'); }}>
          Open Live Runner
        </Button>
      </div>
      <Card className="overflow-hidden">
        <table className="w-full text-left text-[12px]">
          <thead className="bg-slate-50 border-b text-[10.5px] uppercase text-slate-500 font-semibold">
            <tr>
              <th className="px-3.5 py-2.5">Job / Run</th>
              <th className="px-2.5 py-2.5">Status</th>
              <th className="px-2.5 py-2.5">Models</th>
              <th className="px-2.5 py-2.5">Duration</th>
              <th className="px-2.5 py-2.5">Best R²</th>
            </tr>
          </thead>
          <tbody>
            {experimentRuns.map((r) => (
              <tr key={r.id} className="border-b last:border-b-0 border-slate-100">
                <td className="px-3.5 py-2.5 font-medium">{r.label}</td>
                <td className="px-2.5 py-2.5"><Badge tone="green">Succeeded</Badge></td>
                <td className="px-2.5 py-2.5 font-mono">{r.models.length}</td>
                <td className="px-2.5 py-2.5 font-mono">{r.durationMs} ms</td>
                <td className="px-2.5 py-2.5 font-mono font-bold text-[#2563EB]">{r.bestR2.toFixed(3)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Card>
    </div>
  );
}

export function ComputePage() {
  return (
    <div className="p-5 space-y-4 max-w-[1440px] mx-auto">
      <h1 className="text-[18px] font-semibold">CPU Compute Profiles</h1>
      <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
        {[
          { name: 'Small CPU', spec: '2 vCPU · 4 GB RAM', workers: '2 active workers', status: 'Healthy' },
          { name: 'Medium CPU', spec: '4 vCPU · 8 GB RAM', workers: '4 active workers', status: 'Healthy' },
          { name: 'Large CPU', spec: '8 vCPU · 32 GB RAM', workers: '1 standby pool', status: 'Idle' },
        ].map((p) => (
          <Card key={p.name} className="p-4 space-y-1.5">
            <div className="flex items-center justify-between">
              <span className="font-semibold flex items-center gap-1.5"><Server className="w-4 h-4 text-[#2563EB]" />{p.name}</span>
              <Badge tone="green">{p.status}</Badge>
            </div>
            <div className="font-mono text-[12px] text-[#2563EB]">{p.spec}</div>
            <div className="text-[11.5px] text-[#64748B]">{p.workers} · CPU-only (no GPU workloads)</div>
          </Card>
        ))}
      </div>
    </div>
  );
}

export function SettingsPage() {
  const { organization } = useAutoMLStore();
  return (
    <div className="p-5 space-y-4 max-w-[1000px] mx-auto">
      <h1 className="text-[18px] font-semibold">Enterprise Settings & Governance</h1>
      <Card className="p-4 space-y-3 text-[12.5px]">
        <div className="flex justify-between py-2 border-b border-slate-100">
          <span className="font-medium">Active Organization</span>
          <span className="text-slate-600">{organization}</span>
        </div>
        <div className="flex justify-between py-2 border-b border-slate-100">
          <span className="font-medium">MCP Server Transport</span>
          <Badge tone="blue">Streamable HTTP (Phase 4 backend target)</Badge>
        </div>
        <div className="flex justify-between py-2 border-b border-slate-100">
          <span className="font-medium">LLM Data Policy</span>
          <Badge tone="green">Metadata & Aggregates Only (PII Redacted)</Badge>
        </div>
        <div className="flex justify-between py-2">
          <span className="font-medium">Production Approval Gate</span>
          <Badge tone="green">Mandatory Human Sign-off</Badge>
        </div>
      </Card>
    </div>
  );
}
