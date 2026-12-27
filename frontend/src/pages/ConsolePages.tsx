import { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  ChevronRight,
  Database,
  Server,
  Target,
  Layers,
  Check,
  Search,
  Landmark,
  Shield,
  Heart,
  FlaskConical,
  ShoppingCart,
  Factory,
  Truck,
  Signal,
  Zap,
  Lock,
  Home,
  Sprout,
} from 'lucide-react';
import { Badge, Button, Card } from '../components/ui/primitives';
import { API_BASE, MLFLOW_UI_BASE } from '../services/apiClient';
import { useAutoMLStore } from '../stores/useAutoMLStore';
import type { MLCategory } from '../types/automl';
import { cn } from '../utils/cn';

const INDUSTRIES = [
  { id: 'banking', name: 'Banking & Finance', desc: 'Credit, fraud, treasury and customer models for lenders and banks.', icon: Landmark, defaultCat: 'classification' as MLCategory, domain: 'Finance' },
  { id: 'insurance', name: 'Insurance', desc: 'Claims, underwriting and policyholder retention models.', icon: Shield, defaultCat: 'classification' as MLCategory, domain: 'Insurance' },
  { id: 'healthcare', name: 'Healthcare', desc: 'Patient outcomes, capacity planning and revenue cycle models.', icon: Heart, defaultCat: 'classification' as MLCategory, domain: 'Healthcare' },
  { id: 'pharma', name: 'Pharmaceuticals', desc: 'Trial operations, supply planning and commercial analytics models.', icon: FlaskConical, defaultCat: 'regression' as MLCategory, domain: 'Pharma' },
  { id: 'retail', name: 'Retail & E-commerce', desc: 'Demand, pricing, personalization and customer lifetime value models.', icon: ShoppingCart, defaultCat: 'regression' as MLCategory, domain: 'Retail' },
  { id: 'manufacturing', name: 'Manufacturing', desc: 'Production, maintenance and quality models for plants.', icon: Factory, defaultCat: 'anomaly_detection' as MLCategory, domain: 'Manufacturing' },
  { id: 'supply', name: 'Supply Chain & Logistics', desc: 'Delivery, routing, inventory and supplier models.', icon: Truck, defaultCat: 'forecasting' as MLCategory, domain: 'Logistics' },
  { id: 'telecom', name: 'Telecommunications', desc: 'Network, churn and subscriber value models.', icon: Signal, defaultCat: 'classification' as MLCategory, domain: 'Telecom' },
  { id: 'energy', name: 'Energy & Utilities', desc: 'Load, outage and asset models for utilities.', icon: Zap, defaultCat: 'forecasting' as MLCategory, domain: 'Energy' },
  { id: 'cyber', name: 'IT & Cybersecurity', desc: 'Threat, incident and capacity models for technology teams.', icon: Lock, defaultCat: 'anomaly_detection' as MLCategory, domain: 'Security' },
  { id: 'realestate', name: 'Real Estate', desc: 'Valuation, leasing and occupancy models.', icon: Home, defaultCat: 'regression' as MLCategory, domain: 'Real Estate' },
  { id: 'agri', name: 'Agriculture', desc: 'Yield, crop health and input planning models.', icon: Sprout, defaultCat: 'regression' as MLCategory, domain: 'Agriculture' },
];

const GENERIC_SUPERVISED: Array<{ id: MLCategory; name: string; desc: string; example: string }> = [
  { id: 'regression', name: 'Regression', desc: 'Predict a continuous numerical value.', example: 'e.g. Revenue, tenure, house price' },
  { id: 'classification', name: 'Classification', desc: 'Predict discrete classes or probabilities.', example: 'e.g. Churn, default, fraud flag' },
  { id: 'forecasting', name: 'Forecasting', desc: 'Predict future values across time.', example: 'e.g. Monthly demand, load forecast' },
];

const GENERIC_UNSUPERVISED: Array<{ id: MLCategory; name: string; desc: string; example: string }> = [
  { id: 'clustering', name: 'Clustering', desc: 'Group similar records without a target.', example: 'e.g. Customer segments, store groups' },
  { id: 'anomaly_detection', name: 'Anomaly Detection', desc: 'Find records that do not look normal.', example: 'e.g. Unusual transactions, sensor faults' },
  { id: 'recommendation', name: 'Recommendation', desc: 'Suggest the next item for each user.', example: 'e.g. Next best product, similar items' },
  { id: 'association_rules', name: 'Association Rules', desc: 'Find which items occur together (Apriori).', example: 'e.g. Products bought together, rule lift' },
];

export function OverviewPage() {
  const navigate = useNavigate();
  const {
    experimentRuns,
    registeredModels,
    deployments,
    alerts,
    isTraining,
    setWorkspaceAndStage,
  } = useAutoMLStore();

  const openAlerts = alerts.filter((a) => a.status === 'Open').length;
  const liveDeployments = deployments.filter((d) => d.status === 'Running').length;

  const startWizard = (stage: 1 | 2 | 3 | 4 | 5 | 6 | 7 = 1) => {
    const ws =
      stage <= 2
        ? 'data-setup'
        : stage <= 5
          ? 'data-intelligence'
          : stage === 6
            ? 'training-studio'
            : 'model-intelligence';
    setWorkspaceAndStage(ws, stage);
    navigate('/workspace');
  };

  const kpis = [
    { label: 'Industries', value: INDUSTRIES.length, sub: 'Ready presets' },
    { label: 'Generic ML Categories', value: 6, sub: 'Supervised & unsupervised' },
    { label: 'Experiment Runs', value: experimentRuns.length, sub: 'MLflow tracked' },
    { label: 'Training Jobs', value: isTraining ? 1 : 0, sub: 'running now' },
    { label: 'Registered Models', value: registeredModels.length, sub: 'in the registry' },
    { label: 'Production Deployments', value: liveDeployments, sub: 'live endpoints' },
    { label: 'Models Requiring Attention', value: openAlerts, sub: 'open alerts' },
  ];

  return (
    <div className="p-6 space-y-5 max-w-[1480px] mx-auto w-full">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-[22px] font-bold text-[#0F172A] tracking-tight">AutoML Studio</h1>
          <p className="text-[13px] text-[#64748B]">
            Build, evaluate, register, deploy and monitor machine learning models without writing code.
          </p>
        </div>
        <Button variant="primary" size="md" onClick={() => navigate('/create')}>
          + Create Experiment
        </Button>
      </div>

      {/* KPI Row matching AutoML Studio V2 screenshot */}
      <div className="grid grid-cols-2 sm:grid-cols-4 xl:grid-cols-7 gap-3">
        {kpis.map((k) => (
          <div
            key={k.label}
            className="bg-white border border-[#E2E8F0] rounded-[12px] p-4 shadow-subtle"
          >
            <div className="text-[11.5px] font-medium text-[#64748B] leading-tight min-h-[28px]">
              {k.label}
            </div>
            <div className="text-[24px] font-bold text-[#0F172A] tabular-nums mt-1 leading-none">
              {k.value}
            </div>
            <div className="text-[11.5px] text-[#64748B] mt-1.5">{k.sub}</div>
          </div>
        ))}
      </div>

      {/* 3 Entry Cards A / B / C */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <Card className="p-5 flex flex-col justify-between gap-4">
          <div className="space-y-2.5">
            <div className="flex items-center gap-2.5">
              <span className="w-7 h-7 rounded-[7px] bg-blue-50 text-[#2563EB] font-bold text-[12.5px] flex items-center justify-center">A</span>
              <h2 className="text-[15px] font-bold text-[#0F172A]">Explore Business Models</h2>
            </div>
            <p className="text-[12.5px] text-[#64748B]">
              Pick an industry preset and configure an experiment around a real business objective.
            </p>
            <div className="flex flex-wrap items-center gap-1 text-[11px] text-[#475569]">
              {['Industry', 'Template', 'Upload CSV', 'Validate', 'Features', 'Train'].map((step, i, arr) => (
                <span key={step} className="inline-flex items-center gap-1">
                  <span className="px-2 py-0.5 rounded bg-slate-100 border border-slate-200">{step}</span>
                  {i < arr.length - 1 && <span className="text-slate-300">→</span>}
                </span>
              ))}
            </div>
          </div>
          <Button variant="primary" className="w-full" onClick={() => navigate('/industries')}>
            Explore Business Models
          </Button>
        </Card>

        <Card className="p-5 flex flex-col justify-between gap-4">
          <div className="space-y-2.5">
            <div className="flex items-center gap-2.5">
              <span className="w-7 h-7 rounded-[7px] bg-blue-50 text-[#2563EB] font-bold text-[12.5px] flex items-center justify-center">B</span>
              <h2 className="text-[15px] font-bold text-[#0F172A]">Build a Generic Model</h2>
            </div>
            <p className="text-[12.5px] text-[#64748B]">
              Select an ML problem type and configure a custom experiment on your uploaded CSV.
            </p>
            <div className="flex flex-wrap items-center gap-1 text-[11px] text-[#475569]">
              {['ML Category', 'Upload CSV', 'Validate', 'Features', 'Preprocess', 'Train'].map((step, i, arr) => (
                <span key={step} className="inline-flex items-center gap-1">
                  <span className="px-2 py-0.5 rounded bg-slate-100 border border-slate-200">{step}</span>
                  {i < arr.length - 1 && <span className="text-slate-300">→</span>}
                </span>
              ))}
            </div>
          </div>
          <Button variant="primary" className="w-full" onClick={() => navigate('/generic-models')}>
            Build a Generic Model
          </Button>
        </Card>

        <Card className="p-5 flex flex-col justify-between gap-4">
          <div className="space-y-2.5">
            <div className="flex items-center gap-2.5">
              <span className="w-7 h-7 rounded-[7px] bg-blue-50 text-[#2563EB] font-bold text-[12.5px] flex items-center justify-center">C</span>
              <h2 className="text-[15px] font-bold text-[#0F172A]">Discover Models from Data</h2>
            </div>
            <p className="text-[12.5px] text-[#64748B]">
              Upload your CSV first, run validation &amp; profiling, then select features and train.
            </p>
            <div className="flex flex-wrap items-center gap-1 text-[11px] text-[#475569]">
              {['Upload CSV', 'Validation', 'Features', 'Preprocess', 'Evaluate'].map((step, i, arr) => (
                <span key={step} className="inline-flex items-center gap-1">
                  <span className="px-2 py-0.5 rounded bg-slate-100 border border-slate-200">{step}</span>
                  {i < arr.length - 1 && <span className="text-slate-300">→</span>}
                </span>
              ))}
            </div>
          </div>
          <Button variant="primary" className="w-full" onClick={() => startWizard(2)}>
            Discover Models from Data
          </Button>
        </Card>
      </div>

      {/* Recent experiments + Quick actions */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
        <Card className="lg:col-span-8 p-5 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-[15px] font-bold text-[#0F172A]">Recent experiments</h3>
            <button type="button" onClick={() => navigate('/projects')} className="text-[12.5px] font-semibold text-[#2563EB] hover:underline">
              View all
            </button>
          </div>
          {experimentRuns.length === 0 ? (
            <div className="py-8 text-center text-[13px] text-[#64748B] border border-dashed border-[#E2E8F0] rounded-[8px]">
              No completed experiments yet. Click <strong>Create Experiment</strong> to upload a CSV and train real models.
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-[12.5px]">
                <thead>
                  <tr className="border-b border-[#E2E8F0] text-[11.5px] text-[#64748B] font-semibold">
                    <th className="py-2 pr-3">Experiment</th>
                    <th className="py-2 px-2">Best Model</th>
                    <th className="py-2 px-2">Val R²</th>
                    <th className="py-2 px-2">Status</th>
                    <th className="py-2 pl-2">Updated</th>
                  </tr>
                </thead>
                <tbody>
                  {experimentRuns.slice(0, 6).map((r) => (
                    <tr
                      key={r.id}
                      onClick={() => startWizard(7)}
                      className="border-b last:border-b-0 border-slate-100 hover:bg-slate-50 cursor-pointer"
                    >
                      <td className="py-2.5 pr-3">
                        <div className="font-semibold text-[#0F172A]">{r.label}</div>
                        <div className="text-[11px] font-mono text-[#64748B]">{r.id}</div>
                      </td>
                      <td className="py-2.5 px-2 text-[#334155]">{r.bestModel}</td>
                      <td className="py-2.5 px-2 font-mono font-semibold text-[#2563EB]">{typeof r.bestR2 === 'number' ? r.bestR2.toFixed(3) : 'N/A'}</td>
                      <td className="py-2.5 px-2"><Badge tone="green">Evaluated</Badge></td>
                      <td className="py-2.5 pl-2 text-[#64748B] text-[12px]">{r.createdAt}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Card>

        <Card className="lg:col-span-4 p-5 space-y-2.5">
          <h3 className="text-[15px] font-bold text-[#0F172A] mb-1">Quick actions</h3>
          {[
            { label: 'Create an experiment', onClick: () => navigate('/create') },
            { label: 'Upload CSV dataset', onClick: () => startWizard(2) },
            { label: 'Browse generic models', onClick: () => navigate('/generic-models') },
            { label: 'Compare experiments', onClick: () => navigate('/experiments') },
            { label: 'Open monitoring alerts', onClick: () => navigate('/monitoring') },
          ].map((a) => (
            <button
              key={a.label}
              type="button"
              onClick={a.onClick}
              className="w-full flex items-center justify-between px-4 py-2.5 rounded-[9px] border border-[#E2E8F0] bg-white hover:bg-slate-50 text-[13px] font-semibold text-[#0F172A] transition-colors"
            >
              <span>{a.label}</span>
              <ChevronRight className="w-4 h-4 text-slate-400" />
            </button>
          ))}
        </Card>
      </div>

      {/* Bottom 2 cards matching screenshot */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <Card className="p-5 space-y-2">
          <div className="flex items-center justify-between">
            <h3 className="text-[14.5px] font-bold text-[#0F172A]">Running training jobs</h3>
            <button type="button" onClick={() => navigate('/training-jobs')} className="text-[12px] font-semibold text-[#2563EB] hover:underline">
              All jobs
            </button>
          </div>
          <p className="text-[12.5px] text-[#64748B]">
            {isTraining ? 'A live AutoML training job is currently executing.' : 'No jobs are running.'}
          </p>
        </Card>

        <Card className="p-5 space-y-2">
          <div className="flex items-center justify-between">
            <h3 className="text-[14.5px] font-bold text-[#0F172A]">Recently registered models</h3>
            <button type="button" onClick={() => navigate('/registry')} className="text-[12px] font-semibold text-[#2563EB] hover:underline">
              Registry
            </button>
          </div>
          {registeredModels.length === 0 ? (
            <p className="text-[12.5px] text-[#64748B]">Nothing registered yet.</p>
          ) : (
            <div className="space-y-1.5">
              {registeredModels.slice(0, 3).map((m) => (
                <div key={m.id} className="flex items-center justify-between text-[12.5px]">
                  <span className="font-mono font-semibold text-[#0F172A]">{m.name} v{m.version}</span>
                  <Badge tone={m.alias === 'Production' ? 'green' : 'blue'}>{m.alias}</Badge>
                </div>
              ))}
            </div>
          )}
        </Card>
      </div>
    </div>
  );
}

export function CreateExperimentPage() {
  const navigate = useNavigate();
  const { modelName, selectedTable, activeStage, setWorkspaceAndStage, setMLCategory } = useAutoMLStore();

  const launch = (stage: 1 | 2 = 1) => {
    setWorkspaceAndStage('data-setup', stage);
    navigate('/workspace');
  };

  return (
    <div className="p-6 space-y-5 max-w-[1440px] mx-auto w-full">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-[22px] font-bold text-[#0F172A]">Create Experiment</h1>
          <p className="text-[13px] text-[#64748B]">
            Start from a business problem, an ML problem type, or upload your CSV directly.
          </p>
        </div>
        <Button
          variant="primary"
          size="md"
          onClick={() => {
            setMLCategory('regression');
            launch(1);
          }}
        >
          Quick start: New Regression
        </Button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <Card className="p-5 flex flex-col justify-between gap-4">
          <div className="space-y-2">
            <span className="w-7 h-7 rounded-[7px] bg-blue-50 text-[#2563EB] font-bold text-[12.5px] inline-flex items-center justify-center">A</span>
            <h2 className="text-[15px] font-bold text-[#0F172A]">Explore Business Models</h2>
            <p className="text-[12.5px] text-[#64748B]">Industry → Model Template → Upload CSV → Validate → Features → Train.</p>
          </div>
          <Button variant="secondary" className="w-full" onClick={() => navigate('/industries')}>
            Explore Industries
          </Button>
        </Card>
        <Card className="p-5 flex flex-col justify-between gap-4">
          <div className="space-y-2">
            <span className="w-7 h-7 rounded-[7px] bg-blue-50 text-[#2563EB] font-bold text-[12.5px] inline-flex items-center justify-center">B</span>
            <h2 className="text-[15px] font-bold text-[#0F172A]">Build a Generic Model</h2>
            <p className="text-[12.5px] text-[#64748B]">ML Category → Upload CSV → Validation → Features → Preprocess → Train.</p>
          </div>
          <Button variant="secondary" className="w-full" onClick={() => navigate('/generic-models')}>
            Choose ML category
          </Button>
        </Card>
        <Card className="p-5 flex flex-col justify-between gap-4">
          <div className="space-y-2">
            <span className="w-7 h-7 rounded-[7px] bg-blue-50 text-[#2563EB] font-bold text-[12.5px] inline-flex items-center justify-center">C</span>
            <h2 className="text-[15px] font-bold text-[#0F172A]">Discover Models from Data</h2>
            <p className="text-[12.5px] text-[#64748B]">Upload CSV → Profiling &amp; Checks → Feature Selection → Preprocessing → Train.</p>
          </div>
          <Button variant="secondary" className="w-full" onClick={() => launch(2)}>
            Upload a CSV dataset
          </Button>
        </Card>
      </div>

      {/* Resume active workspace session */}
      <Card className="p-5 space-y-3">
        <div className="flex items-center justify-between">
          <h3 className="text-[15px] font-bold text-[#0F172A]">Resume current draft</h3>
          <span className="text-[12px] text-[#64748B]">Step {activeStage} of 9</span>
        </div>
        <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-slate-100">
          <div>
            <div className="text-[14px] font-semibold text-[#0F172A]">{modelName || 'Untitled Experiment'}</div>
            <div className="text-[12px] text-[#64748B] font-mono">Source: {selectedTable || 'Not uploaded yet'}</div>
            <div className="flex items-center gap-1 mt-2">
              {[1, 2, 3, 4, 5, 6, 7, 8, 9].map((n) => (
                <span
                  key={n}
                  className={cn(
                    'h-1.5 w-6 rounded-full',
                    n < activeStage ? 'bg-[#2563EB]' : n === activeStage ? 'bg-amber-400' : 'bg-slate-200'
                  )}
                />
              ))}
            </div>
          </div>
          <Button variant="primary" onClick={() => navigate('/workspace')}>
            Resume at Step {activeStage}
          </Button>
        </div>
      </Card>
    </div>
  );
}

export function ExploreIndustriesPage() {
  const navigate = useNavigate();
  const [search, setSearch] = useState('');
  const [newName, setNewName] = useState('');
  const [newDesc, setNewDesc] = useState('');
  const [customCategories, setCustomCategories] = useState<Array<{ id: string; name: string; domain: string; desc: string; defaultCat: 'regression' | 'classification' }>>(() => {
    try {
      const saved = localStorage.getItem('provai_custom_industries');
      return saved ? JSON.parse(saved) : [];
    } catch {
      return [];
    }
  });
  const { connections, datasetRows, experimentRuns, setModelMeta, setMLCategory, setWorkspaceAndStage } = useAutoMLStore();
  const hasData = connections.length > 0 || datasetRows.length > 0 || experimentRuns.length > 0;

  const allIndustries = [
    ...customCategories.map((c) => ({ ...c, icon: Layers })),
    ...INDUSTRIES,
  ];
  const filtered = allIndustries.filter(
    (ind) =>
      ind.name.toLowerCase().includes(search.toLowerCase()) ||
      ind.desc.toLowerCase().includes(search.toLowerCase())
  );

  const handleCreateCategory = () => {
    const trimmed = newName.trim();
    if (!trimmed) return;
    const entry = {
      id: `custom-${Date.now()}`,
      name: trimmed,
      domain: trimmed,
      desc: newDesc.trim() || `Custom industry category for ${trimmed} datasets.`,
      defaultCat: 'regression' as const,
    };
    const next = [entry, ...customCategories];
    setCustomCategories(next);
    try {
      localStorage.setItem('provai_custom_industries', JSON.stringify(next));
    } catch {
      // ignore quota errors
    }
    setNewName('');
    setNewDesc('');
  };

  return (
    <div className="p-6 space-y-5 max-w-[1480px] mx-auto w-full">
      <div>
        <div className="flex items-center gap-2.5">
          <h1 className="text-[22px] font-bold text-[#0F172A]">Explore Industries</h1>
          {hasData && <Badge tone="blue">{allIndustries.length} categories</Badge>}
        </div>
        <p className="text-[13px] text-[#64748B]">
          {hasData
            ? 'Pick an industry category or create a new one for your active dataset.'
            : 'Add or upload a dataset first to unlock industry presets and create custom categories.'}
        </p>
      </div>

      {!hasData ? (
        <Card className="p-10 text-center space-y-3">
          <div className="w-11 h-11 rounded-[10px] bg-slate-100 text-slate-400 flex items-center justify-center mx-auto">
            <Layers className="w-5 h-5" />
          </div>
          <h2 className="text-[15px] font-semibold text-[#0F172A]">No datasets added yet</h2>
          <p className="text-[12.5px] text-[#64748B] max-w-md mx-auto">
            Explore Industries stays empty until you connect a database or upload a CSV dataset.
          </p>
          <div className="pt-1">
            <Button
              variant="primary"
              onClick={() => {
                setWorkspaceAndStage('data-setup', 2);
                navigate('/workspace');
              }}
            >
              Add Dataset
            </Button>
          </div>
        </Card>
      ) : (
        <>
          <Card className="p-4 flex flex-wrap items-end gap-3">
            <div className="flex-1 min-w-[200px]">
              <label className="text-[11.5px] font-medium text-[#475569]">Create new industry category (e.g., Grocery)</label>
              <input
                type="text"
                value={newName}
                onChange={(e) => setNewName(e.target.value)}
                placeholder="e.g. Grocery"
                className="mt-1 w-full px-3 py-1.5 bg-white border border-[#E2E8F0] rounded-[8px] text-[13px] focus:outline-none focus:border-[#2563EB]"
              />
            </div>
            <div className="flex-[2] min-w-[240px]">
              <label className="text-[11.5px] font-medium text-[#475569]">Description (optional)</label>
              <input
                type="text"
                value={newDesc}
                onChange={(e) => setNewDesc(e.target.value)}
                placeholder="Demand forecasting, pricing, or shrinkage models"
                className="mt-1 w-full px-3 py-1.5 bg-white border border-[#E2E8F0] rounded-[8px] text-[13px] focus:outline-none focus:border-[#2563EB]"
              />
            </div>
            <Button variant="primary" disabled={!newName.trim()} onClick={handleCreateCategory}>
              + Create Category
            </Button>
          </Card>

          <div className="relative max-w-[340px]">
            <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search industries"
              className="w-full pl-9 pr-3 py-2 bg-white border border-[#E2E8F0] rounded-[8px] text-[13px] focus:outline-none focus:border-[#2563EB]"
            />
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            {filtered.map((ind) => {
              const Icon = ind.icon;
              return (
                <Card key={ind.id} className="p-5 flex flex-col justify-between gap-4">
                  <div className="space-y-2.5">
                    <div className="w-9 h-9 rounded-[8px] bg-blue-50 text-[#2563EB] flex items-center justify-center">
                      <Icon className="w-4.5 h-4.5" />
                    </div>
                    <div>
                      <h3 className="text-[14.5px] font-bold text-[#0F172A]">{ind.name}</h3>
                      <p className="text-[12px] text-[#64748B] mt-1 leading-relaxed">{ind.desc}</p>
                    </div>
                    <div className="text-[11px] font-medium text-[#475569] capitalize">
                      Default: {ind.defaultCat.replace('_', ' ')}
                    </div>
                  </div>
                  <Button
                    variant="primary"
                    className="w-full"
                    onClick={() => {
                      setMLCategory(ind.defaultCat);
                      setModelMeta({ businessDomain: ind.domain, modelName: `${ind.name} - V1` });
                      setWorkspaceAndStage('data-setup', 1);
                      navigate('/workspace');
                    }}
                  >
                    Explore Models
                  </Button>
                </Card>
              );
            })}
          </div>
        </>
      )}
    </div>
  );
}

export function GenericModelsPage() {
  const navigate = useNavigate();
  const { paradigm, mlCategory, setParadigm, setMLCategory, setModelMeta, setCategoryLockedFromGeneric, setWorkspaceAndStage } = useAutoMLStore();
  const cats = paradigm === 'supervised' ? GENERIC_SUPERVISED : GENERIC_UNSUPERVISED;

  return (
    <div className="p-6 space-y-5 max-w-[1440px] mx-auto w-full">
      <div>
        <h1 className="text-[22px] font-bold text-[#0F172A]">Generic AutoML Models</h1>
        <p className="text-[13px] text-[#64748B]">
          Start from the kind of machine learning problem. The experiment wizard configures itself for the category you choose.
        </p>
      </div>

      <div className="space-y-3">
        <div className="flex items-center gap-2 text-[14px] font-bold text-[#0F172A]">
          <span className="w-6 h-6 rounded-full bg-[#2563EB] text-white text-[12px] flex items-center justify-center">1</span>
          What kind of problem do you have?
        </div>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <button
            type="button"
            onClick={() => setParadigm('supervised')}
            className={cn(
              'text-left p-5 rounded-[12px] border flex items-start gap-3.5 transition-all',
              paradigm === 'supervised'
                ? 'border-[#2563EB] bg-white ring-2 ring-blue-500/15'
                : 'border-[#E2E8F0] bg-slate-50/70 hover:bg-white'
            )}
          >
            <div className={cn('w-10 h-10 rounded-[9px] flex items-center justify-center shrink-0', paradigm === 'supervised' ? 'bg-[#2563EB] text-white' : 'bg-slate-200 text-slate-600')}>
              <Target className="w-5 h-5" />
            </div>
            <div>
              <div className="text-[14.5px] font-bold text-[#0F172A]">Supervised <span className="ml-1 text-[11px] font-semibold px-2 py-0.5 rounded-full bg-slate-100 text-slate-600">3</span></div>
              <div className="text-[12.5px] font-semibold text-[#334155]">I know the answer for past records</div>
              <div className="text-[12px] text-[#64748B] mt-0.5">Your data has a target column (Y) to learn from.</div>
            </div>
          </button>

          <button
            type="button"
            onClick={() => setParadigm('unsupervised')}
            className={cn(
              'text-left p-5 rounded-[12px] border flex items-start gap-3.5 transition-all',
              paradigm === 'unsupervised'
                ? 'border-[#2563EB] bg-white ring-2 ring-blue-500/15'
                : 'border-[#E2E8F0] bg-slate-50/70 hover:bg-white'
            )}
          >
            <div className={cn('w-10 h-10 rounded-[9px] flex items-center justify-center shrink-0', paradigm === 'unsupervised' ? 'bg-[#2563EB] text-white' : 'bg-slate-200 text-slate-600')}>
              <Layers className="w-5 h-5" />
            </div>
            <div>
              <div className="text-[14.5px] font-bold text-[#0F172A]">Unsupervised <span className="ml-1 text-[11px] font-semibold px-2 py-0.5 rounded-full bg-slate-100 text-slate-600">3</span></div>
              <div className="text-[12.5px] font-semibold text-[#334155]">I want to discover patterns</div>
              <div className="text-[12px] text-[#64748B] mt-0.5">No target column needed. Find groups, outliers, or recommendations.</div>
            </div>
          </button>
        </div>
      </div>

      <div className="space-y-3">
        <div className="flex items-center gap-2 text-[14px] font-bold text-[#0F172A]">
          <span className="w-6 h-6 rounded-full bg-[#2563EB] text-white text-[12px] flex items-center justify-center">2</span>
          Choose a {paradigm} category
        </div>
        <div className={cn('grid grid-cols-1 gap-4', cats.length > 3 ? 'md:grid-cols-2 lg:grid-cols-4' : 'md:grid-cols-3')}>
          {cats.map((c) => {
            const active = mlCategory === c.id;
            return (
              <Card
                key={c.id}
                onClick={() => setMLCategory(c.id)}
                className={cn(
                  'relative p-5 cursor-pointer transition-all hover:border-blue-300',
                  active && 'border-[#2563EB] ring-2 ring-blue-500/15'
                )}
              >
                {active && (
                  <span className="w-6 h-6 rounded-full bg-[#2563EB] text-white flex items-center justify-center absolute top-4 right-4">
                    <Check className="w-3.5 h-3.5" />
                  </span>
                )}
                <h3 className="text-[15px] font-bold text-[#0F172A]">{c.name}</h3>
                <p className="text-[12.5px] text-[#475569] mt-1">{c.desc}</p>
                <p className="text-[11.5px] text-[#64748B] mt-1.5">{c.example}</p>
                <Button
                  variant={active ? 'primary' : 'secondary'}
                  size="sm"
                  className="mt-4 w-full"
                  onClick={(e) => {
                    e.stopPropagation();
                    setMLCategory(c.id);
                    setCategoryLockedFromGeneric(true);
                    setModelMeta({ modelName: `${c.name} - V1` });
                    setWorkspaceAndStage('data-setup', 1);
                    navigate('/workspace');
                  }}
                >
                  Configure Experiment
                </Button>
              </Card>
            );
          })}
        </div>
      </div>
    </div>
  );
}

export function ProjectsPage() {
  const navigate = useNavigate();
  const [search, setSearch] = useState('');
  const { experimentRuns, setWorkspaceAndStage } = useAutoMLStore();

  const filtered = experimentRuns.filter(
    (r) =>
      r.label.toLowerCase().includes(search.toLowerCase()) ||
      r.bestModel.toLowerCase().includes(search.toLowerCase())
  );

  return (
    <div className="p-6 space-y-4 max-w-[1440px] mx-auto w-full">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-[22px] font-bold text-[#0F172A]">All Experiments</h1>
          <p className="text-[13px] text-[#64748B]">Every real MLflow-tracked experiment run in this workspace.</p>
        </div>
        <Button variant="primary" size="md" onClick={() => navigate('/create')}>
          + Create Experiment
        </Button>
      </div>

      <div className="relative max-w-[300px]">
        <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
        <input
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          placeholder="Search experiments"
          className="w-full pl-9 pr-3 py-2 bg-white border border-[#E2E8F0] rounded-[8px] text-[13px] focus:outline-none focus:border-[#2563EB]"
        />
      </div>

      <Card className="overflow-hidden">
        {filtered.length === 0 ? (
          <div className="p-10 text-center text-[13px] text-[#64748B]">
            No experiments found. Upload a CSV and run training to see real results here.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-[12.5px]">
              <thead>
                <tr className="bg-slate-50 border-b border-[#E2E8F0] text-[11.5px] text-[#64748B] font-semibold">
                  <th className="px-4 py-3">Experiment</th>
                  <th className="px-3 py-3">Best Model</th>
                  <th className="px-3 py-3">Val R²</th>
                  <th className="px-3 py-3">RMSE</th>
                  <th className="px-3 py-3">Status</th>
                  <th className="px-3 py-3">Updated</th>
                  <th className="px-4 py-3 text-right">Actions</th>
                </tr>
              </thead>
              <tbody>
                {filtered.map((r) => (
                  <tr key={r.id} className="border-b last:border-b-0 border-slate-100">
                    <td className="px-4 py-3">
                      <div className="font-semibold text-[#0F172A]">{r.label}</div>
                      <div className="text-[11px] font-mono text-[#64748B]">{r.id}</div>
                    </td>
                    <td className="px-3 py-3">{r.bestModel}</td>
                    <td className="px-3 py-3 font-mono font-semibold text-[#2563EB]">{typeof r.bestR2 === 'number' ? r.bestR2.toFixed(3) : 'N/A'}</td>
                    <td className="px-3 py-3 font-mono">{typeof r.bestRmse === 'number' ? r.bestRmse.toFixed(2) : 'N/A'}</td>
                    <td className="px-3 py-3"><Badge tone="green">Evaluated</Badge></td>
                    <td className="px-3 py-3 text-[#64748B]">{r.createdAt}</td>
                    <td className="px-4 py-3 text-right">
                      <Button
                        variant="secondary"
                        size="xs"
                        onClick={() => {
                          setWorkspaceAndStage('model-intelligence', 7);
                          navigate('/workspace');
                        }}
                      >
                        Inspect
                      </Button>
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

export function DataAssetsPage() {
  const navigate = useNavigate();
  const { selectedTable, datasetVersion, datasetRows, setWorkspaceAndStage } = useAutoMLStore();
  return (
    <div className="p-6 space-y-4 max-w-[1440px] mx-auto w-full">
      <div className="flex items-center justify-between">
        <h1 className="text-[22px] font-bold text-[#0F172A]">Available Data Assets</h1>
        <Button variant="primary" size="sm" onClick={() => { setWorkspaceAndStage('data-setup', 2); navigate('/workspace'); }}>
          + Upload CSV
        </Button>
      </div>
      <Card className="p-5">
        {datasetRows.length === 0 ? (
          <div className="text-[13px] text-[#64748B]">No CSV dataset loaded yet.</div>
        ) : (
          <table className="w-full text-left text-[12.5px]">
            <thead className="border-b text-[11px] uppercase text-slate-500 font-semibold">
              <tr>
                <th className="pb-2">Asset Name</th>
                <th className="pb-2">Version</th>
                <th className="pb-2">Dimensions</th>
                <th className="pb-2">Access</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td className="py-3 font-mono font-semibold flex items-center gap-1.5">
                  <Database className="w-4 h-4 text-[#2563EB]" />{selectedTable}
                </td>
                <td className="py-3"><Badge tone="blue">{datasetVersion}</Badge></td>
                <td className="py-3 tabular-nums">{datasetRows.length} rows × {Object.keys(datasetRows[0] || {}).length} cols</td>
                <td className="py-3"><Badge tone="green">Read-Only Snapshot</Badge></td>
              </tr>
            </tbody>
          </table>
        )}
      </Card>
    </div>
  );
}

export function TrainingJobsPage() {
  const navigate = useNavigate();
  const { experimentRuns, setWorkspaceAndStage } = useAutoMLStore();
  return (
    <div className="p-6 space-y-4 max-w-[1440px] mx-auto w-full">
      <div className="flex items-center justify-between">
        <h1 className="text-[22px] font-bold text-[#0F172A]">Training Jobs</h1>
        <Button variant="primary" size="sm" onClick={() => { setWorkspaceAndStage('training-studio', 6); navigate('/workspace'); }}>
          Open Training Step
        </Button>
      </div>
      <Card className="overflow-hidden">
        {experimentRuns.length === 0 ? (
          <div className="p-8 text-center text-[13px] text-[#64748B]">No training runs executed yet.</div>
        ) : (
          <table className="w-full text-left text-[12.5px]">
            <thead className="bg-slate-50 border-b text-[11px] uppercase text-slate-500 font-semibold">
              <tr>
                <th className="px-4 py-2.5">Job / Run</th>
                <th className="px-3 py-2.5">Status</th>
                <th className="px-3 py-2.5">Models</th>
                <th className="px-3 py-2.5">Duration</th>
                <th className="px-3 py-2.5">Best R²</th>
              </tr>
            </thead>
            <tbody>
              {experimentRuns.map((r) => (
                <tr key={r.id} className="border-b last:border-b-0 border-slate-100">
                  <td className="px-4 py-2.5 font-medium">{r.label}</td>
                  <td className="px-3 py-2.5"><Badge tone="green">Succeeded</Badge></td>
                  <td className="px-3 py-2.5 font-mono">{r.models.length}</td>
                  <td className="px-3 py-2.5 font-mono">{r.durationMs} ms</td>
                  <td className="px-3 py-2.5 font-mono font-bold text-[#2563EB]">{typeof r.bestR2 === 'number' ? r.bestR2.toFixed(3) : 'N/A'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Card>
    </div>
  );
}

export function ComputePage() {
  return (
    <div className="p-6 space-y-4 max-w-[1440px] mx-auto w-full">
      <h1 className="text-[22px] font-bold text-[#0F172A]">CPU Compute Profiles</h1>
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {[
          { name: 'Small CPU', spec: '2 vCPU · 4 GB RAM', workers: 'Active local runtime', status: 'Healthy' },
          { name: 'Medium CPU', spec: '4 vCPU · 8 GB RAM', workers: 'Config preset', status: 'Available' },
          { name: 'Large CPU', spec: '8 vCPU · 32 GB RAM', workers: 'Config preset', status: 'Available' },
        ].map((p) => (
          <Card key={p.name} className="p-5 space-y-1.5">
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
  const { organization, backendHealth } = useAutoMLStore();
  return (
    <div className="p-6 space-y-4 max-w-[1000px] mx-auto w-full">
      <h1 className="text-[22px] font-bold text-[#0F172A]">Settings &amp; Environment</h1>
      <Card className="p-5 space-y-3 text-[13px]">
        <div className="flex justify-between py-2 border-b border-slate-100">
          <span className="font-medium">Active Organization</span>
          <span className="text-slate-600">{organization}</span>
        </div>
        <div className="flex justify-between py-2 border-b border-slate-100">
          <span className="font-medium">Backend API</span>
          <span className="font-mono text-[12px] text-slate-600">{API_BASE}</span>
        </div>
        <div className="flex justify-between py-2 border-b border-slate-100">
          <span className="font-medium">MLflow Tracking</span>
          <Badge tone={backendHealth?.mlflow?.available ? 'green' : 'amber'}>
            {backendHealth?.mlflow?.available ? `Connected (${MLFLOW_UI_BASE})` : 'Unavailable'}
          </Badge>
        </div>
        <div className="flex justify-between py-2">
          <span className="font-medium">LLM Provider</span>
          <span className="text-slate-600">Metadata &amp; aggregates only (PII redacted)</span>
        </div>
      </Card>
    </div>
  );
}
