import { useState } from 'react';
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid } from 'recharts';
import { Plus, ShieldCheck, Layers } from 'lucide-react';
import { Badge, Button, Card } from '../../components/ui/primitives';
import { inferSchemaFromRows } from '../../utils/stats';
import { useAutoMLStore } from '../../stores/useAutoMLStore';
import { cn } from '../../utils/cn';

const PRESETS = [
  { id: 'max_perf', label: 'Maximum Predictive Performance', desc: 'Retains interactions & engineered ratios' },
  { id: 'balanced', label: 'Balanced', desc: 'Drops ID leakage, keeps stable predictors' },
  { id: 'explainability', label: 'Explainability First', desc: 'Prefers direct business features, no PCA' },
  { id: 'minimal', label: 'Minimal Features', desc: 'Top-ranked concise subset only' },
] as const;

const PCA_VARIANCE = [
  { comp: 'PC1', variance: 34, cumulative: 34 },
  { comp: 'PC2', variance: 22, cumulative: 56 },
  { comp: 'PC3', variance: 17, cumulative: 73 },
  { comp: 'PC4', variance: 13, cumulative: 86 },
  { comp: 'PC5', variance: 9, cumulative: 95 },
];

export function FeatureEngineeringTab() {
  const {
    datasetRows,
    targetColumn,
    columnRoles,
    excludedColumns,
    featureSelectionMethod,
    featureSelectionPreset,
    pcaEnabled,
    pcaComponents,
    engineeredFeatures,
    setColumnRole,
    setFeatureSettings,
    toggleEngineeredFeature,
    addEngineeredFeature,
  } = useAutoMLStore();

  const [newName, setNewName] = useState('');
  const [newFormula, setNewFormula] = useState('');
  const [newType, setNewType] = useState<'arithmetic' | 'ratio' | 'interaction' | 'binning'>('ratio');

  const schemaCols = inferSchemaFromRows(datasetRows);
  const activeFeatures = schemaCols.filter(
    (c) => c.name !== targetColumn && !excludedColumns.includes(c.name)
  ).length;
  const enabledEngineered = engineeredFeatures.filter((f) => f.enabled).length;

  const handleAddFeature = () => {
    if (!newName.trim() || !newFormula.trim()) return;
    addEngineeredFeature({
      id: `ef-${Date.now()}`,
      name: newName.trim().toLowerCase().replace(/\s+/g, '_'),
      formula: newFormula.trim(),
      type: newType,
      enabled: true,
      leakageSafe: true,
      note: 'User-defined derived feature',
    });
    setNewName('');
    setNewFormula('');
  };

  return (
    <div className="space-y-4">
      {/* Selection Presets */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5">
        {PRESETS.map((p) => {
          const active = featureSelectionPreset === p.id;
          return (
            <button
              key={p.id}
              type="button"
              onClick={() => setFeatureSettings({ featureSelectionPreset: p.id })}
              className={cn(
                'p-3 rounded-[9px] border text-left transition-all bg-white',
                active ? 'border-[#2563EB] ring-2 ring-blue-500/10' : 'border-[#E2E8F0] hover:border-slate-300'
              )}
            >
              <div className="text-[12.5px] font-semibold text-[#0F172A]">{p.label}</div>
              <div className="text-[11px] text-[#64748B] mt-0.5">{p.desc}</div>
            </button>
          );
        })}
      </div>

      {/* Method & Summary */}
      <Card className="p-3.5 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-3">
          <div>
            <label className="block text-[10.5px] uppercase font-semibold text-slate-500 mb-1">
              Selection Method
            </label>
            <select
              value={featureSelectionMethod}
              onChange={(e) => setFeatureSettings({ featureSelectionMethod: e.target.value })}
              className="px-2.5 py-1.5 border rounded-[7px] text-[12px] bg-white"
            >
              <option>Manual + Correlation Review</option>
              <option>Variance Threshold</option>
              <option>Mutual Information</option>
              <option>SelectKBest</option>
              <option>Recursive Feature Elimination (RFE)</option>
              <option>L1-based (Lasso)</option>
              <option>Tree-based Importance</option>
              <option>Permutation Importance</option>
            </select>
          </div>
          <div className="flex items-center gap-2 pt-3 text-[12px]">
            <Badge tone="blue">{activeFeatures} base selected</Badge>
            <Badge tone="purple">+{enabledEngineered} engineered</Badge>
            <Badge tone="slate">{excludedColumns.length} excluded</Badge>
          </div>
        </div>
        <Badge tone="green">
          <ShieldCheck className="w-3 h-3" /> Final test set excluded from feature selection
        </Badge>
      </Card>

      {/* Feature Selection Table */}
      <Card className="overflow-hidden">
        <div className="px-3.5 py-2.5 border-b border-[#E2E8F0]">
          <h4 className="text-[13px] font-semibold text-[#0F172A]">Base Feature Selection Matrix</h4>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-[12px]">
            <thead>
              <tr className="bg-slate-50 border-b text-[10.5px] uppercase text-slate-500 font-semibold">
                <th className="px-3 py-2">Inc</th>
                <th className="px-3 py-2">Feature</th>
                <th className="px-2.5 py-2">Type</th>
                <th className="px-2.5 py-2">Importance (Demo)</th>
                <th className="px-2.5 py-2">Redundancy</th>
                <th className="px-2.5 py-2">Leakage Risk</th>
                <th className="px-3 py-2">Recommendation</th>
              </tr>
            </thead>
            <tbody>
              {schemaCols.filter((c) => c.name !== targetColumn).map((col) => {
                const inc = !excludedColumns.includes(col.name) && columnRoles[col.name] !== 'Excluded';
                const isId = col.name === 'customer_id';
                const isChurn = col.name === 'churned';
                const imp = isChurn ? 0.39 : col.name === 'contract_type' ? 0.19 : col.name === 'monthly_charges' ? 0.14 : col.name === 'support_tickets' ? 0.12 : col.name === 'age' ? 0.09 : isId ? 0 : 0.07;
                return (
                  <tr key={col.name} className={cn('border-b last:border-b-0 border-slate-100', !inc && 'bg-slate-50/70 opacity-70')}>
                    <td className="px-3 py-2">
                      <input
                        type="checkbox"
                        checked={inc}
                        onChange={() => setColumnRole(col.name, inc ? 'Excluded' : 'Feature')}
                      />
                    </td>
                    <td className="px-3 py-2 font-mono font-semibold">{col.name}</td>
                    <td className="px-2.5 py-2 text-slate-600 capitalize">{col.kind}</td>
                    <td className="px-2.5 py-2">
                      <div className="flex items-center gap-2">
                        <div className="w-20 h-1.5 bg-slate-100 rounded-full overflow-hidden">
                          <div className="h-full bg-[#2563EB]" style={{ width: `${Math.min(100, imp * 220)}%` }} />
                        </div>
                        <span className="font-mono text-[11px] tabular-nums">{isId ? '—' : imp.toFixed(2)}</span>
                      </div>
                    </td>
                    <td className="px-2.5 py-2"><Badge tone="green">Low</Badge></td>
                    <td className="px-2.5 py-2">
                      <Badge tone={isId ? 'red' : isChurn ? 'amber' : 'green'}>
                        {isId ? 'High' : isChurn ? 'Review' : 'Low'}
                      </Badge>
                    </td>
                    <td className="px-3 py-2 text-[11.5px] text-slate-600">
                      {isId ? 'Exclude identifier' : isChurn ? 'Keep with timing check' : 'Retain'}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Card>

      {/* Feature Creation + PCA */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        <Card className="xl:col-span-7 p-3.5 space-y-3">
          <div className="flex items-center justify-between">
            <h4 className="text-[13px] font-semibold text-[#0F172A]">Derived Feature Creation</h4>
            <Badge tone="slate">Leakage-safe expressions</Badge>
          </div>
          <div className="space-y-2">
            {engineeredFeatures.map((f) => (
              <label key={f.id} className="flex items-start justify-between gap-2 p-2.5 rounded-[8px] border border-[#E2E8F0] hover:bg-slate-50 cursor-pointer">
                <div className="flex items-start gap-2 min-w-0">
                  <input type="checkbox" checked={f.enabled} onChange={() => toggleEngineeredFeature(f.id)} className="mt-1" />
                  <div className="min-w-0">
                    <div className="font-mono text-[12px] font-semibold text-[#0F172A] flex items-center gap-1.5">
                      {f.name}
                      <Badge tone="blue">{f.type}</Badge>
                    </div>
                    <div className="font-mono text-[11px] text-slate-500 mt-0.5 truncate">{f.formula}</div>
                    <div className="text-[11px] text-slate-500">{f.note}</div>
                  </div>
                </div>
                <Badge tone="green">Safe</Badge>
              </label>
            ))}
          </div>

          <div className="pt-2 border-t border-slate-100 grid grid-cols-1 md:grid-cols-4 gap-2">
            <input
              value={newName}
              onChange={(e) => setNewName(e.target.value)}
              placeholder="feature_name"
              className="px-2.5 py-1.5 border rounded-[7px] text-[12px] font-mono"
            />
            <input
              value={newFormula}
              onChange={(e) => setNewFormula(e.target.value)}
              placeholder="e.g. age / monthly_charges"
              className="md:col-span-2 px-2.5 py-1.5 border rounded-[7px] text-[12px] font-mono"
            />
            <div className="flex gap-1.5">
              <select
                value={newType}
                onChange={(e) => setNewType(e.target.value as typeof newType)}
                className="px-1.5 py-1.5 border rounded-[7px] text-[11px] bg-white"
              >
                <option value="ratio">ratio</option>
                <option value="arithmetic">arith</option>
                <option value="interaction">inter</option>
                <option value="binning">bin</option>
              </select>
              <Button variant="primary" size="xs" onClick={handleAddFeature}>
                <Plus className="w-3 h-3" /> Add
              </Button>
            </div>
          </div>
        </Card>

        <Card className="xl:col-span-5 p-3.5 space-y-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Layers className="w-4 h-4 text-[#2563EB]" />
              <h4 className="text-[13px] font-semibold text-[#0F172A]">Dimensionality Reduction (PCA)</h4>
            </div>
            <label className="inline-flex items-center gap-1.5 text-[12px] cursor-pointer">
              <input
                type="checkbox"
                checked={pcaEnabled}
                onChange={(e) => setFeatureSettings({ pcaEnabled: e.target.checked })}
              />
              Enable
            </label>
          </div>
          <div className="flex items-center gap-3 text-[12px]">
            <span className="text-slate-600">Components:</span>
            <input
              type="range"
              min={2}
              max={5}
              value={pcaComponents}
              disabled={!pcaEnabled}
              onChange={(e) => setFeatureSettings({ pcaComponents: Number(e.target.value) })}
              className="flex-1"
            />
            <span className="font-mono font-bold text-[#2563EB]">{pcaComponents}</span>
          </div>
          <div className="h-[175px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={PCA_VARIANCE.slice(0, pcaEnabled ? pcaComponents : 5)}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                <XAxis dataKey="comp" tick={{ fontSize: 11 }} />
                <YAxis unit="%" tick={{ fontSize: 10 }} width={34} />
                <Tooltip contentStyle={{ fontSize: 11 }} />
                <Bar dataKey="variance" name="Explained %" fill={pcaEnabled ? '#2563EB' : '#CBD5E1'} radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <p className="text-[11px] text-[#64748B]">
            Illustrative explained variance preview. PCA reduces interpretability — keep disabled for Explainability First workflows.
          </p>
        </Card>
      </div>
    </div>
  );
}
