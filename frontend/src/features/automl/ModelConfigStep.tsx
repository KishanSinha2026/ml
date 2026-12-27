import {
  Sparkles,
  Check,
  Target,
  Activity,
  TrendingUp,
  Clock,
  Layers,
  ShieldAlert,
  ShoppingBag,
  Lock,
  Building2,
  Users,
  ArrowRight,
  Tag,
} from 'lucide-react';
import { Badge, Button, Card, DataTypePill, InfoBanner } from '../../components/ui/primitives';
import { CATEGORY_META } from '../../services/mockCatalog';
import { inferSchemaFromRows } from '../../utils/stats';
import { useAutoMLStore } from '../../stores/useAutoMLStore';
import type { MLCategory, SimpleRole } from '../../types/automl';
import { cn } from '../../utils/cn';

const CATEGORY_ICONS: Record<MLCategory, typeof Activity> = {
  classification: Activity,
  regression: TrendingUp,
  forecasting: Clock,
  clustering: Layers,
  anomaly_detection: ShieldAlert,
  recommendation: ShoppingBag,
  association_rules: Tag,
};

export function ModelConfigStep({ onContinue }: { onContinue: () => void }) {
  const {
    datasetRows,
    connections,
    selectedConnectionId,
    selectedSchema,
    selectedTable,
    modelName,
    modelDescription,
    businessDomain,
    department,
    visibility,
    tags,
    paradigm,
    mlCategory,
    targetColumn,
    entityIdColumn,
    timeColumn,
    itemColumn,
    columnRoles,
    setModelMeta,
    setParadigm,
    setMLCategory,
    setSimpleColumnRole,
    setTargetColumn,
    selectAllFeatures,
  } = useAutoMLStore();

  const schemaCols = inferSchemaFromRows(datasetRows);
  const conn = connections.find((c) => c.id === selectedConnectionId) || connections[0];
  const featureCount = Object.values(columnRoles).filter((r) => r === 'Feature').length;
  const categories = (Object.keys(CATEGORY_META) as MLCategory[]).filter(
    (k) => CATEGORY_META[k].paradigm === paradigm
  );

  const handleAcceptAiRecommendation = () => {
    const numCols = schemaCols.filter((c) => c.kind === 'numeric' && !/(^id$|_id$)/i.test(c.name));
    const suggested = targetColumn || numCols[numCols.length - 1]?.name || schemaCols[schemaCols.length - 1]?.name || '';
    setParadigm('supervised');
    if (suggested) setTargetColumn(suggested);
    const meta = schemaCols.find((c) => c.name === suggested);
    setMLCategory(meta && meta.kind === 'numeric' ? 'regression' : 'classification');
  };

  const applySampleDetails = () => {
    setModelMeta({
      modelName: 'Customer Tenure Predictor',
      modelDescription: 'Monthly subscription tenure prediction to prioritize retention outreach.',
      businessDomain: 'Customer',
      department: 'Revenue Operations',
      visibility: 'Project',
      tags: ['customer', 'retention', 'tenure', 'regression'],
    });
    handleAcceptAiRecommendation();
  };

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 items-start">
        {/* Left Main Configuration Area */}
        <div className="xl:col-span-9 space-y-4">
          <InfoBanner tone="amber">
            <strong>ProvAI Suggestion Insight:</strong> Active dataset has {datasetRows.length.toLocaleString()} rows and {schemaCols.length} columns. {targetColumn ? <>Selected target: <code>{targetColumn}</code>.</> : 'Select a target column (Y) to get problem-type recommendations.'}
          </InfoBanner>

          {/* Basic Details Card (mirrors user's uploaded screenshot) */}
          <Card className="p-4 space-y-4">
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
              <div className="md:col-span-2">
                <label className="block text-[12px] font-semibold text-[#0F172A] mb-1">
                  Model name <span className="text-red-500">*</span>
                </label>
                <input
                  value={modelName}
                  onChange={(e) => setModelMeta({ modelName: e.target.value })}
                  className="w-full px-3 py-2 border border-[#E2E8F0] rounded-[7px] text-[13px] focus:outline-none focus:ring-2 focus:ring-blue-500/15 focus:border-[#2563EB]"
                />
              </div>
              <div className="md:col-span-2">
                <label className="block text-[12px] font-semibold text-[#0F172A] mb-1">Description</label>
                <textarea
                  value={modelDescription}
                  onChange={(e) => setModelMeta({ modelDescription: e.target.value })}
                  rows={2}
                  className="w-full px-3 py-2 border border-[#E2E8F0] rounded-[7px] text-[12.5px] focus:outline-none focus:ring-2 focus:ring-blue-500/15 focus:border-[#2563EB]"
                />
              </div>
            </div>

            {/* Compact Data Source Metadata Grid */}
            <div className="grid grid-cols-2 sm:grid-cols-4 border border-[#E2E8F0] rounded-[8px] divide-x divide-[#E2E8F0] bg-slate-50/40">
              <div className="p-2.5">
                <div className="text-[11px] text-[#64748B]">Engine</div>
                <div className="text-[12.5px] font-semibold capitalize mt-0.5">{conn?.engine ?? '—'}</div>
              </div>
              <div className="p-2.5">
                <div className="text-[11px] text-[#64748B]">Environment</div>
                <div className="mt-0.5">
                  <Badge tone={conn?.environment === 'PROD' ? 'red' : 'blue'}>{conn?.environment ?? 'UNSET'}</Badge>
                </div>
              </div>
              <div className="p-2.5">
                <div className="text-[11px] text-[#64748B]">Last synced</div>
                <div className="text-[12.5px] font-semibold mt-0.5">{conn?.lastValidated ?? '—'}</div>
              </div>
              <div className="p-2.5">
                <div className="text-[11px] text-[#64748B]">Active source</div>
                <div className="text-[12px] font-mono font-semibold mt-0.5 truncate">
                  {selectedSchema}.{selectedTable}
                </div>
              </div>
            </div>

            {/* Organise section */}
            <div className="pt-2 border-t border-slate-100">
              <div className="flex items-center gap-2 mb-3">
                <div className="w-7 h-7 rounded-[7px] bg-blue-50 text-[#2563EB] flex items-center justify-center">
                  <Tag className="w-3.5 h-3.5" />
                </div>
                <div>
                  <div className="text-[13px] font-semibold text-[#0F172A]">Organise</div>
                  <div className="text-[11px] text-[#64748B]">Helps your team govern and discover this model.</div>
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                <div>
                  <label className="block text-[11.5px] font-medium text-slate-700 mb-1">Business domain</label>
                  <select
                    value={businessDomain}
                    onChange={(e) => setModelMeta({ businessDomain: e.target.value })}
                    className="w-full px-2.5 py-1.5 border border-[#E2E8F0] rounded-[7px] text-[12.5px] bg-white"
                  >
                    <option>Customer</option>
                    <option>Revenue</option>
                    <option>Risk & Fraud</option>
                    <option>Operations</option>
                    <option>Supply Chain</option>
                  </select>
                </div>
                <div>
                  <label className="block text-[11.5px] font-medium text-slate-700 mb-1">Department</label>
                  <input
                    value={department}
                    onChange={(e) => setModelMeta({ department: e.target.value })}
                    className="w-full px-2.5 py-1.5 border border-[#E2E8F0] rounded-[7px] text-[12.5px]"
                  />
                </div>
                <div>
                  <label className="block text-[11.5px] font-medium text-slate-700 mb-1">Who can see it</label>
                  <div className="grid grid-cols-3 border border-[#E2E8F0] rounded-[7px] overflow-hidden bg-white">
                    {([
                      { id: 'Private', icon: Lock },
                      { id: 'Project', icon: Users },
                      { id: 'Org', icon: Building2 },
                    ] as const).map((opt) => {
                      const Icon = opt.icon;
                      const active = visibility === opt.id;
                      return (
                        <button
                          key={opt.id}
                          type="button"
                          onClick={() => setModelMeta({ visibility: opt.id })}
                          className={cn(
                            'flex items-center justify-center gap-1 py-1.5 text-[11.5px] font-medium border-r last:border-r-0 border-[#E2E8F0]',
                            active ? 'bg-blue-50 text-[#2563EB]' : 'text-[#64748B] hover:bg-slate-50'
                          )}
                        >
                          <Icon className="w-3 h-3" /> {opt.id}
                        </button>
                      );
                    })}
                  </div>
                </div>
              </div>
            </div>
          </Card>

          {/* Problem Type & Features Card (directly inspired by uploaded screenshot!) */}
          <Card className="p-4 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-slate-100">
              <div className="flex items-center gap-2.5 flex-wrap">
                <h3 className="text-[14.5px] font-semibold text-[#0F172A]">Problem type & features</h3>
                <Badge tone="blue">
                  {featureCount} Features (X)
                  {CATEGORY_META[mlCategory].targetRequired ? ` · Target (Y): ${targetColumn || 'Unset'}` : ' · Unsupervised'}
                </Badge>
              </div>
              <div className="flex items-center gap-2">
                <Button variant="secondary" size="xs" onClick={selectAllFeatures}>
                  Select All X
                </Button>
                <Button variant="primary" size="xs" onClick={onContinue}>
                  Continue to EDA <ArrowRight className="w-3 h-3" />
                </Button>
              </div>
            </div>

            {/* 1. Paradigm */}
            <div>
              <div className="flex items-center gap-2 mb-2.5">
                <span className="w-5 h-5 rounded-full bg-[#2563EB] text-white text-[11px] font-semibold flex items-center justify-center">
                  1
                </span>
                <span className="text-[13px] font-semibold text-[#0F172A]">What kind of problem do you have?</span>
              </div>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                {[
                  {
                    id: 'supervised' as const,
                    title: 'Supervised',
                    count: 3,
                    subtitle: 'I know the answer for past records',
                    desc: 'Your data has a target column (Y) to learn from, such as tenure_months or churned.',
                  },
                  {
                    id: 'unsupervised' as const,
                    title: 'Unsupervised',
                    count: 3,
                    subtitle: 'I want to discover patterns',
                    desc: 'No target column needed. Find groups, anomalies, or item recommendations.',
                  },
                ].map((opt) => {
                  const active = paradigm === opt.id;
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      onClick={() => setParadigm(opt.id)}
                      className={cn(
                        'p-3.5 rounded-[10px] border text-left transition-all flex items-start gap-3',
                        active
                          ? 'bg-white border-[#2563EB] ring-2 ring-blue-500/10'
                          : 'bg-slate-50/70 border-[#E2E8F0] hover:bg-white'
                      )}
                    >
                      <div
                        className={cn(
                          'w-9 h-9 rounded-[8px] flex items-center justify-center shrink-0',
                          active ? 'bg-[#2563EB] text-white' : 'bg-slate-200 text-slate-500'
                        )}
                      >
                        {opt.id === 'supervised' ? <Target className="w-4 h-4" /> : <Layers className="w-4 h-4" />}
                      </div>
                      <div className="min-w-0">
                        <div className="flex items-center gap-2">
                          <span className="text-[13px] font-semibold text-[#0F172A]">{opt.title}</span>
                          <Badge tone={active ? 'blue' : 'slate'}>{opt.count}</Badge>
                        </div>
                        <div className="text-[12px] font-medium text-slate-700 mt-0.5">{opt.subtitle}</div>
                        <div className="text-[11px] text-[#64748B] mt-0.5">{opt.desc}</div>
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* 2. Category */}
            <div>
              <div className="flex items-center gap-2 mb-2.5">
                <span className="w-5 h-5 rounded-full bg-[#2563EB] text-white text-[11px] font-semibold flex items-center justify-center">
                  2
                </span>
                <span className="text-[13px] font-semibold text-[#0F172A]">
                  Choose a {paradigm} category
                </span>
              </div>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                {categories.map((catId) => {
                  const meta = CATEGORY_META[catId];
                  const Icon = CATEGORY_ICONS[catId];
                  const active = mlCategory === catId;
                  return (
                    <button
                      key={catId}
                      type="button"
                      onClick={() => setMLCategory(catId)}
                      className={cn(
                        'relative p-3.5 rounded-[10px] border text-left transition-all',
                        active
                          ? 'border-[#2563EB] bg-white ring-2 ring-blue-500/10'
                          : 'border-[#E2E8F0] bg-slate-50/40 hover:bg-white'
                      )}
                    >
                      {active && (
                        <span className="absolute top-3 right-3 w-5 h-5 rounded-full bg-[#2563EB] text-white flex items-center justify-center">
                          <Check className="w-3 h-3" />
                        </span>
                      )}
                      <div className="flex items-start gap-2.5 pr-6">
                        <div
                          className={cn(
                            'w-8 h-8 rounded-[7px] flex items-center justify-center shrink-0',
                            active ? 'bg-[#2563EB] text-white' : 'bg-slate-200 text-slate-500'
                          )}
                        >
                          <Icon className="w-4 h-4" />
                        </div>
                        <div>
                          <div className="text-[13px] font-semibold text-[#0F172A]">{meta.label}</div>
                          <div className="text-[11.5px] text-slate-600 mt-0.5">{meta.prompt}</div>
                          <div className="text-[11px] text-[#64748B] mt-1">{meta.example}</div>
                        </div>
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Conditional fields for Forecasting / Recommendation */}
            {(mlCategory === 'forecasting' || mlCategory === 'recommendation' || mlCategory === 'clustering') && (
              <div className="bg-blue-50/60 border border-blue-200 rounded-[8px] p-3 grid grid-cols-1 md:grid-cols-3 gap-3">
                {mlCategory === 'forecasting' && (
                  <>
                    <div>
                      <label className="block text-[11px] font-semibold text-blue-900 mb-1">Time / Date Column *</label>
                      <input
                        value={timeColumn}
                        onChange={(e) => setModelMeta({ timeColumn: e.target.value })}
                        placeholder="e.g. date"
                        className="w-full px-2.5 py-1.5 bg-white border border-blue-200 rounded-[7px] text-[12px]"
                      />
                    </div>
                    <div>
                      <label className="block text-[11px] font-semibold text-blue-900 mb-1">Forecast Horizon</label>
                      <input defaultValue="30 days" className="w-full px-2.5 py-1.5 bg-white border border-blue-200 rounded-[7px] text-[12px]" />
                    </div>
                  </>
                )}
                {mlCategory === 'recommendation' && (
                  <>
                    <div>
                      <label className="block text-[11px] font-semibold text-blue-900 mb-1">User Identifier *</label>
                      <input
                        value={entityIdColumn}
                        onChange={(e) => setModelMeta({ entityIdColumn: e.target.value })}
                        className="w-full px-2.5 py-1.5 bg-white border border-blue-200 rounded-[7px] text-[12px] font-mono"
                      />
                    </div>
                    <div>
                      <label className="block text-[11px] font-semibold text-blue-900 mb-1">Item Identifier *</label>
                      <input
                        value={itemColumn}
                        onChange={(e) => setModelMeta({ itemColumn: e.target.value })}
                        placeholder="e.g. sku"
                        className="w-full px-2.5 py-1.5 bg-white border border-blue-200 rounded-[7px] text-[12px] font-mono"
                      />
                    </div>
                  </>
                )}
                {mlCategory === 'clustering' && (
                  <div className="md:col-span-3 text-[12px] text-blue-900">
                    No target column (Y) is required for unsupervised clustering. Assign input behavioral features as <strong>X</strong> below.
                  </div>
                )}
              </div>
            )}

            {/* Column Roles Table (Skip / X / Y pills directly matching screenshot!) */}
            <div className="border border-[#E2E8F0] rounded-[9px] overflow-hidden">
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse">
                  <thead>
                    <tr className="bg-slate-50 border-b border-[#E2E8F0] text-[10.5px] font-semibold uppercase tracking-wider text-slate-500">
                      <th className="px-3.5 py-2.5">Column Name</th>
                      <th className="px-3 py-2.5">Data Type</th>
                      <th className="px-3 py-2.5">Role (Skip / X / Y)</th>
                      <th className="px-3 py-2.5">Missing %</th>
                      <th className="px-3 py-2.5">Sample Values</th>
                    </tr>
                  </thead>
                  <tbody>
                    {schemaCols.map((col) => {
                      const role = columnRoles[col.name] || 'Feature';
                      const simple: SimpleRole = role === 'Target' ? 'Y' : role === 'Feature' ? 'X' : 'Skip';
                      const missingCount = datasetRows.filter(
                        (r) => r[col.name] === null || r[col.name] === undefined
                      ).length;
                      const missingPct = datasetRows.length ? (missingCount / datasetRows.length) * 100 : 0;
                      const samples = datasetRows.slice(0, 3)
                        .map((r) => (r[col.name] === null ? 'NULL' : String(r[col.name])))
                        .join(', ');

                      return (
                        <tr
                          key={col.name}
                          className={cn(
                            'border-b last:border-b-0 border-slate-100 text-[12.5px] transition-colors',
                            simple === 'Skip' ? 'bg-slate-50/50 text-slate-400' : 'hover:bg-blue-50/20'
                          )}
                        >
                          <td className="px-3.5 py-2.5 font-mono font-medium">
                            <span className={cn(simple === 'Skip' ? 'text-slate-400' : 'text-[#0F172A]')}>
                              {col.name}
                            </span>
                            {col.isPrimaryKey && (
                              <Badge tone="amber" className="ml-2 font-sans">ID / Leakage check</Badge>
                            )}
                          </td>
                          <td className="px-3 py-2.5">
                            <DataTypePill type={col.dataType} />
                          </td>
                          <td className="px-3 py-2.5">
                            <div className="inline-flex rounded-[7px] border border-[#E2E8F0] overflow-hidden bg-white">
                              {(['Skip', 'X', 'Y'] as SimpleRole[]).map((opt) => {
                                const disabled = opt === 'Y' && !CATEGORY_META[mlCategory].targetRequired;
                                const active = simple === opt;
                                return (
                                  <button
                                    key={opt}
                                    type="button"
                                    disabled={disabled}
                                    onClick={() => setSimpleColumnRole(col.name, opt)}
                                    className={cn(
                                      'px-2.5 py-1 text-[11.5px] font-medium border-r last:border-r-0 border-[#E2E8F0] transition-colors disabled:opacity-40',
                                      active && opt === 'X' && 'bg-[#2563EB] text-white',
                                      active && opt === 'Y' && 'bg-[#16A34A] text-white',
                                      active && opt === 'Skip' && 'bg-slate-200 text-slate-700',
                                      !active && 'text-slate-500 hover:bg-slate-50'
                                    )}
                                  >
                                    {opt}
                                  </button>
                                );
                              })}
                            </div>
                          </td>
                          <td className="px-3 py-2.5 tabular-nums font-mono text-[11.5px]">
                            <span className={cn(missingPct > 0 ? 'text-amber-700 font-semibold' : 'text-slate-500')}>
                              {missingPct.toFixed(1)}%
                            </span>
                          </td>
                          <td className="px-3 py-2.5 font-mono text-[11.5px] text-slate-500 truncate max-w-[240px]">
                            {col.isPii ? '••••••' : samples}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          </Card>
        </div>

        {/* Sticky Right Preview & AI Recommendation Panel (matching uploaded screenshot!) */}
        <div className="xl:col-span-3 space-y-3 xl:sticky xl:top-[120px]">
          <Card className="p-4 border-t-[3px] border-t-[#2563EB]">
            <div className="text-[10.5px] font-semibold uppercase tracking-wider text-slate-400">Preview</div>
            <h3 className="text-[15px] font-semibold text-[#0F172A] mt-1">{modelName || 'Untitled Model'}</h3>
            <p className="text-[12px] text-[#64748B] mt-1">{modelDescription}</p>
            <div className="flex flex-wrap gap-1.5 mt-3">
              <Badge tone="green">{conn?.name?.split(' ')[0] ?? 'No source'}</Badge>
              <Badge tone="slate">{businessDomain}</Badge>
              <Badge tone="slate">{visibility} team</Badge>
              {tags.map((t) => (
                <Badge key={t} tone="blue">{t}</Badge>
              ))}
            </div>
            <Button variant="primary" size="md" className="w-full mt-4" onClick={onContinue}>
              Continue to Data Intelligence <ArrowRight className="w-3.5 h-3.5" />
            </Button>
            <Button variant="dashed" size="sm" className="w-full mt-2" onClick={applySampleDetails}>
              <Sparkles className="w-3.5 h-3.5" /> Use sample details
            </Button>
          </Card>

          <Card className="p-3.5 bg-blue-50/40 border-blue-200">
            <div className="flex items-center gap-1.5 text-[12px] font-semibold text-blue-900">
              <Sparkles className="w-3.5 h-3.5 text-[#2563EB]" />
              ProvAI Suggestion
            </div>
            <div className="mt-2 text-[12px] text-slate-700 space-y-1.5">
              <div>
                <strong>Recommended type:</strong> Regression
              </div>
              <div>
                <strong>Target:</strong> <code className="font-mono text-blue-800">{targetColumn || 'Select a target'}</code>
              </div>
              <p className="text-[11.5px] text-slate-600">
                <strong>Reason:</strong> Recommendation adapts to your uploaded dataset schema ({datasetRows.length.toLocaleString()} rows × {schemaCols.length} columns).
              </p>
              <p className="text-[11px] text-amber-800">
                <strong>Caveat:</strong> Review and exclude any sequential identifier or PII columns before training.
              </p>
            </div>
            <Button variant="outline" size="xs" className="w-full mt-3" onClick={handleAcceptAiRecommendation}>
              Apply ProvAI Suggestion
            </Button>
          </Card>
        </div>
      </div>
    </div>
  );
}
