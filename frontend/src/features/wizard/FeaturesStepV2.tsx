import { useMemo } from 'react';
import { Check, Target, Layers } from 'lucide-react';
import { Button, DataTypePill, InfoBanner } from '../../components/ui/primitives';
import { useAutoMLStore } from '../../stores/useAutoMLStore';
import { inferSchemaFromRows } from '../../utils/stats';
import type { MLCategory, SimpleRole } from '../../types/automl';
import { cn } from '../../utils/cn';

const SUPERVISED_CATS: Array<{ id: MLCategory; label: string; desc: string; example: string }> = [
  { id: 'classification', label: 'Classification', desc: 'Will something happen or not?', example: 'e.g. Which customers will churn?' },
  { id: 'regression', label: 'Regression', desc: 'How much, or how many?', example: 'e.g. How much will a customer spend?' },
  { id: 'forecasting', label: 'Forecasting', desc: 'What will happen over time?', example: "e.g. Next month's revenue" },
];

const UNSUPERVISED_CATS: Array<{ id: MLCategory; label: string; desc: string; example: string }> = [
  { id: 'clustering', label: 'Clustering', desc: 'Group similar records without a target.', example: 'e.g. Customer segments' },
  { id: 'anomaly_detection', label: 'Anomaly Detection', desc: 'Find records that do not look normal.', example: 'e.g. Unusual transactions' },
  { id: 'recommendation', label: 'Recommendation', desc: 'Suggest the next item for each user.', example: 'e.g. Next best product' },
  { id: 'association_rules', label: 'Association Rules', desc: 'Find which items or values occur together.', example: 'e.g. Market basket, co-occurring events' },
];

export function FeaturesStepV2() {
  const {
    datasetRows,
    paradigm,
    mlCategory,
    categoryLockedFromGeneric,
    targetColumn,
    columnRoles,
    excludedColumns,
    setParadigm,
    setMLCategory,
    setCategoryLockedFromGeneric,
    setSimpleColumnRole,
    selectAllFeatures,
  } = useAutoMLStore();

  const schemaCols = useMemo(() => inferSchemaFromRows(datasetRows), [datasetRows]);

  const rows = useMemo(() => {
    return schemaCols.map((col) => {
      const vals = datasetRows.map((r) => r[col.name]);
      const missing = vals.filter((v) => v === null || v === undefined || v === '').length;
      const missingPct = datasetRows.length ? (missing / datasetRows.length) * 100 : 0;
      const sample = Array.from(
        new Set(vals.filter((v) => v !== null && v !== undefined && v !== '').slice(0, 20).map(String))
      )
        .slice(0, 3)
        .join(', ');
      const role: SimpleRole =
        col.name === targetColumn
          ? 'Y'
          : excludedColumns.includes(col.name) || columnRoles[col.name] === 'Excluded' || columnRoles[col.name] === 'Identifier'
            ? 'Skip'
            : 'X';
      return { ...col, missingPct, sample, role };
    });
  }, [schemaCols, datasetRows, targetColumn, excludedColumns, columnRoles]);

  const xCount = rows.filter((r) => r.role === 'X').length;
  const categories = paradigm === 'supervised' ? SUPERVISED_CATS : UNSUPERVISED_CATS;

  return (
    <div className="space-y-4">
      <div className="bg-white border border-[#E2E8F0] rounded-[12px] p-6 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-[16px] font-semibold text-[#0F172A]">Step 4 · Problem type &amp; features</h2>
            <p className="text-[12.5px] text-[#64748B] mt-0.5">
              Configured after uploading and validating your data. Assign the target (Y) and input columns (X) to match.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <span className="px-2.5 py-1 rounded-full bg-blue-50 text-[#2563EB] text-[11.5px] font-semibold">
              {xCount} Features (X){targetColumn && paradigm === 'supervised' ? ` · Target (Y): ${targetColumn}` : ''}
            </span>
            <Button variant="secondary" size="xs" onClick={selectAllFeatures}>
              Select All X
            </Button>
          </div>
        </div>

        {/* Paradigm & Category — shown only once if already chosen from Generic Models */}
        {categoryLockedFromGeneric ? (
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-[10px] border border-blue-200 bg-blue-50/60 px-4 py-3">
            <div className="flex items-center gap-2.5 flex-wrap">
              <span className="w-6 h-6 rounded-full bg-[#2563EB] text-white flex items-center justify-center shrink-0">
                <Check className="w-3.5 h-3.5" />
              </span>
              <div className="text-[13px] text-[#0F172A]">
                <span className="font-semibold capitalize">{paradigm}</span>
                <span className="mx-1.5 text-slate-400">·</span>
                <span className="font-semibold capitalize text-[#2563EB]">{mlCategory.replace('_', ' ')}</span>
                <span className="ml-2 text-[11.5px] text-[#64748B]">(Selected in Generic Models — no need to pick again)</span>
              </div>
            </div>
            <Button variant="secondary" size="xs" onClick={() => setCategoryLockedFromGeneric(false)}>
              Change
            </Button>
          </div>
        ) : (
        <>
        {/* Paradigm Selector */}
        <div className="space-y-2.5">
          <div className="flex items-center gap-2 text-[13px] font-semibold text-[#0F172A]">
            <span className="w-5 h-5 rounded-full bg-[#2563EB] text-white text-[11px] flex items-center justify-center">1</span>
            What kind of problem do you have?
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            <button
              type="button"
              onClick={() => setParadigm('supervised')}
              className={cn(
                'text-left p-4 rounded-[10px] border transition-all flex items-start gap-3',
                paradigm === 'supervised'
                  ? 'border-[#2563EB] bg-blue-50/30 ring-1 ring-blue-500/20'
                  : 'border-[#E2E8F0] bg-slate-50/60 hover:bg-white'
              )}
            >
              <div className={cn('w-9 h-9 rounded-[8px] flex items-center justify-center shrink-0', paradigm === 'supervised' ? 'bg-[#2563EB] text-white' : 'bg-slate-200 text-slate-600')}>
                <Target className="w-4 h-4" />
              </div>
              <div>
                <div className="text-[13.5px] font-semibold text-[#0F172A]">Supervised</div>
                <div className="text-[12px] font-medium text-[#334155]">I know the answer for past records</div>
                <div className="text-[11.5px] text-[#64748B] mt-0.5">Your data has a target column (Y) to learn from.</div>
              </div>
            </button>
            <button
              type="button"
              onClick={() => setParadigm('unsupervised')}
              className={cn(
                'text-left p-4 rounded-[10px] border transition-all flex items-start gap-3',
                paradigm === 'unsupervised'
                  ? 'border-[#2563EB] bg-blue-50/30 ring-1 ring-blue-500/20'
                  : 'border-[#E2E8F0] bg-slate-50/60 hover:bg-white'
              )}
            >
              <div className={cn('w-9 h-9 rounded-[8px] flex items-center justify-center shrink-0', paradigm === 'unsupervised' ? 'bg-[#2563EB] text-white' : 'bg-slate-200 text-slate-600')}>
                <Layers className="w-4 h-4" />
              </div>
              <div>
                <div className="text-[13.5px] font-semibold text-[#0F172A]">Unsupervised</div>
                <div className="text-[12px] font-medium text-[#334155]">I want to discover patterns</div>
                <div className="text-[11.5px] text-[#64748B] mt-0.5">No target column needed. Find groups or outliers.</div>
              </div>
            </button>
          </div>
        </div>

        {/* Category cards */}
        <div className="space-y-2.5">
          <div className="flex items-center gap-2 text-[13px] font-semibold text-[#0F172A]">
            <span className="w-5 h-5 rounded-full bg-[#2563EB] text-white text-[11px] flex items-center justify-center">2</span>
            Choose a {paradigm} category
          </div>
          <div className={cn('grid grid-cols-1 gap-3', categories.length > 3 ? 'md:grid-cols-2 lg:grid-cols-4' : 'md:grid-cols-3')}>
            {categories.map((cat) => {
              const selected = mlCategory === cat.id;
              return (
                <button
                  key={cat.id}
                  type="button"
                  onClick={() => setMLCategory(cat.id)}
                  className={cn(
                    'relative text-left p-4 rounded-[10px] border transition-all',
                    selected
                      ? 'border-[#2563EB] bg-white ring-1 ring-blue-500/20'
                      : 'border-[#E2E8F0] bg-slate-50/40 hover:bg-white'
                  )}
                >
                  {selected && (
                    <span className="w-5 h-5 rounded-full bg-[#2563EB] text-white flex items-center justify-center absolute top-3 right-3">
                      <Check className="w-3 h-3" />
                    </span>
                  )}
                  <div className="text-[13.5px] font-semibold text-[#0F172A]">{cat.label}</div>
                  <div className="text-[12px] text-[#475569] mt-0.5">{cat.desc}</div>
                  <div className="text-[11px] text-[#64748B] mt-1">{cat.example}</div>
                </button>
              );
            })}
          </div>
        </div>
        </>
        )}
      </div>

      {/* Column Role Assignment Table */}
      <div className="bg-white border border-[#E2E8F0] rounded-[12px] overflow-hidden">
        <div className="px-6 py-4 border-b border-[#E2E8F0] flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-[14.5px] font-semibold text-[#0F172A]">Assign column roles</h3>
            <p className="text-[12px] text-[#64748B]">
              Choose <strong>Y</strong> for the target to predict, <strong>X</strong> for input features, or <strong>Skip</strong> to exclude identifiers/PII.
            </p>
          </div>
          {datasetRows.length === 0 && (
            <InfoBanner tone="amber">Upload a CSV dataset in Step 2 first.</InfoBanner>
          )}
        </div>

        {rows.length > 0 && (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-[12.5px]">
              <thead>
                <tr className="bg-slate-50 border-b border-[#E2E8F0] text-[11px] uppercase tracking-wider text-slate-500 font-semibold">
                  <th className="px-5 py-2.5">Column Name</th>
                  <th className="px-3 py-2.5">Data Type</th>
                  <th className="px-3 py-2.5">Role</th>
                  <th className="px-3 py-2.5 text-right">Missing %</th>
                  <th className="px-5 py-2.5">Sample Values</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => (
                  <tr
                    key={r.name}
                    className={cn(
                      'border-b last:border-b-0 border-slate-100',
                      r.role === 'Y' && 'bg-blue-50/40',
                      r.role === 'Skip' && 'bg-slate-50/50 text-slate-400'
                    )}
                  >
                    <td className="px-5 py-2.5 font-mono font-semibold text-[#0F172A]">{r.name}</td>
                    <td className="px-3 py-2.5"><DataTypePill type={r.dataType} /></td>
                    <td className="px-3 py-2.5">
                      <div className="inline-flex rounded-[7px] border border-[#E2E8F0] bg-white overflow-hidden">
                        {(['Skip', 'X', 'Y'] as SimpleRole[]).map((opt) => {
                          const disabled = opt === 'Y' && paradigm === 'unsupervised';
                          const active = r.role === opt;
                          return (
                            <button
                              key={opt}
                              type="button"
                              disabled={disabled}
                              onClick={() => setSimpleColumnRole(r.name, opt)}
                              className={cn(
                                'px-3 py-1 text-[11.5px] font-semibold transition-colors disabled:opacity-30',
                                active && opt === 'Y' && 'bg-[#2563EB] text-white',
                                active && opt === 'X' && 'bg-[#0F172A] text-white',
                                active && opt === 'Skip' && 'bg-slate-200 text-slate-700',
                                !active && 'text-[#64748B] hover:bg-slate-100'
                              )}
                            >
                              {opt}
                            </button>
                          );
                        })}
                      </div>
                    </td>
                    <td className="px-3 py-2.5 text-right font-mono tabular-nums">
                      <span className={cn(r.missingPct > 10 ? 'text-amber-600 font-semibold' : 'text-[#475569]')}>
                        {r.missingPct.toFixed(1)}%
                      </span>
                    </td>
                    <td className="px-5 py-2.5 font-mono text-[11.5px] text-[#64748B] max-w-[260px] truncate">
                      {r.sample || '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
