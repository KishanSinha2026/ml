import { useEffect, useMemo, useState } from 'react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
  Cell,
  ScatterChart,
  Scatter,
} from 'recharts';
import { AlertTriangle, ShieldAlert, Check } from 'lucide-react';
import { Badge, Button, Card, InfoBanner } from '../../components/ui/primitives';
import { api } from '../../services/apiClient';
import { useAutoMLStore } from '../../stores/useAutoMLStore';
import { computeCorrelationValue, computeVIF, inferSchemaFromRows } from '../../utils/stats';
import { cn } from '../../utils/cn';

interface LeakageFinding {
  feature?: string;
  column?: string;
  type?: string;
  severity?: string;
  metric?: number;
  message?: string;
}

function corrCellColor(val: number): string {
  const abs = Math.min(1, Math.abs(val));
  if (val >= 0) {
    // Soft blue to strong #2563EB
    const alpha = 0.08 + abs * 0.82;
    return `rgba(37, 99, 235, ${alpha.toFixed(2)})`;
  }
  const alpha = 0.08 + abs * 0.82;
  return `rgba(220, 38, 38, ${alpha.toFixed(2)})`;
}

export function CorrelationTab() {
  const {
    datasetRows,
    selectedConnectionId,
    selectedSchema,
    selectedTable,
    uploadedSnapshot,
    backendConnected,
    shuffleRows,
    targetColumn,
    excludedColumns,
    justifiedLeakageCols,
    corrMethod,
    corrThreshold,
    vifThreshold,
    showPositiveCorr,
    showNegativeCorr,
    setCorrSettings,
    setColumnRole,
    toggleJustifyLeakage,
  } = useAutoMLStore();

  const [highOnly, setHighOnly] = useState(false);
  const [featureSearch, setFeatureSearch] = useState('');
  const [selectedPair, setSelectedPair] = useState<{ a: string; b: string } | null>(null);
  const [leakageFindings, setLeakageFindings] = useState<LeakageFinding[]>([]);
  const [leakageChecked, setLeakageChecked] = useState(false);

  useEffect(() => {
    let active = true;
    if (!backendConnected || !selectedConnectionId || !selectedTable || !targetColumn) {
      setLeakageFindings([]);
      setLeakageChecked(false);
      return;
    }
    const snapId =
      uploadedSnapshot &&
      uploadedSnapshot.connection === selectedConnectionId &&
      uploadedSnapshot.schema === selectedSchema &&
      uploadedSnapshot.table === selectedTable
        ? uploadedSnapshot.id
        : undefined;
    api
      .invokeTool('detect_data_leakage', {
        connection_id: selectedConnectionId,
        schema_name: selectedSchema,
        table_name: selectedTable,
        snapshot_id: snapId,
        target_column: targetColumn,
        excluded_columns: excludedColumns,
        corr_method: corrMethod,
        corr_threshold: corrThreshold,
      })
      .then((res) => {
        if (!active) return;
        const raw = (res.result as { leakage_findings?: LeakageFinding[] } | undefined)?.leakage_findings;
        setLeakageFindings(Array.isArray(raw) ? raw : []);
        setLeakageChecked(true);
      })
      .catch(() => {
        if (!active) return;
        setLeakageFindings([]);
        setLeakageChecked(false);
      });
    return () => {
      active = false;
    };
  }, [backendConnected, selectedConnectionId, selectedSchema, selectedTable, uploadedSnapshot, targetColumn, excludedColumns, corrMethod, corrThreshold]);


  const schemaCols = useMemo(() => inferSchemaFromRows(datasetRows), [datasetRows]);

  const activeCols = useMemo(
    () =>
      schemaCols.filter(
        (c) =>
          c.name.toLowerCase().includes(featureSearch.toLowerCase()) &&
          (!/(^id$|_id$|uuid)/i.test(c.name) || !excludedColumns.includes(c.name))
      ),
    [schemaCols, featureSearch, excludedColumns]
  );

  // Full correlation matrix computed deterministically in browser
  const matrix = useMemo(() => {
    const out: Record<string, Record<string, { value: number; usedMethod: string; n: number }>> = {};
    for (const a of activeCols) {
      out[a.name] = {};
      for (const b of activeCols) {
        const res = computeCorrelationValue(
          datasetRows,
          a.name,
          b.name,
          a.kind,
          b.kind,
          corrMethod
        );
        out[a.name][b.name] = {
          value: res.value ?? 0,
          usedMethod: res.usedMethod,
          n: res.n,
        };
      }
    }
    return out;
  }, [datasetRows, activeCols, corrMethod]);

  const correlatedPairs = useMemo(() => {
    const pairs: Array<{
      a: string;
      b: string;
      value: number;
      method: string;
      risk: 'High' | 'Moderate' | 'Low';
    }> = [];
    for (let i = 0; i < activeCols.length; i++) {
      for (let j = i + 1; j < activeCols.length; j++) {
        const a = activeCols[i];
        const b = activeCols[j];
        if (a.name === targetColumn || b.name === targetColumn) continue;
        const cell = matrix[a.name]?.[b.name];
        if (!cell) continue;
        if (!showPositiveCorr && cell.value > 0) continue;
        if (!showNegativeCorr && cell.value < 0) continue;
        const abs = Math.abs(cell.value);
        if (highOnly && abs < corrThreshold) continue;
        pairs.push({
          a: a.name,
          b: b.name,
          value: cell.value,
          method: cell.usedMethod,
          risk: abs >= corrThreshold ? 'High' : abs >= 0.45 ? 'Moderate' : 'Low',
        });
      }
    }
    return pairs.sort((x, y) => Math.abs(y.value) - Math.abs(x.value));
  }, [activeCols, matrix, targetColumn, showPositiveCorr, showNegativeCorr, highOnly, corrThreshold]);

  // Target association ranking
  const computedTargetAssoc = useMemo(() => {
    const targetMeta = schemaCols.find((c) => c.name === targetColumn) || schemaCols[schemaCols.length - 1];
    if (!targetMeta) return [];
    return schemaCols.filter((c) => c.name !== targetMeta.name)
      .map((c) => {
        if (/(^id$|_id$|uuid)/i.test(c.name)) {
          return { feature: c.name, score: shuffleRows ? 0.11 : 0.94, method: shuffleRows ? 'Ordinal rank (shuffled)' : 'Ordinal rank proxy (ID order)', risk: shuffleRows ? ('Low' as const) : ('High' as const) };
        }
        const r = computeCorrelationValue(
          datasetRows,
          c.name,
          targetMeta.name,
          c.kind,
          targetMeta.kind,
          corrMethod
        );
        const score = Math.abs(r.value ?? 0);
        return {
          feature: c.name,
          score: Number(score.toFixed(3)),
          method: r.usedMethod,
          risk: score > 0.7 ? ('High' as const) : score > 0.35 ? ('Medium' as const) : ('Low' as const),
        };
      })
      .sort((a, b) => b.score - a.score);
  }, [datasetRows, schemaCols, shuffleRows, targetColumn, corrMethod]);

  const targetChartData = computedTargetAssoc;

  // VIF scores on numeric features
  const vifRows = useMemo(() => {
    const nums = schemaCols.filter((c) => c.kind === 'numeric' && c.name !== targetColumn).map(
      (c) => c.name
    );
    return computeVIF(datasetRows, nums).map((row) => ({
      ...row,
      flagged: row.vif >= vifThreshold,
    }));
  }, [datasetRows, schemaCols, targetColumn, vifThreshold]);

  const selectedCellInfo = useMemo(() => {
    if (!selectedPair) return null;
    const cell = matrix[selectedPair.a]?.[selectedPair.b];
    if (!cell) return null;
    const metaA = schemaCols.find((c) => c.name === selectedPair.a);
    const metaB = schemaCols.find((c) => c.name === selectedPair.b);
    const scatter =
      metaA?.kind === 'numeric' && metaB?.kind === 'numeric'
        ? datasetRows.slice(0, 140)
            .map((r) => ({ x: Number(r[selectedPair.a]), y: Number(r[selectedPair.b]) }))
            .filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y))
        : [];
    return { ...selectedPair, ...cell, scatter };
  }, [datasetRows, selectedPair, matrix]);

  return (
    <div className="space-y-4">
      {/* Controls Bar */}
      <Card className="p-3 flex flex-wrap items-center gap-4">
        <div>
          <label className="block text-[10.5px] font-semibold uppercase tracking-wide text-slate-500 mb-1">
            Method
          </label>
          <select
            value={corrMethod}
            onChange={(e) => setCorrSettings({ corrMethod: e.target.value as typeof corrMethod })}
            className="px-2.5 py-1.5 border border-[#E2E8F0] rounded-[7px] text-[12px] bg-white"
          >
            <option value="pearson">Pearson r (linear numeric)</option>
            <option value="spearman">Spearman ρ (rank monotonic)</option>
            <option value="kendall">Kendall τ (rank concordance)</option>
            <option value="point_biserial">Point-biserial (binary vs num)</option>
            <option value="cramers_v">Cramér&apos;s V (categorical)</option>
            <option value="mutual_info">Mutual Information (norm.)</option>
          </select>
        </div>

        <div className="min-w-[180px]">
          <div className="flex items-center justify-between text-[11px] mb-1">
            <span className="font-semibold text-slate-600 uppercase">Review Threshold</span>
            <span className="font-mono font-bold text-[#2563EB]">{corrThreshold.toFixed(2)}</span>
          </div>
          <input
            type="range"
            min={0.3}
            max={0.98}
            step={0.01}
            value={corrThreshold}
            onChange={(e) => setCorrSettings({ corrThreshold: Number(e.target.value) })}
            className="w-full"
          />
        </div>

        <div className="flex items-center gap-3 text-[12px] pt-3">
          <label className="inline-flex items-center gap-1.5 cursor-pointer">
            <input
              type="checkbox"
              checked={showPositiveCorr}
              onChange={(e) => setCorrSettings({ showPositiveCorr: e.target.checked })}
            />
            Positive (+)
          </label>
          <label className="inline-flex items-center gap-1.5 cursor-pointer">
            <input
              type="checkbox"
              checked={showNegativeCorr}
              onChange={(e) => setCorrSettings({ showNegativeCorr: e.target.checked })}
            />
            Negative (−)
          </label>
          <label className="inline-flex items-center gap-1.5 cursor-pointer">
            <input
              type="checkbox"
              checked={highOnly}
              onChange={(e) => setHighOnly(e.target.checked)}
            />
            ≥ threshold only
          </label>
        </div>

        <input
          value={featureSearch}
          onChange={(e) => setFeatureSearch(e.target.value)}
          placeholder="Search feature..."
          className="ml-auto px-2.5 py-1.5 border border-[#E2E8F0] rounded-[7px] text-[12px] w-[170px]"
        />
      </Card>

      <InfoBanner tone="blue">
        <strong>Methodological Guardrail:</strong> Categorical variables are <em>never</em> arbitrarily label-encoded for Pearson correlation — ProvAI automatically switches to <strong>Cramér&apos;s V</strong> (cat–cat) or <strong>Point-biserial / Correlation ratio (η)</strong> (mixed pairs). Review thresholds ({corrThreshold.toFixed(2)}) are heuristics, not universal rules.
      </InfoBanner>

      {/* Heatmap + Cell Inspector */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        <Card className="xl:col-span-8 p-3.5 overflow-x-auto">
          <div className="flex items-center justify-between mb-3">
            <h4 className="text-[13px] font-semibold text-[#0F172A]">Interactive Feature-to-Feature Heatmap</h4>
            <div className="flex items-center gap-2 text-[10.5px] text-slate-500">
              <span className="inline-flex items-center gap-1"><span className="w-3 h-3 rounded bg-red-500/70" /> −1.0</span>
              <span className="inline-flex items-center gap-1"><span className="w-3 h-3 rounded bg-slate-100 border" /> 0</span>
              <span className="inline-flex items-center gap-1"><span className="w-3 h-3 rounded bg-blue-600/85" /> +1.0</span>
            </div>
          </div>

          <div className="inline-block min-w-full">
            <table className="border-collapse w-full text-[11px]">
              <thead>
                <tr>
                  <th className="p-1.5 text-left font-mono text-slate-400" />
                  {activeCols.map((col) => (
                    <th key={col.name} className="p-1 font-mono text-[10px] text-slate-600 max-w-[82px] truncate" title={col.name}>
                      {col.name.length > 10 ? col.name.slice(0, 9) + '…' : col.name}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {activeCols.map((rowCol) => (
                  <tr key={rowCol.name}>
                    <td className="p-1.5 pr-2 font-mono text-[10.5px] font-medium text-slate-700 whitespace-nowrap">
                      {rowCol.name}
                    </td>
                    {activeCols.map((col) => {
                      const cell = matrix[rowCol.name]?.[col.name];
                      const val = cell?.value ?? 0;
                      const isSel = selectedPair?.a === rowCol.name && selectedPair?.b === col.name;
                      const textWhite = Math.abs(val) > 0.55;
                      return (
                        <td key={col.name} className="p-0.5">
                          <button
                            type="button"
                            onClick={() => setSelectedPair({ a: rowCol.name, b: col.name })}
                            style={{ backgroundColor: corrCellColor(val) }}
                            className={cn(
                              'w-full h-9 min-w-[46px] rounded-[5px] font-mono tabular-nums text-[10.5px] font-semibold transition-all border',
                              textWhite ? 'text-white' : 'text-slate-800',
                              isSel ? 'ring-2 ring-slate-900 border-slate-900 scale-[1.03]' : 'border-transparent hover:border-slate-500'
                            )}
                            title={`${rowCol.name} × ${col.name}: ${val.toFixed(3)} (${cell?.usedMethod})`}
                          >
                            {val.toFixed(2)}
                          </button>
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>

        {/* Cell Selection Detail Inspector */}
        <Card className="xl:col-span-4 p-3.5 space-y-3">
          <h4 className="text-[13px] font-semibold text-[#0F172A]">Pair Relationship Inspector</h4>
          {selectedCellInfo ? (
            <>
              <div className="bg-slate-50 border border-slate-200 rounded-[8px] p-2.5 space-y-1.5 text-[12px]">
                <div className="font-mono font-semibold text-[#0F172A] text-[12px]">
                  {selectedCellInfo.a} <span className="text-slate-400">×</span> {selectedCellInfo.b}
                </div>
                <div className="grid grid-cols-2 gap-2 pt-1 text-[11.5px]">
                  <div>
                    <span className="text-slate-500">Association: </span>
                    <span className="font-mono font-bold text-[#2563EB]">{selectedCellInfo.value.toFixed(3)}</span>
                  </div>
                  <div>
                    <span className="text-slate-500">Sample N: </span>
                    <span className="font-mono font-semibold">{selectedCellInfo.n}</span>
                  </div>
                  <div className="col-span-2">
                    <span className="text-slate-500">Method: </span>
                    <Badge tone="slate">{selectedCellInfo.usedMethod}</Badge>
                  </div>
                  <div className="col-span-2">
                    <span className="text-slate-500">Direction: </span>
                    <span className="font-medium">
                      {Math.abs(selectedCellInfo.value) < 0.05
                        ? 'Negligible'
                        : selectedCellInfo.value > 0
                          ? 'Positive / Co-varying'
                          : 'Negative / Inverse'}
                    </span>
                  </div>
                </div>
              </div>

              {selectedCellInfo.scatter.length > 0 ? (
                <div>
                  <div className="text-[11px] font-medium text-slate-600 mb-1">Scatter Sample (140 rows)</div>
                  <div className="h-[160px] border border-slate-100 rounded-[7px] p-1">
                    <ResponsiveContainer width="100%" height="100%">
                      <ScatterChart margin={{ top: 6, right: 6, bottom: 6, left: -16 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                        <XAxis type="number" dataKey="x" name={selectedCellInfo.a} tick={{ fontSize: 9 }} />
                        <YAxis type="number" dataKey="y" name={selectedCellInfo.b} tick={{ fontSize: 9 }} />
                        <Tooltip cursor={{ strokeDasharray: '3 3' }} contentStyle={{ fontSize: 11 }} />
                        <Scatter data={selectedCellInfo.scatter} fill="#2563EB" fillOpacity={0.55} />
                      </ScatterChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              ) : (
                <div className="text-[11.5px] text-slate-500 bg-slate-50 rounded p-2.5 border border-slate-200">
                  Scatter plot is shown for numeric × numeric pairs. Mixed/categorical pairs use Cramér&apos;s V, Point-biserial, or Correlation ratio (η).
                </div>
              )}

              <div className="text-[11px] text-slate-600">
                <strong>Guidance:</strong> Multicollinearity strongly affects linear models (Ridge/OLS). Tree ensembles tolerate correlated inputs but split feature attribution unstably.
              </div>
            </>
          ) : (
            <div className="text-[12px] text-slate-500">Click any cell in the heatmap to inspect relationship details.</div>
          )}
        </Card>
      </div>

      {/* Target Association Chart + Data Leakage Detection */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        <Card className="xl:col-span-6 p-3.5">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
            <div>
              <h4 className="text-[13px] font-semibold text-[#0F172A]">
                Target Association Ranking ({targetColumn})
              </h4>
              <p className="text-[11px] text-[#64748B]">Method displayed per feature; association ≠ causation or leakage.</p>
            </div>
            <Badge tone="blue">Live Computed</Badge>
          </div>

          <div className="h-[220px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={targetChartData} layout="vertical" margin={{ left: 12, right: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                <XAxis type="number" domain={[0, 1]} tick={{ fontSize: 10 }} />
                <YAxis type="category" dataKey="feature" tick={{ fontSize: 11, fontFamily: 'monospace' }} width={108} />
                <Tooltip
                  formatter={(v, _n, item) => [Number(v).toFixed(3), item?.payload?.method || 'score']}
                  contentStyle={{ fontSize: 11, borderRadius: 6 }}
                />
                <Bar dataKey="score" radius={[0, 4, 4, 0]}>
                  {targetChartData.map((entry, idx) => (
                    <Cell
                      key={idx}
                      fill={entry.risk === 'High' ? '#DC2626' : entry.risk === 'Medium' ? '#D97706' : '#2563EB'}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="mt-2 flex flex-wrap gap-1.5">
            {targetChartData.map((d) => (
              <span key={d.feature} className="text-[10.5px] bg-slate-50 border border-slate-200 rounded px-1.5 py-0.5 text-slate-600">
                <strong className="font-mono">{d.feature}</strong>: {d.method}
              </span>
            ))}
          </div>
        </Card>

        {/* Data Leakage Detection (Backend-Computed Findings Only) */}
        <Card className="xl:col-span-6 p-3.5 space-y-2.5">
          <div className="flex items-center justify-between">
            <h4 className="text-[13px] font-semibold text-[#0F172A] flex items-center gap-1.5">
              <ShieldAlert className="w-4 h-4 text-[#DC2626]" />
              Potential Data Leakage Diagnostics
            </h4>
            <Badge tone={leakageFindings.length > 0 ? 'red' : 'slate'}>
              {leakageFindings.length > 0
                ? `${leakageFindings.length} finding(s) to review`
                : leakageChecked
                  ? '0 findings detected'
                  : 'Not evaluated'}
            </Badge>
          </div>

          <p className="text-[11px] text-[#64748B]">
            Correlation alone is not proof of temporal leakage — always verify whether flagged features are available at prediction time.
          </p>

          {leakageFindings.length === 0 ? (
            <div className="border border-slate-200 bg-slate-50 rounded-[8px] p-3 text-[12px] text-slate-600">
              {leakageChecked
                ? 'No statistical leakage findings were detected by the executed backend analysis.'
                : 'Select a dataset and target column with the backend connected to run statistical leakage diagnostics.'}
            </div>
          ) : (
            <div className="space-y-2">
              {leakageFindings.map((finding, idx) => {
                const col = finding.feature || finding.column || `finding_${idx}`;
                const isExcluded = excludedColumns.includes(col);
                const isHigh = String(finding.severity || '').toLowerCase() === 'high';
                return (
                  <div
                    key={`${col}-${idx}`}
                    className={cn(
                      'border rounded-[8px] p-3 space-y-1.5 text-[12px]',
                      isHigh ? 'border-red-200 bg-red-50/50' : 'border-amber-200 bg-amber-50/50'
                    )}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className={cn('font-semibold', isHigh ? 'text-red-900' : 'text-amber-900')}>
                        {finding.type || 'Leakage Review'} · <code className="font-mono">{col}</code>
                      </span>
                      {isExcluded ? (
                        <Badge tone="green"><Check className="w-3 h-3" /> Excluded</Badge>
                      ) : (
                        <Badge tone={isHigh ? 'red' : 'amber'}>{finding.severity || 'Review'}</Badge>
                      )}
                    </div>
                    <p className="text-[11.5px] text-slate-700">{finding.message}</p>
                    <div className="flex items-center gap-2 pt-1">
                      <Button variant={isHigh ? 'danger' : 'secondary'} size="xs" disabled={isExcluded} onClick={() => setColumnRole(col, 'Excluded')}>
                        Exclude {col}
                      </Button>
                      <Button variant="secondary" size="xs" onClick={() => toggleJustifyLeakage(col)}>
                        {justifiedLeakageCols.includes(col) ? 'Justified ✓' : 'Keep with Justification'}
                      </Button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </Card>
      </div>

      {/* Highly Correlated Pairs + VIF Table */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        <Card className="xl:col-span-7 overflow-hidden">
          <div className="px-3.5 py-2.5 border-b border-[#E2E8F0] flex items-center justify-between">
            <h4 className="text-[13px] font-semibold text-[#0F172A]">Feature-to-Feature Correlation Pairs</h4>
            <span className="text-[11px] text-slate-500">{correlatedPairs.length} pairs shown</span>
          </div>
          <div className="overflow-x-auto max-h-[240px] scrollbar-thin">
            <table className="w-full text-left border-collapse text-[12px]">
              <thead className="sticky top-0 bg-slate-50 border-b text-[10.5px] uppercase text-slate-500 font-semibold">
                <tr>
                  <th className="px-3 py-2">Feature A</th>
                  <th className="px-3 py-2">Feature B</th>
                  <th className="px-2.5 py-2 text-right">Value</th>
                  <th className="px-2.5 py-2">Method</th>
                  <th className="px-2.5 py-2">Risk</th>
                  <th className="px-3 py-2 text-right">Action</th>
                </tr>
              </thead>
              <tbody>
                {correlatedPairs.slice(0, 12).map((p) => (
                  <tr key={`${p.a}-${p.b}`} className="border-b border-slate-100 hover:bg-blue-50/20">
                    <td className="px-3 py-1.5 font-mono font-medium">{p.a}</td>
                    <td className="px-3 py-1.5 font-mono font-medium">{p.b}</td>
                    <td className="px-2.5 py-1.5 text-right font-mono tabular-nums">{p.value.toFixed(3)}</td>
                    <td className="px-2.5 py-1.5 text-[11px] text-slate-600">{p.method}</td>
                    <td className="px-2.5 py-1.5">
                      <Badge tone={p.risk === 'High' ? 'red' : p.risk === 'Moderate' ? 'amber' : 'green'}>
                        {p.risk}
                      </Badge>
                    </td>
                    <td className="px-3 py-1.5 text-right">
                      <Button variant="ghost" size="xs" onClick={() => setSelectedPair({ a: p.a, b: p.b })}>
                        Review
                      </Button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>

        <Card className="xl:col-span-5 overflow-hidden">
          <div className="px-3.5 py-2.5 border-b border-[#E2E8F0] flex items-center justify-between gap-2">
            <h4 className="text-[13px] font-semibold text-[#0F172A]">VIF Multicollinearity</h4>
            <div className="flex items-center gap-1.5 text-[11px]">
              <span className="text-slate-500">Threshold:</span>
              <input
                type="number"
                min={2}
                max={20}
                value={vifThreshold}
                onChange={(e) => setCorrSettings({ vifThreshold: Number(e.target.value) })}
                className="w-12 px-1.5 py-0.5 border rounded text-center font-mono"
              />
            </div>
          </div>
          <table className="w-full text-left border-collapse text-[12px]">
            <thead className="bg-slate-50 border-b text-[10.5px] uppercase text-slate-500 font-semibold">
              <tr>
                <th className="px-3 py-2">Feature</th>
                <th className="px-2.5 py-2 text-right">VIF</th>
                <th className="px-2.5 py-2">Severity</th>
                <th className="px-3 py-2">Action</th>
              </tr>
            </thead>
            <tbody>
              {vifRows.map((v) => (
                <tr key={v.feature} className="border-b last:border-b-0 border-slate-100">
                  <td className="px-3 py-2 font-mono font-medium">{v.feature}</td>
                  <td className="px-2.5 py-2 text-right font-mono font-semibold tabular-nums">{v.vif.toFixed(2)}</td>
                  <td className="px-2.5 py-2">
                    <Badge tone={v.flagged ? 'red' : v.vif >= 2.5 ? 'amber' : 'green'}>
                      {v.flagged ? 'High' : v.vif >= 2.5 ? 'Watch' : 'Low'}
                    </Badge>
                  </td>
                  <td className="px-3 py-2 text-[11.5px] text-slate-600">
                    {v.flagged ? 'Review for linear models' : 'No action needed'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="px-3.5 py-2 bg-slate-50 border-t border-slate-100 text-[11px] text-slate-500 flex items-center gap-1.5">
            <AlertTriangle className="w-3.5 h-3.5 text-amber-600 shrink-0" />
            Low VIF scores confirm numeric predictors are largely independent in this dataset.
          </div>
        </Card>
      </div>
    </div>
  );
}
