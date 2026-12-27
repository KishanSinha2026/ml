import { useMemo, useState } from 'react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
  Cell,
} from 'recharts';
import { AlertTriangle, Eye, CheckCircle2, Trash2 } from 'lucide-react';
import { Badge, Button, Card, DataTypePill, Drawer, InfoBanner, MetricTile } from '../../components/ui/primitives';
import { buildHistogram, calculateDataQualityScore, computeNumericSummary, inferSchemaFromRows } from '../../utils/stats';
import { useAutoMLStore } from '../../stores/useAutoMLStore';
import type { ColumnRole } from '../../types/automl';
import { cn, formatNumber } from '../../utils/cn';

const ROLE_OPTIONS: ColumnRole[] = [
  'Feature',
  'Target',
  'Identifier',
  'Time',
  'Group',
  'Sample Weight',
  'Excluded',
];

export function EdaTab() {
  const {
    datasetRows,
    selectedTable,
    targetColumn,
    columnRoles,
    excludedColumns,
    removeDuplicates,
    setRemoveDuplicates,
    setColumnRole,
    updateColumnPrep,
  } = useAutoMLStore();

  const [drawerCol, setDrawerCol] = useState<string | null>(null);
  const [showFormula, setShowFormula] = useState(false);
  const [selectedCategoricalColumn, setSelectedCategoricalColumn] = useState<string>('');

  const schemaCols = useMemo(() => inferSchemaFromRows(datasetRows), [datasetRows]);
  const categoricalCols = useMemo(() => schemaCols.filter((c) => c.kind === 'categorical'), [schemaCols]);
  const activeCategoricalCol = categoricalCols.some((c) => c.name === selectedCategoricalColumn)
    ? selectedCategoricalColumn
    : categoricalCols[0]?.name || '';

  // Compute live EDA metrics from the active database dataset
  const eda = useMemo(() => {
    const totalRows = datasetRows.length;
    const seen = new Set<string>();
    let duplicates = 0;
    for (const r of datasetRows) {
      const key = JSON.stringify(r);
      if (seen.has(key)) duplicates++;
      else seen.add(key);
    }

    let totalCells = Math.max(1, totalRows * schemaCols.length);
    let missingCells = 0;
    let outlierSum = 0;
    let numCount = 0;
    let catCount = 0;
    let constantCols = 0;
    let highCardCols = 0;

    const colProfiles = schemaCols.map((meta) => {
      const vals = datasetRows.map((r) => r[meta.name]);
      const miss = vals.filter((v) => v === null || v === undefined || v === '').length;
      missingCells += miss;
      const missingPct = (miss / totalRows) * 100;
      const uniq = new Set(vals.filter((v) => v !== null && v !== undefined)).size;
      if (uniq <= 1) constantCols++;
      if (meta.kind === 'categorical' && uniq > 50) highCardCols++;

      let outlierPct = 0;
      let summary = null;
      if (meta.kind === 'numeric') {
        numCount++;
        summary = computeNumericSummary(datasetRows, meta.name, 1.5);
        outlierPct = summary.outlierPct;
        outlierSum += summary.outlierCount;
      } else {
        catCount++;
      }

      const isIdCol = /(^id$|_id$|uuid)/i.test(meta.name);
      const qualityStatus =
        isIdCol
          ? 'Leakage Risk'
          : missingPct > 0
            ? 'Missing Values'
            : outlierPct > 1.5
              ? 'Outliers'
              : 'Healthy';

      const recommendedAction =
        isIdCol
          ? 'Exclude / Review Leakage'
          : missingPct > 0
            ? 'Impute Median'
            : outlierPct > 1.5
              ? 'Cap IQR 1.5×'
              : meta.kind === 'categorical'
                ? 'Encode Categorical'
                : 'Keep';

      return {
        ...meta,
        missingCount: miss,
        missingPct,
        uniqueCount: uniq,
        outlierPct,
        summary,
        qualityStatus,
        recommendedAction,
      };
    });

    const missingCellPct = (missingCells / totalCells) * 100;
    const duplicateRowPct = (duplicates / totalRows) * 100;
    const avgOutlierPct = numCount > 0 ? (outlierSum / (totalRows * numCount)) * 100 : 0;
    const idColsActive = schemaCols.filter((c) => /(^id$|_id$|uuid)/i.test(c.name) && !excludedColumns.includes(c.name));
    const leakageRiskCount = idColsActive.length;

    const quality = calculateDataQualityScore({
      missingCellPct,
      duplicateRowPct,
      avgOutlierPct,
      constantCols,
      leakageRiskCount,
    });

    return {
      totalRows,
      totalCols: schemaCols.length,
      missingCells,
      duplicates,
      numCount,
      catCount,
      constantCols,
      highCardCols,
      outlierSum,
      leakageRiskCount,
      quality,
      colProfiles,
    };
  }, [datasetRows, schemaCols, excludedColumns]);

  const targetDist = useMemo(() => {
    const col = targetColumn || schemaCols[schemaCols.length - 1]?.name || '';
    const meta = schemaCols.find((c) => c.name === col);
    if (meta?.kind === 'numeric') {
      const nums = datasetRows.map((r) => Number(r[col])).filter((v) => Number.isFinite(v));
      return buildHistogram(nums, 12).map((b) => ({ name: b.bin, count: b.count }));
    }
    const counts = new Map<string, number>();
    datasetRows.forEach((r) => {
      const k = String(r[col] ?? 'NULL');
      counts.set(k, (counts.get(k) || 0) + 1);
    });
    return Array.from(counts.entries()).map(([name, count]) => ({ name, count }));
  }, [datasetRows, targetColumn]);

  const missingChartData = eda.colProfiles
    .filter((c) => c.missingCount > 0)
    .sort((a, b) => b.missingPct - a.missingPct)
    .map((c) => ({ name: c.name, pct: Number(c.missingPct.toFixed(2)) }));

  const catFreqData = useMemo(() => {
    if (!activeCategoricalCol) return [];
    const counts = new Map<string, number>();
    for (const row of datasetRows) {
      const value = String(row[activeCategoricalCol] ?? 'NULL');
      counts.set(value, (counts.get(value) || 0) + 1);
    }
    return Array.from(counts.entries())
      .sort((a, b) => b[1] - a[1])
      .slice(0, 15)
      .map(([name, count]) => ({ name, count }));
  }, [datasetRows, activeCategoricalCol]);

  const activeProfile = drawerCol ? eda.colProfiles.find((c) => c.name === drawerCol) : null;
  const drawerDist = useMemo(() => {
    if (!activeProfile) return [];
    if (activeProfile.kind === 'numeric') {
      const nums = datasetRows.map((r) => Number(r[activeProfile.name])).filter((v) => Number.isFinite(v));
      return buildHistogram(nums, 10).map((b) => ({ name: b.bin, count: b.count }));
    }
    const counts = new Map<string, number>();
    datasetRows.forEach((r) => {
      const k = String(r[activeProfile.name] ?? 'NULL');
      counts.set(k, (counts.get(k) || 0) + 1);
    });
    return Array.from(counts.entries())
      .slice(0, 8)
      .map(([name, count]) => ({ name, count }));
  }, [datasetRows, activeProfile]);

  return (
    <div className="space-y-4">
      {/* Compact Summary Metric Strip */}
      <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-2.5">
        <MetricTile label="Total Rows" value={eda.totalRows.toLocaleString()} sub={`${eda.duplicates} duplicates`} />
        <MetricTile label="Total Columns" value={eda.totalCols} sub={`${eda.numCount} num · ${eda.catCount} cat`} />
        <MetricTile
          label="Missing Cells"
          value={eda.missingCells}
          tone={eda.missingCells > 0 ? 'warning' : 'success'}
          sub={`${((eda.missingCells / (eda.totalRows * eda.totalCols)) * 100).toFixed(2)}% total`}
        />
        <MetricTile
          label="Outliers (IQR)"
          value={eda.outlierSum}
          tone="warning"
          sub="Across numeric cols"
        />
        <MetricTile
          label="Leakage Risks"
          value={eda.leakageRiskCount}
          tone={eda.leakageRiskCount > 0 ? 'error' : 'success'}
          sub={eda.leakageRiskCount > 0 ? `${eda.leakageRiskCount} ID col(s) active` : 'Mitigated'}
        />
        <div
          onClick={() => setShowFormula((v) => !v)}
          className="cursor-pointer"
          title="Click to view transparent Data Quality Score formula"
        >
          <MetricTile
            label="Quality Score ⓘ"
            value={`${eda.quality.total}/100`}
            tone={eda.quality.total >= 80 ? 'success' : eda.quality.total >= 65 ? 'warning' : 'error'}
            sub="Click for formula"
          />
        </div>
      </div>

      {showFormula && (
        <InfoBanner tone="blue">
          <strong>Transparent Quality Score Formula:</strong> Weighted composite of Completeness (35% = {eda.quality.completeness}), Uniqueness (20% = {eda.quality.uniqueness}), Validity &amp; Outlier Health (20% = {eda.quality.validity}), and Schema/Leakage Readiness (25% = {eda.quality.readiness}). Computed from the loaded preview sample ({datasetRows.length.toLocaleString()} rows{datasetRows.length === 1500 ? '; full dataset size may be larger — run backend Validation for exact counts' : ''}).
        </InfoBanner>
      )}

      {/* Quick Data Quality Action Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 bg-white border border-[#E2E8F0] rounded-[9px] px-3 py-2">
        <div className="flex items-center gap-2 text-[12px]">
          <span className="font-semibold text-[#0F172A]">Quick Actions:</span>
          <Button
            variant={removeDuplicates ? 'secondary' : 'outline'}
            size="xs"
            onClick={() => setRemoveDuplicates(!removeDuplicates)}
          >
            <Trash2 className="w-3 h-3" />
            {removeDuplicates ? `Remove Duplicates Enabled (${eda.duplicates})` : `Remove Duplicates (${eda.duplicates})`}
          </Button>
          <Button
            variant="secondary"
            size="xs"
            onClick={() => {
              eda.colProfiles
                .filter((c) => c.missingCount > 0 && c.name !== targetColumn)
                .forEach((c) => updateColumnPrep(c.name, { imputation: c.kind === 'numeric' ? 'median' : 'mode', accepted: true }));
            }}
          >
            <CheckCircle2 className="w-3 h-3 text-emerald-600" /> Fill Missing Values
          </Button>
          <Button
            variant="secondary"
            size="xs"
            onClick={() => {
              const idCol = schemaCols.find((c) => /(^id$|_id$|uuid)/i.test(c.name) && !excludedColumns.includes(c.name));
              if (idCol) setColumnRole(idCol.name, 'Excluded');
            }}
          >
            <AlertTriangle className="w-3 h-3 text-amber-600" /> Exclude ID Columns
          </Button>
        </div>
        <Badge tone="slate">
          Preview stats · {selectedTable || 'No dataset'} ({datasetRows.length.toLocaleString()} loaded rows{datasetRows.length >= 1500 ? ', capped preview' : ''})
        </Badge>
      </div>

      {/* Distributions Grid */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
        <Card className="p-3">
          <div className="flex items-center justify-between mb-2">
            <h4 className="text-[12.5px] font-semibold text-[#0F172A]">
              Target Distribution ({targetColumn || 'Not selected'})
            </h4>
            <Badge tone="blue">Histogram</Badge>
          </div>
          <div className="h-[175px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={targetDist}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                <XAxis dataKey="name" tick={{ fontSize: 10, fill: '#64748B' }} />
                <YAxis tick={{ fontSize: 10, fill: '#64748B' }} width={28} />
                <Tooltip contentStyle={{ fontSize: 11, borderRadius: 6 }} />
                <Bar dataKey="count" fill="#2563EB" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card className="p-3">
          <div className="flex items-center justify-between mb-2">
            <h4 className="text-[12.5px] font-semibold text-[#0F172A]">Missing Value % by Column</h4>
            <Badge tone="amber">Completeness</Badge>
          </div>
          <div className="h-[175px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={missingChartData} layout="vertical" margin={{ left: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                <XAxis type="number" tick={{ fontSize: 10, fill: '#64748B' }} unit="%" />
                <YAxis type="category" dataKey="name" tick={{ fontSize: 10, fill: '#334155' }} width={95} />
                <Tooltip contentStyle={{ fontSize: 11, borderRadius: 6 }} />
                <Bar dataKey="pct" radius={[0, 4, 4, 0]}>
                  {missingChartData.map((entry, idx) => (
                    <Cell key={idx} fill={entry.pct > 0 ? '#D97706' : '#CBD5E1'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card className="p-3">
          <div className="flex items-center justify-between gap-2 mb-2">
            <h4 className="text-[12.5px] font-semibold text-[#0F172A] truncate">
              Category Freq {activeCategoricalCol ? `(${activeCategoricalCol})` : ''}
            </h4>
            {categoricalCols.length > 0 ? (
              <select
                value={activeCategoricalCol}
                onChange={(e) => setSelectedCategoricalColumn(e.target.value)}
                className="px-1.5 py-0.5 border border-[#E2E8F0] rounded text-[11px] bg-white font-mono max-w-[130px]"
              >
                {categoricalCols.map((c) => (
                  <option key={c.name} value={c.name}>{c.name}</option>
                ))}
              </select>
            ) : (
              <Badge tone="slate">No cat cols</Badge>
            )}
          </div>
          <div className="h-[175px]">
            {catFreqData.length === 0 ? (
              <div className="h-full flex items-center justify-center text-[11.5px] text-slate-400">
                No categorical column available in current preview.
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={catFreqData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                  <XAxis dataKey="name" tick={{ fontSize: 10, fill: '#64748B' }} />
                  <YAxis tick={{ fontSize: 10, fill: '#64748B' }} width={32} />
                  <Tooltip contentStyle={{ fontSize: 11, borderRadius: 6 }} />
                  <Bar dataKey="count" fill="#475569" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            )}
          </div>
        </Card>
      </div>

      {/* Column Profiling Table */}
      <Card className="overflow-hidden">
        <div className="px-3.5 py-2.5 border-b border-[#E2E8F0] flex items-center justify-between">
          <div>
            <h4 className="text-[13px] font-semibold text-[#0F172A]">Column Profiling Table</h4>
            <p className="text-[11px] text-[#64748B]">Click any column name to open its detailed profile drawer with statistics & distribution.</p>
          </div>
          <span className="text-[11px] text-[#64748B]">{eda.colProfiles.length} columns</span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-[12px]">
            <thead>
              <tr className="bg-slate-50 border-b border-[#E2E8F0] text-[10.5px] uppercase tracking-wider text-slate-500 font-semibold">
                <th className="px-3 py-2">Inc</th>
                <th className="px-3 py-2">Column</th>
                <th className="px-2.5 py-2">Type</th>
                <th className="px-2.5 py-2">Role</th>
                <th className="px-2.5 py-2 text-right">Missing %</th>
                <th className="px-2.5 py-2 text-right">Unique</th>
                <th className="px-2.5 py-2 text-right">Outlier %</th>
                <th className="px-2.5 py-2">Quality</th>
                <th className="px-2.5 py-2">Recommended</th>
                <th className="px-3 py-2 text-right">Action</th>
              </tr>
            </thead>
            <tbody>
              {eda.colProfiles.map((col) => {
                const role = columnRoles[col.name] || 'Feature';
                const included = role !== 'Excluded' && role !== 'Identifier';
                return (
                  <tr
                    key={col.name}
                    className={cn(
                      'border-b last:border-b-0 border-slate-100 hover:bg-blue-50/30',
                      !included && 'bg-slate-50/60 opacity-75'
                    )}
                  >
                    <td className="px-3 py-2">
                      <input
                        type="checkbox"
                        checked={included}
                        disabled={role === 'Target'}
                        onChange={() => setColumnRole(col.name, included ? 'Excluded' : 'Feature')}
                        className="rounded border-slate-300"
                      />
                    </td>
                    <td className="px-3 py-2">
                      <button
                        type="button"
                        onClick={() => setDrawerCol(col.name)}
                        className="font-mono font-semibold text-[#2563EB] hover:underline"
                      >
                        {col.name}
                      </button>
                    </td>
                    <td className="px-2.5 py-2">
                      <DataTypePill type={col.dataType} />
                    </td>
                    <td className="px-2.5 py-2">
                      <select
                        value={role}
                        onChange={(e) => setColumnRole(col.name, e.target.value as ColumnRole)}
                        className="px-2 py-1 border border-[#E2E8F0] rounded-[6px] text-[11.5px] bg-white"
                      >
                        {ROLE_OPTIONS.map((opt) => (
                          <option key={opt} value={opt}>{opt}</option>
                        ))}
                      </select>
                    </td>
                    <td className="px-2.5 py-2 text-right tabular-nums font-mono">
                      <span className={col.missingPct > 0 ? 'text-amber-700 font-semibold' : 'text-slate-500'}>
                        {col.missingPct.toFixed(1)}%
                      </span>
                    </td>
                    <td className="px-2.5 py-2 text-right tabular-nums font-mono">{col.uniqueCount}</td>
                    <td className="px-2.5 py-2 text-right tabular-nums font-mono">
                      {col.kind === 'numeric' ? `${col.outlierPct.toFixed(1)}%` : '—'}
                    </td>
                    <td className="px-2.5 py-2">
                      <Badge
                        tone={
                          col.qualityStatus === 'Leakage Risk'
                            ? 'red'
                            : col.qualityStatus === 'Healthy'
                              ? 'green'
                              : 'amber'
                        }
                      >
                        {col.qualityStatus}
                      </Badge>
                    </td>
                    <td className="px-2.5 py-2 text-[11.5px] text-slate-600">{col.recommendedAction}</td>
                    <td className="px-3 py-2 text-right">
                      <Button variant="ghost" size="xs" onClick={() => setDrawerCol(col.name)}>
                        <Eye className="w-3 h-3" /> Inspect
                      </Button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Card>

      {/* Column Profile Drawer */}
      <Drawer
        open={Boolean(activeProfile)}
        onClose={() => setDrawerCol(null)}
        title={activeProfile ? `Column Profile: ${activeProfile.name}` : ''}
        subtitle={activeProfile?.description}
      >
        {activeProfile && (
          <div className="space-y-4">
            <div className="flex items-center gap-2 flex-wrap">
              <DataTypePill type={activeProfile.dataType} />
              <Badge tone="blue">Role: {columnRoles[activeProfile.name] || 'Feature'}</Badge>
              <Badge tone={activeProfile.qualityStatus === 'Healthy' ? 'green' : 'amber'}>
                {activeProfile.qualityStatus}
              </Badge>
            </div>

            {activeProfile.summary && (
              <div className="grid grid-cols-2 gap-2 text-[12px]">
                {[
                  ['Mean', formatNumber(activeProfile.summary.mean)],
                  ['Median', formatNumber(activeProfile.summary.median)],
                  ['Std Dev', formatNumber(activeProfile.summary.std)],
                  ['IQR', formatNumber(activeProfile.summary.iqr)],
                  ['Min / Max', `${formatNumber(activeProfile.summary.min, 1)} / ${formatNumber(activeProfile.summary.max, 1)}`],
                  ['Skewness', formatNumber(activeProfile.summary.skewness)],
                  ['Outliers (IQR 1.5×)', `${activeProfile.summary.outlierCount} (${activeProfile.summary.outlierPct.toFixed(1)}%)`],
                  ['Missing', `${activeProfile.missingCount} (${activeProfile.missingPct.toFixed(1)}%)`],
                ].map(([label, val]) => (
                  <div key={label} className="bg-slate-50 border border-slate-200 rounded-[7px] p-2">
                    <div className="text-[10.5px] text-slate-500">{label}</div>
                    <div className="font-mono font-semibold text-[#0F172A] mt-0.5 tabular-nums">{val}</div>
                  </div>
                ))}
              </div>
            )}

            <Card className="p-3">
              <div className="text-[12px] font-semibold mb-2">Distribution</div>
              <div className="h-[180px]">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={drawerDist}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                    <XAxis dataKey="name" tick={{ fontSize: 10 }} />
                    <YAxis tick={{ fontSize: 10 }} width={28} />
                    <Tooltip contentStyle={{ fontSize: 11 }} />
                    <Bar dataKey="count" fill="#2563EB" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Card>

            <div>
              <div className="text-[12px] font-semibold mb-1.5">Example Values (Masking Applied)</div>
              <div className="flex flex-wrap gap-1.5">
                {datasetRows.slice(0, 8).map((r, i) => (
                  <span key={i} className="font-mono text-[11px] bg-slate-100 px-2 py-0.5 rounded border border-slate-200">
                    {activeProfile.isPii ? '••••••' : r[activeProfile.name] === null ? 'NULL' : String(r[activeProfile.name])}
                  </span>
                ))}
              </div>
            </div>

            <div className="bg-blue-50/70 border border-blue-200 rounded-[8px] p-3 text-[12px]">
              <div className="font-semibold text-blue-900">Recommended Action</div>
              <p className="text-slate-700 mt-1">{activeProfile.recommendedAction}</p>
              <div className="flex gap-2 mt-2.5">
                <Button
                  variant="primary"
                  size="xs"
                  onClick={() => {
                    if (/(^id$|_id$|uuid)/i.test(activeProfile.name)) {
                      setColumnRole(activeProfile.name, 'Excluded');
                    } else if (activeProfile.missingPct > 0) {
                      updateColumnPrep(activeProfile.name, { imputation: 'median', accepted: true });
                    }
                    setDrawerCol(null);
                  }}
                >
                  Apply Recommendation
                </Button>
                <Button variant="secondary" size="xs" onClick={() => setColumnRole(activeProfile.name, 'Excluded')}>
                  Exclude Column
                </Button>
              </div>
            </div>
          </div>
        )}
      </Drawer>
    </div>
  );
}
