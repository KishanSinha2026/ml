import { useCallback, useEffect, useMemo, useState } from 'react';
import { Loader2, RefreshCw } from 'lucide-react';
import { api } from '../../services/apiClient';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Cell,
} from 'recharts';
import { Badge, Button, TabsBar } from '../../components/ui/primitives';
import { useAutoMLStore } from '../../stores/useAutoMLStore';
import {
  buildHistogram,
  computeCorrelationValue,
  computeHalfSplitPSI,
  computeNumericSummary,
  inferSchemaFromRows,
} from '../../utils/stats';
import { cn } from '../../utils/cn';

type ValidationTab = 'checks' | 'distributions' | 'correlation' | 'drift' | 'columns';

interface CheckItem {
  id: string;
  title: string;
  detail: string;
  status: 'Pass' | 'Warning' | 'Blocking';
}

export function ValidationStepV2() {
  const {
    datasetRows,
    selectedConnectionId,
    selectedSchema,
    selectedTable,
    uploadedSnapshot,
    selectedDatasetColumns,
    targetColumn,
    mlCategory,
    excludedColumns,
    corrMethod,
    corrThreshold,
    backendConnected,
    addStepLogs,
    clearStepLogs,
    setCorrSettings,
  } = useAutoMLStore();

  const [tab, setTab] = useState<ValidationTab>('checks');
  const [validating, setValidating] = useState(false);
  const [valError, setValError] = useState<string | null>(null);
  const [valDurationMs, setValDurationMs] = useState<number | null>(null);
  const [backendChecks, setBackendChecks] = useState<CheckItem[] | null>(null);

  const runRealValidation = useCallback(async () => {
    if (!backendConnected || !selectedTable || datasetRows.length === 0) return;
    setValidating(true);
    setValError(null);
    clearStepLogs('Validation');
    addStepLogs([{ stage: 'Validation', level: 'INFO', message: `Connecting to backend validator for '${selectedTable}'...` }]);
    try {
      const activeSnapId =
        uploadedSnapshot &&
        uploadedSnapshot.connection === selectedConnectionId &&
        uploadedSnapshot.schema === selectedSchema &&
        uploadedSnapshot.table === selectedTable
          ? uploadedSnapshot.id
          : undefined;
      const res = await api.runValidation({
        connection_id: selectedConnectionId,
        schema_name: selectedSchema,
        table_name: selectedTable,
        snapshot_id: activeSnapId,
        selected_columns: selectedDatasetColumns,
        target_column: targetColumn || undefined,
        excluded_columns: excludedColumns,
        ml_category: mlCategory,
        corr_method: corrMethod,
        corr_threshold: corrThreshold,
      });
      setBackendChecks(res.checks);
      setValDurationMs(res.duration_ms);
      addStepLogs(res.logs);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setValError(msg);
      addStepLogs([{ stage: 'Validation', level: 'ERR', message: `Validation failed: ${msg}` }]);
    } finally {
      setValidating(false);
    }
  }, [backendConnected, selectedConnectionId, selectedSchema, selectedTable, selectedDatasetColumns, targetColumn, excludedColumns, mlCategory, corrMethod, corrThreshold, datasetRows.length, addStepLogs, clearStepLogs]);

  useEffect(() => {
    if (backendConnected && selectedTable && datasetRows.length > 0) {
      void runRealValidation();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [backendConnected, selectedConnectionId, selectedTable, targetColumn, mlCategory]);
  const schemaCols = useMemo(() => inferSchemaFromRows(datasetRows), [datasetRows]);
  const numericCols = useMemo(() => schemaCols.filter((c) => c.kind === 'numeric'), [schemaCols]);
  const [selectedNumCol, setSelectedNumCol] = useState<string>('');

  const activeNumCol =
    numericCols.some((c) => c.name === selectedNumCol)
      ? selectedNumCol
      : numericCols.find((c) => c.name === targetColumn)?.name || numericCols[0]?.name || '';

  const columnMetrics = useMemo(() => {
    return schemaCols.map((col) => {
      const vals = datasetRows.map((r) => r[col.name]);
      const missing = vals.filter((v) => v === null || v === undefined || v === '').length;
      const missingPct = datasetRows.length ? (missing / datasetRows.length) * 100 : 0;
      const nonNull = vals.filter((v) => v !== null && v !== undefined && v !== '').map(String);
      const unique = new Set(nonNull).size;
      const isNum = col.kind === 'numeric';
      const summary = isNum ? computeNumericSummary(datasetRows, col.name, 1.5) : null;
      const lower = col.name.toLowerCase();
      const flags: string[] = [];
      if (col.isPrimaryKey || (unique === datasetRows.length && datasetRows.length > 10 && !isNum)) flags.push('Identifier');
      if (/(email|phone|ssn|password|full_name|first_name|last_name|address|token|secret)/.test(lower)) flags.push('Sensitive');
      if (unique <= 1 && datasetRows.length > 0) flags.push('Constant');
      if (missingPct >= 30) flags.push('High missing');
      return {
        name: col.name,
        kind: col.kind,
        missing,
        missingPct,
        unique,
        outlierPct: summary ? summary.outlierPct : null,
        flags,
      };
    });
  }, [datasetRows, schemaCols]);

  const driftItems = useMemo(
    () => computeHalfSplitPSI(datasetRows, [targetColumn, ...excludedColumns].filter(Boolean)),
    [datasetRows, targetColumn, excludedColumns]
  );

  const checks = useMemo<CheckItem[]>(() => {
    if (datasetRows.length === 0) {
      return [
        {
          id: 'dataset',
          title: 'Dataset availability',
          detail: 'No CSV dataset is loaded yet. Return to Step 2 (Source) to upload a CSV file.',
          status: 'Blocking',
        },
      ];
    }
    const items: CheckItem[] = [];
    items.push({
      id: 'access',
      title: 'Dataset accessibility',
      detail: `Loaded "${selectedTable}" with ${datasetRows.length} rows and ${schemaCols.length} columns.`,
      status: 'Pass',
    });

    const targetMeta = schemaCols.find((c) => c.name === targetColumn);
    if (!targetColumn || !targetMeta) {
      items.push({
        id: 'target',
        title: 'Target column availability',
        detail: 'No target column assigned yet. You can set or adjust target (Y) in Step 4 (Features).',
        status: mlCategory === 'clustering' || mlCategory === 'anomaly_detection' ? 'Pass' : 'Warning',
      });
    } else {
      const tStats = columnMetrics.find((c) => c.name === targetColumn);
      items.push({
        id: 'target',
        title: 'Target availability',
        detail: `Target "${targetColumn}" exists with ${tStats?.missing ?? 0} missing values (${(tStats?.missingPct ?? 0).toFixed(1)}%).`,
        status: (tStats?.missing ?? 0) > 0 ? 'Warning' : 'Pass',
      });

      const looksBinary = (tStats?.unique ?? 0) <= 2;
      if (mlCategory === 'regression' && (targetMeta.kind !== 'numeric' || looksBinary)) {
        items.push({
          id: 'target_type',
          title: 'Target matches the ML type',
          detail: `"${targetColumn}" looks categorical or binary, while ML type is Regression. Pick a numeric column in Step 4 or switch to Classification.`,
          status: 'Warning',
        });
      } else {
        items.push({
          id: 'target_type',
          title: 'Target matches the ML type',
          detail: `"${targetColumn}" (${targetMeta.dataType}, ${tStats?.unique ?? 0} unique) matches ${mlCategory}.`,
          status: 'Pass',
        });
      }
    }

    const highDrift = driftItems.filter((d) => d.status === 'Critical');
    const warnDrift = driftItems.filter((d) => d.status === 'Warning');
    items.push({
      id: 'drift',
      title: 'Data drift inside the training data',
      detail:
        highDrift.length > 0
          ? `Critical shift (PSI ≥ 0.25) between older and newer rows in: ${highDrift.map((d) => d.column).join(', ')}.`
          : warnDrift.length > 0
            ? `Moderate shift (PSI ≥ 0.10) in: ${warnDrift.map((d) => d.column).join(', ')}.`
            : 'Older and newer rows look alike for every checked input column.',
      status: highDrift.length > 0 ? 'Warning' : 'Pass',
    });

    items.push({
      id: 'sample_size',
      title: 'Sample size',
      detail: `${datasetRows.length} records loaded${datasetRows.length < 100 ? ' (recommend ≥ 100 for stable CV).' : ' (sufficient for k-fold cross-validation).'}.`,
      status: datasetRows.length < 50 ? 'Warning' : 'Pass',
    });

    const dupSet = new Set(datasetRows.map((r) => JSON.stringify(r)));
    const dupCount = datasetRows.length - dupSet.size;
    items.push({
      id: 'duplicates',
      title: 'Duplicate records',
      detail: dupCount > 0 ? `${dupCount} exact duplicate rows detected (${((dupCount / datasetRows.length) * 100).toFixed(1)}%).` : 'No exact duplicate rows detected.',
      status: dupCount > 0 ? 'Warning' : 'Pass',
    });

    const sensitiveIncluded = columnMetrics.filter(
      (c) => c.flags.includes('Sensitive') && !excludedColumns.includes(c.name)
    );
    if (sensitiveIncluded.length > 0) {
      items.push({
        id: 'sensitive',
        title: 'Sensitive feature review',
        detail: `Potential PII columns not yet excluded: ${sensitiveIncluded.map((c) => c.name).join(', ')}. Review and mark Skip in Step 4 (Features).`,
        status: 'Warning',
      });
    }

    const idIncluded = columnMetrics.filter(
      (c) => c.flags.includes('Identifier') && !excludedColumns.includes(c.name) && c.name !== targetColumn
    );
    if (idIncluded.length > 0) {
      items.push({
        id: 'id_leakage',
        title: 'Identifier leakage check',
        detail: `Identifier-like columns included: ${idIncluded.map((c) => c.name).join(', ')}. Exclude them in Step 4 to avoid leakage.`,
        status: 'Warning',
      });
    }
    return items;
  }, [datasetRows, selectedTable, schemaCols, targetColumn, mlCategory, columnMetrics, driftItems, excludedColumns]);

  const displayedChecks = backendChecks ?? checks;
  const passCount = displayedChecks.filter((c) => c.status === 'Pass').length;
  const warnCount = displayedChecks.filter((c) => c.status === 'Warning').length;
  const blockCount = displayedChecks.filter((c) => c.status === 'Blocking').length;

  const missingData = useMemo(
    () =>
      [...columnMetrics]
        .sort((a, b) => b.missingPct - a.missingPct)
        .slice(0, 12)
        .map((c) => ({ name: c.name, pct: Number(c.missingPct.toFixed(2)) })),
    [columnMetrics]
  );

  const targetDist = useMemo(() => {
    if (!targetColumn || datasetRows.length === 0) return [];
    const meta = schemaCols.find((c) => c.name === targetColumn);
    if (!meta) return [];
    if (meta.kind === 'numeric') {
      const vals = datasetRows.map((r) => Number(r[targetColumn])).filter((v) => Number.isFinite(v));
      const uniq = new Set(vals);
      if (uniq.size > 6) {
        return buildHistogram(vals, 10).map((b, i) => ({ label: b.bin, count: b.count, fill: i % 2 === 0 ? '#3B82F6' : '#2563EB' }));
      }
    }
    const counts = new Map<string, number>();
    for (const r of datasetRows) {
      const v = r[targetColumn];
      const key = v === null || v === undefined || v === '' ? 'null' : String(v);
      counts.set(key, (counts.get(key) || 0) + 1);
    }
    return Array.from(counts.entries())
      .sort((a, b) => b[1] - a[1])
      .slice(0, 10)
      .map(([label, count], i) => ({ label, count, fill: i === 1 && counts.size === 2 ? '#F43F5E' : '#3B82F6' }));
  }, [datasetRows, targetColumn, schemaCols]);

  const numHist = useMemo(() => {
    if (!activeNumCol) return [];
    const vals = datasetRows.map((r) => Number(r[activeNumCol])).filter((v) => Number.isFinite(v));
    return buildHistogram(vals, 12).map((b, i) => ({ bin: `bin ${i + 1}`, range: `${b.low.toFixed(1)}–${b.high.toFixed(1)}`, count: b.count }));
  }, [datasetRows, activeNumCol]);

  const corrCols = useMemo(() => numericCols.slice(0, 8), [numericCols]);
  const corrMatrix = useMemo(() => {
    return corrCols.map((rowCol) =>
      corrCols.map((colCol) => {
        const res = computeCorrelationValue(datasetRows, rowCol.name, colCol.name, 'numeric', 'numeric', corrMethod);
        return res.value ?? 0;
      })
    );
  }, [datasetRows, corrCols, corrMethod]);

  const cellStyle = (v: number, isDiag: boolean) => {
    if (isDiag) return { background: '#F1F5F9', color: '#0F172A' };
    const abs = Math.min(1, Math.abs(v));
    if (v >= 0) {
      return {
        background: `rgba(59, 130, 246, ${0.12 + abs * 0.72})`,
        color: abs > 0.52 ? '#FFFFFF' : '#0F172A',
      };
    }
    return {
      background: `rgba(239, 68, 68, ${0.12 + abs * 0.72})`,
      color: abs > 0.52 ? '#FFFFFF' : '#0F172A',
    };
  };

  return (
    <div className="bg-white border border-[#E2E8F0] rounded-[12px] p-6 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-[16px] font-semibold text-[#0F172A]">
            Step 3 · Data validation and profiling
          </h2>
          <p className="text-[11.5px] text-[#64748B] mt-0.5">
            {validating
              ? 'Running live backend validation & logging every check…'
              : valDurationMs !== null
                ? `Verified by backend in ${valDurationMs} ms — live logs shown in right panel.`
                : 'Runs real backend profiling, leakage, constant-col & PSI drift checks.'}
          </p>
        </div>
        <div className="flex items-center gap-1.5 flex-wrap">
          <Badge tone="green">{passCount} passed</Badge>
          <Badge tone="amber">{warnCount} warnings</Badge>
          <Badge tone="red">{blockCount} blocking</Badge>
          <Button
            variant="secondary"
            size="xs"
            disabled={validating || !backendConnected || !selectedTable}
            onClick={() => void runRealValidation()}
          >
            {validating ? <Loader2 className="w-3 h-3 animate-spin" /> : <RefreshCw className="w-3 h-3" />}
            Re-run
          </Button>
        </div>
      </div>

      {valError && (
        <div className="rounded-[9px] border border-red-200 bg-red-50 px-3.5 py-2.5 text-[12px] text-red-700">
          {valError}
        </div>
      )}

      <TabsBar
        active={tab}
        onChange={setTab}
        tabs={[
          { id: 'checks', label: 'Checks' },
          { id: 'distributions', label: 'Distributions' },
          { id: 'correlation', label: 'Correlation' },
          { id: 'drift', label: 'Data drift' },
          { id: 'columns', label: 'Columns' },
        ]}
      />

      {tab === 'checks' && (
        <div className="space-y-2.5">
          {displayedChecks.map((ck) => (
            <div
              key={ck.id}
              className={cn(
                'rounded-[10px] border p-4 transition-colors',
                ck.status === 'Pass' && 'border-[#E2E8F0] bg-white',
                ck.status === 'Warning' && 'border-amber-300 bg-amber-50/40',
                ck.status === 'Blocking' && 'border-red-300 bg-red-50/50'
              )}
            >
              <div className="flex items-center gap-2">
                <Badge tone={ck.status === 'Pass' ? 'green' : ck.status === 'Warning' ? 'amber' : 'red'}>
                  {ck.status}
                </Badge>
                <span className="text-[13.5px] font-semibold text-[#0F172A]">{ck.title}</span>
              </div>
              <p className="text-[12.5px] text-[#475569] mt-1.5">{ck.detail}</p>
            </div>
          ))}
        </div>
      )}

      {tab === 'distributions' && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div>
              <h3 className="text-[13px] font-semibold text-[#0F172A] mb-3">Missing values by column (%)</h3>
              <div className="h-[240px]">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={missingData} layout="vertical" margin={{ left: 20, right: 16 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#F1F5F9" />
                    <XAxis type="number" tick={{ fontSize: 11 }} />
                    <YAxis type="category" dataKey="name" width={110} tick={{ fontSize: 11 }} />
                    <Tooltip formatter={(v) => [`${v}%`, 'Missing']} />
                    <Bar dataKey="pct" fill="#F97316" radius={[0, 4, 4, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div>
              <h3 className="text-[13px] font-semibold text-[#0F172A] mb-3">
                Target distribution {targetColumn ? `(${targetColumn})` : ''}
              </h3>
              {targetDist.length === 0 ? (
                <div className="h-[240px] flex items-center justify-center text-[12px] text-[#64748B] border border-dashed rounded-[8px]">
                  Select a target column in Step 4 (Features) to preview target distribution.
                </div>
              ) : (
                <div className="h-[240px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={targetDist} margin={{ left: 0, right: 12 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#F1F5F9" />
                      <XAxis dataKey="label" tick={{ fontSize: 11 }} />
                      <YAxis tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Bar dataKey="count" radius={[4, 4, 0, 0]}>
                        {targetDist.map((entry, idx) => (
                          <Cell key={idx} fill={entry.fill} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              )}
            </div>
          </div>

          <div>
            <div className="flex flex-wrap items-center gap-3 mb-3">
              <h3 className="text-[13px] font-semibold text-[#0F172A]">Numerical feature distribution</h3>
              {numericCols.length > 0 && (
                <select
                  value={activeNumCol}
                  onChange={(e) => setSelectedNumCol(e.target.value)}
                  className="px-3 py-1.5 bg-white border border-[#E2E8F0] rounded-[7px] text-[12.5px]"
                >
                  {numericCols.map((c) => (
                    <option key={c.name} value={c.name}>{c.name}</option>
                  ))}
                </select>
              )}
            </div>
            {numHist.length === 0 ? (
              <div className="h-[180px] flex items-center justify-center text-[12px] text-[#64748B] border border-dashed rounded-[8px]">
                No numeric columns available.
              </div>
            ) : (
              <div className="h-[230px]">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={numHist}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#F1F5F9" />
                    <XAxis dataKey="bin" tick={{ fontSize: 11 }} />
                    <YAxis tick={{ fontSize: 11 }} />
                    <Tooltip labelFormatter={(_, payload) => payload?.[0]?.payload?.range || ''} />
                    <Bar dataKey="count" fill="#3B82F6" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>
        </div>
      )}

      {tab === 'correlation' && (
        <div className="space-y-3">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <h3 className="text-[13.5px] font-semibold text-[#0F172A]">Correlation between numeric features</h3>
              <p className="text-[12px] text-[#64748B] mt-0.5">
                Each cell shows how two numeric columns move together in <strong>{selectedTable}</strong>. Showing {corrCols.length} numeric columns.
              </p>
            </div>
            <select
              value={corrMethod}
              onChange={(e) => setCorrSettings({ corrMethod: e.target.value as typeof corrMethod })}
              className="px-2.5 py-1.5 bg-white border border-[#E2E8F0] rounded-[7px] text-[12px]"
            >
              <option value="pearson">Pearson (r)</option>
              <option value="spearman">Spearman (ρ)</option>
              <option value="kendall">Kendall (τ)</option>
            </select>
          </div>

          <div className="flex items-center gap-4 text-[12px] text-[#475569]">
            <span className="font-medium text-[#0F172A]">How to read a cell</span>
            <span className="inline-flex items-center gap-1.5"><span className="w-3 h-3 rounded-[3px] bg-[#2563EB]" /> +1.00 same direction</span>
            <span className="inline-flex items-center gap-1.5"><span className="w-3 h-3 rounded-[3px] bg-slate-200" /> 0.00 no link</span>
            <span className="inline-flex items-center gap-1.5"><span className="w-3 h-3 rounded-[3px] bg-[#EF4444]" /> -1.00 opposite direction</span>
          </div>

          {corrCols.length < 2 ? (
            <div className="py-10 text-center text-[12.5px] text-[#64748B] border border-dashed rounded-[8px]">
              Need at least 2 numeric columns to compute a correlation matrix.
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full border-separate border-spacing-1.5 text-[12px]">
                <thead>
                  <tr>
                    <th className="text-left px-2 py-1 text-[#64748B] font-medium">Feature</th>
                    {corrCols.map((c) => (
                      <th key={c.name} className="text-left px-2 py-1 font-mono font-semibold text-[#0F172A] min-w-[110px]">
                        {c.name}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {corrCols.map((rCol, i) => (
                    <tr key={rCol.name}>
                      <td className="px-2 py-2 font-mono font-semibold text-[#0F172A] whitespace-nowrap">
                        {rCol.name}
                      </td>
                      {corrCols.map((cCol, j) => {
                        const val = corrMatrix[i][j];
                        const st = cellStyle(val, i === j);
                        return (
                          <td
                            key={cCol.name}
                            style={st}
                            className="px-3 py-3 rounded-[6px] text-center font-mono font-semibold tabular-nums"
                          >
                            {val.toFixed(2)}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      {tab === 'drift' && (
        <div className="space-y-3">
          <div>
            <h3 className="text-[13.5px] font-semibold text-[#0F172A]">Older rows against newer rows, per input column (PSI)</h3>
            <p className="text-[12px] text-[#64748B] mt-0.5">
              Compares the first half vs second half of the active dataset using Population Stability Index. Warn at 0.10, critical at 0.25.
            </p>
          </div>
          {driftItems.length === 0 ? (
            <div className="py-10 text-center text-[12.5px] text-[#64748B] border border-dashed rounded-[8px]">
              Need at least 16 rows to compute half-split PSI drift.
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-[12.5px]">
                <thead>
                  <tr className="border-b border-[#E2E8F0] text-[11.5px] text-[#64748B] font-medium">
                    <th className="py-2.5 pr-4 w-[200px]">Column</th>
                    <th className="py-2.5 px-3">PSI</th>
                    <th className="py-2.5 px-3 text-right w-[80px]">Score</th>
                    <th className="py-2.5 pl-3 w-[100px]">Status</th>
                  </tr>
                </thead>
                <tbody>
                  {driftItems.map((item) => {
                    const maxScale = 0.35;
                    const barPct = Math.min(100, (item.psi / maxScale) * 100);
                    const warnPct = (0.1 / maxScale) * 100;
                    const critPct = (0.25 / maxScale) * 100;
                    return (
                      <tr key={item.column} className="border-b last:border-b-0 border-slate-100">
                        <td className="py-3 pr-4 font-mono font-semibold text-[#0F172A]">{item.column}</td>
                        <td className="py-3 px-3">
                          <div className="relative h-2.5 bg-slate-100 rounded-full overflow-visible">
                            <div
                              className={cn(
                                'h-full rounded-full transition-all',
                                item.status === 'Critical'
                                  ? 'bg-[#DC2626]'
                                  : item.status === 'Warning'
                                    ? 'bg-[#D97706]'
                                    : 'bg-[#2563EB]'
                              )}
                              style={{ width: `${Math.max(2, barPct)}%` }}
                            />
                            <div
                              className="absolute -top-1 bottom-[-4px] w-[1.5px] bg-[#D97706]"
                              style={{ left: `${warnPct}%` }}
                              title="Warning threshold: 0.10"
                            />
                            <div
                              className="absolute -top-1 bottom-[-4px] w-[1.5px] bg-[#DC2626]"
                              style={{ left: `${critPct}%` }}
                              title="Critical threshold: 0.25"
                            />
                          </div>
                        </td>
                        <td className="py-3 px-3 text-right font-mono tabular-nums text-[#0F172A]">
                          {item.psi.toFixed(3)}
                        </td>
                        <td className="py-3 pl-3">
                          <Badge tone={item.status === 'Critical' ? 'red' : item.status === 'Warning' ? 'amber' : 'slate'}>
                            {item.status}
                          </Badge>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      {tab === 'columns' && (
        <div className="overflow-x-auto border border-[#E2E8F0] rounded-[10px]">
          <table className="w-full text-left border-collapse text-[12.5px]">
            <thead>
              <tr className="bg-slate-50 border-b border-[#E2E8F0] text-[11.5px] text-[#64748B] font-semibold">
                <th className="px-4 py-2.5">Column</th>
                <th className="px-4 py-2.5">Cardinality</th>
                <th className="px-4 py-2.5 text-right">Outliers %</th>
                <th className="px-4 py-2.5">Flags</th>
              </tr>
            </thead>
            <tbody>
              {columnMetrics.map((c) => (
                <tr key={c.name} className="border-b last:border-b-0 border-slate-100">
                  <td className="px-4 py-2.5 font-mono font-semibold text-[#0F172A]">{c.name}</td>
                  <td className="px-4 py-2.5 tabular-nums text-[#334155]">
                    {c.unique.toLocaleString()}
                    {c.unique === datasetRows.length && datasetRows.length > 0 ? ' (unique)' : ''}
                  </td>
                  <td className="px-4 py-2.5 text-right font-mono tabular-nums text-[#334155]">
                    {c.outlierPct !== null ? c.outlierPct.toFixed(1) : '–'}
                  </td>
                  <td className="px-4 py-2.5">
                    <div className="flex flex-wrap gap-1">
                      {c.flags.map((f) => (
                        <Badge
                          key={f}
                          tone={
                            f === 'Sensitive' || f === 'High missing'
                              ? 'amber'
                              : f === 'Constant'
                                ? 'red'
                                : 'slate'
                          }
                        >
                          {f}
                        </Badge>
                      ))}
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
