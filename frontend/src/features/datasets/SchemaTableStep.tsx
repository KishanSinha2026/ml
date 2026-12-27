import { useEffect, useRef, useState } from 'react';
import {
  Search,
  ChevronRight,
  Plus,
  KeyRound,
  ArrowRight,
  GitMerge,
  Code2,
  Table2,
  Save,
  Check,
  RefreshCw,
} from 'lucide-react';
import { Button, Card, DataTypePill, InfoBanner } from '../../components/ui/primitives';
import { api } from '../../services/apiClient';
import { useAutoMLStore } from '../../stores/useAutoMLStore';
import type { DatasetRow, SchemaGroup } from '../../types/automl';
import { cn } from '../../utils/cn';

export function SchemaTableStep({ onContinue }: { onContinue: () => void }) {
  const {
    selectedConnectionId,
    selectedSchema,
    selectedTable,
    addedTables,
    selectedDatasetColumns,
    joins,
    rowFilterSql,
    customSqlMode,
    customSqlText,
    samplingStrategy,
    sampleSize,
    targetColumn,
    randomSeed,
    datasetName,
    datasetDescription,
    datasetVersion,
    backendConnected,
    setSelectedSchema,
    setSelectedTable,
    toggleAddedTable,
    toggleDatasetColumn,
    addJoin,
    removeJoin,
    setDatasetMeta,
  } = useAutoMLStore();

  const [schemas, setSchemas] = useState<SchemaGroup[]>([]);
  const [previewRows, setPreviewRows] = useState<DatasetRow[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [schemaSearch, setSchemaSearch] = useState('');
  const [tableSearch, setTableSearch] = useState('');
  const [colSearch, setColSearch] = useState('');
  const [bottomTab, setBottomTab] = useState<'preview' | 'join' | 'sql'>('preview');
  const [snapshotToast, setSnapshotToast] = useState<string | null>(null);
  const [joinRightTable, setJoinRightTable] = useState('');
  const [joinLeftCol, setJoinLeftCol] = useState('');
  const [joinRightCol, setJoinRightCol] = useState('');
  const [joinType, setJoinType] = useState<'LEFT' | 'INNER' | 'RIGHT' | 'FULL'>('LEFT');
  const previewReqRef = useRef(0);

  const loadSchemas = async () => {
    if (!backendConnected || !selectedConnectionId) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.discoverSchemas(selectedConnectionId);
      setSchemas(res.schemas);
      const firstSchema = res.schemas[0];
      if (firstSchema && !res.schemas.some((s) => s.name === selectedSchema)) {
        setSelectedSchema(firstSchema.name);
        if (firstSchema.tables[0]) setSelectedTable(firstSchema.tables[0].name);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setSchemas([]);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadSchemas();
  }, [backendConnected, selectedConnectionId]);

  useEffect(() => {
    if (!backendConnected || !selectedConnectionId || !selectedTable) {
      setPreviewRows([]);
      return;
    }
    const reqId = ++previewReqRef.current;
    api
      .previewDataset(selectedConnectionId, selectedTable, selectedSchema, 50)
      .then((res) => {
        if (reqId === previewReqRef.current) setPreviewRows(res.rows);
      })
      .catch(() => {
        if (reqId === previewReqRef.current) setPreviewRows([]);
      });
  }, [backendConnected, selectedConnectionId, selectedSchema, selectedTable]);

  const activeSchemaGroup = schemas.find((s) => s.name === selectedSchema) ?? schemas[0];
  const activeTableObj = activeSchemaGroup?.tables.find((t) => t.name === selectedTable) ?? activeSchemaGroup?.tables[0];

  const filteredSchemas = schemas.filter((s) => s.name.toLowerCase().includes(schemaSearch.toLowerCase()));
  const filteredTables = (activeSchemaGroup?.tables || []).filter((t) => t.name.toLowerCase().includes(tableSearch.toLowerCase()));
  const filteredColumns = (activeTableObj?.columns || []).filter((c) => c.name.toLowerCase().includes(colSearch.toLowerCase()));

  const handleSaveSnapshot = async () => {
    try {
      const res = await api.createSnapshot({
        name: datasetName || selectedTable,
        description: datasetDescription,
        connection_id: selectedConnectionId,
        schema_name: selectedSchema,
        table_name: selectedTable,
        selected_columns: selectedDatasetColumns,
        joins,
        row_filter_sql: rowFilterSql,
        custom_sql: customSqlMode ? customSqlText : '',
        sampling_strategy: samplingStrategy,
        sample_size: sampleSize,
        target_column: targetColumn || '',
        random_seed: randomSeed,
      });
      useAutoMLStore.setState({
        datasetVersion: res.version,
        uploadedSnapshot: {
          id: res.id,
          connection: selectedConnectionId,
          schema: selectedSchema,
          table: selectedTable,
        },
      });
      setSnapshotToast(`Saved persistent snapshot "${res.name}" (${res.version} · id=${res.id} · ${res.row_count} rows × ${res.column_count} cols).`);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const rightTableObj = (activeSchemaGroup?.tables || []).find((t) => t.name === joinRightTable);
  const canAddJoin = Boolean(
    activeTableObj &&
    rightTableObj &&
    activeTableObj.columns.some((c) => c.name === joinLeftCol) &&
    rightTableObj.columns.some((c) => c.name === joinRightCol)
  );

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-[16px] font-semibold text-[#0F172A]">Schema & Table Selection (Live Discovery)</h2>
          <p className="text-[12.5px] text-[#64748B]">
            Dynamically introspected via SQLAlchemy <code>inspect()</code> from the selected connection. Zero hardcoded schemas.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Button variant="secondary" onClick={loadSchemas} disabled={loading}>
            <RefreshCw className={cn('w-3.5 h-3.5', loading && 'animate-spin')} /> Refresh Schemas
          </Button>
          <Button variant="secondary" onClick={handleSaveSnapshot} disabled={!activeTableObj}>
            <Save className="w-3.5 h-3.5" /> Save Snapshot
          </Button>
          <Button variant="primary" onClick={onContinue}>
            Continue to Model Config <ArrowRight className="w-3.5 h-3.5" />
          </Button>
        </div>
      </div>

      {!backendConnected && <InfoBanner tone="red">Backend unavailable. No mock schemas or tables displayed.</InfoBanner>}
      {error && <InfoBanner tone="red">{error}</InfoBanner>}
      {snapshotToast && <InfoBanner tone="green">{snapshotToast}</InfoBanner>}

      {schemas.length === 0 ? (
        <Card className="p-8 text-center text-[13px] text-[#64748B]">
          {loading ? 'Introspecting live database schemas...' : 'No schemas discovered yet. Verify your connection in Step 1.'}
        </Card>
      ) : (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-3 items-start">
          <div className="xl:col-span-9 grid grid-cols-1 md:grid-cols-11 gap-2 items-stretch">
            <Card className="md:col-span-3 flex flex-col max-h-[380px]">
              <div className="px-3 py-2.5 border-b border-slate-100 font-semibold text-[12.5px] flex items-center gap-2">
                <span className="w-5 h-5 rounded-full bg-[#2563EB] text-white text-[11px] flex items-center justify-center">1</span>
                Schema ({schemas.length})
              </div>
              <div className="p-2 border-b border-slate-100">
                <div className="relative">
                  <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-1/2 -translate-y-1/2" />
                  <input value={schemaSearch} onChange={(e) => setSchemaSearch(e.target.value)} placeholder="Search schema..." className="w-full pl-7 pr-2 py-1.5 border rounded-[7px] text-[12px]" />
                </div>
              </div>
              <div className="overflow-y-auto p-2 space-y-1">
                {filteredSchemas.map((s) => (
                  <button
                    key={s.name}
                    type="button"
                    onClick={() => { setSelectedSchema(s.name); if (s.tables[0]) setSelectedTable(s.tables[0].name); }}
                    className={cn('w-full text-left px-2.5 py-2 rounded-[8px] border text-[12.5px]', s.name === activeSchemaGroup?.name ? 'bg-blue-50/70 border-blue-200 text-[#2563EB] font-semibold' : 'border-transparent hover:bg-slate-50')}
                  >
                    {s.name} <span className="text-[11px] text-slate-400">({s.tables.length})</span>
                  </button>
                ))}
              </div>
            </Card>

            <div className="hidden md:flex items-center justify-center text-blue-400"><ArrowRight className="w-4 h-4" /></div>

            <Card className="md:col-span-3 flex flex-col max-h-[380px]">
              <div className="px-3 py-2.5 border-b border-slate-100 font-semibold text-[12.5px] flex items-center gap-2 truncate">
                <span className="w-5 h-5 rounded-full bg-[#2563EB] text-white text-[11px] flex items-center justify-center shrink-0">2</span>
                Tables ({filteredTables.length})
              </div>
              <div className="p-2 border-b border-slate-100">
                <input value={tableSearch} onChange={(e) => setTableSearch(e.target.value)} placeholder="Search table..." className="w-full px-2.5 py-1.5 border rounded-[7px] text-[12px]" />
              </div>
              <div className="overflow-y-auto p-2 space-y-1">
                {filteredTables.map((t) => {
                  const active = t.name === activeTableObj?.name;
                  return (
                    <button
                      key={t.name}
                      type="button"
                      onClick={() => setSelectedTable(t.name)}
                      className={cn('w-full text-left px-2.5 py-2 rounded-[8px] border flex items-start justify-between', active ? 'bg-blue-50/70 border-blue-200' : 'border-transparent hover:bg-slate-50')}
                    >
                      <div className="min-w-0">
                        <div className={cn('text-[12px] font-mono font-semibold truncate', active && 'text-[#2563EB]')}>
                          {t.name} {addedTables.includes(t.name) && <Check className="w-3 h-3 text-emerald-600 inline" />}
                        </div>
                        <div className="text-[10.5px] text-slate-500 tabular-nums">{t.rowCount.toLocaleString()} rows · {t.columns.length} cols</div>
                      </div>
                      <ChevronRight className="w-3.5 h-3.5 text-blue-400 shrink-0 mt-0.5" />
                    </button>
                  );
                })}
              </div>
            </Card>

            <div className="hidden md:flex items-center justify-center text-blue-400"><ArrowRight className="w-4 h-4" /></div>

            <Card className="md:col-span-3 flex flex-col max-h-[380px]">
              <div className="px-3 py-2.5 border-b border-slate-100 flex items-center justify-between gap-1">
                <span className="font-semibold text-[12.5px] truncate">{activeTableObj?.name || 'Columns'}</span>
                {activeTableObj && (
                  <Button size="xs" variant="primary" onClick={() => toggleAddedTable(activeTableObj.name)}>
                    <Plus className="w-3 h-3" /> Use
                  </Button>
                )}
              </div>
              <div className="p-2 border-b border-slate-100">
                <input value={colSearch} onChange={(e) => setColSearch(e.target.value)} placeholder="Search column..." className="w-full px-2.5 py-1.5 border rounded-[7px] text-[12px]" />
              </div>
              <div className="overflow-y-auto p-2 space-y-1">
                {filteredColumns.map((col) => (
                  <label key={col.name} className="flex items-center justify-between gap-2 px-2 py-1.5 rounded border border-slate-100 text-[11.5px] cursor-pointer hover:bg-slate-50">
                    <span className="flex items-center gap-1.5 min-w-0">
                      <input type="checkbox" checked={selectedDatasetColumns.includes(col.name)} onChange={() => toggleDatasetColumn(col.name)} />
                      <span className="font-mono truncate">{col.name}</span>
                      {col.isPrimaryKey && <KeyRound className="w-3 h-3 text-amber-600 shrink-0" />}
                    </span>
                    <DataTypePill type={col.dataType} />
                  </label>
                ))}
              </div>
            </Card>
          </div>

          <Card className="xl:col-span-3 p-3.5 space-y-2.5 border-t-[3px] border-t-[#2563EB]">
            <div className="text-[11px] font-semibold uppercase text-slate-400">Snapshot Config</div>
            <input value={datasetName} onChange={(e) => setDatasetMeta({ datasetName: e.target.value })} className="w-full px-2.5 py-1.5 border rounded-[7px] text-[12px] font-mono" />
            <input value={rowFilterSql} onChange={(e) => setDatasetMeta({ rowFilterSql: e.target.value })} placeholder="WHERE filter (optional)" className="w-full px-2.5 py-1.5 border rounded-[7px] text-[12px] font-mono" />
            <div className="text-[11.5px] text-slate-600 space-y-1">
              <div className="flex justify-between"><span>Table</span><span className="font-mono">{selectedTable}</span></div>
              <div className="flex justify-between"><span>Version</span><span className="font-mono">{datasetVersion}</span></div>
              <div className="flex justify-between"><span>Live rows</span><span className="font-mono">{activeTableObj?.rowCount ?? 0}</span></div>
            </div>
          </Card>
        </div>
      )}

      <Card className="overflow-hidden">
        <div className="px-3 pt-2 border-b flex items-center gap-1 bg-slate-50/50">
          {[
            { id: 'preview' as const, label: 'Live Dataset Preview', icon: <Table2 className="w-3.5 h-3.5" /> },
            { id: 'join' as const, label: `Join Builder (${joins.length})`, icon: <GitMerge className="w-3.5 h-3.5" /> },
            { id: 'sql' as const, label: 'Read-Only SQL', icon: <Code2 className="w-3.5 h-3.5" /> },
          ].map((t) => (
            <button
              key={t.id}
              type="button"
              onClick={() => setBottomTab(t.id)}
              className={cn('inline-flex items-center gap-1.5 px-3 py-2 text-[12px] font-medium border-b-2 -mb-[1px]', bottomTab === t.id ? 'border-[#2563EB] text-[#2563EB] bg-white' : 'border-transparent text-[#64748B]')}
            >
              {t.icon} {t.label}
            </button>
          ))}
        </div>

        {bottomTab === 'preview' && (
          previewRows.length === 0 ? (
            <div className="p-6 text-center text-[12px] text-[#64748B]">No rows returned for {selectedTable}.</div>
          ) : (
            <div className="overflow-x-auto max-h-[260px]">
              <table className="w-full text-left border-collapse text-[11.5px]">
                <thead className="sticky top-0 bg-slate-50 border-b">
                  <tr>
                    {Object.keys(previewRows[0]).map((c) => (
                      <th key={c} className="px-3 py-2 font-mono font-semibold whitespace-nowrap">{c}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {previewRows.map((row, i) => (
                    <tr key={i} className="border-b border-slate-100">
                      {Object.entries(row).map(([k, v]) => (
                        <td key={k} className="px-3 py-1.5 font-mono whitespace-nowrap">
                          {v === null ? <span className="text-amber-600 italic">NULL</span> : String(v)}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )
        )}

        {bottomTab === 'join' && (
          <div className="p-4 text-[12px] text-[#64748B] space-y-3">
            <InfoBanner tone="amber">
              Join specifications are metadata-only unless expressed via the validated Read-Only SQL tab. Select real discovered tables and columns below.
            </InfoBanner>
            <div className="grid grid-cols-1 md:grid-cols-5 gap-2">
              <select value={joinType} onChange={(e) => setJoinType(e.target.value as typeof joinType)} className="px-2 py-1.5 border rounded-[7px] bg-white">
                <option value="LEFT">LEFT JOIN</option>
                <option value="INNER">INNER JOIN</option>
                <option value="RIGHT">RIGHT JOIN</option>
                <option value="FULL">FULL JOIN</option>
              </select>
              <select value={joinLeftCol} onChange={(e) => setJoinLeftCol(e.target.value)} className="px-2 py-1.5 border rounded-[7px] bg-white font-mono">
                <option value="">Left column ({selectedTable || '—'})</option>
                {(activeTableObj?.columns || []).map((c) => <option key={c.name} value={c.name}>{c.name}</option>)}
              </select>
              <select value={joinRightTable} onChange={(e) => { setJoinRightTable(e.target.value); setJoinRightCol(''); }} className="px-2 py-1.5 border rounded-[7px] bg-white font-mono">
                <option value="">Right table</option>
                {(activeSchemaGroup?.tables || []).filter((t) => t.name !== selectedTable).map((t) => <option key={t.name} value={t.name}>{t.name}</option>)}
              </select>
              <select value={joinRightCol} onChange={(e) => setJoinRightCol(e.target.value)} className="px-2 py-1.5 border rounded-[7px] bg-white font-mono">
                <option value="">Right column</option>
                {(rightTableObj?.columns || []).map((c) => <option key={c.name} value={c.name}>{c.name}</option>)}
              </select>
              <Button
                size="xs"
                variant="secondary"
                disabled={!canAddJoin}
                onClick={() => {
                  if (!canAddJoin) return;
                  addJoin({ id: `j-${Date.now()}`, leftTable: selectedTable, rightTable: joinRightTable, leftColumn: joinLeftCol, rightColumn: joinRightCol, joinType });
                }}
              >
                + Register Spec
              </Button>
            </div>
            {joins.map((j) => (
              <div key={j.id} className="flex justify-between items-center border rounded p-2 font-mono">
                <span>{j.leftTable}.{j.leftColumn} {j.joinType} JOIN {j.rightTable}.{j.rightColumn}</span>
                <button type="button" onClick={() => removeJoin(j.id)} className="text-red-600 text-[11px]">Remove</button>
              </div>
            ))}
          </div>
        )}

        {bottomTab === 'sql' && (
          <div className="p-4 space-y-2">
            <label className="inline-flex items-center gap-2 text-[12px]">
              <input type="checkbox" checked={customSqlMode} onChange={(e) => setDatasetMeta({ customSqlMode: e.target.checked })} />
              Use custom read-only SELECT query
            </label>
            <textarea value={customSqlText} onChange={(e) => setDatasetMeta({ customSqlText: e.target.value })} rows={4} className="w-full p-2.5 bg-slate-950 text-blue-100 font-mono text-[12px] rounded-[8px]" />
          </div>
        )}
      </Card>
    </div>
  );
}
