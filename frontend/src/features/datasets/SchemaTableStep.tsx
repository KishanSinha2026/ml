import { useMemo, useState } from 'react';
import {
  Search,
  ChevronRight,
  Plus,
  KeyRound,
  Lock,
  ArrowRight,
  GitMerge,
  Code2,
  Table2,
  AlertTriangle,
  Trash2,
  Save,
  Check,
} from 'lucide-react';
import { Badge, Button, Card, DataTypePill, InfoBanner } from '../../components/ui/primitives';
import { DATABASE_SCHEMAS } from '../../services/mockCatalog';
import { DEMO_ORDERS_SUMMARY_SAMPLE } from '../../services/mockDataset';
import { useAutoMLStore } from '../../stores/useAutoMLStore';
import { cn } from '../../utils/cn';

export function SchemaTableStep({ onContinue }: { onContinue: () => void }) {
  const {
    datasetRows,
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
    datasetName,
    datasetDescription,
    datasetVersion,
    setSelectedSchema,
    setSelectedTable,
    toggleAddedTable,
    toggleDatasetColumn,
    addJoin,
    removeJoin,
    setDatasetMeta,
  } = useAutoMLStore();

  const [schemaSearch, setSchemaSearch] = useState('');
  const [tableSearch, setTableSearch] = useState('');
  const [colSearch, setColSearch] = useState('');
  const [bottomTab, setBottomTab] = useState<'preview' | 'join' | 'sql'>('preview');
  const [snapshotToast, setSnapshotToast] = useState<string | null>(null);

  // Join builder local state
  const [leftTbl, setLeftTbl] = useState('sales.customers');
  const [rightTbl, setRightTbl] = useState('sales.orders_summary');
  const [joinType, setJoinType] = useState<'INNER' | 'LEFT' | 'RIGHT' | 'FULL'>('LEFT');
  const [joinCol, setJoinCol] = useState('customer_id');

  const activeSchemaGroup = DATABASE_SCHEMAS.find((s) => s.name === selectedSchema) ?? DATABASE_SCHEMAS[0];
  const activeTableObj =
    activeSchemaGroup.tables.find((t) => t.name === selectedTable) ?? activeSchemaGroup.tables[0];

  const filteredSchemas = DATABASE_SCHEMAS.filter((s) =>
    s.name.toLowerCase().includes(schemaSearch.toLowerCase())
  );
  const filteredTables = activeSchemaGroup.tables.filter((t) =>
    t.name.toLowerCase().includes(tableSearch.toLowerCase())
  );
  const filteredColumns = activeTableObj.columns.filter((c) =>
    c.name.toLowerCase().includes(colSearch.toLowerCase())
  );

  const fullActiveTableName = `${activeSchemaGroup.name}.${activeTableObj.name}`;
  const isTableAdded = addedTables.includes(fullActiveTableName);

  const previewRows = useMemo(() => {
    if (activeTableObj.name === 'orders_summary') return DEMO_ORDERS_SUMMARY_SAMPLE;
    return datasetRows.slice(0, 40);
  }, [activeTableObj.name, datasetRows]);

  const handleAddJoin = () => {
    const isOneToMany = rightTbl.includes('order_items') || rightTbl.includes('invoices') || rightTbl.includes('tickets');
    addJoin({
      id: `join-${Date.now()}`,
      leftTable: leftTbl,
      rightTable: rightTbl,
      leftColumn: joinCol,
      rightColumn: joinCol,
      joinType,
      cardinalityWarning: isOneToMany
        ? `Potential 1:N duplicate row multiplication detected joining ${leftTbl} to ${rightTbl}. Aggregate right table first.`
        : undefined,
    });
  };

  const handleSaveSnapshot = () => {
    const nextVer = `v1.${joins.length + 1}`;
    setDatasetMeta({ datasetVersion: nextVer });
    setSnapshotToast(`Saved immutable read-only Data Asset snapshot "${datasetName}" (${nextVer}).`);
    setTimeout(() => setSnapshotToast(null), 4000);
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-[16px] font-semibold text-[#0F172A]">Schema & Table Selection</h2>
          <p className="text-[12.5px] text-[#64748B]">
            Pick a schema, add one or more tables, inspect columns & PII tags, then configure joins or sampling.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Button variant="secondary" onClick={handleSaveSnapshot}>
            <Save className="w-3.5 h-3.5" /> Save as Data Asset
          </Button>
          <Button variant="primary" onClick={onContinue}>
            Continue to Model Config <ArrowRight className="w-3.5 h-3.5" />
          </Button>
        </div>
      </div>

      {snapshotToast && <InfoBanner tone="green">{snapshotToast}</InfoBanner>}

      {/* Selected tables pill bar */}
      <div className="bg-white border border-dashed border-slate-300 rounded-[9px] px-3 py-2 flex flex-wrap items-center gap-2 text-[12px]">
        <span className="font-medium text-slate-600">Selected tables:</span>
        {addedTables.map((t) => (
          <Badge key={t} tone="blue">
            <Table2 className="w-3 h-3" /> {t}
          </Badge>
        ))}
        <span className="text-slate-400">·</span>
        <span className="text-slate-600">
          <strong>{selectedDatasetColumns.length}</strong> columns selected · Snapshot{' '}
          <span className="font-mono">{datasetVersion}</span>
        </span>
      </div>

      {/* 3-Column Cascading Explorer (directly matching the clean layout in user's screenshot!) */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-3 items-start">
        <div className="xl:col-span-9 grid grid-cols-1 md:grid-cols-11 gap-2 items-stretch">
          {/* Column 1: Schema */}
          <Card className="md:col-span-3 flex flex-col max-h-[410px]">
            <div className="px-3 py-2.5 border-b border-slate-100 flex items-center justify-between">
              <div className="flex items-center gap-2">
                <span className="w-5 h-5 rounded-full bg-[#2563EB] text-white text-[11px] font-semibold flex items-center justify-center">
                  1
                </span>
                <span className="text-[12.5px] font-semibold text-[#0F172A]">Schema</span>
                <span className="text-[11px] text-slate-400">{DATABASE_SCHEMAS.length}</span>
              </div>
            </div>
            <div className="p-2.5 border-b border-slate-100">
              <div className="relative">
                <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-1/2 -translate-y-1/2" />
                <input
                  value={schemaSearch}
                  onChange={(e) => setSchemaSearch(e.target.value)}
                  placeholder="Search schema..."
                  className="w-full pl-7 pr-2 py-1.5 border border-[#E2E8F0] rounded-[7px] text-[12px] focus:outline-none focus:border-[#2563EB]"
                />
              </div>
            </div>
            <div className="overflow-y-auto p-2 space-y-1.5 scrollbar-thin">
              {filteredSchemas.map((s) => {
                const active = s.name === activeSchemaGroup.name;
                return (
                  <button
                    key={s.name}
                    type="button"
                    onClick={() => {
                      setSelectedSchema(s.name);
                      if (s.tables[0]) setSelectedTable(s.tables[0].name);
                    }}
                    className={cn(
                      'w-full text-left px-2.5 py-2 rounded-[8px] border transition-colors flex items-center gap-2',
                      active
                        ? 'bg-blue-50/70 border-blue-200 text-[#2563EB]'
                        : 'bg-white border-transparent hover:bg-slate-50 text-[#0F172A]'
                    )}
                  >
                    <input type="checkbox" checked={active} readOnly className="rounded border-slate-300" />
                    <div className="min-w-0">
                      <div className="text-[12.5px] font-semibold truncate">{s.name}</div>
                      <div className="text-[11px] text-[#64748B]">{s.tables.length} tables</div>
                    </div>
                  </button>
                );
              })}
            </div>
          </Card>

          <div className="hidden md:flex items-center justify-center text-blue-400">
            <ArrowRight className="w-4 h-4" />
          </div>

          {/* Column 2: Tables */}
          <Card className="md:col-span-3 flex flex-col max-h-[410px]">
            <div className="px-3 py-2.5 border-b border-slate-100 flex items-center gap-2">
              <span className="w-5 h-5 rounded-full bg-[#2563EB] text-white text-[11px] font-semibold flex items-center justify-center">
                2
              </span>
              <span className="text-[12.5px] font-semibold text-[#0F172A] truncate">
                Tables in <span className="text-[#2563EB]">{activeSchemaGroup.name}</span>
              </span>
            </div>
            <div className="p-2.5 border-b border-slate-100">
              <div className="relative">
                <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-1/2 -translate-y-1/2" />
                <input
                  value={tableSearch}
                  onChange={(e) => setTableSearch(e.target.value)}
                  placeholder="Search table..."
                  className="w-full pl-7 pr-2 py-1.5 border border-[#E2E8F0] rounded-[7px] text-[12px] focus:outline-none focus:border-[#2563EB]"
                />
              </div>
            </div>
            <div className="overflow-y-auto p-2 space-y-1.5 scrollbar-thin">
              {filteredTables.map((t) => {
                const active = t.name === activeTableObj.name;
                const full = `${activeSchemaGroup.name}.${t.name}`;
                const added = addedTables.includes(full);
                return (
                  <button
                    key={t.name}
                    type="button"
                    onClick={() => setSelectedTable(t.name)}
                    className={cn(
                      'w-full text-left px-2.5 py-2 rounded-[8px] border transition-colors flex items-start justify-between gap-1.5',
                      active ? 'bg-blue-50/70 border-blue-200' : 'bg-white border-transparent hover:bg-slate-50'
                    )}
                  >
                    <div className="min-w-0">
                      <div className="flex items-center gap-1.5">
                        <span className={cn('text-[12.5px] font-semibold truncate', active ? 'text-[#2563EB]' : 'text-[#0F172A]')}>
                          {t.name}
                        </span>
                        <span className="text-[9.5px] font-mono px-1 rounded bg-slate-100 text-slate-500">
                          {t.type}
                        </span>
                        {added && <Check className="w-3 h-3 text-emerald-600 shrink-0" />}
                      </div>
                      <div className="text-[11px] text-[#64748B] line-clamp-2 mt-0.5">{t.description}</div>
                      <div className="text-[10.5px] text-slate-400 mt-0.5 tabular-nums">
                        {t.rowCount.toLocaleString()} rows · {t.columns.length} cols
                      </div>
                    </div>
                    <ChevronRight className="w-3.5 h-3.5 text-blue-400 shrink-0 mt-1" />
                  </button>
                );
              })}
            </div>
          </Card>

          <div className="hidden md:flex items-center justify-center text-blue-400">
            <ArrowRight className="w-4 h-4" />
          </div>

          {/* Column 3: Columns */}
          <Card className="md:col-span-3 flex flex-col max-h-[410px]">
            <div className="px-3 py-2.5 border-b border-slate-100 flex items-center justify-between gap-1">
              <div className="flex items-center gap-2 min-w-0">
                <span className="w-5 h-5 rounded-full bg-[#2563EB] text-white text-[11px] font-semibold flex items-center justify-center shrink-0">
                  3
                </span>
                <span className="text-[12.5px] font-semibold text-[#0F172A] truncate">
                  Columns in <span className="text-[#2563EB]">{activeTableObj.name}</span>
                </span>
              </div>
            </div>
            <div className="px-2.5 py-2 bg-slate-50/70 border-b border-slate-100 flex items-center justify-between gap-2">
              <span className="text-[11px] text-[#64748B] leading-tight">
                {isTableAdded ? 'Table included in snapshot.' : `Add ${activeTableObj.name} first to keep columns.`}
              </span>
              <Button
                variant={isTableAdded ? 'secondary' : 'primary'}
                size="xs"
                onClick={() => toggleAddedTable(fullActiveTableName)}
              >
                {isTableAdded ? 'Added ✓' : <><Plus className="w-3 h-3" /> Add table</>}
              </Button>
            </div>
            <div className="p-2 border-b border-slate-100">
              <div className="relative">
                <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-1/2 -translate-y-1/2" />
                <input
                  value={colSearch}
                  onChange={(e) => setColSearch(e.target.value)}
                  placeholder="Search column..."
                  className="w-full pl-7 pr-2 py-1.5 border border-[#E2E8F0] rounded-[7px] text-[12px] focus:outline-none focus:border-[#2563EB]"
                />
              </div>
            </div>
            <div className="overflow-y-auto p-2 space-y-1.5 scrollbar-thin">
              {filteredColumns.map((col) => {
                const checked = !col.isPii && selectedDatasetColumns.includes(col.name);
                return (
                  <label
                    key={col.name}
                    className={cn(
                      'flex items-center justify-between gap-2 px-2 py-1.5 rounded-[7px] border text-[12px]',
                      col.isPii
                        ? 'bg-amber-50/40 border-amber-100 opacity-75 cursor-not-allowed'
                        : 'bg-white border-slate-100 hover:bg-slate-50 cursor-pointer'
                    )}
                  >
                    <div className="flex items-start gap-2 min-w-0">
                      <input
                        type="checkbox"
                        checked={checked}
                        disabled={Boolean(col.isPii)}
                        onChange={() => toggleDatasetColumn(col.name)}
                        className="mt-0.5 rounded border-slate-300"
                      />
                      <div className="min-w-0">
                        <div className="font-mono text-[11.5px] font-medium text-[#0F172A] truncate">
                          {col.name}
                        </div>
                        {col.isPrimaryKey && (
                          <div className="text-[10px] text-amber-700 flex items-center gap-0.5">
                            <KeyRound className="w-2.5 h-2.5" /> Used to join tables
                          </div>
                        )}
                        {col.isPii && (
                          <div className="text-[10px] text-amber-700 flex items-center gap-0.5">
                            <Lock className="w-2.5 h-2.5" /> Personal data, masked
                          </div>
                        )}
                      </div>
                    </div>
                    <div className="flex items-center gap-1 shrink-0">
                      <DataTypePill type={col.dataType} />
                      {col.isPrimaryKey && <Badge tone="blue">Key</Badge>}
                      {col.isPii && <Badge tone="amber">PII</Badge>}
                    </div>
                  </label>
                );
              })}
            </div>
          </Card>
        </div>

        {/* Right Panel: Dataset Configuration */}
        <Card className="xl:col-span-3 p-3.5 space-y-3 border-t-[3px] border-t-[#2563EB]">
          <div>
            <div className="text-[10.5px] font-semibold uppercase tracking-wider text-slate-400">
              Dataset Configuration
            </div>
            <div className="text-[13px] font-semibold text-[#0F172A] mt-0.5">Snapshot Settings</div>
          </div>

          <div>
            <label className="block text-[11px] font-medium text-slate-600 mb-1">Dataset Name</label>
            <input
              value={datasetName}
              onChange={(e) => setDatasetMeta({ datasetName: e.target.value })}
              className="w-full px-2.5 py-1.5 border border-[#E2E8F0] rounded-[7px] text-[12px] font-mono focus:outline-none focus:border-[#2563EB]"
            />
          </div>

          <div>
            <label className="block text-[11px] font-medium text-slate-600 mb-1">Description</label>
            <textarea
              value={datasetDescription}
              onChange={(e) => setDatasetMeta({ datasetDescription: e.target.value })}
              rows={2}
              className="w-full px-2.5 py-1.5 border border-[#E2E8F0] rounded-[7px] text-[12px] focus:outline-none focus:border-[#2563EB]"
            />
          </div>

          <div>
            <label className="block text-[11px] font-medium text-slate-600 mb-1">Row Filter (Read-Only WHERE)</label>
            <input
              value={rowFilterSql}
              onChange={(e) => setDatasetMeta({ rowFilterSql: e.target.value })}
              placeholder="e.g. monthly_charges > 0"
              className="w-full px-2.5 py-1.5 border border-[#E2E8F0] rounded-[7px] text-[12px] font-mono focus:outline-none focus:border-[#2563EB]"
            />
          </div>

          <div className="grid grid-cols-2 gap-2">
            <div>
              <label className="block text-[11px] font-medium text-slate-600 mb-1">Sampling</label>
              <select
                value={samplingStrategy}
                onChange={(e) => setDatasetMeta({ samplingStrategy: e.target.value as typeof samplingStrategy })}
                className="w-full px-2 py-1.5 border border-[#E2E8F0] rounded-[7px] text-[12px] bg-white"
              >
                <option value="none">Full Table</option>
                <option value="random">Random Sample</option>
                <option value="stratified">Stratified</option>
                <option value="head">Top N Rows</option>
              </select>
            </div>
            <div>
              <label className="block text-[11px] font-medium text-slate-600 mb-1">Sample Rows</label>
              <input
                type="number"
                min={50}
                max={600}
                value={sampleSize}
                onChange={(e) => setDatasetMeta({ sampleSize: Number(e.target.value) })}
                className="w-full px-2 py-1.5 border border-[#E2E8F0] rounded-[7px] text-[12px] tabular-nums"
              />
            </div>
          </div>

          <div className="bg-slate-50 border border-slate-200 rounded-[7px] p-2 text-[11px] text-[#64748B] space-y-1">
            <div className="flex justify-between">
              <span>Tables joined</span>
              <span className="font-semibold text-[#0F172A]">{joins.length}</span>
            </div>
            <div className="flex justify-between">
              <span>Snapshot rows</span>
              <span className="font-semibold text-[#0F172A] tabular-nums">
                {samplingStrategy === 'none' ? activeTableObj.rowCount : sampleSize}
              </span>
            </div>
            <div className="flex justify-between">
              <span>Source access</span>
              <span className="font-semibold text-emerald-700">Immutable Read-Only</span>
            </div>
          </div>
        </Card>
      </div>

      {/* Bottom Workspace: Preview / Join Builder / Custom SQL */}
      <Card className="overflow-hidden">
        <div className="px-3 pt-2 border-b border-[#E2E8F0] flex items-center justify-between gap-2 bg-slate-50/50">
          <div className="flex items-center gap-1">
            {[
              { id: 'preview' as const, label: 'Dataset Preview', icon: <Table2 className="w-3.5 h-3.5" /> },
              { id: 'join' as const, label: `Join Builder (${joins.length})`, icon: <GitMerge className="w-3.5 h-3.5" /> },
              { id: 'sql' as const, label: 'Custom Read-Only SQL', icon: <Code2 className="w-3.5 h-3.5" /> },
            ].map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => setBottomTab(t.id)}
                className={cn(
                  'inline-flex items-center gap-1.5 px-3 py-2 text-[12px] font-medium border-b-2 -mb-[1px]',
                  bottomTab === t.id
                    ? 'border-[#2563EB] text-[#2563EB] bg-white rounded-t-[6px]'
                    : 'border-transparent text-[#64748B] hover:text-[#0F172A]'
                )}
              >
                {t.icon} {t.label}
              </button>
            ))}
          </div>
          <span className="text-[11px] text-[#64748B] pb-1.5">
            Showing {previewRows.length} of {activeTableObj.rowCount} synthetic rows
          </span>
        </div>

        {bottomTab === 'preview' && (
          <div className="overflow-x-auto max-h-[280px] scrollbar-thin">
            <table className="w-full text-left border-collapse text-[12px]">
              <thead className="sticky top-0 bg-slate-50 border-b border-[#E2E8F0] z-10">
                <tr>
                  {Object.keys(previewRows[0] || {}).map((col) => {
                    const meta = activeTableObj.columns.find((c) => c.name === col);
                    return (
                      <th key={col} className="px-3 py-2 font-semibold text-[#0F172A] whitespace-nowrap border-r last:border-r-0 border-slate-100">
                        <div className="flex items-center gap-1.5">
                          <span className="font-mono text-[11.5px]">{col}</span>
                          {meta && <DataTypePill type={meta.dataType} />}
                        </div>
                        {meta && (
                          <div className="text-[10px] font-normal text-slate-400 mt-0.5 tabular-nums">
                            {meta.missingPct}% miss · {meta.uniqueCount} uniq {meta.isPrimaryKey ? '· PK' : ''}
                          </div>
                        )}
                      </th>
                    );
                  })}
                </tr>
              </thead>
              <tbody>
                {previewRows.map((row, idx) => (
                  <tr key={idx} className="border-b border-slate-100 hover:bg-blue-50/30">
                    {Object.entries(row).map(([k, v]) => (
                      <td key={k} className="px-3 py-1.5 font-mono text-[11.5px] text-slate-700 whitespace-nowrap tabular-nums">
                        {v === null || v === undefined ? (
                          <span className="text-amber-600 italic">NULL</span>
                        ) : (
                          String(v)
                        )}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {bottomTab === 'join' && (
          <div className="p-4 space-y-3">
            <div className="grid grid-cols-1 md:grid-cols-5 gap-2.5 items-end">
              <div>
                <label className="block text-[11px] font-medium text-slate-600 mb-1">Left Table</label>
                <select value={leftTbl} onChange={(e) => setLeftTbl(e.target.value)} className="w-full px-2 py-1.5 border rounded-[7px] text-[12px] bg-white">
                  <option>sales.customers</option>
                  <option>sales.orders_summary</option>
                </select>
              </div>
              <div>
                <label className="block text-[11px] font-medium text-slate-600 mb-1">Join Type</label>
                <select value={joinType} onChange={(e) => setJoinType(e.target.value as typeof joinType)} className="w-full px-2 py-1.5 border rounded-[7px] text-[12px] bg-white">
                  <option value="INNER">INNER JOIN</option>
                  <option value="LEFT">LEFT JOIN</option>
                  <option value="RIGHT">RIGHT JOIN</option>
                  <option value="FULL">FULL JOIN</option>
                </select>
              </div>
              <div>
                <label className="block text-[11px] font-medium text-slate-600 mb-1">Right Table</label>
                <select value={rightTbl} onChange={(e) => setRightTbl(e.target.value)} className="w-full px-2 py-1.5 border rounded-[7px] text-[12px] bg-white">
                  <option>sales.orders_summary</option>
                  <option>sales.order_items</option>
                  <option>payments.invoices</option>
                  <option>support.tickets</option>
                </select>
              </div>
              <div>
                <label className="block text-[11px] font-medium text-slate-600 mb-1">Join Key</label>
                <input value={joinCol} onChange={(e) => setJoinCol(e.target.value)} className="w-full px-2 py-1.5 border rounded-[7px] text-[12px] font-mono" />
              </div>
              <Button variant="primary" onClick={handleAddJoin}>
                <Plus className="w-3.5 h-3.5" /> Add Join
              </Button>
            </div>

            {joins.length === 0 ? (
              <div className="text-[12px] text-[#64748B] bg-slate-50 border border-slate-200 rounded-[8px] p-3">
                No joins configured yet. Try adding a safe 1:1 <code>LEFT JOIN sales.orders_summary</code> on <code>customer_id</code>, or test <code>sales.order_items</code> to see the 1:N duplicate-row warning.
              </div>
            ) : (
              <div className="space-y-2">
                {joins.map((j) => (
                  <div key={j.id} className="border border-[#E2E8F0] rounded-[8px] p-2.5 flex flex-col gap-1.5">
                    <div className="flex items-center justify-between gap-2">
                      <div className="font-mono text-[12px] text-[#0F172A]">
                        <strong>{j.leftTable}</strong> <Badge tone="blue">{j.joinType} JOIN</Badge> <strong>{j.rightTable}</strong> ON {j.leftColumn} = {j.rightColumn}
                      </div>
                      <button type="button" onClick={() => removeJoin(j.id)} className="text-slate-400 hover:text-red-600 p-1">
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                    {j.cardinalityWarning ? (
                      <div className="flex items-center gap-1.5 text-[11.5px] text-amber-800 bg-amber-50 border border-amber-200 rounded px-2 py-1">
                        <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                        {j.cardinalityWarning}
                      </div>
                    ) : (
                      <div className="text-[11px] text-emerald-700">Estimated cardinality: 1:1 safe (600 output rows preserved).</div>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {bottomTab === 'sql' && (
          <div className="p-4 space-y-2.5">
            <div className="flex items-center justify-between">
              <label className="inline-flex items-center gap-2 text-[12px] font-medium">
                <input
                  type="checkbox"
                  checked={customSqlMode}
                  onChange={(e) => setDatasetMeta({ customSqlMode: e.target.checked })}
                />
                Use custom read-only SQL query for dataset snapshot
              </label>
              <Badge tone="green">SELECT-only validated</Badge>
            </div>
            <textarea
              value={customSqlText}
              onChange={(e) => setDatasetMeta({ customSqlText: e.target.value })}
              rows={5}
              className="w-full p-3 bg-slate-950 text-blue-100 font-mono text-[12px] rounded-[8px] border border-slate-700 focus:outline-none focus:border-[#2563EB]"
            />
          </div>
        )}
      </Card>
    </div>
  );
}
