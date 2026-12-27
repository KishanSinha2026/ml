import { useEffect, useMemo, useState } from 'react';
import { Upload, FileSpreadsheet, CheckCircle2, Table2, RefreshCw } from 'lucide-react';
import { Badge, Button, InfoBanner, DataTypePill } from '../../components/ui/primitives';
import { api } from '../../services/apiClient';
import { useAutoMLStore } from '../../stores/useAutoMLStore';
import { inferSchemaFromRows } from '../../utils/stats';
import { cn } from '../../utils/cn';
import type { SchemaTable } from '../../types/automl';

export function UploadCsvSourceStepV2({ onUploaded }: { onUploaded?: () => void }) {
  const {
    backendConnected,
    connections,
    selectedConnectionId,
    selectedTable,
    selectedSchema,
    datasetRows,
    datasetName,
    applyUploadedDataset,
  } = useAutoMLStore();

  const [csvFile, setCsvFile] = useState<File | null>(null);
  const [csvTableName, setCsvTableName] = useState('');
  const [uploading, setUploading] = useState(false);
  const [dragActive, setDragActive] = useState(false);
  const [statusMsg, setStatusMsg] = useState<{ ok: boolean; msg: string } | null>(null);
  const [availableTables, setAvailableTables] = useState<Array<{ connId: string; schema: string; table: SchemaTable }>>([]);
  const [loadingTables, setLoadingTables] = useState(false);

  const inferredCols = useMemo(() => inferSchemaFromRows(datasetRows), [datasetRows]);

  const loadExistingDatasets = async () => {
    if (!backendConnected || connections.length === 0) return;
    setLoadingTables(true);
    try {
      const targetConn = connections.find((c) => c.id === selectedConnectionId) || connections[0];
      const res = await api.discoverSchemas(targetConn.id);
      const list: Array<{ connId: string; schema: string; table: SchemaTable }> = [];
      for (const s of res.schemas) {
        for (const t of s.tables) {
          if (t.name.startsWith('mlflow_') || t.name.startsWith('alembic') || ['data_connections', 'dataset_versions', 'training_jobs', 'champion_selections', 'registered_model_references', 'approval_requests', 'deployments', 'inference_logs', 'monitoring_configurations', 'monitoring_alerts', 'mcp_tool_executions', 'audit_logs'].includes(t.name)) {
            continue;
          }
          list.push({ connId: targetConn.id, schema: s.name, table: t });
        }
      }
      setAvailableTables(list);
    } catch {
      setAvailableTables([]);
    } finally {
      setLoadingTables(false);
    }
  };

  useEffect(() => {
    loadExistingDatasets();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [backendConnected, selectedConnectionId, connections.length]);

  const handleUploadCsv = async () => {
    if (!csvFile) return;
    setUploading(true);
    setStatusMsg(null);
    try {
      const res = await api.uploadCsv(csvFile, csvTableName);
      await applyUploadedDataset(res);
      setStatusMsg({
        ok: true,
        msg: `Ingested "${res.filename}" as "${res.table_name}" (${res.rows_count} rows × ${res.column_count} cols). Suggested target: ${res.suggested_target}.`,
      });
      setCsvFile(null);
      setCsvTableName('');
      await loadExistingDatasets();
      onUploaded?.();
    } catch (err) {
      setStatusMsg({ ok: false, msg: err instanceof Error ? err.message : String(err) });
    } finally {
      setUploading(false);
    }
  };

  const handleSelectExisting = async (connId: string, schemaName: string, tableName: string) => {
    setStatusMsg(null);
    try {
      const res = await api.previewDataset(connId, tableName, schemaName, 1500);
      const inferred = inferSchemaFromRows(res.rows);
      const numCols = inferred.filter((c) => c.kind === 'numeric').map((c) => c.name);
      const catCols = inferred.filter((c) => c.kind === 'categorical').map((c) => c.name);
      const suggestedTarget = numCols[numCols.length - 1] || res.columns[res.columns.length - 1] || '';
      await applyUploadedDataset({
        connection_id: connId,
        schema_name: schemaName,
        table_name: tableName,
        columns: res.columns,
        numeric_columns: numCols,
        categorical_columns: catCols,
        suggested_target: suggestedTarget,
        rows: res.rows,
        filename: `${tableName}.csv`,
      });
      setStatusMsg({
        ok: true,
        msg: `Loaded dataset "${tableName}" (${res.rows.length} preview rows × ${res.columns.length} cols).`,
      });
    } catch (err) {
      setStatusMsg({ ok: false, msg: err instanceof Error ? err.message : String(err) });
    }
  };

  return (
    <div className="space-y-4">
      <div className="bg-white border border-[#E2E8F0] rounded-[12px] p-6 space-y-5">
        <div className="flex flex-wrap items-start justify-between gap-2">
          <div>
            <h2 className="text-[16px] font-semibold text-[#0F172A] flex items-center gap-2">
              <FileSpreadsheet className="w-4 h-4 text-[#2563EB]" /> Step 2 · Data source (Upload CSV)
            </h2>
            <p className="text-[12.5px] text-[#64748B] mt-0.5">
              Upload any <code>.csv</code> file (up to 25 MB). It is ingested directly into the backend database for real validation, feature selection, preprocessing, Optuna training, MLflow logging, and inference.
            </p>
          </div>
          {datasetRows.length > 0 && (
            <Badge tone="green">
              <CheckCircle2 className="w-3 h-3" /> Active: {selectedTable} ({datasetRows.length} rows)
            </Badge>
          )}
        </div>

        {!backendConnected && (
          <InfoBanner tone="red">
            <strong>Backend Offline:</strong> Start FastAPI on <code>http://127.0.0.1:8008</code> to upload CSV datasets and load real tables.
          </InfoBanner>
        )}

        {statusMsg && (
          <InfoBanner tone={statusMsg.ok ? 'green' : 'red'} className="flex items-center justify-between gap-2">
            <span>{statusMsg.msg}</span>
            <button type="button" onClick={() => setStatusMsg(null)} className="text-[11px] font-medium underline shrink-0">
              Dismiss
            </button>
          </InfoBanner>
        )}

        {/* Prominent Upload CSV Dropzone matching user's screenshot */}
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragActive(false);
            const f = e.dataTransfer.files?.[0];
            if (f) {
              setCsvFile(f);
              if (!csvTableName) {
                setCsvTableName(f.name.replace(/\.csv$/i, '').replace(/[^a-zA-Z0-9_]+/g, '_').toLowerCase());
              }
            }
          }}
          className={cn(
            'border-2 border-dashed rounded-[12px] p-9 text-center transition-colors',
            dragActive ? 'border-[#2563EB] bg-blue-50/70' : 'border-slate-300 bg-slate-50/50 hover:bg-slate-50'
          )}
        >
          <Upload className="w-9 h-9 text-[#2563EB] mx-auto mb-2.5" />
          {csvFile ? (
            <div className="space-y-1">
              <div className="text-[14.5px] font-bold text-[#0F172A] font-mono break-all">{csvFile.name}</div>
              <div className="text-[12px] text-[#64748B]">
                {(csvFile.size / 1024).toFixed(1)} KB · Ready to ingest
              </div>
              <button
                type="button"
                onClick={() => setCsvFile(null)}
                className="text-[12px] text-red-600 hover:underline mt-1"
              >
                Remove file
              </button>
            </div>
          ) : (
            <div className="space-y-1">
              <div className="text-[14px] font-semibold text-[#0F172A]">
                Drag &amp; drop your <code>.csv</code> file here
              </div>
              <div className="text-[12px] text-[#64748B]">
                Headers are sanitized automatically; all rows are persisted to the backend database.
              </div>
            </div>
          )}

          <label className="inline-flex items-center gap-1.5 mt-4 px-4 py-2 bg-white border border-[#E2E8F0] rounded-[8px] text-[12.5px] font-medium text-[#0F172A] hover:bg-slate-100 cursor-pointer shadow-subtle">
            <FileSpreadsheet className="w-3.5 h-3.5 text-[#2563EB]" />
            {csvFile ? 'Choose a different CSV' : 'Browse CSV File'}
            <input
              type="file"
              accept=".csv,text/csv"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) {
                  setCsvFile(f);
                  if (!csvTableName) {
                    setCsvTableName(f.name.replace(/\.csv$/i, '').replace(/[^a-zA-Z0-9_]+/g, '_').toLowerCase());
                  }
                }
              }}
            />
          </label>
        </div>

        <div className="flex flex-wrap items-end justify-between gap-3">
          <div className="flex-1 min-w-[240px] max-w-[420px]">
            <label className="block text-[12px] font-semibold text-[#0F172A] mb-1">
              Target Database Table Name (optional)
            </label>
            <input
              type="text"
              value={csvTableName}
              onChange={(e) => setCsvTableName(e.target.value)}
              placeholder="e.g. customer_records"
              className="w-full px-3 py-2 bg-white border border-[#E2E8F0] rounded-[8px] text-[13px] font-mono focus:outline-none focus:border-[#2563EB]"
            />
          </div>
          <div className="flex items-center gap-2">
            {csvFile && (
              <Button variant="ghost" onClick={() => { setCsvFile(null); setCsvTableName(''); }}>
                Cancel
              </Button>
            )}
            <Button
              variant="primary"
              size="md"
              disabled={!csvFile || !backendConnected || uploading}
              onClick={handleUploadCsv}
            >
              <Upload className={cn('w-4 h-4', uploading && 'animate-bounce')} />
              {uploading ? 'Ingesting CSV...' : 'Upload & Ingest CSV'}
            </Button>
          </div>
        </div>
      </div>

      {/* Existing Uploaded CSV Tables inside DB */}
      {availableTables.length > 0 && (
        <div className="bg-white border border-[#E2E8F0] rounded-[12px] p-5 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <h3 className="text-[14px] font-semibold text-[#0F172A] flex items-center gap-2">
              <Table2 className="w-4 h-4 text-[#2563EB]" /> Available datasets in database
            </h3>
            <Button variant="ghost" size="xs" onClick={loadExistingDatasets} disabled={loadingTables}>
              <RefreshCw className={cn('w-3 h-3', loadingTables && 'animate-spin')} /> Refresh
            </Button>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2.5">
            {availableTables.map((item) => {
              const isSelected = item.table.name === selectedTable && item.schema === selectedSchema;
              return (
                <button
                  key={`${item.schema}.${item.table.name}`}
                  type="button"
                  onClick={() => handleSelectExisting(item.connId, item.schema, item.table.name)}
                  className={cn(
                    'text-left p-3 rounded-[9px] border transition-all',
                    isSelected
                      ? 'border-[#2563EB] bg-blue-50/50 ring-1 ring-blue-500/20'
                      : 'border-[#E2E8F0] bg-white hover:border-slate-300'
                  )}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-[12.5px] font-semibold text-[#0F172A] truncate">
                      {item.table.name}
                    </span>
                    {isSelected && <Badge tone="blue">Selected</Badge>}
                  </div>
                  <div className="text-[11px] text-[#64748B] mt-1">
                    {item.table.rowCount} rows · {item.table.columns.length} columns
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      )}

      {/* Live Preview Table of Active Dataset */}
      {datasetRows.length > 0 && (
        <div className="bg-white border border-[#E2E8F0] rounded-[12px] overflow-hidden">
          <div className="px-5 py-3 border-b border-[#E2E8F0] flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-[13.5px] font-semibold text-[#0F172A]">
                Preview: <span className="font-mono">{datasetName || selectedTable}</span>
              </h3>
              <p className="text-[11.5px] text-[#64748B]">
                Showing first 10 of {datasetRows.length} loaded rows · {inferredCols.length} columns
              </p>
            </div>
            <Badge tone="slate">Read-only snapshot</Badge>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-[12px] border-collapse">
              <thead>
                <tr className="bg-slate-50 border-b border-[#E2E8F0]">
                  {inferredCols.map((col) => (
                    <th key={col.name} className="px-3 py-2 font-mono font-semibold text-[#0F172A] whitespace-nowrap">
                      <div className="flex items-center gap-1.5">
                        <span>{col.name}</span>
                        <DataTypePill type={col.dataType} />
                      </div>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {datasetRows.slice(0, 10).map((row, idx) => (
                  <tr key={idx} className="border-b last:border-b-0 border-slate-100 hover:bg-slate-50/70">
                    {inferredCols.map((col) => (
                      <td key={col.name} className="px-3 py-1.5 font-mono text-[11.5px] text-slate-700 whitespace-nowrap max-w-[200px] truncate">
                        {row[col.name] === null || row[col.name] === undefined || row[col.name] === ''
                          ? <span className="text-amber-600 italic">null</span>
                          : String(row[col.name])}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
