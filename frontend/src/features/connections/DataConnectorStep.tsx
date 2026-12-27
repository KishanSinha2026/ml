import { useState } from 'react';
import {
  Database,
  Search,
  CheckCircle2,
  AlertTriangle,
  XCircle,
  Plus,
  ShieldCheck,
  ArrowRight,
  RefreshCw,
  Upload,
  FileSpreadsheet,
} from 'lucide-react';
import { Badge, Button, Card, InfoBanner } from '../../components/ui/primitives';
import { CONNECTOR_DEFINITIONS } from '../../services/capabilityCatalog';
import { api, API_BASE } from '../../services/apiClient';
import { useAutoMLStore } from '../../stores/useAutoMLStore';
import type { ConnectorEngine } from '../../types/automl';
import { cn } from '../../utils/cn';

export function DataConnectorStep({ onContinue }: { onContinue: () => void }) {
  const {
    connections,
    selectedConnectionId,
    selectConnection,
    backendConnected,
    refreshConnections,
    applyUploadedDataset,
  } = useAutoMLStore();

  const [mode, setMode] = useState<'existing' | 'new' | 'csv'>('existing');
  const [csvFile, setCsvFile] = useState<File | null>(null);
  const [csvTableName, setCsvTableName] = useState('');
  const [uploadingCsv, setUploadingCsv] = useState(false);
  const [dragActive, setDragActive] = useState(false);
  const [search, setSearch] = useState('');
  const [categoryFilter, setCategoryFilter] = useState<'All' | 'Relational' | 'Cloud Warehouse' | 'Lakehouse'>('All');
  const [selectedEngine, setSelectedEngine] = useState<ConnectorEngine>('postgresql');
  const [formValues, setFormValues] = useState<Record<string, string>>({});
  const [testing, setTesting] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [testResult, setTestResult] = useState<{ ok: boolean; msg: string } | null>(null);

  const activeDef = CONNECTOR_DEFINITIONS.find((d) => d.engine === selectedEngine) ?? CONNECTOR_DEFINITIONS[0];

  const filteredExisting = connections.filter((c) => {
    const matchesSearch =
      c.name.toLowerCase().includes(search.toLowerCase()) ||
      c.engine.toLowerCase().includes(search.toLowerCase()) ||
      c.database.toLowerCase().includes(search.toLowerCase());
    const matchesCat = categoryFilter === 'All' || c.category === categoryFilter;
    return matchesSearch && matchesCat;
  });

  const filteredCatalog = CONNECTOR_DEFINITIONS.filter((d) => {
    const matchesSearch = d.name.toLowerCase().includes(search.toLowerCase()) || d.description.toLowerCase().includes(search.toLowerCase());
    const matchesCat = categoryFilter === 'All' || d.category === categoryFilter;
    return matchesSearch && matchesCat;
  });

  const handleTestExisting = async (id: string) => {
    setTesting(id);
    setTestResult(null);
    try {
      const res = await api.testSavedConnection(id);
      await refreshConnections();
      setTestResult({
        ok: true,
        msg: `Verified live connection in ${res.latency_ms} ms (${res.schemas_count} schemas, ${res.tables_count} tables).`,
      });
    } catch (err) {
      await refreshConnections();
      setTestResult({ ok: false, msg: err instanceof Error ? err.message : String(err) });
    } finally {
      setTesting(null);
    }
  };

  const handleTestNew = async () => {
    setTesting('new');
    setTestResult(null);
    try {
      const res = await api.testConnection({
        engine: activeDef.engine,
        host: formValues.host || formValues.hostname || formValues.endpoint || '',
        port: formValues.port ? Number(formValues.port) : undefined,
        database: formValues.database || formValues.catalog || formValues.dataset || '',
        username: formValues.username || '',
        password: formValues.password || formValues.token || '',
      });
      setTestResult({ ok: true, msg: res.message });
    } catch (err) {
      setTestResult({ ok: false, msg: err instanceof Error ? err.message : String(err) });
    } finally {
      setTesting(null);
    }
  };

  const handleSaveNew = async () => {
    setSaving(true);
    setTestResult(null);
    try {
      const res = await api.createConnection({
        name: formValues.name?.trim() || `${activeDef.name.toLowerCase()}-conn`,
        engine: activeDef.engine,
        category: activeDef.category,
        environment: 'DEV',
        host: formValues.host || formValues.hostname || formValues.endpoint || '',
        port: formValues.port ? Number(formValues.port) : undefined,
        database: formValues.database || formValues.catalog || formValues.dataset || '',
        username: formValues.username || '',
        password: formValues.password || formValues.token || '',
      });
      await refreshConnections();
      selectConnection(res.id);
      setMode('existing');
      setFormValues({});
      setTestResult({
        ok: true,
        msg: `Saved validated connection (${res.schemas_count} schemas, ${res.tables_count} tables).`,
      });
    } catch (err) {
      setTestResult({ ok: false, msg: err instanceof Error ? err.message : String(err) });
    } finally {
      setSaving(false);
    }
  };

  const handleUploadCsv = async () => {
    if (!csvFile) return;
    setUploadingCsv(true);
    setTestResult(null);
    try {
      const res = await api.uploadCsv(csvFile, csvTableName);
      await applyUploadedDataset(res);
      setTestResult({
        ok: true,
        msg: `Uploaded "${res.filename}" into real database table "${res.table_name}" (${res.rows_count} rows × ${res.column_count} cols). Suggested target: ${res.suggested_target}.`,
      });
      setCsvFile(null);
      setCsvTableName('');
    } catch (err) {
      setTestResult({ ok: false, msg: err instanceof Error ? err.message : String(err) });
    } finally {
      setUploadingCsv(false);
    }
  };

  const selectedConn = connections.find((c) => c.id === selectedConnectionId) || connections[0];

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-[16px] font-semibold text-[#0F172A]">Data Connector</h2>
          <p className="text-[12.5px] text-[#64748B]">
            Real SQLAlchemy database connectivity validation, encrypted credential storage, and read-only source access.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <div className="inline-flex bg-slate-100 p-0.5 rounded-[7px] border border-[#E2E8F0]">
            <button
              type="button"
              onClick={() => setMode('existing')}
              className={cn(
                'px-3 py-1 rounded-[5px] text-[12px] font-medium transition-colors',
                mode === 'existing' ? 'bg-white text-[#0F172A] shadow-subtle' : 'text-[#64748B]'
              )}
            >
              Existing Connections ({connections.length})
            </button>
            <button
              type="button"
              onClick={() => setMode('new')}
              className={cn(
                'px-3 py-1 rounded-[5px] text-[12px] font-medium transition-colors inline-flex items-center gap-1',
                mode === 'new' ? 'bg-white text-[#2563EB] shadow-subtle' : 'text-[#64748B]'
              )}
            >
              <Plus className="w-3.5 h-3.5" /> New Connection
            </button>
            <button
              type="button"
              onClick={() => setMode('csv')}
              className={cn(
                'px-3 py-1 rounded-[5px] text-[12px] font-medium transition-colors inline-flex items-center gap-1',
                mode === 'csv' ? 'bg-white text-[#2563EB] shadow-subtle' : 'text-[#64748B]'
              )}
            >
              <Upload className="w-3.5 h-3.5" /> Upload CSV
            </button>
          </div>
          <Button variant="primary" disabled={!selectedConn} onClick={onContinue}>
            Continue to Schema & Table <ArrowRight className="w-3.5 h-3.5" />
          </Button>
        </div>
      </div>

      {!backendConnected && (
        <InfoBanner tone="red">
          <strong>Backend Unavailable:</strong> Cannot connect to <code>{API_BASE}</code>. Start the FastAPI backend to discover and validate real database connections. No mock connections are displayed.
        </InfoBanner>
      )}

      <InfoBanner tone="amber" className="flex items-center gap-2">
        <ShieldCheck className="w-4 h-4 shrink-0 text-amber-700" />
        <span>
          <strong>Read-only enforcement:</strong> Invalid credentials fail immediately and are never saved. Only SELECT queries are allowed during profiling and training.
        </span>
      </InfoBanner>

      {testResult && (
        <InfoBanner tone={testResult.ok ? 'green' : 'red'} className="flex items-center justify-between gap-2">
          <span>{testResult.msg}</span>
          <button type="button" onClick={() => setTestResult(null)} className="text-[11px] font-medium underline shrink-0">
            Dismiss
          </button>
        </InfoBanner>
      )}

      <div className="flex flex-wrap items-center gap-2.5">
        <div className="relative flex-1 min-w-[220px] max-w-[360px]">
          <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search connectors, databases, engines..."
            className="w-full pl-8 pr-3 py-1.5 bg-white border border-[#E2E8F0] rounded-[7px] text-[12.5px] focus:outline-none focus:border-[#2563EB]"
          />
        </div>
        <div className="flex items-center gap-1">
          {(['All', 'Relational', 'Cloud Warehouse', 'Lakehouse'] as const).map((cat) => (
            <button
              key={cat}
              type="button"
              onClick={() => setCategoryFilter(cat)}
              className={cn(
                'px-2.5 py-1 rounded-full text-[11.5px] font-medium border transition-colors',
                categoryFilter === cat
                  ? 'bg-blue-50 border-blue-200 text-[#2563EB]'
                  : 'bg-white border-[#E2E8F0] text-[#64748B] hover:text-[#0F172A]'
              )}
            >
              {cat}
            </button>
          ))}
        </div>
      </div>

      {mode === 'csv' ? (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
          <Card className="lg:col-span-8 min-w-0 p-5 space-y-4 border-t-[3px] border-t-[#2563EB]">
            <div>
              <h3 className="text-[14.5px] font-semibold text-[#0F172A] flex items-center gap-2">
                <FileSpreadsheet className="w-4 h-4 text-[#2563EB]" /> Upload CSV Dataset
              </h3>
              <p className="text-[12px] text-[#64748B] mt-0.5">
                Ingest any real <code>.csv</code> file (up to 25 MB) directly into the ProvAI database for live schema discovery, EDA, correlation, preprocessing, training, MLflow tracking, and inference.
              </p>
            </div>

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
                  if (!csvTableName) setCsvTableName(f.name.replace(/\.csv$/i, '').replace(/[^a-zA-Z0-9_]+/g, '_').toLowerCase());
                }
              }}
              className={cn(
                'border-2 border-dashed rounded-[10px] p-8 text-center transition-colors',
                dragActive ? 'border-[#2563EB] bg-blue-50/70' : 'border-slate-300 bg-slate-50/60 hover:bg-slate-50'
              )}
            >
              <Upload className="w-8 h-8 text-[#2563EB] mx-auto mb-2" />
              {csvFile ? (
                <div className="space-y-1">
                  <div className="text-[13.5px] font-semibold text-[#0F172A] font-mono">{csvFile.name}</div>
                  <div className="text-[11.5px] text-[#64748B]">
                    {(csvFile.size / 1024).toFixed(1)} KB · Ready to ingest
                  </div>
                  <button
                    type="button"
                    onClick={() => setCsvFile(null)}
                    className="text-[11.5px] text-red-600 hover:underline mt-1"
                  >
                    Remove file
                  </button>
                </div>
              ) : (
                <div className="space-y-1.5">
                  <div className="text-[13px] font-medium text-[#0F172A]">
                    Drag & drop your <code>.csv</code> file here, or click to browse
                  </div>
                  <div className="text-[11.5px] text-[#64748B]">
                    Column headers are automatically sanitized for SQL & ML pipelines.
                  </div>
                </div>
              )}
              <label className="inline-flex items-center gap-1.5 mt-4 px-3.5 py-1.5 bg-white border border-[#E2E8F0] rounded-[7px] text-[12.5px] font-medium text-[#0F172A] hover:bg-slate-100 cursor-pointer shadow-subtle">
                <FileSpreadsheet className="w-3.5 h-3.5 text-[#2563EB]" />
                {csvFile ? 'Choose a different CSV' : 'Select CSV File'}
                <input
                  type="file"
                  accept=".csv,text/csv"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) {
                      setCsvFile(f);
                      if (!csvTableName) setCsvTableName(f.name.replace(/\.csv$/i, '').replace(/[^a-zA-Z0-9_]+/g, '_').toLowerCase());
                    }
                  }}
                />
              </label>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-3 items-end">
              <div>
                <label className="block text-[11.5px] font-medium text-slate-700 mb-1">
                  Target Database Table Name (optional)
                </label>
                <input
                  value={csvTableName}
                  onChange={(e) => setCsvTableName(e.target.value)}
                  placeholder="e.g. housing_prices"
                  className="w-full px-3 py-1.5 border border-[#E2E8F0] rounded-[7px] text-[12.5px] font-mono focus:outline-none focus:border-[#2563EB]"
                />
              </div>
              <div className="flex items-center gap-2 justify-end">
                <Button variant="ghost" onClick={() => setMode('existing')}>Cancel</Button>
                <Button
                  variant="primary"
                  disabled={!csvFile || !backendConnected || uploadingCsv}
                  onClick={handleUploadCsv}
                >
                  <Upload className={cn('w-3.5 h-3.5', uploadingCsv && 'animate-bounce')} />
                  {uploadingCsv ? 'Ingesting into DB...' : 'Upload & Ingest CSV'}
                </Button>
              </div>
            </div>
          </Card>

          <Card className="lg:col-span-4 min-w-0 p-4 space-y-2.5 h-fit break-words">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">What happens on upload</div>
            <ul className="space-y-2 text-[12px] text-[#64748B] list-none">
              <li className="leading-snug">1. Validates non-empty <code>.csv</code> (&ge; 2 columns) and sanitizes headers.</li>
              <li className="leading-snug">2. Writes rows directly to a real database table inside ProvAI.</li>
              <li className="leading-snug">3. Registers a versioned <strong>Data Asset Snapshot</strong> and audit log entry.</li>
              <li className="leading-snug">4. Auto-detects numeric vs categorical columns &amp; suggests a target column.</li>
              <li className="leading-snug">5. Immediately ready for live EDA, correlations, preprocessing, training, MLflow &amp; REST serving.</li>
            </ul>
            <Button variant="outline" size="sm" className="w-full mt-2" onClick={onContinue}>
              Go to Schema &amp; Table <ArrowRight className="w-3.5 h-3.5" />
            </Button>
          </Card>
        </div>
      ) : mode === 'existing' ? (
        filteredExisting.length === 0 ? (
          <Card className="p-8 text-center text-[13px] text-[#64748B]">
            No validated database connections loaded from the backend. Create a new connection or start the FastAPI server.
          </Card>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
            <div className="lg:col-span-2 grid grid-cols-1 md:grid-cols-2 gap-3">
              {filteredExisting.map((conn) => {
                const isSelected = conn.id === selectedConn?.id;
                const def = CONNECTOR_DEFINITIONS.find((d) => d.engine === conn.engine);
                return (
                  <Card
                    key={conn.id}
                    onClick={() => selectConnection(conn.id)}
                    className={cn(
                      'p-3.5 cursor-pointer transition-all hover:border-blue-300',
                      isSelected && 'border-[#2563EB] ring-2 ring-blue-500/15'
                    )}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div className="flex items-center gap-2.5 min-w-0">
                        <div className="w-9 h-9 rounded-[8px] bg-slate-100 border border-slate-200 flex items-center justify-center text-[11px] font-bold text-slate-700 shrink-0 uppercase">
                          {def?.badge || conn.engine.slice(0, 3)}
                        </div>
                        <div className="min-w-0">
                          <div className="text-[13px] font-semibold text-[#0F172A] truncate">{conn.name}</div>
                          <div className="text-[11px] text-[#64748B] truncate">{conn.host}</div>
                        </div>
                      </div>
                      <Badge tone={conn.environment === 'PROD' ? 'red' : conn.environment === 'TESTING' ? 'amber' : 'blue'}>
                        {conn.environment}
                      </Badge>
                    </div>

                    <div className="grid grid-cols-3 gap-2 mt-3 pt-2.5 border-t border-slate-100 text-[11px]">
                      <div>
                        <div className="text-slate-400">Database</div>
                        <div className="font-mono font-medium text-slate-800 truncate">{conn.database}</div>
                      </div>
                      <div>
                        <div className="text-slate-400">Discovered</div>
                        <div className="font-medium text-slate-800">{conn.tablesCount} tbl · {conn.schemasCount} sch</div>
                      </div>
                      <div>
                        <div className="text-slate-400">Validated</div>
                        <div className="font-medium text-slate-800 truncate">{conn.lastValidated}</div>
                      </div>
                    </div>

                    <div className="flex items-center justify-between mt-3 pt-2 border-t border-slate-100">
                      <div className="inline-flex items-center gap-1.5 text-[11.5px] font-medium">
                        {conn.status === 'healthy' ? (
                          <><CheckCircle2 className="w-3.5 h-3.5 text-[#16A34A]" /><span className="text-emerald-700">Healthy</span></>
                        ) : conn.status === 'warning' ? (
                          <><AlertTriangle className="w-3.5 h-3.5 text-[#D97706]" /><span className="text-amber-700">Warning</span></>
                        ) : (
                          <><XCircle className="w-3.5 h-3.5 text-[#DC2626]" /><span className="text-red-700">Error</span></>
                        )}
                      </div>
                      <Button
                        variant="secondary"
                        size="xs"
                        disabled={testing === conn.id}
                        onClick={(e) => {
                          e.stopPropagation();
                          handleTestExisting(conn.id);
                        }}
                      >
                        <RefreshCw className={cn('w-3 h-3', testing === conn.id && 'animate-spin')} />
                        Test Live
                      </Button>
                    </div>
                  </Card>
                );
              })}
            </div>

            {selectedConn && (
              <Card className="p-4 border-t-[3px] border-t-[#2563EB] h-fit sticky top-[120px]">
                <div className="text-[10.5px] font-semibold uppercase tracking-wider text-slate-400">Selected Data Source</div>
                <div className="flex items-center gap-2 mt-1">
                  <Database className="w-4 h-4 text-[#2563EB]" />
                  <h3 className="text-[14.5px] font-semibold text-[#0F172A]">{selectedConn.name}</h3>
                </div>
                <div className="flex items-center gap-1.5 flex-wrap mt-2">
                  <Badge tone="green">Read-only</Badge>
                  <Badge tone="slate">{selectedConn.category}</Badge>
                  <Badge tone={selectedConn.environment === 'TESTING' ? 'amber' : 'blue'}>{selectedConn.environment}</Badge>
                </div>
                <div className="mt-3 space-y-1.5 text-[12px] border-t border-slate-100 pt-3">
                  <div className="flex justify-between">
                    <span className="text-[#64748B]">Engine</span>
                    <span className="font-medium capitalize">{selectedConn.engine}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-[#64748B]">Database</span>
                    <span className="font-mono font-medium">{selectedConn.database}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-[#64748B]">Tables</span>
                    <span className="font-mono font-medium">{selectedConn.tablesCount}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-[#64748B]">Last validated</span>
                    <span className="font-medium">{selectedConn.lastValidated}</span>
                  </div>
                </div>
                <Button variant="primary" size="md" className="w-full mt-4" onClick={onContinue}>
                  Continue to schema & table <ArrowRight className="w-3.5 h-3.5" />
                </Button>
                <Button variant="dashed" size="sm" className="w-full mt-2" onClick={() => setMode('new')}>
                  + Connect another database
                </Button>
              </Card>
            )}
          </div>
        )
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          <div className="lg:col-span-5 space-y-2">
            <div className="text-[12px] font-semibold text-[#0F172A] mb-1">1. Choose Database Engine</div>
            <div className="grid grid-cols-1 gap-2">
              {filteredCatalog.map((def) => (
                <button
                  key={def.engine}
                  type="button"
                  onClick={() => {
                    setSelectedEngine(def.engine);
                    const defaults: Record<string, string> = {};
                    def.fields.forEach((f) => {
                      if (f.defaultValue) defaults[f.key] = f.defaultValue;
                    });
                    setFormValues(defaults);
                    setTestResult(null);
                  }}
                  className={cn(
                    'w-full text-left p-2.5 rounded-[8px] border bg-white flex items-center gap-3 transition-all',
                    selectedEngine === def.engine
                      ? 'border-[#2563EB] bg-blue-50/40 ring-1 ring-blue-500/20'
                      : 'border-[#E2E8F0] hover:border-slate-300'
                  )}
                >
                  <div className="w-9 h-9 rounded-[7px] bg-slate-100 border border-slate-200 flex items-center justify-center text-[10.5px] font-bold text-slate-700 shrink-0">
                    {def.badge}
                  </div>
                  <div className="min-w-0">
                    <div className="text-[12.5px] font-semibold text-[#0F172A] flex items-center gap-2">
                      {def.name}
                      <span className="text-[10px] font-normal text-slate-500">{def.category}</span>
                    </div>
                    <div className="text-[11px] text-[#64748B] truncate">{def.description}</div>
                  </div>
                </button>
              ))}
            </div>
          </div>

          <Card className="lg:col-span-7 p-4 h-fit">
            <div className="flex items-center justify-between pb-3 border-b border-slate-100">
              <div>
                <h3 className="text-[14px] font-semibold text-[#0F172A]">2. Configure {activeDef.name} Adapter</h3>
                <p className="text-[11.5px] text-[#64748B]">Validated live against the target database before saving.</p>
              </div>
              <Badge tone="blue">{activeDef.category}</Badge>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-3 mt-4">
              {activeDef.fields.map((field) => (
                <div key={field.key} className={cn(field.key === 'serviceAccount' && 'md:col-span-2')}>
                  <label className="block text-[11.5px] font-medium text-slate-700 mb-1">
                    {field.label} {field.required && <span className="text-red-500">*</span>}
                  </label>
                  {field.type === 'select' ? (
                    <select
                      value={formValues[field.key] ?? field.defaultValue ?? ''}
                      onChange={(e) => setFormValues((v) => ({ ...v, [field.key]: e.target.value }))}
                      className="w-full px-2.5 py-1.5 bg-white border border-[#E2E8F0] rounded-[7px] text-[12.5px]"
                    >
                      {field.options?.map((o) => (
                        <option key={o} value={o}>{o}</option>
                      ))}
                    </select>
                  ) : (
                    <input
                      type={field.type}
                      value={formValues[field.key] ?? field.defaultValue ?? ''}
                      placeholder={field.placeholder}
                      onChange={(e) => setFormValues((v) => ({ ...v, [field.key]: e.target.value }))}
                      className="w-full px-2.5 py-1.5 bg-white border border-[#E2E8F0] rounded-[7px] text-[12.5px]"
                    />
                  )}
                </div>
              ))}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 mt-5 pt-3 border-t border-slate-100">
              <Button variant="secondary" onClick={handleTestNew} disabled={testing === 'new' || !backendConnected}>
                <RefreshCw className={cn('w-3.5 h-3.5', testing === 'new' && 'animate-spin')} />
                Test Live Connection
              </Button>
              <div className="flex items-center gap-2">
                <Button variant="ghost" onClick={() => setMode('existing')}>Cancel</Button>
                <Button variant="primary" onClick={handleSaveNew} disabled={saving || !backendConnected}>
                  {saving ? 'Validating...' : 'Validate & Save'}
                </Button>
              </div>
            </div>
          </Card>
        </div>
      )}
    </div>
  );
}
