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
} from 'lucide-react';
import { Badge, Button, Card, InfoBanner } from '../../components/ui/primitives';
import { CONNECTOR_DEFINITIONS } from '../../services/mockCatalog';
import { useAutoMLStore } from '../../stores/useAutoMLStore';
import type { ConnectorEngine } from '../../types/automl';
import { cn } from '../../utils/cn';

export function DataConnectorStep({ onContinue }: { onContinue: () => void }) {
  const { connections, selectedConnectionId, selectConnection, addConnection, updateConnectionStatus } =
    useAutoMLStore();

  const [mode, setMode] = useState<'existing' | 'new'>('existing');
  const [search, setSearch] = useState('');
  const [categoryFilter, setCategoryFilter] = useState<'All' | 'Relational' | 'Cloud Warehouse' | 'Lakehouse'>('All');
  const [selectedEngine, setSelectedEngine] = useState<ConnectorEngine>('postgresql');
  const [formValues, setFormValues] = useState<Record<string, string>>({});
  const [testing, setTesting] = useState<string | null>(null);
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

  const handleTestExisting = (id: string) => {
    setTesting(id);
    setTestResult(null);
    setTimeout(() => {
      updateConnectionStatus(id, 'healthy', 'Just now');
      setTesting(null);
      setTestResult({ ok: true, msg: 'REST connector check passed (read-only role verified, simulated latency 42 ms).' });
    }, 550);
  };

  const handleTestNew = () => {
    setTesting('new');
    setTestResult(null);
    setTimeout(() => {
      setTesting(null);
      setTestResult({
        ok: true,
        msg: `Simulated handshake succeeded for ${activeDef.name} (${formValues.host || formValues.hostname || formValues.account || formValues.projectId || 'configured endpoint'}). Credentials stored encrypted in backend vault (Phase 2).`,
      });
    }, 600);
  };

  const handleSaveNew = () => {
    const name = formValues.name?.trim() || `${activeDef.name.toLowerCase()}-conn`;
    const newId = `conn-${Date.now()}`;
    addConnection({
      id: newId,
      name,
      engine: activeDef.engine,
      category: activeDef.category,
      environment: 'STAGING',
      host: formValues.host || formValues.hostname || formValues.account || formValues.endpoint || formValues.projectId || 'configured-host',
      database: formValues.database || formValues.catalog || formValues.dataset || 'default_db',
      status: 'healthy',
      lastValidated: 'Just now',
      tablesCount: 12,
      schemasCount: 3,
      readOnly: true,
      details: Object.fromEntries(
        Object.entries(formValues)
          .filter(([k]) => !k.toLowerCase().includes('password') && !k.toLowerCase().includes('token') && !k.toLowerCase().includes('serviceaccount'))
          .slice(0, 4)
      ),
    });
    setMode('existing');
    setFormValues({});
    setTestResult({ ok: true, msg: `Saved read-only connection "${name}".` });
  };

  const selectedConn = connections.find((c) => c.id === selectedConnectionId) || connections[0];

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-[16px] font-semibold text-[#0F172A]">Data Connector</h2>
          <p className="text-[12.5px] text-[#64748B]">
            Connect enterprise databases using encrypted credentials and read-only source access (REST API boundary).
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
          </div>
          <Button variant="primary" onClick={onContinue}>
            Continue to Schema & Table <ArrowRight className="w-3.5 h-3.5" />
          </Button>
        </div>
      </div>

      <InfoBanner tone="amber" className="flex items-center gap-2">
        <ShieldCheck className="w-4 h-4 shrink-0 text-amber-700" />
        <span>
          <strong>Read-only enforcement:</strong> Live production data sources are accessed exclusively with SELECT-only credentials. Training never writes back to source databases.
        </span>
      </InfoBanner>

      {testResult && (
        <InfoBanner tone={testResult.ok ? 'green' : 'red'} className="flex items-center justify-between">
          <span>{testResult.msg}</span>
          <button type="button" onClick={() => setTestResult(null)} className="text-[11px] font-medium underline">
            Dismiss
          </button>
        </InfoBanner>
      )}

      {/* Search & Category filters */}
      <div className="flex flex-wrap items-center gap-2.5">
        <div className="relative flex-1 min-w-[220px] max-w-[360px]">
          <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search connectors, databases, engines..."
            className="w-full pl-8 pr-3 py-1.5 bg-white border border-[#E2E8F0] rounded-[7px] text-[12.5px] focus:outline-none focus:ring-2 focus:ring-blue-500/20 focus:border-[#2563EB]"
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

      {mode === 'existing' ? (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          <div className="lg:col-span-2 grid grid-cols-1 md:grid-cols-2 gap-3">
            {filteredExisting.map((conn) => {
              const isSelected = conn.id === selectedConnectionId;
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
                      <div className="w-9 h-9 rounded-[8px] bg-slate-100 border border-slate-200 flex items-center justify-center text-[11px] font-bold text-slate-700 shrink-0">
                        {def?.badge || 'DB'}
                      </div>
                      <div className="min-w-0">
                        <div className="text-[13px] font-semibold text-[#0F172A] truncate">{conn.name}</div>
                        <div className="text-[11px] text-[#64748B] truncate">{conn.host}</div>
                      </div>
                    </div>
                    <Badge tone={conn.environment === 'PROD' ? 'red' : conn.environment === 'STAGING' ? 'amber' : 'blue'}>
                      {conn.environment}
                    </Badge>
                  </div>

                  <div className="grid grid-cols-3 gap-2 mt-3 pt-2.5 border-t border-slate-100 text-[11px]">
                    <div>
                      <div className="text-slate-400">Database</div>
                      <div className="font-mono font-medium text-slate-800 truncate">{conn.database}</div>
                    </div>
                    <div>
                      <div className="text-slate-400">Available</div>
                      <div className="font-medium text-slate-800">{conn.tablesCount} tbl · {conn.schemasCount} sch</div>
                    </div>
                    <div>
                      <div className="text-slate-400">Validated</div>
                      <div className="font-medium text-slate-800">{conn.lastValidated}</div>
                    </div>
                  </div>

                  <div className="flex items-center justify-between mt-3 pt-2 border-t border-slate-100">
                    <div className="inline-flex items-center gap-1.5 text-[11.5px] font-medium">
                      {conn.status === 'healthy' ? (
                        <><CheckCircle2 className="w-3.5 h-3.5 text-[#16A34A]" /><span className="text-emerald-700">Healthy</span></>
                      ) : conn.status === 'warning' ? (
                        <><AlertTriangle className="w-3.5 h-3.5 text-[#D97706]" /><span className="text-amber-700">Needs Re-check</span></>
                      ) : (
                        <><XCircle className="w-3.5 h-3.5 text-[#DC2626]" /><span className="text-red-700">Error</span></>
                      )}
                    </div>
                    <Button
                      variant="secondary"
                      size="xs"
                      onClick={(e) => {
                        e.stopPropagation();
                        handleTestExisting(conn.id);
                      }}
                    >
                      <RefreshCw className={cn('w-3 h-3', testing === conn.id && 'animate-spin')} />
                      Test Connection
                    </Button>
                  </div>
                </Card>
              );
            })}
          </div>

          {/* Selected Connection Summary Card */}
          <Card className="p-4 border-t-[3px] border-t-[#2563EB] h-fit sticky top-[120px]">
            <div className="text-[10.5px] font-semibold uppercase tracking-wider text-slate-400">Selected Data Source</div>
            <div className="flex items-center gap-2 mt-1">
              <Database className="w-4 h-4 text-[#2563EB]" />
              <h3 className="text-[14.5px] font-semibold text-[#0F172A]">{selectedConn.name}</h3>
            </div>
            <div className="flex items-center gap-1.5 flex-wrap mt-2">
              <Badge tone="green">Read-only</Badge>
              <Badge tone="slate">{selectedConn.category}</Badge>
              <Badge tone={selectedConn.environment === 'PROD' ? 'red' : 'blue'}>{selectedConn.environment}</Badge>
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
                <span className="text-[#64748B]">Last validated</span>
                <span className="font-medium">{selectedConn.lastValidated}</span>
              </div>
              {Object.entries(selectedConn.details).map(([k, v]) => (
                <div key={k} className="flex justify-between">
                  <span className="text-[#64748B]">{k}</span>
                  <span className="font-mono text-[11.5px] text-slate-800">{String(v)}</span>
                </div>
              ))}
            </div>
            <Button variant="primary" size="md" className="w-full mt-4" onClick={onContinue}>
              Continue to schema & table <ArrowRight className="w-3.5 h-3.5" />
            </Button>
            <Button variant="dashed" size="sm" className="w-full mt-2" onClick={() => setMode('new')}>
              + Configure another database
            </Button>
          </Card>
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          {/* Connector Grid */}
          <div className="lg:col-span-5 space-y-2">
            <div className="text-[12px] font-semibold text-[#0F172A] mb-1">1. Choose Database Engine (9 Supported)</div>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-1 gap-2">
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

          {/* Connector-Specific Form */}
          <Card className="lg:col-span-7 p-4 h-fit">
            <div className="flex items-center justify-between pb-3 border-b border-slate-100">
              <div>
                <h3 className="text-[14px] font-semibold text-[#0F172A]">2. Configure {activeDef.name} Adapter</h3>
                <p className="text-[11.5px] text-[#64748B]">Engine-specific connection fields with encrypted credential storage.</p>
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
                      className="w-full px-2.5 py-1.5 bg-white border border-[#E2E8F0] rounded-[7px] text-[12.5px] focus:outline-none focus:border-[#2563EB]"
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
                      className="w-full px-2.5 py-1.5 bg-white border border-[#E2E8F0] rounded-[7px] text-[12.5px] focus:outline-none focus:ring-2 focus:ring-blue-500/15 focus:border-[#2563EB]"
                    />
                  )}
                </div>
              ))}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 mt-5 pt-3 border-t border-slate-100">
              <Button variant="secondary" onClick={handleTestNew} disabled={testing === 'new'}>
                <RefreshCw className={cn('w-3.5 h-3.5', testing === 'new' && 'animate-spin')} />
                Test Connection
              </Button>
              <div className="flex items-center gap-2">
                <Button variant="ghost" onClick={() => setMode('existing')}>Cancel</Button>
                <Button variant="primary" onClick={handleSaveNew}>Save Connection</Button>
              </div>
            </div>
          </Card>
        </div>
      )}
    </div>
  );
}
