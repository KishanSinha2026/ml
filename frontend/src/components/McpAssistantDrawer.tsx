import { useEffect, useState } from 'react';
import { Send, Play, Loader2, Sparkles, Wrench, History, AlertCircle } from 'lucide-react';
import { Badge, Button, Drawer, TabsBar } from './ui/primitives';
import { api } from '../services/apiClient';
import { useAutoMLStore } from '../stores/useAutoMLStore';

interface ChatMsg {
  role: 'user' | 'assistant' | 'error';
  text: string;
  meta?: string;
}

const QUICK_PROMPTS = [
  'Summarize my dataset quality & leakage risks',
  'Diagnose overfitting or underfitting in my latest run',
  'Which regularization & preprocessing changes should I try next?',
];

export function McpAssistantDrawer({ open, onClose }: { open: boolean; onClose: () => void }) {
  const {
    backendConnected,
    selectedConnectionId,
    selectedSchema,
    selectedTable,
    targetColumn,
    excludedColumns,
    experimentRuns,
    mcpTraces,
    refreshMcpTraces,
  } = useAutoMLStore();

  const [tab, setTab] = useState<'copilot' | 'tools' | 'trace'>('copilot');
  const [llmInfo, setLlmInfo] = useState<{ configured: boolean; provider: string; model: string } | null>(null);
  const [tools, setTools] = useState<Array<{ name: string; module: string; mode: string; requires_job: boolean; description: string }>>([]);

  // AI Copilot chat state
  const [messages, setMessages] = useState<ChatMsg[]>([]);
  const [question, setQuestion] = useState('');
  const [asking, setAsking] = useState(false);

  // MCP tool runner state
  const [runningTool, setRunningTool] = useState<string | null>(null);
  const [toolOutput, setToolOutput] = useState<{ tool: string; mode: string; latencyMs: number; result: unknown } | null>(null);
  const [toolError, setToolError] = useState<string | null>(null);

  const latestJobId = experimentRuns[0]?.id;

  useEffect(() => {
    if (!open || !backendConnected) return;
    api.listMcpTools().then((res) => {
      setLlmInfo(res.llm);
      setTools(res.tools);
    }).catch(() => {});
    refreshMcpTraces();
  }, [open, backendConnected, refreshMcpTraces]);

  const handleAsk = async (promptText?: string) => {
    const q = (promptText ?? question).trim();
    if (!q || asking) return;
    setMessages((prev) => [...prev, { role: 'user', text: q }]);
    if (!promptText) setQuestion('');
    setAsking(true);
    try {
      const res = await api.askLlm({
        connection_id: selectedConnectionId,
        schema_name: selectedSchema,
        table_name: selectedTable,
        target_column: targetColumn,
        training_job_id: latestJobId,
        question: q,
      });
      setMessages((prev) => [
        ...prev,
        { role: 'assistant', text: res.answer, meta: `${res.model} · ${res.latency_ms} ms` },
      ]);
      await refreshMcpTraces();
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        { role: 'error', text: err instanceof Error ? err.message : String(err) },
      ]);
    } finally {
      setAsking(false);
    }
  };

  const handleRunTool = async (toolName: string, requiresJob: boolean) => {
    setRunningTool(toolName);
    setToolError(null);
    setToolOutput(null);
    try {
      if (requiresJob && !latestJobId) {
        throw new Error('This tool requires a completed training job. Run training first.');
      }
      const res = await api.invokeTool(toolName, {
        connection_id: selectedConnectionId,
        schema_name: selectedSchema,
        table_name: selectedTable,
        target_column: targetColumn,
        excluded_columns: excludedColumns,
        training_job_id: latestJobId,
        question: 'Briefly summarize key data quality, leakage, and model recommendations.',
      });
      setToolOutput({
        tool: toolName,
        mode: res.execution_mode,
        latencyMs: res.latency_ms,
        result: res.result,
      });
      await refreshMcpTraces();
    } catch (err) {
      setToolError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunningTool(null);
    }
  };

  return (
    <Drawer
      open={open}
      onClose={onClose}
      title="MCP Tools & AI Copilot"
      subtitle={
        llmInfo?.configured
          ? `Live LLM: ${llmInfo.provider} · ${llmInfo.model} (metadata only)`
          : 'Context-aware deterministic MCP tools & audit trace'
      }
      width="w-[520px]"
    >
      <div className="space-y-3">
        <div className="bg-blue-50/70 border border-blue-200 rounded-[8px] px-3 py-2 text-[11.5px] text-blue-900">
          <strong>Privacy Guardrail:</strong> Active context{' '}
          <code className="font-mono font-semibold">{selectedTable || '—'}</code>
          {targetColumn ? <> › <code className="font-mono">{targetColumn}</code></> : null}
          {latestJobId ? <> · Job <code className="font-mono">{latestJobId}</code></> : null}.
          Only aggregated metadata &amp; metrics are sent to the LLM — never raw rows or secrets.
        </div>

        <TabsBar
          active={tab}
          onChange={setTab}
          tabs={[
            { id: 'copilot', label: 'AI Copilot', icon: <Sparkles className="w-3.5 h-3.5" /> },
            { id: 'tools', label: `Run MCP (${tools.length})`, icon: <Wrench className="w-3.5 h-3.5" /> },
            { id: 'trace', label: `Trace (${mcpTraces.length})`, icon: <History className="w-3.5 h-3.5" /> },
          ]}
        />

        {tab === 'copilot' && (
          <div className="space-y-3">
            <div className="flex flex-wrap gap-1.5">
              {QUICK_PROMPTS.map((p) => (
                <button
                  key={p}
                  type="button"
                  disabled={asking || !backendConnected}
                  onClick={() => handleAsk(p)}
                  className="text-left text-[11px] px-2.5 py-1 rounded-full border border-blue-200 bg-blue-50/50 text-[#2563EB] hover:bg-blue-100 disabled:opacity-50"
                >
                  {p}
                </button>
              ))}
            </div>

            <div className="space-y-2 max-h-[380px] overflow-y-auto pr-1">
              {messages.length === 0 ? (
                <div className="py-8 text-center text-[12px] text-[#64748B] border border-dashed rounded-[8px]">
                  Ask your live {llmInfo?.configured ? `${llmInfo.provider} (${llmInfo.model})` : 'configured'} assistant about data quality, leakage, preprocessing, or your latest trained models.
                </div>
              ) : (
                messages.map((m, idx) => (
                  <div
                    key={idx}
                    className={
                      m.role === 'user'
                        ? 'ml-8 p-2.5 rounded-[9px] bg-[#2563EB] text-white text-[12.5px]'
                        : m.role === 'error'
                          ? 'p-2.5 rounded-[9px] bg-red-50 border border-red-200 text-red-700 text-[12px] flex items-start gap-1.5'
                          : 'mr-4 p-3 rounded-[9px] bg-slate-50 border border-[#E2E8F0] text-[#0F172A] text-[12.5px] whitespace-pre-wrap'
                    }
                  >
                    {m.role === 'error' && <AlertCircle className="w-3.5 h-3.5 mt-0.5 shrink-0" />}
                    <div>
                      <div>{m.text}</div>
                      {m.meta && <div className="text-[10.5px] font-mono text-slate-400 mt-1.5">{m.meta}</div>}
                    </div>
                  </div>
                ))
              )}
              {asking && (
                <div className="flex items-center gap-2 text-[12px] text-[#64748B] p-2">
                  <Loader2 className="w-3.5 h-3.5 animate-spin text-[#2563EB]" /> Thinking via {llmInfo?.model || 'LLM'}...
                </div>
              )}
            </div>

            <div className="flex items-center gap-2 pt-2 border-t border-[#E2E8F0]">
              <input
                type="text"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') handleAsk();
                }}
                placeholder="Ask about your dataset or latest model..."
                className="flex-1 px-3 py-2 border border-[#E2E8F0] rounded-[8px] text-[12.5px] focus:outline-none focus:border-[#2563EB]"
              />
              <Button variant="primary" size="sm" disabled={!question.trim() || asking || !backendConnected} onClick={() => handleAsk()}>
                <Send className="w-3.5 h-3.5" />
              </Button>
            </div>
          </div>
        )}

        {tab === 'tools' && (
          <div className="space-y-2.5">
            {tools.length === 0 ? (
              <div className="text-[12px] text-[#64748B] py-6 text-center">Connect to backend to discover MCP tools.</div>
            ) : (
              tools.map((t) => (
                <div key={t.name} className="border border-[#E2E8F0] rounded-[9px] p-3 bg-white space-y-1.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-[12px] font-semibold text-[#0F172A] truncate">{t.name}</span>
                    <div className="flex items-center gap-1.5 shrink-0">
                      <Badge tone={t.mode === 'deterministic' ? 'slate' : t.mode === 'unconfigured' ? 'amber' : 'green'}>
                        {t.mode}
                      </Badge>
                      <Button
                        variant="secondary"
                        size="xs"
                        disabled={runningTool === t.name || (t.requires_job && !latestJobId)}
                        onClick={() => handleRunTool(t.name, t.requires_job)}
                      >
                        {runningTool === t.name ? <Loader2 className="w-3 h-3 animate-spin" /> : <Play className="w-3 h-3" />}
                        Run
                      </Button>
                    </div>
                  </div>
                  <p className="text-[11.5px] text-[#64748B] leading-snug">{t.description}</p>
                </div>
              ))
            )}

            {toolError && (
              <div className="p-2.5 rounded-[8px] bg-red-50 border border-red-200 text-[12px] text-red-700">{toolError}</div>
            )}

            {toolOutput && (
              <div className="rounded-[9px] border border-[#E2E8F0] overflow-hidden">
                <div className="px-3 py-1.5 bg-slate-50 border-b border-[#E2E8F0] flex items-center justify-between text-[11px]">
                  <span className="font-mono font-semibold text-[#0F172A]">{toolOutput.tool}</span>
                  <span className="text-slate-500">{toolOutput.mode} · {toolOutput.latencyMs} ms</span>
                </div>
                <pre className="p-3 bg-slate-950 text-emerald-300 font-mono text-[11px] overflow-x-auto max-h-[260px]">
                  {JSON.stringify(toolOutput.result, null, 2)}
                </pre>
              </div>
            )}
          </div>
        )}

        {tab === 'trace' && (
          <div className="space-y-2">
            {mcpTraces.length === 0 ? (
              <div className="text-[12px] text-[#64748B] py-6 text-center">
                No MCP or LLM executions logged yet.
              </div>
            ) : (
              mcpTraces.map((tr) => (
                <div key={tr.id} className="border border-[#E2E8F0] rounded-[8px] p-2.5 bg-white">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-[11.5px] font-semibold text-[#0F172A]">{tr.toolName}</span>
                    <div className="flex items-center gap-1.5">
                      <Badge tone={tr.status === 'warning' ? 'amber' : tr.status === 'running' ? 'blue' : 'green'}>
                        {tr.status}
                      </Badge>
                      <span className="text-[10.5px] text-slate-500 tabular-nums">{tr.latencyMs} ms</span>
                    </div>
                  </div>
                  <p className="text-[11.5px] text-[#64748B] mt-1">{tr.summary}</p>
                  <div className="flex items-center justify-between text-[10px] font-mono text-slate-400 mt-1.5">
                    <span>module: {tr.module}</span>
                    <span>{tr.executionId} · {tr.timestamp}</span>
                  </div>
                </div>
              ))
            )}
          </div>
        )}
      </div>
    </Drawer>
  );
}
