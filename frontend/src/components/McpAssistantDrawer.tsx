import { useEffect, useState } from 'react';
import { Send, Play, Loader2, Sparkles, Wrench, History, AlertCircle, CheckCircle2 } from 'lucide-react';
import { Badge, Button, Drawer, TabsBar } from './ui/primitives';
import { api } from '../services/apiClient';
import { useAutoMLStore } from '../stores/useAutoMLStore';

interface DrawerSuggestion {
  paradigm: 'supervised' | 'unsupervised';
  problem_type: string;
  target_column: string;
  excluded_columns: string[];
  recommended_algorithms: string[];
  reason: string;
  train_pct: number;
  val_pct: number;
  test_pct: number;
  cv_folds: number;
  batch_enabled: boolean;
  batch_size: number;
  optuna_enabled: boolean;
  optuna_trials: number;
  quality_score: number;
}

interface ChatMsg {
  role: 'user' | 'assistant' | 'error';
  text: string;
  meta?: string;
  suggestion?: DrawerSuggestion;
  logs?: Array<{ ts: string; stage: string; level: string; message: string }>;
  trainStatus?: 'idle' | 'running' | 'completed' | 'failed';
  trainSummary?: string;
}

const QUICK_PROMPTS = [
  'Summarize my dataset quality & leakage risks',
  'Which model should I train for this dataset?',
  'Diagnose overfitting or underfitting in my latest run',
];

export function McpAssistantDrawer({ open, onClose }: { open: boolean; onClose: () => void }) {
  const {
    backendConnected,
    backendHealth,
    selectedConnectionId,
    selectedSchema,
    selectedTable,
    selectedDatasetColumns,
    targetColumn,
    excludedColumns,
    prepConfigs,
    experimentRuns,
    mcpTraces,
    refreshMcpTraces,
    refreshExperiments,
    addStepLogs,
  } = useAutoMLStore();

  const [tab, setTab] = useState<'copilot' | 'tools' | 'trace'>('copilot');
  const [llmInfo, setLlmInfo] = useState<{ configured: boolean; provider: string; model: string } | null>(null);
  const [mcpInfo, setMcpInfo] = useState<{ protocol_initialized: boolean; tool_count: number; execution_mode: string } | null>(null);
  const [tools, setTools] = useState<Array<{ name: string; module: string; mode: string; requires_job: boolean; description: string }>>([]);

  const [messages, setMessages] = useState<ChatMsg[]>([]);
  const [question, setQuestion] = useState('');
  const [asking, setAsking] = useState(false);

  const [runningTool, setRunningTool] = useState<string | null>(null);
  const [toolOutput, setToolOutput] = useState<{ tool: string; mode: string; latencyMs: number; result: unknown } | null>(null);
  const [toolError, setToolError] = useState<string | null>(null);

  const latestJobId = experimentRuns[0]?.id;

  useEffect(() => {
    if (!open || !backendConnected) return;
    api.listMcpTools().then((res) => {
      setLlmInfo(res.llm);
      setMcpInfo(res.mcp_server ?? null);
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
      const res = await api.provaiChat({
        connection_id: selectedConnectionId,
        schema_name: selectedSchema,
        table_name: selectedTable,
        selected_columns: selectedDatasetColumns,
        target_column: targetColumn || undefined,
        excluded_columns: excludedColumns,
        training_job_id: latestJobId,
        question: q,
      });
      addStepLogs(res.logs);
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          text: res.answer,
          meta: `ProvAI Suggestion · ${res.model} · ${res.latency_ms} ms`,
          suggestion: res.suggestion,
          logs: res.logs,
          trainStatus: 'idle',
        },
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

  const handleStartFromDrawer = async (msgIdx: number, sug: DrawerSuggestion) => {
    setMessages((prev) => prev.map((m, i) => (i === msgIdx ? { ...m, trainStatus: 'running', trainSummary: 'Starting training…' } : m)));
    try {
      const isClassification = sug.problem_type === 'classification';
      const supportedReg = backendHealth?.supported_algorithms || ['linear_regression', 'ridge', 'decision_tree', 'random_forest', 'gradient_boosting'];
      const algos = isClassification
        ? sug.recommended_algorithms
        : sug.recommended_algorithms.filter((a) => supportedReg.includes(a));
      const finalAlgos = algos.length ? algos : isClassification ? ['logistic_regression', 'random_forest'] : ['ridge', 'decision_tree'];
      const start = await api.startTraining({
        connection_id: selectedConnectionId,
        schema_name: selectedSchema,
        table_name: selectedTable,
        selected_columns: selectedDatasetColumns,
        target_column: sug.target_column || targetColumn,
        excluded_columns: sug.excluded_columns,
        algorithms: finalAlgos,
        classification: isClassification,
        prep_configs: prepConfigs,
        run_label: `ProvAI Suggestion · ${sug.problem_type}`.slice(0, 100),
        test_size: sug.test_pct / 100,
        val_size: sug.val_pct / 100,
        cv_folds: sug.cv_folds,
        batch_size: sug.batch_enabled ? sug.batch_size : 0,
        optuna_enabled: !isClassification && sug.optuna_enabled && !!backendHealth?.optuna_available,
        optuna_trials: sug.optuna_trials,
      });
      addStepLogs([{ stage: 'Training', level: 'OK', message: `Started from ProvAI Suggestion drawer: ${start.job_id}` }]);
      for (;;) {
        await new Promise((r) => setTimeout(r, 1200));
        const st = await api.pollTraining(start.job_id);
        setMessages((prev) => prev.map((m, i) => (i === msgIdx ? { ...m, trainSummary: `Running ${st.progress}% · ${st.stage}` } : m)));
        if (st.status === 'running') continue;
        if (st.status !== 'completed') throw new Error(st.error || st.status);
        let summary = 'Training complete.';
        if (isClassification) {
          const cls = (st.result as unknown as { classification?: { winner: string; accuracy: number } })?.classification;
          if (cls) summary = `Best: ${cls.winner} (Acc ${(cls.accuracy * 100).toFixed(1)}%)`;
        } else {
          const top = (st.result as { models?: Array<{ name: string; r2: number; rmse: number; isBaseline?: boolean }> })?.models?.find((x) => !x.isBaseline);
          if (top) summary = `Best: ${top.name} (R² ${top.r2.toFixed(3)}, RMSE ${top.rmse.toFixed(2)})`;
          await refreshExperiments();
        }
        addStepLogs([{ stage: 'Evaluation', level: 'OK', message: summary }]);
        setMessages((prev) => prev.map((m, i) => (i === msgIdx ? { ...m, trainStatus: 'completed', trainSummary: summary } : m)));
        break;
      }
    } catch (err) {
      const emsg = err instanceof Error ? err.message : String(err);
      addStepLogs([{ stage: 'Training', level: 'ERR', message: emsg }]);
      setMessages((prev) => prev.map((m, i) => (i === msgIdx ? { ...m, trainStatus: 'failed', trainSummary: emsg } : m)));
    }
  };

  const handleRunTool = async (toolName: string, requiresJob: boolean) => {
    setRunningTool(toolName);
    setToolError(null);
    setToolOutput(null);
    try {
      if (requiresJob && !latestJobId) {
        throw new Error('This suggestion tool requires a completed training job. Run training first.');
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
      addStepLogs([{ stage: 'ProvAI Suggestion', level: 'OK', message: `${toolName}: ${res.summary}` }]);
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
      title="ProvAI Suggestion & Chat"
      subtitle={
        llmInfo?.configured
          ? `Live AI: ${llmInfo.provider} · ${llmInfo.model} (metadata only)`
          : 'Context-aware deterministic suggestions & audit trace'
      }
      width="w-[540px]"
    >
      <div className="space-y-3">
        <div className="flex flex-wrap items-center gap-1.5">
          <Badge tone={mcpInfo?.protocol_initialized ? 'green' : 'slate'}>
            {mcpInfo?.protocol_initialized
              ? `MCP: Streamable HTTP (${mcpInfo.tool_count} tools)`
              : 'MCP: Deterministic fallback'}
          </Badge>
          {llmInfo?.configured && (
            <Badge tone="blue">LLM: {llmInfo.provider} · {llmInfo.model}</Badge>
          )}
        </div>
        <div className="bg-blue-50/70 border border-blue-200 rounded-[8px] px-3 py-2 text-[11.5px] text-blue-900">
          <strong>Privacy Guardrail:</strong> Active context{' '}
          <code className="font-mono font-semibold">{selectedTable || '—'}</code>
          {targetColumn ? <> › <code className="font-mono">{targetColumn}</code></> : null}
          {latestJobId ? <> · Job <code className="font-mono">{latestJobId}</code></> : null}.
          Only aggregated metadata &amp; metrics are sent — never raw rows or secrets.
        </div>

        <TabsBar
          active={tab}
          onChange={setTab}
          tabs={[
            { id: 'copilot', label: 'Chat', icon: <Sparkles className="w-3.5 h-3.5" /> },
            { id: 'tools', label: `Suggestions (${tools.length})`, icon: <Wrench className="w-3.5 h-3.5" /> },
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

            <div className="space-y-2.5 max-h-[420px] overflow-y-auto pr-1">
              {messages.length === 0 ? (
                <div className="py-8 text-center text-[12px] text-[#64748B] border border-dashed rounded-[8px]">
                  Ask a question about your dataset or goal. I&apos;ll answer first, suggest the best model(s) with a <strong>Start Training</strong> button, and log every step.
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
                          : 'mr-2 p-3 rounded-[9px] bg-slate-50 border border-[#E2E8F0] text-[#0F172A] text-[12.5px] space-y-2'
                    }
                  >
                    {m.role === 'error' && <AlertCircle className="w-3.5 h-3.5 mt-0.5 shrink-0" />}
                    <div>
                      <div className="whitespace-pre-wrap">{m.text}</div>
                      {m.meta && <div className="text-[10.5px] font-mono text-slate-400 mt-1">{m.meta}</div>}
                    </div>
                    {m.suggestion && (
                      <div className="bg-white border border-blue-200 rounded-[8px] p-2.5 space-y-1.5">
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-[11.5px] font-semibold capitalize text-[#0F172A]">
                            {m.suggestion.problem_type.replace('_', ' ')} · {m.suggestion.recommended_algorithms.join(', ')}
                          </span>
                          <Badge tone="blue">Suggested</Badge>
                        </div>
                        <div className="flex items-center gap-2 pt-0.5">
                          {m.trainStatus === 'completed' ? (
                            <span className="inline-flex items-center gap-1 text-[11.5px] font-semibold text-emerald-700">
                              <CheckCircle2 className="w-3.5 h-3.5" /> {m.trainSummary}
                            </span>
                          ) : m.suggestion.paradigm === 'supervised' ? (
                            <Button
                              variant="primary"
                              size="xs"
                              disabled={m.trainStatus === 'running' || !backendConnected}
                              onClick={() => void handleStartFromDrawer(idx, m.suggestion!)}
                            >
                              {m.trainStatus === 'running' ? <Loader2 className="w-3 h-3 animate-spin" /> : <Play className="w-3 h-3" />}
                              {m.trainStatus === 'running' ? (m.trainSummary || 'Training…') : 'Start Training'}
                            </Button>
                          ) : null}
                          {m.trainStatus === 'failed' && (
                            <span className="text-[11px] text-red-700">{m.trainSummary}</span>
                          )}
                        </div>
                      </div>
                    )}
                    {m.logs && m.logs.length > 0 && (
                      <details className="text-[10.5px] font-mono">
                        <summary className="cursor-pointer text-slate-500">Logs ({m.logs.length})</summary>
                        <div className="mt-1 bg-[#0F172A] text-slate-200 rounded p-2 space-y-0.5 max-h-[140px] overflow-y-auto">
                          {m.logs.map((ln, li) => (
                            <div key={li}>[{ln.ts}] {ln.message}</div>
                          ))}
                        </div>
                      </details>
                    )}
                  </div>
                ))
              )}
              {asking && (
                <div className="flex items-center gap-2 text-[12px] text-[#64748B] p-2">
                  <Loader2 className="w-3.5 h-3.5 animate-spin text-[#2563EB]" /> Generating answer &amp; ProvAI Suggestion...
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
                placeholder="Ask a question or describe what model to train..."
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
              <div className="text-[12px] text-[#64748B] py-6 text-center">Connect to backend to load ProvAI Suggestion tools.</div>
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
                No ProvAI Suggestion executions logged yet.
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
