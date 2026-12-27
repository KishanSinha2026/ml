import { useRef, useState } from 'react';
import {
  Send,
  Play,
  Loader2,
  Sparkles,
  CheckCircle2,
  AlertCircle,
  ChevronDown,
  ChevronUp,
  Square,
  ArrowRight,
  Terminal,
} from 'lucide-react';
import { Badge, Button } from '../components/ui/primitives';
import { api } from '../services/apiClient';
import { useAutoMLStore } from '../stores/useAutoMLStore';
import { UploadCsvSourceStepV2 } from '../features/wizard/UploadCsvSourceStepV2';
import { cn } from '../utils/cn';

type StepLog = { ts: string; stage: string; level: string; message: string };

type Suggestion = {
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
  rows: number;
  columns: number;
  leakage_count: number;
};

interface ChatEntry {
  id: string;
  role: 'user' | 'assistant' | 'error';
  text: string;
  meta?: string;
  suggestion?: Suggestion;
  logs?: StepLog[];
  training?: {
    status: 'idle' | 'running' | 'completed' | 'failed';
    jobId?: string;
    progress?: number;
    summary?: string;
    error?: string;
    runLogs: StepLog[];
  };
}

export function TrainingChat({
  busy,
  setBusy,
  onOpenEvaluation,
}: {
  busy: boolean;
  setBusy: (v: boolean) => void;
  onOpenEvaluation?: () => void;
}) {
  const state = useAutoMLStore();
  const [goal, setGoal] = useState('');
  const [entries, setEntries] = useState<ChatEntry[]>([]);
  const [expandedLogs, setExpandedLogs] = useState<Record<string, boolean>>({});
  const [activeJobId, setActiveJobId] = useState<string>('');
  const bottomRef = useRef<HTMLDivElement>(null);

  const scrollToEnd = () => {
    setTimeout(() => bottomRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' }), 50);
  };

  const toggleLogs = (id: string) =>
    setExpandedLogs((prev) => ({ ...prev, [id]: !prev[id] }));

  async function sendQuestion(promptOverride?: string) {
    const request = (promptOverride ?? goal).trim();
    if (!request || busy) return;
    setBusy(true);
    if (!promptOverride) setGoal('');
    const userMsg: ChatEntry = {
      id: `u-${Date.now()}`,
      role: 'user',
      text: request,
    };
    setEntries((old) => [...old, userMsg]);
    scrollToEnd();

    try {
      const res = await api.provaiChat({
        connection_id: state.selectedConnectionId,
        schema_name: state.selectedSchema,
        table_name: state.selectedTable,
        selected_columns: state.selectedDatasetColumns,
        target_column: state.targetColumn || undefined,
        excluded_columns: state.excludedColumns,
        training_job_id: state.activeJobId || state.experimentRuns[0]?.id,
        question: request,
      });

      state.addStepLogs(res.logs);
      const assistantId = `a-${Date.now()}`;
      setEntries((old) => [
        ...old,
        {
          id: assistantId,
          role: 'assistant',
          text: res.answer,
          meta: `ProvAI Suggestion · ${res.model} · ${res.latency_ms} ms`,
          suggestion: res.suggestion,
          logs: res.logs,
          training: { status: 'idle', runLogs: [] },
        },
      ]);
      // Expand logs by default so user sees every step transparently
      setExpandedLogs((prev) => ({ ...prev, [assistantId]: true }));
      void state.refreshMcpTraces();
      scrollToEnd();
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      state.addStepLogs([{ stage: 'ProvAI Suggestion', level: 'ERR', message: msg }]);
      setEntries((old) => [...old, { id: `e-${Date.now()}`, role: 'error', text: msg }]);
      scrollToEnd();
    } finally {
      setBusy(false);
    }
  }

  async function startSuggestedTraining(entryId: string, sug: Suggestion) {
    if (busy) return;
    setBusy(true);

    const updateEntry = (updater: (entry: ChatEntry) => ChatEntry) => {
      setEntries((prev) => prev.map((e) => (e.id === entryId ? updater(e) : e)));
    };
    const pushRunLog = (stage: string, level: string, message: string) => {
      const entry: StepLog = { ts: new Date().toTimeString().slice(0, 8), stage, level, message };
      state.addStepLogs([entry]);
      updateEntry((e) => ({
        ...e,
        training: {
          ...(e.training || { status: 'running', runLogs: [] }),
          runLogs: [...(e.training?.runLogs || []), entry],
        },
      }));
    };

    updateEntry((e) => ({
      ...e,
      training: { status: 'running', progress: 5, runLogs: [] },
    }));
    setExpandedLogs((prev) => ({ ...prev, [entryId]: true }));

    try {
      const isUnsup = sug.paradigm === 'unsupervised';
      if (isUnsup && sug.problem_type === 'association_rules') {
        pushRunLog('Training', 'INFO', 'Running real Apriori Association Rule mining...');
        const r = await api.runAssociationRules({
          connection_id: state.selectedConnectionId,
          schema_name: state.selectedSchema,
          table_name: state.selectedTable,
          selected_columns: state.selectedDatasetColumns,
          excluded_columns: sug.excluded_columns,
          min_support: 0.1,
          min_confidence: 0.5,
          min_lift: 1.2,
        });
        const msg = `Found ${r.rules_count} association rules from ${r.transactions.toLocaleString()} rows in ${r.duration_ms} ms.`;
        pushRunLog('Evaluation', 'OK', msg);
        updateEntry((e) => ({ ...e, training: { ...e.training!, status: 'completed', progress: 100, summary: msg } }));
        scrollToEnd();
        return;
      }

      if (isUnsup && sug.problem_type === 'anomaly_detection') {
        pushRunLog('Training', 'INFO', `Running real anomaly detection (${sug.recommended_algorithms.join(', ')})...`);
        const res = await fetch(`${import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8008/api/v1'}/automl/anomaly/run`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            connection_id: state.selectedConnectionId,
            schema_name: state.selectedSchema,
            table_name: state.selectedTable,
            selected_columns: state.selectedDatasetColumns,
            excluded_columns: sug.excluded_columns,
            algorithms: sug.recommended_algorithms,
          }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || res.statusText);
        const top = data.models?.[0];
        const msg = `Anomaly detection finished in ${data.duration_ms} ms — ${top?.name}: ${top?.anomalies_detected} flagged (${top?.anomaly_rate_pct}%).`;
        pushRunLog('Evaluation', 'OK', msg);
        updateEntry((e) => ({ ...e, training: { ...e.training!, status: 'completed', progress: 100, summary: msg } }));
        scrollToEnd();
        return;
      }

      if (isUnsup && sug.problem_type === 'clustering') {
        pushRunLog('Training', 'INFO', `Running real clustering (${sug.recommended_algorithms.join(', ')})...`);
        const res = await fetch(`${import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8008/api/v1'}/automl/clustering/run`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            connection_id: state.selectedConnectionId,
            schema_name: state.selectedSchema,
            table_name: state.selectedTable,
            selected_columns: state.selectedDatasetColumns,
            excluded_columns: sug.excluded_columns,
            algorithms: sug.recommended_algorithms,
            n_clusters: 3,
          }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || res.statusText);
        const top = data.models?.[0];
        const msg = `Clustering finished in ${data.duration_ms} ms — top: ${top?.name} (Silhouette ${top?.silhouette ?? 'n/a'}).`;
        pushRunLog('Evaluation', 'OK', msg);
        updateEntry((e) => ({ ...e, training: { ...e.training!, status: 'completed', progress: 100, summary: msg } }));
        scrollToEnd();
        return;
      }

      // Supervised real training (Classification or Regression)
      const isClassification = sug.problem_type === 'classification';
      const supportedReg = state.backendHealth?.supported_algorithms || ['linear_regression', 'ridge', 'decision_tree', 'random_forest', 'gradient_boosting'];
      const algos = isClassification
        ? sug.recommended_algorithms
        : sug.recommended_algorithms.filter((a) => supportedReg.includes(a));
      const finalAlgos = algos.length > 0 ? algos : (isClassification ? ['logistic_regression', 'random_forest'] : ['ridge', 'decision_tree']);

      pushRunLog('Validation', 'INFO', `Using target '${sug.target_column}' · excluding ${sug.excluded_columns.length} column(s).`);
      pushRunLog('Preprocessing', 'INFO', `Applying ${state.globalPrep.numericImputation} numeric / ${state.globalPrep.categoricalImputation} categorical imputation, ${state.globalPrep.categoricalEncoding} encoding, ${state.globalPrep.scaling} scaling.`);
      pushRunLog('Training', 'INFO', `Starting ${sug.problem_type} with [${finalAlgos.join(', ')}] (batch=${sug.batch_enabled}, cv=${sug.cv_folds}-fold)...`);

      // Sync target/algos to store so Evaluation step matches what was trained
      useAutoMLStore.setState({
        paradigm: sug.paradigm,
        mlCategory: sug.problem_type as typeof state.mlCategory,
        targetColumn: sug.target_column,
        excludedColumns: sug.excluded_columns,
      });

      const start = await api.startTraining({
        connection_id: state.selectedConnectionId,
        schema_name: state.selectedSchema,
        table_name: state.selectedTable,
        selected_columns: state.selectedDatasetColumns,
        target_column: sug.target_column,
        excluded_columns: sug.excluded_columns,
        algorithms: finalAlgos,
        classification: isClassification,
        prep_configs: state.prepConfigs,
        run_label: `ProvAI Chat · ${sug.problem_type} (${sug.target_column})`.slice(0, 100),
        test_size: sug.test_pct / 100,
        val_size: sug.val_pct / 100,
        cv_folds: sug.cv_folds,
        batch_size: sug.batch_enabled ? sug.batch_size : 0,
        optuna_enabled: !isClassification && sug.optuna_enabled && !!state.backendHealth?.optuna_available,
        optuna_trials: sug.optuna_trials,
      });

      setActiveJobId(start.job_id);
      updateEntry((e) => ({
        ...e,
        training: { ...e.training!, jobId: start.job_id, status: 'running', progress: 10 },
      }));
      pushRunLog('Training', 'OK', `Training job launched: ${start.job_id}`);

      let lastLogCount = 0;
      for (;;) {
        await new Promise((resolve) => setTimeout(resolve, 1200));
        const st = await api.pollTraining(start.job_id);
        const newLines = (st.logs || []).slice(lastLogCount);
        lastLogCount = (st.logs || []).length;
        for (const ln of newLines) {
          pushRunLog('Training', /fail|error/i.test(ln) ? 'ERR' : /complete|done|best|champion/i.test(ln) ? 'OK' : 'INFO', ln.replace(/^\[\d{2}:\d{2}:\d{2}\]\s*/, ''));
        }
        updateEntry((e) => ({
          ...e,
          training: { ...e.training!, progress: st.progress },
        }));

        if (st.status === 'running') continue;
        if (st.status !== 'completed') {
          throw new Error(st.error || `Training ended with status: ${st.status}`);
        }

        let summary = '';
        if (isClassification) {
          const cls = (st.result as unknown as { classification?: { winner: string; accuracy: number; f1?: number } })?.classification;
          summary = cls
            ? `Best classifier: ${cls.winner} · Test Accuracy ${(cls.accuracy * 100).toFixed(1)}%${cls.f1 !== undefined ? ` · F1 ${cls.f1.toFixed(3)}` : ''}.`
            : 'Classification completed.';
        } else {
          const res = st.result as { models?: Array<{ name: string; r2: number; rmse: number; isBaseline?: boolean; health?: string }> };
          const top = (res.models || []).find((m) => !m.isBaseline) || res.models?.[0];
          summary = top
            ? `Best model: ${top.name} · CV R² ${top.r2.toFixed(3)} · RMSE ${top.rmse.toFixed(2)} · Health: ${top.health || 'Evaluated'}.`
            : 'Training completed.';
          useAutoMLStore.setState({
            activeJobId: start.job_id,
            activeJobStatus: 'completed',
            trainingRunComplete: true,
            leaderboardModels: (res.models || []) as typeof state.leaderboardModels,
            selectedModelId: top ? (top as { id?: string }).id || '' : '',
          });
          await state.refreshExperiments();
        }
        pushRunLog('Evaluation', 'OK', summary);
        updateEntry((e) => ({
          ...e,
          training: { ...e.training!, status: 'completed', progress: 100, summary },
        }));
        break;
      }
      scrollToEnd();
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      pushRunLog('Training', 'ERR', msg);
      updateEntry((e) => ({
        ...e,
        training: { ...e.training!, status: 'failed', error: msg },
      }));
      scrollToEnd();
    } finally {
      setActiveJobId('');
      setBusy(false);
      void state.refreshMcpTraces();
    }
  }

  return (
    <div className="mx-auto w-full max-w-[1440px] px-6 pb-12 pt-2 grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
      {/* Main Conversational Column */}
      <div className="lg:col-span-8 space-y-4">
        <details className="rounded-[12px] bg-white border border-[#E2E8F0] p-4 shadow-subtle" open={!state.datasetRows.length}>
          <summary className="cursor-pointer text-[13.5px] font-semibold text-[#0F172A]">
            Dataset · <span className="font-mono text-[#2563EB]">{state.selectedTable || 'Upload a CSV first'}</span>
            {state.datasetRows.length > 0 && (
              <span className="ml-2 font-normal text-[12px] text-[#64748B]">
                ({state.datasetRows.length.toLocaleString()} rows loaded)
              </span>
            )}
          </summary>
          <fieldset disabled={busy} className="mt-4">
            <UploadCsvSourceStepV2 />
          </fieldset>
        </details>

        <div className="rounded-[12px] bg-white border border-[#E2E8F0] shadow-subtle flex flex-col overflow-hidden">
          <div className="px-5 py-3.5 border-b border-[#E2E8F0] flex flex-wrap items-center justify-between gap-2 bg-slate-50/70">
            <div className="flex items-center gap-2">
              <Sparkles className="w-4 h-4 text-[#2563EB]" />
              <h2 className="font-semibold text-[14.5px] text-[#0F172A]">ProvAI Suggestion Chat</h2>
            </div>
            <span className="text-[11.5px] text-[#64748B]">
              Ask a question or describe your goal → Answer + Model Suggestion + Start Button + Full Step Logs
            </span>
          </div>

          <div className="p-5 space-y-4 min-h-[320px] max-h-[600px] overflow-y-auto">
            {entries.length === 0 && (
              <div className="space-y-3 py-4">
                <p className="text-[13px] text-[#475569]">
                  Ask anything about your dataset or describe what you want to predict. I will answer your question first, suggest the best model(s), give you a <strong>Start Training</strong> button, and log every step.
                </p>
                <div className="flex flex-wrap gap-2">
                  {[
                    `Which model is best to predict ${state.targetColumn || 'my target'} and are there leakage risks?`,
                    `What data quality issues should I fix before training on ${state.selectedTable || 'this dataset'}?`,
                    'Suggest clustering or anomaly detection models for this data',
                    ...state.selectedDatasetColumns.slice(0, 4).map((c) => `Predict ${c}`),
                  ].map((prompt) => (
                    <button
                      key={prompt}
                      type="button"
                      disabled={busy || !state.datasetRows.length}
                      onClick={() => void sendQuestion(prompt)}
                      className="text-left text-[11.5px] rounded-full border border-blue-200 bg-blue-50/70 text-[#2563EB] px-3 py-1.5 hover:bg-blue-100 disabled:opacity-50 transition-colors"
                    >
                      {prompt}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {entries.map((entry) => {
              if (entry.role === 'user') {
                return (
                  <div key={entry.id} className="ml-auto max-w-[82%] rounded-[10px] bg-[#2563EB] text-white px-4 py-2.5 text-[13px]">
                    {entry.text}
                  </div>
                );
              }
              if (entry.role === 'error') {
                return (
                  <div key={entry.id} className="rounded-[10px] border border-red-200 bg-red-50 px-4 py-2.5 text-[12.5px] text-red-700 flex items-start gap-2">
                    <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
                    <span>{entry.text}</span>
                  </div>
                );
              }

              const sug = entry.suggestion;
              const tr = entry.training;
              const allLogs = [...(entry.logs || []), ...(tr?.runLogs || [])];
              const isOpen = !!expandedLogs[entry.id];

              return (
                <div key={entry.id} className="rounded-[12px] border border-[#E2E8F0] bg-slate-50/60 p-4 space-y-3">
                  {/* 1. Direct answer first */}
                  <div className="space-y-1">
                    <div className="text-[13px] text-[#0F172A] leading-relaxed whitespace-pre-wrap">{entry.text}</div>
                    {entry.meta && <div className="text-[10.5px] font-mono text-slate-400">{entry.meta}</div>}
                  </div>

                  {/* 2. Actionable ProvAI Suggestion card with Start Training button */}
                  {sug && (
                    <div className="rounded-[10px] border border-blue-200 bg-white p-3.5 space-y-2.5">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex items-center gap-2 flex-wrap">
                          <Badge tone="blue">ProvAI Suggestion</Badge>
                          <span className="text-[12.5px] font-semibold text-[#0F172A] capitalize">
                            {sug.paradigm} · {sug.problem_type.replace('_', ' ')}
                          </span>
                          {sug.target_column && (
                            <span className="text-[11.5px] font-mono text-slate-600">Target: {sug.target_column}</span>
                          )}
                        </div>
                        <Badge tone={sug.quality_score >= 75 ? 'green' : 'amber'}>
                          Quality {sug.quality_score}/100
                        </Badge>
                      </div>

                      <p className="text-[12px] text-[#475569]">{sug.reason}</p>

                      <div className="flex flex-wrap gap-1.5 text-[11px]">
                        {sug.recommended_algorithms.map((alg) => (
                          <span key={alg} className="px-2 py-0.5 rounded bg-slate-100 border border-slate-200 font-mono text-[#0F172A]">
                            {alg}
                          </span>
                        ))}
                        <span className="px-2 py-0.5 rounded bg-blue-50 text-[#2563EB] font-mono">
                          {sug.train_pct}/{sug.val_pct}/{sug.test_pct} · {sug.cv_folds}-fold
                        </span>
                        {sug.batch_enabled && (
                          <span className="px-2 py-0.5 rounded bg-amber-50 text-amber-800 font-mono">
                            batch {sug.batch_size.toLocaleString()}
                          </span>
                        )}
                      </div>

                      {sug.excluded_columns.length > 0 && (
                        <div className="text-[11px] text-[#64748B]">
                          Auto-excluding ID/PII/constant: <code className="font-mono">{sug.excluded_columns.join(', ')}</code>
                        </div>
                      )}

                      <div className="flex flex-wrap items-center gap-2 pt-1">
                        {tr?.status !== 'completed' ? (
                          <Button
                            variant="primary"
                            size="sm"
                            disabled={busy || tr?.status === 'running' || !state.backendConnected}
                            onClick={() => void startSuggestedTraining(entry.id, sug)}
                          >
                            {tr?.status === 'running' ? (
                              <>
                                <Loader2 className="w-3.5 h-3.5 animate-spin" />
                                Training ({tr.progress ?? 0}%)…
                              </>
                            ) : (
                              <>
                                <Play className="w-3.5 h-3.5" />
                                Start Training ({sug.problem_type.replace('_', ' ')})
                              </>
                            )}
                          </Button>
                        ) : (
                          <>
                            <span className="inline-flex items-center gap-1.5 text-[12px] font-semibold text-emerald-700">
                              <CheckCircle2 className="w-4 h-4" />
                              {tr.summary}
                            </span>
                            {onOpenEvaluation && sug.paradigm === 'supervised' && sug.problem_type === 'regression' && (
                              <Button variant="secondary" size="xs" onClick={onOpenEvaluation}>
                                Open Evaluation <ArrowRight className="w-3 h-3" />
                              </Button>
                            )}
                          </>
                        )}
                        {tr?.status === 'running' && tr.jobId && (
                          <Button
                            variant="secondary"
                            size="xs"
                            onClick={() => void api.cancelTraining(tr.jobId!)}
                          >
                            <Square className="w-3 h-3 text-red-600" />
                            Cancel
                          </Button>
                        )}
                      </div>

                      {tr?.status === 'failed' && tr.error && (
                        <div className="rounded-[7px] border border-red-200 bg-red-50 px-3 py-1.5 text-[11.5px] text-red-700">
                          {tr.error}
                        </div>
                      )}
                    </div>
                  )}

                  {/* 3. Expandable real logs of every step */}
                  {allLogs.length > 0 && (
                    <div className="rounded-[8px] border border-slate-800 bg-[#0F172A] overflow-hidden">
                      <button
                        type="button"
                        onClick={() => toggleLogs(entry.id)}
                        className="w-full px-3 py-1.5 flex items-center justify-between text-[11px] font-mono text-slate-300 hover:bg-slate-800/80"
                      >
                        <span className="flex items-center gap-1.5">
                          <Terminal className="w-3 h-3 text-sky-400" />
                          Step Logs ({allLogs.length} entries)
                        </span>
                        {isOpen ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
                      </button>
                      {isOpen && (
                        <div className="p-2.5 max-h-[220px] overflow-y-auto space-y-1 font-mono text-[10.5px] leading-relaxed border-t border-slate-800">
                          {allLogs.map((ln, idx) => (
                            <div key={idx} className="break-words flex items-start gap-1.5">
                              <span className="text-slate-500 shrink-0">{ln.ts}</span>
                              <span
                                className={cn(
                                  'shrink-0 font-semibold',
                                  ln.level === 'OK' ? 'text-emerald-400' : ln.level === 'WARN' ? 'text-amber-400' : ln.level === 'ERR' ? 'text-red-400' : 'text-sky-400'
                                )}
                              >
                                [{ln.stage.slice(0, 6).toUpperCase()}]
                              </span>
                              <span className="text-slate-200">{ln.message}</span>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              );
            })}

            {busy && !activeJobId && (
              <div className="flex items-center gap-2 text-[12px] text-[#64748B] px-1">
                <Loader2 className="w-3.5 h-3.5 animate-spin text-[#2563EB]" />
                Analyzing dataset, answering your question &amp; building ProvAI Suggestion…
              </div>
            )}
            <div ref={bottomRef} />
          </div>

          <form
            className="flex gap-2.5 p-3.5 border-t border-[#E2E8F0] bg-white"
            onSubmit={(e) => {
              e.preventDefault();
              void sendQuestion();
            }}
          >
            <input
              className="flex-1 min-w-0 rounded-[8px] border border-[#CBD5E1] px-3.5 py-2.5 text-[13px] focus:outline-none focus:border-[#2563EB]"
              aria-label="Ask ProvAI Suggestion"
              value={goal}
              disabled={busy}
              onChange={(e) => setGoal(e.target.value)}
              placeholder={
                state.datasetRows.length
                  ? `Ask a question or describe what to predict (e.g. "Which model should I train for ${state.targetColumn || 'price'}?")`
                  : 'Upload a CSV dataset above first…'
              }
            />
            <Button
              type="submit"
              variant="primary"
              disabled={busy || !goal.trim() || !state.backendConnected || !state.datasetRows.length}
            >
              <Send className="w-3.5 h-3.5" />
              Ask
            </Button>
          </form>
        </div>
      </div>

      {/* Right Side Live Logs Stream inside Chat mode too */}
      <aside className="lg:col-span-4 lg:sticky lg:top-[68px]">
        <div className="bg-[#0F172A] text-slate-100 border border-slate-800 rounded-[12px] overflow-hidden shadow-subtle">
          <div className="px-3.5 py-2.5 border-b border-slate-800 flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <span className={cn('w-2 h-2 rounded-full', busy ? 'bg-emerald-400 animate-pulse' : 'bg-blue-400')} />
              <span className="font-semibold text-[12px] uppercase tracking-wide">
                Live Step Logs · {state.stepLogs.length}
              </span>
            </div>
            <button
              type="button"
              onClick={() => state.clearStepLogs()}
              className="text-[10.5px] text-slate-400 hover:text-white"
            >
              Clear
            </button>
          </div>
          <div className="p-3 max-h-[520px] overflow-y-auto space-y-1.5 font-mono text-[11px] leading-relaxed">
            {state.stepLogs.length === 0 ? (
              <p className="text-slate-400">
                Every validation, profiling, ProvAI Suggestion, preprocessing, training &amp; evaluation step will stream here live.
              </p>
            ) : (
              [...state.stepLogs].reverse().slice(0, 120).map((entry) => (
                <div key={entry.id} className="break-words flex items-start gap-1.5">
                  <span className="text-slate-500 shrink-0">{entry.ts}</span>
                  <span
                    className={cn(
                      'shrink-0 font-semibold',
                      entry.level === 'OK' ? 'text-emerald-400' : entry.level === 'WARN' ? 'text-amber-400' : entry.level === 'ERR' ? 'text-red-400' : 'text-sky-400'
                    )}
                  >
                    [{entry.stage.slice(0, 6).toUpperCase()}]
                  </span>
                  <span className="text-slate-200">{entry.message}</span>
                </div>
              ))
            )}
          </div>
        </div>
      </aside>
    </div>
  );
}
