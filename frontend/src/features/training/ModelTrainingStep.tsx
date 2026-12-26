import { useEffect, useRef, useState } from 'react';
import {
  CheckCircle2,
  Play,
  Square,
  RotateCcw,
  Terminal,
  ArrowRight,
  Loader2,
  FlaskConical,
} from 'lucide-react';
import { Badge, Button, Card, Drawer, InfoBanner } from '../../components/ui/primitives';
import { useAutoMLStore } from '../../stores/useAutoMLStore';
import { cn, formatDuration } from '../../utils/cn';

const PIPELINE_STEPS = [
  { id: 1, title: 'Split Dataset', detail: '420 train / 90 val / 90 locked test' },
  { id: 2, title: 'Prepare Features', detail: 'Leakage-safe CV pipelines' },
  { id: 3, title: 'Train Candidate Models', detail: '4 algorithms + baseline' },
  { id: 4, title: 'Validate Models', detail: '5-fold CV · R² / RMSE / MAE' },
  { id: 5, title: 'Rank Candidates', detail: 'MLflow logged & health scored' },
];

export function ModelTrainingStep({ onViewLeaderboard }: { onViewLeaderboard: () => void }) {
  const {
    leaderboardModels,
    trainingElapsedMs,
    trainingLogs,
    isTraining,
    cvFolds,
    algoParams,
    backendConnected,
    backendHealth,
    experimentRuns,
    lastTrainError,
    executeRealTraining,
    setTrainingState,
    appendTrainingLog,
    clearTrainingLogs,
    commitNewExperimentRun,
  } = useAutoMLStore();

  const latestRun = experimentRuns[0];
  const mlflowRunUrl =
    latestRun && !latestRun.isDemoReference
      ? `http://127.0.0.1:5000/#/experiments/${latestRun.experimentId}/runs/${latestRun.id}`
      : 'http://127.0.0.1:5000/';

  const [activePipeStep, setActivePipeStep] = useState(5);
  const [logsOpen, setLogsOpen] = useState(false);
  const [runProgress, setRunProgress] = useState<Record<string, number>>({});
  const timerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (timerRef.current) window.clearInterval(timerRef.current);
    };
  }, []);

  const startSimulatedRun = () => {
    if (isTraining) return;
    clearTrainingLogs();
    setTrainingState({ isTraining: true, trainingRunComplete: false, workflowStatus: 'Training' });
    setActivePipeStep(1);
    setRunProgress({});
    appendTrainingLog('[INFO] Starting Celery training job (UI DEMO SIMULATION — SSE transport preview)');
    appendTrainingLog(`[INFO] Splitting 600 rows (locked holdout test=90, ${cvFolds}-fold CV)`);

    let tick = 0;
    timerRef.current = window.setInterval(() => {
      tick++;
      if (tick === 2) {
        setActivePipeStep(2);
        appendTrainingLog('[INFO] Fitting median imputers, IQR caps, and encoders inside folds');
      } else if (tick === 4) {
        setActivePipeStep(3);
        const depth = Number(algoParams.gradient_boosting?.max_depth ?? 12);
        appendTrainingLog(`[MLFLOW] Training candidate suite (GB max_depth=${depth})...`);
      } else if (tick >= 4 && tick <= 9) {
        const pct = Math.min(100, (tick - 3) * 18);
        setRunProgress({
          'mdl-gb': Math.min(100, pct + 8),
          'mdl-dt': Math.min(100, pct + 18),
          'mdl-ridge': 100,
          'mdl-rf': Math.min(100, pct - 4),
          'mdl-base': 100,
        });
      }
      if (tick === 9) {
        setActivePipeStep(4);
        appendTrainingLog('[INFO] Computing out-of-fold validation scores & baseline comparison');
      }
      if (tick === 11) {
        setActivePipeStep(5);
        const depth = Number(algoParams.gradient_boosting?.max_depth ?? 12);
        commitNewExperimentRun(
          depth <= 8 ? 'Regularized Retrain (Demo)' : 'Re-run Suite (Demo)',
          `max_depth=${depth}, min_samples_leaf=${algoParams.gradient_boosting?.min_samples_leaf ?? 1}, ${cvFolds}-fold CV`
        );
        appendTrainingLog('[DONE] Training run complete · 5 models logged to MLflow (Demo simulation)');
        setTrainingState({ isTraining: false, trainingRunComplete: true });
        if (timerRef.current) window.clearInterval(timerRef.current);
      }
    }, 320);
  };

  const cancelRun = () => {
    if (timerRef.current) window.clearInterval(timerRef.current);
    setTrainingState({ isTraining: false });
    appendTrainingLog('[WARN] Training job cancelled by user.');
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-[16px] font-semibold text-[#0F172A]">Model Training Execution</h2>
          <p className="text-[12.5px] text-[#64748B]">
            {backendConnected
              ? `Connected to live backend (${backendHealth?.mode || 'real'}) + MLflow Tracking at http://127.0.0.1:5000`
              : 'Live execution timeline (offline preview until backend connects on port 8008).'}
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Button variant="secondary" onClick={() => setLogsOpen(true)}>
            <Terminal className="w-3.5 h-3.5" /> View Logs
          </Button>
          {backendConnected && (
            <a
              href={mlflowRunUrl}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-[12.5px] font-medium rounded-[7px] bg-emerald-50 text-emerald-800 border border-emerald-200 hover:bg-emerald-100 whitespace-nowrap"
            >
              <FlaskConical className="w-3.5 h-3.5" /> Open in MLflow UI ↗
            </a>
          )}
          {isTraining ? (
            <Button variant="danger" onClick={cancelRun}>
              <Square className="w-3.5 h-3.5" /> Cancel
            </Button>
          ) : backendConnected ? (
            <Button variant="secondary" onClick={() => executeRealTraining('Real Training Run')}>
              <Play className="w-3.5 h-3.5 text-emerald-600" /> Run Real Training
            </Button>
          ) : (
            <Button variant="secondary" onClick={startSimulatedRun}>
              <Play className="w-3.5 h-3.5" /> Re-run Demo Training
            </Button>
          )}
          <Button variant="primary" onClick={onViewLeaderboard}>
            Open Model Leaderboard <ArrowRight className="w-3.5 h-3.5" />
          </Button>
        </div>
      </div>

      {lastTrainError && <InfoBanner tone="red">Backend training error: {lastTrainError}</InfoBanner>}
      <InfoBanner tone={backendConnected ? 'green' : 'amber'}>
        {backendConnected ? (
          <span>
            <strong>Real Backend Training Active:</strong> Every run executes genuine 5-fold cross-validation, locked holdout splitting, permutation importance, and 8× bias–variance resampling ({backendHealth?.mode}), and logs directly to MLflow (<code>{mlflowRunUrl}</code>). Real CPU execution takes ~20–50 seconds depending on tree count.
          </span>
        ) : (
          <span>
            <strong>Demonstration Telemetry:</strong> Backend not detected on port 8008 — showing supplied benchmark timing (<strong>5 models trained · 321 ms</strong>).
          </span>
        )}
      </InfoBanner>

      {/* Horizontal Execution Timeline */}
      <Card className="p-4">
        <div className="flex items-center justify-between mb-3">
          <div className="flex items-center gap-2">
            {isTraining ? (
              <Loader2 className="w-4 h-4 text-[#2563EB] animate-spin" />
            ) : (
              <CheckCircle2 className="w-4 h-4 text-[#16A34A]" />
            )}
            <span className="text-[13.5px] font-semibold text-[#0F172A]">
              {isTraining ? 'Training run in progress...' : `Training run complete · ${leaderboardModels.length} models trained`}
            </span>
          </div>
          <span className="text-[12px] text-[#64748B] font-mono tabular-nums">
            Duration: {formatDuration(trainingElapsedMs)}
          </span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-5 gap-2">
          {PIPELINE_STEPS.map((st) => {
            const done = !isTraining || st.id < activePipeStep;
            const current = isTraining && st.id === activePipeStep;
            return (
              <div
                key={st.id}
                className={cn(
                  'p-2.5 rounded-[8px] border transition-colors',
                  done && 'bg-emerald-50/50 border-emerald-200',
                  current && 'bg-blue-50 border-[#2563EB]',
                  !done && !current && 'bg-slate-50 border-[#E2E8F0]'
                )}
              >
                <div className="flex items-center gap-1.5">
                  <span
                    className={cn(
                      'w-5 h-5 rounded-full text-[10.5px] font-bold flex items-center justify-center shrink-0',
                      done ? 'bg-[#16A34A] text-white' : current ? 'bg-[#2563EB] text-white' : 'bg-slate-200 text-slate-600'
                    )}
                  >
                    {done ? '✓' : st.id}
                  </span>
                  <span className="text-[12px] font-semibold text-[#0F172A] truncate">{st.title}</span>
                </div>
                <div className="text-[11px] text-[#64748B] mt-1 pl-6">{st.detail}</div>
              </div>
            );
          })}
        </div>
      </Card>

      {/* Live Training Candidate Table */}
      <Card className="overflow-hidden">
        <div className="px-3.5 py-2.5 border-b border-[#E2E8F0] flex items-center justify-between">
          <h4 className="text-[13px] font-semibold text-[#0F172A]">Candidate Model Execution Table</h4>
          <Badge tone="blue"><FlaskConical className="w-3 h-3" /> MLflow Parent: {leaderboardModels[0]?.experimentId}</Badge>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-[12px]">
            <thead>
              <tr className="bg-slate-50 border-b text-[10.5px] uppercase text-slate-500 font-semibold">
                <th className="px-3.5 py-2.5">Algorithm</th>
                <th className="px-2.5 py-2.5">Status</th>
                <th className="px-2.5 py-2.5">Progress</th>
                <th className="px-2.5 py-2.5 text-right">Best Val R²</th>
                <th className="px-2.5 py-2.5 text-right">Elapsed</th>
                <th className="px-2.5 py-2.5">MLflow Run ID</th>
                <th className="px-3 py-2.5 text-right">Action</th>
              </tr>
            </thead>
            <tbody>
              {leaderboardModels.map((m) => {
                const pct = isTraining ? (backendConnected ? 50 : runProgress[m.id] ?? 10) : 100;
                const status = isTraining ? 'Running' : 'Completed';
                return (
                  <tr key={m.id} className="border-b last:border-b-0 border-slate-100 hover:bg-blue-50/20">
                    <td className="px-3.5 py-2.5 font-semibold text-[#0F172A]">
                      {m.name} {m.isBaseline && <Badge tone="slate" className="ml-1">Baseline</Badge>}
                    </td>
                    <td className="px-2.5 py-2.5">
                      <Badge tone={status === 'Completed' ? 'green' : 'blue'}>{status}</Badge>
                    </td>
                    <td className="px-2.5 py-2.5 min-w-[130px]">
                      {isTraining && backendConnected ? (
                        <div className="flex items-center gap-1.5 text-[11px] text-[#2563EB] font-medium">
                          <Loader2 className="w-3 h-3 animate-spin" /> Fitting CV folds...
                        </div>
                      ) : (
                        <div className="flex items-center gap-2">
                          <div className="flex-1 h-1.5 bg-slate-100 rounded-full overflow-hidden">
                            <div
                              className={cn('h-full transition-all', status === 'Completed' ? 'bg-[#16A34A]' : 'bg-[#2563EB]')}
                              style={{ width: `${pct}%` }}
                            />
                          </div>
                          <span className="font-mono text-[11px] tabular-nums w-8">{pct}%</span>
                        </div>
                      )}
                    </td>
                    <td className="px-2.5 py-2.5 text-right font-mono font-semibold tabular-nums">
                      {m.r2.toFixed(3)}
                    </td>
                    <td className="px-2.5 py-2.5 text-right font-mono text-slate-600 tabular-nums">
                      {m.durationMs} ms
                    </td>
                    <td className="px-2.5 py-2.5 font-mono text-[11px] text-slate-500">{m.runId}</td>
                    <td className="px-3 py-2.5 text-right">
                      <Button variant="ghost" size="xs" onClick={onViewLeaderboard}>
                        Inspect
                      </Button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Card>

      {/* Logs Drawer */}
      <Drawer
        open={logsOpen}
        onClose={() => setLogsOpen(false)}
        title="Training Execution Logs"
        subtitle="Celery Worker + MLflow Tracking Output"
        width="w-[540px]"
      >
        <div className="bg-slate-950 text-emerald-300 font-mono text-[11.5px] rounded-[8px] p-3 space-y-1.5 leading-relaxed">
          {trainingLogs.map((l, i) => (
            <div key={i}>{l}</div>
          ))}
        </div>
        <Button variant="secondary" size="xs" className="mt-3" onClick={startSimulatedRun}>
          <RotateCcw className="w-3 h-3" /> Re-run Simulation
        </Button>
      </Drawer>
    </div>
  );
}
