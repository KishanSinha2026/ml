import { useState } from 'react';
import {
  CheckCircle2,
  Play,
  Square,
  Terminal,
  ArrowRight,
  Loader2,
  FlaskConical,
  XCircle,
} from 'lucide-react';
import { Badge, Button, Card, Drawer, InfoBanner } from '../../components/ui/primitives';
import { useAutoMLStore } from '../../stores/useAutoMLStore';
import { cn, formatDuration } from '../../utils/cn';

const PIPELINE_STEPS = [
  { id: 1, title: 'Split Dataset', detail: 'Locked holdout test split' },
  { id: 2, title: 'Prepare Features', detail: 'Leakage-safe CV folds' },
  { id: 3, title: 'Train Candidate Models', detail: 'Real estimators & tuning' },
  { id: 4, title: 'Validate Models', detail: 'CV scores + diagnostics' },
  { id: 5, title: 'Rank Candidates', detail: 'Artifacts & MLflow logged' },
];

export function ModelTrainingStep({ onViewLeaderboard }: { onViewLeaderboard: () => void }) {
  const {
    leaderboardModels,
    trainingElapsedMs,
    trainingLogs,
    isTraining,
    activeJobStage,
    activeJobProgress,
    activeJobStatus,
    backendConnected,
    backendHealth,
    experimentRuns,
    lastTrainError,
    executeRealTraining,
    cancelActiveTraining,
  } = useAutoMLStore();

  const [logsOpen, setLogsOpen] = useState(false);

  const latestRun = experimentRuns[0];
  const mlflowRunUrl =
    latestRun && latestRun.experimentId
      ? `http://127.0.0.1:5000/#/experiments/${latestRun.experimentId}/runs/${latestRun.id}`
      : 'http://127.0.0.1:5000/';

  const activePipeStep =
    activeJobStage.includes('Split') ? 1 :
    activeJobStage.includes('Prepare') ? 2 :
    activeJobStage.includes('Train') ? 3 :
    activeJobStage.includes('Validate') ? 4 :
    activeJobStatus === 'completed' || leaderboardModels.length > 0 ? 5 : 0;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-[16px] font-semibold text-[#0F172A]">Model Training Execution</h2>
          <p className="text-[12.5px] text-[#64748B]">
            Real backend training jobs with genuine progress polling, cancellation, persisted artifacts, and MLflow logging.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Button variant="secondary" onClick={() => setLogsOpen(true)}>
            <Terminal className="w-3.5 h-3.5" /> View Logs ({trainingLogs.length})
          </Button>
          {backendConnected && (
            <a
              href={mlflowRunUrl}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-[12.5px] font-medium rounded-[7px] bg-emerald-50 text-emerald-800 border border-emerald-200 hover:bg-emerald-100 whitespace-nowrap"
            >
              <FlaskConical className="w-3.5 h-3.5" /> Open MLflow UI ↗
            </a>
          )}
          {isTraining ? (
            <Button variant="danger" onClick={cancelActiveTraining}>
              <Square className="w-3.5 h-3.5" /> Cancel Job
            </Button>
          ) : (
            <Button variant="secondary" disabled={!backendConnected} onClick={() => executeRealTraining('ProvAI Training Run')}>
              <Play className="w-3.5 h-3.5 text-emerald-600" /> Run Real Training
            </Button>
          )}
          <Button variant="primary" disabled={leaderboardModels.length === 0} onClick={onViewLeaderboard}>
            Open Leaderboard <ArrowRight className="w-3.5 h-3.5" />
          </Button>
        </div>
      </div>

      {!backendConnected && (
        <InfoBanner tone="red">Backend unavailable. Start FastAPI on port 8008 to run real training jobs.</InfoBanner>
      )}
      {lastTrainError && <InfoBanner tone="red">{lastTrainError}</InfoBanner>}
      {activeJobStatus === 'cancelled' && (
        <InfoBanner tone="amber">Training job was cancelled on the backend before completion.</InfoBanner>
      )}

      <Card className="p-4">
        <div className="flex items-center justify-between mb-3">
          <div className="flex items-center gap-2">
            {isTraining ? (
              <Loader2 className="w-4 h-4 text-[#2563EB] animate-spin" />
            ) : activeJobStatus === 'failed' ? (
              <XCircle className="w-4 h-4 text-[#DC2626]" />
            ) : leaderboardModels.length > 0 ? (
              <CheckCircle2 className="w-4 h-4 text-[#16A34A]" />
            ) : (
              <Play className="w-4 h-4 text-slate-400" />
            )}
            <span className="text-[13.5px] font-semibold text-[#0F172A]">
              {isTraining
                ? `${activeJobStage} (${activeJobProgress}%)`
                : leaderboardModels.length > 0
                  ? `Backend run complete · ${leaderboardModels.length} models trained (${backendHealth?.mode || 'real'})`
                  : 'Ready to train — no completed run loaded yet'}
            </span>
          </div>
          {trainingElapsedMs > 0 && (
            <span className="text-[12px] text-[#64748B] font-mono tabular-nums">
              Duration: {formatDuration(trainingElapsedMs)}
            </span>
          )}
        </div>

        <div className="w-full h-2 bg-slate-100 rounded-full overflow-hidden mb-3">
          <div
            className={cn('h-full transition-all duration-300', activeJobStatus === 'failed' ? 'bg-[#DC2626]' : activeJobStatus === 'cancelled' ? 'bg-[#D97706]' : 'bg-[#2563EB]')}
            style={{ width: `${isTraining ? activeJobProgress : leaderboardModels.length > 0 ? 100 : 0}%` }}
          />
        </div>

        <div className="grid grid-cols-1 md:grid-cols-5 gap-2">
          {PIPELINE_STEPS.map((st) => {
            const done = (!isTraining && leaderboardModels.length > 0) || (isTraining && st.id < activePipeStep);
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
                  <span className={cn('w-5 h-5 rounded-full text-[10.5px] font-bold flex items-center justify-center shrink-0', done ? 'bg-[#16A34A] text-white' : current ? 'bg-[#2563EB] text-white' : 'bg-slate-200 text-slate-600')}>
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

      <Card className="overflow-hidden">
        <div className="px-3.5 py-2.5 border-b border-[#E2E8F0] flex items-center justify-between">
          <h4 className="text-[13px] font-semibold text-[#0F172A]">Persisted Candidate Results</h4>
          {latestRun && <Badge tone="blue">MLflow Exp: {latestRun.experimentId}</Badge>}
        </div>
        {leaderboardModels.length === 0 ? (
          <div className="p-8 text-center text-[13px] text-[#64748B]">
            No models trained yet. Click <strong>Run Real Training</strong> to execute cross-validated training on the backend.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-[12px]">
              <thead>
                <tr className="bg-slate-50 border-b text-[10.5px] uppercase text-slate-500 font-semibold">
                  <th className="px-3.5 py-2.5">Algorithm</th>
                  <th className="px-2.5 py-2.5">Status</th>
                  <th className="px-2.5 py-2.5 text-right">CV R²</th>
                  <th className="px-2.5 py-2.5 text-right">RMSE</th>
                  <th className="px-2.5 py-2.5 text-right">Gap</th>
                  <th className="px-2.5 py-2.5 text-right">Duration</th>
                  <th className="px-2.5 py-2.5">MLflow Run ID</th>
                  <th className="px-3 py-2.5 text-right">Action</th>
                </tr>
              </thead>
              <tbody>
                {leaderboardModels.map((m) => (
                  <tr key={m.id} className="border-b last:border-b-0 border-slate-100 hover:bg-blue-50/20">
                    <td className="px-3.5 py-2.5 font-semibold text-[#0F172A]">
                      {m.name} {m.isBaseline && <Badge tone="slate" className="ml-1">Baseline</Badge>}
                    </td>
                    <td className="px-2.5 py-2.5"><Badge tone="green">Completed</Badge></td>
                    <td className="px-2.5 py-2.5 text-right font-mono font-semibold tabular-nums">{m.r2.toFixed(3)}</td>
                    <td className="px-2.5 py-2.5 text-right font-mono tabular-nums">{m.rmse.toFixed(2)}</td>
                    <td className="px-2.5 py-2.5 text-right font-mono tabular-nums">{m.generalizationGap.toFixed(2)}</td>
                    <td className="px-2.5 py-2.5 text-right font-mono text-slate-600 tabular-nums">{m.durationMs} ms</td>
                    <td className="px-2.5 py-2.5 font-mono text-[11px] text-slate-500">{m.runId.slice(0, 12)}</td>
                    <td className="px-3 py-2.5 text-right">
                      <Button variant="ghost" size="xs" onClick={onViewLeaderboard}>Inspect</Button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>

      <Drawer open={logsOpen} onClose={() => setLogsOpen(false)} title="Real Backend Execution Logs" subtitle="Live worker output from FastAPI training job" width="w-[560px]">
        {trainingLogs.length === 0 ? (
          <div className="text-[12.5px] text-[#64748B]">No logs emitted yet.</div>
        ) : (
          <div className="bg-slate-950 text-emerald-300 font-mono text-[11.5px] rounded-[8px] p-3 space-y-1.5 leading-relaxed">
            {trainingLogs.map((l, i) => <div key={i}>{l}</div>)}
          </div>
        )}
      </Drawer>
    </div>
  );
}
