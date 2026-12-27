import { useState } from 'react';
import { ArrowUpRight, ArrowDownRight, FlaskConical, RefreshCw } from 'lucide-react';
import { Badge, Button, Card, InfoBanner } from '../../components/ui/primitives';
import { useAutoMLStore } from '../../stores/useAutoMLStore';

export function ExperimentComparisonView() {
  const {
    experimentRuns,
    backendConnected,
    isTraining,
    executeRealTraining,
  } = useAutoMLStore();

  const [runAId, setRunAId] = useState<string>('');
  const [runBId, setRunBId] = useState<string>('');

  const runA = experimentRuns.find((r) => r.id === runAId);
  const runB = experimentRuns.find((r) => r.id === runBId);

  const compatibilityError = (() => {
    if (!runA || !runB) return null;
    if (runA.id === runB.id) return 'Select two different training runs to compare.';
    if (runA.problemType !== runB.problemType) {
      return `Incompatible ML categories: '${runA.problemType}' vs '${runB.problemType}'.`;
    }
    if ((runA.targetColumn || '') !== (runB.targetColumn || '')) {
      return `Incompatible targets: '${runA.targetColumn || 'none'}' vs '${runB.targetColumn || 'none'}'.`;
    }
    if (runA.validationStrategy !== runB.validationStrategy) {
      return `Different validation strategies: '${runA.validationStrategy}' vs '${runB.validationStrategy}'.`;
    }
    return null;
  })();

  const handleRetrain = () => {
    executeRealTraining('Real Comparison Retrain');
  };

  return (
    <div className="p-5 space-y-4 max-w-[1440px] mx-auto">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <h1 className="text-[18px] font-semibold text-[#0F172A]">Experiment Comparison (MLflow)</h1>
            <Badge tone="green">MLflow Tracked</Badge>
          </div>
          <p className="text-[12.5px] text-[#64748B]">
            Side-by-side comparison of dataset versions, configurations, validation metrics, and generalization gaps.
          </p>
        </div>
        <Button variant="primary" size="sm" disabled={isTraining || !backendConnected} onClick={handleRetrain}>
          <RefreshCw className={`w-3.5 h-3.5 ${isTraining ? 'animate-spin' : ''}`} />{' '}
          {isTraining ? 'Training real models...' : 'Run Real Retrain & Compare'}
        </Button>
      </div>

      <Card className="p-4 flex flex-wrap items-center gap-3">
        <div className="text-[12.5px] font-semibold text-[#0F172A]">Compare compatible runs:</div>
        <select
          value={runAId}
          onChange={(e) => setRunAId(e.target.value)}
          className="px-2.5 py-1.5 border border-[#E2E8F0] rounded-[7px] text-[12px] bg-white"
        >
          <option value="">Select baseline run (A)...</option>
          {experimentRuns.map((r) => (
            <option key={r.id} value={r.id}>
              {r.label} · {r.problemType || 'regression'} · {r.targetColumn || 'no target'} · {r.datasetVersion}
            </option>
          ))}
        </select>
        <select
          value={runBId}
          onChange={(e) => setRunBId(e.target.value)}
          className="px-2.5 py-1.5 border border-[#E2E8F0] rounded-[7px] text-[12px] bg-white"
        >
          <option value="">Select comparison run (B)...</option>
          {experimentRuns.map((r) => (
            <option key={r.id} value={r.id}>
              {r.label} · {r.problemType || 'regression'} · {r.targetColumn || 'no target'} · {r.datasetVersion}
            </option>
          ))}
        </select>
      </Card>

      {compatibilityError && <InfoBanner tone="amber">{compatibilityError}</InfoBanner>}
      {!runA || !runB ? (
        <InfoBanner tone="blue">
          Explicitly select two compatible runs (same ML category, target, and validation strategy) to view metric deltas.
        </InfoBanner>
      ) : null}

      {runA && runB && !compatibilityError && (
        <Card className="p-4 border-t-[3px] border-t-[#2563EB]">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-[13.5px] font-semibold">
              {runB.label} vs {runA.label} ({runA.problemType})
            </h3>
            <span className="text-[11.5px] text-slate-500">
              Dataset versions: {runA.datasetVersion} → {runB.datasetVersion}
            </span>
          </div>
          {runA.problemType === 'regression' ? (
            <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
              {[
                { label: 'Best Validation R²', prev: runA.bestR2, curr: runB.bestR2, higherBetter: true, d: 3 },
                { label: 'Best RMSE', prev: runA.bestRmse, curr: runB.bestRmse, higherBetter: false, d: 2 },
                { label: 'Generalization Gap', prev: runA.generalizationGap, curr: runB.generalizationGap, higherBetter: false, d: 2 },
                { label: 'CV Stability (Std)', prev: runA.cvStd, curr: runB.cvStd, higherBetter: false, d: 3 },
              ].map((m) => {
                if (typeof m.curr !== 'number' || typeof m.prev !== 'number') return null;
                const diff = m.curr - m.prev;
                const improved = m.higherBetter ? diff > 0 : diff < 0;
                return (
                  <div key={m.label} className="bg-slate-50 border border-slate-200 rounded-[8px] p-3">
                    <div className="text-[11px] text-slate-500">{m.label}</div>
                    <div className="flex items-baseline gap-2 mt-1">
                      <span className="font-mono font-bold text-[18px] text-[#0F172A]">{m.curr.toFixed(m.d)}</span>
                      <span className={`inline-flex items-center text-[11.5px] font-mono font-semibold ${improved ? 'text-[#16A34A]' : 'text-[#DC2626]'}`}>
                        {improved ? <ArrowUpRight className="w-3.5 h-3.5" /> : <ArrowDownRight className="w-3.5 h-3.5" />}
                        {diff >= 0 ? '+' : ''}{diff.toFixed(m.d)}
                      </span>
                    </div>
                    <div className="text-[10.5px] text-slate-400 font-mono mt-0.5">A: {m.prev.toFixed(m.d)}</div>
                  </div>
                );
              })}
            </div>
          ) : (
            <div className="text-[12px] text-slate-600">
              Leading models: <strong>{runA.bestModel}</strong> vs <strong>{runB.bestModel}</strong> · Metric: <code>{runA.optimizationMetric || runA.bestMetricName || 'N/A'}</code> · Durations: {runA.durationMs} ms vs {runB.durationMs} ms.
            </div>
          )}
        </Card>
      )}

      <Card className="overflow-hidden">
        <div className="px-3.5 py-2.5 border-b border-[#E2E8F0] flex items-center gap-2">
          <FlaskConical className="w-4 h-4 text-[#2563EB]" />
          <h3 className="text-[13.5px] font-semibold">Logged Training Runs ({experimentRuns.length})</h3>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-[12px]">
            <thead>
              <tr className="bg-slate-50 border-b text-[10.5px] uppercase text-slate-500 font-semibold">
                <th className="px-3.5 py-2.5">Run</th>
                <th className="px-2.5 py-2.5">Dataset Ver</th>
                <th className="px-2.5 py-2.5">Features</th>
                <th className="px-2.5 py-2.5">Leading Model</th>
                <th className="px-2.5 py-2.5 text-right">R²</th>
                <th className="px-2.5 py-2.5 text-right">RMSE</th>
                <th className="px-2.5 py-2.5 text-right">Gap</th>
                <th className="px-2.5 py-2.5">Duration</th>
                <th className="px-3 py-2.5">Config Notes</th>
              </tr>
            </thead>
            <tbody>
              {experimentRuns.map((run, idx) => (
                <tr key={run.id} className="border-b last:border-b-0 border-slate-100 hover:bg-blue-50/20">
                  <td className="px-3.5 py-2.5">
                    <div className="font-semibold text-[#0F172A] flex items-center gap-1.5">
                      {run.label}
                      {idx === 0 && <Badge tone="blue">Latest</Badge>}
                    </div>
                    <div className="font-mono text-[10.5px] text-slate-400">{run.experimentId} · {run.createdAt}</div>
                  </td>
                  <td className="px-2.5 py-2.5 font-mono">{run.datasetVersion}</td>
                  <td className="px-2.5 py-2.5 font-mono">{run.featureCount}</td>
                  <td className="px-2.5 py-2.5 font-medium">{run.bestModel}</td>
                  <td className="px-2.5 py-2.5 text-right font-mono font-bold text-[#2563EB]">{run.bestR2?.toFixed(3) ?? 'N/A'}</td>
                  <td className="px-2.5 py-2.5 text-right font-mono">{run.bestRmse?.toFixed(2) ?? 'N/A'}</td>
                  <td className="px-2.5 py-2.5 text-right font-mono">{run.generalizationGap.toFixed(2)}</td>
                  <td className="px-2.5 py-2.5 font-mono text-slate-600">{run.durationMs} ms</td>
                  <td className="px-3 py-2.5 text-[11px] text-slate-600 max-w-[260px] truncate">{run.hyperparameterNotes}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}
