import { Trophy } from 'lucide-react';
import { cn } from '../../utils/cn';
import type { ModelCandidateResult } from '../../types/automl';

const ALGO_SUBTITLES: Record<string, string> = {
  gradient_boosting: 'Gradient boosted trees',
  decision_tree: 'Single tree',
  ridge: 'Regularised linear',
  lasso: 'L1 sparse linear',
  elastic_net: 'L1/L2 regularised linear',
  linear_regression: 'Ordinary least squares',
  random_forest: 'Bagged trees',
  xgboost: 'Extreme gradient boosting',
  lightgbm: 'Light gradient boosting',
  catboost: 'CatBoost trees',
  mean_baseline: 'Naive mean baseline',
};

function healthPill(health: string): { label: string; cls: string } {
  const h = health.toLowerCase();
  if (h.includes('healthy')) {
    return { label: 'Healthy', cls: 'bg-emerald-50 text-emerald-700' };
  }
  if (h.includes('weak')) {
    return { label: 'Weak and unstable', cls: 'bg-rose-50 text-rose-700' };
  }
  if (h.includes('below')) {
    return { label: 'Below baseline', cls: 'bg-red-50 text-red-700' };
  }
  if (h.includes('overfit')) {
    return { label: 'Overfitting', cls: 'bg-amber-50 text-amber-800' };
  }
  if (h.includes('underfit')) {
    return { label: 'Underfitting', cls: 'bg-amber-50 text-amber-800' };
  }
  return { label: health, cls: 'bg-slate-100 text-slate-700' };
}

export function TrainedModelsTableV2({
  models,
  selectedModelId,
  championModelId,
  titleLabel,
  onSelectModel,
  onNominateChampion,
}: {
  models: ModelCandidateResult[];
  selectedModelId?: string;
  championModelId?: string | null;
  titleLabel: string;
  onSelectModel: (id: string) => void;
  onNominateChampion?: (id: string) => void;
}) {
  return (
    <div className="bg-white border border-[#E2E8F0] rounded-[12px] overflow-hidden shadow-subtle">
      {/* Header matching screenshot */}
      <div className="px-5 py-3.5 border-b border-[#E2E8F0] flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-[12.5px] font-bold tracking-wide text-[#0F172A] uppercase">
          <Trophy className="w-4 h-4 text-amber-500 shrink-0" />
          <span>{titleLabel}</span>
        </div>
        <span className="text-[12px] text-[#64748B]">
          Click any model row to inspect it
        </span>
      </div>

      {/* Table */}
      <div className="overflow-x-auto">
        <table className="w-full text-left border-collapse text-[13px]">
          <thead>
            <tr className="border-b border-[#E2E8F0] text-[12px] text-[#64748B] font-semibold bg-white">
              <th className="pl-5 pr-3 py-3 whitespace-nowrap">Rank</th>
              <th className="px-3 py-3 whitespace-nowrap">Model</th>
              <th className="px-3 py-3 whitespace-nowrap">R² score</th>
              <th className="px-3 py-3 whitespace-nowrap">RMSE</th>
              <th className="px-3 py-3 whitespace-nowrap">MAE</th>
              <th className="px-3 py-3 whitespace-nowrap">MAPE</th>
              <th className="px-3 py-3 whitespace-nowrap">Explained var</th>
              <th className="px-3 py-3 whitespace-nowrap">Max error</th>
              <th className="px-3 py-3 whitespace-nowrap">Fit (train → test)</th>
              <th className="px-3 py-3 whitespace-nowrap">Train time</th>
              <th className="pl-3 pr-5 py-3 text-right whitespace-nowrap">Action</th>
            </tr>
          </thead>
          <tbody>
            {models.map((m, idx) => {
              const isSelected = m.id === selectedModelId;
              const isChamp = championModelId === m.id || m.isChampion;
              const pill = healthPill(m.health);
              const sub = ALGO_SUBTITLES[m.algorithmId] || m.algorithmId.replace(/_/g, ' ');
              return (
                <tr
                  key={m.id}
                  onClick={() => onSelectModel(m.id)}
                  className={cn(
                    'border-b last:border-b-0 border-slate-100 cursor-pointer transition-colors',
                    isSelected
                      ? 'bg-[#EEF2FF]/75'
                      : isChamp
                        ? 'bg-indigo-50/40 hover:bg-indigo-50/60'
                        : 'hover:bg-slate-50/80'
                  )}
                >
                  <td className="pl-5 pr-3 py-4 font-mono text-[12.5px] text-[#64748B] whitespace-nowrap">
                    #{idx + 1}
                  </td>
                  <td className="px-3 py-4 whitespace-nowrap">
                    <div className="flex items-center gap-2">
                      <span className="font-bold text-[#0F172A]">{m.name}</span>
                      {isChamp && (
                        <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-amber-50 border border-amber-200 text-amber-800 text-[11px] font-semibold">
                          👑 Champion
                        </span>
                      )}
                      {!isChamp && m.isBaseline && (
                        <span className="inline-flex items-center px-2 py-0.5 rounded-full bg-slate-100 border border-slate-200 text-slate-600 text-[10.5px] font-medium">
                          Baseline
                        </span>
                      )}
                    </div>
                    <div className="text-[12px] text-[#64748B] mt-0.5">{sub}</div>
                  </td>
                  <td
                    className={cn(
                      'px-3 py-4 font-mono font-bold tabular-nums whitespace-nowrap',
                      m.r2 < 0 ? 'text-[#DC2626]' : 'text-[#2563EB]'
                    )}
                  >
                    {m.r2.toFixed(3)}
                  </td>
                  <td className="px-3 py-4 font-mono tabular-nums text-[#0F172A] whitespace-nowrap">
                    {m.rmse.toFixed(2)}
                  </td>
                  <td className="px-3 py-4 font-mono tabular-nums text-[#0F172A] whitespace-nowrap">
                    {m.mae.toFixed(2)}
                  </td>
                  <td className="px-3 py-4 font-mono tabular-nums text-[#0F172A] whitespace-nowrap">
                    {Number.isFinite(m.mape) && m.mape > 0 ? `${m.mape.toFixed(1)}%` : '—'}
                  </td>
                  <td className="px-3 py-4 font-mono tabular-nums text-[#0F172A] whitespace-nowrap">
                    {m.explainedVariance.toFixed(3)}
                  </td>
                  <td className="px-3 py-4 font-mono tabular-nums text-[#0F172A] whitespace-nowrap">
                    {m.maxError.toFixed(1)}
                  </td>
                  <td className="px-3 py-4 whitespace-nowrap">
                    <div className="inline-flex items-center gap-2">
                      <span className="font-mono tabular-nums text-[12.5px] text-[#334155]">
                        {m.trainR2.toFixed(2)} → {m.evalR2.toFixed(2)}
                      </span>
                      <span
                        className={cn(
                          'px-2.5 py-0.5 rounded-full text-[11px] font-semibold whitespace-nowrap',
                          pill.cls
                        )}
                      >
                        {pill.label}
                      </span>
                    </div>
                  </td>
                  <td className="px-3 py-4 font-mono tabular-nums text-[#64748B] whitespace-nowrap">
                    {m.durationMs} ms
                  </td>
                  <td className="pl-3 pr-5 py-4 text-right whitespace-nowrap">
                    {!m.isBaseline && onNominateChampion ? (
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          onNominateChampion(m.id);
                        }}
                        className={cn(
                          'px-3 py-1.5 rounded-[7px] text-[12px] font-semibold transition-colors whitespace-nowrap',
                          isChamp
                            ? 'bg-[#16A34A] text-white hover:bg-emerald-700'
                            : 'bg-white border border-[#E2E8F0] text-[#0F172A] hover:bg-slate-50'
                        )}
                      >
                        {isChamp ? 'Champion' : 'Select'}
                      </button>
                    ) : (
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          onSelectModel(m.id);
                        }}
                        className="px-3 py-1.5 rounded-[7px] text-[12px] font-medium bg-white border border-[#E2E8F0] text-[#475569] hover:bg-slate-50"
                      >
                        Inspect
                      </button>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
