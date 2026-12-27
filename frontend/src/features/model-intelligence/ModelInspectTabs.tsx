import { useMemo, useState } from 'react';
import {
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  ReferenceLine,
  BarChart,
  Bar,
  LineChart,
  Line,
  Legend,
  Cell,
} from 'recharts';
import { AlertTriangle, RefreshCw, Info, UserCheck } from 'lucide-react';
import { Badge, Button, Card, InfoBanner, MetricTile } from '../../components/ui/primitives';
import { RecommendationCard } from '../../components/RecommendationPanel';
import { useAutoMLStore } from '../../stores/useAutoMLStore';
import type { ModelCandidateResult } from '../../types/automl';
import { cn, formatNumber } from '../../utils/cn';

export function PerformanceInspectTab({ model }: { model: ModelCandidateResult }) {
  const { mlCategory, decisionThreshold, setDecisionThreshold } = useAutoMLStore();
  const points = model.predictionPoints || [];
  const learningCurve = model.learningCurve || [];

  const residualHist = useMemo(() => {
    const buckets = [-35, -25, -15, -5, 5, 15, 25, 35].map((c) => ({
      range: `${c}`,
      count: 0,
    }));
    points.forEach((p) => {
      const idx = Math.max(0, Math.min(buckets.length - 1, Math.floor((p.residual + 40) / 10)));
      buckets[idx].count++;
    });
    return buckets;
  }, [points]);

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
        <MetricTile label="Validation R²" value={model.r2.toFixed(3)} tone={model.r2 > 0 ? 'accent' : 'error'} />
        <MetricTile label="RMSE" value={model.rmse.toFixed(2)} sub="months" />
        <MetricTile label="MAE" value={model.mae.toFixed(2)} sub="months" />
        <MetricTile label="Max Error" value={model.maxError.toFixed(1)} sub={`MAPE ${model.mape.toFixed(1)}%`} />
      </div>

      {mlCategory === 'classification' && (
        <Card className="p-3.5 flex flex-wrap items-center gap-4">
          <div className="min-w-[240px]">
            <div className="flex justify-between text-[12px] mb-1">
              <span className="font-semibold">Decision Threshold (Validation Set Only)</span>
              <span className="font-mono font-bold text-[#2563EB]">{decisionThreshold.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0.1}
              max={0.9}
              step={0.05}
              value={decisionThreshold}
              onChange={(e) => setDecisionThreshold(Number(e.target.value))}
              className="w-full"
            />
          </div>
          <div className="text-[12px] text-[#64748B]">
            Threshold sweep metrics are computed strictly from real validation probabilities during classification training (no synthetic estimates shown).
          </div>
        </Card>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <Card className="p-3.5">
          <div className="flex items-center justify-between mb-2">
            <h4 className="text-[12.5px] font-semibold">Predicted vs Actual ({model.name})</h4>
            <Badge tone="green">Validation Predictions</Badge>
          </div>
          <div className="h-[220px]">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 10, right: 12, bottom: 10, left: -10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                <XAxis type="number" dataKey="actual" name="Actual" domain={['auto', 'auto']} tick={{ fontSize: 10 }} />
                <YAxis type="number" dataKey="predicted" name="Predicted" domain={['auto', 'auto']} tick={{ fontSize: 10 }} />
                <Tooltip cursor={{ strokeDasharray: '3 3' }} contentStyle={{ fontSize: 11 }} />
                <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 72, y: 72 }]} stroke="#16A34A" strokeDasharray="4 4" />
                <Scatter data={points} fill="#2563EB" fillOpacity={0.6} />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card className="p-3.5">
          <div className="flex items-center justify-between mb-2">
            <h4 className="text-[12.5px] font-semibold">Residuals vs Predicted Values</h4>
            <Badge tone="slate">Error Pattern</Badge>
          </div>
          <div className="h-[220px]">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 10, right: 12, bottom: 10, left: -10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                <XAxis type="number" dataKey="predicted" name="Predicted" tick={{ fontSize: 10 }} />
                <YAxis type="number" dataKey="residual" name="Residual" tick={{ fontSize: 10 }} />
                <Tooltip contentStyle={{ fontSize: 11 }} />
                <ReferenceLine y={0} stroke="#DC2626" strokeDasharray="3 3" />
                <Scatter data={points} fill="#64748B" fillOpacity={0.65} />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card className="p-3.5">
          <h4 className="text-[12.5px] font-semibold mb-2">Residual Distribution</h4>
          <div className="h-[190px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={residualHist}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                <XAxis dataKey="range" tick={{ fontSize: 10 }} />
                <YAxis tick={{ fontSize: 10 }} width={28} />
                <Tooltip contentStyle={{ fontSize: 11 }} />
                <Bar dataKey="count" fill="#475569" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card className="p-3.5">
          <h4 className="text-[12.5px] font-semibold mb-2">Learning Curve (Train vs Validation R²)</h4>
          <div className="h-[190px]">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={learningCurve}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                <XAxis dataKey="size" tick={{ fontSize: 10 }} />
                <YAxis domain={[-0.2, 0.9]} tick={{ fontSize: 10 }} width={32} />
                <Tooltip contentStyle={{ fontSize: 11 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line type="monotone" dataKey="train" name="Training R²" stroke="#2563EB" strokeWidth={2} dot={{ r: 3 }} />
                <Line type="monotone" dataKey="val" name="Validation R²" stroke="#D97706" strokeWidth={2} dot={{ r: 3 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>
    </div>
  );
}

export function HealthInspectTab({ model }: { model: ModelCandidateResult }) {
  const {
    healthGapThreshold,
    healthLowScoreThreshold,
    setHealthThresholds,
    setModelInspectTab,
    treeMaxDepth,
    treeMinSamplesLeaf,
    regL2Lambda,
    treeSubsample,
    regPreset,
    applyRegularizationPreset,
    setRegularization,
    backendConnected,
    executeRealTraining,
  } = useAutoMLStore();

  const barData = [
    { label: `Training R²`, value: Math.max(0, model.trainR2), raw: model.trainR2, color: '#2563EB' },
    { label: `Validation R²`, value: Math.max(0, model.evalR2), raw: model.evalR2, color: model.evalR2 >= 0.25 ? '#16A34A' : '#D97706' },
    { label: `Generalization Gap`, value: Math.max(0, model.generalizationGap), raw: model.generalizationGap, color: model.generalizationGap > healthGapThreshold ? '#DC2626' : '#16A34A' },
  ];

  const foldData = model.foldScores.map((s, i) => ({ fold: `Fold ${i + 1}`, score: s }));
  const isOverfit = model.generalizationGap > healthGapThreshold && !model.isBaseline;
  const isWeak = model.evalR2 < healthLowScoreThreshold && !model.isBaseline;

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* Horizontal Comparison Bars matching prompt's exact showcase */}
        <Card className="lg:col-span-7 p-4 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h4 className="text-[13.5px] font-semibold text-[#0F172A]">Model Health Diagnosis</h4>
              <p className="text-[11.5px] text-[#64748B]">Configurable heuristic rules — not universal mathematical thresholds.</p>
            </div>
            <Badge
              tone={
                model.health === 'Healthy Generalization'
                  ? 'green'
                  : model.health === 'Below Baseline'
                    ? 'red'
                    : 'amber'
              }
            >
              {model.health}
            </Badge>
          </div>

          <div className="space-y-3 pt-1">
            {barData.map((item) => (
              <div key={item.label}>
                <div className="flex items-center justify-between text-[12.5px] mb-1">
                  <span className="font-medium text-slate-700">{item.label}</span>
                  <span className="font-mono font-bold tabular-nums text-[#0F172A]">
                    {item.raw.toFixed(2)}
                  </span>
                </div>
                <div className="h-6 w-full bg-slate-100 rounded-[6px] overflow-hidden border border-slate-200/60">
                  <div
                    className="h-full transition-all duration-300 rounded-[5px]"
                    style={{
                      width: `${Math.min(100, Math.max(2, item.value * 100))}%`,
                      backgroundColor: item.color,
                    }}
                  />
                </div>
              </div>
            ))}
          </div>

          <InfoBanner tone={isOverfit && isWeak ? 'red' : isOverfit ? 'amber' : isWeak ? 'amber' : 'green'}>
            <div className="flex items-start gap-2">
              <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
              <div>
                <strong>Diagnosis:</strong> {model.healthExplanation}
                {isOverfit && isWeak && (
                  <div className="mt-1 text-[11.5px]">
                    Both <strong>high-bias (weak predictive signal)</strong> and <strong>high-variance (overfitting gap)</strong> indicators are present. Avoid forcing into only one bucket.
                  </div>
                )}
              </div>
            </div>
          </InfoBanner>

          <div className="flex flex-wrap gap-2">
            <Button variant="primary" size="xs" onClick={() => setModelInspectTab('improvement')}>
              Open Corrective Improvement Plan
            </Button>
            <Button variant="secondary" size="xs" onClick={() => setModelInspectTab('diagnostics')}>
              Run Bias–Variance Check
            </Button>
          </div>

          {/* Inline Regularization Quick-Tune */}
          <div className="border border-blue-200 bg-blue-50/40 rounded-[8px] p-3 space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-[12px] font-semibold text-blue-900">Quick-Tune Regularization & Retrain</span>
              <div className="flex gap-1">
                {(['none', 'moderate', 'strong'] as const).map((p) => (
                  <button
                    key={p}
                    type="button"
                    onClick={() => applyRegularizationPreset(p)}
                    className={cn(
                      'px-2 py-0.5 rounded text-[10.5px] font-medium capitalize border',
                      regPreset === p ? 'bg-[#2563EB] text-white border-[#2563EB]' : 'bg-white text-slate-600 border-slate-200'
                    )}
                  >
                    {p}
                  </button>
                ))}
              </div>
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-[11px]">
              <div>
                <div className="flex justify-between"><span>Depth</span><strong className="font-mono">{treeMaxDepth}</strong></div>
                <input type="range" min={2} max={14} value={treeMaxDepth} onChange={(e) => setRegularization({ treeMaxDepth: Number(e.target.value) })} className="w-full" />
              </div>
              <div>
                <div className="flex justify-between"><span>Min Leaf</span><strong className="font-mono">{treeMinSamplesLeaf}</strong></div>
                <input type="range" min={1} max={18} value={treeMinSamplesLeaf} onChange={(e) => setRegularization({ treeMinSamplesLeaf: Number(e.target.value) })} className="w-full" />
              </div>
              <div>
                <div className="flex justify-between"><span>L2 (λ)</span><strong className="font-mono">{regL2Lambda.toFixed(1)}</strong></div>
                <input type="range" min={0.1} max={20} step={0.1} value={regL2Lambda} onChange={(e) => setRegularization({ regL2Lambda: Number(e.target.value) })} className="w-full" />
              </div>
              <div>
                <div className="flex justify-between"><span>Subsample</span><strong className="font-mono">{treeSubsample.toFixed(2)}</strong></div>
                <input type="range" min={0.5} max={1} step={0.05} value={treeSubsample} onChange={(e) => setRegularization({ treeSubsample: Number(e.target.value) })} className="w-full" />
              </div>
            </div>
            <Button
              variant="primary"
              size="xs"
              disabled={!backendConnected}
              onClick={() => executeRealTraining(`Regularized (${regPreset}) Run`)}
            >
              <RefreshCw className="w-3 h-3" /> Retrain Live (Backend + MLflow)
            </Button>
          </div>
        </Card>

        {/* Threshold Controls + Fold Stability */}
        <Card className="lg:col-span-5 p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h4 className="text-[13px] font-semibold">Heuristic Review Thresholds</h4>
            <span title="Thresholds are configurable review heuristics, not universal rules." className="text-slate-400 cursor-help">
              <Info className="w-3.5 h-3.5" />
            </span>
          </div>
          <div className="space-y-2.5 text-[12px]">
            <div>
              <div className="flex justify-between mb-1">
                <span className="text-slate-600">Overfitting Gap Tolerance</span>
                <span className="font-mono font-bold text-[#DC2626]">{healthGapThreshold.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.05}
                max={0.45}
                step={0.01}
                value={healthGapThreshold}
                onChange={(e) => setHealthThresholds(Number(e.target.value), healthLowScoreThreshold)}
                className="w-full"
              />
            </div>
            <div>
              <div className="flex justify-between mb-1">
                <span className="text-slate-600">Underfitting / Low R² Review</span>
                <span className="font-mono font-bold text-[#D97706]">{healthLowScoreThreshold.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.05}
                max={0.7}
                step={0.01}
                value={healthLowScoreThreshold}
                onChange={(e) => setHealthThresholds(healthGapThreshold, Number(e.target.value))}
                className="w-full"
              />
            </div>
          </div>

          <div className="pt-2 border-t border-slate-100">
            <div className="flex justify-between text-[12px] mb-1.5">
              <span className="font-semibold">Cross-Validation Fold Stability</span>
              <span className="font-mono text-slate-600">μ {model.cvMean.toFixed(3)} ± {model.cvStd.toFixed(3)}</span>
            </div>
            <div className="h-[145px]">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={foldData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                  <XAxis dataKey="fold" tick={{ fontSize: 10 }} />
                  <YAxis tick={{ fontSize: 10 }} width={32} />
                  <Tooltip contentStyle={{ fontSize: 11 }} />
                  <Bar dataKey="score" radius={[4, 4, 0, 0]}>
                    {foldData.map((f, i) => (
                      <Cell key={i} fill={f.score < 0 ? '#DC2626' : '#2563EB'} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </Card>
      </div>
    </div>
  );
}

export function ExplainabilityInspectTab({ model }: { model: ModelCandidateResult }) {
  const { setColumnRole } = useAutoMLStore();
  const [method, setMethod] = useState<'permutation' | 'native' | 'coefficients' | 'shap'>('permutation');
  const [search, setSearch] = useState('');
  const [rowIdx, setRowIdx] = useState(0);

  const report = model.explainability;
  const activeMethodObj = report?.methods?.[method];
  const isUnavailable = report
    ? activeMethodObj?.status !== 'available'
    : model.featureImportances.every((f) => {
        const v = method === 'permutation' ? f.permutation : method === 'native' ? f.native : method === 'coefficients' ? f.coefficient : f.shap;
        return v === null || v === undefined;
      });
  const unavailableReason =
    activeMethodObj?.reason ||
    (method === 'shap'
      ? 'Genuine SHAP values are not available for this run (requires shap library & supported explainer).'
      : method === 'native'
        ? `${model.name} does not expose native feature_importances_.`
        : method === 'coefficients'
          ? `${model.name} does not expose linear coefficients (coef_).`
          : 'No validation permutation importance available for this model.');

  const features = model.featureImportances
    .filter((f) => f.feature.toLowerCase().includes(search.toLowerCase()))
    .map((f) => {
      const raw =
        method === 'permutation'
          ? f.permutation
          : method === 'native'
            ? f.native
            : method === 'coefficients'
              ? (f.coefficient != null ? Math.abs(f.coefficient) : null)
              : f.shap;
      return {
        ...f,
        signedVal: method === 'coefficients' ? (f.coefficient ?? 0) : (raw ?? 0),
        val: raw ?? 0,
        available: raw !== null && raw !== undefined,
      };
    })
    .filter((f) => f.available)
    .sort((a, b) => b.val - a.val);

  const localSamples = report?.methods?.shap?.status === 'available' ? (report.methods.shap.local_samples || []) : [];
  const activeLocal = localSamples[Math.min(rowIdx, Math.max(0, localSamples.length - 1))];

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <select
            value={method}
            onChange={(e) => setMethod(e.target.value as typeof method)}
            className="px-2.5 py-1.5 border rounded-[7px] text-[12px] bg-white font-medium"
          >
            <option value="permutation">Permutation Importance (Validation)</option>
            <option value="native">Native (feature_importances_)</option>
            <option value="coefficients">Linear Coefficients (|coef_|)</option>
            <option value="shap">SHAP Mean |value|</option>
          </select>
          <input
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search feature..."
            className="px-2.5 py-1.5 border rounded-[7px] text-[12px] w-[160px]"
          />
        </div>
        <div className="flex items-center gap-1.5">
          <Badge tone={isUnavailable ? 'amber' : 'blue'}>
            {isUnavailable ? 'Unavailable' : `${method.toUpperCase()} · Validation`}
          </Badge>
          {report?.methods?.shap?.explainer && method === 'shap' && (
            <Badge tone="green">{report.methods.shap.explainer}</Badge>
          )}
        </div>
      </div>

      {model.featureImportances.length === 0 ? (
        <Card className="p-6 text-center text-[12.5px] text-slate-500">
          No feature importances available for baseline estimator.
        </Card>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          <Card className="lg:col-span-7 p-3.5">
            <h4 className="text-[13px] font-semibold mb-2">
              Feature Importance ({model.name}) — {method === 'coefficients' ? 'Linear |coef_|' : method === 'native' ? 'Native Attribute' : method === 'shap' ? 'Global SHAP' : 'Validation Permutation'}
            </h4>
            {isUnavailable || features.length === 0 ? (
              <InfoBanner tone="amber" className="my-4">
                <strong>Method Unavailable:</strong> {unavailableReason} ProvAI never substitutes permutation importance for native, coefficient, or SHAP values.
              </InfoBanner>
            ) : (
              <>
                <div className="h-[240px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={features} layout="vertical" margin={{ left: 16, right: 16 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                      <XAxis type="number" tick={{ fontSize: 10 }} />
                      <YAxis type="category" dataKey="feature" tick={{ fontSize: 11, fontFamily: 'monospace' }} width={118} />
                      <Tooltip
                        formatter={(v: unknown, _n: unknown, item: { payload?: { signedVal?: number } }) => [
                          method === 'coefficients'
                            ? `${Number(item?.payload?.signedVal ?? v).toFixed(4)} (signed)`
                            : Number(v).toFixed(4),
                          method,
                        ]}
                        contentStyle={{ fontSize: 11 }}
                      />
                      <Bar dataKey="val" fill="#2563EB" radius={[0, 4, 4, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <div className="flex flex-wrap gap-1.5 mt-2">
                  {features.map((f) => (
                    <button
                      key={f.feature}
                      type="button"
                      onClick={() => setColumnRole(f.feature, 'Excluded')}
                      className="text-[10.5px] px-2 py-0.5 rounded border border-slate-200 bg-slate-50 hover:border-red-300 hover:text-red-700 font-mono"
                      title="Click to exclude this feature for next training run"
                    >
                      {f.feature} {method === 'permutation' && f.permutationStd != null ? `(±${f.permutationStd.toFixed(3)})` : ''} ×
                    </button>
                  ))}
                </div>
              </>
            )}
          </Card>

          <Card className="lg:col-span-5 p-3.5 space-y-3">
            <div className="flex items-center justify-between">
              <h4 className="text-[13px] font-semibold flex items-center gap-1.5">
                <UserCheck className="w-4 h-4 text-[#2563EB]" /> Local Validation Explanation
              </h4>
              {localSamples.length > 0 && (
                <select
                  value={rowIdx}
                  onChange={(e) => setRowIdx(Number(e.target.value))}
                  className="px-2 py-1 border rounded text-[11px] font-mono bg-white"
                >
                  {localSamples.map((s, i) => (
                    <option key={i} value={i}>Val Row #{s.sample_index + 1}</option>
                  ))}
                </select>
              )}
            </div>

            {activeLocal ? (
              <>
                <div className="grid grid-cols-2 gap-2 text-center">
                  <div className="bg-slate-50 border rounded-[7px] p-2">
                    <div className="text-[10px] text-slate-500">SHAP Base Value</div>
                    <div className="font-mono font-bold text-[14px]">{activeLocal.base_value.toFixed(3)}</div>
                  </div>
                  <div className="bg-blue-50 border border-blue-200 rounded-[7px] p-2">
                    <div className="text-[10px] text-blue-700">Model Prediction</div>
                    <div className="font-mono font-bold text-[14px] text-blue-700">
                      {typeof activeLocal.prediction === 'number' ? activeLocal.prediction.toFixed(3) : activeLocal.prediction}
                    </div>
                  </div>
                </div>
                <div className="space-y-1.5 text-[11.5px] border-t border-slate-100 pt-2 max-h-[210px] overflow-y-auto">
                  {activeLocal.contributions.map((c) => (
                    <div key={c.feature} className="flex items-center justify-between font-mono gap-2">
                      <span className="text-slate-600 truncate">{c.feature}</span>
                      <span className={c.contribution >= 0 ? 'text-emerald-700 font-semibold' : 'text-red-700 font-semibold'}>
                        {c.contribution >= 0 ? '+' : ''}{c.contribution.toFixed(4)}
                      </span>
                    </div>
                  ))}
                </div>
              </>
            ) : (
              <InfoBanner tone="amber">
                <strong>Local SHAP Unavailable:</strong> {report?.methods?.shap?.reason || 'Re-run training in an environment with SHAP enabled to compute genuine per-sample contributions.'}
              </InfoBanner>
            )}
            <p className="text-[10.5px] text-slate-500">
              All explanations use the validation partition only — the final holdout dataset is never accessed during model development.
            </p>
          </Card>
        </div>
      )}
    </div>
  );
}

export function DiagnosticsInspectTab({ model }: { model: ModelCandidateResult }) {
  const { biasVarianceIterations, setBiasVarianceIterations, backendConnected, executeRealTraining, isTraining } = useAutoMLStore();

  const retrainSpread = (model.retrainSpread || []).map((item) => ({
    iter: item.iter,
    valR2: item.valR2,
    variance: model.varianceProxy,
  }));

  const rerunBV = () => {
    if (backendConnected) {
      executeRealTraining(`Bias-Variance Re-analysis (${biasVarianceIterations} retrains)`);
    }
  };

  return (
    <div className="space-y-4">
      <Card className="p-3.5 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <div className="text-[12.5px] font-semibold">Statistical Bias–Variance Diagnostics</div>
          <Badge tone="slate">Not demographic / fairness bias</Badge>
        </div>
        <div className="flex items-center gap-2 text-[12px]">
          <span className="text-slate-600">Retraining iterations:</span>
          <input
            type="number"
            min={4}
            max={25}
            value={biasVarianceIterations}
            onChange={(e) => setBiasVarianceIterations(Number(e.target.value))}
            className="w-14 px-2 py-1 border rounded-[6px] font-mono text-center"
          />
          <Button variant="secondary" size="xs" disabled={!backendConnected || isTraining} onClick={rerunBV}>
            <RefreshCw className={cn('w-3 h-3', isTraining && 'animate-spin')} /> Run Analysis
          </Button>
        </div>
      </Card>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-2.5">
        <MetricTile
          label="Squared Bias Proxy"
          value={formatNumber(model.biasProxy, 1)}
          sub="Includes irreducible noise"
          tone="warning"
        />
        <MetricTile
          label="Empirical Variance"
          value={formatNumber(model.varianceProxy, 1)}
          sub={`Across ${biasVarianceIterations} retrains`}
          tone={model.varianceProxy > 30 ? 'error' : 'default'}
        />
        <MetricTile
          label="Prediction Correlation (r)"
          value={`r = ${model.predictionCorr.toFixed(2)}`}
          sub="Not equal to R² or accuracy"
          tone="accent"
        />
        <MetricTile
          label="CV Stability (Std)"
          value={`±${model.cvStd.toFixed(3)}`}
          sub="5-fold dispersion"
        />
      </div>

      <InfoBanner tone="blue">
        <strong>Statistical Caution:</strong> Observed-target squared bias proxies can include irreducible noise. ProvAI deliberately does <strong>not</strong> force bias, variance, and explained variance to sum to 100%, and reminds users that Pearson prediction correlation (<strong>r = {model.predictionCorr.toFixed(2)}</strong>) does not measure calibration or R².
      </InfoBanner>

      <Card className="p-3.5">
        <h4 className="text-[13px] font-semibold mb-2">
          Validation R² Spread Across {biasVarianceIterations} Resampled Retrains ({model.name})
        </h4>
        <div className="h-[220px]">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={retrainSpread}>
              <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
              <XAxis dataKey="iter" tick={{ fontSize: 11 }} />
              <YAxis tick={{ fontSize: 10 }} width={38} />
              <Tooltip contentStyle={{ fontSize: 11 }} />
              <ReferenceLine y={model.cvMean} stroke="#2563EB" strokeDasharray="4 4" label={{ value: 'Mean', fontSize: 10 }} />
              <Line type="monotone" dataKey="valR2" name="Validation R²" stroke="#0F172A" strokeWidth={2} dot={{ r: 4, fill: '#2563EB' }} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </Card>
    </div>
  );
}

export function ImprovementInspectTab({ onRetrain }: { onRetrain: () => void }) {
  const {
    recommendations,
    actOnRecommendation,
    backendConnected,
    isTraining,
    executeRealTraining,
  } = useAutoMLStore();
  const modelRecs = recommendations.filter((r) => r.stage === 7);

  const handleApplyAndRetrain = async () => {
    await executeRealTraining('Improved Retrain (Backend + MLflow)');
    onRetrain();
  };

  return (
    <div className="space-y-3">
      <Card className="p-3.5 bg-blue-50/40 border-blue-200 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h4 className="text-[13px] font-semibold text-blue-900">Intelligent Model Improvement & Retraining</h4>
          <p className="text-[11.5px] text-slate-600">
            Accepting recommendations updates your proposed config diff. Retraining creates a <strong>new MLflow run</strong> and never overwrites Run #1.
          </p>
        </div>
        <Button variant="primary" size="sm" disabled={isTraining} onClick={handleApplyAndRetrain}>
          <RefreshCw className={cn('w-3.5 h-3.5', isTraining && 'animate-spin')} />{' '}
          {isTraining ? 'Running real training...' : backendConnected ? 'Retrain Live (Real + MLflow)' : 'Retrain Suite as New Run'}
        </Button>
      </Card>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
        {modelRecs.map((rec) => (
          <RecommendationCard key={rec.id} rec={rec} onAction={actOnRecommendation} />
        ))}
      </div>
    </div>
  );
}

export function RunDetailsInspectTab({ model }: { model: ModelCandidateResult }) {
  const { datasetVersion, splitStrategy, cvFolds, randomSeed } = useAutoMLStore();
  const trials = (model as ModelCandidateResult & { optunaTrials?: Array<{ number: number; params: Record<string, unknown>; score: number; metric?: string }> }).optunaTrials || [];
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <Card className="p-4 space-y-2 text-[12px]">
          <h4 className="text-[13px] font-semibold mb-2">MLflow Tracking Metadata</h4>
          {[
            ['Experiment ID', model.experimentId || '—'],
            ['Run ID', model.runId || '—'],
            ['Algorithm', model.name],
            ['Dataset Version', datasetVersion],
            ['Validation Strategy', `${splitStrategy} (${cvFolds} folds)`],
            ['Random Seed', String(randomSeed)],
            ['Training Duration', `${model.durationMs} ms`],
            ['Artifact Size', `${model.modelSizeKb} KB`],
            ['Measured Latency', `${model.latencyMs} ms`],
          ].map(([k, v]) => (
            <div key={k} className="flex justify-between border-b last:border-b-0 border-slate-100 py-1.5">
              <span className="text-[#64748B]">{k}</span>
              <span className="font-mono font-medium text-[#0F172A]">{v}</span>
            </div>
          ))}
        </Card>

        <Card className="p-4 space-y-3">
          <h4 className="text-[13px] font-semibold">Logged Hyperparameters</h4>
          <pre className="bg-slate-950 text-blue-100 p-3 rounded-[8px] font-mono text-[11.5px] overflow-x-auto">
            {JSON.stringify(model.hyperparameters, null, 2)}
          </pre>
        </Card>
      </div>
      {trials.length > 0 && (
        <Card className="overflow-hidden">
          <div className="px-4 py-2.5 border-b border-[#E2E8F0] flex items-center justify-between">
            <h4 className="text-[13px] font-semibold">Optuna Optimization Trials ({trials.length})</h4>
            <Badge tone="green">Measured on training CV folds only</Badge>
          </div>
          <div className="max-h-[220px] overflow-y-auto">
            <table className="w-full text-left border-collapse text-[11.5px]">
              <thead>
                <tr className="bg-slate-50 border-b text-[10px] uppercase text-slate-500 font-semibold sticky top-0">
                  <th className="px-3 py-1.5">Trial</th>
                  <th className="px-3 py-1.5">Metric</th>
                  <th className="px-3 py-1.5 text-right">Score</th>
                  <th className="px-3 py-1.5">Parameters</th>
                </tr>
              </thead>
              <tbody>
                {trials.map((t) => (
                  <tr key={t.number} className="border-b last:border-b-0 border-slate-100">
                    <td className="px-3 py-1.5 font-mono">#{t.number}</td>
                    <td className="px-3 py-1.5 font-mono text-slate-600">{t.metric || 'objective'}</td>
                    <td className="px-3 py-1.5 text-right font-mono font-semibold text-[#2563EB]">{Number(t.score).toFixed(4)}</td>
                    <td className="px-3 py-1.5 font-mono text-[10.5px] text-slate-600">{JSON.stringify(t.params)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </div>
  );
}
