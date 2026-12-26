import { Lock, Play, Cpu, Sparkles, Check, Shield, Shuffle } from 'lucide-react';
import { Badge, Button, Card, InfoBanner } from '../../components/ui/primitives';
import { ALGORITHM_CATALOG } from '../../services/mockCatalog';
import { useAutoMLStore } from '../../stores/useAutoMLStore';
import type { ComputeProfileId, SplitStrategy } from '../../types/automl';
import { cn } from '../../utils/cn';

const COMPUTE_PROFILES: Array<{ id: ComputeProfileId; label: string; cpus: string; ram: string; desc: string }> = [
  { id: 'small', label: 'Small CPU', cpus: '2 vCPU', ram: '4 GB RAM', desc: 'Quick baselines & small tables' },
  { id: 'medium', label: 'Medium CPU', cpus: '4 vCPU', ram: '8 GB RAM', desc: 'Recommended for 600–50k rows' },
  { id: 'large', label: 'Large CPU', cpus: '8 vCPU', ram: '32 GB RAM', desc: 'Heavy Optuna sweeps & ensembles' },
  { id: 'custom', label: 'Custom CPU', cpus: 'Configurable', ram: 'Configurable', desc: 'Specify exact worker quota' },
];

export function TrainingConfigStep({ onStartTraining }: { onStartTraining: () => void }) {
  const {
    mlCategory,
    trainingMode,
    selectedAlgorithms,
    algoParams,
    splitStrategy,
    trainPct,
    valPct,
    testPct,
    cvFolds,
    optunaEnabled,
    optunaTrials,
    optimizationMetric,
    randomSeed,
    earlyStopping,
    timeoutSec,
    computeProfile,
    customCpus,
    customMemoryGb,
    regPreset,
    regL1Alpha,
    regL2Lambda,
    elasticL1Ratio,
    treeMaxDepth,
    treeMinSamplesLeaf,
    treeSubsample,
    treeColsampleByTree,
    treeCcpAlpha,
    shuffleSplit,
    dataNoiseStd,
    dataSeed,
    setTrainingSettings,
    toggleAlgorithm,
    updateAlgoParam,
    setRegularization,
    applyRegularizationPreset,
    regenerateDataset,
  } = useAutoMLStore();

  const algorithms = ALGORITHM_CATALOG.filter((a) => a.category === mlCategory);
  const totalRows = 600;
  const trainRows = Math.round((totalRows * trainPct) / 100);
  const valRows = Math.round((totalRows * valPct) / 100);
  const testRows = totalRows - trainRows - valRows;
  const totalRuns = (selectedAlgorithms.length + 1) * (splitStrategy.includes('cv') || splitStrategy.includes('kfold') ? cvFolds : 1);

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-[16px] font-semibold text-[#0F172A]">Training Studio Configuration</h2>
          <p className="text-[12.5px] text-[#64748B]">
            Select algorithms, configure validation splits, keep the final test set locked, and set Optuna & CPU budgets.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <div className="inline-flex bg-slate-100 p-0.5 rounded-[7px] border border-[#E2E8F0]">
            {([
              { id: 'quick', label: 'Quick AutoML' },
              { id: 'guided', label: 'Guided AutoML' },
              { id: 'advanced', label: 'Advanced Training' },
            ] as const).map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => setTrainingSettings({ trainingMode: m.id })}
                className={cn(
                  'px-2.5 py-1 rounded-[5px] text-[11.5px] font-medium transition-colors',
                  trainingMode === m.id ? 'bg-white text-[#2563EB] shadow-subtle' : 'text-[#64748B]'
                )}
              >
                {m.label}
              </button>
            ))}
          </div>
          <Button variant="primary" onClick={onStartTraining}>
            <Play className="w-3.5 h-3.5" /> Start Training Run
          </Button>
        </div>
      </div>

      {/* Quick AutoML Banner */}
      {trainingMode === 'quick' && (
        <Card className="p-4 border-t-[3px] border-t-[#2563EB]">
          <div className="flex items-center gap-2 mb-3">
            <Sparkles className="w-4 h-4 text-[#2563EB]" />
            <h3 className="text-[13.5px] font-semibold">Quick AutoML Defaults</h3>
            <Badge tone="blue">MCP Recommended</Badge>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
            <div>
              <label className="block text-[11.5px] font-medium text-slate-700 mb-1">Optimization Objective</label>
              <select
                value={optimizationMetric}
                onChange={(e) => setTrainingSettings({ optimizationMetric: e.target.value as typeof optimizationMetric })}
                className="w-full px-2.5 py-1.5 border rounded-[7px] text-[12.5px] bg-white"
              >
                <option value="r2">Maximize Validation R²</option>
                <option value="rmse">Minimize RMSE</option>
                <option value="mae">Minimize MAE</option>
              </select>
            </div>
            <div>
              <label className="block text-[11.5px] font-medium text-slate-700 mb-1">Training Budget (Timeout)</label>
              <select
                value={timeoutSec}
                onChange={(e) => setTrainingSettings({ timeoutSec: Number(e.target.value) })}
                className="w-full px-2.5 py-1.5 border rounded-[7px] text-[12.5px] bg-white"
              >
                <option value={120}>Fast (2 min)</option>
                <option value={300}>Balanced (5 min)</option>
                <option value={900}>Thorough (15 min)</option>
              </select>
            </div>
            <div>
              <label className="block text-[11.5px] font-medium text-slate-700 mb-1">Candidate Set</label>
              <div className="text-[12px] text-slate-700 bg-slate-50 border rounded-[7px] px-2.5 py-1.5">
                {selectedAlgorithms.length} algorithms + automatic Mean Baseline
              </div>
            </div>
          </div>
        </Card>
      )}

      {/* Algorithm Selection Grid */}
      <div className="space-y-2.5">
        <div className="flex items-center justify-between">
          <h3 className="text-[13.5px] font-semibold text-[#0F172A]">
            Candidate Algorithms ({mlCategory.replace('_', ' ')}) · {selectedAlgorithms.length} selected + Mean Baseline
          </h3>
          <Badge tone="green">Automatic Baseline Included</Badge>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-3">
          {algorithms.map((algo) => {
            const selected = selectedAlgorithms.includes(algo.id);
            const params = algoParams[algo.id] || algo.defaultParams;
            return (
              <Card
                key={algo.id}
                onClick={() => toggleAlgorithm(algo.id)}
                className={cn(
                  'p-3.5 cursor-pointer transition-all relative',
                  selected ? 'border-[#2563EB] ring-2 ring-blue-500/10 bg-white' : 'hover:border-slate-300 bg-slate-50/40'
                )}
              >
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <div className="flex items-center gap-1.5 flex-wrap">
                      <span className="text-[13px] font-semibold text-[#0F172A]">{algo.name}</span>
                      {algo.recommended && <Badge tone="blue">Recommended</Badge>}
                    </div>
                    <p className="text-[11.5px] text-[#64748B] mt-1">{algo.description}</p>
                  </div>
                  <span
                    className={cn(
                      'w-5 h-5 rounded-[5px] border flex items-center justify-center shrink-0 mt-0.5',
                      selected ? 'bg-[#2563EB] border-[#2563EB] text-white' : 'bg-white border-slate-300'
                    )}
                  >
                    {selected && <Check className="w-3.5 h-3.5" />}
                  </span>
                </div>

                <div className="flex items-center gap-1.5 flex-wrap mt-2.5 text-[10.5px]">
                  <Badge tone="slate">Complexity: {algo.complexity}</Badge>
                  <Badge tone={algo.explainability === 'High' ? 'green' : algo.explainability === 'Medium' ? 'amber' : 'red'}>
                    Explainability: {algo.explainability}
                  </Badge>
                  {algo.needsScaling && <Badge tone="purple">Scaled</Badge>}
                </div>

                <div className="mt-2 pt-2 border-t border-slate-100 text-[11px] space-y-1">
                  <div><strong className="text-emerald-700">Strength:</strong> {algo.strengths[0]}</div>
                  <div><strong className="text-amber-800">Limit:</strong> {algo.limitations[0]}</div>
                  <div className="text-slate-500 italic">{algo.recommendationReason}</div>
                </div>

                {/* Inline Hyperparameter Overrides in Advanced Mode */}
                {trainingMode === 'advanced' && selected && (
                  <div
                    className="mt-2.5 pt-2 border-t border-blue-100 grid grid-cols-2 gap-2"
                    onClick={(e) => e.stopPropagation()}
                  >
                    {Object.entries(params).map(([k, v]) => (
                      <div key={k}>
                        <label className="block text-[10px] font-mono text-slate-500">{k}</label>
                        <input
                          value={String(v)}
                          onChange={(e) => {
                            const raw = e.target.value;
                            const num = Number(raw);
                            updateAlgoParam(algo.id, k, raw !== '' && !Number.isNaN(num) ? num : raw);
                          }}
                          className="w-full px-1.5 py-1 border rounded text-[11px] font-mono bg-white"
                        />
                      </div>
                    ))}
                  </div>
                )}
              </Card>
            );
          })}
        </div>
      </div>

      {/* Data Split Visualization + Validation + Optuna */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        <Card className="xl:col-span-7 p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-[13.5px] font-semibold text-[#0F172A]">Data Split & Validation Strategy</h3>
            <Badge tone="amber">
              <Lock className="w-3 h-3" /> Holdout Test Set Locked
            </Badge>
          </div>

          {/* Visual proportional bar */}
          <div className="h-8 w-full rounded-[7px] overflow-hidden flex border border-[#E2E8F0] text-[11px] font-semibold text-white">
            <div className="bg-[#2563EB] flex items-center justify-center" style={{ width: `${trainPct}%` }}>
              Train {trainPct}% ({trainRows})
            </div>
            <div className="bg-[#64748B] flex items-center justify-center" style={{ width: `${valPct}%` }}>
              Val {valPct}% ({valRows})
            </div>
            <div className="bg-[#0F172A] flex items-center justify-center gap-1" style={{ width: `${testPct}%` }}>
              <Lock className="w-3 h-3" /> Test {testPct}% ({testRows})
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
            <div>
              <label className="block text-[11px] font-medium text-slate-600 mb-1">Strategy</label>
              <select
                value={splitStrategy}
                onChange={(e) => setTrainingSettings({ splitStrategy: e.target.value as SplitStrategy })}
                className="w-full px-2.5 py-1.5 border rounded-[7px] text-[12px] bg-white"
              >
                <option value="kfold">K-Fold Cross-Validation</option>
                <option value="stratified_kfold">Stratified K-Fold</option>
                <option value="group_kfold">Group K-Fold</option>
                <option value="timeseries_cv">Time-Series CV</option>
                <option value="random">Random Holdout Split</option>
                <option value="stratified">Stratified Holdout</option>
                <option value="group">Group-aware Split</option>
                <option value="time">Time-based Split</option>
              </select>
            </div>
            <div>
              <label className="block text-[11px] font-medium text-slate-600 mb-1">CV Folds</label>
              <input
                type="number"
                min={3}
                max={10}
                value={cvFolds}
                onChange={(e) => setTrainingSettings({ cvFolds: Number(e.target.value) })}
                className="w-full px-2.5 py-1.5 border rounded-[7px] text-[12px] font-mono"
              />
            </div>
            <div>
              <label className="block text-[11px] font-medium text-slate-600 mb-1">Random Seed</label>
              <input
                type="number"
                value={randomSeed}
                onChange={(e) => setTrainingSettings({ randomSeed: Number(e.target.value) })}
                className="w-full px-2.5 py-1.5 border rounded-[7px] text-[12px] font-mono"
              />
            </div>
          </div>

          <div className="grid grid-cols-3 gap-3 text-[11.5px]">
            <div>
              <span className="text-slate-500">Train %: <strong>{trainPct}%</strong></span>
              <input
                type="range"
                min={50}
                max={80}
                value={trainPct}
                onChange={(e) => {
                  const t = Number(e.target.value);
                  const rem = 100 - t;
                  setTrainingSettings({ trainPct: t, valPct: Math.floor(rem / 2), testPct: rem - Math.floor(rem / 2) });
                }}
                className="w-full"
              />
            </div>
            <div className="bg-slate-50 border rounded-[7px] p-2">
              <div className="text-slate-500 text-[10.5px]">Estimated Model Fits</div>
              <div className="font-mono font-bold text-[#0F172A] text-[14px]">{totalRuns} fits</div>
            </div>
            <div className="bg-slate-50 border rounded-[7px] p-2">
              <div className="text-slate-500 text-[10.5px]">Baseline Check</div>
              <div className="font-semibold text-emerald-700 text-[12px]">Mean Regressor</div>
            </div>
          </div>
          <InfoBanner tone="blue">
            The final test split ({testRows} rows) remains strictly locked until Champion Selection is approved.
          </InfoBanner>
        </Card>

        {/* Optuna & Compute Profiles */}
        <Card className="xl:col-span-5 p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-[13.5px] font-semibold text-[#0F172A]">Optuna Tuning & Compute</h3>
            <label className="inline-flex items-center gap-1.5 text-[12px] font-medium cursor-pointer">
              <input
                type="checkbox"
                checked={optunaEnabled}
                onChange={(e) => setTrainingSettings({ optunaEnabled: e.target.checked })}
              />
              Optuna Enabled
            </label>
          </div>

          <div className="grid grid-cols-2 gap-2.5 text-[12px]">
            <div>
              <label className="block text-[11px] text-slate-600 mb-1">Trials per model</label>
              <input
                type="number"
                disabled={!optunaEnabled}
                min={5}
                max={200}
                value={optunaTrials}
                onChange={(e) => setTrainingSettings({ optunaTrials: Number(e.target.value) })}
                className="w-full px-2 py-1.5 border rounded-[7px] font-mono disabled:opacity-50"
              />
            </div>
            <div>
              <label className="block text-[11px] text-slate-600 mb-1">Timeout (sec)</label>
              <input
                type="number"
                value={timeoutSec}
                onChange={(e) => setTrainingSettings({ timeoutSec: Number(e.target.value) })}
                className="w-full px-2 py-1.5 border rounded-[7px] font-mono"
              />
            </div>
          </div>

          <label className="inline-flex items-center gap-2 text-[12px] text-slate-700 cursor-pointer">
            <input
              type="checkbox"
              checked={earlyStopping}
              onChange={(e) => setTrainingSettings({ earlyStopping: e.target.checked })}
            />
            Enable early stopping & Optuna median pruning
          </label>

          <div className="pt-2 border-t border-slate-100">
            <div className="text-[11.5px] font-semibold text-slate-700 mb-2 flex items-center gap-1.5">
              <Cpu className="w-3.5 h-3.5 text-[#2563EB]" /> CPU Compute Profile
            </div>
            <div className="grid grid-cols-2 gap-2">
              {COMPUTE_PROFILES.map((cp) => {
                const active = computeProfile === cp.id;
                return (
                  <button
                    key={cp.id}
                    type="button"
                    onClick={() => setTrainingSettings({ computeProfile: cp.id })}
                    className={cn(
                      'p-2 rounded-[7px] border text-left transition-all',
                      active ? 'border-[#2563EB] bg-blue-50/50' : 'border-[#E2E8F0] hover:bg-slate-50'
                    )}
                  >
                    <div className="text-[12px] font-semibold text-[#0F172A]">{cp.label}</div>
                    <div className="text-[10.5px] font-mono text-[#2563EB]">{cp.cpus} · {cp.ram}</div>
                  </button>
                );
              })}
            </div>
            {computeProfile === 'custom' && (
              <div className="grid grid-cols-2 gap-2 mt-2">
                <input
                  type="number"
                  value={customCpus}
                  onChange={(e) => setTrainingSettings({ customCpus: Number(e.target.value) })}
                  className="px-2 py-1 border rounded text-[11.5px] font-mono"
                  placeholder="vCPUs"
                />
                <input
                  type="number"
                  value={customMemoryGb}
                  onChange={(e) => setTrainingSettings({ customMemoryGb: Number(e.target.value) })}
                  className="px-2 py-1 border rounded text-[11.5px] font-mono"
                  placeholder="RAM GB"
                />
              </div>
            )}
          </div>
        </Card>
      </div>

      {/* Regularization & Randomness Controls */}
      <Card className="p-4 space-y-4 border-t-[3px] border-t-[#2563EB]">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-[13.5px] font-semibold text-[#0F172A] flex items-center gap-2">
              <Shield className="w-4 h-4 text-[#2563EB]" /> Regularization & Stochastic Randomness
            </h3>
            <p className="text-[11.5px] text-[#64748B]">
              Control L1/L2 penalties, tree complexity pruning, row/column subsampling, and reproducible random seeds.
            </p>
          </div>
          <div className="flex items-center gap-1.5">
            {([
              { id: 'none', label: 'Unregularized (Overfit)' },
              { id: 'moderate', label: 'Moderate (Balanced)' },
              { id: 'strong', label: 'Strong (High Bias)' },
            ] as const).map((p) => (
              <button
                key={p.id}
                type="button"
                onClick={() => applyRegularizationPreset(p.id)}
                className={cn(
                  'px-2.5 py-1 rounded-[6px] text-[11.5px] font-medium border transition-colors',
                  regPreset === p.id
                    ? 'bg-[#2563EB] text-white border-[#2563EB]'
                    : 'bg-white text-slate-600 border-[#E2E8F0] hover:bg-slate-50'
                )}
              >
                {p.label}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4 text-[12px]">
          {/* Linear Regularization */}
          <div className="bg-slate-50/70 border border-[#E2E8F0] rounded-[8px] p-3 space-y-2.5">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
              Linear Penalties (Ridge / Lasso / XGB)
            </div>
            <div>
              <div className="flex justify-between mb-0.5">
                <span className="text-slate-700">L1 Penalty (<code>reg_alpha</code>)</span>
                <span className="font-mono font-bold text-[#2563EB]">{regL1Alpha.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0}
                max={5}
                step={0.1}
                value={regL1Alpha}
                onChange={(e) => setRegularization({ regL1Alpha: Number(e.target.value) })}
                className="w-full"
              />
            </div>
            <div>
              <div className="flex justify-between mb-0.5">
                <span className="text-slate-700">L2 Penalty (<code>alpha / lambda</code>)</span>
                <span className="font-mono font-bold text-[#2563EB]">{regL2Lambda.toFixed(1)}</span>
              </div>
              <input
                type="range"
                min={0.1}
                max={20}
                step={0.1}
                value={regL2Lambda}
                onChange={(e) => setRegularization({ regL2Lambda: Number(e.target.value) })}
                className="w-full"
              />
            </div>
            <div>
              <div className="flex justify-between mb-0.5">
                <span className="text-slate-700">ElasticNet L1 Ratio</span>
                <span className="font-mono font-bold text-[#2563EB]">{elasticL1Ratio.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={elasticL1Ratio}
                onChange={(e) => setRegularization({ elasticL1Ratio: Number(e.target.value) })}
                className="w-full"
              />
            </div>
          </div>

          {/* Tree Regularization */}
          <div className="bg-slate-50/70 border border-[#E2E8F0] rounded-[8px] p-3 space-y-2.5">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
              Tree Complexity & Pruning
            </div>
            <div>
              <div className="flex justify-between mb-0.5">
                <span className="text-slate-700">Max Depth</span>
                <span className="font-mono font-bold text-[#2563EB]">{treeMaxDepth}</span>
              </div>
              <input
                type="range"
                min={2}
                max={16}
                step={1}
                value={treeMaxDepth}
                onChange={(e) => setRegularization({ treeMaxDepth: Number(e.target.value) })}
                className="w-full"
              />
            </div>
            <div>
              <div className="flex justify-between mb-0.5">
                <span className="text-slate-700">Min Samples Leaf</span>
                <span className="font-mono font-bold text-[#2563EB]">{treeMinSamplesLeaf}</span>
              </div>
              <input
                type="range"
                min={1}
                max={20}
                step={1}
                value={treeMinSamplesLeaf}
                onChange={(e) => setRegularization({ treeMinSamplesLeaf: Number(e.target.value) })}
                className="w-full"
              />
            </div>
            <div>
              <div className="flex justify-between mb-0.5">
                <span className="text-slate-700">Cost-Complexity (<code>ccp_alpha</code>)</span>
                <span className="font-mono font-bold text-[#2563EB]">{treeCcpAlpha.toFixed(3)}</span>
              </div>
              <input
                type="range"
                min={0}
                max={0.1}
                step={0.005}
                value={treeCcpAlpha}
                onChange={(e) => setRegularization({ treeCcpAlpha: Number(e.target.value) })}
                className="w-full"
              />
            </div>
          </div>

          {/* Stochastic Randomness */}
          <div className="bg-slate-50/70 border border-[#E2E8F0] rounded-[8px] p-3 space-y-2.5">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
              Subsampling & Data Randomness
            </div>
            <div>
              <div className="flex justify-between mb-0.5">
                <span className="text-slate-700">Row Subsample Ratio</span>
                <span className="font-mono font-bold text-[#2563EB]">{treeSubsample.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.5}
                max={1.0}
                step={0.05}
                value={treeSubsample}
                onChange={(e) => setRegularization({ treeSubsample: Number(e.target.value) })}
                className="w-full"
              />
            </div>
            <div>
              <div className="flex justify-between mb-0.5">
                <span className="text-slate-700">Feature Colsample (<code>colsample</code>)</span>
                <span className="font-mono font-bold text-[#2563EB]">{treeColsampleByTree.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.5}
                max={1.0}
                step={0.05}
                value={treeColsampleByTree}
                onChange={(e) => setRegularization({ treeColsampleByTree: Number(e.target.value) })}
                className="w-full"
              />
            </div>
            <div className="flex items-center justify-between pt-1">
              <label className="inline-flex items-center gap-1.5 cursor-pointer text-[11.5px]">
                <input
                  type="checkbox"
                  checked={shuffleSplit}
                  onChange={(e) => setRegularization({ shuffleSplit: e.target.checked })}
                />
                Shuffle split before CV
              </label>
              <Button variant="secondary" size="xs" onClick={() => regenerateDataset(true)}>
                <Shuffle className="w-3 h-3" /> Re-seed Data
              </Button>
            </div>
            <div className="text-[10.5px] text-slate-500 font-mono">
              Active data: seed={dataSeed} · noise σ={dataNoiseStd.toFixed(1)}
            </div>
          </div>
        </div>
      </Card>
    </div>
  );
}
