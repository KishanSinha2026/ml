import { useNavigate } from 'react-router-dom';
import { CheckCircle2, ExternalLink, Rocket, Activity } from 'lucide-react';
import { Badge, Button, InfoBanner } from '../../components/ui/primitives';
import { MLFLOW_UI_BASE } from '../../services/apiClient';
import { useAutoMLStore } from '../../stores/useAutoMLStore';

export function ReviewStepV2() {
  const navigate = useNavigate();
  const {
    modelName,
    selectedTable,
    datasetVersion,
    datasetRows,
    mlCategory,
    targetColumn,
    excludedColumns,
    globalPrep,
    featureEng,
    leaderboardModels,
    championModelId,
    finalTestEvaluated,
    finalTestMetrics,
    experimentRuns,
    registeredModels,
  } = useAutoMLStore();

  const champion = leaderboardModels.find((m) => m.id === championModelId) || leaderboardModels[0];
  const latestRun = experimentRuns[0];
  const activeFeatures = Object.keys(datasetRows[0] || {}).filter(
    (k) => k !== targetColumn && !excludedColumns.includes(k)
  );

  const enabledFe = [
    featureEng.numericalTransformsEnabled && `Numerical: ${featureEng.numericalTransformsMethod}`,
    featureEng.featureInteractionsEnabled && `Interactions: ${featureEng.featureInteractionsMethod}`,
    featureEng.dateExtractionEnabled && `Date: ${featureEng.dateExtractionMethod}`,
    featureEng.featureSelectionEnabled && `Selection: ${featureEng.featureSelectionMethod}`,
    featureEng.domainDerivedEnabled && `Domain: ${featureEng.domainDerivedMethod}`,
  ].filter(Boolean) as string[];

  return (
    <div className="space-y-4">
      <div className="bg-white border border-[#E2E8F0] rounded-[12px] p-6 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-[16px] font-semibold text-[#0F172A]">Step 9 · Experiment review &amp; handoff</h2>
            <p className="text-[12.5px] text-[#64748B] mt-0.5">
              Complete lineage snapshot from uploaded CSV to registered model.
            </p>
          </div>
          {champion ? (
            <Badge tone="green">
              <CheckCircle2 className="w-3 h-3" /> Ready for deployment
            </Badge>
          ) : (
            <Badge tone="amber">Awaiting training run</Badge>
          )}
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-[12.5px]">
          <div className="rounded-[10px] border border-[#E2E8F0] p-4 space-y-2">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">Dataset &amp; Features</div>
            <div className="flex justify-between"><span className="text-[#64748B]">Experiment</span><span className="font-semibold text-[#0F172A]">{modelName}</span></div>
            <div className="flex justify-between"><span className="text-[#64748B]">CSV Source</span><span className="font-mono">{selectedTable} ({datasetVersion})</span></div>
            <div className="flex justify-between"><span className="text-[#64748B]">Rows × Columns</span><span className="font-mono">{datasetRows.length} × {Object.keys(datasetRows[0] || {}).length}</span></div>
            <div className="flex justify-between"><span className="text-[#64748B]">Problem Type</span><span className="capitalize">{mlCategory}</span></div>
            <div className="flex justify-between"><span className="text-[#64748B]">Target (Y)</span><span className="font-mono font-semibold text-[#2563EB]">{targetColumn || 'Not set'}</span></div>
            <div className="flex justify-between"><span className="text-[#64748B]">Input Features (X)</span><span className="font-mono">{activeFeatures.length} selected</span></div>
          </div>

          <div className="rounded-[10px] border border-[#E2E8F0] p-4 space-y-2">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">Preprocessing &amp; Feature Engineering</div>
            <div className="flex justify-between"><span className="text-[#64748B]">Numeric Imputation</span><span className="capitalize">{globalPrep.numericImputation}</span></div>
            <div className="flex justify-between"><span className="text-[#64748B]">Categorical Imputation</span><span className="capitalize">{globalPrep.categoricalImputation}</span></div>
            <div className="flex justify-between"><span className="text-[#64748B]">Encoding</span><span className="capitalize">{globalPrep.categoricalEncoding}</span></div>
            <div className="flex justify-between"><span className="text-[#64748B]">Scaling</span><span className="capitalize">{globalPrep.scaling}</span></div>
            <div className="flex justify-between"><span className="text-[#64748B]">Outliers</span><span className="capitalize">{globalPrep.outlierHandling}</span></div>
            <div className="pt-1 border-t border-slate-100">
              <div className="text-[#64748B] mb-1">Feature Engineering</div>
              {enabledFe.length === 0 ? (
                <span className="text-slate-400 text-[12px]">None enabled</span>
              ) : (
                <div className="flex flex-wrap gap-1">
                  {enabledFe.map((f) => <Badge key={f} tone="blue">{f}</Badge>)}
                </div>
              )}
            </div>
          </div>
        </div>

        {champion ? (
          <div className="rounded-[10px] border border-blue-200 bg-blue-50/40 p-4 flex flex-wrap items-center justify-between gap-4">
            <div className="space-y-1">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-[#2563EB]">
                {championModelId ? 'Selected Champion Model' : 'Leading Candidate Model'}
              </div>
              <div className="text-[15px] font-bold text-[#0F172A]">{champion.name}</div>
              <div className="text-[12px] text-[#475569] font-mono">
                Val R² {champion.r2.toFixed(3)} · RMSE {champion.rmse.toFixed(2)} · MAE {champion.mae.toFixed(2)} · Health: {champion.health}
              </div>
              {finalTestEvaluated && finalTestMetrics && (
                <div className="text-[12px] text-emerald-700 font-medium">
                  Locked holdout test:{' '}
                  {Object.entries(finalTestMetrics)
                    .filter(([k, v]) => typeof v === 'number' && Number.isFinite(v) && k !== 'n_rows')
                    .slice(0, 4)
                    .map(([k, v]) => `${k} ${Number(v).toFixed(3)}`)
                    .join(' · ') || 'Evaluated'}
                </div>
              )}
            </div>
            <div className="flex flex-wrap items-center gap-2">
              {latestRun && (
                <a
                  href={`${MLFLOW_UI_BASE}/#/experiments/${latestRun.experimentId}`}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-[7px] border border-[#E2E8F0] bg-white text-[12.5px] font-medium text-[#0F172A] hover:bg-slate-50"
                >
                  Open MLflow <ExternalLink className="w-3.5 h-3.5" />
                </a>
              )}
              <Button variant="primary" onClick={() => navigate('/deployments')}>
                <Rocket className="w-3.5 h-3.5" /> Deploy Endpoint
              </Button>
              <Button variant="secondary" onClick={() => navigate('/monitoring')}>
                <Activity className="w-3.5 h-3.5" /> Open Monitoring
              </Button>
            </div>
          </div>
        ) : (
          <InfoBanner tone="amber">
            No training run completed yet. Complete Step 6 (Training) and Step 7 (Evaluation) to inspect metrics and unlock deployment.
          </InfoBanner>
        )}

        <div className="text-[12px] text-[#64748B] flex flex-wrap gap-4 pt-1 border-t border-slate-100">
          <span>Tracked experiment runs: <strong className="text-[#0F172A]">{experimentRuns.length}</strong></span>
          <span>Registered MLflow models: <strong className="text-[#0F172A]">{registeredModels.length}</strong></span>
        </div>
      </div>
    </div>
  );
}
