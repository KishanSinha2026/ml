import { BarChart3, Grid3X3, SlidersHorizontal, Wand2, ArrowRight, Shuffle, Dices } from 'lucide-react';
import { Badge, Button, Card, TabsBar } from '../../components/ui/primitives';
import { PersistentRecommendationPanel } from '../../components/RecommendationPanel';
import { useAutoMLStore, type DataIntelligenceTab } from '../../stores/useAutoMLStore';
import { EdaTab } from './EdaTab';
import { CorrelationTab } from './CorrelationTab';
import { PreprocessingTab } from './PreprocessingTab';
import { FeatureEngineeringTab } from './FeatureEngineeringTab';
import { cn } from '../../utils/cn';

export function DataIntelligenceStep({ onContinue }: { onContinue: () => void }) {
  const {
    dataIntelTab,
    setDataIntelTab,
    prepMode,
    setPrepMode,
    recommendations,
    actOnRecommendation,
    dataSeed,
    dataNoiseStd,
    dataMissingRate,
    dataOutlierRate,
    shuffleRows,
    datasetVersion,
    setDataRandomness,
    regenerateDataset,
  } = useAutoMLStore();

  const prepRecs = recommendations.filter((r) => r.stage === 4);

  return (
    <div className="space-y-3">
      {/* Header + Auto/Manual/Hybrid Mode Switcher */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-[16px] font-semibold text-[#0F172A]">Data Intelligence & Preparation</h2>
          <p className="text-[12.5px] text-[#64748B]">
            Unified workspace for EDA, correlation & leakage diagnostics, preprocessing, and feature engineering.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <div className="inline-flex bg-slate-100 p-0.5 rounded-[7px] border border-[#E2E8F0]">
            {(['auto', 'hybrid', 'manual'] as const).map((m) => (
              <button
                key={m}
                type="button"
                onClick={() => setPrepMode(m)}
                className={cn(
                  'px-2.5 py-1 rounded-[5px] text-[11.5px] font-medium capitalize transition-colors',
                  prepMode === m ? 'bg-white text-[#2563EB] shadow-subtle' : 'text-[#64748B] hover:text-[#0F172A]'
                )}
              >
                {m} Mode
              </button>
            ))}
          </div>
          <Button variant="primary" onClick={onContinue}>
            Continue to Training Studio <ArrowRight className="w-3.5 h-3.5" />
          </Button>
        </div>
      </div>

      {/* Synthetic Data Randomness & Noise Control Bar */}
      <Card className="px-3.5 py-2.5 flex flex-wrap items-center gap-4 bg-white border-[#E2E8F0]">
        <div className="flex items-center gap-2 shrink-0">
          <Dices className="w-4 h-4 text-[#2563EB]" />
          <div>
            <div className="text-[12px] font-semibold text-[#0F172A] leading-tight">
              Synthetic Data Randomness
            </div>
            <div className="text-[10.5px] text-[#64748B]">
              Snapshot <span className="font-mono">{datasetVersion}</span> · Seed <span className="font-mono">{dataSeed}</span>
            </div>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-4 flex-1 min-w-[260px]">
          <div className="min-w-[125px] flex-1">
            <div className="flex justify-between text-[10.5px] mb-0.5">
              <span className="text-slate-600 font-medium">Target Noise (σ)</span>
              <span className="font-mono font-semibold text-[#2563EB]">{dataNoiseStd.toFixed(1)}</span>
            </div>
            <input
              type="range"
              min={1.0}
              max={18.0}
              step={0.5}
              value={dataNoiseStd}
              onChange={(e) => setDataRandomness({ dataNoiseStd: Number(e.target.value) })}
              className="w-full"
            />
          </div>

          <div className="min-w-[125px] flex-1">
            <div className="flex justify-between text-[10.5px] mb-0.5">
              <span className="text-slate-600 font-medium">Missingness</span>
              <span className="font-mono font-semibold text-amber-700">{(dataMissingRate * 100).toFixed(1)}%</span>
            </div>
            <input
              type="range"
              min={0}
              max={0.2}
              step={0.005}
              value={dataMissingRate}
              onChange={(e) => setDataRandomness({ dataMissingRate: Number(e.target.value) })}
              className="w-full"
            />
          </div>

          <div className="min-w-[125px] flex-1">
            <div className="flex justify-between text-[10.5px] mb-0.5">
              <span className="text-slate-600 font-medium">Outlier Rate</span>
              <span className="font-mono font-semibold text-red-600">{(dataOutlierRate * 100).toFixed(1)}%</span>
            </div>
            <input
              type="range"
              min={0}
              max={0.1}
              step={0.004}
              value={dataOutlierRate}
              onChange={(e) => setDataRandomness({ dataOutlierRate: Number(e.target.value) })}
              className="w-full"
            />
          </div>

          <label className="inline-flex items-center gap-1.5 text-[11.5px] font-medium text-slate-700 cursor-pointer shrink-0">
            <input
              type="checkbox"
              checked={shuffleRows}
              onChange={(e) => setDataRandomness({ shuffleRows: e.target.checked })}
            />
            Shuffle rows
          </label>
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          <Badge tone={shuffleRows ? 'green' : 'amber'}>
            {shuffleRows ? 'ID order broken' : 'Sequential ID'}
          </Badge>
          <Button variant="secondary" size="xs" onClick={() => regenerateDataset(true)}>
            <Shuffle className="w-3 h-3" /> New Seed
          </Button>
        </div>
      </Card>

      {/* Unified Internal Tabs */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 items-start">
        <div className="xl:col-span-9 space-y-3 min-w-0">
          <div className="bg-white border border-[#E2E8F0] rounded-[10px] px-2 pt-1">
            <TabsBar<DataIntelligenceTab>
              active={dataIntelTab}
              onChange={setDataIntelTab}
              tabs={[
                { id: 'eda', label: 'EDA & Data Profile', icon: <BarChart3 className="w-3.5 h-3.5" /> },
                { id: 'correlation', label: 'Correlation Analysis', icon: <Grid3X3 className="w-3.5 h-3.5" /> },
                { id: 'preprocessing', label: 'Data Preprocessing', icon: <SlidersHorizontal className="w-3.5 h-3.5" /> },
                { id: 'feature-engineering', label: 'Feature Engineering', icon: <Wand2 className="w-3.5 h-3.5" /> },
              ]}
            />
          </div>

          {dataIntelTab === 'eda' && <EdaTab />}
          {dataIntelTab === 'correlation' && <CorrelationTab />}
          {dataIntelTab === 'preprocessing' && <PreprocessingTab />}
          {dataIntelTab === 'feature-engineering' && <FeatureEngineeringTab />}
        </div>

        {/* Persistent Right AI Recommendation Panel */}
        <div className="xl:col-span-3 xl:sticky xl:top-[120px]">
          <PersistentRecommendationPanel
            title="Preparation AI Advisor"
            recommendations={prepRecs}
            onAction={actOnRecommendation}
            mcpNote={`Mode: ${prepMode.toUpperCase()}. Apply, modify, or reject recommendations before validation.`}
          />
        </div>
      </div>
    </div>
  );
}
