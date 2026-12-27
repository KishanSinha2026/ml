import { BarChart3, Grid3X3, SlidersHorizontal, Wand2, ArrowRight } from 'lucide-react';
import { Button, TabsBar } from '../../components/ui/primitives';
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
