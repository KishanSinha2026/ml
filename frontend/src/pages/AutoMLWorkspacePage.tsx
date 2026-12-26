import { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { Save, X, Check, ChevronRight } from 'lucide-react';
import { Badge, Button, TabsBar } from '../components/ui/primitives';
import { useAutoMLStore } from '../stores/useAutoMLStore';
import type { WorkflowStageId, WorkspaceId } from '../types/automl';
import { DataConnectorStep } from '../features/connections/DataConnectorStep';
import { SchemaTableStep } from '../features/datasets/SchemaTableStep';
import { ModelConfigStep } from '../features/automl/ModelConfigStep';
import { DataIntelligenceStep } from '../features/data-intelligence/DataIntelligenceStep';
import { TrainingConfigStep } from '../features/training/TrainingConfigStep';
import { ModelTrainingStep } from '../features/training/ModelTrainingStep';
import { ModelIntelligenceStep } from '../features/model-intelligence/ModelIntelligenceStep';
import { ModelRegistryView } from '../features/registry/ModelRegistryView';
import { DeploymentsView } from '../features/deployments/DeploymentsView';
import { MonitoringView } from '../features/monitoring/MonitoringView';
import { cn } from '../utils/cn';

const WORKSPACES: Array<{ id: WorkspaceId; label: string; stages: WorkflowStageId[]; defaultStage: WorkflowStageId }> = [
  { id: 'data-setup', label: '1. Data Setup', stages: [1, 2, 3], defaultStage: 1 },
  { id: 'data-intelligence', label: '2. Data Intelligence', stages: [4], defaultStage: 4 },
  { id: 'training-studio', label: '3. Training Studio', stages: [5, 6], defaultStage: 5 },
  { id: 'model-intelligence', label: '4. Model Intelligence', stages: [7], defaultStage: 7 },
  { id: 'model-lifecycle', label: '5. Model Lifecycle', stages: [8, 9], defaultStage: 8 },
];

const STAGES: Array<{ id: WorkflowStageId; label: string; workspace: WorkspaceId; mode: 'REST' | 'MCP' }> = [
  { id: 1, label: 'Data Connector', workspace: 'data-setup', mode: 'REST' },
  { id: 2, label: 'Schema & Table', workspace: 'data-setup', mode: 'REST' },
  { id: 3, label: 'Model Config', workspace: 'data-setup', mode: 'MCP' },
  { id: 4, label: 'Data Intelligence', workspace: 'data-intelligence', mode: 'MCP' },
  { id: 5, label: 'Training Config', workspace: 'training-studio', mode: 'MCP' },
  { id: 6, label: 'Model Training', workspace: 'training-studio', mode: 'MCP' },
  { id: 7, label: 'Model Intelligence', workspace: 'model-intelligence', mode: 'MCP' },
  { id: 8, label: 'Registry & Deploy', workspace: 'model-lifecycle', mode: 'MCP' },
  { id: 9, label: 'Monitoring', workspace: 'model-lifecycle', mode: 'MCP' },
];

export function AutoMLWorkspacePage() {
  const navigate = useNavigate();
  const {
    projectName,
    selectedSchema,
    selectedTable,
    datasetVersion,
    mlCategory,
    targetColumn,
    workflowStatus,
    draftSavedAt,
    activeStage,
    setWorkspaceAndStage,
    saveDraft,
    connections,
    selectedConnectionId,
    backendConnected,
    executeRealTraining,
  } = useAutoMLStore();

  const [lifecycleTab, setLifecycleTab] = useState<'registry' | 'deployments'>('registry');
  const conn = connections.find((c) => c.id === selectedConnectionId) || connections[0];

  const goStage = (stageId: WorkflowStageId) => {
    const st = STAGES.find((s) => s.id === stageId)!;
    setWorkspaceAndStage(st.workspace, stageId);
  };

  const activeStageMeta = STAGES.find((s) => s.id === activeStage) || STAGES[0];

  return (
    <div className="flex flex-col min-h-full">
      {/* Always-visible Sticky AutoML Workspace Header */}
      <div className="bg-white border-b border-[#E2E8F0] px-4 py-2.5 sticky top-[52px] z-10 shadow-subtle">
        <div className="flex flex-wrap items-center justify-between gap-2.5 max-w-[1520px] mx-auto">
          <div className="min-w-0">
            <div className="flex items-center gap-2 flex-wrap">
              <h1 className="text-[14.5px] font-semibold text-[#0F172A] truncate">{projectName}</h1>
              <Badge tone="blue">{workflowStatus}</Badge>
              <Badge tone="slate">{activeStageMeta.mode} API</Badge>
            </div>
            <div className="flex items-center gap-1.5 flex-wrap text-[11.5px] text-[#64748B] mt-0.5">
              <span className="capitalize font-medium text-slate-700">{conn?.engine ?? 'disconnected'}</span>
              <ChevronRight className="w-3 h-3 text-slate-300" />
              <span className="font-mono text-slate-700">{selectedSchema}</span>
              <ChevronRight className="w-3 h-3 text-slate-300" />
              <span className="font-mono text-slate-700">{selectedTable}</span>
              <span className="text-slate-300">·</span>
              <span className="font-mono">{datasetVersion}</span>
              <span className="text-slate-300">·</span>
              <span className="tabular-nums">600 rows | 8 columns | <span className="capitalize font-medium text-slate-700">{mlCategory.replace('_', ' ')}</span></span>
              <span className="text-slate-300">·</span>
              <span>Target: <code className="font-mono font-semibold text-[#0F172A]">{targetColumn || 'None'}</code></span>
            </div>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            {draftSavedAt && (
              <span className="text-[11px] text-slate-400 hidden sm:inline">Saved {draftSavedAt}</span>
            )}
            <Button variant="secondary" size="xs" onClick={saveDraft}>
              <Save className="w-3 h-3" /> Save Draft
            </Button>
            <Button variant="ghost" size="xs" onClick={() => navigate('/')}>
              <X className="w-3 h-3" /> Cancel
            </Button>
          </div>
        </div>

        {/* 5 Workspaces Bar */}
        <div className="max-w-[1520px] mx-auto mt-2.5 flex items-center gap-1.5 overflow-x-auto pb-0.5">
          {WORKSPACES.map((ws) => {
            const isWsActive = ws.stages.includes(activeStage);
            return (
              <button
                key={ws.id}
                type="button"
                onClick={() => goStage(ws.defaultStage)}
                className={cn(
                  'px-2.5 py-1 rounded-[7px] text-[11.5px] font-medium whitespace-nowrap transition-colors border',
                  isWsActive
                    ? 'bg-[#0F172A] text-white border-[#0F172A]'
                    : 'bg-slate-50 text-[#64748B] border-[#E2E8F0] hover:text-[#0F172A] hover:bg-white'
                )}
              >
                {ws.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Horizontal Numbered Stepper (directly honoring the clean uploaded screenshot design!) */}
      <div className="px-4 pt-3.5 max-w-[1520px] mx-auto w-full">
        <div className="bg-white border border-[#E2E8F0] rounded-[10px] px-3 py-2 flex items-center gap-1 overflow-x-auto scrollbar-thin">
          {STAGES.map((st, idx) => {
            const isCurrent = st.id === activeStage;
            const isDone = st.id < activeStage;
            return (
              <div key={st.id} className="flex items-center shrink-0">
                <button
                  type="button"
                  onClick={() => goStage(st.id)}
                  className={cn(
                    'flex items-center gap-1.5 px-2 py-1 rounded-[7px] transition-colors',
                    isCurrent && 'bg-blue-50/70',
                    !isCurrent && 'hover:bg-slate-50'
                  )}
                >
                  <span
                    className={cn(
                      'w-5 h-5 rounded-full text-[10.5px] font-bold flex items-center justify-center shrink-0',
                      isCurrent
                        ? 'bg-[#2563EB] text-white'
                        : isDone
                          ? 'bg-[#16A34A] text-white'
                          : 'bg-slate-100 text-slate-500 border border-slate-300'
                    )}
                  >
                    {isDone ? <Check className="w-3 h-3" /> : st.id}
                  </span>
                  <span
                    className={cn(
                      'text-[12px] whitespace-nowrap',
                      isCurrent ? 'font-semibold text-[#0F172A]' : 'text-[#64748B]'
                    )}
                  >
                    {st.label}
                  </span>
                </button>
                {idx < STAGES.length - 1 && (
                  <div className={cn('w-4 h-[1px] mx-0.5', isDone ? 'bg-emerald-300' : 'bg-slate-200')} />
                )}
              </div>
            );
          })}
        </div>
      </div>

      {/* Active Stage Workspace */}
      <div className="p-4 max-w-[1520px] mx-auto w-full flex-1">
        {activeStage === 1 && <DataConnectorStep onContinue={() => goStage(2)} />}
        {activeStage === 2 && <SchemaTableStep onContinue={() => goStage(3)} />}
        {activeStage === 3 && <ModelConfigStep onContinue={() => goStage(4)} />}
        {activeStage === 4 && <DataIntelligenceStep onContinue={() => goStage(5)} />}
        {activeStage === 5 && (
          <TrainingConfigStep
            onStartTraining={() => {
              goStage(6);
              if (backendConnected) {
                executeRealTraining('Real Training Studio Run');
              }
            }}
          />
        )}
        {activeStage === 6 && <ModelTrainingStep onViewLeaderboard={() => goStage(7)} />}
        {activeStage === 7 && (
          <ModelIntelligenceStep
            onGoToLifecycle={() => goStage(8)}
            onGoToExperiments={() => navigate('/experiments')}
          />
        )}
        {activeStage === 8 && (
          <div className="space-y-4">
            <div className="bg-white border border-[#E2E8F0] rounded-[10px] px-3 pt-1">
              <TabsBar
                active={lifecycleTab}
                onChange={setLifecycleTab}
                tabs={[
                  { id: 'registry', label: 'Model Registration & Approvals' },
                  { id: 'deployments', label: 'Deployment Endpoints' },
                ]}
              />
            </div>
            {lifecycleTab === 'registry' ? (
              <ModelRegistryView embedded />
            ) : (
              <DeploymentsView embedded />
            )}
          </div>
        )}
        {activeStage === 9 && (
          <MonitoringView embedded onTriggerRetrain={() => goStage(5)} />
        )}
      </div>
    </div>
  );
}
