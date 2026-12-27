import { useEffect, useMemo, useState } from 'react';
import { api } from '../services/apiClient';
import { TrainingChat } from './TrainingChat';
import { useNavigate } from 'react-router-dom';
import { Check, AlertTriangle, Terminal } from 'lucide-react';
import { Badge, Button, Drawer, TabsBar } from '../components/ui/primitives';
import { useAutoMLStore, buildFeatureConfig } from '../stores/useAutoMLStore';
import { METRIC_LABELS } from '../services/capabilityCatalog';
import { StepAiSuggestion } from '../components/StepAiSuggestion';
import type { WorkflowStageId, WorkspaceId } from '../types/automl';
import { DetailsStepV2 } from '../features/wizard/DetailsStepV2';
import { UploadCsvSourceStepV2 } from '../features/wizard/UploadCsvSourceStepV2';
import { ValidationStepV2 } from '../features/wizard/ValidationStepV2';
import { FeaturesStepV2 } from '../features/wizard/FeaturesStepV2';
import { PreprocessingStepV2 } from '../features/wizard/PreprocessingStepV2';
import { ReviewStepV2 } from '../features/wizard/ReviewStepV2';
import { TrainingConfigStep } from '../features/training/TrainingConfigStep';
import { ModelTrainingStep } from '../features/training/ModelTrainingStep';
import { ModelIntelligenceStep } from '../features/model-intelligence/ModelIntelligenceStep';
import { ModelRegistryView } from '../features/registry/ModelRegistryView';
import { cn } from '../utils/cn';
import { inferSchemaFromRows } from '../utils/stats';

const STAGES: Array<{ id: WorkflowStageId; label: string; workspace: WorkspaceId }> = [
  { id: 1, label: 'Details', workspace: 'data-setup' },
  { id: 2, label: 'Source', workspace: 'data-setup' },
  { id: 3, label: 'Validation', workspace: 'data-intelligence' },
  { id: 4, label: 'Features', workspace: 'data-intelligence' },
  { id: 5, label: 'Preprocessing', workspace: 'data-intelligence' },
  { id: 6, label: 'Training', workspace: 'training-studio' },
  { id: 7, label: 'Evaluation', workspace: 'model-intelligence' },
  { id: 8, label: 'Governance', workspace: 'model-lifecycle' },
  { id: 9, label: 'Review', workspace: 'model-lifecycle' },
];

const formatMetric = (value: unknown) =>
  typeof value === 'number' && Number.isFinite(value)
    ? value.toFixed(4)
    : 'Unavailable';

export function AutoMLWorkspacePage() {
  const navigate = useNavigate();
  const {
    modelName,
    selectedTable,
    datasetRows,
    mlCategory,
    paradigm,
    targetColumn,
    excludedColumns,
    selectedAlgorithms,
    optimizationMetric,
    computeProfile,
    customCpus,
    customMemoryGb,
    workflowStatus,
    draftSavedAt,
    activeStage,
    isTraining,
    trainingRunComplete,
    setWorkspaceAndStage,
    saveDraft,
    backendConnected,
    executeRealTraining,
  } = useAutoMLStore();

  const [trainingSubTab, setTrainingSubTab] = useState<'configure' | 'runner'>('configure');

  const [chat, setChat] = useState(false);
  const [busy, setBusy] = useState(false);
  const [logsOpen, setLogsOpen] = useState(false);
  const [logFilter, setLogFilter] = useState<'all' | 'Validation' | 'Preprocessing' | 'Training' | 'Evaluation'>('all');
  const {
    trainingLogs,
    stepLogs,
    addStepLogs,
    clearStepLogs,
    lastTrainError,
    activeJobId,
    activeJobStatus,
    leaderboardModels,
    finalTestMetrics,
  } = useAutoMLStore();

  const log = (message: string, stageOverride?: string, level: 'INFO' | 'OK' | 'WARN' | 'ERR' = 'INFO') => {
    addStepLogs([{ stage: stageOverride || STAGES[activeStage - 1].label, level, message }]);
  };

  // Automatically log real Evaluation summary using category-aware metric formatting
  useEffect(() => {
    if (leaderboardModels.length > 0 && activeStage === 7) {
      const top = leaderboardModels.find((m) => !m.isBaseline) || leaderboardModels[0];
      if (top) {
        const msg =
          mlCategory === 'regression'
            ? `Evaluated ${leaderboardModels.length} model(s) — top candidate: ${top.name} (CV R² ${formatMetric(top.r2)}, RMSE ${formatMetric(top.rmse)}, Gap ${formatMetric(top.generalizationGap)}, Health: ${top.health}).`
            : `Evaluated ${leaderboardModels.length} model(s) for ${mlCategory} — top candidate: ${top.name}.`;
        addStepLogs([{ stage: 'Evaluation', level: 'OK', message: msg }]);
      }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeStage, leaderboardModels.length, mlCategory]);

  useEffect(() => {
    if (finalTestMetrics) {
      const summary = Object.entries(finalTestMetrics)
        .filter(([k, v]) => typeof v === 'number' && Number.isFinite(v) && k !== 'n_rows')
        .slice(0, 4)
        .map(([k, v]) => `${k}=${formatMetric(v)}`)
        .join(', ');
      addStepLogs([
        {
          stage: 'Evaluation',
          level: 'OK',
          message: `Locked holdout evaluation complete (${finalTestMetrics.n_rows ?? '?'} rows)${summary ? `: ${summary}` : ''}.`,
        },
      ]);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [finalTestMetrics]);

  // Combine stepLogs + real trainingLogs into a unified right-side stream
  const unifiedLogs = useMemo(() => {
    const trainEntries = trainingLogs.map((line, i) => {
      const m = line.match(/^\[(\d{2}:\d{2}:\d{2})\]\s*(?:\[([^\]]+)\]\s*)?(.*)$/);
      return {
        id: `train-${i}`,
        ts: m ? m[1] : '',
        stage: 'Training',
        level: /fail|error|cancel/i.test(line) ? 'ERR' : /warn|timeout/i.test(line) ? 'WARN' : /complete|done|best|champion|saved/i.test(line) ? 'OK' : 'INFO',
        message: m ? `${m[2] ? `[${m[2]}] ` : ''}${m[3]}` : line,
      };
    });
    const all = [...stepLogs, ...trainEntries];
    if (logFilter === 'all') return all;
    return all.filter((l) => l.stage.toLowerCase().includes(logFilter.toLowerCase()));
  }, [stepLogs, trainingLogs, logFilter]);

  useEffect(() => useAutoMLStore.subscribe((now, before) => {
    if (now.selectedTable !== before.selectedTable && now.selectedTable) {
      now.addStepLogs([{ stage: 'Source', level: 'OK', message: `Dataset selected: ${now.selectedTable} (${now.datasetRows.length} rows)` }]);
    }
    if (now.targetColumn !== before.targetColumn && now.targetColumn) {
      now.addStepLogs([{ stage: 'Features', level: 'INFO', message: `Target (Y) set to: ${now.targetColumn}` }]);
    }
    if (now.selectedAlgorithms.join() !== before.selectedAlgorithms.join()) {
      now.addStepLogs([{ stage: 'Training', level: 'INFO', message: `Candidate models: ${now.selectedAlgorithms.join(', ')}` }]);
    }
  }), []);

  const inferredCols = useMemo(() => inferSchemaFromRows(datasetRows), [datasetRows]);
  const inputFeatureCount = useMemo(
    () =>
      inferredCols.filter(
        (c) => c.name !== targetColumn && !excludedColumns.includes(c.name)
      ).length,
    [inferredCols, targetColumn, excludedColumns]
  );

  // Readiness blockers & warnings derived strictly from real state
  const readiness = useMemo(() => {
    const blockers: string[] = [];
    const warnings: string[] = [];
    if (datasetRows.length === 0) blockers.push('Upload a CSV dataset in Step 2 (Source)');
    if (paradigm === 'supervised' && datasetRows.length > 0 && !targetColumn) {
      blockers.push('Select a target column (Y) in Step 4 (Features)');
    }
    if (datasetRows.length > 0 && inputFeatureCount === 0) {
      blockers.push('Select at least 1 input feature (X) in Step 4');
    }
    if (datasetRows.length > 0 && datasetRows.length < 50) {
      warnings.push('Small dataset (< 50 rows)');
    }
    const sensitiveOpen = inferredCols.filter(
      (c) =>
        /(email|phone|ssn|password|full_name|first_name|last_name|address|token|secret)/.test(c.name.toLowerCase()) &&
        !excludedColumns.includes(c.name)
    );
    if (sensitiveOpen.length > 0) {
      warnings.push(`Review sensitive column(s): ${sensitiveOpen.map((c) => c.name).join(', ')}`);
    }
    return { blockers, warnings };
  }, [datasetRows.length, paradigm, targetColumn, inputFeatureCount, inferredCols, excludedColumns]);

  const goStage = (stageId: WorkflowStageId) => {
    const st = STAGES.find((s) => s.id === stageId)!;
    setWorkspaceAndStage(st.workspace, stageId);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const approve = async () => {
    if (busy || isTraining) return;
    if (activeStage === 2 && datasetRows.length === 0) {
      log('Upload or select a CSV dataset to continue.', 'Source', 'WARN');
      return;
    }
    if (activeStage === 4 && readiness.blockers.length > 0) {
      log(readiness.blockers[0], 'Features', 'WARN');
      return;
    }
    if (activeStage === 6 && (!activeJobId || activeJobStatus !== 'completed')) {
      log('Start training and wait for this run to complete.', 'Training', 'WARN');
      return;
    }
    const state = useAutoMLStore.getState();
    const activeSnapshotId =
      state.uploadedSnapshot &&
      state.uploadedSnapshot.connection === state.selectedConnectionId &&
      state.uploadedSnapshot.schema === state.selectedSchema &&
      state.uploadedSnapshot.table === state.selectedTable &&
      !state.rowFilterSql.trim() &&
      !state.customSqlMode &&
      state.samplingStrategy === 'none'
        ? state.uploadedSnapshot.id
        : undefined;
    const args = {
      connection_id: state.selectedConnectionId,
      schema_name: state.selectedSchema,
      table_name: selectedTable,
      snapshot_id: activeSnapshotId,
      selected_columns: state.selectedDatasetColumns,
      target_column: targetColumn,
      excluded_columns: excludedColumns,
      ml_category: state.mlCategory,
      time_column: state.timeColumn || undefined,
      user_column: state.entityIdColumn || undefined,
      item_column: state.itemColumn || undefined,
      training_job_id: activeJobId || undefined,
    };
    const tools: Partial<Record<WorkflowStageId, string[]>> = {
      2: ['analyze_dataset_metadata'], 3: ['recommend_validation_strategy'],
      4: ['detect_data_leakage', 'recommend_preprocessing_and_algorithms'],
      5: ['auto_select_training_parameters'], 6: ['compare_models_and_select_champion'],
      7: ['diagnose_model_health'],
    };
    const stageName = STAGES[activeStage - 1].label;
    setBusy(true);
    try {
      // Real backend preprocessing preview logs right before moving from Step 5 → Step 6
      if (activeStage === 5 && backendConnected && selectedTable) {
        log('Running real preprocessing dry-run before Training...', 'Preprocessing', 'INFO');
        try {
          const prepRes = await api.previewPreprocessing({
            connection_id: state.selectedConnectionId,
            schema_name: state.selectedSchema,
            table_name: selectedTable,
            snapshot_id: activeSnapshotId,
            selected_columns: state.selectedDatasetColumns,
            target_column: targetColumn || undefined,
            excluded_columns: excludedColumns,
            prep_configs: state.prepConfigs,
            global_prep: { ...state.globalPrep, removeDuplicates: state.removeDuplicates } as unknown as Record<string, unknown>,
            feature_eng: state.featureEng as unknown as Record<string, unknown>,
            feature_engineering: buildFeatureConfig(state),
          });
          addStepLogs(prepRes.logs);
        } catch (prepErr) {
          log(`Preprocessing preview skipped: ${prepErr instanceof Error ? prepErr.message : String(prepErr)}`, 'Preprocessing', 'WARN');
        }
      }
      // Recommendations remain advisory and non-blocking for valid navigation!
      for (const tool of tools[activeStage] || []) {
        if (['diagnose_model_health', 'compare_models_and_select_champion'].includes(tool) && !activeJobId) continue;
        try {
          log('Running ProvAI Suggestion · ' + tool.replaceAll('_', ' '), stageName, 'INFO');
          const response = await api.invokeTool(tool, args);
          log(`${response.summary} (${response.execution_mode})`, stageName, 'OK');
          const detail = response.result as { recommendations?: { title: string }[]; leakage_findings?: { message: string }[]; reasons?: string[] };
          detail.leakage_findings?.slice(0, 5).forEach(item => log(item.message, stageName, 'WARN'));
          detail.recommendations?.slice(0, 5).forEach(item => log(item.title, stageName, 'INFO'));
          if (activeStage === 5) {
            log('Recommendation ready — use "Auto-Select (ProvAI Suggestion)" in Training Config to apply it. Manual settings preserved.', stageName, 'INFO');
            setTrainingSubTab('configure');
          }
        } catch (recErr) {
          log(`Recommendation unavailable (${tool}): ${recErr instanceof Error ? recErr.message : String(recErr)}`, stageName, 'WARN');
        }
      }
      log('Approved · ' + stageName, stageName, 'OK');
      goStage((activeStage + 1) as WorkflowStageId);
      void state.refreshMcpTraces();
    } finally {
      setBusy(false);
    }
  };

  const computeText =
    computeProfile === 'small'
      ? '2 vCPU · 4 GB'
      : computeProfile === 'medium'
        ? '4 vCPU · 8 GB'
        : computeProfile === 'large'
          ? '8 vCPU · 32 GB'
          : `${customCpus} vCPU · ${customMemoryGb} GB`;

  const stepBlocker =
    activeStage === 2 && datasetRows.length === 0
      ? 'Upload or select a CSV dataset to continue'
      : activeStage === 4 && readiness.blockers.length > 0
        ? readiness.blockers[0]
        : null;

  return (
    <div className="flex-1 flex flex-col min-h-0">
      <div className="flex gap-2 px-6 pt-4 max-w-[1520px] mx-auto w-full">
        <Button disabled={busy || isTraining} variant={chat ? 'secondary' : 'primary'} onClick={() => setChat(false)}>Start</Button>
        <Button disabled={busy || isTraining} variant={chat ? 'primary' : 'secondary'} onClick={() => setChat(true)}>Chat</Button>
        <span className="self-center text-sm text-slate-600">{chat ? 'Chat · Answer, ProvAI Suggestion & One-Click Training' : 'ProvAI Suggestion · Review each step before continuing'}</span>
      </div>
      {chat ? <TrainingChat busy={busy} setBusy={setBusy} onOpenEvaluation={() => { setChat(false); goStage(7); }} /> : <>
      {/* Top Wizard Title & Stepper Header */}
      <div className="bg-[#F8FAFC] px-6 pt-5 pb-3 max-w-[1520px] mx-auto w-full space-y-3.5">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="min-w-0">
            <div className="flex items-center gap-2 flex-wrap">
              <h1 className="text-[20px] font-bold text-[#0F172A] tracking-tight truncate">
                {modelName || 'Untitled Experiment'}
              </h1>
              {draftSavedAt && <Badge tone="green">Saved</Badge>}
              <Badge tone={workflowStatus === 'Evaluated' || workflowStatus === 'Champion Selected' ? 'green' : 'amber'}>
                {workflowStatus}
              </Badge>
            </div>
            <div className="text-[12px] text-[#64748B] mt-0.5 truncate">
              {selectedTable ? `${selectedTable}` : 'No dataset yet'} · <span className="capitalize">{mlCategory.replace('_', ' ')}</span>
              {targetColumn ? ` › ${targetColumn}` : ''}
            </div>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <Button variant="secondary" size="sm" onClick={() => setLogsOpen(true)}>
              <Terminal className="w-3.5 h-3.5" /> View Logs ({unifiedLogs.length})
            </Button>
            <Button variant="secondary" size="sm" onClick={() => navigate('/')}>
              Cancel
            </Button>
          </div>
        </div>

        {/* Clean 9-step horizontal pill stepper matching AutoML Studio V2 screenshots */}
        <div className="bg-white border border-[#E2E8F0] rounded-[12px] px-4 py-2.5 flex items-center gap-1 overflow-x-auto scrollbar-thin shadow-subtle">
          {STAGES.map((st, idx) => {
            const isCurrent = st.id === activeStage;
            const isDone = st.id < activeStage;
            return (
              <div key={st.id} className="flex items-center shrink-0">
                <button
                  type="button"
                  disabled={busy || isTraining || st.id > activeStage}
                  onClick={() => goStage(st.id)}
                  className={cn(
                    'flex items-center gap-2 px-2 py-1 rounded-[8px] transition-colors',
                    !isCurrent && 'hover:bg-slate-50'
                  )}
                >
                  <span
                    className={cn(
                      'w-6 h-6 rounded-full text-[11.5px] font-semibold flex items-center justify-center shrink-0 transition-colors',
                      isCurrent
                        ? 'bg-[#2563EB] text-white'
                        : isDone
                          ? 'bg-blue-50 text-[#2563EB] border border-blue-200'
                          : 'bg-slate-100 text-[#64748B] border border-slate-200'
                    )}
                  >
                    {isDone ? <Check className="w-3.5 h-3.5" /> : st.id}
                  </span>
                  <span
                    className={cn(
                      'text-[12.5px] whitespace-nowrap',
                      isCurrent ? 'font-semibold text-[#0F172A]' : 'text-[#64748B]'
                    )}
                  >
                    {st.label}
                  </span>
                </button>
                {idx < STAGES.length - 1 && (
                  <div className="w-6 lg:w-9 h-[1px] bg-slate-200 mx-1 shrink-0" />
                )}
              </div>
            );
          })}
        </div>
      </div>

      {/* Main Content + Right EXPERIMENT SUMMARY Card */}
      <div className="flex-1 px-6 pb-20 max-w-[1520px] mx-auto w-full grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
        <div inert={busy} className="xl:col-span-9 min-w-0 space-y-3">
          <StepAiSuggestion stage={activeStage} />
          {activeStage === 1 && <DetailsStepV2 />}
          {activeStage === 2 && <UploadCsvSourceStepV2 />}
          {activeStage === 3 && <ValidationStepV2 />}
          {activeStage === 4 && <FeaturesStepV2 />}
          {activeStage === 5 && <PreprocessingStepV2 />}
          {activeStage === 6 && (
            <div className="space-y-4">
              <div className="bg-white border border-[#E2E8F0] rounded-[12px] px-4 pt-1">
                <TabsBar
                  active={isTraining ? 'runner' : trainingSubTab}
                  onChange={setTrainingSubTab}
                  tabs={[
                    { id: 'configure', label: 'Training Configuration' },
                    {
                      id: 'runner',
                      label: isTraining
                        ? 'Live Training Run (Running)'
                        : trainingRunComplete
                          ? 'Latest Training Run'
                          : 'Live Runner',
                    },
                  ]}
                />
              </div>
              {(!isTraining && trainingSubTab === 'configure') ? (
                <TrainingConfigStep
                  onStartTraining={() => {
                    setTrainingSubTab('runner');
                    if (backendConnected) {
                      executeRealTraining(`${modelName || selectedTable} Run`);
                    }
                  }}
                />
              ) : (
                <ModelTrainingStep onViewLeaderboard={approve} />
              )}
            </div>
          )}
          {activeStage === 7 && (
            <ModelIntelligenceStep
              onGoToLifecycle={() => goStage(8)}
              onGoToExperiments={() => navigate('/experiments')}
            />
          )}
          {activeStage === 8 && <ModelRegistryView embedded />}
          {activeStage === 9 && <ReviewStepV2 />}
        </div>

        {/* Sticky Right-hand EXPERIMENT SUMMARY Panel + compact View Logs button (exact match to Training step) */}
        <aside className="xl:col-span-3 xl:sticky xl:top-[68px] space-y-3">
          <div className="bg-white border border-[#E2E8F0] rounded-[12px] p-5 space-y-4 shadow-subtle">
            <div className="text-[11px] font-bold uppercase tracking-wider text-[#0F172A]">
              Experiment Summary
            </div>

            <div className="space-y-2.5 text-[12.5px]">
              <div className="flex justify-between gap-2">
                <span className="text-[#64748B]">ML category</span>
                <span className="font-semibold text-[#0F172A] capitalize">{mlCategory.replace('_', ' ')}</span>
              </div>
              <div className="flex justify-between gap-2">
                <span className="text-[#64748B]">Paradigm</span>
                <span className="font-semibold text-[#0F172A] capitalize">{paradigm}</span>
              </div>
              <div className="flex justify-between gap-2">
                <span className="text-[#64748B]">Data source</span>
                <span className="font-semibold text-[#0F172A] font-mono truncate max-w-[140px]">
                  {datasetRows.length > 0 ? selectedTable : 'Not selected'}
                </span>
              </div>
              <div className="flex justify-between gap-2">
                <span className="text-[#64748B]">Rows × Cols</span>
                <span className="font-semibold text-[#0F172A] tabular-nums">
                  {datasetRows.length > 0 ? `${datasetRows.length} × ${inferredCols.length}` : '—'}
                </span>
              </div>
              <div className="flex justify-between gap-2">
                <span className="text-[#64748B]">Target</span>
                <span className="font-semibold text-[#0F172A] font-mono truncate max-w-[140px]">
                  {targetColumn || 'Not set'}
                </span>
              </div>
              <div className="flex justify-between gap-2">
                <span className="text-[#64748B]">Input features</span>
                <span className="font-semibold text-[#0F172A] tabular-nums">{inputFeatureCount}</span>
              </div>
              <div className="flex justify-between gap-2">
                <span className="text-[#64748B]">Candidates</span>
                <span className="font-semibold text-[#0F172A] tabular-nums">
                  {selectedAlgorithms.length} algorithms
                </span>
              </div>
              <div className="flex justify-between gap-2">
                <span className="text-[#64748B]">Primary metric</span>
                <span className="font-semibold text-[#0F172A]">
                  {METRIC_LABELS[optimizationMetric] || optimizationMetric}
                </span>
              </div>
              <div className="flex justify-between gap-2">
                <span className="text-[#64748B]">Compute</span>
                <span className="font-semibold text-[#0F172A] text-right">{computeText}</span>
              </div>
            </div>

            <div className="pt-3 border-t border-slate-100 space-y-2">
              <div className="text-[11.5px] font-medium text-[#64748B]">Readiness</div>
              <div className="flex items-center gap-1.5 flex-wrap">
                <Badge tone={readiness.blockers.length > 0 ? 'red' : 'green'}>
                  {readiness.blockers.length} blocked
                </Badge>
                <Badge tone={readiness.warnings.length > 0 ? 'amber' : 'green'}>
                  {readiness.warnings.length} warnings
                </Badge>
              </div>
              {readiness.blockers.length > 0 && (
                <p className="text-[11px] text-red-700 leading-snug">{readiness.blockers[0]}</p>
              )}
            </div>

            <button
              type="button"
              onClick={() => navigate('/create')}
              className="w-full py-2 rounded-[8px] border border-red-200 text-[#DC2626] text-[12.5px] font-semibold hover:bg-red-50 transition-colors"
            >
              Discard experiment
            </button>
          </div>
        </aside>
      </div>

      {/* Sticky Bottom Wizard Footer Bar matching screenshots */}
      <footer className="sticky bottom-0 z-20 bg-white border-t border-[#E2E8F0] px-6 py-3">
        <div className="max-w-[1520px] mx-auto flex flex-wrap items-center justify-between gap-3">
          <Button
            variant="secondary"
            disabled={busy || isTraining || activeStage === 1}
            onClick={() => goStage((activeStage - 1) as WorkflowStageId)}
          >
            Previous
          </Button>

          <div className="flex items-center gap-3 flex-wrap justify-end">
            {stepBlocker && (
              <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-[7px] bg-red-50 border border-red-200 text-[#DC2626] text-[12px] font-medium">
                <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                {stepBlocker}
              </span>
            )}
            <span className="text-[12px] text-[#64748B]">
              {draftSavedAt ? `Saved at ${draftSavedAt}` : 'All changes local until saved'}
            </span>
            <Button variant="secondary" onClick={saveDraft}>
              Save draft
            </Button>
            {activeStage < 9 ? (
              <Button
                variant="primary"
                disabled={busy || isTraining || !!stepBlocker || (activeStage === 6 && (!activeJobId || activeJobStatus !== 'completed'))}
                onClick={approve}
              >
                {busy ? 'Processing...' : 'Approve & continue'}
              </Button>
            ) : (
              <Button variant="primary" onClick={() => navigate('/deployments')}>
                Go to Deployments
              </Button>
            )}
          </div>
        </div>
      </footer>
      </>}

      <Drawer
        open={logsOpen}
        onClose={() => setLogsOpen(false)}
        title={`Live Logs · ${unifiedLogs.length}`}
        subtitle="Real backend logs for Validation, Preprocessing, Training, and Evaluation"
        width="w-[560px]"
      >
        <div className="space-y-3">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-1 overflow-x-auto scrollbar-thin">
              {(['all', 'Validation', 'Preprocessing', 'Training', 'Evaluation'] as const).map((f) => (
                <button
                  key={f}
                  type="button"
                  onClick={() => setLogFilter(f)}
                  className={cn(
                    'px-2.5 py-1 rounded-[6px] text-[11.5px] font-medium whitespace-nowrap transition-colors',
                    logFilter === f
                      ? 'bg-[#2563EB] text-white'
                      : 'bg-slate-100 text-slate-600 hover:text-slate-900 hover:bg-slate-200'
                  )}
                >
                  {f === 'all' ? 'All' : f === 'Preprocessing' ? 'Prep' : f === 'Validation' ? 'Val' : f === 'Evaluation' ? 'Eval' : 'Train'}
                </button>
              ))}
            </div>
            <Button variant="secondary" size="xs" onClick={() => clearStepLogs()}>
              Clear
            </Button>
          </div>
          {lastTrainError && (
            <div className="text-red-700 bg-red-50 border border-red-200 rounded-[8px] px-3 py-2 text-[12px] font-mono break-words">
              [ERR] {lastTrainError}
            </div>
          )}
          <div aria-live="polite" className="bg-slate-950 text-slate-100 font-mono text-[11.5px] rounded-[8px] p-3 space-y-1.5 leading-relaxed max-h-[70vh] overflow-y-auto">
            {unifiedLogs.length === 0 ? (
              <p className="text-slate-400">
                Real backend logs for Validation, Preprocessing, Training, and Evaluation will stream here live.
              </p>
            ) : (
              [...unifiedLogs].reverse().slice(0, 120).map((entry) => (
                <div key={entry.id} className="break-words flex items-start gap-1.5">
                  {entry.ts && <span className="text-slate-500 shrink-0">{entry.ts}</span>}
                  <span
                    className={cn(
                      'shrink-0 font-semibold',
                      entry.level === 'OK' ? 'text-emerald-400' : entry.level === 'WARN' ? 'text-amber-400' : entry.level === 'ERR' ? 'text-red-400' : 'text-sky-400'
                    )}
                  >
                    [{entry.stage === 'Preprocessing' ? 'PREP' : entry.stage === 'Validation' ? 'VAL' : entry.stage === 'Evaluation' ? 'EVAL' : entry.stage === 'Training' ? 'TRN' : entry.stage.slice(0, 4).toUpperCase()}]
                  </span>
                  <span className={entry.level === 'ERR' ? 'text-red-300' : entry.level === 'WARN' ? 'text-amber-200' : 'text-slate-200'}>
                    {entry.message}
                  </span>
                </div>
              ))
            )}
          </div>
        </div>
      </Drawer>
    </div>
  );
}
