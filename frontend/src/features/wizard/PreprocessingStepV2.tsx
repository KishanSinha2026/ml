import { useEffect, useRef, useState } from 'react';
import { ChevronDown, ChevronUp, Loader2, Play } from 'lucide-react';
import { Button } from '../../components/ui/primitives';
import { api } from '../../services/apiClient';
import { buildFeatureConfig, useAutoMLStore } from '../../stores/useAutoMLStore';
import { PreprocessingTab } from '../data-intelligence/PreprocessingTab';
import type {
  DateFeOption,
  DomainFeOption,
  FeatureSelectionFeOption,
  GlobalPreprocessingSettings,
  InteractionFeOption,
  NumericTransformFeOption,
} from '../../types/automl';
import { cn } from '../../utils/cn';

export function PreprocessingStepV2() {
  const {
    globalPrep,
    featureEng,
    engineeredFeatures,
    featureSelectionMethod,
    selectionK,
    selectionThreshold,
    pcaEnabled,
    pcaComponents,
    corrThreshold,
    prepConfigs,
    uploadedSnapshot,
    selectedConnectionId,
    selectedSchema,
    selectedTable,
    selectedDatasetColumns,
    targetColumn,
    excludedColumns,
    mlCategory,
    removeDuplicates,
    backendConnected,
    mcpPrepAppliedKey,
    mcpPrepStatus,
    addStepLogs,
    clearStepLogs,
    setGlobalPrep,
    setFeatureEng,
    setFeatureSettings,
    setRemoveDuplicates,
    applyMcpPreprocessingConfig,
    refreshMcpTraces,
  } = useAutoMLStore();
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [running, setRunning] = useState(false);
  const [mcpLoading, setMcpLoading] = useState(false);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const autoAppliedRef = useRef<string | null>(null);
  const [previewResult, setPreviewResult] = useState<{
    duration_ms: number;
    before: { rows: number; columns: number; missing_cells: number; duplicates: number };
    after: { rows: number; columns: number; missing_cells: number; imputed_cells: number; outliers_capped: number; encoded_expansion: number };
    created_features: string[];
    dropped_features: string[];
  } | null>(null);

  const activeSnapshotId =
    uploadedSnapshot &&
    uploadedSnapshot.connection === selectedConnectionId &&
    uploadedSnapshot.schema === selectedSchema &&
    uploadedSnapshot.table === selectedTable
      ? uploadedSnapshot.id
      : undefined;

  const prepContextKey = `${selectedConnectionId}|${selectedSchema}|${selectedTable}|${activeSnapshotId || ''}|${mlCategory}|${targetColumn || ''}`;

  // Automatically invoke recommend_preprocessing_and_algorithms ONCE per dataset context when entering Step 5.
  // Never overwrites manual user overrides on re-render!
  useEffect(() => {
    if (!backendConnected || !selectedTable) return;
    if (mcpPrepAppliedKey === prepContextKey || autoAppliedRef.current === prepContextKey) return;
    autoAppliedRef.current = prepContextKey;
    let cancelled = false;
    setMcpLoading(true);
    api
      .invokeTool('recommend_preprocessing_and_algorithms', {
        connection_id: selectedConnectionId,
        schema_name: selectedSchema,
        table_name: selectedTable,
        snapshot_id: activeSnapshotId,
        selected_columns: selectedDatasetColumns,
        excluded_columns: excludedColumns,
        target_column: targetColumn || '',
        ml_category: mlCategory,
      })
      .then((res) => {
        if (cancelled) return;
        applyMcpPreprocessingConfig(res.result as Record<string, unknown>, prepContextKey, res.execution_mode);
        addStepLogs([{ stage: 'Preprocessing', level: 'OK', message: `MCP recommended configuration applied. (${res.execution_mode})` }]);
        void refreshMcpTraces();
      })
      .catch((err) => {
        if (cancelled) return;
        autoAppliedRef.current = null;
        addStepLogs([{ stage: 'Preprocessing', level: 'WARN', message: `Auto MCP preprocessing skipped: ${err instanceof Error ? err.message : String(err)}` }]);
      })
      .finally(() => {
        if (!cancelled) setMcpLoading(false);
      });
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [backendConnected, selectedTable, prepContextKey, mcpPrepAppliedKey]);

  const runPreview = async () => {
    if (!backendConnected || !selectedTable) return;
    setRunning(true);
    setPreviewError(null);
    clearStepLogs('Preprocessing');
    addStepLogs([{ stage: 'Preprocessing', level: 'INFO', message: `Sending real preprocessing plan for '${selectedTable}' to backend...` }]);
    try {
      const featureConfig = buildFeatureConfig({
        featureEng,
        engineeredFeatures,
        featureSelectionMethod,
        selectionK,
        selectionThreshold,
        pcaEnabled,
        pcaComponents,
        corrThreshold,
      });
      const res = await api.previewPreprocessing({
        connection_id: selectedConnectionId,
        schema_name: selectedSchema,
        table_name: selectedTable,
        snapshot_id: activeSnapshotId,
        selected_columns: selectedDatasetColumns,
        target_column: targetColumn || undefined,
        excluded_columns: excludedColumns,
        prep_configs: prepConfigs,
        global_prep: { ...globalPrep, removeDuplicates } as unknown as Record<string, unknown>,
        feature_eng: featureEng as unknown as Record<string, unknown>,
        feature_engineering: featureConfig,
      });
      setPreviewResult(res);
      addStepLogs(res.logs);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setPreviewError(msg);
      addStepLogs([{ stage: 'Preprocessing', level: 'ERR', message: `Preprocessing failed: ${msg}` }]);
    } finally {
      setRunning(false);
    }
  };

  const feRows: Array<{
    key: 'numerical' | 'interactions' | 'date' | 'selection' | 'domain';
    label: string;
    checked: boolean;
    value: string;
    options: Array<{ value: string; label: string }>;
    onToggle: (checked: boolean) => void;
    onSelect: (val: string) => void;
    hint?: string;
  }> = [
    {
      key: 'numerical',
      label: 'Numerical transformations',
      checked: featureEng.numericalTransformsEnabled,
      value: featureEng.numericalTransformsMethod,
      options: [
        { value: 'none', label: 'Select method…' },
        { value: 'log1p', label: 'Log (1 + x) — active in pipeline' },
        { value: 'sqrt', label: 'Square root (√x)' },
        { value: 'power_sq', label: 'Power (x²)' },
        { value: 'yeo_johnson', label: 'Yeo-Johnson' },
      ],
      onToggle: (checked) =>
        setFeatureEng({
          numericalTransformsEnabled: checked,
          numericalTransformsMethod: checked
            ? featureEng.numericalTransformsMethod === 'none'
              ? 'log1p'
              : featureEng.numericalTransformsMethod
            : 'none',
        }),
      onSelect: (val) =>
        setFeatureEng({
          numericalTransformsEnabled: val !== 'none',
          numericalTransformsMethod: val as NumericTransformFeOption,
        }),
    },
    {
      key: 'interactions',
      label: 'Feature interactions',
      checked: featureEng.featureInteractionsEnabled,
      value: featureEng.featureInteractionsMethod,
      options: [
        { value: 'none', label: 'Select method…' },
        { value: 'products', label: 'Pairwise products' },
        { value: 'ratios', label: 'Pairwise ratios' },
        { value: 'poly2', label: 'Polynomial degree 2' },
      ],
      onToggle: (checked) =>
        setFeatureEng({
          featureInteractionsEnabled: checked,
          featureInteractionsMethod: checked
            ? featureEng.featureInteractionsMethod === 'none'
              ? 'products'
              : featureEng.featureInteractionsMethod
            : 'none',
        }),
      onSelect: (val) =>
        setFeatureEng({
          featureInteractionsEnabled: val !== 'none',
          featureInteractionsMethod: val as InteractionFeOption,
        }),
    },
    {
      key: 'date',
      label: 'Date feature extraction',
      checked: featureEng.dateExtractionEnabled,
      value: featureEng.dateExtractionMethod,
      options: [
        { value: 'none', label: 'Select parts…' },
        { value: 'ymd', label: 'Year / Month / Day' },
        { value: 'weekday', label: 'Day of week & weekend' },
        { value: 'full_calendar', label: 'Full calendar parts' },
      ],
      onToggle: (checked) =>
        setFeatureEng({
          dateExtractionEnabled: checked,
          dateExtractionMethod: checked
            ? featureEng.dateExtractionMethod === 'none'
              ? 'ymd'
              : featureEng.dateExtractionMethod
            : 'none',
        }),
      onSelect: (val) =>
        setFeatureEng({
          dateExtractionEnabled: val !== 'none',
          dateExtractionMethod: val as DateFeOption,
        }),
    },
    {
      key: 'selection',
      label: 'Feature selection',
      checked: featureEng.featureSelectionEnabled,
      value: featureEng.featureSelectionMethod,
      options: [
        { value: 'none', label: 'Select method…' },
        { value: 'variance', label: 'Variance threshold' },
        { value: 'correlation_filter', label: 'Correlation filter (> 0.85)' },
        { value: 'mutual_info', label: 'Mutual information' },
        { value: 'select_k_best', label: 'SelectKBest' },
      ],
      onToggle: (checked) =>
        setFeatureEng({
          featureSelectionEnabled: checked,
          featureSelectionMethod: checked
            ? featureEng.featureSelectionMethod === 'none'
              ? 'correlation_filter'
              : featureEng.featureSelectionMethod
            : 'none',
        }),
      onSelect: (val) =>
        setFeatureEng({
          featureSelectionEnabled: val !== 'none',
          featureSelectionMethod: val as FeatureSelectionFeOption,
        }),
    },
    {
      key: 'domain',
      label: 'Domain-specific derived features',
      checked: featureEng.domainDerivedEnabled,
      value: featureEng.domainDerivedMethod,
      options: [
        { value: 'none', label: 'Select preset…' },
        { value: 'missing_count', label: 'Row missing-value count' },
        { value: 'row_stats', label: 'Numeric row mean & std' },
        { value: 'custom_ratio', label: 'Custom ratio pair' },
      ],
      onToggle: (checked) =>
        setFeatureEng({
          domainDerivedEnabled: checked,
          domainDerivedMethod: checked
            ? featureEng.domainDerivedMethod === 'none'
              ? 'missing_count'
              : featureEng.domainDerivedMethod
            : 'none',
        }),
      onSelect: (val) =>
        setFeatureEng({
          domainDerivedEnabled: val !== 'none',
          domainDerivedMethod: val as DomainFeOption,
        }),
    },
  ];

  return (
    <div className="space-y-4">
      {/* Main Clean V2 Preprocessing Card matching media_1798277896309_a770b667.png */}
      <div className="bg-white border border-[#E2E8F0] rounded-[12px] p-6">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <div>
            <h2 className="text-[16px] font-semibold text-[#0F172A]">Step 5 · Data preprocessing</h2>
            <p className="text-[11.5px] text-[#64748B] mt-0.5">
              Preview runs your actual configuration on the backend and streams real step logs to the right panel.
            </p>
          </div>
          <Button
            variant="primary"
            size="sm"
            disabled={running || !backendConnected || !selectedTable}
            onClick={() => void runPreview()}
          >
            {running ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
            Run Preprocessing Preview
          </Button>
        </div>

        {mcpLoading && (
          <div className="mb-3 rounded-[9px] border border-blue-200 bg-blue-50/70 px-3.5 py-2 text-[12px] text-blue-900 flex items-center gap-2">
            <Loader2 className="w-3.5 h-3.5 animate-spin text-[#2563EB]" />
            Fetching recommended preprocessing configuration from MCP...
          </div>
        )}

        {!mcpLoading && mcpPrepStatus && (
          <div className="mb-3 rounded-[9px] border border-emerald-200 bg-emerald-50/60 px-3.5 py-2 text-[12px] text-emerald-900 space-y-1">
            <div className="font-semibold">
              MCP recommended configuration applied.
              <span className="font-normal text-emerald-700 ml-1.5">All selections remain editable.</span>
            </div>
            {mcpPrepStatus.autoExcluded.length > 0 && (
              <div className="text-[11px] text-emerald-800">
                Auto-excluded confirmed invalid/leakage column(s): <strong>{mcpPrepStatus.autoExcluded.join(', ')}</strong>
              </div>
            )}
            {mcpPrepStatus.warnings.length > 0 && (
              <div className="text-[11px] text-amber-800">
                {mcpPrepStatus.warnings.join(' · ')}
              </div>
            )}
          </div>
        )}

        {previewError && (
          <div className="mb-3 rounded-[9px] border border-red-200 bg-red-50 px-3.5 py-2 text-[12px] text-red-700">
            {previewError}
          </div>
        )}

        {previewResult && (
          <div className="mb-4 rounded-[10px] border border-emerald-200 bg-emerald-50/50 p-3.5 space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2 text-[12px] font-semibold text-emerald-900">
              <span>Live Preprocessing Preview Complete ({previewResult.duration_ms} ms)</span>
              <span className="font-mono text-[11px] text-emerald-700">Logs streamed → right panel</span>
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-[11.5px]">
              <div className="bg-white rounded-[7px] border border-emerald-100 px-2.5 py-1.5">
                <div className="text-[#64748B]">Rows</div>
                <div className="font-semibold text-[#0F172A] tabular-nums">{previewResult.before.rows.toLocaleString()} → {previewResult.after.rows.toLocaleString()}</div>
              </div>
              <div className="bg-white rounded-[7px] border border-emerald-100 px-2.5 py-1.5">
                <div className="text-[#64748B]">Missing cells</div>
                <div className="font-semibold text-[#0F172A] tabular-nums">{previewResult.before.missing_cells.toLocaleString()} → {previewResult.after.missing_cells.toLocaleString()}</div>
              </div>
              <div className="bg-white rounded-[7px] border border-emerald-100 px-2.5 py-1.5">
                <div className="text-[#64748B]">Imputed / Capped</div>
                <div className="font-semibold text-[#0F172A] tabular-nums">{previewResult.after.imputed_cells.toLocaleString()} / {previewResult.after.outliers_capped.toLocaleString()}</div>
              </div>
              <div className="bg-white rounded-[7px] border border-emerald-100 px-2.5 py-1.5">
                <div className="text-[#64748B]">Est. model cols</div>
                <div className="font-semibold text-[#0F172A] tabular-nums">{previewResult.before.columns} → {previewResult.after.columns}</div>
              </div>
            </div>
            {(previewResult.created_features.length > 0 || previewResult.dropped_features.length > 0) && (
              <div className="text-[11px] text-emerald-900">
                {previewResult.created_features.length > 0 && <div><strong>Created:</strong> {previewResult.created_features.join(', ')}</div>}
                {previewResult.dropped_features.length > 0 && <div><strong>Dropped/Excluded:</strong> {previewResult.dropped_features.join(', ')}</div>}
              </div>
            )}
          </div>
        )}

        <div className="divide-y divide-slate-100">
          {/* Missing values: numeric */}
          <div className="flex flex-wrap items-center justify-between gap-3 py-4">
            <span className="text-[13.5px] font-semibold text-[#0F172A]">Missing values: numeric</span>
            <select
              value={globalPrep.numericImputation}
              onChange={(e) =>
                setGlobalPrep({ numericImputation: e.target.value as GlobalPreprocessingSettings['numericImputation'] })
              }
              className="min-w-[240px] px-3.5 py-2 bg-white border border-[#E2E8F0] rounded-[8px] text-[13px] text-[#0F172A] focus:outline-none focus:border-[#2563EB]"
            >
              <option value="median">Median</option>
              <option value="mean">Mean</option>
              <option value="constant">Constant (0)</option>
              <option value="none">None</option>
            </select>
          </div>

          {/* Missing values: categorical */}
          <div className="flex flex-wrap items-center justify-between gap-3 py-4">
            <span className="text-[13.5px] font-semibold text-[#0F172A]">Missing values: categorical</span>
            <select
              value={globalPrep.categoricalImputation}
              onChange={(e) =>
                setGlobalPrep({
                  categoricalImputation: e.target.value as GlobalPreprocessingSettings['categoricalImputation'],
                })
              }
              className="min-w-[240px] px-3.5 py-2 bg-white border border-[#E2E8F0] rounded-[8px] text-[13px] text-[#0F172A] focus:outline-none focus:border-[#2563EB]"
            >
              <option value="mode">Mode</option>
              <option value="constant">Constant ("Unknown")</option>
              <option value="none">None</option>
            </select>
          </div>

          {/* Categorical encoding */}
          <div className="flex flex-wrap items-center justify-between gap-3 py-4">
            <span className="text-[13.5px] font-semibold text-[#0F172A]">Categorical encoding</span>
            <select
              value={globalPrep.categoricalEncoding}
              onChange={(e) =>
                setGlobalPrep({
                  categoricalEncoding: e.target.value as GlobalPreprocessingSettings['categoricalEncoding'],
                })
              }
              className="min-w-[300px] px-3.5 py-2 bg-white border border-[#E2E8F0] rounded-[8px] text-[13px] text-[#0F172A] focus:outline-none focus:border-[#2563EB]"
            >
              <option value="onehot">One-hot encoding (native where supported)</option>
              <option value="ordinal">Ordinal encoding</option>
              <option value="frequency">Frequency encoding</option>
              <option value="none">None</option>
            </select>
          </div>

          {/* Scaling */}
          <div className="flex flex-wrap items-center justify-between gap-3 py-4">
            <span className="text-[13.5px] font-semibold text-[#0F172A]">Scaling</span>
            <select
              value={globalPrep.scaling}
              onChange={(e) => setGlobalPrep({ scaling: e.target.value as GlobalPreprocessingSettings['scaling'] })}
              className="min-w-[240px] px-3.5 py-2 bg-white border border-[#E2E8F0] rounded-[8px] text-[13px] text-[#0F172A] focus:outline-none focus:border-[#2563EB]"
            >
              <option value="standard">Standard scaling</option>
              <option value="minmax">Min-Max scaling</option>
              <option value="robust">Robust scaling (IQR)</option>
              <option value="maxabs">MaxAbs scaling</option>
              <option value="none">None</option>
            </select>
          </div>

          {/* Outlier handling */}
          <div className="flex flex-wrap items-center justify-between gap-3 py-4">
            <span className="text-[13.5px] font-semibold text-[#0F172A]">Outlier handling</span>
            <select
              value={globalPrep.outlierHandling}
              onChange={(e) =>
                setGlobalPrep({ outlierHandling: e.target.value as GlobalPreprocessingSettings['outlierHandling'] })
              }
              className="min-w-[240px] px-3.5 py-2 bg-white border border-[#E2E8F0] rounded-[8px] text-[13px] text-[#0F172A] focus:outline-none focus:border-[#2563EB]"
            >
              <option value="cap">Capping</option>
              <option value="winsorize">Winsorize</option>
              <option value="trim">Trimming (train split only)</option>
              <option value="keep">Keep all values</option>
            </select>
          </div>

          {/* Remove duplicates */}
          <div className="flex flex-wrap items-center justify-between gap-3 py-4">
            <span className="text-[13.5px] font-semibold text-[#0F172A]">Duplicate rows</span>
            <label className="inline-flex items-center gap-2 text-[13px] text-[#0F172A] cursor-pointer">
              <input
                type="checkbox"
                checked={removeDuplicates}
                onChange={(e) => setRemoveDuplicates(e.target.checked)}
                className="w-4 h-4 rounded accent-[#2563EB]"
              />
              Remove exact duplicate rows
            </label>
          </div>

          {/* Feature selection & PCA (directly bound to store so MCP recommendations appear automatically) */}
          <div className="flex flex-wrap items-center justify-between gap-3 py-4">
            <span className="text-[13.5px] font-semibold text-[#0F172A]">Feature selection</span>
            <select
              value={featureSelectionMethod}
              onChange={(e) => setFeatureSettings({ featureSelectionMethod: e.target.value })}
              className="min-w-[260px] px-3.5 py-2 bg-white border border-[#E2E8F0] rounded-[8px] text-[13px] text-[#0F172A] focus:outline-none focus:border-[#2563EB]"
            >
              <option value="manual">Manual + Correlation Review</option>
              <option value="variance_threshold">Variance Threshold</option>
              <option value="correlation_filter">Correlation Filter</option>
              <option value="mutual_info">Mutual Information</option>
              <option value="select_k_best">SelectKBest</option>
              <option value="rfe">Recursive Feature Elimination (RFE)</option>
              <option value="lasso">L1-based (Lasso)</option>
              <option value="tree_based">Tree-based Importance</option>
            </select>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3 py-4">
            <span className="text-[13.5px] font-semibold text-[#0F172A]">Dimensionality reduction (PCA)</span>
            <div className="flex items-center gap-3">
              <label className="inline-flex items-center gap-2 text-[13px] text-[#0F172A] cursor-pointer">
                <input
                  type="checkbox"
                  checked={pcaEnabled}
                  onChange={(e) => setFeatureSettings({ pcaEnabled: e.target.checked })}
                  className="w-4 h-4 rounded accent-[#2563EB]"
                />
                Enable PCA
              </label>
              <input
                type="number"
                min={2}
                max={5}
                disabled={!pcaEnabled}
                value={pcaComponents}
                onChange={(e) => setFeatureSettings({ pcaComponents: Math.min(5, Math.max(2, Number(e.target.value) || 2)) })}
                className="w-20 px-2.5 py-1.5 bg-white border border-[#E2E8F0] rounded-[7px] text-[12.5px] font-mono disabled:opacity-45"
                title="PCA components (2–5)"
              />
            </div>
          </div>

          {/* Feature engineering: Checkboxes WITH Dropdowns (as explicitly requested!) */}
          <div className="pt-5 pb-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-[13.5px] font-semibold text-[#0F172A]">Feature engineering</span>
              <span className="text-[11.5px] text-[#64748B]">
                Enable an option and choose its exact method from the dropdown.
              </span>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-3">
              {feRows.map((item) => (
                <div
                  key={item.key}
                  className={cn(
                    'rounded-[10px] border p-3 transition-all space-y-2',
                    item.checked
                      ? 'border-[#2563EB] bg-blue-50/40 ring-1 ring-blue-500/15'
                      : 'border-[#E2E8F0] bg-white hover:border-slate-300'
                  )}
                >
                  <label className="flex items-center gap-2.5 cursor-pointer select-none">
                    <input
                      type="checkbox"
                      checked={item.checked}
                      onChange={(e) => item.onToggle(e.target.checked)}
                      className="w-4 h-4 rounded accent-[#2563EB] shrink-0"
                    />
                    <span
                      className={cn(
                        'text-[12.5px] font-semibold',
                        item.checked ? 'text-[#2563EB]' : 'text-[#0F172A]'
                      )}
                    >
                      {item.label}
                    </span>
                  </label>

                  <select
                    value={item.value}
                    onChange={(e) => item.onSelect(e.target.value)}
                    className={cn(
                      'w-full px-2.5 py-1.5 bg-white border rounded-[7px] text-[12px] focus:outline-none focus:border-[#2563EB]',
                      item.checked ? 'border-blue-200 text-[#0F172A]' : 'border-[#E2E8F0] text-[#64748B]'
                    )}
                  >
                    {item.options.map((opt) => (
                      <option key={opt.value} value={opt.value}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                </div>
              ))}
            </div>
          </div>
        </div>

        {/* Leakage-safe bottom bar matching screenshot */}
        <div className="mt-3 px-4 py-3 rounded-[9px] bg-slate-50 border border-[#E2E8F0] text-[12px] text-[#475569] leading-relaxed">
          <strong className="text-[#0F172A]">Leakage-safe:</strong> every fitted step (imputer, encoder, scaler, resampler) learns from the training split only. It is then saved with the model, so production predictions are prepared exactly the same way.
        </div>
      </div>

      {/* Optional collapsible Advanced Per-Column Overrides */}
      <div className="bg-white border border-[#E2E8F0] rounded-[12px] overflow-hidden">
        <button
          type="button"
          onClick={() => setShowAdvanced((s) => !s)}
          className="w-full px-5 py-3 flex items-center justify-between text-[12.5px] font-semibold text-[#334155] hover:bg-slate-50"
        >
          <span>Advanced per-column preprocessing overrides</span>
          {showAdvanced ? <ChevronUp className="w-4 h-4 text-slate-400" /> : <ChevronDown className="w-4 h-4 text-slate-400" />}
        </button>
        {showAdvanced && (
          <div className="p-4 border-t border-[#E2E8F0]">
            <PreprocessingTab />
          </div>
        )}
      </div>
    </div>
  );
}
