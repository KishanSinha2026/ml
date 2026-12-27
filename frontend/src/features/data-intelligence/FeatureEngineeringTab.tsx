import { api } from '../../services/apiClient';
import { useState } from 'react';
import { Plus, ShieldCheck, Layers } from 'lucide-react';
import { Badge, Button, Card } from '../../components/ui/primitives';
import { inferSchemaFromRows } from '../../utils/stats';
import { useAutoMLStore, buildFeatureConfig } from '../../stores/useAutoMLStore';
import { cn } from '../../utils/cn';

const PRESETS = [
  { id: 'max_perf', label: 'Maximum Predictive Performance', desc: 'Retains interactions & engineered ratios' },
  { id: 'balanced', label: 'Balanced', desc: 'Drops ID leakage, keeps stable predictors' },
  { id: 'explainability', label: 'Explainability First', desc: 'Prefers direct business features, no PCA' },
  { id: 'minimal', label: 'Minimal Features', desc: 'Top-ranked concise subset only' },
] as const;

export function FeatureEngineeringTab() {
  const {
    datasetRows, selectedConnectionId, selectedSchema, selectedTable, selectedDatasetColumns, uploadedSnapshot,
    targetColumn,
    mlCategory,
    columnRoles,
    excludedColumns,
    prepConfigs,
    featureEng,
    featureSelectionMethod,
    selectionK, selectionThreshold, corrThreshold, fittedFeatures, backendHealth,
    featureSelectionPreset,
    pcaEnabled,
    pcaComponents,
    engineeredFeatures,
    setColumnRole,
    setFeatureSettings,
    toggleEngineeredFeature,
    addEngineeredFeature,
  } = useAutoMLStore();

  const [newName, setNewName] = useState('');
  const [newFormula, setNewFormula] = useState('');
  const [newType, setNewType] = useState<'arithmetic' | 'ratio' | 'interaction' | 'binning'>('ratio');

  const schemaCols = inferSchemaFromRows(datasetRows);
  const activeFeatures = schemaCols.filter(
    (c) => c.name !== targetColumn && !excludedColumns.includes(c.name)
  ).length;
  const enabledEngineered = engineeredFeatures.filter((f) => f.enabled).length;

  const activeSnapshotId =
    uploadedSnapshot &&
    uploadedSnapshot.connection === selectedConnectionId &&
    uploadedSnapshot.schema === selectedSchema &&
    uploadedSnapshot.table === selectedTable
      ? uploadedSnapshot.id
      : undefined;

  const [report, setReport] = useState<{ key: string; message: string; associations?: Awaited<ReturnType<typeof api.featureAssociations>> }>();
  const featureConfig = buildFeatureConfig({
    featureEng, engineeredFeatures, featureSelectionMethod, selectionK, selectionThreshold, pcaEnabled, pcaComponents, corrThreshold,
  });
  const source = {
    connection_id: selectedConnectionId,
    schema_name: selectedSchema,
    table_name: selectedTable,
    snapshot_id: activeSnapshotId,
    selected_columns: selectedDatasetColumns,
    target_column: targetColumn,
    excluded_columns: excludedColumns,
    prep_configs: prepConfigs,
    feature_engineering: featureConfig,
  };
  const requiresTargetForSelectedOperation =
    !['variance_threshold', 'correlation_filter', 'manual'].includes(featureSelectionMethod) ||
    (featureSelectionMethod === 'manual' && !pcaEnabled && !['clustering', 'anomaly_detection'].includes(mlCategory));
  const key = JSON.stringify([source, featureSelectionMethod, selectionK, selectionThreshold, corrThreshold, pcaEnabled, pcaComponents, newName, newFormula]);
  const preview = report?.key === key ? report : undefined;
  const setPreview = (message: string) => setReport({ key, message });
  const previewFeatures = async () => {
    try {
      const messages: string[] = [];
      let associations: Awaited<ReturnType<typeof api.featureAssociations>> | undefined;
      if (targetColumn) {
        associations = await api.featureAssociations({ ...source, corr_threshold: corrThreshold });
        messages.push('Target relevance: ' + associations.target_associations.map(a => a.feature + ': ' + a.score).join(', '));
      }
      if (featureSelectionMethod !== 'manual') {
        const result = await api.featurePreview('select', { ...source, method: featureSelectionMethod,
          problem_type: mlCategory === 'classification' ? 'classification' : 'regression',
          k: selectionK, threshold: selectionThreshold ?? 0, corr_threshold: corrThreshold });
        messages.push(`Selected ${result.selected_count}/${result.original_count}: ${result.selected_features?.join(', ')}. Removed: ${result.removed_features?.join(', ') || 'none'}. ${result.evidence} (${result.duration_ms} ms)`);
        messages.push('Scores: ' + Object.entries(result.feature_scores ?? {}).map(([name, score]) => name + ': ' + (score ?? 'undefined')).join(', '));
      }
      if (pcaEnabled) {
        const result = await api.featurePreview('pca-preview', { ...source, n_components: pcaComponents });
        messages.push('PCA explained variance: ' + result.total_explained_pct + '%');
      }
      setReport({ key, message: messages.join(' · ') || 'No operation selected.', associations });
    } catch (err) { setPreview(String(err)); }
  };

  const handleAddFeature = async () => {
    if (!newName.trim() || !newFormula.trim()) return;
    try {
      await api.featurePreview('validate-expression', {
        ...source, name: newName.trim().toLowerCase().replace(/\s+/g, '_'), expression: newFormula.trim(),
      });
      setPreview('Expression validated. Review for indirect target leakage.');
    } catch (err) { setPreview(String(err)); return; }
    addEngineeredFeature({
      id: `ef-${Date.now()}`,
      name: newName.trim().toLowerCase().replace(/\s+/g, '_'),
      formula: newFormula.trim(),
      type: newType,
      enabled: true,
      leakageSafe: false,
      note: 'Expression checked when added. Review indirect leakage before training.',
    });
    setNewName('');
    setNewFormula('');
  };

  return (
    <div className="space-y-4">
      {/* Selection Presets */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5">
        {PRESETS.map((p) => {
          const active = featureSelectionPreset === p.id;
          return (
            <button
              key={p.id}
              type="button"
              disabled title="Preset automation is not supported; select a method below"
              className={cn(
                'p-3 rounded-[9px] border text-left transition-all bg-white',
                active ? 'border-[#2563EB] ring-2 ring-blue-500/10' : 'border-[#E2E8F0] hover:border-slate-300'
              )}
            >
              <div className="text-[12.5px] font-semibold text-[#0F172A]">{p.label}</div>
              <div className="text-[11px] text-[#64748B] mt-0.5">{p.desc}</div>
            </button>
          );
        })}
      </div>

      {/* Method & Summary */}
      <Card className="p-3.5 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-3">
          <div>
            <label className="block text-[10.5px] uppercase font-semibold text-slate-500 mb-1">
              Selection Method
            </label>
            <select
              value={featureSelectionMethod}
              disabled={!!backendHealth?.training_dependency_error}
              onChange={(e) => setFeatureSettings({ featureSelectionMethod: e.target.value })}
              className="px-2.5 py-1.5 border rounded-[7px] text-[12px] bg-white"
            >
              <option value="manual">Manual + Correlation Review</option>
              <option value="variance_threshold">Variance Threshold</option>
              <option value="mutual_info">Mutual Information</option>
              <option value="select_k_best">SelectKBest</option>
              <option value="rfe">Recursive Feature Elimination (RFE)</option>
              <option value="lasso">L1-based (Lasso)</option>
              <option value="tree_based">Tree-based Importance</option>
              <option value="correlation_filter">Correlation Filter</option>
            </select>
          </div>
          <div className="flex items-center gap-2 pt-3 text-[12px]">
            <Badge tone="blue">{activeFeatures} base selected</Badge>
            <Badge tone="purple">+{enabledEngineered} engineered</Badge>
            <Badge tone="slate">{excludedColumns.length} excluded</Badge>
          </div>
        </div>
        <Badge tone="green">
          <ShieldCheck className="w-3 h-3" /> Final test set excluded from feature selection
        </Badge>
      </Card>

      {['select_k_best', 'mutual_info', 'tree_based', 'rfe'].includes(featureSelectionMethod) && (
        <label>Features to retain <input type="number" min={1} step={1} placeholder="Auto"
          value={selectionK ?? ''} onChange={e => setFeatureSettings({ selectionK: e.target.value ? Math.max(1, Math.floor(Number(e.target.value))) : undefined })} /></label>
      )}
      {featureSelectionMethod === 'variance_threshold' && (
        <label>Minimum variance <input type="number" min={0} step="any" value={selectionThreshold ?? 0}
          onChange={e => setFeatureSettings({ selectionThreshold: Math.max(0, Number(e.target.value)) })} /></label>
      )}
      {backendHealth?.training_dependency_error && <p role="alert">{backendHealth.training_dependency_error}</p>}
      <Button onClick={previewFeatures} disabled={!selectedTable || (requiresTargetForSelectedOperation && !targetColumn)}>
        Preview feature analysis
      </Button>
      {preview && <p role="status">Exploratory only, not fitted training results: {preview.message}</p>}
      {fittedFeatures && <p>Last fitted pipeline: {fittedFeatures.selected_features.join(', ')}.
        Outputs: {fittedFeatures.output_features.join(', ')}.
        {fittedFeatures.pca_cumulative?.length ? ' Cumulative PCA variance: ' + fittedFeatures.pca_cumulative.map(v => (v * 100).toFixed(2) + '%').join(', ') : ''}</p>}
      {!datasetRows.length && <p>Completeness: Not Evaluated</p>}
      {/* Feature Selection Table */}
      <Card className="overflow-hidden">
        <div className="px-3.5 py-2.5 border-b border-[#E2E8F0]">
          <h4 className="text-[13px] font-semibold text-[#0F172A]">Base Feature Selection Matrix</h4>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-[12px]">
            <thead>
              <tr className="bg-slate-50 border-b text-[10.5px] uppercase text-slate-500 font-semibold">
                <th className="px-3 py-2">Inc</th>
                <th className="px-3 py-2">Feature</th>
                <th className="px-2.5 py-2">Type</th>
                <th className="px-2.5 py-2">Completeness (Data Quality)</th>
                <th className="px-2.5 py-2">Redundancy</th>
                <th className="px-2.5 py-2">Leakage Risk</th>
                <th className="px-3 py-2">Recommendation</th>
              </tr>
            </thead>
            <tbody>
              {schemaCols.filter((c) => c.name !== targetColumn).map((col) => {
                const inc = !excludedColumns.includes(col.name) && columnRoles[col.name] !== 'Excluded';
                const isId = /(^id$|_id$|uuid)/i.test(col.name);
                const missFrac = datasetRows.length ? datasetRows.filter((r) => r[col.name] === null || r[col.name] === undefined || r[col.name] === '').length / datasetRows.length : 0;
                const completeness = Math.max(0, Math.round((1 - missFrac) * 100));
                const isConst = datasetRows.length > 0 && new Set(datasetRows.map((r) => String(r[col.name] ?? ''))).size <= 1;
                return (
                  <tr key={col.name} className={cn('border-b last:border-b-0 border-slate-100', !inc && 'bg-slate-50/70 opacity-70')}>
                    <td className="px-3 py-2">
                      <input
                        type="checkbox"
                        checked={inc}
                        onChange={() => setColumnRole(col.name, inc ? 'Excluded' : 'Feature')}
                      />
                    </td>
                    <td className="px-3 py-2 font-mono font-semibold">{col.name}</td>
                    <td className="px-2.5 py-2 text-slate-600 capitalize">{col.kind}</td>
                    <td className="px-2.5 py-2">
                      <div className="flex items-center gap-2">
                        <div className="w-20 h-1.5 bg-slate-100 rounded-full overflow-hidden">
                          <div className="h-full bg-[#2563EB]" style={{ width: `${completeness}%` }} />
                        </div>
                        <span className="font-mono text-[11px] tabular-nums">{datasetRows.length ? completeness + '%' : 'Not Evaluated'}</span>
                      </div>
                    </td>
                    <td className="px-2.5 py-2">
                      <Badge tone={isConst ? 'amber' : 'slate'}>
                        {isConst ? 'Constant' : !preview?.associations ? 'Not Evaluated' :
                          preview.associations.high_correlation_pairs.some(pair => [pair.feature_a, pair.feature_b].includes(col.name)) ? 'High correlation' : 'No flagged pair'}
                      </Badge>
                    </td>
                    <td className="px-2.5 py-2">
                      <Badge tone={isId ? 'red' : 'amber'}>
                        {isId ? 'Potential Leakage' : 'Requires Review'}
                      </Badge>
                    </td>
                    <td className="px-3 py-2 text-[11.5px] text-slate-600">
                      {isId ? 'Exclude identifier' : isConst ? 'Exclude constant' : 'Review correlation/leakage'}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Card>

      {/* Feature Creation + PCA */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        <Card className="xl:col-span-7 p-3.5 space-y-3">
          <div className="flex items-center justify-between">
            <h4 className="text-[13px] font-semibold text-[#0F172A]">Derived Feature Creation</h4>
            <Badge tone="amber">Requires Review</Badge>
          </div>
          <div className="space-y-2">
            {engineeredFeatures.map((f) => (
              <label key={f.id} className="flex items-start justify-between gap-2 p-2.5 rounded-[8px] border border-[#E2E8F0] hover:bg-slate-50 cursor-pointer">
                <div className="flex items-start gap-2 min-w-0">
                  <input type="checkbox" checked={f.enabled} onChange={() => toggleEngineeredFeature(f.id)} className="mt-1" />
                  <div className="min-w-0">
                    <div className="font-mono text-[12px] font-semibold text-[#0F172A] flex items-center gap-1.5">
                      {f.name}
                      <Badge tone="blue">{f.type}</Badge>
                    </div>
                    <div className="font-mono text-[11px] text-slate-500 mt-0.5 truncate">{f.formula}</div>
                    <div className="text-[11px] text-slate-500">{f.note}</div>
                  </div>
                </div>
                <Badge tone={f.leakageSafe ? 'green' : 'amber'}>{f.leakageSafe ? 'Validated' : 'Requires Review'}</Badge>
              </label>
            ))}
          </div>

          <div className="pt-2 border-t border-slate-100 grid grid-cols-1 md:grid-cols-4 gap-2">
            <input
              value={newName}
              onChange={(e) => setNewName(e.target.value)}
              placeholder="feature_name"
              className="px-2.5 py-1.5 border rounded-[7px] text-[12px] font-mono"
            />
            <input
              value={newFormula}
              onChange={(e) => setNewFormula(e.target.value)}
              placeholder="e.g. age / monthly_charges"
              className="md:col-span-2 px-2.5 py-1.5 border rounded-[7px] text-[12px] font-mono"
            />
            <div className="flex gap-1.5">
              <select
                value={newType}
                onChange={(e) => setNewType(e.target.value as typeof newType)}
                className="px-1.5 py-1.5 border rounded-[7px] text-[11px] bg-white"
              >
                <option value="ratio">ratio</option>
                <option value="arithmetic">arith</option>
                <option value="interaction">inter</option>
                <option value="binning">bin</option>
              </select>
              <Button variant="primary" size="xs" onClick={handleAddFeature}>
                <Plus className="w-3 h-3" /> Add
              </Button>
            </div>
          </div>
        </Card>

        <Card className="xl:col-span-5 p-3.5 space-y-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Layers className="w-4 h-4 text-[#2563EB]" />
              <h4 className="text-[13px] font-semibold text-[#0F172A]">Dimensionality Reduction (PCA)</h4>
            </div>
            <label className="inline-flex items-center gap-1.5 text-[12px] cursor-pointer">
              <input
                type="checkbox"
                checked={pcaEnabled}
                disabled={!!backendHealth?.training_dependency_error}
                onChange={(e) => setFeatureSettings({ pcaEnabled: e.target.checked })}
              />
              Enable
            </label>
          </div>
          <div className="flex items-center gap-3 text-[12px]">
            <span className="text-slate-600">Components:</span>
            <input
              type="range"
              min={2}
              max={5}
              value={pcaComponents}
              disabled={!pcaEnabled}
              onChange={(e) => setFeatureSettings({ pcaComponents: Number(e.target.value) })}
              className="flex-1"
            />
            <span className="font-mono font-bold text-[#2563EB]">{pcaComponents}</span>
          </div>
          <div className="rounded-[8px] border border-dashed border-[#CBD5E1] bg-slate-50/70 p-5 text-center text-[12px] text-[#64748B]">
            {pcaEnabled
              ? `PCA (${pcaComponents} components) is configured to fit strictly on the training fold during execution. Actual explained variance ratios are logged to MLflow after training.`
              : 'PCA is currently disabled. Enable PCA above to compress numeric features inside the training pipeline.'}
          </div>
          <p className="text-[11px] text-[#64748B]">
            PCA reduces interpretability — keep disabled for Explainability First workflows.
          </p>
        </Card>
      </div>
    </div>
  );
}
