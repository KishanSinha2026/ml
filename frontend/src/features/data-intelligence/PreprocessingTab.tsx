import { useMemo } from 'react';
import { RotateCcw, ShieldCheck } from 'lucide-react';
import { Badge, Button, Card, InfoBanner, MetricTile } from '../../components/ui/primitives';
import { computeNumericSummary, inferSchemaFromRows } from '../../utils/stats';
import { useAutoMLStore } from '../../stores/useAutoMLStore';
import type {
  EncodingMethod,
  ImputationMethod,
  OutlierMethod,
  OutlierTreatment,
  ScalingMethod,
  TransformMethod,
} from '../../types/automl';

export function PreprocessingTab() {
  const {
    datasetRows,
    mlCategory,
    targetColumn,
    prepConfigs,
    removeDuplicates,
    imbalanceMethod,
    excludedColumns,
    mcpPrepStatus,
    updateColumnPrep,
    setRemoveDuplicates,
    resetPrepConfigs,
    setImbalanceMethod,
  } = useAutoMLStore();

  const schemaCols = useMemo(() => inferSchemaFromRows(datasetRows), [datasetRows]);
  const rows = Object.values(prepConfigs);

  const previewStats = useMemo(() => {
    let missingBefore = 0;
    let missingAfter = 0;
    let outliersBefore = 0;
    let outliersAfter = 0;
    let encodedExpansion = 0;
    const seen = new Set<string>();
    let realDuplicates = 0;
    for (const r of datasetRows) {
      const k = JSON.stringify(r);
      if (seen.has(k)) realDuplicates++;
      else seen.add(k);
    }
    let rowsAffected = removeDuplicates ? realDuplicates : 0;

    for (const meta of schemaCols) {
      if (meta.name === targetColumn) continue;
      const cfg = prepConfigs[meta.name];
      const miss = datasetRows.filter((r) => r[meta.name] === null || r[meta.name] === undefined).length;
      missingBefore += miss;
      if (cfg && cfg.enabled && cfg.imputation !== 'none') {
        rowsAffected += miss;
      } else {
        missingAfter += miss;
      }

      if (meta.kind === 'numeric' && cfg) {
        const sum = computeNumericSummary(datasetRows, meta.name, cfg.outlierParam || 1.5);
        outliersBefore += sum.outlierCount;
        if (cfg.enabled && cfg.outlierTreatment !== 'keep') {
          rowsAffected += sum.outlierCount;
        } else {
          outliersAfter += sum.outlierCount;
        }
      }

      if (meta.kind === 'categorical' && cfg && cfg.enabled && !excludedColumns.includes(meta.name)) {
        if (cfg.encoding === 'onehot') {
          const uniq = new Set(datasetRows.map((r) => r[meta.name])).size;
          encodedExpansion += Math.max(0, uniq - 1);
        } else if (cfg.encoding === 'binary') {
          encodedExpansion += 1;
        }
      }
    }

    const activeRawCols = schemaCols.filter(
      (c) => c.name !== targetColumn && !excludedColumns.includes(c.name)
    ).length;

    return {
      originalDims: `${datasetRows.length} × ${schemaCols.length}`,
      preparedDims: `${removeDuplicates ? Math.max(0, datasetRows.length - realDuplicates) : datasetRows.length} × ${activeRawCols + encodedExpansion}`,
      missingBefore,
      missingAfter,
      outliersBefore,
      outliersAfter,
      encodedExpansion,
      rowsAffected,
    };
  }, [datasetRows, schemaCols, prepConfigs, removeDuplicates, excludedColumns]);

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-3 flex-wrap">
          <label className="inline-flex items-center gap-1.5 text-[12px] text-[#0F172A] cursor-pointer">
            <input
              type="checkbox"
              checked={removeDuplicates}
              onChange={(e) => setRemoveDuplicates(e.target.checked)}
              className="accent-[#2563EB]"
            />
            Remove duplicates
          </label>
          <Button variant="secondary" size="xs" onClick={resetPrepConfigs}>
            <RotateCcw className="w-3.5 h-3.5" /> Reset Plan
          </Button>
          {mcpPrepStatus && <Badge tone="green">MCP recommended configuration applied.</Badge>}
        </div>
        <Badge tone="green">
          <ShieldCheck className="w-3 h-3" /> Fit inside CV folds only (zero leakage)
        </Badge>
      </div>

      {/* Live Before/After Preparation Preview */}
      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5">
        <MetricTile label="Original Shape" value={previewStats.originalDims} />
        <MetricTile label="Prepared Shape" value={previewStats.preparedDims} tone="accent" sub={`+${previewStats.encodedExpansion} encoded cols`} />
        <MetricTile label="Missing (Before → After)" value={`${previewStats.missingBefore} → ${previewStats.missingAfter}`} tone={previewStats.missingAfter === 0 ? 'success' : 'warning'} />
        <MetricTile label="Outliers (Before → After)" value={`${previewStats.outliersBefore} → ${previewStats.outliersAfter}`} tone={previewStats.outliersAfter < previewStats.outliersBefore ? 'success' : 'warning'} />
        <MetricTile label="Rows Touched" value={previewStats.rowsAffected} sub="Imputed/capped/dedup" />
        <MetricTile label="Excluded Cols" value={excludedColumns.length} sub={excludedColumns.join(', ') || 'None'} />
      </div>

      <InfoBanner tone="blue">
        <strong>Leakage-Safe Pipeline:</strong> Target encoding uses out-of-fold computation; imputers, scalers, and outlier caps are fitted exclusively on training folds and applied to validation/test folds independently.
      </InfoBanner>

      {/* Transformation Configuration Table */}
      <Card className="overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-[12px]">
            <thead>
              <tr className="bg-slate-50 border-b border-[#E2E8F0] text-[10.5px] uppercase tracking-wider text-slate-500 font-semibold">
                <th className="px-2.5 py-2.5">On</th>
                <th className="px-3 py-2.5">Column & Issue</th>
                <th className="px-2 py-2.5">Imputation</th>
                <th className="px-2 py-2.5">Outlier Method / Action</th>
                <th className="px-2 py-2.5">Encoding</th>
                <th className="px-2 py-2.5">Scaling</th>
                <th className="px-2 py-2.5">Transform</th>
                <th className="px-3 py-2.5">Expected Impact</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((cfg) => {
                const isExcluded = excludedColumns.includes(cfg.column);
                const meta = schemaCols.find((c) => c.name === cfg.column);
                const isNum = meta?.kind === 'numeric';
                return (
                  <tr
                    key={cfg.column}
                    className={`border-b last:border-b-0 border-slate-100 ${isExcluded ? 'bg-slate-50/70 opacity-65' : ''}`}
                  >
                    <td className="px-2.5 py-2">
                      <input
                        type="checkbox"
                        checked={cfg.enabled}
                        onChange={(e) => updateColumnPrep(cfg.column, { enabled: e.target.checked })}
                      />
                    </td>
                    <td className="px-3 py-2 min-w-[165px]">
                      <div className="font-mono font-semibold text-[#0F172A] flex items-center gap-1.5">
                        {cfg.column}
                        {isExcluded && <Badge tone="slate">Excluded</Badge>}
                      </div>
                      <div className="text-[11px] text-slate-500 mt-0.5">{cfg.issue}</div>
                    </td>
                    <td className="px-2 py-2">
                      <select
                        value={cfg.imputation}
                        onChange={(e) => updateColumnPrep(cfg.column, { imputation: e.target.value as ImputationMethod })}
                        className="px-1.5 py-1 border rounded-[6px] text-[11.5px] bg-white"
                      >
                        <option value="none">None</option>
                        <option value="mean">Mean</option>
                        <option value="median">Median</option>
                        <option value="mode">Mode</option>
                        <option value="constant">Constant</option>
                        <option value="knn">KNN Impute</option>
                        <option value="ffill">Forward Fill</option>
                        <option value="bfill">Backward Fill</option>
                        <option value="drop_rows">Drop Rows</option>
                        <option value="drop_column">Drop Column</option>
                        <option value="missing_indicator">Missing Indicator</option>
                      </select>
                    </td>
                    <td className="px-2 py-2">
                      {isNum ? (
                        <div className="flex items-center gap-1">
                          <select
                            value={cfg.outlierMethod}
                            onChange={(e) => updateColumnPrep(cfg.column, { outlierMethod: e.target.value as OutlierMethod })}
                            className="px-1.5 py-1 border rounded-[6px] text-[11px] bg-white"
                          >
                            <option value="iqr">IQR</option>
                            <option value="zscore">Z-score</option>
                            <option value="modified_zscore">Mod Z</option>
                            <option value="percentile">Pct</option>
                          </select>
                          <select
                            value={cfg.outlierTreatment}
                            onChange={(e) => updateColumnPrep(cfg.column, { outlierTreatment: e.target.value as OutlierTreatment })}
                            className="px-1.5 py-1 border rounded-[6px] text-[11px] bg-white"
                          >
                            <option value="keep">Keep</option>
                            <option value="cap">Cap</option>
                            <option value="winsorize">Winsorize</option>
                            <option value="trim">Trim</option>
                            <option value="transform">Transform</option>
                            <option value="mark">Mark flag</option>
                          </select>
                        </div>
                      ) : (
                        <span className="text-[11px] text-slate-400">N/A (cat)</span>
                      )}
                    </td>
                    <td className="px-2 py-2">
                      {!isNum ? (
                        <select
                          value={cfg.encoding}
                          onChange={(e) => updateColumnPrep(cfg.column, { encoding: e.target.value as EncodingMethod })}
                          className="px-1.5 py-1 border rounded-[6px] text-[11.5px] bg-white"
                        >
                          <option value="none">None</option>
                          <option value="onehot">One-Hot</option>
                          <option value="ordinal">Ordinal</option>
                          <option value="frequency">Frequency</option>
                          <option value="target_oof">Target (OOF)</option>
                          <option value="binary">Binary</option>
                        </select>
                      ) : (
                        <span className="text-[11px] text-slate-400">Numeric</span>
                      )}
                    </td>
                    <td className="px-2 py-2">
                      {isNum ? (
                        <select
                          value={cfg.scaling}
                          onChange={(e) => updateColumnPrep(cfg.column, { scaling: e.target.value as ScalingMethod })}
                          className="px-1.5 py-1 border rounded-[6px] text-[11.5px] bg-white"
                        >
                          <option value="none">None</option>
                          <option value="standard">StandardScaler</option>
                          <option value="minmax">MinMaxScaler</option>
                          <option value="robust">RobustScaler</option>
                          <option value="maxabs">MaxAbsScaler</option>
                        </select>
                      ) : (
                        <span className="text-[11px] text-slate-400">—</span>
                      )}
                    </td>
                    <td className="px-2 py-2">
                      {isNum ? (
                        <select
                          value={cfg.transform}
                          onChange={(e) => updateColumnPrep(cfg.column, { transform: e.target.value as TransformMethod })}
                          className="px-1.5 py-1 border rounded-[6px] text-[11.5px] bg-white"
                        >
                          <option value="none">None</option>
                          <option value="log1p">Log (1+x)</option>
                          <option value="power">Power</option>
                          <option value="yeo_johnson">Yeo-Johnson</option>
                          <option value="box_cox">Box-Cox</option>
                        </select>
                      ) : (
                        <span className="text-[11px] text-slate-400">—</span>
                      )}
                    </td>
                    <td className="px-3 py-2 text-[11px] text-slate-600 min-w-[160px]">
                      {cfg.expectedImpact}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Card>

      {/* Class Imbalance section (context-aware) */}
      <Card className="p-3.5 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h4 className="text-[12.5px] font-semibold text-[#0F172A]">Class Imbalance Handling (Classification Only)</h4>
          <p className="text-[11.5px] text-[#64748B]">
            Resampling is strictly restricted to training folds — never validation or test datasets.
          </p>
        </div>
        <select
          value={imbalanceMethod}
          disabled={mlCategory !== 'classification'}
          onChange={(e) => setImbalanceMethod(e.target.value as typeof imbalanceMethod)}
          className="px-2.5 py-1.5 border rounded-[7px] text-[12px] bg-white disabled:opacity-50"
        >
          <option value="none">None (Active task: {mlCategory})</option>
          <option value="class_weight">Class Weighting</option>
          <option value="oversample">Random Oversampling</option>
          <option value="undersample">Random Undersampling</option>
          <option value="smote">SMOTE (Train folds only)</option>
          <option value="threshold">Decision Threshold Tuning</option>
        </select>
      </Card>
    </div>
  );
}
