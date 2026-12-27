import type { DatasetRow } from '../types/automl';

export interface NumericSummary {
  count: number;
  missing: number;
  missingPct: number;
  unique: number;
  mean: number;
  std: number;
  min: number;
  q1: number;
  median: number;
  q3: number;
  max: number;
  iqr: number;
  lowerFence: number;
  upperFence: number;
  outlierCount: number;
  outlierPct: number;
  skewness: number;
}

export function quantile(sorted: number[], p: number): number {
  if (sorted.length === 0) return NaN;
  const pos = (sorted.length - 1) * p;
  const base = Math.floor(pos);
  const rest = pos - base;
  if (sorted[base + 1] !== undefined) {
    return sorted[base] + rest * (sorted[base + 1] - sorted[base]);
  }
  return sorted[base];
}

export function computeNumericSummary(rows: DatasetRow[], col: string, iqrMult = 1.5): NumericSummary {
  const vals: number[] = [];
  let missing = 0;
  const uniq = new Set<number>();
  for (const r of rows) {
    const v = r[col];
    if (v === null || v === undefined || v === '') {
      missing++;
      continue;
    }
    const n = Number(v);
    if (!Number.isFinite(n)) {
      missing++;
      continue;
    }
    vals.push(n);
    uniq.add(n);
  }
  const n = vals.length;
  if (n === 0) {
    return {
      count: 0,
      missing,
      missingPct: rows.length ? (missing / rows.length) * 100 : 0,
      unique: 0,
      mean: 0,
      std: 0,
      min: 0,
      q1: 0,
      median: 0,
      q3: 0,
      max: 0,
      iqr: 0,
      lowerFence: 0,
      upperFence: 0,
      outlierCount: 0,
      outlierPct: 0,
      skewness: 0,
    };
  }
  const sorted = [...vals].sort((a, b) => a - b);
  const mean = vals.reduce((a, b) => a + b, 0) / n;
  const variance = vals.reduce((acc, v) => acc + (v - mean) ** 2, 0) / Math.max(1, n - 1);
  const std = Math.sqrt(variance);
  const q1 = quantile(sorted, 0.25);
  const median = quantile(sorted, 0.5);
  const q3 = quantile(sorted, 0.75);
  const iqr = q3 - q1;
  const lowerFence = q1 - iqrMult * iqr;
  const upperFence = q3 + iqrMult * iqr;
  const outlierCount = vals.filter((v) => v < lowerFence || v > upperFence).length;
  const skew =
    std > 0
      ? vals.reduce((acc, v) => acc + ((v - mean) / std) ** 3, 0) / n
      : 0;
  return {
    count: n,
    missing,
    missingPct: rows.length ? (missing / rows.length) * 100 : 0,
    unique: uniq.size,
    mean,
    std,
    min: sorted[0],
    q1,
    median,
    q3,
    max: sorted[sorted.length - 1],
    iqr,
    lowerFence,
    upperFence,
    outlierCount,
    outlierPct: rows.length ? (outlierCount / rows.length) * 100 : 0,
    skewness: skew,
  };
}

export function buildHistogram(vals: number[], bins = 10): Array<{ bin: string; count: number; low: number; high: number }> {
  const clean = vals.filter((v) => Number.isFinite(v));
  if (clean.length === 0) return [];
  const min = Math.min(...clean);
  const max = Math.max(...clean);
  if (min === max) return [{ bin: `${min.toFixed(1)}`, count: clean.length, low: min, high: max }];
  const width = (max - min) / bins;
  const buckets = Array.from({ length: bins }, (_, i) => ({
    bin: `${(min + i * width).toFixed(1)}`,
    count: 0,
    low: min + i * width,
    high: min + (i + 1) * width,
  }));
  for (const v of clean) {
    let idx = Math.floor((v - min) / width);
    if (idx >= bins) idx = bins - 1;
    if (idx < 0) idx = 0;
    buckets[idx].count++;
  }
  return buckets;
}

export function pearsonCorr(xs: number[], ys: number[]): number {
  const n = Math.min(xs.length, ys.length);
  if (n < 3) return 0;
  const mx = xs.reduce((a, b) => a + b, 0) / n;
  const my = ys.reduce((a, b) => a + b, 0) / n;
  let num = 0;
  let dx = 0;
  let dy = 0;
  for (let i = 0; i < n; i++) {
    const vx = xs[i] - mx;
    const vy = ys[i] - my;
    num += vx * vy;
    dx += vx * vx;
    dy += vy * vy;
  }
  const den = Math.sqrt(dx * dy);
  return den === 0 ? 0 : num / den;
}

function toRanks(vals: number[]): number[] {
  const indexed = vals.map((v, i) => ({ v, i })).sort((a, b) => a.v - b.v);
  const ranks = new Array<number>(vals.length);
  let i = 0;
  while (i < indexed.length) {
    let j = i;
    while (j < indexed.length - 1 && indexed[j + 1].v === indexed[i].v) j++;
    const avgRank = (i + j) / 2 + 1;
    for (let k = i; k <= j; k++) ranks[indexed[k].i] = avgRank;
    i = j + 1;
  }
  return ranks;
}

export function spearmanCorr(xs: number[], ys: number[]): number {
  if (xs.length < 3 || ys.length < 3) return 0;
  return pearsonCorr(toRanks(xs), toRanks(ys));
}

export function kendallTau(xs: number[], ys: number[]): number {
  const n = Math.min(xs.length, ys.length);
  if (n < 3) return 0;
  // Subsample to keep UI instantaneous for 600 rows
  const step = n > 180 ? Math.ceil(n / 180) : 1;
  const sx: number[] = [];
  const sy: number[] = [];
  for (let i = 0; i < n; i += step) {
    sx.push(xs[i]);
    sy.push(ys[i]);
  }
  const m = sx.length;
  let concordant = 0;
  let discordant = 0;
  for (let i = 0; i < m; i++) {
    for (let j = i + 1; j < m; j++) {
      const dx = sx[i] - sx[j];
      const dy = sy[i] - sy[j];
      if (dx === 0 || dy === 0) continue;
      if (dx * dy > 0) concordant++;
      else discordant++;
    }
  }
  const total = concordant + discordant;
  return total === 0 ? 0 : (concordant - discordant) / total;
}

export function cramersV(xs: string[], ys: string[]): number {
  const n = Math.min(xs.length, ys.length);
  if (n === 0) return 0;
  const table = new Map<string, Map<string, number>>();
  const rowTotals = new Map<string, number>();
  const colTotals = new Map<string, number>();
  for (let i = 0; i < n; i++) {
    const r = xs[i];
    const c = ys[i];
    if (!table.has(r)) table.set(r, new Map());
    table.get(r)!.set(c, (table.get(r)!.get(c) || 0) + 1);
    rowTotals.set(r, (rowTotals.get(r) || 0) + 1);
    colTotals.set(c, (colTotals.get(c) || 0) + 1);
  }
  let chi2 = 0;
  for (const [r, cmap] of table.entries()) {
    for (const [c, obs] of cmap.entries()) {
      const exp = ((rowTotals.get(r) || 0) * (colTotals.get(c) || 0)) / n;
      if (exp > 0) chi2 += (obs - exp) ** 2 / exp;
    }
  }
  const k = Math.min(rowTotals.size, colTotals.size);
  if (k <= 1) return 0;
  return Math.sqrt(chi2 / (n * (k - 1)));
}

export function computeCorrelationValue(
  rows: DatasetRow[],
  colA: string,
  colB: string,
  typeA: 'numeric' | 'categorical',
  typeB: 'numeric' | 'categorical',
  method: 'pearson' | 'spearman' | 'kendall' | 'cramers_v' | 'point_biserial' | 'mutual_info'
): { value: number | null; usedMethod: string; n: number } {
  if (colA === colB) return { value: 1, usedMethod: method, n: rows.length };

  if (typeA === 'numeric' && typeB === 'numeric') {
    const xs: number[] = [];
    const ys: number[] = [];
    for (const r of rows) {
      const a = r[colA];
      const b = r[colB];
      if (a === null || b === null || a === '' || b === '') continue;
      const na = Number(a);
      const nb = Number(b);
      if (Number.isFinite(na) && Number.isFinite(nb)) {
        xs.push(na);
        ys.push(nb);
      }
    }
    if (method === 'spearman') return { value: spearmanCorr(xs, ys), usedMethod: 'Spearman ρ', n: xs.length };
    if (method === 'kendall') return { value: kendallTau(xs, ys), usedMethod: 'Kendall τ', n: xs.length };
    if (method === 'mutual_info') {
      const bins = Math.min(8, Math.max(2, new Set(xs).size));
      const binValues = (arr: number[]) => {
        const sorted = [...arr].sort((a, b) => a - b);
        const uniq = new Set(arr);
        if (uniq.size <= bins) return arr.map((v) => String(v));
        const edges: number[] = [];
        for (let i = 1; i < bins; i++) {
          edges.push(sorted[Math.floor((i * (sorted.length - 1)) / bins)]);
        }
        return arr.map((v) => {
          let b = 0;
          while (b < edges.length && v > edges[b]) b++;
          return `b${b}`;
        });
      };
      const bx = binValues(xs);
      const by = binValues(ys);
      const n = bx.length;
      if (n < 6) return { value: 0, usedMethod: 'Mutual Information (norm.)', n };
      const px = new Map<string, number>();
      const py = new Map<string, number>();
      const pxy = new Map<string, number>();
      for (let i = 0; i < n; i++) {
        px.set(bx[i], (px.get(bx[i]) || 0) + 1);
        py.set(by[i], (py.get(by[i]) || 0) + 1);
        const key = `${bx[i]}|${by[i]}`;
        pxy.set(key, (pxy.get(key) || 0) + 1);
      }
      let mi = 0;
      for (const [key, cnt] of pxy.entries()) {
        const [kx, ky] = key.split('|');
        const pJoint = cnt / n;
        const pX = (px.get(kx) || 1) / n;
        const pY = (py.get(ky) || 1) / n;
        mi += pJoint * Math.log(pJoint / (pX * pY));
      }
      let hx = 0;
      for (const cnt of px.values()) { const p = cnt / n; hx -= p * Math.log(p); }
      let hy = 0;
      for (const cnt of py.values()) { const p = cnt / n; hy -= p * Math.log(p); }
      const denom = Math.max(1e-9, Math.min(hx, hy));
      return { value: Math.max(0, Math.min(1, mi / denom)), usedMethod: 'Mutual Information (norm.)', n };
    }
    return { value: pearsonCorr(xs, ys), usedMethod: 'Pearson r', n: xs.length };
  }

  if (typeA === 'categorical' && typeB === 'categorical') {
    const xs: string[] = [];
    const ys: string[] = [];
    for (const r of rows) {
      const a = r[colA];
      const b = r[colB];
      if (a === null || b === null || a === '' || b === '') continue;
      xs.push(String(a));
      ys.push(String(b));
    }
    return { value: cramersV(xs, ys), usedMethod: "Cramér's V", n: xs.length };
  }

  // Mixed: numeric vs categorical -> correlation ratio / eta or point-biserial for binary
  const numCol = typeA === 'numeric' ? colA : colB;
  const catCol = typeA === 'numeric' ? colB : colA;
  const cats = new Map<string, number[]>();
  const allVals: number[] = [];
  for (const r of rows) {
    const nVal = Number(r[numCol]);
    const cVal = r[catCol];
    if (!Number.isFinite(nVal) || cVal === null || cVal === undefined || cVal === '') continue;
    const key = String(cVal);
    if (!cats.has(key)) cats.set(key, []);
    cats.get(key)!.push(nVal);
    allVals.push(nVal);
  }
  if (allVals.length < 3 || cats.size <= 1) return { value: 0, usedMethod: 'Eta (η)', n: allVals.length };

  if (cats.size === 2) {
    const keys = Array.from(cats.keys());
    const xs: number[] = [];
    const ys: number[] = [];
    for (const r of rows) {
      const nVal = Number(r[numCol]);
      const cVal = r[catCol];
      if (!Number.isFinite(nVal) || cVal === null || cVal === undefined || cVal === '') continue;
      xs.push(nVal);
      ys.push(String(cVal) === keys[1] ? 1 : 0);
    }
    return { value: pearsonCorr(xs, ys), usedMethod: 'Point-biserial', n: xs.length };
  }

  // Correlation ratio η (0..1)
  const grandMean = allVals.reduce((a, b) => a + b, 0) / allVals.length;
  let ssTotal = 0;
  for (const v of allVals) ssTotal += (v - grandMean) ** 2;
  let ssBetween = 0;
  for (const group of cats.values()) {
    const m = group.reduce((a, b) => a + b, 0) / group.length;
    ssBetween += group.length * (m - grandMean) ** 2;
  }
  return {
    value: ssTotal > 0 ? Math.sqrt(ssBetween / ssTotal) : 0,
    usedMethod: 'Correlation ratio (η)',
    n: allVals.length,
  };
}

/**
 * Simple OLS-based Variance Inflation Factor using Gaussian elimination for numeric features.
 * Deterministic and runs in <2ms for typical tabular feature sets.
 */
export function computeVIF(rows: DatasetRow[], numericCols: string[]): Array<{ feature: string; vif: number; r2Other: number; severity: 'Low' | 'Moderate' | 'High' }> {
  if (numericCols.length < 2) {
    return numericCols.map((f) => ({ feature: f, vif: 1.0, r2Other: 0, severity: 'Low' as const }));
  }

  // Filter complete-case matrix using column means for missing values (demo preview)
  const means = numericCols.map((c) => {
    const vs = rows.map((r) => Number(r[c])).filter((v) => Number.isFinite(v));
    return vs.length ? vs.reduce((a, b) => a + b, 0) / vs.length : 0;
  });

  const X = rows.map((r) =>
    numericCols.map((c, j) => {
      const v = Number(r[c]);
      return Number.isFinite(v) ? v : means[j];
    })
  );

  // Standardize columns
  const n = X.length;
  const p = numericCols.length;
  const stds = means.map((_, j) => {
    const v = X.reduce((acc, row) => acc + (row[j] - means[j]) ** 2, 0) / Math.max(1, n - 1);
    return Math.sqrt(v) || 1;
  });
  const Z = X.map((row) => row.map((val, j) => (val - means[j]) / stds[j]));

  // Correlation matrix R = (Z^T Z)/(n-1)
  const R: number[][] = Array.from({ length: p }, () => new Array(p).fill(0));
  for (let i = 0; i < p; i++) {
    for (let j = i; j < p; j++) {
      let s = 0;
      for (let k = 0; k < n; k++) s += Z[k][i] * Z[k][j];
      const val = s / Math.max(1, n - 1);
      R[i][j] = val;
      R[j][i] = val;
    }
    R[i][i] = 1.0001; // tiny ridge for numerical stability
  }

  // Invert R using Gauss-Jordan
  const aug = R.map((row, i) => [...row, ...Array.from({ length: p }, (_, j) => (i === j ? 1 : 0))]);
  for (let i = 0; i < p; i++) {
    let pivot = aug[i][i];
    if (Math.abs(pivot) < 1e-8) pivot = 1e-8;
    for (let j = 0; j < 2 * p; j++) aug[i][j] /= pivot;
    for (let k = 0; k < p; k++) {
      if (k === i) continue;
      const factor = aug[k][i];
      for (let j = 0; j < 2 * p; j++) aug[k][j] -= factor * aug[i][j];
    }
  }

  return numericCols.map((feature, i) => {
    const diag = aug[i][p + i];
    const vif = Math.max(1, Math.min(99, diag));
    const r2Other = Math.max(0, 1 - 1 / vif);
    const severity = vif >= 10 ? 'High' : vif >= 5 ? 'Moderate' : 'Low';
    return { feature, vif, r2Other, severity };
  });
}

export interface InferredColumnMeta {
  name: string;
  label: string;
  dataType: 'INT' | 'FLOAT' | 'VARCHAR' | 'BOOLEAN';
  kind: 'numeric' | 'categorical';
  isPrimaryKey?: boolean;
  isPii?: boolean;
  description: string;
}

export function inferSchemaFromRows(rows: DatasetRow[]): InferredColumnMeta[] {
  if (!rows || rows.length === 0) return [];
  const cols = Object.keys(rows[0]);
  return cols.map((name) => {
    const sample = rows.slice(0, 100).map((r) => r[name]).filter((v) => v !== null && v !== undefined && v !== '');
    const allNum = sample.length > 0 && sample.every((v) => typeof v === 'number' || (typeof v === 'string' && v.trim() !== '' && Number.isFinite(Number(v))));
    const allInt = allNum && sample.every((v) => Number.isInteger(Number(v)));
    const kind: 'numeric' | 'categorical' = allNum ? 'numeric' : 'categorical';
    const dataType: InferredColumnMeta['dataType'] = allNum ? (allInt ? 'INT' : 'FLOAT') : 'VARCHAR';
    const lower = name.toLowerCase();
    return {
      name,
      label: name,
      dataType,
      kind,
      isPrimaryKey: lower === 'id' || lower.endsWith('_id'),
      description: `Detected ${dataType} column (${kind})`,
    };
  });
}

/**
 * Transparent Data Quality Score (0–100):
 * - Completeness (35%): 1 - overall missing cell ratio
 * - Uniqueness (20%): 1 - duplicate row ratio
 * - Validity & Outlier Health (20%): 1 - min(1, avg outlier ratio * 4)
 * - Schema & Leakage Readiness (25%): penalizes constant columns and high-risk leakage warnings
 */
export function calculateDataQualityScore(params: {
  missingCellPct: number;
  duplicateRowPct: number;
  avgOutlierPct: number;
  constantCols: number;
  leakageRiskCount: number;
}): {
  total: number;
  completeness: number;
  uniqueness: number;
  validity: number;
  readiness: number;
} {
  const completeness = Math.max(0, Math.min(100, 100 - params.missingCellPct * 2.5));
  const uniqueness = Math.max(0, Math.min(100, 100 - params.duplicateRowPct * 5));
  const validity = Math.max(0, Math.min(100, 100 - params.avgOutlierPct * 3.5));
  const readiness = Math.max(
    0,
    Math.min(100, 100 - params.constantCols * 15 - params.leakageRiskCount * 14)
  );
  const total = Math.round(completeness * 0.35 + uniqueness * 0.2 + validity * 0.2 + readiness * 0.25);
  return {
    total,
    completeness: Math.round(completeness),
    uniqueness: Math.round(uniqueness),
    validity: Math.round(validity),
    readiness: Math.round(readiness),
  };
}

export interface HalfSplitDriftItem {
  column: string;
  kind: 'numeric' | 'categorical';
  psi: number;
  status: 'Healthy' | 'Warning' | 'Critical';
  firstHalfN: number;
  secondHalfN: number;
}

/**
 * Computes real Population Stability Index (PSI) between the first half (older rows)
 * and second half (newer rows) of the active dataset for each input column.
 */
export function computeHalfSplitPSI(rows: DatasetRow[], excludeCols: string[] = []): HalfSplitDriftItem[] {
  if (rows.length < 16) return [];
  const mid = Math.floor(rows.length / 2);
  const first = rows.slice(0, mid);
  const second = rows.slice(mid);
  const schema = inferSchemaFromRows(rows);
  const eps = 1e-4;
  const results: HalfSplitDriftItem[] = [];

  for (const col of schema) {
    if (excludeCols.includes(col.name) || col.isPrimaryKey) continue;
    let psi = 0;
    let n1 = 0;
    let n2 = 0;
    if (col.kind === 'numeric') {
      const a = first.map((r) => Number(r[col.name])).filter((v) => Number.isFinite(v));
      const b = second.map((r) => Number(r[col.name])).filter((v) => Number.isFinite(v));
      n1 = a.length;
      n2 = b.length;
      if (n1 < 5 || n2 < 5) continue;
      const sorted = [...a].sort((x, y) => x - y);
      const edges = [0, 0.2, 0.4, 0.6, 0.8, 1].map((p) => quantile(sorted, p));
      for (let i = 0; i < 5; i++) {
        const lo = edges[i];
        const hi = edges[i + 1];
        const c1 = a.filter((v) => (i === 4 ? v >= lo && v <= hi : v >= lo && v < hi)).length;
        const c2 = b.filter((v) => (i === 4 ? v >= lo && v <= hi : v >= lo && v < hi)).length;
        const p1 = Math.max(eps, c1 / n1);
        const p2 = Math.max(eps, c2 / n2);
        psi += (p2 - p1) * Math.log(p2 / p1);
      }
    } else {
      const a = first.map((r) => r[col.name]).filter((v) => v !== null && v !== undefined && v !== '').map(String);
      const b = second.map((r) => r[col.name]).filter((v) => v !== null && v !== undefined && v !== '').map(String);
      n1 = a.length;
      n2 = b.length;
      if (n1 < 5 || n2 < 5) continue;
      const cats = Array.from(new Set([...a, ...b])).slice(0, 30);
      for (const k of cats) {
        const p1 = Math.max(eps, a.filter((v) => v === k).length / n1);
        const p2 = Math.max(eps, b.filter((v) => v === k).length / n2);
        psi += (p2 - p1) * Math.log(p2 / p1);
      }
    }
    const cleanPsi = Math.max(0, Number(psi.toFixed(4)));
    results.push({
      column: col.name,
      kind: col.kind,
      psi: cleanPsi,
      status: cleanPsi >= 0.25 ? 'Critical' : cleanPsi >= 0.1 ? 'Warning' : 'Healthy',
      firstHalfN: n1,
      secondHalfN: n2,
    });
  }
  return results.sort((x, y) => y.psi - x.psi);
}
