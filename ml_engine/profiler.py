from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from scipy import stats


def _cramers_v(x: pd.Series, y: pd.Series) -> float:
    ct = pd.crosstab(x, y)
    if ct.size == 0 or min(ct.shape) < 2:
        return 0.0
    chi2 = stats.chi2_contingency(ct)[0]
    n = ct.sum().sum()
    return float(np.sqrt(chi2 / (n * (min(ct.shape) - 1)))) if n > 0 else 0.0


def _correlation_ratio(categories: pd.Series, values: pd.Series) -> float:
    valid = pd.DataFrame({"c": categories, "v": values}).dropna()
    if len(valid) < 3 or valid["c"].nunique() < 2:
        return 0.0
    grand_mean = valid["v"].mean()
    ss_total = float(((valid["v"] - grand_mean) ** 2).sum())
    if ss_total == 0:
        return 0.0
    ss_between = float(
        valid.groupby("c")["v"].apply(lambda g: len(g) * (g.mean() - grand_mean) ** 2).sum()
    )
    return float(np.sqrt(max(0.0, ss_between / ss_total)))


def _discrete_mutual_info(x: pd.Series, y: pd.Series, bins: int = 8) -> float:
    """Normalized mutual information proxy in [0, 1] using quantile binning for numeric series."""
    valid = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(valid) < 6:
        return 0.0
    xs = pd.qcut(valid["x"], q=min(bins, valid["x"].nunique()), duplicates="drop").astype(str) if pd.api.types.is_numeric_dtype(valid["x"]) and valid["x"].nunique() > bins else valid["x"].astype(str)
    ys = pd.qcut(valid["y"], q=min(bins, valid["y"].nunique()), duplicates="drop").astype(str) if pd.api.types.is_numeric_dtype(valid["y"]) and valid["y"].nunique() > bins else valid["y"].astype(str)
    ct = pd.crosstab(xs, ys).to_numpy(dtype=float)
    n = ct.sum()
    if n <= 0:
        return 0.0
    pxy = ct / n
    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)
    nz = pxy > 0
    mi = float(np.sum(pxy[nz] * np.log(pxy[nz] / (px @ py)[nz])))
    hx = float(-np.sum(px[px > 0] * np.log(px[px > 0])))
    hy = float(-np.sum(py[py > 0] * np.log(py[py > 0])))
    denom = max(1e-9, min(hx, hy))
    return float(np.clip(mi / denom, 0.0, 1.0))


def _looks_like_identifier(col_name: str, series: pd.Series, total_rows: int) -> bool:
    low = col_name.lower()
    if low == "id" or low.endswith("_id") or low.endswith("uuid") or low.startswith("id_"):
        return True
    if not pd.api.types.is_numeric_dtype(series) and total_rows >= 20:
        uniq_ratio = series.nunique(dropna=True) / max(1, total_rows)
        if uniq_ratio >= 0.95:
            return True
    return False


def profile_dataframe(
    df: pd.DataFrame,
    target_column: str,
    corr_method: str = "pearson",
    excluded_columns: list[str] | None = None,
    corr_threshold: float = 0.85,
) -> dict[str, Any]:
    """
    Dynamic deterministic EDA, association analysis, mutual information, VIF,
    multicollinearity, leakage detection, and transparent data quality score.
    Zero hardcoded dataset/column names.
    """
    if df.empty:
        return {
            "rows": 0,
            "columns": int(df.shape[1]),
            "duplicates": 0,
            "missing_cells": 0,
            "total_outliers": 0,
            "numeric_count": 0,
            "categorical_count": 0,
            "constant_columns": 0,
            "near_constant_columns": 0,
            "quality_score": {"total": 0, "completeness": 0, "uniqueness": 0, "validity": 0, "readiness": 0},
            "column_profiles": [],
            "target_associations": [],
            "high_correlation_pairs": [],
            "vif_scores": [],
            "leakage_findings": [],
        }

    excluded = set(excluded_columns or [])
    total_rows = int(len(df))
    total_cols = int(df.shape[1])
    duplicates = int(df.duplicated().sum())
    missing_cells = int(df.isna().sum().sum())

    columns_meta: list[dict[str, Any]] = []
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    total_outliers = 0
    constant_cols = 0
    near_constant_cols = 0

    for col in df.columns:
        s = df[col]
        is_num = pd.api.types.is_numeric_dtype(s)
        miss = int(s.isna().sum())
        miss_pct = round((miss / total_rows) * 100.0, 2)
        uniq = int(s.nunique(dropna=True))
        if uniq <= 1:
            constant_cols += 1
        elif total_rows >= 10:
            top_freq = float(s.value_counts(normalize=True, dropna=True).iloc[0]) if s.notna().any() else 1.0
            if top_freq >= 0.95:
                near_constant_cols += 1

        is_id = _looks_like_identifier(col, s, total_rows)
        entry: dict[str, Any] = {
            "name": col,
            "kind": "numeric" if is_num else "categorical",
            "dtype": str(s.dtype),
            "missing_count": miss,
            "missing_pct": miss_pct,
            "unique_count": uniq,
            "is_identifier_like": is_id,
            "is_constant": uniq <= 1,
            "outlier_count": 0,
            "outlier_pct": 0.0,
        }

        if is_num:
            numeric_cols.append(col)
            vals = s.dropna().astype(float)
            if len(vals) > 0:
                q1, med, q3 = np.percentile(vals, [25, 50, 75])
                iqr = q3 - q1
                low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                outliers = int(((vals < low) | (vals > high)).sum())
                total_outliers += outliers
                entry.update(
                    {
                        "mean": round(float(vals.mean()), 4),
                        "std": round(float(vals.std(ddof=1)), 4) if len(vals) > 1 else 0.0,
                        "min": round(float(vals.min()), 4),
                        "q1": round(float(q1), 4),
                        "median": round(float(med), 4),
                        "q3": round(float(q3), 4),
                        "max": round(float(vals.max()), 4),
                        "iqr": round(float(iqr), 4),
                        "skewness": round(float(vals.skew()), 4) if len(vals) > 2 else 0.0,
                        "kurtosis": round(float(vals.kurt()), 4) if len(vals) > 3 else 0.0,
                        "outlier_count": outliers,
                        "outlier_pct": round((outliers / total_rows) * 100.0, 2),
                    }
                )
        else:
            categorical_cols.append(col)
            top = s.value_counts(dropna=True).head(6)
            entry["top_values"] = [{"value": str(k), "count": int(v)} for k, v in top.items()]

        columns_meta.append(entry)

    # Type-aware target associations
    target_associations: list[dict[str, Any]] = []
    if target_column and target_column in df.columns:
        t_is_num = pd.api.types.is_numeric_dtype(df[target_column])
        for col in df.columns:
            if col == target_column:
                continue
            c_is_num = pd.api.types.is_numeric_dtype(df[col])
            mi_score = _discrete_mutual_info(df[col], df[target_column])

            if _looks_like_identifier(col, df[col], total_rows) and t_is_num and not c_is_num:
                extracted = pd.to_numeric(df[col].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
                valid = pd.DataFrame({"x": extracted, "y": df[target_column]}).dropna()
                if len(valid) > 5 and valid["x"].nunique() > 3:
                    val = float(stats.spearmanr(valid["x"], valid["y"]).statistic)
                    m = "Ordinal ID Spearman ρ (leakage check)"
                else:
                    val, m = 0.0, "Identifier (high cardinality)"
            elif c_is_num and t_is_num:
                valid = df[[col, target_column]].dropna()
                if len(valid) > 3 and valid[col].nunique() > 1 and valid[target_column].nunique() > 1:
                    if corr_method == "spearman":
                        val = float(stats.spearmanr(valid[col], valid[target_column]).statistic)
                        m = "Spearman ρ"
                    elif corr_method == "kendall":
                        val = float(stats.kendalltau(valid[col], valid[target_column]).statistic)
                        m = "Kendall τ"
                    elif corr_method == "mutual_info":
                        val, m = mi_score, "Mutual Information (norm.)"
                    else:
                        val = float(stats.pearsonr(valid[col], valid[target_column]).statistic)
                        m = "Pearson r"
                else:
                    val, m = 0.0, "Constant/insufficient"
            elif not c_is_num and not t_is_num:
                val, m = _cramers_v(df[col].fillna("NULL"), df[target_column].fillna("NULL")), "Cramér's V"
            else:
                cat_c = col if not c_is_num else target_column
                num_c = target_column if not c_is_num else col
                if df[cat_c].nunique(dropna=True) == 2:
                    codes = pd.Categorical(df[cat_c]).codes
                    valid = pd.DataFrame({"x": codes, "y": df[num_c]}).loc[codes >= 0].dropna()
                    val = float(stats.pearsonr(valid["x"], valid["y"]).statistic) if len(valid) > 3 and valid["x"].nunique() > 1 else 0.0
                    m = "Point-biserial r"
                else:
                    val, m = _correlation_ratio(df[cat_c], df[num_c]), "Correlation ratio (η)"

            if not np.isfinite(val):
                val = 0.0
            score = round(abs(val), 4)
            target_associations.append(
                {
                    "feature": col,
                    "score": score,
                    "signed_value": round(val, 4),
                    "mutual_info": round(mi_score, 4),
                    "method": m,
                    "risk": "High" if score >= 0.7 else "Medium" if score >= 0.35 else "Low",
                }
            )
    target_associations.sort(key=lambda x: x["score"], reverse=True)

    # Feature-to-feature high correlation / redundancy pairs (numeric pairs)
    num_feat_cols = [c for c in numeric_cols if c != target_column and c not in excluded]
    high_corr_pairs: list[dict[str, Any]] = []
    for i in range(len(num_feat_cols)):
        for j in range(i + 1, len(num_feat_cols)):
            a, b = num_feat_cols[i], num_feat_cols[j]
            valid = df[[a, b]].dropna()
            if len(valid) < 4 or valid[a].nunique() < 2 or valid[b].nunique() < 2:
                continue
            if corr_method == "spearman":
                r = float(stats.spearmanr(valid[a], valid[b]).statistic)
                pair_method = "Spearman ρ"
            elif corr_method == "kendall":
                r = float(stats.kendalltau(valid[a], valid[b]).statistic)
                pair_method = "Kendall τ"
            elif corr_method == "mutual_info":
                r = float(_discrete_mutual_info(valid[a], valid[b]))
                pair_method = "Mutual Information (norm.)"
            else:
                r = float(stats.pearsonr(valid[a], valid[b]).statistic)
                pair_method = "Pearson r"
            if np.isfinite(r) and abs(r) >= corr_threshold:
                high_corr_pairs.append(
                    {
                        "feature_a": a,
                        "feature_b": b,
                        "correlation": round(r, 4),
                        "method": pair_method,
                        "risk": "High" if abs(r) >= 0.9 else "Moderate",
                    }
                )
    high_corr_pairs.sort(key=lambda x: abs(x["correlation"]), reverse=True)

    # VIF for numeric non-target features
    vif_scores: list[dict[str, Any]] = []
    if len(num_feat_cols) >= 2:
        X = df[num_feat_cols].copy()
        for c in num_feat_cols:
            X[c] = pd.to_numeric(X[c], errors="coerce").fillna(X[c].median())
        # Drop zero-variance columns before matrix inversion
        keep = [c for c in num_feat_cols if X[c].std(ddof=0) > 1e-9]
        if len(keep) >= 2:
            corr_mat = X[keep].corr().values + np.eye(len(keep)) * 1e-6
            try:
                inv = np.linalg.inv(corr_mat)
                for idx, c in enumerate(keep):
                    vif_val = float(np.clip(inv[idx, idx], 1.0, 99.0))
                    vif_scores.append(
                        {
                            "feature": c,
                            "vif": round(vif_val, 3),
                            "severity": "High" if vif_val >= 10 else "Moderate" if vif_val >= 5 else "Low",
                        }
                    )
            except np.linalg.LinAlgError:
                pass

    # Dynamic leakage detection (no hardcoded column names!)
    leakage_findings: list[dict[str, Any]] = []
    col_map = {c["name"]: c for c in columns_meta}
    for item in target_associations:
        feat = item["feature"]
        if feat in excluded:
            continue
        meta = col_map.get(feat, {})
        if meta.get("is_identifier_like") and item["score"] >= 0.65:
            leakage_findings.append(
                {
                    "feature": feat,
                    "type": "Identifier-order Leakage",
                    "severity": "High",
                    "metric": item["score"],
                    "message": f"Identifier-like column '{feat}' shows strong association ({item['score']:.3f}) with '{target_column}'. Review whether it encodes target or collection order.",
                }
            )
        elif item["score"] >= 0.92:
            leakage_findings.append(
                {
                    "feature": feat,
                    "type": "Suspicious Near-Target Proxy",
                    "severity": "High",
                    "metric": item["score"],
                    "message": f"Feature '{feat}' has unusually high association ({item['score']:.3f}) with '{target_column}'. Verify it is not a derived or post-outcome feature.",
                }
            )
        elif item["score"] >= 0.45 and not meta.get("is_identifier_like"):
            leakage_findings.append(
                {
                    "feature": feat,
                    "type": "Strong Association Timing Review",
                    "severity": "Medium",
                    "metric": item["score"],
                    "message": f"Feature '{feat}' strongly associates ({item['score']:.3f}) with '{target_column}'. Confirm availability at inference time.",
                }
            )

    missing_cell_pct = (missing_cells / max(1, total_rows * total_cols)) * 100.0
    dup_pct = (duplicates / max(1, total_rows)) * 100.0
    avg_outlier_pct = (total_outliers / max(1, total_rows * max(1, len(numeric_cols)))) * 100.0
    completeness = float(np.clip(100.0 - missing_cell_pct * 2.5, 0, 100))
    uniqueness = float(np.clip(100.0 - dup_pct * 5.0, 0, 100))
    validity = float(np.clip(100.0 - avg_outlier_pct * 3.5, 0, 100))
    high_leak_count = sum(1 for f in leakage_findings if f["severity"] == "High")
    readiness = float(np.clip(100.0 - constant_cols * 15.0 - near_constant_cols * 5.0 - high_leak_count * 14.0, 0, 100))
    total_quality = round(completeness * 0.35 + uniqueness * 0.20 + validity * 0.20 + readiness * 0.25)

    return {
        "rows": total_rows,
        "columns": total_cols,
        "duplicates": duplicates,
        "missing_cells": missing_cells,
        "total_outliers": total_outliers,
        "numeric_count": len(numeric_cols),
        "categorical_count": len(categorical_cols),
        "constant_columns": constant_cols,
        "near_constant_columns": near_constant_cols,
        "quality_score": {
            "total": int(total_quality),
            "completeness": round(completeness),
            "uniqueness": round(uniqueness),
            "validity": round(validity),
            "readiness": round(readiness),
        },
        "column_profiles": columns_meta,
        "target_associations": target_associations,
        "high_correlation_pairs": high_corr_pairs,
        "vif_scores": vif_scores,
        "leakage_findings": leakage_findings,
    }
