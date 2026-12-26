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


def profile_dataframe(
    df: pd.DataFrame,
    target_column: str = "tenure_months",
    corr_method: str = "pearson",
    excluded_columns: list[str] | None = None,
) -> dict[str, Any]:
    """Deterministic EDA, correlation matrix, VIF, leakage warnings, and transparent data quality score."""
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

    for col in df.columns:
        s = df[col]
        is_num = pd.api.types.is_numeric_dtype(s)
        miss = int(s.isna().sum())
        miss_pct = round((miss / total_rows) * 100.0, 2) if total_rows else 0.0
        uniq = int(s.nunique(dropna=True))
        if uniq <= 1:
            constant_cols += 1

        entry: dict[str, Any] = {
            "name": col,
            "kind": "numeric" if is_num else "categorical",
            "dtype": str(s.dtype),
            "missing_count": miss,
            "missing_pct": miss_pct,
            "unique_count": uniq,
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
                        "mean": round(float(vals.mean()), 3),
                        "std": round(float(vals.std(ddof=1)), 3) if len(vals) > 1 else 0.0,
                        "min": round(float(vals.min()), 3),
                        "q1": round(float(q1), 3),
                        "median": round(float(med), 3),
                        "q3": round(float(q3), 3),
                        "max": round(float(vals.max()), 3),
                        "iqr": round(float(iqr), 3),
                        "skewness": round(float(vals.skew()), 3) if len(vals) > 2 else 0.0,
                        "outlier_count": outliers,
                        "outlier_pct": round((outliers / total_rows) * 100.0, 2) if total_rows else 0.0,
                    }
                )
        else:
            categorical_cols.append(col)
            top = s.value_counts(dropna=True).head(6)
            entry["top_values"] = [{"value": str(k), "count": int(v)} for k, v in top.items()]

        columns_meta.append(entry)

    # Target association (type-aware: never label-encode categoricals as Pearson)
    target_associations: list[dict[str, Any]] = []
    if target_column in df.columns:
        t_is_num = pd.api.types.is_numeric_dtype(df[target_column])
        for col in df.columns:
            if col == target_column:
                continue
            c_is_num = pd.api.types.is_numeric_dtype(df[col])
            if col == "customer_id" and t_is_num:
                # Check ordinal ID sequence vs target for identifier-order leakage
                try:
                    id_num = df[col].astype(str).str.extract(r"(\d+)")[0].astype(float)
                    valid = pd.DataFrame({"x": id_num, "y": df[target_column]}).dropna()
                    rho = float(abs(stats.spearmanr(valid["x"], valid["y"]).statistic)) if len(valid) > 5 else 0.0
                except Exception:
                    rho = 0.0
                target_associations.append(
                    {
                        "feature": col,
                        "score": round(rho, 3),
                        "method": "Ordinal ID Spearman ρ (leakage check)",
                        "risk": "High" if rho > 0.7 else "Medium" if rho > 0.35 else "Low",
                    }
                )
                continue

            if c_is_num and t_is_num:
                valid = df[[col, target_column]].dropna()
                if len(valid) > 3:
                    if corr_method == "spearman":
                        val = float(stats.spearmanr(valid[col], valid[target_column]).statistic)
                        m = "Spearman ρ"
                    elif corr_method == "kendall":
                        val = float(stats.kendalltau(valid[col], valid[target_column]).statistic)
                        m = "Kendall τ"
                    else:
                        val = float(stats.pearsonr(valid[col], valid[target_column]).statistic)
                        m = "Pearson r"
                else:
                    val, m = 0.0, "Pearson r"
            elif not c_is_num and not t_is_num:
                val, m = _cramers_v(df[col].fillna("NULL"), df[target_column].fillna("NULL")), "Cramér's V"
            else:
                cat_c = col if not c_is_num else target_column
                num_c = target_column if not c_is_num else col
                val, m = _correlation_ratio(df[cat_c], df[num_c]), "Correlation ratio (η)"

            if not np.isfinite(val):
                val = 0.0
            score = round(abs(val), 3)
            target_associations.append(
                {
                    "feature": col,
                    "score": score,
                    "signed_value": round(val, 3),
                    "method": m,
                    "risk": "High" if score > 0.7 else "Medium" if score > 0.35 else "Low",
                }
            )
    target_associations.sort(key=lambda x: x["score"], reverse=True)

    # VIF on numeric non-target features
    vif_cols = [c for c in numeric_cols if c != target_column]
    vif_scores: list[dict[str, Any]] = []
    if len(vif_cols) >= 2:
        X = df[vif_cols].copy()
        for c in vif_cols:
            X[c] = X[c].fillna(X[c].median())
        corr_mat = X.corr().values + np.eye(len(vif_cols)) * 1e-6
        try:
            inv = np.linalg.inv(corr_mat)
            for idx, c in enumerate(vif_cols):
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

    # Leakage diagnostics
    leakage_findings: list[dict[str, Any]] = []
    for item in target_associations:
        if item["feature"] == "customer_id" and item["score"] >= 0.7 and "customer_id" not in excluded:
            leakage_findings.append(
                {
                    "feature": "customer_id",
                    "type": "Identifier-order Leakage",
                    "severity": "High",
                    "metric": item["score"],
                    "message": "Sequential identifier strongly tracks the target ordering. Exclude unless verified available at inference time.",
                }
            )
        elif item["feature"] == "churned" and item["score"] >= 0.35 and "churned" not in excluded:
            leakage_findings.append(
                {
                    "feature": "churned",
                    "type": "Post-outcome Timing Check",
                    "severity": "Medium",
                    "metric": item["score"],
                    "message": "Strongest predictor; confirm whether churn status is known before prediction time.",
                }
            )

    # Transparent Data Quality Score (0–100)
    missing_cell_pct = (missing_cells / max(1, total_rows * total_cols)) * 100.0
    dup_pct = (duplicates / max(1, total_rows)) * 100.0
    avg_outlier_pct = (total_outliers / max(1, total_rows * max(1, len(numeric_cols)))) * 100.0
    completeness = float(np.clip(100.0 - missing_cell_pct * 2.5, 0, 100))
    uniqueness = float(np.clip(100.0 - dup_pct * 5.0, 0, 100))
    validity = float(np.clip(100.0 - avg_outlier_pct * 3.5, 0, 100))
    high_leak_count = sum(1 for f in leakage_findings if f["severity"] == "High")
    readiness = float(np.clip(100.0 - constant_cols * 15.0 - high_leak_count * 14.0, 0, 100))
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
        "quality_score": {
            "total": int(total_quality),
            "completeness": round(completeness),
            "uniqueness": round(uniqueness),
            "validity": round(validity),
            "readiness": round(readiness),
        },
        "column_profiles": columns_meta,
        "target_associations": target_associations,
        "vif_scores": vif_scores,
        "leakage_findings": leakage_findings,
    }
