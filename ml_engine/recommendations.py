from __future__ import annotations

from typing import Any


def generate_rule_recommendations(
    profile_report: dict[str, Any] | None = None,
    models: list[dict[str, Any]] | None = None,
    gap_threshold: float = 0.15,
    low_score_threshold: float = 0.25,
) -> list[dict[str, Any]]:
    """
    Generates deterministic rule-based recommendations strictly from measured EDA stats and real training metrics.
    Explicitly tagged source='deterministic_rule' (never falsely claims LLM output).
    """
    recs: list[dict[str, Any]] = []

    if profile_report:
        for finding in profile_report.get("leakage_findings", []):
            recs.append(
                {
                    "id": f"rule-leak-{finding['feature']}",
                    "stage": 4,
                    "category": "Leakage",
                    "severity": finding["severity"],
                    "title": f"Review & exclude {finding['feature']} ({finding['type']})",
                    "detectedIssue": finding["type"],
                    "evidence": f"Measured association score: {finding['metric']:.3f}. {finding['message']}",
                    "suggestedAction": f"Exclude '{finding['feature']}' from modeling features unless confirmed available at inference time.",
                    "expectedBenefit": "Reduces target leakage and produces realistic out-of-sample evaluation.",
                    "tradeOff": "Reported validation R² may decrease after removing proxy signal.",
                    "affectedConfig": f"Feature selection · {finding['feature']}",
                    "status": "pending",
                    "source": "deterministic_rule",
                    "mcpTool": "detect_data_leakage",
                    "applyPayload": {"type": "exclude_column", "column": finding["feature"]},
                }
            )

        for col in profile_report.get("column_profiles", []):
            if col.get("missing_count", 0) > 0 and col.get("kind") == "numeric":
                recs.append(
                    {
                        "id": f"rule-miss-{col['name']}",
                        "stage": 4,
                        "category": "Data Quality",
                        "severity": "Medium" if col["missing_pct"] >= 2 else "Low",
                        "title": f"Impute missing values in {col['name']} ({col['missing_pct']}%)",
                        "detectedIssue": f"{col['missing_count']} missing values detected in '{col['name']}'",
                        "evidence": f"Skewness={col.get('skewness', 0)}, Median={col.get('median', 0)}, Mean={col.get('mean', 0)}.",
                        "suggestedAction": "Apply Median imputation inside training folds only.",
                        "expectedBenefit": "Prevents dropped rows and stabilizes linear & tree models.",
                        "tradeOff": "Slightly lowers column variance on imputed entries.",
                        "affectedConfig": f"Preprocessing · {col['name']}",
                        "status": "pending",
                        "source": "deterministic_rule",
                        "mcpTool": "analyze_dataset_metadata",
                        "applyPayload": {"type": "set_imputation", "column": col["name"], "value": "median"},
                    }
                )
            if col.get("outlier_pct", 0) >= 1.5 and col.get("kind") == "numeric":
                recs.append(
                    {
                        "id": f"rule-out-{col['name']}",
                        "stage": 4,
                        "category": "Data Quality",
                        "severity": "Low",
                        "title": f"Review {col['outlier_count']} IQR outliers in {col['name']}",
                        "detectedIssue": f"{col['outlier_pct']}% of rows fall outside 1.5× IQR fences",
                        "evidence": f"Min={col.get('min')}, Q1={col.get('q1')}, Q3={col.get('q3')}, Max={col.get('max')}.",
                        "suggestedAction": "Consider IQR capping rather than row removal to preserve rare records.",
                        "expectedBenefit": "Reduces extreme leverage in linear regression and squared-error boosting.",
                        "tradeOff": "Compresses legitimate upper-tail magnitudes.",
                        "affectedConfig": f"Preprocessing · {col['name']}",
                        "status": "pending",
                        "source": "deterministic_rule",
                        "mcpTool": "analyze_dataset_metadata",
                        "applyPayload": {"type": "set_outlier", "column": col["name"], "value": "cap"},
                    }
                )

    if models:
        candidates = [m for m in models if not m.get("isBaseline")]
        overfit = [m for m in candidates if m.get("generalizationGap", 0) > gap_threshold]
        if overfit:
            top = overfit[0]
            recs.append(
                {
                    "id": f"rule-overfit-{top['algorithmId']}",
                    "stage": 7,
                    "category": "Overfitting",
                    "severity": "High",
                    "title": f"Regularize {top['name']} (gap={top['generalizationGap']:.2f})",
                    "detectedIssue": f"Measured Train R² ({top['trainR2']:.2f}) exceeds CV R² ({top['r2']:.3f}) by {top['generalizationGap']:.2f}",
                    "evidence": f"Gap exceeds configured heuristic review threshold ({gap_threshold:.2f}) across {len(top.get('foldScores', []))} CV folds (std ±{top['cvStd']:.3f}).",
                    "suggestedAction": "Lower tree max_depth to 6, raise min_samples_leaf to 5, and apply row subsampling (0.85). Retrain as a new run.",
                    "expectedBenefit": "May narrow generalization gap and improve cross-fold stability (gains not guaranteed).",
                    "tradeOff": "Training R² will decrease.",
                    "affectedConfig": "Training Config · Regularization",
                    "status": "pending",
                    "source": "deterministic_rule",
                    "mcpTool": "diagnose_overfitting",
                    "configDiff": [
                        {"key": "tree_max_depth", "before": str(top.get("hyperparameters", {}).get("max_depth", "current")), "after": "6"},
                        {"key": "tree_min_samples_leaf", "before": str(top.get("hyperparameters", {}).get("min_samples_leaf", "current")), "after": "5"},
                    ],
                    "applyPayload": {"type": "set_max_depth", "value": 6},
                }
            )
        best = max(candidates, key=lambda m: m.get("r2", -999), default=None)
        if best and best.get("r2", 0) < low_score_threshold:
            recs.append(
                {
                    "id": "rule-weak-signal",
                    "stage": 7,
                    "category": "Weak Predictive Signal",
                    "severity": "Medium",
                    "title": f"Low predictive signal across candidates (best R²={best['r2']:.3f})",
                    "detectedIssue": f"Best CV R² ({best['r2']:.3f}) is below configured threshold ({low_score_threshold:.2f})",
                    "evidence": f"Measured RMSE={best['rmse']:.2f}, MAE={best['mae']:.2f} on validation folds.",
                    "suggestedAction": "Add more informative features/joins, review target definition, or check data noise levels.",
                    "expectedBenefit": "Addresses bias / missing-signal ceiling rather than tuning variance alone.",
                    "tradeOff": "Requires additional feature engineering or source table joins.",
                    "affectedConfig": "Dataset & Feature Engineering",
                    "status": "pending",
                    "source": "deterministic_rule",
                    "mcpTool": "diagnose_overfitting",
                }
            )

    return recs
