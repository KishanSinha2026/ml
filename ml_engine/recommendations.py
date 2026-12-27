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


def auto_select_params_for_dataset(
    df: Any,
    *,
    connection_id: str,
    table_name: str,
    target_column: str = "",
    ml_category: str | None = None,
    time_column: str | None = None,
    user_column: str | None = None,
    item_column: str | None = None,
    prior_generalization_gap: float | None = None,
) -> dict[str, Any]:
    """
    Single shared, evidence-based auto-selector used by both the official MCP server
    and the FastAPI deterministic fallback. Selects valid category-specific algorithms,
    validation strategy, split, regularization, Optuna settings & optimization metric
    from actual dataset properties. All returned values remain editable by the user.
    """
    import pandas as _pd

    n_rows = int(len(df))
    n_cols = int(len(df.columns))
    explicit_time = bool(
        time_column
        and time_column in df.columns
        and (
            _pd.api.types.is_datetime64_any_dtype(df[time_column])
            or _pd.to_datetime(df[time_column].head(50), errors="coerce").notna().mean() > 0.8
        )
    )
    is_ordered_time = False
    if explicit_time and time_column in df.columns:
        try:
            parsed_t = _pd.to_datetime(df[time_column], errors="coerce").dropna()
            is_ordered_time = bool(len(parsed_t) >= 10 and parsed_t.is_monotonic_increasing)
        except Exception:
            is_ordered_time = False

    has_target = bool(target_column and target_column in df.columns)
    target_nunique = int(df[target_column].nunique(dropna=True)) if has_target else 0
    target_is_numeric = bool(has_target and _pd.api.types.is_numeric_dtype(df[target_column]))
    target_looks_code = bool(
        has_target
        and (
            target_column.lower().endswith("_code")
            or target_column.lower().endswith("_id")
            or target_column.lower() in ("class", "label", "category", "status", "churn", "fraud")
        )
    )
    target_is_cat = bool(has_target and ((not target_is_numeric) or target_nunique <= 10 or (target_looks_code and target_nunique <= 30)))

    # Suggest category automatically when not explicitly specified by user
    if ml_category in ("regression", "classification", "clustering", "anomaly_detection", "forecasting", "recommendation"):
        chosen_cat = ml_category
        auto_detected_cat = False
    else:
        auto_detected_cat = True
        if user_column and item_column and user_column in df.columns and item_column in df.columns:
            chosen_cat = "recommendation"
        elif not has_target:
            num_cols_cnt = sum(1 for c in df.columns if _pd.api.types.is_numeric_dtype(df[c]))
            chosen_cat = "clustering" if num_cols_cnt >= 2 else "anomaly_detection"
        elif is_ordered_time and target_is_numeric and target_nunique > 10:
            chosen_cat = "forecasting"
        elif target_is_cat:
            chosen_cat = "classification"
        else:
            chosen_cat = "regression"

    cv_folds = 3 if (n_rows < 150 or n_rows >= 50000) else (4 if n_rows >= 10000 else 5)
    split = {"train_pct": 70, "val_pct": 15, "test_pct": 15} if n_rows >= 200 else {"train_pct": 65, "val_pct": 20, "test_pct": 15}
    depth, min_leaf, l2, subsample = 5, 5, 3.0, 0.85
    optuna_enabled, optuna_trials, timeout_sec = True, 6, 180

    if n_rows >= 50000:
        depth, min_leaf, l2, subsample = 5, 10, 5.0, 0.8
        optuna_enabled, optuna_trials, timeout_sec = False, 6, 300
    elif n_rows >= 5000:
        depth, min_leaf, l2, subsample = 6, 5, 3.0, 0.85
        optuna_enabled, optuna_trials, timeout_sec = True, 6, 240
    elif n_rows < 500:
        depth, min_leaf, l2, subsample = 4, 4, 5.0, 0.9
        optuna_enabled, optuna_trials, timeout_sec = True, 8, 120

    if chosen_cat == "classification":
        strategy = "timeseries_split" if is_ordered_time else "stratified_kfold"
        opt_metric = "f1_weighted"
        if n_rows >= 50000:
            algorithms = ["logistic_regression", "decision_tree", "random_forest"]
        elif n_rows >= 500:
            algorithms = ["logistic_regression", "decision_tree", "random_forest", "gradient_boosting"]
        else:
            algorithms = ["logistic_regression", "decision_tree", "random_forest", "knn", "naive_bayes"]
    elif chosen_cat == "clustering":
        strategy = "kfold"
        opt_metric = "silhouette"
        algorithms = ["minibatch_kmeans", "kmeans"] if n_rows >= 10000 else ["kmeans", "minibatch_kmeans", "gmm"]
    elif chosen_cat == "anomaly_detection":
        strategy = "kfold"
        is_binary_label = bool(has_target and target_nunique == 2)
        opt_metric = "f1" if is_binary_label else "unsupervised_score_margin"
        algorithms = ["isolation_forest"] if n_rows >= 10000 else ["isolation_forest", "one_class_svm", "lof"]
    elif chosen_cat == "forecasting":
        strategy = "timeseries_split"
        opt_metric = "rmse"
        algorithms = ["ridge_lag", "random_forest_lag", "gradient_boosting_lag"]
    elif chosen_cat == "recommendation":
        strategy = "kfold"
        opt_metric = "ndcg_at_k"
        algorithms = ["item_knn_cosine", "svd_matrix_factorization"]
    else:  # regression
        strategy = "timeseries_split" if is_ordered_time else "kfold"
        opt_metric = "r2"
        if n_rows >= 50000:
            algorithms = ["ridge", "decision_tree", "random_forest", "gradient_boosting"]
        elif n_rows >= 500:
            algorithms = ["linear_regression", "ridge", "decision_tree", "random_forest", "gradient_boosting"]
        else:
            algorithms = ["linear_regression", "ridge", "lasso", "decision_tree"]

    reasons = [
        f"Category '{chosen_cat}' {'auto-detected' if auto_detected_cat else 'kept as selected'} from {n_rows:,} rows × {n_cols} cols"
        + (f" (target '{target_column}': {target_nunique} unique {'numeric' if target_is_numeric else 'categorical'} values)." if has_target else " (no target column)."),
        f"Selected algorithms: {', '.join(algorithms)} (all valid for '{chosen_cat}').",
        f"Validation '{strategy}' with {cv_folds}-fold CV ({split['train_pct']}/{split['val_pct']}/{split['test_pct']}).",
        f"Optimization metric '{opt_metric}'; Optuna {'enabled (' + str(optuna_trials) + ' trials)' if optuna_enabled else 'disabled for 50k+ row speed'}.",
    ]
    if chosen_cat in ("regression", "classification"):
        reasons.append(f"Regularization set to depth={depth}, min_leaf={min_leaf}, L2={l2}, subsample={subsample}.")
    if prior_generalization_gap is not None and float(prior_generalization_gap) >= 0.18:
        depth = max(3, depth - 2)
        min_leaf = max(min_leaf, 10)
        l2 = max(l2, 10.0)
        reasons.append(f"Tightened regularization (depth={depth}, min_leaf={min_leaf}, L2={l2}) due to prior job gap={float(prior_generalization_gap):.2f}.")

    return {
        "source": "deterministic_rule",
        "rows": n_rows,
        "columns": n_cols,
        "ml_category": chosen_cat,
        "classification": chosen_cat == "classification",
        "context": {
            "connection_id": connection_id,
            "table_name": table_name,
            "target_column": target_column,
            "rows": n_rows,
            "columns": n_cols,
        },
        "parameters": {
            "ml_category": chosen_cat,
            "algorithms": algorithms,
            "split_strategy": strategy,
            "cv_folds": cv_folds,
            "train_pct": split["train_pct"],
            "val_pct": split["val_pct"],
            "test_pct": split["test_pct"],
            "batch_enabled": False,
            "batch_size": 0,
            "max_batches": 0,
            "tree_max_depth": depth,
            "tree_min_samples_leaf": min_leaf,
            "reg_l2_lambda": l2,
            "tree_subsample": subsample,
            "optuna_enabled": optuna_enabled,
            "optuna_trials": optuna_trials,
            "timeout_sec": timeout_sec,
            "optimization_metric": opt_metric,
        },
        "reasons": reasons,
        "editable_by_user": True,
    }
