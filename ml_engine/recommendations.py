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


def recommend_preprocessing_config_logic(
    profile_report: dict[str, Any],
    *,
    ml_category: str = "regression",
    target_column: str = "",
    selected_algorithms: list[str] | None = None,
    protected_columns: list[str] | None = None,
) -> dict[str, Any]:
    """
    Derives validated, structured, algorithm-aware preprocessing & feature-engineering
    configuration strictly from measured profile statistics.
    - Does NOT auto-cap anomalies for anomaly_detection.
    - Does NOT apply generic transforms to forecasting timestamps or recommendation IDs.
    - NEVER auto-excludes features based solely on statistical correlation or metric >= 0.98.
    """
    protected = {c for c in (protected_columns or []) if c}
    if target_column:
        protected.add(target_column)

    col_profiles = list(profile_report.get("column_profiles") or [])
    feat_profiles = [c for c in col_profiles if c.get("name") not in protected]
    num_profiles = [c for c in feat_profiles if c.get("kind") == "numeric"]
    cat_profiles = [c for c in feat_profiles if c.get("kind") == "categorical"]
    date_profiles = [
        c for c in feat_profiles
        if c.get("kind") in ("datetime", "date") or "date" in str(c.get("dtype", "")).lower() or "time" in str(c.get("dtype", "")).lower()
    ]

    num_missing = [c for c in num_profiles if int(c.get("missing_count") or 0) > 0]
    has_skewed_num = any(abs(float(c.get("skewness") or 0.0)) >= 1.0 for c in num_profiles)
    has_strong_skew_pos = any(
        abs(float(c.get("skewness") or 0.0)) >= 1.5 and float(c.get("min") if c.get("min") is not None else -1.0) >= 0.0
        for c in num_profiles
    )
    has_outliers = any(float(c.get("outlier_pct") or 0.0) >= 1.5 for c in num_profiles)
    high_card_cat = any(int(c.get("unique_count") or c.get("nunique") or 0) > 20 for c in cat_profiles)

    # Algorithm-aware scaling: only recommend scaling when selected algorithms require it
    scaling_algos = {
        "linear_regression", "ridge", "lasso", "elastic_net", "sgd_regressor",
        "logistic_regression", "knn", "svm", "kmeans", "minibatch_kmeans",
        "gmm", "dbscan", "agglomerative", "one_class_svm", "lof", "ridge_lag",
    }
    algos_list = [str(a) for a in (selected_algorithms or [])]
    requires_scaling = (not algos_list) or any(a in scaling_algos for a in algos_list)

    num_imp = "median" if (has_skewed_num or has_outliers or not num_missing) else "mean"
    cat_imp = "mode"
    cat_enc = "none" if not cat_profiles else ("frequency" if high_card_cat else "onehot")
    scaling = "none" if (not num_profiles or not requires_scaling) else ("robust" if has_outliers else "standard")
    # Never auto-cap outliers when the task IS anomaly detection!
    outlier_handling = "keep" if ml_category == "anomaly_detection" else ("cap" if has_outliers else "keep")

    high_corr_pairs = list(profile_report.get("high_correlation_pairs") or [])
    constant_cols = [str(c) for c in (profile_report.get("constant_columns") or []) if c not in protected]
    near_const_cols = [str(c) for c in (profile_report.get("near_constant_columns") or []) if c not in protected]

    # Feature selection (exact backend SUPPORTED_SELECTION_METHODS identifiers)
    if ml_category in ("forecasting", "recommendation"):
        fe_sel_enabled, fe_sel_method, sel_method = False, "none", "manual"
    elif high_corr_pairs:
        fe_sel_enabled, fe_sel_method, sel_method = True, "correlation_filter", "correlation_filter"
    elif constant_cols or near_const_cols:
        fe_sel_enabled, fe_sel_method, sel_method = True, "variance", "variance_threshold"
    else:
        fe_sel_enabled, fe_sel_method, sel_method = False, "none", "manual"

    # Never apply generic numeric transforms to recommendation IDs or forecasting timestamps
    num_tx_enabled = bool(has_strong_skew_pos and ml_category not in ("recommendation",))
    num_tx_method = "log1p" if num_tx_enabled else "none"

    date_enabled = bool(date_profiles and ml_category not in ("forecasting", "recommendation"))
    date_method = "ymd" if date_enabled else "none"

    # PCA only for wide, correlated numeric datasets (keeps explainability by default)
    pca_enabled = bool(len(num_profiles) >= 10 and len(high_corr_pairs) >= 2 and ml_category not in ("forecasting", "recommendation"))
    pca_components = int(min(5, max(2, len(num_profiles) // 2))) if pca_enabled else 3

    # Auto-exclude ONLY genuinely confirmed invalid features (constant columns) or explicit identifier/duplicate_target leakage.
    # NEVER auto-exclude based solely on statistical association ("perfect" correlation or metric >= 0.98)!
    auto_exclude: list[str] = list(dict.fromkeys(constant_cols))
    review_warnings: list[str] = []
    for finding in (profile_report.get("leakage_findings") or []):
        feat = str(finding.get("feature") or "")
        if not feat or feat in protected:
            continue
        ftype = str(finding.get("type") or "").lower()
        is_confirmed_invalid_or_leak = (
            "identifier" in ftype
            or "id_column" in ftype
            or "constant" in ftype
            or "duplicate_target" in ftype
        )
        if is_confirmed_invalid_or_leak:
            if feat not in auto_exclude:
                auto_exclude.append(feat)
        else:
            review_warnings.append(f"Review '{feat}' ({finding.get('type', 'association')}): {finding.get('message', 'statistical association alone does not prove leakage')}")

    if high_corr_pairs:
        review_warnings.append(
            f"{len(high_corr_pairs)} high-correlation feature pair(s) detected; kept for manual review (not auto-excluded)."
        )

    # Per-column structured overrides aligned to ColumnPrepConfig
    col_overrides: dict[str, dict[str, Any]] = {}
    for col in feat_profiles:
        cname = str(col.get("name") or "")
        if not cname or cname in protected:
            continue
        is_num = col.get("kind") == "numeric"
        c_miss = int(col.get("missing_count") or 0)
        c_skew = float(col.get("skewness") or 0.0)
        c_out = float(col.get("outlier_pct") or 0.0)
        c_min = float(col.get("min") if col.get("min") is not None else -1.0)
        c_uniq = int(col.get("unique_count") or col.get("nunique") or 0)
        if is_num:
            col_overrides[cname] = {
                "imputation": ("median" if (abs(c_skew) >= 1.0 or c_out >= 1.5) else "mean") if c_miss > 0 else num_imp,
                "outlierTreatment": "keep" if ml_category == "anomaly_detection" else ("cap" if c_out >= 1.5 else "keep"),
                "scaling": scaling,
                "encoding": "none",
                "transform": "log1p" if (ml_category != "recommendation" and abs(c_skew) >= 1.5 and c_min >= 0.0) else "none",
            }
        elif col.get("kind") == "categorical":
            col_overrides[cname] = {
                "imputation": "mode",
                "outlierTreatment": "keep",
                "scaling": "none",
                "encoding": "frequency" if c_uniq > 20 else "onehot",
                "transform": "none",
            }

    reasons = [
        f"Numeric imputation={num_imp}, categorical imputation={cat_imp}, encoding={cat_enc}, scaling={scaling} ({'needed by selected algorithms' if requires_scaling else 'optional for tree-only candidates'}), outliers={outlier_handling}.",
        f"Feature selection={sel_method}, numerical transform={num_tx_method}, date extraction={date_method}, PCA={'on (' + str(pca_components) + ')' if pca_enabled else 'off'}.",
    ]
    if ml_category == "anomaly_detection":
        reasons.append("Outlier capping disabled automatically to preserve true anomaly signals.")
    if auto_exclude:
        reasons.append(f"Auto-excluded confirmed invalid/identifier column(s): {', '.join(auto_exclude)}.")
    if review_warnings:
        reasons.append(f"{len(review_warnings)} statistical review warning(s) retained for manual review.")

    return {
        "global_prep": {
            "numericImputation": num_imp,
            "categoricalImputation": cat_imp,
            "categoricalEncoding": cat_enc,
            "scaling": scaling,
            "outlierHandling": outlier_handling,
        },
        "feature_eng": {
            "numericalTransformsEnabled": num_tx_enabled,
            "numericalTransformsMethod": num_tx_method,
            "featureInteractionsEnabled": False,
            "featureInteractionsMethod": "none",
            "dateExtractionEnabled": date_enabled,
            "dateExtractionMethod": date_method,
            "featureSelectionEnabled": fe_sel_enabled,
            "featureSelectionMethod": fe_sel_method,
            "domainDerivedEnabled": False,
            "domainDerivedMethod": "none",
        },
        "feature_selection": {
            "method": sel_method,
            "selection_k": None,
            "selection_threshold": 0.0,
        },
        "pca": {
            "enabled": pca_enabled,
            "components": pca_components,
        },
        "remove_duplicates": int(profile_report.get("duplicates") or 0) > 0,
        "column_overrides": col_overrides,
        "auto_exclude_columns": auto_exclude,
        "review_warnings": review_warnings,
        "reasons": reasons,
    }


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

    # Real hardware/resource detection (never fabricated!)
    import os as _os
    cpu_count = _os.cpu_count()
    avail_ram_gb: float | None = None
    try:
        import psutil as _ps
        avail_ram_gb = round(float(_ps.virtual_memory().available) / (1024 ** 3), 2)
    except Exception:
        avail_ram_gb = None
    if cpu_count is not None and cpu_count <= 2:
        optuna_trials = min(optuna_trials, 4)
        cv_folds = min(cv_folds, 3)
    if avail_ram_gb is not None and avail_ram_gb < 1.5:
        optuna_enabled = False
        timeout_sec = min(timeout_sec, 120)

    imbalance_method = "none"
    if chosen_cat == "classification" and has_target and target_nunique >= 2:
        vc = df[target_column].value_counts(dropna=True)
        if len(vc) >= 2 and float(vc.min()) / max(1.0, float(vc.sum())) < 0.25:
            imbalance_method = "class_weight"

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

    # Dependency-aware scaling guidance based on selected algorithm families
    needs_scaling_algos = {"linear_regression", "ridge", "lasso", "elastic_net", "sgd_regressor", "logistic_regression", "knn", "svm", "kmeans", "minibatch_kmeans", "gmm", "dbscan", "agglomerative", "one_class_svm", "lof", "ridge_lag"}
    scaling_needed = any(a in needs_scaling_algos for a in algorithms)
    scaling_recommendation = "standard" if scaling_needed else "none"

    reasons = [
        f"Category '{chosen_cat}' {'auto-detected' if auto_detected_cat else 'kept as selected'} from {n_rows:,} rows × {n_cols} cols"
        + (f" (target '{target_column}': {target_nunique} unique {'numeric' if target_is_numeric else 'categorical'} values)." if has_target else " (no target column)."),
        f"Selected algorithms: {', '.join(algorithms)} (all valid for '{chosen_cat}').",
        f"Validation '{strategy}' with {cv_folds}-fold CV ({split['train_pct']}/{split['val_pct']}/{split['test_pct']}).",
        f"Optimization metric '{opt_metric}'; Optuna {'enabled (' + str(optuna_trials) + ' trials)' if optuna_enabled else 'disabled'}.",
    ]
    if imbalance_method != "none":
        reasons.append(f"Class imbalance detected (minority ratio < 25%); recommended imbalance_method='{imbalance_method}'.")
    if scaling_needed:
        reasons.append("Scaling recommended because distance/linear/kernel estimators are included in the candidate set.")
    if cpu_count is not None or avail_ram_gb is not None:
        hw_parts = []
        if cpu_count is not None:
            hw_parts.append(f"{cpu_count} CPU(s)")
        if avail_ram_gb is not None:
            hw_parts.append(f"{avail_ram_gb} GB free RAM")
        reasons.append(f"Resource-aware budget tuned for {' · '.join(hw_parts)}.")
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
        "hardware_profile": {
            "cpu_count": cpu_count,
            "available_ram_gb": avail_ram_gb,
        },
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
            "imbalance_method": imbalance_method,
            "scaling_recommendation": scaling_recommendation,
        },
        "reasons": reasons,
        "editable_by_user": True,
    }


def recommend_validation_strategy_logic(
    df: Any,
    *,
    target_column: str,
    time_column: str | None = None,
    snapshot_id: str | None = None,
) -> dict[str, Any]:
    """Shared deterministic validation strategy recommender using ONLY backend-supported identifiers."""
    import pandas as _pd

    n_rows = int(len(df))
    is_ordered_time = False
    if time_column and time_column in df.columns:
        parsed_t = _pd.to_datetime(df[time_column], errors="coerce").dropna()
        is_ordered_time = bool(len(parsed_t) >= 10 and parsed_t.is_monotonic_increasing)
    target_is_cat = bool(
        target_column
        and target_column in df.columns
        and (df[target_column].dtype == object or int(df[target_column].nunique()) <= 10)
    )
    if is_ordered_time:
        strategy = "timeseries_split"
        reason = f"Explicit monotonic datetime column '{time_column}' detected; chronological timeseries_split prevents future leakage."
    elif not target_column or target_column not in df.columns:
        strategy = "kfold"
        reason = "No supervised target column assigned; use unsupervised train/holdout partitioning or kfold for exploratory checks."
    elif target_is_cat:
        strategy = "stratified_kfold"
        reason = "Target has discrete classes; stratified_kfold preserves class balance."
    else:
        strategy = "kfold"
        reason = "Continuous numeric target; standard shuffled kfold is appropriate."
    cv_folds = 3 if n_rows < 150 else 5 if n_rows < 10000 else 10
    split = {"train_pct": 70, "val_pct": 15, "test_pct": 15} if n_rows >= 200 else {"train_pct": 65, "val_pct": 20, "test_pct": 15}
    return {
        "rows": n_rows,
        "recommended_strategy": strategy,
        "recommended_cv_folds": cv_folds,
        "recommended_split": split,
        "reason": reason,
        "snapshot_id": snapshot_id or "",
    }


def diagnose_model_health_logic(
    *,
    training_job_id: str,
    problem_type: str,
    models: list[dict[str, Any]],
    model_run_id: str | None = None,
    gap_threshold: float = 0.15,
    low_score_threshold: float = 0.25,
) -> dict[str, Any]:
    """Shared category-aware model health diagnosis across all 6 ML categories."""
    ptype = str(problem_type or "regression")
    target = next((m for m in models if model_run_id and m.get("runId") == model_run_id), None)
    if target is None:
        target = next((m for m in models if not m.get("isBaseline")), models[0] if models else None)
    if target is None:
        raise ValueError(f"No model results recorded for training job '{training_job_id}'.")

    if ptype == "regression":
        recs = generate_rule_recommendations(models=[target], gap_threshold=gap_threshold, low_score_threshold=low_score_threshold)
        return {
            "source": "deterministic_rule",
            "problem_type": ptype,
            "training_job_id": training_job_id,
            "model_name": target.get("name"),
            "model_run_id": target.get("runId"),
            "train_r2": target.get("trainR2"),
            "cv_r2": target.get("r2"),
            "cv_std": target.get("cvStd"),
            "generalization_gap": target.get("generalizationGap"),
            "health": target.get("health"),
            "explanation": target.get("healthExplanation"),
            "recommendations": recs,
        }

    mm = target.get("metrics") or {}
    if ptype == "classification":
        cv_f1 = float(mm.get("cv_f1_mean", 0.0))
        val_f1 = float(mm.get("f1", cv_f1))
        gap = round(abs(cv_f1 - val_f1), 4)
        health = "Weak Signal" if cv_f1 < 0.5 else ("Overfitting Risk" if gap > gap_threshold else "Healthy")
        explanation = f"CV weighted F1={cv_f1:.3f}, Val F1={val_f1:.3f}, CV-Val gap={gap:.3f}."
    elif ptype == "clustering":
        sil = target.get("silhouette")
        noise = float(target.get("noise_pct", 0.0))
        health = "Poor Separation" if (sil is None or float(sil) < 0.25) else ("High Noise" if noise > 30.0 else "Well Separated")
        explanation = f"Clusters={target.get('clusters_found')}, silhouette={sil}, noise={noise:.1f}%."
    elif ptype == "anomaly_detection":
        health = f"Evaluated ({target.get('evaluation_scope', 'unsupervised')})"
        explanation = f"Detected {target.get('anomalies_detected')} anomalies ({target.get('anomaly_rate_pct')}%), metric {target.get('optimization_metric')}={target.get('objective_score')}."
    elif ptype == "forecasting":
        health = "CV Evaluated (Holdout Locked)" if target.get("holdout_locked") else "Evaluated"
        explanation = f"Recursive multi-step forecasting; cv_rmse={mm.get('cv_rmse_mean')}, cv_mae={mm.get('cv_mae_mean')}, cv_smape={mm.get('cv_smape_mean')}."
    else:
        vm = target.get("validation_metrics") or {}
        health = "Validated" if vm else "Insufficient Inner Validation"
        explanation = f"Inner val NDCG@K={vm.get('ndcg_at_k')}, Recall@K={vm.get('recall_at_k')}; cold-start={target.get('cold_start_policy')}."
    return {
        "source": "deterministic_rule",
        "problem_type": ptype,
        "training_job_id": training_job_id,
        "model_name": target.get("name"),
        "model_run_id": target.get("runId"),
        "health": health,
        "explanation": explanation,
        "metrics": mm,
    }


def compare_models_and_select_champion_logic(
    *,
    training_job_id: str,
    problem_type: str,
    models: list[dict[str, Any]],
    priority: str = "balanced",
) -> dict[str, Any]:
    """Shared category-aware candidate ranking using actual optimization metric & direction."""
    ptype = str(problem_type or "regression")
    candidates = [m for m in models if not m.get("isBaseline")] or list(models)
    if not candidates:
        raise ValueError(f"No models found for job '{training_job_id}'.")

    def _primary(m: dict[str, Any]) -> tuple[str, float, bool]:
        mm = m.get("metrics") or {}
        if ptype == "classification":
            return "cv_f1_mean", float(mm.get("cv_f1_mean", mm.get("f1", 0.0))), True
        if ptype == "clustering":
            return "silhouette", float(m.get("silhouette") if m.get("silhouette") is not None else -1.0), True
        if ptype == "anomaly_detection":
            return str(m.get("optimization_metric") or "objective_score"), float(m.get("objective_score", 0.0)), True
        if ptype == "forecasting":
            om = str(m.get("optimization_metric") or "rmse")
            return f"cv_{om}_mean", float(mm.get(f"cv_{om}_mean", mm.get(om, 1e9))), False
        if ptype == "recommendation":
            vm = m.get("validation_metrics")
            if not vm:
                raise ValueError(f"Candidate '{m.get('name')}' lacks inner validation metrics (never ranks on final holdout).")
            om = str(m.get("optimization_metric") or "ndcg_at_k")
            return om, float(vm.get(om, 0.0)), True
        return "r2", float(m.get("r2", -999.0)), True

    if priority == "latency":
        if any(m.get("latencyMs") is None for m in candidates):
            raise ValueError("Inference latency (latencyMs) is unavailable for one or more candidates; refusing to substitute training durationMs.")
    if priority == "explainability":
        if not any(m.get("explainabilityScore") is not None for m in candidates):
            raise ValueError(f"Explainability ranking score is unavailable for category '{ptype}'.")

    def _score(m: dict[str, Any]) -> float:
        if priority == "latency":
            return -float(m["latencyMs"])
        if priority == "explainability":
            return float(m.get("explainabilityScore", -1.0))
        _, val, higher_better = _primary(m)
        signed = val if higher_better else -val
        if ptype == "regression" and priority == "balanced":
            signed -= 0.25 * max(0.0, float(m.get("generalizationGap", 0)))
        return signed

    ranked = sorted(
        candidates,
        key=lambda m: (1 if m.get("ranking_comparable", True) else 0, _score(m)),
        reverse=True,
    )
    top = ranked[0]
    m_name, m_val, higher_better = _primary(top)
    return {
        "training_job_id": training_job_id,
        "problem_type": ptype,
        "priority": priority,
        "metric": m_name,
        "direction": "maximize" if higher_better else "minimize",
        "recommended_champion": {"name": top.get("name"), "runId": top.get("runId"), "metric": m_name, "value": m_val},
        "ranking": [
            {"rank": i + 1, "name": m.get("name"), "metric": _primary(m)[0], "value": _primary(m)[1], "ranking_comparable": bool(m.get("ranking_comparable", True))}
            for i, m in enumerate(ranked)
        ],
        "note": "Recommendation only — human approval required before registering/promoting or evaluating locked holdout.",
    }


def recommend_regularization_plan_logic(
    *,
    training_job_id: str,
    problem_type: str,
    models: list[dict[str, Any]],
) -> dict[str, Any]:
    """Shared category-aware regularization & tuning recommender."""
    ptype = str(problem_type or "regression")
    candidates = [m for m in models if not m.get("isBaseline")] or list(models)
    if not candidates:
        raise ValueError(f"No models found for job '{training_job_id}'.")

    if ptype == "clustering":
        top = sorted(candidates, key=lambda x: x.get("silhouette") if x.get("silhouette") is not None else -1.0, reverse=True)[0]
        plan = {"strategy": "tune_k_or_covariance", "reason": f"Best silhouette={top.get('silhouette')} across {top.get('clusters_found')} clusters. Try Optuna over n_clusters/covariance_type/eps."}
        return {"problem_type": ptype, "training_job_id": training_job_id, "based_on_model": top.get("name"), "recommended_plan": plan}
    if ptype == "anomaly_detection":
        top = sorted(candidates, key=lambda x: float(x.get("objective_score", 0.0)), reverse=True)[0]
        plan = {"strategy": "tune_contamination_or_nu", "reason": f"Top objective ({top.get('optimization_metric')})={top.get('objective_score')}. Tune contamination/n_estimators/nu with Optuna."}
        return {"problem_type": ptype, "training_job_id": training_job_id, "based_on_model": top.get("name"), "recommended_plan": plan}
    if ptype == "forecasting":
        top = sorted(candidates, key=lambda x: float((x.get("metrics") or {}).get("cv_rmse_mean", 1e9)))[0]
        plan = {"strategy": "tune_lags_and_ridge_alpha", "reason": f"Best CV RMSE={(top.get('metrics') or {}).get('cv_rmse_mean')}. Increase ridge alpha or limit tree depth if multi-step rollout drifts."}
        return {"problem_type": ptype, "training_job_id": training_job_id, "based_on_model": top.get("name"), "recommended_plan": plan}
    if ptype == "recommendation":
        top = sorted(candidates, key=lambda x: float((x.get("validation_metrics") or {}).get("ndcg_at_k", 0.0)), reverse=True)[0]
        plan = {"strategy": "tune_n_factors_or_neighbors", "reason": "Tune SVD latent n_factors or item-KNN top_neighbors on inner validation split to balance coverage and ranking."}
        return {"problem_type": ptype, "training_job_id": training_job_id, "based_on_model": top.get("name"), "recommended_plan": plan}
    if ptype == "classification":
        top = sorted(candidates, key=lambda x: float((x.get("metrics") or {}).get("cv_f1_mean", 0.0)), reverse=True)[0]
        cv_f1 = float((top.get("metrics") or {}).get("cv_f1_mean", 0.0))
        val_f1 = float((top.get("metrics") or {}).get("f1", cv_f1))
        gap = abs(cv_f1 - val_f1)
        plan = {"preset": "strong", "reason": f"CV-Val F1 gap={gap:.3f}; lower LogisticRegression C / increase tree min_samples_leaf."} if gap >= 0.12 else {"preset": "moderate", "reason": f"CV F1={cv_f1:.3f}, Val F1={val_f1:.3f}; balanced regularization."}
        return {"problem_type": ptype, "training_job_id": training_job_id, "based_on_model": top.get("name"), "recommended_plan": plan}

    top = sorted(candidates, key=lambda x: x.get("r2", -999), reverse=True)[0]
    gap = float(top.get("generalizationGap", 0))
    val_r2 = float(top.get("r2", 0))
    if gap >= 0.20:
        plan = {"preset": "strong", "reg_l2_lambda": 12.0, "tree_max_depth": 4, "tree_min_samples_leaf": 10, "reason": f"Large generalization gap ({gap:.2f}) signals possible overfitting."}
    elif val_r2 < 0.25 and gap < 0.08:
        plan = {"preset": "none", "reg_l2_lambda": 0.5, "tree_max_depth": 10, "tree_min_samples_leaf": 2, "reason": f"Low validation R² ({val_r2:.3f}) with tiny gap ({gap:.2f}) signals possible underfitting."}
    else:
        plan = {"preset": "moderate", "reg_l2_lambda": 3.0, "tree_max_depth": 6, "tree_min_samples_leaf": 5, "reason": f"Moderate gap ({gap:.2f}) and R² ({val_r2:.3f}); balanced regularization recommended."}
    return {"problem_type": ptype, "training_job_id": training_job_id, "based_on_model": top.get("name"), "measured_val_r2": val_r2, "measured_gap": gap, "recommended_plan": plan}
