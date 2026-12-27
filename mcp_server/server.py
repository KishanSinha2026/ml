"""
ProvAI AutoML — Official Python MCP Server (mcp 2.x MCPServer).

8 Context-aware tools (deterministic Python services + metadata-only LLM bridge):
  1. analyze_dataset_metadata
  2. analyze_correlation_and_leakage
  3. recommend_preprocessing_and_algorithms
  4. recommend_validation_strategy
  5. diagnose_model_health
  6. compare_models_and_select_champion
  7. recommend_regularization_plan
  8. llm_explain_and_advise (metadata & metrics only; never raw rows or secrets)

Run over Streamable HTTP:
    python -m mcp_server.server
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from mcp.server.mcpserver import MCPServer
from backend.app.core.database import SessionLocal
from backend.app.models.entities import TrainingRunRecord
from backend.app.main import _load_df_from_connection
from backend.app.services.llm_service import ask_llm_with_context, get_llm_status
from ml_engine.profiler import profile_dataframe
from ml_engine.recommendations import generate_rule_recommendations

mcp = MCPServer("ProvAI-AutoML-MCP")


def _load_job_models(training_job_id: str) -> tuple[TrainingRunRecord, list[dict[str, Any]]]:
    with SessionLocal() as db:
        job = db.query(TrainingRunRecord).filter(TrainingRunRecord.id == training_job_id).first()
    if not job:
        raise ValueError(f"Training job '{training_job_id}' not found.")
    payload = json.loads(job.payload_json)
    return job, payload.get("models", [])


@mcp.tool()
def analyze_dataset_metadata(
    connection_id: str,
    table_name: str,
    target_column: str,
    schema_name: str = "main",
    selected_columns: list[str] | None = None,
) -> dict[str, Any]:
    """Inspect metadata, missingness, duplicates, skewness/kurtosis, and transparent quality score for the specified dataset."""
    with SessionLocal() as db:
        df = _load_df_from_connection(db, connection_id, schema_name, table_name, selected_columns or None)
    report = profile_dataframe(df, target_column=target_column)
    return {
        "context": {"connection_id": connection_id, "schema_name": schema_name, "table_name": table_name, "target_column": target_column},
        "rows": report["rows"],
        "columns": report["columns"],
        "duplicates": report["duplicates"],
        "missing_cells": report["missing_cells"],
        "total_outliers": report["total_outliers"],
        "constant_columns": report["constant_columns"],
        "near_constant_columns": report["near_constant_columns"],
        "quality_score": report["quality_score"],
        "recommended_problem_type": "regression" if target_column in df.columns and df[target_column].dtype.kind in "if" else "classification",
    }


@mcp.tool()
def analyze_correlation_and_leakage(
    connection_id: str,
    table_name: str,
    target_column: str,
    schema_name: str = "main",
    corr_method: str = "pearson",
    corr_threshold: float = 0.85,
    excluded_columns: list[str] | None = None,
) -> dict[str, Any]:
    """Compute associations (Pearson/Spearman/Kendall/Cramér's V/Mutual Info), VIF, high-correlation pairs, and leakage findings."""
    with SessionLocal() as db:
        df = _load_df_from_connection(db, connection_id, schema_name, table_name)
    report = profile_dataframe(df, target_column=target_column, corr_method=corr_method, excluded_columns=excluded_columns or [], corr_threshold=corr_threshold)
    return {
        "context": {"connection_id": connection_id, "schema_name": schema_name, "table_name": table_name, "target_column": target_column},
        "target_associations": report["target_associations"],
        "high_correlation_pairs": report["high_correlation_pairs"],
        "vif_scores": report["vif_scores"],
        "leakage_findings": report["leakage_findings"],
    }


@mcp.tool()
def recommend_preprocessing_and_algorithms(
    connection_id: str,
    table_name: str,
    target_column: str,
    schema_name: str = "main",
    excluded_columns: list[str] | None = None,
) -> dict[str, Any]:
    """Generate deterministic evidence-based preprocessing and algorithm recommendations from the specified dataset."""
    with SessionLocal() as db:
        df = _load_df_from_connection(db, connection_id, schema_name, table_name)
    report = profile_dataframe(df, target_column=target_column, excluded_columns=excluded_columns or [])
    recs = generate_rule_recommendations(profile_report=report)
    n_rows = report["rows"]
    recommended_algos = (
        ["ridge", "random_forest", "gradient_boosting", "decision_tree"]
        if n_rows < 5000
        else ["ridge", "gradient_boosting", "random_forest"]
    )
    return {
        "source": "deterministic_rule",
        "context": {"connection_id": connection_id, "table_name": table_name, "target_column": target_column},
        "recommended_algorithms": recommended_algos,
        "recommendations": recs,
    }


@mcp.tool()
def recommend_validation_strategy(
    connection_id: str,
    table_name: str,
    target_column: str,
    schema_name: str = "main",
) -> dict[str, Any]:
    """Recommend CV strategy, fold count, and train/val/test split ratios from the actual dataset size and target type."""
    with SessionLocal() as db:
        df = _load_df_from_connection(db, connection_id, schema_name, table_name)
    n_rows = len(df)
    has_date = any("date" in c.lower() or "time" in c.lower() for c in df.columns)
    target_is_cat = target_column in df.columns and (df[target_column].dtype == object or df[target_column].nunique() <= 10)
    if has_date:
        strategy = "timeseries_cv"
        reason = "Detected date/time column; time-ordered CV prevents future leakage."
    elif target_is_cat:
        strategy = "stratified_kfold"
        reason = "Target has discrete classes; stratified folds preserve class balance."
    else:
        strategy = "kfold"
        reason = "Continuous numeric target; standard shuffled K-Fold is appropriate."
    cv_folds = 3 if n_rows < 150 else 5 if n_rows < 10000 else 10
    split = {"train_pct": 70, "val_pct": 15, "test_pct": 15} if n_rows >= 200 else {"train_pct": 65, "val_pct": 20, "test_pct": 15}
    return {
        "rows": n_rows,
        "recommended_strategy": strategy,
        "recommended_cv_folds": cv_folds,
        "recommended_split": split,
        "reason": reason,
    }


@mcp.tool()
def diagnose_model_health(
    training_job_id: str,
    model_run_id: str | None = None,
    gap_threshold: float = 0.15,
    low_score_threshold: float = 0.25,
) -> dict[str, Any]:
    """Diagnose overfitting/underfitting strictly for the specified training_job_id (and optional model_run_id)."""
    _, models = _load_job_models(training_job_id)
    target = next((m for m in models if model_run_id and m.get("runId") == model_run_id), None)
    if target is None:
        target = next((m for m in models if not m.get("isBaseline")), models[0] if models else None)
    if target is None:
        raise ValueError(f"No model results recorded for training job '{training_job_id}'.")

    recs = generate_rule_recommendations(models=[target], gap_threshold=gap_threshold, low_score_threshold=low_score_threshold)
    return {
        "source": "deterministic_rule",
        "training_job_id": training_job_id,
        "model_name": target["name"],
        "model_run_id": target["runId"],
        "train_r2": target["trainR2"],
        "cv_r2": target["r2"],
        "cv_std": target["cvStd"],
        "generalization_gap": target["generalizationGap"],
        "health": target["health"],
        "explanation": target["healthExplanation"],
        "recommendations": recs,
    }


@mcp.tool()
def compare_models_and_select_champion(
    training_job_id: str,
    priority: str = "balanced",
) -> dict[str, Any]:
    """Rank all trained candidates in a job by priority (performance|balanced|explainability|latency) using measured metrics."""
    _, models = _load_job_models(training_job_id)
    candidates = [m for m in models if not m.get("isBaseline")]
    if not candidates:
        raise ValueError(f"No non-baseline models found for job '{training_job_id}'.")

    def score(m: dict[str, Any]) -> float:
        if priority == "explainability":
            return float(m.get("explainabilityScore", 0))
        if priority == "latency":
            return -float(m.get("latencyMs", 999))
        if priority == "performance":
            return float(m.get("r2", -999))
        return float(m.get("r2", -999)) - 0.25 * max(0.0, float(m.get("generalizationGap", 0)))

    ranked = sorted(candidates, key=score, reverse=True)
    top = ranked[0]
    return {
        "training_job_id": training_job_id,
        "priority": priority,
        "recommended_champion": {"name": top["name"], "runId": top["runId"], "r2": top["r2"], "rmse": top["rmse"], "gap": top["generalizationGap"], "health": top["health"]},
        "ranking": [
            {"rank": i + 1, "name": m["name"], "r2": m["r2"], "rmse": m["rmse"], "mae": m["mae"], "gap": m["generalizationGap"], "health": m["health"]}
            for i, m in enumerate(ranked)
        ],
        "note": "Human approval required before promoting to Champion or evaluating the locked holdout test split.",
    }


@mcp.tool()
def recommend_regularization_plan(training_job_id: str) -> dict[str, Any]:
    """Propose concrete regularization adjustments (L2 lambda, max_depth, min_samples_leaf) from measured generalization gap."""
    _, models = _load_job_models(training_job_id)
    candidates = [m for m in models if not m.get("isBaseline")]
    if not candidates:
        raise ValueError(f"No models found for job '{training_job_id}'.")
    top = sorted(candidates, key=lambda x: x.get("r2", -999), reverse=True)[0]
    gap = float(top.get("generalizationGap", 0))
    val_r2 = float(top.get("r2", 0))
    if gap >= 0.20:
        plan = {"preset": "strong", "reg_l2_lambda": 12.0, "tree_max_depth": 4, "tree_min_samples_leaf": 10, "reason": f"Large generalization gap ({gap:.2f}) signals possible overfitting."}
    elif val_r2 < 0.25 and gap < 0.08:
        plan = {"preset": "none", "reg_l2_lambda": 0.5, "tree_max_depth": 10, "tree_min_samples_leaf": 2, "reason": f"Low validation R² ({val_r2:.3f}) with tiny gap ({gap:.2f}) signals possible underfitting."}
    else:
        plan = {"preset": "moderate", "reg_l2_lambda": 3.0, "tree_max_depth": 6, "tree_min_samples_leaf": 5, "reason": f"Moderate gap ({gap:.2f}) and R² ({val_r2:.3f}); balanced regularization recommended."}
    return {"training_job_id": training_job_id, "based_on_model": top["name"], "measured_val_r2": val_r2, "measured_gap": gap, "recommended_plan": plan}


@mcp.tool()
def llm_explain_and_advise(
    connection_id: str,
    table_name: str,
    target_column: str,
    question: str,
    schema_name: str = "main",
    training_job_id: str | None = None,
) -> dict[str, Any]:
    """Send ONLY aggregated metadata and measured model metrics (never raw rows or secrets) to the configured Groq/Grok LLM."""
    llm_st = get_llm_status()
    if not llm_st["configured"]:
        raise ValueError("No API_KEY configured in .env for LLM analysis.")
    with SessionLocal() as db:
        df = _load_df_from_connection(db, connection_id, schema_name, table_name)
    report = profile_dataframe(df, target_column=target_column)
    models: list[dict[str, Any]] = []
    if training_job_id:
        _, raw_models = _load_job_models(training_job_id)
        models = [
            {"name": m["name"], "cv_r2": m["r2"], "rmse": m["rmse"], "train_r2": m["trainR2"], "gap": m["generalizationGap"], "health": m["health"]}
            for m in raw_models[:6]
        ]
    ctx = {
        "table": table_name,
        "target": target_column,
        "rows": report["rows"],
        "columns": report["columns"],
        "quality_score": report["quality_score"],
        "top_target_associations": (report["target_associations"] or [])[:5],
        "leakage_findings": report["leakage_findings"],
        "models": models,
    }
    return ask_llm_with_context(question, ctx)


@mcp.tool()
def auto_select_training_parameters(
    connection_id: str,
    table_name: str,
    target_column: str,
    schema_name: str = "main",
    training_job_id: str | None = None,
    time_column: str | None = None,
) -> dict[str, Any]:
    """Automatically select complete, evidence-based training parameters (algorithms, split, CV, regularization, Optuna, timeout) from the real dataset."""
    with SessionLocal() as db:
        df = _load_df_from_connection(db, connection_id, schema_name, table_name)
    import pandas as _pd
    n_rows = int(len(df))
    n_cols = int(len(df.columns))
    is_ordered_time = bool(
        time_column
        and time_column in df.columns
        and _pd.api.types.is_datetime64_any_dtype(df[time_column])
        and df[time_column].is_monotonic_increasing
    )
    target_is_cat = target_column in df.columns and (df[target_column].dtype == object or df[target_column].nunique() <= 10)
    strategy = "timeseries_cv" if is_ordered_time else "stratified_kfold" if target_is_cat else "kfold"
    cv_folds = 3 if (n_rows < 150 or n_rows >= 50000) else 5
    split = {"train_pct": 70, "val_pct": 15, "test_pct": 15} if n_rows >= 200 else {"train_pct": 65, "val_pct": 20, "test_pct": 15}

    batch_enabled, batch_size, max_batches = False, 0, 0
    if n_rows >= 50000:
        algorithms = ["ridge", "decision_tree", "random_forest", "gradient_boosting"]
        depth, min_leaf, l2, subsample = 5, 10, 5.0, 0.8
        optuna_enabled, optuna_trials, timeout_sec = False, 6, 300
    elif n_rows >= 5000:
        algorithms = ["ridge", "decision_tree", "random_forest", "gradient_boosting"]
        depth, min_leaf, l2, subsample = 6, 5, 3.0, 0.85
        optuna_enabled, optuna_trials, timeout_sec = True, 6, 240
    elif n_rows >= 500:
        algorithms = ["linear_regression", "ridge", "decision_tree", "random_forest", "gradient_boosting"]
        depth, min_leaf, l2, subsample = 5, 5, 3.0, 0.85
        optuna_enabled, optuna_trials, timeout_sec = True, 8, 180
    else:
        algorithms = ["linear_regression", "ridge", "lasso", "decision_tree"]
        depth, min_leaf, l2, subsample = 4, 4, 5.0, 0.9
        optuna_enabled, optuna_trials, timeout_sec = True, 10, 120

    reasons = [
        f"{n_rows:,} rows × {n_cols} cols detected → {'batch-wise training enabled' if batch_enabled else 'single-pass training'} (batch_size={batch_size:,}).",
        f"Strategy '{strategy}' with {cv_folds}-fold CV chosen from target/column profile.",
        f"Regularization set to depth={depth}, min_leaf={min_leaf}, L2={l2} to balance bias & variance for dataset size.",
        f"Optuna {'enabled (' + str(optuna_trials) + ' trials)' if optuna_enabled else 'disabled to keep 50k+ row run fast'}.",
    ]
    if training_job_id:
        try:
            _, models = _load_job_models(training_job_id)
            top = next((m for m in models if not m.get("isBaseline")), None)
            if top and float(top.get("generalizationGap", 0)) >= 0.18:
                depth = max(3, depth - 2)
                min_leaf = max(min_leaf, 10)
                l2 = max(l2, 10.0)
                reasons.append(f"Tightened regularization (depth={depth}, min_leaf={min_leaf}, L2={l2}) due to prior job gap={top['generalizationGap']:.2f}.")
        except Exception:
            pass

    return {
        "source": "deterministic_rule",
        "context": {"connection_id": connection_id, "table_name": table_name, "target_column": target_column, "rows": n_rows, "columns": n_cols},
        "parameters": {
            "algorithms": algorithms,
            "split_strategy": strategy,
            "cv_folds": cv_folds,
            "train_pct": split["train_pct"],
            "val_pct": split["val_pct"],
            "test_pct": split["test_pct"],
            "batch_enabled": batch_enabled,
            "batch_size": batch_size,
            "max_batches": max_batches,
            "tree_max_depth": depth,
            "tree_min_samples_leaf": min_leaf,
            "reg_l2_lambda": l2,
            "tree_subsample": subsample,
            "optuna_enabled": optuna_enabled,
            "optuna_trials": optuna_trials,
            "timeout_sec": timeout_sec,
            "optimization_metric": "r2",
        },
        "reasons": reasons,
    }


@mcp.tool()
def check_deployment_readiness(registered_model_id: str) -> dict[str, Any]:
    """Check server-side production eligibility gates for a registered model version."""
    from backend.app.main import _check_production_eligibility
    from backend.app.models.entities import RegisteredModelEntry

    with SessionLocal() as db:
        rec = db.query(RegisteredModelEntry).filter(RegisteredModelEntry.id == registered_model_id).first()
        if not rec:
            raise ValueError(f"Registered model '{registered_model_id}' not found.")
        return _check_production_eligibility(db, rec, require_approved=True)


@mcp.tool()
def analyze_model_drift(deployment_id: str) -> dict[str, Any]:
    """Analyze real training-partition drift, latency, and alert evidence for a specific deployment_id."""
    from backend.app.main import get_monitoring

    with SessionLocal() as db:
        mon = get_monitoring(deployment_id=deployment_id, db=db)
        drifted = [f["feature"] for f in mon["drift"].get("features", []) if f.get("status") == "Drift Detected"]
        return {
            "source": "deterministic_service",
            "deployment_id": deployment_id,
            "reference_scope": mon["mlflow"].get("reference_scope", ""),
            "drift_status": mon["drift"].get("status"),
            "drifted_features": drifted,
            "max_psi": mon["metrics"].get("max_psi"),
            "open_alerts": sum(1 for a in mon["alerts"] if a.get("status") == "Open"),
            "retraining_recommended": bool(drifted),
        }


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
