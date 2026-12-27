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
from backend.app.services.llm_service import ask_llm_with_context, enrich_tool_result_with_llm, get_llm_status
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


def _load_mcp_df(
    connection_id: str,
    schema_name: str,
    table_name: str,
    snapshot_id: str | None = None,
    selected_columns: list[str] | None = None,
):
    from backend.app.main import _load_df_from_snapshot
    with SessionLocal() as db:
        if snapshot_id:
            df = _load_df_from_snapshot(db, snapshot_id)
            if selected_columns:
                keep = [c for c in selected_columns if c in df.columns]
                if keep:
                    df = df[keep]
            return df
        return _load_df_from_connection(db, connection_id, schema_name, table_name, selected_columns or None)


@mcp.tool()
def analyze_dataset_metadata(
    connection_id: str,
    table_name: str,
    target_column: str,
    schema_name: str = "main",
    selected_columns: list[str] | None = None,
    snapshot_id: str | None = None,
) -> dict[str, Any]:
    """Inspect metadata, missingness, duplicates, skewness/kurtosis, and transparent quality score for the specified dataset or immutable snapshot."""
    df = _load_mcp_df(connection_id, schema_name, table_name, snapshot_id=snapshot_id, selected_columns=selected_columns)
    report = profile_dataframe(df, target_column=target_column)
    return enrich_tool_result_with_llm("analyze_dataset_metadata", {
        "context": {"connection_id": connection_id, "schema_name": schema_name, "table_name": table_name, "target_column": target_column, "snapshot_id": snapshot_id or ""},
        "rows": report["rows"],
        "columns": report["columns"],
        "duplicates": report["duplicates"],
        "missing_cells": report["missing_cells"],
        "total_outliers": report["total_outliers"],
        "constant_columns": report["constant_columns"],
        "near_constant_columns": report["near_constant_columns"],
        "quality_score": report["quality_score"],
        "recommended_problem_type": "regression" if target_column in df.columns and df[target_column].dtype.kind in "if" else "classification",
    })


@mcp.tool()
def analyze_correlation_and_leakage(
    connection_id: str,
    table_name: str,
    target_column: str,
    schema_name: str = "main",
    corr_method: str = "pearson",
    corr_threshold: float = 0.85,
    excluded_columns: list[str] | None = None,
    snapshot_id: str | None = None,
) -> dict[str, Any]:
    """Compute associations (Pearson/Spearman/Kendall/Cramér's V/Mutual Info), VIF, high-correlation pairs, and leakage findings on the exact snapshot or table."""
    df = _load_mcp_df(connection_id, schema_name, table_name, snapshot_id=snapshot_id)
    report = profile_dataframe(df, target_column=target_column, corr_method=corr_method, excluded_columns=excluded_columns or [], corr_threshold=corr_threshold)
    return enrich_tool_result_with_llm("analyze_correlation_and_leakage", {
        "context": {"connection_id": connection_id, "schema_name": schema_name, "table_name": table_name, "target_column": target_column, "snapshot_id": snapshot_id or ""},
        "target_associations": report["target_associations"],
        "high_correlation_pairs": report["high_correlation_pairs"],
        "vif_scores": report["vif_scores"],
        "leakage_findings": report["leakage_findings"],
    })


@mcp.tool()
def recommend_preprocessing_and_algorithms(
    connection_id: str,
    table_name: str,
    target_column: str = "",
    schema_name: str = "main",
    excluded_columns: list[str] | None = None,
    snapshot_id: str | None = None,
    ml_category: str | None = None,
) -> dict[str, Any]:
    """Generate evidence-based preprocessing and category-aware algorithm recommendations from the exact snapshot or table."""
    from ml_engine.recommendations import auto_select_params_for_dataset
    df = _load_mcp_df(connection_id, schema_name, table_name, snapshot_id=snapshot_id)
    report = profile_dataframe(df, target_column=target_column or None, excluded_columns=excluded_columns or [])
    recs = generate_rule_recommendations(profile_report=report)
    auto_res = auto_select_params_for_dataset(
        df, connection_id=connection_id, table_name=table_name,
        target_column=target_column, ml_category=ml_category,
    )
    return enrich_tool_result_with_llm("recommend_preprocessing_and_algorithms", {
        "source": "deterministic_rule",
        "context": {"connection_id": connection_id, "table_name": table_name, "target_column": target_column, "snapshot_id": snapshot_id or "", "ml_category": auto_res["ml_category"]},
        "recommended_algorithms": auto_res["parameters"]["algorithms"],
        "recommendations": recs,
    })


@mcp.tool()
def recommend_validation_strategy(
    connection_id: str,
    table_name: str,
    target_column: str,
    schema_name: str = "main",
    snapshot_id: str | None = None,
    time_column: str | None = None,
) -> dict[str, Any]:
    """Recommend CV strategy (only backend-supported identifiers), fold count, and split ratios from the actual dataset."""
    import pandas as _pd
    df = _load_mcp_df(connection_id, schema_name, table_name, snapshot_id=snapshot_id)
    n_rows = len(df)
    is_ordered_time = False
    if time_column and time_column in df.columns:
        parsed_t = _pd.to_datetime(df[time_column], errors="coerce").dropna()
        is_ordered_time = bool(len(parsed_t) >= 10 and parsed_t.is_monotonic_increasing)
    target_is_cat = target_column in df.columns and (
        df[target_column].dtype == object or df[target_column].nunique() <= 10
    )
    if is_ordered_time:
        strategy = "timeseries_split"
        reason = f"Explicit monotonic datetime column '{time_column}' detected; chronological timeseries_split prevents future leakage."
    elif target_is_cat:
        strategy = "stratified_kfold"
        reason = "Target has discrete classes; stratified_kfold preserves class balance."
    else:
        strategy = "kfold"
        reason = "Continuous numeric target; standard shuffled kfold is appropriate."
    cv_folds = 3 if n_rows < 150 else 5 if n_rows < 10000 else 10
    split = {"train_pct": 70, "val_pct": 15, "test_pct": 15} if n_rows >= 200 else {"train_pct": 65, "val_pct": 20, "test_pct": 15}
    return enrich_tool_result_with_llm("recommend_validation_strategy", {
        "rows": n_rows,
        "recommended_strategy": strategy,
        "recommended_cv_folds": cv_folds,
        "recommended_split": split,
        "reason": reason,
        "snapshot_id": snapshot_id or "",
    })


@mcp.tool()
def diagnose_model_health(
    training_job_id: str,
    model_run_id: str | None = None,
    gap_threshold: float = 0.15,
    low_score_threshold: float = 0.25,
) -> dict[str, Any]:
    """Category-aware model health diagnosis strictly for the specified training_job_id across all 6 ML categories."""
    job, models = _load_job_models(training_job_id)
    ptype = str(job.problem_type or "regression")
    target = next((m for m in models if model_run_id and m.get("runId") == model_run_id), None)
    if target is None:
        target = next((m for m in models if not m.get("isBaseline")), models[0] if models else None)
    if target is None:
        raise ValueError(f"No model results recorded for training job '{training_job_id}'.")

    if ptype == "regression":
        recs = generate_rule_recommendations(models=[target], gap_threshold=gap_threshold, low_score_threshold=low_score_threshold)
        return enrich_tool_result_with_llm("diagnose_model_health", {
            "source": "deterministic_rule",
            "problem_type": ptype,
            "training_job_id": training_job_id,
            "model_name": target["name"],
            "model_run_id": target["runId"],
            "train_r2": target.get("trainR2"),
            "cv_r2": target.get("r2"),
            "cv_std": target.get("cvStd"),
            "generalization_gap": target.get("generalizationGap"),
            "health": target.get("health"),
            "explanation": target.get("healthExplanation"),
            "recommendations": recs,
        })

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
    else:  # recommendation
        vm = target.get("validation_metrics") or {}
        health = "Validated" if vm else "Insufficient Inner Validation"
        explanation = f"Inner val NDCG@K={vm.get('ndcg_at_k')}, Recall@K={vm.get('recall_at_k')}; cold-start={target.get('cold_start_policy')}."
    return enrich_tool_result_with_llm("diagnose_model_health", {
        "source": "deterministic_rule",
        "problem_type": ptype,
        "training_job_id": training_job_id,
        "model_name": target.get("name"),
        "model_run_id": target.get("runId"),
        "health": health,
        "explanation": explanation,
        "metrics": mm,
    })


@mcp.tool()
def compare_models_and_select_champion(
    training_job_id: str,
    priority: str = "balanced",
) -> dict[str, Any]:
    """Rank all trained candidates in a job across any of the 6 ML categories using appropriate metrics & directions."""
    job, models = _load_job_models(training_job_id)
    ptype = str(job.problem_type or "regression")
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

    priority_note = ""
    if priority == "latency":
        if any(m.get("latencyMs") is None for m in candidates):
            raise ValueError("Inference latency (latencyMs) is unavailable for one or more candidates; refusing to substitute training durationMs.")
    if priority == "explainability":
        if not any(m.get("explainabilityScore") is not None for m in candidates):
            raise ValueError(f"Explainability ranking score is unavailable for category '{ptype}'.")

    def score(m: dict[str, Any]) -> float:
        if priority == "latency":
            return -float(m["latencyMs"])
        if priority == "explainability":
            return float(m.get("explainabilityScore", -1.0))
        _, val, higher_better = _primary(m)
        signed = val if higher_better else -val
        if ptype == "regression" and priority == "balanced":
            signed -= 0.25 * max(0.0, float(m.get("generalizationGap", 0)))
        return signed

    # Never compare in-sample transductive anomaly models ahead of independent holdout models
    ranked = sorted(
        candidates,
        key=lambda m: (1 if m.get("ranking_comparable", True) else 0, score(m)),
        reverse=True,
    )
    top = ranked[0]
    m_name, m_val, higher_better = _primary(top)
    return enrich_tool_result_with_llm("compare_models_and_select_champion", {
        "training_job_id": training_job_id,
        "problem_type": ptype,
        "priority": priority,
        "priority_note": priority_note,
        "metric": m_name,
        "direction": "maximize" if higher_better else "minimize",
        "recommended_champion": {"name": top.get("name"), "runId": top.get("runId"), "metric": m_name, "value": m_val},
        "ranking": [
            {"rank": i + 1, "name": m.get("name"), "metric": _primary(m)[0], "value": _primary(m)[1], "ranking_comparable": bool(m.get("ranking_comparable", True))}
            for i, m in enumerate(ranked)
        ],
        "note": "Recommendation only — human approval required before registering/promoting or evaluating locked holdout.",
    })


@mcp.tool()
def recommend_regularization_plan(training_job_id: str) -> dict[str, Any]:
    """Category-aware regularization / tuning recommendation for the specified training_job_id."""
    job, models = _load_job_models(training_job_id)
    ptype = str(job.problem_type or "regression")
    candidates = [m for m in models if not m.get("isBaseline")] or list(models)
    if not candidates:
        raise ValueError(f"No models found for job '{training_job_id}'.")

    if ptype == "clustering":
        top = sorted(candidates, key=lambda x: x.get("silhouette") if x.get("silhouette") is not None else -1.0, reverse=True)[0]
        plan = {"strategy": "tune_k_or_covariance", "reason": f"Best silhouette={top.get('silhouette')} across {top.get('clusters_found')} clusters. Try Optuna over n_clusters/covariance_type/eps."}
        return enrich_tool_result_with_llm("recommend_regularization_plan", {"problem_type": ptype, "training_job_id": training_job_id, "based_on_model": top.get("name"), "recommended_plan": plan})
    if ptype == "anomaly_detection":
        top = sorted(candidates, key=lambda x: float(x.get("objective_score", 0.0)), reverse=True)[0]
        plan = {"strategy": "tune_contamination_or_nu", "reason": f"Top objective ({top.get('optimization_metric')})={top.get('objective_score')}. Tune contamination/n_estimators/nu with Optuna."}
        return enrich_tool_result_with_llm("recommend_regularization_plan", {"problem_type": ptype, "training_job_id": training_job_id, "based_on_model": top.get("name"), "recommended_plan": plan})
    if ptype == "forecasting":
        top = sorted(candidates, key=lambda x: float((x.get("metrics") or {}).get("cv_rmse_mean", 1e9)))[0]
        plan = {"strategy": "tune_lags_and_ridge_alpha", "reason": f"Best CV RMSE={(top.get('metrics') or {}).get('cv_rmse_mean')}. Increase ridge alpha or limit tree depth if multi-step rollout drifts."}
        return enrich_tool_result_with_llm("recommend_regularization_plan", {"problem_type": ptype, "training_job_id": training_job_id, "based_on_model": top.get("name"), "recommended_plan": plan})
    if ptype == "recommendation":
        top = sorted(candidates, key=lambda x: float((x.get("validation_metrics") or {}).get("ndcg_at_k", 0.0)), reverse=True)[0]
        plan = {"strategy": "tune_n_factors_or_neighbors", "reason": "Tune SVD latent n_factors or item-KNN top_neighbors on inner validation split to balance coverage and ranking."}
        return enrich_tool_result_with_llm("recommend_regularization_plan", {"problem_type": ptype, "training_job_id": training_job_id, "based_on_model": top.get("name"), "recommended_plan": plan})
    if ptype == "classification":
        top = sorted(candidates, key=lambda x: float((x.get("metrics") or {}).get("cv_f1_mean", 0.0)), reverse=True)[0]
        cv_f1 = float((top.get("metrics") or {}).get("cv_f1_mean", 0.0))
        val_f1 = float((top.get("metrics") or {}).get("f1", cv_f1))
        gap = abs(cv_f1 - val_f1)
        plan = {"preset": "strong", "reason": f"CV-Val F1 gap={gap:.3f}; lower LogisticRegression C / increase tree min_samples_leaf."} if gap >= 0.12 else {"preset": "moderate", "reason": f"CV F1={cv_f1:.3f}, Val F1={val_f1:.3f}; balanced regularization."}
        return enrich_tool_result_with_llm("recommend_regularization_plan", {"problem_type": ptype, "training_job_id": training_job_id, "based_on_model": top.get("name"), "recommended_plan": plan})

    top = sorted(candidates, key=lambda x: x.get("r2", -999), reverse=True)[0]
    gap = float(top.get("generalizationGap", 0))
    val_r2 = float(top.get("r2", 0))
    if gap >= 0.20:
        plan = {"preset": "strong", "reg_l2_lambda": 12.0, "tree_max_depth": 4, "tree_min_samples_leaf": 10, "reason": f"Large generalization gap ({gap:.2f}) signals possible overfitting."}
    elif val_r2 < 0.25 and gap < 0.08:
        plan = {"preset": "none", "reg_l2_lambda": 0.5, "tree_max_depth": 10, "tree_min_samples_leaf": 2, "reason": f"Low validation R² ({val_r2:.3f}) with tiny gap ({gap:.2f}) signals possible underfitting."}
    else:
        plan = {"preset": "moderate", "reg_l2_lambda": 3.0, "tree_max_depth": 6, "tree_min_samples_leaf": 5, "reason": f"Moderate gap ({gap:.2f}) and R² ({val_r2:.3f}); balanced regularization recommended."}
    return enrich_tool_result_with_llm("recommend_regularization_plan", {"problem_type": ptype, "training_job_id": training_job_id, "based_on_model": top["name"], "measured_val_r2": val_r2, "measured_gap": gap, "recommended_plan": plan})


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
    target_column: str = "",
    schema_name: str = "main",
    ml_category: str | None = None,
    training_job_id: str | None = None,
    time_column: str | None = None,
    user_column: str | None = None,
    item_column: str | None = None,
) -> dict[str, Any]:
    """Automatically select valid category-specific training parameters (category, algorithms, split, CV, regularization, Optuna, metric, timeout) from the real dataset."""
    from ml_engine.recommendations import auto_select_params_for_dataset
    with SessionLocal() as db:
        df = _load_df_from_connection(db, connection_id, schema_name, table_name)
    prior_gap = None
    if training_job_id:
        try:
            _, models = _load_job_models(training_job_id)
            top = next((m for m in models if not m.get("isBaseline")), None)
            if top and top.get("generalizationGap") is not None:
                prior_gap = float(top["generalizationGap"])
        except Exception:
            prior_gap = None
    return enrich_tool_result_with_llm("auto_select_training_parameters", auto_select_params_for_dataset(
        df,
        connection_id=connection_id,
        table_name=table_name,
        target_column=target_column,
        ml_category=ml_category,
        time_column=time_column,
        user_column=user_column,
        item_column=item_column,
        prior_generalization_gap=prior_gap,
    ))


@mcp.tool()
def check_deployment_readiness(registered_model_id: str) -> dict[str, Any]:
    """Check server-side production eligibility gates for a registered model version."""
    from backend.app.main import _check_production_eligibility
    from backend.app.models.entities import RegisteredModelEntry

    with SessionLocal() as db:
        rec = db.query(RegisteredModelEntry).filter(RegisteredModelEntry.id == registered_model_id).first()
        if not rec:
            raise ValueError(f"Registered model '{registered_model_id}' not found.")
        return enrich_tool_result_with_llm("check_deployment_readiness", _check_production_eligibility(db, rec, require_approved=True))


@mcp.tool()
def analyze_model_drift(deployment_id: str) -> dict[str, Any]:
    """Analyze real training-partition drift, latency, and alert evidence for a specific deployment_id."""
    from backend.app.main import get_monitoring

    with SessionLocal() as db:
        mon = get_monitoring(deployment_id=deployment_id, db=db)
        drifted = [f["feature"] for f in mon["drift"].get("features", []) if f.get("status") == "Drift Detected"]
        return enrich_tool_result_with_llm("analyze_model_drift", {
            "source": "deterministic_service",
            "deployment_id": deployment_id,
            "reference_scope": mon["mlflow"].get("reference_scope", ""),
            "drift_status": mon["drift"].get("status"),
            "drifted_features": drifted,
            "max_psi": mon["metrics"].get("max_psi"),
            "open_alerts": sum(1 for a in mon["alerts"] if a.get("status") == "Open"),
            "retraining_recommended": bool(drifted),
        })


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
