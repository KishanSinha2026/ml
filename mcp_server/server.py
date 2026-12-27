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
    target_column: str = "",
    schema_name: str = "main",
    selected_columns: list[str] | None = None,
    snapshot_id: str | None = None,
) -> dict[str, Any]:
    """Inspect metadata, missingness, duplicates, skewness/kurtosis, and transparent quality score for the specified dataset or immutable snapshot."""
    df = _load_mcp_df(connection_id, schema_name, table_name, snapshot_id=snapshot_id, selected_columns=selected_columns)
    report = profile_dataframe(df, target_column=target_column or None)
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
        "recommended_problem_type": (
            "unsupervised" if not target_column
            else "regression" if target_column in df.columns and df[target_column].dtype.kind in "if"
            else "classification"
        ),
    })


@mcp.tool()
def analyze_correlation_and_leakage(
    connection_id: str,
    table_name: str,
    target_column: str = "",
    schema_name: str = "main",
    corr_method: str = "pearson",
    corr_threshold: float = 0.85,
    excluded_columns: list[str] | None = None,
    snapshot_id: str | None = None,
) -> dict[str, Any]:
    """Compute associations (Pearson/Spearman/Kendall/Cramér's V/Mutual Info), VIF, high-correlation pairs, and leakage findings on the exact snapshot or table."""
    df = _load_mcp_df(connection_id, schema_name, table_name, snapshot_id=snapshot_id)
    report = profile_dataframe(df, target_column=target_column or None, corr_method=corr_method, excluded_columns=excluded_columns or [], corr_threshold=corr_threshold)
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
    selected_columns: list[str] | None = None,
    excluded_columns: list[str] | None = None,
    snapshot_id: str | None = None,
    ml_category: str | None = None,
    selected_algorithms: list[str] | None = None,
    time_column: str | None = None,
    group_column: str | None = None,
    user_column: str | None = None,
    item_column: str | None = None,
) -> dict[str, Any]:
    """Generate evidence-based structured preprocessing config and category-aware algorithm recommendations from the exact snapshot or table."""
    from ml_engine.recommendations import auto_select_params_for_dataset, recommend_preprocessing_config_logic
    protected = [c for c in (target_column, time_column, group_column, user_column, item_column) if c]
    eff_cols = list(dict.fromkeys([*(selected_columns or []), *protected])) if selected_columns else None
    df = _load_mcp_df(
        connection_id,
        schema_name,
        table_name,
        snapshot_id=snapshot_id,
        selected_columns=eff_cols,
    )
    report = profile_dataframe(df, target_column=target_column or None, excluded_columns=excluded_columns or [])
    recs = generate_rule_recommendations(profile_report=report)
    auto_res = auto_select_params_for_dataset(
        df, connection_id=connection_id, table_name=table_name,
        target_column=target_column, ml_category=ml_category,
        time_column=time_column, user_column=user_column, item_column=item_column,
    )
    prep_config = recommend_preprocessing_config_logic(
        report,
        ml_category=auto_res["ml_category"],
        target_column=target_column,
        selected_algorithms=selected_algorithms or auto_res["parameters"]["algorithms"],
        protected_columns=protected,
    )
    return enrich_tool_result_with_llm("recommend_preprocessing_and_algorithms", {
        "source": "deterministic_rule",
        "context": {"connection_id": connection_id, "table_name": table_name, "target_column": target_column, "snapshot_id": snapshot_id or "", "selected_columns": list(df.columns), "ml_category": auto_res["ml_category"]},
        "recommended_algorithms": auto_res["parameters"]["algorithms"],
        "preprocessing_config": prep_config,
        "recommendations": recs,
    })


@mcp.tool()
def recommend_validation_strategy(
    connection_id: str,
    table_name: str,
    target_column: str = "",
    schema_name: str = "main",
    snapshot_id: str | None = None,
    time_column: str | None = None,
) -> dict[str, Any]:
    """Recommend CV strategy (only backend-supported identifiers), fold count, and split ratios from the actual dataset."""
    from ml_engine.recommendations import recommend_validation_strategy_logic
    df = _load_mcp_df(connection_id, schema_name, table_name, snapshot_id=snapshot_id)
    return enrich_tool_result_with_llm(
        "recommend_validation_strategy",
        recommend_validation_strategy_logic(df, target_column=target_column, time_column=time_column, snapshot_id=snapshot_id),
    )


@mcp.tool()
def diagnose_model_health(
    training_job_id: str,
    model_run_id: str | None = None,
    gap_threshold: float = 0.15,
    low_score_threshold: float = 0.25,
) -> dict[str, Any]:
    """Category-aware model health diagnosis strictly for the specified training_job_id across all 6 ML categories."""
    from ml_engine.recommendations import diagnose_model_health_logic
    job, models = _load_job_models(training_job_id)
    return enrich_tool_result_with_llm(
        "diagnose_model_health",
        diagnose_model_health_logic(
            training_job_id=training_job_id,
            problem_type=str(job.problem_type or "regression"),
            models=models,
            model_run_id=model_run_id,
            gap_threshold=gap_threshold,
            low_score_threshold=low_score_threshold,
        ),
    )


@mcp.tool()
def compare_models_and_select_champion(
    training_job_id: str,
    priority: str = "balanced",
) -> dict[str, Any]:
    """Rank all trained candidates in a job across any of the 6 ML categories using appropriate metrics & directions."""
    from ml_engine.recommendations import compare_models_and_select_champion_logic
    job, models = _load_job_models(training_job_id)
    return enrich_tool_result_with_llm(
        "compare_models_and_select_champion",
        compare_models_and_select_champion_logic(
            training_job_id=training_job_id,
            problem_type=str(job.problem_type or "regression"),
            models=models,
            priority=priority,
        ),
    )


@mcp.tool()
def recommend_regularization_plan(training_job_id: str) -> dict[str, Any]:
    """Category-aware regularization / tuning recommendation for the specified training_job_id."""
    from ml_engine.recommendations import recommend_regularization_plan_logic
    job, models = _load_job_models(training_job_id)
    return enrich_tool_result_with_llm(
        "recommend_regularization_plan",
        recommend_regularization_plan_logic(
            training_job_id=training_job_id,
            problem_type=str(job.problem_type or "regression"),
            models=models,
        ),
    )


@mcp.tool()
def llm_explain_and_advise(
    connection_id: str,
    table_name: str,
    question: str,
    target_column: str = "",
    schema_name: str = "main",
    training_job_id: str | None = None,
    snapshot_id: str | None = None,
    ml_category: str = "",
) -> dict[str, Any]:
    """Send ONLY aggregated metadata and measured model metrics (never raw rows or secrets) to the configured Groq/Grok LLM."""
    llm_st = get_llm_status()
    if not llm_st["configured"]:
        raise ValueError("No API_KEY configured in .env for LLM analysis.")
    df = _load_mcp_df(connection_id, schema_name, table_name, snapshot_id=snapshot_id)
    report = profile_dataframe(df, target_column=target_column or None)
    models: list[dict[str, Any]] = []
    if training_job_id:
        ptype, raw_models = _load_job_models(training_job_id)
        models = [
            {
                "name": m.get("name"),
                "problem_type": ptype or ml_category or "regression",
                "metrics": m.get("metrics") or {
                    k: m.get(k) for k in ("r2", "rmse", "mae", "generalizationGap", "silhouette", "anomalies_detected", "anomaly_rate_pct")
                    if m.get(k) is not None
                },
                "health": m.get("health"),
            }
            for m in raw_models[:6]
        ]
    ctx = {
        "table": table_name,
        "target": target_column,
        "ml_category": ml_category,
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
    snapshot_id: str | None = None,
    selected_columns: list[str] | None = None,
    excluded_columns: list[str] | None = None,
) -> dict[str, Any]:
    """Automatically select valid category-specific training parameters (category, algorithms, split, CV, regularization, Optuna, metric, timeout) from the real dataset."""
    from ml_engine.recommendations import auto_select_params_for_dataset
    df = _load_mcp_df(connection_id, schema_name, table_name, snapshot_id=snapshot_id, selected_columns=selected_columns)
    if excluded_columns:
        keep = [c for c in df.columns if c not in set(excluded_columns) or c == target_column]
        if keep:
            df = df[keep]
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
