"""
ProvAI AutoML — Official Python MCP Server (FastMCP).

Works BOTH:
  - With an LLM client (via MCP tool discovery & structured invocation)
  - Without an LLM (called deterministically by FastAPI or any MCP inspector)

Run over Streamable HTTP (default port 8001):
    python -m mcp_server.server
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from mcp.server.mcpserver import MCPServer
from backend.app.core.config import settings
from backend.app.core.database import SessionLocal
from backend.app.main import _load_customers_df
from ml_engine.profiler import profile_dataframe
from ml_engine.trainer import run_real_training_suite

mcp = MCPServer("ProvAI-AutoML-MCP")


@mcp.tool()
def analyze_dataset_metadata(target_column: str = "tenure_months") -> dict[str, Any]:
    """Inspect active dataset schema, missingness, duplicates, and transparent quality score."""
    with SessionLocal() as db:
        df = _load_customers_df(db)
    report = profile_dataframe(df, target_column=target_column)
    return {
        "rows": report["rows"],
        "columns": report["columns"],
        "duplicates": report["duplicates"],
        "missing_cells": report["missing_cells"],
        "total_outliers": report["total_outliers"],
        "quality_score": report["quality_score"],
        "recommended_problem_type": "regression" if df[target_column].dtype.kind in "if" else "classification",
    }


@mcp.tool()
def detect_data_leakage(target_column: str = "tenure_months", excluded_columns: list[str] | None = None) -> dict[str, Any]:
    """Detect identifier-order leakage, post-outcome timing risks, and ranked target associations."""
    with SessionLocal() as db:
        df = _load_customers_df(db)
    report = profile_dataframe(df, target_column=target_column, excluded_columns=excluded_columns or [])
    return {
        "leakage_findings": report["leakage_findings"],
        "target_associations": report["target_associations"],
        "vif_scores": report["vif_scores"],
    }


@mcp.tool()
def diagnose_overfitting(
    train_r2: float,
    val_r2: float,
    gap_threshold: float = 0.15,
    low_score_threshold: float = 0.25,
) -> dict[str, Any]:
    """Diagnose underfitting/overfitting heuristically from train vs validation R² and propose config changes."""
    gap = round(train_r2 - val_r2, 3)
    if gap > gap_threshold:
        status = "Possible Overfitting"
        actions = [
            "Reduce tree max_depth (e.g., 12 -> 6)",
            "Increase min_samples_leaf (e.g., 1 -> 5)",
            "Enable subsampling (0.85) and increase L2 regularization",
        ]
    elif train_r2 < low_score_threshold and val_r2 < low_score_threshold:
        status = "Possible Underfitting"
        actions = [
            "Increase model capacity or reduce excessive regularization",
            "Engineer informative features or join orders_summary",
        ]
    else:
        status = "Healthy Generalization"
        actions = ["Proceed to Champion review and locked holdout evaluation"]
    return {
        "train_r2": train_r2,
        "val_r2": val_r2,
        "generalization_gap": gap,
        "diagnosis": status,
        "suggested_actions": actions,
    }


@mcp.tool()
def run_training_suite(
    target_column: str = "tenure_months",
    excluded_columns: list[str] | None = None,
    tree_max_depth: int = 6,
    tree_min_samples_leaf: int = 5,
    reg_l2_lambda: float = 3.0,
) -> dict[str, Any]:
    """Execute deterministic Scikit-learn cross-validated training and log runs to MLflow."""
    with SessionLocal() as db:
        df = _load_customers_df(db)
    res = run_real_training_suite(
        df,
        target_column=target_column,
        excluded_columns=excluded_columns or ["customer_id"],
        tree_max_depth=tree_max_depth,
        tree_min_samples_leaf=tree_min_samples_leaf,
        reg_l2_lambda=reg_l2_lambda,
        mlflow_tracking_uri=settings.mlflow_tracking_uri,
        mlflow_experiment_name=settings.mlflow_experiment_name,
        run_label="MCP Triggered Real Training",
    )
    return {
        "experiment_id": res["experiment_id"],
        "parent_run_id": res["parent_run_id"],
        "mlflow_enabled": res["mlflow_enabled"],
        "duration_ms": res["duration_ms"],
        "leaderboard": [
            {
                "name": m["name"],
                "r2": m["r2"],
                "rmse": m["rmse"],
                "mae": m["mae"],
                "gap": m["generalizationGap"],
                "health": m["health"],
            }
            for m in res["models"]
        ],
    }


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
