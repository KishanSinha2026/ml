from __future__ import annotations

import json
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

# Ensure workspace root is importable for ml_engine/
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml_engine.dataset_seed import generate_sales_customers_df
from ml_engine.profiler import profile_dataframe
from ml_engine.trainer import _try_import_sklearn, run_real_training_suite

from .core.config import settings
from .core.database import Base, SessionLocal, engine, get_db
from .models.entities import McpExecutionLog, SalesCustomerRow, TrainingRunRecord
from .services.mlflow_service import get_mlflow_status, list_registered_models, register_mlflow_model

app = FastAPI(title=settings.app_name, version="0.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _seed_database_if_empty(db: Session) -> None:
    count = db.query(SalesCustomerRow).count()
    if count == 0:
        df = generate_sales_customers_df(count=600, seed=20261225)
        db.bulk_insert_mappings(
            SalesCustomerRow,
            df.where(pd.notna(df), None).to_dict(orient="records"),
        )
        db.commit()


def _load_customers_df(db: Session) -> pd.DataFrame:
    rows = db.query(SalesCustomerRow).order_by(SalesCustomerRow.id.asc()).all()
    if not rows:
        _seed_database_if_empty(db)
        rows = db.query(SalesCustomerRow).order_by(SalesCustomerRow.id.asc()).all()
    data = [
        {
            "customer_id": r.customer_id,
            "age": r.age,
            "region": r.region,
            "contract_type": r.contract_type,
            "monthly_charges": r.monthly_charges,
            "support_tickets": r.support_tickets,
            "churned": r.churned,
            "tenure_months": r.tenure_months,
        }
        for r in rows
    ]
    return pd.DataFrame(data)


@app.on_event("startup")
def on_startup():
    Base.metadata.create_all(bind=engine)
    with SessionLocal() as db:
        _seed_database_if_empty(db)


# ---------- Schemas ----------

class RegenerateDatasetRequest(BaseModel):
    seed: int = 20261225
    noise_std: float = Field(5.5, ge=0.5, le=25.0)
    missing_rate: float = Field(0.025, ge=0.0, le=0.35)
    outlier_rate: float = Field(0.018, ge=0.0, le=0.2)
    shuffle_rows: bool = False


class ProfileRequest(BaseModel):
    target_column: str = "tenure_months"
    corr_method: str = "pearson"
    excluded_columns: list[str] = Field(default_factory=list)


class TrainRequest(BaseModel):
    target_column: str = "tenure_months"
    excluded_columns: list[str] = Field(default_factory=lambda: ["customer_id"])
    algorithms: list[str] = Field(default_factory=lambda: ["gradient_boosting", "decision_tree", "ridge", "random_forest"])
    cv_folds: int = Field(5, ge=2, le=10)
    test_size: float = Field(0.15, ge=0.05, le=0.4)
    val_size: float = Field(0.15, ge=0.05, le=0.4)
    random_seed: int = 42
    shuffle_split: bool = True
    remove_duplicates: bool = True
    reg_l1_alpha: float = 0.0
    reg_l2_lambda: float = 1.0
    elastic_l1_ratio: float = 0.5
    tree_max_depth: int = Field(12, ge=1, le=25)
    tree_min_samples_leaf: int = Field(1, ge=1, le=50)
    tree_subsample: float = Field(1.0, ge=0.3, le=1.0)
    tree_ccp_alpha: float = Field(0.0, ge=0.0, le=0.5)
    gap_threshold: float = 0.15
    low_score_threshold: float = 0.25
    bv_iterations: int = Field(8, ge=3, le=25)
    dataset_version: str = "v1.0"
    run_label: str = "ProvAI Real Training Run"


class RegisterModelRequest(BaseModel):
    run_id: str
    model_name: str = "sales_tenure_predictor"
    alias: str = "Candidate"


class McpInvokeRequest(BaseModel):
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


# ---------- Routes ----------

@app.get(f"{settings.api_prefix}/health")
def health():
    mlflow_status = get_mlflow_status()
    engine_name = "sklearn" if _try_import_sklearn() else "numpy_deterministic"
    return {
        "status": "ok",
        "database_url": settings.database_url.split("://")[0],
        "mlflow": mlflow_status,
        "mcp_server_url": settings.mcp_server_url,
        "llm_provider": settings.llm_provider,
        "mode": engine_name,
    }


@app.get(f"{settings.api_prefix}/datasets/sales/customers")
def get_sales_customers(db: Session = Depends(get_db)):
    df = _load_customers_df(db)
    return {
        "table": "sales.customers",
        "rows_count": len(df),
        "columns": list(df.columns),
        "rows": df.where(pd.notna(df), None).to_dict(orient="records"),
    }


@app.post(f"{settings.api_prefix}/datasets/regenerate")
def regenerate_dataset(req: RegenerateDatasetRequest, db: Session = Depends(get_db)):
    df = generate_sales_customers_df(
        count=600,
        seed=req.seed,
        noise_std=req.noise_std,
        missing_rate=req.missing_rate,
        outlier_rate=req.outlier_rate,
        shuffle_rows=req.shuffle_rows,
    )
    db.query(SalesCustomerRow).delete()
    db.bulk_insert_mappings(
        SalesCustomerRow,
        df.where(pd.notna(df), None).to_dict(orient="records"),
    )
    db.add(
        McpExecutionLog(
            id=f"mcp_{uuid.uuid4().hex[:8]}",
            tool_name="regenerate_dataset",
            module="data_profiling",
            status="completed",
            latency_ms=28,
            summary=f"Seeded real DB table sales_customers (seed={req.seed}, noise={req.noise_std}, miss={req.missing_rate}, outlier={req.outlier_rate}, shuffle={req.shuffle_rows})",
        )
    )
    db.commit()
    return {
        "rows_count": len(df),
        "seed": req.seed,
        "rows": df.where(pd.notna(df), None).to_dict(orient="records"),
    }


@app.post(f"{settings.api_prefix}/automl/profile")
def profile_data(req: ProfileRequest, db: Session = Depends(get_db)):
    df = _load_customers_df(db)
    report = profile_dataframe(
        df,
        target_column=req.target_column,
        corr_method=req.corr_method,
        excluded_columns=req.excluded_columns,
    )
    return report


@app.post(f"{settings.api_prefix}/automl/train")
def train_models(req: TrainRequest, db: Session = Depends(get_db)):
    df = _load_customers_df(db)
    result = run_real_training_suite(
        df,
        target_column=req.target_column,
        excluded_columns=req.excluded_columns,
        algorithms=req.algorithms,
        cv_folds=req.cv_folds,
        test_size=req.test_size,
        val_size=req.val_size,
        random_seed=req.random_seed,
        shuffle_split=req.shuffle_split,
        remove_duplicates=req.remove_duplicates,
        reg_l1_alpha=req.reg_l1_alpha,
        reg_l2_lambda=req.reg_l2_lambda,
        elastic_l1_ratio=req.elastic_l1_ratio,
        tree_max_depth=req.tree_max_depth,
        tree_min_samples_leaf=req.tree_min_samples_leaf,
        tree_subsample=req.tree_subsample,
        tree_ccp_alpha=req.tree_ccp_alpha,
        gap_threshold=req.gap_threshold,
        low_score_threshold=req.low_score_threshold,
        bv_iterations=req.bv_iterations,
        mlflow_tracking_uri=settings.mlflow_tracking_uri,
        mlflow_experiment_name=settings.mlflow_experiment_name,
        dataset_version=req.dataset_version,
        run_label=req.run_label,
    )

    best = next((m for m in result["models"] if not m["isBaseline"]), result["models"][0])
    rec = TrainingRunRecord(
        id=f"run_{uuid.uuid4().hex[:8]}",
        label=req.run_label,
        experiment_id=result["experiment_id"],
        parent_run_id=result["parent_run_id"],
        dataset_version=req.dataset_version,
        feature_count=len(result["feature_columns"]),
        excluded_columns_json=json.dumps(result["excluded_columns"]),
        duration_ms=result["duration_ms"],
        best_model=best["name"],
        best_r2=best["r2"],
        best_rmse=best["rmse"],
        best_mae=best["mae"],
        generalization_gap=best["generalizationGap"],
        cv_std=best["cvStd"],
        notes=f"L1={req.reg_l1_alpha}, L2={req.reg_l2_lambda}, depth={req.tree_max_depth}, leaf={req.tree_min_samples_leaf}, sub={req.tree_subsample}",
        mlflow_enabled=1 if result["mlflow_enabled"] else 0,
        payload_json=json.dumps(result),
    )
    db.add(rec)
    db.add(
        McpExecutionLog(
            id=f"mcp_{uuid.uuid4().hex[:8]}",
            tool_name="run_training_suite",
            module="training_execution",
            status="completed",
            latency_ms=result["duration_ms"],
            summary=f"Trained {len(result['models'])} real sklearn models · best={best['name']} (R²={best['r2']}, gap={best['generalizationGap']}) · MLflow={result['mlflow_enabled']}",
        )
    )
    db.commit()
    return result


@app.get(f"{settings.api_prefix}/experiments")
def list_experiments(db: Session = Depends(get_db)):
    records = db.query(TrainingRunRecord).order_by(TrainingRunRecord.created_at.desc()).limit(30).all()
    out = []
    for r in records:
        out.append(
            {
                "id": r.id,
                "label": r.label,
                "experimentId": r.experiment_id,
                "parentRunId": r.parent_run_id,
                "datasetVersion": r.dataset_version,
                "featureCount": r.feature_count,
                "excludedFeatures": json.loads(r.excluded_columns_json or "[]"),
                "durationMs": r.duration_ms,
                "bestModel": r.best_model,
                "bestR2": r.best_r2,
                "bestRmse": r.best_rmse,
                "bestMae": r.best_mae,
                "generalizationGap": r.generalization_gap,
                "cvStd": r.cv_std,
                "hyperparameterNotes": r.notes,
                "mlflowEnabled": bool(r.mlflow_enabled),
                "createdAt": r.created_at.strftime("%Y-%m-%d %H:%M UTC") if r.created_at else "",
                "models": json.loads(r.payload_json).get("models", []),
            }
        )
    return {"runs": out}


@app.get(f"{settings.api_prefix}/models")
def get_models():
    return {"models": list_registered_models()}


@app.post(f"{settings.api_prefix}/models/register")
def register_model(req: RegisterModelRequest):
    try:
        return register_mlflow_model(req.run_id, req.model_name, req.alias)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"MLflow registration failed: {exc}")


@app.get(f"{settings.api_prefix}/mcp/traces")
def get_mcp_traces(db: Session = Depends(get_db)):
    logs = db.query(McpExecutionLog).order_by(McpExecutionLog.created_at.desc()).limit(40).all()
    return {
        "traces": [
            {
                "id": l.id,
                "executionId": l.id,
                "timestamp": l.created_at.strftime("%H:%M:%S") if l.created_at else "",
                "toolName": l.tool_name,
                "module": l.module,
                "status": l.status,
                "latencyMs": l.latency_ms,
                "summary": l.summary,
            }
            for l in logs
        ]
    }


@app.post(f"{settings.api_prefix}/mcp/invoke")
def invoke_mcp_tool(req: McpInvokeRequest, db: Session = Depends(get_db)):
    """Thin backend gateway delegating to the same deterministic tools exposed by mcp_server/server.py."""
    df = _load_customers_df(db)
    t0 = datetime.utcnow()
    if req.tool_name == "detect_data_leakage":
        report = profile_dataframe(
            df,
            target_column=req.arguments.get("target_column", "tenure_months"),
            excluded_columns=req.arguments.get("excluded_columns", []),
        )
        result = {"leakage_findings": report["leakage_findings"], "target_associations": report["target_associations"]}
        module = "correlation_analysis"
        summary = f"Detected {len(report['leakage_findings'])} leakage findings on sales.customers"
    elif req.tool_name == "analyze_dataset_metadata":
        report = profile_dataframe(df, target_column=req.arguments.get("target_column", "tenure_months"))
        result = {
            "rows": report["rows"],
            "columns": report["columns"],
            "duplicates": report["duplicates"],
            "missing_cells": report["missing_cells"],
            "quality_score": report["quality_score"],
        }
        module = "model_configuration"
        summary = f"Profiled {report['rows']} rows x {report['columns']} cols · Quality {report['quality_score']['total']}/100"
    elif req.tool_name == "diagnose_overfitting":
        latest = db.query(TrainingRunRecord).order_by(TrainingRunRecord.created_at.desc()).first()
        if not latest:
            result = {"message": "No real training run logged yet."}
            summary = "No training run found for diagnosis"
        else:
            gap = latest.generalization_gap
            result = {
                "best_model": latest.best_model,
                "best_r2": latest.best_r2,
                "generalization_gap": gap,
                "diagnosis": "Possible Overfitting" if gap > 0.15 else "Healthy / Acceptable Gap",
                "recommended_action": "Lower max_depth to 6, raise min_samples_leaf to 5, increase L2 penalty" if gap > 0.15 else "No overfitting remediation required",
            }
            summary = f"{latest.best_model} gap={gap:.2f} -> {result['diagnosis']}"
        module = "model_diagnostics"
    else:
        raise HTTPException(status_code=404, detail=f"Unknown MCP tool: {req.tool_name}")

    latency_ms = max(1, int((datetime.utcnow() - t0).total_seconds() * 1000))
    exec_id = f"mcp_{uuid.uuid4().hex[:8]}"
    db.add(
        McpExecutionLog(
            id=exec_id,
            tool_name=req.tool_name,
            module=module,
            status="completed",
            latency_ms=latency_ms,
            summary=summary,
        )
    )
    db.commit()
    return {"execution_id": exec_id, "tool_name": req.tool_name, "latency_ms": latency_ms, "result": result}
