from __future__ import annotations

import io
import json
import re
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import Session

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml_engine.dataset_seed import generate_sales_customers_df
from ml_engine.drift import compute_drift_report
from ml_engine.profiler import profile_dataframe
from ml_engine.recommendations import generate_rule_recommendations
from ml_engine.trainer import (
    SUPPORTED_ALGORITHMS,
    TrainingCancelledError,
    _try_import_sklearn,
    evaluate_artifact_on_holdout,
    predict_from_artifact,
    run_real_training_suite,
)

from .core.config import DATA_DIR, settings
from .core.database import Base, SessionLocal, engine, get_db
from .core.security import decrypt_secret, encrypt_secret
from .models.entities import (
    ApprovalRequest,
    AuditLogEntry,
    ChampionSelection,
    DataConnection,
    DatasetSnapshot,
    DeploymentEntry,
    InferenceRequestLog,
    McpExecutionLog,
    MonitoringAlertEntry,
    MonitoringConfigEntry,
    RegisteredModelEntry,
    SalesCustomerRow,
    TrainingRunRecord,
)
from .services.mlflow_service import get_mlflow_status

app = FastAPI(title="ProvAI AutoML API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory registry of active background training jobs (real threads + real cancellation events)
_ACTIVE_JOBS: dict[str, dict[str, Any]] = {}
_JOBS_LOCK = threading.Lock()
ARTIFACTS_DIR = DATA_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


def _audit(db: Session, action: str, entity_type: str, entity_id: str = "", details: str = "", actor: str = "local_user") -> None:
    db.add(
        AuditLogEntry(
            id=f"aud_{uuid.uuid4().hex[:10]}",
            actor=actor,
            action=action,
            entity_type=entity_type,
            entity_id=entity_id,
            details=details,
        )
    )


def _seed_testing_env_if_empty(db: Session) -> None:
    # Only create the local SQLite testing database table & connection record (explicitly labelled TESTING env)
    if db.query(SalesCustomerRow).count() == 0:
        df = generate_sales_customers_df(count=600, seed=20261225)
        db.bulk_insert_mappings(
            SalesCustomerRow,
            df.where(pd.notna(df), None).to_dict(orient="records"),
        )
        db.commit()

    if not db.query(DataConnection).filter(DataConnection.id == "conn-local-testing").first():
        local_url = settings.database_url
        insp = inspect(engine)
        tables = insp.get_table_names()
        db.add(
            DataConnection(
                id="conn-local-testing",
                name="local-testing-db (SQLite)",
                engine="sqlite",
                category="Relational",
                environment="TESTING",
                host="local-file",
                port=None,
                database_name="provai_automl.db",
                username="read_only_local",
                encrypted_secret="",
                extra_config_json=json.dumps({"testing_environment": True}),
                connection_url_encrypted=encrypt_secret(local_url),
                status="healthy",
                last_error="",
                last_validated_at=datetime.utcnow(),
                tables_count=len(tables),
                schemas_count=1,
                read_only=1,
            )
        )
        db.commit()


def _build_sqlalchemy_url(payload: dict[str, Any]) -> str:
    eng = str(payload.get("engine", "postgresql")).lower()
    if eng == "sqlite":
        db_path = str(payload.get("database") or "").strip()
        if not db_path:
            raise ValueError("SQLite database path is required.")
        return db_path if db_path.startswith("sqlite:") else f"sqlite:///{db_path}"
    host = str(payload.get("host", "")).strip()
    database = str(payload.get("database", "")).strip()
    username = str(payload.get("username", "")).strip()
    password = str(payload.get("password", ""))
    port = int(payload.get("port") or (5432 if eng == "postgresql" else 3306 if eng in ("mysql", "mariadb") else 1433))
    if not host or not database or not username:
        raise ValueError("host, database, and username are required.")
    if eng == "postgresql":
        return f"postgresql+psycopg2://{username}:{password}@{host}:{port}/{database}"
    if eng in ("mysql", "mariadb"):
        return f"mysql+pymysql://{username}:{password}@{host}:{port}/{database}"
    if eng == "sqlserver":
        return f"mssql+pyodbc://{username}:{password}@{host}:{port}/{database}?driver=ODBC+Driver+17+for+SQL+Server"
    raise ValueError(f"Real live connector adapter for '{eng}' is not configured in this local environment.")


def _load_df_from_connection(
    db: Session,
    connection_id: str | None = None,
    schema_name: str | None = None,
    table_name: str | None = None,
    selected_columns: list[str] | None = None,
    row_filter_sql: str | None = None,
    custom_sql: str | None = None,
    sample_size: int | None = None,
) -> pd.DataFrame:
    if not connection_id or connection_id == "conn-local-testing":
        target_tbl = table_name or "sales_customers"
        if custom_sql and custom_sql.strip():
            q = custom_sql.strip()
            if not q.lower().startswith("select"):
                raise ValueError("Only read-only SELECT queries are permitted.")
            if any(bad in q.lower() for bad in (";drop ", ";delete ", ";update ", ";insert ", "alter ", "truncate ")):
                raise ValueError("Query rejected by read-only SQL policy.")
            return pd.read_sql_query(text(q), engine)
        # Validate table exists
        valid_tables = inspect(engine).get_table_names()
        if target_tbl not in valid_tables:
            # Handle logical "customers" alias from schema tree
            if target_tbl == "customers" and "sales_customers" in valid_tables:
                target_tbl = "sales_customers"
            else:
                raise ValueError(f"Table '{target_tbl}' not found in local database.")
        tbl_cols = [c["name"] for c in inspect(engine).get_columns(target_tbl)]
        cols = [c for c in (selected_columns or tbl_cols) if c in tbl_cols]
        if not cols:
            cols = [c for c in tbl_cols if c != "id"]
        sql = f'SELECT {", ".join(cols)} FROM "{target_tbl}"'
        if row_filter_sql and row_filter_sql.strip():
            rf = row_filter_sql.strip()
            if any(bad in rf.lower() for bad in (";", "drop ", "delete ", "update ", "insert ")):
                raise ValueError("Row filter rejected by read-only policy.")
            sql += f" WHERE ({rf})"
        if sample_size and sample_size > 0:
            sql += f" LIMIT {int(sample_size)}"
        df = pd.read_sql_query(text(sql), engine)
        if "id" in df.columns and target_tbl == "sales_customers" and (not selected_columns or "id" not in selected_columns):
            df = df.drop(columns=["id"])
        return df

    conn = db.query(DataConnection).filter(DataConnection.id == connection_id).first()
    if not conn:
        raise ValueError(f"Connection '{connection_id}' not found.")
    url = decrypt_secret(conn.connection_url_encrypted)
    ext_engine = create_engine(url, connect_args={"connect_timeout": 5} if "postgres" in url else {})
    try:
        tbl = table_name or "customers"
        qual = f'"{schema_name}"."{tbl}"' if schema_name and schema_name not in ("main", "") else f'"{tbl}"'
        if custom_sql and custom_sql.strip():
            q = custom_sql.strip()
            if not q.lower().startswith("select"):
                raise ValueError("Only read-only SELECT queries are permitted.")
            return pd.read_sql_query(text(q), ext_engine)
        cols = ", ".join(selected_columns) if selected_columns else "*"
        sql = f"SELECT {cols} FROM {qual}"
        if row_filter_sql and row_filter_sql.strip():
            sql += f" WHERE ({row_filter_sql.strip()})"
        if sample_size and sample_size > 0:
            sql += f" LIMIT {int(sample_size)}"
        return pd.read_sql_query(text(sql), ext_engine)
    finally:
        ext_engine.dispose()


@app.on_event("startup")
def on_startup():
    Base.metadata.create_all(bind=engine)
    with SessionLocal() as db:
        _seed_testing_env_if_empty(db)


# ---------- Pydantic Schemas ----------

class ConnectionTestRequest(BaseModel):
    engine: str = "postgresql"
    host: str = ""
    port: int | None = None
    database: str = ""
    username: str = ""
    password: str = ""


class ConnectionCreateRequest(ConnectionTestRequest):
    name: str
    category: str = "Relational"
    environment: str = "DEV"


class DatasetSnapshotRequest(BaseModel):
    name: str
    description: str = ""
    connection_id: str = "conn-local-testing"
    schema_name: str = "main"
    table_name: str = "sales_customers"
    selected_columns: list[str] = Field(default_factory=list)
    joins: list[dict[str, Any]] = Field(default_factory=list)
    row_filter_sql: str = ""
    custom_sql: str = ""
    sampling_strategy: str = "none"
    sample_size: int = 0


class RegenerateTestingDatasetRequest(BaseModel):
    seed: int = 20261225
    noise_std: float = Field(5.5, ge=0.5, le=25.0)
    missing_rate: float = Field(0.025, ge=0.0, le=0.35)
    outlier_rate: float = Field(0.018, ge=0.0, le=0.2)
    shuffle_rows: bool = False


class ProfileRequest(BaseModel):
    connection_id: str = "conn-local-testing"
    schema_name: str = "main"
    table_name: str = "sales_customers"
    target_column: str = "tenure_months"
    corr_method: str = "pearson"
    excluded_columns: list[str] = Field(default_factory=list)
    row_filter_sql: str = ""
    custom_sql: str = ""
    sample_size: int = 0


class TrainRequest(BaseModel):
    connection_id: str = "conn-local-testing"
    schema_name: str = "main"
    table_name: str = "sales_customers"
    selected_columns: list[str] = Field(default_factory=list)
    row_filter_sql: str = ""
    custom_sql: str = ""
    sample_size: int = 0
    target_column: str = "tenure_months"
    excluded_columns: list[str] = Field(default_factory=lambda: ["customer_id"])
    prep_configs: dict[str, dict[str, Any]] = Field(default_factory=dict)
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
    tree_max_depth: int = Field(6, ge=1, le=25)
    tree_min_samples_leaf: int = Field(5, ge=1, le=50)
    tree_subsample: float = Field(0.85, ge=0.3, le=1.0)
    tree_ccp_alpha: float = Field(0.0, ge=0.0, le=0.5)
    gap_threshold: float = 0.15
    low_score_threshold: float = 0.25
    bv_iterations: int = Field(8, ge=3, le=25)
    dataset_version: str = "v1.0"
    run_label: str = "ProvAI Training Run"


class ChampionSelectRequest(BaseModel):
    training_job_id: str
    model_run_id: str
    model_name: str
    priority: str = "balanced"
    approved_by: str = "Prateek Sharma"


class RegisterModelRequest(BaseModel):
    training_job_id: str
    run_id: str
    model_name: str = "sales_tenure_predictor"
    alias: str = "Candidate"
    owner: str = "Prateek Sharma"


class PromoteModelRequest(BaseModel):
    alias: str
    actor: str = "Prateek Sharma"
    notes: str = ""


class CreateDeploymentRequest(BaseModel):
    registered_model_id: str
    name: str
    environment: str = "Staging"
    deployment_type: str = "REST API"
    compute_profile: str = "small"
    auth_mode: str = "Bearer Token"
    rate_limit_rpm: int = 300
    timeout_sec: int = 30


class PredictRequest(BaseModel):
    features: dict[str, Any]


class MonitoringConfigRequest(BaseModel):
    deployment_id: str = ""
    psi_threshold: float = 0.2
    ks_alpha: float = 0.05
    frequency: str = "Daily"


class McpInvokeRequest(BaseModel):
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


# ---------- Health & Capabilities ----------

@app.get(f"{settings.api_prefix}/health")
def health():
    engine_name = "sklearn" if _try_import_sklearn() else "numpy_deterministic"
    return {
        "status": "ok",
        "database_url": settings.database_url.split("://")[0],
        "mlflow": get_mlflow_status(),
        "mcp_server_url": settings.mcp_server_url,
        "llm_provider": settings.llm_provider,
        "mode": engine_name,
        "supported_algorithms": list(SUPPORTED_ALGORITHMS.keys()),
        "sklearn_available": engine_name == "sklearn",
    }


# ---------- Step 1: Real Database Connections ----------

@app.get(f"{settings.api_prefix}/connections")
def list_connections(db: Session = Depends(get_db)):
    rows = db.query(DataConnection).order_by(DataConnection.created_at.desc()).all()
    return {
        "connections": [
            {
                "id": r.id,
                "name": r.name,
                "engine": r.engine,
                "category": r.category,
                "environment": r.environment,
                "host": r.host,
                "port": r.port,
                "database": r.database_name,
                "status": r.status,
                "lastError": r.last_error,
                "lastValidated": r.last_validated_at.strftime("%Y-%m-%d %H:%M UTC") if r.last_validated_at else "Never",
                "tablesCount": r.tables_count,
                "schemasCount": r.schemas_count,
                "readOnly": bool(r.read_only),
                "details": json.loads(r.extra_config_json or "{}"),
            }
            for r in rows
        ]
    }


@app.post(f"{settings.api_prefix}/connections/upload-csv")
async def upload_csv_dataset(
    file: UploadFile = File(...),
    table_name: str = Form(""),
    db: Session = Depends(get_db),
):
    filename = (file.filename or "").strip()
    if not filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")
    raw = await file.read()
    if not raw or len(raw) == 0:
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")
    if len(raw) > 25 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="CSV exceeds 25 MB upload limit.")

    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {exc}")

    if df.empty or len(df.columns) < 2:
        raise HTTPException(status_code=400, detail="CSV must contain at least 1 row and 2 columns.")

    # Sanitize column names safely for SQL & ML pipelines
    clean_cols: list[str] = []
    seen: dict[str, int] = {}
    for idx, c in enumerate(df.columns):
        base = re.sub(r"[^a-zA-Z0-9_]+", "_", str(c).strip().lower()).strip("_")
        if not base:
            base = f"col_{idx}"
        if base[0].isdigit():
            base = f"c_{base}"
        count = seen.get(base, 0)
        seen[base] = count + 1
        clean_cols.append(base if count == 0 else f"{base}_{count}")
    df.columns = clean_cols

    stem = Path(filename).stem
    raw_tname = table_name.strip() or stem
    safe_tname = re.sub(r"[^a-zA-Z0-9_]+", "_", raw_tname.lower()).strip("_")
    if not safe_tname:
        safe_tname = f"csv_upload_{uuid.uuid4().hex[:6]}"
    if safe_tname[0].isdigit():
        safe_tname = f"tbl_{safe_tname}"

    # Prevent overwriting internal platform metadata tables
    reserved = {
        "data_connections",
        "dataset_versions",
        "training_jobs",
        "champion_selections",
        "registered_model_references",
        "approval_requests",
        "deployments",
        "inference_logs",
        "monitoring_configurations",
        "monitoring_alerts",
        "mcp_tool_executions",
        "audit_logs",
    }
    if safe_tname in reserved:
        safe_tname = f"csv_{safe_tname}"

    df.to_sql(safe_tname, engine, if_exists="replace", index=False)

    # Refresh connection metadata counts
    insp = inspect(engine)
    tables = insp.get_table_names()
    conn_rec = db.query(DataConnection).filter(DataConnection.id == "conn-local-testing").first()
    if conn_rec:
        conn_rec.tables_count = len(tables)
        conn_rec.last_validated_at = datetime.utcnow()

    sid = f"ds-{uuid.uuid4().hex[:8]}"
    db.add(
        DatasetSnapshot(
            id=sid,
            name=safe_tname,
            description=f"Uploaded from CSV file: {filename}",
            connection_id="conn-local-testing",
            schema_name="main",
            table_name=safe_tname,
            version="v1.0",
            row_count=len(df),
            column_count=len(df.columns),
            selected_columns_json=json.dumps(list(df.columns)),
            sampling_strategy="none",
            sample_size=len(df),
        )
    )
    _audit(db, "csv_uploaded", "dataset", sid, f"{filename} -> table '{safe_tname}' ({len(df)} rows x {len(df.columns)} cols)")
    db.commit()

    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in df.columns if c not in num_cols]
    suggested_target = num_cols[-1] if num_cols else df.columns[-1]

    return {
        "snapshot_id": sid,
        "connection_id": "conn-local-testing",
        "schema_name": "main",
        "table_name": safe_tname,
        "filename": filename,
        "rows_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "columns": list(df.columns),
        "numeric_columns": num_cols,
        "categorical_columns": cat_cols,
        "suggested_target": suggested_target,
        "rows": df.where(pd.notna(df), None).to_dict(orient="records"),
    }


@app.post(f"{settings.api_prefix}/connections/test")
def test_connection(req: ConnectionTestRequest):
    t0 = time.perf_counter()
    try:
        url = _build_sqlalchemy_url(req.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    test_engine = create_engine(url, connect_args={"connect_timeout": 5} if "postgres" in url else {})
    try:
        with test_engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        insp = inspect(test_engine)
        schemas = insp.get_schema_names()
        tables = insp.get_table_names()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "ok": True,
            "latency_ms": latency_ms,
            "schemas_count": len(schemas),
            "tables_count": len(tables),
            "message": f"Connected successfully in {latency_ms} ms ({len(schemas)} schemas, {len(tables)} tables).",
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Connection failed: {exc}")
    finally:
        test_engine.dispose()


@app.post(f"{settings.api_prefix}/connections")
def create_connection(req: ConnectionCreateRequest, db: Session = Depends(get_db)):
    t0 = time.perf_counter()
    try:
        url = _build_sqlalchemy_url(req.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    test_engine = create_engine(url, connect_args={"connect_timeout": 5} if "postgres" in url else {})
    try:
        with test_engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        insp = inspect(test_engine)
        schemas = insp.get_schema_names()
        tables = insp.get_table_names()
        status = "healthy"
        last_err = ""
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Connection validation failed; not saved: {exc}")
    finally:
        test_engine.dispose()

    cid = f"conn-{uuid.uuid4().hex[:8]}"
    rec = DataConnection(
        id=cid,
        name=req.name,
        engine=req.engine,
        category=req.category,
        environment=req.environment,
        host=req.host or "local",
        port=req.port,
        database_name=req.database,
        username=req.username,
        encrypted_secret=encrypt_secret(req.password),
        extra_config_json=json.dumps({"latency_ms": round((time.perf_counter() - t0) * 1000.0, 1)}),
        connection_url_encrypted=encrypt_secret(url),
        status=status,
        last_error=last_err,
        last_validated_at=datetime.utcnow(),
        tables_count=len(tables),
        schemas_count=len(schemas),
        read_only=1,
    )
    db.add(rec)
    _audit(db, "connection_created", "data_connection", cid, f"{req.name} ({req.engine})")
    db.commit()
    return {"id": cid, "status": status, "tables_count": len(tables), "schemas_count": len(schemas)}


@app.post(f"{settings.api_prefix}/connections/{{conn_id}}/test")
def test_saved_connection(conn_id: str, db: Session = Depends(get_db)):
    rec = db.query(DataConnection).filter(DataConnection.id == conn_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Connection not found.")
    t0 = time.perf_counter()
    url = decrypt_secret(rec.connection_url_encrypted)
    test_engine = create_engine(url, connect_args={"connect_timeout": 5} if "postgres" in url else {})
    try:
        with test_engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        insp = inspect(test_engine)
        schemas = insp.get_schema_names()
        tables = insp.get_table_names()
        rec.status = "healthy"
        rec.last_error = ""
        rec.last_validated_at = datetime.utcnow()
        rec.schemas_count = len(schemas)
        rec.tables_count = len(tables)
        db.commit()
        return {
            "ok": True,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "schemas_count": len(schemas),
            "tables_count": len(tables),
        }
    except Exception as exc:
        rec.status = "error"
        rec.last_error = str(exc)
        db.commit()
        raise HTTPException(status_code=400, detail=f"Connection test failed: {exc}")
    finally:
        test_engine.dispose()


# ---------- Step 2: Real Schema Discovery & Dataset Preview ----------

@app.get(f"{settings.api_prefix}/connections/{{conn_id}}/schemas")
def discover_schemas(conn_id: str, db: Session = Depends(get_db)):
    rec = db.query(DataConnection).filter(DataConnection.id == conn_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Connection not found.")
    url = decrypt_secret(rec.connection_url_encrypted)
    target_engine = engine if conn_id == "conn-local-testing" else create_engine(url)
    try:
        insp = inspect(target_engine)
        schema_names = insp.get_schema_names()
        if not schema_names:
            schema_names = ["main"]
        groups = []
        for s_name in schema_names:
            if s_name in ("information_schema", "pg_catalog"):
                continue
            tables_out = []
            tbl_list = insp.get_table_names(schema=None if s_name == "main" else s_name)
            for t_name in tbl_list:
                cols_info = insp.get_columns(t_name, schema=None if s_name == "main" else s_name)
                pk_cols = set(insp.get_pk_constraint(t_name, schema=None if s_name == "main" else s_name).get("constrained_columns", []))
                try:
                    with target_engine.connect() as conn:
                        cnt = int(conn.execute(text(f'SELECT COUNT(*) FROM "{t_name}"')).scalar() or 0)
                except Exception:
                    cnt = 0
                cols_out = []
                for c in cols_info:
                    dt = str(c["type"]).upper()
                    mapped = "INT" if "INT" in dt else "FLOAT" if any(k in dt for k in ("FLOAT", "REAL", "NUMERIC", "DOUBLE", "DEC")) else "DATE" if "DATE" in dt else "TIMESTAMP" if "TIME" in dt else "VARCHAR"
                    cols_out.append(
                        {
                            "name": c["name"],
                            "dataType": mapped,
                            "nullable": bool(c.get("nullable", True)),
                            "isPrimaryKey": c["name"] in pk_cols,
                            "uniqueCount": 0,
                            "missingPct": 0.0,
                            "sampleValues": [],
                        }
                    )
                tables_out.append(
                    {
                        "name": t_name,
                        "schema": s_name,
                        "type": "TABLE",
                        "rowCount": cnt,
                        "description": f"Live table discovered from {rec.name}",
                        "columns": cols_out,
                    }
                )
            groups.append({"name": s_name, "tables": tables_out})
        return {"connection_id": conn_id, "schemas": groups}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Schema discovery failed: {exc}")
    finally:
        if conn_id != "conn-local-testing":
            target_engine.dispose()


@app.get(f"{settings.api_prefix}/datasets/{{conn_id}}/preview")
def preview_dataset(conn_id: str, table: str = "sales_customers", schema: str = "main", limit: int = 50, db: Session = Depends(get_db)):
    try:
        df = _load_df_from_connection(db, conn_id, schema, table, sample_size=min(200, max(1, limit)))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {
        "table": table,
        "schema": schema,
        "rows_count": len(df),
        "columns": list(df.columns),
        "rows": df.where(pd.notna(df), None).to_dict(orient="records"),
    }


@app.get(f"{settings.api_prefix}/datasets/sales/customers")
def get_sales_customers(db: Session = Depends(get_db)):
    df = _load_df_from_connection(db, "conn-local-testing", "main", "sales_customers")
    return {
        "table": "sales_customers",
        "testing_environment": True,
        "rows_count": len(df),
        "columns": list(df.columns),
        "rows": df.where(pd.notna(df), None).to_dict(orient="records"),
    }


@app.post(f"{settings.api_prefix}/datasets/regenerate")
def regenerate_testing_dataset(req: RegenerateTestingDatasetRequest, db: Session = Depends(get_db)):
    df = generate_sales_customers_df(
        count=600,
        seed=req.seed,
        noise_std=req.noise_std,
        missing_rate=req.missing_rate,
        outlier_rate=req.outlier_rate,
        shuffle_rows=req.shuffle_rows,
    )
    db.query(SalesCustomerRow).delete()
    db.bulk_insert_mappings(SalesCustomerRow, df.where(pd.notna(df), None).to_dict(orient="records"))
    _audit(db, "testing_dataset_regenerated", "dataset", "sales_customers", f"seed={req.seed}, noise={req.noise_std}")
    db.commit()
    return {
        "testing_environment": True,
        "rows_count": len(df),
        "seed": req.seed,
        "rows": df.where(pd.notna(df), None).to_dict(orient="records"),
    }


@app.post(f"{settings.api_prefix}/datasets/snapshots")
def create_snapshot(req: DatasetSnapshotRequest, db: Session = Depends(get_db)):
    df = _load_df_from_connection(
        db,
        req.connection_id,
        req.schema_name,
        req.table_name,
        req.selected_columns or None,
        req.row_filter_sql or None,
        req.custom_sql or None,
        req.sample_size or None,
    )
    existing = db.query(DatasetSnapshot).filter(DatasetSnapshot.name == req.name).count()
    ver = f"v1.{existing}"
    sid = f"ds-{uuid.uuid4().hex[:8]}"
    rec = DatasetSnapshot(
        id=sid,
        name=req.name,
        description=req.description,
        connection_id=req.connection_id,
        schema_name=req.schema_name,
        table_name=req.table_name,
        version=ver,
        row_count=len(df),
        column_count=len(df.columns),
        selected_columns_json=json.dumps(list(df.columns)),
        joins_json=json.dumps(req.joins),
        row_filter_sql=req.row_filter_sql,
        custom_sql=req.custom_sql,
        sampling_strategy=req.sampling_strategy,
        sample_size=req.sample_size or len(df),
    )
    db.add(rec)
    _audit(db, "snapshot_created", "dataset_version", sid, f"{req.name} {ver} ({len(df)}x{len(df.columns)})")
    db.commit()
    return {"id": sid, "name": req.name, "version": ver, "row_count": len(df), "column_count": len(df.columns)}


@app.get(f"{settings.api_prefix}/datasets/snapshots")
def list_snapshots(db: Session = Depends(get_db)):
    rows = db.query(DatasetSnapshot).order_by(DatasetSnapshot.created_at.desc()).all()
    return {
        "snapshots": [
            {
                "id": r.id,
                "name": r.name,
                "description": r.description,
                "connectionId": r.connection_id,
                "schemaName": r.schema_name,
                "tableName": r.table_name,
                "version": r.version,
                "rowCount": r.row_count,
                "columnCount": r.column_count,
                "createdAt": r.created_at.strftime("%Y-%m-%d %H:%M UTC") if r.created_at else "",
            }
            for r in rows
        ]
    }


# ---------- Step 4: Real EDA Profiling & Rule Recommendations ----------

@app.post(f"{settings.api_prefix}/automl/profile")
def profile_data(req: ProfileRequest, db: Session = Depends(get_db)):
    try:
        df = _load_df_from_connection(
            db, req.connection_id, req.schema_name, req.table_name, None, req.row_filter_sql, req.custom_sql, req.sample_size
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    report = profile_dataframe(df, target_column=req.target_column, corr_method=req.corr_method, excluded_columns=req.excluded_columns)
    report["recommendations"] = generate_rule_recommendations(profile_report=report)
    return report


@app.post(f"{settings.api_prefix}/automl/recommendations")
def compute_recommendations(req: ProfileRequest, db: Session = Depends(get_db)):
    df = _load_df_from_connection(db, req.connection_id, req.schema_name, req.table_name)
    report = profile_dataframe(df, target_column=req.target_column, excluded_columns=req.excluded_columns)
    latest = db.query(TrainingRunRecord).order_by(TrainingRunRecord.created_at.desc()).first()
    models = json.loads(latest.payload_json).get("models", []) if latest else []
    recs = generate_rule_recommendations(profile_report=report, models=models)
    return {"source": "deterministic_rule", "recommendations": recs}


# ---------- Steps 5–6: Real Async Training Jobs + Progress + Cancellation ----------

def _run_training_job_worker(job_id: str, req: TrainRequest) -> None:
    cancel_event: threading.Event = _ACTIVE_JOBS[job_id]["cancel_event"]

    def progress_cb(stage: str, pct: int, msg: str):
        ts = datetime.utcnow().strftime("%H:%M:%S")
        line = f"[{ts}] [{stage}] {msg}"
        with _JOBS_LOCK:
            j = _ACTIVE_JOBS.get(job_id)
            if j:
                j["stage"] = stage
                j["progress"] = pct
                j["logs"].append(line)

    try:
        with SessionLocal() as db:
            df = _load_df_from_connection(
                db,
                req.connection_id,
                req.schema_name,
                req.table_name,
                req.selected_columns or None,
                req.row_filter_sql or None,
                req.custom_sql or None,
                req.sample_size or None,
            )
            art_dir = ARTIFACTS_DIR / job_id
            result = run_real_training_suite(
                df,
                target_column=req.target_column,
                excluded_columns=req.excluded_columns,
                prep_configs=req.prep_configs,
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
                artifact_dir=art_dir,
                cancel_event=cancel_event,
                progress_cb=progress_cb,
            )

            best = next((m for m in result["models"] if not m["isBaseline"]), result["models"][0])
            logs_copy = list(_ACTIVE_JOBS[job_id]["logs"])
            rec = TrainingRunRecord(
                id=job_id,
                label=req.run_label,
                status="completed",
                experiment_id=result["experiment_id"],
                parent_run_id=result["parent_run_id"],
                connection_id=req.connection_id,
                table_name=req.table_name,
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
                engine=result["engine"],
                notes=f"L1={req.reg_l1_alpha}, L2={req.reg_l2_lambda}, depth={req.tree_max_depth}, leaf={req.tree_min_samples_leaf}, sub={req.tree_subsample}",
                mlflow_enabled=1 if result["mlflow_enabled"] else 0,
                logs_json=json.dumps(logs_copy),
                payload_json=json.dumps(result),
                artifact_dir=result["artifact_dir"],
            )
            db.add(rec)
            db.add(
                McpExecutionLog(
                    id=f"exec_{uuid.uuid4().hex[:8]}",
                    tool_name="run_training_suite",
                    module="training_execution",
                    execution_mode="direct_backend_service",
                    status="completed",
                    latency_ms=result["duration_ms"],
                    arguments_json=json.dumps({"algorithms": req.algorithms, "depth": req.tree_max_depth, "leaf": req.tree_min_samples_leaf}),
                    summary=f"Trained {len(result['models'])} models ({result['engine']}) · best={best['name']} R²={best['r2']:.3f} · MLflow run {result['parent_run_id'][:8]}",
                )
            )
            _audit(db, "training_completed", "training_job", job_id, f"best={best['name']} R²={best['r2']:.3f}")
            db.commit()

            with _JOBS_LOCK:
                _ACTIVE_JOBS[job_id]["status"] = "completed"
                _ACTIVE_JOBS[job_id]["progress"] = 100
                _ACTIVE_JOBS[job_id]["result"] = result
    except TrainingCancelledError as exc:
        with _JOBS_LOCK:
            if job_id in _ACTIVE_JOBS:
                _ACTIVE_JOBS[job_id]["status"] = "cancelled"
                _ACTIVE_JOBS[job_id]["error"] = str(exc)
                _ACTIVE_JOBS[job_id]["logs"].append(f"[{datetime.utcnow().strftime('%H:%M:%S')}] [CANCELLED] {exc}")
    except Exception as exc:
        with _JOBS_LOCK:
            if job_id in _ACTIVE_JOBS:
                _ACTIVE_JOBS[job_id]["status"] = "failed"
                _ACTIVE_JOBS[job_id]["error"] = str(exc)
                _ACTIVE_JOBS[job_id]["logs"].append(f"[{datetime.utcnow().strftime('%H:%M:%S')}] [ERROR] {exc}")


@app.post(f"{settings.api_prefix}/automl/train/start")
def start_training_async(req: TrainRequest):
    engine_name = "sklearn" if _try_import_sklearn() else "numpy_deterministic"
    unsupported = [a for a in req.algorithms if a not in SUPPORTED_ALGORITHMS]
    if unsupported:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported algorithm(s) for active engine '{engine_name}': {', '.join(unsupported)}. Supported: {', '.join(SUPPORTED_ALGORITHMS.keys())}",
        )
    job_id = f"job_{uuid.uuid4().hex[:10]}"
    with _JOBS_LOCK:
        _ACTIVE_JOBS[job_id] = {
            "job_id": job_id,
            "status": "running",
            "stage": "Queued",
            "progress": 2,
            "logs": [f"[{datetime.utcnow().strftime('%H:%M:%S')}] [INFO] Job {job_id} started ({engine_name})"],
            "cancel_event": threading.Event(),
            "result": None,
            "error": None,
        }
    t = threading.Thread(target=_run_training_job_worker, args=(job_id, req), daemon=True)
    t.start()
    return {"job_id": job_id, "status": "running", "engine": engine_name}


@app.get(f"{settings.api_prefix}/automl/train/{{job_id}}")
def get_training_job_status(job_id: str, db: Session = Depends(get_db)):
    with _JOBS_LOCK:
        j = _ACTIVE_JOBS.get(job_id)
        if j:
            return {
                "job_id": j["job_id"],
                "status": j["status"],
                "stage": j["stage"],
                "progress": j["progress"],
                "logs": list(j["logs"]),
                "error": j["error"],
                "result": j["result"],
            }
    rec = db.query(TrainingRunRecord).filter(TrainingRunRecord.id == job_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Training job not found.")
    return {
        "job_id": rec.id,
        "status": rec.status,
        "stage": "Completed",
        "progress": 100,
        "logs": json.loads(rec.logs_json or "[]"),
        "error": None,
        "result": json.loads(rec.payload_json),
    }


@app.post(f"{settings.api_prefix}/automl/train/{{job_id}}/cancel")
def cancel_training_job(job_id: str):
    with _JOBS_LOCK:
        j = _ACTIVE_JOBS.get(job_id)
        if not j:
            raise HTTPException(status_code=404, detail="Active job not found.")
        j["cancel_event"].set()
        j["logs"].append(f"[{datetime.utcnow().strftime('%H:%M:%S')}] [INFO] Cancellation signal sent...")
        return {"job_id": job_id, "status": "cancelling"}


@app.post(f"{settings.api_prefix}/automl/train")
def train_models_sync(req: TrainRequest, db: Session = Depends(get_db)):
    try:
        df = _load_df_from_connection(
            db, req.connection_id, req.schema_name, req.table_name, req.selected_columns or None, req.row_filter_sql or None, req.custom_sql or None, req.sample_size or None
        )
        job_id = f"job_{uuid.uuid4().hex[:10]}"
        result = run_real_training_suite(
            df,
            target_column=req.target_column,
            excluded_columns=req.excluded_columns,
            prep_configs=req.prep_configs,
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
            artifact_dir=ARTIFACTS_DIR / job_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    best = next((m for m in result["models"] if not m["isBaseline"]), result["models"][0])
    rec = TrainingRunRecord(
        id=job_id,
        label=req.run_label,
        status="completed",
        experiment_id=result["experiment_id"],
        parent_run_id=result["parent_run_id"],
        connection_id=req.connection_id,
        table_name=req.table_name,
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
        engine=result["engine"],
        notes=f"L1={req.reg_l1_alpha}, L2={req.reg_l2_lambda}, depth={req.tree_max_depth}, leaf={req.tree_min_samples_leaf}, sub={req.tree_subsample}",
        mlflow_enabled=1 if result["mlflow_enabled"] else 0,
        logs_json=json.dumps([f"Trained {len(result['models'])} models in {result['duration_ms']} ms"]),
        payload_json=json.dumps(result),
        artifact_dir=result["artifact_dir"],
    )
    db.add(rec)
    db.commit()
    result["job_id"] = job_id
    return result


# ---------- Step 7: Real Experiments, Champion Selection & Holdout Test ----------

@app.get(f"{settings.api_prefix}/experiments")
def list_experiments(db: Session = Depends(get_db)):
    records = db.query(TrainingRunRecord).order_by(TrainingRunRecord.created_at.desc()).limit(50).all()
    out = []
    for r in records:
        payload = json.loads(r.payload_json)
        out.append(
            {
                "id": r.id,
                "label": r.label,
                "status": r.status,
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
                "engine": r.engine,
                "hyperparameterNotes": r.notes,
                "mlflowEnabled": bool(r.mlflow_enabled),
                "createdAt": r.created_at.strftime("%Y-%m-%d %H:%M UTC") if r.created_at else "",
                "models": payload.get("models", []),
                "splitCounts": payload.get("split_counts"),
            }
        )
    return {"runs": out}


@app.post(f"{settings.api_prefix}/automl/champion/select")
def select_champion(req: ChampionSelectRequest, db: Session = Depends(get_db)):
    job = db.query(TrainingRunRecord).filter(TrainingRunRecord.id == req.training_job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Training job not found.")
    cid = f"chp_{uuid.uuid4().hex[:8]}"
    entry = ChampionSelection(
        id=cid,
        training_job_id=req.training_job_id,
        model_run_id=req.model_run_id,
        model_name=req.model_name,
        priority=req.priority,
        approved_by=req.approved_by,
        status="Champion",
    )
    db.add(entry)
    db.add(
        ApprovalRequest(
            id=f"apr_{uuid.uuid4().hex[:8]}",
            entity_type="champion",
            entity_id=cid,
            requested_action="nominate_champion",
            actor=req.approved_by,
            decision="Approved",
            notes=f"Nominated {req.model_name} (run {req.model_run_id})",
        )
    )
    _audit(db, "champion_selected", "champion", cid, f"{req.model_name} ({req.model_run_id})", actor=req.approved_by)
    db.commit()
    return {"id": cid, "status": "Champion", "model_name": req.model_name, "model_run_id": req.model_run_id}


@app.post(f"{settings.api_prefix}/automl/champion/evaluate-holdout")
def evaluate_champion_holdout(training_job_id: str, model_run_id: str, db: Session = Depends(get_db)):
    job = db.query(TrainingRunRecord).filter(TrainingRunRecord.id == training_job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Training job not found.")
    payload = json.loads(job.payload_json)
    model = next((m for m in payload.get("models", []) if m.get("runId") == model_run_id), None)
    if not model or not model.get("artifactPath"):
        raise HTTPException(status_code=400, detail="Persisted fitted model artifact not found for this run. Re-run training first.")
    res = evaluate_artifact_on_holdout(model["artifactPath"])
    champ = db.query(ChampionSelection).filter(ChampionSelection.model_run_id == model_run_id).order_by(ChampionSelection.created_at.desc()).first()
    if champ:
        champ.holdout_evaluated = 1
        champ.holdout_r2 = res["r2"]
        champ.holdout_rmse = res["rmse"]
        champ.holdout_mae = res["mae"]
        champ.holdout_n = res["n_rows"]
    _audit(db, "holdout_evaluated", "model_run", model_run_id, f"R²={res['r2']}, RMSE={res['rmse']}, n={res['n_rows']}")
    db.commit()
    return res


# ---------- Step 8: Real MLflow Model Registry & Approvals ----------

@app.get(f"{settings.api_prefix}/models")
def list_models(db: Session = Depends(get_db)):
    rows = db.query(RegisteredModelEntry).order_by(RegisteredModelEntry.created_at.desc()).all()
    return {
        "models": [
            {
                "id": r.id,
                "name": r.name,
                "version": r.version,
                "experimentId": r.experiment_id,
                "runId": r.run_id,
                "datasetVersion": r.dataset_version,
                "algorithm": r.algorithm,
                "alias": r.alias,
                "approvalStatus": r.approval_status,
                "approvedBy": r.approved_by,
                "owner": r.owner,
                "r2": r.r2,
                "rmse": r.rmse,
                "mae": r.mae,
                "tags": json.loads(r.tags_json or "[]"),
                "limitations": r.limitations,
                "createdAt": r.created_at.strftime("%Y-%m-%d %H:%M UTC") if r.created_at else "",
            }
            for r in rows
        ]
    }


@app.post(f"{settings.api_prefix}/models/register")
def register_model(req: RegisterModelRequest, db: Session = Depends(get_db)):
    job = db.query(TrainingRunRecord).filter(TrainingRunRecord.id == req.training_job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Training job not found.")
    payload = json.loads(job.payload_json)
    m = next((x for x in payload.get("models", []) if x.get("runId") == req.run_id), None)
    if not m:
        raise HTTPException(status_code=404, detail=f"Model run '{req.run_id}' not found in job.")
    if not m.get("artifactPath") or not Path(m["artifactPath"]).exists():
        raise HTTPException(status_code=400, detail="Fitted model artifact file missing on disk; cannot register.")

    # Real MLflow Model Registry call — NEVER insert a local record if MLflow fails!
    try:
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
        run_info = client.get_run(req.run_id)
        try:
            client.get_registered_model(req.model_name)
        except Exception:
            client.create_registered_model(req.model_name, description="ProvAI AutoML registered model")
        artifact_source = f"{run_info.info.artifact_uri}/model"
        mv = client.create_model_version(name=req.model_name, source=artifact_source, run_id=req.run_id)
        client.set_registered_model_alias(name=req.model_name, alias=req.alias, version=mv.version)
        version_str = f"v{mv.version}"
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"MLflow Model Registry registration failed: {exc}")

    rid = f"reg_{uuid.uuid4().hex[:8]}"
    rec = RegisteredModelEntry(
        id=rid,
        name=req.model_name,
        version=version_str,
        experiment_id=job.experiment_id,
        run_id=req.run_id,
        dataset_version=job.dataset_version,
        algorithm=m["name"],
        alias=req.alias,
        approval_status="Pending Approval",
        owner=req.owner,
        r2=m["r2"],
        rmse=m["rmse"],
        mae=m["mae"],
        artifact_path=m["artifactPath"],
        limitations=m["healthExplanation"],
        tags_json=json.dumps([m["algorithmId"], job.engine, "mlflow-registered"]),
    )
    db.add(rec)
    _audit(db, "model_registered", "registered_model", rid, f"{req.model_name} {version_str} (run {req.run_id})", actor=req.owner)
    db.commit()
    return {"id": rid, "name": req.model_name, "version": version_str, "alias": req.alias, "run_id": req.run_id}


@app.post(f"{settings.api_prefix}/models/{{model_id}}/promote")
def promote_model(model_id: str, req: PromoteModelRequest, db: Session = Depends(get_db)):
    rec = db.query(RegisteredModelEntry).filter(RegisteredModelEntry.id == model_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Registered model not found.")
    if req.alias not in ("Candidate", "Champion", "Production"):
        raise HTTPException(status_code=400, detail="Invalid alias.")
    try:
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
        client.set_registered_model_alias(name=rec.name, alias=req.alias, version=rec.version.lstrip("v"))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"MLflow alias update failed: {exc}")

    rec.alias = req.alias
    rec.approval_status = "Approved"
    rec.approved_by = req.actor
    db.add(
        ApprovalRequest(
            id=f"apr_{uuid.uuid4().hex[:8]}",
            entity_type="registered_model",
            entity_id=rec.id,
            requested_action=f"promote_to_{req.alias}",
            actor=req.actor,
            decision="Approved",
            notes=req.notes,
        )
    )
    _audit(db, f"model_promoted_{req.alias.lower()}", "registered_model", rec.id, f"{rec.name} {rec.version} -> {req.alias}", actor=req.actor)
    db.commit()
    return {"id": rec.id, "alias": rec.alias, "approval_status": rec.approval_status}


# ---------- Step 8b: Real Model Deployments & REST Inference ----------

@app.get(f"{settings.api_prefix}/deployments")
def list_deployments(db: Session = Depends(get_db)):
    deps = db.query(DeploymentEntry).order_by(DeploymentEntry.created_at.desc()).all()
    out = []
    for d in deps:
        logs = db.query(InferenceRequestLog).filter(InferenceRequestLog.deployment_id == d.id).all()
        total_reqs = len(logs)
        errors = sum(1 for l in logs if not l.success)
        lats = [l.latency_ms for l in logs if l.success]
        p95 = float(np.percentile(lats, 95)) if lats else 0.0
        out.append(
            {
                "id": d.id,
                "name": d.name,
                "registeredModelId": d.registered_model_id,
                "modelName": d.model_name,
                "modelVersion": d.model_version,
                "environment": d.environment,
                "type": d.deployment_type,
                "status": d.status,
                "computeProfile": d.compute_profile,
                "endpointUrl": d.endpoint_url,
                "requestsCount": total_reqs,
                "errorRate": round((errors / total_reqs) * 100.0, 2) if total_reqs else 0.0,
                "p95LatencyMs": round(p95, 2),
                "replicas": d.replicas,
                "rateLimitRpm": d.rate_limit_rpm,
                "timeoutSec": d.timeout_sec,
                "authMode": d.auth_mode,
                "inputSchema": json.loads(d.input_schema_json or "[]"),
                "createdAt": d.created_at.strftime("%Y-%m-%d %H:%M UTC") if d.created_at else "",
            }
        )
    return {"deployments": out}


@app.post(f"{settings.api_prefix}/deployments")
def create_deployment(req: CreateDeploymentRequest, db: Session = Depends(get_db)):
    rm = db.query(RegisteredModelEntry).filter(RegisteredModelEntry.id == req.registered_model_id).first()
    if not rm:
        raise HTTPException(status_code=404, detail="Registered model not found.")
    if not Path(rm.artifact_path).exists():
        raise HTTPException(status_code=400, detail="Model artifact missing on disk; deployment aborted.")
    if req.environment == "Production" and rm.approval_status != "Approved":
        raise HTTPException(status_code=403, detail="Production deployment requires approved model status.")

    # Verify artifact loads & read input schema before marking deployment Running
    import pickle
    with open(rm.artifact_path, "rb") as f:
        bundle = pickle.load(f)
    schema_cols = bundle.get("feature_columns", [])

    dep_id = f"dep_{uuid.uuid4().hex[:8]}"
    endpoint = f"http://127.0.0.1:8008{settings.api_prefix}/deployments/{dep_id}/predict"
    dep = DeploymentEntry(
        id=dep_id,
        name=req.name,
        registered_model_id=rm.id,
        model_name=rm.name,
        model_version=rm.version,
        environment=req.environment,
        deployment_type=req.deployment_type,
        status="Running",
        compute_profile=req.compute_profile,
        endpoint_url=endpoint,
        artifact_path=rm.artifact_path,
        input_schema_json=json.dumps(schema_cols),
        auth_mode=req.auth_mode,
        rate_limit_rpm=req.rate_limit_rpm,
        timeout_sec=req.timeout_sec,
    )
    db.add(dep)
    _audit(db, "deployment_created", "deployment", dep_id, f"{req.name} -> {rm.name} {rm.version}")
    db.commit()
    return {"id": dep_id, "status": "Running", "endpoint_url": endpoint, "input_schema": schema_cols}


@app.post(f"{settings.api_prefix}/deployments/{{dep_id}}/status")
def update_deployment_status(dep_id: str, status: str, db: Session = Depends(get_db)):
    dep = db.query(DeploymentEntry).filter(DeploymentEntry.id == dep_id).first()
    if not dep:
        raise HTTPException(status_code=404, detail="Deployment not found.")
    if status not in ("Running", "Stopped"):
        raise HTTPException(status_code=400, detail="Invalid deployment status.")
    dep.status = status
    _audit(db, f"deployment_{status.lower()}", "deployment", dep_id, f"Status set to {status}")
    db.commit()
    return {"id": dep_id, "status": dep.status}


@app.post(f"{settings.api_prefix}/deployments/{{dep_id}}/predict")
def predict_deployment(dep_id: str, req: PredictRequest, db: Session = Depends(get_db)):
    dep = db.query(DeploymentEntry).filter(DeploymentEntry.id == dep_id).first()
    if not dep:
        raise HTTPException(status_code=404, detail="Deployment not found.")
    if dep.status != "Running":
        raise HTTPException(status_code=503, detail=f"Deployment is '{dep.status}', not Running.")
    try:
        res = predict_from_artifact(dep.artifact_path, req.features)
        db.add(
            InferenceRequestLog(
                id=f"inf_{uuid.uuid4().hex[:10]}",
                deployment_id=dep_id,
                input_json=json.dumps(req.features),
                prediction_value=res["prediction"],
                latency_ms=res["latency_ms"],
                success=1,
            )
        )
        db.commit()
        return {
            "deployment_id": dep_id,
            "model": f"{dep.model_name}:{dep.model_version}",
            "prediction": {res["target_column"]: res["prediction"]},
            "latency_ms": res["latency_ms"],
            "features_used": res["features_used"],
        }
    except Exception as exc:
        db.add(
            InferenceRequestLog(
                id=f"inf_{uuid.uuid4().hex[:10]}",
                deployment_id=dep_id,
                input_json=json.dumps(req.features),
                prediction_value=None,
                latency_ms=0.0,
                success=0,
                error_message=str(exc),
            )
        )
        db.commit()
        raise HTTPException(status_code=400, detail=str(exc))


# ---------- Step 9: Real Monitoring & Drift Detection ----------

@app.get(f"{settings.api_prefix}/monitoring")
def get_monitoring(deployment_id: str = "", db: Session = Depends(get_db)):
    cfg = db.query(MonitoringConfigEntry).first()
    if not cfg:
        cfg = MonitoringConfigEntry(id="mon-default", psi_threshold=0.2, ks_alpha=0.05, frequency="Daily")
        db.add(cfg)
        db.commit()

    logs_q = db.query(InferenceRequestLog)
    if deployment_id:
        logs_q = logs_q.filter(InferenceRequestLog.deployment_id == deployment_id)
    logs = logs_q.order_by(InferenceRequestLog.created_at.desc()).limit(500).all()

    total_reqs = len(logs)
    succ = sum(1 for l in logs if l.success)
    lats = [l.latency_ms for l in logs if l.success]
    p95 = round(float(np.percentile(lats, 95)), 2) if lats else 0.0

    ref_df = _load_df_from_connection(db, "conn-local-testing", "main", "sales_customers")
    cur_rows = [json.loads(l.input_json) for l in logs if l.success]
    cur_df = pd.DataFrame(cur_rows) if cur_rows else pd.DataFrame()
    features = [c for c in ref_df.columns if c not in ("customer_id", "tenure_months")]
    drift = compute_drift_report(ref_df, cur_df, features, cfg.psi_threshold, cfg.ks_alpha)

    alerts = db.query(MonitoringAlertEntry).order_by(MonitoringAlertEntry.created_at.desc()).limit(30).all()
    return {
        "config": {"psi_threshold": cfg.psi_threshold, "ks_alpha": cfg.ks_alpha, "frequency": cfg.frequency},
        "metrics": {
            "prediction_volume": total_reqs,
            "success_rate": round((succ / total_reqs) * 100.0, 2) if total_reqs else None,
            "error_rate": round(((total_reqs - succ) / total_reqs) * 100.0, 2) if total_reqs else None,
            "p95_latency_ms": p95 if total_reqs else None,
            "max_psi": max((f["psi"] for f in drift["features"]), default=None),
        },
        "drift": drift,
        "alerts": [
            {
                "id": a.id,
                "severity": a.severity,
                "metric": a.metric,
                "feature": a.feature,
                "message": a.message,
                "status": a.status,
                "detectedAt": a.created_at.strftime("%Y-%m-%d %H:%M UTC") if a.created_at else "",
            }
            for a in alerts
        ],
    }


@app.post(f"{settings.api_prefix}/monitoring/config")
def save_monitoring_config(req: MonitoringConfigRequest, db: Session = Depends(get_db)):
    cfg = db.query(MonitoringConfigEntry).first()
    if not cfg:
        cfg = MonitoringConfigEntry(id="mon-default")
        db.add(cfg)
    cfg.deployment_id = req.deployment_id
    cfg.psi_threshold = req.psi_threshold
    cfg.ks_alpha = req.ks_alpha
    cfg.frequency = req.frequency
    cfg.updated_at = datetime.utcnow()
    db.commit()
    return {"status": "saved", "psi_threshold": cfg.psi_threshold, "frequency": cfg.frequency}


@app.post(f"{settings.api_prefix}/monitoring/run")
def run_monitoring_check(deployment_id: str = "", db: Session = Depends(get_db)):
    res = get_monitoring(deployment_id, db)
    created = 0
    for a in res["drift"].get("alerts", []):
        db.add(
            MonitoringAlertEntry(
                id=f"alt_{uuid.uuid4().hex[:8]}",
                deployment_id=deployment_id,
                severity=a["severity"],
                metric=a["metric"],
                feature=a.get("feature", ""),
                value=a.get("value", 0.0),
                threshold=a.get("threshold", 0.0),
                message=a["message"],
                status="Open",
            )
        )
        created += 1
    db.commit()
    return {"status": res["drift"]["status"], "new_alerts": created, "drift": res["drift"]}


@app.post(f"{settings.api_prefix}/monitoring/alerts/{{alert_id}}/ack")
def ack_alert(alert_id: str, db: Session = Depends(get_db)):
    a = db.query(MonitoringAlertEntry).filter(MonitoringAlertEntry.id == alert_id).first()
    if not a:
        raise HTTPException(status_code=404, detail="Alert not found.")
    a.status = "Acknowledged"
    db.commit()
    return {"id": alert_id, "status": "Acknowledged"}


# ---------- MCP Traces & Direct Tool Invocation ----------

@app.get(f"{settings.api_prefix}/mcp/traces")
def get_mcp_traces(db: Session = Depends(get_db)):
    logs = db.query(McpExecutionLog).order_by(McpExecutionLog.created_at.desc()).limit(50).all()
    return {
        "traces": [
            {
                "id": l.id,
                "executionId": l.id,
                "timestamp": l.created_at.strftime("%H:%M:%S") if l.created_at else "",
                "toolName": l.tool_name,
                "module": l.module,
                "executionMode": l.execution_mode,
                "status": l.status,
                "latencyMs": l.latency_ms,
                "summary": l.summary,
            }
            for l in logs
        ]
    }


@app.post(f"{settings.api_prefix}/mcp/invoke")
def invoke_mcp_tool(req: McpInvokeRequest, db: Session = Depends(get_db)):
    df = _load_df_from_connection(db, "conn-local-testing", "main", "sales_customers")
    t0 = time.perf_counter()
    if req.tool_name == "detect_data_leakage":
        report = profile_dataframe(df, target_column=req.arguments.get("target_column", "tenure_months"), excluded_columns=req.arguments.get("excluded_columns", []))
        result = {"leakage_findings": report["leakage_findings"], "target_associations": report["target_associations"]}
        module = "correlation_analysis"
        summary = f"Detected {len(report['leakage_findings'])} leakage findings on sales_customers"
    elif req.tool_name == "analyze_dataset_metadata":
        report = profile_dataframe(df, target_column=req.arguments.get("target_column", "tenure_months"))
        result = {"rows": report["rows"], "columns": report["columns"], "duplicates": report["duplicates"], "missing_cells": report["missing_cells"], "quality_score": report["quality_score"]}
        module = "model_configuration"
        summary = f"Profiled {report['rows']}x{report['columns']} · Quality {report['quality_score']['total']}/100"
    elif req.tool_name == "diagnose_overfitting":
        latest = db.query(TrainingRunRecord).order_by(TrainingRunRecord.created_at.desc()).first()
        if not latest:
            result = {"message": "No training run logged yet."}
            summary = "No training run found for diagnosis"
        else:
            gap = latest.generalization_gap
            result = {
                "best_model": latest.best_model,
                "best_r2": latest.best_r2,
                "generalization_gap": gap,
                "diagnosis": "Possible Overfitting" if gap > 0.15 else "Healthy / Acceptable Gap",
            }
            summary = f"{latest.best_model} gap={gap:.2f} -> {result['diagnosis']}"
        module = "model_diagnostics"
    else:
        raise HTTPException(status_code=404, detail=f"Unknown tool: {req.tool_name}")

    latency_ms = max(1, round((time.perf_counter() - t0) * 1000))
    exec_id = f"exec_{uuid.uuid4().hex[:8]}"
    db.add(
        McpExecutionLog(
            id=exec_id,
            tool_name=req.tool_name,
            module=module,
            execution_mode="direct_backend_service",
            status="completed",
            latency_ms=latency_ms,
            arguments_json=json.dumps(req.arguments),
            summary=summary,
        )
    )
    db.commit()
    return {
        "execution_id": exec_id,
        "execution_mode": "direct_backend_service",
        "tool_name": req.tool_name,
        "latency_ms": latency_ms,
        "result": result,
    }


@app.get(f"{settings.api_prefix}/audit-logs")
def get_audit_logs(db: Session = Depends(get_db)):
    rows = db.query(AuditLogEntry).order_by(AuditLogEntry.created_at.desc()).limit(50).all()
    return {
        "logs": [
            {
                "id": r.id,
                "actor": r.actor,
                "action": r.action,
                "entityType": r.entity_type,
                "entityId": r.entity_id,
                "details": r.details,
                "createdAt": r.created_at.strftime("%Y-%m-%d %H:%M UTC") if r.created_at else "",
            }
            for r in rows
        ]
    }
