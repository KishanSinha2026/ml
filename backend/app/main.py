from __future__ import annotations

import io
import json
from typing import Literal
import httpx
import re
import sys
import threading
import time
import logging
import uuid
from datetime import datetime, timedelta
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

from ml_engine.association import mine_association_rules
from ml_engine.drift import compute_category_monitoring, compute_drift_report
from ml_engine.profiler import profile_dataframe
from ml_engine.recommendations import generate_rule_recommendations
from ml_engine.trainer import (
    OPTUNA_AVAILABLE,
    SUPPORTED_ALGORITHMS,
    TrainingCancelledError,
    TrainingTimeoutError,
    evaluate_artifact_on_holdout,
    run_real_training_suite,
)

from .core.config import DATA_DIR, settings
from .core.database import Base, SessionLocal, engine, get_db
from .core.security import (
    compute_file_sha256,
    decrypt_secret,
    encrypt_secret,
    validate_readonly_filter_sql,
    validate_readonly_select_sql,
    verify_artifact_integrity,
)
from ml_engine.sklearn_engine import (
    SKLEARN_ERROR,
    SUPPORTED_ANOMALY_MODELS,
    SUPPORTED_CLASSIFIERS,
    SUPPORTED_CLUSTERERS,
    get_library_versions,
    train_anomaly_suite,
    train_clustering_suite,
)
from sqlalchemy.exc import IntegrityError
from ml_engine.trainer import compute_canonical_holdout_fingerprint, compute_dataset_fingerprint, compute_observation_keys
from .models.entities import (
    ApprovalRequest,
    AuditLogEntry,
    ChampionSelection,
    DataConnection,
    DatasetSnapshot,
    DeploymentEntry,
    HoldoutObservation,
    HoldoutReservation,
    InferenceRequestLog,
    McpExecutionLog,
    MonitoringAlertEntry,
    MonitoringConfigEntry,
    RegisteredModelEntry,
    TrainingRunRecord,
)
from .services.llm_service import ask_llm_with_context, generate_llm_recommendations, get_llm_status
from .services.mlflow_service import (
    get_aliases_for_version,
    get_live_model_aliases,
    get_mlflow_status,
    pick_primary_alias,
    register_mlflow_model,
)
from .services.mlflow_serving import serving_manager
from ml_engine.feature_engineering import (
    SUPPORTED_SELECTION_METHODS,
    compute_pca_preview,
    run_feature_selection,
    validate_and_apply_expression,
)

app = FastAPI(title="ProvAI AutoML API", version="1.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_ACTIVE_JOBS: dict[str, dict[str, Any]] = {}
_JOBS_LOCK = threading.Lock()
_JOB_SUBMIT_LOCK = threading.Lock()
ARTIFACTS_DIR = DATA_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
SNAPSHOTS_DIR = DATA_DIR / "snapshots"
SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)


def _save_immutable_snapshot_file(snapshot_id: str, df: pd.DataFrame) -> tuple[str, str]:
    """Saves an immutable gzip-compressed CSV snapshot artifact and returns (path, sha256)."""
    snap_path = SNAPSHOTS_DIR / f"{snapshot_id}.csv.gz"
    df.to_csv(snap_path, index=False, compression="gzip")
    return str(snap_path), compute_file_sha256(snap_path)


def _load_df_from_snapshot(db: Session, snapshot_id: str) -> pd.DataFrame:
    snap = db.query(DatasetSnapshot).filter(DatasetSnapshot.id == snapshot_id).first()
    if not snap:
        raise ValueError(f"Dataset snapshot '{snapshot_id}' not found.")
    snap_path = SNAPSHOTS_DIR / f"{snapshot_id}.csv.gz"
    if not snap_path.exists():
        raise ValueError(f"Immutable snapshot file missing for '{snapshot_id}'.")
    if not snap.fingerprint_sha256 or len(snap.fingerprint_sha256) != 64:
        raise ValueError("Snapshot has no valid checksum.")
    verify_artifact_integrity(snap_path, snap.fingerprint_sha256)
    schema = json.loads(snap.dtypes_json or "{}")
    dates = [key for key, dtype in schema.items() if dtype.startswith("datetime")]
    frame = pd.read_csv(snap_path, compression="gzip", parse_dates=dates or False,
                        dtype={k: v for k, v in schema.items() if k not in dates},
                        float_precision="round_trip")
    if schema and list(frame) != list(schema):
        raise ValueError("Snapshot columns differ from the saved schema.")
    if frame.shape != (snap.row_count, snap.column_count):
        raise ValueError("Snapshot dimensions do not match its recorded schema.")
    return frame


def _df_to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    clean = df.replace([np.inf, -np.inf], np.nan)
    return json.loads(clean.to_json(orient="records", date_format="iso"))


def _audit(db: Session, action: str, entity_type: str, entity_id: str = "", details: str = "") -> None:
    db.add(
        AuditLogEntry(
            id=f"aud_{uuid.uuid4().hex[:10]}",
            actor="workspace_operator",
            action=action,
            entity_type=entity_type,
            entity_id=entity_id,
            details=details,
        )
    )


LOCAL_SCHEMA = "public" if engine.dialect.name == "postgresql" else "main"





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
    raise ValueError(f"Live connector adapter for '{eng}' is not installed in this environment.")


def _load_df_from_connection(
    db: Session,
    connection_id: str,
    schema_name: str,
    table_name: str,
    selected_columns: list[str] | None = None,
    row_filter_sql: str | None = None,
    custom_sql: str | None = None,
    sample_size: int | None = None,
) -> pd.DataFrame:
    if not connection_id:
        raise ValueError("connection_id is required.")
    if not table_name and not (custom_sql and custom_sql.strip()):
        raise ValueError("table_name or custom_sql is required.")

    conn_rec = db.query(DataConnection).filter(DataConnection.id == connection_id).first()
    if not conn_rec:
        raise ValueError(f"Connection '{connection_id}' not found. Never substituting another dataset.")

    is_local = decrypt_secret(conn_rec.connection_url_encrypted) == settings.database_url
    target_engine = engine if is_local else create_engine(decrypt_secret(conn_rec.connection_url_encrypted))
    try:
        if custom_sql and custom_sql.strip():
            safe_sql = validate_readonly_select_sql(custom_sql)
            return pd.read_sql_query(text(safe_sql), target_engine)

        valid_tables = inspect(target_engine).get_table_names(schema=None if schema_name in ("main", "") else schema_name)
        if table_name not in valid_tables:
            raise ValueError(f"Table '{table_name}' not found in connection '{connection_id}' (schema '{schema_name}').")

        tbl_cols = [c["name"] for c in inspect(target_engine).get_columns(table_name, schema=None if schema_name in ("main", "") else schema_name)]
        cols = [c for c in (selected_columns or tbl_cols) if c in tbl_cols]
        if not cols:
            raise ValueError(f"None of the selected columns exist in table '{table_name}'.")

        qual = f'"{schema_name}"."{table_name}"' if schema_name not in ("main", "") else f'"{table_name}"'
        sql = f'SELECT {", ".join(f"{chr(34)}{c}{chr(34)}" for c in cols)} FROM {qual}'
        if row_filter_sql and row_filter_sql.strip():
            sql += f" WHERE ({validate_readonly_filter_sql(row_filter_sql)})"
        if sample_size and sample_size > 0:
            sql += f" LIMIT {int(sample_size)}"
        return pd.read_sql_query(text(sql), target_engine)
    finally:
        if not is_local:
            target_engine.dispose()


def _ensure_schema_columns() -> None:
    """Adds new backwards-compatible columns on existing SQLite/Postgres databases."""
    additions = {
        "dataset_versions": [("dtypes_json", "TEXT DEFAULT '{}'")],
        "deployments": [
            ("serving_uri", "TEXT DEFAULT ''"),
            ("model_uri", "TEXT DEFAULT ''"),
            ("serving_port", "INTEGER"),
            ("serving_pid", "INTEGER"),
            ("last_error", "TEXT DEFAULT ''"),
            ("last_health_check_at", "TIMESTAMP"),
        ],
        "inference_logs": [
            ("registered_model_id", "VARCHAR(64) DEFAULT ''"),
            ("prediction_json", "TEXT DEFAULT '{}'"),
            ("actual_value", "REAL"),
            ("actual_json", "TEXT"),
            ("ground_truth_at", "TIMESTAMP"),
        ],
        "monitoring_configurations": [
            ("duration_ms", "INTEGER"),
            ("last_run_at", "TIMESTAMP"),
            ("next_run_at", "TIMESTAMP"),
            ("last_status", "VARCHAR(32) DEFAULT 'never_run'"),
            ("last_error", "TEXT DEFAULT ''"),
        ],
        "champion_selections": [
            ("finalized", "INTEGER DEFAULT 0"),
            ("finalized_at", "TIMESTAMP"),
            ("holdout_status", "VARCHAR(32) DEFAULT 'locked'"),
            ("holdout_error", "TEXT DEFAULT ''"),
            ("holdout_fingerprint", "VARCHAR(64) DEFAULT ''"),
            ("holdout_evaluated_at", "TIMESTAMP"),
        ],
        "training_jobs": [
            ("config_json", "TEXT DEFAULT '{}'"),
        ],
    }
    with engine.begin() as conn:
        if conn.dialect.name == "postgresql":
            conn.execute(text("SELECT pg_advisory_xact_lock(77200401)"))
        elif conn.dialect.name == "sqlite":
            conn.exec_driver_sql("BEGIN IMMEDIATE")
        conn.execute(text("CREATE TABLE IF NOT EXISTS automl_schema_versions "
                          "(revision VARCHAR(64) PRIMARY KEY, applied_at TIMESTAMP NOT NULL)"))
        revision = "001_mlflow_runtime_lineage"
        rev_002 = "002_phase2_champion_lifecycle"
        applied = {
            r[0] for r in conn.execute(text("SELECT revision FROM automl_schema_versions")).fetchall()
        }
        insp = inspect(conn)
        existing_tables = set(insp.get_table_names())
        if revision not in applied:
            for tbl, cols in additions.items():
                if tbl not in existing_tables:
                    continue
                present = {c["name"] for c in insp.get_columns(tbl)}
                for cname, ctype in cols:
                    if cname not in present:
                        conn.execute(text(f"ALTER TABLE {tbl} ADD COLUMN {cname} {ctype}"))

            # Classification has no regression metrics. Preserve old rows and indexes.
            from alembic.migration import MigrationContext
            from alembic.operations import Operations
            operations = Operations(MigrationContext.configure(conn))
            for table, prefix in (("training_jobs", "best_"), ("registered_model_references", "")):
                fields = {prefix + metric for metric in ("r2", "rmse", "mae")}
                required = [col for col in inspect(conn).get_columns(table)
                            if col["name"] in fields and not col["nullable"]]
                if required:
                    with operations.batch_alter_table(table) as batch:
                        for col in required:
                            batch.alter_column(col["name"], existing_type=col["type"], nullable=True)
            conn.execute(text("INSERT INTO automl_schema_versions (revision, applied_at) VALUES (:rev, :at)"),
                         {"rev": revision, "at": datetime.utcnow()})

        if rev_002 not in applied:
            fresh_insp = inspect(conn)
            if "champion_selections" in set(fresh_insp.get_table_names()):
                present = {c["name"] for c in fresh_insp.get_columns("champion_selections")}
                for cname, ctype in additions["champion_selections"]:
                    if cname not in present:
                        ddl = (
                            f"ALTER TABLE champion_selections ADD COLUMN IF NOT EXISTS {cname} {ctype}"
                            if conn.dialect.name == "postgresql"
                            else f"ALTER TABLE champion_selections ADD COLUMN {cname} {ctype}"
                        )
                        conn.execute(text(ddl))
            conn.execute(text("INSERT INTO automl_schema_versions (revision, applied_at) VALUES (:rev, :at)"),
                         {"rev": rev_002, "at": datetime.utcnow()})

        rev_003 = "003_local_job_reliability"
        if rev_003 not in applied:
            fresh_insp = inspect(conn)
            if "training_jobs" in set(fresh_insp.get_table_names()):
                present = {c["name"] for c in fresh_insp.get_columns("training_jobs")}
                for cname, ctype in additions["training_jobs"]:
                    if cname not in present:
                        ddl = (
                            f"ALTER TABLE training_jobs ADD COLUMN IF NOT EXISTS {cname} {ctype}"
                            if conn.dialect.name == "postgresql"
                            else f"ALTER TABLE training_jobs ADD COLUMN {cname} {ctype}"
                        )
                        conn.execute(text(ddl))
            conn.execute(text("INSERT INTO automl_schema_versions (revision, applied_at) VALUES (:rev, :at)"),
                         {"rev": rev_003, "at": datetime.utcnow()})

        rev_004 = "004_master_remediation_cols"
        if rev_004 not in applied:
            remediation_additions = {
                "champion_selections": [
                    ("mlflow_sync_status", "VARCHAR(40) DEFAULT 'pending'"),
                    ("mlflow_sync_error", "TEXT DEFAULT ''"),
                ],
                "registered_model_references": [
                    ("aliases_json", "TEXT DEFAULT '[]'"),
                    ("mlflow_sync_status", "VARCHAR(32) DEFAULT 'synced'"),
                    ("mlflow_sync_error", "TEXT DEFAULT ''"),
                ],
                "deployments": [
                    ("input_schema_meta_json", "TEXT DEFAULT '[]'"),
                    ("input_example_json", "TEXT DEFAULT 'null'"),
                    ("previous_registered_model_id", "VARCHAR(64) DEFAULT ''"),
                    ("deployment_history_json", "TEXT DEFAULT '[]'"),
                ],
                "inference_logs": [
                    ("batch_id", "VARCHAR(64) DEFAULT ''"),
                    ("request_type", "VARCHAR(16) DEFAULT 'single'"),
                    ("outcome", "VARCHAR(32) DEFAULT 'succeeded'"),
                    ("batch_latency_ms", "REAL"),
                    ("prediction_count", "INTEGER DEFAULT 1"),
                ],
                "monitoring_configurations": [
                    ("mlflow_sync_status", "VARCHAR(40) DEFAULT 'not_run'"),
                    ("mlflow_sync_error", "TEXT DEFAULT ''"),
                    ("pending_monitoring_payload_json", "TEXT DEFAULT '{}'"),
                ],
            }
            fresh_insp = inspect(conn)
            fresh_tables = set(fresh_insp.get_table_names())
            for tbl, cols in remediation_additions.items():
                if tbl not in fresh_tables:
                    continue
                present = {c["name"] for c in fresh_insp.get_columns(tbl)}
                for cname, ctype in cols:
                    if cname not in present:
                        ddl = (
                            f"ALTER TABLE {tbl} ADD COLUMN IF NOT EXISTS {cname} {ctype}"
                            if conn.dialect.name == "postgresql"
                            else f"ALTER TABLE {tbl} ADD COLUMN {cname} {ctype}"
                        )
                        conn.execute(text(ddl))
            conn.execute(text("INSERT INTO automl_schema_versions (revision, applied_at) VALUES (:rev, :at)"),
                         {"rev": rev_004, "at": datetime.utcnow()})


def _create_immutable_snapshot(
    db: Session,
    connection_id: str,
    schema_name: str,
    table_name: str,
    df: pd.DataFrame,
    selected_columns: list[str] | None = None,
    row_filter_sql: str = "",
) -> tuple[str, str]:
    snap_id = f"snap_{uuid.uuid4().hex[:10]}"
    _, sha = _save_immutable_snapshot_file(snap_id, df)
    db.add(DatasetSnapshot(
        dtypes_json=json.dumps(df.dtypes.astype(str).to_dict()), id=snap_id,
        name=f"{table_name}_auto",
        version="v1.0",
        connection_id=connection_id,
        schema_name=schema_name,
        table_name=table_name,
        selected_columns_json=json.dumps(selected_columns or list(df.columns)),
        row_filter_sql=row_filter_sql or "",
        row_count=int(len(df)),
        column_count=int(df.shape[1]),
        fingerprint_sha256=sha,
    ))
    db.flush()
    return snap_id, sha


_INTERVALS = {"Hourly": timedelta(hours=1), "Daily": timedelta(days=1), "Weekly": timedelta(days=7)}
_monitor_stop = threading.Event()
_monitor_thread = None


def _monitor_tick():
    # Coalesce overdue intervals into one run. Compare-and-swap prevents two
    # workers claiming the same due time, including after a restart.
    with SessionLocal() as db:
        now = datetime.utcnow()
        for dep in db.query(DeploymentEntry).filter_by(status="Running").all():
            health = serving_manager.check_health(dep.id)
            if not health["running"]:
                dep.status = "Unhealthy"
                dep.last_error = health.get("reason", "MLflow ping failed")
            dep.last_health_check_at = now
        db.commit()
        for cfg in db.query(MonitoringConfigEntry).filter(MonitoringConfigEntry.next_run_at <= now).all():
            interval = _INTERVALS.get(cfg.frequency)
            if not interval:
                continue
            due, key, deployment = cfg.next_run_at, cfg.id, cfg.deployment_id
            claimed = db.query(MonitoringConfigEntry).filter_by(id=key, next_run_at=due).update(
                {"next_run_at": now + interval, "last_status": "running", "last_error": ""},
                synchronize_session=False)
            db.commit()
            if not claimed:
                continue
            started = time.monotonic()
            try:
                summary = run_monitoring_check(deployment or "", db)
                status, error = "completed", ""
            except Exception as exc:
                db.rollback()
                summary = {}
                status, error = "failed", str(exc)[:1500]
                logging.exception("Scheduled monitoring failed for %s", key)
            duration = round((time.monotonic() - started) * 1000)
            _audit(db, "scheduled_monitoring", "monitoring_config", key, json.dumps({
                "scheduled_for": due.isoformat(), "deployment_id": deployment,
                "status": status, "duration_ms": duration, "error": error,
                "monitoring_run_ids": summary.get("monitoring_run_ids") or
                    ([summary["monitoring_run_id"]] if summary.get("monitoring_run_id") else []),
                "window_limit": 500,
            }))
            db.query(MonitoringConfigEntry).filter_by(id=key).update({
                "last_status": status, "last_error": error, "last_run_at": datetime.utcnow(),
                "duration_ms": duration,
            })
            db.commit()


def _monitor_loop():
    while not _monitor_stop.wait(5):
        try:
            _monitor_tick()
        except Exception:
            logging.exception("Monitoring scheduler tick failed")


@app.on_event("startup")
def on_startup():
    global _monitor_thread
    Base.metadata.create_all(bind=engine)
    _ensure_schema_columns()
    with SessionLocal() as db:
        for dep in db.query(DeploymentEntry).all():
            if (
                dep.serving_mode == "mlflow_models_serve"
                and dep.status == "Running"
                and dep.serving_port
                and dep.serving_pid
                and dep.model_uri
            ):
                # Reattach ONLY when process identity, creation time, exact model_uri, port ownership, and /ping are verified.
                hist = json.loads(getattr(dep, "deployment_history_json", "[]") or "[]")
                expected_ct = hist[-1].get("pid_created_at") if hist else None
                reattached = serving_manager.reattach_server(
                    dep.id, dep.model_uri, int(dep.serving_port), int(dep.serving_pid),
                    expected_create_time=float(expected_ct) if expected_ct is not None else None,
                )
                if reattached:
                    dep.last_health_check_at = datetime.utcnow()
                    dep.last_error = ""
                    continue
            if dep.serving_mode != "mlflow_models_serve" or dep.status in ("Running", "Starting", "Stopping"):
                dep.status = "Stopped"
                dep.last_error = "Serving process ownership could not be verified after restart; explicit restart required."
                dep.serving_pid = dep.serving_port = None
                dep.serving_uri = ""
        # Scheduler recovery: reset monitoring jobs stuck in 'running' after an interrupted restart
        for cfg in db.query(MonitoringConfigEntry).filter(MonitoringConfigEntry.last_status == "running").all():
            cfg.last_status = "interrupted"
            cfg.last_error = "Scheduler interrupted by backend restart; will re-run on next due tick."
        # Local job reliability: accurately flag interrupted in-flight training jobs after backend restart
        for j in db.query(TrainingRunRecord).filter(TrainingRunRecord.status.in_(("queued", "running"))).all():
            j.status = "interrupted"
            j.status_reason = "Backend restarted before training finished. Use POST /automl/train/{job_id}/retry to re-run from the saved snapshot and configuration."
        # Recover interrupted holdout evaluation states safely (never release consumed observations)
        for ch_stuck in db.query(ChampionSelection).filter(
            ChampionSelection.holdout_status == "evaluating",
            ChampionSelection.holdout_evaluated == 0,
        ).all():
            ch_stuck.holdout_status = "failed"
            ch_stuck.holdout_error = "Holdout evaluation was interrupted by backend restart before completion."
        for hr_stuck in db.query(HoldoutReservation).filter(
            HoldoutReservation.status == "evaluating",
            HoldoutReservation.consumed == 0,
        ).all():
            hr_stuck.status = "failed"
            hr_stuck.error_message = "Holdout reservation interrupted by backend restart before evaluation completed."
        db.commit()


    _monitor_stop.clear()
    _monitor_thread = threading.Thread(target=_monitor_loop, daemon=True, name="monitoring")
    _monitor_thread.start()


@app.on_event("shutdown")
def on_shutdown():
    _monitor_stop.set()
    if _monitor_thread:
        _monitor_thread.join()
    serving_manager.stop_all()


# ---------- Schemas ----------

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
    connection_id: str
    schema_name: str = "main"
    table_name: str
    selected_columns: list[str] = Field(default_factory=list)
    joins: list[dict[str, Any]] = Field(default_factory=list)
    row_filter_sql: str = ""
    custom_sql: str = ""
    sampling_strategy: str = "none"
    sample_size: int = 0
    target_column: str = ""
    random_seed: int = 42


class ProfileRequest(BaseModel):
    connection_id: str
    schema_name: str = "main"
    table_name: str
    snapshot_id: str | None = None
    target_column: str = ""
    selected_columns: list[str] = Field(default_factory=list)
    corr_method: str = "pearson"
    corr_threshold: float = 0.85
    excluded_columns: list[str] = Field(default_factory=list)
    row_filter_sql: str = ""
    custom_sql: str = ""
    sample_size: int = 0
    training_job_id: str | None = None


class TrainRequest(BaseModel):
    connection_id: str
    schema_name: str = "main"
    table_name: str
    snapshot_id: str | None = None
    dataset_name: str = ""
    selected_columns: list[str] = Field(default_factory=list)
    row_filter_sql: str = ""
    custom_sql: str = ""
    sampling_strategy: str = "none"
    sample_size: int = 0
    target_column: str = ""
    excluded_columns: list[str] = Field(default_factory=list)
    prep_configs: dict[str, dict[str, Any]] = Field(default_factory=dict)
    feature_engineering: dict[str, Any] = Field(default_factory=dict)
    algorithms: list[str] = Field(default_factory=lambda: ["gradient_boosting", "decision_tree", "ridge", "random_forest"])
    training_mode: str = "guided"
    problem_type: Literal[
        "regression",
        "classification",
        "clustering",
        "anomaly_detection",
        "forecasting",
        "recommendation",
    ] = "regression"
    classification: bool = False
    cv_folds: int = Field(5, ge=2, le=10)
    validation_strategy: str = "kfold"
    group_column: str = ""
    time_column: str = ""
    n_repeats: int = Field(2, ge=2, le=5)
    test_size: float = Field(0.15, ge=0.05, le=0.4)
    val_size: float = Field(0.15, ge=0.05, le=0.4)
    random_seed: int = 42
    shuffle_split: bool = True
    remove_duplicates: bool = True
    optuna_enabled: bool = False
    optuna_trials: int = Field(8, ge=2, le=60)
    optimization_metric: str = "r2"
    timeout_sec: int = Field(180, ge=15, le=1800)
    reg_l1_alpha: float = 0.0
    reg_l2_lambda: float = 1.0
    elastic_l1_ratio: float = 0.5
    tree_max_depth: int = Field(6, ge=1, le=25)
    tree_min_samples_leaf: int = Field(5, ge=1, le=50)
    tree_subsample: float = Field(0.85, ge=0.3, le=1.0)
    tree_ccp_alpha: float = Field(0.0, ge=0.0, le=0.5)
    gap_threshold: float = 0.15
    low_score_threshold: float = 0.25
    bv_iterations: int = Field(6, ge=3, le=25)
    batch_size: int = Field(0, ge=0, le=500000)
    max_batches: int = Field(0, ge=0, le=200)
    dataset_version: str = "v1.0"
    run_label: str = "ProvAI Training Run"
    # Category-specific optional parameters (reused when dispatching all 6 categories)
    n_clusters: int = Field(3, ge=2, le=20)
    contamination: float = Field(0.05, ge=0.005, le=0.45)
    label_column: str | None = None
    n_lags: int = Field(4, ge=1, le=52)
    horizon: int = Field(3, ge=1, le=30)
    user_column: str = ""
    item_column: str = ""
    rating_column: str | None = None
    top_k: int = Field(5, ge=1, le=50)
    n_factors: int = Field(8, ge=1, le=64)


class ChampionSelectRequest(BaseModel):
    training_job_id: str
    model_run_id: str
    model_name: str
    priority: str = "balanced"


class ChampionFinalizeRequest(BaseModel):
    training_job_id: str
    model_run_id: str


class RegisterModelRequest(BaseModel):
    training_job_id: str
    run_id: str
    model_name: str
    alias: str = "Candidate"


class PromoteModelRequest(BaseModel):
    alias: str
    notes: str = ""


class CreateDeploymentRequest(BaseModel):
    registered_model_id: str
    name: str
    environment: str = "Staging"
    deployment_type: str = "REST API"
    serving_mode: Literal["mlflow_models_serve"] = "mlflow_models_serve"
    compute_profile: str = "small"
    rate_limit_rpm: int = Field(120, ge=1, le=10000)
    timeout_sec: int = Field(30, ge=1, le=300)


class RollbackDeploymentRequest(BaseModel):
    registered_model_id: str


class InferenceFeedbackRequest(BaseModel):
    request_id: str
    actual_value: float | int | str


class BatchPredictRequest(BaseModel):
    records: list[dict[str, Any]] = Field(..., min_length=1, max_length=500)


class ValidateExpressionRequest(BaseModel):
    connection_id: str
    schema_name: str = "main"
    table_name: str
    snapshot_id: str | None = None
    name: str
    expression: str
    target_column: str = ""


class FeatureSelectionRequest(BaseModel):
    connection_id: str
    schema_name: str = "main"
    table_name: str
    snapshot_id: str | None = None
    selected_columns: list[str] = Field(default_factory=list)
    target_column: str = ""
    method: str = "select_k_best"
    problem_type: str = "regression"
    excluded_columns: list[str] = Field(default_factory=list)
    prep_configs: dict[str, Any] = Field(default_factory=dict)
    feature_engineering: dict[str, Any] = Field(default_factory=dict)
    k: int | None = None
    threshold: float = 0.0
    corr_threshold: float = 0.85


class PcaPreviewRequest(BaseModel):
    connection_id: str
    schema_name: str = "main"
    table_name: str
    snapshot_id: str | None = None
    selected_columns: list[str] = Field(default_factory=list)
    target_column: str = ""
    excluded_columns: list[str] = Field(default_factory=list)
    prep_configs: dict[str, Any] = Field(default_factory=dict)
    feature_engineering: dict[str, Any] = Field(default_factory=dict)
    n_components: int | None = None
    variance_threshold: float | None = None


class PredictRequest(BaseModel):
    features: dict[str, Any]


class MonitoringConfigRequest(BaseModel):
    deployment_id: str = ""
    connection_id: str = ""
    schema_name: str = "main"
    table_name: str = ""
    target_column: str = ""
    psi_threshold: float = 0.2
    ks_alpha: float = 0.05
    frequency: Literal["Manual", "Hourly", "Daily", "Weekly"] = "Daily"


class McpInvokeRequest(BaseModel):
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


# ---------- Health & Capabilities ----------

@app.get(f"{settings.api_prefix}/health")
def health():
    engine_name = "unavailable" if SKLEARN_ERROR else "sklearn"
    llm_status = get_llm_status()
    return {
        "status": "ok",
        "database_url": settings.database_url.split("://")[0],
        "mlflow": get_mlflow_status(),
        "mcp_server_url": settings.mcp_server_url,
        "llm": llm_status,
        "llm_provider": llm_status["provider"],
        "mode": engine_name,
        "optuna_available": OPTUNA_AVAILABLE,
        "supported_algorithms": [] if SKLEARN_ERROR else list(SUPPORTED_ALGORITHMS.keys()),
        "supported_classifiers": [] if SKLEARN_ERROR else list(SUPPORTED_CLASSIFIERS),
        "training_dependency_error": SKLEARN_ERROR or None,
        "sklearn_available": engine_name == "sklearn",
        "serving_mode": settings.serving_deployment_mode,
        "serving_scope": "local_subprocess",
        "public_base_url": settings.public_base_url,
    }


@app.get(f"{settings.api_prefix}/capabilities")
def get_capabilities():
    from ml_engine.capabilities import build_capability_registry
    return build_capability_registry()


# ---------- Connections & CSV Upload ----------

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
async def upload_csv_dataset(file: UploadFile = File(...), table_name: str = Form(""), db: Session = Depends(get_db)):
    filename = (file.filename or "").strip()
    if not filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")
    if len(raw) > 25 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="CSV exceeds 25 MB limit.")
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {exc}")
    if df.empty or len(df.columns) < 2:
        raise HTTPException(status_code=400, detail="CSV must contain at least 1 row and 2 columns.")

    clean_cols: list[str] = []
    seen: dict[str, int] = {}
    for idx, c in enumerate(df.columns):
        base = re.sub(r"[^a-zA-Z0-9_]+", "_", str(c).strip().lower()).strip("_") or f"col_{idx}"
        if base[0].isdigit():
            base = f"c_{base}"
        cnt = seen.get(base, 0)
        seen[base] = cnt + 1
        clean_cols.append(base if cnt == 0 else f"{base}_{cnt}")
    df.columns = clean_cols

    safe_tname = re.sub(r"[^a-zA-Z0-9_]+", "_", (table_name.strip() or Path(filename).stem).lower()).strip("_") or f"csv_{uuid.uuid4().hex[:6]}"
    if safe_tname[0].isdigit():
        safe_tname = f"tbl_{safe_tname}"
    if safe_tname in Base.metadata.tables:
        safe_tname = f"csv_{safe_tname}"
    if engine.dialect.name == "postgresql" and any(len(n) > 63 for n in [safe_tname, *clean_cols]):
        raise HTTPException(400, "PostgreSQL table and column names must be at most 63 characters.")

    # Ensure local application connection exists for storing uploaded CSVs (no synthetic seed!)
    conn_rec = db.query(DataConnection).filter(DataConnection.id == "conn-local-uploads").first()
    if not conn_rec:
        conn_id = "conn-local-uploads"
        conn_rec = DataConnection(
            id=conn_id,
            name=f"local-uploads ({engine.dialect.name})",
            engine=engine.dialect.name,
            category="Relational",
            environment="DEV",
            host=engine.url.host or "local-file",
            database_name=Path(engine.url.database or "").name,
            connection_url_encrypted=encrypt_secret(settings.database_url),
            status="healthy",
            last_validated_at=datetime.utcnow(),
            read_only=1,
        )
        db.add(conn_rec)
        db.flush()

    df.to_sql(safe_tname, db.connection(), if_exists="replace", index=False)
    conn_rec.tables_count = len(inspect(engine).get_table_names())
    conn_rec.last_validated_at = datetime.utcnow()

    sid = f"ds-{uuid.uuid4().hex[:8]}"
    _, snap_sha256 = _save_immutable_snapshot_file(sid, df)
    db.add(
        DatasetSnapshot(
            dtypes_json=json.dumps(df.dtypes.astype(str).to_dict()), id=sid,
            name=safe_tname,
            description=f"Uploaded CSV: {filename}",
            connection_id=conn_rec.id,
            schema_name=LOCAL_SCHEMA,
            table_name=safe_tname,
            version="v1.0",
            row_count=len(df),
            column_count=len(df.columns),
            selected_columns_json=json.dumps(list(df.columns)),
            sampling_strategy="none",
            sample_size=len(df),
            fingerprint_sha256=snap_sha256,
        )
    )
    _audit(db, "csv_uploaded", "dataset", sid, f"{filename} -> {safe_tname} ({len(df)}x{len(df.columns)})")
    db.commit()

    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in df.columns if c not in num_cols]
    return {
        "snapshot_id": sid,
        "connection_id": conn_rec.id,
        "schema_name": LOCAL_SCHEMA,
        "table_name": safe_tname,
        "filename": filename,
        "rows_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "columns": list(df.columns),
        "numeric_columns": num_cols,
        "categorical_columns": cat_cols,
        "suggested_target": num_cols[-1] if num_cols else df.columns[-1],
        # Keep ALL rows persisted in DB; cap JSON preview payload to 1500 rows for crisp UI speed
        "preview_truncated": bool(len(df) > 1500),
        "rows": _df_to_records(df.head(1500)),
    }


@app.post(f"{settings.api_prefix}/connections/test")
def test_connection(req: ConnectionTestRequest):
    t0 = time.perf_counter()
    try:
        url = _build_sqlalchemy_url(req.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    te = create_engine(url, connect_args={"connect_timeout": 5} if "postgres" in url else {})
    try:
        with te.connect() as conn:
            conn.execute(text("SELECT 1"))
        insp = inspect(te)
        s_cnt, t_cnt = len(insp.get_schema_names()), len(insp.get_table_names())
        lat = round((time.perf_counter() - t0) * 1000.0, 1)
        return {"ok": True, "latency_ms": lat, "schemas_count": s_cnt, "tables_count": t_cnt, "message": f"Connected in {lat} ms ({s_cnt} schemas, {t_cnt} tables)."}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Connection failed: {exc}")
    finally:
        te.dispose()


@app.post(f"{settings.api_prefix}/connections")
def create_connection(req: ConnectionCreateRequest, db: Session = Depends(get_db)):
    t0 = time.perf_counter()
    try:
        url = _build_sqlalchemy_url(req.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    te = create_engine(url, connect_args={"connect_timeout": 5} if "postgres" in url else {})
    try:
        with te.connect() as conn:
            conn.execute(text("SELECT 1"))
        insp = inspect(te)
        s_cnt, t_cnt = len(insp.get_schema_names()), len(insp.get_table_names())
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Connection validation failed; not saved: {exc}")
    finally:
        te.dispose()

    cid = f"conn-{uuid.uuid4().hex[:8]}"
    db.add(
        DataConnection(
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
            status="healthy",
            last_validated_at=datetime.utcnow(),
            tables_count=t_cnt,
            schemas_count=s_cnt,
            read_only=1,
        )
    )
    _audit(db, "connection_created", "data_connection", cid, req.name)
    db.commit()
    return {"id": cid, "status": "healthy", "tables_count": t_cnt, "schemas_count": s_cnt}


@app.post(f"{settings.api_prefix}/connections/{{conn_id}}/test")
def test_saved_connection(conn_id: str, db: Session = Depends(get_db)):
    rec = db.query(DataConnection).filter(DataConnection.id == conn_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Connection not found.")
    t0 = time.perf_counter()
    te = create_engine(decrypt_secret(rec.connection_url_encrypted))
    try:
        with te.connect() as conn:
            conn.execute(text("SELECT 1"))
        insp = inspect(te)
        rec.status = "healthy"
        rec.last_error = ""
        rec.last_validated_at = datetime.utcnow()
        rec.schemas_count = len(insp.get_schema_names())
        rec.tables_count = len(insp.get_table_names())
        db.commit()
        return {"ok": True, "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1), "schemas_count": rec.schemas_count, "tables_count": rec.tables_count}
    except Exception as exc:
        rec.status = "error"
        rec.last_error = str(exc)
        db.commit()
        raise HTTPException(status_code=400, detail=f"Connection test failed: {exc}")
    finally:
        te.dispose()


@app.get(f"{settings.api_prefix}/connections/{{conn_id}}/schemas")
def discover_schemas(conn_id: str, db: Session = Depends(get_db)):
    rec = db.query(DataConnection).filter(DataConnection.id == conn_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Connection not found.")
    url = decrypt_secret(rec.connection_url_encrypted)
    is_local = url == settings.database_url
    te = engine if is_local else create_engine(url)
    try:
        insp = inspect(te)
        schema_names = [s for s in (insp.get_schema_names() or ["main"]) if s not in ("information_schema", "pg_catalog")]
        groups = []
        for s_name in schema_names:
            tables_out = []
            for t_name in insp.get_table_names(schema=None if s_name == "main" else s_name):
                cols_info = insp.get_columns(t_name, schema=None if s_name == "main" else s_name)
                pk_cols = set(insp.get_pk_constraint(t_name, schema=None if s_name == "main" else s_name).get("constrained_columns", []))
                try:
                    with te.connect() as conn:
                        cnt = int(conn.execute(text(f'SELECT COUNT(*) FROM "{t_name}"')).scalar() or 0)
                except Exception:
                    cnt = 0
                cols_out = [
                    {
                        "name": c["name"],
                        "dataType": "INT" if "INT" in str(c["type"]).upper() else "FLOAT" if any(k in str(c["type"]).upper() for k in ("FLOAT", "REAL", "NUM", "DOUBLE", "DEC")) else "DATE" if "DATE" in str(c["type"]).upper() else "VARCHAR",
                        "nullable": bool(c.get("nullable", True)),
                        "isPrimaryKey": c["name"] in pk_cols,
                        "uniqueCount": 0,
                        "missingPct": 0.0,
                        "sampleValues": [],
                    }
                    for c in cols_info
                ]
                tables_out.append({"name": t_name, "schema": s_name, "type": "TABLE", "rowCount": cnt, "description": f"Discovered from {rec.name}", "columns": cols_out})
            groups.append({"name": s_name, "tables": tables_out})
        return {"connection_id": conn_id, "schemas": groups}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Schema discovery failed: {exc}")
    finally:
        if not is_local:
            te.dispose()


@app.get(f"{settings.api_prefix}/datasets/{{conn_id}}/preview")
def preview_dataset(conn_id: str, table: str, schema: str = "main", limit: int = 50, db: Session = Depends(get_db)):
    try:
        df = _load_df_from_connection(db, conn_id, schema, table, sample_size=min(500, max(1, limit)))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"table": table, "schema": schema, "rows_count": len(df), "columns": list(df.columns), "rows": _df_to_records(df)}


@app.post(f"{settings.api_prefix}/datasets/snapshots")
def create_snapshot(req: DatasetSnapshotRequest, db: Session = Depends(get_db)):
    try:
        strategy = str(req.sampling_strategy or "none").lower()
        sample_size = int(req.sample_size or 0)
        if strategy not in ("none", "head", "random", "stratified"):
            raise ValueError(f"Unsupported sampling_strategy '{req.sampling_strategy}'. Choose one of: none, head, random, stratified.")
        sql_limit = sample_size if (strategy == "head" and sample_size > 0) else None
        df = _load_df_from_connection(
            db, req.connection_id, req.schema_name, req.table_name,
            req.selected_columns or None, req.row_filter_sql or None, req.custom_sql or None, sql_limit,
        )
        if strategy != "none" and sample_size > 0:
            df = _apply_sampling(
                df, strategy, sample_size,
                seed=int(getattr(req, "random_seed", 42) or 42),
                target_col=str(getattr(req, "target_column", "") or ""),
            )
        elif strategy == "none" and sample_size > 0:
            df = _apply_sampling(
                df, "head", sample_size,
                seed=int(getattr(req, "random_seed", 42) or 42),
                target_col=str(getattr(req, "target_column", "") or ""),
            )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    ver = f"v1.{db.query(DatasetSnapshot).filter(DatasetSnapshot.name == req.name).count()}"
    sid = f"ds-{uuid.uuid4().hex[:8]}"
    snap_path, snap_sha256 = _save_immutable_snapshot_file(sid, df)
    db.add(
        DatasetSnapshot(
            dtypes_json=json.dumps(df.dtypes.astype(str).to_dict()), id=sid, name=req.name, description=req.description, connection_id=req.connection_id,
            schema_name=req.schema_name, table_name=req.table_name, version=ver, row_count=len(df),
            column_count=len(df.columns), selected_columns_json=json.dumps(list(df.columns)),
            joins_json=json.dumps(req.joins), row_filter_sql=req.row_filter_sql, custom_sql=req.custom_sql,
            sampling_strategy=strategy if sample_size > 0 else "none",
            sample_size=sample_size if sample_size > 0 else len(df),
            fingerprint_sha256=snap_sha256,
        )
    )
    _audit(db, "snapshot_created", "dataset_version", sid, f"{req.name} {ver} ({len(df)}x{len(df.columns)}) sha256:{snap_sha256[:12]}")
    db.commit()
    return {"id": sid, "name": req.name, "version": ver, "row_count": len(df), "column_count": len(df.columns), "fingerprint_sha256": snap_sha256, "artifact_path": snap_path}


@app.get(f"{settings.api_prefix}/datasets/snapshots/{{snapshot_id}}/preview")
def preview_snapshot(snapshot_id: str, limit: int = 50, db: Session = Depends(get_db)):
    try:
        df = _load_df_from_snapshot(db, snapshot_id)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return {"snapshot_id": snapshot_id, "rows_count": len(df), "columns": list(df.columns), "rows": _df_to_records(df.head(min(500, max(1, limit))))}


@app.get(f"{settings.api_prefix}/datasets/snapshots")
def list_snapshots(db: Session = Depends(get_db)):
    rows = db.query(DatasetSnapshot).order_by(DatasetSnapshot.created_at.desc()).all()
    return {"snapshots": [{"id": r.id, "name": r.name, "connectionId": r.connection_id, "schemaName": r.schema_name, "tableName": r.table_name, "version": r.version, "rowCount": r.row_count, "columnCount": r.column_count, "createdAt": r.created_at.strftime("%Y-%m-%d %H:%M UTC") if r.created_at else ""} for r in rows]}


# ---------- EDA & Context-Aware Recommendations ----------

@app.post(f"{settings.api_prefix}/automl/profile")
def profile_data(req: ProfileRequest, db: Session = Depends(get_db)):
    try:
        if req.snapshot_id:
            df = _load_preview_df(db, req)
        else:
            df = _load_df_from_connection(db, req.connection_id, req.schema_name, req.table_name, req.selected_columns or None, req.row_filter_sql, req.custom_sql, req.sample_size)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    report = profile_dataframe(df, target_column=req.target_column, corr_method=req.corr_method, excluded_columns=req.excluded_columns, corr_threshold=req.corr_threshold)
    report["recommendations"] = generate_rule_recommendations(profile_report=report)
    _audit(db, "profile_completed", "dataset", req.connection_id, json.dumps({"table": req.table_name, "target": req.target_column, "report": report}, default=str))
    db.commit()
    return report


@app.post(f"{settings.api_prefix}/automl/recommendations")
def compute_recommendations(req: ProfileRequest, use_llm: bool = True, db: Session = Depends(get_db)):
    try:
        df = _load_df_from_connection(db, req.connection_id, req.schema_name, req.table_name, req.selected_columns or None)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    report = profile_dataframe(df, target_column=req.target_column, excluded_columns=req.excluded_columns)
    models = []
    # Never silently pull globally latest training run — require explicit training_job_id!
    if req.training_job_id:
        job = db.query(TrainingRunRecord).filter(TrainingRunRecord.id == req.training_job_id).first()
        if job:
            models = json.loads(job.payload_json).get("models", [])

    llm_status = get_llm_status()
    if use_llm and llm_status["configured"]:
        try:
            llm_out = generate_llm_recommendations(report, models=models, target_column=req.target_column, table_name=req.table_name)
            exec_id = f"llm_{uuid.uuid4().hex[:8]}"
            db.add(
                McpExecutionLog(
                    id=exec_id,
                    tool_name="grok_recommendations",
                    module="model_improvement",
                    execution_mode=llm_out["model"],
                    status="completed",
                    latency_ms=llm_out["latency_ms"],
                    arguments_json=json.dumps({"table": req.table_name, "target": req.target_column, "training_job_id": req.training_job_id}),
                    summary=f"Generated {len(llm_out['recommendations'])} recommendations via {llm_out['model']} (metadata only)",
                )
            )
            db.commit()
            return {
                "source": llm_out["model"],
                "latency_ms": llm_out["latency_ms"],
                "context": {"connection_id": req.connection_id, "table_name": req.table_name, "target_column": req.target_column, "training_job_id": req.training_job_id},
                "recommendations": llm_out["recommendations"],
            }
        except Exception as exc:
            # Transparent fallback — NEVER claim deterministic rules came from the LLM!
            rule_recs = generate_rule_recommendations(profile_report=report, models=models)
            return {
                "source": "deterministic_rule",
                "llm_error": str(exc),
                "context": {"connection_id": req.connection_id, "table_name": req.table_name, "target_column": req.target_column, "training_job_id": req.training_job_id},
                "recommendations": rule_recs,
            }

    recs = generate_rule_recommendations(profile_report=report, models=models)
    return {
        "source": "deterministic_rule",
        "context": {"connection_id": req.connection_id, "table_name": req.table_name, "target_column": req.target_column, "training_job_id": req.training_job_id},
        "recommendations": recs,
    }


class LlmAskRequest(BaseModel):
    connection_id: str
    schema_name: str = "main"
    table_name: str
    target_column: str
    training_job_id: str | None = None
    question: str


@app.post(f"{settings.api_prefix}/llm/ask")
def llm_ask(req: LlmAskRequest, db: Session = Depends(get_db)):
    try:
        df = _load_df_from_connection(db, req.connection_id, req.schema_name, req.table_name)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    report = profile_dataframe(df, target_column=req.target_column)
    models = []
    if req.training_job_id:
        job = db.query(TrainingRunRecord).filter(TrainingRunRecord.id == req.training_job_id).first()
        if job:
            models = [
                {"name": m["name"], "r2": m["r2"], "rmse": m["rmse"], "trainR2": m["trainR2"], "gap": m["generalizationGap"], "health": m["health"]}
                for m in json.loads(job.payload_json).get("models", [])
            ]
    try:
        ctx = {
            "table": req.table_name,
            "target_column": req.target_column,
            "rows": report["rows"],
            "missing_cells": report["missing_cells"],
            "quality_score": report["quality_score"],
            "top_associations": report["target_associations"][:6],
            "leakage_findings": report["leakage_findings"],
            "models": models,
        }
        out = ask_llm_with_context(req.question, ctx)
        return out
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM call failed: {exc}")


# ---------- Training Jobs (Optuna + Full MLflow Logging + Cancellation + Timeout) ----------

def _tag_training_snapshot(result, snap_id, checksum):
    result.update(dataset_snapshot_id=snap_id, dataset_snapshot_sha256=checksum)
    if result.get("mlflow_enabled"):
        client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
        for rid in [result["parent_run_id"], *(m["runId"] for m in result["models"])]:
            client.set_tag(rid, "dataset.snapshot_id", snap_id)
            client.set_tag(rid, "dataset.snapshot_sha256", checksum)


def _apply_sampling(df: pd.DataFrame, strategy: str, sample_size: int, seed: int = 42, target_col: str = "") -> pd.DataFrame:
    strat = str(strategy or "none").lower()
    if strat == "none" or not sample_size or int(sample_size) <= 0 or len(df) <= int(sample_size):
        return df
    n = max(1, min(int(sample_size), len(df)))
    if strat == "head":
        return df.head(n).reset_index(drop=True)
    if strat == "random":
        return df.sample(n=n, random_state=int(seed)).reset_index(drop=True)
    if strat == "stratified" and target_col and target_col in df.columns:
        vc = df[target_col].value_counts(dropna=False)
        if len(vc) >= 2 and int(vc.min()) >= 2:
            parts = []
            for _, grp in df.groupby(target_col, dropna=False):
                k = max(1, min(len(grp), int(round(n * (len(grp) / len(df))))))
                parts.append(grp.sample(n=k, random_state=int(seed)))
            out = pd.concat(parts, ignore_index=True)
            if len(out) > n:
                out = out.sample(n=n, random_state=int(seed)).reset_index(drop=True)
            return out
        return df.sample(n=n, random_state=int(seed)).reset_index(drop=True)
    raise ValueError(f"Unsupported sampling_strategy '{strategy}'. Choose one of: none, head, random, stratified.")


def resolve_training_dataset(db: Session, req: Any) -> tuple[pd.DataFrame, str, str]:
    """
    Shared immutable configured dataset resolver reused across ALL 6 ML categories.
    Validates source identity (connection, schema, table) and applies real sampling semantics.
    """
    snap_id_req = getattr(req, "snapshot_id", None)
    conn_id = str(getattr(req, "connection_id", "") or "")
    schema_name = str(getattr(req, "schema_name", "main") or "main")
    table_name = str(getattr(req, "table_name", "") or "")
    selected_cols = list(getattr(req, "selected_columns", None) or [])
    row_filter_sql = str(getattr(req, "row_filter_sql", "") or "")
    custom_sql = str(getattr(req, "custom_sql", "") or "")
    sampling_strategy = str(getattr(req, "sampling_strategy", "none") or "none")
    sample_size = int(getattr(req, "sample_size", 0) or 0)
    random_seed = int(getattr(req, "random_seed", 42) or 42)
    target_col = str(getattr(req, "target_column", "") or getattr(req, "label_column", "") or "")

    # Preserve required category identity columns when column projection is supplied
    required_cols: list[str] = []
    for attr in ("target_column", "label_column", "time_column", "group_column", "user_column", "item_column", "rating_column"):
        val = getattr(req, attr, None)
        if val and isinstance(val, str):
            required_cols.append(val)

    load_cols: list[str] | None = None
    if selected_cols:
        load_cols = list(dict.fromkeys([*selected_cols, *required_cols]))

    problem_type = "classification" if getattr(req, "classification", False) else str(getattr(req, "problem_type", "regression") or "regression")
    if problem_type == "forecasting" and sampling_strategy == "random":
        raise ValueError("Forecasting requires chronological order; random sampling is not supported. Use 'none' or 'head'.")

    if snap_id_req:
        df = _load_df_from_snapshot(db, snap_id_req)
        snap_rec = db.get(DatasetSnapshot, snap_id_req)
        if not snap_rec:
            raise ValueError(f"Dataset snapshot '{snap_id_req}' not found.")
        if (snap_rec.connection_id, snap_rec.schema_name or "main", snap_rec.table_name) != (conn_id, schema_name, table_name):
            # Allow empty schema match only for legacy snapshots recorded as '' or 'main'
            if (snap_rec.connection_id, snap_rec.table_name) != (conn_id, table_name):
                raise ValueError("Snapshot does not belong to the selected data source (connection/schema/table mismatch).")
            if snap_rec.schema_name not in ("", "main", schema_name):
                raise ValueError("Snapshot schema does not match the selected schema.")
        # Validate snapshot configuration against requested SQL, filter, columns, and sampling
        if (snap_rec.row_filter_sql or "").strip() != row_filter_sql.strip():
            raise ValueError("Snapshot row_filter_sql does not match the requested filter. Recreate the snapshot.")
        if (snap_rec.custom_sql or "").strip() != custom_sql.strip():
            raise ValueError("Snapshot custom_sql does not match the requested query. Recreate the snapshot.")
        snap_strat = str(snap_rec.sampling_strategy or "none").lower()
        req_strat = sampling_strategy.lower()
        if snap_strat != req_strat:
            raise ValueError(f"Snapshot sampling_strategy ('{snap_strat}') does not match requested '{req_strat}'. Recreate the snapshot.")
        if req_strat != "none" and sample_size > 0 and int(snap_rec.sample_size or 0) != sample_size:
            raise ValueError(f"Snapshot sample_size ({snap_rec.sample_size}) does not match requested {sample_size}. Recreate the snapshot.")
        if selected_cols:
            snap_cols = set(json.loads(snap_rec.selected_columns_json or "[]")) or set(df.columns)
            missing_from_snap = [c for c in [*selected_cols, *required_cols] if c and c not in snap_cols]
            if missing_from_snap:
                raise ValueError(f"Snapshot is incompatible with requested columns (missing: {sorted(set(missing_from_snap))}). Recreate the snapshot.")
        snap_id = snap_id_req
        snap_sha = snap_rec.fingerprint_sha256
    else:
        # Load unfiltered by LIMIT when applying random/stratified sampling in pandas
        sql_limit = sample_size if (sampling_strategy == "head" and sample_size > 0) else None
        df = _load_df_from_connection(
            db, conn_id, schema_name, table_name,
            load_cols, row_filter_sql or None, custom_sql or None, sql_limit,
        )
        if sampling_strategy in ("random", "stratified") and sample_size > 0:
            df = _apply_sampling(df, sampling_strategy, sample_size, seed=random_seed, target_col=target_col)
        elif sampling_strategy not in ("none", "head", "random", "stratified"):
            raise ValueError(f"Unsupported sampling_strategy '{sampling_strategy}'.")
        elif sampling_strategy == "none" and sample_size > 0:
            df = _apply_sampling(df, "head", sample_size, seed=random_seed, target_col=target_col)
        snap_id, snap_sha = _create_immutable_snapshot(
            db, conn_id, schema_name, table_name, df, load_cols, row_filter_sql or ""
        )
        record = db.get(DatasetSnapshot, snap_id)
        record.custom_sql = custom_sql
        record.sample_size = sample_size if sample_size > 0 else len(df)
        record.sampling_strategy = sampling_strategy if sample_size > 0 else "none"
        db.commit()
        df = _load_df_from_snapshot(db, snap_id)

    missing = [c for c in dict.fromkeys([*required_cols, *selected_cols]) if c and c not in df.columns]
    if missing:
        raise ValueError(f"Snapshot missing required columns: {sorted(missing)}")
    return df, snap_id, snap_sha


def _training_snapshot(db, req):
    df, snap_id, snap_sha = resolve_training_dataset(db, req)
    eff_type = "classification" if req.classification else getattr(req, "problem_type", "regression")
    if eff_type in ("regression", "classification", "forecasting") and not req.target_column:
        raise ValueError(f"target_column is required for '{eff_type}'.")
    if not req.algorithms and eff_type in ("regression", "classification"):
        raise ValueError("Select at least one algorithm.")
    if eff_type == "classification" and req.batch_size:
        raise ValueError("Classification does not support incremental batch training.")
    if req.feature_engineering.get("selection", "manual") not in (*SUPPORTED_SELECTION_METHODS, "none", "manual"):
        raise ValueError("Unsupported feature selection method.")
    return df, snap_id, snap_sha


def _effective_problem_type(req: TrainRequest) -> str:
    if req.classification:
        return "classification"
    return str(req.problem_type or "regression")


def _persist_category_job_record(
    db: Session,
    *,
    job_id: str,
    problem_type: str,
    connection_id: str,
    schema_name: str,
    table_name: str,
    snap_id: str,
    target_column: str,
    feature_count: int,
    res: dict[str, Any],
    best_metric_name: str,
    optuna_enabled: bool,
    excluded_columns: list[str] | None = None,
    logs: list[str] | None = None,
) -> str:
    res["job_id"] = job_id
    models = res.get("models") or []
    best_model_name = models[0].get("name", problem_type) if models else problem_type
    optuna_trials_all = [
        {"algorithmId": m.get("algorithmId"), "trials": m.get("optunaTrials", [])}
        for m in models
        if m.get("optunaTrials")
    ]
    db.merge(TrainingRunRecord(
        id=job_id,
        label=f"{problem_type}_{table_name}",
        status="completed",
        problem_type=problem_type,
        target_column=target_column,
        optimization_metric=best_metric_name,
        training_mode="optuna" if optuna_enabled else "comparison",
        optuna_enabled=1 if optuna_enabled else 0,
        optuna_trials_json=json.dumps(optuna_trials_all),
        experiment_id=str(res.get("experiment_id") or ""),
        parent_run_id=str(res.get("parent_run_id") or ""),
        connection_id=connection_id,
        dataset_snapshot_id=snap_id,
        schema_name=schema_name,
        table_name=table_name,
        feature_count=int(feature_count),
        excluded_columns_json=json.dumps(excluded_columns or []),
        duration_ms=int(res.get("duration_ms") or 0),
        best_model=best_model_name,
        best_metric_name=best_metric_name,
        engine=str(res.get("engine") or "scikit-learn"),
        mlflow_enabled=1 if res.get("mlflow_enabled") else 0,
        logs_json=json.dumps(logs or []),
        payload_json=json.dumps(res),
        artifact_dir=str(res.get("artifact_dir") or ""),
    ))
    return job_id


def _run_training_job_worker(job_id: str, req: TrainRequest) -> None:
    cancel_event: threading.Event = _ACTIVE_JOBS[job_id]["cancel_event"]
    eff_type = _effective_problem_type(req)

    def progress_cb(stage: str, pct: int, msg: str):
        line = f"[{datetime.utcnow().strftime('%H:%M:%S')}] [{stage}] {msg}"
        with _JOBS_LOCK:
            if job_id in _ACTIVE_JOBS:
                _ACTIVE_JOBS[job_id]["stage"] = stage
                _ACTIVE_JOBS[job_id]["progress"] = pct
                _ACTIVE_JOBS[job_id]["logs"].append(line)

    try:
        with SessionLocal() as db:
            if not req.snapshot_id:
                raise ValueError("Queued training requires a snapshot.")
            df, snap_id, snap_sha = _training_snapshot(db, req)

            if eff_type == "classification":
                result = _classification_job(db, req, df, job_id, snap_id, snap_sha, progress_cb, cancel_event)
                snapshot = {"job_id": job_id, "status": "completed", "stage": "Completed", "progress": 100,
                            "logs": list(_ACTIVE_JOBS[job_id]["logs"]), "error": None, "result": result}
                _audit(db, "classification_completed", "training_job", job_id, json.dumps(snapshot))
                db.commit()
                with _JOBS_LOCK:
                    _ACTIVE_JOBS[job_id].update(snapshot)
                return

            if eff_type == "clustering":
                result = train_clustering_suite(
                    df,
                    selected_columns=req.selected_columns or None,
                    excluded_columns=req.excluded_columns,
                    algorithms=req.algorithms or None,
                    n_clusters=req.n_clusters,
                    random_seed=req.random_seed,
                    optuna_enabled=req.optuna_enabled,
                    optuna_trials=req.optuna_trials,
                    prep_configs=req.prep_configs or None,
                    feature_engineering=req.feature_engineering or None,
                    mlflow_tracking_uri=settings.mlflow_tracking_uri,
                    mlflow_experiment_name=f"{settings.mlflow_experiment_prefix}_clustering_{req.table_name}",
                    artifact_dir=ARTIFACTS_DIR / job_id,
                    cancel_event=cancel_event,
                    progress_cb=progress_cb,
                )
                _tag_training_snapshot(result, snap_id, snap_sha)
                logs_copy = list(_ACTIVE_JOBS[job_id]["logs"])
                _persist_category_job_record(
                    db, job_id=job_id, problem_type="clustering",
                    connection_id=req.connection_id, schema_name=req.schema_name, table_name=req.table_name,
                    snap_id=snap_id, target_column="", feature_count=len(result.get("feature_columns", [])),
                    res=result, best_metric_name="silhouette", optuna_enabled=req.optuna_enabled,
                    excluded_columns=req.excluded_columns, logs=logs_copy,
                )
                _audit(db, "clustering_completed", "training_job", job_id, f"snap={snap_id}, k={req.n_clusters}")
                db.commit()
                with _JOBS_LOCK:
                    _ACTIVE_JOBS[job_id].update({"status": "completed", "stage": "Completed", "progress": 100, "result": result})
                return

            if eff_type == "anomaly_detection":
                lbl = req.label_column or (req.target_column if req.target_column else None)
                anom_metric = req.optimization_metric if req.optimization_metric in ("f1", "pr_auc", "unsupervised_score_margin") else None
                result = train_anomaly_suite(
                    df,
                    selected_columns=req.selected_columns or None,
                    excluded_columns=req.excluded_columns,
                    algorithms=req.algorithms or None,
                    contamination=req.contamination,
                    random_seed=req.random_seed,
                    optuna_enabled=req.optuna_enabled,
                    optuna_trials=req.optuna_trials,
                    label_column=lbl,
                    optimization_metric=anom_metric,
                    prep_configs=req.prep_configs or None,
                    feature_engineering=req.feature_engineering or None,
                    mlflow_tracking_uri=settings.mlflow_tracking_uri,
                    mlflow_experiment_name=f"{settings.mlflow_experiment_prefix}_anomaly_{req.table_name}",
                    artifact_dir=ARTIFACTS_DIR / job_id,
                    cancel_event=cancel_event,
                    progress_cb=progress_cb,
                )
                _tag_training_snapshot(result, snap_id, snap_sha)
                logs_copy = list(_ACTIVE_JOBS[job_id]["logs"])
                _persist_category_job_record(
                    db, job_id=job_id, problem_type="anomaly_detection",
                    connection_id=req.connection_id, schema_name=req.schema_name, table_name=req.table_name,
                    snap_id=snap_id, target_column=lbl or "", feature_count=len(result.get("feature_columns", [])),
                    res=result, best_metric_name=str(result.get("optimization_metric") or "unsupervised_score_margin"),
                    optuna_enabled=req.optuna_enabled, excluded_columns=req.excluded_columns, logs=logs_copy,
                )
                _audit(db, "anomaly_detection_completed", "training_job", job_id, f"snap={snap_id}")
                db.commit()
                with _JOBS_LOCK:
                    _ACTIVE_JOBS[job_id].update({"status": "completed", "stage": "Completed", "progress": 100, "result": result})
                return

            if eff_type == "forecasting":
                from ml_engine.forecasting import train_forecasting_suite
                fc_metric = req.optimization_metric if req.optimization_metric in ("rmse", "mae", "smape") else "rmse"
                result = train_forecasting_suite(
                    df,
                    time_column=req.time_column,
                    target_column=req.target_column,
                    algorithms=req.algorithms or None,
                    n_lags=req.n_lags,
                    horizon=req.horizon,
                    cv_folds=min(8, max(2, req.cv_folds)),
                    test_size=req.test_size,
                    random_seed=req.random_seed,
                    optuna_enabled=req.optuna_enabled,
                    optuna_trials=req.optuna_trials,
                    optimization_metric=fc_metric,
                    mlflow_tracking_uri=settings.mlflow_tracking_uri,
                    mlflow_experiment_name=f"{settings.mlflow_experiment_prefix}_forecasting_{req.table_name}",
                    artifact_dir=ARTIFACTS_DIR / job_id,
                    cancel_event=cancel_event,
                    progress_cb=progress_cb,
                )
                _tag_training_snapshot(result, snap_id, snap_sha)
                logs_copy = list(_ACTIVE_JOBS[job_id]["logs"])
                _persist_category_job_record(
                    db, job_id=job_id, problem_type="forecasting",
                    connection_id=req.connection_id, schema_name=req.schema_name, table_name=req.table_name,
                    snap_id=snap_id, target_column=req.target_column, feature_count=int(result.get("n_lags") or 0) + 2,
                    res=result, best_metric_name=fc_metric, optuna_enabled=req.optuna_enabled,
                    excluded_columns=req.excluded_columns, logs=logs_copy,
                )
                _audit(db, "forecasting_completed", "training_job", job_id, f"snap={snap_id}")
                db.commit()
                with _JOBS_LOCK:
                    _ACTIVE_JOBS[job_id].update({"status": "completed", "stage": "Completed", "progress": 100, "result": result})
                return

            if eff_type == "recommendation":
                from ml_engine.recommendation import train_recommendation_suite
                rec_metric = req.optimization_metric if req.optimization_metric in ("ndcg_at_k", "recall_at_k") else "ndcg_at_k"
                u_col = req.user_column or req.group_column
                rating_col = req.rating_column or (req.target_column if req.target_column else None)
                result = train_recommendation_suite(
                    df,
                    user_column=u_col,
                    item_column=req.item_column,
                    rating_column=rating_col,
                    algorithms=req.algorithms or None,
                    top_k=req.top_k,
                    n_factors=req.n_factors,
                    random_seed=req.random_seed,
                    optuna_enabled=req.optuna_enabled,
                    optuna_trials=req.optuna_trials,
                    optimization_metric=rec_metric,
                    mlflow_tracking_uri=settings.mlflow_tracking_uri,
                    mlflow_experiment_name=f"{settings.mlflow_experiment_prefix}_recommendation_{req.table_name}",
                    artifact_dir=ARTIFACTS_DIR / job_id,
                    cancel_event=cancel_event,
                    progress_cb=progress_cb,
                )
                _tag_training_snapshot(result, snap_id, snap_sha)
                logs_copy = list(_ACTIVE_JOBS[job_id]["logs"])
                _persist_category_job_record(
                    db, job_id=job_id, problem_type="recommendation",
                    connection_id=req.connection_id, schema_name=req.schema_name, table_name=req.table_name,
                    snap_id=snap_id, target_column=rating_col or req.item_column,
                    feature_count=2 + (1 if rating_col else 0),
                    res=result, best_metric_name=rec_metric, optuna_enabled=req.optuna_enabled,
                    excluded_columns=req.excluded_columns, logs=logs_copy,
                )
                _audit(db, "recommendation_completed", "training_job", job_id, f"snap={snap_id}")
                db.commit()
                with _JOBS_LOCK:
                    _ACTIVE_JOBS[job_id].update({"status": "completed", "stage": "Completed", "progress": 100, "result": result})
                return

            fe_notes = list(req.feature_engineering)
            exp_name = f"{settings.mlflow_experiment_prefix}_{req.table_name}"
            result = run_real_training_suite(
                df,
                target_column=req.target_column,
                selected_columns=req.selected_columns or None,
                excluded_columns=req.excluded_columns,
                prep_configs=req.prep_configs, feature_engineering=req.feature_engineering,
                algorithms=req.algorithms,
                cv_folds=req.cv_folds,
                test_size=req.test_size,
                val_size=req.val_size,
                random_seed=req.random_seed,
                shuffle_split=req.shuffle_split,
                remove_duplicates=req.remove_duplicates,
                optuna_enabled=req.optuna_enabled,
                optuna_trials=req.optuna_trials,
                optimization_metric=req.optimization_metric,
                timeout_sec=req.timeout_sec,
                training_mode=req.training_mode,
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
                mlflow_experiment_name=exp_name,
                dataset_name=req.dataset_name or req.table_name,
                dataset_version=req.dataset_version,
                run_label=req.run_label,
                batch_size=req.batch_size,
                max_batches=req.max_batches,
                artifact_dir=ARTIFACTS_DIR / job_id,
                cancel_event=cancel_event,
                progress_cb=progress_cb,
                validation_strategy=req.validation_strategy,
                group_column=req.group_column,
                time_column=req.time_column,
                n_repeats=req.n_repeats,
            )
            _tag_training_snapshot(result, snap_id, snap_sha)
            result["source_schema"] = req.schema_name
            best = next((m for m in result["models"] if not m["isBaseline"]), result["models"][0])
            logs_copy = list(_ACTIVE_JOBS[job_id]["logs"])
            db.merge(
                TrainingRunRecord(
                    id=job_id, dataset_snapshot_id=snap_id, target_column=req.target_column,
                    label=req.run_label,
                    status="completed",
                    experiment_id=result["experiment_id"],
                    parent_run_id=result["parent_run_id"],
                    connection_id=req.connection_id,
                    schema_name=req.schema_name,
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
                    notes=f"target={req.target_column}, optuna={req.optuna_enabled}({result['optuna_trials_total']}), depth={req.tree_max_depth}, L2={req.reg_l2_lambda}" + (f", fe=[{','.join(fe_notes)}]" if fe_notes else ""),
                    mlflow_enabled=1 if result["mlflow_enabled"] else 0,
                    logs_json=json.dumps(logs_copy),
                    payload_json=json.dumps(result),
                    artifact_dir=result["artifact_dir"],
                )
            )
            _audit(db, "training_completed", "training_job", job_id, f"{req.table_name}.{req.target_column} -> {best['name']} R²={best['r2']:.3f}")
            db.commit()
            with _JOBS_LOCK:
                _ACTIVE_JOBS[job_id].update({"status": "completed", "stage": "Completed", "progress": 100, "result": result})
    except (TrainingCancelledError, TrainingTimeoutError) as exc:
        st = "cancelled" if isinstance(exc, TrainingCancelledError) else "timed_out"
        with _JOBS_LOCK:
            if job_id in _ACTIVE_JOBS:
                _ACTIVE_JOBS[job_id].update({"status": st, "stage": st.replace("_", " ").title(), "error": str(exc)})
                _ACTIVE_JOBS[job_id]["logs"].append(f"[{datetime.utcnow().strftime('%H:%M:%S')}] [{st.upper()}] {exc}")
    except Exception as exc:
        with _JOBS_LOCK:
            if job_id in _ACTIVE_JOBS:
                _ACTIVE_JOBS[job_id].update({"status": "failed", "stage": "Failed", "error": str(exc)})
                _ACTIVE_JOBS[job_id]["logs"].append(f"[{datetime.utcnow().strftime('%H:%M:%S')}] [ERROR] {exc}")
    finally:
        with _JOBS_LOCK:
            state = _ACTIVE_JOBS.get(job_id, {}).copy()
        if state.get("status") in ("failed", "timed_out", "cancelled"):
            with SessionLocal() as db:
                db.query(TrainingRunRecord).filter_by(id=job_id).update({
                    "status": state["status"], "status_reason": state.get("error") or "",
                    "logs_json": json.dumps(state.get("logs", [])),
                })
                db.commit()


@app.post(f"{settings.api_prefix}/automl/train/start")
def start_training_async(req: TrainRequest, db: Session = Depends(get_db)):
    eff_type = _effective_problem_type(req)
    req.problem_type = eff_type  # type: ignore[assignment]
    if eff_type == "classification":
        req.classification = True
    from ml_engine.forecasting import SUPPORTED_FORECASTERS
    from ml_engine.recommendation import SUPPORTED_RECOMMENDERS
    allowed_map: dict[str, Any] = {
        "regression": SUPPORTED_ALGORITHMS,
        "classification": SUPPORTED_CLASSIFIERS,
        "clustering": SUPPORTED_CLUSTERERS,
        "anomaly_detection": SUPPORTED_ANOMALY_MODELS,
        "forecasting": SUPPORTED_FORECASTERS,
        "recommendation": SUPPORTED_RECOMMENDERS,
    }
    allowed = allowed_map[eff_type]
    if req.algorithms:
        unsupported = [a for a in req.algorithms if a not in allowed]
        if unsupported:
            raise HTTPException(status_code=400, detail=f"Unsupported {eff_type} algorithm(s): {', '.join(unsupported)}. Supported: {', '.join(allowed.keys())}")
    job_id = f"job_{uuid.uuid4().hex[:10]}"
    try:
        _, req.snapshot_id, checksum = _training_snapshot(db, req)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if SKLEARN_ERROR:
        raise HTTPException(503, SKLEARN_ERROR)
    # Serialize duplicate-job check + insert under _JOB_SUBMIT_LOCK + DB lock to prevent race conditions
    with _JOB_SUBMIT_LOCK:
        if db.bind and db.bind.dialect.name == "postgresql":
            db.execute(text("SELECT pg_advisory_xact_lock(77200402)"))
        dup_active = (
            db.query(TrainingRunRecord)
            .filter(
                TrainingRunRecord.dataset_snapshot_id == req.snapshot_id,
                TrainingRunRecord.problem_type == eff_type,
                TrainingRunRecord.target_column == (req.target_column or req.label_column or ""),
                TrainingRunRecord.status.in_(("queued", "running")),
            )
            .first()
        )
        if dup_active:
            raise HTTPException(
                status_code=409,
                detail=f"An active training job ('{dup_active.id}') is already running on snapshot '{req.snapshot_id}' for '{eff_type}'.",
            )
        db.add(TrainingRunRecord(
            id=job_id, label=req.run_label, status="queued", dataset_snapshot_id=req.snapshot_id,
            connection_id=req.connection_id, schema_name=req.schema_name, table_name=req.table_name,
            target_column=req.target_column or req.label_column or "", problem_type=eff_type,
            experiment_id="", parent_run_id="", best_model="", engine="",
            config_json=req.model_dump_json(),
            payload_json=json.dumps({"dataset_snapshot_id": req.snapshot_id, "dataset_snapshot_sha256": checksum}),
        ))
        _audit(db, "training_queued", "training_job", job_id, json.dumps({
            "snapshot_id": req.snapshot_id, "snapshot_sha256": checksum, "problem_type": eff_type,
        }))
        db.commit()
    with _JOBS_LOCK:
        _ACTIVE_JOBS[job_id] = {
            "job_id": job_id,
            "status": "running",
            "stage": "Queued",
            "progress": 2,
            "logs": [f"[{datetime.utcnow().strftime('%H:%M:%S')}] [INFO] Job {job_id} queued ({eff_type}) for {req.table_name}"],
            "cancel_event": threading.Event(),
            "result": None,
            "error": None,
        }
    threading.Thread(target=_run_training_job_worker, args=(job_id, req), daemon=True).start()
    return {"job_id": job_id, "status": "running", "snapshot_id": req.snapshot_id, "problem_type": eff_type}


@app.get(f"{settings.api_prefix}/automl/train/{{job_id}}")
def get_training_job_status(job_id: str, db: Session = Depends(get_db)):
    with _JOBS_LOCK:
        j = _ACTIVE_JOBS.get(job_id)
        if j:
            return {"job_id": j["job_id"], "status": j["status"], "stage": j["stage"], "progress": j["progress"], "logs": list(j["logs"]), "error": j["error"], "result": j["result"]}
    snapshot = db.query(AuditLogEntry).filter_by(action="classification_completed", entity_id=job_id).first()
    if snapshot:
        return json.loads(snapshot.details)
    rec = db.query(TrainingRunRecord).filter(TrainingRunRecord.id == job_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Training job not found.")
    complete = rec.status == "completed"
    return {"job_id": rec.id, "status": rec.status, "stage": rec.status.title(),
            "progress": 100 if complete else 0, "logs": json.loads(rec.logs_json or "[]"),
            "error": rec.status_reason or None, "result": json.loads(rec.payload_json) if complete else None}


@app.post(f"{settings.api_prefix}/automl/train/{{job_id}}/cancel")
def cancel_training_job(job_id: str):
    with _JOBS_LOCK:
        j = _ACTIVE_JOBS.get(job_id)
        if not j:
            raise HTTPException(status_code=404, detail="Active job not found.")
        j["cancel_event"].set()
        return {"job_id": job_id, "status": "cancelling"}


@app.post(f"{settings.api_prefix}/automl/train/{{job_id}}/retry")
def retry_training_job(job_id: str, db: Session = Depends(get_db)):
    rec = db.query(TrainingRunRecord).filter(TrainingRunRecord.id == job_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Training job not found.")
    if rec.status in ("queued", "running"):
        raise HTTPException(status_code=409, detail="Cannot retry a job that is still active.")
    if not rec.config_json or rec.config_json.strip() in ("", "{}"):
        raise HTTPException(status_code=400, detail="Original training configuration was not persisted for this job.")
    try:
        orig_req = TrainRequest.model_validate_json(rec.config_json)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Persisted training configuration is invalid: {exc}") from exc
    _audit(db, "training_retried", "training_job", job_id, f"Retry requested from snapshot {orig_req.snapshot_id}")
    db.commit()
    return start_training_async(orig_req, db)


@app.post(f"{settings.api_prefix}/automl/train")
def train_models_sync(req: TrainRequest, db: Session = Depends(get_db)):
    try:
        # Strict immutable dataset snapshot lineage (NEVER silently reload mutable source when snapshot_id given)
        df, snap_id, snap_sha = _training_snapshot(db, req)
        job_id = f"job_{uuid.uuid4().hex[:10]}"
        if SKLEARN_ERROR:
            raise HTTPException(503, SKLEARN_ERROR)
        if req.classification:
            return _classification_job(db, req, df, job_id, snap_id, snap_sha, None, None)
        exp_name = f"{settings.mlflow_experiment_prefix}_{req.table_name}"
        result = run_real_training_suite(
            df, target_column=req.target_column, selected_columns=req.selected_columns or None,
            excluded_columns=req.excluded_columns, prep_configs=req.prep_configs, feature_engineering=req.feature_engineering, algorithms=req.algorithms,
            cv_folds=req.cv_folds, test_size=req.test_size, val_size=req.val_size, random_seed=req.random_seed,
            shuffle_split=req.shuffle_split, remove_duplicates=req.remove_duplicates,
            optuna_enabled=req.optuna_enabled, optuna_trials=req.optuna_trials, optimization_metric=req.optimization_metric,
            timeout_sec=req.timeout_sec, training_mode=req.training_mode,
            reg_l1_alpha=req.reg_l1_alpha, reg_l2_lambda=req.reg_l2_lambda, elastic_l1_ratio=req.elastic_l1_ratio,
            tree_max_depth=req.tree_max_depth, tree_min_samples_leaf=req.tree_min_samples_leaf,
            tree_subsample=req.tree_subsample, tree_ccp_alpha=req.tree_ccp_alpha,
            gap_threshold=req.gap_threshold, low_score_threshold=req.low_score_threshold, bv_iterations=req.bv_iterations,
            mlflow_tracking_uri=settings.mlflow_tracking_uri, mlflow_experiment_name=exp_name,
            dataset_name=req.dataset_name or req.table_name, dataset_version=req.dataset_version,
            run_label=req.run_label, artifact_dir=ARTIFACTS_DIR / job_id,
            batch_size=req.batch_size, max_batches=req.max_batches,
            validation_strategy=req.validation_strategy, group_column=req.group_column,
            time_column=req.time_column, n_repeats=req.n_repeats,
        )
        _tag_training_snapshot(result, snap_id, snap_sha)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    best = next((m for m in result["models"] if not m["isBaseline"]), result["models"][0])
    result["dataset_snapshot_id"] = snap_id
    result["dataset_snapshot_sha256"] = snap_sha
    db.add(
        TrainingRunRecord(
            id=job_id, label=req.run_label, status="completed", experiment_id=result["experiment_id"],
            parent_run_id=result["parent_run_id"], connection_id=req.connection_id,
            dataset_snapshot_id=snap_id, target_column=req.target_column, schema_name=req.schema_name, table_name=req.table_name,
            dataset_version=req.dataset_version, feature_count=len(result["feature_columns"]),
            excluded_columns_json=json.dumps(result["excluded_columns"]), duration_ms=result["duration_ms"],
            best_model=best["name"], best_r2=best["r2"], best_rmse=best["rmse"], best_mae=best["mae"],
            generalization_gap=best["generalizationGap"], cv_std=best["cvStd"], engine=result["engine"],
            notes=f"snapshot={snap_id}, target={req.target_column}, optuna={req.optuna_enabled}({result['optuna_trials_total']}), depth={req.tree_max_depth}, L2={req.reg_l2_lambda}",
            mlflow_enabled=1 if result["mlflow_enabled"] else 0, logs_json="[]",
            payload_json=json.dumps(result), artifact_dir=result["artifact_dir"],
        )
    )
    db.commit()
    result["job_id"] = job_id
    return result


# ---------- Experiments, Champion, Registry, Deployment & Monitoring ----------

@app.get(f"{settings.api_prefix}/experiments")
def list_experiments(table_name: str = "", db: Session = Depends(get_db)):
    q = db.query(TrainingRunRecord).filter_by(status="completed")
    if table_name:
        q = q.filter(TrainingRunRecord.table_name == table_name)
    records = q.order_by(TrainingRunRecord.created_at.desc()).limit(50).all()
    out = []
    for r in records:
        p = json.loads(r.payload_json or "{}")
        champ = (
            db.query(ChampionSelection)
            .filter(ChampionSelection.training_job_id == r.id)
            .order_by(ChampionSelection.created_at.desc())
            .first()
        )
        out.append({
            "id": r.id, "label": r.label, "status": r.status, "experimentId": r.experiment_id,
            "parentRunId": r.parent_run_id, "connectionId": r.connection_id,
            "schemaName": r.schema_name or "main", "tableName": r.table_name,
            "snapshotId": r.dataset_snapshot_id or p.get("dataset_snapshot_id", ""),
            "datasetVersion": r.dataset_version, "featureCount": r.feature_count,
            "excludedFeatures": json.loads(r.excluded_columns_json or "[]"), "durationMs": r.duration_ms,
            "bestModel": r.best_model, "bestMetricName": r.best_metric_name,
            "optimizationMetric": r.optimization_metric or p.get("optimization_metric", ""),
            "validationStrategy": p.get("validation_strategy", ""),
            "bestR2": r.best_r2, "bestRmse": r.best_rmse, "bestMae": r.best_mae,
            "generalizationGap": r.generalization_gap, "cvStd": r.cv_std, "engine": r.engine,
            "hyperparameterNotes": r.notes, "mlflowEnabled": bool(r.mlflow_enabled),
            "createdAt": r.created_at.strftime("%Y-%m-%d %H:%M UTC") if r.created_at else "",
            "problemType": r.problem_type, "targetColumn": r.target_column,
            "timeColumn": p.get("time_column", ""),
            "userColumn": p.get("user_column", ""),
            "itemColumn": p.get("item_column", ""),
            "holdoutStatus": champ.holdout_status if champ else "locked",
            "models": p.get("models", []), "datasetFingerprint": p.get("dataset_fingerprint", ""),
            "preprocessingSummary": p.get("preprocessing_summary"),
            "optunaEnabled": p.get("optuna_enabled", False),
            "optunaTrialsTotal": p.get("optuna_trials_total", 0),
            "rawPayload": p,
        })
    return {"runs": out}


_HOLDOUT_LOCKS: dict[str, threading.Lock] = {}
_HOLDOUT_LOCKS_GUARD = threading.Lock()


def _get_holdout_lock(training_job_id: str) -> threading.Lock:
    with _HOLDOUT_LOCKS_GUARD:
        lock = _HOLDOUT_LOCKS.get(training_job_id)
        if lock is None:
            lock = threading.Lock()
            _HOLDOUT_LOCKS[training_job_id] = lock
        return lock


def _find_job_candidate(job: TrainingRunRecord, model_run_id: str) -> dict[str, Any] | None:
    payload = json.loads(job.payload_json or "{}")
    return next((x for x in payload.get("models", []) if x.get("runId") == model_run_id), None)


def _champion_state_payload(row: ChampionSelection | None) -> dict[str, Any]:
    if not row:
        return {
            "champion": None,
            "finalized": False,
            "holdout_status": "locked",
            "holdout_evaluated": False,
            "holdout_consumed": False,
            "holdout_error": "",
            "holdout_fingerprint": "",
            "holdout_evaluated_at": None,
            "holdout_metrics": None,
        }
    metrics = None
    if row.holdout_evaluated and row.holdout_metrics_json:
        try:
            parsed = json.loads(row.holdout_metrics_json)
            if parsed:
                metrics = parsed
        except Exception:
            metrics = None
    return {
        "champion": {
            "id": row.id,
            "training_job_id": row.training_job_id,
            "model_run_id": row.model_run_id,
            "model_name": row.model_name,
            "priority": row.priority,
            "status": row.status,
            "approved_by": row.approved_by,
        },
        "finalized": bool(row.finalized),
        "finalized_at": row.finalized_at.isoformat() if row.finalized_at else None,
        "holdout_status": row.holdout_status or ("completed" if row.holdout_evaluated else "locked"),
        "holdout_evaluated": bool(row.holdout_evaluated),
        "holdout_consumed": bool(row.holdout_evaluated),
        "holdout_error": row.holdout_error or "",
        "holdout_fingerprint": row.holdout_fingerprint or "",
        "holdout_evaluated_at": row.holdout_evaluated_at.isoformat() if row.holdout_evaluated_at else None,
        "mlflow_sync_status": getattr(row, "mlflow_sync_status", None) or ("synced" if row.holdout_evaluated else "pending"),
        "mlflow_sync_error": getattr(row, "mlflow_sync_error", None) or "",
        "holdout_metrics": metrics,
    }


_ALLOWED_HOLDOUT_METRIC_KEYS = {
    "r2", "adjusted_r2", "mse", "rmse", "mae", "mape", "smape", "mase",
    "accuracy", "balanced_accuracy", "precision", "recall", "f1", "mcc",
    "roc_auc", "pr_auc", "log_loss",
    "precision_at_k", "recall_at_k", "hit_rate_at_k", "ndcg_at_k", "map_at_k", "catalog_coverage",
    "n_rows",
}


def _log_holdout_metrics_to_mlflow(
    run_id: str,
    metrics: dict[str, Any],
    holdout_fingerprint: str,
    snapshot_id: str,
) -> tuple[bool, str]:
    """Logs final holdout results under a separate holdout_* namespace without overwriting validation metrics."""
    if not settings.mlflow_tracking_uri or not run_id:
        return False, "MLflow tracking URI or run_id unavailable."
    if not isinstance(metrics, dict):
        return False, "Invalid holdout metrics payload."
    try:
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
        client.get_run(run_id)
        logged_count = 0
        for key, value in metrics.items():
            if key not in _ALLOWED_HOLDOUT_METRIC_KEYS:
                continue
            if isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(float(value)):
                client.log_metric(run_id, f"holdout_{key}", float(value))
                logged_count += 1
        if logged_count == 0:
            return False, "No finite allowed holdout metrics were available to log to MLflow."
        client.set_tag(run_id, "holdout.evaluated", "true")
        if holdout_fingerprint:
            client.set_tag(run_id, "holdout.fingerprint_sha256", holdout_fingerprint)
        if snapshot_id:
            client.set_tag(run_id, "holdout.dataset_snapshot_id", snapshot_id)
        client.set_tag(run_id, "holdout.evaluated_at", datetime.utcnow().isoformat())
        return True, ""
    except Exception as exc:
        return False, str(exc)


@app.get(f"{settings.api_prefix}/automl/champion/{{training_job_id}}")
def get_champion_state(training_job_id: str, db: Session = Depends(get_db)):
    job = db.query(TrainingRunRecord).filter(TrainingRunRecord.id == training_job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Training job not found.")
    champ = (
        db.query(ChampionSelection)
        .filter(ChampionSelection.training_job_id == training_job_id)
        .order_by(ChampionSelection.created_at.desc())
        .first()
    )
    return _champion_state_payload(champ)


@app.post(f"{settings.api_prefix}/automl/champion/select")
def select_champion(req: ChampionSelectRequest, db: Session = Depends(get_db)):
    job = db.query(TrainingRunRecord).filter(TrainingRunRecord.id == req.training_job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Training job not found.")
    if str(job.status or "").lower() != "completed":
        raise HTTPException(status_code=409, detail=f"Cannot select champion while training job status is '{job.status}'.")
    cand = _find_job_candidate(job, req.model_run_id)
    if not cand:
        raise HTTPException(status_code=400, detail=f"Candidate model_run_id '{req.model_run_id}' does not belong to training job '{req.training_job_id}'.")
    artifact_path = cand.get("artifactPath", "")
    if not artifact_path or not Path(artifact_path).exists():
        raise HTTPException(status_code=400, detail="Persisted model artifact not found for the selected candidate.")

    existing = (
        db.query(ChampionSelection)
        .filter(ChampionSelection.training_job_id == req.training_job_id)
        .order_by(ChampionSelection.created_at.desc())
        .first()
    )
    if existing:
        if existing.holdout_evaluated:
            raise HTTPException(
                status_code=409,
                detail="Final holdout has already been consumed for this training job. Retrain with an independently reserved evaluation dataset to select a new champion.",
            )
        if existing.finalized:
            raise HTTPException(
                status_code=409,
                detail="Champion is already finalized for this training job and cannot be changed.",
            )
        existing.model_run_id = req.model_run_id
        existing.model_name = req.model_name or cand.get("name", req.model_run_id)
        existing.priority = req.priority
        existing.status = "Champion"
        cid = existing.id
    else:
        cid = f"chp_{uuid.uuid4().hex[:8]}"
        db.add(ChampionSelection(
            id=cid,
            training_job_id=req.training_job_id,
            model_run_id=req.model_run_id,
            model_name=req.model_name or cand.get("name", req.model_run_id),
            priority=req.priority,
            approved_by="workspace_operator",
            status="Champion",
            finalized=0,
            holdout_status="locked",
            holdout_evaluated=0,
        ))
    _audit(db, "champion_selected", "champion", cid, f"{req.model_name} ({req.model_run_id})")
    db.commit()
    return {
        "id": cid,
        "status": "Champion",
        "model_name": req.model_name or cand.get("name", req.model_run_id),
        "model_run_id": req.model_run_id,
        "finalized": False,
        "holdout_status": "locked",
    }


@app.post(f"{settings.api_prefix}/automl/champion/finalize")
def finalize_champion(req: ChampionFinalizeRequest, db: Session = Depends(get_db)):
    with _get_holdout_lock(req.training_job_id):
        db.expire_all()
        job = db.query(TrainingRunRecord).filter(TrainingRunRecord.id == req.training_job_id).first()
        if not job:
            raise HTTPException(status_code=404, detail="Training job not found.")
        if str(job.status or "").lower() != "completed":
            raise HTTPException(status_code=409, detail=f"Cannot finalize champion while training job status is '{job.status}'.")
        cand = _find_job_candidate(job, req.model_run_id)
        if not cand:
            raise HTTPException(status_code=400, detail=f"Candidate model_run_id '{req.model_run_id}' does not belong to training job '{req.training_job_id}'.")
        artifact_path = cand.get("artifactPath", "")
        if not artifact_path or not Path(artifact_path).exists():
            raise HTTPException(status_code=400, detail="Persisted model artifact not found for the selected candidate.")

        champ = (
            db.query(ChampionSelection)
            .filter(ChampionSelection.training_job_id == req.training_job_id)
            .order_by(ChampionSelection.created_at.desc())
            .first()
        )
        if not champ:
            raise HTTPException(status_code=409, detail="Select a champion candidate before finalizing.")
        if champ.model_run_id != req.model_run_id:
            raise HTTPException(status_code=409, detail="Only the currently selected champion candidate can be finalized.")
        if champ.finalized:
            return {**_champion_state_payload(champ), "idempotent_replay": True}

        champ.finalized = 1
        champ.finalized_at = datetime.utcnow()
        champ.status = "Finalized"
        if not champ.holdout_evaluated:
            champ.holdout_status = "locked"
        _audit(db, "champion_finalized", "champion", champ.id, f"{champ.model_name} ({champ.model_run_id})")
        db.commit()
        db.refresh(champ)
        return {**_champion_state_payload(champ), "idempotent_replay": False}


@app.post(f"{settings.api_prefix}/automl/champion/evaluate-holdout")
def evaluate_champion_holdout(training_job_id: str, model_run_id: str, db: Session = Depends(get_db)):
    with _get_holdout_lock(training_job_id):
        db.expire_all()
        job = db.query(TrainingRunRecord).filter(TrainingRunRecord.id == training_job_id).first()
        if not job:
            raise HTTPException(status_code=404, detail="Training job not found.")

        champ = (
            db.query(ChampionSelection)
            .filter(ChampionSelection.training_job_id == training_job_id)
            .order_by(ChampionSelection.created_at.desc())
            .first()
        )
        if not champ or champ.model_run_id != model_run_id:
            raise HTTPException(
                status_code=403,
                detail="Only the selected champion model may evaluate the locked holdout split.",
            )
        if not champ.finalized:
            raise HTTPException(
                status_code=409,
                detail="Champion must be finalized before evaluating the locked holdout split.",
            )
        if champ.holdout_evaluated and champ.holdout_status in ("completed", "completed_pending_mlflow_sync"):
            persisted = json.loads(champ.holdout_metrics_json or "{}")
            # If MLflow synchronization previously failed, retry logging from persisted results WITHOUT re-evaluating!
            if getattr(champ, "mlflow_sync_status", "") != "synced":
                mlflow_ok, mlflow_err = _log_holdout_metrics_to_mlflow(
                    run_id=model_run_id,
                    metrics=persisted,
                    holdout_fingerprint=champ.holdout_fingerprint or "",
                    snapshot_id=job.dataset_snapshot_id or "",
                )
                champ.mlflow_sync_status = "synced" if mlflow_ok else "failed"
                champ.mlflow_sync_error = mlflow_err
                champ.holdout_status = "completed" if mlflow_ok else "completed_pending_mlflow_sync"
                persisted["mlflow_logged"] = mlflow_ok
                champ.holdout_metrics_json = json.dumps(persisted)
                db.commit()
            return {
                **persisted,
                "holdout_status": champ.holdout_status,
                "mlflow_sync_status": champ.mlflow_sync_status,
                "mlflow_sync_error": champ.mlflow_sync_error,
                "holdout_consumed": True,
                "holdout_fingerprint": champ.holdout_fingerprint or "",
                "holdout_evaluated_at": champ.holdout_evaluated_at.isoformat() if champ.holdout_evaluated_at else None,
                "idempotent_replay": True,
            }

        m = _find_job_candidate(job, model_run_id)
        if not m or not m.get("artifactPath"):
            champ.holdout_status = "failed"
            champ.holdout_error = "Persisted model artifact not found."
            db.commit()
            raise HTTPException(status_code=400, detail="Persisted model artifact not found.")

        # Atomic DB-level state transition prevents duplicate evaluation across sessions/processes
        updated_rows = (
            db.query(ChampionSelection)
            .filter(
                ChampionSelection.id == champ.id,
                ChampionSelection.holdout_evaluated == 0,
                ChampionSelection.holdout_status != "evaluating",
            )
            .update({"holdout_status": "evaluating", "holdout_error": ""}, synchronize_session="fetch")
        )
        db.commit()
        if updated_rows == 0:
            db.expire_all()
            fresh = db.get(ChampionSelection, champ.id)
            if fresh and fresh.holdout_evaluated and fresh.holdout_status in ("completed", "completed_pending_mlflow_sync"):
                persisted = json.loads(fresh.holdout_metrics_json or "{}")
                return {**persisted, "holdout_status": fresh.holdout_status, "holdout_consumed": True, "idempotent_replay": True}
            raise HTTPException(status_code=409, detail="Holdout evaluation is already in progress for this champion.")

        try:
            import pickle as _pickle
            eval_path = Path(m["artifactPath"]).parent / "eval" / "holdout.pkl"
            obs_keys: list[str] = []
            if eval_path.exists():
                with open(eval_path, "rb") as _ef:
                    _eb = _pickle.load(_ef)
                obs_keys = list(_eb.get("observation_keys") or [])
                if "holdout_df" in _eb and "holdout_y" in _eb:
                    holdout_fp = compute_canonical_holdout_fingerprint(_eb["holdout_df"], _eb["holdout_y"])
                elif obs_keys:
                    import hashlib as _hl
                    holdout_fp = _hl.sha256("\n".join(sorted(obs_keys)).encode("utf-8")).hexdigest()
                else:
                    holdout_fp = compute_file_sha256(eval_path)
            else:
                holdout_fp = compute_file_sha256(Path(m["artifactPath"]))

            # Persistent atomic cross-job reservation keyed by canonical content fingerprint
            # AND observation-level DB uniqueness across snapshots, feature selections & random seeds.
            existing_res = db.query(HoldoutReservation).filter_by(content_fingerprint=holdout_fp).first()
            reservation = None
            if existing_res:
                if existing_res.training_job_id == training_job_id and existing_res.consumed:
                    persisted = json.loads(existing_res.evaluation_result_json or "{}")
                    return {**persisted, "holdout_status": "completed", "holdout_consumed": True, "idempotent_replay": True}
                if existing_res.training_job_id == training_job_id and not existing_res.consumed and existing_res.status == "failed":
                    existing_res.status = "evaluating"
                    existing_res.champion_run_id = model_run_id
                    db.commit()
                    reservation = existing_res
                else:
                    raise ValueError(
                        f"Reserved holdout observations (canonical sha256:{holdout_fp[:12]}) were already reserved/consumed by job '{existing_res.training_job_id}'. "
                        "Provide genuinely independent evaluation data for a new unbiased final assessment."
                    )

            # Block seed-change / feature-subset reuse of an already-consumed dataset snapshot
            if reservation is None and job.dataset_snapshot_id:
                snap_consumed = (
                    db.query(HoldoutReservation)
                    .filter(
                        HoldoutReservation.dataset_snapshot_id == job.dataset_snapshot_id,
                        HoldoutReservation.consumed == 1,
                        HoldoutReservation.training_job_id != training_job_id,
                    )
                    .first()
                )
                if snap_consumed:
                    raise ValueError(
                        f"Snapshot '{job.dataset_snapshot_id}' already had its holdout consumed by job '{snap_consumed.training_job_id}'. "
                        "Changing random seeds or selected features cannot reuse consumed evaluation data — upload/create an independent holdout dataset."
                    )

            # Check observation-level overlap against previously consumed observations across other jobs
            source_key = f"{job.connection_id}:{job.schema_name or 'main'}:{job.table_name}"
            if obs_keys:
                # Query in chunks to stay safe under SQLite parameter limits
                for start in range(0, len(obs_keys), 400):
                    chunk = obs_keys[start : start + 400]
                    overlap = (
                        db.query(HoldoutObservation)
                        .filter(
                            HoldoutObservation.observation_key.in_(chunk),
                            HoldoutObservation.training_job_id != training_job_id,
                            HoldoutObservation.consumed == 1,
                        )
                        .first()
                    )
                    if overlap:
                        raise ValueError(
                            f"Holdout evaluation overlaps with observation already consumed by job '{overlap.training_job_id}'. "
                            "Provide genuinely independent evaluation observations."
                        )

            if reservation is None:
                reservation = HoldoutReservation(
                    id=f"hres_{uuid.uuid4().hex[:10]}",
                    content_fingerprint=holdout_fp,
                    dataset_snapshot_id=job.dataset_snapshot_id or "",
                    training_job_id=training_job_id,
                    champion_run_id=model_run_id,
                    status="evaluating",
                    consumed=0,
                )
                db.add(reservation)
                try:
                    db.commit()
                except IntegrityError as ie:
                    db.rollback()
                    raise ValueError(
                        f"Concurrent holdout reservation conflict for canonical fingerprint sha256:{holdout_fp[:12]}."
                    ) from ie

            # Reserve observation keys atomically before evaluation (never released after consumption/failure post-eval)
            if obs_keys:
                for ok_key in dict.fromkeys(obs_keys):
                    existing_obs = db.get(HoldoutObservation, ok_key)
                    if existing_obs is not None:
                        if existing_obs.training_job_id != training_job_id:
                            db.rollback()
                            raise HTTPException(
                                status_code=409,
                                detail=f"Holdout observation already reserved by job '{existing_obs.training_job_id}'.",
                            )
                    else:
                        db.add(HoldoutObservation(
                            observation_key=ok_key,
                            dataset_source_key=source_key,
                            reservation_id=reservation.id,
                            training_job_id=training_job_id,
                            consumed=1,
                        ))
                try:
                    db.commit()
                except IntegrityError as ie:
                    db.rollback()
                    raise HTTPException(status_code=409, detail="Holdout observation already reserved.") from ie

            res = evaluate_artifact_on_holdout(m["artifactPath"])
            now = datetime.utcnow()
            # 1. Persist completed evaluation results and consumed state BEFORE attempting MLflow logging
            res_payload = {
                **res,
                "holdout_fingerprint": holdout_fp,
                "reservation_id": reservation.id,
                "holdout_evaluated_at": now.isoformat(),
                "dataset_snapshot_id": job.dataset_snapshot_id or "",
                "mlflow_logged": False,
                "mlflow_sync_status": "pending",
                "mlflow_sync_error": "",
                "idempotent_replay": False,
            }
            reservation.status = "consumed"
            reservation.consumed = 1
            reservation.evaluated_at = now
            reservation.evaluation_result_json = json.dumps(res_payload)

            champ.holdout_evaluated = 1
            champ.holdout_status = "completed_pending_mlflow_sync"
            champ.holdout_error = ""
            champ.mlflow_sync_status = "pending"
            champ.mlflow_sync_error = ""
            champ.holdout_fingerprint = holdout_fp
            champ.holdout_evaluated_at = now
            champ.holdout_metrics_json = json.dumps(res_payload)
            champ.holdout_r2 = res.get("r2")
            champ.holdout_rmse = res.get("rmse")
            champ.holdout_mae = res.get("mae")
            champ.holdout_n = res.get("n_rows")

            for rm_row in db.query(RegisteredModelEntry).filter_by(training_job_id=training_job_id, run_id=model_run_id).all():
                try:
                    existing_rm_m = json.loads(rm_row.metrics_json or "{}")
                except Exception:
                    existing_rm_m = {}
                rm_row.metrics_json = json.dumps({**existing_rm_m, "holdout": res})
                if res.get("r2") is not None:
                    rm_row.r2 = res.get("r2")
                if res.get("rmse") is not None:
                    rm_row.rmse = res.get("rmse")
                if res.get("mae") is not None:
                    rm_row.mae = res.get("mae")

            _audit(
                db,
                "holdout_evaluated",
                "model_run",
                model_run_id,
                f"res={reservation.id}, n={res.get('n_rows')}, fp={holdout_fp[:12]}, mlflow_sync=pending",
            )
            db.commit()

            # 2. Synchronize persisted evaluation metrics to MLflow (retryable without recomputing)
            mlflow_logged, mlflow_err = _log_holdout_metrics_to_mlflow(
                run_id=model_run_id,
                metrics=res,
                holdout_fingerprint=holdout_fp,
                snapshot_id=job.dataset_snapshot_id or "",
            )
            holdout_status = "completed" if mlflow_logged else "completed_pending_mlflow_sync"
            res_payload["mlflow_logged"] = mlflow_logged
            res_payload["mlflow_sync_status"] = "synced" if mlflow_logged else "failed"
            res_payload["mlflow_sync_error"] = mlflow_err
            champ.holdout_status = holdout_status
            champ.mlflow_sync_status = "synced" if mlflow_logged else "failed"
            champ.mlflow_sync_error = mlflow_err
            champ.holdout_metrics_json = json.dumps(res_payload)
            reservation.evaluation_result_json = json.dumps(res_payload)
            _audit(
                db,
                "holdout_mlflow_sync",
                "model_run",
                model_run_id,
                f"res={reservation.id}, mlflow_sync={champ.mlflow_sync_status}" + (f", err={mlflow_err[:120]}" if mlflow_err else ""),
            )
            db.commit()
            return {**res_payload, "holdout_status": holdout_status, "holdout_consumed": True}
        except HTTPException as exc:
            db.rollback()
            # Reuse cleanup: mark unfinished evaluation & unconsumed reservation as failed,
            # NEVER reset completed evaluations or release consumed observations!
            if "reservation" in locals() and reservation is not None:
                res_err = db.get(HoldoutReservation, reservation.id)
                if res_err and not res_err.consumed:
                    res_err.status = "failed"
                    res_err.error_message = str(exc.detail)
            champ_err = db.get(ChampionSelection, champ.id)
            if champ_err and not champ_err.holdout_evaluated:
                champ_err.holdout_status = "failed"
                champ_err.holdout_error = str(exc.detail)
            _audit(db, "holdout_evaluation_failed", "model_run", model_run_id, str(exc.detail)[:240])
            db.commit()
            raise
        except Exception as exc:
            db.rollback()
            # Never release consumed observations; only reset unconsumed pre-eval reservation failures
            if "reservation" in locals() and reservation is not None:
                res_err = db.get(HoldoutReservation, reservation.id)
                if res_err and not res_err.consumed:
                    res_err.status = "failed"
                    res_err.error_message = str(exc)
            champ_err = db.get(ChampionSelection, champ.id)
            if champ_err and not champ_err.holdout_evaluated:
                champ_err.holdout_status = "failed"
                champ_err.holdout_error = str(exc)
            _audit(db, "holdout_evaluation_failed", "model_run", model_run_id, str(exc)[:240])
            db.commit()
            raise HTTPException(status_code=400, detail=f"Holdout evaluation failed: {exc}")


def _reconcile_model_aliases(db: Session, model_name: str) -> tuple[dict[str, str], str]:
    """Re-fetches live MLflow aliases and reconciles all local version records for model_name."""
    try:
        live_aliases = get_live_model_aliases(model_name, settings.mlflow_tracking_uri)
    except Exception as exc:
        err = f"MLflow alias sync failed for '{model_name}': {exc}"
        for row in db.query(RegisteredModelEntry).filter_by(name=model_name).all():
            row.mlflow_sync_status = "failed"
            row.mlflow_sync_error = err
        db.commit()
        return {}, err
    for row in db.query(RegisteredModelEntry).filter_by(name=model_name).all():
        ver_aliases = get_aliases_for_version(live_aliases, row.version)
        row.aliases_json = json.dumps(ver_aliases)
        row.alias = pick_primary_alias(ver_aliases)
        row.mlflow_sync_status = "synced"
        row.mlflow_sync_error = ""
    db.commit()
    return live_aliases, ""


@app.get(f"{settings.api_prefix}/models")
def list_models(db: Session = Depends(get_db)):
    rows = db.query(RegisteredModelEntry).order_by(RegisteredModelEntry.created_at.desc()).all()
    model_names = sorted({r.name for r in rows})
    sync_errors: dict[str, str] = {}
    for name in model_names:
        _, err = _reconcile_model_aliases(db, name)
        if err:
            sync_errors[name] = err
    rows = db.query(RegisteredModelEntry).order_by(RegisteredModelEntry.created_at.desc()).all()
    return {
        "sync_errors": sync_errors,
        "models": [
            {
                "id": r.id, "name": r.name, "version": r.version,
                "problemType": r.problem_type, "metrics": json.loads(r.metrics_json or "{}"),
                "experimentId": r.experiment_id, "trainingJobId": r.training_job_id,
                "runId": r.run_id, "datasetVersion": r.dataset_version,
                "algorithm": r.algorithm, "alias": r.alias or "",
                "aliases": json.loads(getattr(r, "aliases_json", "[]") or "[]"),
                "mlflowSyncStatus": getattr(r, "mlflow_sync_status", "synced") or "synced",
                "mlflowSyncError": getattr(r, "mlflow_sync_error", "") or "",
                "approvalStatus": r.approval_status, "owner": r.owner,
                "r2": r.r2, "rmse": r.rmse, "mae": r.mae,
                "tags": json.loads(r.tags_json or "[]"), "limitations": r.limitations,
                "createdAt": r.created_at.strftime("%Y-%m-%d %H:%M UTC") if r.created_at else "",
            }
            for r in rows
        ],
    }


@app.post(f"{settings.api_prefix}/models/register")
def register_model(req: RegisterModelRequest, db: Session = Depends(get_db)):
    if str(req.alias or "").strip() == "Production":
        raise HTTPException(
            status_code=400,
            detail="Direct registration under the 'Production' alias is prohibited. Register as 'Candidate' or 'Champion', obtain explicit approval, then promote.",
        )
    if req.alias not in ("Candidate", "Champion"):
        raise HTTPException(status_code=400, detail="Registration alias must be 'Candidate' or 'Champion'.")
    job = db.query(TrainingRunRecord).filter(TrainingRunRecord.id == req.training_job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Training job not found.")
    m = next((x for x in json.loads(job.payload_json).get("models", []) if x.get("runId") == req.run_id), None)
    if not m or not m.get("pyfuncUri"):
        if m and m.get("pyfuncStatus") == "not_applicable_transductive":
            raise HTTPException(
                400,
                f"Algorithm '{m.get('name', m.get('algorithmId'))}' is transductive and cannot be packaged or registered for out-of-sample MLflow inference.",
            )
        raise HTTPException(400, "No logged MLflow PyFunc for this candidate.")

    # Prevent duplicate local registration rows for identical (name, run_id)
    existing_local = db.query(RegisteredModelEntry).filter_by(name=req.model_name, run_id=req.run_id).first()
    try:
        snapshot = db.get(DatasetSnapshot, job.dataset_snapshot_id)
        if not snapshot:
            raise ValueError("Missing training snapshot.")
        registered = register_mlflow_model(
            req.run_id, req.model_name, req.alias, model_uri=m["pyfuncUri"],
            snapshot_id=snapshot.id, checksum=snapshot.fingerprint_sha256,
            tracking_uri=settings.mlflow_tracking_uri,
        )
        version_str = "v" + registered["version"]
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"MLflow Model Registry registration failed: {exc}")

    reg_metrics = m.get("metrics")
    if not isinstance(reg_metrics, dict) or not reg_metrics:
        reg_metrics = {
            k: m[k]
            for k in ("silhouette", "davies_bouldin", "calinski_harabasz", "clusters_found", "noise_pct", "anomalies_detected", "anomaly_rate_pct", "objective_score")
            if k in m and m[k] is not None
        }
    if existing_local:
        rid = existing_local.id
        existing_local.version = version_str
        existing_local.alias = registered["alias"]
        existing_local.aliases_json = json.dumps(registered.get("aliases", []))
        existing_local.mlflow_sync_status = "synced"
        existing_local.mlflow_sync_error = ""
    else:
        rid = f"reg_{uuid.uuid4().hex[:8]}"
        db.add(RegisteredModelEntry(
            id=rid, training_job_id=job.id, problem_type=job.problem_type, target_column=job.target_column,
            metrics_json=json.dumps(reg_metrics), name=req.model_name, version=version_str,
            experiment_id=job.experiment_id, run_id=req.run_id, dataset_version=job.dataset_version,
            algorithm=m["name"], alias=registered["alias"], aliases_json=json.dumps(registered.get("aliases", [])),
            mlflow_sync_status="synced", mlflow_sync_error="",
            approval_status="Pending Approval", owner="workspace_operator",
            r2=m.get("r2"), rmse=m.get("rmse"), mae=m.get("mae"),
            artifact_path=m.get("artifactPath", ""), limitations=m.get("healthExplanation", ""),
            tags_json=json.dumps([m["algorithmId"], job.table_name, job.engine, job.problem_type]),
        ))
    _audit(db, "model_registered", "registered_model", rid, f"{req.model_name} {version_str}")
    db.commit()
    _reconcile_model_aliases(db, req.model_name)
    return {
        "id": rid, "name": req.model_name, "version": version_str,
        "alias": registered["alias"], "aliases": registered.get("aliases", []),
        "run_id": req.run_id,
    }


def _check_production_eligibility(
    db: Session,
    rec: RegisteredModelEntry,
    *,
    require_approved: bool = True,
    verify_mlflow_alias: bool = False,
) -> dict[str, Any]:
    """Server-side production eligibility gate deriving serving support from the capability registry."""
    from ml_engine.capabilities import build_capability_registry

    reasons: list[str] = []
    checks: dict[str, bool] = {}

    job = db.get(TrainingRunRecord, rec.training_job_id) if rec.training_job_id else None
    checks["training_job_completed"] = bool(job and str(job.status or "").lower() == "completed")
    if not checks["training_job_completed"]:
        reasons.append("Associated training job is missing or not completed.")

    snap = db.get(DatasetSnapshot, job.dataset_snapshot_id) if (job and job.dataset_snapshot_id) else None
    checks["dataset_lineage_valid"] = bool(snap and snap.fingerprint_sha256 and len(snap.fingerprint_sha256) == 64)
    if not checks["dataset_lineage_valid"]:
        reasons.append("Immutable dataset snapshot lineage or checksum is missing.")

    cand_entry: dict[str, Any] | None = None
    if job and job.payload_json:
        try:
            cand_entry = next(
                (m for m in json.loads(job.payload_json).get("models", []) if m.get("runId") == rec.run_id),
                None,
            )
        except Exception:
            cand_entry = None

    # Derive serving support strictly from the authoritative capability registry (single source of truth)
    cap_reg = build_capability_registry()
    cat_cap = cap_reg.get("categories", {}).get(rec.problem_type, {})
    cat_serving_ok = bool(cat_cap.get("serving_supported", False))
    algo_id = str((cand_entry or {}).get("algorithmId") or "")
    algo_serving_ok = True
    if algo_id:
        algo_cap = next(
            (a for a in cap_reg.get("algorithms", []) if a["id"] == algo_id and rec.problem_type in a.get("problem_types", [])),
            None,
        )
        if algo_cap is not None:
            algo_serving_ok = bool(algo_cap.get("supports_model_serving", False))
    if cand_entry and cand_entry.get("pyfuncStatus") == "not_applicable_transductive":
        algo_serving_ok = False
    checks["serving_supported"] = bool(cat_serving_ok and algo_serving_ok)
    if not checks["serving_supported"]:
        if not cat_serving_ok:
            reasons.append(f"Capability registry reports serving unsupported for category '{rec.problem_type}'.")
        else:
            reasons.append(f"Algorithm '{algo_id}' is transductive and does not support out-of-sample serving.")

    # Evaluation, champion & quality threshold gates (category-appropriate, never weakening regression/classification)
    if rec.problem_type in ("regression", "classification"):
        champ = (
            db.query(ChampionSelection)
            .filter(ChampionSelection.training_job_id == rec.training_job_id)
            .order_by(ChampionSelection.created_at.desc())
            .first()
            if rec.training_job_id
            else None
        )
        checks["is_finalized_champion"] = bool(champ and champ.model_run_id == rec.run_id and champ.finalized == 1)
        if not checks["is_finalized_champion"]:
            reasons.append("Model version is not the finalized champion for its training job.")

        checks["holdout_evaluated"] = bool(
            champ and champ.model_run_id == rec.run_id and champ.holdout_evaluated == 1 and champ.holdout_status == "completed"
        )
        if not checks["holdout_evaluated"]:
            reasons.append("Finalized champion has not completed locked holdout evaluation.")

        quality_ok = False
        if checks["holdout_evaluated"] and champ:
            try:
                hm = json.loads(champ.holdout_metrics_json or "{}")
            except Exception:
                hm = {}
            if rec.problem_type == "classification":
                f1_val = hm.get("f1")
                quality_ok = f1_val is not None and float(f1_val) >= float(settings.min_production_f1)
                if not quality_ok:
                    reasons.append(f"Holdout F1 ({f1_val}) is below min_production_f1 ({settings.min_production_f1}).")
            else:
                r2_val = hm.get("r2", champ.holdout_r2)
                quality_ok = r2_val is not None and float(r2_val) >= float(settings.min_production_r2)
                if not quality_ok:
                    reasons.append(f"Holdout R² ({r2_val}) is below min_production_r2 ({settings.min_production_r2}).")
        checks["meets_quality_threshold"] = quality_ok
        eval_scope = "locked_holdout"
    else:
        # Non-regression/non-classification categories validate their own logged PyFunc & evaluation metrics
        has_pyfunc = bool(cand_entry and cand_entry.get("pyfuncUri"))
        checks["pyfunc_packaged"] = has_pyfunc
        if not has_pyfunc:
            reasons.append(f"Candidate model has no logged MLflow PyFunc artifact for '{rec.problem_type}'.")

        rm_metrics = {}
        try:
            rm_metrics = json.loads(rec.metrics_json or "{}")
        except Exception:
            rm_metrics = {}

        if rec.problem_type == "forecasting":
            champ = (
                db.query(ChampionSelection)
                .filter(ChampionSelection.training_job_id == rec.training_job_id)
                .order_by(ChampionSelection.created_at.desc())
                .first()
                if rec.training_job_id
                else None
            )
            checks["is_finalized_champion"] = bool(champ and champ.model_run_id == rec.run_id and champ.finalized == 1)
            if not checks["is_finalized_champion"]:
                reasons.append("Forecasting model version is not the finalized champion for its training job.")
            hm = json.loads(champ.holdout_metrics_json or "{}") if (champ and champ.holdout_evaluated) else {}
            rmse_v = hm.get("rmse")
            mae_v = hm.get("mae")
            eval_ok = bool(
                champ
                and champ.model_run_id == rec.run_id
                and champ.holdout_evaluated == 1
                and champ.holdout_status in ("completed", "completed_pending_mlflow_sync")
                and rmse_v is not None and mae_v is not None
                and np.isfinite(float(rmse_v)) and np.isfinite(float(mae_v))
            )
            checks["holdout_evaluated"] = bool(eval_ok)
            checks["meets_quality_threshold"] = bool(eval_ok)
            if not eval_ok:
                reasons.append("Finalized forecasting champion has not completed locked chronological holdout evaluation (RMSE/MAE).")
            eval_scope = "chronological_holdout"
        elif rec.problem_type == "recommendation":
            champ = (
                db.query(ChampionSelection)
                .filter(ChampionSelection.training_job_id == rec.training_job_id)
                .order_by(ChampionSelection.created_at.desc())
                .first()
                if rec.training_job_id
                else None
            )
            checks["is_finalized_champion"] = bool(champ and champ.model_run_id == rec.run_id and champ.finalized == 1)
            if not checks["is_finalized_champion"]:
                reasons.append("Recommendation model version is not the finalized champion for its training job.")
            hm = json.loads(champ.holdout_metrics_json or "{}") if (champ and champ.holdout_evaluated) else {}
            ndcg_v = hm.get("ndcg_at_k")
            hit_v = hm.get("hit_rate_at_k")
            eval_ok = bool(
                champ
                and champ.model_run_id == rec.run_id
                and champ.holdout_evaluated == 1
                and champ.holdout_status in ("completed", "completed_pending_mlflow_sync")
                and ndcg_v is not None and hit_v is not None
                and np.isfinite(float(ndcg_v)) and np.isfinite(float(hit_v))
            )
            checks["holdout_evaluated"] = bool(eval_ok)
            checks["meets_quality_threshold"] = bool(eval_ok)
            if not eval_ok:
                reasons.append("Finalized recommendation champion has not completed locked per-user holdout evaluation (NDCG@K/HitRate@K).")
            eval_scope = "per_user_holdout"
        elif rec.problem_type == "clustering":
            sil_v = rm_metrics.get("silhouette", (cand_entry or {}).get("silhouette"))
            n_cl = int(rm_metrics.get("clusters_found", (cand_entry or {}).get("clusters_found") or 0))
            eval_ok = sil_v is not None and np.isfinite(float(sil_v)) and n_cl >= 2
            checks["holdout_evaluated"] = bool(eval_ok)
            checks["meets_quality_threshold"] = bool(eval_ok)
            if not eval_ok:
                reasons.append("Clustering model requires >= 2 clusters and a valid silhouette score.")
            eval_scope = "unsupervised_internal_validation"
        elif rec.problem_type == "anomaly_detection":
            labeled = bool((cand_entry or {}).get("labeled_evaluation"))
            declared_scope = str((cand_entry or {}).get("evaluation_scope") or "")
            if declared_scope == "insufficient_for_independent_eval":
                eval_ok = False
                eval_scope = "insufficient_for_independent_eval"
                reasons.append("Anomaly dataset had insufficient labeled observations for independent evaluation; cannot approve as independently evaluated.")
            elif labeled:
                f1_v = rm_metrics.get("f1")
                eval_ok = f1_v is not None and float(f1_v) >= float(settings.min_production_f1)
                if not eval_ok:
                    reasons.append(f"Labeled anomaly F1 ({f1_v}) is below min_production_f1 ({settings.min_production_f1}).")
                eval_scope = declared_scope or "labeled_evaluation"
            else:
                obj_v = (cand_entry or {}).get("objective_score", rm_metrics.get("unsupervised_score_margin"))
                eval_ok = obj_v is not None and np.isfinite(float(obj_v))
                if not eval_ok:
                    reasons.append("Anomaly model lacks a valid unsupervised separation score.")
                eval_scope = declared_scope or "unsupervised_internal_validation"
            checks["holdout_evaluated"] = bool(eval_ok)
            checks["meets_quality_threshold"] = bool(eval_ok)
        else:
            checks["holdout_evaluated"] = False
            checks["meets_quality_threshold"] = False
            reasons.append(f"Unsupported problem type '{rec.problem_type}' for production eligibility.")
            eval_scope = "unsupported"

    checks["not_rejected"] = str(rec.approval_status or "") != "Rejected"
    if not checks["not_rejected"]:
        reasons.append("Model approval status is Rejected.")

    if require_approved:
        checks["explicitly_approved"] = str(rec.approval_status or "") == "Approved"
        if not checks["explicitly_approved"]:
            reasons.append("Model version requires explicit approval via POST /models/{id}/approve before Production promotion.")

    if verify_mlflow_alias:
        from .services.mlflow_service import _tracking_uri_reachable
        ok_mlf, reason_mlf = _tracking_uri_reachable(settings.mlflow_tracking_uri, timeout=1.0)
        if not ok_mlf:
            checks["mlflow_alias_matches"] = False
            reasons.append(f"MLflow tracking server unreachable ({reason_mlf}).")
        else:
            try:
                mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
                rm_mlf = MlflowClient(tracking_uri=settings.mlflow_tracking_uri).get_registered_model(rec.name)
                live_aliases = getattr(rm_mlf, "aliases", {}) or {}
                expected_ver = rec.version.lstrip("v")
                checks["mlflow_alias_matches"] = str(live_aliases.get("Production", "")) == expected_ver
                if not checks["mlflow_alias_matches"]:
                    reasons.append(f"Live MLflow 'Production' alias does not point to {rec.name} {rec.version}.")
            except Exception as exc:
                checks["mlflow_alias_matches"] = False
                reasons.append(f"Could not verify live MLflow alias: {exc}")

    return {
        "model_id": rec.id,
        "name": rec.name,
        "version": rec.version,
        "problem_type": rec.problem_type,
        "evaluation_scope": eval_scope,
        "eligible": all(checks.values()),
        "checks": checks,
        "reasons": reasons,
    }


@app.post(f"{settings.api_prefix}/models/{{model_id}}/approve")
def approve_model(model_id: str, req: PromoteModelRequest, db: Session = Depends(get_db)):
    """Explicit human approval decision separated from MLflow alias promotion."""
    rec = db.query(RegisteredModelEntry).filter(RegisteredModelEntry.id == model_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Registered model not found.")
    if req.alias not in ("Approved", "Rejected"):
        raise HTTPException(status_code=400, detail="Invalid approval decision. Must be 'Approved' or 'Rejected'.")
    decision = req.alias
    rec.approval_status = decision
    rec.approved_by = "workspace_operator"
    db.add(ApprovalRequest(
        id=f"apr_{uuid.uuid4().hex[:8]}",
        entity_type="registered_model",
        entity_id=rec.id,
        requested_action="model_approval",
        actor="workspace_operator",
        decision=decision,
        notes=req.notes,
    ))
    _audit(db, f"model_{decision.lower()}", "registered_model", rec.id, f"{rec.name} {rec.version}: {req.notes}")
    db.commit()
    return {"id": rec.id, "approval_status": rec.approval_status, "approved_by": rec.approved_by}


@app.get(f"{settings.api_prefix}/models/{{model_id}}/eligibility")
def get_model_eligibility(model_id: str, db: Session = Depends(get_db)):
    rec = db.query(RegisteredModelEntry).filter(RegisteredModelEntry.id == model_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Registered model not found.")
    return _check_production_eligibility(db, rec)


@app.post(f"{settings.api_prefix}/models/{{model_id}}/promote")
def promote_model(model_id: str, req: PromoteModelRequest, db: Session = Depends(get_db)):
    if req.alias not in ("Candidate", "Champion", "Production"):
        raise HTTPException(status_code=400, detail="Alias must be Candidate, Champion, or Production.")
    rec = db.query(RegisteredModelEntry).filter(RegisteredModelEntry.id == model_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Registered model not found.")
    if req.alias == "Production":
        elig = _check_production_eligibility(db, rec, require_approved=True)
        if not elig["eligible"]:
            raise HTTPException(
                status_code=409,
                detail=f"Model is not eligible for Production promotion: {'; '.join(elig['reasons'])}",
            )
    try:
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        MlflowClient(tracking_uri=settings.mlflow_tracking_uri).set_registered_model_alias(name=rec.name, alias=req.alias, version=rec.version.lstrip("v"))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"MLflow alias update failed: {exc}")
    _, sync_err = _reconcile_model_aliases(db, rec.name)
    if sync_err:
        raise HTTPException(status_code=502, detail=f"Alias updated in MLflow, but local registry reconciliation failed: {sync_err}")
    db.refresh(rec)
    db.add(ApprovalRequest(id=f"apr_{uuid.uuid4().hex[:8]}", entity_type="registered_model", entity_id=rec.id, requested_action=f"promote_to_{req.alias}", actor="workspace_operator", decision=rec.approval_status, notes=req.notes))
    _audit(db, "model_promoted", "registered_model", rec.id, f"{rec.name} {rec.version} -> {req.alias}")
    db.commit()
    return {
        "id": rec.id, "alias": rec.alias,
        "aliases": json.loads(getattr(rec, "aliases_json", "[]") or "[]"),
        "approval_status": rec.approval_status,
    }


@app.get(f"{settings.api_prefix}/deployments")
def list_deployments(db: Session = Depends(get_db)):
    out = []
    for d in db.query(DeploymentEntry).order_by(DeploymentEntry.created_at.desc()).all():
        logs = db.query(InferenceRequestLog).filter(InferenceRequestLog.deployment_id == d.id).all()
        # Differentiate request count (unique single or batch requests) from prediction row count
        seen_batches: set[str] = set()
        req_count = 0
        err_req_count = 0
        pred_count = 0
        lats: list[float] = []
        for l in logs:
            if getattr(l, "request_type", "single") == "batch" and getattr(l, "batch_id", ""):
                if l.batch_id in seen_batches:
                    pred_count += int(getattr(l, "prediction_count", 1) or 0) if l.success else 0
                    continue
                seen_batches.add(l.batch_id)
                req_count += 1
                if l.success:
                    pred_count += int(getattr(l, "prediction_count", 1) or 0)
                    bl = getattr(l, "batch_latency_ms", None)
                    lats.append(float(bl if bl is not None else l.latency_ms))
                else:
                    err_req_count += 1
            else:
                req_count += 1
                if l.success:
                    pred_count += int(getattr(l, "prediction_count", 1) or 0)
                    lats.append(float(l.latency_ms))
                else:
                    err_req_count += 1
        out.append({
            "id": d.id, "name": d.name, "registeredModelId": d.registered_model_id,
            "previousRegisteredModelId": getattr(d, "previous_registered_model_id", "") or "",
            "deploymentHistory": json.loads(getattr(d, "deployment_history_json", "[]") or "[]"),
            "modelName": d.model_name, "modelVersion": d.model_version,
            "environment": d.environment, "type": d.deployment_type,
            "servingScope": "local_subprocess", "servingMode": d.serving_mode,
            "modelUri": d.model_uri, "status": d.status, "lastError": d.last_error or "",
            "computeProfile": d.compute_profile, "endpointUrl": d.endpoint_url,
            "requestsCount": req_count, "predictionsCount": pred_count,
            "errorRate": round((err_req_count / req_count) * 100.0, 2) if req_count else 0.0,
            "p95LatencyMs": round(float(np.percentile(lats, 95)), 2) if lats else 0.0,
            "replicas": d.replicas, "rateLimitRpm": d.rate_limit_rpm,
            "timeoutSec": d.timeout_sec, "authMode": d.auth_mode,
            "inputSchema": json.loads(d.input_schema_json or "[]"),
            "inputSchemaMeta": json.loads(getattr(d, "input_schema_meta_json", "[]") or "[]"),
            "inputExample": json.loads(getattr(d, "input_example_json", "null") or "null"),
            "createdAt": d.created_at.strftime("%Y-%m-%d %H:%M UTC") if d.created_at else "",
        })
    return {"deployments": out}


def _activate_model(db, dep, rm, *, stop_previous: bool = True, update_history: bool = True):
    if dep.serving_mode != "mlflow_models_serve":
        raise HTTPException(409, "Legacy deployment is disabled; create a new deployment.")
    if not rm:
        raise HTTPException(404, "Registered version not found.")
    uri = f"models:/{rm.name}/{rm.version.lstrip('v')}"
    prev_rm_id = dep.registered_model_id if dep.registered_model_id and dep.registered_model_id != rm.id else ""
    try:
        srv = serving_manager.start_server(dep.id, uri, settings.mlflow_tracking_uri, stop_previous=stop_previous)
    except ValueError as exc:
        dep.last_error = str(exc)[:1000]
        if not serving_manager.check_health(dep.id)["running"]:
            dep.status = "Failed"
        db.commit()
        raise HTTPException(400, f"MLflow activation failed: {exc}") from exc
    except Exception as exc:
        dep.last_error = str(exc)[:1000]
        if not serving_manager.check_health(dep.id)["running"]:
            dep.status = "Failed"
        db.commit()
        raise HTTPException(502, f"MLflow activation failed: {exc}") from exc

    if update_history and prev_rm_id:
        dep.previous_registered_model_id = prev_rm_id
    history = json.loads(getattr(dep, "deployment_history_json", "[]") or "[]")
    if update_history and (not history or history[-1].get("registered_model_id") != rm.id):
        history.append({
            "registered_model_id": rm.id,
            "model_name": rm.name,
            "model_version": rm.version,
            "activated_at": datetime.utcnow().isoformat(),
            "pid_created_at": srv.get("pid_created_at"),
        })
    elif history:
        history[-1]["pid_created_at"] = srv.get("pid_created_at")
    else:
        history.append({
            "registered_model_id": rm.id,
            "model_name": rm.name,
            "model_version": rm.version,
            "activated_at": datetime.utcnow().isoformat(),
            "pid_created_at": srv.get("pid_created_at"),
        })
    dep.deployment_history_json = json.dumps(history[-20:])
    dep.registered_model_id, dep.model_name, dep.model_version = rm.id, rm.name, rm.version
    dep.problem_type = rm.problem_type
    dep.model_uri = uri
    dep.input_schema_json = json.dumps(srv["columns"])
    dep.input_schema_meta_json = json.dumps(srv.get("input_schema", []))
    dep.input_example_json = json.dumps(srv.get("sample_payload", None))
    dep.serving_port, dep.serving_pid, dep.serving_uri = srv["port"], srv["pid"], srv["serving_uri"]
    dep.last_health_check_at = datetime.utcnow()
    dep.status, dep.last_error = "Running", ""
    db.commit()
    return srv


@app.post(f"{settings.api_prefix}/deployments")
def create_deployment(req: CreateDeploymentRequest, db: Session = Depends(get_db)):
    rm = db.query(RegisteredModelEntry).filter(RegisteredModelEntry.id == req.registered_model_id).first()
    if not rm:
        raise HTTPException(status_code=404, detail="Registered model not found.")
    if str(req.environment or "").lower() == "production":
        elig = _check_production_eligibility(db, rm, require_approved=True, verify_mlflow_alias=True)
        if not elig["eligible"]:
            raise HTTPException(
                status_code=409,
                detail=f"Production deployment blocked: {'; '.join(elig['reasons'])}",
            )
        if rm.alias != "Production":
            raise HTTPException(
                status_code=409,
                detail="Production deployment requires a model version promoted to the 'Production' alias.",
            )
    model_uri = f"models:/{rm.name}/{rm.version.lstrip('v')}"
    # Validate MLflow PyFunc bundle before persisting a DeploymentEntry so invalid/legacy
    # models never leave behind stuck Failed cards.
    try:
        serving_manager.validate_model_uri(model_uri, settings.mlflow_tracking_uri)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Cannot deploy model: {exc}") from exc
    dep_id = f"dep_{uuid.uuid4().hex[:8]}"
    endpoint = f"{settings.public_base_url}{settings.api_prefix}/deployments/{dep_id}/predict"
    dep = DeploymentEntry(
        id=dep_id,
        name=req.name,
        registered_model_id=rm.id,
        model_name=rm.name,
        model_version=rm.version,
        environment=req.environment,
        deployment_type=req.deployment_type,
        serving_mode=req.serving_mode,
        status="Starting",
        compute_profile=req.compute_profile,
        endpoint_url=endpoint,
        model_uri=model_uri,
        artifact_path="",
        input_schema_json="[]",
        rate_limit_rpm=req.rate_limit_rpm,
        timeout_sec=req.timeout_sec,
    )
    db.add(dep)
    db.commit()

    with serving_manager.operation(dep_id):
        _activate_model(db, dep, rm)

    return {
        "id": dep.id,
        "status": dep.status,
        "serving_mode": dep.serving_mode,
        "serving_scope": "local_subprocess",
        "model_uri": dep.model_uri,
        "serving_uri": dep.serving_uri,
        "serving_port": dep.serving_port,
        "endpoint_url": endpoint,
        "input_schema": json.loads(dep.input_schema_json or "[]"),
        "input_schema_meta": json.loads(getattr(dep, "input_schema_meta_json", "[]") or "[]"),
        "input_example": json.loads(getattr(dep, "input_example_json", "null") or "null"),
    }


@app.get(f"{settings.api_prefix}/deployments/{{dep_id}}/health")
def check_deployment_health(dep_id: str, db: Session = Depends(get_db)):
    with serving_manager.operation(dep_id):
        dep = db.query(DeploymentEntry).filter(DeploymentEntry.id == dep_id).first()
        if not dep:
            raise HTTPException(status_code=404, detail="Deployment not found.")
        if dep.serving_mode == "mlflow_models_serve":
            h = serving_manager.check_health(dep_id)
            dep.status = h["status"]
            dep.last_health_check_at = datetime.utcnow()
            dep.last_error = h.get("reason", "")
            db.commit()
            return {"id": dep_id, "serving_mode": dep.serving_mode, "model_uri": dep.model_uri, **h}
        raise HTTPException(409, "Legacy deployment: redeploy a registered MLflow version.")


@app.post(f"{settings.api_prefix}/deployments/{{dep_id}}/status")
def update_deployment_status(dep_id: str, status: str, db: Session = Depends(get_db)):
    with serving_manager.operation(dep_id):
        dep = db.query(DeploymentEntry).filter(DeploymentEntry.id == dep_id).first()
        if not dep:
            raise HTTPException(status_code=404, detail="Deployment not found.")
        if status not in ("Running", "Stopped", "Restart"):
            raise HTTPException(400, "Status must be Running, Stopped, or Restart.")
        if status == "Stopped":
            dep.status = "Stopping"
            db.commit()
            serving_manager.stop_server(dep_id)
            dep.status = "Stopped"
            dep.serving_port = None
            dep.serving_pid = None
            dep.serving_uri = ""
            db.commit()
            return {"id": dep_id, "status": dep.status}

        if dep.status == "Running" and status == "Running" and serving_manager.check_health(dep_id)["running"]:
            return {"id": dep_id, "status": dep.status}
        if dep.status in ("Starting", "Stopping"):
            raise HTTPException(409, "Deployment transition already in progress")
        rm = db.get(RegisteredModelEntry, dep.registered_model_id)
        if str(dep.environment or "").lower() == "production" and rm:
            elig = _check_production_eligibility(db, rm, require_approved=True, verify_mlflow_alias=True)
            if not elig["eligible"]:
                raise HTTPException(409, f"Production restart blocked: {'; '.join(elig['reasons'])}")
        _activate_model(db, dep, rm)
        return {"id": dep_id, "status": dep.status, "serving_uri": dep.serving_uri, "serving_port": dep.serving_port}


@app.delete(f"{settings.api_prefix}/deployments/{{dep_id}}")
def delete_deployment(dep_id: str, db: Session = Depends(get_db)):
    with serving_manager.operation(dep_id):
        dep = db.query(DeploymentEntry).filter(DeploymentEntry.id == dep_id).first()
        if not dep:
            raise HTTPException(status_code=404, detail="Deployment not found.")
        serving_manager.stop_server(dep_id)
        db.query(MonitoringConfigEntry).filter(MonitoringConfigEntry.deployment_id == dep_id).delete(synchronize_session=False)
        dep_name = f"{dep.name} ({dep.model_name}:{dep.model_version})"
        db.delete(dep)
        _audit(db, "deployment_deleted", "deployment", dep_id, dep_name)
        db.commit()
        return {"deleted": dep_id, "name": dep.name}


@app.post(f"{settings.api_prefix}/deployments/{{dep_id}}/rollback")
def rollback_deployment(dep_id: str, req: RollbackDeploymentRequest, db: Session = Depends(get_db)):
    with serving_manager.operation(dep_id):
        dep = db.query(DeploymentEntry).filter(DeploymentEntry.id == dep_id).first()
        if not dep:
            raise HTTPException(status_code=404, detail="Deployment not found.")
        target_rm = db.query(RegisteredModelEntry).filter(RegisteredModelEntry.id == req.registered_model_id).first()
        prev_rm = db.get(RegisteredModelEntry, dep.registered_model_id)
        prev_version = f"{dep.model_name}:{dep.model_version}"
        if not target_rm:
            raise HTTPException(404, "Target registered model version not found.")
        if target_rm.name != dep.model_name:
            raise HTTPException(400, "Rollback requires a version of the same registered model.")
        if target_rm.id == dep.registered_model_id:
            raise HTTPException(400, "Target version is already active on this deployment.")

        is_prod = str(dep.environment or "").lower() == "production"
        if is_prod:
            # Target version does NOT need to already hold the Production alias prior to rollback!
            elig = _check_production_eligibility(db, target_rm, require_approved=True, verify_mlflow_alias=False)
            if not elig["eligible"]:
                raise HTTPException(409, f"Production rollback target ineligible: {'; '.join(elig['reasons'])}")

        # Keep handle to previous running server so we only stop it AFTER full rollback transition succeeds
        with serving_manager._lock:
            old_srv = serving_manager._servers.get(dep_id)

        # Capture the ACTUAL live Production alias before attempting rollback (never assume previous version)
        prev_alias_ver: str | None = None
        if is_prod:
            try:
                live_aliases = get_live_model_aliases(target_rm.name, settings.mlflow_tracking_uri)
                prev_alias_ver = live_aliases.get("Production")
            except Exception:
                prev_alias_ver = None

        target_uri = f"models:/{target_rm.name}/{target_rm.version.lstrip('v')}"
        replacement_started = False
        alias_changed = False
        try:
            # 1. Validate target PyFunc artifact
            serving_manager.validate_model_uri(target_uri, settings.mlflow_tracking_uri)
            # 2. Start target serving process + readiness & smoke check (without killing old server yet!)
            srv = serving_manager.start_server(dep.id, target_uri, settings.mlflow_tracking_uri, stop_previous=False)
            replacement_started = True
            # 3. Update Production alias in MLflow to verified target version
            if is_prod:
                mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
                MlflowClient(tracking_uri=settings.mlflow_tracking_uri).set_registered_model_alias(
                    name=target_rm.name, alias="Production", version=target_rm.version.lstrip("v")
                )
                alias_changed = True
                _, sync_err = _reconcile_model_aliases(db, target_rm.name)
                if sync_err:
                    raise RuntimeError(sync_err)

            # 4. Persist deployment metadata & history INSIDE rollback error handling!
            history = json.loads(getattr(dep, "deployment_history_json", "[]") or "[]")
            history.append({
                "registered_model_id": target_rm.id,
                "model_name": target_rm.name,
                "model_version": target_rm.version,
                "activated_at": datetime.utcnow().isoformat(),
                "action": "rollback",
                "pid_created_at": srv.get("pid_created_at"),
            })
            dep.previous_registered_model_id = prev_rm.id if prev_rm else ""
            dep.deployment_history_json = json.dumps(history[-20:])
            dep.registered_model_id = target_rm.id
            dep.model_name = target_rm.name
            dep.model_version = target_rm.version
            dep.problem_type = target_rm.problem_type
            dep.model_uri = target_uri
            dep.input_schema_json = json.dumps(srv["columns"])
            dep.input_schema_meta_json = json.dumps(srv.get("input_schema", []))
            dep.input_example_json = json.dumps(srv.get("sample_payload", None))
            dep.serving_port, dep.serving_pid, dep.serving_uri = srv["port"], srv["pid"], srv["serving_uri"]
            dep.last_health_check_at = datetime.utcnow()
            dep.status, dep.last_error = "Running", ""
            _audit(db, "deployment_rolled_back", "deployment", dep_id, f"{prev_version} -> {target_rm.name}:{target_rm.version}")
            db.commit()
        except Exception as exc:
            db.rollback()
            # Never terminate old_srv on failed rollback! Only tear down a newly started replacement server.
            failed_srv = None
            with serving_manager._lock:
                if replacement_started:
                    current_srv = serving_manager._servers.get(dep_id)
                    if current_srv is not None and current_srv is not old_srv:
                        failed_srv = serving_manager._servers.pop(dep_id, None)
                if old_srv is not None:
                    serving_manager._servers[dep_id] = old_srv
            if failed_srv is not None and failed_srv is not old_srv:
                serving_manager._terminate_server(failed_srv)
            if is_prod and alias_changed and prev_alias_ver:
                try:
                    MlflowClient(tracking_uri=settings.mlflow_tracking_uri).set_registered_model_alias(
                        name=target_rm.name, alias="Production", version=prev_alias_ver
                    )
                    _reconcile_model_aliases(db, target_rm.name)
                except Exception:
                    pass
            dep_err = db.get(DeploymentEntry, dep_id)
            if dep_err is not None:
                dep_err.last_error = f"Rollback failed and previous version preserved: {exc}"[:1000]
                db.commit()
            raise HTTPException(502, f"Rollback failed and previous version preserved: {exc}"[:1000]) from exc

        # 5. Stop previous serving process ONLY after successful readiness, alias sync, and committed DB metadata
        if old_srv is not None:
            serving_manager._terminate_server(old_srv)

        return {"id": dep_id, "previous": prev_version, "current": f"{dep.model_name}:{dep.model_version}", "status": dep.status, "model_uri": dep.model_uri}


@app.post(f"{settings.api_prefix}/deployments/{{dep_id}}/predict")
def predict_deployment(dep_id: str, req: PredictRequest, db: Session = Depends(get_db)):
    with serving_manager.operation(dep_id):
        dep = db.query(DeploymentEntry).filter(DeploymentEntry.id == dep_id).first()
        if not dep:
            raise HTTPException(status_code=404, detail="Deployment not found.")
        if dep.serving_mode != "mlflow_models_serve" or dep.status != "Running":
            raise HTTPException(status_code=503, detail=f"Deployment is '{dep.status}'.")

        req_id = f"inf_{uuid.uuid4().hex[:10]}"
        schema_cols = json.loads(dep.input_schema_json or "[]")
        missing = [c for c in schema_cols if c not in req.features]
        if len(json.dumps(req.features).encode()) > 131072:
            err = "Inference payload exceeds 128 KiB."
            db.add(InferenceRequestLog(id=req_id, deployment_id=dep_id, request_type="single", outcome="validation_error", registered_model_id=dep.registered_model_id, input_json="{}", prediction_value=None, latency_ms=0.0, prediction_count=0, success=0, error_message=err))
            db.commit()
            raise HTTPException(413, err)
        if set(req.features) - set(schema_cols):
            err = "Unexpected input feature(s). Check the deployed model signature."
            db.add(InferenceRequestLog(id=req_id, deployment_id=dep_id, request_type="single", outcome="validation_error", registered_model_id=dep.registered_model_id, input_json=json.dumps(req.features), prediction_value=None, latency_ms=0.0, prediction_count=0, success=0, error_message=err))
            db.commit()
            raise HTTPException(400, err)
        if missing:
            err = f"Missing required input feature(s): {', '.join(missing)}"
            db.add(InferenceRequestLog(id=req_id, deployment_id=dep_id, request_type="single", outcome="validation_error", registered_model_id=dep.registered_model_id, input_json=json.dumps(req.features), prediction_value=None, latency_ms=0.0, prediction_count=0, success=0, error_message=err))
            db.commit()
            raise HTTPException(status_code=400, detail=err)

        try:
            out = serving_manager.invoke(
                dep_id,
                req.features,
                timeout_sec=float(dep.timeout_sec or 30),
                rate_limit_rpm=int(dep.rate_limit_rpm or 120),
            )
            pval = float(out["prediction"]) if isinstance(out["prediction"], (int, float)) and not isinstance(out["prediction"], bool) else None
            db.add(InferenceRequestLog(
                id=req_id, deployment_id=dep_id, request_type="single", outcome="succeeded",
                registered_model_id=dep.registered_model_id, input_json=json.dumps(req.features),
                prediction_value=pval, prediction_json=json.dumps(out["prediction"]),
                latency_ms=out["latency_ms"], prediction_count=1, success=1,
            ))
            db.commit()
            return {"request_id": req_id, "deployment_id": dep_id, "serving_mode": "mlflow_models_serve", "serving_uri": out["serving_uri"], "model": f"{dep.model_name}:{dep.model_version}", "prediction": out["prediction"], "latency_ms": out["latency_ms"], "features_used": schema_cols}

        except PermissionError as exc:
            db.rollback()
            db.add(InferenceRequestLog(id=req_id, deployment_id=dep_id, request_type="single", outcome="rate_limited", registered_model_id=dep.registered_model_id, input_json=json.dumps(req.features), prediction_value=None, latency_ms=0.0, prediction_count=0, success=0, error_message=str(exc)))
            db.commit()
            raise HTTPException(status_code=429, detail=str(exc))
        except Exception as exc:
            db.rollback()
            outcome = (
                "timeout" if isinstance(exc, httpx.TimeoutException)
                else "validation_error" if isinstance(exc, ValueError)
                else "serving_error"
            )
            db.add(InferenceRequestLog(id=req_id, deployment_id=dep_id, request_type="single", outcome=outcome, registered_model_id=dep.registered_model_id, input_json=json.dumps(req.features), prediction_value=None, latency_ms=0.0, prediction_count=0, success=0, error_message=str(exc)))
            db.commit()
            if isinstance(exc, httpx.TimeoutException):
                raise HTTPException(504, str(exc) or "MLflow prediction timed out") from exc
            if isinstance(exc, ValueError):
                raise HTTPException(413 if "payload exceeds" in str(exc) else 400, str(exc)) from exc
            if not serving_manager.check_health(dep_id)["running"]:
                dep.status, dep.last_error = "Unhealthy", str(exc)
                db.commit()
                raise HTTPException(503, str(exc)) from exc
            raise HTTPException(502, str(exc)) from exc


@app.post(f"{settings.api_prefix}/deployments/{{dep_id}}/predict-batch")
def predict_deployment_batch(dep_id: str, req: BatchPredictRequest, db: Session = Depends(get_db)):
    with serving_manager.operation(dep_id):
        dep = db.query(DeploymentEntry).filter(DeploymentEntry.id == dep_id).first()
        if not dep:
            raise HTTPException(status_code=404, detail="Deployment not found.")
        if dep.serving_mode != "mlflow_models_serve" or dep.status != "Running":
            raise HTTPException(status_code=503, detail=f"Deployment is '{dep.status}'.")

        batch_id = f"bat_{uuid.uuid4().hex[:10]}"
        schema_cols = json.loads(dep.input_schema_json or "[]")
        schema_set = set(schema_cols)
        for idx, rec in enumerate(req.records):
            unexpected = sorted(set(rec) - schema_set)
            if unexpected:
                err = f"Row {idx} has unexpected feature(s): {', '.join(unexpected)}"
                db.add(InferenceRequestLog(id=f"inf_{uuid.uuid4().hex[:10]}", deployment_id=dep_id, batch_id=batch_id, request_type="batch", outcome="validation_error", registered_model_id=dep.registered_model_id, input_json="{}", prediction_value=None, latency_ms=0.0, batch_latency_ms=0.0, prediction_count=0, success=0, error_message=err))
                db.commit()
                raise HTTPException(400, err)
            missing = [c for c in schema_cols if c not in rec]
            if missing:
                err = f"Row {idx} missing required feature(s): {', '.join(missing)}"
                db.add(InferenceRequestLog(id=f"inf_{uuid.uuid4().hex[:10]}", deployment_id=dep_id, batch_id=batch_id, request_type="batch", outcome="validation_error", registered_model_id=dep.registered_model_id, input_json="{}", prediction_value=None, latency_ms=0.0, batch_latency_ms=0.0, prediction_count=0, success=0, error_message=err))
                db.commit()
                raise HTTPException(400, err)

        try:
            out = serving_manager.invoke_batch(
                dep_id,
                req.records,
                timeout_sec=max(30.0, float(dep.timeout_sec or 30)),
                rate_limit_rpm=int(dep.rate_limit_rpm or 120),
            )
            preds = out["predictions"]
            measured_batch_ms = float(out["latency_ms"])
            request_ids: list[str] = []
            for rec, pred in zip(req.records, preds):
                rid = f"inf_{uuid.uuid4().hex[:10]}"
                request_ids.append(rid)
                pval = float(pred) if isinstance(pred, (int, float)) and not isinstance(pred, bool) else None
                db.add(InferenceRequestLog(
                    id=rid,
                    deployment_id=dep_id,
                    batch_id=batch_id,
                    request_type="batch",
                    outcome="succeeded",
                    registered_model_id=dep.registered_model_id,
                    input_json=json.dumps(rec),
                    prediction_value=pval,
                    prediction_json=json.dumps(pred),
                    # Store actual measured batch request latency; never fabricate per-row latency
                    latency_ms=measured_batch_ms,
                    batch_latency_ms=measured_batch_ms,
                    prediction_count=1,
                    success=1,
                ))
            db.commit()
            return {
                "batch_id": batch_id,
                "deployment_id": dep_id,
                "model": f"{dep.model_name}:{dep.model_version}",
                "serving_mode": "mlflow_models_serve",
                "serving_scope": "local_subprocess",
                "count": len(preds),
                "latency_ms": measured_batch_ms,
                "batch_latency_ms": measured_batch_ms,
                "request_ids": request_ids,
                "predictions": preds,
            }
        except PermissionError as exc:
            db.rollback()
            db.add(InferenceRequestLog(id=f"inf_{uuid.uuid4().hex[:10]}", deployment_id=dep_id, batch_id=batch_id, request_type="batch", outcome="rate_limited", registered_model_id=dep.registered_model_id, input_json="{}", prediction_value=None, latency_ms=0.0, batch_latency_ms=0.0, prediction_count=0, success=0, error_message=str(exc)))
            db.commit()
            raise HTTPException(status_code=429, detail=str(exc))
        except ValueError as exc:
            db.rollback()
            db.add(InferenceRequestLog(id=f"inf_{uuid.uuid4().hex[:10]}", deployment_id=dep_id, batch_id=batch_id, request_type="batch", outcome="validation_error", registered_model_id=dep.registered_model_id, input_json="{}", prediction_value=None, latency_ms=0.0, batch_latency_ms=0.0, prediction_count=0, success=0, error_message=str(exc)))
            db.commit()
            raise HTTPException(413 if "payload exceeds" in str(exc) else 400, str(exc)) from exc
        except httpx.TimeoutException as exc:
            db.rollback()
            db.add(InferenceRequestLog(id=f"inf_{uuid.uuid4().hex[:10]}", deployment_id=dep_id, batch_id=batch_id, request_type="batch", outcome="timeout", registered_model_id=dep.registered_model_id, input_json="{}", prediction_value=None, latency_ms=0.0, batch_latency_ms=0.0, prediction_count=0, success=0, error_message=str(exc)))
            db.commit()
            raise HTTPException(504, str(exc) or "MLflow batch prediction timed out") from exc
        except Exception as exc:
            db.rollback()
            db.add(InferenceRequestLog(id=f"inf_{uuid.uuid4().hex[:10]}", deployment_id=dep_id, batch_id=batch_id, request_type="batch", outcome="serving_error", registered_model_id=dep.registered_model_id, input_json="{}", prediction_value=None, latency_ms=0.0, batch_latency_ms=0.0, prediction_count=0, success=0, error_message=str(exc)))
            db.commit()
            raise HTTPException(502, str(exc)) from exc


@app.post(f"{settings.api_prefix}/deployments/{{dep_id}}/feedback")
def record_inference_feedback(dep_id: str, req: InferenceFeedbackRequest, db: Session = Depends(get_db)):
    log_row = db.query(InferenceRequestLog).filter_by(id=req.request_id, deployment_id=dep_id).first()
    if not log_row:
        raise HTTPException(status_code=404, detail="Inference request ID not found for this deployment.")
    if not log_row.success:
        raise HTTPException(400, "Feedback requires a successful prediction.")
    model = db.get(RegisteredModelEntry, log_row.registered_model_id)
    if not model:
        raise HTTPException(409, "Prediction has no verified model version.")
    if model.problem_type == "classification":
        job = db.get(TrainingRunRecord, model.training_job_id)
        candidate = next(m for m in json.loads(job.payload_json)["models"] if m["runId"] == model.run_id)
        if req.actual_value not in candidate["classes"]:
            raise HTTPException(400, "Unknown class label for this model version.")
    elif isinstance(req.actual_value, str) or not np.isfinite(req.actual_value):
        raise HTTPException(400, "Regression feedback requires a finite number.")
    else:
        log_row.actual_value = float(req.actual_value)
    log_row.actual_json = json.dumps(req.actual_value)
    log_row.ground_truth_at = datetime.utcnow()
    db.commit()
    return {"status": "recorded", "request_id": req.request_id, "actual_value": req.actual_value}


def _get_or_create_monitoring_config(db: Session, deployment_id: str = "") -> MonitoringConfigEntry:
    """Returns a deployment-isolated monitoring configuration (never overwrites another deployment's thresholds)."""
    if deployment_id:
        cfg = (
            db.query(MonitoringConfigEntry)
            .filter(MonitoringConfigEntry.deployment_id == deployment_id)
            .first()
        )
        if not cfg:
            cfg = MonitoringConfigEntry(
                id=f"mon-{deployment_id}",
                deployment_id=deployment_id,
                psi_threshold=0.2,
                ks_alpha=0.05,
                frequency="Daily",
            )
            db.add(cfg)
            db.commit()
        return cfg
    cfg = db.query(MonitoringConfigEntry).filter(MonitoringConfigEntry.id == "mon-default").first()
    if not cfg:
        cfg = MonitoringConfigEntry(id="mon-default", deployment_id="", psi_threshold=0.2, ks_alpha=0.05, frequency="Daily")
        db.add(cfg)
        db.commit()
    return cfg


@app.get(f"{settings.api_prefix}/monitoring")
def get_monitoring(deployment_id: str = "", connection_id: str = "", table_name: str = "", db: Session = Depends(get_db)):
    if deployment_id and not db.get(DeploymentEntry, deployment_id):
        raise HTTPException(404, "Deployment not found.")
    cfg = _get_or_create_monitoring_config(db, deployment_id)
    lq = db.query(InferenceRequestLog)
    if deployment_id:
        lq = lq.filter(InferenceRequestLog.deployment_id == deployment_id)
    lifetime_logs = lq.all()
    lifetime_pred_count = sum(int(getattr(r, "prediction_count", 1) or 0) for r in lifetime_logs if r.success)
    lifetime_req_count = len({
        (f"batch:{r.batch_id}" if (getattr(r, "request_type", "single") == "batch" and getattr(r, "batch_id", "")) else r.id)
        for r in lifetime_logs
    })
    dep_ref = db.get(DeploymentEntry, deployment_id) if deployment_id else None
    if dep_ref:
        lq = lq.filter_by(registered_model_id=dep_ref.registered_model_id)
    version_logs_all = lq.all()
    version_pred_count = sum(int(getattr(r, "prediction_count", 1) or 0) for r in version_logs_all if r.success)
    version_req_count = len({
        (f"batch:{r.batch_id}" if (getattr(r, "request_type", "single") == "batch" and getattr(r, "batch_id", "")) else r.id)
        for r in version_logs_all
    })

    logs = lq.order_by(InferenceRequestLog.created_at.desc()).limit(500).all()
    tot_rows = len(logs)
    succ = sum(1 for l in logs if l.success)
    # Compute P95/P50/P99 strictly from unique measured request durations (never fabricated per-row batch latencies)
    seen_req_ids: set[str] = set()
    req_lats: list[float] = []
    req_succ = 0
    req_fail = 0
    outcome_counts: dict[str, int] = {}
    for l in logs:
        rkey = (f"batch:{l.batch_id}" if (getattr(l, "request_type", "single") == "batch" and getattr(l, "batch_id", "")) else l.id)
        if rkey in seen_req_ids:
            continue
        seen_req_ids.add(rkey)
        out_label = str(getattr(l, "outcome", "") or ("succeeded" if l.success else "failed"))
        outcome_counts[out_label] = outcome_counts.get(out_label, 0) + 1
        if l.success:
            req_succ += 1
            bl = getattr(l, "batch_latency_ms", None)
            req_lats.append(float(bl if (getattr(l, "request_type", "single") == "batch" and bl is not None) else l.latency_ms))
        else:
            req_fail += 1
    window_req_count = req_succ + req_fail

    # Resolve reference dataset using the registered model's EXACT owning training job
    ref_df = pd.DataFrame()
    features: list[str] = []
    mlflow_info: dict[str, Any] = {
        "connected": False,
        "experiment_id": "",
        "run_id": "",
        "model_name": "",
        "model_version": "",
        "run_url": "",
        "training_metrics": {},
        "artifacts": [],
        "execution_logs": [],
        "reference_scope": "unavailable",
    }
    reference_predictions = []
    rm = None
    job = None
    if dep_ref:
        rm = db.query(RegisteredModelEntry).filter(RegisteredModelEntry.id == dep_ref.registered_model_id).first()
        features = json.loads(dep_ref.input_schema_json or "[]")
        if rm:
            job = db.get(TrainingRunRecord, rm.training_job_id) if rm.training_job_id else None
            cand_ref = next(
                (m for m in json.loads(job.payload_json).get("models", []) if m.get("runId") == rm.run_id),
                None,
            ) if (job and job.payload_json) else None
            train_ref_file = (cand_ref or {}).get("trainReferencePath") or ""
            if train_ref_file and Path(train_ref_file).exists():
                try:
                    ref_df = pd.read_csv(train_ref_file, compression="gzip")
                    mlflow_info["reference_scope"] = "training_partition"
                    mlflow_info["snapshot_id"] = job.dataset_snapshot_id if job else ""
                    if job and job.dataset_snapshot_id:
                        snap_obj = db.get(DatasetSnapshot, job.dataset_snapshot_id)
                        mlflow_info["snapshot_sha256"] = snap_obj.fingerprint_sha256 if snap_obj else ""
                except Exception as exc:
                    mlflow_info["reference_error"] = str(exc)
            elif rm.run_id and settings.mlflow_tracking_uri:
                # Attempt to retrieve saved MLflow reference artifact when local file is unavailable
                try:
                    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
                    art_dl = mlflow.artifacts.download_artifacts(
                        artifact_uri=f"runs:/{rm.run_id}/reference/train_ref.csv.gz",
                        tracking_uri=settings.mlflow_tracking_uri,
                    )
                    if art_dl and Path(art_dl).exists():
                        ref_df = pd.read_csv(art_dl, compression="gzip")
                        mlflow_info["reference_scope"] = "mlflow_training_partition"
                except Exception:
                    pass
            if ref_df.empty and job and job.dataset_snapshot_id:
                try:
                    ref_df = _load_df_from_snapshot(db, job.dataset_snapshot_id)
                    mlflow_info["reference_scope"] = "full_snapshot_legacy"
                    mlflow_info["snapshot_id"] = job.dataset_snapshot_id
                    snap_obj = db.get(DatasetSnapshot, job.dataset_snapshot_id)
                    mlflow_info["snapshot_sha256"] = snap_obj.fingerprint_sha256 if snap_obj else ""
                except Exception as exc:
                    mlflow_info["reference_error"] = str(exc)
            elif ref_df.empty and job:
                mlflow_info["reference_warning"] = "No training-partition reference or MLflow reference artifact is available for this legacy model."
            mlflow_info.update({
                "experiment_id": str(rm.experiment_id or ""),
                "run_id": str(rm.run_id or ""),
                "model_name": str(rm.name or ""),
                "model_version": str(rm.version or ""),
                "run_url": f"{settings.mlflow_ui_url.rstrip('/')}/#/experiments/{rm.experiment_id}/runs/{rm.run_id}" if rm.experiment_id and rm.run_id else "",
                "execution_logs": json.loads(job.logs_json or "[]")[-25:] if job else [],
            })
            # Fetch live metrics & artifacts directly from MLflow tracking server
            try:
                mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
                client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
                run_data = client.get_run(rm.run_id)
                mlflow_info["connected"] = True
                mlflow_info["training_metrics"] = {k: round(float(v), 4) for k, v in run_data.data.metrics.items() if not k.startswith("system/")}
                mlflow_info["artifacts"] = [a.path for a in client.list_artifacts(rm.run_id)]
                if "reference_predictions.json" in mlflow_info["artifacts"]:
                    reference_predictions = mlflow.artifacts.load_dict(
                        f"runs:/{rm.run_id}/reference_predictions.json")["predictions"]
            except Exception as exc:
                mlflow_info["tracking_error"] = str(exc)
    elif connection_id and table_name:
        ref_df = _load_df_from_connection(db, connection_id, "main", table_name)
        features = list(ref_df.columns)
        mlflow_info["reference_scope"] = "connection_table"

    cur_df = pd.DataFrame([json.loads(l.input_json) for l in logs if l.success]) if succ else pd.DataFrame()
    active_problem_type = rm.problem_type if (dep_ref and rm) else "regression"
    prediction_drift = {"status": "insufficient_data", "reference_rows": len(reference_predictions), "current_rows": succ}
    if dep_ref and rm and active_problem_type in ("regression", "classification") and len(reference_predictions) >= 20 and succ >= 20:
        live = [json.loads(row.prediction_json) for row in logs if row.success]
        if active_problem_type == "classification":
            live = [str(item["label"]) for item in live]
            reference_predictions = [str(value) for value in reference_predictions]
        prediction_drift = compute_drift_report(
            pd.DataFrame({"prediction": reference_predictions}), pd.DataFrame({"prediction": live}),
            ["prediction"], cfg.psi_threshold, cfg.ks_alpha,
        )
    elif dep_ref and rm and active_problem_type not in ("regression", "classification"):
        prediction_drift = {"status": "see_category_monitoring", "problem_type": active_problem_type, "current_rows": succ}
    drift = compute_drift_report(ref_df, cur_df, features, cfg.psi_threshold, cfg.ks_alpha) if len(cur_df) > 0 and len(ref_df) > 0 else {
        "status": "insufficient_data", "message": "No live inference requests logged yet.", "reference_rows": int(len(ref_df)), "current_rows": 0, "features": [], "alerts": [], "distribution_preview": [], "distributions_by_feature": {},
    }
    # Category-specific live monitoring across ALL 6 ML categories
    baseline_cat_meta: dict[str, Any] = {}
    if dep_ref and rm:
        try:
            rm_metrics = json.loads(rm.metrics_json or "{}")
            if isinstance(rm_metrics, dict):
                baseline_cat_meta.update(rm_metrics)
        except Exception:
            pass
        if job:
            try:
                j_payload = json.loads(job.payload_json or "{}")
                for k in ("n_items", "n_users", "horizon", "n_lags"):
                    if k in j_payload:
                        baseline_cat_meta[k] = j_payload[k]
                cand_entry = next((m for m in j_payload.get("models", []) if m.get("runId") == rm.run_id), None)
                if cand_entry:
                    for k in ("clusters_found", "anomaly_rate_pct", "score_p95"):
                        if k in cand_entry and cand_entry[k] is not None:
                            baseline_cat_meta[k] = cand_entry[k]
            except Exception:
                pass
    cat_records = [
        {
            "input": json.loads(l.input_json or "{}"),
            "prediction": json.loads(l.prediction_json) if l.prediction_json else None,
            "actual": (json.loads(l.actual_json) if l.actual_json else l.actual_value),
        }
        for l in logs if l.success
    ]
    category_monitoring = compute_category_monitoring(active_problem_type, cat_records, baseline_cat_meta)
    if not deployment_id and not connection_id:
        drift.update(message="Select a deployment to compare live requests with its training data.", current_rows=succ)
    alerts_query = db.query(MonitoringAlertEntry)
    if deployment_id:
        alerts_query = alerts_query.filter_by(deployment_id=deployment_id)
    alerts = alerts_query.order_by(MonitoringAlertEntry.created_at.desc()).limit(30).all()
    recent_requests = [
        {
            "id": l.id,
            "deployment_id": l.deployment_id,
            "registered_model_id": l.registered_model_id,
            "input": json.loads(l.input_json or "{}"),
            "prediction": json.loads(l.prediction_json) if l.success and l.prediction_json else None,
            "latency_ms": round(float(l.latency_ms), 2),
            "success": bool(l.success),
            "error": l.error_message or "",
            "created_at": l.created_at.strftime("%Y-%m-%d %H:%M:%S UTC") if l.created_at else "",
        }
        for l in logs[:20]
    ]
    # Live performance monitoring ONLY when real ground-truth feedback exists (>= 5 rows)
    gt_rows = [l for l in logs if dep_ref and l.success and l.prediction_value is not None and l.actual_value is not None]
    if dep_ref and rm and rm.problem_type == "classification":
        gt_rows = [l for l in logs if l.success and l.actual_json is not None]
    if len(gt_rows) >= 5 and dep_ref and rm and rm.problem_type == "classification":
        from sklearn.metrics import accuracy_score, f1_score
        true = [json.loads(l.actual_json) for l in gt_rows]
        predicted = [json.loads(l.prediction_json)["label"] for l in gt_rows]
        perf_drift = {"status": "evaluated", "ground_truth_count": len(gt_rows),
                      "accuracy": float(accuracy_score(true, predicted)),
                      "f1_weighted": float(f1_score(true, predicted, average="weighted", zero_division=0))}
    elif len(gt_rows) >= 5:
        y_true = np.array([float(l.actual_value) for l in gt_rows])
        y_pred = np.array([float(l.prediction_value) for l in gt_rows])
        ss_res = float(np.sum((y_true - y_pred) ** 2))
        ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
        perf_drift: dict[str, Any] = {
            "status": "evaluated",
            "ground_truth_count": len(gt_rows),
            "r2": round(1.0 - (ss_res / ss_tot), 4) if ss_tot > 1e-12 else None,
            "rmse": round(float(np.sqrt(np.mean((y_true - y_pred) ** 2))), 4),
            "mae": round(float(np.mean(np.abs(y_true - y_pred))), 4),
        }
    else:
        perf_drift = {
            "status": "insufficient_ground_truth",
            "ground_truth_count": len(gt_rows),
            "message": "Record at least 5 ground-truth outcomes via POST /deployments/{id}/feedback to evaluate live performance.",
        }

    gt_count = len(gt_rows)
    gt_coverage = round((gt_count / succ) * 100.0, 2) if succ else None
    throughput_rpm = None
    if len(logs) >= 2 and logs[0].created_at and logs[-1].created_at:
        span_sec = max(1.0, (logs[0].created_at - logs[-1].created_at).total_seconds())
        throughput_rpm = round((len(logs) / span_sec) * 60.0, 2)

    return {
        "deployment_id": deployment_id,
        "problem_type": active_problem_type,
        "config": {
            "psi_threshold": cfg.psi_threshold, "ks_alpha": cfg.ks_alpha, "frequency": cfg.frequency,
            "last_status": cfg.last_status, "next_run_at": cfg.next_run_at, "last_run_at": cfg.last_run_at,
            "duration_ms": cfg.duration_ms, "last_error": cfg.last_error,
            "mlflow_sync_status": getattr(cfg, "mlflow_sync_status", "not_run") or "not_run",
            "mlflow_sync_error": getattr(cfg, "mlflow_sync_error", "") or "",
        },
        "metrics": {
            "prediction_volume": lifetime_pred_count,
            "current_version_predictions": version_pred_count,
            "current_version_requests": version_req_count,
            "lifetime_predictions": lifetime_pred_count,
            "lifetime_requests": lifetime_req_count,
            "window_predictions": succ,
            "window_requests": window_req_count,
            "window_records": tot_rows,
            "window_limit": 500,
            "outcome_counts": outcome_counts,
            "success_rate": round((req_succ / window_req_count) * 100.0, 2) if window_req_count else None,
            "error_rate": round((req_fail / window_req_count) * 100.0, 2) if window_req_count else None,
            "throughput_rpm": throughput_rpm,
            "ground_truth_count": gt_count,
            "ground_truth_coverage_pct": gt_coverage,
            "p50_latency_ms": round(float(np.percentile(req_lats, 50)), 2) if req_lats else None,
            "p95_latency_ms": round(float(np.percentile(req_lats, 95)), 2) if req_lats else None,
            "p99_latency_ms": round(float(np.percentile(req_lats, 99)), 2) if req_lats else None,
            "max_psi": max((f["psi"] for f in drift["features"]), default=None),
        },
        "performance_drift": perf_drift,
        "prediction_drift": prediction_drift,
        "category_monitoring": category_monitoring,
        "mlflow": mlflow_info,
        "recent_requests": recent_requests,
        "drift": drift,
        "alerts": [{"id": a.id, "severity": a.severity, "metric": a.metric, "feature": a.feature, "message": a.message, "status": a.status, "detectedAt": a.created_at.strftime("%Y-%m-%d %H:%M UTC") if a.created_at else ""} for a in alerts],
    }


@app.post(f"{settings.api_prefix}/monitoring/config")
def save_monitoring_config(req: MonitoringConfigRequest, db: Session = Depends(get_db)):
    if req.deployment_id and not db.get(DeploymentEntry, req.deployment_id):
        raise HTTPException(404, "Deployment not found.")
    cfg = _get_or_create_monitoring_config(db, req.deployment_id or "")
    cfg.psi_threshold = req.psi_threshold
    cfg.ks_alpha = req.ks_alpha
    cfg.frequency = req.frequency
    cfg.deployment_id = req.deployment_id or ""
    cfg.next_run_at = datetime.utcnow() + _INTERVALS[req.frequency] if req.frequency in _INTERVALS else None
    cfg.updated_at = datetime.utcnow()
    db.commit()
    return {
        "status": "saved",
        "deployment_id": cfg.deployment_id,
        "next_run_at": cfg.next_run_at,
        "psi_threshold": cfg.psi_threshold,
        "ks_alpha": cfg.ks_alpha,
        "frequency": cfg.frequency,
    }


def _sync_monitoring_to_mlflow(deployment_id: str, payload: dict[str, Any]) -> tuple[str, str]:
    """Logs a persisted monitoring payload to a dedicated MLflow monitoring run."""
    mlflow_info = payload.get("mlflow") or {}
    source_run_id = mlflow_info.get("run_id") or ""
    model_name = mlflow_info.get("model_name") or deployment_id
    if not (source_run_id or model_name):
        return "", ""
    try:
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        mon_exp = mlflow.set_experiment(f"{settings.mlflow_experiment_prefix}_monitoring_{model_name}")
        with mlflow.start_run(
            log_system_metrics=False,
            experiment_id=mon_exp.experiment_id,
            run_name=f"mon_{deployment_id}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}",
        ) as mrun:
            monitoring_run_id = mrun.info.run_id
            mlflow.log_dict(payload.get("prediction_drift") or {}, "prediction_drift.json")
            if payload.get("category_monitoring"):
                mlflow.log_dict(payload["category_monitoring"], "category_monitoring.json")
                for mk, mv in (payload["category_monitoring"].get("metrics") or {}).items():
                    if isinstance(mv, (int, float)) and not isinstance(mv, bool) and np.isfinite(float(mv)):
                        mlflow.log_metric(f"cat_{mk}", float(mv))
            mlflow.set_tags({
                "provai.run_type": "monitoring",
                "deployment_id": deployment_id,
                "model_name": str(model_name),
                "model_version": str(mlflow_info.get("model_version") or ""),
                "source_training_run_id": str(source_run_id),
                "dataset.snapshot_id": str(mlflow_info.get("snapshot_id", "")),
                "dataset.snapshot_sha256": str(mlflow_info.get("snapshot_sha256", "")),
            })
            metrics_obj = payload.get("metrics") or {}
            mlflow.log_metrics({
                "lifetime_predictions": float(metrics_obj.get("lifetime_predictions") or 0),
                "window_predictions": float(metrics_obj.get("window_predictions") or 0),
                "alerts_created": float(payload.get("alerts_created") or 0),
            })
            if metrics_obj.get("p95_latency_ms") is not None:
                mlflow.log_metric("p95_latency_ms", float(metrics_obj["p95_latency_ms"]))
            if metrics_obj.get("max_psi") is not None:
                mlflow.log_metric("max_psi", float(metrics_obj["max_psi"]))
            perf = payload.get("performance_drift") or {}
            if perf.get("status") == "evaluated":
                for k in ("r2", "rmse", "mae", "accuracy", "f1_weighted"):
                    val = perf.get(k)
                    if val is not None:
                        mlflow.log_metric(f"live_{k}", float(val))
            drift = payload.get("drift") or {}
            log_file = ARTIFACTS_DIR / f"monitoring_{monitoring_run_id[:8]}.log"
            log_lines = [
                f"[{datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')}] Drift check status={drift.get('status')}",
                f"Lifetime={metrics_obj.get('lifetime_predictions')} Window={metrics_obj.get('window_predictions')} P95={metrics_obj.get('p95_latency_ms')}ms MaxPSI={metrics_obj.get('max_psi')} Alerts={payload.get('alerts_created', 0)}",
                f"Performance drift={perf.get('status')}",
            ]
            for f in drift.get("features", []):
                log_lines.append(f"  - {f['feature']} ({f['type']}): PSI={f['psi']} KS={f['ks']} JS={f['js']} Status={f['status']}")
            log_file.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
            mlflow.log_artifact(str(log_file), artifact_path="logs")
        return monitoring_run_id, ""
    except Exception as exc:
        return "", str(exc)


@app.post(f"{settings.api_prefix}/monitoring/run")
def run_monitoring_check(deployment_id: str = "", db: Session = Depends(get_db)):
    if not deployment_id:
        checks = [run_monitoring_check(dep.id, db) for dep in db.query(DeploymentEntry).all()]
        overall = "completed" if all(c["status"] != "computed_pending_mlflow_sync" for c in checks) else "computed_pending_mlflow_sync"
        return {
            "status": overall,
            "new_alerts": sum(check["new_alerts"] for check in checks),
            "monitoring_run_ids": [check["monitoring_run_id"] for check in checks if check.get("monitoring_run_id")],
        }

    cfg = _get_or_create_monitoring_config(db, deployment_id)

    # Retry pending MLflow synchronization without recomputing or duplicating alerts
    if getattr(cfg, "last_status", "") == "computed_pending_mlflow_sync" and getattr(cfg, "pending_monitoring_payload_json", "{}") not in ("", "{}"):
        pending_payload = json.loads(cfg.pending_monitoring_payload_json)
        mon_run_id, sync_err = _sync_monitoring_to_mlflow(deployment_id, pending_payload)
        if not sync_err:
            cfg.last_status = "completed"
            cfg.mlflow_sync_status = "synced"
            cfg.mlflow_sync_error = ""
            cfg.pending_monitoring_payload_json = "{}"
            cfg.last_run_at = datetime.utcnow()
            db.commit()
            return {
                "monitoring_run_id": mon_run_id,
                "status": "completed",
                "mlflow_sync_status": "synced",
                "new_alerts": 0,
                "retried_sync_only": True,
                "drift": pending_payload.get("drift"),
            }
        cfg.mlflow_sync_status = "failed"
        cfg.mlflow_sync_error = sync_err
        db.commit()
        return {
            "monitoring_run_id": "",
            "status": "computed_pending_mlflow_sync",
            "mlflow_sync_status": "failed",
            "mlflow_sync_error": sync_err,
            "new_alerts": 0,
            "retried_sync_only": True,
            "drift": pending_payload.get("drift"),
        }

    cfg.last_status = "running"
    cfg.last_error = ""
    db.commit()
    try:
        res = get_monitoring(deployment_id=deployment_id, db=db)
        created = 0
        all_alerts = [*res["drift"].get("alerts", []), *(res.get("category_monitoring") or {}).get("alerts", [])]
        for a in all_alerts:
            if db.query(MonitoringAlertEntry).filter_by(deployment_id=deployment_id, metric=a["metric"],
                                                        feature=a.get("feature", ""), status="Open").first():
                continue
            db.add(MonitoringAlertEntry(
                id=f"alt_{uuid.uuid4().hex[:8]}", deployment_id=deployment_id,
                severity=a["severity"], metric=a["metric"], feature=a.get("feature", ""),
                value=a.get("value", 0.0), threshold=a.get("threshold", 0.0),
                message=a["message"], status="Open",
            ))
            created += 1

        sync_payload = {
            "mlflow": res.get("mlflow"),
            "metrics": res.get("metrics"),
            "prediction_drift": res.get("prediction_drift"),
            "category_monitoring": res.get("category_monitoring"),
            "performance_drift": res.get("performance_drift"),
            "drift": res.get("drift"),
            "alerts_created": created,
        }
        # Persist alerts + computed state BEFORE attempting MLflow sync
        cfg.last_status = "computed_pending_mlflow_sync"
        cfg.pending_monitoring_payload_json = json.dumps(sync_payload, default=str)
        cfg.last_run_at = datetime.utcnow()
        db.commit()
    except Exception as exc:
        db.rollback()
        cfg = _get_or_create_monitoring_config(db, deployment_id)
        cfg.last_status = "failed"
        cfg.last_error = str(exc)[:1500]
        db.commit()
        raise HTTPException(status_code=500, detail=f"Monitoring check failed: {exc}") from exc

    monitoring_run_id, sync_err = _sync_monitoring_to_mlflow(deployment_id, sync_payload)
    cfg = _get_or_create_monitoring_config(db, deployment_id)
    if sync_err:
        cfg.last_status = "computed_pending_mlflow_sync"
        cfg.mlflow_sync_status = "failed"
        cfg.mlflow_sync_error = sync_err
        db.commit()
        return {
            "monitoring_run_id": "",
            "status": "computed_pending_mlflow_sync",
            "mlflow_sync_status": "failed",
            "mlflow_sync_error": sync_err,
            "new_alerts": created,
            "drift": res["drift"],
        }
    cfg.last_status = "completed"
    cfg.mlflow_sync_status = "synced"
    cfg.mlflow_sync_error = ""
    cfg.pending_monitoring_payload_json = "{}"
    db.commit()
    return {
        "monitoring_run_id": monitoring_run_id,
        "status": "completed",
        "mlflow_sync_status": "synced",
        "new_alerts": created,
        "drift": res["drift"],
    }


@app.post(f"{settings.api_prefix}/monitoring/alerts/{{alert_id}}/resolve")
def resolve_alert(alert_id: str, db: Session = Depends(get_db)):
    row = db.query(MonitoringAlertEntry).filter(MonitoringAlertEntry.id == alert_id).first()
    if not row:
        raise HTTPException(status_code=404, detail="Monitoring alert not found.")
    row.status = "Resolved"
    _audit(db, "monitoring_alert_resolved", "monitoring_alert", alert_id, f"{row.metric} {row.feature}")
    db.commit()
    return {"id": alert_id, "status": "Resolved"}


@app.post(f"{settings.api_prefix}/monitoring/alerts/{{alert_id}}/ack")
def ack_alert(alert_id: str, db: Session = Depends(get_db)):
    a = db.query(MonitoringAlertEntry).filter(MonitoringAlertEntry.id == alert_id).first()
    if not a:
        raise HTTPException(status_code=404, detail="Alert not found.")
    a.status = "Acknowledged"
    db.commit()
    return {"id": alert_id, "status": "Acknowledged"}


# ---------- Context-Aware Tool Execution (honestly labelled deterministic_analysis) ----------

@app.get(f"{settings.api_prefix}/mcp/tools")
def list_mcp_tools():
    from .services.mcp_client import check_mcp_server_health
    llm_st = get_llm_status()
    mcp_st = check_mcp_server_health()
    return {
        "llm": llm_st,
        "mcp_server": mcp_st,
        "tools": [
            {"name": "resolve_training_goal", "module": "model_configuration", "mode": "deterministic", "requires_job": False, "description": "Resolve a prediction request to a dataset column."},
            {"name": "analyze_dataset_metadata", "module": "data_profiling", "mode": "deterministic", "requires_job": False, "description": "Profile rows, missingness, duplicates, skewness, and transparent quality score."},
            {"name": "detect_data_leakage", "module": "correlation_analysis", "mode": "deterministic", "requires_job": False, "description": "Compute associations, high-correlation pairs, VIF scores, and leakage risks."},
            {"name": "recommend_preprocessing_and_algorithms", "module": "preprocessing", "mode": "deterministic", "requires_job": False, "description": "Generate deterministic preprocessing and algorithm recommendations."},
            {"name": "recommend_validation_strategy", "module": "training_configuration", "mode": "deterministic", "requires_job": False, "description": "Recommend CV strategy, folds, and split ratios from actual dataset properties."},
            {"name": "auto_select_training_parameters", "module": "training_configuration", "mode": "deterministic", "requires_job": False, "description": "Automatically select algorithms, batching, split, CV, regularization, Optuna & timeout."},
            {"name": "diagnose_overfitting", "module": "model_diagnostics", "mode": "deterministic", "requires_job": True, "description": "Diagnose overfitting/underfitting strictly for the selected training job."},
            {"name": "compare_models_and_select_champion", "module": "model_evaluation", "mode": "deterministic", "requires_job": True, "description": "Rank candidates using balanced priority (R² minus generalization gap penalty)."},
            {"name": "recommend_regularization_plan", "module": "model_improvement", "mode": "deterministic", "requires_job": True, "description": "Propose L2, max_depth, and min_samples_leaf settings from measured gap."},
            {"name": "check_deployment_readiness", "module": "deployment", "mode": "deterministic", "requires_job": False, "description": "Evaluate production eligibility gates (lineage, finalized champion, holdout threshold, explicit approval)."},
            {"name": "analyze_model_drift", "module": "monitoring", "mode": "deterministic", "requires_job": False, "description": "Summarize real data/prediction drift and alerts for a specific deployment_id."},
            {"name": "llm_explain_and_advise", "module": "ai_copilot", "mode": llm_st["provider"] if llm_st["configured"] else "unconfigured", "requires_job": False, "description": f"Live AI advisor via {llm_st['provider']}:{llm_st['model']} (metadata & metrics only)." if llm_st["configured"] else "Configure API_KEY in .env to enable live LLM advice."},
        ],
    }


@app.get(f"{settings.api_prefix}/mcp/traces")
def get_mcp_traces(db: Session = Depends(get_db)):
    logs = db.query(McpExecutionLog).order_by(McpExecutionLog.created_at.desc()).limit(50).all()
    return {"traces": [{"id": l.id, "executionId": l.id, "timestamp": l.created_at.strftime("%H:%M:%S") if l.created_at else "", "toolName": l.tool_name, "module": l.module, "executionMode": l.execution_mode, "status": l.status, "latencyMs": l.latency_ms, "summary": l.summary} for l in logs]}


@app.post(f"{settings.api_prefix}/mcp/invoke")
def invoke_mcp_tool(req: McpInvokeRequest, db: Session = Depends(get_db)):
    t0 = time.perf_counter()
    args = req.arguments
    exec_mode = "deterministic_service"
    # Validate required job/context identifiers BEFORE remote MCP transport (no latest-run fallback!)
    if req.tool_name in ("diagnose_overfitting", "diagnose_model_health", "compare_models_and_select_champion", "recommend_regularization_plan"):
        if not args.get("training_job_id"):
            raise HTTPException(status_code=400, detail="training_job_id is required (no globally latest run fallback).")

    # Attempt real local MCP Streamable HTTP transport first for ALL 11 official MCP tools
    _mcp_tool_map = {
        "analyze_dataset_metadata": "analyze_dataset_metadata",
        "detect_data_leakage": "analyze_correlation_and_leakage",
        "analyze_correlation_and_leakage": "analyze_correlation_and_leakage",
        "recommend_preprocessing_and_algorithms": "recommend_preprocessing_and_algorithms",
        "recommend_validation_strategy": "recommend_validation_strategy",
        "auto_select_training_parameters": "auto_select_training_parameters",
        "diagnose_overfitting": "diagnose_model_health",
        "diagnose_model_health": "diagnose_model_health",
        "compare_models_and_select_champion": "compare_models_and_select_champion",
        "recommend_regularization_plan": "recommend_regularization_plan",
        "llm_explain_and_advise": "llm_explain_and_advise",
        "check_deployment_readiness": "check_deployment_readiness",
        "analyze_model_drift": "analyze_model_drift",
    }
    remote_name = _mcp_tool_map.get(req.tool_name)
    mcp_transport_note = ""
    if remote_name:
        from .services.mcp_client import invoke_mcp_tool_remote
        ok_mcp, remote_data, mcp_err = invoke_mcp_tool_remote(remote_name, args)
        if ok_mcp and remote_data is not None:
            if isinstance(remote_data, dict) and (remote_data.get("isError") or remote_data.get("error")):
                raise HTTPException(status_code=400, detail=str(remote_data.get("error") or remote_data))
            lat = max(1, round((time.perf_counter() - t0) * 1000))
            exec_id = f"mcp_{uuid.uuid4().hex[:8]}"
            summary = f"MCP transport invoked {remote_name} ({lat} ms)"
            db.add(McpExecutionLog(id=exec_id, tool_name=req.tool_name, module="mcp_transport", execution_mode="mcp_transport", status="completed", latency_ms=lat, arguments_json=json.dumps(args), summary=summary))
            db.commit()
            return {"summary": summary, "execution_id": exec_id, "execution_mode": "mcp_transport", "tool_name": req.tool_name, "mcp_tool": remote_name, "latency_ms": lat, "result": remote_data}
        # Do NOT silently fall back when real MCP server returned an actual tool validation error!
        if mcp_err and ("MCP tool error:" in mcp_err or "ValidationError" in mcp_err or "ValueError" in mcp_err):
            raise HTTPException(status_code=400, detail=mcp_err)
        mcp_transport_note = mcp_err
    try:
        if req.tool_name == "check_deployment_readiness":
            model_id = args.get("registered_model_id") or args.get("model_id")
            if not model_id:
                raise HTTPException(status_code=400, detail="registered_model_id is required.")
            rec = db.query(RegisteredModelEntry).filter(RegisteredModelEntry.id == model_id).first()
            if not rec:
                raise HTTPException(status_code=404, detail="Registered model not found.")
            elig = _check_production_eligibility(db, rec, require_approved=True)
            result = elig
            module = "deployment"
            summary = f"{rec.name} {rec.version} production eligible={elig['eligible']}"
        elif req.tool_name == "analyze_model_drift":
            dep_id = args.get("deployment_id")
            if not dep_id:
                raise HTTPException(status_code=400, detail="deployment_id is required.")
            mon = get_monitoring(deployment_id=dep_id, db=db)
            drifted = [f["feature"] for f in mon["drift"].get("features", []) if f.get("status") == "Drift Detected"]
            result = {
                "deployment_id": dep_id,
                "reference_scope": mon["mlflow"].get("reference_scope", ""),
                "drift_status": mon["drift"].get("status"),
                "drifted_features": drifted,
                "max_psi": mon["metrics"].get("max_psi"),
                "open_alerts": sum(1 for a in mon["alerts"] if a.get("status") == "Open"),
                "retraining_recommended": bool(drifted),
            }
            module = "monitoring"
            summary = f"Deployment {dep_id}: drift={result['drift_status']}, drifted={len(drifted)}, open_alerts={result['open_alerts']}"
        elif req.tool_name == "resolve_training_goal":
            columns = args.get("selected_columns") or []
            goal = str(args.get("goal", "")).strip()
            if not goal or not columns:
                raise HTTPException(400, "Select a dataset and describe the outcome to predict.")
            def normalize(value):
                return " " + re.sub(r"[\W_]+", " ", value.casefold()).strip() + " "
            matches = [c for c in columns if normalize(c) in normalize(goal)]
            if not matches:
                matches = [c for c in columns if any(len(w) >= 4 and normalize(c).strip().startswith(w)
                                                     for w in normalize(goal).split())]
            if len(matches) != 1 and get_llm_status()["configured"]:
                try:
                    advice = ask_llm_with_context(
                        "Return only the exact target column for this prediction request, or UNKNOWN if ambiguous: " + goal,
                        {"columns": columns})
                    answer = advice["answer"].strip().strip("~'\" ")
                    matches = [c for c in columns if c.casefold() == answer.casefold()]
                    exec_mode = advice["model"]
                except Exception:
                    matches = []
            if len(matches) != 1:
                raise HTTPException(400, "Which column should I predict? Choose one of: " + ", ".join(columns))
            result = {"target": matches[0]}
            module = "model_configuration"
            summary = "Prediction target: " + matches[0]
        elif req.tool_name in ("analyze_dataset_metadata", "detect_data_leakage", "recommend_preprocessing_and_algorithms", "recommend_validation_strategy"):
            from ml_engine.recommendations import recommend_validation_strategy_logic
            conn_id = args.get("connection_id")
            tbl = args.get("table_name")
            target = args.get("target_column") or ""
            snap_id = args.get("snapshot_id") or None
            sel_cols = args.get("selected_columns") or None
            excl_cols = args.get("excluded_columns") or []
            if not conn_id or not tbl:
                raise HTTPException(status_code=400, detail="connection_id and table_name are required.")
            if req.tool_name in ("analyze_dataset_metadata", "detect_data_leakage") and not target and args.get("ml_category") not in ("clustering", "anomaly_detection", "recommendation", "association_rules"):
                raise HTTPException(status_code=400, detail="target_column is required.")
            if snap_id:
                df = _load_df_from_snapshot(db, snap_id)
                if sel_cols:
                    keep = [c for c in sel_cols if c in df.columns]
                    if keep:
                        df = df[keep]
            else:
                df = _load_df_from_connection(db, conn_id, args.get("schema_name", "main"), tbl, sel_cols)
            report = profile_dataframe(df, target_column=target, corr_method=args.get("corr_method", "pearson"), excluded_columns=excl_cols)
            if req.tool_name == "analyze_dataset_metadata":
                _audit(db, "profile_completed", "dataset", conn_id, json.dumps({"table": tbl, "target": target, "snapshot_id": snap_id, "report": report}, default=str))
                result = {"rows": report["rows"], "columns": report["columns"], "duplicates": report["duplicates"], "missing_cells": report["missing_cells"], "quality_score": report["quality_score"], "snapshot_id": snap_id or ""}
                module = "model_configuration"
                summary = f"Profiled {tbl} ({report['rows']}x{report['columns']}) · Quality {report['quality_score']['total']}/100"
            elif req.tool_name == "detect_data_leakage":
                result = {"leakage_findings": report["leakage_findings"], "target_associations": report["target_associations"], "high_correlation_pairs": report["high_correlation_pairs"], "vif_scores": report["vif_scores"], "snapshot_id": snap_id or ""}
                module = "correlation_analysis"
                summary = f"{tbl}.{target}: {len(report['leakage_findings'])} leakage findings, {len(report['high_correlation_pairs'])} high-corr pairs"
            elif req.tool_name == "recommend_validation_strategy":
                result = recommend_validation_strategy_logic(df, target_column=target, time_column=args.get("time_column") or None, snapshot_id=snap_id)
                module = "training_configuration"
                summary = f"Recommended {result['recommended_strategy']} ({result['recommended_cv_folds']}-fold) for {tbl} ({result['rows']} rows)"
            else:
                from ml_engine.recommendations import auto_select_params_for_dataset, recommend_preprocessing_config_logic
                auto_res = auto_select_params_for_dataset(
                    df, connection_id=conn_id, table_name=tbl,
                    target_column=target, ml_category=args.get("ml_category") or None,
                    time_column=args.get("time_column") or None,
                    user_column=args.get("user_column") or None,
                    item_column=args.get("item_column") or None,
                )
                prep_config = recommend_preprocessing_config_logic(
                    report,
                    ml_category=auto_res["ml_category"],
                    target_column=target,
                    selected_algorithms=args.get("selected_algorithms") or auto_res["parameters"]["algorithms"],
                    protected_columns=[c for c in (target, args.get("time_column"), args.get("group_column"), args.get("user_column"), args.get("item_column")) if c],
                )
                result = {
                    "source": "deterministic_rule",
                    "context": {"connection_id": conn_id, "table_name": tbl, "target_column": target, "snapshot_id": snap_id or "", "selected_columns": list(df.columns), "ml_category": auto_res["ml_category"]},
                    "recommended_algorithms": auto_res["parameters"]["algorithms"],
                    "preprocessing_config": prep_config,
                    "recommendations": generate_rule_recommendations(profile_report=report),
                }
                module = "preprocessing"
                summary = f"Generated structured preprocessing config and {len(result['recommendations'])} recommendation(s) for {tbl}"
        elif req.tool_name == "auto_select_training_parameters":
            from ml_engine.recommendations import auto_select_params_for_dataset
            conn_id, tbl = args.get("connection_id"), args.get("table_name")
            target = args.get("target_column") or ""
            ml_cat = args.get("ml_category") or None
            snap_id = args.get("snapshot_id") or None
            sel_cols = args.get("selected_columns") or None
            excl_cols = args.get("excluded_columns") or []
            if not conn_id or not tbl:
                raise HTTPException(status_code=400, detail="connection_id and table_name are required.")
            if snap_id:
                df = _load_df_from_snapshot(db, snap_id)
                if sel_cols:
                    keep = [c for c in sel_cols if c in df.columns]
                    if keep:
                        df = df[keep]
            else:
                df = _load_df_from_connection(db, conn_id, args.get("schema_name", "main"), tbl, sel_cols)
            if excl_cols:
                keep = [c for c in df.columns if c not in set(excl_cols) or c == target]
                if keep:
                    df = df[keep]
            if target and target in df and df[target].nunique() < 2 and ml_cat not in ("clustering", "anomaly_detection", "recommendation"):
                raise HTTPException(400, "Choose a target with at least two distinct values.")
            prior_gap = None
            if args.get("training_job_id"):
                prev = db.query(TrainingRunRecord).filter(TrainingRunRecord.id == args["training_job_id"]).first()
                if prev and prev.generalization_gap is not None:
                    prior_gap = float(prev.generalization_gap)
            result = auto_select_params_for_dataset(
                df,
                connection_id=conn_id,
                table_name=tbl,
                target_column=target,
                ml_category=ml_cat,
                time_column=args.get("time_column") or None,
                user_column=args.get("user_column") or None,
                item_column=args.get("item_column") or None,
                prior_generalization_gap=prior_gap,
            )
            module = "training_configuration"
            summary = f"Auto-selected {result['ml_category']} parameters for {tbl}: {', '.join(result['parameters']['algorithms'])}"
        elif req.tool_name in ("diagnose_overfitting", "diagnose_model_health", "compare_models_and_select_champion", "recommend_regularization_plan"):
            from ml_engine.recommendations import (
                compare_models_and_select_champion_logic,
                diagnose_model_health_logic,
                recommend_regularization_plan_logic,
            )
            job_id = args.get("training_job_id")
            if not job_id:
                raise HTTPException(status_code=400, detail="training_job_id is required (no globally latest run fallback).")
            job = db.query(TrainingRunRecord).filter(TrainingRunRecord.id == job_id).first()
            if not job:
                raise HTTPException(status_code=404, detail=f"Training job '{job_id}' not found.")
            models = json.loads(job.payload_json).get("models", [])
            ptype = str(job.problem_type or "regression")
            if req.tool_name in ("diagnose_overfitting", "diagnose_model_health"):
                result = diagnose_model_health_logic(
                    training_job_id=job_id, problem_type=ptype, models=models,
                    model_run_id=args.get("model_run_id"),
                )
                module = "model_diagnostics"
                summary = f"Job {job_id} · {result.get('model_name')}: {result.get('health')}"
            elif req.tool_name == "compare_models_and_select_champion":
                result = compare_models_and_select_champion_logic(
                    training_job_id=job_id, problem_type=ptype, models=models,
                    priority=args.get("priority", "balanced"),
                )
                module = "model_evaluation"
                top_c = result["recommended_champion"]
                summary = f"Ranked {len(result['ranking'])} candidates ({result['priority']}) -> top: {top_c['name']} ({top_c['metric']}={top_c['value']})"
            else:
                result = recommend_regularization_plan_logic(
                    training_job_id=job_id, problem_type=ptype, models=models,
                )
                module = "model_improvement"
                summary = f"Recommended regularization plan for {result.get('based_on_model')} ({ptype})"
        elif req.tool_name == "llm_explain_and_advise":
            conn_id, tbl = args.get("connection_id"), args.get("table_name")
            target = args.get("target_column") or ""
            ml_cat = args.get("ml_category") or ""
            snap_id = args.get("snapshot_id") or None
            sel_cols = args.get("selected_columns") or None
            if not conn_id or not tbl:
                raise HTTPException(status_code=400, detail="connection_id and table_name are required.")
            if not target and ml_cat not in ("clustering", "anomaly_detection", "recommendation", "association_rules"):
                raise HTTPException(status_code=400, detail="target_column is required for supervised categories.")
            if snap_id:
                df = _load_df_from_snapshot(db, snap_id)
                if sel_cols:
                    keep = [c for c in sel_cols if c in df.columns]
                    if keep:
                        df = df[keep]
            else:
                df = _load_df_from_connection(db, conn_id, args.get("schema_name", "main"), tbl, sel_cols)
            report = profile_dataframe(df, target_column=target, excluded_columns=args.get("excluded_columns") or [])
            models = []
            if args.get("training_job_id"):
                j = db.query(TrainingRunRecord).filter(TrainingRunRecord.id == args["training_job_id"]).first()
                if j:
                    raw_models = json.loads(j.payload_json).get("models", [])[:5]
                    models = [
                        {
                            "name": m.get("name"),
                            "problem_type": j.problem_type or ml_cat or "regression",
                            "metrics": m.get("metrics") or {
                                k: m.get(k) for k in ("r2", "rmse", "mae", "generalizationGap", "silhouette", "anomalies_detected", "anomaly_rate_pct")
                                if m.get(k) is not None
                            },
                            "health": m.get("health"),
                        }
                        for m in raw_models
                    ]
            q = args.get("question") or "Summarize dataset quality, leakage risks, and next steps to improve model performance."
            llm_out = ask_llm_with_context(q, {"table": tbl, "target": target, "ml_category": ml_cat, "rows": report["rows"], "quality_score": report["quality_score"], "leakage_findings": report["leakage_findings"], "models": models})
            exec_mode = llm_out["model"]
            result = llm_out
            module = "ai_copilot"
            summary = f"Live LLM advice via {llm_out['model']} ({llm_out['latency_ms']} ms)"
        else:
            raise HTTPException(status_code=404, detail=f"Unknown tool: {req.tool_name}")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    if req.tool_name != "llm_explain_and_advise" and isinstance(result, dict):
        from .services.llm_service import enrich_tool_result_with_llm
        result = enrich_tool_result_with_llm(req.tool_name, result)
    lat = max(1, round((time.perf_counter() - t0) * 1000))
    exec_id = f"{'llm' if req.tool_name == 'llm_explain_and_advise' else 'det'}_{uuid.uuid4().hex[:8]}"
    db.add(McpExecutionLog(id=exec_id, tool_name=req.tool_name, module=module, execution_mode=exec_mode, status="completed", latency_ms=lat, arguments_json=json.dumps(args), summary=summary))
    db.commit()
    return {
        "summary": summary, "execution_id": exec_id, "execution_mode": exec_mode,
        "fallback_reason": mcp_transport_note if exec_mode == "deterministic_service" else "",
        "tool_name": req.tool_name, "latency_ms": lat, "result": result,
    }


@app.get(f"{settings.api_prefix}/audit-logs")
def get_audit_logs(db: Session = Depends(get_db)):
    rows = db.query(AuditLogEntry).order_by(AuditLogEntry.created_at.desc()).limit(50).all()
    return {"logs": [{"id": r.id, "action": r.action, "entityType": r.entity_type, "entityId": r.entity_id, "details": r.details, "createdAt": r.created_at.strftime("%Y-%m-%d %H:%M UTC") if r.created_at else ""} for r in rows]}


class AssociationRulesRequest(BaseModel):
    connection_id: str
    schema_name: str = "main"
    table_name: str
    selected_columns: list[str] = Field(default_factory=list)
    excluded_columns: list[str] = Field(default_factory=list)
    min_support: float = Field(0.05, ge=0.01, le=0.9)
    min_confidence: float = Field(0.35, ge=0.05, le=1.0)
    min_lift: float = Field(1.05, ge=0.5, le=20.0)
    max_rules: int = Field(40, ge=5, le=200)


@app.get(f"{settings.api_prefix}/automl/capabilities")
def get_automl_capabilities():
    return {
        "library_versions": get_library_versions(),
        "feature_selection": [] if SKLEARN_ERROR else list(SUPPORTED_SELECTION_METHODS),
        "validation": {"regression": ["kfold"], "classification": ["stratified_kfold"]},
        "compute_profiles": [],
        "dependency_error": SKLEARN_ERROR or None,
        "regression": [] if SKLEARN_ERROR else list(SUPPORTED_ALGORITHMS),
        "classification": [] if SKLEARN_ERROR else list(SUPPORTED_CLASSIFIERS.keys()),
        "clustering": [] if SKLEARN_ERROR else list(SUPPORTED_CLUSTERERS.keys()),
        "anomaly_detection": [] if SKLEARN_ERROR else list(SUPPORTED_ANOMALY_MODELS.keys()),
        "association_rules": ["apriori"],
        "serving_mode": settings.serving_deployment_mode,
        "mlflow_pyfunc_enabled": True,
        "immutable_snapshots_enabled": True,
        "holdout_separated_from_serving": True,
    }


class ClassificationRequest(TrainRequest):
    connection_id: str
    schema_name: str = "main"
    table_name: str
    target_column: str
    selected_columns: list[str] = Field(default_factory=list)
    excluded_columns: list[str] = Field(default_factory=list)
    algorithms: list[str] = Field(default_factory=lambda: ["logistic_regression", "decision_tree", "random_forest", "gradient_boosting"])
    cv_folds: int = Field(5, ge=2, le=10)
    test_size: float = Field(0.2, ge=0.1, le=0.4)
    random_seed: int = 42


@app.post(f"{settings.api_prefix}/automl/classification/train")
def train_classification_endpoint(req: ClassificationRequest, db: Session = Depends(get_db)):
    req.classification = True
    return train_models_sync(req, db)


def _persist_category_training_job(
    db: Session,
    *,
    problem_type: str,
    connection_id: str,
    schema_name: str,
    table_name: str,
    snap_id: str,
    target_column: str,
    feature_count: int,
    res: dict[str, Any],
    best_metric_name: str,
    optuna_enabled: bool,
    excluded_columns: list[str] | None = None,
) -> str:
    job_id = f"job_{uuid.uuid4().hex[:10]}"
    res["job_id"] = job_id
    models = res.get("models") or []
    best_model_name = models[0].get("name", problem_type) if models else problem_type
    optuna_trials_all = [
        {"algorithmId": m.get("algorithmId"), "trials": m.get("optunaTrials", [])}
        for m in models
        if m.get("optunaTrials")
    ]
    db.add(TrainingRunRecord(
        id=job_id,
        label=f"{problem_type}_{table_name}",
        status="completed",
        problem_type=problem_type,
        target_column=target_column,
        optimization_metric=best_metric_name,
        training_mode="optuna" if optuna_enabled else "comparison",
        optuna_enabled=1 if optuna_enabled else 0,
        optuna_trials_json=json.dumps(optuna_trials_all),
        experiment_id=str(res.get("experiment_id") or ""),
        parent_run_id=str(res.get("parent_run_id") or ""),
        connection_id=connection_id,
        dataset_snapshot_id=snap_id,
        schema_name=schema_name,
        table_name=table_name,
        feature_count=int(feature_count),
        excluded_columns_json=json.dumps(excluded_columns or []),
        duration_ms=int(res.get("duration_ms") or 0),
        best_model=best_model_name,
        best_metric_name=best_metric_name,
        engine=str(res.get("engine") or "scikit-learn"),
        mlflow_enabled=1 if res.get("mlflow_enabled") else 0,
        payload_json=json.dumps(res),
    ))
    return job_id


class ClusteringRequest(BaseModel):
    connection_id: str
    schema_name: str = "main"
    table_name: str
    snapshot_id: str | None = None
    selected_columns: list[str] = Field(default_factory=list)
    excluded_columns: list[str] = Field(default_factory=list)
    row_filter_sql: str = ""
    custom_sql: str = ""
    sample_size: int = 0
    sampling_strategy: str = "none"
    algorithms: list[str] = Field(default_factory=lambda: ["kmeans", "minibatch_kmeans", "gmm", "agglomerative", "dbscan"])
    n_clusters: int = Field(3, ge=2, le=20)
    random_seed: int = 42
    optuna_enabled: bool = False
    optuna_trials: int = Field(6, ge=2, le=30)
    prep_configs: dict[str, Any] = Field(default_factory=dict)
    feature_engineering: dict[str, Any] = Field(default_factory=dict)


@app.post(f"{settings.api_prefix}/automl/clustering/run")
def run_clustering_endpoint(req: ClusteringRequest, db: Session = Depends(get_db)):
    try:
        df, snap_id, snap_sha = resolve_training_dataset(db, req)
        job_id = f"job_{uuid.uuid4().hex[:10]}"
        res = train_clustering_suite(
            df,
            selected_columns=req.selected_columns or None,
            excluded_columns=req.excluded_columns,
            algorithms=req.algorithms,
            n_clusters=req.n_clusters,
            random_seed=req.random_seed,
            optuna_enabled=req.optuna_enabled,
            optuna_trials=req.optuna_trials,
            prep_configs=req.prep_configs or None,
            feature_engineering=req.feature_engineering or None,
            mlflow_tracking_uri=settings.mlflow_tracking_uri,
            mlflow_experiment_name=f"{settings.mlflow_experiment_prefix}_clustering_{req.table_name}",
            artifact_dir=ARTIFACTS_DIR / job_id,
        )
        _tag_training_snapshot(res, snap_id, snap_sha)
        _persist_category_job_record(
            db, job_id=job_id, problem_type="clustering", connection_id=req.connection_id,
            schema_name=req.schema_name, table_name=req.table_name, snap_id=snap_id,
            target_column="", feature_count=len(res.get("feature_columns", [])),
            res=res, best_metric_name="silhouette", optuna_enabled=req.optuna_enabled,
            excluded_columns=req.excluded_columns,
        )
        _audit(db, "clustering_completed", "dataset", req.table_name, f"job={job_id}, snap={snap_id}, k={req.n_clusters}, optuna={req.optuna_enabled}, models={len(res['models'])}")
        db.commit()
        return res
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


class AnomalyRequest(BaseModel):
    connection_id: str
    schema_name: str = "main"
    table_name: str
    snapshot_id: str | None = None
    selected_columns: list[str] = Field(default_factory=list)
    excluded_columns: list[str] = Field(default_factory=list)
    row_filter_sql: str = ""
    custom_sql: str = ""
    sample_size: int = 0
    sampling_strategy: str = "none"
    algorithms: list[str] = Field(default_factory=lambda: ["isolation_forest", "lof", "one_class_svm"])
    contamination: float = Field(0.05, ge=0.005, le=0.45)
    random_seed: int = 42
    optuna_enabled: bool = False
    optuna_trials: int = Field(6, ge=2, le=30)
    label_column: str | None = None
    optimization_metric: str | None = None
    prep_configs: dict[str, Any] = Field(default_factory=dict)
    feature_engineering: dict[str, Any] = Field(default_factory=dict)


@app.post(f"{settings.api_prefix}/automl/anomaly/run")
def run_anomaly_endpoint(req: AnomalyRequest, db: Session = Depends(get_db)):
    try:
        df, snap_id, snap_sha = resolve_training_dataset(db, req)
        job_id = f"job_{uuid.uuid4().hex[:10]}"
        res = train_anomaly_suite(
            df,
            selected_columns=req.selected_columns or None,
            excluded_columns=req.excluded_columns,
            algorithms=req.algorithms,
            contamination=req.contamination,
            random_seed=req.random_seed,
            optuna_enabled=req.optuna_enabled,
            optuna_trials=req.optuna_trials,
            label_column=req.label_column,
            optimization_metric=req.optimization_metric,
            prep_configs=req.prep_configs or None,
            feature_engineering=req.feature_engineering or None,
            mlflow_tracking_uri=settings.mlflow_tracking_uri,
            mlflow_experiment_name=f"{settings.mlflow_experiment_prefix}_anomaly_{req.table_name}",
            artifact_dir=ARTIFACTS_DIR / job_id,
        )
        _tag_training_snapshot(res, snap_id, snap_sha)
        _persist_category_job_record(
            db, job_id=job_id, problem_type="anomaly_detection", connection_id=req.connection_id,
            schema_name=req.schema_name, table_name=req.table_name, snap_id=snap_id,
            target_column=req.label_column or "", feature_count=len(res.get("feature_columns", [])),
            res=res, best_metric_name=str(res.get("optimization_metric") or "unsupervised_score_margin"),
            optuna_enabled=req.optuna_enabled, excluded_columns=req.excluded_columns,
        )
        _audit(db, "anomaly_detection_completed", "dataset", req.table_name, f"job={job_id}, snap={snap_id}, metric={res['optimization_metric']}, optuna={req.optuna_enabled}")
        db.commit()
        return res
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


class ForecastingRequest(BaseModel):
    connection_id: str
    schema_name: str = "main"
    table_name: str
    snapshot_id: str | None = None
    selected_columns: list[str] = Field(default_factory=list)
    excluded_columns: list[str] = Field(default_factory=list)
    row_filter_sql: str = ""
    custom_sql: str = ""
    sample_size: int = 0
    sampling_strategy: str = "none"
    time_column: str
    target_column: str
    algorithms: list[str] = Field(default_factory=lambda: ["ridge_lag", "random_forest_lag", "gradient_boosting_lag"])
    n_lags: int = Field(4, ge=1, le=52)
    horizon: int = Field(3, ge=1, le=30)
    cv_folds: int = Field(3, ge=2, le=8)
    test_size: float = Field(0.2, ge=0.1, le=0.4)
    random_seed: int = 42
    optuna_enabled: bool = False
    optuna_trials: int = Field(6, ge=2, le=30)
    optimization_metric: str = "rmse"
    prep_configs: dict[str, Any] = Field(default_factory=dict)
    feature_engineering: dict[str, Any] = Field(default_factory=dict)


@app.post(f"{settings.api_prefix}/automl/forecasting/run")
def run_forecasting_endpoint(req: ForecastingRequest, db: Session = Depends(get_db)):
    try:
        from ml_engine.forecasting import train_forecasting_suite
        df, snap_id, snap_sha = resolve_training_dataset(db, req)
        job_id = f"job_{uuid.uuid4().hex[:10]}"
        res = train_forecasting_suite(
            df,
            time_column=req.time_column,
            target_column=req.target_column,
            algorithms=req.algorithms,
            n_lags=req.n_lags,
            horizon=req.horizon,
            cv_folds=req.cv_folds,
            test_size=req.test_size,
            random_seed=req.random_seed,
            optuna_enabled=req.optuna_enabled,
            optuna_trials=req.optuna_trials,
            optimization_metric=req.optimization_metric,
            mlflow_tracking_uri=settings.mlflow_tracking_uri,
            mlflow_experiment_name=f"{settings.mlflow_experiment_prefix}_forecasting_{req.table_name}",
            artifact_dir=ARTIFACTS_DIR / job_id,
        )
        _tag_training_snapshot(res, snap_id, snap_sha)
        _persist_category_job_record(
            db, job_id=job_id, problem_type="forecasting", connection_id=req.connection_id,
            schema_name=req.schema_name, table_name=req.table_name, snap_id=snap_id,
            target_column=req.target_column, feature_count=int(res.get("n_lags") or 0) + 2,
            res=res, best_metric_name=str(res.get("optimization_metric") or "rmse"),
            optuna_enabled=req.optuna_enabled, excluded_columns=req.excluded_columns,
        )
        _audit(db, "forecasting_completed", "dataset", req.table_name, f"job={job_id}, snap={snap_id}, target={req.target_column}, metric={req.optimization_metric}, optuna={req.optuna_enabled}")
        db.commit()
        return res
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


class RecommendationRequest(BaseModel):
    connection_id: str
    schema_name: str = "main"
    table_name: str
    snapshot_id: str | None = None
    selected_columns: list[str] = Field(default_factory=list)
    excluded_columns: list[str] = Field(default_factory=list)
    row_filter_sql: str = ""
    custom_sql: str = ""
    sample_size: int = 0
    sampling_strategy: str = "none"
    user_column: str
    item_column: str
    rating_column: str | None = None
    algorithms: list[str] = Field(default_factory=lambda: ["item_knn_cosine", "svd_matrix_factorization"])
    top_k: int = Field(5, ge=1, le=50)
    n_factors: int = Field(8, ge=1, le=64)
    random_seed: int = 42
    optuna_enabled: bool = False
    optuna_trials: int = Field(6, ge=2, le=30)
    optimization_metric: str = "ndcg_at_k"
    prep_configs: dict[str, Any] = Field(default_factory=dict)
    feature_engineering: dict[str, Any] = Field(default_factory=dict)


@app.post(f"{settings.api_prefix}/automl/recommendation/run")
def run_recommendation_endpoint(req: RecommendationRequest, db: Session = Depends(get_db)):
    try:
        from ml_engine.recommendation import train_recommendation_suite
        df, snap_id, snap_sha = resolve_training_dataset(db, req)
        job_id = f"job_{uuid.uuid4().hex[:10]}"
        res = train_recommendation_suite(
            df,
            user_column=req.user_column,
            item_column=req.item_column,
            rating_column=req.rating_column,
            algorithms=req.algorithms,
            top_k=req.top_k,
            n_factors=req.n_factors,
            random_seed=req.random_seed,
            optuna_enabled=req.optuna_enabled,
            optuna_trials=req.optuna_trials,
            optimization_metric=req.optimization_metric,
            mlflow_tracking_uri=settings.mlflow_tracking_uri,
            mlflow_experiment_name=f"{settings.mlflow_experiment_prefix}_recommendation_{req.table_name}",
            artifact_dir=ARTIFACTS_DIR / job_id,
        )
        _tag_training_snapshot(res, snap_id, snap_sha)
        _persist_category_job_record(
            db, job_id=job_id, problem_type="recommendation", connection_id=req.connection_id,
            schema_name=req.schema_name, table_name=req.table_name, snap_id=snap_id,
            target_column=req.rating_column or req.item_column, feature_count=2 + (1 if req.rating_column else 0),
            res=res, best_metric_name=str(res.get("optimization_metric") or "ndcg_at_k"),
            optuna_enabled=req.optuna_enabled, excluded_columns=req.excluded_columns,
        )
        _audit(db, "recommendation_completed", "dataset", req.table_name, f"job={job_id}, snap={snap_id}, metric={req.optimization_metric}, optuna={req.optuna_enabled}")
        db.commit()
        return res
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post(f"{settings.api_prefix}/automl/association-rules")
def run_association_rules(req: AssociationRulesRequest, db: Session = Depends(get_db)):
    try:
        df = _load_df_from_connection(db, req.connection_id, req.schema_name, req.table_name)
        cols = [c for c in (req.selected_columns or list(df.columns)) if c in df.columns and c not in req.excluded_columns]
        res = mine_association_rules(
            df,
            selected_columns=cols,
            min_support=req.min_support,
            min_confidence=req.min_confidence,
            min_lift=req.min_lift,
            max_rules=req.max_rules,
            mlflow_tracking_uri=settings.mlflow_tracking_uri,
            mlflow_experiment_name=f"{settings.mlflow_experiment_prefix}_association_{req.table_name}",
            dataset_name=req.table_name,
            artifact_dir=ARTIFACTS_DIR / f"assoc_{uuid.uuid4().hex[:8]}",
        )
        _audit(db, "association_rules_mined", "dataset", req.table_name, f"{res['rules_count']} rules mined via Apriori")
        db.commit()
        return res
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# ---------- Real Feature Engineering (Safe AST Parser, Selection, PCA) ----------

@app.get(f"{settings.api_prefix}/automl/explain/{{training_job_id}}/{{algorithm_id}}")
def get_model_explainability(training_job_id: str, algorithm_id: str, db: Session = Depends(get_db)):
    job = db.query(TrainingRunRecord).filter(TrainingRunRecord.id == training_job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Training job not found.")
    models = json.loads(job.payload_json or "{}").get("models", [])
    m = next((x for x in models if x.get("algorithmId") == algorithm_id), None)
    if not m:
        raise HTTPException(status_code=404, detail=f"Model '{algorithm_id}' not found in job '{training_job_id}'.")
    exp = m.get("explainability")
    if not exp:
        return {
            "status": "unavailable",
            "training_job_id": training_job_id,
            "algorithm_id": algorithm_id,
            "reason": "No persisted explainability report for this model (baseline or legacy run).",
            "feature_importances": m.get("featureImportances", []),
        }
    return {
        "status": "available",
        "training_job_id": training_job_id,
        "algorithm_id": algorithm_id,
        "run_id": m.get("runId", ""),
        **exp,
    }


def _load_preview_df(db: Session, req: Any) -> pd.DataFrame:
    snap_id = getattr(req, "snapshot_id", None)
    sel_cols = list(getattr(req, "selected_columns", None) or [])
    if snap_id:
        df = _load_df_from_snapshot(db, snap_id)
        if sel_cols:
            keep = [c for c in sel_cols if c in df.columns]
            if keep:
                df = df[keep]
        return df
    return _load_df_from_connection(db, req.connection_id, req.schema_name, req.table_name, sel_cols or None)


@app.post(f"{settings.api_prefix}/automl/features/validate-expression")
def validate_derived_expression(req: ValidateExpressionRequest, db: Session = Depends(get_db)):
    try:
        df = _load_preview_df(db, req)
        _, meta = validate_and_apply_expression(df, req.name, req.expression, target_column=req.target_column)
        return {"valid": True, **meta}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post(f"{settings.api_prefix}/automl/features/select")
def execute_feature_selection(req: FeatureSelectionRequest, db: Session = Depends(get_db)):
    try:
        if req.method not in ("variance_threshold", "correlation_filter") and not req.target_column:
            raise ValueError(f"Feature selection method '{req.method}' requires a target_column.")
        df = _load_preview_df(db, req)
        return run_feature_selection(
            df,
            target_column=req.target_column,
            method=req.method,
            problem_type=req.problem_type,
            excluded_columns=req.excluded_columns,
            k=req.k,
            threshold=req.threshold,
            corr_threshold=req.corr_threshold,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post(f"{settings.api_prefix}/automl/features/pca-preview")
def execute_pca_preview(req: PcaPreviewRequest, db: Session = Depends(get_db)):
    try:
        df = _load_preview_df(db, req)
        return compute_pca_preview(
            df,
            excluded_columns=req.excluded_columns,
            target_column=req.target_column,
            n_components=req.n_components,
            variance_threshold=req.variance_threshold,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# ---------- Real Validation, Preprocessing Preview & ProvAI Conversational Suggestion ----------

def _slog(stage: str, level: str, message: str) -> dict[str, str]:
    return {
        "ts": datetime.utcnow().strftime("%H:%M:%S"),
        "stage": stage,
        "level": level,
        "message": message,
    }


class ValidateDatasetRequest(BaseModel):
    connection_id: str
    schema_name: str = "main"
    table_name: str
    snapshot_id: str | None = None
    selected_columns: list[str] = Field(default_factory=list)
    target_column: str | None = None
    excluded_columns: list[str] = Field(default_factory=list)
    ml_category: str = "regression"
    corr_method: str = "pearson"
    corr_threshold: float = 0.85


@app.post(f"{settings.api_prefix}/automl/validate")
def validate_dataset(req: ValidateDatasetRequest, db: Session = Depends(get_db)):
    t0 = time.perf_counter()
    logs: list[dict[str, str]] = []
    checks: list[dict[str, Any]] = []
    logs.append(_slog("Validation", "INFO", f"Starting real validation on '{req.schema_name}.{req.table_name}' (conn={req.connection_id})"))
    try:
        df = _load_preview_df(db, req)
    except Exception as exc:
        logs.append(_slog("Validation", "ERR", f"Failed to load dataset: {exc}"))
        raise HTTPException(status_code=400, detail=str(exc))

    n_rows, n_cols = int(df.shape[0]), int(df.shape[1])
    logs.append(_slog("Validation", "OK", f"Loaded {n_rows:,} rows × {n_cols} columns from source."))
    checks.append({
        "id": "access",
        "title": "Dataset accessibility",
        "detail": f"Loaded '{req.table_name}' with {n_rows:,} rows and {n_cols} columns.",
        "status": "Pass" if n_rows > 0 else "Blocking",
    })
    if n_rows == 0:
        logs.append(_slog("Validation", "ERR", "Dataset is empty (0 rows)."))
        return {"checks": checks, "logs": logs, "duration_ms": max(1, round((time.perf_counter() - t0) * 1000)), "report": None, "drift": None}

    target = req.target_column if req.target_column and req.target_column in df.columns else None
    logs.append(_slog("Validation", "INFO", f"Running statistical profiling (corr={req.corr_method}, threshold={req.corr_threshold})..."))
    report = profile_dataframe(
        df,
        target_column=target or "",
        corr_method=req.corr_method,
        excluded_columns=req.excluded_columns,
        corr_threshold=req.corr_threshold,
    )
    qs = report.get("quality_score", {})
    logs.append(_slog("Validation", "OK", f"Profile complete · Quality score {qs.get('total', 0)}/100 · Missing cells: {report['missing_cells']:,} · Duplicates: {report['duplicates']:,}"))

    if req.ml_category in ("clustering", "anomaly_detection", "association_rules"):
        checks.append({
            "id": "target",
            "title": "Unsupervised target check",
            "detail": f"No target column required for {req.ml_category.replace('_', ' ')}.",
            "status": "Pass",
        })
        logs.append(_slog("Validation", "INFO", f"Unsupervised mode ({req.ml_category}): skipping target requirement."))
    elif not target:
        checks.append({
            "id": "target",
            "title": "Target column availability",
            "detail": "No target column assigned yet. Select target (Y) in Step 4 (Features).",
            "status": "Warning",
        })
        logs.append(_slog("Validation", "WARN", "No target column selected yet — assign Y in Features step."))
    else:
        t_miss = int(df[target].isna().sum())
        t_miss_pct = round((t_miss / max(1, n_rows)) * 100.0, 2)
        t_uniq = int(df[target].nunique(dropna=True))
        t_is_num = bool(pd.api.types.is_numeric_dtype(df[target]))
        checks.append({
            "id": "target",
            "title": "Target availability",
            "detail": f"Target '{target}' has {t_miss:,} missing values ({t_miss_pct}%).",
            "status": "Warning" if t_miss > 0 else "Pass",
        })
        logs.append(_slog("Validation", "WARN" if t_miss > 0 else "OK", f"Target '{target}': dtype={df[target].dtype}, unique={t_uniq:,}, missing={t_miss:,} ({t_miss_pct}%)."))
        if req.ml_category == "regression" and (not t_is_num or t_uniq <= 2):
            checks.append({
                "id": "target_type",
                "title": "Target matches ML type",
                "detail": f"'{target}' appears categorical/binary ({t_uniq} unique), while task is Regression. Consider Classification.",
                "status": "Warning",
            })
            logs.append(_slog("Validation", "WARN", f"Target mismatch: '{target}' looks discrete/binary ({t_uniq} unique) for Regression."))
        elif req.ml_category == "classification" and t_is_num and t_uniq > 25:
            checks.append({
                "id": "target_type",
                "title": "Target matches ML type",
                "detail": f"'{target}' has {t_uniq:,} numeric unique values, while task is Classification. Consider Regression.",
                "status": "Warning",
            })
            logs.append(_slog("Validation", "WARN", f"Target mismatch: '{target}' has {t_uniq:,} numeric values for Classification."))
        else:
            checks.append({
                "id": "target_type",
                "title": "Target matches ML type",
                "detail": f"'{target}' ({df[target].dtype}, {t_uniq:,} unique) fits {req.ml_category}.",
                "status": "Pass",
            })
            logs.append(_slog("Validation", "OK", f"Target '{target}' matches ML category '{req.ml_category}'."))

    checks.append({
        "id": "sample_size",
        "title": "Sample size",
        "detail": f"{n_rows:,} rows loaded ({'sufficient for cross-validation' if n_rows >= 100 else 'recommend >= 100 rows for stable CV'}).",
        "status": "Warning" if n_rows < 50 else "Pass",
    })
    dup_cnt = int(report["duplicates"])
    checks.append({
        "id": "duplicates",
        "title": "Duplicate records",
        "detail": f"{dup_cnt:,} exact duplicate rows detected ({round((dup_cnt / max(1, n_rows)) * 100, 2)}%)." if dup_cnt > 0 else "No exact duplicate rows detected.",
        "status": "Warning" if dup_cnt > 0 else "Pass",
    })
    if dup_cnt > 0:
        logs.append(_slog("Validation", "WARN", f"Detected {dup_cnt:,} duplicate rows."))

    const_cnt = int(report["constant_columns"])
    if const_cnt > 0:
        const_names = [c["name"] for c in report["column_profiles"] if c.get("unique_count", 0) <= 1]
        checks.append({
            "id": "constant_cols",
            "title": "Constant columns",
            "detail": f"{const_cnt} constant column(s): {', '.join(const_names[:6])}. Safe to exclude.",
            "status": "Warning",
        })
        logs.append(_slog("Validation", "WARN", f"Constant column(s) found: {', '.join(const_names[:6])}"))

    sensitive = [
        c["name"] for c in report["column_profiles"]
        if any(k in c["name"].lower() for k in ("email", "phone", "ssn", "password", "full_name", "first_name", "last_name", "address", "token", "secret"))
        and c["name"] not in req.excluded_columns
    ]
    if sensitive:
        checks.append({
            "id": "sensitive",
            "title": "Sensitive / PII column review",
            "detail": f"Potential PII not yet excluded: {', '.join(sensitive[:6])}.",
            "status": "Warning",
        })
        logs.append(_slog("Validation", "WARN", f"PII review flagged: {', '.join(sensitive[:6])}"))

    id_cols = [
        c["name"] for c in report["column_profiles"]
        if c.get("is_identifier_like") and c["name"] not in req.excluded_columns and c["name"] != target
    ]
    if id_cols:
        checks.append({
            "id": "id_leakage",
            "title": "Identifier leakage check",
            "detail": f"Identifier-like column(s) still included: {', '.join(id_cols[:6])}.",
            "status": "Warning",
        })
        logs.append(_slog("Validation", "WARN", f"Identifier-like column(s) included: {', '.join(id_cols[:6])}"))

    for lf in (report.get("leakage_findings") or [])[:4]:
        logs.append(_slog("Validation", "WARN" if lf.get("severity") == "High" else "INFO", f"Leakage check: {lf.get('message')}"))

    # Real half-split internal PSI drift check
    drift_summary = None
    feat_cols = [c for c in df.columns if c != target and c not in req.excluded_columns][:12]
    if n_rows >= 20 and feat_cols:
        logs.append(_slog("Validation", "INFO", f"Computing internal half-split PSI drift across {len(feat_cols)} feature(s)..."))
        mid = n_rows // 2
        drift_summary = compute_drift_report(df.iloc[:mid], df.iloc[mid:], feat_cols)
        drifted = [f["feature"] for f in drift_summary.get("features", []) if f.get("status") == "Drift Detected"]
        if drifted:
            checks.append({
                "id": "drift",
                "title": "Internal data drift (first half vs second half)",
                "detail": f"Shift detected in: {', '.join(drifted[:6])}.",
                "status": "Warning",
            })
            logs.append(_slog("Validation", "WARN", f"Internal PSI shift detected in: {', '.join(drifted[:6])}"))
        else:
            checks.append({
                "id": "drift",
                "title": "Internal data drift (first half vs second half)",
                "detail": "No significant distribution shift between earlier and later rows.",
                "status": "Pass",
            })
            logs.append(_slog("Validation", "OK", "Internal PSI drift check passed — distributions look consistent."))

    dur_ms = max(1, round((time.perf_counter() - t0) * 1000))
    pass_n = sum(1 for c in checks if c["status"] == "Pass")
    warn_n = sum(1 for c in checks if c["status"] == "Warning")
    blk_n = sum(1 for c in checks if c["status"] == "Blocking")
    logs.append(_slog("Validation", "OK" if blk_n == 0 else "ERR", f"Validation finished in {dur_ms} ms — {pass_n} pass, {warn_n} warn, {blk_n} blocking."))

    _audit(db, "validation_completed", "dataset", req.connection_id, json.dumps({"table": req.table_name, "pass": pass_n, "warn": warn_n, "blocking": blk_n}))
    db.commit()
    return {
        "checks": checks,
        "report": report,
        "drift": drift_summary,
        "duration_ms": dur_ms,
        "logs": logs,
    }


class PreprocessPreviewRequest(BaseModel):
    connection_id: str
    schema_name: str = "main"
    table_name: str
    snapshot_id: str | None = None
    selected_columns: list[str] = Field(default_factory=list)
    target_column: str | None = None
    excluded_columns: list[str] = Field(default_factory=list)
    prep_configs: dict[str, Any] = Field(default_factory=dict)
    global_prep: dict[str, Any] = Field(default_factory=dict)
    feature_eng: dict[str, Any] = Field(default_factory=dict)
    feature_engineering: dict[str, Any] = Field(default_factory=dict)


@app.post(f"{settings.api_prefix}/automl/preprocess/preview")
def preprocess_preview(req: PreprocessPreviewRequest, db: Session = Depends(get_db)):
    t0 = time.perf_counter()
    logs: list[dict[str, str]] = []
    logs.append(_slog("Preprocessing", "INFO", f"Starting real preprocessing preview on '{req.schema_name}.{req.table_name}'..."))
    try:
        raw = _load_preview_df(db, req)
    except Exception as exc:
        logs.append(_slog("Preprocessing", "ERR", f"Failed to load dataset: {exc}"))
        raise HTTPException(status_code=400, detail=str(exc))

    # Bound preview strictly on giant tables for instant UI feedback while still real
    sampled = False
    if len(raw) > 50000:
        df = raw.sample(n=50000, random_state=42).copy()
        sampled = True
        logs.append(_slog("Preprocessing", "INFO", f"Loaded {len(raw):,} rows; running exact preview on 50,000-row sample."))
    else:
        df = raw.copy()

    excluded = [c for c in req.excluded_columns if c in df.columns and c != req.target_column]
    before_rows, before_cols = int(len(raw)), int(raw.shape[1])
    before_missing = int(df.isna().sum().sum())
    before_dups = int(df.duplicated().sum())

    logs.append(_slog("Preprocessing", "INFO", f"Raw input: {len(df):,} rows × {df.shape[1]} cols · {before_missing:,} missing cells · {before_dups:,} duplicates."))

    # 1. Exclude selected columns
    dropped_features: list[str] = []
    if excluded:
        df = df.drop(columns=excluded, errors="ignore")
        dropped_features.extend(excluded)
        logs.append(_slog("Preprocessing", "OK", f"Excluded {len(excluded)} column(s): {', '.join(excluded[:8])}"))

    gp = req.global_prep or {}
    fe = req.feature_engineering or req.feature_eng or {}

    # 2. Duplicate removal if enabled
    if gp.get("removeDuplicates", False) and before_dups > 0:
        df = df.drop_duplicates()
        logs.append(_slog("Preprocessing", "OK", f"Removed {before_dups:,} duplicate row(s)."))

    feature_cols = [c for c in df.columns if c != req.target_column]
    num_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in feature_cols if c not in num_cols]

    # 3. Missing value imputation
    num_imp = str(gp.get("numericImputation", "median"))
    cat_imp = str(gp.get("categoricalImputation", "mode"))
    imputed_num_cells = 0
    for c in num_cols:
        miss = int(df[c].isna().sum())
        if miss > 0 and num_imp != "none":
            if num_imp == "mean":
                fill_val = float(df[c].mean())
            elif num_imp == "constant":
                fill_val = 0.0
            else:
                fill_val = float(df[c].median())
            df[c] = df[c].fillna(fill_val)
            imputed_num_cells += miss
    if imputed_num_cells:
        logs.append(_slog("Preprocessing", "OK", f"Numeric imputation ({num_imp}): filled {imputed_num_cells:,} missing cell(s)."))
    elif num_cols:
        logs.append(_slog("Preprocessing", "INFO", f"Numeric imputation ({num_imp}): 0 missing numeric cells."))

    imputed_cat_cells = 0
    for c in cat_cols:
        miss = int(df[c].isna().sum())
        if miss > 0 and cat_imp != "none":
            if cat_imp == "constant":
                fill_val = "Unknown"
            else:
                modes = df[c].mode(dropna=True)
                fill_val = str(modes.iloc[0]) if len(modes) else "Unknown"
            df[c] = df[c].fillna(fill_val)
            imputed_cat_cells += miss
    if imputed_cat_cells:
        logs.append(_slog("Preprocessing", "OK", f"Categorical imputation ({cat_imp}): filled {imputed_cat_cells:,} missing cell(s)."))

    # 4. Outlier detection & treatment (distinct real cap / winsorize / trim / keep semantics)
    # Fit thresholds on development rows only when a supervised target exists.
    outlier_method = str(gp.get("outlierHandling", "keep")).lower()
    if req.prep_configs:
        # Derive dominant override if per-column configs specify outlier handling
        col_treatments = [str((req.prep_configs.get(c) or {}).get("outlierTreatment") or "").lower() for c in num_cols]
        if any(col_treatments) and outlier_method == "keep":
            non_keep = [t for t in col_treatments if t and t != "keep"]
            if non_keep:
                outlier_method = non_keep[0]
    dev_df = df.iloc[:max(1, int(round(len(df) * 0.85)))] if (req.target_column and len(df) >= 20) else df
    capped_values = 0
    trimmed_rows = 0
    if outlier_method == "cap":
        for c in num_cols:
            s_dev = pd.to_numeric(dev_df[c], errors="coerce")
            q1, q3 = s_dev.quantile(0.25), s_dev.quantile(0.75)
            iqr = q3 - q1
            if pd.notna(iqr) and iqr > 0:
                lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                s = pd.to_numeric(df[c], errors="coerce")
                cnt = int(((s < lo) | (s > hi)).sum())
                if cnt > 0:
                    df[c] = s.clip(lo, hi)
                    capped_values += cnt
        logs.append(_slog("Preprocessing", "OK", f"Outlier treatment (cap / IQR): clipped {capped_values:,} extreme value(s)."))
    elif outlier_method == "winsorize":
        for c in num_cols:
            s_dev = pd.to_numeric(dev_df[c], errors="coerce")
            lo, hi = s_dev.quantile(0.01), s_dev.quantile(0.99)
            if pd.notna(lo) and pd.notna(hi) and hi > lo:
                s = pd.to_numeric(df[c], errors="coerce")
                cnt = int(((s < lo) | (s > hi)).sum())
                if cnt > 0:
                    df[c] = s.clip(lo, hi)
                    capped_values += cnt
        logs.append(_slog("Preprocessing", "OK", f"Outlier treatment (winsorize / 1%-99%): clipped {capped_values:,} value(s)."))
    elif outlier_method == "trim":
        keep_mask = pd.Series(True, index=df.index)
        for c in num_cols:
            s_dev = pd.to_numeric(dev_df[c], errors="coerce")
            q1, q3 = s_dev.quantile(0.25), s_dev.quantile(0.75)
            iqr = q3 - q1
            if pd.notna(iqr) and iqr > 0:
                lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                s = pd.to_numeric(df[c], errors="coerce")
                keep_mask &= s.isna() | ((s >= lo) & (s <= hi))
        trimmed_rows = int((~keep_mask).sum())
        if trimmed_rows > 0:
            df = df.loc[keep_mask].reset_index(drop=True)
        logs.append(_slog("Preprocessing", "OK", f"Outlier treatment (trim): removed {trimmed_rows:,} outlier row(s)."))
    elif outlier_method == "keep":
        logs.append(_slog("Preprocessing", "INFO", "Outlier policy 'keep': original numeric values preserved."))
    else:
        logs.append(_slog("Preprocessing", "WARN", f"Unknown outlier policy '{outlier_method}'; original values preserved."))

    # 5. Reuse the exact shared FittedFeatures pipeline from training when prep_configs or feature_engineering are provided
    created_features: list[str] = []
    if req.prep_configs or req.feature_engineering:
        try:
            from ml_engine.feature_engineering import FittedFeatures
            dev_fit = df.iloc[:max(1, int(round(len(df) * 0.85)))] if (req.target_column and len(df) >= 20) else df
            y_fit = dev_fit[req.target_column].to_numpy() if (req.target_column and req.target_column in dev_fit.columns) else None
            ff_settings = {**fe, "target": req.target_column or "", "seed": 42}
            ff = FittedFeatures(num_cols, cat_cols, dict(req.prep_configs or {}), ff_settings)
            ff.fit_transform(dev_fit[feature_cols], y_fit)
            created_features = [c for c in ff.output_feature_names if c not in feature_cols]
            logs.append(_slog("Preprocessing", "OK", f"Shared FittedFeatures pipeline fitted on {len(dev_fit):,} dev rows -> {len(ff.output_feature_names)} output feature(s) (selection={ff.selection})."))
        except Exception as ff_exc:
            logs.append(_slog("Preprocessing", "WARN", f"Shared pipeline preview detail: {ff_exc}"))
    if fe.get("domainDerivedEnabled") and fe.get("domainDerivedMethod") == "missing_count":
        df["__row_missing_count"] = raw.loc[df.index, feature_cols].isna().sum(axis=1)
        created_features.append("__row_missing_count")
        logs.append(_slog("Preprocessing", "OK", "Created derived feature '__row_missing_count'."))
    elif fe.get("domainDerivedEnabled") and fe.get("domainDerivedMethod") == "row_stats" and len(num_cols) >= 2:
        df["__num_row_mean"] = df[num_cols].mean(axis=1)
        df["__num_row_std"] = df[num_cols].std(axis=1).fillna(0.0)
        created_features.extend(["__num_row_mean", "__num_row_std"])
        logs.append(_slog("Preprocessing", "OK", "Created derived features '__num_row_mean' and '__num_row_std'."))

    if fe.get("numericalTransformsEnabled") and fe.get("numericalTransformsMethod") not in ("none", "", None):
        method = str(fe.get("numericalTransformsMethod"))
        t_cnt = 0
        for c in num_cols[:6]:
            s = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
            if method == "log1p" and (s >= 0).all():
                df[f"{c}_log1p"] = np.log1p(s)
                created_features.append(f"{c}_log1p")
                t_cnt += 1
            elif method == "sqrt" and (s >= 0).all():
                df[f"{c}_sqrt"] = np.sqrt(s)
                created_features.append(f"{c}_sqrt")
                t_cnt += 1
            elif method == "power_sq":
                df[f"{c}_sq"] = s ** 2
                created_features.append(f"{c}_sq")
                t_cnt += 1
        logs.append(_slog("Preprocessing", "OK", f"Numerical transform ({method}): created {t_cnt} transformed feature(s)."))

    if fe.get("featureInteractionsEnabled") and fe.get("featureInteractionsMethod") not in ("none", "", None) and len(num_cols) >= 2:
        a, b = num_cols[0], num_cols[1]
        df[f"{a}_x_{b}"] = df[a] * df[b]
        created_features.append(f"{a}_x_{b}")
        logs.append(_slog("Preprocessing", "OK", f"Feature interaction ({fe.get('featureInteractionsMethod')}): added '{a}_x_{b}'."))

    if fe.get("dateExtractionEnabled") and fe.get("dateExtractionMethod") not in ("none", "", None):
        dt_added = 0
        for c in cat_cols:
            sample = df[c].dropna().astype(str).head(25)
            if len(sample) >= 5 and sample.str.match(r"^\d{4}-\d{2}-\d{2}").mean() > 0.7:
                parsed = pd.to_datetime(df[c], errors="coerce")
                df[f"{c}_year"] = parsed.dt.year
                df[f"{c}_month"] = parsed.dt.month
                created_features.extend([f"{c}_year", f"{c}_month"])
                dt_added += 2
        if dt_added:
            logs.append(_slog("Preprocessing", "OK", f"Date extraction: generated {dt_added} calendar column(s)."))

    # 6. Encoding expansion estimate (actual column count)
    enc_mode = str(gp.get("categoricalEncoding", "onehot"))
    encoded_cols_added = 0
    if cat_cols and enc_mode == "onehot":
        for c in cat_cols:
            n_u = int(df[c].nunique(dropna=True))
            if n_u <= 25:
                encoded_cols_added += max(0, n_u - 1)
            else:
                logs.append(_slog("Preprocessing", "INFO", f"High cardinality '{c}' ({n_u} values) will use frequency encoding automatically."))
        logs.append(_slog("Preprocessing", "OK", f"Categorical encoding ({enc_mode}): estimated +{encoded_cols_added} encoded column(s) during fit."))
    elif cat_cols:
        logs.append(_slog("Preprocessing", "INFO", f"Categorical encoding set to '{enc_mode}' for {len(cat_cols)} categorical column(s)."))

    # 7. Scaling note
    scaling = str(gp.get("scaling", "standard"))
    logs.append(_slog("Preprocessing", "INFO", f"Numeric scaling ({scaling}) will be fitted strictly inside each training fold (zero leakage)."))

    # 8. Feature selection check
    if fe.get("featureSelectionEnabled") and fe.get("featureSelectionMethod") == "variance":
        low_var = [c for c in num_cols if df[c].std(ddof=0) <= 1e-9]
        if low_var:
            dropped_features.extend(low_var)
            logs.append(_slog("Preprocessing", "WARN", f"Variance filter would drop {len(low_var)} constant column(s): {', '.join(low_var[:5])}"))

    after_missing = int(df.isna().sum().sum())
    after_cols = int(df.shape[1]) + encoded_cols_added
    dur_ms = max(1, round((time.perf_counter() - t0) * 1000))
    logs.append(_slog("Preprocessing", "OK", f"Preview ready in {dur_ms} ms — {before_missing:,} → {after_missing:,} missing cells · ~{after_cols} model features."))

    return {
        "sampled_for_preview": sampled,
        "duration_ms": dur_ms,
        "before": {
            "rows": before_rows,
            "columns": before_cols,
            "missing_cells": before_missing,
            "duplicates": before_dups,
        },
        "after": {
            "rows": int(len(df)),
            "columns": after_cols,
            "missing_cells": after_missing,
            "imputed_cells": imputed_num_cells + imputed_cat_cells,
            "outliers_capped": capped_values,
            "encoded_expansion": encoded_cols_added,
        },
        "created_features": created_features,
        "dropped_features": dropped_features,
        "logs": logs,
    }


class ProvAIChatRequest(BaseModel):
    connection_id: str
    schema_name: str = "main"
    table_name: str
    selected_columns: list[str] = Field(default_factory=list)
    target_column: str | None = None
    excluded_columns: list[str] = Field(default_factory=list)
    training_job_id: str | None = None
    question: str


@app.post(f"{settings.api_prefix}/provai/chat")
def provai_chat(req: ProvAIChatRequest, db: Session = Depends(get_db)):
    t0 = time.perf_counter()
    logs: list[dict[str, str]] = []
    q = req.question.strip()
    if not q:
        raise HTTPException(status_code=400, detail="Please enter a question or description.")

    logs.append(_slog("ProvAI Suggestion", "INFO", f"Received prompt: \"{q[:100]}\""))
    try:
        df = _load_df_from_connection(
            db, req.connection_id, req.schema_name, req.table_name,
            req.selected_columns or None,
        )
    except Exception as exc:
        logs.append(_slog("ProvAI Suggestion", "ERR", f"Could not load dataset '{req.table_name}': {exc}"))
        raise HTTPException(status_code=400, detail=str(exc))

    n_rows, n_cols = int(len(df)), int(df.shape[1])
    logs.append(_slog("ProvAI Suggestion", "OK", f"Loaded '{req.table_name}' ({n_rows:,} rows × {n_cols} cols)."))

    # 1. Detect problem type FIRST using full word-stem regexes (so "anomaly" and "clustering" ALWAYS match!)
    q_low = q.lower()
    wants_anomaly = bool(re.search(r"\b(anomal\w*|outlier\w*|unusual|fraud\w*)\b", q_low))
    wants_cluster = bool(re.search(r"\b(cluster\w*|segment\w*|grouping|k-?means|dbscan)\b", q_low))
    wants_assoc = bool(re.search(r"\b(associat\w*|basket|co-?occur\w*|apriori)\b", q_low))
    wants_classif = bool(re.search(r"\b(classif\w*|churn\w*|yes/no|binary|categor\w*|logistic)\b", q_low))

    # 2. Infer target ONLY for supervised / general data-quality requests, using STRICT word boundaries
    #    so short column names like "age" NEVER match inside "leakage", "average", "usage", or "percentage"!
    inferred_target = ""
    target_source = ""
    if not (wants_anomaly or wants_cluster or wants_assoc):
        for col in sorted(df.columns, key=len, reverse=True):
            cl = col.lower()
            if len(cl) < 2:
                continue
            pat_raw = rf"(?<![a-z0-9_]){re.escape(cl)}(?![a-z0-9_])"
            pat_space = rf"(?<![a-z0-9_]){re.escape(cl.replace('_', ' '))}(?![a-z0-9_])"
            if re.search(pat_raw, q_low) or ("_" in cl and re.search(pat_space, q_low)):
                inferred_target = col
                target_source = "matched from your question"
                break
        if not inferred_target and req.target_column and req.target_column in df.columns:
            inferred_target = req.target_column
            target_source = "selected target column"
        if not inferred_target:
            non_id = [c for c in df.columns if not re.search(r"(^id$|_id$|uuid|email|phone|ssn|password)", c.lower())]
            num_non_id = [c for c in non_id if pd.api.types.is_numeric_dtype(df[c])]
            inferred_target = num_non_id[-1] if num_non_id else (non_id[-1] if non_id else df.columns[-1])
            target_source = "defaulted to last numeric non-ID column" if num_non_id else "defaulted to last non-ID column"
        logs.append(_slog("ProvAI Suggestion", "INFO", f"Target column: '{inferred_target}' ({target_source})."))
    else:
        logs.append(_slog("ProvAI Suggestion", "INFO", "Unsupervised task requested — no target column required."))

    report = profile_dataframe(df, target_column=inferred_target, excluded_columns=req.excluded_columns)
    logs.append(_slog("ProvAI Suggestion", "OK", f"Profiled data · Quality {report['quality_score']['total']}/100 · Missing cells: {report['missing_cells']:,} · Leakage alerts: {len(report['leakage_findings'])}."))

    # Detect IDs / PII / constant cols to exclude
    auto_exclude = [
        c["name"] for c in report["column_profiles"]
        if c["name"] != inferred_target and (
            c.get("is_identifier_like")
            or any(k in c["name"].lower() for k in ("email", "phone", "ssn", "password", "token", "secret"))
            or c.get("unique_count", 0) <= 1
        )
    ]
    merged_exclude = list(dict.fromkeys([*req.excluded_columns, *auto_exclude]))
    if auto_exclude:
        logs.append(_slog("ProvAI Suggestion", "WARN", f"Suggest excluding {len(auto_exclude)} ID/PII/constant col(s): {', '.join(auto_exclude[:6])}."))

    # 3. Assign exact problem type, paradigm, and genuinely supported algorithms
    if wants_anomaly and not wants_cluster:
        problem_type = "anomaly_detection"
        paradigm = "unsupervised"
        algos = ["isolation_forest", "lof", "one_class_svm"]
        reason = f"You asked for anomaly/outlier detection across {n_rows:,} rows × {n_cols} columns (no target needed)."
    elif wants_cluster and not wants_anomaly:
        problem_type = "clustering"
        paradigm = "unsupervised"
        algos = ["kmeans", "minibatch_kmeans", "gmm"]
        reason = f"You asked for clustering/segmentation across {n_rows:,} rows × {n_cols} columns (no target needed)."
    elif wants_cluster and wants_anomaly:
        problem_type = "anomaly_detection"
        paradigm = "unsupervised"
        algos = ["isolation_forest", "lof", "one_class_svm"]
        reason = (
            f"You asked about both clustering and anomaly detection. Anomaly detection (Isolation Forest, LOF, One-Class SVM) "
            f"is ready to run directly on this environment; clustering (K-Means, MiniBatch K-Means, GMM) is also suggested for segmentation."
        )
    elif wants_assoc:
        problem_type = "association_rules"
        paradigm = "unsupervised"
        algos = ["apriori"]
        reason = "You asked for frequently co-occurring items/values (Apriori association rules)."
    else:
        t_series = df[inferred_target]
        t_is_num = bool(pd.api.types.is_numeric_dtype(t_series))
        t_is_int = bool(pd.api.types.is_integer_dtype(t_series))
        t_uniq = int(t_series.nunique(dropna=True))
        t_lower = str(inferred_target or "").lower()
        looks_like_code = any(
            t_lower.endswith(suf)
            for suf in ("_code", "_class", "_category", "_cat", "_type", "_flag", "_label", "_status", "_tier", "_grade", "_group")
        )
        is_low_card_discrete = t_is_int and t_uniq <= 20 and (t_uniq / max(1, n_rows)) < 0.05
        is_code_class = t_is_num and looks_like_code and t_uniq <= 50
        wants_forecast = bool(re.search(r"\b(forecast|forecasting|arima|sarima|prophet|time[\s_-]*series)\b", req.question.lower()))
        if wants_classif or (not t_is_num or t_uniq <= 2 or is_code_class or is_low_card_discrete):
            problem_type = "classification"
            paradigm = "supervised"
            algos = ["logistic_regression", "random_forest", "gradient_boosting"]
            if is_code_class:
                reason = f"Target '{inferred_target}' is a discrete code/category ({t_uniq} unique values across {n_rows:,} rows) → classification, not continuous regression."
            elif is_low_card_discrete:
                reason = f"Target '{inferred_target}' has {t_uniq} discrete integer classes across {n_rows:,} rows → classification."
            else:
                reason = f"Target '{inferred_target}' is categorical/binary ({t_uniq} unique values) across {n_rows:,} rows."
        else:
            problem_type = "regression"
            paradigm = "supervised"
            if n_rows >= 50000:
                algos = ["ridge", "decision_tree", "random_forest", "gradient_boosting"]
            elif n_rows >= 500:
                algos = ["linear_regression", "ridge", "decision_tree", "random_forest", "gradient_boosting"]
            else:
                algos = ["linear_regression", "ridge", "lasso", "decision_tree"]
            if wants_forecast:
                problem_type = "forecasting"
                algos = ["ridge_lag", "random_forest_lag", "gradient_boosting_lag"]
                reason = (
                    f"Use the Forecasting engine (`POST /automl/forecasting/run`) with chronological lag features "
                    f"and `timeseries_split` for target '{inferred_target}' ({t_uniq:,} unique values)."
                )
            else:
                reason = f"Target '{inferred_target}' is continuous numeric ({t_uniq:,} unique values) across {n_rows:,} rows."

    # Never enable batch mode for non-incremental algorithms (only sgd_regressor supports partial_fit)
    batch_enabled = False
    batch_size = 0
    cv_folds = 3 if n_rows >= 50000 else 4
    optuna_enabled = bool(problem_type == "regression" and n_rows < 50000)
    optuna_trials = 6 if n_rows >= 5000 else 8
    logs.append(_slog("ProvAI Suggestion", "OK", f"Recommended {paradigm} · {problem_type} ({', '.join(algos)})."))

    # 4. Only include previous_models when the job matches THIS EXACT table AND target AND task is supervised!
    prev_models: list[dict[str, Any]] = []
    if paradigm == "supervised" and req.training_job_id:
        job = db.query(TrainingRunRecord).filter(TrainingRunRecord.id == req.training_job_id).first()
        if job and job.table_name == req.table_name and job.target_column == inferred_target:
            prev_models = [
                {"name": m.get("name"), "r2": m.get("r2"), "rmse": m.get("rmse"), "gap": m.get("generalizationGap"), "health": m.get("health")}
                for m in json.loads(job.payload_json).get("models", [])[:5]
            ]

    # 5. Answer the user's question FIRST using strictly grounded metadata (zero invented metrics, zero contradicting task!)
    llm_status = get_llm_status()
    answer = ""
    source = "deterministic_rule"
    model_label = "provai-deterministic"
    if llm_status["configured"]:
        try:
            logs.append(_slog("ProvAI Suggestion", "INFO", f"Asking live assistant ({llm_status['provider']}:{llm_status['model']}) using metadata only..."))
            safe_ctx: dict[str, Any] = {
                "table": req.table_name,
                "rows": n_rows,
                "columns": n_cols,
                "quality_score": report["quality_score"],
                "missing_cells": report["missing_cells"],
                "duplicates": report["duplicates"],
                "leakage_findings": report["leakage_findings"][:4],
                "suggested_paradigm": paradigm,
                "suggested_problem_type": problem_type,
                "suggested_algorithms": algos,
                "excluded_columns": merged_exclude,
            }
            if paradigm == "supervised":
                safe_ctx["target_column"] = inferred_target
                safe_ctx["top_associations"] = report["target_associations"][:5]
                if prev_models:
                    safe_ctx["previous_models_same_table_and_target"] = prev_models
            llm_res = ask_llm_with_context(
                f"{q}\n\n"
                f"STRICT RULES:\n"
                f"- Answer the user's question directly in 2-4 concise plain-text sentences (no markdown **bold**).\n"
                f"- Use ONLY the facts in Context above. Do NOT invent metrics, do NOT mention unrelated tasks or targets.\n"
                f"- Do NOT recommend regression when suggested_paradigm is unsupervised.\n"
                f"- If previous_models_same_table_and_target is provided and R2 < 0.25, describe it honestly as weak signal (never 'good' or 'reasonable').\n"
                f"- End with one short sentence confirming the exact suggested task ({problem_type}) and algorithms ({', '.join(algos)}).",
                safe_ctx,
            )
            answer = llm_res["answer"].replace("**", "").strip()
            source = llm_res["model"]
            model_label = llm_res["model"]
            logs.append(_slog("ProvAI Suggestion", "OK", f"Answer generated via {model_label} in {llm_res['latency_ms']} ms."))
        except Exception as exc:
            logs.append(_slog("ProvAI Suggestion", "WARN", f"Live LLM unavailable ({exc}); using deterministic answer."))

    if not answer:
        if paradigm == "unsupervised":
            answer = (
                f"For '{req.table_name}' ({n_rows:,} rows × {n_cols} columns, quality score {report['quality_score']['total']}/100, "
                f"{report['missing_cells']:,} missing cells), {reason} Recommended algorithms: {', '.join(algos)}."
            )
        else:
            top_assoc = report["target_associations"][:3]
            assoc_str = ", ".join(f"{a['feature']} ({a['score']:.2f})" for a in top_assoc) if top_assoc else "no strong associations computed"
            leak_str = f"{len(report['leakage_findings'])} potential leakage alert(s) found." if report["leakage_findings"] else "No high-risk leakage alerts found."
            answer = (
                f"Based on '{req.table_name}' ({n_rows:,} rows × {n_cols} columns, quality score {report['quality_score']['total']}/100, "
                f"{report['missing_cells']:,} missing cells): top associations with '{inferred_target}' are {assoc_str}. {leak_str} "
                f"For your goal, I suggest {problem_type.replace('_', ' ')} using {', '.join(algos)}."
            )

    suggestion = {
        "paradigm": paradigm,
        "problem_type": problem_type,
        "target_column": "" if paradigm == "unsupervised" else inferred_target,
        "excluded_columns": merged_exclude,
        "recommended_algorithms": algos,
        "reason": reason,
        "train_pct": 70,
        "val_pct": 15,
        "test_pct": 15,
        "cv_folds": cv_folds,
        "batch_enabled": batch_enabled,
        "batch_size": batch_size,
        "optuna_enabled": optuna_enabled,
        "optuna_trials": optuna_trials,
        "quality_score": report["quality_score"]["total"],
        "rows": n_rows,
        "columns": n_cols,
        "leakage_count": len(report["leakage_findings"]),
    }

    lat_ms = max(1, round((time.perf_counter() - t0) * 1000))
    exec_id = f"sug_{uuid.uuid4().hex[:8]}"
    db.add(McpExecutionLog(
        id=exec_id,
        tool_name="provai_suggestion_chat",
        module="provai_suggestion",
        execution_mode=model_label,
        status="completed",
        latency_ms=lat_ms,
        arguments_json=json.dumps({"table": req.table_name, "target": inferred_target, "question": q[:200]}),
        summary=f"Answered prompt & suggested {problem_type} ({', '.join(algos[:3])}) for {req.table_name}",
    ))
    db.commit()

    return {
        "execution_id": exec_id,
        "answer": answer,
        "source": source,
        "model": model_label,
        "latency_ms": lat_ms,
        "suggestion": suggestion,
        "logs": logs,
    }

