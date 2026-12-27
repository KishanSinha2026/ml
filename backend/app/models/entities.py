from datetime import datetime
from sqlalchemy import Column, DateTime, Float, Integer, String, Text
from ..core.database import Base


class DataConnection(Base):
    __tablename__ = "data_connections"

    id = Column(String(64), primary_key=True)
    org_id = Column(String(64), index=True, default="org-default")
    project_id = Column(String(64), index=True, default="proj-default")
    owner_id = Column(String(64), default="dev-local")
    name = Column(String(120), nullable=False)
    engine = Column(String(40), nullable=False)
    category = Column(String(40), nullable=False)
    environment = Column(String(24), default="DEV")
    host = Column(String(255), nullable=False)
    port = Column(Integer, nullable=True)
    database_name = Column(String(120), nullable=False)
    username = Column(String(120), default="")
    encrypted_secret = Column(Text, default="")
    extra_config_json = Column(Text, default="{}")
    connection_url_encrypted = Column(Text, nullable=False)
    status = Column(String(24), default="unknown")
    last_error = Column(Text, default="")
    last_validated_at = Column(DateTime, nullable=True)
    tables_count = Column(Integer, default=0)
    schemas_count = Column(Integer, default=0)
    read_only = Column(Integer, default=1)
    created_at = Column(DateTime, default=datetime.utcnow)


class DatasetSnapshot(Base):
    __tablename__ = "dataset_versions"

    id = Column(String(64), primary_key=True)
    org_id = Column(String(64), index=True, default="org-default")
    project_id = Column(String(64), index=True, default="proj-default")
    owner_id = Column(String(64), default="dev-local")
    name = Column(String(160), nullable=False)
    description = Column(Text, default="")
    connection_id = Column(String(64), nullable=False)
    schema_name = Column(String(120), default="main")
    table_name = Column(String(120), nullable=False)
    version = Column(String(32), default="v1.0")
    row_count = Column(Integer, default=0)
    column_count = Column(Integer, default=0)
    dtypes_json = Column(Text, default="{}")
    selected_columns_json = Column(Text, default="[]")
    joins_json = Column(Text, default="[]")
    row_filter_sql = Column(Text, default="")
    custom_sql = Column(Text, default="")
    sampling_strategy = Column(String(32), default="none")
    sample_size = Column(Integer, default=0)
    fingerprint_sha256 = Column(String(64), default="")
    created_at = Column(DateTime, default=datetime.utcnow)


class TrainingRunRecord(Base):
    __tablename__ = "training_jobs"

    id = Column(String(64), primary_key=True)
    org_id = Column(String(64), index=True, default="org-default")
    project_id = Column(String(64), index=True, default="proj-default")
    created_by = Column(String(64), default="dev-local")
    label = Column(String(200), nullable=False)
    status = Column(String(32), default="queued")
    status_reason = Column(Text, default="")
    problem_type = Column(String(32), default="regression")
    target_column = Column(String(120), default="")
    optimization_metric = Column(String(40), default="r2")
    training_mode = Column(String(32), default="comparison")
    optuna_enabled = Column(Integer, default=0)
    optuna_trials_json = Column(Text, default="[]")
    timeout_sec = Column(Integer, default=300)
    experiment_id = Column(String(64), nullable=False)
    parent_run_id = Column(String(64), nullable=False)
    connection_id = Column(String(64), default="")
    dataset_snapshot_id = Column(String(64), default="")
    schema_name = Column(String(120), default="main")
    table_name = Column(String(120), default="")
    dataset_version = Column(String(32), default="v1.0")
    feature_count = Column(Integer, default=0)
    excluded_columns_json = Column(Text, default="[]")
    duration_ms = Column(Integer, default=0)
    best_model = Column(String(80), nullable=False)
    best_metric_name = Column(String(32), default="r2")
    best_r2 = Column(Float, nullable=True)
    best_rmse = Column(Float, nullable=True)
    best_mae = Column(Float, nullable=True)
    generalization_gap = Column(Float, default=0.0)
    cv_std = Column(Float, default=0.0)
    engine = Column(String(40), default="numpy_deterministic")
    notes = Column(Text, default="")
    mlflow_enabled = Column(Integer, default=0)
    logs_json = Column(Text, default="[]")
    config_json = Column(Text, default="{}")
    payload_json = Column(Text, nullable=False)
    artifact_dir = Column(Text, default="")
    created_at = Column(DateTime, default=datetime.utcnow)


class ChampionSelection(Base):
    __tablename__ = "champion_selections"

    id = Column(String(64), primary_key=True)
    org_id = Column(String(64), index=True, default="org-default")
    project_id = Column(String(64), index=True, default="proj-default")
    training_job_id = Column(String(64), nullable=False)
    model_run_id = Column(String(64), nullable=False)
    model_name = Column(String(100), nullable=False)
    priority = Column(String(40), default="balanced")
    approved_by = Column(String(120), nullable=False)
    status = Column(String(32), default="Champion")
    finalized = Column(Integer, default=0)
    finalized_at = Column(DateTime, nullable=True)
    holdout_status = Column(String(32), default="locked")
    holdout_error = Column(Text, default="")
    holdout_fingerprint = Column(String(64), default="")
    holdout_evaluated = Column(Integer, default=0)
    holdout_evaluated_at = Column(DateTime, nullable=True)
    holdout_metrics_json = Column(Text, default="{}")
    holdout_r2 = Column(Float, nullable=True)
    holdout_rmse = Column(Float, nullable=True)
    holdout_mae = Column(Float, nullable=True)
    holdout_n = Column(Integer, nullable=True)
    mlflow_sync_status = Column(String(40), default="pending")
    mlflow_sync_error = Column(Text, default="")
    created_at = Column(DateTime, default=datetime.utcnow)


class HoldoutReservation(Base):
    __tablename__ = "holdout_reservations"

    id = Column(String(64), primary_key=True)
    content_fingerprint = Column(String(64), unique=True, nullable=False, index=True)
    dataset_snapshot_id = Column(String(64), nullable=False, default="")
    training_job_id = Column(String(64), nullable=False, index=True)
    champion_run_id = Column(String(64), nullable=False, default="")
    status = Column(String(32), nullable=False, default="reserved")
    consumed = Column(Integer, nullable=False, default=0)
    evaluation_result_json = Column(Text, default="{}")
    error_message = Column(Text, default="")
    reserved_at = Column(DateTime, default=datetime.utcnow)
    evaluated_at = Column(DateTime, nullable=True)


class HoldoutObservation(Base):
    __tablename__ = "holdout_observations"

    observation_key = Column(String(64), primary_key=True)
    dataset_source_key = Column(String(180), index=True, nullable=False, default="")
    reservation_id = Column(String(64), index=True, nullable=False, default="")
    training_job_id = Column(String(64), index=True, nullable=False)
    consumed = Column(Integer, nullable=False, default=1)
    created_at = Column(DateTime, default=datetime.utcnow)


class RegisteredModelEntry(Base):
    __tablename__ = "registered_model_references"

    id = Column(String(64), primary_key=True)
    org_id = Column(String(64), index=True, default="org-default")
    project_id = Column(String(64), index=True, default="proj-default")
    name = Column(String(160), nullable=False)
    version = Column(String(32), nullable=False)
    problem_type = Column(String(32), default="regression")
    target_column = Column(String(120), default="")
    experiment_id = Column(String(64), nullable=False)
    training_job_id = Column(String(64), default="")
    run_id = Column(String(64), nullable=False)
    dataset_version = Column(String(32), default="v1.0")
    algorithm = Column(String(80), nullable=False)
    alias = Column(String(32), default="")
    aliases_json = Column(Text, default="[]")
    mlflow_sync_status = Column(String(32), default="synced")
    mlflow_sync_error = Column(Text, default="")
    approval_status = Column(String(32), default="Pending Approval")
    approved_by = Column(String(120), default="")
    owner = Column(String(120), nullable=False)
    r2 = Column(Float, nullable=True)
    rmse = Column(Float, nullable=True)
    mae = Column(Float, nullable=True)
    metrics_json = Column(Text, default="{}")
    artifact_path = Column(Text, nullable=False)
    artifact_sha256 = Column(String(64), default="")
    limitations = Column(Text, default="")
    tags_json = Column(Text, default="[]")
    created_at = Column(DateTime, default=datetime.utcnow)


class ApprovalRequest(Base):
    __tablename__ = "approval_requests"

    id = Column(String(64), primary_key=True)
    org_id = Column(String(64), default="org-default")
    project_id = Column(String(64), default="proj-default")
    entity_type = Column(String(40), nullable=False)
    entity_id = Column(String(64), nullable=False)
    requested_action = Column(String(64), nullable=False)
    actor = Column(String(120), nullable=False)
    decision = Column(String(32), default="Approved")
    notes = Column(Text, default="")
    created_at = Column(DateTime, default=datetime.utcnow)


class DeploymentEntry(Base):
    __tablename__ = "deployments"

    id = Column(String(64), primary_key=True)
    org_id = Column(String(64), index=True, default="org-default")
    project_id = Column(String(64), index=True, default="proj-default")
    created_by = Column(String(120), default="dev-local")
    name = Column(String(160), nullable=False)
    registered_model_id = Column(String(64), nullable=False)
    model_name = Column(String(160), nullable=False)
    model_version = Column(String(32), nullable=False)
    problem_type = Column(String(32), default="regression")
    environment = Column(String(32), default="Staging")
    deployment_type = Column(String(32), default="REST API")
    serving_mode = Column(String(48), default="mlflow_models_serve")
    status = Column(String(32), default="Stopped")
    compute_profile = Column(String(32), default="small")
    endpoint_url = Column(Text, nullable=False)
    serving_uri = Column(Text, default="")
    model_uri = Column(Text, default="")
    serving_port = Column(Integer, nullable=True)
    serving_pid = Column(Integer, nullable=True)
    last_error = Column(Text, default="")
    last_health_check_at = Column(DateTime, nullable=True)
    artifact_path = Column(Text, nullable=False)
    artifact_sha256 = Column(String(64), default="")
    input_schema_json = Column(Text, default="[]")
    input_schema_meta_json = Column(Text, default="[]")
    input_example_json = Column(Text, default="null")
    previous_registered_model_id = Column(String(64), default="")
    deployment_history_json = Column(Text, default="[]")
    replicas = Column(Integer, default=1)
    rate_limit_rpm = Column(Integer, default=60)
    timeout_sec = Column(Integer, default=30)
    auth_mode = Column(String(48), default="Bearer Token")
    created_at = Column(DateTime, default=datetime.utcnow)


class InferenceRequestLog(Base):
    __tablename__ = "inference_logs"

    id = Column(String(64), primary_key=True)
    deployment_id = Column(String(64), index=True, nullable=False)
    batch_id = Column(String(64), index=True, default="")
    request_type = Column(String(16), default="single")
    outcome = Column(String(32), default="succeeded")
    actor = Column(String(120), default="")
    input_json = Column(Text, nullable=False)
    prediction_value = Column(Float, nullable=True)
    registered_model_id = Column(String(64), default="")
    prediction_json = Column(Text, default="{}")
    actual_json = Column(Text, nullable=True)
    actual_value = Column(Float, nullable=True)
    ground_truth_at = Column(DateTime, nullable=True)
    latency_ms = Column(Float, nullable=False)
    batch_latency_ms = Column(Float, nullable=True)
    prediction_count = Column(Integer, default=1)
    success = Column(Integer, default=1)
    error_message = Column(Text, default="")
    created_at = Column(DateTime, default=datetime.utcnow)


class MonitoringConfigEntry(Base):
    __tablename__ = "monitoring_configurations"

    id = Column(String(64), primary_key=True)
    deployment_id = Column(String(64), index=True, default="")
    connection_id = Column(String(64), default="")
    schema_name = Column(String(120), default="main")
    table_name = Column(String(120), default="")
    target_column = Column(String(120), default="")
    psi_threshold = Column(Float, default=0.2)
    ks_alpha = Column(Float, default=0.05)
    frequency = Column(String(24), default="Daily")
    last_run_at = Column(DateTime, nullable=True)
    duration_ms = Column(Integer, nullable=True)
    next_run_at = Column(DateTime, nullable=True)
    last_status = Column(String(40), default="never_run")
    last_error = Column(Text, default="")
    mlflow_sync_status = Column(String(40), default="not_run")
    mlflow_sync_error = Column(Text, default="")
    pending_monitoring_payload_json = Column(Text, default="{}")
    updated_at = Column(DateTime, default=datetime.utcnow)


class MonitoringAlertEntry(Base):
    __tablename__ = "monitoring_alerts"

    id = Column(String(64), primary_key=True)
    deployment_id = Column(String(64), index=True, default="")
    severity = Column(String(24), nullable=False)
    metric = Column(String(48), nullable=False)
    feature = Column(String(80), default="")
    value = Column(Float, default=0.0)
    threshold = Column(Float, default=0.0)
    dedup_key = Column(String(160), index=True, default="")
    message = Column(Text, nullable=False)
    status = Column(String(24), default="Open")
    created_at = Column(DateTime, default=datetime.utcnow)


class McpExecutionLog(Base):
    __tablename__ = "mcp_tool_executions"

    id = Column(String(64), primary_key=True)
    org_id = Column(String(64), default="org-default")
    project_id = Column(String(64), default="proj-default")
    actor = Column(String(120), default="dev-local")
    tool_name = Column(String(100), nullable=False)
    module = Column(String(80), nullable=False)
    execution_mode = Column(String(40), default="mcp_protocol")
    status = Column(String(24), default="completed")
    latency_ms = Column(Integer, default=0)
    arguments_json = Column(Text, default="{}")
    result_json = Column(Text, default="{}")
    error_message = Column(Text, default="")
    summary = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)


class AuditLogEntry(Base):
    __tablename__ = "audit_logs"

    id = Column(String(64), primary_key=True)
    org_id = Column(String(64), default="org-default")
    project_id = Column(String(64), default="proj-default")
    actor = Column(String(120), default="dev-local")
    action = Column(String(80), nullable=False)
    entity_type = Column(String(64), nullable=False)
    entity_id = Column(String(64), default="")
    details = Column(Text, default="")
    created_at = Column(DateTime, default=datetime.utcnow)
