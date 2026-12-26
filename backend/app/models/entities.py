from datetime import datetime
from sqlalchemy import Column, DateTime, Float, Integer, String, Text
from ..core.database import Base


class SalesCustomerRow(Base):
    __tablename__ = "sales_customers"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    customer_id = Column(String(32), index=True, nullable=False)
    age = Column(Integer, nullable=False)
    region = Column(String(32), nullable=False)
    contract_type = Column(String(32), nullable=False)
    monthly_charges = Column(Float, nullable=True)
    support_tickets = Column(Integer, nullable=True)
    churned = Column(String(8), nullable=False)
    tenure_months = Column(Integer, nullable=False)


class TrainingRunRecord(Base):
    __tablename__ = "training_jobs"

    id = Column(String(64), primary_key=True)
    label = Column(String(200), nullable=False)
    experiment_id = Column(String(64), nullable=False)
    parent_run_id = Column(String(64), nullable=False)
    dataset_version = Column(String(32), default="v1.0")
    feature_count = Column(Integer, default=6)
    excluded_columns_json = Column(Text, default="[]")
    duration_ms = Column(Integer, default=0)
    best_model = Column(String(80), nullable=False)
    best_r2 = Column(Float, nullable=False)
    best_rmse = Column(Float, nullable=False)
    best_mae = Column(Float, nullable=False)
    generalization_gap = Column(Float, default=0.0)
    cv_std = Column(Float, default=0.0)
    notes = Column(Text, default="")
    mlflow_enabled = Column(Integer, default=0)
    payload_json = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)


class McpExecutionLog(Base):
    __tablename__ = "mcp_tool_executions"

    id = Column(String(64), primary_key=True)
    tool_name = Column(String(100), nullable=False)
    module = Column(String(80), nullable=False)
    status = Column(String(24), default="completed")
    latency_ms = Column(Integer, default=0)
    summary = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
