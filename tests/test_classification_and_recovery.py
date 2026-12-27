"""Tests for classification validation parity, duplicate-job race lock, serving recovery, and scheduler recovery."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_classification_validation_strategy_parity():
    from ml_engine.sklearn_engine import SKLEARN_ERROR, train_classification_suite

    if SKLEARN_ERROR:
        pytest.skip(f"sklearn unavailable: {SKLEARN_ERROR}")

    rng = np.random.default_rng(11)
    n = 120
    dates = pd.date_range("2025-01-01", periods=n, freq="D").astype(str)
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    y = np.where(x1 + 0.5 * x2 > 0, "yes", "no")
    df = pd.DataFrame({
        "event_date": dates,
        "grp": [f"g{i % 6}" for i in range(n)],
        "x1": x1,
        "x2": x2,
        "label": y,
    })

    # 1. Invalid strategy rejected
    with pytest.raises(ValueError, match="Unsupported validation_strategy"):
        train_classification_suite(df, target_column="label", algorithms=["logistic_regression"], validation_strategy="magic_cv")

    # 2. GroupKFold requires explicit group_column
    with pytest.raises(ValueError, match="group_column"):
        train_classification_suite(df, target_column="label", algorithms=["logistic_regression"], validation_strategy="group_kfold")

    # 3. TimeSeriesSplit requires explicit time_column
    with pytest.raises(ValueError, match="time_column"):
        train_classification_suite(df, target_column="label", algorithms=["logistic_regression"], validation_strategy="timeseries_split")

    # 4. Real GroupKFold & TimeSeriesSplit execute cleanly
    res_g = train_classification_suite(
        df, target_column="label", selected_columns=["x1", "x2", "grp", "label"],
        excluded_columns=["grp"], algorithms=["logistic_regression"],
        validation_strategy="group_kfold", group_column="grp", cv_folds=3,
    )
    assert res_g["validation_strategy"] == "group_kfold"

    res_t = train_classification_suite(
        df, target_column="label", selected_columns=["x1", "x2", "event_date", "label"],
        excluded_columns=["event_date"], algorithms=["logistic_regression"],
        validation_strategy="timeseries_split", time_column="event_date", cv_folds=3,
    )
    assert res_t["validation_strategy"] == "timeseries_split"


def test_concurrent_duplicate_training_job_race_prevented():
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from backend.app.core.database import Base, get_db
    import backend.app.main as main_mod
    from backend.app.models.entities import TrainingRunRecord

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        eng = create_engine(f"sqlite:///{Path(td) / 'race.db'}", connect_args={"check_same_thread": False})
        SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=eng)
        Base.metadata.create_all(bind=eng)

        def override_db():
            db = SessionLocal()
            try:
                yield db
            finally:
                db.close()

        main_mod.app.dependency_overrides[get_db] = override_db
        from fastapi import HTTPException
        barrier = threading.Barrier(4)

        def _submit(_i: int):
            try:
                barrier.wait(timeout=5)
            except threading.BrokenBarrierError:
                pass
            db_t = SessionLocal()
            try:
                main_mod.start_training_async(
                    main_mod.TrainRequest(
                        connection_id="c1", table_name="t1", snapshot_id="snap_race",
                        target_column="y", algorithms=["ridge"],
                    ),
                    db_t,
                )
                return 200
            except HTTPException as exc:
                return exc.status_code
            finally:
                db_t.close()

        try:
            with patch("backend.app.main._training_snapshot", return_value=(pd.DataFrame({"x": [1, 2], "y": [3, 4]}), "snap_race", "a" * 64)), \
                 patch("backend.app.main._run_training_job_worker"):
                with ThreadPoolExecutor(max_workers=4) as pool:
                    codes = list(pool.map(_submit, range(4)))
            assert codes.count(200) == 1
            assert codes.count(409) == 3

            db = SessionLocal()
            try:
                assert db.query(TrainingRunRecord).filter_by(dataset_snapshot_id="snap_race").count() == 1
            finally:
                db.close()
        finally:
            main_mod.app.dependency_overrides.clear()
            eng.dispose()


def test_startup_recovers_interrupted_scheduler_and_dead_serving_process():
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from backend.app.core.database import Base
    import backend.app.main as main_mod
    from backend.app.models.entities import DeploymentEntry, MonitoringConfigEntry, TrainingRunRecord

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        eng = create_engine(f"sqlite:///{Path(td) / 'rec.db'}", connect_args={"check_same_thread": False})
        SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=eng)
        Base.metadata.create_all(bind=eng)

        db = SessionLocal()
        try:
            db.add(MonitoringConfigEntry(id="mon_stuck", deployment_id="d1", last_status="running"))
            db.add(TrainingRunRecord(id="job_stuck", label="Stuck", status="running", experiment_id="", parent_run_id="", best_model="", engine="", payload_json="{}"))
            db.add(DeploymentEntry(id="dep_alive", name="Alive", registered_model_id="r1", model_name="m", model_version="v1", environment="Staging", deployment_type="REST API", serving_mode="mlflow_models_serve", status="Running", serving_port=19999, endpoint_url="http://x", artifact_path=""))
            db.add(DeploymentEntry(id="dep_dead", name="Dead", registered_model_id="r1", model_name="m", model_version="v1", environment="Staging", deployment_type="REST API", serving_mode="mlflow_models_serve", status="Running", serving_port=19998, endpoint_url="http://x", artifact_path=""))
            db.commit()
        finally:
            db.close()

        class _FakeResp:
            def __init__(self, code):
                self.status_code = code

        class _FakeClient:
            def __init__(self, *a, **kw):
                pass
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False
            def get(self, url):
                if "19999" in url:
                    return _FakeResp(200)
                raise OSError("connection refused")

        with patch.object(main_mod, "SessionLocal", SessionLocal), \
             patch.object(main_mod, "engine", eng), \
             patch.object(main_mod, "_ensure_schema_columns"), \
             patch.object(main_mod.httpx, "Client", _FakeClient), \
             patch.object(main_mod.threading, "Thread"):
            main_mod.on_startup()

        db = SessionLocal()
        try:
            assert db.get(MonitoringConfigEntry, "mon_stuck").last_status == "interrupted"
            assert db.get(TrainingRunRecord, "job_stuck").status == "interrupted"
            assert db.get(DeploymentEntry, "dep_alive").status == "Running"
            assert db.get(DeploymentEntry, "dep_dead").status == "Stopped"
        finally:
            db.close()
            eng.dispose()
