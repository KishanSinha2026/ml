"""Targeted final remediation tests covering all 6 remaining gaps."""

from __future__ import annotations

import json
import pickle
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_classification_holdout_persistence_evaluation_and_no_overlap_fallback():
    from ml_engine.sklearn_engine import SKLEARN_ERROR, train_classification_suite
    from ml_engine.trainer import evaluate_artifact_on_holdout

    if SKLEARN_ERROR:
        pytest.skip(f"sklearn unavailable: {SKLEARN_ERROR}")

    # 1. Tiny dataset MUST raise ValueError (no identical train==val fallback!)
    tiny_df = pd.DataFrame({
        "x1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        "y": ["a", "a", "a", "a", "b", "b", "b", "b"],
    })
    with pytest.raises(ValueError, match="independent stratified"):
        train_classification_suite(tiny_df, target_column="y", algorithms=["logistic_regression"], test_size=0.25)

    # 2. Valid dataset persists separate eval/holdout.pkl + training reference + holdout-free serving bundle
    rng = np.random.default_rng(123)
    n = 150
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    y = np.where(x1 + 0.5 * x2 > 0, "pos", "neg")
    df = pd.DataFrame({"x1": x1, "x2": x2, "label": y})

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        art_dir = Path(td)
        res = train_classification_suite(
            df,
            target_column="label",
            selected_columns=["x1", "x2", "label"],
            algorithms=["logistic_regression"],
            test_size=0.2,
            cv_folds=3,
            random_seed=42,
            artifact_dir=art_dir,
        )
        assert Path(res["eval_holdout_path"]).exists()
        assert Path(res["train_reference_path"]).exists()
        # Training-partition reference size must equal train_rows (NOT full n!)
        ref_df = pd.read_csv(res["train_reference_path"], compression="gzip")
        assert len(ref_df) == res["train_rows"]
        assert len(ref_df) < n

        cand = next(m for m in res["models"] if not m["isBaseline"])
        with open(cand["artifactPath"], "rb") as f:
            bundle = pickle.load(f)
        assert "holdout_df" not in bundle and "holdout_y" not in bundle

        # Real classification holdout evaluation
        h = evaluate_artifact_on_holdout(cand["artifactPath"])
        assert h["problem_type"] == "classification"
        assert h["n_rows"] == res["holdout_rows"]
        for k in ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "mcc", "confusion_matrix"):
            assert k in h
        assert h["accuracy"] > 0.70


def test_validation_strategies_genuine_execution_and_guards():
    from ml_engine.trainer import run_real_training_suite

    rng = np.random.default_rng(7)
    n = 120
    dates = pd.date_range("2025-01-01", periods=n, freq="D")
    df = pd.DataFrame({
        "event_date": dates.astype(str),
        "grp": [f"g{i % 6}" for i in range(n)],
        "x1": rng.normal(0, 1, n),
        "x2": rng.normal(0, 1, n),
    })
    df["y"] = 2.0 * df["x1"] - df["x2"] + rng.normal(0, 0.3, n)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        # group_kfold requires group_column
        with pytest.raises(ValueError, match="group_column"):
            run_real_training_suite(df, target_column="y", selected_columns=["x1", "x2"], algorithms=["ridge"], validation_strategy="group_kfold", cv_folds=3, artifact_dir=Path(td), mlflow_tracking_uri="")
        # timeseries_split requires time_column
        with pytest.raises(ValueError, match="time_column"):
            run_real_training_suite(df, target_column="y", selected_columns=["x1", "x2"], algorithms=["ridge"], validation_strategy="timeseries_split", cv_folds=3, artifact_dir=Path(td), mlflow_tracking_uri="")
        # Genuine GroupKFold runs cleanly
        res_g = run_real_training_suite(df, target_column="y", selected_columns=["x1", "x2", "grp"], excluded_columns=["grp"], algorithms=["ridge"], validation_strategy="group_kfold", group_column="grp", cv_folds=3, artifact_dir=Path(td), mlflow_tracking_uri="")
        assert res_g["models"][0]["r2"] > 0.85
        # Genuine TimeSeriesSplit runs cleanly & produces training-partition reference
        res_t = run_real_training_suite(df, target_column="y", selected_columns=["x1", "x2", "event_date"], excluded_columns=["event_date"], algorithms=["ridge"], validation_strategy="timeseries_split", time_column="event_date", cv_folds=3, artifact_dir=Path(td), mlflow_tracking_uri="")
        assert res_t["models"][0]["r2"] > 0.85
        ref_t = pd.read_csv(res_t["models"][0]["trainReferencePath"], compression="gzip")
        assert len(ref_t) < n


def test_mlflow_registration_approval_separation_and_alias_gates():
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from backend.app.core.database import Base, get_db
    import backend.app.main as main_mod
    from backend.app.models.entities import (
        ChampionSelection,
        DatasetSnapshot,
        RegisteredModelEntry,
        TrainingRunRecord,
    )

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        eng = create_engine(f"sqlite:///{Path(td) / 'life.db'}", connect_args={"check_same_thread": False})
        SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=eng)
        Base.metadata.create_all(bind=eng)

        def override_db():
            db = SessionLocal()
            try:
                yield db
            finally:
                db.close()

        main_mod.app.dependency_overrides[get_db] = override_db
        client = TestClient(main_mod.app)

        db = SessionLocal()
        try:
            db.add(DatasetSnapshot(id="s1", name="s", version="v1.0", connection_id="c1", schema_name="public", table_name="t1", row_count=50, column_count=2, fingerprint_sha256="a" * 64))
            db.add(TrainingRunRecord(id="j1", experiment_id="e1", parent_run_id="p1", label="J1", status="completed", dataset_snapshot_id="s1", connection_id="c1", schema_name="public", table_name="t1", target_column="y", problem_type="regression", best_model="Ridge", payload_json=json.dumps({"models": [{"runId": "r1", "name": "Ridge", "pyfuncUri": "runs:/r1/pyfunc_model"}]})))
            db.add(ChampionSelection(id="ch1", training_job_id="j1", model_run_id="r1", model_name="Ridge", approved_by="op", status="Finalized", finalized=1, holdout_status="completed", holdout_evaluated=1, holdout_r2=0.72, holdout_metrics_json=json.dumps({"r2": 0.72}), holdout_fingerprint="c" * 64, holdout_evaluated_at=datetime.utcnow()))
            db.add(RegisteredModelEntry(id="rm1", training_job_id="j1", name="m_reg", version="v1", experiment_id="e1", run_id="r1", algorithm="Ridge", alias="Champion", approval_status="Pending Approval", owner="op", artifact_path="", problem_type="regression", target_column="y"))
            db.commit()
        finally:
            db.close()

        try:
            # 1. Direct registration under Production alias prohibited
            r_dir = client.post("/api/v1/models/register", json={"training_job_id": "j1", "run_id": "r1", "model_name": "m_reg", "alias": "Production"})
            assert r_dir.status_code == 400

            # 2. Cannot promote to Production before explicit approval
            r_unapp = client.post("/api/v1/models/rm1/promote", json={"alias": "Production"})
            assert r_unapp.status_code == 409
            assert "approval" in r_unapp.json()["detail"].lower()

            # 3. Separate explicit approval endpoint unlocks promotion
            r_app = client.post("/api/v1/models/rm1/approve", json={"alias": "Approved", "notes": "Reviewed holdout"})
            assert r_app.status_code == 200
            assert r_app.json()["approval_status"] == "Approved"

            # 4. Now Production promotion succeeds when MLflow alias succeeds
            mock_c = MagicMock()
            with patch("backend.app.main.MlflowClient", return_value=mock_c):
                r_pro = client.post("/api/v1/models/rm1/promote", json={"alias": "Production"})
            assert r_pro.status_code == 200

            # 5. Stale local alias mismatch blocks Production deployment
            mock_rm = MagicMock()
            mock_rm.aliases = {"Production": "99"}  # mismatch!
            mock_c.get_registered_model.return_value = mock_rm
            with patch("backend.app.main.MlflowClient", return_value=mock_c), \
                 patch("backend.app.services.mlflow_service._tracking_uri_reachable", return_value=(True, None)):
                r_stale = client.post("/api/v1/deployments", json={"registered_model_id": "rm1", "name": "Stale Prod", "environment": "Production"})
            assert r_stale.status_code == 409
            assert "alias" in r_stale.json()["detail"].lower()
        finally:
            main_mod.app.dependency_overrides.clear()
            eng.dispose()


def test_local_job_retry_and_duplicate_active_guard():
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from backend.app.core.database import Base, get_db
    import backend.app.main as main_mod
    from backend.app.models.entities import TrainingRunRecord

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        eng = create_engine(f"sqlite:///{Path(td) / 'jobs.db'}", connect_args={"check_same_thread": False})
        SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=eng)
        Base.metadata.create_all(bind=eng)

        def override_db():
            db = SessionLocal()
            try:
                yield db
            finally:
                db.close()

        main_mod.app.dependency_overrides[get_db] = override_db
        client = TestClient(main_mod.app)

        db = SessionLocal()
        try:
            db.add(TrainingRunRecord(
                id="job_active", label="Active", status="running", dataset_snapshot_id="snap_dup",
                connection_id="c1", schema_name="public", table_name="t1", target_column="y",
                experiment_id="", parent_run_id="", best_model="", engine="", payload_json="{}",
            ))
            db.add(TrainingRunRecord(
                id="job_int", label="Interrupted", status="interrupted", dataset_snapshot_id="snap_r",
                connection_id="c1", schema_name="public", table_name="t1", target_column="y",
                experiment_id="", parent_run_id="", best_model="", engine="",
                config_json=json.dumps({
                    "connection_id": "c1", "table_name": "t1", "snapshot_id": "snap_r",
                    "target_column": "y", "algorithms": ["ridge"],
                }),
                payload_json="{}",
            ))
            db.commit()
        finally:
            db.close()

        try:
            # 1. Duplicate active job on same snapshot+target rejected (409)
            with patch("backend.app.main._training_snapshot", return_value=(pd.DataFrame({"x": [1, 2], "y": [3, 4]}), "snap_dup", "a" * 64)):
                r_dup = client.post("/api/v1/automl/train/start", json={
                    "connection_id": "c1", "table_name": "t1", "snapshot_id": "snap_dup",
                    "target_column": "y", "algorithms": ["ridge"],
                })
            assert r_dup.status_code == 409

            # 2. Cannot retry active job
            assert client.post("/api/v1/automl/train/job_active/retry").status_code == 409

            # 3. Retry interrupted job re-queues cleanly using persisted config
            with patch("backend.app.main._training_snapshot", return_value=(pd.DataFrame({"x": [1, 2], "y": [3, 4]}), "snap_r", "b" * 64)), \
                 patch("backend.app.main.threading.Thread") as mock_thr:
                r_ret = client.post("/api/v1/automl/train/job_int/retry")
            assert r_ret.status_code == 200
            assert r_ret.json()["snapshot_id"] == "snap_r"
            mock_thr.return_value.start.assert_called_once()
        finally:
            main_mod.app.dependency_overrides.clear()
            eng.dispose()


def test_canonical_holdout_fingerprint_blocks_reordered_cross_job_reuse():
    from ml_engine.trainer import compute_canonical_holdout_fingerprint

    df1 = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": ["x", "y", "z"]})
    y1 = np.array([10.0, 20.0, 30.0])
    # Reorder BOTH rows and columns!
    df2 = df1.iloc[[2, 0, 1]][["b", "a"]].reset_index(drop=True)
    y2 = y1[[2, 0, 1]]
    assert compute_canonical_holdout_fingerprint(df1, y1) == compute_canonical_holdout_fingerprint(df2, y2)

    # Different observation value MUST produce a different fingerprint
    df3 = df1.copy()
    df3.loc[0, "a"] = 999.0
    assert compute_canonical_holdout_fingerprint(df1, y1) != compute_canonical_holdout_fingerprint(df3, y1)
