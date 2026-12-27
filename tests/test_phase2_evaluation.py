"""Phase 2 behavioral tests: strict champion lifecycle, locked holdout gate, concurrency, and 3-way split."""

from __future__ import annotations

import json
import pickle
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _make_isolated_env(tmp_dir: Path):
    """Creates an isolated SQLite DB, snapshots dir, and artifacts dir for TestClient."""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from backend.app.core.database import Base, get_db
    from backend.app.main import app, _ensure_schema_columns
    from backend.app.models.entities import TrainingRunRecord

    db_path = tmp_dir / "test_phase2.db"
    test_engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False},
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    Base.metadata.create_all(bind=test_engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    # Create real dummy serving artifact files (strictly NO holdout data in serving bundle)
    art_dir = tmp_dir / "artifacts" / "job_p2"
    eval_dir = art_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    cand_a_path = art_dir / "cand_a.pkl"
    cand_b_path = art_dir / "cand_b.pkl"
    with open(cand_a_path, "wb") as f:
        pickle.dump({"model": "stub_a", "feature_columns": ["x1", "x2"]}, f)
    with open(cand_b_path, "wb") as f:
        pickle.dump({"model": "stub_b", "feature_columns": ["x1", "x2"]}, f)
    with open(eval_dir / "holdout.pkl", "wb") as f:
        pickle.dump({"holdout_df": pd.DataFrame({"x1": [1.0, 2.0], "x2": [3.0, 4.0]}), "holdout_y": np.array([10.0, 20.0])}, f)

    db = TestingSessionLocal()
    try:
        db.add(
            TrainingRunRecord(
                id="job_p2_done",
                experiment_id="exp_p2",
                parent_run_id="parent_p2",
                label="Phase 2 Test Job",
                status="completed",
                dataset_version="v1.0",
                dataset_snapshot_id="snap_p2",
                connection_id="conn_p2",
                schema_name="public",
                table_name="tbl_p2",
                target_column="y",
                problem_type="regression",
                best_model="Candidate A",
                best_r2=0.81,
                best_rmse=1.2,
                best_mae=0.9,
                payload_json=json.dumps({
                    "models": [
                        {"id": "m_a", "runId": "run_cand_a", "name": "Candidate A", "artifactPath": str(cand_a_path), "r2": 0.81},
                        {"id": "m_b", "runId": "run_cand_b", "name": "Candidate B", "artifactPath": str(cand_b_path), "r2": 0.77},
                        {"id": "m_missing", "runId": "run_missing_art", "name": "Missing Artifact", "artifactPath": str(art_dir / "does_not_exist.pkl"), "r2": 0.50},
                    ]
                }),
            )
        )
        db.add(
            TrainingRunRecord(
                id="job_p2_running",
                experiment_id="exp_p2",
                parent_run_id="parent_p2_r",
                label="Still Running Job",
                status="running",
                dataset_version="v1.0",
                dataset_snapshot_id="snap_p2",
                connection_id="conn_p2",
                schema_name="public",
                table_name="tbl_p2",
                target_column="y",
                problem_type="regression",
                best_model="Pending",
                best_r2=None,
                best_rmse=None,
                best_mae=None,
                payload_json=json.dumps({"models": [{"id": "m_r", "runId": "run_r", "name": "Running", "artifactPath": str(cand_a_path)}]}),
            )
        )
        db.commit()
    finally:
        db.close()

    return app, TestClient(app), test_engine, TestingSessionLocal, cand_a_path, eval_dir / "holdout.pkl"


def test_champion_selection_validation_and_lifecycle():
    from backend.app.main import app

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        tmp = Path(td)
        _, client, test_engine, _, cand_a_path, _ = _make_isolated_env(tmp)
        try:
            # 1. Serving artifact must NOT embed holdout data
            with open(cand_a_path, "rb") as f:
                serving_bundle = pickle.load(f)
            assert "holdout_df" not in serving_bundle
            assert "holdout_y" not in serving_bundle

            # 2. Reject missing job
            r = client.post("/api/v1/automl/champion/select", json={
                "training_job_id": "nonexistent",
                "model_run_id": "run_cand_a",
                "model_name": "Candidate A",
            })
            assert r.status_code == 404

            # 3. Reject non-completed job
            r = client.post("/api/v1/automl/champion/select", json={
                "training_job_id": "job_p2_running",
                "model_run_id": "run_r",
                "model_name": "Running",
            })
            assert r.status_code == 409

            # 4. Reject unrelated model_run_id
            r = client.post("/api/v1/automl/champion/select", json={
                "training_job_id": "job_p2_done",
                "model_run_id": "run_from_other_job",
                "model_name": "Impostor",
            })
            assert r.status_code == 400

            # 5. Reject missing artifact file
            r = client.post("/api/v1/automl/champion/select", json={
                "training_job_id": "job_p2_done",
                "model_run_id": "run_missing_art",
                "model_name": "Missing Artifact",
            })
            assert r.status_code == 400

            # 6. Cannot evaluate holdout before selection
            r = client.post("/api/v1/automl/champion/evaluate-holdout?training_job_id=job_p2_done&model_run_id=run_cand_a")
            assert r.status_code == 403

            # 7. Select Candidate A, then switch to Candidate B BEFORE finalization (allowed!)
            r = client.post("/api/v1/automl/champion/select", json={
                "training_job_id": "job_p2_done",
                "model_run_id": "run_cand_a",
                "model_name": "Candidate A",
            })
            assert r.status_code == 200
            assert r.json()["finalized"] is False

            r = client.post("/api/v1/automl/champion/select", json={
                "training_job_id": "job_p2_done",
                "model_run_id": "run_cand_b",
                "model_name": "Candidate B",
            })
            assert r.status_code == 200
            assert r.json()["model_run_id"] == "run_cand_b"

            # 8. Non-champion cannot evaluate holdout
            r = client.post("/api/v1/automl/champion/evaluate-holdout?training_job_id=job_p2_done&model_run_id=run_cand_a")
            assert r.status_code == 403

            # 9. Selected but unfinalized champion cannot evaluate holdout
            r = client.post("/api/v1/automl/champion/evaluate-holdout?training_job_id=job_p2_done&model_run_id=run_cand_b")
            assert r.status_code == 409

            # 10. Cannot finalize wrong candidate
            r = client.post("/api/v1/automl/champion/finalize", json={
                "training_job_id": "job_p2_done",
                "model_run_id": "run_cand_a",
            })
            assert r.status_code == 409

            # 11. Finalize Candidate B (succeeds, replay is idempotent)
            r = client.post("/api/v1/automl/champion/finalize", json={
                "training_job_id": "job_p2_done",
                "model_run_id": "run_cand_b",
            })
            assert r.status_code == 200
            assert r.json()["finalized"] is True
            assert r.json()["idempotent_replay"] is False

            r_replay = client.post("/api/v1/automl/champion/finalize", json={
                "training_job_id": "job_p2_done",
                "model_run_id": "run_cand_b",
            })
            assert r_replay.status_code == 200
            assert r_replay.json()["idempotent_replay"] is True

            # 12. Cannot change champion after finalization
            r = client.post("/api/v1/automl/champion/select", json={
                "training_job_id": "job_p2_done",
                "model_run_id": "run_cand_a",
                "model_name": "Candidate A",
            })
            assert r.status_code == 409

            # 13. Concurrent holdout evaluation executes EXACTLY ONCE
            eval_calls = {"count": 0}
            eval_lock = threading.Lock()

            def fake_eval(_artifact_path: str):
                with eval_lock:
                    eval_calls["count"] += 1
                time.sleep(0.05)
                return {
                    "r2": 0.7421,
                    "adjusted_r2": 0.7102,
                    "mse": 2.25,
                    "rmse": 1.5,
                    "mae": 1.1,
                    "n_rows": 2,
                    "note": "Evaluated on the untouched locked holdout test split.",
                }

            with patch("backend.app.main.evaluate_artifact_on_holdout", side_effect=fake_eval), \
                 patch("backend.app.main._log_holdout_metrics_to_mlflow", return_value=False):
                def _call_eval(_i: int):
                    return client.post(
                        "/api/v1/automl/champion/evaluate-holdout?training_job_id=job_p2_done&model_run_id=run_cand_b"
                    )

                with ThreadPoolExecutor(max_workers=5) as pool:
                    responses = list(pool.map(_call_eval, range(5)))

            assert all(resp.status_code == 200 for resp in responses)
            assert eval_calls["count"] == 1
            replays = [resp.json()["idempotent_replay"] for resp in responses]
            assert replays.count(False) == 1
            assert replays.count(True) == 4
            assert all(len(resp.json()["holdout_fingerprint"]) == 64 for resp in responses)

            # 14. Alternative candidate blocked after holdout consumption
            r = client.post("/api/v1/automl/champion/evaluate-holdout?training_job_id=job_p2_done&model_run_id=run_cand_a")
            assert r.status_code == 403

            r = client.post("/api/v1/automl/champion/select", json={
                "training_job_id": "job_p2_done",
                "model_run_id": "run_cand_a",
                "model_name": "Candidate A",
            })
            assert r.status_code == 409

            # 15. GET state returns exact persisted lifecycle
            st = client.get("/api/v1/automl/champion/job_p2_done")
            assert st.status_code == 200
            body = st.json()
            assert body["finalized"] is True
            assert body["holdout_status"] == "completed"
            assert body["holdout_consumed"] is True
            assert body["holdout_metrics"]["r2"] == 0.7421
        finally:
            app.dependency_overrides.clear()
            test_engine.dispose()


def test_holdout_failure_persists_explicit_failed_state():
    from backend.app.main import app

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        tmp = Path(td)
        _, client, test_engine, _, _, _ = _make_isolated_env(tmp)
        try:
            client.post("/api/v1/automl/champion/select", json={
                "training_job_id": "job_p2_done",
                "model_run_id": "run_cand_a",
                "model_name": "Candidate A",
            })
            client.post("/api/v1/automl/champion/finalize", json={
                "training_job_id": "job_p2_done",
                "model_run_id": "run_cand_a",
            })

            with patch("backend.app.main.evaluate_artifact_on_holdout", side_effect=RuntimeError("corrupt holdout pickle")):
                r = client.post("/api/v1/automl/champion/evaluate-holdout?training_job_id=job_p2_done&model_run_id=run_cand_a")
            assert r.status_code == 400
            assert "corrupt holdout pickle" in r.json()["detail"]

            st = client.get("/api/v1/automl/champion/job_p2_done").json()
            assert st["holdout_status"] == "failed"
            assert st["holdout_consumed"] is False
            assert "corrupt holdout pickle" in st["holdout_error"]
        finally:
            app.dependency_overrides.clear()
            test_engine.dispose()


def test_classification_strict_three_way_stratified_split():
    from ml_engine.sklearn_engine import SKLEARN_ERROR, train_classification_suite

    if SKLEARN_ERROR:
        pytest.skip(f"scikit-learn blocked/unavailable in this environment: {SKLEARN_ERROR}")

    rng = np.random.default_rng(42)
    n = 120
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    y = np.where(x1 + 0.6 * x2 > 0, "yes", "no")
    df = pd.DataFrame({"x1": x1, "x2": x2, "label": y})

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True):
        res = train_classification_suite(
            df=df,
            target_column="label",
            selected_columns=["x1", "x2", "label"],
            algorithms=["logistic_regression"],
            test_size=0.2,
            cv_folds=3,
            random_seed=42,
        )
    assert res["evaluation_partition"] == "validation"
    assert res["holdout_locked"] is True
    assert res["train_rows"] > 0
    assert res["val_rows"] > 0
    assert res["holdout_rows"] > 0
    assert res["train_rows"] + res["val_rows"] + res["holdout_rows"] == n
    for m in res["models"]:
        assert m["metrics"]["evaluation_partition"] == "validation"
