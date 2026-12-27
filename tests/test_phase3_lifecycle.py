"""Phase 3 tests: MLflow registry lifecycle, production eligibility gates, batch inference & rollback."""

from __future__ import annotations

import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _setup_phase3_env(tmp_dir: Path):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from backend.app.core.database import Base, get_db
    from backend.app.main import app
    from backend.app.models.entities import (
        ChampionSelection,
        DatasetSnapshot,
        DeploymentEntry,
        RegisteredModelEntry,
        TrainingRunRecord,
    )

    eng = create_engine(f"sqlite:///{tmp_dir / 'p3.db'}", connect_args={"check_same_thread": False})
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=eng)
    Base.metadata.create_all(bind=eng)

    def override_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_db
    db = SessionLocal()
    try:
        db.add(DatasetSnapshot(
            id="snap_p3", name="snap", version="v1.0", connection_id="conn_p3",
            schema_name="public", table_name="tbl", row_count=50, column_count=2,
            fingerprint_sha256="a" * 64,
        ))
        db.add(TrainingRunRecord(
            id="job_p3", experiment_id="exp_p3", parent_run_id="par_p3", label="P3 Job",
            status="completed", dataset_version="v1.0", dataset_snapshot_id="snap_p3",
            connection_id="conn_p3", schema_name="public", table_name="tbl",
            target_column="y", problem_type="regression", best_model="Ridge",
            best_r2=0.82, best_rmse=1.1, best_mae=0.8,
            payload_json=json.dumps({"models": [{"id": "m1", "runId": "run_elig", "name": "Ridge"}]}),
        ))
        # Ineligible model (not finalized champion)
        db.add(RegisteredModelEntry(
            id="reg_inelig", training_job_id="job_p3", name="demo_model", version="v1",
            experiment_id="exp_p3", run_id="run_other", dataset_version="v1.0",
            algorithm="Linear", alias="Candidate", approval_status="Pending Approval",
            owner="tester", problem_type="regression", target_column="y", artifact_path="",
        ))
        # Eligible model (finalized champion + completed holdout)
        db.add(RegisteredModelEntry(
            id="reg_elig", training_job_id="job_p3", name="demo_model", version="v2",
            experiment_id="exp_p3", run_id="run_elig", dataset_version="v1.0",
            algorithm="Ridge", alias="Champion", approval_status="Approved",
            owner="tester", problem_type="regression", target_column="y", artifact_path="",
        ))
        # Different registered model name (for cross-model rollback test)
        db.add(RegisteredModelEntry(
            id="reg_other_name", training_job_id="job_p3", name="other_model", version="v1",
            experiment_id="exp_p3", run_id="run_elig", dataset_version="v1.0",
            algorithm="Ridge", alias="Production", approval_status="Approved",
            owner="tester", problem_type="regression", target_column="y", artifact_path="",
        ))
        db.add(ChampionSelection(
            id="chp_p3", training_job_id="job_p3", model_run_id="run_elig",
            model_name="Ridge", priority="balanced", approved_by="tester",
            status="Finalized", finalized=1, finalized_at=datetime.utcnow(),
            holdout_status="completed", holdout_evaluated=1,
            holdout_r2=0.80, holdout_metrics_json=json.dumps({"r2": 0.80}),
            holdout_fingerprint="b" * 64, holdout_evaluated_at=datetime.utcnow(),
        ))
        db.add(DeploymentEntry(
            id="dep_p3", name="Prod Endpoint", registered_model_id="reg_elig",
            model_name="demo_model", model_version="v2", environment="Production",
            deployment_type="REST API", serving_mode="mlflow_models_serve",
            status="Running", endpoint_url="http://localhost:8008/api/v1/deployments/dep_p3/predict",
            model_uri="models:/demo_model/2", artifact_path="", input_schema_json=json.dumps(["x1", "x2"]),
        ))
        db.commit()
    finally:
        db.close()

    return app, TestClient(app), eng, SessionLocal


def test_production_eligibility_and_promotion_gates():
    from backend.app.main import app

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        _, client, eng, _ = _setup_phase3_env(Path(td))
        try:
            # 1. Eligibility checks
            e_bad = client.get("/api/v1/models/reg_inelig/eligibility").json()
            assert e_bad["eligible"] is False
            assert e_bad["checks"]["is_finalized_champion"] is False
            assert e_bad["checks"]["holdout_evaluated"] is False

            e_ok = client.get("/api/v1/models/reg_elig/eligibility").json()
            assert e_ok["eligible"] is True
            assert all(e_ok["checks"].values())

            # 2. Invalid alias rejected
            assert client.post("/api/v1/models/reg_elig/promote", json={"alias": "Bogus"}).status_code == 400

            # 3. Ineligible model rejected for Production promotion
            r_block = client.post("/api/v1/models/reg_inelig/promote", json={"alias": "Production"})
            assert r_block.status_code == 409

            # 4. Ineligible model rejected for Production deployment
            r_dep_bad = client.post("/api/v1/deployments", json={
                "registered_model_id": "reg_inelig",
                "name": "Bad Prod",
                "environment": "Production",
            })
            assert r_dep_bad.status_code == 409

            # 5. Unpromoted eligible model still rejected for Production deployment
            r_dep_unpromoted = client.post("/api/v1/deployments", json={
                "registered_model_id": "reg_elig",
                "name": "Not Promoted Yet",
                "environment": "Production",
            })
            assert r_dep_unpromoted.status_code == 409

            # 6. Eligible model CAN promote to Production when MLflow alias succeeds
            mock_client = MagicMock()
            with patch("backend.app.main.MlflowClient", return_value=mock_client):
                r_ok = client.post("/api/v1/models/reg_elig/promote", json={"alias": "Production", "notes": "Gate passed"})
            assert r_ok.status_code == 200
            assert r_ok.json()["alias"] == "Production"
            mock_client.set_registered_model_alias.assert_called_once_with(name="demo_model", alias="Production", version="2")
        finally:
            app.dependency_overrides.clear()
            eng.dispose()


def test_batch_inference_validation_and_rollback_gates():
    from backend.app.main import app
    from backend.app.models.entities import InferenceRequestLog

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        _, client, eng, SessionLocal = _setup_phase3_env(Path(td))
        try:
            # 1. Cross-model rollback rejected
            r_cross = client.post("/api/v1/deployments/dep_p3/rollback", json={"registered_model_id": "reg_other_name"})
            assert r_cross.status_code == 400

            # 2. Ineligible Production rollback rejected
            r_inelig = client.post("/api/v1/deployments/dep_p3/rollback", json={"registered_model_id": "reg_inelig"})
            assert r_inelig.status_code == 409

            # 3. Batch inference rejects missing/unexpected features
            assert client.post("/api/v1/deployments/dep_p3/predict-batch", json={"records": [{"x1": 1.0}]}).status_code == 400
            assert client.post("/api/v1/deployments/dep_p3/predict-batch", json={"records": [{"x1": 1.0, "x2": 2.0, "extra": 3.0}]}).status_code == 400

            # 4. Valid batch routes through MLflow serving_manager.invoke_batch and logs telemetry
            with patch("backend.app.main.serving_manager.invoke_batch", return_value={
                "predictions": [10.5, 21.0],
                "latency_ms": 14.4,
                "serving_uri": "http://127.0.0.1:9999",
            }) as mock_batch:
                r_b = client.post("/api/v1/deployments/dep_p3/predict-batch", json={
                    "records": [{"x1": 1.0, "x2": 2.0}, {"x1": 3.0, "x2": 4.0}]
                })
            assert r_b.status_code == 200
            body = r_b.json()
            assert body["serving_scope"] == "local_subprocess"
            assert body["count"] == 2
            assert body["predictions"] == [10.5, 21.0]
            assert len(body["request_ids"]) == 2
            mock_batch.assert_called_once()

            db = SessionLocal()
            try:
                assert db.query(InferenceRequestLog).filter_by(deployment_id="dep_p3").count() == 2
            finally:
                db.close()

            # 5. Deployment list reports servingScope accurately
            deps = client.get("/api/v1/deployments").json()["deployments"]
            assert deps[0]["servingScope"] == "local_subprocess"
        finally:
            app.dependency_overrides.clear()
            eng.dispose()
