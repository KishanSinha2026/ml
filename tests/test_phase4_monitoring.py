"""Phase 4 acceptance tests: isolated monitoring configs, thresholds, reference snapshots, drift & alerts across two deployments."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_two_deployments_monitoring_strictly_isolated():
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from backend.app.core.database import Base, get_db
    from backend.app.core.security import compute_file_sha256
    import backend.app.main as main_mod
    from backend.app.models.entities import (
        DatasetSnapshot,
        DeploymentEntry,
        InferenceRequestLog,
        RegisteredModelEntry,
        TrainingRunRecord,
    )

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        tmp = Path(td)
        snap_dir = tmp / "snapshots"
        snap_dir.mkdir(parents=True, exist_ok=True)
        eng = create_engine(f"sqlite:///{tmp / 'p4.db'}", connect_args={"check_same_thread": False})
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

        rng = np.random.default_rng(7)
        df_a = pd.DataFrame({"price": rng.normal(100, 10, 60)})
        df_b = pd.DataFrame({"score": rng.normal(0.5, 0.1, 60)})
        path_a = snap_dir / "snap_a.csv.gz"
        path_b = snap_dir / "snap_b.csv.gz"
        df_a.to_csv(path_a, index=False, compression="gzip")
        df_b.to_csv(path_b, index=False, compression="gzip")

        db = SessionLocal()
        try:
            db.add_all([
                DatasetSnapshot(id="snap_a", name="a", version="v1.0", connection_id="c1", schema_name="public", table_name="t_a", row_count=60, column_count=1, fingerprint_sha256=compute_file_sha256(path_a)),
                DatasetSnapshot(id="snap_b", name="b", version="v1.0", connection_id="c2", schema_name="public", table_name="t_b", row_count=60, column_count=1, fingerprint_sha256=compute_file_sha256(path_b)),
                TrainingRunRecord(id="job_a", experiment_id="exp_a", parent_run_id="pa", label="A", status="completed", dataset_version="v1.0", dataset_snapshot_id="snap_a", connection_id="c1", schema_name="public", table_name="t_a", target_column="y", problem_type="regression", best_model="Ridge", payload_json=json.dumps({"models": [{"runId": "run_a"}]})),
                TrainingRunRecord(id="job_b", experiment_id="exp_b", parent_run_id="pb", label="B", status="completed", dataset_version="v1.0", dataset_snapshot_id="snap_b", connection_id="c2", schema_name="public", table_name="t_b", target_column="y", problem_type="regression", best_model="Ridge", payload_json=json.dumps({"models": [{"runId": "run_b"}]})),
                RegisteredModelEntry(id="rm_a", training_job_id="job_a", name="model_a", version="v1", experiment_id="exp_a", run_id="run_a", algorithm="Ridge", owner="tester", artifact_path=""),
                RegisteredModelEntry(id="rm_b", training_job_id="job_b", name="model_b", version="v1", experiment_id="exp_b", run_id="run_b", algorithm="Ridge", owner="tester", artifact_path=""),
                DeploymentEntry(id="dep_a", name="Dep A", registered_model_id="rm_a", model_name="model_a", model_version="v1", environment="Staging", deployment_type="REST API", status="Running", endpoint_url="http://x/a", artifact_path="", input_schema_json=json.dumps(["price"])),
                DeploymentEntry(id="dep_b", name="Dep B", registered_model_id="rm_b", model_name="model_b", model_version="v1", environment="Staging", deployment_type="REST API", status="Running", endpoint_url="http://x/b", artifact_path="", input_schema_json=json.dumps(["score"])),
            ])
            # Deployment A receives heavily drifted prices (~500 vs ~100 ref)
            for i in range(25):
                db.add(InferenceRequestLog(id=f"la_{i}", deployment_id="dep_a", registered_model_id="rm_a", input_json=json.dumps({"price": 500.0 + i}), prediction_value=10.0, prediction_json="10.0", latency_ms=12.0, success=1))
            # Deployment B receives exact in-distribution reference distribution (zero drift)
            for i in range(60):
                db.add(InferenceRequestLog(id=f"lb_{i}", deployment_id="dep_b", registered_model_id="rm_b", input_json=json.dumps({"score": float(df_b["score"].iloc[i])}), prediction_value=0.5, prediction_json="0.5", latency_ms=5.0, success=1))
            db.commit()
        finally:
            db.close()

        try:
            with patch.object(main_mod, "SNAPSHOTS_DIR", snap_dir), \
                 patch.object(main_mod, "ARTIFACTS_DIR", tmp), \
                 patch("backend.app.main.MlflowClient") as mock_mlf:
                mock_mlf.return_value.get_run.side_effect = RuntimeError("offline in unit test")
                # 1. Save distinct thresholds per deployment
                assert client.post("/api/v1/monitoring/config", json={"deployment_id": "dep_a", "psi_threshold": 0.12, "ks_alpha": 0.01, "frequency": "Hourly"}).status_code == 200
                assert client.post("/api/v1/monitoring/config", json={"deployment_id": "dep_b", "psi_threshold": 0.45, "ks_alpha": 0.05, "frequency": "Weekly"}).status_code == 200

                mon_a = client.get("/api/v1/monitoring?deployment_id=dep_a").json()
                mon_b = client.get("/api/v1/monitoring?deployment_id=dep_b").json()

                # 2. Verify complete isolation of config, features, references, and metrics
                assert mon_a["config"]["psi_threshold"] == 0.12
                assert mon_a["config"]["frequency"] == "Hourly"
                assert mon_b["config"]["psi_threshold"] == 0.45
                assert mon_b["config"]["frequency"] == "Weekly"

                assert [f["feature"] for f in mon_a["drift"]["features"]] == ["price"]
                assert [f["feature"] for f in mon_b["drift"]["features"]] == ["score"]
                assert mon_a["drift"]["features"][0]["status"] == "Drift Detected"
                assert mon_b["drift"]["features"][0]["status"] == "Stable"
                assert mon_a["metrics"]["p50_latency_ms"] == 12.0
                assert mon_b["metrics"]["p50_latency_ms"] == 5.0
                assert mon_a["metrics"]["ground_truth_coverage_pct"] == 0.0

                # 3. Run monitoring check for dep_a with MLflow mocked cleanly; verify alert created only on dep_a
                with patch("backend.app.main.mlflow.set_tracking_uri"), \
                     patch("backend.app.main.mlflow.set_experiment") as mock_exp, \
                     patch("backend.app.main.mlflow.start_run") as mock_run, \
                     patch("backend.app.main.mlflow.log_dict"), \
                     patch("backend.app.main.mlflow.set_tags"), \
                     patch("backend.app.main.mlflow.log_metrics"), \
                     patch("backend.app.main.mlflow.log_metric"), \
                     patch("backend.app.main.mlflow.log_artifact"):
                    mock_exp.return_value.experiment_id = "mon_exp_a"
                    mock_run.return_value.__enter__.return_value.info.run_id = "mon_run_a"
                    chk = client.post("/api/v1/monitoring/run?deployment_id=dep_a")
                assert chk.status_code == 200
                assert chk.json()["new_alerts"] >= 1

                alerts_a = client.get("/api/v1/monitoring?deployment_id=dep_a").json()["alerts"]
                alerts_b = client.get("/api/v1/monitoring?deployment_id=dep_b").json()["alerts"]
                assert len(alerts_a) >= 1
                assert len(alerts_b) == 0

                # 4. Resolve alert cleanly
                aid = alerts_a[0]["id"]
                assert client.post(f"/api/v1/monitoring/alerts/{aid}/resolve").json()["status"] == "Resolved"
        finally:
            main_mod.app.dependency_overrides.clear()
            eng.dispose()
