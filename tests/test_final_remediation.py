"""
ProvAI AutoML — Final Remediation Test Suite.

Tests:
  1. Safe AST derived-expression parser (valid ops, div-by-zero, leakage blocked, code exec blocked).
  2. All 7 real scikit-learn feature selection methods (regression & classification) + unsupported rejection.
  3. Real PCA explained variance ratios.
  4. Immutable dataset snapshot lineage (mutating source table does NOT alter monitoring reference).
  5. Real ground-truth feedback & live performance drift gating (< 5 rows -> insufficient_ground_truth).
  6. Dedicated MLflow monitoring runs (never overwrites training run metrics).
  7. Real MLflow models serve subprocess startup, /ping, /invocations prediction, invalid payload, stop, & rollback.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml_engine.feature_engineering import (
    SUPPORTED_SELECTION_METHODS,
    compute_pca_preview,
    run_feature_selection,
    validate_and_apply_expression,
)


def _sample_df(n: int = 120, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(10, 3, size=n)
    x2 = x1 * 1.9 + rng.normal(0, 0.3, size=n)  # collinear with x1
    x3 = rng.normal(0, 1, size=n)
    const = np.ones(n)
    zone = rng.choice(["A", "B", "C"], size=n)
    y = 4.0 * x1 + 2.5 * x3 + rng.normal(0, 1.0, size=n)
    y_cls = np.where(x1 + x3 > 10, "Yes", "No")
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "const": const, "zone": zone, "y": y, "y_cls": y_cls})


def test_safe_expression_parser_valid_and_security_blocks():
    df = _sample_df(40)
    ser, meta = validate_and_apply_expression(df, "ratio_x1_x3", "x1 / (abs(x3) + 1)", target_column="y")
    assert len(ser) == 40
    assert meta["valid_count"] == 40
    assert meta["referenced_columns"] == ["x1", "x3"]

    # Division by zero yields NaN rather than crashing
    df_zero = df.copy()
    df_zero.loc[0, "x3"] = 0.0
    s_div, m_div = validate_and_apply_expression(df_zero, "div_zero", "x1 / x3", target_column="y")
    assert pd.isna(s_div.iloc[0]) and m_div["nan_count"] >= 1

    # Arbitrary code execution MUST be blocked
    for bad in ["__import__('os').system('echo hi')", "eval('1+1')", "x1.__class__", "y * 2", "missing_col + 1"]:
        with pytest.raises(ValueError):
            validate_and_apply_expression(df, "bad_feat", bad, target_column="y")

    # Duplicate column name blocked
    with pytest.raises(ValueError):
        validate_and_apply_expression(df, "x1", "x3 + 1", target_column="y")


def test_all_seven_feature_selection_methods():
    df = _sample_df(120)
    try:
        for method in SUPPORTED_SELECTION_METHODS:
            r_reg = run_feature_selection(df, "y", method=method, problem_type="regression", excluded_columns=["y_cls"], k=2)
            assert r_reg["original_count"] == 4
            assert 1 <= r_reg["selected_count"] <= 4
            assert len(r_reg["selected_features"]) + len(r_reg["removed_features"]) == 4

            r_cls = run_feature_selection(df, "y_cls", method=method, problem_type="classification", excluded_columns=["y"], k=2)
            assert 1 <= r_cls["selected_count"] <= 4
    except RuntimeError as exc:
        if "Application Control" in str(exc) or "_seq_dataset" in str(exc):
            pytest.skip(f"scikit-learn DLL blocked by Windows OS policy: {exc}")
        raise

    with pytest.raises(ValueError, match="Unsupported feature selection method"):
        run_feature_selection(df, "y", method="nonexistent_magic_selector")


def test_real_pca_preview():
    df = _sample_df(100)
    try:
        res = compute_pca_preview(df, target_column="y", excluded_columns=["y_cls", "const"], n_components=2)
    except RuntimeError as exc:
        if "Application Control" in str(exc) or "_seq_dataset" in str(exc):
            pytest.skip(f"scikit-learn DLL blocked by Windows OS policy: {exc}")
        raise
    assert res["n_components"] == 2
    assert len(res["components"]) == 2
    assert 50.0 < res["total_explained_pct"] <= 100.0


def test_snapshot_lineage_feedback_and_dedicated_monitoring_run(monkeypatch):
    import mlflow
    from sqlalchemy import create_engine, text

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        td_path = Path(td)
        app_db = td_path / "app.db"
        mlflow_db = td_path / "mlflow.db"
        monkeypatch.setenv("DATABASE_URL", f"sqlite:///{app_db.as_posix()}")
        monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{mlflow_db.as_posix()}")

        import importlib
        import backend.app.core.config as cfg_mod
        import backend.app.core.database as db_mod
        import backend.app.main as main_mod
        importlib.reload(cfg_mod)
        importlib.reload(db_mod)
        import backend.app.models.entities as entities
        importlib.reload(entities)
        importlib.reload(main_mod)

        from fastapi.testclient import TestClient

        monkeypatch.setattr(main_mod, "SNAPSHOTS_DIR", td_path)
        monkeypatch.setattr(main_mod, "ARTIFACTS_DIR", td_path)
        with TestClient(main_mod.app) as c:
            df = _sample_df(100)[["x1", "x3", "zone", "y"]]
            up = c.post(
                "/api/v1/connections/upload-csv",
                files={"file": ("lineage_test.csv", df.to_csv(index=False).encode("utf-8"), "text/csv")},
                data={"table_name": "lineage_test"},
            )
            assert up.status_code == 200, up.text
            cid, tbl = up.json()["connection_id"], up.json()["table_name"]

            # Train — auto-creates immutable snapshot!
            tr = c.post("/api/v1/automl/train", json={
                "connection_id": cid, "table_name": tbl, "target_column": "y",
                "algorithms": ["linear_regression", "ridge"], "cv_folds": 3, "run_label": "lineage_run",
            })
            assert tr.status_code == 200, tr.text
            snap_id = tr.json()["dataset_snapshot_id"]
            assert snap_id.startswith("snap_")
            top = next(m for m in tr.json()["models"] if m["algorithmId"] == "ridge")

            # Deploy the registered PyFunc without its local training bundle
            reg = c.post("/api/v1/models/register", json={
                "training_job_id": tr.json()["job_id"], "run_id": top["runId"],
                "model_name": "lineage_price_model", "alias": "Candidate",
            })
            assert reg.status_code == 200, reg.text
            Path(top["artifactPath"]).unlink()
            dep = c.post("/api/v1/deployments", json={
                "registered_model_id": reg.json()["id"], "name": "lineage-dep",
                "serving_mode": "mlflow_models_serve",
            })
            assert dep.status_code == 200, dep.text
            dep_id = dep.json()["id"]

            # Mutate the SOURCE table after training!
            eng = create_engine(os.environ["DATABASE_URL"])
            with eng.begin() as conn:
                conn.execute(text(f'UPDATE "{tbl}" SET x1 = 999999.0'))

            # Predict & confirm < 5 ground-truth rows reports insufficient_ground_truth
            req_ids = []
            for i in range(5):
                pr = c.post(f"/api/v1/deployments/{dep_id}/predict", json={"features": {"x1": 10.0 + i, "x3": 0.5, "zone": "A"}})
                assert pr.status_code == 200, pr.text
                req_ids.append((pr.json()["request_id"], 4.0 * (10.0 + i) + 1.25))

            mon_before = c.get(f"/api/v1/monitoring?deployment_id={dep_id}").json()
            # Drift reference uses the immutable 70% training partition (70 of 100 rows), NOT mutated source rows!
            assert mon_before["drift"]["reference_rows"] == 70
            assert mon_before["drift"].get("reference_scope") in (None, "training_partition")
            assert mon_before["performance_drift"]["status"] == "insufficient_ground_truth"

            # Record 5 real ground-truth outcomes
            for rid, actual in req_ids:
                fb = c.post(f"/api/v1/deployments/{dep_id}/feedback", json={"request_id": rid, "actual_value": actual})
                assert fb.status_code == 200, fb.text

            mon_after = c.get(f"/api/v1/monitoring?deployment_id={dep_id}").json()
            assert mon_after["performance_drift"]["status"] == "evaluated"
            assert mon_after["performance_drift"]["r2"] > 0.8

            # Run monitoring check -> creates DEDICATED MLflow monitoring experiment!
            chk = c.post(f"/api/v1/monitoring/run?deployment_id={dep_id}")
            assert chk.status_code == 200, chk.text
            mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
            exps = [e.name for e in mlflow.tracking.MlflowClient().search_experiments()]
            assert any("provai_monitoring_lineage_price_model" in n for n in exps), f"Missing dedicated monitoring exp in {exps}"

            # Stop deployment rejects inference with 503
            st_stop = c.post(f"/api/v1/deployments/{dep_id}/status?status=Stopped")
            assert st_stop.status_code == 200
            assert c.post(f"/api/v1/deployments/{dep_id}/predict", json={"features": {"x1": 10.0, "x3": 0.5, "zone": "A"}}).status_code == 503


def test_fold_derived_features_replay_on_raw_rows():
    from ml_engine.feature_engineering import FittedFeatures
    frame = _sample_df(60)
    raw = frame[["x1", "x3", "zone"]]
    settings = {"derived": [{"name": "product", "formula": "x1 * x3"}], "target": "y"}
    fitted = FittedFeatures(["x1", "x3"], ["zone"], {}, settings)
    fitted.fit(raw.iloc[:40], frame.y.iloc[:40])
    assert "product" in fitted.output_feature_names
    assert "product" not in raw
    batch = fitted.transform(raw.iloc[40:])
    np.testing.assert_allclose(batch[0], fitted.transform(raw.iloc[[40]])[0])
    with pytest.raises(ValueError):
        FittedFeatures(["x1"], [], {}, {"selection": "unknown"}).fit(raw[["x1"]], frame.y)


def test_registered_pyfunc_runtime_without_training_pickle(tmp_path, monkeypatch):
    # A real, deliberately selected NumPy estimator isolates MLflow serving
    # from availability of third-party classifier and selector binaries.
    import mlflow
    from backend.app.services import mlflow_serving
    from ml_engine.feature_engineering import FittedFeatures
    from ml_engine.sklearn_engine import log_mlflow_pyfunc_model
    from ml_engine.trainer import _RidgeModel

    monkeypatch.setattr(mlflow_serving, "DATA_DIR", tmp_path)
    tracking = "sqlite:///" + (tmp_path / "tracking.db").as_posix()
    old_tracking = mlflow.get_tracking_uri()
    manager = mlflow_serving.MlflowServingManager()
    frame = _sample_df(60)
    raw = frame[["x1", "x3"]]
    prep = FittedFeatures(list(raw), [], {}, {"derived": [{"name": "product", "formula": "x1*x3"}]})
    matrix = prep.fit_transform(raw, frame.y)
    try:
        mlflow.set_tracking_uri(tracking)
        eid = mlflow.create_experiment("serving", artifact_location=(tmp_path / "models").as_uri())
        versions = []
        for alpha in (0.1, 100.0):
            model = _RidgeModel(alpha).fit(matrix, frame.y.to_numpy())
            with mlflow.start_run(experiment_id=eid, log_system_metrics=False) as run:
                uri = log_mlflow_pyfunc_model(
                    {"preprocessor": prep, "model": model, "feature_columns": list(raw)}, raw.head(3)
                )
                version = mlflow.register_model(uri, "runtime_test")
                versions.append((f"models:/runtime_test/{version.version}", model.predict(matrix[:1])[0]))
                print(eid, run.info.run_id, version.version)
        assert not np.isclose(versions[0][1], versions[1][1])
        for uri, expected in [*versions, versions[0]]:
            srv = manager.start_server("test", uri, tracking, ready_timeout_sec=90)
            assert manager.check_health("test")["running"]
            assert srv["smoke_result"]["predictions"]
            result = manager.invoke("test", raw.iloc[0].to_dict(), rate_limit_rpm=1)
            print(uri, result)
            np.testing.assert_allclose(result["prediction"], expected)
            with pytest.raises(PermissionError):
                manager.invoke("test", raw.iloc[0].to_dict(), rate_limit_rpm=1)
        with pytest.raises(ValueError, match="payload exceeds"):
            manager.invoke("test", {"x1": "x" * 140000})
        with pytest.raises(mlflow.exceptions.MlflowException):
            manager.start_server("test", "models:/runtime_test/9999", tracking)
        assert manager.check_health("test")["running"]
        manager._terminate(manager._servers["test"].process)
        assert not manager.check_health("test")["running"]
        with pytest.raises(RuntimeError, match="not running"):
            manager.invoke("test", raw.iloc[0].to_dict())
    finally:
        manager.stop_all()
        mlflow.set_tracking_uri(old_tracking)
