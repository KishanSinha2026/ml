"""Phase 5 & 6 tests: capability registry, honest incremental batch rejection, and SGDRegressor partial_fit."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_capability_registry_endpoint_and_honesty():
    from backend.app.main import app

    client = TestClient(app)
    r = client.get("/api/v1/capabilities")
    assert r.status_code == 200
    data = r.json()
    assert data["serving_scope"] == "local_subprocess"
    # All 6 predictive categories now support MLflow PyFunc serving (transductive algos remain False)
    assert data["categories"]["forecasting"]["available"] is True
    assert data["categories"]["forecasting"]["serving_supported"] is True
    assert data["categories"]["recommendation"]["available"] is True
    assert data["categories"]["recommendation"]["serving_supported"] is True
    assert data["categories"]["regression"]["serving_supported"] is True
    assert data["categories"]["anomaly_detection"]["serving_supported"] is True
    assert data["categories"]["clustering"]["serving_supported"] == data["categories"]["clustering"]["available"]
    assert data["categories"]["association_rules"]["serving_supported"] is False
    by_id = {(a["id"], tuple(a["problem_types"])): a for a in data["algorithms"]}
    assert by_id[("lof", ("anomaly_detection",))]["supports_model_serving"] is False
    assert by_id[("dbscan", ("clustering",))]["supports_model_serving"] is False
    assert by_id[("agglomerative", ("clustering",))]["supports_model_serving"] is False
    algos = {a["id"]: a for a in data["algorithms"] if "regression" in a["problem_types"]}
    assert algos["sgd_regressor"]["supports_incremental_training"] is True
    assert algos["random_forest"]["supports_incremental_training"] is False
    assert algos["gradient_boosting"]["supports_incremental_training"] is False


def test_batch_mode_rejects_non_incremental_estimator():
    from ml_engine.trainer import run_real_training_suite

    rng = np.random.default_rng(42)
    n = 160
    df = pd.DataFrame({
        "x1": rng.normal(0, 1, n),
        "x2": rng.normal(0, 1, n),
        "y": rng.normal(10, 2, n),
    })
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        with pytest.raises(ValueError, match="Incremental batch training is not supported"):
            run_real_training_suite(
                df=df,
                target_column="y",
                selected_columns=["x1", "x2"],
                algorithms=["random_forest"],
                cv_folds=2,
                test_size=0.15,
                val_size=0.15,
                batch_size=64,
                artifact_dir=Path(td),
                mlflow_tracking_uri="",
            )


def test_batch_mode_runs_genuine_sgd_regressor_partial_fit():
    from ml_engine.trainer import run_real_training_suite

    rng = np.random.default_rng(7)
    n = 260
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    y = 3.0 * x1 - 2.0 * x2 + 5.0 + rng.normal(0, 0.2, n)
    df = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        res = run_real_training_suite(
            df=df,
            target_column="y",
            selected_columns=["x1", "x2"],
            algorithms=["sgd_regressor"],
            cv_folds=2,
            test_size=0.15,
            val_size=0.15,
            batch_size=64,
            artifact_dir=Path(td),
            mlflow_tracking_uri="",
        )
        sgd = next(m for m in res["models"] if m["algorithmId"] == "sgd_regressor")
        assert sgd["r2"] > 0.90
        assert sgd["artifactPath"]
        assert Path(sgd["artifactPath"]).exists()
        assert res["engine"] == "scikit-learn-sgd-incremental"
