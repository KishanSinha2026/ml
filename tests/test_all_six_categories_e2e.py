"""End-to-end verification tests across all 6 ML categories: regression, classification+Optuna, clustering, anomaly, forecasting, recommendation."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_category1_regression_e2e():
    from ml_engine.trainer import evaluate_artifact_on_holdout, run_real_training_suite

    rng = np.random.default_rng(1)
    n = 150
    x1, x2 = rng.normal(0, 1, n), rng.normal(0, 1, n)
    df = pd.DataFrame({"x1": x1, "x2": x2, "y": 4.0 * x1 - 2.0 * x2 + 10.0 + rng.normal(0, 0.2, n)})
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        res = run_real_training_suite(
            df, target_column="y", selected_columns=["x1", "x2"], algorithms=["ridge"],
            cv_folds=3, artifact_dir=Path(td), mlflow_tracking_uri="",
        )
        cand = next(m for m in res["models"] if not m["isBaseline"])
        assert cand["r2"] > 0.90
        h = evaluate_artifact_on_holdout(cand["artifactPath"])
        assert h["problem_type"] == "regression"
        assert h["r2"] > 0.90


def test_category2_classification_with_optuna_e2e():
    from ml_engine.sklearn_engine import SKLEARN_ERROR, train_classification_suite
    from ml_engine.trainer import evaluate_artifact_on_holdout

    if SKLEARN_ERROR:
        pytest.skip(f"sklearn unavailable: {SKLEARN_ERROR}")

    rng = np.random.default_rng(2)
    n = 160
    x1, x2 = rng.normal(0, 1, n), rng.normal(0, 1, n)
    y = np.where(x1 + 0.8 * x2 > 0, "yes", "no")
    df = pd.DataFrame({"x1": x1, "x2": x2, "label": y})
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        res = train_classification_suite(
            df, target_column="label", selected_columns=["x1", "x2", "label"],
            algorithms=["logistic_regression"], cv_folds=3, random_seed=42,
            artifact_dir=Path(td), optuna_enabled=True, optuna_trials=3,
        )
        cand = next(m for m in res["models"] if not m["isBaseline"])
        assert cand["metrics"]["f1"] > 0.80
        assert len(cand["optunaTrials"]) == 3
        h = evaluate_artifact_on_holdout(cand["artifactPath"])
        assert h["problem_type"] == "classification"
        assert h["f1"] > 0.80


def test_category3_clustering_e2e():
    try:
        from ml_engine.sklearn_engine import train_clustering_suite
        rng = np.random.default_rng(3)
        c1 = rng.normal(0, 0.3, (40, 2))
        c2 = rng.normal(5, 0.3, (40, 2))
        pts = np.vstack([c1, c2])
        df = pd.DataFrame({"x1": pts[:, 0], "x2": pts[:, 1]})
        res = train_clustering_suite(df, algorithms=["kmeans"], n_clusters=2, random_seed=42)
        assert res["models"][0]["metrics"]["silhouette"] > 0.7
    except (ImportError, OSError, RuntimeError) as exc:
        if "Application Control" in str(exc) or "_hierarchical_fast" in str(exc):
            pytest.skip(f"Windows WDAC blocks sklearn.cluster native DLL: {exc}")
        raise


def test_category4_anomaly_detection_e2e():
    try:
        from ml_engine.sklearn_engine import train_anomaly_suite
        rng = np.random.default_rng(4)
        normal = rng.normal(0, 1, (90, 2))
        outliers = rng.normal(12, 0.5, (10, 2))
        pts = np.vstack([normal, outliers])
        df = pd.DataFrame({"x1": pts[:, 0], "x2": pts[:, 1]})
        res = train_anomaly_suite(df, algorithms=["isolation_forest"], contamination=0.1, random_seed=42)
        assert res["models"][0]["anomalies_detected"] >= 5
    except (ImportError, OSError) as exc:
        if "Application Control" in str(exc) or "_hierarchical_fast" in str(exc):
            pytest.skip(f"Windows WDAC blocks sklearn native DLL: {exc}")
        raise


def test_category5_forecasting_e2e():
    from ml_engine.forecasting import train_forecasting_suite

    dates = pd.date_range("2024-01-01", periods=80, freq="D")
    t = np.arange(80, dtype=float)
    y = 50.0 + 0.8 * t + 5.0 * np.sin(2.0 * np.pi * t / 7.0)
    df = pd.DataFrame({"date": dates.astype(str), "sales": y})
    res = train_forecasting_suite(
        df, time_column="date", target_column="sales",
        algorithms=["ridge_lag", "random_forest_lag"], n_lags=7, horizon=5, cv_folds=3,
    )
    assert res["problem_type"] == "forecasting"
    assert res["validation_strategy"] == "timeseries_split"
    ridge = next(m for m in res["models"] if m["algorithmId"] == "ridge_lag")
    assert ridge["metrics"]["r2"] > 0.85
    assert "smape" in ridge["metrics"]
    assert "mase" in ridge["metrics"]
    assert len(ridge["forecast"]) == 5


def test_category6_recommendation_e2e():
    from ml_engine.recommendation import train_recommendation_suite

    rows = []
    # Two clear user taste clusters so collaborative filtering beats random cleanly
    for u in range(12):
        items = [f"item_{i}" for i in range(6)] if u < 6 else [f"item_{i}" for i in range(6, 12)]
        for it in items:
            rows.append({"user_id": f"u{u}", "item_id": it, "rating": 5.0})
    df = pd.DataFrame(rows)
    res = train_recommendation_suite(
        df, user_column="user_id", item_column="item_id", rating_column="rating",
        algorithms=["item_knn_cosine", "svd_matrix_factorization"], top_k=3, n_factors=4,
    )
    assert res["problem_type"] == "recommendation"
    assert res["evaluated_users"] == 12
    cf = next(m for m in res["models"] if m["algorithmId"] == "item_knn_cosine")
    assert cf["metrics"]["hit_rate_at_k"] >= 0.5
    assert "ndcg_at_k" in cf["metrics"]
    assert "map_at_k" in cf["metrics"]
    assert cf["metrics"]["catalog_coverage"] > 0.0
    assert cf["cold_start_policy"] == "popularity_fallback"


def test_capability_registry_reports_all_six_categories():
    from ml_engine.capabilities import build_capability_registry

    reg = build_capability_registry()
    for cat in ("regression", "classification", "clustering", "anomaly_detection", "forecasting", "recommendation"):
        assert cat in reg["categories"]
    assert reg["categories"]["forecasting"]["available"] is True
    assert reg["categories"]["recommendation"]["available"] is True
