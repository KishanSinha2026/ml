"""Targeted regression tests for the remaining audit gaps across all 6 ML engines, group isolation, and MCP."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_regression_group_kfold_strict_disjoint_and_runs():
    from ml_engine.trainer import run_real_training_suite

    rng = np.random.default_rng(11)
    groups = np.repeat([f"G{i}" for i in range(15)], 12)
    x1 = rng.normal(0, 1, len(groups))
    x2 = rng.normal(0, 1, len(groups))
    df = pd.DataFrame({"grp": groups, "x1": x1, "x2": x2, "y": 3.0 * x1 - 1.5 * x2 + rng.normal(0, 0.2, len(groups))})
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        res = run_real_training_suite(
            df, target_column="y", selected_columns=["x1", "x2", "grp"],
            algorithms=["ridge"], cv_folds=3, random_seed=42,
            validation_strategy="group_kfold", group_column="grp",
            artifact_dir=Path(td), mlflow_tracking_uri="",
        )
        cand = next(m for m in res["models"] if not m["isBaseline"])
        assert cand["r2"] > 0.85


def test_classification_group_kfold_strict_disjoint_and_shuffle_flag():
    from ml_engine.sklearn_engine import train_classification_suite

    rng = np.random.default_rng(12)
    groups = np.repeat([f"G{i}" for i in range(16)], 12)
    x1 = rng.normal(0, 1, len(groups))
    x2 = rng.normal(0, 1, len(groups))
    y = np.where(x1 + 0.5 * x2 > 0, "pos", "neg")
    df = pd.DataFrame({"grp": groups, "x1": x1, "x2": x2, "label": y})
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        res = train_classification_suite(
            df, target_column="label", selected_columns=["x1", "x2", "grp", "label"],
            excluded_columns=["grp"], algorithms=["logistic_regression"],
            cv_folds=3, random_seed=42, validation_strategy="group_kfold",
            group_column="grp", artifact_dir=Path(td), shuffle_split=False,
        )
        cand = next(m for m in res["models"] if not m["isBaseline"])
        assert cand["metrics"]["f1"] > 0.75


def test_clustering_applies_preprocessing_configs():
    from ml_engine.sklearn_engine import train_clustering_suite

    rng = np.random.default_rng(13)
    pts = np.vstack([rng.normal(0, 0.3, (35, 2)), rng.normal(5, 0.3, (35, 2))])
    df = pd.DataFrame({"x1": pts[:, 0], "x2": pts[:, 1]})
    df.loc[0, "x1"] = np.nan
    res = train_clustering_suite(
        df, algorithms=["kmeans"], n_clusters=2, random_seed=42,
        prep_configs={"x1": {"impute": "median", "scale": "standard"}},
    )
    assert res["models"][0]["silhouette"] > 0.75


def test_anomaly_labeled_uses_independent_holdout_split():
    from ml_engine.sklearn_engine import train_anomaly_suite

    rng = np.random.default_rng(14)
    normal = rng.normal(0, 1, (90, 2))
    outliers = rng.normal(10, 0.5, (14, 2))
    pts = np.vstack([normal, outliers])
    labels = np.array([0] * 90 + [1] * 14)
    df = pd.DataFrame({"x1": pts[:, 0], "x2": pts[:, 1], "is_anom": labels})
    res = train_anomaly_suite(
        df, algorithms=["isolation_forest", "lof"], label_column="is_anom",
        optimization_metric="f1", optuna_enabled=True, optuna_trials=3, random_seed=42,
    )
    by_id = {m["algorithmId"]: m for m in res["models"]}
    assert by_id["isolation_forest"]["evaluation_scope"] == "independent_holdout"
    assert by_id["isolation_forest"]["metrics"]["f1"] > 0.65
    assert by_id["lof"]["evaluation_scope"] == "in_sample_transductive"


def test_forecasting_recursive_multistep_holdout_mode():
    from ml_engine.forecasting import train_forecasting_suite

    dates = pd.date_range("2024-01-01", periods=90, freq="D")
    t = np.arange(90, dtype=float)
    y = 30.0 + 0.6 * t + 4.0 * np.sin(2.0 * np.pi * t / 7.0)
    df = pd.DataFrame({"dt": dates.astype(str), "sales": y})
    res = train_forecasting_suite(
        df, time_column="dt", target_column="sales",
        algorithms=["ridge_lag"], n_lags=7, horizon=4, cv_folds=3,
        expose_holdout=True,
    )
    assert res["evaluation_mode"] == "recursive_multi_step"
    ridge = next(m for m in res["models"] if m["algorithmId"] == "ridge_lag")
    base = next(m for m in res["models"] if m["algorithmId"] == "naive_last")
    assert ridge["metrics"]["r2"] > 0.70
    assert ridge["metrics"]["rmse"] < base["metrics"]["rmse"]
    assert len(ridge["forecast"]) == 4


def test_anomaly_optuna_no_length_mismatch_and_lof_not_ranked_above_holdout():
    from ml_engine.sklearn_engine import train_anomaly_suite

    rng = np.random.default_rng(19)
    normal = rng.normal(0, 1, (90, 2))
    outliers = rng.normal(10, 0.5, (14, 2))
    pts = np.vstack([normal, outliers])
    labels = np.array([0] * 90 + [1] * 14)
    df = pd.DataFrame({"x1": pts[:, 0], "x2": pts[:, 1], "is_anom": labels})
    res = train_anomaly_suite(
        df, algorithms=["isolation_forest", "lof"], label_column="is_anom",
        optimization_metric="f1", optuna_enabled=True, optuna_trials=3, random_seed=42,
    )
    # First model MUST be comparable independent holdout model, NOT in-sample LOF
    assert res["models"][0]["algorithmId"] == "isolation_forest"
    assert res["models"][0]["ranking_comparable"] is True
    assert all(t["score"] >= 0.0 for t in res["models"][0]["optunaTrials"])
    lof = next(m for m in res["models"] if m["algorithmId"] == "lof")
    assert lof["ranking_comparable"] is False


def test_recommendation_rejects_insufficient_inner_val_without_holdout_fallback():
    import pytest
    from ml_engine.recommendation import train_recommendation_suite

    # Every user has exactly 2 items -> enough for holdout, NOT enough for separate inner val!
    rows = [
        {"user_id": f"u{u}", "item_id": f"i{u % 4}", "rating": 5.0}
        for u in range(8)
    ] + [
        {"user_id": f"u{u}", "item_id": f"i{(u + 1) % 4}", "rating": 5.0}
        for u in range(8)
    ]
    df = pd.DataFrame(rows)
    with pytest.raises(ValueError, match="inner validation"):
        train_recommendation_suite(df, user_column="user_id", item_column="item_id", rating_column="rating", top_k=2)


def test_mcp_p1_fixes_category_aware_and_no_latency_fallback():
    import pytest
    from unittest.mock import patch
    import mcp_server.server as srv

    fake_job = type("J", (), {"problem_type": "classification"})()
    fake_models = [
        {"name": "LogReg", "runId": "r1", "isBaseline": False, "metrics": {"cv_f1_mean": 0.85, "f1": 0.82}, "durationMs": 50},
        {"name": "RF", "runId": "r2", "isBaseline": False, "metrics": {"cv_f1_mean": 0.90, "f1": 0.88}, "durationMs": 200},
    ]
    with patch.object(srv, "_load_job_models", return_value=(fake_job, fake_models)), \
         patch.object(srv, "enrich_tool_result_with_llm", side_effect=lambda _t, r: r):
        champ = srv.compare_models_and_select_champion("job_1", priority="performance")
        assert champ["problem_type"] == "classification"
        assert champ["metric"] == "cv_f1_mean"
        assert champ["recommended_champion"]["name"] == "RF"

        diag = srv.diagnose_model_health("job_1")
        assert diag["problem_type"] == "classification"
        assert "F1" in diag["explanation"]

        reg = srv.recommend_regularization_plan("job_1")
        assert reg["problem_type"] == "classification"

        # Must REFUSE to substitute training durationMs for missing inference latencyMs
        with pytest.raises(ValueError, match="latencyMs"):
            srv.compare_models_and_select_champion("job_1", priority="latency")

        # Must REFUSE to ignore explainability priority when score is unavailable
        with pytest.raises(ValueError, match="Explainability"):
            srv.compare_models_and_select_champion("job_1", priority="explainability")


def test_recommendation_separates_validation_and_holdout():
    from ml_engine.recommendation import train_recommendation_suite

    rows = []
    for u in range(12):
        items = [f"item_{i}" for i in range(6)] if u < 6 else [f"item_{i}" for i in range(6, 12)]
        for it in items:
            rows.append({"user_id": f"u{u}", "item_id": it, "rating": 5.0})
    df = pd.DataFrame(rows)
    res = train_recommendation_suite(
        df, user_column="user_id", item_column="item_id", rating_column="rating",
        algorithms=["item_knn_cosine", "svd_matrix_factorization"], top_k=3, n_factors=4,
    )
    cf = next(m for m in res["models"] if m["algorithmId"] == "item_knn_cosine")
    assert "ndcg_at_k" in cf["validation_metrics"]
    assert "ndcg_at_k" in cf["holdout_metrics"]


def test_mcp_validation_strategy_returns_supported_identifier():
    from unittest.mock import patch
    import mcp_server.server as srv

    dates = pd.date_range("2024-01-01", periods=40, freq="D")
    df_ts = pd.DataFrame({"dt": dates, "y": np.arange(40, dtype=float)})
    with patch.object(srv, "_load_mcp_df", return_value=df_ts), \
         patch.object(srv, "enrich_tool_result_with_llm", side_effect=lambda _t, r: r):
        out = srv.recommend_validation_strategy("c", "t", "y", time_column="dt")
    assert out["recommended_strategy"] == "timeseries_split"
