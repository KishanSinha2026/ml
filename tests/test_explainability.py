"""
ProvAI AutoML — Phase 1 Explainability & Feature Importance Tests.

Verifies:
  1. Legacy fake native/SHAP proxy formulas are completely removed from trainer.py.
  2. Transformed feature names map accurately back to original input features.
  3. Permutation importance runs strictly on validation data and ranks true signal above noise.
  4. Native importance uses actual estimator.feature_importances_ (explicitly unavailable for linear models).
  5. Coefficient importance uses actual estimator.coef_ (explicitly unavailable for tree models).
  6. SHAP uses real shap library when importable, OR returns explicit unavailable state (never fakes SHAP).
  7. Configurable sample limits are enforced.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml_engine.explainability import (
    compute_coefficient_importance,
    compute_full_explainability,
    compute_native_importance,
    compute_permutation_importance,
    map_transformed_to_original,
)


class _FakeLinearEstimator:
    """Minimal deterministic linear stub matching fitted sklearn coef_ contract."""

    def __init__(self, weights: np.ndarray, bias: float = 0.0):
        self.coef_ = np.asarray(weights, dtype=float)
        self.intercept_ = float(bias)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_


class _FakeTreeEstimator:
    """Minimal deterministic tree stub exposing feature_importances_ only (no coef_)."""

    def __init__(self, imps: np.ndarray, predict_fn):
        self.feature_importances_ = np.asarray(imps, dtype=float)
        self._predict_fn = predict_fn

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._predict_fn(np.asarray(X, dtype=float))


class _IdentityPrep:
    def __init__(self, names: list[str]):
        self.output_feature_names = list(names)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        return df[self.output_feature_names].to_numpy(dtype=float)


def test_legacy_fake_shap_and_native_removed_from_trainer():
    src = (ROOT_DIR / "ml_engine" / "trainer.py").read_text(encoding="utf-8")
    assert "abs(md) * rmse_val" not in src
    assert '"native": round(max(0.0, md)' not in src


def test_transformed_feature_name_mapping():
    orig = ["sqft", "region", "contract_type", "age"]
    transformed = ["num__sqft", "region=East", "region=West", "cat__contract_type_Annual", "age_freq", "region_ord"]
    mapped = map_transformed_to_original(transformed, orig)
    assert mapped == ["sqft", "region", "region", "contract_type", "age", "region"]


def test_native_and_coefficient_importance_honesty():
    orig = ["x_signal", "x_noise", "zone"]
    names = ["x_signal", "x_noise", "zone=A", "zone=B"]

    # Linear model: coef_ available, feature_importances_ UNAVAILABLE
    lin = _FakeLinearEstimator([5.0, 0.0, -2.0, 1.5])
    c_res = compute_coefficient_importance(lin, names, orig)
    n_res = compute_native_importance(lin, names, orig)
    assert c_res["status"] == "available"
    by_feat = {r["feature"]: r for r in c_res["features"]}
    assert abs(by_feat["x_signal"]["coefficient"] - 5.0) < 1e-6
    assert abs(by_feat["zone"]["importance"] - 3.5) < 1e-6  # | -2.0 | + | 1.5 |
    assert n_res["status"] == "unavailable"

    # Tree model: feature_importances_ available, coef_ UNAVAILABLE
    tree = _FakeTreeEstimator([0.7, 0.05, 0.15, 0.10], lambda X: X[:, 0] * 3.0)
    tn_res = compute_native_importance(tree, names, orig)
    tc_res = compute_coefficient_importance(tree, names, orig)
    assert tn_res["status"] == "available"
    t_by = {r["feature"]: r["importance"] for r in tn_res["features"]}
    assert abs(t_by["x_signal"] - 0.7) < 1e-6
    assert abs(t_by["zone"] - 0.25) < 1e-6  # 0.15 + 0.10
    assert tc_res["status"] == "unavailable"


def test_permutation_importance_ranks_signal_and_respects_sample_limit():
    rng = np.random.default_rng(7)
    n = 150
    x_sig = rng.normal(0, 1, size=n)
    x_noise = rng.normal(0, 1, size=n)
    df = pd.DataFrame({"x_signal": x_sig, "x_noise": x_noise})
    y = 8.0 * x_sig + rng.normal(0, 0.2, size=n)

    prep = _IdentityPrep(["x_signal", "x_noise"])
    est = _FakeLinearEstimator([8.0, 0.0])

    full = compute_full_explainability(
        estimator=est,
        preprocessor=prep,
        df_train_bg=df.iloc[:60],
        df_val=df.iloc[60:],
        y_val=y[60:],
        original_features=["x_signal", "x_noise"],
        problem_type="regression",
        n_repeats=3,
        max_perm_samples=40,
        max_background_samples=30,
        max_eval_samples=25,
        max_local_samples=5,
        random_seed=42,
    )
    assert full["partition"] == "validation"
    perm = full["methods"]["permutation"]
    assert perm["status"] == "available"
    assert perm["sample_count"] == 40
    assert perm["features"][0]["feature"] == "x_signal"
    assert perm["features"][0]["importance"] > 0.5
    assert abs(perm["features"][1]["importance"]) < 0.05

    # Native MUST be None in summary for linear model (never substituted with permutation!)
    summary_by = {r["feature"]: r for r in full["feature_importances"]}
    assert summary_by["x_signal"]["native"] is None
    assert summary_by["x_signal"]["coefficient"] == 8.0

    # SHAP is either genuinely available OR explicitly unavailable (never faked!)
    shap_m = full["methods"]["shap"]
    assert shap_m["status"] in ("available", "unavailable")
    if shap_m["status"] == "unavailable":
        assert shap_m.get("reason")
        assert summary_by["x_signal"]["shap"] is None


def test_classification_permutation_importance():
    rng = np.random.default_rng(13)
    n = 120
    x1 = rng.normal(0, 1, size=n)
    x2 = rng.normal(0, 1, size=n)
    df = pd.DataFrame({"x1": x1, "x2": x2})
    y = (x1 > 0).astype(int)

    class _RuleClf:
        def predict(self, X: np.ndarray) -> np.ndarray:
            return (X[:, 0] > 0).astype(int)

    res = compute_permutation_importance(
        _RuleClf(), _IdentityPrep(["x1", "x2"]), df, y, ["x1", "x2"],
        problem_type="classification", n_repeats=3, max_eval_samples=80, random_seed=1,
    )
    assert res["status"] == "available"
    assert res["metric"] == "accuracy"
    assert res["features"][0]["feature"] == "x1"
    assert res["features"][0]["importance"] > 0.3
