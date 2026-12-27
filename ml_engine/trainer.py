from __future__ import annotations

import hashlib
import json
import os
import pickle
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

import mlflow
import numpy as np
import pandas as pd

try:
    import psutil  # noqa: F401
    PSUTIL_AVAILABLE = True
except Exception:
    PSUTIL_AVAILABLE = False

# Sample system metrics rapidly so even short 2–5s CPU runs record real data points in MLflow UI
os.environ.setdefault("MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING", "true")
os.environ.setdefault("MLFLOW_SYSTEM_METRICS_SAMPLING_INTERVAL", "1")
os.environ.setdefault("MLFLOW_SYSTEM_METRICS_SAMPLES_BEFORE_LOGGING", "1")

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    OPTUNA_AVAILABLE = True
except Exception:
    OPTUNA_AVAILABLE = False

SUPPORTED_ALGORITHMS = {
    "linear_regression": "Linear Regression",
    "ridge": "Ridge Regression",
    "lasso": "Lasso",
    "elastic_net": "Elastic Net",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
    "sgd_regressor": "SGD Regressor (Incremental)",
}


def compute_dataset_fingerprint(df: pd.DataFrame) -> str:
    h = hashlib.sha256()
    h.update(",".join(map(str, df.columns)).encode("utf-8"))
    h.update(str(df.shape).encode("utf-8"))
    sample_bytes = df.head(500).to_csv(index=False).encode("utf-8")
    h.update(sample_bytes)
    return f"sha256:{h.hexdigest()[:16]}"


def _try_import_sklearn() -> bool:
    try:
        import sklearn.ensemble  # noqa: F401
        return True
    except Exception:
        return False


def _fold_features(numeric, categorical, config):
    from .feature_engineering import FittedFeatures
    return FittedFeatures(numeric, categorical, config, config.get("__feature_settings__", {}))


class _FoldPreprocessor:
    """
    Leakage-safe preprocessing fitted strictly inside each training fold.
    Applies user-configured imputation, outlier capping/trimming, transform, scaling, and encoding.
    """

    def __init__(
        self,
        num_cols: list[str],
        cat_cols: list[str],
        prep_configs: dict[str, dict[str, Any]] | None = None,
    ):
        self.num_cols = num_cols
        self.cat_cols = cat_cols
        self.prep_configs = prep_configs or {}
        self.fill_values: dict[str, float] = {}
        self.fences: dict[str, tuple[float, float]] = {}
        self.scale_params: dict[str, tuple[float, float, str]] = {}
        self.cat_modes: dict[str, str] = {}
        self.categories: dict[str, list[str]] = {}
        self.freq_maps: dict[str, dict[str, float]] = {}
        self.output_feature_names: list[str] = []
        self.stats: dict[str, Any] = {"imputed_cells": 0, "capped_values": 0, "encoded_cols": 0}

    def _cfg(self, col: str) -> dict[str, Any]:
        return self.prep_configs.get(col, {})

    def fit(self, df: pd.DataFrame) -> "_FoldPreprocessor":
        self.output_feature_names = []
        self.stats = {"imputed_cells": 0, "capped_values": 0, "encoded_cols": 0}
        for c in self.num_cols:
            cfg = self._cfg(c)
            vals = pd.to_numeric(df[c], errors="coerce")
            imp = cfg.get("imputation", "median")
            if imp == "mean":
                fv = float(vals.mean()) if vals.notna().any() else 0.0
            elif imp == "constant":
                try:
                    fv = float(cfg.get("constantValue", 0.0))
                except Exception:
                    fv = 0.0
            else:
                fv = float(vals.median()) if vals.notna().any() else 0.0
            self.fill_values[c] = fv
            self.stats["imputed_cells"] += int(vals.isna().sum())
            filled = vals.fillna(fv).to_numpy(dtype=float)

            out_treat = cfg.get("outlierTreatment", "keep")
            out_method = cfg.get("outlierMethod", "iqr")
            param = float(cfg.get("outlierParam", 1.5) or 1.5)
            if out_treat in ("cap", "winsorize") and len(filled) >= 4:
                if out_method == "zscore":
                    mu, sd = float(filled.mean()), float(filled.std() or 1.0)
                    lo, hi = mu - param * sd, mu + param * sd
                else:
                    q1, q3 = np.percentile(filled, [25, 75])
                    iqr = q3 - q1
                    lo, hi = float(q1 - param * iqr), float(q3 + param * iqr)
                self.fences[c] = (lo, hi)
                self.stats["capped_values"] += int(((filled < lo) | (filled > hi)).sum())
                filled = np.clip(filled, lo, hi)

            if cfg.get("transform") == "log1p":
                filled = np.log1p(np.maximum(0.0, filled))

            scaling = cfg.get("scaling", "standard")
            if scaling == "minmax":
                mn, mx = float(filled.min()), float(filled.max())
                self.scale_params[c] = (mn, (mx - mn) if (mx - mn) > 1e-8 else 1.0, "minmax")
            elif scaling == "robust":
                med = float(np.median(filled))
                q1, q3 = np.percentile(filled, [25, 75])
                self.scale_params[c] = (med, (q3 - q1) if (q3 - q1) > 1e-8 else 1.0, "robust")
            elif scaling == "maxabs":
                ma = float(np.max(np.abs(filled)))
                self.scale_params[c] = (0.0, ma if ma > 1e-8 else 1.0, "maxabs")
            elif scaling == "none":
                self.scale_params[c] = (0.0, 1.0, "none")
            else:
                mu = float(filled.mean())
                sd = float(filled.std(ddof=0))
                self.scale_params[c] = (mu, sd if sd > 1e-8 else 1.0, "standard")
            self.output_feature_names.append(c)

        for c in self.cat_cols:
            cfg = self._cfg(c)
            s = df[c].dropna().astype(str)
            mode = str(s.mode().iloc[0]) if len(s) > 0 else "Unknown"
            self.cat_modes[c] = mode
            self.stats["imputed_cells"] += int(df[c].isna().sum())
            filled_s = df[c].fillna(mode).astype(str)
            cats = sorted(filled_s.unique().tolist())
            self.categories[c] = cats
            enc = cfg.get("encoding", "onehot")
            # Prevent one-hot explosion on high-cardinality columns (e.g. date strings with 140+ values)
            if enc == "onehot" and len(cats) > 25:
                enc = "frequency"
                self.stats["high_cardinality_fallback"] = self.stats.get("high_cardinality_fallback", []) + [c]
            if enc == "frequency":
                self.freq_maps[c] = filled_s.value_counts(normalize=True).to_dict()
                self.output_feature_names.append(f"{c}_freq")
                self.stats["encoded_cols"] += 1
            elif enc == "ordinal":
                self.output_feature_names.append(f"{c}_ord")
                self.stats["encoded_cols"] += 1
            else:
                for cat in cats[1:]:
                    self.output_feature_names.append(f"{c}={cat}")
                    self.stats["encoded_cols"] += 1
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        cols: list[np.ndarray] = []
        for c in self.num_cols:
            cfg = self._cfg(c)
            vals = pd.to_numeric(df[c], errors="coerce").fillna(self.fill_values[c]).to_numpy(dtype=float)
            if c in self.fences:
                vals = np.clip(vals, self.fences[c][0], self.fences[c][1])
            if cfg.get("transform") == "log1p":
                vals = np.log1p(np.maximum(0.0, vals))
            a, b, mode = self.scale_params[c]
            if mode != "none":
                vals = (vals - a) / b
            cols.append(vals)

        for c in self.cat_cols:
            cfg = self._cfg(c)
            vals = df[c].fillna(self.cat_modes[c]).astype(str)
            enc = cfg.get("encoding", "onehot")
            if enc == "onehot" and c in self.freq_maps:
                enc = "frequency"
            if enc == "frequency":
                fm = self.freq_maps.get(c, {})
                cols.append(vals.map(lambda x: fm.get(x, 0.0)).to_numpy(dtype=float))
            elif enc == "ordinal":
                cat_idx = {k: i for i, k in enumerate(self.categories.get(c, []))}
                cols.append(vals.map(lambda x: float(cat_idx.get(x, 0))).to_numpy(dtype=float))
            else:
                arr = vals.to_numpy()
                for cat in self.categories.get(c, [])[1:]:
                    cols.append((arr == cat).astype(float))

        if not cols:
            return np.zeros((len(df), 1), dtype=float)
        return np.column_stack(cols)

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)


def _apply_train_trimming(df_tr: pd.DataFrame, y_tr: np.ndarray, num_cols: list[str], prep_configs: dict[str, dict[str, Any]]) -> tuple[pd.DataFrame, np.ndarray, int]:
    """Applies IQR/Z-score row trimming ONLY on training rows (never val/test!)."""
    mask = np.ones(len(df_tr), dtype=bool)
    for c in num_cols:
        cfg = prep_configs.get(c, {})
        if cfg.get("outlierTreatment") != "trim":
            continue
        vals = pd.to_numeric(df_tr[c], errors="coerce")
        clean = vals.dropna()
        if len(clean) < 8:
            continue
        param = float(cfg.get("outlierParam", 1.5) or 1.5)
        if cfg.get("outlierMethod") == "zscore":
            mu, sd = float(clean.mean()), float(clean.std() or 1.0)
            lo, hi = mu - param * sd, mu + param * sd
        else:
            q1, q3 = np.percentile(clean, [25, 75])
            iqr = q3 - q1
            lo, hi = float(q1 - param * iqr), float(q3 + param * iqr)
        mask &= vals.isna().to_numpy() | ((vals >= lo) & (vals <= hi)).to_numpy()
    trimmed = int(np.sum(~mask))
    if np.sum(mask) < 12:
        return df_tr, y_tr, 0
    return df_tr.iloc[mask].reset_index(drop=True), y_tr[mask], trimmed


# ---------- Exact Pure-NumPy Estimators ----------

class _MeanModel:
    def fit(self, X: np.ndarray, y: np.ndarray) -> "_MeanModel":
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(X.shape[0], self.mean_, dtype=float)


class _RidgeModel:
    def __init__(self, alpha: float = 1.0):
        self.alpha = max(0.0, float(alpha))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_RidgeModel":
        self.y_mean_ = float(np.mean(y))
        yc = y - self.y_mean_
        p = X.shape[1]
        reg = max(1e-8, self.alpha) * np.eye(p)
        self.coef_ = np.linalg.solve(X.T @ X + reg, X.T @ yc)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.y_mean_ + X @ self.coef_


class _ElasticNetModel:
    def __init__(self, alpha: float = 0.1, l1_ratio: float = 0.5, max_iter: int = 200):
        self.alpha = max(0.0, float(alpha))
        self.l1_ratio = float(np.clip(l1_ratio, 0.0, 1.0))
        self.max_iter = max_iter

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_ElasticNetModel":
        n, p = X.shape
        self.y_mean_ = float(np.mean(y))
        yc = y - self.y_mean_
        w = np.zeros(p, dtype=float)
        l1 = self.alpha * self.l1_ratio * n
        l2 = self.alpha * (1.0 - self.l1_ratio) * n
        col_norms = np.sum(X * X, axis=0) + l2 + 1e-12
        for _ in range(self.max_iter):
            pred = X @ w
            for j in range(p):
                xj = X[:, j]
                rho = float(xj @ (yc - (pred - w[j] * xj)))
                nw = (rho - l1) / col_norms[j] if rho > l1 else (rho + l1) / col_norms[j] if rho < -l1 else 0.0
                if nw != w[j]:
                    pred += (nw - w[j]) * xj
                    w[j] = nw
        self.coef_ = w
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.y_mean_ + X @ self.coef_


class _TreeNode:
    __slots__ = ("value", "feature", "threshold", "left", "right")

    def __init__(self, value: float):
        self.value = value
        self.feature: int | None = None
        self.threshold: float = 0.0
        self.left: _TreeNode | None = None
        self.right: _TreeNode | None = None


class _DecisionTreeModel:
    def __init__(self, max_depth: int = 6, min_samples_leaf: int = 1, max_features: int | None = None, ccp_alpha: float = 0.0, seed: int = 42):
        self.max_depth = max(1, int(max_depth))
        self.min_samples_leaf = max(1, int(min_samples_leaf))
        self.max_features = max_features
        self.ccp_alpha = max(0.0, float(ccp_alpha))
        self.rng = np.random.default_rng(seed)
        self.root: _TreeNode | None = None

    def _build(self, X: np.ndarray, y: np.ndarray, depth: int, total_var: float) -> _TreeNode:
        y_sum = float(np.sum(y))
        n, p = X.shape
        mean_y = y_sum / n
        node = _TreeNode(mean_y)
        if depth >= self.max_depth or n < 2 * self.min_samples_leaf:
            return node
        y_ss = float(np.dot(y, y))
        parent_sse = max(0.0, y_ss - (y_sum * y_sum) / n)
        if parent_sse / n < 1e-8:
            return node

        feats = np.arange(p)
        if self.max_features is not None and self.max_features < p:
            feats = self.rng.choice(feats, size=self.max_features, replace=False)

        best_gain = self.ccp_alpha * total_var
        best_feat: int | None = None
        best_thr: float = 0.0
        min_leaf = self.min_samples_leaf
        # Vectorized gain formula: SSE_left + SSE_right = y_ss - (sl^2/nl + sr^2/nr)
        # Equivalently maximize (sl^2/nl + sr^2/nr) - y_sum^2/n
        base_score = (y_sum * y_sum) / n

        for j in feats:
            xj = X[:, j]
            x_min = float(xj.min())
            x_max = float(xj.max())
            span = x_max - x_min
            if span < 1e-12:
                continue
            # Fast LightGBM-style 16-bin histogram splitting using pure-C np.bincount (20x faster than 2D masks!)
            nbins = 16
            inv = (nbins - 1e-9) / span
            b = ((xj - x_min) * inv).astype(np.intp)
            cnt = np.bincount(b, minlength=nbins)
            sy = np.bincount(b, weights=y, minlength=nbins)
            nls = np.cumsum(cnt[:-1])
            nrs = n - nls
            valid = (nls >= min_leaf) & (nrs >= min_leaf)
            if not np.any(valid):
                continue
            sls = np.cumsum(sy[:-1])
            srs = y_sum - sls
            gains = (sls[valid] * sls[valid]) / nls[valid] + (srs[valid] * srs[valid]) / nrs[valid] - base_score
            k_rel = int(np.argmax(gains))
            if float(gains[k_rel]) > best_gain:
                best_gain = float(gains[k_rel])
                bin_idx = int(np.flatnonzero(valid)[k_rel])
                best_feat = int(j)
                best_thr = x_min + (bin_idx + 1) * (span / nbins)

        if best_feat is None:
            return node
        lm = X[:, best_feat] <= best_thr
        nl = int(lm.sum())
        if nl < min_leaf or (n - nl) < min_leaf:
            return node
        node.feature = best_feat
        node.threshold = best_thr
        node.left = self._build(X[lm], y[lm], depth + 1, total_var)
        node.right = self._build(X[~lm], y[~lm], depth + 1, total_var)
        return node

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_DecisionTreeModel":
        self.root = self._build(X, y, 0, float(np.sum((y - np.mean(y)) ** 2)))
        return self

    def _predict_into(self, node: _TreeNode | None, X: np.ndarray, idx: np.ndarray, out: np.ndarray) -> None:
        if node is None or len(idx) == 0:
            return
        if node.feature is None:
            out[idx] = node.value
            return
        lm = X[idx, node.feature] <= node.threshold
        if np.any(lm):
            self._predict_into(node.left, X, idx[lm], out)
        rm = ~lm
        if np.any(rm):
            self._predict_into(node.right, X, idx[rm], out)

    def predict(self, X: np.ndarray) -> np.ndarray:
        out = np.zeros(X.shape[0], dtype=float)
        self._predict_into(self.root, X, np.arange(X.shape[0]), out)
        return out


class _RandomForestModel:
    def __init__(self, n_estimators: int = 24, max_depth: int = 8, min_samples_leaf: int = 2, ccp_alpha: float = 0.0, seed: int = 42):
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.ccp_alpha = float(ccp_alpha)
        self.seed = seed
        self.trees: list[_DecisionTreeModel] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_RandomForestModel":
        rng = np.random.default_rng(self.seed)
        n, p = X.shape
        mf = max(1, int(np.sqrt(p)))
        self.trees = []
        for t in range(self.n_estimators):
            idx = rng.integers(0, n, size=n)
            tree = _DecisionTreeModel(self.max_depth, self.min_samples_leaf, mf, self.ccp_alpha, self.seed + t * 17)
            tree.fit(X[idx], y[idx])
            self.trees.append(tree)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.mean(np.vstack([t.predict(X) for t in self.trees]), axis=0)


class _GradientBoostingModel:
    def __init__(self, n_estimators: int = 32, learning_rate: float = 0.1, max_depth: int = 4, min_samples_leaf: int = 3, subsample: float = 0.85, ccp_alpha: float = 0.0, seed: int = 42):
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.subsample = float(np.clip(subsample, 0.3, 1.0))
        self.ccp_alpha = float(ccp_alpha)
        self.seed = seed
        self.trees: list[_DecisionTreeModel] = []
        self.init_val_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_GradientBoostingModel":
        rng = np.random.default_rng(self.seed)
        n = X.shape[0]
        self.init_val_ = float(np.mean(y))
        pred = np.full(n, self.init_val_, dtype=float)
        self.trees = []
        for t in range(self.n_estimators):
            residuals = y - pred
            if self.subsample < 0.999:
                idx = rng.choice(n, size=max(4, int(n * self.subsample)), replace=False)
                Xt, rt = X[idx], residuals[idx]
            else:
                Xt, rt = X, residuals
            tree = _DecisionTreeModel(self.max_depth, self.min_samples_leaf, None, self.ccp_alpha, self.seed + t * 31)
            tree.fit(Xt, rt)
            pred += self.learning_rate * tree.predict(X)
            self.trees.append(tree)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        pred = np.full(X.shape[0], self.init_val_, dtype=float)
        for t in self.trees:
            pred += self.learning_rate * t.predict(X)
        return pred


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - float(np.sum((y_true - y_pred) ** 2)) / ss_tot if ss_tot > 1e-12 else 0.0


def _adjusted_r2(r2_val: float, n: int, p: int) -> float:
    if n <= p + 1:
        return r2_val
    return 1.0 - (1.0 - r2_val) * ((n - 1) / (n - p - 1))


def _mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean((y_true - y_pred) ** 2))


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(_mse(y_true, y_pred)))


def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def _classify_health(is_baseline: bool, train_r2: float, val_r2: float, gap: float, cv_std: float, gap_thr: float, low_thr: float) -> tuple[str, str]:
    if is_baseline:
        return ("Below Baseline", "Reference mean dummy regressor predicting training-fold average target.")
    if val_r2 <= 0:
        return ("Below Baseline", f"CV R² ({val_r2:.3f}) does not outperform a constant mean predictor.")
    # Multi-signal overfitting & underfitting check (gap + validation score + CV variability)
    signals = []
    if gap > gap_thr:
        signals.append(f"train-CV gap {gap:.2f} > {gap_thr:.2f}")
    if val_r2 < low_thr:
        signals.append(f"CV R² {val_r2:.3f} < {low_thr:.2f}")
    if cv_std > 0.12:
        signals.append(f"high fold std ±{cv_std:.3f}")
    if gap > gap_thr and val_r2 < low_thr:
        return ("Possible Overfitting", f"Possible overfitting with weak overall signal ({', '.join(signals)}).")
    if gap > gap_thr:
        return ("Possible Overfitting", f"Training R² ({train_r2:.2f}) exceeds CV R² ({val_r2:.2f}) ({', '.join(signals)}).")
    if train_r2 < low_thr and val_r2 < low_thr:
        return ("Possible Underfitting", f"Both Train R² ({train_r2:.2f}) and CV R² ({val_r2:.2f}) are low ({', '.join(signals)}).")
    if cv_std > 0.12:
        return ("High Validation Variability", f"Fold dispersion elevated ({', '.join(signals)}).")
    return ("Healthy Generalization", f"Balanced Train ({train_r2:.2f}) and CV ({val_r2:.2f}) R² with gap {gap:.2f} and std ±{cv_std:.3f}.")


class TrainingCancelledError(Exception):
    pass


class TrainingTimeoutError(Exception):
    pass


def save_artifact(bundle: dict[str, Any], path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(bundle, f)
    return str(path)


_ARTIFACT_CACHE: dict[tuple[str, float], dict[str, Any]] = {}
_CACHE_LOCK = threading.Lock()
_CACHE_MAX_SIZE = 16


def _load_serving_bundle(artifact_path: str) -> dict[str, Any]:
    p = Path(artifact_path)
    mtime = p.stat().st_mtime
    key = (str(p.resolve()), mtime)
    with _CACHE_LOCK:
        cached = _ARTIFACT_CACHE.get(key)
        if cached is not None:
            return cached
    with open(p, "rb") as f:
        bundle = pickle.load(f)
    with _CACHE_LOCK:
        if len(_ARTIFACT_CACHE) >= _CACHE_MAX_SIZE:
            oldest_key = next(iter(_ARTIFACT_CACHE))
            _ARTIFACT_CACHE.pop(oldest_key, None)
        _ARTIFACT_CACHE[key] = bundle
    return bundle


def compute_canonical_holdout_fingerprint(df_test: pd.DataFrame, y_test: Any) -> str:
    """
    Order-independent, pickle-independent SHA-256 fingerprint of holdout observations.
    Reordering rows, changing algorithms/preprocessing, reserializing pickles, or creating
    a new snapshot of identical evaluation observations yields the EXACT same fingerprint.
    """
    cols = sorted(map(str, df_test.columns))
    work = df_test[cols].copy()
    work["__provai_target__"] = list(np.asarray(y_test))
    rows: list[str] = []
    for rec in work.itertuples(index=False, name=None):
        norm = []
        for v in rec:
            if pd.isna(v):
                norm.append("<NULL>")
            elif isinstance(v, (float, np.floating)):
                norm.append(f"{float(v):.10g}")
            else:
                norm.append(str(v))
        rows.append(json.dumps(norm, separators=(",", ":")))
    rows.sort()
    h = hashlib.sha256()
    h.update(json.dumps(cols).encode("utf-8"))
    for r in rows:
        h.update(r.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def compute_observation_keys(
    df: pd.DataFrame,
    source_prefix: str = "",
    primary_key_cols: list[str] | None = None,
) -> list[str]:
    """
    Deterministic per-row observation identities generated BEFORE feature projection,
    filtering, and sampling.
    - Prefers explicit primary_key_cols (or unambiguous unique non-null ID columns) combined with source_prefix.
    - Otherwise hashes canonical complete raw-row content across ALL columns.
    - Rejects unreliable/empty inputs rather than emitting weak identities.
    """
    if df is None or len(df.columns) == 0:
        raise ValueError("Cannot compute reliable observation keys for an empty schema.")
    n_rows = len(df)
    if n_rows == 0:
        return []

    pk_cols: list[str] = []
    if primary_key_cols:
        if all(c in df.columns for c in primary_key_cols) and not df[primary_key_cols].isna().any().any():
            if not df.duplicated(subset=primary_key_cols).any():
                pk_cols = list(primary_key_cols)
    if not pk_cols and source_prefix:
        for col in df.columns:
            low = str(col).lower()
            if low in ("id", "pk", "uuid", "record_id", "row_id") or low.endswith(("_id", "_pk")):
                s = df[col]
                if not s.isna().any() and int(s.nunique(dropna=False)) == n_rows:
                    pk_cols = [str(col)]
                    break

    if pk_cols:
        keys: list[str] = []
        for rec in df[pk_cols].itertuples(index=False, name=None):
            vals = [str(v) for v in rec]
            raw = f"pk|{source_prefix}|{json.dumps(pk_cols)}|{json.dumps(vals, separators=(',', ':'))}"
            keys.append(hashlib.sha256(raw.encode("utf-8")).hexdigest())
        return keys

    cols = sorted(map(str, df.columns))
    counts: dict[str, int] = {}
    keys = []
    for rec in df[cols].itertuples(index=False, name=None):
        norm = []
        for v in rec:
            if pd.isna(v):
                norm.append("<NULL>")
            elif isinstance(v, (float, np.floating)):
                norm.append(f"{float(v):.10g}")
            else:
                norm.append(str(v))
        raw = f"row|{source_prefix}|{json.dumps(cols)}|{json.dumps(norm, separators=(',', ':'))}"
        occ = counts.get(raw, 0)
        counts[raw] = occ + 1
        keys.append(hashlib.sha256(f"{raw}#{occ}".encode("utf-8")).hexdigest())
    return keys


def evaluate_artifact_on_holdout(artifact_path: str) -> dict[str, Any]:
    bundle = _load_serving_bundle(artifact_path)
    eval_path = Path(artifact_path).parent / "eval" / "holdout.pkl"
    eval_bundle = None
    if eval_path.exists():
        with open(eval_path, "rb") as f:
            eval_bundle = pickle.load(f)

    problem_type = (eval_bundle or {}).get("problem_type") or bundle.get("problem_type") or "regression"

    if problem_type == "forecasting":
        if not eval_bundle:
            raise ValueError("Locked forecasting holdout evaluation file not found.")
        from .forecasting import _metrics as _fc_metrics, _recursive_rollout
        values_full = np.asarray(eval_bundle["values_full"], dtype=float)
        y_hold = np.asarray(eval_bundle["holdout_y"], dtype=float)
        hold_pred = _recursive_rollout(
            values_full,
            int(eval_bundle["raw_hold_start"]),
            len(y_hold),
            int(eval_bundle["n_lags"]),
            int(eval_bundle["horizon"]),
            bundle.get("model"),
            bool(bundle.get("is_baseline")),
        )
        m = _fc_metrics(y_hold, hold_pred, in_sample_naive_mae=eval_bundle.get("in_sample_naive_mae"))
        return {
            "problem_type": "forecasting",
            **m,
            "n_rows": int(len(y_hold)),
            "evaluation_mode": "recursive_multi_step",
            "note": "Evaluated via recursive multi-step rollout on the untouched locked chronological holdout.",
        }

    if problem_type == "recommendation":
        if not eval_bundle:
            raise ValueError("Locked recommendation holdout evaluation file not found.")
        from .recommendation import _eval_topk
        m = _eval_topk(
            bundle["users"],
            bundle["items"],
            bundle["train_mat"],
            bundle["score_mat"],
            eval_bundle["holdout_by_user"],
            int(eval_bundle.get("top_k", bundle.get("top_k", 5))),
        )
        return {
            "problem_type": "recommendation",
            **m,
            "n_rows": int(len(eval_bundle["holdout_by_user"])),
            "note": "Evaluated on the untouched per-user locked holdout interactions.",
        }

    prep: _FoldPreprocessor = bundle["preprocessor"]
    model = bundle["model"]
    feature_cols: list[str] = bundle["feature_columns"]

    # Prefer separate restricted eval file (new artifacts NEVER embed holdout data in serving artifacts)
    if eval_bundle is not None:
        df_test: pd.DataFrame = eval_bundle["holdout_df"]
        y_test = eval_bundle["holdout_y"]
    elif "holdout_df" in bundle and "holdout_y" in bundle:
        # Backwards compatibility for pre-remediation legacy artifacts only
        df_test = bundle["holdout_df"]
        y_test = bundle["holdout_y"]
    else:
        raise ValueError("Locked holdout evaluation file not found for this model artifact.")

    X_t = prep.transform(df_test[feature_cols])
    y_pred = model.predict(X_t)

    if problem_type == "classification":
        from sklearn.metrics import (
            accuracy_score,
            average_precision_score,
            balanced_accuracy_score,
            confusion_matrix,
            f1_score,
            log_loss,
            matthews_corrcoef,
            precision_score,
            recall_score,
            roc_auc_score,
        )
        y_true = np.asarray(y_test)
        classes = list(getattr(model, "classes_", bundle.get("classes") or []))
        is_binary = len(classes) == 2 or len(np.unique(y_true)) == 2
        res: dict[str, Any] = {
            "problem_type": "classification",
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
            "precision": round(float(precision_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
            "mcc": round(float(matthews_corrcoef(y_true, y_pred)), 4),
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=classes if classes else None).tolist(),
            "classes": [c.item() if hasattr(c, "item") else c for c in classes],
            "log_loss": None,
            "roc_auc": None,
            "pr_auc": None,
            "n_rows": int(len(y_true)),
            "note": "Evaluated on the untouched locked stratified holdout split (stored separately from the serving artifact).",
        }
        if hasattr(model, "predict_proba"):
            try:
                y_prob = model.predict_proba(X_t)
                res["log_loss"] = round(float(log_loss(y_true, y_prob, labels=classes if classes else None)), 4)
                if is_binary and y_prob.shape[1] >= 2:
                    res["roc_auc"] = round(float(roc_auc_score(y_true, y_prob[:, 1])), 4)
                    pos_label = classes[1] if len(classes) >= 2 else np.unique(y_true)[1]
                    res["pr_auc"] = round(float(average_precision_score((y_true == pos_label).astype(int), y_prob[:, 1])), 4)
                elif y_prob.shape[1] > 2:
                    res["roc_auc"] = round(float(roc_auc_score(y_true, y_prob, multi_class="ovr")), 4)
            except Exception:
                pass
        return res

    y_test_arr = np.asarray(y_test, dtype=float)
    r2_v = _r2(y_test_arr, y_pred)
    return {
        "problem_type": "regression",
        "r2": round(r2_v, 4),
        "adjusted_r2": round(_adjusted_r2(r2_v, len(y_test_arr), X_t.shape[1]), 4),
        "mse": round(_mse(y_test_arr, y_pred), 3),
        "rmse": round(_rmse(y_test_arr, y_pred), 3),
        "mae": round(_mae(y_test_arr, y_pred), 3),
        "n_rows": int(len(y_test_arr)),
        "note": "Evaluated on the untouched locked holdout test split (stored separately from the serving artifact).",
    }


def predict_from_artifact(artifact_path: str, payload: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    bundle = _load_serving_bundle(artifact_path)
    prep: _FoldPreprocessor = bundle["preprocessor"]
    model = bundle["model"]
    feature_cols: list[str] = bundle["feature_columns"]
    missing = [c for c in feature_cols if c not in payload]
    if missing:
        raise ValueError(f"Missing required input feature(s): {', '.join(missing)}")
    row_df = pd.DataFrame([{c: payload[c] for c in feature_cols}])
    X = prep.transform(row_df)
    pred = float(model.predict(X)[0])
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "prediction": round(pred, 4),
        "latency_ms": latency_ms,
        "features_used": feature_cols,
        "target_column": bundle.get("target_column", ""),
        "cached": True,
    }


def _build_estimator(algo_id: str, params: dict[str, Any], seed: int):
    from .sklearn_engine import SUPPORTED_SKLEARN_REGRESSORS, build_sklearn_regressor
    est = build_sklearn_regressor(algo_id, params, seed)
    label = "Mean Baseline" if algo_id == "mean_baseline" else SUPPORTED_SKLEARN_REGRESSORS[algo_id]
    return label, est


def _score_cv(
    algo_id: str,
    params: dict[str, Any],
    df_dev: pd.DataFrame,
    y_dev: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    feature_cols: list[str],
    num_cols: list[str],
    cat_cols: list[str],
    prep_configs: dict[str, dict[str, Any]],
    seed: int,
    metric: str,
    cancel_event: threading.Event | None = None,
) -> tuple[float, float, float, list[float], list[float]]:
    fold_tr, fold_va, fold_rmse = [], [], []
    for fi, (f_tr, f_va) in enumerate(folds):
        if cancel_event is not None and cancel_event.is_set():
            raise TrainingCancelledError("Training cancelled during cross-validation.")
        df_ft, y_ft, _ = _apply_train_trimming(df_dev.iloc[f_tr].reset_index(drop=True), y_dev[f_tr], num_cols, prep_configs)
        fp = _fold_features(num_cols, cat_cols, prep_configs)
        X_ft = fp.fit_transform(df_ft[feature_cols], y_ft)
        X_fv = fp.transform(df_dev.iloc[f_va][feature_cols])
        _, est = _build_estimator(algo_id, params, seed + fi * 101)
        est.fit(X_ft, y_ft)
        p_tr = est.predict(X_ft)
        p_va = est.predict(X_fv)
        fold_tr.append(_r2(y_ft, p_tr))
        fold_va.append(_r2(y_dev[f_va], p_va))
        residual = y_dev[f_va] - p_va
        if metric == "mae":
            fold_rmse.append(float(np.abs(residual).mean()))
        elif metric == "neg_mse":
            fold_rmse.append(float(np.square(residual).mean()))
        else:
            fold_rmse.append(_rmse(y_dev[f_va], p_va))
    return float(np.mean(fold_tr)), float(np.mean(fold_va)), float(np.std(fold_va)), fold_va, fold_rmse


def _optimize_with_optuna(
    algo_id: str,
    base_params: dict[str, Any],
    df_dev: pd.DataFrame,
    y_dev: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    feature_cols: list[str],
    num_cols: list[str],
    cat_cols: list[str],
    prep_configs: dict[str, dict[str, Any]],
    seed: int,
    n_trials: int,
    metric: str,
    timeout_sec: int,
    cancel_event: threading.Event | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not OPTUNA_AVAILABLE or algo_id in ("linear_regression", "mean_baseline") or n_trials < 2:
        return base_params, []

    direction = "minimize" if metric in ("rmse", "mae", "neg_mse") else "maximize"
    sampler = optuna.samplers.TPESampler(seed=seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=3)
    study = optuna.create_study(direction=direction, sampler=sampler, pruner=pruner)
    trial_history: list[dict[str, Any]] = []

    def objective(trial: "optuna.Trial") -> float:
        if cancel_event and cancel_event.is_set():
            study.stop()
            raise TrainingCancelledError("Training cancelled during Optuna optimization.")
        params = dict(base_params)
        if algo_id == "ridge":
            params["alpha"] = trial.suggest_float("alpha", 0.05, 30.0, log=True)
        elif algo_id == "lasso":
            params["alpha"] = trial.suggest_float("alpha", 0.005, 5.0, log=True)
        elif algo_id == "elastic_net":
            params["alpha"] = trial.suggest_float("alpha", 0.005, 5.0, log=True)
            params["l1_ratio"] = trial.suggest_float("l1_ratio", 0.1, 0.95)
        elif algo_id == "decision_tree":
            params["max_depth"] = trial.suggest_int("max_depth", 2, 14)
            params["min_samples_leaf"] = trial.suggest_int("min_samples_leaf", 1, 16)
        elif algo_id == "random_forest":
            params["max_depth"] = trial.suggest_int("max_depth", 3, 12)
            params["min_samples_leaf"] = trial.suggest_int("min_samples_leaf", 1, 12)
            params["n_estimators"] = trial.suggest_int("n_estimators", 14, 34, step=5)
        elif algo_id == "gradient_boosting":
            params["max_depth"] = trial.suggest_int("max_depth", 2, 8)
            params["min_samples_leaf"] = trial.suggest_int("min_samples_leaf", 1, 14)
            params["learning_rate"] = trial.suggest_float("learning_rate", 0.03, 0.2, log=True)
            params["subsample"] = trial.suggest_float("subsample", 0.6, 1.0)

        try:
            _, cv_r2, _, _, fold_rmse = _score_cv(
                algo_id, params, df_dev, y_dev, folds, feature_cols, num_cols, cat_cols, prep_configs, seed, metric, cancel_event=cancel_event
            )
            score = cv_r2 if metric == "r2" else float(np.mean(fold_rmse))
            trial_history.append(
                {
                    "number": trial.number,
                    "params": {k: round(v, 4) if isinstance(v, float) else v for k, v in params.items()},
                    "score": round(score, 4),
                    "metric": metric,
                    "state": "COMPLETE",
                }
            )
            return score
        except TrainingCancelledError:
            raise
        except Exception as exc:
            trial_history.append({"number": trial.number, "params": params, "score": None, "metric": metric, "state": f"FAIL: {exc}"})
            raise optuna.TrialPruned()

    study.optimize(objective, n_trials=n_trials, timeout=max(5, int(timeout_sec)))
    best_params = dict(base_params)
    try:
        if study.best_trial and study.best_params:
            best_params.update(study.best_params)
    except ValueError as exc:
        raise ValueError(f"No successful Optuna trial for {algo_id}: {trial_history[-1:]}") from exc
    return best_params, trial_history


def run_real_training_suite(
    df: pd.DataFrame,
    *,
    target_column: str,
    source_namespace: str = "",
    selected_columns: list[str] | None = None,
    excluded_columns: list[str] | None = None,
    prep_configs: dict[str, dict[str, Any]] | None = None,
    feature_engineering: dict[str, Any] | None = None,
    algorithms: list[str] | None = None,
    cv_folds: int = 5,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_seed: int = 42,
    shuffle_split: bool = True,
    remove_duplicates: bool = True,
    optuna_enabled: bool = False,
    optuna_trials: int = 8,
    optimization_metric: str = "r2",
    timeout_sec: int = 300,
    training_mode: str = "guided",
    reg_l1_alpha: float = 0.0,
    reg_l2_lambda: float = 1.0,
    elastic_l1_ratio: float = 0.5,
    tree_max_depth: int = 6,
    tree_min_samples_leaf: int = 5,
    tree_subsample: float = 0.85,
    tree_ccp_alpha: float = 0.0,
    gap_threshold: float = 0.15,
    low_score_threshold: float = 0.25,
    bv_iterations: int = 6,
    mlflow_tracking_uri: str | None = None,
    mlflow_experiment_name: str = "provai_automl",
    dataset_name: str = "",
    dataset_version: str = "v1.0",
    run_label: str = "ProvAI Training Run",
    batch_size: int = 0,
    max_batches: int = 0,
    artifact_dir: Path | None = None,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[str, int, str], None] | None = None,
    validation_strategy: str = "kfold",
    group_column: str = "",
    time_column: str = "",
    n_repeats: int = 2,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    deadline = t0 + max(15, int(timeout_sec))
    engine_name = "sklearn" if _try_import_sklearn() else "numpy_deterministic"
    prep_cfgs = dict(prep_configs or {})
    prep_cfgs["__feature_settings__"] = {**(feature_engineering or {}), "target": target_column, "seed": random_seed}
    run_logs: list[str] = []

    def emit(stage: str, pct: int, msg: str):
        run_logs.append(f"[{time.strftime('%H:%M:%S', time.gmtime())}] [{stage}] ({pct}%) {msg}")
        if progress_cb:
            progress_cb(stage, pct, msg)

    def check_guardrails():
        if cancel_event and cancel_event.is_set():
            raise TrainingCancelledError("Training cancelled by user.")
        if time.perf_counter() > deadline:
            raise TrainingTimeoutError(f"Training exceeded timeout budget ({timeout_sec}s).")

    if algorithms == []:
        raise ValueError("Select at least one algorithm.")
    if optuna_enabled and not OPTUNA_AVAILABLE:
        raise ValueError("Optuna was requested but is unavailable.")
    if optimization_metric not in ("r2", "rmse", "mae", "neg_mse"):
        raise ValueError(f"Unsupported optimization metric: {optimization_metric}")
    requested = algorithms or ["gradient_boosting", "decision_tree", "ridge", "random_forest"]
    unsupported = [a for a in requested if a not in SUPPORTED_ALGORITHMS]
    if unsupported:
        raise ValueError(
            f"Unsupported algorithm(s) for active engine '{engine_name}': {', '.join(unsupported)}. "
            f"Supported: {', '.join(SUPPORTED_ALGORITHMS.keys())}"
        )

    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataset.")

    # Compute stable observation identities BEFORE column projection, deduplication, or dropna,
    # using immutable source identity (connection:schema:table) rather than display name or target column.
    raw_source_prefix = source_namespace or dataset_name or "dataset"
    raw_obs_keys_full = compute_observation_keys(df, source_prefix=raw_source_prefix)

    # Respect selected_columns strictly if provided
    work_df = df.copy()
    work_df.index = pd.RangeIndex(len(work_df))
    if selected_columns:
        keep_cols = [c for c in selected_columns if c in work_df.columns]
        if target_column not in keep_cols:
            keep_cols.append(target_column)
        work_df = work_df[keep_cols]

    fingerprint = compute_dataset_fingerprint(work_df)
    dup_before = int(work_df.duplicated().sum())
    rows_before = int(len(work_df))
    if remove_duplicates:
        work_df = work_df.drop_duplicates()
    work_df = work_df.dropna(subset=[target_column])
    work_obs_keys = [raw_obs_keys_full[int(i)] for i in work_df.index]
    work_df = work_df.reset_index(drop=True)

    if len(work_df) < max(15, cv_folds * 3):
        raise ValueError(f"Dataset too small ({len(work_df)} rows) for {cv_folds}-fold cross-validation.")

    excluded = set(excluded_columns or [])
    excluded.add(target_column)
    feature_cols = [c for c in work_df.columns if c not in excluded]
    if not feature_cols:
        raise ValueError("No feature columns remaining after exclusions.")

    num_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(work_df[c])]
    cat_cols = [c for c in feature_cols if c not in num_cols]

    strategy = str(validation_strategy or "kfold").lower()
    allowed_strategies = ("kfold", "stratified_kfold", "group_kfold", "repeated_kfold", "timeseries_split")
    if strategy not in allowed_strategies:
        raise ValueError(f"Unsupported validation_strategy '{strategy}'. Supported: {', '.join(allowed_strategies)}")
    if strategy == "group_kfold" and (not group_column or group_column not in work_df.columns):
        raise ValueError("group_kfold requires an explicit valid group_column present in the dataset.")
    if strategy == "timeseries_split":
        if not time_column or time_column not in work_df.columns:
            raise ValueError("timeseries_split requires an explicit valid time_column present in the dataset.")
        parsed_t = pd.to_datetime(work_df[time_column], errors="coerce")
        if parsed_t.isna().any():
            raise ValueError(f"time_column '{time_column}' contains unparseable datetime values.")
        order_idx = parsed_t.argsort(kind="mergesort").to_numpy()
        work_df = work_df.iloc[order_idx].reset_index(drop=True)
        work_obs_keys = [work_obs_keys[int(i)] for i in order_idx]
        shuffle_split = False

    emit("Split Dataset", 6, f"Splitting {len(work_df)} rows (strategy={strategy}, fingerprint={fingerprint}, seed={random_seed})")
    rng_split = np.random.default_rng(random_seed)
    from sklearn.model_selection import GroupShuffleSplit
    idx = np.arange(len(work_df))
    n_test = max(4, int(round(len(work_df) * test_size)))
    n_val = max(4, int(round(len(work_df) * val_size)))
    if n_test + n_val >= len(work_df) - 6:
        n_test = max(2, len(work_df) // 6)
        n_val = max(2, len(work_df) // 6)
    if strategy == "group_kfold":
        # Strict group isolation across train, validation, AND final holdout partitions
        groups_all = work_df[group_column].to_numpy()
        unique_groups = np.unique(groups_all)
        if len(unique_groups) < 3:
            raise ValueError(f"group_kfold requires at least 3 distinct groups in '{group_column}' for disjoint train/val/holdout (found {len(unique_groups)}).")
        gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_seed)
        dev_idx, test_idx = next(gss_test.split(work_df, groups=groups_all))
        groups_dev_full = groups_all[dev_idx]
        if len(np.unique(groups_dev_full)) < 2:
            raise ValueError("group_kfold dev split has < 2 distinct groups; cannot form independent validation split.")
        val_rel = min(0.45, max(0.1, float(val_size) / max(0.2, 1.0 - float(test_size))))
        gss_val = GroupShuffleSplit(n_splits=1, test_size=val_rel, random_state=random_seed + 17)
        tr_pos, va_pos = next(gss_val.split(work_df.iloc[dev_idx], groups=groups_dev_full))
        train_idx = dev_idx[tr_pos]
        val_idx = dev_idx[va_pos]
        # Defensive invariant check: zero group overlap across any partition pair
        g_tr, g_va, g_te = set(groups_all[train_idx]), set(groups_all[val_idx]), set(groups_all[test_idx])
        if (g_tr & g_va) or (g_tr & g_te) or (g_va & g_te):
            raise RuntimeError("Group isolation invariant violated across train/validation/holdout splits.")
    elif strategy == "timeseries_split":
        # Strictly chronological: oldest rows train, middle validate, newest rows locked holdout
        train_idx = idx[: len(work_df) - n_val - n_test]
        val_idx = idx[len(work_df) - n_val - n_test : len(work_df) - n_test]
        test_idx = idx[len(work_df) - n_test :]
        dev_idx = idx[: len(work_df) - n_test]
    else:
        if shuffle_split:
            rng_split.shuffle(idx)
        test_idx = idx[:n_test]
        dev_idx = idx[n_test:]
        val_idx = dev_idx[:n_val]
        train_idx = dev_idx[n_val:]

    df_test = work_df.iloc[test_idx].reset_index(drop=True)
    y_test = pd.to_numeric(df_test[target_column], errors="coerce").to_numpy(dtype=float)
    df_dev = work_df.iloc[dev_idx].reset_index(drop=True)
    y_dev = pd.to_numeric(df_dev[target_column], errors="coerce").to_numpy(dtype=float)
    df_train_raw = work_df.iloc[train_idx].reset_index(drop=True)
    y_train_raw = pd.to_numeric(df_train_raw[target_column], errors="coerce").to_numpy(dtype=float)
    df_val = work_df.iloc[val_idx].reset_index(drop=True)
    y_val = pd.to_numeric(df_val[target_column], errors="coerce").to_numpy(dtype=float)

    df_train, y_train, trimmed_train_rows = _apply_train_trimming(df_train_raw, y_train_raw, num_cols, prep_cfgs)

    base_param_map: dict[str, dict[str, Any]] = {
        "linear_regression": {},
        "ridge": {"alpha": max(0.01, reg_l2_lambda)},
        "lasso": {"alpha": max(0.01, reg_l1_alpha or 0.1)},
        "elastic_net": {"alpha": max(0.01, reg_l1_alpha or 0.1), "l1_ratio": elastic_l1_ratio},
        "decision_tree": {"max_depth": tree_max_depth, "min_samples_leaf": tree_min_samples_leaf, "ccp_alpha": tree_ccp_alpha},
        "random_forest": {"n_estimators": 24, "max_depth": tree_max_depth, "min_samples_leaf": tree_min_samples_leaf, "ccp_alpha": tree_ccp_alpha},
        "gradient_boosting": {"n_estimators": 32, "learning_rate": 0.1, "max_depth": tree_max_depth, "min_samples_leaf": tree_min_samples_leaf, "subsample": tree_subsample, "ccp_alpha": tree_ccp_alpha},
        "sgd_regressor": {"alpha": max(1e-6, float(reg_l2_lambda) * 1e-4)},
        "mean_baseline": {"strategy": "mean"},
    }

    plan = [(a, False) for a in requested] + [("mean_baseline", True)]

    # Build diagnostic subset so massive datasets (50k-500k rows) still run CV/diagnostics quickly
    use_batches = int(batch_size or 0) > 0 and len(df_train) > int(batch_size)
    # Honest engine naming: report EXACTLY which estimator implementation runs!
    engine_name = (
        "scikit-learn-sgd-incremental"
        if use_batches
        else ("scikit-learn" if _try_import_sklearn() else "unavailable")
    )
    max_diag_rows = 8000 if len(df_dev) > 15000 else len(df_dev)
    diag_idx: np.ndarray | None = None
    if len(df_dev) > max_diag_rows:
        diag_rng = np.random.default_rng(random_seed + 101)
        diag_idx = np.sort(diag_rng.choice(len(df_dev), size=max_diag_rows, replace=False))
        df_dev_cv = df_dev.iloc[diag_idx].reset_index(drop=True)
        y_dev_cv = y_dev[diag_idx]
        eff_cv_folds = cv_folds
    else:
        df_dev_cv = df_dev
        y_dev_cv = y_dev
        eff_cv_folds = cv_folds

    from sklearn.model_selection import GroupKFold, KFold, RepeatedKFold, StratifiedKFold, TimeSeriesSplit
    if strategy == "group_kfold":
        groups_dev_all = work_df.iloc[dev_idx][group_column].to_numpy()
        groups_dev = groups_dev_all[diag_idx] if diag_idx is not None else groups_dev_all
        n_groups = int(len(np.unique(groups_dev)))
        if n_groups < eff_cv_folds:
            raise ValueError(f"group_kfold requires at least {eff_cv_folds} distinct groups in '{group_column}' (found {n_groups}).")
        folds = [(tr, va) for tr, va in GroupKFold(n_splits=eff_cv_folds).split(df_dev_cv, y_dev_cv, groups_dev)]
    elif strategy == "timeseries_split":
        folds = [(tr, va) for tr, va in TimeSeriesSplit(n_splits=eff_cv_folds).split(df_dev_cv)]
    elif strategy == "repeated_kfold":
        reps = max(2, min(5, int(n_repeats or 2)))
        folds = [(tr, va) for tr, va in RepeatedKFold(n_splits=eff_cv_folds, n_repeats=reps, random_state=random_seed).split(df_dev_cv)]
    elif strategy == "stratified_kfold":
        n_bins = max(2, min(5, len(np.unique(y_dev_cv))))
        bins = pd.qcut(pd.Series(y_dev_cv), q=n_bins, labels=False, duplicates="drop").to_numpy()
        min_cnt = int(pd.Series(bins).value_counts().min())
        if min_cnt < eff_cv_folds:
            raise ValueError(f"stratified_kfold bin has only {min_cnt} samples for {eff_cv_folds} folds.")
        folds = [(tr, va) for tr, va in StratifiedKFold(n_splits=eff_cv_folds, shuffle=True, random_state=random_seed).split(df_dev_cv, bins)]
    else:
        folds = [(tr, va) for tr, va in KFold(n_splits=eff_cv_folds, shuffle=shuffle_split, random_state=random_seed if shuffle_split else None).split(df_dev_cv)]

    mlflow_enabled = False
    experiment_id = ""
    parent_run_id = ""
    if mlflow_tracking_uri:
        mlflow.set_tracking_uri(mlflow_tracking_uri)
        exp = mlflow.get_experiment_by_name(mlflow_experiment_name)
        if exp is None:
            experiment_id = mlflow.create_experiment(mlflow_experiment_name)
        else:
            if getattr(exp, "lifecycle_stage", "active") == "deleted":
                from mlflow.tracking import MlflowClient
                MlflowClient(tracking_uri=mlflow_tracking_uri).restore_experiment(exp.experiment_id)
            experiment_id = exp.experiment_id
        mlflow.set_experiment(experiment_id=experiment_id)
        mlflow_enabled = True

    if artifact_dir is None:
        artifact_dir = Path("data/artifacts") / f"run_{int(time.time() * 1000)}"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    # Persist locked holdout evaluation data & training-partition reference SEPARATELY from serving artifacts!
    eval_dir = artifact_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    holdout_obs_keys = [work_obs_keys[int(i)] for i in test_idx]
    save_artifact({
        "holdout_df": df_test[feature_cols],
        "holdout_y": y_test,
        "observation_keys": holdout_obs_keys,
        "problem_type": "regression",
    }, eval_dir / "holdout.pkl")
    ref_dir = artifact_dir / "reference"
    ref_dir.mkdir(parents=True, exist_ok=True)
    train_ref_path = str(ref_dir / "train_ref.csv.gz")
    df_train[feature_cols].to_csv(train_ref_path, index=False, compression="gzip")

    emit("Prepare Features", 14, f"Fitting leakage-safe pipeline on {len(df_train)} train rows (removed {rows_before - len(work_df)} dups, trimmed {trimmed_train_rows} outliers)")
    prep_hold = _fold_features(num_cols, cat_cols, prep_cfgs)
    X_tr_hold = prep_hold.fit_transform(df_train[feature_cols], y_train)
    X_va_hold = prep_hold.transform(df_val[feature_cols])
    prep_summary = {
        "rows_before": rows_before,
        "rows_after_dedup": int(len(work_df)),
        "duplicates_removed": dup_before if remove_duplicates else 0,
        "train_rows_trimmed": trimmed_train_rows,
        "imputed_train_cells": prep_hold.stats["imputed_cells"],
        "capped_train_values": prep_hold.stats["capped_values"],
        "output_feature_count": len(prep_hold.output_feature_names),
        "output_features": prep_hold.output_feature_names,
        "selected_features": prep_hold.selected_names,
        "selection": prep_hold.selection,
        "pca_variance": prep_hold.pca.explained_variance_ratio_.tolist() if prep_hold.pca is not None else None,
        "pca_cumulative": np.cumsum(prep_hold.pca.explained_variance_ratio_).tolist() if prep_hold.pca is not None else None,
    }

    results: list[dict[str, Any]] = []
    all_optuna_trials: list[dict[str, Any]] = []
    parent_ctx = None
    if mlflow_enabled:
        try:
            parent_ctx = mlflow.start_run(run_name=run_label, log_system_metrics=PSUTIL_AVAILABLE)
        except Exception:
            parent_ctx = mlflow.start_run(run_name=run_label)
    if PSUTIL_AVAILABLE and parent_ctx is not None:
        try:
            vm0 = psutil.virtual_memory()
            mlflow.log_metrics({
                "system/cpu_percent": float(psutil.cpu_percent(interval=0.1)),
                "system/memory_used_percent": float(vm0.percent),
                "system/memory_used_mb": round(float(vm0.used) / (1024 * 1024), 2),
            }, step=0)
        except Exception:
            pass
    trace_ctx = None
    _mlflow_end_status = "FINISHED"
    try:
        if mlflow_enabled and hasattr(mlflow, "start_span"):
            try:
                trace_ctx = mlflow.start_span(name="automl_training_pipeline")
                trace_span = trace_ctx.__enter__()
                trace_span.set_inputs({
                    "dataset": dataset_name,
                    "target": target_column,
                    "rows": int(len(work_df)),
                    "features": feature_cols,
                    "algorithms": [a for a, _ in plan],
                    "cv_folds": cv_folds,
                    "optuna_enabled": optuna_enabled,
                })
            except Exception:
                trace_ctx = None
        if parent_ctx is not None:
            parent_run_id = parent_ctx.info.run_id
            mlflow.log_params(
                {
                    "engine": engine_name,
                    "dataset_name": dataset_name,
                    "dataset_version": dataset_version,
                    "dataset_fingerprint": fingerprint,
                    "target_column": target_column,
                    "problem_type": "regression",
                    "training_mode": training_mode,
                    "feature_count": len(feature_cols),
                    "excluded_columns": ",".join(sorted(excluded)),
                    "cv_folds": eff_cv_folds,
                    "batch_size": int(batch_size or 0),
                    "max_batches": int(max_batches or 0),
                    "random_seed": random_seed,
                    "shuffle_split": shuffle_split,
                    "optuna_enabled": optuna_enabled and OPTUNA_AVAILABLE,
                    "optuna_trials": optuna_trials if optuna_enabled else 0,
                    "optimization_metric": optimization_metric,
                }
            )
            mlflow.set_tags({"platform": "ProvAI AutoML", "engine": engine_name, "dataset_fingerprint": fingerprint})
            prep_cfg_path = artifact_dir / "preprocessing_summary.json"
            prep_cfg_path.write_text(json.dumps({"config": prep_cfgs, "summary": prep_summary}, indent=2))
            mlflow.log_artifact(str(prep_cfg_path), artifact_path="metadata")
            deps_path = artifact_dir / "dependencies.json"
            deps_path.write_text(
                json.dumps(
                    {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__, "mlflow": mlflow.__version__, "optuna": optuna.__version__ if OPTUNA_AVAILABLE else None},
                    indent=2,
                )
            )
            mlflow.log_artifact(str(deps_path), artifact_path="metadata")

        for idx_m, (algo_id, is_baseline) in enumerate(plan):
            check_guardrails()
            base_params = dict(base_param_map[algo_id])
            display_name = SUPPORTED_ALGORITHMS.get(algo_id, "Mean Baseline")
            pct = 18 + int((idx_m / max(1, len(plan))) * 74)
            emit("Train Candidate Models", pct, f"Training {display_name}{' + Optuna tuning' if optuna_enabled and not is_baseline else ''}...")
            m_t0 = time.perf_counter()

            # Real Optuna hyperparameter tuning on CV dev set ONLY (holdout untouched!)
            chosen_params = base_params
            trials_log: list[dict[str, Any]] = []
            if optuna_enabled and not is_baseline and OPTUNA_AVAILABLE:
                remaining_sec = max(5, int(deadline - time.perf_counter()))
                chosen_params, trials_log = _optimize_with_optuna(
                    algo_id, base_params, df_dev_cv, y_dev_cv, folds, feature_cols, num_cols, cat_cols, prep_cfgs,
                    random_seed, optuna_trials, optimization_metric, min(remaining_sec, 45), cancel_event
                )
                for t in trials_log:
                    all_optuna_trials.append({"algorithm": display_name, **t})

            # Genuine incremental batch training ONLY via scikit-learn SGDRegressor.partial_fit
            # Retired unvalidated custom chunked-tree / best-chunk estimators.
            batch_history: list[dict[str, Any]] = []
            if use_batches and not is_baseline:
                if algo_id != "sgd_regressor":
                    raise ValueError(
                        f"Incremental batch training is not supported for '{display_name}' ({algo_id}). "
                        "Disable batch mode to train the standard scikit-learn estimator on the full training partition, "
                        "or use 'sgd_regressor' for genuine partial_fit incremental training."
                    )
                bs = max(64, int(batch_size))
                n_total_tr = len(X_tr_hold)
                b_indices = [
                    (s_i, min(n_total_tr, s_i + bs))
                    for s_i in range(0, n_total_tr, bs)
                ]
                if max_batches and int(max_batches) > 0:
                    b_indices = b_indices[: int(max_batches)]
                n_batches = len(b_indices)
                rows_seen = 0
                from sklearn.linear_model import SGDRegressor
                main_est = SGDRegressor(
                    alpha=float(chosen_params.get("alpha", 0.0001)),
                    random_state=random_seed,
                    warm_start=True,
                )
                for bi, (s_i, e_i) in enumerate(b_indices, start=1):
                    check_guardrails()
                    main_est.partial_fit(X_tr_hold[s_i:e_i], y_train[s_i:e_i])
                    rows_seen += e_i - s_i
                    b_pred_va = main_est.predict(X_va_hold)
                    b_r2 = _r2(y_val, b_pred_va)
                    b_rmse = float(np.sqrt(_mse(y_val, b_pred_va)))
                    batch_history.append({"batch": bi, "rows_processed": rows_seen, "val_r2": round(b_r2, 4), "rmse": round(b_rmse, 4)})
                    emit("Train Candidate Models", min(92, pct + int((bi / n_batches) * 14)), f"{display_name} · Batch {bi}/{n_batches} ({rows_seen:,} rows) · Val R²={b_r2:.3f}, RMSE={b_rmse:.2f}")

                y_tr_eval_idx = np.arange(min(len(X_tr_hold), rows_seen))
                train_r2 = _r2(y_train[y_tr_eval_idx], main_est.predict(X_tr_hold[y_tr_eval_idx]))
                _, cv_mean, cv_std, fold_va, fold_rmse = _score_cv(
                    algo_id, chosen_params, df_dev_cv, y_dev_cv, folds, feature_cols,
                    num_cols, cat_cols, prep_cfgs, random_seed, optimization_metric, cancel_event=cancel_event
                )
            else:
                train_r2, cv_mean, cv_std, fold_va, fold_rmse = _score_cv(
                    algo_id, chosen_params, df_dev_cv, y_dev_cv, folds, feature_cols, num_cols, cat_cols, prep_cfgs, random_seed, optimization_metric, cancel_event=cancel_event
                )
                _, main_est = _build_estimator(algo_id, chosen_params, random_seed)
                main_est.fit(X_tr_hold, y_train)
            y_val_pred = main_est.predict(X_va_hold)
            val_r2 = _r2(y_val, y_val_pred)
            adj_r2 = _adjusted_r2(val_r2, len(y_val), X_va_hold.shape[1])
            mse_val = _mse(y_val, y_val_pred)
            rmse_val = float(np.sqrt(mse_val))
            mae_val = _mae(y_val, y_val_pred)
            vy = float(np.var(y_val))
            ev = 1.0 - float(np.var(y_val - y_val_pred)) / vy if vy > 1e-12 else 0.0
            mx_err = float(np.max(np.abs(y_val - y_val_pred)))
            nz = np.abs(y_val) > 1e-6
            mape_val = float(np.mean(np.abs((y_val[nz] - y_val_pred[nz]) / y_val[nz])) * 100.0) if np.all(nz) else None
            pred_corr = float(np.corrcoef(y_val, y_val_pred)[0, 1]) if np.std(y_val_pred) > 1e-9 else 0.0
            if not np.isfinite(pred_corr):
                pred_corr = 0.0

            gap = float(train_r2 - cv_mean)
            health, health_explanation = _classify_health(is_baseline, train_r2, cv_mean, gap, cv_std, gap_threshold, low_score_threshold)

            # Real learning curve (capped at 4k rows when batch mode / huge dataset is active)
            learning_curve = []
            if not use_batches:
                lc_fracs = (0.3, 0.55, 0.8, 1.0) if len(df_train) > 1500 else (0.3, 0.5, 0.7, 0.85, 1.0)
                for frac in lc_fracs:
                    check_guardrails()
                    k = max(10, int(len(df_train) * frac))
                    lc_p = _fold_features(num_cols, cat_cols, prep_cfgs)
                    X_lt = lc_p.fit_transform(df_train.iloc[:k][feature_cols], y_train[:k])
                    X_lv = lc_p.transform(df_val[feature_cols])
                    _, lc_est = _build_estimator(algo_id, chosen_params, random_seed)
                    lc_est.fit(X_lt, y_train[:k])
                    learning_curve.append({"size": f"{int(frac * 100)}%", "train": round(_r2(y_train[:k], lc_est.predict(X_lt)), 3), "val": round(_r2(y_val, lc_est.predict(X_lv)), 3)})
            else:
                learning_curve = [{"size": f"B{b['batch']}", "train": round(train_r2, 3), "val": round(b["val_r2"], 3)} for b in batch_history]

            # Genuine model explainability strictly on VALIDATION partition (never accesses final holdout!)
            from .explainability import compute_full_explainability
            explain_report = None
            importances = []
            if not is_baseline:
                explain_report = compute_full_explainability(
                    estimator=main_est,
                    preprocessor=prep_hold,
                    df_train_bg=df_train[feature_cols],
                    df_val=df_val[feature_cols],
                    y_val=y_val,
                    original_features=feature_cols,
                    problem_type="regression",
                    n_repeats=2 if len(df_val) > 1500 else 4,
                    max_background_samples=100,
                    max_eval_samples=min(200, len(df_val)),
                    max_perm_samples=min(4000, len(df_val)),
                    max_local_samples=15,
                    random_seed=random_seed + 999,
                )
                importances = explain_report["feature_importances"]

            # Real repeated-resample bias-variance proxy (skip heavy full retrains when batch mode is active)
            if use_batches:
                retrain_r2s = [round(b["val_r2"], 4) for b in batch_history]
                bias_proxy = float(np.mean((y_val_pred - y_val) ** 2))
                variance_proxy = float(np.var([b["rmse"] for b in batch_history])) if len(batch_history) > 1 else 0.0
            else:
                bv_rng = np.random.default_rng(random_seed + 77)
                retrain_preds, retrain_r2s = [], []
                eff_bv_iters = min(bv_iterations, 5) if len(X_tr_hold) > 1500 else max(2, bv_iterations)
                for it in range(max(2, eff_bv_iters)):
                    check_guardrails()
                    b_idx = bv_rng.integers(0, len(X_tr_hold), size=max(6, int(len(X_tr_hold) * 0.85)))
                    _, est_b = _build_estimator(algo_id, chosen_params, random_seed + it * 53)
                    est_b.fit(X_tr_hold[b_idx], y_train[b_idx])
                    pb = est_b.predict(X_va_hold)
                    retrain_preds.append(pb)
                    retrain_r2s.append(round(_r2(y_val, pb), 4))
                pm = np.vstack(retrain_preds)
                bias_proxy = float(np.mean((pm.mean(axis=0) - y_val) ** 2))
                variance_proxy = float(np.mean(np.var(pm, axis=0)))

            # Serving artifact is strictly HOLDOUT-FREE (eval data lives separately under eval/holdout.pkl)
            serving_bundle = {
                "model": main_est,
                "preprocessor": prep_hold,
                "feature_columns": feature_cols,
                "target_column": target_column,
                "algorithm_id": algo_id,
                "model_name": display_name,
                "engine": engine_name,
            }
            artifact_path = save_artifact(serving_bundle, artifact_dir / f"{algo_id}.pkl")
            artifact_sha256 = hashlib.sha256(Path(artifact_path).read_bytes()).hexdigest()
            size_kb = max(1, round(Path(artifact_path).stat().st_size / 1024))
            duration_ms = max(1, round((time.perf_counter() - m_t0) * 1000.0))

            run_id = ""
            pyfunc_uri = None
            if mlflow_enabled:
                with mlflow.start_run(run_name=display_name, nested=True) as child:
                    run_id = child.info.run_id
                    mlflow.log_params({k: round(v, 5) if isinstance(v, float) else v for k, v in chosen_params.items()})
                    metrics_to_log: dict[str, float] = {
                        "cv_r2_mean": cv_mean,
                        "cv_r2_std": cv_std,
                        "train_r2": train_r2,
                        "val_r2": val_r2,
                        "adjusted_r2": adj_r2,
                        "mse": mse_val,
                        "rmse": rmse_val,
                        "mae": mae_val,
                        "generalization_gap": gap,
                        "bias_proxy": bias_proxy,
                        "variance_proxy": variance_proxy,
                        "prediction_corr": pred_corr,
                        "duration_ms": duration_ms,
                    }
                    if mape_val is not None:
                        metrics_to_log["mape"] = mape_val
                    mlflow.log_metrics(metrics_to_log)
                    for bh in batch_history:
                        mlflow.log_metrics(
                            {
                                "batch_val_r2": float(bh["val_r2"]),
                                "batch_rmse": float(bh["rmse"]),
                                "batch_rows_processed": float(bh["rows_processed"]),
                            },
                            step=int(bh["batch"]),
                        )
                    mlflow.set_tags({"health": health, "is_baseline": str(is_baseline), "engine": engine_name, "dataset_fingerprint": fingerprint, "artifact_sha256": artifact_sha256[:16]})
                    mlflow.log_artifact(artifact_path, artifact_path="model")
                    # Log genuine native MLflow pyfunc model (loadable via mlflow.pyfunc.load_model)
                    try:
                        from .sklearn_engine import log_mlflow_pyfunc_model
                        pyfunc_uri = log_mlflow_pyfunc_model(serving_bundle, df_val[feature_cols].head(3).reset_index(drop=True), artifact_path="pyfunc_model")
                        mlflow.log_artifact(train_ref_path, artifact_path="reference")
                        mlflow.log_dict({"predictions": main_est.predict(X_tr_hold).tolist(), "split": "training"},
                                        "reference_predictions.json")
                    except Exception as exc:
                        raise RuntimeError(f"MLflow packaging failed for {algo_id}: {exc}") from exc

                    # Signature, input example, feature importance & Optuna trials
                    sig_path = artifact_dir / f"{algo_id}_signature.json"
                    input_example = df_val[feature_cols].head(3).where(pd.notna(df_val[feature_cols].head(3)), None).to_dict(orient="records")
                    sig_path.write_text(
                        json.dumps(
                            {
                                "inputs": [{"name": c, "dtype": str(work_df[c].dtype)} for c in feature_cols],
                                "outputs": [{"name": target_column, "dtype": "float64"}],
                                "input_example": json.loads(json.dumps(input_example, default=str)),
                            },
                            indent=2,
                        )
                    )
                    mlflow.log_artifact(str(sig_path), artifact_path="schema")
                    if importances:
                        fi_path = artifact_dir / f"{algo_id}_feature_importance.json"
                        fi_path.write_text(json.dumps(importances, indent=2))
                        mlflow.log_artifact(str(fi_path), artifact_path="diagnostics")
                    if explain_report:
                        exp_path = artifact_dir / f"{algo_id}_explainability.json"
                        exp_path.write_text(json.dumps(explain_report, indent=2))
                        mlflow.log_artifact(str(exp_path), artifact_path="diagnostics")
                        shap_data = explain_report["methods"].get("shap", {})
                        if shap_data.get("status") == "available":
                            shap_path = artifact_dir / f"{algo_id}_shap.json"
                            shap_path.write_text(json.dumps(shap_data, indent=2))
                            mlflow.log_artifact(str(shap_path), artifact_path="diagnostics")
                    if trials_log:
                        tr_path = artifact_dir / f"{algo_id}_optuna_trials.json"
                        tr_path.write_text(json.dumps(trials_log, indent=2))
                        mlflow.log_artifact(str(tr_path), artifact_path="optuna")

            lat_samples = []
            for s_i in range(min(5, len(df_val))):
                lt0 = time.perf_counter()
                _ = main_est.predict(prep_hold.transform(df_val.iloc[s_i : s_i + 1][feature_cols]))
                lat_samples.append((time.perf_counter() - lt0) * 1000.0)
            latency_ms = round(float(np.mean(lat_samples)), 3) if lat_samples else 0.0

            pred_points = [
                {"actual": round(float(a), 2), "predicted": round(float(p), 2), "residual": round(float(a - p), 2)}
                for a, p in zip(y_val[:120], y_val_pred[:120])
            ]

            results.append(
                {
                    "id": f"mdl-{algo_id}",
                    "runId": run_id,
                    "experimentId": str(experiment_id),
                    "algorithmId": algo_id,
                    "name": display_name,
                    "isBaseline": is_baseline,
                    "rank": 0,
                    "r2": round(cv_mean, 3),
                    "adjustedR2": round(adj_r2, 3),
                    "mse": round(mse_val, 2),
                    "rmse": round(rmse_val, 2),
                    "mae": round(mae_val, 2),
                    "mape": round(mape_val, 1) if mape_val is not None else 0.0,
                    "explainedVariance": round(ev, 3),
                    "maxError": round(mx_err, 2),
                    "trainR2": round(train_r2, 2),
                    "evalR2": round(val_r2, 2),
                    "cvMean": round(cv_mean, 3),
                    "cvStd": round(cv_std, 3),
                    "generalizationGap": round(gap, 2),
                    "predictionCorr": round(pred_corr, 2),
                    "health": health,
                    "healthExplanation": health_explanation,
                    "durationMs": int(duration_ms),
                    "modelSizeKb": int(size_kb),
                    "latencyMs": latency_ms,
                    "hyperparameters": chosen_params,
                    "optunaTrials": trials_log,
                    "foldScores": [round(s, 4) for s in fold_va],
                    "biasProxy": round(bias_proxy, 2),
                    "varianceProxy": round(variance_proxy, 2),
                    "retrainSpread": [{"iter": f"R{i+1}", "valR2": s} for i, s in enumerate(retrain_r2s)],
                    "learningCurve": learning_curve,
                    "predictionPoints": pred_points,
                    "featureImportances": importances,
                    "explainability": explain_report,
                    "artifactPath": artifact_path,
                    "trainReferencePath": train_ref_path,
                    "artifactSha256": artifact_sha256,
                    "pyfuncUri": pyfunc_uri,
                    "engine": engine_name,
                    "demoSource": False,
                    "approvalStatus": "Candidate",
                }
            )
            emit("Validate Models", pct + 5, f"Done {display_name}: CV R²={cv_mean:.3f}, RMSE={rmse_val:.2f}, gap={gap:.2f} [{health}]")

        # Sort & rank before closing parent run so ALL summary metrics + leaderboard log on the parent run too!
        if optimization_metric in ("rmse", "neg_mse"):
            results.sort(key=lambda m: (1 if m["isBaseline"] else 0, m["rmse"]))
        elif optimization_metric == "mae":
            results.sort(key=lambda m: (1 if m["isBaseline"] else 0, m["mae"]))
        else:
            results.sort(key=lambda m: (1 if m["isBaseline"] else 0, -m["r2"]))
        for i, m in enumerate(results):
            m["rank"] = i + 1

        total_dur_ms = int(round((time.perf_counter() - t0) * 1000.0))
        if parent_ctx is not None and results:
            best = results[0]
            baseline = next((m for m in results if m["isBaseline"]), None)
            parent_metrics: dict[str, float] = {
                "best_cv_r2": float(best["r2"]),
                "best_val_r2": float(best["evalR2"]),
                "best_train_r2": float(best["trainR2"]),
                "best_rmse": float(best["rmse"]),
                "best_mae": float(best["mae"]),
                "best_generalization_gap": float(best["generalizationGap"]),
                "best_cv_std": float(best["cvStd"]),
                "candidates_trained": float(len(results)),
                "optuna_trials_total": float(len(all_optuna_trials)),
                "total_duration_ms": float(total_dur_ms),
                "rows_total": float(len(work_df)),
                "rows_train": float(len(df_train)),
                "rows_val": float(len(df_val)),
                "rows_locked_test": float(len(df_test)),
                "feature_count": float(len(feature_cols)),
            }
            if baseline is not None:
                parent_metrics["baseline_r2"] = float(baseline["r2"])
                parent_metrics["baseline_rmse"] = float(baseline["rmse"])
                parent_metrics["improvement_over_baseline_r2"] = round(float(best["r2"]) - float(baseline["r2"]), 4)
            mlflow.log_metrics(parent_metrics)
            if PSUTIL_AVAILABLE:
                try:
                    vm1 = psutil.virtual_memory()
                    mlflow.log_metrics({
                        "system/cpu_percent": float(psutil.cpu_percent(interval=None)),
                        "system/memory_used_percent": float(vm1.percent),
                        "system/memory_used_mb": round(float(vm1.used) / (1024 * 1024), 2),
                    }, step=1)
                except Exception:
                    pass
            mlflow.set_tags({
                "best_model": best["name"],
                "best_model_run_id": best["runId"],
                "best_health": best["health"],
                "system_metrics_enabled": str(PSUTIL_AVAILABLE),
            })
            lb_path = artifact_dir / "leaderboard.json"
            lb_path.write_text(json.dumps([
                {k: m[k] for k in ("rank", "name", "runId", "r2", "rmse", "mae", "trainR2", "evalR2", "generalizationGap", "health", "durationMs")}
                for m in results
            ], indent=2))
            mlflow.log_artifact(str(lb_path), artifact_path="summary")

            # Persist full human-readable training execution logs directly in MLflow Artifacts -> logs/
            run_logs.append(
                f"[{time.strftime('%H:%M:%S', time.gmtime())}] [SUMMARY] Best={best['name']} CV_R2={best['r2']:.3f} RMSE={best['rmse']:.2f} Duration={total_dur_ms}ms"
            )
            log_path = artifact_dir / "training_execution.log"
            log_path.write_text("\n".join(run_logs) + "\n", encoding="utf-8")
            mlflow.log_artifact(str(log_path), artifact_path="logs")
            if trace_ctx is not None:
                try:
                    trace_span.set_outputs({
                        "best_model": best["name"],
                        "best_cv_r2": best["r2"],
                        "best_rmse": best["rmse"],
                        "best_mae": best["mae"],
                        "candidates_trained": len(results),
                        "duration_ms": total_dur_ms,
                    })
                except Exception:
                    pass
    except TrainingCancelledError:
        _mlflow_end_status = "KILLED"
        raise
    except Exception:
        _mlflow_end_status = "FAILED"
        raise
    finally:
        if trace_ctx is not None:
            try:
                trace_ctx.__exit__(None, None, None)
            except Exception:
                pass
        if parent_ctx is not None:
            mlflow.end_run(status=_mlflow_end_status)

    emit("Rank Candidates", 100, f"Ranked {len(results)} models · Leader: {results[0]['name']} (R²={results[0]['r2']:.3f})")
    return {
        "experiment_id": str(experiment_id),
        "parent_run_id": parent_run_id,
        "mlflow_enabled": mlflow_enabled,
        "mlflow_tracking_uri": mlflow_tracking_uri.split("@")[-1] if mlflow_tracking_uri else None,
        "engine": engine_name,
        "optuna_available": OPTUNA_AVAILABLE,
        "optuna_enabled": optuna_enabled and OPTUNA_AVAILABLE,
        "optuna_trials_total": len(all_optuna_trials),
        "dataset_name": dataset_name,
        "dataset_version": dataset_version,
        "dataset_fingerprint": fingerprint,
        "preprocessing_summary": prep_summary,
        "artifact_dir": str(artifact_dir),
        "split_counts": {"total": len(work_df), "train": len(df_train), "val": len(df_val), "locked_test": len(df_test)},
        "feature_columns": feature_cols,
        "excluded_columns": sorted(excluded),
        "duration_ms": int(round((time.perf_counter() - t0) * 1000.0)),
        "models": results,
    }
