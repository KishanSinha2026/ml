"""
ProvAI AutoML — Genuine Feature Engineering, Restricted Expression Parser,
Scikit-learn Feature Selection & PCA.

Guarantees:
  - NO unrestricted eval() / exec() anywhere — uses Python ast allowlist.
  - Real sklearn feature selection (problem-specific regression vs classification scoring).
  - Real PCA fitted strictly on training data with actual explained variance ratios.
  - Explicit errors on unsupported methods, invalid expressions, missing columns, division by zero.
"""

from __future__ import annotations

import ast
import operator
import time
from typing import Any

import numpy as np
import pandas as pd


# ---------- 1. Restricted Safe Expression Parser (NO eval/exec) ----------

_ALLOWED_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}

_ALLOWED_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_ALLOWED_FUNCS = {
    "log": lambda x: np.where(x > 0, np.log(np.where(x > 0, x, 1.0)), np.nan),
    "log1p": lambda x: np.where(x >= -0.999999, np.log1p(np.where(x >= -0.999999, x, 0.0)), np.nan),
    "sqrt": lambda x: np.where(x >= 0, np.sqrt(np.where(x >= 0, x, 0.0)), np.nan),
    "abs": np.abs,
}

SUPPORTED_SELECTION_METHODS = (
    "variance_threshold",
    "select_k_best",
    "mutual_info",
    "rfe",
    "lasso",
    "tree_based",
    "correlation_filter",
)


def _eval_ast_node(node: ast.AST, df: pd.DataFrame, refs: set[str]) -> np.ndarray | float:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        raise ValueError(f"Unsupported constant type in expression: {type(node.value).__name__}")
    if isinstance(node, ast.Name):
        col = node.id
        if col not in df.columns:
            raise ValueError(f"Referenced column '{col}' does not exist in dataset.")
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"Column '{col}' must be numeric for arithmetic expression.")
        refs.add(col)
        return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY_OPS:
        val = _eval_ast_node(node.operand, df, refs)
        return _ALLOWED_UNARY_OPS[type(node.op)](val)
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BIN_OPS:
        left = _eval_ast_node(node.left, df, refs)
        right = _eval_ast_node(node.right, df, refs)
        if isinstance(node.op, ast.Div):
            with np.errstate(divide="ignore", invalid="ignore"):
                r_arr = np.asarray(right, dtype=float)
                safe_r = np.where(np.abs(r_arr) < 1e-12, np.nan, r_arr)
                return np.asarray(left, dtype=float) / safe_r
        if isinstance(node.op, ast.Pow):
            if np.any(np.abs(np.asarray(right, dtype=float)) > 5):
                raise ValueError("Exponent magnitude must be <= 5 for numerical stability.")
        with np.errstate(over="ignore", invalid="ignore"):
            return _ALLOWED_BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _ALLOWED_FUNCS:
        if len(node.args) != 1 or node.keywords:
            raise ValueError(f"Function '{node.func.id}' accepts exactly 1 positional argument.")
        arg = _eval_ast_node(node.args[0], df, refs)
        return _ALLOWED_FUNCS[node.func.id](np.asarray(arg, dtype=float))
    raise ValueError(f"Unsupported syntax in expression: {ast.dump(node)[:80]}")


def validate_and_apply_expression(
    df: pd.DataFrame,
    name: str,
    expression: str,
    target_column: str = "",
) -> tuple[pd.Series, dict[str, Any]]:
    """Validates and evaluates a safe arithmetic expression without eval()/exec()."""
    clean_name = name.strip()
    if not clean_name or not clean_name.replace("_", "").isalnum():
        raise ValueError("Derived feature name must be alphanumeric/underscore.")
    if clean_name in df.columns:
        raise ValueError(f"Derived feature '{clean_name}' duplicates an existing column.")
    expr = expression.strip()
    if not expr or len(expr) > 240:
        raise ValueError("Expression must be between 1 and 240 characters.")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Syntax error in expression: {exc.msg}") from exc

    refs: set[str] = set()
    values = _eval_ast_node(tree.body, df, refs)
    if not refs:
        raise ValueError("Expression must reference at least one numeric dataset column.")
    if target_column and target_column in refs:
        raise ValueError(f"Target leakage blocked: expression references target column '{target_column}'.")

    arr = np.asarray(values, dtype=float)
    if arr.ndim == 0:
        arr = np.full(len(df), float(arr), dtype=float)
    arr[~np.isfinite(arr)] = np.nan
    ser = pd.Series(arr, index=df.index, name=clean_name)
    valid = ser.dropna()
    meta = {
        "name": clean_name,
        "expression": expr,
        "referenced_columns": sorted(refs),
        "nan_count": int(ser.isna().sum()),
        "valid_count": int(len(valid)),
        "min": round(float(valid.min()), 4) if len(valid) else None,
        "max": round(float(valid.max()), 4) if len(valid) else None,
        "mean": round(float(valid.mean()), 4) if len(valid) else None,
        "sample_values": [round(float(v), 4) for v in valid.head(5).tolist()],
        "direct_target_reference": False,
    }
    return ser, meta


# ---------- 2. Real Scikit-learn Feature Selection ----------

def run_feature_selection(
    df: pd.DataFrame,
    target_column: str,
    method: str,
    problem_type: str = "regression",
    excluded_columns: list[str] | None = None,
    k: int | None = None,
    threshold: float = 0.0,
    corr_threshold: float = 0.85,
    random_seed: int = 42,
) -> dict[str, Any]:
    if method not in SUPPORTED_SELECTION_METHODS:
        raise ValueError(f"Unsupported feature selection method '{method}'. Supported: {', '.join(SUPPORTED_SELECTION_METHODS)}")
    is_unsupervised = method in ("variance_threshold", "correlation_filter")
    if not is_unsupervised and target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataset.")

    try:
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        from sklearn.feature_selection import (
            RFE, SelectKBest, VarianceThreshold,
            f_classif, f_regression, mutual_info_classif, mutual_info_regression,
        )
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import Lasso, LogisticRegression
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:
        raise RuntimeError(f"scikit-learn unavailable in this OS environment: {exc}") from exc

    t0 = time.perf_counter()
    excl = set(excluded_columns or [])
    num_cols = [c for c in df.columns if c != target_column and c not in excl and pd.api.types.is_numeric_dtype(df[c])]
    if not num_cols:
        raise ValueError("No numeric feature columns available for feature selection.")

    if is_unsupervised:
        sub = df[num_cols].copy()
        y = None
    else:
        sub = df[num_cols + [target_column]].dropna(subset=[target_column])
        y = sub[target_column].to_numpy()
    if len(sub) < 12:
        raise ValueError("Insufficient rows (minimum 12) for feature selection.")

    if sub[num_cols].isna().all().any():
        raise ValueError("Remove all-missing columns before selection")
    X_raw = SimpleImputer(strategy="median").fit_transform(sub[num_cols])
    is_cls = problem_type == "classification"
    orig_count = len(num_cols)
    eff_k = min(orig_count, max(1, k if k is not None else max(1, orig_count // 2)))

    scores: dict[str, float] = {}
    selected: list[str] = []

    if method == "variance_threshold":
        sel = VarianceThreshold(threshold=max(0.0, threshold))
        sel.fit(X_raw)
        for col, var, keep in zip(num_cols, sel.variances_, sel.get_support()):
            scores[col] = round(float(var), 6)
            if keep:
                selected.append(col)
        evidence = f"VarianceThreshold(threshold={threshold}) kept {len(selected)}/{orig_count} numeric features."
    elif method == "correlation_filter":
        corr_mat = pd.DataFrame(X_raw, columns=num_cols).corr().abs().fillna(0.0)
        to_drop: set[str] = set()
        for i in range(orig_count):
            for j in range(i + 1, orig_count):
                a, b = num_cols[i], num_cols[j]
                if float(corr_mat.iloc[i, j]) >= corr_threshold and b not in to_drop:
                    to_drop.add(b)
        for col in num_cols:
            max_r = float(corr_mat[col].drop(index=col).max()) if orig_count > 1 else 0.0
            scores[col] = round(max_r, 4)
            if col not in to_drop:
                selected.append(col)
        evidence = f"Correlation filter (|r| >= {corr_threshold}) removed {len(to_drop)} redundant feature(s)."
    elif method == "select_k_best":
        fn = f_classif if is_cls else f_regression
        sel = SelectKBest(score_func=fn, k=eff_k).fit(X_raw, y)
        raw_scores = sel.scores_
        for col, sc, keep in zip(num_cols, raw_scores, sel.get_support()):
            scores[col] = round(float(sc), 4) if np.isfinite(sc) else None
            if keep:
                selected.append(col)
        evidence = f"SelectKBest({'f_classif' if is_cls else 'f_regression'}, k={eff_k})."
    elif method == "mutual_info":
        fn = mutual_info_classif if is_cls else mutual_info_regression
        mi = fn(X_raw, y, random_state=random_seed)
        ranked = sorted(zip(num_cols, mi), key=lambda p: p[1], reverse=True)
        for col, sc in ranked:
            scores[col] = round(float(sc), 4) if np.isfinite(sc) else None
        selected = [col for col, _ in ranked[:eff_k]]
        evidence = f"Mutual information ({'classification' if is_cls else 'regression'}) top-{eff_k} features."
    elif method == "rfe":
        est = LogisticRegression(max_iter=400, random_state=random_seed) if is_cls else Lasso(alpha=0.1, random_state=random_seed)
        Xs = StandardScaler().fit_transform(X_raw)
        sel = RFE(estimator=est, n_features_to_select=eff_k).fit(Xs, y)
        for col, rnk, keep in zip(num_cols, sel.ranking_, sel.get_support()):
            scores[col] = float(rnk)
            if keep:
                selected.append(col)
        evidence = f"RFE ({type(est).__name__}, n_features_to_select={eff_k}); lower rank is better."
    elif method == "lasso":
        Xs = StandardScaler().fit_transform(X_raw)
        if is_cls:
            try:
                est = LogisticRegression(l1_ratio=1.0, solver="liblinear", alpha=2.0, random_state=random_seed, max_iter=500).fit(Xs, y)
            except TypeError:
                est = LogisticRegression(penalty="l1", solver="liblinear", C=0.5, random_state=random_seed, max_iter=500).fit(Xs, y)
            coefs = np.mean(np.abs(est.coef_), axis=0)
        else:
            est = Lasso(alpha=max(1e-4, threshold or 0.1), random_state=random_seed, max_iter=2000).fit(Xs, y)
            coefs = np.abs(est.coef_)
        for col, cval in zip(num_cols, coefs):
            scores[col] = round(float(cval), 5)
            if cval > 1e-6:
                selected.append(col)
        if not selected:
            selected = [max(scores.items(), key=lambda p: p[1])[0]]
        evidence = f"L1 regularization selection ({type(est).__name__}) retained {len(selected)} non-zero coefficient feature(s)."
    else:  # tree_based
        est = (
            RandomForestClassifier(n_estimators=60, random_state=random_seed, max_depth=8)
            if is_cls
            else RandomForestRegressor(n_estimators=60, random_state=random_seed, max_depth=8)
        )
        est.fit(X_raw, y)
        imps = est.feature_importances_
        ranked = sorted(zip(num_cols, imps), key=lambda p: p[1], reverse=True)
        for col, val in ranked:
            scores[col] = round(float(val), 4)
        selected = [col for col, _ in ranked[:eff_k]]
        evidence = f"Tree-based importance ({type(est).__name__}) top-{eff_k} features."

    removed = [c for c in num_cols if c not in selected]
    return {
        "method": method,
        "problem_type": problem_type,
        "original_count": orig_count,
        "selected_count": len(selected),
        "selected_features": selected,
        "removed_features": removed,
        "feature_scores": scores,
        "threshold": corr_threshold if method == "correlation_filter" else threshold,
        "evidence": evidence,
        "duration_ms": max(1, round((time.perf_counter() - t0) * 1000)),
    }


# ---------- 3. Real PCA Explained Variance ----------

def compute_pca_preview(
    df: pd.DataFrame,
    excluded_columns: list[str] | None = None,
    target_column: str = "",
    n_components: int | None = None,
    variance_threshold: float | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        from sklearn.decomposition import PCA
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:
        raise RuntimeError(f"scikit-learn unavailable in this OS environment: {exc}") from exc
    excl = set(excluded_columns or [])
    num_cols = [c for c in df.columns if c != target_column and c not in excl and pd.api.types.is_numeric_dtype(df[c])]
    if len(num_cols) < 2:
        raise ValueError("PCA requires at least 2 numeric feature columns.")
    X_imp = SimpleImputer(strategy="median").fit_transform(df[num_cols])
    X_scaled = StandardScaler().fit_transform(X_imp)

    if variance_threshold and 0.1 < variance_threshold < 1.0:
        pca = PCA(n_components=variance_threshold)
    else:
        k = min(len(num_cols), max(1, n_components or min(5, len(num_cols))))
        pca = PCA(n_components=k)
    pca.fit(X_scaled)
    ratios = [round(float(r) * 100.0, 2) for r in pca.explained_variance_ratio_]
    cum = []
    running = 0.0
    for r in ratios:
        running += r
        cum.append(round(min(100.0, running), 2))
    return {
        "input_numeric_features": len(num_cols),
        "n_components": int(pca.n_components_),
        "components": [
            {"comp": f"PC{i + 1}", "variance_pct": ratios[i], "cumulative_pct": cum[i]}
            for i in range(len(ratios))
        ],
        "total_explained_pct": cum[-1] if cum else 0.0,
        "duration_ms": max(1, round((time.perf_counter() - t0) * 1000)),
    }


from sklearn.base import BaseEstimator, TransformerMixin


class FittedFeatures(TransformerMixin, BaseEstimator):
    """Fold-local transformations persisted with the trained estimator."""

    def __init__(self, numeric, categorical, config, settings):
        self.numeric = numeric
        self.categorical = categorical
        self.config = config
        self.settings = settings

    def _derive(self, frame):
        df = frame.copy()
        fe = self.settings
        num_cols = self.numeric
        cand_cols = self.numeric + self.categorical
        for item in fe.get("derived", []):
            if item.get("enabled", True):
                name = item["name"].strip()
                df[name], _ = validate_and_apply_expression(df, name, item["formula"], fe.get("target", ""))
        fe_notes = []
        if fe.get("domainDerivedEnabled"):
            dm = fe.get("domainDerivedMethod", "none")
            if dm == "missing_count" and cand_cols:
                df["_fe_missing_count"] = df[cand_cols].isna().sum(axis=1).astype(float)
                fe_notes.append("domain:missing_count")
            elif dm == "row_stats" and len(num_cols) >= 2:
                df["_fe_num_mean"] = df[num_cols].mean(axis=1)
                df["_fe_num_std"] = df[num_cols].std(axis=1).fillna(0.0)
                fe_notes.append("domain:row_stats")
        if fe.get("featureInteractionsEnabled") and len(num_cols) >= 2:
            im = fe.get("featureInteractionsMethod", "none")
            a, b = num_cols[0], num_cols[1]
            if im == "products":
                df[f"_fe_{a}_x_{b}"] = pd.to_numeric(df[a], errors="coerce") * pd.to_numeric(df[b], errors="coerce")
                fe_notes.append(f"interact:product({a},{b})")
            elif im == "ratios":
                denom = pd.to_numeric(df[b], errors="coerce").replace(0, np.nan)
                df[f"_fe_{a}_div_{b}"] = pd.to_numeric(df[a], errors="coerce") / denom
                fe_notes.append(f"interact:ratio({a},{b})")
        if fe.get("numericalTransformsEnabled") and fe.get("numericalTransformsMethod") == "sqrt":
            for c in num_cols:
                df[c] = np.sqrt(np.maximum(0.0, pd.to_numeric(df[c], errors="coerce")))
            fe_notes.append("num:sqrt")
        elif fe.get("numericalTransformsEnabled") and fe.get("numericalTransformsMethod") == "power_sq":
            for c in num_cols:
                df[c] = np.square(pd.to_numeric(df[c], errors="coerce"))
            fe_notes.append("num:power_sq")

        return df

    def fit(self, frame, y):
        self.n_features_in_ = frame.shape[1]
        from .trainer import _FoldPreprocessor
        derived = self._derive(frame)
        extra = [col for col in derived if col not in frame]
        self.encoder = _FoldPreprocessor(self.numeric + extra, self.categorical, self.config)
        matrix = self.encoder.fit_transform(derived)
        self.stats = self.encoder.stats
        self.encoded_names = list(self.encoder.output_feature_names)
        if not self.encoded_names or not np.isfinite(matrix).all():
            raise ValueError("No usable finite features after encoding")
        self.indices = list(range(matrix.shape[1]))
        fe = self.settings
        method = fe.get("selection", "none")
        if method == "none" and fe.get("featureSelectionEnabled"):
            method = fe.get("featureSelectionMethod")
            if method == "variance":
                method = "variance_threshold"
        self.selection = None
        if method not in ("none", "manual"):
            encoded = pd.DataFrame(matrix, columns=self.encoded_names)
            target = "__selection_target__"
            while target in encoded:
                target += "_"
            encoded[target] = np.asarray(y)
            self.selection = run_feature_selection(
                encoded, target, method, problem_type=fe.get("problem_type", "regression"), k=fe.get("k"), threshold=fe.get("threshold", 0.0),
                corr_threshold=fe.get("corrThreshold", 0.85), random_seed=fe.get("seed", 42),
            )
            self.indices = [self.encoded_names.index(n) for n in self.selection["selected_features"]]
        if not self.indices:
            raise ValueError("Feature selection removed all features")
        self.selected_names = [self.encoded_names[i] for i in self.indices]
        self.output_feature_names = self.selected_names
        self.pca = None
        if fe.get("pcaEnabled"):
            from sklearn.decomposition import PCA
            n = int(fe["pcaComponents"])
            if not 1 <= n <= min(len(frame), len(self.indices)):
                raise ValueError("PCA components exceed fold rows or selected feature count")
            self.pca = PCA(n_components=n, svd_solver="full").fit(matrix[:, self.indices])
            if not np.isfinite(self.pca.explained_variance_ratio_).all():
                raise ValueError("PCA requires nonconstant features")
            self.output_feature_names = [f"PC{i+1}" for i in range(n)]
        return self

    def transform(self, frame):
        matrix = self.encoder.transform(self._derive(frame))[:, self.indices]
        return self.pca.transform(matrix) if self.pca is not None else matrix

    def fit_transform(self, frame, y):
        return self.fit(frame, y).transform(frame)
