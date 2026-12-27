"""
ProvAI AutoML — Genuine Model Explainability & Feature Importance Engine.

Guarantees:
  - ZERO fake native importance or SHAP proxies (NEVER derives native/SHAP from permutation importance).
  - Strictly uses the VALIDATION partition (never accesses the locked final holdout dataset).
  - Maps transformed feature names (ColumnTransformer / OneHotEncoder / _FoldPreprocessor) back to
    original input features.
  - Enforces configurable sample limits to bound CPU & memory usage.
  - Returns explicit {status: "unavailable", reason: "..."} whenever a method is unsupported
    for an estimator or when an optional library (e.g. shap) cannot be loaded.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd


def map_transformed_to_original(
    transformed_names: list[str],
    original_features: list[str],
) -> list[str]:
    """
    Maps transformed column names back to their original input feature names.

    Handles:
      - sklearn ColumnTransformer prefixes: "num__sqft", "cat__region_East", "remainder__x"
      - _FoldPreprocessor names: "region=East", "region_freq", "region_ord", "sqft"
      - Fallback longest-prefix match against original_features.
    """
    orig_set = set(original_features)
    orig_sorted = sorted(original_features, key=len, reverse=True)
    mapped: list[str] = []

    for raw in transformed_names:
        name = str(raw)
        if name in orig_set:
            mapped.append(name)
            continue

        # Strip sklearn transformer prefix (e.g. "num__", "cat__", "remainder__")
        stripped = name.split("__", 1)[1] if "__" in name else name
        if stripped in orig_set:
            mapped.append(stripped)
            continue

        # Strip _FoldPreprocessor one-hot separator ("col=value")
        if "=" in stripped:
            cand = stripped.split("=", 1)[0]
            if cand in orig_set:
                mapped.append(cand)
                continue

        # Strip known encoding suffixes ("_freq", "_ord")
        matched = None
        for suffix in ("_freq", "_ord"):
            if stripped.endswith(suffix):
                cand = stripped[: -len(suffix)]
                if cand in orig_set:
                    matched = cand
                    break
        if matched:
            mapped.append(matched)
            continue

        # Longest prefix match (handles sklearn OneHotEncoder "col_category")
        for orig in orig_sorted:
            if stripped.startswith(orig + "_"):
                matched = orig
                break
        mapped.append(matched if matched else stripped)

    return mapped


def _aggregate_by_original(
    values: np.ndarray,
    transformed_names: list[str],
    original_features: list[str],
    signed: bool = False,
) -> dict[str, float]:
    mapped = map_transformed_to_original(transformed_names, original_features)
    agg: dict[str, float] = {f: 0.0 for f in original_features}
    for orig, val in zip(mapped, values):
        fv = float(val)
        if not np.isfinite(fv):
            continue
        if orig not in agg:
            agg[orig] = 0.0
        agg[orig] += fv if signed else abs(fv)
    return agg


def _score_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    problem_type: str,
) -> float:
    if problem_type == "classification":
        return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    if ss_tot <= 1e-12:
        return 0.0
    return 1.0 - (ss_res / ss_tot)


def _get_transformed_names(preprocessor: Any, n_transformed: int, original_features: list[str]) -> list[str]:
    if hasattr(preprocessor, "output_feature_names") and preprocessor.output_feature_names:
        names = list(preprocessor.output_feature_names)
        if len(names) == n_transformed:
            return names
    if hasattr(preprocessor, "get_feature_names_out"):
        try:
            names = [str(n) for n in preprocessor.get_feature_names_out()]
            if len(names) == n_transformed:
                return names
        except Exception:
            pass
    if len(original_features) == n_transformed:
        return list(original_features)
    return [f"feature_{i}" for i in range(n_transformed)]


def compute_permutation_importance(
    estimator: Any,
    preprocessor: Any,
    df_val: pd.DataFrame,
    y_val: np.ndarray,
    original_features: list[str],
    problem_type: str = "regression",
    n_repeats: int = 4,
    max_eval_samples: int = 2000,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Genuine permutation importance computed strictly on the validation partition."""
    t0 = time.perf_counter()
    if len(df_val) < 5 or not original_features:
        return {
            "status": "unavailable",
            "reason": "Insufficient validation rows (< 5) for permutation importance.",
            "features": [],
        }

    eval_n = min(len(df_val), max(5, int(max_eval_samples)))
    df_eval = df_val[original_features].iloc[:eval_n].copy()
    y_eval = np.asarray(y_val[:eval_n])
    metric_name = "accuracy" if problem_type == "classification" else "r2"

    try:
        X_base = preprocessor.transform(df_eval)
        base_score = _score_predictions(y_eval, estimator.predict(X_base), problem_type)
    except Exception as exc:
        return {
            "status": "unavailable",
            "reason": f"Baseline validation scoring failed: {exc}",
            "features": [],
        }

    rng = np.random.default_rng(random_seed)
    eff_repeats = max(2, min(10, int(n_repeats)))
    rows = []
    for feat in original_features:
        drops: list[float] = []
        orig_vals = df_eval[feat].to_numpy()
        for _ in range(eff_repeats):
            df_p = df_eval.copy()
            df_p[feat] = rng.permutation(orig_vals)
            sc = _score_predictions(y_eval, estimator.predict(preprocessor.transform(df_p)), problem_type)
            drops.append(base_score - sc)
        rows.append({
            "feature": feat,
            "importance": round(float(np.mean(drops)), 5),
            "std": round(float(np.std(drops)), 5),
        })
    rows.sort(key=lambda r: r["importance"], reverse=True)
    return {
        "status": "available",
        "partition": "validation",
        "metric": metric_name,
        "sample_count": int(eval_n),
        "n_repeats": eff_repeats,
        "baseline_score": round(float(base_score), 5),
        "duration_ms": max(1, round((time.perf_counter() - t0) * 1000)),
        "features": rows,
    }


def compute_native_importance(
    estimator: Any,
    transformed_names: list[str],
    original_features: list[str],
) -> dict[str, Any]:
    """Reads actual estimator.feature_importances_ (never substitutes permutation importance)."""
    if not hasattr(estimator, "feature_importances_"):
        return {
            "status": "unavailable",
            "source_attribute": "feature_importances_",
            "reason": f"{type(estimator).__name__} does not expose native feature_importances_.",
            "features": [],
        }
    try:
        raw = np.asarray(estimator.feature_importances_, dtype=float)
    except Exception as exc:
        return {
            "status": "unavailable",
            "source_attribute": "feature_importances_",
            "reason": f"Failed to read feature_importances_: {exc}",
            "features": [],
        }
    if raw.ndim != 1 or len(raw) == 0:
        return {
            "status": "unavailable",
            "source_attribute": "feature_importances_",
            "reason": "feature_importances_ is empty or invalid shape.",
            "features": [],
        }
    names = transformed_names if len(transformed_names) == len(raw) else [f"feature_{i}" for i in range(len(raw))]
    agg = _aggregate_by_original(raw, names, original_features, signed=False)
    rows = [{"feature": f, "importance": round(float(v), 5)} for f, v in agg.items()]
    rows.sort(key=lambda r: r["importance"], reverse=True)
    return {
        "status": "available",
        "source_attribute": "feature_importances_",
        "estimator": type(estimator).__name__,
        "transformed_count": int(len(raw)),
        "features": rows,
        "transformed_features": [
            {"name": n, "importance": round(float(v), 5)}
            for n, v in sorted(zip(names, raw), key=lambda p: abs(float(p[1])), reverse=True)[:30]
        ],
    }


def compute_coefficient_importance(
    estimator: Any,
    transformed_names: list[str],
    original_features: list[str],
) -> dict[str, Any]:
    """Reads actual estimator.coef_ for linear models (never substitutes another metric)."""
    if not hasattr(estimator, "coef_"):
        return {
            "status": "unavailable",
            "source_attribute": "coef_",
            "reason": f"{type(estimator).__name__} does not expose linear model coefficients (coef_).",
            "features": [],
        }
    try:
        coef = np.asarray(estimator.coef_, dtype=float)
    except Exception as exc:
        return {
            "status": "unavailable",
            "source_attribute": "coef_",
            "reason": f"Failed to read coef_: {exc}",
            "features": [],
        }
    if coef.size == 0:
        return {
            "status": "unavailable",
            "source_attribute": "coef_",
            "reason": "coef_ array is empty.",
            "features": [],
        }
    if coef.ndim == 2:
        mag = np.mean(np.abs(coef), axis=0)
        signed_vec = coef[0] if coef.shape[0] == 1 else np.mean(coef, axis=0)
    else:
        mag = np.abs(coef)
        signed_vec = coef

    names = transformed_names if len(transformed_names) == len(mag) else [f"feature_{i}" for i in range(len(mag))]
    agg_mag = _aggregate_by_original(mag, names, original_features, signed=False)
    agg_signed = _aggregate_by_original(signed_vec, names, original_features, signed=True)
    rows = [
        {
            "feature": f,
            "importance": round(float(agg_mag.get(f, 0.0)), 5),
            "coefficient": round(float(agg_signed.get(f, 0.0)), 5),
        }
        for f in agg_mag
    ]
    rows.sort(key=lambda r: r["importance"], reverse=True)
    return {
        "status": "available",
        "source_attribute": "coef_",
        "estimator": type(estimator).__name__,
        "is_multiclass": bool(coef.ndim == 2 and coef.shape[0] > 1),
        "transformed_count": int(len(mag)),
        "features": rows,
        "transformed_features": [
            {"name": n, "coefficient": round(float(s), 5), "abs_coefficient": round(float(m), 5)}
            for n, s, m in sorted(zip(names, signed_vec, mag), key=lambda p: float(p[2]), reverse=True)[:30]
        ],
    }


def _try_import_shap() -> tuple[Any | None, str | None]:
    try:
        import shap  # type: ignore

        return shap, None
    except Exception as exc:
        return None, f"SHAP library unavailable in this environment: {type(exc).__name__}: {exc}"


def compute_shap_explanations(
    estimator: Any,
    X_background: np.ndarray,
    X_eval: np.ndarray,
    transformed_names: list[str],
    original_features: list[str],
    problem_type: str = "regression",
    max_background_samples: int = 100,
    max_eval_samples: int = 200,
    max_local_samples: int = 15,
) -> dict[str, Any]:
    """
    Computes genuine global & local SHAP explanations using the real `shap` library.
    NEVER computes a proxy or substitutes permutation importance.
    """
    t0 = time.perf_counter()
    shap_mod, err = _try_import_shap()
    if shap_mod is None:
        return {
            "status": "unavailable",
            "reason": err or "SHAP package is not installed.",
            "explainer": None,
            "global": [],
            "local_samples": [],
        }

    bg = np.asarray(X_background[: max(10, int(max_background_samples))], dtype=float)
    ev = np.asarray(X_eval[: max(1, int(max_eval_samples))], dtype=float)
    if len(ev) == 0:
        return {
            "status": "unavailable",
            "reason": "No validation samples available for SHAP.",
            "explainer": None,
            "global": [],
            "local_samples": [],
        }

    est_name = type(estimator).__name__.lower()
    is_tree = hasattr(estimator, "feature_importances_") and any(
        k in est_name for k in ("tree", "forest", "boost", "xgb", "lgbm", "catboost")
    )
    is_linear = hasattr(estimator, "coef_") and any(
        k in est_name for k in ("linear", "ridge", "lasso", "elastic", "logistic")
    )

    explainer = None
    explainer_name = ""
    try:
        if is_tree:
            explainer = shap_mod.TreeExplainer(estimator)
            explainer_name = "TreeExplainer"
            raw_sv = explainer.shap_values(ev)
        elif is_linear:
            explainer = shap_mod.LinearExplainer(estimator, bg)
            explainer_name = "LinearExplainer"
            raw_sv = explainer.shap_values(ev)
        else:
            # Bounded KernelExplainer only on small capped sample budgets
            small_bg = shap_mod.kmeans(bg, min(15, len(bg))) if len(bg) > 15 else bg
            small_ev = ev[: min(40, len(ev))]
            fn = estimator.predict_proba if (problem_type == "classification" and hasattr(estimator, "predict_proba")) else estimator.predict
            explainer = shap_mod.KernelExplainer(fn, small_bg)
            explainer_name = "KernelExplainer"
            raw_sv = explainer.shap_values(small_ev, nsamples=60, silent=True)
            ev = small_ev
    except Exception as exc:
        return {
            "status": "unavailable",
            "reason": f"SHAP {explainer_name or 'explainer'} failed for {type(estimator).__name__}: {exc}",
            "explainer": explainer_name or None,
            "global": [],
            "local_samples": [],
        }

    # Normalize SHAP output across binary/multiclass/regression shapes
    sv_arr = raw_sv
    class_idx: int | None = None
    if isinstance(sv_arr, list):
        class_idx = 1 if len(sv_arr) == 2 else 0
        sv_arr = np.asarray(sv_arr[class_idx], dtype=float)
    else:
        sv_arr = np.asarray(sv_arr, dtype=float)
        if sv_arr.ndim == 3:
            class_idx = 1 if sv_arr.shape[2] == 2 else 0
            sv_arr = sv_arr[:, :, class_idx]

    if sv_arr.ndim != 2 or sv_arr.shape[1] == 0:
        return {
            "status": "unavailable",
            "reason": f"Unexpected SHAP value shape: {sv_arr.shape}",
            "explainer": explainer_name,
            "global": [],
            "local_samples": [],
        }

    base_val = explainer.expected_value
    if isinstance(base_val, (list, np.ndarray)):
        bv_arr = np.asarray(base_val, dtype=float).ravel()
        base_scalar = float(bv_arr[class_idx]) if (class_idx is not None and class_idx < len(bv_arr)) else float(bv_arr[0])
    else:
        base_scalar = float(base_val)

    names = transformed_names if len(transformed_names) == sv_arr.shape[1] else [f"feature_{i}" for i in range(sv_arr.shape[1])]
    mean_abs = np.mean(np.abs(sv_arr), axis=0)
    agg_global = _aggregate_by_original(mean_abs, names, original_features, signed=False)
    global_rows = [{"feature": f, "mean_abs_shap": round(float(v), 5)} for f, v in agg_global.items()]
    global_rows.sort(key=lambda r: r["mean_abs_shap"], reverse=True)

    # Local explanations mapped back to original input features (additive!)
    local_samples = []
    n_local = min(len(ev), max(1, int(max_local_samples)))
    preds = estimator.predict(ev[:n_local])
    for idx in range(n_local):
        signed_agg = _aggregate_by_original(sv_arr[idx], names, original_features, signed=True)
        contribs = [
            {"feature": f, "contribution": round(float(val), 5)}
            for f, val in sorted(signed_agg.items(), key=lambda p: abs(float(p[1])), reverse=True)
        ]
        pred_raw = preds[idx]
        local_samples.append({
            "sample_index": int(idx),
            "base_value": round(base_scalar, 5),
            "prediction": round(float(pred_raw), 5) if isinstance(pred_raw, (int, float, np.number)) else str(pred_raw),
            "contributions": contribs,
        })

    return {
        "status": "available",
        "partition": "validation",
        "explainer": explainer_name,
        "shap_version": getattr(shap_mod, "__version__", ""),
        "background_samples": int(len(bg)),
        "eval_samples": int(len(ev)),
        "base_value": round(base_scalar, 5),
        "duration_ms": max(1, round((time.perf_counter() - t0) * 1000)),
        "global": global_rows,
        "local_samples": local_samples,
    }


def compute_full_explainability(
    estimator: Any,
    preprocessor: Any,
    df_train_bg: pd.DataFrame,
    df_val: pd.DataFrame,
    y_val: np.ndarray,
    original_features: list[str],
    problem_type: str = "regression",
    n_repeats: int = 4,
    max_background_samples: int = 100,
    max_eval_samples: int = 200,
    max_perm_samples: int = 2000,
    max_local_samples: int = 15,
    random_seed: int = 42,
) -> dict[str, Any]:
    """
    Runs ALL applicable explainability methods strictly on the VALIDATION partition
    (never accesses the locked final holdout dataset!).
    """
    X_bg = preprocessor.transform(df_train_bg[original_features].iloc[:max_background_samples])
    X_val = preprocessor.transform(df_val[original_features].iloc[: max(max_eval_samples, 10)])
    transformed_names = _get_transformed_names(preprocessor, X_val.shape[1], original_features)

    perm = compute_permutation_importance(
        estimator, preprocessor, df_val, y_val, original_features,
        problem_type=problem_type, n_repeats=n_repeats,
        max_eval_samples=max_perm_samples, random_seed=random_seed,
    )
    native = compute_native_importance(estimator, transformed_names, original_features)
    coefs = compute_coefficient_importance(estimator, transformed_names, original_features)
    shap_res = compute_shap_explanations(
        estimator, X_bg, X_val, transformed_names, original_features,
        problem_type=problem_type, max_background_samples=max_background_samples,
        max_eval_samples=max_eval_samples, max_local_samples=max_local_samples,
    )

    # Backwards-compatible featureImportances list: NULL when method unavailable (NEVER fabricated!)
    perm_map = {r["feature"]: r for r in perm.get("features", [])}
    native_map = {r["feature"]: r["importance"] for r in native.get("features", [])} if native["status"] == "available" else {}
    coef_map = {r["feature"]: r["coefficient"] for r in coefs.get("features", [])} if coefs["status"] == "available" else {}
    shap_map = {r["feature"]: r["mean_abs_shap"] for r in shap_res.get("global", [])} if shap_res["status"] == "available" else {}

    summary = []
    for feat in original_features:
        pr = perm_map.get(feat)
        summary.append({
            "feature": feat,
            "permutation": pr["importance"] if pr else None,
            "permutationStd": pr["std"] if pr else None,
            "native": native_map.get(feat) if native["status"] == "available" else None,
            "coefficient": coef_map.get(feat) if coefs["status"] == "available" else None,
            "shap": shap_map.get(feat) if shap_res["status"] == "available" else None,
        })
    summary.sort(key=lambda r: (r["permutation"] if r["permutation"] is not None else -1e9), reverse=True)

    return {
        "partition": "validation",
        "problem_type": problem_type,
        "estimator": type(estimator).__name__,
        "original_feature_count": len(original_features),
        "transformed_feature_count": int(X_val.shape[1]),
        "transformed_to_original": dict(zip(transformed_names, map_transformed_to_original(transformed_names, original_features))),
        "methods": {
            "permutation": perm,
            "native": native,
            "coefficients": coefs,
            "shap": shap_res,
        },
        "feature_importances": summary,
    }
