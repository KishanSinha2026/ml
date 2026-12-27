"""
ProvAI AutoML — Genuine Conventional ML Time-Series Forecasting Engine.

Uses strictly chronological sorting, leakage-safe lagged & shifted rolling features,
TimeSeriesSplit cross-validation, untouched final holdout evaluation, and recursive
multi-step forecasting (Ridge, Random Forest, Gradient Boosting + Naive Baseline).
"""

from __future__ import annotations

import time
from typing import Any

import mlflow
import numpy as np
import pandas as pd

SUPPORTED_FORECASTERS = {
    "naive_last": "Naive Last-Value Baseline",
    "ridge_lag": "Ridge (Lag Features)",
    "random_forest_lag": "Random Forest (Lag Features)",
    "gradient_boosting_lag": "Gradient Boosting (Lag Features)",
}


def _safe_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    mask = np.abs(y_true) > 1e-8
    if not np.any(mask):
        return None
    return round(float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0), 4)


def _metrics(y_true: np.ndarray, y_pred: np.ndarray, in_sample_naive_mae: float | None = None) -> dict[str, Any]:
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    smape_mask = denom > 1e-8
    smape = round(float(np.mean(np.abs(err[smape_mask]) / denom[smape_mask]) * 100.0), 4) if np.any(smape_mask) else None
    mase = round(mae / in_sample_naive_mae, 4) if (in_sample_naive_mae is not None and in_sample_naive_mae > 1e-8) else None
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "mape": _safe_mape(y_true, y_pred),
        "smape": smape,
        "mase": mase,
        "r2": round(r2, 4),
    }


def _build_lag_frame(values: np.ndarray, n_lags: int) -> tuple[np.ndarray, np.ndarray]:
    """Builds strictly past-only lag + shifted rolling mean/std matrix (zero future leakage)."""
    rows, targets = [], []
    for i in range(n_lags, len(values)):
        window = values[i - n_lags : i]
        feats = list(window[::-1]) + [float(np.mean(window)), float(np.std(window))]
        rows.append(feats)
        targets.append(float(values[i]))
    return np.asarray(rows, dtype=float), np.asarray(targets, dtype=float)


def train_forecasting_suite(
    df: pd.DataFrame,
    *,
    time_column: str,
    target_column: str,
    algorithms: list[str] | None = None,
    n_lags: int = 4,
    horizon: int = 3,
    cv_folds: int = 3,
    test_size: float = 0.2,
    random_seed: int = 42,
    optuna_enabled: bool = False,
    optuna_trials: int = 6,
    optimization_metric: str = "rmse",
    expose_holdout: bool = False,
    mlflow_tracking_uri: str | None = None,
    mlflow_experiment_name: str = "provai_forecasting",
) -> dict[str, Any]:
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    if optimization_metric not in ("rmse", "mae", "smape"):
        raise ValueError(f"Unsupported forecasting optimization_metric '{optimization_metric}'. Choose one of: rmse, mae, smape.")
    opt_metric = optimization_metric

    t0 = time.perf_counter()
    if time_column not in df.columns or target_column not in df.columns:
        raise ValueError(f"Both time_column ('{time_column}') and target_column ('{target_column}') must exist.")
    work = df[[time_column, target_column]].copy()
    work["__t__"] = pd.to_datetime(work[time_column], errors="coerce")
    work["__y__"] = pd.to_numeric(work[target_column], errors="coerce")
    work = work.dropna(subset=["__t__", "__y__"]).sort_values("__t__", kind="mergesort").reset_index(drop=True)
    # Aggregate duplicate timestamps honestly by mean so the series is strictly ordered
    series_df = work.groupby("__t__", as_index=False)["__y__"].mean().sort_values("__t__").reset_index(drop=True)
    values = series_df["__y__"].to_numpy(dtype=float)

    eff_lags = max(1, min(int(n_lags), max(1, len(values) // 6)))
    if len(values) < max(20, eff_lags + 12):
        raise ValueError(f"Time series too short ({len(values)} unique timestamps) for lag={eff_lags} forecasting.")

    X_all, y_all = _build_lag_frame(values, eff_lags)
    n_hold = max(2, int(round(len(y_all) * min(0.4, max(0.1, float(test_size))))))
    if len(y_all) - n_hold < max(8, cv_folds + 3):
        n_hold = max(2, len(y_all) // 5)
    split_idx = len(y_all) - n_hold
    X_train, y_train = X_all[:split_idx], y_all[:split_idx]
    X_hold, y_hold = X_all[split_idx:], y_all[split_idx:]
    eff_folds = max(2, min(int(cv_folds), len(y_train) // 3))
    tscv = TimeSeriesSplit(n_splits=eff_folds)

    requested = [a for a in (algorithms or ["ridge_lag", "random_forest_lag", "gradient_boosting_lag"]) if a != "naive_last"]
    unsupported = [a for a in requested if a not in SUPPORTED_FORECASTERS]
    if unsupported:
        raise ValueError(f"Unsupported forecasting algorithm(s): {unsupported}. Supported: {list(SUPPORTED_FORECASTERS.keys())}")
    plan = [("naive_last", True)] + [(a, False) for a in requested]

    def _build_model(aid: str, p: dict[str, Any] | None = None):
        hp = p or {}
        if aid == "ridge_lag":
            return Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=float(hp.get("alpha", 1.0))))])
        if aid == "random_forest_lag":
            return RandomForestRegressor(
                n_estimators=int(hp.get("n_estimators", 60)),
                max_depth=int(hp.get("max_depth", 6)),
                min_samples_leaf=int(hp.get("min_samples_leaf", 1)),
                random_state=random_seed,
            )
        if aid == "gradient_boosting_lag":
            return GradientBoostingRegressor(
                n_estimators=int(hp.get("n_estimators", 60)),
                max_depth=int(hp.get("max_depth", 3)),
                learning_rate=float(hp.get("learning_rate", 0.08)),
                random_state=random_seed,
            )
        return None

    def _cv_eval(aid: str, p: dict[str, Any] | None = None) -> dict[str, float]:
        maes, rmses, smapes = [], [], []
        for tr, va in tscv.split(X_train):
            est_f = _build_model(aid, p)
            est_f.fit(X_train[tr], y_train[tr])
            pr = est_f.predict(X_train[va])
            fm = _metrics(y_train[va], pr)
            maes.append(fm["mae"])
            rmses.append(fm["rmse"])
            if fm["smape"] is not None:
                smapes.append(fm["smape"])
        return {
            "cv_mae_mean": round(float(np.mean(maes)), 4),
            "cv_mae_std": round(float(np.std(maes)), 4),
            "cv_rmse_mean": round(float(np.mean(rmses)), 4),
            "cv_rmse_std": round(float(np.std(rmses)), 4),
            "cv_smape_mean": round(float(np.mean(smapes)), 4) if smapes else 0.0,
        }

    exp_id = ""
    if mlflow_tracking_uri:
        mlflow.set_tracking_uri(mlflow_tracking_uri)
        exp = mlflow.get_experiment_by_name(mlflow_experiment_name)
        exp_id = mlflow.create_experiment(mlflow_experiment_name) if exp is None else exp.experiment_id
        mlflow.set_experiment(experiment_id=exp_id)

    parent_run_id = ""
    parent_ctx = mlflow.start_run(experiment_id=exp_id, run_name=f"forecast_{target_column}", log_system_metrics=False) if mlflow_tracking_uri else None
    results: list[dict[str, Any]] = []
    try:
        if parent_ctx is not None:
            parent_run_id = parent_ctx.__enter__().info.run_id
            mlflow.log_params({
                "time_column": time_column, "target_column": target_column,
                "n_lags": eff_lags, "horizon": int(horizon), "cv_folds": eff_folds,
                "optimization_metric": opt_metric, "optuna_enabled": bool(optuna_enabled),
            })

        in_sample_naive_mae = float(np.mean(np.abs(np.diff(y_train)))) if len(y_train) >= 2 else None
        for aid, is_base in plan:
            mt0 = time.perf_counter()
            best_params: dict[str, Any] = {}
            optuna_history: list[dict[str, Any]] = []
            if is_base:
                b_maes, b_rmses, b_smapes = [], [], []
                for _, va in tscv.split(X_train):
                    bm = _metrics(y_train[va], X_train[va, 0])
                    b_maes.append(bm["mae"])
                    b_rmses.append(bm["rmse"])
                    if bm["smape"] is not None:
                        b_smapes.append(bm["smape"])
                cv_stats = {
                    "cv_mae_mean": round(float(np.mean(b_maes)), 4),
                    "cv_mae_std": round(float(np.std(b_maes)), 4),
                    "cv_rmse_mean": round(float(np.mean(b_rmses)), 4),
                    "cv_rmse_std": round(float(np.std(b_rmses)), 4),
                    "cv_smape_mean": round(float(np.mean(b_smapes)), 4) if b_smapes else 0.0,
                }
                # Multi-step recursive naive baseline matching configured horizon (repeat last observed value before each origin)
                b_hold_list: list[float] = []
                raw_hold_start_b = eff_lags + split_idx
                h_step_b = max(1, int(horizon))
                for offset_b in range(0, len(y_hold), h_step_b):
                    origin_b = raw_hold_start_b + offset_b
                    anchor_val = float(values[origin_b - 1])
                    chunk_b = min(h_step_b, len(y_hold) - offset_b)
                    b_hold_list.extend([anchor_val] * chunk_b)
                hold_pred = np.asarray(b_hold_list, dtype=float)
                history = list(values[-eff_lags:])
                future_preds = [round(float(history[-1]), 4) for _ in range(max(1, int(horizon)))]
            else:
                if optuna_enabled and int(optuna_trials) >= 2:
                    import optuna
                    optuna.logging.set_verbosity(optuna.logging.WARNING)
                    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=random_seed))

                    def _fc_obj(trial):
                        tp: dict[str, Any] = {}
                        if aid == "ridge_lag":
                            tp["alpha"] = trial.suggest_float("alpha", 0.01, 50.0, log=True)
                        elif aid == "random_forest_lag":
                            tp["n_estimators"] = trial.suggest_int("n_estimators", 30, 120, step=15)
                            tp["max_depth"] = trial.suggest_int("max_depth", 2, 10)
                            tp["min_samples_leaf"] = trial.suggest_int("min_samples_leaf", 1, 6)
                        else:
                            tp["n_estimators"] = trial.suggest_int("n_estimators", 30, 120, step=15)
                            tp["max_depth"] = trial.suggest_int("max_depth", 2, 5)
                            tp["learning_rate"] = trial.suggest_float("learning_rate", 0.02, 0.2, log=True)
                        st = _cv_eval(aid, tp)
                        sc = float(st[f"cv_{opt_metric}_mean"])
                        optuna_history.append({"number": trial.number, "params": tp, "score": round(sc, 4), "metric": opt_metric})
                        return sc

                    study.optimize(_fc_obj, n_trials=int(optuna_trials))
                    best_params = dict(study.best_params or {})

                cv_stats = _cv_eval(aid, best_params)
                est = _build_model(aid, best_params)
                est.fit(X_train, y_train)
                # Strictly recursive multi-step holdout rollout matching configured horizon
                # (zero peeking at future observed target values inside each horizon window!)
                hold_pred_list: list[float] = []
                raw_hold_start = eff_lags + split_idx
                h_step = max(1, int(horizon))
                for offset in range(0, len(y_hold), h_step):
                    origin = raw_hold_start + offset
                    buf_h = list(values[origin - eff_lags : origin])
                    chunk_len = min(h_step, len(y_hold) - offset)
                    for _ in range(chunk_len):
                        win_h = np.asarray(buf_h[-eff_lags:], dtype=float)
                        feat_h = np.asarray([list(win_h[::-1]) + [float(np.mean(win_h)), float(np.std(win_h))]], dtype=float)
                        nxt_h = float(est.predict(feat_h)[0])
                        hold_pred_list.append(nxt_h)
                        buf_h.append(nxt_h)
                hold_pred = np.asarray(hold_pred_list, dtype=float)
                # Recursive multi-step future forecast using ONLY past + own predicted values
                buf = list(values[-eff_lags:])
                future_preds = []
                for _ in range(max(1, int(horizon))):
                    win = np.asarray(buf[-eff_lags:], dtype=float)
                    feat = np.asarray([list(win[::-1]) + [float(np.mean(win)), float(np.std(win))]], dtype=float)
                    nxt = float(est.predict(feat)[0])
                    future_preds.append(round(nxt, 4))
                    buf.append(nxt)

            hold_m = _metrics(y_hold, hold_pred, in_sample_naive_mae=in_sample_naive_mae)
            # Keep final holdout metrics gated until champion approval (unless expose_holdout=True)
            metrics = {**hold_m, **cv_stats} if expose_holdout else {**cv_stats}
            run_id = ""
            pyfunc_uri = None
            if mlflow_tracking_uri:
                with mlflow.start_run(experiment_id=exp_id, run_name=aid, nested=True, log_system_metrics=False) as ch:
                    run_id = ch.info.run_id
                    mlflow.log_metrics({k: float(v) for k, v in metrics.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
                    if best_params:
                        mlflow.log_params({f"hp_{k}": v for k, v in best_params.items()})
                    if optuna_history:
                        mlflow.log_param("optuna_trials", len(optuna_history))
                        mlflow.log_dict(optuna_history, "diagnostics/optuna_trials.json")
                    mlflow.log_dict({"horizon": int(horizon), "forecast": future_preds}, "evaluation/forecast.json")
                    # Log genuine MLflow PyFunc preserving lag history & recursive forecasting state
                    tail_hist = [float(v) for v in values[-eff_lags:]]

                    class _ForecastPyfunc(mlflow.pyfunc.PythonModel):
                        def __init__(self, model_obj, n_l, history, baseline_flag):
                            self.model_obj = model_obj
                            self.n_l = n_l
                            self.history = history
                            self.baseline_flag = baseline_flag

                        def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
                            rows = []
                            for _, row in model_input.iterrows():
                                steps = int(row["horizon"]) if "horizon" in model_input.columns else 1
                                buf = list(self.history)
                                out = []
                                for _ in range(max(1, steps)):
                                    if self.baseline_flag or self.model_obj is None:
                                        nxt = float(buf[-1])
                                    else:
                                        w = np.asarray(buf[-self.n_l:], dtype=float)
                                        fv = np.asarray([list(w[::-1]) + [float(np.mean(w)), float(np.std(w))]], dtype=float)
                                        nxt = float(self.model_obj.predict(fv)[0])
                                    out.append(round(nxt, 4))
                                    buf.append(nxt)
                                rows.append({"forecast": out})
                            return pd.DataFrame(rows)

                    sample_in = pd.DataFrame({"horizon": [int(horizon)]})
                    sample_out = pd.DataFrame({"forecast": [future_preds]})
                    from mlflow.models.signature import infer_signature
                    sig = infer_signature(sample_in, sample_out)
                    info = mlflow.pyfunc.log_model(
                        name="pyfunc_model",
                        python_model=_ForecastPyfunc(None if is_base else est, eff_lags, tail_hist, is_base),
                        signature=sig,
                        input_example=sample_in,
                    )
                    loaded = mlflow.pyfunc.load_model(info.model_uri)
                    check = loaded.predict(sample_in)
                    if len(check) != len(sample_in):
                        raise ValueError(f"Forecasting PyFunc returned {len(check)} row(s) for {len(sample_in)} input row(s)")
                    pyfunc_uri = info.model_uri

            results.append({
                "algorithmId": aid,
                "name": SUPPORTED_FORECASTERS[aid],
                "isBaseline": is_base,
                "runId": run_id,
                "pyfuncUri": pyfunc_uri,
                "metrics": metrics,
                "cv_metrics": cv_stats,
                "holdout_locked": not expose_holdout,
                "hyperparameters": best_params,
                "optunaTrials": optuna_history,
                "optimization_metric": opt_metric,
                "forecast": future_preds,
                "durationMs": max(1, round((time.perf_counter() - mt0) * 1000)),
            })

        results.sort(key=lambda r: (1 if r["isBaseline"] else 0, r["metrics"][f"cv_{opt_metric}_mean"]))
        for i, r in enumerate(results):
            r["rank"] = i + 1
    finally:
        if parent_ctx is not None:
            parent_ctx.__exit__(None, None, None)

    return {
        "problem_type": "forecasting",
        "engine": "scikit-learn-timeseries",
        "experiment_id": str(exp_id),
        "parent_run_id": parent_run_id,
        "mlflow_enabled": bool(mlflow_tracking_uri),
        "time_column": time_column,
        "target_column": target_column,
        "n_timestamps": int(len(values)),
        "n_lags": eff_lags,
        "horizon": int(horizon),
        "cv_folds": eff_folds,
        "train_rows": int(len(X_train)),
        "holdout_rows": int(len(X_hold)),
        "validation_strategy": "timeseries_split",
        "evaluation_mode": "recursive_multi_step",
        "holdout_locked": not expose_holdout,
        "optimization_metric": opt_metric,
        "optuna_enabled": bool(optuna_enabled),
        "duration_ms": max(1, round((time.perf_counter() - t0) * 1000)),
        "models": results,
    }
