"""
ProvAI AutoML — Genuine Conventional ML Time-Series Forecasting Engine.

Uses strictly chronological sorting, leakage-safe lagged & shifted rolling features,
TimeSeriesSplit cross-validation, untouched final holdout evaluation, and recursive
multi-step forecasting (Ridge, Random Forest, Gradient Boosting + Naive Baseline).
"""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
import pickle
import threading
import time
from typing import Any, Callable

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


def _recursive_rollout(
    values: np.ndarray,
    start_idx: int,
    count: int,
    n_lags: int,
    horizon: int,
    est: Any | None,
    is_baseline: bool,
) -> np.ndarray:
    """
    Strictly recursive multi-step forecasting rollout matching configured horizon.
    Never peeks at future observed target values inside a horizon window.
    """
    preds: list[float] = []
    h_step = max(1, int(horizon))
    for offset in range(0, count, h_step):
        origin = start_idx + offset
        buf = list(values[max(0, origin - n_lags) : origin])
        chunk_len = min(h_step, count - offset)
        for _ in range(chunk_len):
            if is_baseline or est is None:
                nxt = float(buf[-1])
            else:
                win = np.asarray(buf[-n_lags:], dtype=float)
                feat = np.asarray([list(win[::-1]) + [float(np.mean(win)), float(np.std(win))]], dtype=float)
                nxt = float(est.predict(feat)[0])
            preds.append(nxt)
            buf.append(nxt)
    return np.asarray(preds, dtype=float)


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
    artifact_dir: Path | None = None,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[str, int, str], None] | None = None,
) -> dict[str, Any]:
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    def _check_cancel():
        if cancel_event is not None and cancel_event.is_set():
            from .trainer import TrainingCancelledError
            raise TrainingCancelledError("Forecasting training cancelled by user.")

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
    timestamps = series_df["__t__"].astype(str).tolist()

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
    raw_hold_start = eff_lags + split_idx
    in_sample_naive_mae = float(np.mean(np.abs(np.diff(y_train)))) if len(y_train) >= 2 else None

    # Persist separate restricted evaluation data & training-partition reference
    art_dir = Path(artifact_dir) if artifact_dir is not None else Path("data/artifacts") / f"fc_{int(time.time() * 1000)}"
    eval_dir = art_dir / "eval"
    ref_dir = art_dir / "reference"
    eval_dir.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)
    obs_keys = [f"fc:{time_column}:{ts}" for ts in timestamps[raw_hold_start:]]
    eval_holdout_path = str(eval_dir / "holdout.pkl")
    with open(eval_holdout_path, "wb") as _ef:
        pickle.dump({
            "problem_type": "forecasting",
            "time_column": time_column,
            "target_column": target_column,
            "values_full": values.tolist(),
            "holdout_y": y_hold,
            "raw_hold_start": int(raw_hold_start),
            "n_lags": int(eff_lags),
            "horizon": int(horizon),
            "in_sample_naive_mae": in_sample_naive_mae,
            "observation_keys": obs_keys,
        }, _ef)
    train_ref_path = str(ref_dir / "train_ref.csv.gz")
    series_df.iloc[:raw_hold_start].rename(columns={"__t__": time_column, "__y__": target_column}).to_csv(
        train_ref_path, index=False, compression="gzip"
    )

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

    def _cv_eval(aid: str, p: dict[str, Any] | None = None, is_base: bool = False) -> dict[str, float]:
        maes, rmses, smapes = [], [], []
        for tr, va in tscv.split(X_train):
            _check_cancel()
            if is_base:
                est_f = None
            else:
                est_f = _build_model(aid, p)
                est_f.fit(X_train[tr], y_train[tr])
            va_start = eff_lags + int(va[0])
            pr = _recursive_rollout(values, va_start, len(va), eff_lags, int(horizon), est_f, is_base)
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
    run_context = (
        mlflow.start_run(experiment_id=exp_id, run_name=f"forecast_{target_column}", log_system_metrics=False)
        if mlflow_tracking_uri
        else nullcontext()
    )
    results: list[dict[str, Any]] = []
    with run_context as active_parent:
        if active_parent is not None:
            parent_run_id = active_parent.info.run_id
            mlflow.log_params({
                "time_column": time_column, "target_column": target_column,
                "n_lags": eff_lags, "horizon": int(horizon), "cv_folds": eff_folds,
                "optimization_metric": opt_metric, "optuna_enabled": bool(optuna_enabled),
                "evaluation_mode": "recursive_multi_step",
            })

        for idx_p, (aid, is_base) in enumerate(plan):
            _check_cancel()
            if progress_cb:
                progress_cb("Forecasting", 10 + int((idx_p / max(1, len(plan))) * 80), f"Training {SUPPORTED_FORECASTERS[aid]}")
            mt0 = time.perf_counter()
            best_params: dict[str, Any] = {}
            optuna_history: list[dict[str, Any]] = []
            est = None
            if is_base:
                cv_stats = _cv_eval(aid, None, is_base=True)
                development_values = values[:raw_hold_start]
                history = list(development_values[-eff_lags:])
                future_preds = [round(float(history[-1]), 4) for _ in range(max(1, int(horizon)))]
            else:
                if optuna_enabled and int(optuna_trials) >= 2:
                    import optuna
                    optuna.logging.set_verbosity(optuna.logging.WARNING)
                    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=random_seed))

                    def _fc_obj(trial):
                        _check_cancel()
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
                        st = _cv_eval(aid, tp, is_base=False)
                        sc = float(st[f"cv_{opt_metric}_mean"])
                        optuna_history.append({"number": trial.number, "params": tp, "score": round(sc, 4), "metric": opt_metric})
                        return sc

                    study.optimize(_fc_obj, n_trials=int(optuna_trials))
                    best_params = dict(study.best_params or {})

                cv_stats = _cv_eval(aid, best_params, is_base=False)
                est = _build_model(aid, best_params)
                est.fit(X_train, y_train)
                # Candidate recursive multi-step forecast uses ONLY development history (locked holdout stays restricted).
                development_values = values[:raw_hold_start]
                future_preds = [
                    round(float(v), 4)
                    for v in _recursive_rollout(development_values, len(development_values), max(1, int(horizon)), eff_lags, max(1, int(horizon)), est, False)
                ]

            development_values = values[:raw_hold_start]
            dev_tail_history = [float(v) for v in development_values[-eff_lags:]]

            # Candidate training metrics contain strictly CV results; final holdout is evaluated ONLY after champion finalization.
            if expose_holdout:
                hold_pred = _recursive_rollout(values, raw_hold_start, len(y_hold), eff_lags, int(horizon), est, is_base)
                hold_m = _metrics(y_hold, hold_pred, in_sample_naive_mae=in_sample_naive_mae)
                metrics = {**hold_m, **cv_stats}
            else:
                metrics = dict(cv_stats)

            # Persist candidate artifact for explicit post-finalization holdout evaluation
            cand_artifact_path = str(art_dir / f"fc_{aid}.pkl")
            with open(cand_artifact_path, "wb") as _cf:
                pickle.dump({
                    "problem_type": "forecasting",
                    "algorithm_id": aid,
                    "model_name": SUPPORTED_FORECASTERS[aid],
                    "is_baseline": is_base,
                    "model": est,
                    "n_lags": int(eff_lags),
                    "horizon": int(horizon),
                    "time_column": time_column,
                    "target_column": target_column,
                    "values_tail": dev_tail_history,
                    "history_scope": "development_only",
                }, _cf)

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
                    mlflow.log_artifact(train_ref_path, artifact_path="reference")
                    # Log genuine MLflow PyFunc preserving development-only lag history & recursive forecasting state
                    tail_hist = list(dev_tail_history)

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
                "artifactPath": cand_artifact_path,
                "trainReferencePath": train_ref_path,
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
        "artifact_dir": str(art_dir),
        "eval_holdout_path": eval_holdout_path,
        "train_reference_path": train_ref_path,
        "duration_ms": max(1, round((time.perf_counter() - t0) * 1000)),
        "models": results,
    }
