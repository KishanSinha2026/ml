"""
ProvAI AutoML — Genuine Conventional ML Recommendation Engine.

Supports Popularity Baseline, Item-Item Cosine Collaborative Filtering, and
Truncated SVD Matrix Factorization (NumPy/SciPy) with a strict per-user holdout
split and real Precision@K, Recall@K, HitRate@K, and Catalog Coverage metrics.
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

SUPPORTED_RECOMMENDERS = {
    "popularity_baseline": "Popularity Baseline",
    "item_knn_cosine": "Item-Based Cosine CF",
    "svd_matrix_factorization": "SVD Matrix Factorization",
}


def _eval_topk(
    users: list[Any],
    items: list[Any],
    train_mat: np.ndarray,
    score_mat: np.ndarray,
    holdout_by_user: dict[int, set[int]],
    k: int,
) -> dict[str, float]:
    precisions, recalls, hits, ndcgs, maps = [], [], [], [], []
    recommended_items: set[int] = set()
    eff_k = max(1, min(int(k), len(items)))
    for u_idx, true_items in holdout_by_user.items():
        scores = score_mat[u_idx].copy()
        scores[train_mat[u_idx] > 0] = -np.inf  # Never recommend already-seen training items
        top_idx = np.argsort(scores)[::-1][:eff_k]
        rec_set = set(int(i) for i in top_idx)
        recommended_items.update(rec_set)
        overlap = len(rec_set & true_items)
        precisions.append(overlap / eff_k)
        recalls.append(overlap / max(1, len(true_items)))
        hits.append(1.0 if overlap > 0 else 0.0)
        # NDCG@K & AP@K
        dcg = 0.0
        ap_sum = 0.0
        hit_cnt = 0
        for rank_i, item_id in enumerate(top_idx, start=1):
            if int(item_id) in true_items:
                dcg += 1.0 / np.log2(rank_i + 1)
                hit_cnt += 1
                ap_sum += hit_cnt / rank_i
        idcg = sum(1.0 / np.log2(r + 1) for r in range(1, min(len(true_items), eff_k) + 1))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
        maps.append(ap_sum / max(1, min(len(true_items), eff_k)))
    return {
        "precision_at_k": round(float(np.mean(precisions)) if precisions else 0.0, 4),
        "recall_at_k": round(float(np.mean(recalls)) if recalls else 0.0, 4),
        "hit_rate_at_k": round(float(np.mean(hits)) if hits else 0.0, 4),
        "ndcg_at_k": round(float(np.mean(ndcgs)) if ndcgs else 0.0, 4),
        "map_at_k": round(float(np.mean(maps)) if maps else 0.0, 4),
        "catalog_coverage": round(len(recommended_items) / max(1, len(items)), 4),
    }


def train_recommendation_suite(
    df: pd.DataFrame,
    *,
    user_column: str,
    item_column: str,
    rating_column: str | None = None,
    algorithms: list[str] | None = None,
    top_k: int = 5,
    n_factors: int = 8,
    random_seed: int = 42,
    optuna_enabled: bool = False,
    optuna_trials: int = 6,
    optimization_metric: str = "ndcg_at_k",
    mlflow_tracking_uri: str | None = None,
    mlflow_experiment_name: str = "provai_recommendation",
    artifact_dir: Path | None = None,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[str, int, str], None] | None = None,
) -> dict[str, Any]:
    def _check_cancel():
        if cancel_event is not None and cancel_event.is_set():
            from .trainer import TrainingCancelledError
            raise TrainingCancelledError("Recommendation training cancelled by user.")

    if optimization_metric not in ("ndcg_at_k", "recall_at_k"):
        raise ValueError(f"Unsupported recommendation optimization_metric '{optimization_metric}'. Choose one of: ndcg_at_k, recall_at_k.")
    opt_metric = optimization_metric

    t0 = time.perf_counter()
    for col in (user_column, item_column):
        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found in dataset.")
    work = df[[user_column, item_column] + ([rating_column] if rating_column and rating_column in df.columns else [])].dropna(subset=[user_column, item_column]).copy()
    if rating_column and rating_column in work.columns:
        work["__w__"] = pd.to_numeric(work[rating_column], errors="coerce").fillna(1.0)
    else:
        work["__w__"] = 1.0

    users = sorted(work[user_column].astype(str).unique().tolist())
    items = sorted(work[item_column].astype(str).unique().tolist())
    if len(users) < 3 or len(items) < 3:
        raise ValueError(f"Recommendation requires at least 3 users and 3 items (found {len(users)} users, {len(items)} items).")

    u_map = {u: i for i, u in enumerate(users)}
    i_map = {it: j for j, it in enumerate(items)}
    work["__u__"] = work[user_column].astype(str).map(u_map)
    work["__i__"] = work[item_column].astype(str).map(i_map)

    rng = np.random.default_rng(random_seed)
    train_mat = np.zeros((len(users), len(items)), dtype=float)
    holdout_by_user: dict[int, set[int]] = {}

    for u_idx, grp in work.groupby("__u__"):
        u_int = int(u_idx)
        uniq_items = grp.groupby("__i__", as_index=False)["__w__"].sum()
        if len(uniq_items) >= 2:
            pick = int(rng.integers(0, len(uniq_items)))
            h_row = uniq_items.iloc[pick]
            holdout_by_user[u_int] = {int(h_row["__i__"])}
            tr_rows = uniq_items.drop(uniq_items.index[pick])
        else:
            tr_rows = uniq_items
        for _, row in tr_rows.iterrows():
            train_mat[u_int, int(row["__i__"])] = float(row["__w__"])

    if not holdout_by_user:
        raise ValueError("No users have >= 2 distinct item interactions for holdout evaluation.")

    # Strictly separate THREE disjoint interaction partitions:
    #   1) holdout_by_user: locked final champion evaluation (NEVER touched during tuning or comparison)
    #   2) compare_val_by_user: independent candidate comparison partition
    #   3) tune_val_by_user: independent Optuna hyperparameter tuning partition
    compare_train_mat = train_mat.copy()
    compare_val_by_user: dict[int, set[int]] = {}
    compare_rng = np.random.default_rng(random_seed + 101)
    for u_int in range(len(users)):
        pos_items = np.where(train_mat[u_int] > 0)[0]
        if len(pos_items) >= 2:
            pick_i = int(pos_items[int(compare_rng.integers(0, len(pos_items)))])
            compare_val_by_user[u_int] = {pick_i}
            compare_train_mat[u_int, pick_i] = 0.0

    tune_train_mat = compare_train_mat.copy()
    tune_val_by_user: dict[int, set[int]] = {}
    tune_rng = np.random.default_rng(random_seed + 211)
    for u_int in range(len(users)):
        pos_items = np.where(compare_train_mat[u_int] > 0)[0]
        if len(pos_items) >= 2:
            pick_i = int(pos_items[int(tune_rng.integers(0, len(pos_items)))])
            tune_val_by_user[u_int] = {pick_i}
            tune_train_mat[u_int, pick_i] = 0.0

    # Reject insufficient interaction history BEFORE expensive training or MLflow logging!
    if not compare_val_by_user:
        raise ValueError(
            "Insufficient user interaction history to form an independent candidate-comparison partition "
            "(requires users with >= 3 distinct items to separate comparison from final holdout)."
        )
    if optuna_enabled and int(optuna_trials) >= 2 and not tune_val_by_user:
        raise ValueError(
            "Insufficient user interaction history to form an independent Optuna tuning partition "
            "(requires users with >= 4 distinct items to separate tuning, comparison, and final holdout)."
        )

    art_dir = Path(artifact_dir) if artifact_dir is not None else Path("data/artifacts") / f"rec_{int(time.time() * 1000)}"
    eval_dir = art_dir / "eval"
    ref_dir = art_dir / "reference"
    eval_dir.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)
    obs_keys = sorted(
        f"rec:{user_column}={users[u]}:{item_column}={items[i]}"
        for u, it_set in holdout_by_user.items()
        for i in it_set
    )
    eval_holdout_path = str(eval_dir / "holdout.pkl")
    with open(eval_holdout_path, "wb") as _ef:
        pickle.dump({
            "problem_type": "recommendation",
            "user_column": user_column,
            "item_column": item_column,
            "users": users,
            "items": items,
            "holdout_by_user": holdout_by_user,
            "top_k": int(top_k),
            "observation_keys": obs_keys,
        }, _ef)

    ref_rows = []
    nz_u, nz_i = np.nonzero(train_mat)
    for ui, ii in zip(nz_u.tolist(), nz_i.tolist()):
        ref_rows.append({user_column: users[ui], item_column: items[ii], "weight": float(train_mat[ui, ii])})
    train_ref_path = str(ref_dir / "train_ref.csv.gz")
    pd.DataFrame(ref_rows).to_csv(train_ref_path, index=False, compression="gzip")

    def _fit_scores(aid: str, mat: np.ndarray, p: dict[str, Any] | None = None) -> np.ndarray:
        hp = p or {}
        if aid == "popularity_baseline":
            return np.tile(mat.sum(axis=0), (len(users), 1))
        if aid == "item_knn_cosine":
            norms = np.linalg.norm(mat, axis=0, keepdims=True)
            normed = np.divide(mat, np.where(norms == 0, 1.0, norms))
            sim = normed.T @ normed
            np.fill_diagonal(sim, 0.0)
            top_nb = hp.get("top_neighbors")
            if top_nb is not None and 1 <= int(top_nb) < sim.shape[1]:
                pruned = np.zeros_like(sim)
                for col_i in range(sim.shape[1]):
                    idx = np.argsort(sim[:, col_i])[::-1][:int(top_nb)]
                    pruned[idx, col_i] = sim[idx, col_i]
                sim = pruned
            return mat @ sim
        k_fac = max(1, min(int(hp.get("n_factors", n_factors)), min(mat.shape) - 1))
        u_s, s_vals, vt_s = np.linalg.svd(mat, full_matrices=False)
        return (u_s[:, :k_fac] * s_vals[:k_fac]) @ vt_s[:k_fac, :]

    requested = [a for a in (algorithms or ["item_knn_cosine", "svd_matrix_factorization"]) if a != "popularity_baseline"]
    unsupported = [a for a in requested if a not in SUPPORTED_RECOMMENDERS]
    if unsupported:
        raise ValueError(f"Unsupported recommendation algorithm(s): {unsupported}. Supported: {list(SUPPORTED_RECOMMENDERS.keys())}")
    plan = [("popularity_baseline", True)] + [(a, False) for a in requested]

    exp_id = ""
    if mlflow_tracking_uri:
        mlflow.set_tracking_uri(mlflow_tracking_uri)
        exp = mlflow.get_experiment_by_name(mlflow_experiment_name)
        exp_id = mlflow.create_experiment(mlflow_experiment_name) if exp is None else exp.experiment_id
        mlflow.set_experiment(experiment_id=exp_id)

    parent_run_id = ""
    run_context = (
        mlflow.start_run(experiment_id=exp_id, run_name=f"rec_{item_column}", log_system_metrics=False)
        if mlflow_tracking_uri
        else nullcontext()
    )
    results: list[dict[str, Any]] = []
    with run_context as active_parent:
        if active_parent is not None:
            parent_run_id = active_parent.info.run_id
            mlflow.log_params({
                "user_column": user_column, "item_column": item_column, "top_k": int(top_k),
                "n_users": len(users), "n_items": len(items),
                "optimization_metric": opt_metric, "optuna_enabled": bool(optuna_enabled),
            })

        for idx_p, (aid, is_base) in enumerate(plan):
            _check_cancel()
            if progress_cb:
                progress_cb("Recommendation", 10 + int((idx_p / max(1, len(plan))) * 80), f"Training {SUPPORTED_RECOMMENDERS[aid]}")
            mt0 = time.perf_counter()
            best_params: dict[str, Any] = {}
            optuna_history: list[dict[str, Any]] = []
            if not is_base and optuna_enabled and int(optuna_trials) >= 2:
                import optuna
                optuna.logging.set_verbosity(optuna.logging.WARNING)
                study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_seed))

                def _rec_obj(trial):
                    _check_cancel()
                    tp: dict[str, Any] = {}
                    if aid == "item_knn_cosine":
                        max_nb = max(2, min(30, len(items) - 1))
                        tp["top_neighbors"] = trial.suggest_int("top_neighbors", 2, max_nb)
                    else:
                        max_f = max(2, min(32, min(tune_train_mat.shape) - 1))
                        tp["n_factors"] = trial.suggest_int("n_factors", 1, max_f)
                    tune_scores = _fit_scores(aid, tune_train_mat, tp)
                    trial_metrics = _eval_topk(users, items, tune_train_mat, tune_scores, tune_val_by_user, top_k)
                    sc = float(trial_metrics[opt_metric])
                    optuna_history.append({"number": trial.number, "params": tp, "score": round(sc, 4), "metric": opt_metric})
                    return sc

                study.optimize(_rec_obj, n_trials=int(optuna_trials))
                best_params = dict(study.best_params or {})

            # Candidate comparison uses strictly the independent COMPARISON partition (disjoint from tuning & final holdout)!
            val_score_mat = _fit_scores(aid, compare_train_mat, best_params)
            validation_metrics = _eval_topk(users, items, compare_train_mat, val_score_mat, compare_val_by_user, top_k)
            metrics = dict(validation_metrics)
            score_mat = _fit_scores(aid, train_mat, best_params)
            pop_order = np.argsort(train_mat.sum(axis=0))[::-1]
            # Sample real Top-K recommendations for up to 5 training-active users (never revealing holdout items)
            sample_recs = []
            for u_idx in list(compare_val_by_user.keys())[:5]:
                sc = score_mat[u_idx].copy()
                sc[train_mat[u_idx] > 0] = -np.inf
                top_i = np.argsort(sc)[::-1][:max(1, min(int(top_k), len(items)))]
                sample_recs.append({
                    "user": users[u_idx],
                    "items": [{"item": items[int(ii)], "score": round(float(sc[int(ii)]), 4)} for ii in top_i if np.isfinite(sc[int(ii)])],
                })

            cand_artifact_path = str(art_dir / f"rec_{aid}.pkl")
            with open(cand_artifact_path, "wb") as _cf:
                pickle.dump({
                    "problem_type": "recommendation",
                    "algorithm_id": aid,
                    "model_name": SUPPORTED_RECOMMENDERS[aid],
                    "is_baseline": is_base,
                    "users": users,
                    "items": items,
                    "train_mat": train_mat,
                    "score_mat": score_mat,
                    "pop_order": pop_order,
                    "top_k": int(top_k),
                }, _cf)

            run_id = ""
            pyfunc_uri = None
            if mlflow_tracking_uri:
                with mlflow.start_run(experiment_id=exp_id, run_name=aid, nested=True, log_system_metrics=False) as ch:
                    run_id = ch.info.run_id
                    mlflow.log_metrics({f"validation_{k}": float(v) for k, v in validation_metrics.items()})
                    mlflow.log_metrics(validation_metrics)
                    if best_params:
                        mlflow.log_params({f"hp_{k}": v for k, v in best_params.items()})
                    if optuna_history:
                        mlflow.log_param("optuna_trials", len(optuna_history))
                        mlflow.log_dict(optuna_history, "diagnostics/optuna_trials.json")
                    mlflow.log_dict({"cold_start_policy": "popularity_fallback", "sample_recommendations": sample_recs}, "evaluation/recommendations.json")
                    mlflow.log_artifact(train_ref_path, artifact_path="reference")
                    # Log genuine MLflow PyFunc preserving mappings, fitted matrix, and cold-start popularity fallback
                    u_index = {u: i for i, u in enumerate(users)}

                    class _RecPyfunc(mlflow.pyfunc.PythonModel):
                        def __init__(self, u_idx_map, item_names, tr_m, sc_m, pop_idx, k_def):
                            self.u_idx_map = u_idx_map
                            self.item_names = item_names
                            self.tr_m = tr_m
                            self.sc_m = sc_m
                            self.pop_idx = pop_idx
                            self.k_def = k_def

                        def predict(self, context, model_input):
                            out = []
                            for _, row in model_input.iterrows():
                                uid = str(row.get("user_id", ""))
                                k_req = max(1, min(int(row.get("top_k", self.k_def)), len(self.item_names)))
                                if uid not in self.u_idx_map:
                                    # Documented cold-start fallback: globally popular items
                                    out.append([self.item_names[int(i)] for i in self.pop_idx[:k_req]])
                                else:
                                    ui = self.u_idx_map[uid]
                                    s_v = self.sc_m[ui].copy()
                                    s_v[self.tr_m[ui] > 0] = -np.inf
                                    top_r = np.argsort(s_v)[::-1][:k_req]
                                    out.append([self.item_names[int(i)] for i in top_r])
                            return out

                    sample_in = pd.DataFrame({"user_id": [users[0]], "top_k": [int(top_k)]})
                    from mlflow.models.signature import infer_signature
                    sig = infer_signature(sample_in, [[items[0]]])
                    info = mlflow.pyfunc.log_model(
                        name="pyfunc_model",
                        python_model=_RecPyfunc(u_index, items, train_mat, score_mat, pop_order, int(top_k)),
                        signature=sig,
                        input_example=sample_in,
                    )
                    loaded = mlflow.pyfunc.load_model(info.model_uri)
                    _ = loaded.predict(sample_in)
                    pyfunc_uri = info.model_uri

            results.append({
                "algorithmId": aid,
                "name": SUPPORTED_RECOMMENDERS[aid],
                "isBaseline": is_base,
                "runId": run_id,
                "pyfuncUri": pyfunc_uri,
                "artifactPath": cand_artifact_path,
                "trainReferencePath": train_ref_path,
                "metrics": metrics,
                "validation_metrics": validation_metrics,
                "holdout_locked": True,
                "hyperparameters": best_params,
                "optunaTrials": optuna_history,
                "optimization_metric": opt_metric,
                "sample_recommendations": sample_recs,
                "cold_start_policy": "popularity_fallback",
                "durationMs": max(1, round((time.perf_counter() - mt0) * 1000)),
            })

        def _rank_key(r: dict[str, Any]):
            vm = r.get("validation_metrics")
            if not vm:
                raise ValueError(f"Missing inner validation metrics for candidate '{r.get('algorithmId')}'.")
            return (1 if r["isBaseline"] else 0, -float(vm.get(opt_metric, 0.0)), -float(vm.get("hit_rate_at_k", 0.0)))

        results.sort(key=_rank_key)
        for i, r in enumerate(results):
            r["rank"] = i + 1

    return {
        "problem_type": "recommendation",
        "engine": "numpy_collaborative_filtering",
        "experiment_id": str(exp_id),
        "parent_run_id": parent_run_id,
        "mlflow_enabled": bool(mlflow_tracking_uri),
        "user_column": user_column,
        "item_column": item_column,
        "rating_column": rating_column or "",
        "n_users": len(users),
        "n_items": len(items),
        "evaluated_users": len(compare_val_by_user),
        "tuning_users": len(tune_val_by_user),
        "holdout_users": len(holdout_by_user),
        "holdout_locked": True,
        "top_k": int(top_k),
        "optimization_metric": opt_metric,
        "optuna_enabled": bool(optuna_enabled),
        "artifact_dir": str(art_dir),
        "eval_holdout_path": eval_holdout_path,
        "train_reference_path": train_ref_path,
        "duration_ms": max(1, round((time.perf_counter() - t0) * 1000)),
        "models": results,
    }
