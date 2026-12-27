"""
ProvAI AutoML — Genuine Conventional ML Recommendation Engine.

Supports Popularity Baseline, Item-Item Cosine Collaborative Filtering, and
Truncated SVD Matrix Factorization (NumPy/SciPy) with a strict per-user holdout
split and real Precision@K, Recall@K, HitRate@K, and Catalog Coverage metrics.
"""

from __future__ import annotations

import time
from typing import Any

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
    precisions, recalls, hits = [], [], []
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
    return {
        "precision_at_k": round(float(np.mean(precisions)) if precisions else 0.0, 4),
        "recall_at_k": round(float(np.mean(recalls)) if recalls else 0.0, 4),
        "hit_rate_at_k": round(float(np.mean(hits)) if hits else 0.0, 4),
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
    mlflow_tracking_uri: str | None = None,
    mlflow_experiment_name: str = "provai_recommendation",
) -> dict[str, Any]:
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
    parent_ctx = mlflow.start_run(experiment_id=exp_id, run_name=f"rec_{item_column}", log_system_metrics=False) if mlflow_tracking_uri else None
    results: list[dict[str, Any]] = []
    try:
        if parent_ctx is not None:
            parent_run_id = parent_ctx.__enter__().info.run_id
            mlflow.log_params({"user_column": user_column, "item_column": item_column, "top_k": int(top_k), "n_users": len(users), "n_items": len(items)})

        for aid, is_base in plan:
            mt0 = time.perf_counter()
            if aid == "popularity_baseline":
                item_pop = train_mat.sum(axis=0)
                score_mat = np.tile(item_pop, (len(users), 1))
            elif aid == "item_knn_cosine":
                norms = np.linalg.norm(train_mat, axis=0, keepdims=True)
                normed = np.divide(train_mat, np.where(norms == 0, 1.0, norms))
                sim = normed.T @ normed
                np.fill_diagonal(sim, 0.0)
                score_mat = train_mat @ sim
            else:
                k_fac = max(1, min(int(n_factors), min(train_mat.shape) - 1))
                u_s, s_vals, vt_s = np.linalg.svd(train_mat, full_matrices=False)
                score_mat = (u_s[:, :k_fac] * s_vals[:k_fac]) @ vt_s[:k_fac, :]

            metrics = _eval_topk(users, items, train_mat, score_mat, holdout_by_user, top_k)
            run_id = ""
            if mlflow_tracking_uri:
                with mlflow.start_run(experiment_id=exp_id, run_name=aid, nested=True, log_system_metrics=False) as ch:
                    run_id = ch.info.run_id
                    mlflow.log_metrics(metrics)

            results.append({
                "algorithmId": aid,
                "name": SUPPORTED_RECOMMENDERS[aid],
                "isBaseline": is_base,
                "runId": run_id,
                "metrics": metrics,
                "durationMs": max(1, round((time.perf_counter() - mt0) * 1000)),
            })

        results.sort(key=lambda r: (1 if r["isBaseline"] else 0, -r["metrics"]["hit_rate_at_k"], -r["metrics"]["precision_at_k"]))
        for i, r in enumerate(results):
            r["rank"] = i + 1
    finally:
        if parent_ctx is not None:
            parent_ctx.__exit__(None, None, None)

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
        "evaluated_users": len(holdout_by_user),
        "top_k": int(top_k),
        "duration_ms": max(1, round((time.perf_counter() - t0) * 1000)),
        "models": results,
    }
