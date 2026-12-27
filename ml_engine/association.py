"""
ProvAI AutoML — Real Pure-Python Apriori Association Rule Mining.
Supports categorical and binned numeric columns from any tabular CSV dataset.
Logs metrics and mined rules.json directly to MLflow.
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd


def _build_transactions(df: pd.DataFrame, columns: list[str], max_rows: int = 5000) -> list[frozenset[str]]:
    work = df[columns].copy()
    if len(work) > max_rows:
        work = work.sample(n=max_rows, random_state=42).reset_index(drop=True)

    # Discretize numeric columns into quantile bins (Low / Mid / High) so mixed CSVs work cleanly
    for col in list(work.columns):
        if pd.api.types.is_numeric_dtype(work[col]):
            vals = pd.to_numeric(work[col], errors="coerce")
            uniq = vals.dropna().nunique()
            if uniq <= 4:
                work[col] = vals.map(lambda v: f"{col}={v}" if pd.notna(v) else None)
            else:
                try:
                    binned = pd.qcut(vals, q=3, labels=["Low", "Mid", "High"], duplicates="drop")
                    work[col] = binned.astype(str).map(lambda v: None if v == "nan" else f"{col}={v}")
                except Exception:
                    work[col] = None
        else:
            top = work[col].dropna().astype(str).value_counts().head(10).index
            work[col] = work[col].map(lambda v: f"{col}={str(v)}" if pd.notna(v) and str(v) in top else None)

    transactions: list[frozenset[str]] = []
    for row in work.itertuples(index=False, name=None):
        items = frozenset(v for v in row if v is not None)
        if items:
            transactions.append(items)
    return transactions


def mine_association_rules(
    df: pd.DataFrame,
    selected_columns: list[str] | None = None,
    min_support: float = 0.05,
    min_confidence: float = 0.35,
    min_lift: float = 1.05,
    max_rules: int = 40,
    mlflow_tracking_uri: str | None = None,
    mlflow_experiment_name: str = "provai_association_rules",
    dataset_name: str = "dataset",
    artifact_dir: Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cols = [c for c in (selected_columns or list(df.columns)) if c in df.columns]
    if len(cols) < 2:
        raise ValueError("Select at least 2 columns for Association Rule Mining.")
    cols = cols[:12]  # keep combinatorial pairs clean and fast

    txs = _build_transactions(df, cols)
    n_tx = len(txs)
    if n_tx < 5:
        raise ValueError("Need at least 5 non-empty transactions.")

    # Frequent 1-itemsets
    counts_1: dict[str, int] = {}
    for tx in txs:
        for item in tx:
            counts_1[item] = counts_1.get(item, 0) + 1

    min_count = max(2, int(round(min_support * n_tx)))
    freq_1 = {item: c for item, c in counts_1.items() if c >= min_count}
    freq_items = sorted(freq_1.keys())

    # Frequent 2-itemsets
    counts_2: dict[tuple[str, str], int] = {}
    for tx in txs:
        filtered = sorted(i for i in tx if i in freq_1)
        for a, b in itertools.combinations(filtered, 2):
            # Avoid trivial same-column mutual exclusivity pairs
            if a.split("=", 1)[0] == b.split("=", 1)[0]:
                continue
            counts_2[(a, b)] = counts_2.get((a, b), 0) + 1

    rules: list[dict[str, Any]] = []
    for (a, b), c_ab in counts_2.items():
        if c_ab < min_count:
            continue
        sup_ab = c_ab / n_tx
        sup_a = freq_1[a] / n_tx
        sup_b = freq_1[b] / n_tx
        # Rule A -> B
        conf_ab = c_ab / freq_1[a]
        lift_ab = conf_ab / max(1e-9, sup_b)
        if conf_ab >= min_confidence and lift_ab >= min_lift:
            rules.append({
                "antecedent": [a],
                "consequent": [b],
                "support": round(sup_ab, 4),
                "confidence": round(conf_ab, 4),
                "lift": round(lift_ab, 4),
                "count": int(c_ab),
            })
        # Rule B -> A
        conf_ba = c_ab / freq_1[b]
        lift_ba = conf_ba / max(1e-9, sup_a)
        if conf_ba >= min_confidence and lift_ba >= min_lift:
            rules.append({
                "antecedent": [b],
                "consequent": [a],
                "support": round(sup_ab, 4),
                "confidence": round(conf_ba, 4),
                "lift": round(lift_ba, 4),
                "count": int(c_ab),
            })

    rules.sort(key=lambda r: (r["lift"], r["confidence"], r["support"]), reverse=True)
    top_rules = rules[:max_rules]
    dur_ms = max(1, round((time.perf_counter() - t0) * 1000))

    exp_id, run_id, mlflow_logged = "", "", False
    if mlflow_tracking_uri:
        try:
            mlflow.set_tracking_uri(mlflow_tracking_uri)
            exp = mlflow.get_experiment_by_name(mlflow_experiment_name)
            if exp is None:
                exp_id = mlflow.create_experiment(mlflow_experiment_name)
            else:
                if getattr(exp, "lifecycle_stage", "active") == "deleted":
                    from mlflow.tracking import MlflowClient
                    MlflowClient(tracking_uri=mlflow_tracking_uri).restore_experiment(exp.experiment_id)
                exp_id = exp.experiment_id
            mlflow.set_experiment(experiment_id=exp_id)
            with mlflow.start_run(run_name=f"Apriori — {dataset_name}") as run:
                run_id = run.info.run_id
                mlflow.log_params({
                    "algorithm": "apriori",
                    "category": "association_rules",
                    "dataset_name": dataset_name,
                    "columns_used": ",".join(cols),
                    "min_support": min_support,
                    "min_confidence": min_confidence,
                    "min_lift": min_lift,
                })
                mlflow.log_metrics({
                    "rules_count": float(len(top_rules)),
                    "transactions": float(n_tx),
                    "frequent_1_itemsets": float(len(freq_1)),
                    "max_lift": float(top_rules[0]["lift"]) if top_rules else 0.0,
                    "avg_confidence": float(sum(r["confidence"] for r in top_rules) / len(top_rules)) if top_rules else 0.0,
                    "duration_ms": float(dur_ms),
                })
                mlflow.set_tags({"paradigm": "unsupervised", "category": "association_rules", "platform": "ProvAI AutoML"})
                if artifact_dir:
                    artifact_dir.mkdir(parents=True, exist_ok=True)
                    p = artifact_dir / "association_rules.json"
                    p.write_text(json.dumps({"rules": top_rules, "columns": cols, "transactions": n_tx}, indent=2), encoding="utf-8")
                    mlflow.log_artifact(str(p), artifact_path="rules")
            mlflow_logged = True
        except Exception:
            mlflow_logged = False

    return {
        "algorithm": "Apriori (pure-Python)",
        "dataset_name": dataset_name,
        "columns_used": cols,
        "transactions": n_tx,
        "frequent_1_itemsets": len(freq_1),
        "rules_count": len(top_rules),
        "duration_ms": dur_ms,
        "mlflow_logged": mlflow_logged,
        "experiment_id": str(exp_id),
        "run_id": run_id,
        "rules": top_rules,
    }
