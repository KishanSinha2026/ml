from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from scipy import stats


def _psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    expected = expected[np.isfinite(expected)]
    actual = actual[np.isfinite(actual)]
    if len(expected) < 5 or len(actual) < 2:
        return 0.0
    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(expected, quantiles))
    if len(edges) < 3:
        edges = np.linspace(float(expected.min()), float(expected.max()) + 1e-6, bins + 1)
    e_counts, _ = np.histogram(expected, bins=edges)
    a_counts, _ = np.histogram(actual, bins=edges)
    eps = 1e-2
    e_pct = np.clip(e_counts / max(1, e_counts.sum()), eps, 1.0)
    a_pct = np.clip(a_counts / max(1, a_counts.sum()), eps, 1.0)
    e_pct = e_pct / e_pct.sum()
    a_pct = a_pct / a_pct.sum()
    return float(max(0.0, np.sum((a_pct - e_pct) * np.log(a_pct / e_pct))))


def _js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1.0)
    q = np.clip(q, 1e-6, 1.0)
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m)))


def compute_drift_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    feature_columns: list[str],
    psi_threshold: float = 0.2,
    ks_alpha: float = 0.05,
) -> dict[str, Any]:
    """
    Real statistical drift detection (PSI, Kolmogorov-Smirnov 2-sample test, Jensen-Shannon divergence)
    comparing an actual reference dataset against actual inference request inputs.
    """
    if len(current_df) == 0:
        return {
            "status": "insufficient_data",
            "message": "No live inference requests logged yet to compare against the reference dataset.",
            "reference_rows": int(len(reference_df)),
            "current_rows": 0,
            "features": [],
            "alerts": [],
            "distribution_preview": [],
            "distributions_by_feature": {},
        }

    low_sample = len(current_df) < 10
    warn_sample = len(current_df) < 20
    sample_warning = (
        f"Only {len(current_df)} live inference request(s) logged. Collect ≥ 20 requests for statistically reliable PSI & KS-test drift alerts."
        if warn_sample
        else None
    )

    feature_reports: list[dict[str, Any]] = []
    alerts: list[dict[str, Any]] = []
    dist_preview: list[dict[str, Any]] = []
    dists_by_feature: dict[str, list[dict[str, Any]]] = {}

    for col in feature_columns:
        if col not in reference_df.columns or col not in current_df.columns:
            continue
        ref_s = reference_df[col]
        cur_s = current_df[col]
        ref_miss = float(ref_s.isna().mean() * 100.0)
        cur_miss = float(cur_s.isna().mean() * 100.0)

        if pd.api.types.is_numeric_dtype(ref_s):
            ref_vals = pd.to_numeric(ref_s, errors="coerce").dropna().to_numpy(dtype=float)
            cur_vals = pd.to_numeric(cur_s, errors="coerce").dropna().to_numpy(dtype=float)
            if len(ref_vals) < 5 or len(cur_vals) < 1:
                continue
            psi_val = _psi(ref_vals, cur_vals)
            ks_stat, ks_p = stats.ks_2samp(ref_vals, cur_vals) if len(cur_vals) >= 2 else (0.0, 1.0)
            wass_dist = float(stats.wasserstein_distance(ref_vals, cur_vals))
            lo = float(min(ref_vals.min(), cur_vals.min()))
            hi = float(max(ref_vals.max(), cur_vals.max()))
            edges = np.linspace(lo, hi + 1e-6 if hi <= lo else hi, 7)
            rh, _ = np.histogram(ref_vals, bins=edges)
            ch, _ = np.histogram(cur_vals, bins=edges)
            js_val = _js_divergence(rh / max(1, rh.sum()), ch / max(1, ch.sum()))
            if low_sample:
                status = "Low Sample"
            elif psi_val >= psi_threshold or (len(cur_vals) >= 20 and ks_p < ks_alpha):
                status = "Drift Detected"
            elif psi_val >= psi_threshold * 0.6:
                status = "Watch"
            else:
                status = "Stable"
            feature_reports.append(
                {
                    "feature": col,
                    "type": "numeric",
                    "psi": round(psi_val, 4),
                    "ks": round(float(ks_stat), 4),
                    "ks_p_value": round(float(ks_p), 4),
                    "wasserstein": round(wass_dist, 4),
                    "js": round(js_val, 4),
                    "ref_missing_pct": round(ref_miss, 2),
                    "cur_missing_pct": round(cur_miss, 2),
                    "unseen_categories": [],
                    "sample_size": int(len(cur_vals)),
                    "status": status,
                }
            )
            buckets = [
                {
                    "feature": col,
                    "bucket": f"{edges[i]:.1f}-{edges[i+1]:.1f}",
                    "ref": round(float(rh[i] / max(1, rh.sum()) * 100.0), 1),
                    "current": round(float(ch[i] / max(1, ch.sum()) * 100.0), 1),
                }
                for i in range(len(edges) - 1)
            ]
            dists_by_feature[col] = buckets
            if not dist_preview:
                dist_preview = buckets
        else:
            ref_vc = ref_s.fillna("NULL").astype(str).value_counts(normalize=True)
            cur_vc = cur_s.fillna("NULL").astype(str).value_counts(normalize=True)
            unseen_cats = sorted(set(cur_vc.index) - set(ref_vc.index))[:10]
            cats = sorted(set(ref_vc.index) | set(cur_vc.index))[:20]
            eps = 1e-2
            p = np.array([ref_vc.get(c, 0.0) for c in cats], dtype=float)
            q = np.array([cur_vc.get(c, 0.0) for c in cats], dtype=float)
            p_sm = np.clip(p, eps, 1.0)
            q_sm = np.clip(q, eps, 1.0)
            p_sm = p_sm / p_sm.sum()
            q_sm = q_sm / q_sm.sum()
            psi_val = float(max(0.0, np.sum((q_sm - p_sm) * np.log(q_sm / p_sm))))
            js_val = _js_divergence(p_sm, q_sm)
            if low_sample:
                status = "Low Sample"
            elif psi_val >= psi_threshold:
                status = "Drift Detected"
            elif psi_val >= psi_threshold * 0.6 or unseen_cats:
                status = "Watch"
            else:
                status = "Stable"
            feature_reports.append(
                {
                    "feature": col,
                    "type": "categorical",
                    "psi": round(psi_val, 4),
                    "ks": None,
                    "ks_p_value": None,
                    "wasserstein": None,
                    "js": round(js_val, 4),
                    "ref_missing_pct": round(ref_miss, 2),
                    "cur_missing_pct": round(cur_miss, 2),
                    "unseen_categories": unseen_cats,
                    "sample_size": int(len(cur_s)),
                    "status": status,
                }
            )
            buckets = [
                {
                    "feature": col,
                    "bucket": c[:14],
                    "ref": round(float(ref_vc.get(c, 0.0) * 100.0), 1),
                    "current": round(float(cur_vc.get(c, 0.0) * 100.0), 1),
                }
                for c in cats
            ]
            dists_by_feature[col] = buckets
            if not dist_preview:
                dist_preview = buckets

        if status == "Drift Detected":
            alerts.append(
                {
                    "severity": "High",
                    "metric": "PSI Drift",
                    "feature": col,
                    "value": round(psi_val, 4),
                    "threshold": psi_threshold,
                    "message": f"Feature '{col}' PSI reached {psi_val:.3f} (threshold: {psi_threshold:.2f}) across {len(current_df)} live inference requests.",
                }
            )
        if not low_sample and cur_miss - ref_miss > 3.0:
            alerts.append(
                {
                    "severity": "Medium",
                    "metric": "Missing Rate",
                    "feature": col,
                    "value": round(cur_miss, 2),
                    "threshold": round(ref_miss + 3.0, 2),
                    "message": f"Missing rate on '{col}' rose from {ref_miss:.1f}% reference to {cur_miss:.1f}% in live traffic.",
                }
            )

    feature_reports.sort(key=lambda x: x["psi"], reverse=True)
    return {
        "status": "computed",
        "sample_warning": sample_warning,
        "reference_rows": int(len(reference_df)),
        "current_rows": int(len(current_df)),
        "features": feature_reports,
        "alerts": alerts,
        "distribution_preview": dist_preview,
        "distributions_by_feature": dists_by_feature,
    }


def compute_category_monitoring(
    problem_type: str,
    records: list[dict[str, Any]],
    baseline_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Computes genuine category-specific live monitoring metrics and alerts
    from actual inference records (never fabricating missing metrics).
    Each record item has keys: 'input' (dict), 'prediction' (Any), 'actual' (Any|None).
    """
    meta = baseline_meta or {}
    preds = [r.get("prediction") for r in records if r.get("prediction") is not None]
    n = len(preds)
    alerts: list[dict[str, Any]] = []

    if n == 0:
        return {
            "category": problem_type,
            "status": "insufficient_data",
            "sample_size": 0,
            "metrics": {},
            "alerts": [],
            "message": "No live inference predictions logged for this model version yet.",
        }

    if problem_type == "clustering":
        counts: dict[str, int] = {}
        for p in preds:
            k = str(p)
            counts[k] = counts.get(k, 0) + 1
        probs = np.array([c / n for c in counts.values()], dtype=float)
        entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
        max_share = round(float(np.max(probs) * 100.0), 2)
        baseline_clusters = int(meta.get("clusters_found") or 0)
        if n >= 10 and baseline_clusters >= 2 and max_share >= 90.0:
            alerts.append({
                "severity": "Medium",
                "metric": "Cluster Collapse",
                "feature": "cluster_id",
                "value": max_share,
                "threshold": 90.0,
                "message": f"{max_share:.1f}% of {n} live records fell into a single cluster (expected ~{baseline_clusters}).",
            })
        return {
            "category": "clustering",
            "status": "computed",
            "sample_size": n,
            "metrics": {
                "active_clusters": len(counts),
                "baseline_clusters": baseline_clusters or None,
                "max_cluster_share_pct": max_share,
                "assignment_entropy": round(entropy, 4),
            },
            "cluster_distribution": counts,
            "alerts": alerts,
        }

    if problem_type == "anomaly_detection":
        flags = []
        scores = []
        for p in preds:
            if isinstance(p, dict):
                if "prediction" in p:
                    flags.append(1 if int(p["prediction"]) == -1 else 0)
                if "anomaly_score" in p and p["anomaly_score"] is not None:
                    scores.append(float(p["anomaly_score"]))
        anom_cnt = int(sum(flags))
        live_rate = round((anom_cnt / max(1, len(flags))) * 100.0, 2) if flags else None
        base_rate = meta.get("anomaly_rate_pct")
        rate_delta = round(live_rate - float(base_rate), 2) if (live_rate is not None and base_rate is not None) else None
        score_mean = round(float(np.mean(scores)), 4) if scores else None
        score_p95 = round(float(np.percentile(scores, 95)), 4) if scores else None
        score_max = round(float(np.max(scores)), 4) if scores else None

        if n >= 10 and live_rate is not None and base_rate is not None:
            thresh = max(float(base_rate) * 2.0, float(base_rate) + 10.0)
            if live_rate > thresh:
                alerts.append({
                    "severity": "High",
                    "metric": "Anomaly Rate Spike",
                    "feature": "anomaly_flag",
                    "value": live_rate,
                    "threshold": round(thresh, 2),
                    "message": f"Live anomaly rate ({live_rate:.1f}%) exceeded threshold ({thresh:.1f}%; baseline {float(base_rate):.1f}%).",
                })

        gt_metrics: dict[str, Any] = {}
        gt_pairs = [(r["actual"], r["prediction"]) for r in records if r.get("actual") is not None and isinstance(r.get("prediction"), dict) and "prediction" in r["prediction"]]
        if len(gt_pairs) >= 5:
            from sklearn.metrics import f1_score, precision_score, recall_score
            y_t = [1 if str(a).strip().lower() in ("1", "-1", "true", "yes", "anomaly", "outlier", "fraud") else 0 for a, _ in gt_pairs]
            y_p = [1 if int(pr["prediction"]) == -1 else 0 for _, pr in gt_pairs]
            gt_metrics = {
                "labeled_ground_truth_count": len(gt_pairs),
                "f1": round(float(f1_score(y_t, y_p, zero_division=0)), 4),
                "precision": round(float(precision_score(y_t, y_p, zero_division=0)), 4),
                "recall": round(float(recall_score(y_t, y_p, zero_division=0)), 4),
            }
        return {
            "category": "anomaly_detection",
            "status": "computed",
            "sample_size": n,
            "metrics": {
                "live_anomaly_count": anom_cnt,
                "live_anomaly_rate_pct": live_rate,
                "baseline_anomaly_rate_pct": float(base_rate) if base_rate is not None else None,
                "anomaly_rate_delta_pct": rate_delta,
                "score_mean": score_mean,
                "score_p95": score_p95,
                "score_max": score_max,
                **gt_metrics,
            },
            "alerts": alerts,
        }

    if problem_type == "forecasting":
        horizons = []
        flat_vals = []
        latest_fc = None
        for p in preds:
            seq = p.get("forecast") if isinstance(p, dict) else (p if isinstance(p, list) else None)
            if isinstance(seq, list) and seq:
                horizons.append(len(seq))
                nums = [float(v) for v in seq if isinstance(v, (int, float))]
                flat_vals.extend(nums)
                if latest_fc is None and nums:
                    latest_fc = nums
        metrics: dict[str, Any] = {
            "horizon_mean": round(float(np.mean(horizons)), 2) if horizons else None,
            "horizon_min": int(min(horizons)) if horizons else None,
            "horizon_max": int(max(horizons)) if horizons else None,
            "mean_forecast_value": round(float(np.mean(flat_vals)), 4) if flat_vals else None,
            "forecast_std": round(float(np.std(flat_vals)), 4) if flat_vals else None,
        }
        gt_errs = []
        for r in records:
            a = r.get("actual")
            p = r.get("prediction")
            seq = p.get("forecast") if isinstance(p, dict) else (p if isinstance(p, list) else None)
            if isinstance(a, (int, float)) and isinstance(seq, list) and seq and isinstance(seq[0], (int, float)):
                gt_errs.append((float(a), float(seq[0])))
        if len(gt_errs) >= 5:
            ya = np.array([x[0] for x in gt_errs], dtype=float)
            yp = np.array([x[1] for x in gt_errs], dtype=float)
            denom = (np.abs(ya) + np.abs(yp)) / 2.0
            sm = denom > 1e-8
            metrics.update({
                "ground_truth_count": len(gt_errs),
                "step1_mae": round(float(np.mean(np.abs(ya - yp))), 4),
                "step1_rmse": round(float(np.sqrt(np.mean((ya - yp) ** 2))), 4),
                "step1_smape": round(float(np.mean(np.abs(ya[sm] - yp[sm]) / denom[sm]) * 100.0), 4) if np.any(sm) else None,
            })
        return {
            "category": "forecasting",
            "status": "computed",
            "sample_size": n,
            "metrics": metrics,
            "latest_forecast": latest_fc,
            "alerts": alerts,
        }

    if problem_type == "recommendation":
        item_counts: dict[str, int] = {}
        k_lens = []
        users_seen: set[str] = set()
        total_recs = 0
        for r in records:
            inp = r.get("input") or {}
            if "user_id" in inp:
                users_seen.add(str(inp["user_id"]))
            p = r.get("prediction")
            if isinstance(p, list):
                k_lens.append(len(p))
                for it in p:
                    key = str(it)
                    item_counts[key] = item_counts.get(key, 0) + 1
                    total_recs += 1
        top_share = round((max(item_counts.values()) / max(1, total_recs)) * 100.0, 2) if item_counts else 0.0
        n_catalog = int(meta.get("n_items") or 0)
        live_cov = round(len(item_counts) / n_catalog, 4) if n_catalog > 0 else None
        if n >= 10 and n_catalog >= 5 and top_share >= 60.0:
            alerts.append({
                "severity": "Medium",
                "metric": "Popularity Concentration",
                "feature": "recommended_item",
                "value": top_share,
                "threshold": 60.0,
                "message": f"Top recommended item accounts for {top_share:.1f}% of all live recommendations.",
            })
        return {
            "category": "recommendation",
            "status": "computed",
            "sample_size": n,
            "metrics": {
                "unique_items_recommended": len(item_counts),
                "distinct_users_served": len(users_seen),
                "avg_k_returned": round(float(np.mean(k_lens)), 2) if k_lens else None,
                "top_item_share_pct": top_share,
                "live_catalog_coverage": live_cov,
            },
            "top_items": sorted(item_counts.items(), key=lambda x: x[1], reverse=True)[:10],
            "alerts": alerts,
        }

    # Regression & Classification summary (complements performance_drift / prediction_drift)
    if problem_type == "classification":
        cls_counts: dict[str, int] = {}
        for p in preds:
            lbl = str(p["label"]) if isinstance(p, dict) and "label" in p else str(p)
            cls_counts[lbl] = cls_counts.get(lbl, 0) + 1
        top_cls_share = round((max(cls_counts.values()) / n) * 100.0, 2)
        return {
            "category": "classification",
            "status": "computed",
            "sample_size": n,
            "metrics": {"predicted_classes": len(cls_counts), "dominant_class_share_pct": top_cls_share},
            "class_distribution": cls_counts,
            "alerts": alerts,
        }

    vals = [float(p) for p in preds if isinstance(p, (int, float))]
    return {
        "category": "regression",
        "status": "computed",
        "sample_size": len(vals),
        "metrics": {
            "prediction_mean": round(float(np.mean(vals)), 4) if vals else None,
            "prediction_std": round(float(np.std(vals)), 4) if vals else None,
            "prediction_min": round(float(np.min(vals)), 4) if vals else None,
            "prediction_max": round(float(np.max(vals)), 4) if vals else None,
        },
        "alerts": alerts,
    }
