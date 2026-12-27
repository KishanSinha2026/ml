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
