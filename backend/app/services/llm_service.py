from __future__ import annotations

import json
import time
from typing import Any

import httpx
import mlflow

from ..core.config import settings


def _resolve_provider() -> dict[str, Any]:
    """Resolves endpoint & model strictly from env config without logging any secret."""
    key = (settings.api_key or settings.llm_api_key or "").strip()
    if not key:
        return {"configured": False, "provider": "none", "base_url": "", "model": "", "api_key": ""}

    # Auto-detect common key prefixes so both xAI Grok (xai-...) and Groq (gsk_...) work seamlessly
    if key.startswith("gsk_"):
        provider = "groq"
        base_url = settings.llm_base_url or "https://api.groq.com/openai/v1"
        model = settings.llm_model or "openai/gpt-oss-120b"
    else:
        provider = "grok"
        base_url = settings.llm_base_url or "https://api.x.ai/v1"
        model = settings.llm_model or "grok-3-mini"

    return {
        "configured": True,
        "provider": provider,
        "base_url": base_url.rstrip("/"),
        "model": model,
        "api_key": key,
    }


def get_llm_status() -> dict[str, Any]:
    cfg = _resolve_provider()
    return {
        "configured": cfg["configured"],
        "provider": cfg["provider"],
        "model": cfg["model"],
        "base_url": cfg["base_url"],
    }


def _call_chat_completion(messages: list[dict[str, str]], temperature: float = 0.2, timeout: float = 20.0) -> tuple[str, str, int]:
    cfg = _resolve_provider()
    if not cfg["configured"]:
        raise RuntimeError("No LLM API key configured in .env (API_KEY).")

    t0 = time.perf_counter()
    url = f"{cfg['base_url']}/chat/completions"
    headers = {
        "Authorization": f"Bearer {cfg['api_key']}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": cfg["model"],
        "messages": messages,
        "temperature": temperature,
    }
    span_ctx = None
    span = None
    try:
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        exp_name = f"{settings.mlflow_experiment_prefix}_copilot_traces"
        mlflow.set_experiment(exp_name)
        span_ctx = mlflow.start_span(name=f"llm_{cfg['provider']}", span_type="LLM")
        span = span_ctx.__enter__()
        span.set_attributes({"provider": cfg["provider"], "model": cfg["model"], "temperature": temperature})
        span.set_inputs({"messages": [{"role": m["role"], "content": m["content"][:500]} for m in messages]})
    except Exception:
        span_ctx = None
        span = None
    try:
        with httpx.Client(timeout=timeout) as client:
            res = client.post(url, headers=headers, json=payload)
        latency_ms = max(1, round((time.perf_counter() - t0) * 1000))
        if res.status_code >= 400:
            raise RuntimeError(f"{cfg['provider']} API returned HTTP {res.status_code}: {res.text[:300]}")
        data = res.json()
        content = data["choices"][0]["message"]["content"]
        if span is not None:
            try:
                span.set_outputs({"response": content[:1000], "latency_ms": latency_ms})
            except Exception:
                pass
        return content, f"{cfg['provider']}:{cfg['model']}", latency_ms
    finally:
        if span_ctx is not None:
            try:
                span_ctx.__exit__(None, None, None)
            except Exception:
                pass


def generate_llm_recommendations(
    profile_report: dict[str, Any],
    models: list[dict[str, Any]] | None = None,
    target_column: str = "",
    table_name: str = "",
) -> dict[str, Any]:
    """
    Sends ONLY aggregated metadata & measured model metrics (NEVER raw rows or secrets)
    to Grok to generate structured, evidence-based AutoML recommendations.
    """
    safe_summary = {
        "table": table_name,
        "target_column": target_column,
        "rows": profile_report.get("rows"),
        "columns": profile_report.get("columns"),
        "duplicates": profile_report.get("duplicates"),
        "missing_cells": profile_report.get("missing_cells"),
        "total_outliers": profile_report.get("total_outliers"),
        "quality_score": profile_report.get("quality_score"),
        "top_target_associations": (profile_report.get("target_associations") or [])[:6],
        "high_correlation_pairs": (profile_report.get("high_correlation_pairs") or [])[:5],
        "vif_scores": (profile_report.get("vif_scores") or [])[:6],
        "leakage_findings": profile_report.get("leakage_findings") or [],
        "models_summary": [
            {
                "name": m.get("name"),
                "cv_r2": m.get("r2"),
                "rmse": m.get("rmse"),
                "train_r2": m.get("trainR2"),
                "gap": m.get("generalizationGap"),
                "cv_std": m.get("cvStd"),
                "health": m.get("health"),
            }
            for m in (models or [])[:6]
        ],
    }

    system_prompt = (
        "You are ProvAI AutoML Principal ML Architect. Analyze ONLY the supplied aggregated metadata and "
        "measured model metrics (never invent numbers not present in the input). Return ONLY a strict JSON array "
        "of 3 to 5 concise actionable recommendations. Each item must have exact keys: "
        "title, category (Leakage|Data Quality|Correlation|Overfitting|Underfitting|Weak Predictive Signal|Configuration), "
        "severity (High|Medium|Low), detectedIssue, evidence, suggestedAction, expectedBenefit, tradeOff, affectedConfig. "
        "Do not wrap in markdown code fences."
    )

    content, model_label, latency_ms = _call_chat_completion(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(safe_summary)},
        ],
        temperature=0.15,
    )

    cleaned = content.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned[3:]
        cleaned = cleaned.rsplit("```", 1)[0].strip()

    parsed = json.loads(cleaned)
    if not isinstance(parsed, list):
        raise ValueError("LLM did not return a JSON array.")

    recs = []
    for idx, item in enumerate(parsed[:6]):
        if not isinstance(item, dict) or not item.get("title"):
            continue
        recs.append(
            {
                "id": f"llm-{idx + 1}",
                "stage": 7 if item.get("category") in ("Overfitting", "Underfitting", "Weak Predictive Signal") else 4,
                "category": item.get("category", "Configuration"),
                "severity": item.get("severity", "Medium"),
                "title": str(item.get("title")),
                "detectedIssue": str(item.get("detectedIssue", "")),
                "evidence": str(item.get("evidence", "")),
                "suggestedAction": str(item.get("suggestedAction", "")),
                "expectedBenefit": str(item.get("expectedBenefit", "")),
                "tradeOff": str(item.get("tradeOff", "")),
                "affectedConfig": str(item.get("affectedConfig", "AutoML Configuration")),
                "status": "pending",
                "source": model_label,
                "mcpTool": "grok_llm_advisor",
            }
        )
    return {"model": model_label, "latency_ms": latency_ms, "recommendations": recs}


def ask_llm_with_context(question: str, context: dict[str, Any]) -> dict[str, Any]:
    system_prompt = (
        "You are ProvAI AutoML Assistant. Answer concisely in plain text (no markdown asterisks) using ONLY "
        "the provided dataset metadata and measured model metrics. Never invent numbers, columns, or prior runs. "
        "Never describe R² below 0.25 as good or reasonable — report weak predictive signal honestly. "
        "Never recommend a different paradigm or task than what the context specifies."
    )
    answer, model_label, latency_ms = _call_chat_completion(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Context:\n{json.dumps(context)}\n\nQuestion:\n{question}"},
        ],
        temperature=0.2,
    )
    return {"model": model_label, "latency_ms": latency_ms, "answer": answer}


def enrich_tool_result_with_llm(tool_name: str, result: dict[str, Any], timeout: float = 12.0) -> dict[str, Any]:
    """
    Attaches a grounded, metadata-only LLM interpretation from the user's configured
    Groq/Grok API key to any deterministic MCP tool output without ever altering or
    fabricating any measured metric, parameter, or eligibility decision.
    """
    if not isinstance(result, dict):
        return result
    if "llm_interpretation" in result:
        return result
    cfg = _resolve_provider()
    if not cfg["configured"]:
        return {**result, "llm_interpretation": {"used": False, "reason": "No API_KEY configured in .env."}}
    try:
        # Compact summarized payload only (never raw rows, secrets, or huge lists)
        safe_payload = json.dumps(result, default=str)[:3500]
        system_prompt = (
            "You are ProvAI AutoML's concise technical interpreter. Summarize the measured tool output in "
            "2-3 short plain-text sentences (no markdown asterisks). Quote ONLY values present in the JSON. "
            "Highlight key risks or recommended next action. Never invent numbers or override any gate/status."
        )
        summary, model_label, latency_ms = _call_chat_completion(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"MCP Tool: {tool_name}\nMeasured Output JSON:\n{safe_payload}"},
            ],
            temperature=0.1,
            timeout=timeout,
        )
        return {
            **result,
            "llm_interpretation": {
                "used": True,
                "model": model_label,
                "latency_ms": latency_ms,
                "summary": summary.strip(),
            },
        }
    except Exception as exc:
        return {
            **result,
            "llm_interpretation": {
                "used": False,
                "provider": cfg["provider"],
                "reason": f"LLM interpretation unavailable: {str(exc)[:200]}",
            },
        }
