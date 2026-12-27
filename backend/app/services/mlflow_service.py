from __future__ import annotations

import socket
from typing import Any
from urllib.parse import urlparse
from sqlalchemy.engine import make_url
import mlflow
from mlflow.tracking import MlflowClient
from ..core.config import settings


def _safe_uri(uri: str) -> str:
    try:
        if "://" in uri:
            return make_url(uri).render_as_string(hide_password=True)
    except Exception:
        pass
    return uri


def _tracking_uri_reachable(uri: str, timeout: float = 1.0) -> tuple[bool, str | None]:
    if not uri or uri.startswith("sqlite:") or uri.startswith("file:"):
        return True, None
    try:
        parsed = urlparse(uri)
        host = parsed.hostname
        if not host:
            return True, None
        port = parsed.port
        if port is None:
            scheme = parsed.scheme.lower()
            if scheme == "https":
                port = 443
            elif scheme == "http":
                port = 80
            elif "postgres" in scheme:
                port = 5432
            elif "mysql" in scheme:
                port = 3306
            else:
                return True, None
        with socket.create_connection((host, port), timeout=timeout):
            return True, None
    except OSError as exc:
        return False, f"MLflow backend {host}:{port} unreachable: {exc}"


def get_mlflow_status() -> dict[str, Any]:
    safe = _safe_uri(settings.mlflow_tracking_uri)
    ok, reason = _tracking_uri_reachable(settings.mlflow_tracking_uri)
    if not ok:
        return {
            "available": False,
            "tracking_uri": safe,
            "error": reason,
        }
    try:
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
        exps = client.search_experiments()
        return {
            "available": True,
            "tracking_uri": safe,
            "experiment_prefix": settings.mlflow_experiment_prefix,
            "experiments_count": len(exps),
        }
    except Exception as exc:
        return {
            "available": False,
            "tracking_uri": safe,
            "error": str(exc),
        }


def register_mlflow_model(run_id: str, model_name: str, alias: str = "Candidate") -> dict[str, Any]:
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
    model_uri = f"runs:/{run_id}/model"
    mv = mlflow.register_model(model_uri=model_uri, name=model_name)
    try:
        client.set_registered_model_alias(name=model_name, alias=alias, version=mv.version)
    except Exception:
        pass
    return {
        "name": model_name,
        "version": str(mv.version),
        "run_id": run_id,
        "alias": alias,
        "status": mv.status,
    }


def list_registered_models() -> list[dict[str, Any]]:
    ok, _ = _tracking_uri_reachable(settings.mlflow_tracking_uri)
    if not ok:
        return []
    try:
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
        models = client.search_registered_models()
        out = []
        for rm in models:
            aliases = getattr(rm, "aliases", {}) or {}
            for mv in rm.latest_versions or []:
                alias = next((k for k, v in aliases.items() if str(v) == str(mv.version)), "Candidate")
                out.append(
                    {
                        "name": rm.name,
                        "version": f"v{mv.version}",
                        "run_id": mv.run_id,
                        "alias": alias,
                        "status": mv.status,
                    }
                )
        return out
    except Exception:
        return []
