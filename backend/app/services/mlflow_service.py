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


def get_live_model_aliases(model_name: str, tracking_uri: str | None = None) -> dict[str, str]:
    uri = tracking_uri or settings.mlflow_tracking_uri
    mlflow.set_tracking_uri(uri)
    client = MlflowClient(tracking_uri=uri)
    live_model = client.get_registered_model(model_name)
    raw = getattr(live_model, "aliases", {}) or {}
    return {str(k): str(v) for k, v in raw.items()}


def get_aliases_for_version(live_aliases: dict[str, str], version: str) -> list[str]:
    ver = str(version).lstrip("v")
    return sorted([alias for alias, v in live_aliases.items() if str(v) == ver])


def pick_primary_alias(aliases: list[str]) -> str:
    for preferred in ("Production", "Champion", "Candidate"):
        if preferred in aliases:
            return preferred
    return aliases[0] if aliases else ""


def register_mlflow_model(run_id: str, model_name: str, alias: str, *, model_uri: str,
                          snapshot_id: str, checksum: str, tracking_uri: str) -> dict[str, Any]:
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    info = mlflow.models.get_model_info(model_uri)
    if not info.signature or not info.signature.outputs or info.run_id != run_id:
        raise ValueError("Invalid MLflow signature or candidate run lineage.")
    tags = client.get_run(run_id).data.tags
    lineage = {"dataset.snapshot_id": snapshot_id, "dataset.snapshot_sha256": checksum}
    if any(not value or tags.get(key) != value for key, value in lineage.items()):
        raise ValueError("MLflow run has missing or mismatched snapshot lineage.")

    # Reuse existing version if same (model_name, run_id) already registered (prevents duplicate versions on retries/double-clicks)
    existing_version = None
    try:
        token = None
        while True:
            page = client.search_model_versions(filter_string=f"name='{model_name}'", max_results=200, page_token=token)
            for mv in page:
                if mv.run_id == run_id and mv.status == "READY":
                    existing_version = mv
                    break
            if existing_version is not None:
                break
            token = getattr(page, "token", None)
            if not token:
                break
    except Exception:
        existing_version = None

    if existing_version is not None:
        mv = existing_version
    else:
        mv = mlflow.register_model(model_uri=model_uri, name=model_name, tags=lineage)
        if mv.status != "READY":
            raise RuntimeError(f"MLflow version {mv.version} is {mv.status}")

    client.set_registered_model_alias(name=model_name, alias=alias, version=mv.version)
    live_aliases = get_live_model_aliases(model_name, tracking_uri)
    ver_aliases = get_aliases_for_version(live_aliases, str(mv.version))
    return {
        "name": model_name,
        "version": str(mv.version),
        "run_id": run_id,
        "alias": pick_primary_alias(ver_aliases),
        "aliases": ver_aliases,
        "live_aliases": live_aliases,
        "status": mv.status,
    }


def list_registered_models() -> list[dict[str, Any]]:
    ok, _ = _tracking_uri_reachable(settings.mlflow_tracking_uri)
    if not ok:
        return []
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
    out: list[dict[str, Any]] = []
    rm_token = None
    while True:
        models_page = client.search_registered_models(max_results=200, page_token=rm_token)
        for rm in models_page:
            live_aliases = {str(k): str(v) for k, v in (getattr(rm, "aliases", {}) or {}).items()}
            mv_token = None
            while True:
                escaped = rm.name.replace("'", "\\'")
                mv_page = client.search_model_versions(filter_string=f"name='{escaped}'", max_results=200, page_token=mv_token)
                for mv in mv_page:
                    ver_aliases = get_aliases_for_version(live_aliases, str(mv.version))
                    out.append(
                        {
                            "name": rm.name,
                            "version": f"v{mv.version}",
                            "run_id": mv.run_id,
                            "alias": pick_primary_alias(ver_aliases),
                            "aliases": ver_aliases,
                            "status": mv.status,
                        }
                    )
                mv_token = getattr(mv_page, "token", None)
                if not mv_token:
                    break
        rm_token = getattr(models_page, "token", None)
        if not rm_token:
            break
    return out
