from __future__ import annotations

from typing import Any
import mlflow
from mlflow.tracking import MlflowClient
from ..core.config import settings


def get_mlflow_status() -> dict[str, Any]:
    try:
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
        exps = client.search_experiments()
        return {
            "available": True,
            "tracking_uri": settings.mlflow_tracking_uri,
            "experiment_name": settings.mlflow_experiment_name,
            "experiments_count": len(exps),
        }
    except Exception as exc:
        return {
            "available": False,
            "tracking_uri": settings.mlflow_tracking_uri,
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
