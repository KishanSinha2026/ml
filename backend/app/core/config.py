from pathlib import Path
from pydantic_settings import BaseSettings

ROOT_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


class Settings(BaseSettings):
    app_name: str = "ProvAI AutoML API"
    api_prefix: str = "/api/v1"
    public_base_url: str = "http://127.0.0.1:8008"
    database_url: str = f"sqlite:///{(DATA_DIR / 'provai_automl.db').as_posix()}"
    mlflow_tracking_uri: str = f"sqlite:///{(DATA_DIR / 'mlflow_tracking.db').as_posix()}"
    mlflow_ui_url: str = "http://127.0.0.1:5000"
    mlflow_artifact_root: str = (DATA_DIR / "mlruns").resolve().as_uri()
    mlflow_experiment_prefix: str = "provai"
    mcp_server_url: str = "http://127.0.0.1:8001/mcp"
    api_key: str = ""
    llm_provider: str = "grok"
    llm_base_url: str = ""
    llm_model: str = ""
    llm_api_key: str = ""
    cors_origins: str = "http://127.0.0.1:5173,http://localhost:5173"

    # Explicit opt-in for testing environment dataset seeding (never silently substituted!)
    enable_testing_seed: bool = True

    # Auth & Security
    # Set AUTH_REQUIRED=true in production; dev mode issues verifiable signed session tokens via /auth/session
    auth_required: bool = False
    default_org_id: str = "org-default"
    default_project_id: str = "proj-default"
    rate_limit_rpm: int = 120
    ssrf_block_metadata: bool = True
    serving_deployment_mode: str = "shared_fastapi_process"

    class Config:
        env_file = str(ROOT_DIR / ".env")
        extra = "ignore"


settings = Settings()
