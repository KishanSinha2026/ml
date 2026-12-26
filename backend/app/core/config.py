from pathlib import Path
from pydantic_settings import BaseSettings

ROOT_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


class Settings(BaseSettings):
    app_name: str = "ProvAI AutoML API"
    api_prefix: str = "/api/v1"
    database_url: str = f"sqlite:///{(DATA_DIR / 'provai_automl.db').as_posix()}"
    mlflow_tracking_uri: str = f"sqlite:///{(DATA_DIR / 'mlflow_tracking.db').as_posix()}"
    mlflow_artifact_root: str = (DATA_DIR / "mlruns").resolve().as_uri()
    mlflow_experiment_name: str = "provai_sales_tenure"
    mcp_server_url: str = "http://127.0.0.1:8001/mcp"
    llm_provider: str = "none"
    llm_model: str = ""
    llm_api_key: str = ""
    cors_origins: str = "http://127.0.0.1:5173,http://localhost:5173"

    class Config:
        env_file = str(ROOT_DIR / ".env")
        extra = "ignore"


settings = Settings()
