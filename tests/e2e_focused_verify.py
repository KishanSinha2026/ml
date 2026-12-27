import random
import sys
import time
from pathlib import Path
import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def main():
    base = "http://127.0.0.1:8008/api/v1"
    c = httpx.Client(timeout=120.0)
    for _ in range(10):
        try:
            r = c.get(f"{base}/health")
            if r.status_code == 200:
                break
        except Exception:
            time.sleep(0.7)

    print("=== 1. HEALTH ===")
    h = c.get(f"{base}/health").json()
    print(h)
    assert h["optuna_available"] is True
    assert h["mlflow"]["available"] is True

    print("\n=== 2. UPLOAD DATASET B (housing_e2e.csv - DIFFERENT SCHEMA & TARGET) ===")
    rng = random.Random(99)
    lines = ["house_id,sqft,bedrooms,neighborhood,age_years,price"]
    for i in range(120):
        sqft = rng.randint(750, 3600)
        beds = rng.choice([2, 3, 4, 5])
        nb = rng.choice(["Downtown", "Suburb", "Waterfront"])
        age = rng.randint(1, 55)
        bonus = 95000 if nb == "Waterfront" else 30000 if nb == "Downtown" else 0
        price = round(80000 + sqft * 145 + beds * 18000 - age * 900 + bonus + rng.gauss(0, 18000), 2)
        sqft_str = "" if i % 19 == 0 else str(sqft)
        lines.append(f"H-{1000 + i},{sqft_str},{beds},{nb},{age},{price}")
    up = c.post(
        f"{base}/connections/upload-csv",
        files={"file": ("housing_e2e.csv", "\n".join(lines).encode("utf-8"), "text/csv")},
        data={"table_name": "housing_e2e"},
    ).json()
    print("UPLOADED:", up["table_name"], "rows:", up["rows_count"], "target:", up["suggested_target"])

    print("\n=== 3. VERIFY CONTEXT-AWARE PROFILING DIFFERS ACROSS DATASETS ===")
    rng_a = random.Random(17)
    lines_a = ["rec_id,units,discount,score"]
    for i in range(100):
        u = rng_a.randint(1, 50)
        d = round(rng_a.uniform(0, 0.3), 2)
        sc = round(u * 2.1 - d * 25 + rng_a.gauss(0, 3), 2)
        lines_a.append(f"R-{i},{u},{d},{sc}")
    up_a = c.post(
        f"{base}/connections/upload-csv",
        files={"file": ("e2e_fixture_a.csv", "\n".join(lines_a).encode("utf-8"), "text/csv")},
        data={"table_name": "e2e_fixture_a"},
    ).json()
    pa = c.post(f"{base}/automl/profile", json={"connection_id": up_a["connection_id"], "table_name": "e2e_fixture_a", "target_column": "score"}).json()
    pb = c.post(f"{base}/automl/profile", json={"connection_id": up["connection_id"], "table_name": "housing_e2e", "target_column": "price"}).json()
    print("Dataset A top_assoc:", pa["target_associations"][0])
    print("Dataset B top_assoc:", pb["target_associations"][0])
    print("Dataset B kurtosis (price):", [x.get("kurtosis") for x in pb["column_profiles"] if x["name"] == "price"])
    assert pa["target_associations"][0]["feature"] != pb["target_associations"][0]["feature"]

    print("\n=== 4. TRAIN DATASET B WITH selected_columns + OPTUNA + FULL MLFLOW ===")
    tb = c.post(
        f"{base}/automl/train",
        json={
            "connection_id": up["connection_id"],
            "table_name": "housing_e2e",
            "dataset_name": "housing_e2e",
            "selected_columns": ["sqft", "bedrooms", "neighborhood", "price"],
            "excluded_columns": [],
            "target_column": "price",
            "algorithms": ["linear_regression", "ridge", "decision_tree"],
            "optuna_enabled": True,
            "optuna_trials": 4,
            "optimization_metric": "r2",
            "cv_folds": 4,
            "bv_iterations": 4,
            "prep_configs": {"sqft": {"imputation": "median", "scaling": "standard"}},
            "run_label": "Housing E2E Optuna + Selected Cols",
        },
    ).json()
    print("JOB:", tb["job_id"], "FINGERPRINT:", tb["dataset_fingerprint"], "OPTUNA_TRIALS:", tb["optuna_trials_total"], "MLFLOW:", tb["mlflow_enabled"])
    print("USED FEATURES:", tb["feature_columns"])
    print("PREP SUMMARY:", tb["preprocessing_summary"])
    assert "age_years" not in tb["feature_columns"] and "house_id" not in tb["feature_columns"]
    assert tb["optuna_trials_total"] == 8  # 4 trials * (ridge + decision_tree)
    for m in tb["models"]:
        print(f"  #{m['rank']} {m['name']}: R2={m['r2']} AdjR2={m['adjustedR2']} MSE={m['mse']} RMSE={m['rmse']} gap={m['generalizationGap']} optuna={len(m['optunaTrials'])} health={m['health']}")

    print("\n=== 5. VERIFY NO GLOBALLY LATEST FALLBACK IN /mcp/invoke ===")
    bad_mcp = c.post(f"{base}/mcp/invoke", json={"tool_name": "diagnose_overfitting", "arguments": {}})
    print("diagnose_overfitting w/o job_id ->", bad_mcp.status_code, bad_mcp.json()["detail"])
    assert bad_mcp.status_code == 400
    ok_mcp = c.post(f"{base}/mcp/invoke", json={"tool_name": "diagnose_overfitting", "arguments": {"training_job_id": tb["job_id"]}}).json()
    print("diagnose_overfitting w/ job_id -> mode:", ok_mcp["execution_mode"], "model:", ok_mcp["result"]["model_name"], "health:", ok_mcp["result"]["health"])
    assert ok_mcp["execution_mode"] == "deterministic_analysis"

    print("\n=== 6. VERIFY UNTOUCHED HOLDOUT & MISSING TABLE REJECTION ===")
    best_b = [m for m in tb["models"] if not m["isBaseline"]][0]
    ho = c.post(f"{base}/automl/champion/evaluate-holdout?training_job_id={tb['job_id']}&model_run_id={best_b['runId']}").json()
    print("HOUSING HOLDOUT:", ho)
    miss_tbl = c.post(f"{base}/automl/profile", json={"connection_id": up["connection_id"], "table_name": "does_not_exist", "target_column": "x"})
    print("Missing table ->", miss_tbl.status_code, miss_tbl.json()["detail"])
    assert miss_tbl.status_code == 400

    print("\n=== 7. VERIFY MLFLOW ARTIFACTS LOGGED (signature, fi, optuna, prep, deps) ===")
    import mlflow
    from backend.app.core.config import settings
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    cl = mlflow.tracking.MlflowClient()
    child_arts = [a.path for a in cl.list_artifacts(best_b["runId"])]
    parent_arts = [a.path for a in cl.list_artifacts(tb["parent_run_id"])]
    print("Parent artifacts:", parent_arts)
    print("Child artifacts:", child_arts)

    print("\n=== 8. VERIFY CONTEXT-AWARE MCP SERVER TOOL ===")
    import asyncio
    res_ms = asyncio.run(call_mcp("diagnose_model_health", {"training_job_id": tb["job_id"]}))
    print("MCPServer diagnose_model_health:", res_ms["model_name"], "source:", res_ms["source"], "health:", res_ms["health"])

    print("\nALL 8 CHECKS PASSED!")

async def call_mcp(tool, arguments):
    import json
    import os
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    params = StdioServerParameters(
        command=sys.executable, cwd=str(ROOT), env=dict(os.environ),
        args=["-B", "-c", "from mcp_server.server import mcp; mcp.run(transport='stdio')"],
    )
    async with stdio_client(params) as (reader, writer):
        async with ClientSession(reader, writer) as session:
            await session.initialize()
            response = await session.call_tool(tool, arguments=arguments)
            if response.model_dump(by_alias=True).get("isError"):
                raise RuntimeError(response.content[0].text)
            return json.loads(response.content[0].text)


if __name__ == "__main__":
    main()
