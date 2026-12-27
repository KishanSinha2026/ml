"""Phase 7, 8 & 9 tests: credential encryption security, artifact integrity, MCP honesty, and repo hygiene."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_production_requires_explicit_fernet_key(monkeypatch):
    from backend.app.core.security import _load_or_create_fernet_key

    monkeypatch.delenv("PROVAI_FERNET_KEY", raising=False)
    monkeypatch.setenv("PROVAI_ENV", "production")
    with pytest.raises(RuntimeError, match="PROVAI_FERNET_KEY must be explicitly configured"):
        _load_or_create_fernet_key()


def test_fernet_roundtrip_and_unencrypted_rejection():
    from backend.app.core.security import decrypt_secret, encrypt_secret

    tok = encrypt_secret("super-secret-pg-pass")
    assert tok.startswith("fernet:")
    assert "super-secret" not in tok
    assert decrypt_secret(tok) == "super-secret-pg-pass"
    with pytest.raises(ValueError, match="unencrypted"):
        decrypt_secret("plaintext-password")
    with pytest.raises(ValueError, match="tampering|mismatch"):
        decrypt_secret(tok[:-4] + "AAAA")


def test_artifact_integrity_verification():
    from backend.app.core.security import compute_file_sha256, verify_artifact_integrity

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        p = Path(td) / "model.bin"
        p.write_bytes(b"deterministic-bytes-v1")
        sha = compute_file_sha256(p)
        verify_artifact_integrity(p, sha)
        with pytest.raises(ValueError, match="missing"):
            verify_artifact_integrity(p, "")
        p.write_bytes(b"tampered-bytes")
        with pytest.raises(ValueError, match="integrity check failed"):
            verify_artifact_integrity(p, sha)


def test_mcp_invoke_honest_execution_mode_and_no_latest_fallback():
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from backend.app.core.database import Base, get_db
    import backend.app.main as main_mod

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        eng = create_engine(f"sqlite:///{Path(td) / 'p7.db'}", connect_args={"check_same_thread": False})
        SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=eng)
        Base.metadata.create_all(bind=eng)

        def override_db():
            db = SessionLocal()
            try:
                yield db
            finally:
                db.close()

        main_mod.app.dependency_overrides[get_db] = override_db
        client = TestClient(main_mod.app)
        try:
            # 1. Must reject diagnose_overfitting without explicit training_job_id (no latest-run fallback!)
            r = client.post("/api/v1/mcp/invoke", json={"tool_name": "diagnose_overfitting", "arguments": {}})
            assert r.status_code == 400
            assert "training_job_id is required" in r.json()["detail"]

            # 2. auto_select_training_parameters must NOT blindly pick timeseries_cv just because a column is named 'date'
            fake_df = pd.DataFrame({
                "order_date": ["2025-01-02", "2025-01-01", "2025-01-03"] * 40,
                "amount": [float(i) for i in range(120)],
                "target": [float(i * 2.5 + 1.0) for i in range(120)],
            })
            with patch("backend.app.main._load_df_from_connection", return_value=fake_df), \
                 patch("backend.app.services.mcp_client.invoke_mcp_tool_remote", return_value=(False, None, "offline in unit test")):
                resp = client.post("/api/v1/mcp/invoke", json={
                    "tool_name": "auto_select_training_parameters",
                    "arguments": {"connection_id": "c1", "table_name": "orders", "target_column": "target"},
                })
            assert resp.status_code == 200
            body = resp.json()
            assert body["execution_mode"] == "deterministic_service"
            assert body["result"]["parameters"]["split_strategy"] == "kfold"
            assert body["result"]["parameters"]["batch_enabled"] is False
        finally:
            main_mod.app.dependency_overrides.clear()
            eng.dispose()


def test_no_sensitive_runtime_files_tracked_in_git():
    out = subprocess.check_output(["git", "ls-files"], cwd=str(ROOT), text=True)
    forbidden = (".env", ".fernet.key", ".secret.key")
    bad = [
        line for line in out.splitlines()
        if line in forbidden or line.endswith(".db") or line.endswith(".pkl") or line.startswith("mlruns/") or "serving_logs/" in line
    ]
    assert bad == [], f"Sensitive/runtime files tracked in git: {bad}"


def test_provai_chat_classifies_code_targets_and_disables_unsupported_batch():
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from backend.app.core.database import Base, get_db
    import backend.app.main as main_mod

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        eng = create_engine(f"sqlite:///{Path(td) / 'chat.db'}", connect_args={"check_same_thread": False})
        SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=eng)
        Base.metadata.create_all(bind=eng)

        def override_db():
            db = SessionLocal()
            try:
                yield db
            finally:
                db.close()

        main_mod.app.dependency_overrides[get_db] = override_db
        client = TestClient(main_mod.app)
        n = 6000
        fake_df = pd.DataFrame({
            "year": [2007 + (i % 19) for i in range(n)],
            "inst_sector_code": [100 + (i % 19) for i in range(n)],
            "amount": [float(i) * 1.3 for i in range(n)],
        })
        try:
            with patch("backend.app.main._load_df_from_connection", return_value=fake_df), \
                 patch("backend.app.main.get_llm_status", return_value={"configured": False, "provider": "none", "model": "", "base_url": ""}):
                r_code = client.post("/api/v1/provai/chat", json={
                    "connection_id": "c1", "table_name": "annual_balance_sheets",
                    "target_column": "inst_sector_code", "question": "Predict inst_sector_code",
                })
                assert r_code.status_code == 200
                sug = r_code.json()["suggestion"]
                assert sug["problem_type"] == "classification"
                assert sug["batch_enabled"] is False
                assert sug["batch_size"] == 0

                r_fc = client.post("/api/v1/provai/chat", json={
                    "connection_id": "c1", "table_name": "annual_balance_sheets",
                    "target_column": "amount", "question": "Forecast amount next year",
                })
                assert r_fc.status_code == 200
                sug_fc = r_fc.json()["suggestion"]
                assert "timeseries_split" in sug_fc["reason"]
                assert "not yet available" in sug_fc["reason"]
                assert sug_fc["batch_enabled"] is False
        finally:
            main_mod.app.dependency_overrides.clear()
            eng.dispose()
