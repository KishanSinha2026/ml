"""
ProvAI AutoML — Real MLflow Model Serving Process Manager.

Manages genuine supervised `mlflow models serve` subprocesses:
  - Dynamic free TCP port allocation
  - Starts `python -m mlflow models serve -m <model_uri> --host 127.0.0.1 --port <port> --env-manager local`
  - Verifies `/ping` readiness AND executes a real `/invocations` prediction smoke test
  - Enforces per-deployment timeout, max request payload bytes, and sliding-window rate limit
  - Graceful stop, restart, health check, and shutdown cleanup
  - ZERO local pickle inference fallback!
"""

from __future__ import annotations

import os
from pathlib import Path
import mlflow
from ..core.config import DATA_DIR
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import httpx


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@dataclass
class ManagedServer:
    deployment_id: str
    model_uri: str
    port: int
    process: subprocess.Popen | None
    pid: int | None = None
    pid_created_at: float | None = None
    started_at: float = field(default_factory=time.time)
    rate_limit_hits: deque[float] = field(default_factory=deque)


class MlflowServingManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._servers: dict[str, ManagedServer] = {}
        self._operations = [threading.RLock() for _ in range(64)]

    def operation(self, deployment_id):
        return self._operations[hash(deployment_id) % len(self._operations)]


    def validate_model_uri(self, model_uri: str, tracking_uri: str) -> dict[str, Any]:
        """Pre-flight validation ensuring a registered MLflow model is a ready, servable PyFunc bundle."""
        mlflow.set_tracking_uri(tracking_uri)
        if not model_uri.startswith("models:/"):
            raise ValueError("Expected registered model version URI")
        name, version = model_uri[8:].rsplit("/", 1)
        registered = mlflow.MlflowClient(tracking_uri=tracking_uri).get_model_version(name, version)
        if registered.status != "READY":
            raise RuntimeError(f"MLflow version not ready: {registered.status}")
        folder = mlflow.artifacts.download_artifacts(artifact_uri=model_uri, tracking_uri=tracking_uri)
        mlmodel_path = Path(folder) / "MLmodel"
        if not mlmodel_path.is_file():
            found = sorted(p.name for p in Path(folder).iterdir()) if Path(folder).is_dir() else []
            found_label = ", ".join(found) if found else "none"
            raise ValueError(
                f"Registered model '{name}' v{version} is missing MLflow's 'MLmodel' descriptor "
                f"(artifacts found: {found_label}). Legacy raw-pickle models cannot be served via "
                f"mlflow models serve; re-train and register a new MLflow PyFunc version."
            )
        metadata = mlflow.models.Model.load(folder)
        if "python_function" not in metadata.flavors:
            raise ValueError("Registered model has no MLflow PyFunc flavor")
        from importlib.metadata import version as installed_version
        from packaging.requirements import Requirement
        manifest = Path(folder) / "requirements.txt"
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            dep = Requirement(line)
            if dep.marker is None or dep.marker.evaluate():
                installed = installed_version(dep.name)
                if not dep.specifier.contains(installed, prereleases=True):
                    raise RuntimeError(f"Model requires {dep}; installed {installed}")
        if not metadata.signature or not metadata.signature.inputs or not metadata.signature.outputs:
            raise ValueError("Missing MLflow input/output signature")
        columns = metadata.signature.inputs.input_names()
        input_schema: list[dict[str, Any]] = []
        for spec in getattr(metadata.signature.inputs, "inputs", []) or []:
            if hasattr(spec, "to_dict"):
                d = dict(spec.to_dict())
                if "required" not in d:
                    d["required"] = bool(getattr(spec, "required", True))
                input_schema.append(d)
            else:
                input_schema.append({"name": str(getattr(spec, "name", "")), "type": str(getattr(spec, "type", "any")), "required": bool(getattr(spec, "required", True))})
        example = metadata.load_input_example(folder)
        if example is None or example.empty or not columns:
            raise ValueError("Missing MLflow tabular input example or named columns")
        import json
        sample_payload = json.loads(example[columns].head(1).to_json(orient="records"))[0]
        if not sample_payload:
            raise ValueError("Empty MLflow example")
        return {
            "columns": columns,
            "input_schema": input_schema,
            "sample_payload": sample_payload,
            "folder": folder,
        }

    def reattach_server(
        self,
        deployment_id: str,
        model_uri: str,
        port: int,
        pid: int | None,
        expected_create_time: float | None = None,
    ) -> bool:
        """
        Reattaches an existing serving process ONLY when ALL of the following are verified:
          1. Exact PID existence, running state, and creation time (if supplied).
          2. Exact mlflow models serve command line containing model_uri as an argument token.
          3. Actual TCP listener port ownership by the process or one of its descendants.
          4. Genuine MLflow /ping HTTP 200 readiness.
        """
        if not port or not pid or not model_uri or expected_create_time is None:
            return False
        target_port = int(port)
        try:
            import psutil
            if not psutil.pid_exists(int(pid)):
                return False
            proc = psutil.Process(int(pid))
            if not proc.is_running() or proc.status() == psutil.STATUS_ZOMBIE:
                return False
            actual_create_time = float(proc.create_time())
            if expected_create_time is not None and abs(actual_create_time - float(expected_create_time)) > 2.0:
                return False
            cmdline_args = list(proc.cmdline() or [])
            cmdline_joined = " ".join(cmdline_args)
            if "mlflow" not in cmdline_joined or "serve" not in cmdline_joined or model_uri not in cmdline_args:
                return False
            # Verify actual port ownership by the serving process or one of its descendants
            family = [proc]
            try:
                family.extend(proc.children(recursive=True))
            except Exception:
                pass
            owns_port = False
            for member in family:
                try:
                    conns = member.net_connections(kind="inet") if hasattr(member, "net_connections") else member.connections(kind="inet")
                    for c in conns:
                        laddr = getattr(c, "laddr", None)
                        if laddr and int(getattr(laddr, "port", -1)) == target_port and getattr(c, "status", "") == psutil.CONN_LISTEN:
                            owns_port = True
                            break
                except Exception:
                    continue
                if owns_port:
                    break
            if not owns_port:
                return False
            with httpx.Client(timeout=1.5) as client:
                r = client.get(f"http://127.0.0.1:{target_port}/ping")
                if r.status_code != 200:
                    return False
        except Exception:
            return False
        with self._lock:
            self._servers[deployment_id] = ManagedServer(
                deployment_id=deployment_id,
                model_uri=model_uri,
                port=target_port,
                process=None,
                pid=int(pid),
                pid_created_at=actual_create_time,
            )
        return True

    def start_server(
        self,
        deployment_id: str,
        model_uri: str,
        tracking_uri: str,
        ready_timeout_sec: float = 45.0,
        stop_previous: bool = True,
    ) -> dict[str, Any]:
        validated = self.validate_model_uri(model_uri, tracking_uri)
        columns = validated["columns"]
        input_schema = validated["input_schema"]
        sample_payload = validated["sample_payload"]
        logs = DATA_DIR / "serving_logs"
        logs.mkdir(exist_ok=True)
        log_path = logs / f"{deployment_id}.log"
        port = _find_free_port()
        env = os.environ.copy()
        env["MLFLOW_TRACKING_URI"] = tracking_uri
        env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
        env["MLFLOW_DISABLE_AGENT_HINT"] = "1"

        cmd = [
            sys.executable,
            "-m",
            "mlflow",
            "models",
            "serve",
            "-m",
            model_uri,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--env-manager",
            "local",
        ]

        with log_path.open("ab") as log:
            proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=os.name != "nt")
        if os.name == "nt":
            # The CLI starts uvicorn as a descendant. Keep the whole tree tied
            # to this handle, even when the backend itself exits unexpectedly.
            try:
                import win32job
                job = win32job.CreateJobObject(None, f"ProvAI-{proc.pid}-{time.time_ns()}")
                cls = win32job.JobObjectExtendedLimitInformation
                limits = win32job.QueryInformationJobObject(job, cls)
                limits["BasicLimitInformation"]["LimitFlags"] |= win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                win32job.SetInformationJobObject(job, cls, limits)
                win32job.AssignProcessToJobObject(job, int(proc._handle))
                proc.serving_job = job
            except Exception:
                proc.kill()
                proc.wait()
                raise
        base_url = f"http://127.0.0.1:{port}"
        ping_url = f"{base_url}/ping"
        inv_url = f"{base_url}/invocations"

        # Poll /ping until ready or process exits
        deadline = time.time() + ready_timeout_sec
        ready = False
        last_err = ""
        with httpx.Client(timeout=2.0) as client:
            while time.time() < deadline:
                if proc.poll() is not None:
                    with log_path.open("rb") as log:
                        log.seek(max(0, log_path.stat().st_size - 1500))
                        out = log.read().decode(errors="replace")
                    raise RuntimeError(f"mlflow models serve exited early (code {proc.returncode}): {out}")
                try:
                    r = client.get(ping_url)
                    if r.status_code == 200:
                        ready = True
                        break
                    last_err = f"HTTP {r.status_code}"
                except Exception as exc:
                    last_err = str(exc)
                time.sleep(0.5)

        if not ready:
            self._terminate(proc)
            raise RuntimeError(f"mlflow models serve failed readiness check within {ready_timeout_sec}s: {last_err}")

        try:
            with httpx.Client(timeout=10.0) as client:
                sr = client.post(inv_url, json={"dataframe_records": [sample_payload]})
                if sr.status_code >= 400:
                    raise RuntimeError(f"Smoke test HTTP {sr.status_code}: {sr.text[:400]}")
                smoke_result = sr.json()
                predictions = smoke_result.get("predictions")
                if not isinstance(predictions, list) or len(predictions) != 1 or predictions[0] is None:
                    raise ValueError("Invalid MLflow smoke prediction")
        except Exception as exc:
            self._terminate(proc)
            raise RuntimeError(f"MLflow serving smoke test failed: {exc}") from exc

        pid_created_at: float | None = None
        try:
            import psutil
            pid_created_at = float(psutil.Process(proc.pid).create_time())
        except Exception:
            pid_created_at = None

        with self._lock:
            old = self._servers.get(deployment_id)
            self._servers[deployment_id] = ManagedServer(
                deployment_id=deployment_id,
                model_uri=model_uri,
                port=port,
                process=proc,
                pid=proc.pid,
                pid_created_at=pid_created_at,
            )

        if old and stop_previous:
            self._terminate_server(old)
        return {
            "columns": columns,
            "input_schema": input_schema,
            "sample_payload": sample_payload,
            "port": port,
            "pid": proc.pid,
            "pid_created_at": pid_created_at,
            "serving_uri": base_url,
            "invocations_url": inv_url,
            "smoke_result": smoke_result,
        }

    def _is_alive(self, srv: ManagedServer) -> tuple[bool, str]:
        if srv.process is not None:
            if srv.process.poll() is not None:
                return False, f"Serving process exited (code {srv.process.returncode})."
            return True, ""
        if srv.pid is not None:
            try:
                import psutil
                if not psutil.pid_exists(int(srv.pid)):
                    return False, f"Reattached process {srv.pid} no longer exists."
                proc = psutil.Process(int(srv.pid))
                cmdline = " ".join(proc.cmdline() or [])
                if "mlflow" not in cmdline or srv.model_uri not in cmdline:
                    return False, f"PID {srv.pid} no longer matches model URI {srv.model_uri}."
                return True, ""
            except Exception as exc:
                return False, str(exc)
        return False, "No active serving process handle."

    def check_health(self, deployment_id: str) -> dict[str, Any]:
        with self._lock:
            srv = self._servers.get(deployment_id)
        if not srv:
            return {"running": False, "status": "Stopped", "reason": "No active serving process registered."}
        alive, reason = self._is_alive(srv)
        if not alive:
            return {"running": False, "status": "Unhealthy", "reason": reason}
        try:
            with httpx.Client(timeout=2.0) as client:
                r = client.get(f"http://127.0.0.1:{srv.port}/ping")
                ok = r.status_code == 200
                return {"running": ok, "status": "Running" if ok else "Unhealthy", "port": srv.port, "pid": srv.process.pid if srv.process else srv.pid}
        except Exception as exc:
            return {"running": False, "status": "Unhealthy", "reason": str(exc)}

    def invoke(
        self,
        deployment_id: str,
        features: dict[str, Any],
        timeout_sec: float = 30.0,
        rate_limit_rpm: int = 120,
        max_bytes: int = 131072,
    ) -> dict[str, Any]:
        import json

        raw = json.dumps({"dataframe_records": [features]}).encode("utf-8")
        if len(raw) > max_bytes:
            raise ValueError(f"Request payload exceeds limit ({len(raw)} > {max_bytes} bytes).")

        with self._lock:
            srv = self._servers.get(deployment_id)
            if not srv or not self._is_alive(srv)[0]:
                raise RuntimeError("MLflow serving process is not running for this deployment.")
            now = time.time()
            while srv.rate_limit_hits and now - srv.rate_limit_hits[0] > 60.0:
                srv.rate_limit_hits.popleft()
            if rate_limit_rpm > 0 and len(srv.rate_limit_hits) >= rate_limit_rpm:
                raise PermissionError(f"Rate limit exceeded ({rate_limit_rpm} requests/min).")
            srv.rate_limit_hits.append(now)
            inv_url = f"http://127.0.0.1:{srv.port}/invocations"

        t0 = time.perf_counter()
        with httpx.Client(timeout=timeout_sec) as client:
            res = client.post(inv_url, content=raw, headers={"Content-Type": "application/json"})
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if 400 <= res.status_code < 500:
            raise ValueError(f"MLflow input rejected: {res.text[:500]}")
        if res.status_code >= 400:
            raise RuntimeError(f"MLflow serving rejected request (HTTP {res.status_code}): {res.text[:500]}")
        data = res.json()
        preds = data.get("predictions")
        if not isinstance(preds, list) or len(preds) != 1 or preds[0] is None:
            raise RuntimeError("Invalid response from MLflow: expected one prediction.")
        pred_val = preds[0]
        return {"prediction": pred_val, "latency_ms": latency_ms, "serving_uri": f"http://127.0.0.1:{srv.port}"}

    def invoke_batch(
        self,
        deployment_id: str,
        records: list[dict[str, Any]],
        timeout_sec: float = 60.0,
        rate_limit_rpm: int = 120,
        max_bytes: int = 2_097_152,
    ) -> dict[str, Any]:
        import json

        if not records:
            raise ValueError("Batch payload must contain at least one record.")
        raw = json.dumps({"dataframe_records": records}).encode("utf-8")
        if len(raw) > max_bytes:
            raise ValueError(f"Batch payload exceeds limit ({len(raw)} > {max_bytes} bytes).")

        with self._lock:
            srv = self._servers.get(deployment_id)
            if not srv or not self._is_alive(srv)[0]:
                raise RuntimeError("MLflow serving process is not running for this deployment.")
            now = time.time()
            while srv.rate_limit_hits and now - srv.rate_limit_hits[0] > 60.0:
                srv.rate_limit_hits.popleft()
            if rate_limit_rpm > 0 and len(srv.rate_limit_hits) >= rate_limit_rpm:
                raise PermissionError(f"Rate limit exceeded ({rate_limit_rpm} requests/min).")
            srv.rate_limit_hits.append(now)
            inv_url = f"http://127.0.0.1:{srv.port}/invocations"

        t0 = time.perf_counter()
        with httpx.Client(timeout=timeout_sec) as client:
            res = client.post(inv_url, content=raw, headers={"Content-Type": "application/json"})
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if 400 <= res.status_code < 500:
            raise ValueError(f"MLflow batch input rejected: {res.text[:500]}")
        if res.status_code >= 400:
            raise RuntimeError(f"MLflow batch serving error (HTTP {res.status_code}): {res.text[:500]}")
        data = res.json()
        preds = data.get("predictions")
        if not isinstance(preds, list) or len(preds) != len(records):
            raise RuntimeError(f"Invalid batch response from MLflow: expected {len(records)} predictions.")
        return {"predictions": preds, "latency_ms": latency_ms, "serving_uri": f"http://127.0.0.1:{srv.port}"}

    def stop_server(self, deployment_id: str) -> bool:
        with self._lock:
            srv = self._servers.pop(deployment_id, None)
        if not srv:
            return False
        self._terminate_server(srv)
        return True

    def stop_all(self) -> None:
        with self._lock:
            items = list(self._servers.values())
            self._servers.clear()
        for srv in items:
            self._terminate_server(srv)

    def _terminate_server(self, srv: ManagedServer) -> None:
        if srv.process is not None:
            self._terminate(srv.process)
            return
        if srv.pid is not None:
            try:
                import psutil
                proc = psutil.Process(int(srv.pid))
                cmdline = " ".join(proc.cmdline() or [])
                if "mlflow" in cmdline and srv.model_uri in cmdline:
                    for child in proc.children(recursive=True):
                        try:
                            child.terminate()
                        except Exception:
                            pass
                    proc.terminate()
                    proc.wait(timeout=5)
            except Exception:
                pass

    @staticmethod
    def _terminate(proc: subprocess.Popen) -> None:
        if os.name == "nt":
            job = getattr(proc, "serving_job", None)
            if job is not None:
                job.Close()
                proc.serving_job = None
            proc.wait(timeout=10)
            return
        if proc.poll() is not None:
            return
        import signal
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)


serving_manager = MlflowServingManager()
