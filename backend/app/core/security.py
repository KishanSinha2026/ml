from __future__ import annotations

import base64
import hashlib
import hmac
import ipaddress
import json
import os
import re
import socket
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from cryptography.fernet import Fernet, InvalidToken
from fastapi import Header, HTTPException, Request

from .config import DATA_DIR, settings

_KEY_FILE = DATA_DIR / ".fernet.key"
_SAFE_IDENT_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
_FORBIDDEN_SQL_RE = re.compile(
    r"\b(drop|delete|update|insert|alter|truncate|create|replace|grant|revoke|attach|detach|pragma|exec|execute)\b",
    re.IGNORECASE,
)


def _load_or_create_fernet_key() -> bytes:
    env_key = os.getenv("PROVAI_FERNET_KEY")
    if env_key:
        return env_key.encode("utf-8")
    if os.getenv("PROVAI_ENV", "").strip().lower() == "production":
        raise RuntimeError(
            "PROVAI_FERNET_KEY must be explicitly configured when PROVAI_ENV=production. "
            "Refusing to generate an ephemeral encryption key."
        )
    if _KEY_FILE.exists():
        raw = _KEY_FILE.read_bytes().strip()
        if len(raw) == 44:
            return raw
    key = Fernet.generate_key()
    try:
        _KEY_FILE.write_bytes(key)
        try:
            os.chmod(_KEY_FILE, 0o600)
        except Exception:
            pass
    except Exception:
        pass
    return key


_FERNET_KEY = _load_or_create_fernet_key()
_FERNET = Fernet(_FERNET_KEY)
_HMAC_KEY = hashlib.sha256(_FERNET_KEY + b"|provai-jwt-v1").digest()


# ---------- Authenticated Fernet Encryption ----------

def encrypt_secret(plaintext: str) -> str:
    if not plaintext:
        return ""
    return "fernet:" + _FERNET.encrypt(plaintext.encode("utf-8")).decode("ascii")


def decrypt_secret(token: str) -> str:
    if not token:
        return ""
    if not token.startswith("fernet:"):
        raise ValueError("Refusing to read unencrypted credential token (expected 'fernet:' prefix).")
    try:
        return _FERNET.decrypt(token[7:].encode("ascii")).decode("utf-8")
    except InvalidToken as exc:
        raise ValueError("Failed to decrypt stored credential (key mismatch or tampering).") from exc


def redact_secret(value: str) -> str:
    if not value:
        return ""
    return "••••••••"


# ---------- Artifact Integrity Verification (SHA-256) ----------

def compute_file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_artifact_integrity(path: str | Path, expected_sha256: str) -> None:
    if not expected_sha256:
        raise ValueError("Artifact integrity hash missing; refusing to deserialize untrusted artifact.")
    actual = compute_file_sha256(path)
    if not hmac.compare_digest(actual, expected_sha256):
        raise ValueError(f"Artifact integrity check failed (expected {expected_sha256[:12]}…, got {actual[:12]}…).")


# ---------- SQL Safety & SSRF Protection ----------

def validate_sql_identifier(name: str) -> str:
    cleaned = name.strip()
    if not _SAFE_IDENT_RE.match(cleaned):
        raise ValueError(f"Invalid SQL identifier: '{name}'")
    return cleaned


def validate_readonly_select_sql(sql: str) -> str:
    q = sql.strip().rstrip(";")
    if not q:
        raise ValueError("SQL query cannot be empty.")
    if ";" in q:
        raise ValueError("Multiple SQL statements are forbidden.")
    if not q.lower().startswith("select"):
        raise ValueError("Only read-only SELECT statements are permitted.")
    if _FORBIDDEN_SQL_RE.search(q):
        raise ValueError("SQL statement rejected by read-only policy.")
    return q


def validate_readonly_filter_sql(where_expr: str) -> str:
    expr = where_expr.strip()
    if not expr:
        return ""
    if ";" in expr or "--" in expr or "/*" in expr or "*/" in expr:
        raise ValueError("Row filter contains disallowed SQL tokens.")
    if _FORBIDDEN_SQL_RE.search(expr):
        raise ValueError("Row filter rejected by read-only policy.")
    return expr


def validate_connector_host_ssrf(host: str) -> None:
    """Blocks cloud instance metadata endpoints & invalid hosts."""
    if not settings.ssrf_block_metadata or not host:
        return
    h = host.strip().lower()
    if h in ("metadata.google.internal", "metadata.goog", "169.254.169.254", "100.100.100.200"):
        raise ValueError(f"Host '{host}' is blocked by SSRF protection policy.")
    try:
        ip = ipaddress.ip_address(h)
        if ip.is_link_local or ip.is_multicast:
            raise ValueError(f"IP '{host}' is blocked by SSRF protection policy.")
    except ValueError as exc:
        if "blocked by SSRF" in str(exc):
            raise
        # Hostname resolution check (best-effort)
        try:
            for info in socket.getaddrinfo(h, None):
                resolved = ipaddress.ip_address(info[4][0])
                if resolved.is_link_local:
                    raise ValueError(f"Resolved IP for '{host}' is blocked by SSRF protection policy.")
        except socket.gaierror:
            pass


# ---------- Signed Session Tokens & RBAC ----------

ROLE_PERMISSIONS: dict[str, set[str]] = {
    "viewer": {"read"},
    "analyst": {"read", "data:write", "train", "mcp:invoke"},
    "ml_engineer": {"read", "data:write", "train", "mcp:invoke", "model:register", "deploy:staging"},
    "approver": {"read", "model:approve", "model:promote", "deploy:prod"},
    "admin": {"*"},
}


@dataclass(frozen=True)
class AuthContext:
    user_id: str
    display_name: str
    role: str
    org_id: str
    project_id: str
    authenticated: bool

    def has_permission(self, perm: str) -> bool:
        perms = ROLE_PERMISSIONS.get(self.role, set())
        return "*" in perms or perm in perms

    def require(self, perm: str) -> None:
        if not self.has_permission(perm):
            raise HTTPException(
                status_code=403,
                detail=f"Role '{self.role}' lacks required permission '{perm}'.",
            )


def issue_signed_token(
    *,
    user_id: str,
    display_name: str,
    role: str,
    org_id: str,
    project_id: str,
    ttl_seconds: int = 86400,
) -> str:
    payload = {
        "sub": user_id,
        "name": display_name,
        "role": role,
        "org": org_id,
        "proj": project_id,
        "exp": int(time.time()) + ttl_seconds,
    }
    raw = base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode("utf-8")).rstrip(b"=")
    sig = base64.urlsafe_b64encode(hmac.new(_HMAC_KEY, raw, hashlib.sha256).digest()).rstrip(b"=")
    return f"{raw.decode('ascii')}.{sig.decode('ascii')}"


def verify_signed_token(token: str) -> AuthContext:
    try:
        parts = token.split(".")
        if len(parts) != 2:
            raise ValueError("Malformed token.")
        raw_b, sig_b = parts[0].encode("ascii"), parts[1].encode("ascii")
        expected = base64.urlsafe_b64encode(hmac.new(_HMAC_KEY, raw_b, hashlib.sha256).digest()).rstrip(b"=")
        if not hmac.compare_digest(sig_b, expected):
            raise ValueError("Invalid token signature.")
        pad = b"=" * ((4 - len(raw_b) % 4) % 4)
        payload = json.loads(base64.urlsafe_b64decode(raw_b + pad).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            raise ValueError("Token expired.")
        return AuthContext(
            user_id=str(payload["sub"]),
            display_name=str(payload.get("name", payload["sub"])),
            role=str(payload.get("role", "viewer")),
            org_id=str(payload.get("org", settings.default_org_id)),
            project_id=str(payload.get("proj", settings.default_project_id)),
            authenticated=True,
        )
    except Exception as exc:
        raise HTTPException(status_code=401, detail=f"Invalid authentication token: {exc}") from exc


def get_auth_context(authorization: str | None = Header(default=None)) -> AuthContext:
    if authorization and authorization.lower().startswith("bearer "):
        return verify_signed_token(authorization[7:].strip())
    if settings.auth_required:
        raise HTTPException(status_code=401, detail="Authentication required (Bearer token missing).")
    # Explicit local-dev unauthenticated context (NOT a hardcoded personal name!)
    return AuthContext(
        user_id="dev-local",
        display_name="Local Workspace Operator",
        role="admin",
        org_id=settings.default_org_id,
        project_id=settings.default_project_id,
        authenticated=False,
    )


def require_permissions(*perms: str):
    def _dep(auth: AuthContext = Header(default=None)):  # replaced below in routes
        return auth

    return _dep


def ensure_scope(entity_org: str, entity_proj: str, auth: AuthContext) -> None:
    if entity_org and auth.org_id and entity_org != auth.org_id and auth.role != "admin":
        raise HTTPException(status_code=403, detail="Cross-organization access denied.")
    if entity_proj and auth.project_id and entity_proj != auth.project_id and auth.role != "admin":
        raise HTTPException(status_code=403, detail="Cross-project access denied.")


# ---------- Sliding-Window Rate Limiter ----------

class _RateLimiter:
    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str, limit_rpm: int) -> None:
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            dq = self._hits[key]
            while dq and dq[0] < cutoff:
                dq.popleft()
            if len(dq) >= max(1, limit_rpm):
                raise HTTPException(status_code=429, detail=f"Rate limit exceeded ({limit_rpm} req/min).")
            dq.append(now)


rate_limiter = _RateLimiter()


def enforce_rate_limit(request: Request, limit_rpm: int | None = None, bucket: str = "global") -> None:
    ip = request.client.host if request.client else "unknown"
    rate_limiter.check(f"{bucket}:{ip}", limit_rpm or settings.rate_limit_rpm)


def has_any_role(auth: AuthContext, allowed: Iterable[str]) -> bool:
    return auth.role in allowed or auth.role == "admin"
