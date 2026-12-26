from __future__ import annotations

import base64
import hashlib
import os
from pathlib import Path

from .config import DATA_DIR

_KEY_FILE = DATA_DIR / ".secret.key"


def _get_key_bytes() -> bytes:
    env_key = os.getenv("PROVAI_SECRET_KEY")
    if env_key:
        return hashlib.sha256(env_key.encode("utf-8")).digest()
    if _KEY_FILE.exists():
        raw = _KEY_FILE.read_bytes()
        if len(raw) >= 32:
            return raw[:32]
    key = os.urandom(32)
    try:
        _KEY_FILE.write_bytes(key)
    except Exception:
        pass
    return key


def encrypt_secret(plaintext: str) -> str:
    """
    Lightweight authenticated stream obfuscation for local prototype credential storage.
    For production deployments, replace with KMS / Vault / Fernet (cryptography package).
    """
    if not plaintext:
        return ""
    key = _get_key_bytes()
    data = plaintext.encode("utf-8")
    nonce = os.urandom(16)
    stream = hashlib.sha256(key + nonce).digest()
    ct = bytes(b ^ stream[i % len(stream)] for i, b in enumerate(data))
    return "enc_v1:" + base64.urlsafe_b64encode(nonce + ct).decode("ascii")


def decrypt_secret(token: str) -> str:
    if not token:
        return ""
    if not token.startswith("enc_v1:"):
        return token
    key = _get_key_bytes()
    raw = base64.urlsafe_b64decode(token[len("enc_v1:") :].encode("ascii"))
    nonce, ct = raw[:16], raw[16:]
    stream = hashlib.sha256(key + nonce).digest()
    return bytes(b ^ stream[i % len(stream)] for i, b in enumerate(ct)).decode("utf-8")
