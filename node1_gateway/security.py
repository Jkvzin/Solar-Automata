"""
LuminaPV Security, Encryption & RBAC Support Module (Node 1 Gateway)
====================================================================
Implements Issue #32 core security primitives:
- Authenticated encryption at rest (AES-256-GCM via cryptography.AESGCM) for OAuth tokens,
  session secrets, and sensitive Redis/S3 payloads
- Production secret enforcement (rejects insecure default JWT/encryption secrets)
- Security headers & Correlation-ID propagation middleware (HSTS, CSP, X-Frame-Options, nosniff)
- Restricted CORS origin parsing via ALLOWED_ORIGINS
- Internal service-to-service authentication token (X-Internal-Service-Token)
- Standard SSE-S3 AES256 server-side encryption helper parameters
"""

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
from typing import Any, Dict, Iterable, List, Optional
from urllib.parse import urlsplit, urlunsplit
import uuid

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

# -----------------------------------------------------------------------------
# Environment & Secret Defaults
# -----------------------------------------------------------------------------
LUMINAPV_ENV = os.getenv("LUMINAPV_ENV", "development").strip().lower()
INSECURE_DEFAULT_JWT_SECRET = "luminapv-industrial-secret-key-2026-hs256-solar-automata"
INSECURE_DEFAULT_DATA_KEY = "luminapv-dev-data-encryption-key-2026-change-in-prod"
INSECURE_DEFAULT_INTERNAL_TOKEN = "luminapv-dev-internal-service-token-2026-change-in-prod"
INSECURE_DEFAULT_OPERATOR_PASSWORD = "LuminaPV@2026"

DATA_ENCRYPTION_KEY = os.getenv("DATA_ENCRYPTION_KEY", INSECURE_DEFAULT_DATA_KEY)
INTERNAL_SERVICE_TOKEN = os.getenv("INTERNAL_SERVICE_TOKEN", "").strip()
LUMINAPV_HTTPS_ENABLED = os.getenv("LUMINAPV_HTTPS_ENABLED", "false").lower() in ("true", "1", "yes")

SENSITIVE_USER_FIELDS = ("oauth_access_token", "oauth_refresh_token", "session_secret")
SSE_S3_ENCRYPTION_PARAMS: Dict[str, str] = {"ServerSideEncryption": "AES256"}


def mask_url_credentials(url: str) -> str:
    """Masks embedded username/password credentials in connection URLs (e.g. REDIS_URL)."""
    if not url:
        return ""
    try:
        parts = urlsplit(url)
        if not parts.username and not parts.password:
            return url
        host_port = parts.hostname or ""
        if ":" in host_port and not host_port.startswith("["):
            host_port = f"[{host_port}]"
        if parts.port is not None:
            host_port = f"{host_port}:{parts.port}"
        user_part = "***" if parts.username else ""
        pass_part = ":***" if parts.password is not None else ""
        netloc = f"{user_part}{pass_part}@{host_port}" if host_port else f"{user_part}{pass_part}"
        return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))
    except Exception:
        return "<masked-url>"


def validate_security_configuration(
    env: Optional[str] = None,
    jwt_secret: Optional[str] = None,
    data_key: Optional[str] = None,
    internal_token: Optional[str] = None,
    default_operator_password: Optional[str] = None,
    seed_default_operator: Optional[bool] = None,
) -> None:
    """
    Fails fast when running in production with insecure default or weak secrets.
    """
    active_env = (env if env is not None else os.getenv("LUMINAPV_ENV", LUMINAPV_ENV)).strip().lower()
    if active_env not in ("production", "prod"):
        return

    active_jwt = (
        jwt_secret
        if jwt_secret is not None
        else os.getenv("JWT_SECRET_KEY", INSECURE_DEFAULT_JWT_SECRET)
    )
    active_data_key = (
        data_key
        if data_key is not None
        else os.getenv("DATA_ENCRYPTION_KEY", INSECURE_DEFAULT_DATA_KEY)
    )
    active_internal = (
        internal_token
        if internal_token is not None
        else os.getenv("INTERNAL_SERVICE_TOKEN", "")
    ).strip()

    if not active_jwt or active_jwt == INSECURE_DEFAULT_JWT_SECRET or len(active_jwt) < 32:
        raise RuntimeError(
            "Security violation: JWT_SECRET_KEY must be explicitly configured with >= 32 characters "
            "when LUMINAPV_ENV=production."
        )

    if not active_data_key or active_data_key == INSECURE_DEFAULT_DATA_KEY or len(active_data_key) < 32:
        raise RuntimeError(
            "Security violation: DATA_ENCRYPTION_KEY must be explicitly configured with >= 32 characters "
            "when LUMINAPV_ENV=production."
        )

    if (
        not active_internal
        or active_internal == INSECURE_DEFAULT_INTERNAL_TOKEN
        or len(active_internal) < 32
    ):
        raise RuntimeError(
            "Security violation: INTERNAL_SERVICE_TOKEN must be explicitly configured with >= 32 characters "
            "when LUMINAPV_ENV=production."
        )

    raw_op_pwd = (
        default_operator_password
        if default_operator_password is not None
        else os.getenv("DEFAULT_OPERATOR_PASSWORD")
    )
    want_seed = (
        seed_default_operator
        if seed_default_operator is not None
        else (os.getenv("SEED_DEFAULT_OPERATOR", "false").strip().lower() in ("true", "1", "yes"))
    )
    if raw_op_pwd is not None or want_seed:
        pwd_val = (raw_op_pwd or "").strip()
        if not pwd_val or pwd_val == INSECURE_DEFAULT_OPERATOR_PASSWORD or len(pwd_val) < 12:
            raise RuntimeError(
                "Security violation: DEFAULT_OPERATOR_PASSWORD must be explicitly configured with >= 12 characters "
                "and differ from the development default when LUMINAPV_ENV=production."
            )


def _derive_aes256_key(raw_secret: str) -> bytes:
    """Derives a deterministic 256-bit AES key from any secret string via SHA-256."""
    return hashlib.sha256(raw_secret.encode("utf-8")).digest()


class DataEncryptor:
    """
    AES-256-GCM authenticated encryption helper for sensitive tokens and payloads at rest.
    Format: 'enc:v1:<urlsafe_b64(nonce_12B || ciphertext_and_tag)>'
    """

    PREFIX = "enc:v1:"

    def __init__(self, secret_key: Optional[str] = None) -> None:
        raw = secret_key if secret_key is not None else os.getenv("DATA_ENCRYPTION_KEY", DATA_ENCRYPTION_KEY)
        self._key = _derive_aes256_key(raw or INSECURE_DEFAULT_DATA_KEY)
        self._aesgcm = AESGCM(self._key)

    @classmethod
    def is_encrypted(cls, value: Optional[str]) -> bool:
        return isinstance(value, str) and value.startswith(cls.PREFIX)

    def encrypt_text(self, plaintext: str) -> str:
        if plaintext is None:
            raise ValueError("Cannot encrypt None.")
        if self.is_encrypted(plaintext):
            return plaintext
        nonce = secrets.token_bytes(12)
        ciphertext = self._aesgcm.encrypt(nonce, plaintext.encode("utf-8"), None)
        encoded = base64.urlsafe_b64encode(nonce + ciphertext).decode("ascii")
        return f"{self.PREFIX}{encoded}"

    def decrypt_text(self, token: str, allow_plaintext: bool = False) -> str:
        if not isinstance(token, str):
            raise ValueError("Encrypted token must be a string.")
        if not self.is_encrypted(token):
            if allow_plaintext:
                return token
            raise ValueError("Invalid ciphertext prefix; expected 'enc:v1:'.")
        b64_payload = token[len(self.PREFIX):]
        raw = base64.urlsafe_b64decode(b64_payload.encode("ascii"))
        if len(raw) < 28:  # 12B nonce + 16B GCM tag minimum
            raise ValueError("Corrupted encrypted payload.")
        nonce, ciphertext = raw[:12], raw[12:]
        plaintext_bytes = self._aesgcm.decrypt(nonce, ciphertext, None)
        return plaintext_bytes.decode("utf-8")

    def encrypt_json(self, payload: Dict[str, Any]) -> str:
        serialized = json.dumps(payload, separators=(",", ":"), sort_keys=True)
        return self.encrypt_text(serialized)

    def decrypt_json(self, token: str) -> Dict[str, Any]:
        plaintext = self.decrypt_text(token, allow_plaintext=False)
        data = json.loads(plaintext)
        if not isinstance(data, dict):
            raise ValueError("Decrypted JSON payload is not an object.")
        return data

    def encrypt_fields(self, record: Dict[str, Any], fields: Iterable[str] = SENSITIVE_USER_FIELDS) -> Dict[str, Any]:
        out = dict(record)
        for field in fields:
            val = out.get(field)
            if isinstance(val, str) and val != "" and not self.is_encrypted(val):
                out[field] = self.encrypt_text(val)
        return out

    def decrypt_fields(self, record: Dict[str, Any], fields: Iterable[str] = SENSITIVE_USER_FIELDS) -> Dict[str, Any]:
        out = dict(record)
        for field in fields:
            val = out.get(field)
            if isinstance(val, str) and self.is_encrypted(val):
                out[field] = self.decrypt_text(val, allow_plaintext=False)
        return out


data_encryptor = DataEncryptor()


def get_allowed_origins() -> List[str]:
    """
    Parses ALLOWED_ORIGINS from environment.
    Defaults to local dev/HTTPS origins; strips wildcard '*' in production.
    """
    raw = os.getenv("ALLOWED_ORIGINS", "").strip()
    env = os.getenv("LUMINAPV_ENV", LUMINAPV_ENV).strip().lower()
    if not raw:
        return [
            "https://localhost",
            "https://127.0.0.1",
            "https://gateway.luminapv.local",
            "http://localhost:8080",
            "http://127.0.0.1:8080",
            "http://localhost:3000",
        ]
    origins = [o.strip().rstrip("/") for o in raw.split(",") if o.strip()]
    if env in ("production", "prod"):
        origins = [o for o in origins if o != "*"]
    return origins or ["https://localhost"]


def is_https_request(request: Optional[Request] = None) -> bool:
    """Determines whether the current request or deployment operates over HTTPS."""
    if os.getenv("LUMINAPV_HTTPS_ENABLED", "").lower() in ("true", "1", "yes"):
        return True
    if request is None:
        return False
    forwarded_proto = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
    if forwarded_proto == "https":
        return True
    cf_proto = (request.headers.get("cloudfront-forwarded-proto") or "").split(",")[0].strip().lower()
    if cf_proto == "https":
        return True
    return str(request.url.scheme).lower() == "https"


def verify_internal_service_token(
    provided_token: Optional[str],
    expected_token: Optional[str] = None,
) -> bool:
    """
    Constant-time validation of internal Gateway <-> Worker authentication header.
    Returns True if INTERNAL_SERVICE_TOKEN is unconfigured (optional dev mode) or matches.
    """
    expected = (expected_token if expected_token is not None else os.getenv("INTERNAL_SERVICE_TOKEN", "")).strip()
    if not expected:
        return True
    if not provided_token:
        return False
    return hmac.compare_digest(provided_token.strip(), expected)


def get_internal_service_headers() -> Dict[str, str]:
    """Returns X-Internal-Service-Token header dict when configured."""
    token = os.getenv("INTERNAL_SERVICE_TOKEN", INTERNAL_SERVICE_TOKEN).strip()
    if token:
        return {"X-Internal-Service-Token": token}
    return {}


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """
    Injects HTTP security headers (HSTS, nosniff, X-Frame-Options, Referrer-Policy, CSP)
    and propagates X-Correlation-ID on every gateway response.
    """

    CSP_POLICY = (
        "default-src 'self'; "
        "img-src 'self' data: blob: https://*.amazonaws.com https://lh3.googleusercontent.com https://avatars.githubusercontent.com; "
        "script-src 'self' 'unsafe-inline'; "
        "style-src 'self' 'unsafe-inline'; "
        "connect-src 'self' https://localhost https://gateway.luminapv.local http://localhost:8080; "
        "frame-ancestors 'none'; "
        "base-uri 'self'"
    )
    _CORRELATION_ID_RE = re.compile(r"^[a-zA-Z0-9._:-]{1,64}$")

    @classmethod
    def _sanitize_correlation_id(cls, raw: Optional[str]) -> Optional[str]:
        if not raw or not isinstance(raw, str):
            return None
        candidate = raw.strip()
        if not cls._CORRELATION_ID_RE.match(candidate):
            return None
        return candidate

    async def dispatch(self, request: Request, call_next) -> Response:
        correlation_id = (
            getattr(request.state, "correlation_id", None)
            or self._sanitize_correlation_id(request.headers.get("X-Correlation-ID"))
            or f"corr-{uuid.uuid4().hex[:12]}"
        )
        request.state.correlation_id = correlation_id

        response = await call_next(request)
        response.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault("Content-Security-Policy", self.CSP_POLICY)
        response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        response.headers.setdefault("X-Correlation-ID", correlation_id)
        return response
