"""
LuminaPV Authentication & Identity Module (Node 1 Gateway)
==========================================================
Implements:
- Cryptographic password hashing (PBKDF2-HMAC-SHA256, 260,000 iterations, constant-time verification)
- Stateless RFC 7519 JWT (HS256) generation, signature verification, and Redis-backed JTI revocation blacklist
- Granular Role-Based Access Control (RBAC) & Scopes matrix (require_roles, require_scopes)
- AES-256-GCM at-rest encryption for OAuth/session secrets & SSE-S3 encryption
- Hexagonal Architecture (Ports & Adapters / Repository Pattern) for User Persistence:
  - UserRepository (Abstract Port)
  - InMemoryUserRepository (Local/Test Mock Adapter with pre-seeded operator account)
  - S3UserRepository (Amazon S3 Adapter with automatic fallback)
- FastAPI Router exposing /api/auth/* and /api/v1/auth/* endpoints
"""

from abc import ABC, abstractmethod
import asyncio
import base64
from datetime import datetime, timezone
import hashlib
import hmac
import ipaddress
import json
import logging
import os
import re
import secrets
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from urllib.parse import urlencode, urlparse
import uuid

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response, status
from fastapi.responses import RedirectResponse
import httpx
from pydantic import BaseModel, Field
import redis.asyncio as aioredis

try:
    from node1_gateway.security import (
        INSECURE_DEFAULT_DATA_KEY,
        INSECURE_DEFAULT_JWT_SECRET,
        INSECURE_DEFAULT_OPERATOR_PASSWORD,
        SENSITIVE_USER_FIELDS,
        SSE_S3_ENCRYPTION_PARAMS,
        data_encryptor,
        is_https_request,
        validate_security_configuration,
    )
except ImportError:
    from security import (
        INSECURE_DEFAULT_DATA_KEY,
        INSECURE_DEFAULT_JWT_SECRET,
        INSECURE_DEFAULT_OPERATOR_PASSWORD,
        SENSITIVE_USER_FIELDS,
        SSE_S3_ENCRYPTION_PARAMS,
        data_encryptor,
        is_https_request,
        validate_security_configuration,
    )

if __name__ == "node1_gateway.auth" and "auth" not in sys.modules:
    sys.modules["auth"] = sys.modules[__name__]
elif __name__ == "auth" and "node1_gateway.auth" not in sys.modules:
    sys.modules["node1_gateway.auth"] = sys.modules[__name__]

logger = logging.getLogger("node1_gateway.auth")

# -----------------------------------------------------------------------------
# Security, RBAC & Storage Configuration
# -----------------------------------------------------------------------------
JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", INSECURE_DEFAULT_JWT_SECRET)
JWT_ALGORITHM = "HS256"
JWT_EXPIRATION_SECONDS = int(os.getenv("JWT_EXPIRATION_SECONDS", "28800"))  # 8h operational shift
PBKDF2_ITERATIONS = int(os.getenv("PBKDF2_ITERATIONS", "260000"))
DATA_ENCRYPTION_KEY = os.getenv("DATA_ENCRYPTION_KEY", INSECURE_DEFAULT_DATA_KEY)

validate_security_configuration(
    env=os.getenv("LUMINAPV_ENV", "development"),
    jwt_secret=JWT_SECRET_KEY,
    data_key=os.getenv("DATA_ENCRYPTION_KEY"),
    internal_token=os.getenv("INTERNAL_SERVICE_TOKEN"),
    default_operator_password=os.getenv("DEFAULT_OPERATOR_PASSWORD"),
)


def _is_production_env() -> bool:
    return os.getenv("LUMINAPV_ENV", "development").strip().lower() in ("production", "prod")


# In production, SEED_DEFAULT_OPERATOR=true seeds the initial operator only for AUTH_STORAGE_BACKEND=memory;
# when AUTH_STORAGE_BACKEND=s3 in production, NoSuchKey never falls back to memory, so provision initial
# admin accounts directly under the S3 `auth/users/` prefix.
def _should_seed_default_operator() -> bool:
    if not _is_production_env():
        return True
    want_seed = os.getenv("SEED_DEFAULT_OPERATOR", "false").strip().lower() in ("true", "1", "yes")
    explicit_pwd = (os.getenv("DEFAULT_OPERATOR_PASSWORD") or "").strip()
    return bool(
        want_seed
        and explicit_pwd
        and explicit_pwd != INSECURE_DEFAULT_OPERATOR_PASSWORD
        and len(explicit_pwd) >= 12
    )

AUTH_STORAGE_BACKEND = os.getenv("AUTH_STORAGE_BACKEND", "memory").lower()  # "memory" | "s3"
AUTH_S3_BUCKET = (
    (os.getenv("AUTH_S3_BUCKET") or "").strip()
    or (os.getenv("AWS_S3_BUCKET") or "").strip()
    or "dataset-paineis-solares-joaoguilherme-joaovictor-gustavo-2026"
)
AUTH_S3_PREFIX = os.getenv("AUTH_S3_PREFIX", "auth").strip("/")
AWS_REGION = os.getenv("AWS_DEFAULT_REGION", os.getenv("AWS_REGION", "us-east-2"))
REDIS_URL = os.getenv("REDIS_URL", "redis://state.luminapv.local:6379/0")
AUTH_ENFORCE_PROTECTED_ROUTES = os.getenv("AUTH_ENFORCE_PROTECTED_ROUTES", "false").lower() in ("true", "1", "yes")

OAUTH_MOCK_ENABLED = os.getenv("OAUTH_MOCK_ENABLED", "false").lower() in ("true", "1", "yes")
OAUTH_REDIRECT_BASE_URL = os.getenv("OAUTH_REDIRECT_BASE_URL", "http://localhost:8080").rstrip("/")
OAUTH_ALLOWED_REDIRECT_BASES = os.getenv("OAUTH_ALLOWED_REDIRECT_BASES", "").strip()
OAUTH_STATE_TTL_SECONDS = int(os.getenv("OAUTH_STATE_TTL_SECONDS", "300"))
GITHUB_CLIENT_ID = os.getenv("GITHUB_CLIENT_ID", "").strip()
GITHUB_CLIENT_SECRET = os.getenv("GITHUB_CLIENT_SECRET", "").strip()
GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID", "").strip()
GOOGLE_CLIENT_SECRET = os.getenv("GOOGLE_CLIENT_SECRET", "").strip()
_OAUTH_PLACEHOLDER_CLIENT_IDS = frozenset({
    "luminapv-github-dev-client",
    "luminapv-google-dev-client",
    "your-google-client-id",
    "your-github-client-id",
    "changeme",
})

DEFAULT_OPERATOR_EMAIL = (os.getenv("DEFAULT_OPERATOR_EMAIL") or "").strip() or "operador@luminapv.local"
DEFAULT_OPERATOR_PASSWORD = (os.getenv("DEFAULT_OPERATOR_PASSWORD") or "").strip() or "LuminaPV@2026"
DEFAULT_OPERATOR_NAME = (os.getenv("DEFAULT_OPERATOR_NAME") or "").strip() or "Operador Chefe LuminaPV"
DEFAULT_ENGINEER_EMAILS = "joaovictorbc1457wpp@gmail.com"

EMAIL_REGEX = re.compile(r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$")
ALLOWED_ROLES = {"user", "operator", "engineer", "auditor", "admin", "viewer"}
PRIVILEGED_ROLES = {"admin", "auditor", "engineer"}
ALLOW_SELF_ASSIGN_ROLES = os.getenv("ALLOW_SELF_ASSIGN_ROLES", "false").lower() in ("true", "1", "yes")

REVOKED_JTI_KEY_PREFIX = "luminapv:auth:revoked"
OAUTH_TOKEN_KEY_PREFIX = "luminapv:auth:oauth"

# Granular RBAC Roles -> Scopes Matrix (Issue #32)
ROLE_SCOPES: Dict[str, Set[str]] = {
    "viewer": {
        "batches:read",
        "history:read",
    },
    "user": {
        "batches:read",
        "batches:write",
        "history:read",
        "history:write",
    },
    "operator": {
        "batches:read",
        "batches:write",
        "history:read",
        "history:write",
    },
    "engineer": {
        "batches:read",
        "batches:write",
        "history:read",
        "history:write",
        "telemetry:read",
        "ai:curate",
    },
    "auditor": {
        "batches:read",
        "batches:read_all",
        "history:read",
        "history:read_all",
        "telemetry:read",
        "ai:curate",
    },
    "admin": {
        "batches:read",
        "batches:read_all",
        "batches:write",
        "history:read",
        "history:read_all",
        "history:write",
        "telemetry:read",
        "ai:curate",
        "cluster:admin",
        "dlq:admin",
        "users:read",
        "users:admin",
    },
}


def get_role_scopes(role: Optional[str]) -> Set[str]:
    """Resolves the canonical set of RBAC scopes granted to a given role."""
    norm = (role or "operator").strip().lower()
    return set(ROLE_SCOPES.get(norm, ROLE_SCOPES["operator"]))


def _get_configured_engineer_emails() -> Set[str]:
    """Returns normalized emails configured to automatically hold the 'engineer' role."""
    raw = os.getenv("AUTH_ENGINEER_EMAILS")
    if raw is None:
        raw = DEFAULT_ENGINEER_EMAILS
    return {item.strip().lower() for item in raw.split(",") if item.strip()}


def _resolve_role_for_email(email: Optional[str], current_role: Optional[str]) -> str:
    """Upgrades configured engineer emails to 'engineer' without downgrading 'admin' accounts."""
    role_norm = (current_role or "operator").strip().lower()
    if role_norm not in ALLOWED_ROLES:
        role_norm = "operator"
    email_norm = (email or "").strip().lower()
    if email_norm and role_norm != "admin" and email_norm in _get_configured_engineer_emails():
        return "engineer"
    return role_norm


# -----------------------------------------------------------------------------
# Domain Models & Data Transfer Objects (DTOs)
# -----------------------------------------------------------------------------
class UserRecord(BaseModel):
    """Canonical internal user entity persisted in the repository (S3 / Memory)."""
    user_id: str = Field(..., description="Unique immutable UUIDv4 identifier (e.g. usr-...).")
    email: str = Field(..., description="Normalized lowercase email address.")
    name: str = Field(..., description="Full name of the user.")
    password_hash: str = Field(default="", description="PBKDF2-HMAC-SHA256 encoded password hash.")
    role: str = Field(default="operator", description="Access role.")
    auth_provider: str = Field(default="local", description="Identity provider ('local', 'github', 'google').")
    oauth_sub: Optional[str] = Field(default=None, description="External OAuth subject identifier.")
    avatar_url: Optional[str] = Field(default=None, description="User avatar URL from OAuth provider.")
    encrypted_oauth_tokens: Optional[str] = Field(default=None, description="Fernet/AES encrypted OAuth tokens JSON.")
    is_active: bool = Field(default=True, description="Whether the account is active.")
    created_at: str = Field(..., description="ISO 8601 UTC creation timestamp.")
    updated_at: str = Field(..., description="ISO 8601 UTC last update timestamp.")
    last_login_at: Optional[str] = Field(default=None, description="ISO 8601 UTC last login timestamp.")
    oauth_provider: Optional[str] = Field(default=None, description="Optional OAuth provider name.")
    oauth_access_token: Optional[str] = Field(default=None, description="Optional OAuth access token (encrypted at rest).")
    oauth_refresh_token: Optional[str] = Field(default=None, description="Optional OAuth refresh token (encrypted at rest).")
    session_secret: Optional[str] = Field(default=None, description="Optional session secret (encrypted at rest).")


class UserPublicDTO(BaseModel):
    """Sanitized public user representation returned to the frontend (never exposes password_hash or encrypted tokens)."""
    user_id: str
    email: str
    name: str
    role: str
    scopes: List[str] = Field(default_factory=list)
    auth_provider: str = "local"
    oauth_sub: Optional[str] = None
    avatar_url: Optional[str] = None
    is_active: bool
    created_at: str
    last_login_at: Optional[str] = None
    storage_backend: str = "memory"


class RegisterRequest(BaseModel):
    """Payload contract for POST /api/auth/register."""
    name: str = Field(..., min_length=2, max_length=120, description="Full user name")
    email: str = Field(..., min_length=5, max_length=180, description="Email address")
    password: str = Field(..., min_length=8, max_length=128, description="Password (min 8 characters)")
    password_confirm: Optional[str] = Field(default=None, max_length=128, description="Optional password confirmation")
    role: Optional[str] = Field(default="operator", description="Optional role")


class LoginRequest(BaseModel):
    """Payload contract for POST /api/auth/login."""
    email: str = Field(..., min_length=3, max_length=180)
    password: str = Field(..., min_length=1, max_length=128)


class AuthTokenResponse(BaseModel):
    """Standardized authentication response containing JWT access token and operator profile."""
    access_token: str
    token_type: str = "Bearer"
    expires_in: int
    expires_at: str
    user: UserPublicDTO


# -----------------------------------------------------------------------------
# Redis Distributed Auth Store Helpers (JTI Blacklist & Encrypted OAuth Store)
# -----------------------------------------------------------------------------
_AUTH_REDIS_CLIENT: Optional[aioredis.Redis] = None
_LOCAL_OAUTH_TOKEN_STORE: Dict[str, Any] = {}
_MAX_LOCAL_OAUTH_TOKENS = int(os.getenv("MAX_LOCAL_OAUTH_TOKENS", "500"))
_REVOKED_TOKENS: Dict[str, int] = {}


def _prune_local_oauth_token_store() -> None:
    now_ts = time.time()
    expired = [
        k for k, v in _LOCAL_OAUTH_TOKEN_STORE.items()
        if isinstance(v, tuple) and len(v) == 2 and float(v[1]) <= now_ts
    ]
    for k in expired:
        _LOCAL_OAUTH_TOKEN_STORE.pop(k, None)
    max_items = max(1, _MAX_LOCAL_OAUTH_TOKENS)
    if len(_LOCAL_OAUTH_TOKEN_STORE) > max_items:
        overflow = len(_LOCAL_OAUTH_TOKEN_STORE) - max_items
        for k in list(_LOCAL_OAUTH_TOKEN_STORE.keys())[:overflow]:
            _LOCAL_OAUTH_TOKEN_STORE.pop(k, None)


def set_auth_redis_client(client: Optional[aioredis.Redis]) -> None:
    global _AUTH_REDIS_CLIENT
    _AUTH_REDIS_CLIENT = client


async def _get_auth_redis_client() -> Optional[aioredis.Redis]:
    global _AUTH_REDIS_CLIENT
    if _AUTH_REDIS_CLIENT is None:
        try:
            _AUTH_REDIS_CLIENT = aioredis.from_url(
                REDIS_URL,
                decode_responses=True,
                socket_connect_timeout=0.5,
                socket_timeout=0.5,
            )
        except Exception:
            _AUTH_REDIS_CLIENT = None
    return _AUTH_REDIS_CLIENT


async def store_encrypted_oauth_tokens(
    user_id: str,
    access_token: str,
    refresh_token: Optional[str] = None,
    provider: str = "oauth",
    ttl_seconds: int = 28800,
    redis_client: Optional[aioredis.Redis] = None,
) -> str:
    """
    Encrypts OAuth access/refresh tokens with AES-256-GCM before persisting
    in Redis ('luminapv:auth:oauth:{user_id}') and local fallback.
    """
    payload = {
        "user_id": user_id,
        "provider": provider,
        "access_token": access_token,
        "refresh_token": refresh_token or "",
        "stored_at": datetime.now(timezone.utc).isoformat(),
    }
    encrypted = data_encryptor.encrypt_json(payload)
    ttl_eff = max(60, int(ttl_seconds))
    _prune_local_oauth_token_store()
    _LOCAL_OAUTH_TOKEN_STORE.pop(user_id, None)
    _LOCAL_OAUTH_TOKEN_STORE[user_id] = (encrypted, time.time() + ttl_eff)

    client = redis_client if redis_client is not None else await _get_auth_redis_client()
    if client is not None:
        try:
            await client.set(f"{OAUTH_TOKEN_KEY_PREFIX}:{user_id}", encrypted, ex=ttl_eff)
        except Exception as exc:
            logger.debug(f"Redis encrypted OAuth token store fallback for '{user_id}': {exc}")
    return encrypted


async def load_encrypted_oauth_tokens(
    user_id: str,
    redis_client: Optional[aioredis.Redis] = None,
) -> Optional[Dict[str, Any]]:
    """Loads and decrypts stored OAuth tokens from Redis or local fallback."""
    encrypted: Optional[str] = None
    client = redis_client if redis_client is not None else await _get_auth_redis_client()
    if client is not None:
        try:
            raw = await client.get(f"{OAUTH_TOKEN_KEY_PREFIX}:{user_id}")
            if raw:
                encrypted = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
        except Exception:
            encrypted = None

    if not encrypted:
        _prune_local_oauth_token_store()
        local_entry = _LOCAL_OAUTH_TOKEN_STORE.get(user_id)
        if isinstance(local_entry, tuple) and len(local_entry) == 2:
            val, exp_ts = local_entry
            if float(exp_ts) > time.time():
                encrypted = val
            else:
                _LOCAL_OAUTH_TOKEN_STORE.pop(user_id, None)
        elif isinstance(local_entry, str):
            encrypted = local_entry
    if not encrypted:
        return None
    return data_encryptor.decrypt_json(encrypted)


# -----------------------------------------------------------------------------
# Cryptographic Utilities: Password Hashing & JWT (HS256)
# -----------------------------------------------------------------------------
def hash_password(plain_password: str, salt: Optional[str] = None) -> str:
    """
    Hashes a plaintext password using PBKDF2-HMAC-SHA256 with a 128-bit cryptographic salt.
    Output format: pbkdf2_sha256$<iterations>$<salt_hex>$<digest_hex>
    """
    if not plain_password:
        raise ValueError("Password cannot be empty.")
    salt_hex = salt or secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        plain_password.encode("utf-8"),
        salt_hex.encode("utf-8"),
        PBKDF2_ITERATIONS
    )
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt_hex}${dk.hex()}"


def verify_password(plain_password: str, stored_hash: str) -> bool:
    """
    Verifies a plaintext password against a stored PBKDF2-HMAC-SHA256 hash in constant time.
    """
    if not plain_password or not stored_hash:
        return False
    try:
        parts = stored_hash.split("$")
        if len(parts) != 4 or parts[0] != "pbkdf2_sha256":
            return False
        iterations = int(parts[1])
        salt_hex = parts[2]
        expected_hex = parts[3]
        dk = hashlib.pbkdf2_hmac(
            "sha256",
            plain_password.encode("utf-8"),
            salt_hex.encode("utf-8"),
            iterations
        )
        return hmac.compare_digest(dk.hex(), expected_hex)
    except Exception:
        return False


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    rem = len(segment) % 4
    if rem > 0:
        segment += "=" * (4 - rem)
    return base64.urlsafe_b64decode(segment.encode("ascii"))


def _get_aes256_key() -> bytes:
    raw_secret = os.getenv("DATA_ENCRYPTION_KEY") or DATA_ENCRYPTION_KEY or INSECURE_DEFAULT_DATA_KEY
    return hashlib.sha256(raw_secret.encode("utf-8")).digest()


def _get_fernet_cipher() -> Fernet:
    return Fernet(base64.urlsafe_b64encode(_get_aes256_key()))


def _sanitize_avatar_url(avatar_url: Optional[str]) -> Optional[str]:
    if not avatar_url or not isinstance(avatar_url, str):
        return None
    cleaned = avatar_url.strip()
    if len(cleaned) > 512 or any(ch in cleaned for ch in ("\r", "\n", '"', "'", "<", ">")):
        return None
    if not (cleaned.startswith("https://") or cleaned.startswith("http://")):
        return None
    return cleaned


def _set_auth_cookie(
    response: Response,
    token: str,
    expires_in: int,
    request: Optional[Request] = None,
) -> None:
    response.set_cookie(
        key="luminapv_token",
        value=token,
        httponly=True,
        secure=is_https_request(request),
        max_age=expires_in,
        samesite="lax",
        path="/",
    )


def encrypt_sensitive_data(plaintext: str) -> str:
    """Encrypts sensitive tokens/secrets at rest using authenticated AES-256-GCM."""
    if not plaintext:
        return ""
    if plaintext.startswith("enc:v1:"):
        return plaintext
    nonce = secrets.token_bytes(12)
    ciphertext = AESGCM(_get_aes256_key()).encrypt(nonce, plaintext.encode("utf-8"), None)
    encoded = base64.urlsafe_b64encode(nonce + ciphertext).decode("ascii")
    return f"enc:v1:{encoded}"


def decrypt_sensitive_data(token_str: str) -> str:
    """Decrypts an encrypted sensitive payload produced by encrypt_sensitive_data (AES-256-GCM or legacy Fernet)."""
    if not token_str:
        return ""
    payload = token_str[len("enc:v1:"):] if token_str.startswith("enc:v1:") else token_str
    try:
        rem = len(payload) % 4
        padded = payload + ("=" * (4 - rem) if rem > 0 else "")
        raw_bytes = base64.urlsafe_b64decode(padded.encode("ascii"))
        if len(raw_bytes) > 28:
            nonce = raw_bytes[:12]
            ciphertext = raw_bytes[12:]
            return AESGCM(_get_aes256_key()).decrypt(nonce, ciphertext, None).decode("utf-8")
    except Exception:
        pass
    try:
        plain_bytes = _get_fernet_cipher().decrypt(payload.encode("ascii"))
        return plain_bytes.decode("utf-8")
    except (InvalidToken, Exception) as exc:
        raise ValueError("Encrypted sensitive payload failed integrity verification.") from exc
def create_access_token(user: UserRecord, expires_delta: int = JWT_EXPIRATION_SECONDS) -> Tuple[str, int, str, str]:
    """
    Generates an RFC 7519 HS256 JWT token for the authenticated user including RBAC scopes.
    Returns: (jwt_token, expires_in_seconds, expires_at_iso, jti)
    """
    now_ts = int(time.time())
    exp_ts = now_ts + expires_delta
    jti = str(uuid.uuid4())
    expires_at_iso = datetime.fromtimestamp(exp_ts, tz=timezone.utc).isoformat()
    scopes = sorted(get_role_scopes(user.role))

    header = {"alg": JWT_ALGORITHM, "typ": "JWT"}
    payload = {
        "sub": user.user_id,
        "email": user.email,
        "name": user.name,
        "role": user.role,
        "scopes": scopes,
        "iat": now_ts,
        "exp": exp_ts,
        "jti": jti,
        "iss": "luminapv-gateway"
    }

    header_b64 = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    signature = hmac.new(JWT_SECRET_KEY.encode("utf-8"), signing_input, hashlib.sha256).digest()
    token = f"{header_b64}.{payload_b64}.{_b64url_encode(signature)}"

    return token, expires_delta, expires_at_iso, jti


def revoke_token(jti: str, exp: int) -> None:
    """Adds a token JTI to the local revocation blacklist and prunes expired entries."""
    now_ts = int(time.time())
    expired = [k for k, v in _REVOKED_TOKENS.items() if v < now_ts]
    for k in expired:
        _REVOKED_TOKENS.pop(k, None)
    _REVOKED_TOKENS[jti] = exp


async def revoke_token_async(
    jti: str,
    exp: int,
    redis_client: Optional[aioredis.Redis] = None,
) -> None:
    """
    Adds a token JTI to the distributed Redis blacklist ('luminapv:auth:revoked:{jti}')
    with automatic TTL equal to remaining token lifetime, plus local fallback.
    """
    revoke_token(jti, exp)
    ttl = max(1, int(exp) - int(time.time()))
    client = redis_client if redis_client is not None else await _get_auth_redis_client()
    if client is not None:
        try:
            await client.set(f"{REVOKED_JTI_KEY_PREFIX}:{jti}", "1", ex=ttl)
        except Exception as exc:
            logger.debug(f"Redis JTI revocation fallback for '{jti}': {exc}")


async def is_token_revoked_async(
    jti: str,
    redis_client: Optional[aioredis.Redis] = None,
) -> bool:
    """Checks both local blacklist and distributed Redis blacklist for token revocation."""
    if not jti:
        return False
    if jti in _REVOKED_TOKENS:
        return True
    client = redis_client if redis_client is not None else await _get_auth_redis_client()
    if client is not None:
        try:
            exists = await client.exists(f"{REVOKED_JTI_KEY_PREFIX}:{jti}")
            return bool(exists)
        except Exception:
            pass
    return False


def _validate_jwt_structure_and_signature(token: str) -> Dict[str, Any]:
    if not token or token.count(".") != 2:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token de autenticação malformado ou ausente.",
            headers={"WWW-Authenticate": "Bearer"}
        )

    header_b64, payload_b64, sig_b64 = token.split(".")
    try:
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    except UnicodeEncodeError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token de autenticação malformado (caracteres não-ASCII).",
            headers={"WWW-Authenticate": "Bearer"}
        )
    expected_sig = hmac.new(JWT_SECRET_KEY.encode("utf-8"), signing_input, hashlib.sha256).digest()

    try:
        actual_sig = _b64url_decode(sig_b64)
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Assinatura do token inválida.",
            headers={"WWW-Authenticate": "Bearer"}
        )

    if not hmac.compare_digest(actual_sig, expected_sig):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Assinatura criptográfica do token inválida.",
            headers={"WWW-Authenticate": "Bearer"}
        )

    try:
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Payload JSON must be an object")
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Payload do token inválido.",
            headers={"WWW-Authenticate": "Bearer"}
        )

    now_ts = int(time.time())
    try:
        exp = int(payload.get("exp", 0))
    except (ValueError, TypeError):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Campo 'exp' do token inválido.",
            headers={"WWW-Authenticate": "Bearer"}
        )
    if exp <= now_ts:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Sessão expirada. Faça login novamente.",
            headers={"WWW-Authenticate": "Bearer"}
        )

    return payload


def decode_and_verify_token(token: str) -> Dict[str, Any]:
    """
    Synchronous JWT validation checking signature integrity, expiration, and local revocation.
    Raises HTTPException(401) if invalid, expired, or revoked.
    """
    payload = _validate_jwt_structure_and_signature(token)
    jti = payload.get("jti")
    if jti and jti in _REVOKED_TOKENS:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token revogado por logout.",
            headers={"WWW-Authenticate": "Bearer"}
        )
    return payload


async def decode_and_verify_token_async(
    token: str,
    redis_client: Optional[aioredis.Redis] = None,
) -> Dict[str, Any]:
    """
    Asynchronous JWT validation checking signature, expiration, and distributed Redis revocation.
    """
    payload = _validate_jwt_structure_and_signature(token)
    jti = payload.get("jti")
    if jti and await is_token_revoked_async(jti, redis_client=redis_client):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token revogado por logout.",
            headers={"WWW-Authenticate": "Bearer"}
        )
    return payload


# -----------------------------------------------------------------------------
# Ports & Adapters: User Repository Interface & Implementations
# -----------------------------------------------------------------------------
class UserRepository(ABC):
    """
    Abstract Port defining the persistence contract for User identity records.
    """

    @property
    @abstractmethod
    def backend_name(self) -> str:
        """Returns the identifier of the active storage backend ('memory' or 's3')."""

    @abstractmethod
    async def get_user_by_id(self, user_id: str) -> Optional[UserRecord]:
        """Retrieves a user record by its unique user_id, or None if not found."""

    @abstractmethod
    async def get_user_by_email(self, email: str) -> Optional[UserRecord]:
        """Retrieves a user record by normalized email address, or None if not found."""

    @abstractmethod
    async def create_user(self, user: UserRecord) -> UserRecord:
        """Persists a new user record and updates the email lookup index."""

    @abstractmethod
    async def update_user(self, user: UserRecord) -> UserRecord:
        """Updates an existing user record (e.g., last_login_at, role, password_hash)."""

    @abstractmethod
    async def list_users(self) -> List[UserRecord]:
        """Returns all registered user records."""

    async def get_or_create_oauth_user(
        self,
        provider: str,
        oauth_sub: str,
        email: str,
        name: str,
        avatar_url: Optional[str] = None,
        oauth_tokens: Optional[Dict[str, Any]] = None,
        role: str = "operator",
    ) -> UserRecord:
        """Reconciles or provisions an authenticated OAuth 2.0 user record with encrypted token storage."""
        prov = (provider or "").strip().lower()
        email_norm = email.strip().lower()
        now_iso = datetime.now(timezone.utc).isoformat()
        clean_avatar = _sanitize_avatar_url(avatar_url)
        encrypted_toks = encrypt_sensitive_data(json.dumps(oauth_tokens or {})) if oauth_tokens is not None else None

        existing: Optional[UserRecord] = None
        if oauth_sub:
            for candidate in await self.list_users():
                if candidate.auth_provider == prov and candidate.oauth_sub == oauth_sub:
                    existing = candidate
                    break

        if existing is None:
            by_email = await self.get_user_by_email(email_norm)
            if by_email is not None:
                if by_email.auth_provider != prov or (by_email.oauth_sub and oauth_sub and by_email.oauth_sub != oauth_sub):
                    raise HTTPException(
                        status_code=status.HTTP_409_CONFLICT,
                        detail=(
                            f"Conflito de identidade: o e-mail '{email_norm}' já está vinculado ao provedor "
                            f"'{by_email.auth_provider}'."
                        ),
                    )
                existing = by_email

        if existing is not None:
            if existing.email != email_norm:
                by_new_email = await self.get_user_by_email(email_norm)
                if by_new_email is not None and by_new_email.user_id != existing.user_id:
                    raise HTTPException(
                        status_code=status.HTTP_409_CONFLICT,
                        detail=(
                            f"Conflito de identidade: o e-mail '{email_norm}' já está vinculado a outra conta "
                            f"('{by_new_email.auth_provider}')."
                        ),
                    )
            resolved_role = _resolve_role_for_email(email_norm, existing.role)
            updated = existing.model_copy(
                update={
                    "email": email_norm,
                    "name": name or existing.name,
                    "role": resolved_role,
                    "auth_provider": prov,
                    "oauth_sub": oauth_sub or existing.oauth_sub,
                    "avatar_url": clean_avatar if clean_avatar is not None else existing.avatar_url,
                    "encrypted_oauth_tokens": encrypted_toks if encrypted_toks is not None else existing.encrypted_oauth_tokens,
                    "last_login_at": now_iso,
                    "updated_at": now_iso,
                }
            )
            return await self.update_user(updated)

        role_norm = (role or "operator").strip().lower()
        if role_norm not in ALLOWED_ROLES or role_norm == "admin":
            role_norm = "operator"
        role_norm = _resolve_role_for_email(email_norm, role_norm)

        new_user = UserRecord(
            user_id=f"usr-{uuid.uuid4().hex[:12]}",
            email=email_norm,
            name=name.strip() or email_norm.split("@")[0],
            password_hash="",
            role=role_norm,
            auth_provider=prov,
            oauth_sub=oauth_sub,
            avatar_url=clean_avatar,
            encrypted_oauth_tokens=encrypted_toks,
            is_active=True,
            created_at=now_iso,
            updated_at=now_iso,
            last_login_at=now_iso,
        )
        return await self.create_user(new_user)


class InMemoryUserRepository(UserRepository):
    """
    Thread/Async-safe In-Memory Adapter implementing UserRepository.
    """

    def __init__(self, seed_default: bool = True) -> None:
        self._users_by_id: Dict[str, UserRecord] = {}
        self._email_to_id: Dict[str, str] = {}
        self._lock = asyncio.Lock()
        if seed_default:
            self._seed_default_operator()

    def _seed_default_operator(self) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        email_norm = DEFAULT_OPERATOR_EMAIL.strip().lower()
        default_user = UserRecord(
            user_id="usr-default-operator-01",
            email=email_norm,
            name=DEFAULT_OPERATOR_NAME,
            password_hash=hash_password(DEFAULT_OPERATOR_PASSWORD, salt="a1b2c3d4e5f60718293a4b5c6d7e8f90"),
            role="admin",
            is_active=True,
            created_at=now_iso,
            updated_at=now_iso,
            last_login_at=None
        )
        self._users_by_id[default_user.user_id] = default_user
        self._email_to_id[email_norm] = default_user.user_id

    @property
    def backend_name(self) -> str:
        return "memory"

    async def get_user_by_id(self, user_id: str) -> Optional[UserRecord]:
        async with self._lock:
            u = self._users_by_id.get(user_id)
            return u.model_copy(deep=True) if u else None

    async def get_user_by_email(self, email: str) -> Optional[UserRecord]:
        email_norm = email.strip().lower()
        async with self._lock:
            uid = self._email_to_id.get(email_norm)
            if not uid:
                return None
            u = self._users_by_id.get(uid)
            return u.model_copy(deep=True) if u else None

    async def create_user(self, user: UserRecord) -> UserRecord:
        email_norm = user.email.strip().lower()
        async with self._lock:
            if email_norm in self._email_to_id:
                raise ValueError(f"Email '{email_norm}' already registered.")
            record = user.model_copy(update={"email": email_norm})
            self._users_by_id[record.user_id] = record
            self._email_to_id[email_norm] = record.user_id
            return record.model_copy(deep=True)

    async def update_user(self, user: UserRecord) -> UserRecord:
        email_norm = user.email.strip().lower()
        async with self._lock:
            prev = self._users_by_id.get(user.user_id)
            owner_of_new_email = self._email_to_id.get(email_norm)
            if owner_of_new_email is not None and owner_of_new_email != user.user_id:
                raise ValueError(f"Email '{email_norm}' already registered.")
            if prev is not None and prev.email != email_norm:
                if self._email_to_id.get(prev.email) == user.user_id:
                    self._email_to_id.pop(prev.email, None)
            record = user.model_copy(
                update={
                    "email": email_norm,
                    "updated_at": datetime.now(timezone.utc).isoformat()
                }
            )
            self._users_by_id[record.user_id] = record
            self._email_to_id[email_norm] = record.user_id
            return record.model_copy(deep=True)

    async def list_users(self) -> List[UserRecord]:
        async with self._lock:
            return [u.model_copy(deep=True) for u in self._users_by_id.values()]


def _read_s3_json(s3_client: Any, bucket: str, key: str) -> Dict[str, Any]:
    resp = s3_client.get_object(Bucket=bucket, Key=key)
    body = resp["Body"]
    try:
        raw = body.read().decode("utf-8")
        return json.loads(raw)
    finally:
        close_fn = getattr(body, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass


def _is_s3_not_found(exc: Exception) -> bool:
    resp = getattr(exc, "response", None)
    if isinstance(resp, dict):
        code = str((resp.get("Error") or {}).get("Code") or "")
        if code in ("NoSuchKey", "404", "NotFound"):
            return True
    return "NoSuchKey" in str(exc) or isinstance(exc, KeyError)


class S3UserRepository(UserRepository):
    """
    Amazon S3 Adapter for UserRepository with AES-256-GCM field-level encryption
    for OAuth/session secrets and SSE-S3 ('AES256') object encryption.
    """

    def __init__(
        self,
        bucket_name: str = AUTH_S3_BUCKET,
        prefix: str = AUTH_S3_PREFIX,
        s3_client: Optional[Any] = None,
        fallback_repo: Optional[InMemoryUserRepository] = None
    ) -> None:
        self.bucket_name = bucket_name
        self.prefix = prefix.strip("/")
        self.s3_client = s3_client
        self.fallback = fallback_repo or InMemoryUserRepository(seed_default=not _is_production_env())

    @property
    def backend_name(self) -> str:
        return "s3" if self.s3_client is not None else "s3-fallback-memory"

    def _user_key(self, user_id: str) -> str:
        return f"{self.prefix}/users/by-id/{user_id}.json"

    def _email_index_key(self, email: str) -> str:
        email_norm = email.strip().lower()
        email_hash = hashlib.sha256(email_norm.encode("utf-8")).hexdigest()
        return f"{self.prefix}/users/by-email/{email_hash}.json"

    async def get_user_by_id(self, user_id: str) -> Optional[UserRecord]:
        if self.s3_client is not None:
            try:
                raw_obj = await asyncio.to_thread(
                    _read_s3_json,
                    self.s3_client,
                    self.bucket_name,
                    self._user_key(user_id),
                )
                parsed = data_encryptor.decrypt_fields(raw_obj, SENSITIVE_USER_FIELDS)
                return UserRecord(**parsed)
            except Exception as exc:
                if _is_production_env() and _is_s3_not_found(exc):
                    return None
                logger.debug(f"S3 get_user_by_id('{user_id}') fallback: {exc}")
        return await self.fallback.get_user_by_id(user_id)

    async def get_user_by_email(self, email: str) -> Optional[UserRecord]:
        email_norm = email.strip().lower()
        if self.s3_client is not None:
            try:
                idx_data = await asyncio.to_thread(
                    _read_s3_json,
                    self.s3_client,
                    self.bucket_name,
                    self._email_index_key(email_norm),
                )
                user_id = idx_data.get("user_id")
                if user_id:
                    return await self.get_user_by_id(user_id)
            except Exception as exc:
                if _is_production_env() and _is_s3_not_found(exc):
                    return None
                logger.debug(f"S3 get_user_by_email('{email_norm}') fallback: {exc}")
        return await self.fallback.get_user_by_email(email_norm)

    async def create_user(self, user: UserRecord) -> UserRecord:
        created = await self.fallback.create_user(user)
        if self.s3_client is not None:
            try:
                encrypted_payload = data_encryptor.encrypt_fields(
                    created.model_dump(),
                    SENSITIVE_USER_FIELDS,
                )
                user_bytes = json.dumps(encrypted_payload, indent=2).encode("utf-8")
                index_payload = {
                    "user_id": created.user_id,
                    "email": created.email,
                    "updated_at": created.updated_at
                }
                index_bytes = json.dumps(index_payload, indent=2).encode("utf-8")

                await asyncio.to_thread(
                    self.s3_client.put_object,
                    Bucket=self.bucket_name,
                    Key=self._user_key(created.user_id),
                    Body=user_bytes,
                    ContentType="application/json",
                    **SSE_S3_ENCRYPTION_PARAMS,
                )
                await asyncio.to_thread(
                    self.s3_client.put_object,
                    Bucket=self.bucket_name,
                    Key=self._email_index_key(created.email),
                    Body=index_bytes,
                    ContentType="application/json",
                    **SSE_S3_ENCRYPTION_PARAMS,
                )
            except Exception as exc:
                logger.warning(f"S3 create_user persistence fallback (stored in memory): {exc}")
        return created

    async def update_user(self, user: UserRecord) -> UserRecord:
        prev_record: Optional[UserRecord] = await self.get_user_by_id(user.user_id)
        new_email_norm = user.email.strip().lower()
        if prev_record is None or prev_record.email != new_email_norm:
            existing_email_owner = await self.get_user_by_email(new_email_norm)
            if existing_email_owner is not None and existing_email_owner.user_id != user.user_id:
                raise ValueError(f"Email '{new_email_norm}' already registered.")

        updated = await self.fallback.update_user(user)
        if self.s3_client is not None:
            try:
                encrypted_payload = data_encryptor.encrypt_fields(
                    updated.model_dump(),
                    SENSITIVE_USER_FIELDS,
                )
                user_bytes = json.dumps(encrypted_payload, indent=2).encode("utf-8")
                index_payload = {
                    "user_id": updated.user_id,
                    "email": updated.email,
                    "updated_at": updated.updated_at,
                }
                index_bytes = json.dumps(index_payload, indent=2).encode("utf-8")
                await asyncio.to_thread(
                    self.s3_client.put_object,
                    Bucket=self.bucket_name,
                    Key=self._user_key(updated.user_id),
                    Body=user_bytes,
                    ContentType="application/json",
                    **SSE_S3_ENCRYPTION_PARAMS,
                )
                await asyncio.to_thread(
                    self.s3_client.put_object,
                    Bucket=self.bucket_name,
                    Key=self._email_index_key(updated.email),
                    Body=index_bytes,
                    ContentType="application/json",
                    **SSE_S3_ENCRYPTION_PARAMS,
                )
                if prev_record is not None and prev_record.email and prev_record.email != updated.email:
                    try:
                        await asyncio.to_thread(
                            self.s3_client.delete_object,
                            Bucket=self.bucket_name,
                            Key=self._email_index_key(prev_record.email),
                        )
                    except Exception as del_exc:
                        logger.debug(f"S3 old email index delete skipped for '{updated.user_id}': {del_exc}")
            except Exception as exc:
                logger.warning(f"S3 update_user persistence fallback: {exc}")
        return updated

    async def list_users(self) -> List[UserRecord]:
        by_id: Dict[str, UserRecord] = {u.user_id: u for u in await self.fallback.list_users()}
        if self.s3_client is not None:
            try:
                prefix = f"{self.prefix}/users/by-id/"
                continuation_token: Optional[str] = None
                while True:
                    list_kwargs: Dict[str, Any] = {
                        "Bucket": self.bucket_name,
                        "Prefix": prefix,
                    }
                    if continuation_token is not None:
                        list_kwargs["ContinuationToken"] = continuation_token
                    resp = await asyncio.to_thread(
                        self.s3_client.list_objects_v2,
                        **list_kwargs,
                    )
                    contents = resp.get("Contents", []) if isinstance(resp, dict) else []
                    for obj in contents:
                        key = obj.get("Key", "")
                        if not isinstance(key, str) or not key.endswith(".json"):
                            continue
                        try:
                            raw_obj = await asyncio.to_thread(
                                _read_s3_json,
                                self.s3_client,
                                self.bucket_name,
                                key,
                            )
                            parsed = data_encryptor.decrypt_fields(raw_obj, SENSITIVE_USER_FIELDS)
                            rec = UserRecord(**parsed)
                            by_id[rec.user_id] = rec
                        except Exception:
                            pass
                    if not isinstance(resp, dict) or not resp.get("IsTruncated"):
                        break
                    continuation_token = resp.get("NextContinuationToken")
                    if not continuation_token:
                        break
            except Exception as exc:
                logger.debug(f"S3 list_users fallback: {exc}")
        return list(by_id.values())


# Initialize Singleton Repository Instance
_memory_repo = InMemoryUserRepository(seed_default=_should_seed_default_operator())
if AUTH_STORAGE_BACKEND == "s3":
    # Note: In production (`_is_production_env() == True`), S3UserRepository returns None on NoSuchKey
    # without delegating to `fallback_repo`, so SEED_DEFAULT_OPERATOR only applies to memory backend;
    # initial admin users for S3 prod must be provisioned directly under `AUTH_S3_PREFIX/users/`.
    try:
        import boto3
        _s3_auth_client = boto3.client("s3", region_name=AWS_REGION)
    except Exception:
        _s3_auth_client = None
    user_repository: UserRepository = S3UserRepository(
        bucket_name=AUTH_S3_BUCKET,
        prefix=AUTH_S3_PREFIX,
        s3_client=_s3_auth_client,
        fallback_repo=InMemoryUserRepository(seed_default=not _is_production_env())
    )
else:
    user_repository = _memory_repo


def get_user_repository() -> UserRepository:
    return user_repository


def to_public_dto(user: UserRecord, repo: UserRepository) -> UserPublicDTO:
    return UserPublicDTO(
        user_id=user.user_id,
        email=user.email,
        name=user.name,
        role=user.role,
        scopes=sorted(get_role_scopes(user.role)),
        auth_provider=user.auth_provider,
        oauth_sub=user.oauth_sub,
        avatar_url=user.avatar_url,
        is_active=user.is_active,
        created_at=user.created_at,
        last_login_at=user.last_login_at,
        storage_backend=repo.backend_name
    )


def has_scope(user: Optional[UserRecord], scope: str) -> bool:
    if user is None:
        return False
    role_key = (user.role or "operator").strip().lower()
    if role_key == "admin":
        return True
    return scope in ROLE_SCOPES.get(role_key, ROLE_SCOPES["operator"])


# -----------------------------------------------------------------------------
# FastAPI Dependencies for Route Protection & Granular RBAC (Issue #32)
# -----------------------------------------------------------------------------
def _extract_bearer_token(authorization: Optional[str], request: Optional[Request] = None) -> Optional[str]:
    if authorization:
        parts = authorization.strip().split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            tok = parts[1].strip()
            if tok:
                return tok
    if request is not None:
        cookie_tok = request.cookies.get("luminapv_token")
        if cookie_tok and cookie_tok.strip():
            return cookie_tok.strip()
    return None


async def get_current_user(
    request: Request,
    authorization: Optional[str] = Header(default=None),
    repo: UserRepository = Depends(get_user_repository)
) -> UserRecord:
    """
    Mandatory authentication dependency.
    Verifies Bearer JWT token (including distributed Redis JTI revocation) and
    resolves the active UserRecord from UserRepository.
    """
    token = _extract_bearer_token(authorization, request)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Autenticação necessária. Envie o cabeçalho Authorization: Bearer <token>.",
            headers={"WWW-Authenticate": "Bearer"}
        )

    payload = await decode_and_verify_token_async(token)
    user_id = payload.get("sub")
    if not user_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token inválido: identificador de usuário ausente.",
            headers={"WWW-Authenticate": "Bearer"}
        )

    user = await repo.get_user_by_id(user_id)
    if not user or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Operador não encontrado ou conta desativada.",
            headers={"WWW-Authenticate": "Bearer"}
        )
    resolved_role = _resolve_role_for_email(user.email, user.role)
    if resolved_role != user.role:
        user = user.model_copy(update={"role": resolved_role})
        try:
            user = await repo.update_user(user)
        except Exception as exc:
            logger.debug(f"Falha não-fatal ao persistir role '{resolved_role}' para '{user.email}': {exc}")
    return user


# Alias for standard FastAPI dependency naming convention
get_current_active_user = get_current_user


async def verify_optional_or_enforced_auth(
    request: Request,
    authorization: Optional[str] = Header(default=None),
    repo: UserRepository = Depends(get_user_repository)
) -> Optional[UserRecord]:
    """
    Validates Bearer token if provided, or enforces authentication when
    AUTH_ENFORCE_PROTECTED_ROUTES=true.
    """
    token = _extract_bearer_token(authorization, request)
    if not token:
        if AUTH_ENFORCE_PROTECTED_ROUTES:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Acesso negado: autenticação obrigatória para enviar lotes de inspeção.",
                headers={"WWW-Authenticate": "Bearer"}
            )
        return None
    return await get_current_user(request, authorization, repo)


def require_roles(*allowed_roles: str) -> Callable[..., Any]:
    """
    FastAPI dependency factory enforcing that the authenticated user holds one of `allowed_roles`.
    Returns HTTP 401 if unauthenticated or HTTP 403 if role is insufficient.
    """
    expected = {r.strip().lower() for r in allowed_roles if r.strip()}

    async def _dependency(current_user: UserRecord = Depends(get_current_user)) -> UserRecord:
        if (current_user.role or "").strip().lower() not in expected:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Permissão insuficiente (RBAC): role '{current_user.role}' não autorizada.",
            )
        return current_user

    return _dependency


def require_scopes(*required_scopes: str) -> Callable[..., Any]:
    """
    FastAPI dependency factory enforcing granular RBAC scopes derived from ROLE_SCOPES.
    Returns HTTP 401 if unauthenticated or HTTP 403 if any required scope is missing.
    """
    needed = {s.strip() for s in required_scopes if s.strip()}

    async def _dependency(current_user: UserRecord = Depends(get_current_user)) -> UserRecord:
        granted = get_role_scopes(current_user.role)
        missing = sorted(needed - granted)
        if missing:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    f"Permissão insuficiente (RBAC): escopo(s) obrigatório(s) ausente(s): "
                    f"{', '.join(missing)}."
                ),
            )
        return current_user

    return _dependency


# -----------------------------------------------------------------------------
# FastAPI Authentication Router (/api/auth/* and /api/v1/auth/*)
# -----------------------------------------------------------------------------
auth_router = APIRouter(tags=["Authentication"])


@auth_router.post(
    "/api/auth/register",
    response_model=AuthTokenResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new LuminaPV operator account"
)
@auth_router.post(
    "/api/v1/auth/register",
    response_model=AuthTokenResponse,
    status_code=status.HTTP_201_CREATED,
    include_in_schema=False
)
async def register_operator(
    payload: RegisterRequest,
    request: Request,
    response: Response,
    authorization: Optional[str] = Header(default=None),
    repo: UserRepository = Depends(get_user_repository)
):
    email_norm = payload.email.strip().lower()
    if not EMAIL_REGEX.match(email_norm):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Formato de e-mail inválido."
        )

    name_clean = payload.name.strip()
    if len(name_clean) < 2:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="O nome do operador deve conter pelo menos 2 caracteres."
        )

    if len(payload.password) < 8:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="A senha deve possuir no mínimo 8 caracteres."
        )

    if payload.password_confirm is not None and payload.password != payload.password_confirm:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="As senhas informadas não coincidem."
        )

    role_norm = (payload.role or "operator").strip().lower()
    if role_norm not in ALLOWED_ROLES:
        role_norm = "operator"

    if role_norm in PRIVILEGED_ROLES:
        active_env = os.getenv("LUMINAPV_ENV", "development").strip().lower()
        allow_self = (
            os.getenv("ALLOW_SELF_ASSIGN_ROLES", "true" if ALLOW_SELF_ASSIGN_ROLES else "false").lower()
            in ("true", "1", "yes")
            and active_env not in ("production", "prod")
        )
        if not allow_self:
            caller_token = _extract_bearer_token(authorization, request)
            if not caller_token:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Registro público não pode atribuir cargo privilegiado; requer administrador ('users:admin')."
                )
            try:
                caller_payload = await decode_and_verify_token_async(caller_token)
                caller_id = caller_payload.get("sub")
                caller = await repo.get_user_by_id(caller_id) if caller_id else None
            except HTTPException:
                caller = None
            if caller is None or not caller.is_active or "users:admin" not in get_role_scopes(caller.role):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Permissão insuficiente para criar conta com cargo privilegiado ('users:admin')."
                )

    existing = await repo.get_user_by_email(email_norm)
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"O e-mail '{email_norm}' já está cadastrado no sistema."
        )

    role_norm = _resolve_role_for_email(email_norm, role_norm)

    now_iso = datetime.now(timezone.utc).isoformat()
    new_user = UserRecord(
        user_id=f"usr-{uuid.uuid4().hex[:12]}",
        email=email_norm,
        name=name_clean,
        password_hash=hash_password(payload.password),
        role=role_norm,
        is_active=True,
        created_at=now_iso,
        updated_at=now_iso,
        last_login_at=now_iso
    )

    try:
        created = await repo.create_user(new_user)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"O e-mail '{email_norm}' já está cadastrado no sistema."
        )
    token, expires_in, expires_at, _ = create_access_token(created)

    _set_auth_cookie(response, token, expires_in, request)

    logger.info(f"Novo operador registrado: {created.email} (id={created.user_id}, role={created.role})")
    return AuthTokenResponse(
        access_token=token,
        token_type="Bearer",
        expires_in=expires_in,
        expires_at=expires_at,
        user=to_public_dto(created, repo)
    )


@auth_router.post(
    "/api/auth/login",
    response_model=AuthTokenResponse,
    status_code=status.HTTP_200_OK,
    summary="Authenticate operator credentials and issue JWT"
)
@auth_router.post(
    "/api/v1/auth/login",
    response_model=AuthTokenResponse,
    status_code=status.HTTP_200_OK,
    include_in_schema=False
)
async def login_operator(
    payload: LoginRequest,
    request: Request,
    response: Response,
    repo: UserRepository = Depends(get_user_repository)
):
    email_norm = payload.email.strip().lower()
    user = await repo.get_user_by_email(email_norm)

    if user is None or not verify_password(payload.password, user.password_hash):
        logger.warning(f"Tentativa de login inválida para: '{email_norm}'")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Credenciais inválidas. Verifique seu e-mail e senha.",
            headers={"WWW-Authenticate": "Bearer"}
        )

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Conta de operador desativada. Contate o administrador."
        )

    now_iso = datetime.now(timezone.utc).isoformat()
    user.last_login_at = now_iso
    user.role = _resolve_role_for_email(user.email, user.role)
    updated = await repo.update_user(user)

    token, expires_in, expires_at, _ = create_access_token(updated)
    _set_auth_cookie(response, token, expires_in, request)

    logger.info(f"Login efetuado com sucesso: {updated.email} (id={updated.user_id})")
    return AuthTokenResponse(
        access_token=token,
        token_type="Bearer",
        expires_in=expires_in,
        expires_at=expires_at,
        user=to_public_dto(updated, repo)
    )


@auth_router.post(
    "/api/auth/logout",
    status_code=status.HTTP_200_OK,
    summary="Revoke active JWT token and terminate operator session"
)
@auth_router.post(
    "/api/v1/auth/logout",
    status_code=status.HTTP_200_OK,
    include_in_schema=False
)
async def logout_operator(
    request: Request,
    response: Response,
    authorization: Optional[str] = Header(default=None)
):
    token = _extract_bearer_token(authorization, request)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Nenhum token de sessão ativo fornecido para logout.",
            headers={"WWW-Authenticate": "Bearer"}
        )

    payload = await decode_and_verify_token_async(token)
    jti = payload.get("jti")
    exp = int(payload.get("exp", int(time.time()) + 3600))
    if jti:
        await revoke_token_async(jti, exp)

    response.delete_cookie(
        key="luminapv_token",
        path="/",
        httponly=True,
        secure=is_https_request(request),
        samesite="lax"
    )
    logger.info(f"Sessão encerrada para operador: {payload.get('email', 'unknown')} (jti={jti})")
    return {
        "status": "logged_out",
        "message": "Sessão encerrada e token revogado com segurança.",
        "revoked_jti": jti
    }


@auth_router.get(
    "/api/auth/me",
    response_model=UserPublicDTO,
    status_code=status.HTTP_200_OK,
    summary="Return currently authenticated operator profile"
)
@auth_router.get(
    "/api/v1/auth/me",
    response_model=UserPublicDTO,
    status_code=status.HTTP_200_OK,
    include_in_schema=False
)
async def get_authenticated_operator(
    current_user: UserRecord = Depends(get_current_user),
    repo: UserRepository = Depends(get_user_repository)
):
    return to_public_dto(current_user, repo)


@auth_router.get(
    "/api/v1/auth/session",
    response_model=AuthTokenResponse,
    status_code=status.HTTP_200_OK,
    summary="Hydrate authenticated session token and user profile from HttpOnly session cookie or Bearer token"
)
@auth_router.get(
    "/api/auth/session",
    response_model=AuthTokenResponse,
    status_code=status.HTTP_200_OK,
    include_in_schema=False
)
async def get_active_session_exchange(
    request: Request,
    response: Response,
    current_user: UserRecord = Depends(get_current_user),
    repo: UserRepository = Depends(get_user_repository),
):
    token, expires_in, expires_at, _ = create_access_token(current_user)
    _set_auth_cookie(response, token, expires_in, request)
    response.headers["Cache-Control"] = "no-store"
    return AuthTokenResponse(
        access_token=token,
        token_type="Bearer",
        expires_in=expires_in,
        expires_at=expires_at,
        user=to_public_dto(current_user, repo),
    )


@auth_router.get(
    "/api/auth/status",
    status_code=status.HTTP_200_OK,
    summary="Return authentication subsystem & S3 repository adapter status"
)
@auth_router.get(
    "/api/v1/auth/status",
    status_code=status.HTTP_200_OK,
    include_in_schema=False
)
async def get_auth_subsystem_status(repo: UserRepository = Depends(get_user_repository)):
    payload: Dict[str, Any] = {
        "status": "healthy",
        "storage_backend": repo.backend_name,
        "jwt_algorithm": JWT_ALGORITHM,
        "password_kdf": f"PBKDF2-HMAC-SHA256 ({PBKDF2_ITERATIONS} iterations)",
        "enforce_protected_routes": AUTH_ENFORCE_PROTECTED_ROUTES,
        "oauth_providers": ["github", "google"],
        "oauth_providers_status": {p: _get_oauth_provider_status(p) for p in ("github", "google")},
        "oauth_mock_enabled": _is_oauth_mock_enabled(),
        "rbac_roles": sorted(list(ROLE_SCOPES.keys())),
        "at_rest_encryption": "AES-256-GCM + SSE-S3 (AES256)",
    }
    if isinstance(repo, InMemoryUserRepository):
        payload["registered_operators_count"] = len(repo._users_by_id)
    return payload


@auth_router.get(
    "/api/v1/auth/users",
    response_model=List[UserPublicDTO],
    status_code=status.HTTP_200_OK,
    summary="List registered operators (Admin RBAC protected)"
)
@auth_router.get(
    "/api/auth/users",
    response_model=List[UserPublicDTO],
    status_code=status.HTTP_200_OK,
    include_in_schema=False
)
async def list_registered_users(
    current_user: UserRecord = Depends(require_roles("admin")),
    repo: UserRepository = Depends(get_user_repository),
):
    users = await repo.list_users()
    return [to_public_dto(u, repo) for u in users]


# -----------------------------------------------------------------------------
# OAuth 2.0 Authorization Code + PKCE + Anti-CSRF State Store (GitHub & Google)
# -----------------------------------------------------------------------------
SUPPORTED_OAUTH_PROVIDERS = {
    "github": {
        "authorize_url": "https://github.com/login/oauth/authorize",
        "token_url": "https://github.com/login/oauth/access_token",
        "userinfo_url": "https://api.github.com/user",
        "emails_url": "https://api.github.com/user/emails",
        "scope": "read:user user:email",
    },
    "google": {
        "authorize_url": "https://accounts.google.com/o/oauth2/v2/auth",
        "token_url": "https://oauth2.googleapis.com/token",
        "userinfo_url": "https://openidconnect.googleapis.com/v1/userinfo",
        "scope": "openid email profile",
    },
}

_OAUTH_STATES: Dict[str, Dict[str, Any]] = {}
_OAUTH_REDIS_CLIENT: Optional[Any] = None
_MAX_OAUTH_STATES = 1000
_LUA_CONSUME_OAUTH_STATE = (
    "local v = redis.call('GET', KEYS[1]); "
    "if v then redis.call('DEL', KEYS[1]); end; "
    "return v"
)


def _is_oauth_mock_enabled() -> bool:
    if os.getenv("LUMINAPV_ENV", "development").strip().lower() in ("production", "prod"):
        return False
    raw = os.getenv("OAUTH_MOCK_ENABLED")
    if raw is not None:
        return raw.strip().lower() in ("true", "1", "yes", "on")
    return OAUTH_MOCK_ENABLED


def _prune_oauth_states() -> None:
    now_ts = time.time()
    expired = [k for k, v in _OAUTH_STATES.items() if float(v.get("expires_at", 0)) <= now_ts]
    for k in expired:
        _OAUTH_STATES.pop(k, None)
    if len(_OAUTH_STATES) > _MAX_OAUTH_STATES:
        overflow = len(_OAUTH_STATES) - _MAX_OAUTH_STATES
        for k in list(_OAUTH_STATES.keys())[:overflow]:
            _OAUTH_STATES.pop(k, None)


async def _get_oauth_redis_client() -> Optional[Any]:
    if _OAUTH_REDIS_CLIENT is not None:
        return _OAUTH_REDIS_CLIENT
    return await _get_auth_redis_client()


async def close_auth_redis_client(shared_client: Optional[Any] = None) -> None:
    global _AUTH_REDIS_CLIENT, _OAUTH_REDIS_CLIENT
    clients_to_close: List[Any] = []
    for candidate in (_AUTH_REDIS_CLIENT, _OAUTH_REDIS_CLIENT):
        if candidate is not None and candidate is not shared_client and candidate not in clients_to_close:
            clients_to_close.append(candidate)
    _AUTH_REDIS_CLIENT = None
    _OAUTH_REDIS_CLIENT = None
    for client in clients_to_close:
        try:
            if hasattr(client, "aclose"):
                await client.aclose()
            elif hasattr(client, "close"):
                await client.close()
        except Exception as exc:
            logger.debug(f"Error closing auth Redis client: {exc}")


def _validate_oauth_provider(provider: str) -> str:
    prov = (provider or "").strip().lower()
    if prov not in SUPPORTED_OAUTH_PROVIDERS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Provedor OAuth '{provider}' não suportado. Utilize: github ou google."
        )
    return prov


async def save_oauth_state(state_token: str, payload: Dict[str, Any], ttl_seconds: int = OAUTH_STATE_TTL_SECONDS) -> None:
    _prune_oauth_states()
    stored_in_redis = False
    client = await _get_oauth_redis_client()
    if client is not None:
        try:
            await client.set(f"luminapv:oauth:state:{state_token}", json.dumps(payload), ex=ttl_seconds)
            stored_in_redis = True
        except Exception as exc:
            logger.debug(f"Redis OAuth state fallback for '{state_token}': {exc}")
    if not stored_in_redis:
        _OAUTH_STATES[state_token] = payload


async def consume_oauth_state(
    state_token: str,
    expected_provider: str,
    request: Optional[Request] = None,
) -> Dict[str, Any]:
    _prune_oauth_states()
    if not state_token or not state_token.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Parâmetro OAuth 'state' ausente (proteção anti-CSRF)."
        )

    state_data: Optional[Dict[str, Any]] = None
    redis_checked = False
    client = await _get_oauth_redis_client()
    if client is not None:
        redis_key = f"luminapv:oauth:state:{state_token}"
        try:
            raw: Any = None
            if hasattr(client, "getdel"):
                raw = await client.getdel(redis_key)
            elif hasattr(client, "eval"):
                try:
                    raw = await client.eval(_LUA_CONSUME_OAUTH_STATE, 1, redis_key)
                except Exception:
                    raw = await client.get(redis_key)
                    if raw is not None:
                        await client.delete(redis_key)
            else:
                raw = await client.get(redis_key)
                if raw is not None:
                    await client.delete(redis_key)
            redis_checked = True
            if raw is not None:
                parsed = json.loads(raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw)
                if isinstance(parsed, dict):
                    state_data = parsed
        except Exception as exc:
            logger.debug(f"Redis OAuth consume fallback for '{state_token}': {exc}")

    # Only fall back to local memory if Redis was unavailable or errored (prevents multi-replica replay).
    # Always pop any stale local copy to keep memory clean.
    local_state = _OAUTH_STATES.pop(state_token, None)
    if state_data is None and not redis_checked:
        state_data = local_state

    if not state_data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Parâmetro OAuth 'state' inválido, expirado ou já utilizado (proteção anti-CSRF)."
        )

    if state_data.get("provider") != expected_provider:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Parâmetro OAuth 'state' não corresponde ao provedor autenticado."
        )

    expected_csrf_hash = state_data.get("csrf_nonce_hash")
    if expected_csrf_hash and request is not None:
        csrf_cookie = request.cookies.get("luminapv_oauth_state")
        if not csrf_cookie:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cookie anti-CSRF OAuth ausente."
            )
        actual_hash = hashlib.sha256(csrf_cookie.encode("utf-8")).hexdigest()
        if not hmac.compare_digest(actual_hash, str(expected_csrf_hash)):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Falha na validação anti-CSRF do fluxo OAuth."
            )

    if float(state_data.get("expires_at", 0)) <= time.time():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Sessão de autorização OAuth expirada. Reinicie o fluxo de login."
        )

    return state_data


def _provider_client_credentials(provider: str) -> Tuple[str, str]:
    if provider == "github":
        env_id = os.getenv("GITHUB_CLIENT_ID")
        env_sec = os.getenv("GITHUB_CLIENT_SECRET")
        cid = (env_id if env_id is not None else GITHUB_CLIENT_ID).strip()
        csec = (env_sec if env_sec is not None else GITHUB_CLIENT_SECRET).strip()
        return cid, csec
    env_id = os.getenv("GOOGLE_CLIENT_ID")
    env_sec = os.getenv("GOOGLE_CLIENT_SECRET")
    cid = (env_id if env_id is not None else GOOGLE_CLIENT_ID).strip()
    csec = (env_sec if env_sec is not None else GOOGLE_CLIENT_SECRET).strip()
    return cid, csec


def _is_oauth_provider_configured(provider: str) -> bool:
    cid, csec = _provider_client_credentials(provider)
    return bool(
        cid
        and csec
        and cid.lower() not in _OAUTH_PLACEHOLDER_CLIENT_IDS
        and not any(ch.isspace() for ch in cid)
    )


def _get_oauth_provider_status(provider: str) -> Dict[str, Any]:
    configured = _is_oauth_provider_configured(provider)
    mock_enabled = _is_oauth_mock_enabled()
    return {
        "configured": configured,
        "mock_enabled": mock_enabled,
        "available": bool(configured or mock_enabled),
        "mode": "mock" if mock_enabled else ("live" if configured else "unconfigured"),
    }


def _normalize_base_url(raw: str) -> Optional[str]:
    cleaned = (raw or "").strip().rstrip("/")
    if not cleaned or any(ch.isspace() for ch in cleaned):
        return None
    parsed = urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        return None
    if not parsed.hostname or parsed.username or parsed.password:
        return None
    if parsed.query or parsed.fragment or (parsed.path and parsed.path != "/"):
        return None
    host = parsed.hostname.lower()
    host_part = f"[{host}]" if ":" in host and not host.startswith("[") else host
    try:
        port = parsed.port
    except ValueError:
        return None
    if port is not None and not ((scheme == "https" and port == 443) or (scheme == "http" and port == 80)):
        netloc = f"{host_part}:{port}"
    else:
        netloc = host_part
    return f"{scheme}://{netloc}"


def _get_trusted_oauth_redirect_bases() -> List[str]:
    candidates: List[str] = []

    def _add(raw_val: str) -> None:
        norm = _normalize_base_url(raw_val)
        if norm and norm not in candidates:
            candidates.append(norm)

    canonical_raw = os.getenv("OAUTH_REDIRECT_BASE_URL", OAUTH_REDIRECT_BASE_URL)
    _add(canonical_raw)

    allowed_extra = os.getenv("OAUTH_ALLOWED_REDIRECT_BASES", OAUTH_ALLOWED_REDIRECT_BASES)
    for item in allowed_extra.split(","):
        if item.strip():
            _add(item)

    cors_raw = os.getenv("ALLOWED_ORIGINS", "")
    for item in cors_raw.split(","):
        s = item.strip()
        if s and s != "*":
            _add(s)

    active_env = os.getenv("LUMINAPV_ENV", "development").strip().lower()
    if active_env not in ("production", "prod"):
        canonical_norm = _normalize_base_url(canonical_raw)
        if canonical_norm in ("http://localhost:8080", "https://localhost"):
            _add("https://localhost")
            _add("http://localhost:8080")

    return candidates


def _resolve_oauth_redirect_base_url(request: Optional[Request]) -> str:
    raw_canonical = os.getenv("OAUTH_REDIRECT_BASE_URL", OAUTH_REDIRECT_BASE_URL).strip().rstrip("/")
    canonical = _normalize_base_url(raw_canonical) or raw_canonical
    if request is not None:
        proto = "https" if is_https_request(request) else "http"
        raw_host = (
            (request.headers.get("x-forwarded-host") or "").split(",")[0].strip()
            or (request.headers.get("host") or "").strip()
            or request.url.netloc
        )
        candidate = _normalize_base_url(f"{proto}://{raw_host}")
        if candidate and candidate in _get_trusted_oauth_redirect_bases():
            return candidate
    return canonical


def _validate_oauth_redirect_uri(provider: str, redirect_uri: str) -> Optional[str]:
    if not redirect_uri or any(ch.isspace() for ch in redirect_uri):
        return (
            "OAUTH_REDIRECT_BASE_URL inválido: a URL base de redirecionamento OAuth "
            "não pode ser vazia nem conter espaços."
        )
    parsed = urlparse(redirect_uri)
    scheme = (parsed.scheme or "").lower()
    hostname = (parsed.hostname or "").lower()
    if scheme not in ("http", "https") or not hostname:
        return (
            f"OAUTH_REDIRECT_BASE_URL malformado ('{redirect_uri}'): "
            "informe uma URL HTTP ou HTTPS completa (ex.: https://app.seudominio.com)."
        )

    if provider == "google":
        is_ip = False
        try:
            ipaddress.ip_address(hostname)
            is_ip = True
        except ValueError:
            is_ip = False

        if is_ip:
            return (
                f"Redirect URI '{redirect_uri}' usa endereço IP ('{hostname}'), o que faz o Google OAuth 2.0 "
                "retornar 'Erro 400: invalid_request'. Na AWS, configure um domínio DNS público sobre HTTPS "
                "(ALB, CloudFront ou Route 53) em OAUTH_REDIRECT_BASE_URL (ex.: https://luminapv.seudominio.com)."
            )
        if hostname.endswith((".local", ".internal", ".lan")):
            return (
                f"Redirect URI '{redirect_uri}' usa domínio privado ('{hostname}'), rejeitado pelo Google OAuth 2.0 "
                "com 'Erro 400: invalid_request'. Utilize http://localhost:8080, https://localhost ou um domínio DNS público HTTPS na AWS."
            )
        if hostname != "localhost" and scheme != "https":
            return (
                f"Redirect URI '{redirect_uri}' usa HTTP em domínio público/AWS ('{hostname}'). "
                "O Google OAuth 2.0 exige HTTPS fora de localhost (Erro 400: invalid_request). "
                "Configure OAUTH_REDIRECT_BASE_URL=https://{hostname} atrás do TLS/ALB/CloudFront."
            ).format(hostname=hostname)
    return None


def log_oauth_startup_diagnostics() -> None:
    """Logs actionable OAuth 2.0 readiness diagnostics at gateway startup."""
    mock_enabled = _is_oauth_mock_enabled()
    if mock_enabled:
        logger.info("OAuth 2.0 inicializado em modo sandbox/mock de desenvolvimento (OAUTH_MOCK_ENABLED=true).")
        return

    configured = [p for p in ("github", "google") if _is_oauth_provider_configured(p)]
    if not configured:
        logger.warning(
            "OAuth 2.0 desativado: nenhum provedor possui CLIENT_ID e CLIENT_SECRET reais configurados. "
            "Defina GOOGLE_CLIENT_ID/GOOGLE_CLIENT_SECRET ou GITHUB_CLIENT_ID/GITHUB_CLIENT_SECRET "
            "(ou OAUTH_MOCK_ENABLED=true em desenvolvimento)."
        )
        return

    if "google" in configured:
        base_url = _resolve_oauth_redirect_base_url(None)
        google_uri = f"{base_url}/api/v1/auth/oauth/google/callback"
        err = _validate_oauth_redirect_uri("google", google_uri)
        if err:
            logger.warning(f"Configuração Google OAuth incompatível: {err}")


async def _exchange_oauth_code_with_provider(
    provider: str,
    code: str,
    state_data: Dict[str, Any],
) -> Dict[str, Any]:
    mock_enabled = _is_oauth_mock_enabled()
    client_id, client_secret = _provider_client_credentials(provider)

    if mock_enabled:
        tag = hashlib.sha256(f"{provider}:{state_data.get('mock_email') or code}".encode("utf-8")).hexdigest()[:8]
        default_email = (
            f"github.operator+{tag}@luminapv.local"
            if provider == "github"
            else f"google.operator+{tag}@luminapv.local"
        )
        email = (state_data.get("mock_email") or default_email).strip().lower()
        name = (state_data.get("mock_name") or (f"Operador {provider.capitalize()} {tag[:4].upper()}")).strip()
        req_role = (state_data.get("mock_role") or "operator").strip().lower()
        role = "operator" if req_role in ("admin", "") or req_role not in ALLOWED_ROLES else req_role
        sub = f"{provider}-sub-{hashlib.sha256(email.encode('utf-8')).hexdigest()[:10]}"
        tokens = {
            "provider": provider,
            "access_token": f"mock_{provider}_tok_{secrets.token_hex(12)}",
            "refresh_token": f"mock_{provider}_ref_{secrets.token_hex(12)}",
            "token_type": "Bearer",
            "scope": SUPPORTED_OAUTH_PROVIDERS[provider]["scope"],
        }
        return {
            "oauth_sub": sub,
            "email": email,
            "name": name,
            "avatar_url": None,
            "role": role,
            "tokens": tokens,
        }

    if not _is_oauth_provider_configured(provider):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Credenciais OAuth para '{provider}' não configuradas no servidor."
        )

    cfg = SUPPORTED_OAUTH_PROVIDERS[provider]
    base_redirect = _resolve_oauth_redirect_base_url(None)
    redirect_uri = state_data.get("redirect_uri") or f"{base_redirect}/api/v1/auth/oauth/{provider}/callback"
    code_verifier = state_data.get("code_verifier", "")

    try:
        async with httpx.AsyncClient(timeout=10.0) as http_c:
            token_resp = await http_c.post(
                cfg["token_url"],
                data={
                    "client_id": client_id,
                    "client_secret": client_secret,
                    "code": code,
                    "redirect_uri": redirect_uri,
                    "code_verifier": code_verifier,
                    "grant_type": "authorization_code",
                },
                headers={"Accept": "application/json"},
            )
            if token_resp.status_code >= 400:
                err_code = "unknown_error"
                try:
                    err_json = token_resp.json()
                    if isinstance(err_json, dict) and err_json.get("error"):
                        err_code = str(err_json.get("error"))
                except Exception:
                    pass
                logger.warning(
                    f"OAuth token exchange failed for '{provider}' "
                    f"(HTTP {token_resp.status_code}, error={err_code}, redirect_uri={redirect_uri})"
                )
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=f"Falha ao trocar authorization code com {provider}."
                )
            tok_json = token_resp.json()
            if not isinstance(tok_json, dict):
                raise ValueError("Invalid token JSON payload")
            access_tok = tok_json.get("access_token")
            if not access_tok:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail=f"Provedor {provider} não retornou access_token."
                )

            user_resp = await http_c.get(
                cfg["userinfo_url"],
                headers={"Authorization": f"Bearer {access_tok}", "Accept": "application/json"},
            )
            if user_resp.status_code >= 400:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=f"Falha ao consultar perfil do usuário em {provider}."
                )
            profile = user_resp.json()
            if not isinstance(profile, dict):
                raise ValueError("Invalid userinfo JSON payload")

            email = ""
            if provider == "google":
                if profile.get("email_verified") is not True:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail="A conta Google não possui um endereço de e-mail verificado."
                    )
                email = (profile.get("email") or "").strip().lower()
            elif provider == "github":
                if "emails_url" in cfg:
                    emails_resp = await http_c.get(
                        cfg["emails_url"],
                        headers={"Authorization": f"Bearer {access_tok}", "Accept": "application/json"},
                    )
                    if emails_resp.status_code == 200:
                        emails_list = emails_resp.json()
                        if not isinstance(emails_list, list):
                            raise ValueError("Invalid GitHub emails JSON payload")
                        verified = [e for e in emails_list if isinstance(e, dict) and e.get("verified") is True]
                        primary = [e for e in verified if e.get("primary")]
                        chosen = (primary or verified or [{}])[0]
                        email = (chosen.get("email") or "").strip().lower()

            if not email:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Não foi possível obter um e-mail verificado do provedor {provider}."
                )

            oauth_sub = str(profile.get("sub") or profile.get("id") or "")
            name = str(profile.get("name") or profile.get("login") or email.split("@")[0])
            avatar_url = _sanitize_avatar_url(profile.get("picture") or profile.get("avatar_url"))
            return {
                "oauth_sub": oauth_sub,
                "email": email,
                "name": name,
                "avatar_url": avatar_url,
                "role": "operator",
                "tokens": tok_json,
            }
    except HTTPException:
        raise
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning(f"OAuth provider communication/payload error for '{provider}': {exc}")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Falha de comunicação ou resposta inválida do provedor OAuth {provider}.",
        )


@auth_router.get(
    "/api/v1/auth/oauth/{provider}/authorize",
    status_code=status.HTTP_200_OK,
    summary="Initiate OAuth 2.0 Authorization Code + PKCE flow for GitHub or Google"
)
@auth_router.get(
    "/api/auth/oauth/{provider}/authorize",
    status_code=status.HTTP_200_OK,
    include_in_schema=False
)
async def oauth_authorize(
    provider: str,
    request: Request,
    response: Response,
    redirect: bool = Query(default=False),
    ui_redirect: bool = Query(default=False),
    mock_email: Optional[str] = Query(default=None),
    mock_name: Optional[str] = Query(default=None),
    mock_role: Optional[str] = Query(default=None),
):
    prov = _validate_oauth_provider(provider)
    cfg = SUPPORTED_OAUTH_PROVIDERS[prov]
    client_id, _ = _provider_client_credentials(prov)
    base_url = _resolve_oauth_redirect_base_url(request)
    redirect_uri = f"{base_url}/api/v1/auth/oauth/{prov}/callback"

    mock_enabled = _is_oauth_mock_enabled()
    if not mock_enabled:
        if not _is_oauth_provider_configured(prov):
            env_hint = (
                "GOOGLE_CLIENT_ID e GOOGLE_CLIENT_SECRET"
                if prov == "google"
                else "GITHUB_CLIENT_ID e GITHUB_CLIENT_SECRET"
            )
            active_env = os.getenv("LUMINAPV_ENV", "development").strip().lower()
            dev_tip = (
                " Para simulação local em desenvolvimento, habilite OAUTH_MOCK_ENABLED=true."
                if active_env not in ("production", "prod")
                else ""
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=(
                    f"Login OAuth com {prov.capitalize()} não configurado no servidor. "
                    f"Defina {env_hint}.{dev_tip}"
                ),
            )
        uri_err = _validate_oauth_redirect_uri(prov, redirect_uri)
        if uri_err:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=uri_err,
            )
        if prov == "google" and not client_id.endswith(".apps.googleusercontent.com"):
            logger.warning(
                "GOOGLE_CLIENT_ID não segue o formato padrão '*.apps.googleusercontent.com'; "
                "verifique o ID do cliente Web Application no Google Cloud Console."
            )

    state_token = secrets.token_urlsafe(24)
    csrf_nonce = secrets.token_urlsafe(16)
    code_verifier = secrets.token_urlsafe(48)
    code_challenge = _b64url_encode(hashlib.sha256(code_verifier.encode("ascii")).digest())
    now_ts = time.time()
    cookie_secure = is_https_request(request) or redirect_uri.startswith("https://")

    state_payload = {
        "provider": prov,
        "code_verifier": code_verifier,
        "code_challenge": code_challenge,
        "redirect_uri": redirect_uri,
        "ui_redirect": bool(ui_redirect),
        "csrf_nonce_hash": hashlib.sha256(csrf_nonce.encode("utf-8")).hexdigest(),
        "mock_email": mock_email if mock_enabled else None,
        "mock_name": mock_name if mock_enabled else None,
        "mock_role": mock_role if mock_enabled else None,
        "created_at": now_ts,
        "expires_at": now_ts + OAUTH_STATE_TTL_SECONDS,
    }
    await save_oauth_state(state_token, state_payload, ttl_seconds=OAUTH_STATE_TTL_SECONDS)

    response.set_cookie(
        key="luminapv_oauth_state",
        value=csrf_nonce,
        httponly=True,
        secure=cookie_secure,
        max_age=OAUTH_STATE_TTL_SECONDS,
        samesite="lax",
        path="/",
    )

    query_params = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "scope": cfg["scope"],
        "state": state_token,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
        "response_type": "code",
    }
    authorization_url = f"{cfg['authorize_url']}?{urlencode(query_params)}"
    mock_callback_url = (
        f"/api/v1/auth/oauth/{prov}/callback?{urlencode({'code': f'mock_{prov}_{secrets.token_hex(6)}', 'state': state_token})}"
        if mock_enabled else None
    )

    if redirect:
        target = mock_callback_url if (mock_enabled and mock_callback_url) else authorization_url
        redir = RedirectResponse(url=target, status_code=status.HTTP_302_FOUND)
        redir.set_cookie(
            key="luminapv_oauth_state",
            value=csrf_nonce,
            httponly=True,
            secure=cookie_secure,
            max_age=OAUTH_STATE_TTL_SECONDS,
            samesite="lax",
            path="/",
        )
        return redir

    return {
        "provider": prov,
        "authorization_url": authorization_url,
        "state": state_token,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "scope": cfg["scope"],
        "mock_enabled": mock_enabled,
        "mock_callback_url": mock_callback_url,
    }


@auth_router.get(
    "/api/v1/auth/oauth/{provider}/callback",
    response_model=AuthTokenResponse,
    status_code=status.HTTP_200_OK,
    summary="Handle OAuth 2.0 callback, validate CSRF state, reconcile user and issue JWT"
)
@auth_router.get(
    "/api/auth/oauth/{provider}/callback",
    response_model=AuthTokenResponse,
    status_code=status.HTTP_200_OK,
    include_in_schema=False
)
async def oauth_callback(
    provider: str,
    request: Request,
    response: Response,
    code: Optional[str] = Query(default=None),
    state: Optional[str] = Query(default=None),
    error: Optional[str] = Query(default=None),
    error_description: Optional[str] = Query(default=None),
    repo: UserRepository = Depends(get_user_repository),
):
    prov = _validate_oauth_provider(provider)
    accept_hdr = request.headers.get("accept", "").lower()
    accepts_json = "application/json" in accept_hdr
    prefers_html = ("text/html" in accept_hdr) and (not accepts_json)

    def _html_error_redirect(detail_msg: str) -> RedirectResponse:
        redir = RedirectResponse(
            url=f"/#oauth_error={urlencode({'msg': detail_msg})[4:]}",
            status_code=status.HTTP_302_FOUND,
        )
        redir.delete_cookie("luminapv_oauth_state", path="/")
        return redir

    if error:
        if state:
            try:
                await consume_oauth_state(state, expected_provider=prov, request=request)
            except Exception:
                pass
        err_msg = error_description or error
        if not accepts_json:
            return _html_error_redirect(err_msg)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Autorização OAuth cancelada ou negada: {err_msg}"
        )

    if not code or not state:
        missing_msg = "Parâmetros OAuth 'code' e 'state' são obrigatórios."
        if prefers_html:
            return _html_error_redirect(missing_msg)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=missing_msg
        )

    try:
        state_data = await consume_oauth_state(state, expected_provider=prov, request=request)
        profile = await _exchange_oauth_code_with_provider(prov, code, state_data)

        user = await repo.get_or_create_oauth_user(
            provider=prov,
            oauth_sub=profile["oauth_sub"],
            email=profile["email"],
            name=profile["name"],
            avatar_url=profile.get("avatar_url"),
            oauth_tokens=profile.get("tokens"),
            role=profile.get("role") or "operator",
        )
    except HTTPException as exc:
        if prefers_html:
            return _html_error_redirect(str(exc.detail))
        raise

    if not user.is_active:
        disabled_msg = "Conta de operador desativada. Contate o administrador."
        if prefers_html:
            return _html_error_redirect(disabled_msg)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=disabled_msg
        )

    token, expires_in, expires_at, _ = create_access_token(user)
    _set_auth_cookie(response, token, expires_in, request)
    response.delete_cookie("luminapv_oauth_state", path="/")

    if state_data.get("ui_redirect") and not accepts_json:
        redir = RedirectResponse(url="/#oauth_login=success", status_code=status.HTTP_302_FOUND)
        _set_auth_cookie(redir, token, expires_in, request)
        redir.delete_cookie("luminapv_oauth_state", path="/")
        return redir

    logger.info(f"OAuth2 login ({prov}) efetuado: {user.email} (id={user.user_id})")
    return AuthTokenResponse(
        access_token=token,
        token_type="Bearer",
        expires_in=expires_in,
        expires_at=expires_at,
        user=to_public_dto(user, repo),
    )
