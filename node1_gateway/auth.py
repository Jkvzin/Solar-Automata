"""
LuminaPV Authentication & Identity Module (Node 1 Gateway)
==========================================================
Implements:
- Cryptographic password hashing (PBKDF2-HMAC-SHA256, 260,000 iterations, constant-time verification)
- Stateless RFC 7519 JWT (HS256) generation, signature verification, and JTI revocation blacklist
- Hexagonal Architecture (Ports & Adapters / Repository Pattern) for User Persistence:
  - UserRepository (Abstract Port)
  - InMemoryUserRepository (Local/Test Mock Adapter with pre-seeded operator account)
  - S3UserRepository (Amazon S3 Adapter with automatic fallback until S3 IAM/Bucket setup is completed)
- FastAPI Router exposing /api/auth/* and /api/v1/auth/* endpoints
"""

from abc import ABC, abstractmethod
import asyncio
import base64
from datetime import datetime, timezone
import hashlib
import hmac
import io
import json
import logging
import os
import re
import secrets
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlencode
import uuid

from cryptography.fernet import Fernet, InvalidToken
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response, status
from fastapi.responses import RedirectResponse
import httpx
from pydantic import BaseModel, Field

if __name__ == "node1_gateway.auth" and "auth" not in sys.modules:
    sys.modules["auth"] = sys.modules[__name__]
elif __name__ == "auth" and "node1_gateway.auth" not in sys.modules:
    sys.modules["node1_gateway.auth"] = sys.modules[__name__]

logger = logging.getLogger("node1_gateway.auth")

# -----------------------------------------------------------------------------
# Security & Storage Configuration
# -----------------------------------------------------------------------------
JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "luminapv-industrial-secret-key-2026-hs256-solar-automata")
JWT_ALGORITHM = "HS256"
JWT_EXPIRATION_SECONDS = int(os.getenv("JWT_EXPIRATION_SECONDS", "28800"))  # 8h operational shift
PBKDF2_ITERATIONS = int(os.getenv("PBKDF2_ITERATIONS", "260000"))
DATA_ENCRYPTION_KEY = os.getenv("DATA_ENCRYPTION_KEY", "")

AUTH_STORAGE_BACKEND = os.getenv("AUTH_STORAGE_BACKEND", "memory").lower()  # "memory" | "s3"
AUTH_S3_BUCKET = os.getenv(
    "AUTH_S3_BUCKET",
    os.getenv("AWS_S3_BUCKET", "dataset-paineis-solares-joaoguilherme-joaovictor-gustavo-2026")
)
AUTH_S3_PREFIX = os.getenv("AUTH_S3_PREFIX", "auth").strip("/")
AWS_REGION = os.getenv("AWS_DEFAULT_REGION", os.getenv("AWS_REGION", "us-east-2"))
AUTH_ENFORCE_PROTECTED_ROUTES = os.getenv("AUTH_ENFORCE_PROTECTED_ROUTES", "false").lower() in ("true", "1", "yes")
REDIS_URL = os.getenv("REDIS_URL", "redis://state.luminapv.local:6379/0")

OAUTH_MOCK_ENABLED = os.getenv("OAUTH_MOCK_ENABLED", "true").lower() in ("true", "1", "yes")
OAUTH_REDIRECT_BASE_URL = os.getenv("OAUTH_REDIRECT_BASE_URL", "http://localhost:8080").rstrip("/")
OAUTH_STATE_TTL_SECONDS = int(os.getenv("OAUTH_STATE_TTL_SECONDS", "300"))
GITHUB_CLIENT_ID = os.getenv("GITHUB_CLIENT_ID", "luminapv-github-dev-client")
GITHUB_CLIENT_SECRET = os.getenv("GITHUB_CLIENT_SECRET", "")
GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID", "luminapv-google-dev-client")
GOOGLE_CLIENT_SECRET = os.getenv("GOOGLE_CLIENT_SECRET", "")

DEFAULT_OPERATOR_EMAIL = os.getenv("DEFAULT_OPERATOR_EMAIL", "operador@luminapv.local")
DEFAULT_OPERATOR_PASSWORD = os.getenv("DEFAULT_OPERATOR_PASSWORD", "LuminaPV@2026")
DEFAULT_OPERATOR_NAME = os.getenv("DEFAULT_OPERATOR_NAME", "Operador Chefe LuminaPV")

EMAIL_REGEX = re.compile(r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$")
ALLOWED_ROLES = {"user", "operator", "engineer", "auditor", "admin", "viewer"}

ROLE_SCOPES: Dict[str, Set[str]] = {
    "viewer": {"history:read", "batches:read"},
    "user": {"batches:write", "batches:read", "history:read", "history:write"},
    "operator": {"batches:write", "batches:read", "history:read", "history:write"},
    "engineer": {"batches:write", "batches:read", "history:read", "history:write", "telemetry:read", "ai:curate"},
    "auditor": {"batches:write", "batches:read", "history:read", "history:write", "telemetry:read", "ai:curate"},
    "admin": {"batches:write", "batches:read", "history:read", "history:write", "telemetry:read", "ai:curate", "cluster:admin", "users:read"},
}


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


class UserPublicDTO(BaseModel):
    """Sanitized public user representation returned to the frontend (never exposes password_hash or encrypted tokens)."""
    user_id: str
    email: str
    name: str
    role: str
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


def _get_fernet_cipher() -> Fernet:
    raw_secret = os.getenv("DATA_ENCRYPTION_KEY") or DATA_ENCRYPTION_KEY or JWT_SECRET_KEY
    digest = hashlib.sha256(raw_secret.encode("utf-8")).digest()
    return Fernet(base64.urlsafe_b64encode(digest))


def encrypt_sensitive_data(plaintext: str) -> str:
    """Encrypts sensitive tokens/secrets at rest using authenticated Fernet (AES-CBC + HMAC-SHA256)."""
    if not plaintext:
        return ""
    cipher_bytes = _get_fernet_cipher().encrypt(plaintext.encode("utf-8"))
    return f"enc:v1:{cipher_bytes.decode('ascii')}"


def decrypt_sensitive_data(token_str: str) -> str:
    """Decrypts an encrypted sensitive payload produced by encrypt_sensitive_data."""
    if not token_str:
        return ""
    payload = token_str[len("enc:v1:"):] if token_str.startswith("enc:v1:") else token_str
    try:
        plain_bytes = _get_fernet_cipher().decrypt(payload.encode("ascii"))
        return plain_bytes.decode("utf-8")
    except InvalidToken as exc:
        raise ValueError("Encrypted sensitive payload failed integrity verification.") from exc


# In-memory revoked token JTI store (maps jti -> exp timestamp)
_REVOKED_TOKENS: Dict[str, int] = {}


def create_access_token(user: UserRecord, expires_delta: int = JWT_EXPIRATION_SECONDS) -> Tuple[str, int, str, str]:
    """
    Generates an RFC 7519 HS256 JWT token for the authenticated user.
    Returns: (jwt_token, expires_in_seconds, expires_at_iso, jti)
    """
    now_ts = int(time.time())
    exp_ts = now_ts + expires_delta
    jti = str(uuid.uuid4())
    expires_at_iso = datetime.fromtimestamp(exp_ts, tz=timezone.utc).isoformat()

    header = {"alg": JWT_ALGORITHM, "typ": "JWT"}
    payload = {
        "sub": user.user_id,
        "email": user.email,
        "name": user.name,
        "role": user.role,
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
    """Adds a token JTI to the revocation blacklist and prunes expired entries."""
    now_ts = int(time.time())
    expired = [k for k, v in _REVOKED_TOKENS.items() if v < now_ts]
    for k in expired:
        _REVOKED_TOKENS.pop(k, None)
    _REVOKED_TOKENS[jti] = exp


def decode_and_verify_token(token: str) -> Dict[str, Any]:
    """
    Decodes and validates an HS256 JWT token, checking signature integrity, expiration, and revocation.
    Raises HTTPException(401) if invalid, expired, or revoked.
    """
    if not token or token.count(".") != 2:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token de autenticação malformado ou ausente.",
            headers={"WWW-Authenticate": "Bearer"}
        )

    header_b64, payload_b64, sig_b64 = token.split(".")
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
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
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Payload do token inválido.",
            headers={"WWW-Authenticate": "Bearer"}
        )

    now_ts = int(time.time())
    exp = int(payload.get("exp", 0))
    if exp <= now_ts:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Sessão expirada. Faça login novamente.",
            headers={"WWW-Authenticate": "Bearer"}
        )

    jti = payload.get("jti")
    if jti and jti in _REVOKED_TOKENS:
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
    Allows seamless switching between InMemoryUserRepository (local/testing)
    and S3UserRepository (production Amazon S3 bucket storage).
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
        email_norm = email.strip().lower()
        now_iso = datetime.now(timezone.utc).isoformat()
        encrypted_toks = encrypt_sensitive_data(json.dumps(oauth_tokens or {})) if oauth_tokens is not None else None

        existing = await self.get_user_by_email(email_norm)
        if existing is None and oauth_sub:
            for candidate in await self.list_users():
                if candidate.auth_provider == provider and candidate.oauth_sub == oauth_sub:
                    existing = candidate
                    break

        if existing is not None:
            updated = existing.model_copy(
                update={
                    "name": name or existing.name,
                    "auth_provider": provider if existing.auth_provider in ("local", provider) else existing.auth_provider,
                    "oauth_sub": oauth_sub or existing.oauth_sub,
                    "avatar_url": avatar_url or existing.avatar_url,
                    "encrypted_oauth_tokens": encrypted_toks if encrypted_toks is not None else existing.encrypted_oauth_tokens,
                    "last_login_at": now_iso,
                    "updated_at": now_iso,
                }
            )
            return await self.update_user(updated)

        role_norm = (role or "operator").strip().lower()
        if role_norm not in ALLOWED_ROLES:
            role_norm = "operator"

        new_user = UserRecord(
            user_id=f"usr-{uuid.uuid4().hex[:12]}",
            email=email_norm,
            name=name.strip() or email_norm.split("@")[0],
            password_hash="",
            role=role_norm,
            auth_provider=provider,
            oauth_sub=oauth_sub,
            avatar_url=avatar_url,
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
    Pre-seeded with a default operator account so local development and CI tests
    work out of the box without requiring live AWS S3 credentials.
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


class S3UserRepository(UserRepository):
    """
    Amazon S3 Adapter for UserRepository.
    Object Layout Contract (for AWS S3 Infrastructure Integration):
      - User Record: s3://<bucket>/<prefix>/users/by-id/<user_id>.json
      - Email Index: s3://<bucket>/<prefix>/users/by-email/<email_sha256>.json
    Includes automatic graceful fallback to InMemoryUserRepository when S3 credentials
    or bucket policies are not yet active in the local environment.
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
        self.fallback = fallback_repo or InMemoryUserRepository(seed_default=True)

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
                resp = await asyncio.to_thread(
                    self.s3_client.get_object,
                    Bucket=self.bucket_name,
                    Key=self._user_key(user_id)
                )
                raw = resp["Body"].read().decode("utf-8")
                return UserRecord(**json.loads(raw))
            except Exception as exc:
                logger.debug(f"S3 get_user_by_id('{user_id}') fallback: {exc}")
        return await self.fallback.get_user_by_id(user_id)

    async def get_user_by_email(self, email: str) -> Optional[UserRecord]:
        email_norm = email.strip().lower()
        if self.s3_client is not None:
            try:
                idx_resp = await asyncio.to_thread(
                    self.s3_client.get_object,
                    Bucket=self.bucket_name,
                    Key=self._email_index_key(email_norm)
                )
                idx_data = json.loads(idx_resp["Body"].read().decode("utf-8"))
                user_id = idx_data.get("user_id")
                if user_id:
                    return await self.get_user_by_id(user_id)
            except Exception as exc:
                logger.debug(f"S3 get_user_by_email('{email_norm}') fallback: {exc}")
        return await self.fallback.get_user_by_email(email_norm)

    async def create_user(self, user: UserRecord) -> UserRecord:
        # Always keep local fallback synchronized for read-your-writes consistency
        created = await self.fallback.create_user(user)
        if self.s3_client is not None:
            try:
                user_bytes = json.dumps(created.model_dump(), indent=2).encode("utf-8")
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
                    ContentType="application/json"
                )
                await asyncio.to_thread(
                    self.s3_client.put_object,
                    Bucket=self.bucket_name,
                    Key=self._email_index_key(created.email),
                    Body=index_bytes,
                    ContentType="application/json"
                )
            except Exception as exc:
                logger.warning(f"S3 create_user persistence fallback (stored in memory): {exc}")
        return created

    async def update_user(self, user: UserRecord) -> UserRecord:
        updated = await self.fallback.update_user(user)
        if self.s3_client is not None:
            try:
                user_bytes = json.dumps(updated.model_dump(), indent=2).encode("utf-8")
                await asyncio.to_thread(
                    self.s3_client.put_object,
                    Bucket=self.bucket_name,
                    Key=self._user_key(updated.user_id),
                    Body=user_bytes,
                    ContentType="application/json"
                )
            except Exception as exc:
                logger.warning(f"S3 update_user persistence fallback: {exc}")
        return updated

    async def list_users(self) -> List[UserRecord]:
        return await self.fallback.list_users()


# Initialize Singleton Repository Instance
_memory_repo = InMemoryUserRepository(seed_default=True)
if AUTH_STORAGE_BACKEND == "s3":
    try:
        import boto3
        _s3_auth_client = boto3.client("s3", region_name=AWS_REGION)
    except Exception:
        _s3_auth_client = None
    user_repository: UserRepository = S3UserRepository(
        bucket_name=AUTH_S3_BUCKET,
        prefix=AUTH_S3_PREFIX,
        s3_client=_s3_auth_client,
        fallback_repo=_memory_repo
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


def require_roles(*roles: str):
    allowed = {r.strip().lower() for r in roles}

    async def _role_guard(current_user: UserRecord = Depends(get_current_active_user)) -> UserRecord:
        if (current_user.role or "").strip().lower() not in allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Acesso negado: perfil '{current_user.role}' não possui permissão para este recurso."
            )
        return current_user

    return _role_guard


def require_scopes(*scopes: str):
    async def _scope_guard(current_user: UserRecord = Depends(get_current_active_user)) -> UserRecord:
        missing = [s for s in scopes if not has_scope(current_user, s)]
        if missing:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Permissão insuficiente. Escopos requeridos: {', '.join(missing)}."
            )
        return current_user

    return _scope_guard


# -----------------------------------------------------------------------------
# FastAPI Dependencies for Route Protection
# -----------------------------------------------------------------------------
def _extract_bearer_token(authorization: Optional[str], request: Optional[Request] = None) -> Optional[str]:
    if authorization:
        parts = authorization.strip().split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            return parts[1].strip()
    return None


async def get_current_user(
    request: Request,
    authorization: Optional[str] = Header(default=None),
    repo: UserRepository = Depends(get_user_repository)
) -> UserRecord:
    """
    Mandatory authentication dependency.
    Verifies Bearer JWT token and resolves the active UserRecord from UserRepository.
    """
    token = _extract_bearer_token(authorization, request)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Autenticação necessária. Envie o cabeçalho Authorization: Bearer <token>.",
            headers={"WWW-Authenticate": "Bearer"}
        )

    payload = decode_and_verify_token(token)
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
    response: Response,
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

    existing = await repo.get_user_by_email(email_norm)
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"O e-mail '{email_norm}' já está cadastrado no sistema."
        )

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

    created = await repo.create_user(new_user)
    token, expires_in, expires_at, _ = create_access_token(created)

    response.set_cookie(
        key="luminapv_token",
        value=token,
        httponly=True,
        max_age=expires_in,
        samesite="lax"
    )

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
    updated = await repo.update_user(user)

    token, expires_in, expires_at, _ = create_access_token(updated)
    response.set_cookie(
        key="luminapv_token",
        value=token,
        httponly=True,
        max_age=expires_in,
        samesite="lax"
    )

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

    payload = decode_and_verify_token(token)
    jti = payload.get("jti")
    exp = int(payload.get("exp", int(time.time()) + 3600))
    if jti:
        revoke_token(jti, exp)

    response.delete_cookie("luminapv_token")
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
    users = await repo.list_users()
    return {
        "status": "healthy",
        "storage_backend": repo.backend_name,
        "s3_bucket_target": AUTH_S3_BUCKET,
        "s3_key_prefix": AUTH_S3_PREFIX,
        "jwt_algorithm": JWT_ALGORITHM,
        "password_kdf": f"PBKDF2-HMAC-SHA256 ({PBKDF2_ITERATIONS} iterations)",
        "enforce_protected_routes": AUTH_ENFORCE_PROTECTED_ROUTES,
        "oauth_providers": ["github", "google"],
        "oauth_mock_enabled": _is_oauth_mock_enabled(),
        "registered_operators_count": len(users)
    }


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


def _is_oauth_mock_enabled() -> bool:
    raw = os.getenv("OAUTH_MOCK_ENABLED")
    if raw is not None:
        return raw.strip().lower() in ("true", "1", "yes", "on")
    return OAUTH_MOCK_ENABLED


async def _get_oauth_redis_client() -> Optional[Any]:
    global _OAUTH_REDIS_CLIENT
    if _OAUTH_REDIS_CLIENT is not None:
        return _OAUTH_REDIS_CLIENT
    try:
        import redis.asyncio as aioredis
        _OAUTH_REDIS_CLIENT = aioredis.from_url(
            REDIS_URL,
            decode_responses=True,
            socket_connect_timeout=0.5,
            socket_timeout=0.5,
        )
        return _OAUTH_REDIS_CLIENT
    except Exception:
        return None


def _validate_oauth_provider(provider: str) -> str:
    prov = (provider or "").strip().lower()
    if prov not in SUPPORTED_OAUTH_PROVIDERS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Provedor OAuth '{provider}' não suportado. Utilize: github ou google."
        )
    return prov


async def save_oauth_state(state_token: str, payload: Dict[str, Any], ttl_seconds: int = OAUTH_STATE_TTL_SECONDS) -> None:
    _OAUTH_STATES[state_token] = payload
    client = await _get_oauth_redis_client()
    if client is not None:
        try:
            await client.set(f"luminapv:oauth:state:{state_token}", json.dumps(payload), ex=ttl_seconds)
        except Exception as exc:
            logger.debug(f"Redis OAuth state fallback for '{state_token}': {exc}")


async def consume_oauth_state(state_token: str, expected_provider: str) -> Dict[str, Any]:
    if not state_token or not state_token.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Parâmetro OAuth 'state' ausente (proteção anti-CSRF)."
        )

    state_data: Optional[Dict[str, Any]] = _OAUTH_STATES.pop(state_token, None)
    client = await _get_oauth_redis_client()
    if client is not None:
        redis_key = f"luminapv:oauth:state:{state_token}"
        try:
            raw = await client.get(redis_key)
            if raw is not None:
                await client.delete(redis_key)
                if state_data is None:
                    state_data = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
        except Exception as exc:
            logger.debug(f"Redis OAuth consume fallback for '{state_token}': {exc}")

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

    if float(state_data.get("expires_at", 0)) <= time.time():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Sessão de autorização OAuth expirada. Reinicie o fluxo de login."
        )

    return state_data


def _provider_client_credentials(provider: str) -> Tuple[str, str]:
    if provider == "github":
        cid = os.getenv("GITHUB_CLIENT_ID") or GITHUB_CLIENT_ID
        csec = os.getenv("GITHUB_CLIENT_SECRET") or GITHUB_CLIENT_SECRET
        return cid, csec
    cid = os.getenv("GOOGLE_CLIENT_ID") or GOOGLE_CLIENT_ID
    csec = os.getenv("GOOGLE_CLIENT_SECRET") or GOOGLE_CLIENT_SECRET
    return cid, csec


async def _exchange_oauth_code_with_provider(
    provider: str,
    code: str,
    state_data: Dict[str, Any],
) -> Dict[str, Any]:
    mock_enabled = _is_oauth_mock_enabled()
    client_id, client_secret = _provider_client_credentials(provider)

    if mock_enabled or (code.startswith("mock_") and not client_secret):
        tag = hashlib.sha256(f"{provider}:{state_data.get('mock_email') or code}".encode("utf-8")).hexdigest()[:8]
        default_email = (
            f"github.operator+{tag}@luminapv.local"
            if provider == "github"
            else f"google.operator+{tag}@luminapv.local"
        )
        email = (state_data.get("mock_email") or default_email).strip().lower()
        name = (state_data.get("mock_name") or (f"Operador {provider.capitalize()} {tag[:4].upper()}")).strip()
        role = (state_data.get("mock_role") or "operator").strip().lower()
        sub = f"{provider}-sub-{hashlib.sha256(email.encode('utf-8')).hexdigest()[:10]}"
        avatar = f"https://avatars.luminapv.local/{provider}/{sub}.png"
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
            "avatar_url": avatar,
            "role": role,
            "tokens": tokens,
        }

    cfg = SUPPORTED_OAUTH_PROVIDERS[provider]
    redirect_uri = state_data.get("redirect_uri") or f"{OAUTH_REDIRECT_BASE_URL}/api/v1/auth/oauth/{provider}/callback"
    code_verifier = state_data.get("code_verifier", "")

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
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Falha ao trocar authorization code com {provider}."
            )
        tok_json = token_resp.json()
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

        email = (profile.get("email") or "").strip().lower()
        if provider == "github" and not email and "emails_url" in cfg:
            emails_resp = await http_c.get(
                cfg["emails_url"],
                headers={"Authorization": f"Bearer {access_tok}", "Accept": "application/json"},
            )
            if emails_resp.status_code == 200:
                emails_list = emails_resp.json()
                verified = [e for e in emails_list if e.get("verified")]
                primary = [e for e in verified if e.get("primary")]
                chosen = (primary or verified or emails_list or [{}])[0]
                email = (chosen.get("email") or "").strip().lower()

        if not email:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Não foi possível obter um e-mail verificado do provedor {provider}."
            )

        oauth_sub = str(profile.get("sub") or profile.get("id") or "")
        name = str(profile.get("name") or profile.get("login") or email.split("@")[0])
        avatar_url = profile.get("picture") or profile.get("avatar_url")
        return {
            "oauth_sub": oauth_sub,
            "email": email,
            "name": name,
            "avatar_url": avatar_url,
            "role": "operator",
            "tokens": tok_json,
        }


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
    redirect: bool = Query(default=False),
    ui_redirect: bool = Query(default=False),
    mock_email: Optional[str] = Query(default=None),
    mock_name: Optional[str] = Query(default=None),
    mock_role: Optional[str] = Query(default=None),
):
    prov = _validate_oauth_provider(provider)
    cfg = SUPPORTED_OAUTH_PROVIDERS[prov]
    client_id, _ = _provider_client_credentials(prov)
    base_url = str(request.base_url).rstrip("/") if request and request.base_url else OAUTH_REDIRECT_BASE_URL
    if "testserver" in base_url:
        base_url = OAUTH_REDIRECT_BASE_URL
    redirect_uri = f"{base_url}/api/v1/auth/oauth/{prov}/callback"

    state_token = secrets.token_urlsafe(24)
    code_verifier = secrets.token_urlsafe(48)
    code_challenge = _b64url_encode(hashlib.sha256(code_verifier.encode("ascii")).digest())
    now_ts = time.time()

    state_payload = {
        "provider": prov,
        "code_verifier": code_verifier,
        "code_challenge": code_challenge,
        "redirect_uri": redirect_uri,
        "ui_redirect": bool(ui_redirect),
        "mock_email": mock_email,
        "mock_name": mock_name,
        "mock_role": mock_role,
        "created_at": now_ts,
        "expires_at": now_ts + OAUTH_STATE_TTL_SECONDS,
    }
    await save_oauth_state(state_token, state_payload, ttl_seconds=OAUTH_STATE_TTL_SECONDS)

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
    mock_enabled = _is_oauth_mock_enabled()
    mock_callback_url = (
        f"/api/v1/auth/oauth/{prov}/callback?{urlencode({'code': f'mock_{prov}_{secrets.token_hex(6)}', 'state': state_token})}"
        if mock_enabled else None
    )

    if redirect:
        target = mock_callback_url if (mock_enabled and mock_callback_url) else authorization_url
        return RedirectResponse(url=target, status_code=status.HTTP_302_FOUND)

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
    code: str = Query(..., min_length=1),
    state: str = Query(..., min_length=1),
    repo: UserRepository = Depends(get_user_repository),
):
    prov = _validate_oauth_provider(provider)
    state_data = await consume_oauth_state(state, expected_provider=prov)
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
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Conta de operador desativada. Contate o administrador."
        )

    token, expires_in, expires_at, _ = create_access_token(user)
    response.set_cookie(
        key="luminapv_token",
        value=token,
        httponly=True,
        max_age=expires_in,
        samesite="lax",
    )

    if state_data.get("ui_redirect") and "application/json" not in request.headers.get("accept", ""):
        redir = RedirectResponse(url=f"/#oauth_token={token}", status_code=status.HTTP_302_FOUND)
        redir.set_cookie(key="luminapv_token", value=token, httponly=True, max_age=expires_in, samesite="lax")
        return redir

    logger.info(f"OAuth2 login ({prov}) efetuado: {user.email} (id={user.user_id})")
    return AuthTokenResponse(
        access_token=token,
        token_type="Bearer",
        expires_in=expires_in,
        expires_at=expires_at,
        user=to_public_dto(user, repo),
    )
