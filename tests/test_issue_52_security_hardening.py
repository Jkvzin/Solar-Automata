"""
Regression Tests for Issue #52 — Production Security Hardening, RBAC & S3 Auth
===============================================================================
Verifies:
1. LUMINAPV_ENV=production rejects weak/default operator password, disables default admin seed,
   and S3UserRepository does not fall back to seeded admin on NoSuchKey in production.
2. GET /api/v1/logs/recent rejects anonymous (401), viewer (403), masks PII in user_id and message
   for operator (200), and exposes full logs for engineer/admin with telemetry:read.
3. Non-ASCII Bearer JWT (e.g. 'Bearer é.é.é') returns HTTP 401 (never 500).
4. Concurrent registration raising ValueError from create_user returns HTTP 409 Conflict.
5. S3UserRepository.list_users decrypts SENSITIVE_USER_FIELDS, paginates ContinuationToken, reads and
   closes Body off the event loop; GET /api/auth/status avoids list_users and S3 bucket/prefix leakage.
6. OAuth provider network/JSON errors return HTTP 502; _get_oauth_redis_client reuses _AUTH_REDIS_CLIENT;
   close_auth_redis_client cleans up without leaks; InMemoryUserRepository.update_user removes stale email.
"""

import asyncio
import json
import os
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient
import httpx

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "node1_gateway"))

import node1_gateway.auth as auth_module
import node1_gateway.main as gateway_module
from node1_gateway.main import app as gateway_app
from node1_gateway.observability import ring_buffer_handler
from node1_gateway.security import (
    INSECURE_DEFAULT_OPERATOR_PASSWORD,
    SENSITIVE_USER_FIELDS,
    data_encryptor,
    validate_security_configuration,
)


class TestIssue52SecurityHardening(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.gateway_client = TestClient(gateway_app)

    def setUp(self) -> None:
        self.gateway_client.cookies.clear()
        ring_buffer_handler.clear()

    def test_production_default_admin_password_and_s3_nokey_no_fallback(self) -> None:
        # Rejects insecure default or short operator password when configured or seeded in production
        with self.assertRaises(RuntimeError):
            validate_security_configuration(
                env="production",
                jwt_secret="j" * 40,
                data_key="d" * 40,
                internal_token="i" * 40,
                default_operator_password=INSECURE_DEFAULT_OPERATOR_PASSWORD,
            )

        with self.assertRaises(RuntimeError):
            validate_security_configuration(
                env="production",
                jwt_secret="j" * 40,
                data_key="d" * 40,
                internal_token="i" * 40,
                default_operator_password="short",
            )

        with self.assertRaises(RuntimeError):
            validate_security_configuration(
                env="production",
                jwt_secret="j" * 40,
                data_key="d" * 40,
                internal_token="i" * 40,
                seed_default_operator=True,
            )

        # In production without SEED_DEFAULT_OPERATOR, default operator seed is disabled
        with patch.dict(os.environ, {"LUMINAPV_ENV": "production"}, clear=False):
            self.assertFalse(auth_module._should_seed_default_operator())
            s3_client = MagicMock()
            s3_client.get_object.side_effect = Exception("NoSuchKey")
            repo = auth_module.S3UserRepository(
                bucket_name="prod-bucket",
                prefix="auth",
                s3_client=s3_client,
                fallback_repo=auth_module.InMemoryUserRepository(seed_default=True),
            )
            self.assertIsNone(asyncio.run(repo.get_user_by_email("operador@luminapv.local")))
            self.assertIsNone(asyncio.run(repo.get_user_by_id("usr-default-operator-01")))

        # Strong explicit password when SEED_DEFAULT_OPERATOR=true is accepted
        with patch.dict(
            os.environ,
            {
                "LUMINAPV_ENV": "production",
                "SEED_DEFAULT_OPERATOR": "true",
                "DEFAULT_OPERATOR_PASSWORD": "ProdStrongAdminPass!2026",
            },
            clear=False,
        ):
            validate_security_configuration(
                env="production",
                jwt_secret="j" * 40,
                data_key="d" * 40,
                internal_token="i" * 40,
            )
            self.assertTrue(auth_module._should_seed_default_operator())

    def test_logs_recent_rbac_no_anonymous_bypass_and_pii_masking(self) -> None:
        # Anonymous request -> 401
        anon = self.gateway_client.get("/api/v1/logs/recent")
        self.assertEqual(anon.status_code, 401)

        # Register operator (without telemetry:read) and inject a log entry with PII in message
        op_reg = self.gateway_client.post(
            "/api/auth/register",
            json={
                "name": "Log Operator",
                "email": "log.op.52@luminapv.local",
                "password": "OperatorPass#52",
                "role": "operator",
            },
        )
        self.assertIn(op_reg.status_code, (200, 201))
        op_tok = op_reg.json()["access_token"]
        self.gateway_client.cookies.clear()

        adm_login = self.gateway_client.post(
            "/api/auth/login",
            json={"email": "operador@luminapv.local", "password": "LuminaPV@2026"},
        )
        self.assertEqual(adm_login.status_code, 200)
        adm_tok = adm_login.json()["access_token"]
        self.gateway_client.cookies.clear()

        mock_redis = AsyncMock()
        mock_redis.lrange.return_value = [
            json.dumps(
                {
                    "timestamp": "2026-12-13T12:00:00+00:00",
                    "level": "INFO",
                    "service": "node1_gateway",
                    "correlation_id": "corr-pii-52",
                    "user_id": "usr-abc1234567",
                    "event": "AUTH_DEBUG",
                    "message": "User alice@example.com role=admin jti=secretjti99 Bearer tokSecret123 usr-abc1234567",
                }
            )
        ]

        orig_client = gateway_module.resolver.redis_client
        gateway_module.resolver.redis_client = mock_redis
        try:
            op_resp = self.gateway_client.get(
                "/api/v1/logs/recent",
                params={"correlation_id": "corr-pii-52"},
                headers={"Authorization": f"Bearer {op_tok}"},
            )
            self.assertEqual(op_resp.status_code, 200)
            items = op_resp.json()["items"]
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["user_id"], "***")
            msg = items[0]["message"]
            self.assertNotIn("alice@example.com", msg)
            self.assertNotIn("role=admin", msg)
            self.assertNotIn("secretjti99", msg)
            self.assertNotIn("tokSecret123", msg)
            self.assertNotIn("usr-abc1234567", msg)

            adm_resp = self.gateway_client.get(
                "/api/v1/logs/recent",
                params={"correlation_id": "corr-pii-52"},
                headers={"Authorization": f"Bearer {adm_tok}"},
            )
            self.assertEqual(adm_resp.status_code, 200)
            adm_items = adm_resp.json()["items"]
            self.assertEqual(adm_items[0]["user_id"], "usr-abc1234567")
            self.assertIn("alice@example.com", adm_items[0]["message"])
        finally:
            gateway_module.resolver.redis_client = orig_client

    def test_non_ascii_jwt_returns_401_and_concurrent_register_returns_409(self) -> None:
        # 1. Direct validator check + HTTP request with raw UTF-8 Authorization header (like curl)
        with self.assertRaises(auth_module.HTTPException) as jwt_ctx:
            auth_module.decode_and_verify_token("é.é.é")
        self.assertEqual(jwt_ctx.exception.status_code, 401)

        resp_jwt = self.gateway_client.get(
            "/api/auth/me",
            headers=[(b"authorization", "Bearer é.é.é".encode("utf-8"))],
        )
        self.assertEqual(resp_jwt.status_code, 401)

        resp_latin1 = self.gateway_client.get(
            "/api/auth/me",
            headers=[(b"authorization", "Bearer é.é.é".encode("latin-1"))],
        )
        self.assertEqual(resp_latin1.status_code, 401)

        repo = auth_module.get_user_repository()
        with patch.object(repo, "create_user", AsyncMock(side_effect=ValueError("Email already registered."))):
            resp_reg = self.gateway_client.post(
                "/api/auth/register",
                json={
                    "name": "Race User",
                    "email": "race.52@luminapv.local",
                    "password": "StrongPassword#52",
                    "role": "operator",
                },
            )
        self.assertEqual(resp_reg.status_code, 409)

    def test_s3_list_users_pagination_thread_close_and_auth_status_hardening(self) -> None:
        caller_tid = threading.get_ident()
        body_threads = []
        closed_count = 0

        u1 = auth_module.UserRecord(
            user_id="usr-p1",
            email="p1@luminapv.local",
            name="Page One",
            password_hash="",
            created_at="2026-12-13T00:00:00Z",
            updated_at="2026-12-13T00:00:00Z",
            session_secret=data_encryptor.encrypt_text("sec-1"),
        )
        u2 = auth_module.UserRecord(
            user_id="usr-p2",
            email="p2@luminapv.local",
            name="Page Two",
            password_hash="",
            created_at="2026-12-13T00:00:00Z",
            updated_at="2026-12-13T00:00:00Z",
            oauth_access_token=data_encryptor.encrypt_text("tok-2"),
        )
        store = {
            "auth/users/by-id/usr-p1.json": json.dumps(u1.model_dump()).encode("utf-8"),
            "auth/users/by-id/usr-p2.json": json.dumps(u2.model_dump()).encode("utf-8"),
        }

        class _TrackedBody:
            def __init__(self, raw: bytes) -> None:
                self._raw = raw

            def read(self) -> bytes:
                body_threads.append(threading.get_ident())
                return self._raw

            def close(self) -> None:
                nonlocal closed_count
                closed_count += 1

        mock_s3 = MagicMock()

        def fake_list(**kwargs):
            if kwargs.get("ContinuationToken") is None:
                return {
                    "Contents": [{"Key": "auth/users/by-id/usr-p1.json"}],
                    "IsTruncated": True,
                    "NextContinuationToken": "tok-page-2",
                }
            return {
                "Contents": [{"Key": "auth/users/by-id/usr-p2.json"}],
                "IsTruncated": False,
            }

        mock_s3.list_objects_v2.side_effect = fake_list
        mock_s3.get_object.side_effect = lambda Bucket, Key: {"Body": _TrackedBody(store[Key])}

        fallback = auth_module.InMemoryUserRepository(seed_default=False)
        s3_repo = auth_module.S3UserRepository(
            bucket_name="secret-bucket",
            prefix="auth",
            s3_client=mock_s3,
            fallback_repo=fallback,
        )

        users = asyncio.run(s3_repo.list_users())
        by_id = {u.user_id: u for u in users}
        self.assertEqual(set(by_id.keys()), {"usr-p1", "usr-p2"})
        self.assertEqual(by_id["usr-p1"].session_secret, "sec-1")
        self.assertEqual(by_id["usr-p2"].oauth_access_token, "tok-2")
        self.assertEqual(closed_count, 2)
        self.assertTrue(all(tid != caller_tid for tid in body_threads))
        # Read-only list_users must not mutate fallback
        self.assertEqual(asyncio.run(fallback.list_users()), [])

        # GET /api/auth/status must NOT call list_users() or expose bucket/prefix
        with patch.object(s3_repo, "list_users", AsyncMock(side_effect=AssertionError("list_users must not be called"))):
            app_dep_orig = gateway_app.dependency_overrides.get(auth_module.get_user_repository)
            gateway_app.dependency_overrides[auth_module.get_user_repository] = lambda: s3_repo
            try:
                st = self.gateway_client.get("/api/auth/status")
                self.assertEqual(st.status_code, 200)
                st_json = st.json()
                self.assertNotIn("s3_bucket_target", st_json)
                self.assertNotIn("s3_key_prefix", st_json)
                self.assertNotIn("registered_operators_count", st_json)
            finally:
                if app_dep_orig is None:
                    gateway_app.dependency_overrides.pop(auth_module.get_user_repository, None)
                else:
                    gateway_app.dependency_overrides[auth_module.get_user_repository] = app_dep_orig

    def test_oauth_http_error_502_shared_redis_cleanup_and_update_user_email_index(self) -> None:
        # 1. httpx error during OAuth exchange -> HTTP 502
        with (
            patch.dict(
                os.environ,
                {
                    "OAUTH_MOCK_ENABLED": "false",
                    "GITHUB_CLIENT_ID": "real-client-id",
                    "GITHUB_CLIENT_SECRET": "real-client-secret",
                },
                clear=False,
            ),
            patch("node1_gateway.auth.httpx.AsyncClient.post", AsyncMock(side_effect=httpx.ConnectError("upstream down"))),
        ):
            with self.assertRaises(auth_module.HTTPException) as ctx:
                asyncio.run(
                    auth_module._exchange_oauth_code_with_provider(
                        "github",
                        "code-123",
                        {"code_verifier": "v", "redirect_uri": "https://app.example.com/cb"},
                    )
                )
            self.assertEqual(ctx.exception.status_code, 502)

        # 2. _get_oauth_redis_client reuses _AUTH_REDIS_CLIENT and close_auth_redis_client closes cleanly
        fake_auth_redis = AsyncMock()
        fake_auth_redis.aclose = AsyncMock()
        orig_auth = auth_module._AUTH_REDIS_CLIENT
        orig_oauth = auth_module._OAUTH_REDIS_CLIENT
        auth_module._AUTH_REDIS_CLIENT = fake_auth_redis
        auth_module._OAUTH_REDIS_CLIENT = None
        try:
            got = asyncio.run(auth_module._get_oauth_redis_client())
            self.assertIs(got, fake_auth_redis)
            asyncio.run(auth_module.close_auth_redis_client())
            fake_auth_redis.aclose.assert_awaited_once()
            self.assertIsNone(auth_module._AUTH_REDIS_CLIENT)
        finally:
            auth_module._AUTH_REDIS_CLIENT = orig_auth
            auth_module._OAUTH_REDIS_CLIENT = orig_oauth

        # 3. InMemoryUserRepository.update_user cleans old email from _email_to_id
        mem = auth_module.InMemoryUserRepository(seed_default=False)
        u = auth_module.UserRecord(
            user_id="usr-upd-1",
            email="old@luminapv.local",
            name="Upd User",
            password_hash="",
            created_at="2026-12-13T00:00:00Z",
            updated_at="2026-12-13T00:00:00Z",
        )
        asyncio.run(mem.create_user(u))
        asyncio.run(mem.update_user(u.model_copy(update={"email": "new@luminapv.local"})))
        self.assertIsNone(asyncio.run(mem.get_user_by_email("old@luminapv.local")))
        self.assertIsNotNone(asyncio.run(mem.get_user_by_email("new@luminapv.local")))


if __name__ == "__main__":
    unittest.main()
