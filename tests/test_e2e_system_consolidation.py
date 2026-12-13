"""
End-to-End System Consolidation Suite (Issue #36)
===================================================
Covers the three integrated critical flows of LuminaPV:
  - Flow 1: OAuth 2.0 (GitHub & Google) PKCE, anti-CSRF, HttpOnly cookies, AES-256-GCM encryption, RBAC & Anti-IDOR
  - Flow 2: Real CV Bulk Inference (6x10, 6x12, 6x24 Half-Cut) + Cold S3 Restoration + Cache-Hit User Persistence
  - Flow 3: Worker Crash Failover, Leader Re-election, Lua Batch Idempotency & Correlation-ID Observability

Default mode runs against an in-process coordinated FastAPI cluster (Gateway + 2 Workers + FakeCoordinatorRedis).
Optional live mode against a running Docker Compose stack can be enabled via `E2E_LIVE_CLUSTER=true`.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import fnmatch
import io
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Optional
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import httpx

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "node1_gateway"))
sys.path.insert(0, str(ROOT_DIR / "node2_worker"))

import node1_gateway.auth as auth_module
import node1_gateway.main as gateway_module
from node1_gateway.observability import LOGS_REDIS_KEY, metrics_collector, ring_buffer_handler
import node2_worker.main as worker_module
from node2_worker.sqs_task_consumer import (
    WorkerTaskConsumer,
    _SHARED_LOCAL_BATCH_STORE,
    _SHARED_LOCAL_DLQ,
    _SHARED_LOCAL_INFLIGHT_TASKS,
    _SHARED_LOCAL_PROCESSING_QUEUES,
    _SHARED_LOCAL_QUEUE_METRICS,
    _SHARED_LOCAL_RAW_STORAGE,
    _SHARED_LOCAL_TASK_QUEUE,
)


class _FakeRedisPipeline:
    def __init__(self, redis_inst: "FakeCoordinatorRedis") -> None:
        self._redis = redis_inst
        self._ops: list[tuple[str, tuple[Any, ...]]] = []

    async def __aenter__(self) -> "_FakeRedisPipeline":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        return False

    def lpush(self, key: str, val: Any) -> "_FakeRedisPipeline":
        self._ops.append(("lpush", (key, val)))
        return self

    def ltrim(self, key: str, start: int, stop: int) -> "_FakeRedisPipeline":
        self._ops.append(("ltrim", (key, start, stop)))
        return self

    async def execute(self) -> list[Any]:
        results = []
        for op, args in self._ops:
            results.append(await getattr(self._redis, op)(*args))
        self._ops.clear()
        return results


class FakeCoordinatorRedis:
    """TTL-aware async Redis test double shared across Gateway and Workers."""

    def __init__(self) -> None:
        self.kv: dict[str, tuple[Any, Optional[float]]] = {}
        self.sets: dict[str, set[str]] = {}
        self.hashes: dict[str, dict[str, Any]] = {}
        self.lists: dict[str, list[Any]] = {}

    def _purge_if_expired(self, key: str) -> None:
        entry = self.kv.get(key)
        if entry is not None:
            _, exp = entry
            if exp is not None and exp <= time.time():
                self.kv.pop(key, None)

    def force_expire(self, key: str) -> None:
        self.kv.pop(key, None)

    def pipeline(self, transaction: bool = False) -> _FakeRedisPipeline:
        return _FakeRedisPipeline(self)

    async def ping(self) -> bool:
        return True

    async def get(self, key: str) -> Any:
        self._purge_if_expired(key)
        entry = self.kv.get(key)
        return entry[0] if entry is not None else None

    async def set(self, key: str, value: Any, ex: Optional[int] = None, nx: bool = False) -> bool:
        self._purge_if_expired(key)
        if nx and key in self.kv:
            return False
        exp = (time.time() + float(ex)) if ex is not None else None
        self.kv[key] = (value, exp)
        return True

    async def getdel(self, key: str) -> Any:
        self._purge_if_expired(key)
        entry = self.kv.pop(key, None)
        return entry[0] if entry is not None else None

    async def expire(self, key: str, seconds: int) -> bool:
        if key in self.kv:
            val, _ = self.kv[key]
            self.kv[key] = (val, time.time() + float(seconds))
            return True
        return key in self.sets

    async def exists(self, *keys: str) -> int:
        count = 0
        for k in keys:
            self._purge_if_expired(k)
            if (
                k in self.kv
                or bool(self.lists.get(k))
                or bool(self.sets.get(k))
                or bool(self.hashes.get(k))
            ):
                count += 1
        return count

    async def keys(self, pattern: str = "*") -> list[str]:
        for k in list(self.kv.keys()):
            self._purge_if_expired(k)
        all_keys = (
            set(self.kv.keys())
            | {k for k, lst in self.lists.items() if lst}
            | {k for k, s in self.sets.items() if s}
            | {k for k, h in self.hashes.items() if h}
        )
        return [k for k in all_keys if fnmatch.fnmatch(k, pattern)]

    async def delete(self, *keys: str) -> int:
        count = 0
        for k in keys:
            removed = False
            if k in self.kv:
                self.kv.pop(k, None)
                removed = True
            if k in self.lists:
                self.lists.pop(k, None)
                removed = True
            if k in self.sets:
                self.sets.pop(k, None)
                removed = True
            if k in self.hashes:
                self.hashes.pop(k, None)
                removed = True
            if removed:
                count += 1
        return count

    async def incr(self, key: str) -> int:
        self._purge_if_expired(key)
        cur = self.kv.get(key)
        nxt = (int(cur[0]) if cur is not None else 0) + 1
        self.kv[key] = (str(nxt), None)
        return nxt

    async def sadd(self, key: str, *values: str) -> int:
        s = self.sets.setdefault(key, set())
        before = len(s)
        for v in values:
            s.add(str(v))
        return len(s) - before

    async def srem(self, key: str, *values: str) -> int:
        s = self.sets.setdefault(key, set())
        removed = 0
        for v in values:
            if str(v) in s:
                s.remove(str(v))
                removed += 1
        return removed

    async def smembers(self, key: str) -> set[str]:
        return set(self.sets.get(key, set()))

    async def hset(self, key: str, field: str, val: Any) -> int:
        h = self.hashes.setdefault(key, {})
        is_new = field not in h
        h[field] = val
        return 1 if is_new else 0

    async def hdel(self, key: str, *fields: str) -> int:
        h = self.hashes.setdefault(key, {})
        removed = 0
        for f in fields:
            if f in h:
                h.pop(f, None)
                removed += 1
        return removed

    async def hgetall(self, key: str) -> dict[str, Any]:
        return dict(self.hashes.get(key, {}))

    async def rpush(self, key: str, val: Any) -> int:
        lst = self.lists.setdefault(key, [])
        lst.append(val)
        return len(lst)

    async def lpush(self, key: str, val: Any) -> int:
        lst = self.lists.setdefault(key, [])
        lst.insert(0, val)
        return len(lst)

    async def lpop(self, key: str) -> Any:
        lst = self.lists.get(key)
        if not lst:
            return None
        item = lst.pop(0)
        if not lst:
            self.lists.pop(key, None)
        return item

    async def lmove(
        self,
        first_list: str,
        second_list: str,
        src: str = "LEFT",
        dest: str = "RIGHT",
    ) -> Any:
        src_lst = self.lists.get(first_list)
        if not src_lst:
            return None
        src_side = (src or "LEFT").upper()
        dest_side = (dest or "RIGHT").upper()
        item = src_lst.pop() if src_side == "RIGHT" else src_lst.pop(0)
        if not src_lst:
            self.lists.pop(first_list, None)
        dst_lst = self.lists.setdefault(second_list, [])
        if dest_side == "LEFT":
            dst_lst.insert(0, item)
        else:
            dst_lst.append(item)
        return item

    async def rpoplpush(self, src: str, dst: str) -> Any:
        return await self.lmove(src, dst, "RIGHT", "LEFT")

    async def lindex(self, key: str, index: int) -> Any:
        lst = self.lists.get(key, [])
        if -len(lst) <= index < len(lst):
            return lst[index]
        return None

    async def lrange(self, key: str, start: int, stop: int) -> list[Any]:
        lst = self.lists.get(key, [])
        if stop == -1:
            return list(lst[start:])
        return list(lst[start: stop + 1])

    async def ltrim(self, key: str, start: int, stop: int) -> bool:
        lst = self.lists.get(key, [])
        trimmed = lst[start:] if stop == -1 else lst[start: stop + 1]
        if trimmed:
            self.lists[key] = trimmed
        else:
            self.lists.pop(key, None)
        return True

    async def llen(self, key: str) -> int:
        return len(self.lists.get(key, []))

    async def lrem(self, key: str, count: int, value: Any) -> int:
        lst = self.lists.get(key, [])
        removed = 0
        new_lst = []
        target_limit = abs(count)
        iter_items = reversed(lst) if count < 0 else lst
        for item in iter_items:
            if item == value and (count == 0 or removed < target_limit):
                removed += 1
            else:
                new_lst.append(item)
        if count < 0:
            new_lst.reverse()
        if new_lst:
            self.lists[key] = new_lst
        else:
            self.lists.pop(key, None)
        return removed

    async def eval(self, script: str, numkeys: int, *args: Any) -> Any:
        if "redis.call('GET', KEYS[1])" in script and "redis.call('DEL', KEYS[1])" in script and numkeys == 1:
            return await self.getdel(args[0])

        # LeaderElectionManager compare-and-renew Lua script
        if 'tostring(parsed["leader_id"] or "")' in script and 'redis.call("SET"' in script and numkeys == 1 and len(args) >= 5:
            leader_key, expected_node_id, expected_term_str, renew_payload, ttl_str = args[:5]
            raw = await self.get(leader_key)
            if not raw:
                return 0
            try:
                raw_s = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)
                parsed = json.loads(raw_s)
                if not isinstance(parsed, dict):
                    return 0
                if (
                    str(parsed.get("leader_id") or "") == str(expected_node_id)
                    and int(parsed.get("term", -1)) == int(expected_term_str)
                ):
                    await self.set(leader_key, renew_payload, ex=int(ttl_str))
                    return 1
            except Exception:
                return 0
            return 0

        # LeaderElectionManager compare-and-delete (step_down) Lua script
        if 'tostring(parsed["leader_id"] or "")' in script and 'redis.call("DEL"' in script and numkeys == 1 and len(args) >= 3:
            leader_key, expected_node_id, expected_term_str = args[:3]
            raw = await self.get(leader_key)
            if not raw:
                return 0
            raw_s = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)
            try:
                parsed = json.loads(raw_s)
                if isinstance(parsed, dict):
                    if str(parsed.get("leader_id") or "") == str(expected_node_id):
                        if str(expected_term_str) == "" or int(parsed.get("term", -1)) == int(expected_term_str):
                            await self.delete(leader_key)
                            return 1
                    return 0
            except Exception:
                pass
            if raw_s == str(expected_node_id):
                await self.delete(leader_key)
                return 1
            return 0

        if "processed_scan_ids" in script and numkeys >= 1 and len(args) >= 8:
            batch_key = args[0]
            scan_id, is_fail_str, res_json, err_msg, now_iso, uid, ttl_str = args[1:8]
            is_fail = is_fail_str == "1"
            raw = await self.get(batch_key)
            if raw:
                batch = json.loads(raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw)
            else:
                batch = {
                    "batch_id": batch_key.replace("luminapv:batch:", "", 1),
                    "user_id": uid or "anonymous",
                    "total_modules": 1,
                    "completed_modules": 0,
                    "failed_modules": 0,
                    "status": "PROCESSING",
                    "created_at": now_iso,
                    "results": [],
                    "errors": [],
                    "processed_scan_ids": {},
                }
            if uid and uid != "anonymous":
                batch["user_id"] = uid
            processed_map = batch.setdefault("processed_scan_ids", {})
            results_list = batch.setdefault("results", [])
            prev_state = processed_map.get(scan_id) if scan_id else None
            if scan_id and prev_state is not None:
                if not (prev_state == "failed" and not is_fail):
                    return (
                        raw.decode("utf-8")
                        if isinstance(raw, (bytes, bytearray))
                        else (raw if isinstance(raw, str) else json.dumps(batch))
                    )
                batch["failed_modules"] = max(0, int(batch.get("failed_modules", 0)) - 1)

            if scan_id:
                processed_map[scan_id] = "failed" if is_fail else "completed"
            if is_fail:
                batch["failed_modules"] = int(batch.get("failed_modules", 0)) + 1
                if err_msg:
                    batch.setdefault("errors", []).append(err_msg)
            else:
                batch["completed_modules"] = int(batch.get("completed_modules", 0)) + 1
                if res_json:
                    results_list.append(json.loads(res_json))
            batch["updated_at"] = now_iso
            total = int(batch.get("total_modules", 1))
            completed = int(batch.get("completed_modules", 0))
            failed = int(batch.get("failed_modules", 0))
            if (completed + failed) >= total and total > 0:
                batch["status"] = "COMPLETED_WITH_ERRORS" if failed > 0 else "COMPLETED"
            encoded = json.dumps(batch)
            await self.set(batch_key, encoded, ex=int(ttl_str or 86400))
            return encoded

        if numkeys >= 2 and len(args) >= 3:
            lock_key, hash_key, token = args[0], args[1], args[2]
            cur = await self.get(lock_key)
            if cur == token:
                await self.delete(lock_key)
                await self.hdel(hash_key, lock_key)
                return 1
        return 0

    async def close(self) -> None:
        return None


class _FakeS3Store:
    """In-memory S3 mock validating SSE-S3 AES256 and serving cold objects by key."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}
        self.meta: dict[tuple[str, str], dict[str, Any]] = {}

    def put_object(
        self,
        Bucket: str,
        Key: str,
        Body: bytes,
        ContentType: str = "application/octet-stream",
        **kwargs: Any,
    ) -> dict:
        self.objects[(Bucket, Key)] = Body if isinstance(Body, (bytes, bytearray)) else str(Body).encode("utf-8")
        self.meta[(Bucket, Key)] = {
            "sse": kwargs.get("ServerSideEncryption"),
            "last_modified": datetime.now(timezone.utc),
        }
        return {"ETag": '"mock-etag"', "ServerSideEncryption": kwargs.get("ServerSideEncryption")}

    def get_object(self, Bucket: str, Key: str) -> dict:
        if (Bucket, Key) not in self.objects:
            raise KeyError(Key)
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}

    def list_objects_v2(self, Bucket: str, Prefix: str = "") -> dict:
        contents = [
            {
                "Key": k,
                "LastModified": self.meta.get((Bucket, k), {}).get("last_modified", datetime.now(timezone.utc)),
            }
            for (b, k) in self.objects.keys()
            if b == Bucket and k.startswith(Prefix)
        ]
        return {"Contents": contents}

    def generate_presigned_url(self, ClientMethod: str, Params: dict, ExpiresIn: int = 3600) -> str:
        return f"https://{Params['Bucket']}.s3.us-east-2.amazonaws.com/{Params['Key']}?X-Amz-Expires={ExpiresIn}"


class TestE2ESystemConsolidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixtures_dir = ROOT_DIR / "tests" / "fixtures"
        cls.gateway_client = TestClient(gateway_module.app)
        cls.live_cluster = os.getenv("E2E_LIVE_CLUSTER", "false").lower() in ("true", "1", "yes")
        cls.live_url = os.getenv("E2E_GATEWAY_URL", "http://localhost:8080").rstrip("/")
        cls.verify_ssl = os.getenv("E2E_VERIFY_SSL", "false").lower() in ("true", "1", "yes")

    def setUp(self):
        self.fake_s3 = _FakeS3Store()
        self.mock_sqs = unittest.mock.MagicMock()
        self.mock_sqs.send_message.return_value = {"MessageId": "msg-e2e"}

        self._orig_s3 = gateway_module.s3_client
        self._orig_sqs = gateway_module.sqs_client
        self._orig_res_redis = gateway_module.resolver.redis_client
        self._orig_lock_redis = gateway_module.lock_manager.redis_client
        self._orig_oauth_redis = auth_module._OAUTH_REDIS_CLIENT
        self._orig_auth_redis = auth_module._AUTH_REDIS_CLIENT
        self._orig_worker_reg_redis = worker_module.registry.redis_client
        self._orig_ring_redis = ring_buffer_handler._redis_provider

        self._reset_shared_state()
        gateway_module.s3_client = self.fake_s3
        gateway_module.sqs_client = self.mock_sqs

    def tearDown(self):
        gateway_module.s3_client = self._orig_s3
        gateway_module.sqs_client = self._orig_sqs
        gateway_module.resolver.redis_client = self._orig_res_redis
        gateway_module.lock_manager.redis_client = self._orig_lock_redis
        auth_module._OAUTH_REDIS_CLIENT = self._orig_oauth_redis
        auth_module.set_auth_redis_client(self._orig_auth_redis)
        worker_module.registry.redis_client = self._orig_worker_reg_redis
        ring_buffer_handler.set_redis_provider(self._orig_ring_redis)
        self._reset_shared_state()

    def _reset_shared_state(self) -> None:
        self.gateway_client.cookies.clear()
        _SHARED_LOCAL_TASK_QUEUE.clear()
        _SHARED_LOCAL_RAW_STORAGE.clear()
        _SHARED_LOCAL_BATCH_STORE.clear()
        _SHARED_LOCAL_PROCESSING_QUEUES.clear()
        _SHARED_LOCAL_INFLIGHT_TASKS.clear()
        _SHARED_LOCAL_DLQ.clear()
        _SHARED_LOCAL_QUEUE_METRICS.clear()
        _SHARED_LOCAL_QUEUE_METRICS["recovered_tasks_count"] = 0
        auth_module._OAUTH_STATES.clear()
        auth_module._REVOKED_TOKENS.clear()
        auth_module._LOCAL_OAUTH_TOKEN_STORE.clear()
        auth_module._memory_repo._users_by_id.clear()
        auth_module._memory_repo._email_to_id.clear()
        auth_module._memory_repo._seed_default_operator()
        ring_buffer_handler.clear()
        metrics_collector.reset()
        worker_module._LOCAL_REPLICA_STORE.clear()
        asyncio.run(gateway_module.history_service.memory_repo.clear())

    @staticmethod
    def _build_oauth_httpx_mock(provider_responses: dict[str, dict[str, Any]]):
        class _FakeAsyncHttp:
            def __init__(self, *args, **kwargs):
                self._prov = "google"

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def post(self, url: str, **kwargs):
                self._prov = "github" if "github.com" in url else "google"
                return unittest.mock.MagicMock(
                    status_code=200,
                    json=lambda: {
                        "access_token": f"real_{self._prov}_tok_xyz",
                        "refresh_token": f"real_{self._prov}_ref_xyz",
                        "token_type": "Bearer",
                    },
                )

            async def get(self, url: str, **kwargs):
                if "api.github.com/user/emails" in url:
                    return unittest.mock.MagicMock(
                        status_code=200,
                        json=lambda: provider_responses["github_emails"],
                    )
                if "api.github.com/user" in url:
                    return unittest.mock.MagicMock(
                        status_code=200,
                        json=lambda: provider_responses["github_user"],
                    )
                return unittest.mock.MagicMock(
                    status_code=200,
                    json=lambda: provider_responses["google_user"],
                )

        return _FakeAsyncHttp

    def test_e2e_flow1_oauth2_security_rbac_and_user_isolation(self):
        """
        Flow 1: OAuth 2.0 (GitHub + Google) real handshake, default mock lockdown, CSRF state + cookie,
        HttpOnly cookie session exchange (zero JWT in URL), AES-256-GCM tokens, RBAC & Anti-IDOR.
        """
        if self.live_cluster:
            with httpx.Client(base_url=self.live_url, timeout=15.0, verify=self.verify_ssl) as client:
                ts = int(time.time() * 1000)
                r_a = client.post("/api/auth/register", json={
                    "name": "Live OpA", "email": f"live.opa.{ts}@luminapv.local", "password": "LivePassword!1", "role": "operator"
                })
                r_b = client.post("/api/auth/register", json={
                    "name": "Live OpB", "email": f"live.opb.{ts}@luminapv.local", "password": "LivePassword!1", "role": "operator"
                })
                client.cookies.clear()
                self.assertEqual(r_a.status_code, 201)
                self.assertEqual(r_b.status_code, 201)
                tok_a = r_a.json()["access_token"]
                tok_b = r_b.json()["access_token"]
                self.assertEqual(client.get("/api/v1/user/batches").status_code, 401)
                self.assertEqual(client.get("/api/v1/auth/users", headers={"Authorization": f"Bearer {tok_a}"}).status_code, 403)
                img_bytes = (self.fixtures_dir / "scan_module_6x10_pass.png").read_bytes()
                up = client.post(
                    "/api/v1/analyze/bulk",
                    files=[("files", ("live_opa.png", img_bytes, "image/png"))],
                    headers={"Authorization": f"Bearer {tok_a}"},
                )
                self.assertEqual(up.status_code, 202)
                bid = up.json()["batch_id"]
                self.assertEqual(client.get(f"/api/v1/batches/{bid}").status_code, 401)
                self.assertEqual(client.get(f"/api/v1/batches/{bid}", headers={"Authorization": f"Bearer {tok_b}"}).status_code, 403)
                self.assertEqual(client.post("/api/auth/logout", headers={"Authorization": f"Bearer {tok_b}"}).status_code, 200)
                self.assertEqual(client.get("/api/auth/me", headers={"Authorization": f"Bearer {tok_b}"}).status_code, 401)
                return

        coord_redis = FakeCoordinatorRedis()
        auth_module._OAUTH_REDIS_CLIENT = coord_redis
        auth_module.set_auth_redis_client(coord_redis)
        gateway_module.resolver.redis_client = coord_redis

        # 0. OAuth mock MUST be disabled by default; unconfigured /authorize fails fast with 503
        #    and with configured credentials mock_* code bypass still cannot forge a login
        with patch.dict(os.environ, {
            "OAUTH_MOCK_ENABLED": "false",
            "GITHUB_CLIENT_ID": "",
            "GITHUB_CLIENT_SECRET": "",
            "GOOGLE_CLIENT_ID": "",
            "GOOGLE_CLIENT_SECRET": "",
        }):
            self.assertEqual(
                self.gateway_client.get(
                    "/api/v1/auth/oauth/github/authorize",
                    params={"mock_email": "operador@luminapv.local", "mock_role": "admin"},
                ).status_code,
                503,
            )
            self.assertEqual(self.gateway_client.get("/api/v1/auth/oauth/google/authorize").status_code, 503)

        with patch.dict(os.environ, {
            "OAUTH_MOCK_ENABLED": "false",
            "GITHUB_CLIENT_ID": "Iv1.e2eprodgithub",
            "GITHUB_CLIENT_SECRET": "gh-prod-secret",
        }):
            default_gh = self.gateway_client.get(
                "/api/v1/auth/oauth/github/authorize",
                params={"mock_email": "operador@luminapv.local", "mock_role": "admin"},
            )
            self.assertEqual(default_gh.status_code, 200)
            self.assertFalse(default_gh.json()["mock_enabled"])
            self.assertIsNone(default_gh.json()["mock_callback_url"])
        self.assertEqual(
            self.gateway_client.get(
                "/api/v1/auth/oauth/github/callback",
                params={"code": "mock_bypass", "state": default_gh.json()["state"]},
            ).status_code,
            503,
        )

        # 1. Real OAuth 2.0 exchange with GitHub + Google (mocking upstream provider HTTP endpoints)
        provider_data = {
            "github_user": {"id": 1001, "login": "gh-opa", "name": "GitHub OpA", "avatar_url": "https://github.com/a.png"},
            "github_emails": [
                {"email": "unverified.opa@luminapv.local", "verified": False, "primary": False},
                {"email": "e2e.opa@luminapv.local", "verified": True, "primary": True},
            ],
            "google_user": {
                "sub": "google-sub-2002",
                "email": "e2e.opb@luminapv.local",
                "email_verified": True,
                "name": "Google OpB",
                "picture": "https://lh3.googleusercontent.com/b.png",
            },
        }
        FakeHttp = self._build_oauth_httpx_mock(provider_data)

        with patch.dict(os.environ, {
            "OAUTH_MOCK_ENABLED": "false",
            "GITHUB_CLIENT_ID": "Iv1.e2eprodgithub",
            "GITHUB_CLIENT_SECRET": "gh-prod-secret",
            "GOOGLE_CLIENT_ID": "1234567890-e2e.apps.googleusercontent.com",
            "GOOGLE_CLIENT_SECRET": "gg-prod-secret",
        }):
            with patch("node1_gateway.auth.httpx.AsyncClient", FakeHttp):
                gh_auth = self.gateway_client.get("/api/v1/auth/oauth/github/authorize", params={"ui_redirect": "true"})
                self.assertEqual(gh_auth.status_code, 200)
                gh_state = gh_auth.json()["state"]
                self.assertIn("code_challenge_method=S256", gh_auth.json()["authorization_url"])
                self.assertIsNotNone(asyncio.run(coord_redis.get(f"luminapv:oauth:state:{gh_state}")))

                # Cross-provider state attack blocked (github state passed to google callback)
                cross_prov_cb = self.gateway_client.get(
                    "/api/v1/auth/oauth/google/callback",
                    params={"code": "code-x", "state": gh_state},
                )
                self.assertEqual(cross_prov_cb.status_code, 400)
                self.assertIsNone(asyncio.run(coord_redis.get(f"luminapv:oauth:state:{gh_state}")))

                # Valid GitHub browser flow: redirects to /#oauth_login=success (no JWT in URL) + HttpOnly cookie
                gh_auth2 = self.gateway_client.get("/api/v1/auth/oauth/github/authorize", params={"ui_redirect": "true"}).json()
                cb_a = self.gateway_client.get(
                    "/api/v1/auth/oauth/github/callback",
                    params={"code": "gh-code-a", "state": gh_auth2["state"]},
                    headers={"Accept": "text/html"},
                    follow_redirects=False,
                )
                self.assertEqual(cb_a.status_code, 302)
                self.assertEqual(cb_a.headers.get("location"), "/#oauth_login=success")

                sess_a = self.gateway_client.get("/api/v1/auth/session")
                self.assertEqual(sess_a.status_code, 200)
                op_a = sess_a.json()
                tok_a = op_a["access_token"]
                uid_a = op_a["user"]["user_id"]
                self.assertEqual(op_a["user"]["email"], "e2e.opa@luminapv.local")
                self.assertEqual(op_a["user"]["auth_provider"], "github")

                # Verify AES-256-GCM encrypted OAuth tokens at rest
                rec_a = asyncio.run(auth_module.get_user_repository().get_user_by_email("e2e.opa@luminapv.local"))
                self.assertTrue(rec_a.encrypted_oauth_tokens.startswith("enc:v1:"))
                dec_a = json.loads(auth_module.decrypt_sensitive_data(rec_a.encrypted_oauth_tokens))
                self.assertEqual(dec_a["access_token"], "real_github_tok_xyz")

                # Cross-provider takeover collision with OpA's email on Google returns 409 Conflict
                provider_data["google_user"] = {
                    "sub": "google-colliding", "email": "e2e.opa@luminapv.local", "email_verified": True, "name": "Hijack"
                }
                gg_coll = self.gateway_client.get("/api/v1/auth/oauth/google/authorize").json()
                self.assertEqual(
                    self.gateway_client.get(
                        "/api/v1/auth/oauth/google/callback",
                        params={"code": "gg-coll", "state": gg_coll["state"]},
                        headers={"Accept": "application/json"},
                    ).status_code,
                    409,
                )

                # Unverified Google email rejected with 400
                provider_data["google_user"] = {
                    "sub": "google-unver", "email": "unver@luminapv.local", "email_verified": False, "name": "Unver"
                }
                gg_unv = self.gateway_client.get("/api/v1/auth/oauth/google/authorize").json()
                self.assertEqual(
                    self.gateway_client.get(
                        "/api/v1/auth/oauth/google/callback",
                        params={"code": "gg-unv", "state": gg_unv["state"]},
                        headers={"Accept": "application/json"},
                    ).status_code,
                    400,
                )

                # Valid Google Operator B login
                provider_data["google_user"] = {
                    "sub": "google-sub-2002", "email": "e2e.opb@luminapv.local", "email_verified": True, "name": "Google OpB"
                }
                gg_b = self.gateway_client.get("/api/v1/auth/oauth/google/authorize").json()
                cb_b = self.gateway_client.get(
                    "/api/v1/auth/oauth/google/callback",
                    params={"code": "gg-code-b", "state": gg_b["state"]},
                    headers={"Accept": "application/json"},
                )
                self.assertEqual(cb_b.status_code, 200)
                tok_b = cb_b.json()["access_token"]

        # Create Viewer + Admin accounts for RBAC verification
        self.gateway_client.cookies.clear()
        tok_viewer = self.gateway_client.post("/api/auth/register", json={
            "name": "E2E Viewer", "email": "e2e.viewer@luminapv.local", "password": "ViewerPassword!1", "role": "viewer"
        }).json()["access_token"]
        tok_admin = self.gateway_client.post("/api/auth/login", json={
            "email": auth_module.DEFAULT_OPERATOR_EMAIL, "password": auth_module.DEFAULT_OPERATOR_PASSWORD
        }).json()["access_token"]
        self.gateway_client.cookies.clear()

        # RBAC enforcement checks
        self.assertEqual(self.gateway_client.get("/api/v1/auth/users").status_code, 401)
        self.assertEqual(self.gateway_client.get("/api/v1/auth/users", headers={"Authorization": f"Bearer {tok_a}"}).status_code, 403)
        self.assertEqual(self.gateway_client.get("/api/v1/auth/users", headers={"Authorization": f"Bearer {tok_admin}"}).status_code, 200)
        self.assertEqual(self.gateway_client.post("/api/v1/cluster/election", headers={"Authorization": f"Bearer {tok_a}"}).status_code, 403)
        self.assertEqual(self.gateway_client.get("/api/v1/logs/recent", headers={"Authorization": f"Bearer {tok_viewer}"}).status_code, 403)

        img_bytes = (self.fixtures_dir / "scan_module_6x10_pass.png").read_bytes()
        self.assertEqual(
            self.gateway_client.post(
                "/api/v1/analyze/bulk",
                files=[("files", ("viewer.png", img_bytes, "image/png"))],
                headers={"Authorization": f"Bearer {tok_viewer}"},
            ).status_code,
            403,
        )

        # Operator A submits private batch; worker wired to same coord_redis & S3 completes it
        up_a = self.gateway_client.post(
            "/api/v1/analyze/bulk",
            files=[("files", ("opA_secret.png", img_bytes, "image/png"))],
            headers={"Authorization": f"Bearer {tok_a}"},
        )
        self.assertEqual(up_a.status_code, 202)
        batch_id = up_a.json()["batch_id"]

        consumer = WorkerTaskConsumer(node_id="worker-e2e-1", aws_ingestion_enabled=False, bucket_name=gateway_module.BUCKET_NAME)
        consumer.redis_client = coord_redis
        consumer._s3_client = self.fake_s3
        self.assertTrue(asyncio.run(consumer.poll_and_process_one()))

        # SSE-S3 AES256 enforced on all S3 writes & zero anonymous/* keys
        self.assertGreater(len(self.fake_s3.objects), 0)
        self.assertFalse(any(k.startswith("anonymous/") for (_, k) in self.fake_s3.objects.keys()))
        self.assertTrue(all(m.get("sse") == "AES256" for m in self.fake_s3.meta.values()))

        # Anti-IDOR checks: unauthenticated -> 401, OpB -> 403, OpA -> 200
        self.assertEqual(self.gateway_client.get(f"/api/v1/batches/{batch_id}").status_code, 401)
        self.assertEqual(self.gateway_client.get(f"/api/v1/batches/{batch_id}", headers={"Authorization": f"Bearer {tok_b}"}).status_code, 403)
        self.assertEqual(self.gateway_client.get(f"/api/v1/user/batches/{batch_id}", headers={"Authorization": f"Bearer {tok_b}"}).status_code, 403)
        self.assertEqual(self.gateway_client.get(f"/api/v1/user/batches/{batch_id}", headers={"Authorization": f"Bearer {tok_a}"}).status_code, 200)
        self.assertEqual(self.gateway_client.get("/api/v1/user/history", headers={"Authorization": f"Bearer {tok_b}"}).json()["total"], 0)
        self.assertGreaterEqual(self.gateway_client.get("/api/v1/user/history", headers={"Authorization": f"Bearer {tok_a}"}).json()["total"], 1)

        # Logout revokes JWT immediately
        self.assertEqual(self.gateway_client.post("/api/auth/logout", headers={"Authorization": f"Bearer {tok_b}"}).status_code, 200)
        self.assertEqual(self.gateway_client.get("/api/auth/me", headers={"Authorization": f"Bearer {tok_b}"}).status_code, 401)

    def test_e2e_flow2_full_inference_calibration_active_learning_and_user_persistence(self):
        """
        Flow 2: Real CV bulk inference (6x10 PASS, 6x12 FAIL, 6x24 Half-Cut 144 cells),
        stage_latencies_ms telemetry, cold S3 restoration after clearing memory & Redis caches,
        and cache-hit S3 persistence for secondary operators.
        """
        if self.live_cluster:
            with httpx.Client(base_url=self.live_url, timeout=30.0, verify=self.verify_ssl) as client:
                ts = int(time.time() * 1000)
                tok = client.post("/api/auth/register", json={
                    "name": "Live AI", "email": f"live.ai.{ts}@luminapv.local", "password": "LivePassword!1", "role": "operator"
                }).json()["access_token"]
                headers = {"Authorization": f"Bearer {tok}"}
                up = client.post(
                    "/api/v1/analyze/bulk",
                    files=[
                        ("files", ("scan_module_6x10_pass.png", (self.fixtures_dir / "scan_module_6x10_pass.png").read_bytes(), "image/png")),
                        ("files", ("scan_module_6x12_fail.png", (self.fixtures_dir / "scan_module_6x12_fail.png").read_bytes(), "image/png")),
                        ("files", ("halfcut_6x24_panel.webp", (self.fixtures_dir / "Electroluminescence+(EL)+Testing+for+PV+Modules.webp").read_bytes(), "image/webp")),
                    ],
                    headers=headers,
                )
                self.assertEqual(up.status_code, 202)
                bid = up.json()["batch_id"]
                b_data = {}
                deadline = time.time() + 60.0
                while time.time() < deadline:
                    b_data = client.get(f"/api/v1/batches/{bid}", headers=headers).json()
                    if b_data.get("status") == "COMPLETED":
                        break
                    time.sleep(1.0)
                self.assertEqual(b_data.get("status"), "COMPLETED")
                by_name = {m["filename"]: m for m in b_data["modules"]}
                self.assertEqual((by_name["scan_module_6x10_pass.png"]["rows"], by_name["scan_module_6x10_pass.png"]["cols"]), (6, 10))
                self.assertEqual((by_name["scan_module_6x12_fail.png"]["rows"], by_name["scan_module_6x12_fail.png"]["cols"]), (6, 12))
                self.assertEqual((by_name["halfcut_6x24_panel.webp"]["rows"], by_name["halfcut_6x24_panel.webp"]["cols"]), (6, 24))
                user_batches = client.get("/api/v1/user/batches", headers=headers)
                self.assertEqual(user_batches.status_code, 200)
                self.assertTrue(any(b["batch_id"] == bid for b in user_batches.json()["batches"]))
                sync = client.post("/api/v1/user/history/sync", json={"modules": b_data["modules"]}, headers=headers)
                self.assertEqual(sync.status_code, 200)
                self.assertGreaterEqual(client.get("/api/v1/user/history", headers=headers).json()["total"], 3)
                return

        coord_redis = FakeCoordinatorRedis()
        auth_module.set_auth_redis_client(coord_redis)
        gateway_module.resolver.redis_client = coord_redis
        worker_module.registry.redis_client = coord_redis

        op_a = self.gateway_client.post("/api/auth/register", json={
            "name": "AI Inspector A", "email": "e2e.ai.a@luminapv.local", "password": "AiPassword!123", "role": "operator"
        }).json()
        tok_a = op_a["access_token"]
        uid_a = op_a["user"]["user_id"]

        b_6x10 = (self.fixtures_dir / "scan_module_6x10_pass.png").read_bytes()
        b_6x12 = (self.fixtures_dir / "scan_module_6x12_fail.png").read_bytes()
        b_6x24 = (self.fixtures_dir / "Electroluminescence+(EL)+Testing+for+PV+Modules.webp").read_bytes()

        up = self.gateway_client.post(
            "/api/v1/analyze/bulk",
            files=[
                ("files", ("scan_module_6x10_pass.png", b_6x10, "image/png")),
                ("files", ("scan_module_6x12_fail.png", b_6x12, "image/png")),
                ("files", ("halfcut_6x24_panel.webp", b_6x24, "image/webp")),
            ],
            headers={"Authorization": f"Bearer {tok_a}"},
        )
        self.assertEqual(up.status_code, 202)
        batch_id = up.json()["batch_id"]

        consumer = WorkerTaskConsumer(
            node_id="worker-e2e-ai",
            aws_ingestion_enabled=False,
            bucket_name=gateway_module.BUCKET_NAME,
            replicator=worker_module.replicator,
        )
        consumer.redis_client = coord_redis
        consumer._s3_client = self.fake_s3
        for _ in range(3):
            self.assertTrue(asyncio.run(consumer.poll_and_process_one()))
        self.assertEqual(consumer.cache_hits, 0)

        poll = self.gateway_client.get(f"/api/v1/batches/{batch_id}", headers={"Authorization": f"Bearer {tok_a}"})
        self.assertEqual(poll.status_code, 200)
        b_data = poll.json()
        self.assertEqual(b_data["status"], "COMPLETED")
        self.assertEqual(b_data["completed_modules"], 3)

        by_name = {m["filename"]: m for m in b_data["modules"]}
        self.assertEqual((by_name["scan_module_6x10_pass.png"]["rows"], by_name["scan_module_6x10_pass.png"]["cols"]), (6, 10))
        self.assertEqual(by_name["scan_module_6x10_pass.png"]["status"], "PASS")
        self.assertEqual((by_name["scan_module_6x12_fail.png"]["rows"], by_name["scan_module_6x12_fail.png"]["cols"]), (6, 12))
        self.assertEqual(by_name["scan_module_6x12_fail.png"]["status"], "FAIL")
        self.assertEqual((by_name["halfcut_6x24_panel.webp"]["rows"], by_name["halfcut_6x24_panel.webp"]["cols"]), (6, 24))
        self.assertEqual(by_name["halfcut_6x24_panel.webp"]["total_cells"], 144)
        for mod in b_data["modules"]:
            stages = mod.get("stage_latencies_ms") or {}
            self.assertGreater(float(stages.get("total_module_ms", 0.0)), 0.0)

        # Cold S3 restoration proof: wipe memory_repo, shared batch store AND Redis batch keys!
        asyncio.run(gateway_module.history_service.memory_repo.clear())
        _SHARED_LOCAL_BATCH_STORE.clear()
        for k in list(coord_redis.kv.keys()):
            if k.startswith("luminapv:batch:"):
                coord_redis.kv.pop(k, None)
        coord_redis.sets.pop(f"luminapv:user:{uid_a}:batches", None)

        batches_cold = self.gateway_client.get("/api/v1/user/batches", headers={"Authorization": f"Bearer {tok_a}"})
        self.assertEqual(batches_cold.status_code, 200)
        cold_list = batches_cold.json()["batches"]
        self.assertTrue(any(b["batch_id"] == batch_id and b["status"] == "COMPLETED" and len(b["modules"]) == 3 for b in cold_list))

        hist_cold = self.gateway_client.get("/api/v1/user/history", headers={"Authorization": f"Bearer {tok_a}"})
        self.assertEqual(hist_cold.status_code, 200)
        self.assertEqual(hist_cold.json()["total"], 3)
        for h_item in hist_cold.json()["items"]:
            self.assertTrue(str(h_item.get("s3_report_key", "")).startswith(f"users/{uid_a}/reports/"))
            self.assertIn("X-Amz-Expires", h_item.get("presigned_url", ""))

        # Cache hit for a second operator MUST still write that operator's S3 batch/report/annotated scan
        op_b = self.gateway_client.post("/api/auth/register", json={
            "name": "AI Inspector B", "email": "e2e.ai.b@luminapv.local", "password": "AiPassword!123", "role": "operator"
        }).json()
        tok_b = op_b["access_token"]
        uid_b = op_b["user"]["user_id"]
        up_cache = self.gateway_client.post(
            "/api/v1/analyze/bulk",
            files=[("files", ("cached_copy_6x10.png", b_6x10, "image/png"))],
            headers={"Authorization": f"Bearer {tok_b}"},
        )
        self.assertEqual(up_cache.status_code, 202)
        bid_b = up_cache.json()["batch_id"]
        self.assertTrue(asyncio.run(consumer.poll_and_process_one()))
        self.assertGreaterEqual(consumer.cache_hits, 1)
        self.assertIn((gateway_module.BUCKET_NAME, f"users/{uid_b}/batches/{bid_b}.json"), self.fake_s3.objects)
        b_hist = self.gateway_client.get("/api/v1/user/history", headers={"Authorization": f"Bearer {tok_b}"}).json()
        self.assertEqual(b_hist["total"], 1)
        self.assertTrue(str(b_hist["items"][0].get("s3_annotated_key", "")).startswith(f"users/{uid_b}/scans/"))

    def test_e2e_flow3_worker_crash_failover_reaper_and_observability(self):
        """
        Flow 3: HTTP failover on unreachable worker, abrupt crash of Worker-1 (LEADER),
        Worker-2 automatic re-election (term > term1), Lua batch idempotency under duplicate delivery,
        eviction of dead Worker-1 in /health/detailed, Redis logs & multi-worker metrics.
        """
        if self.live_cluster:
            with httpx.Client(base_url=self.live_url, timeout=30.0, verify=self.verify_ssl) as client:
                cid = f"corr-live-flow3-{int(time.time())}"
                tok_admin = client.post("/api/auth/login", json={
                    "email": auth_module.DEFAULT_OPERATOR_EMAIL, "password": auth_module.DEFAULT_OPERATOR_PASSWORD
                }).json()["access_token"]
                headers = {"Authorization": f"Bearer {tok_admin}", "X-Correlation-ID": cid}
                h0 = client.get("/api/v1/health/detailed", headers=headers).json()
                self.assertTrue(h0["redis"]["connected"])
                self.assertGreaterEqual(h0["workers"]["count"], 1)
                elec = client.post("/api/v1/cluster/election?action=step_down", headers=headers)
                self.assertEqual(elec.status_code, 200)
                up = client.post(
                    "/api/v1/analyze/bulk",
                    files=[("files", ("live_obs.png", (self.fixtures_dir / "scan_module_6x10_pass.png").read_bytes(), "image/png"))],
                    headers=headers,
                )
                self.assertEqual(up.status_code, 202)
                bid = up.json()["batch_id"]
                last_status = None
                deadline = time.time() + 60.0
                while time.time() < deadline:
                    last_status = client.get(f"/api/v1/batches/{bid}", headers=headers).json().get("status")
                    if last_status == "COMPLETED":
                        break
                    time.sleep(1.0)
                self.assertEqual(last_status, "COMPLETED")
                logs = client.get("/api/v1/logs/recent", params={"correlation_id": cid, "limit": 50}, headers=headers).json()
                self.assertGreaterEqual(logs["total"], 1)
                met = client.get("/api/v1/metrics", headers=headers).json()
                self.assertGreater(met["inference_latency_ms"]["avg_ms"], 0.0)
                self.assertGreaterEqual(met["modules"]["processed_total"], 1)
                return

        coord_redis = FakeCoordinatorRedis()
        auth_module.set_auth_redis_client(coord_redis)
        gateway_module.resolver.redis_client = coord_redis
        ring_buffer_handler.set_redis_provider(lambda: coord_redis)
        ring_buffer_handler.clear()

        reg1 = worker_module.WorkerServiceRegistry()
        reg1.node_id = "worker-1"
        reg1.dns_name = "worker-1.luminapv.local"
        reg1.port = 8001
        reg1.redis_client = coord_redis

        reg2 = worker_module.WorkerServiceRegistry()
        reg2.node_id = "worker-2"
        reg2.dns_name = "worker-2.luminapv.local"
        reg2.port = 8002
        reg2.redis_client = coord_redis

        el1 = worker_module.LeaderElectionManager(reg1)
        el2 = worker_module.LeaderElectionManager(reg2)
        c1 = WorkerTaskConsumer(node_id="worker-1", aws_ingestion_enabled=False, bucket_name=gateway_module.BUCKET_NAME)
        c1.redis_client = coord_redis
        c1._s3_client = self.fake_s3
        c2 = WorkerTaskConsumer(node_id="worker-2", aws_ingestion_enabled=False, bucket_name=gateway_module.BUCKET_NAME)
        c2.redis_client = coord_redis
        c2._s3_client = self.fake_s3

        asyncio.run(reg1.register_heartbeat())
        asyncio.run(reg2.register_heartbeat())
        r1 = asyncio.run(el1.elect_or_renew())
        r2 = asyncio.run(el2.elect_or_renew())
        self.assertEqual(r1["role"], "LEADER")
        self.assertEqual(r2["role"], "FOLLOWER")
        term1 = r1["term"]

        # Verify Gateway HTTP failover skips unreachable worker-1 and delivers to worker-2 with X-Correlation-ID
        seen_headers: list[dict[str, str]] = []

        class _FailoverAsyncClient:
            async def post(self, url: str, files: Any, headers: Optional[dict[str, str]] = None):
                seen_headers.append(headers or {})
                if "worker-1" in url:
                    raise httpx.ConnectError("worker-1 crashed")
                return unittest.mock.MagicMock(status_code=200, json=lambda: {"status": "PASS", "processed_by_node": "worker-2"})

        with gateway_module.correlation_context(correlation_id="corr-e2e-http-failover"):
            fo_res = asyncio.run(
                gateway_module.dispatch_module_to_worker(
                    _FailoverAsyncClient(),
                    b"raw",
                    "fo.png",
                    "image/png",
                    target_worker_url="http://worker-1.luminapv.local:8001",
                    candidate_worker_urls=["http://worker-1.luminapv.local:8001", "http://worker-2.luminapv.local:8002"],
                )
            )
        self.assertEqual(fo_res["processed_by_node"], "worker-2")
        self.assertTrue(all(h.get("X-Correlation-ID") == "corr-e2e-http-failover" for h in seen_headers))

        img_a = (self.fixtures_dir / "scan_module_6x10_pass.png").read_bytes()
        img_b = (self.fixtures_dir / "scan_module_6x12_fail.png").read_bytes()
        cid = "corr-e2e-failover-flow3"

        up = self.gateway_client.post(
            "/api/v1/analyze/bulk",
            files=[
                ("files", ("crash_panel_1.png", img_a, "image/png")),
                ("files", ("crash_panel_2.png", img_b, "image/png")),
            ],
            headers={"X-Correlation-ID": cid},
        )
        self.assertEqual(up.status_code, 202)
        batch_id = up.json()["batch_id"]

        # Worker-1 atomically claims task 1 via LMOVE -> processing:worker-1 and crashes before processing it;
        # Worker-2 drains task 2 normally while task 1 stays orphaned with inflight metadata
        in_flight_raw = asyncio.run(c1._atomic_move_redis_task(coord_redis))
        self.assertIsNotNone(in_flight_raw)
        crashed_task = json.loads(in_flight_raw.decode("utf-8") if isinstance(in_flight_raw, (bytes, bytearray)) else in_flight_raw)
        asyncio.run(c1._register_inflight_task(crashed_task, use_redis=True))
        self.assertEqual(asyncio.run(coord_redis.llen("luminapv:queue:processing:worker-1")), 1)
        self.assertEqual(asyncio.run(coord_redis.exists(c1.inflight_key(crashed_task["scan_id"]))), 1)

        self.assertTrue(asyncio.run(c2.poll_and_process_one()))

        # Abrupt crash of worker-1: expire heartbeat and leader lease in Redis
        coord_redis.force_expire("luminapv:services:vision-worker:worker-1")
        coord_redis.force_expire("luminapv:leader")

        # Worker-2 detects lost leader, assumes leadership (term > term1), and reaps worker-1's orphaned task
        new_el = asyncio.run(el2.elect_or_renew())
        self.assertEqual(new_el["role"], "LEADER")
        self.assertEqual(new_el["leader_id"], "worker-2")
        self.assertGreater(new_el["term"], term1)

        reap_res = asyncio.run(c2.reap_orphaned_tasks())
        self.assertEqual(reap_res, {"inspected": 1, "requeued": 1, "moved_to_dlq": 0})
        self.assertEqual(asyncio.run(coord_redis.llen("luminapv:queue:processing:worker-1")), 0)
        self.assertEqual(asyncio.run(coord_redis.exists(c1.inflight_key(crashed_task["scan_id"]))), 0)
        self.assertEqual(asyncio.run(coord_redis.llen("luminapv:queue:tasks")), 1)
        recovered_raw = asyncio.run(coord_redis.lrange("luminapv:queue:tasks", 0, 0))[0]
        recovered_task = json.loads(recovered_raw.decode("utf-8") if isinstance(recovered_raw, (bytes, bytearray)) else recovered_raw)
        self.assertEqual(recovered_task["attempt"], 2)
        self.assertEqual(recovered_task["recovered_from_node"], "worker-1")
        self.assertEqual(recovered_task["recovered_by_leader"], "worker-2")

        # Worker-2 consumes the re-enqueued task via LMOVE and completes it
        self.assertTrue(asyncio.run(c2.poll_and_process_one()))

        # Simulate duplicate redelivery of same scan_id: Lua script MUST deduplicate and keep completed_modules == 2
        self.assertTrue(asyncio.run(c2.process_task_payload(recovered_task)))

        # Verify FakeCoordinatorRedis.eval mirrors COMPLETED_WITH_ERRORS + DLQ promotion ("failed" -> "completed")
        promo_bid = "batch-e2e-dlq-promo"
        asyncio.run(coord_redis.set(f"luminapv:batch:{promo_bid}", json.dumps({
            "batch_id": promo_bid,
            "user_id": "anonymous",
            "total_modules": 1,
            "completed_modules": 0,
            "failed_modules": 0,
            "status": "PROCESSING",
            "results": [],
            "errors": [],
            "processed_scan_ids": {},
        })))
        asyncio.run(c2.update_batch_tracker(promo_bid, None, is_failure=True, error_msg="dlq test", scan_id="scan-promo-1"))
        b_err = json.loads(asyncio.run(coord_redis.get(f"luminapv:batch:{promo_bid}")))
        self.assertEqual(b_err["status"], "COMPLETED_WITH_ERRORS")
        self.assertEqual(b_err["failed_modules"], 1)
        asyncio.run(c2.update_batch_tracker(promo_bid, {"scan_id": "scan-promo-1", "status": "PASS"}, is_failure=False, scan_id="scan-promo-1"))
        b_ok = json.loads(asyncio.run(coord_redis.get(f"luminapv:batch:{promo_bid}")))
        self.assertEqual(b_ok["status"], "COMPLETED")
        self.assertEqual(b_ok["failed_modules"], 0)
        self.assertEqual(b_ok["completed_modules"], 1)

        poll = self.gateway_client.get(f"/api/v1/batches/{batch_id}")
        self.assertEqual(poll.status_code, 200)
        b_data = poll.json()
        self.assertEqual(b_data["status"], "COMPLETED")
        self.assertEqual(b_data["completed_modules"], 2)
        self.assertEqual(b_data["failed_modules"], 0)
        self.assertEqual(len(b_data["modules"]), 2)
        scan_ids = [m.get("scan_id") for m in b_data["modules"]]
        self.assertEqual(len(scan_ids), len(set(scan_ids)))

        # Flush ring_buffer_handler local memory so GET /api/v1/logs/recent MUST reconstruct logs from Redis
        self.assertGreater(asyncio.run(coord_redis.llen(LOGS_REDIS_KEY)), 0)
        ring_buffer_handler.clear()

        self.assertEqual(
            self.gateway_client.get("/api/v1/logs/recent", params={"correlation_id": cid, "limit": 50}).status_code,
            401,
        )
        op_reg = self.gateway_client.post(
            "/api/auth/register",
            json={
                "name": "E2E Logs Op",
                "email": f"e2e.logs.{cid}@luminapv.local",
                "password": "OperatorPassword!2026",
                "role": "operator",
            },
        )
        if op_reg.status_code not in (200, 201):
            op_reg = self.gateway_client.post(
                "/api/auth/login",
                json={"email": f"e2e.logs.{cid}@luminapv.local", "password": "OperatorPassword!2026"},
            )
        op_hdr = {"Authorization": f"Bearer {op_reg.json()['access_token']}"}
        self.gateway_client.cookies.clear()

        logs = self.gateway_client.get(
            "/api/v1/logs/recent",
            params={"correlation_id": cid, "limit": 50},
            headers=op_hdr,
        ).json()
        services_seen = {it.get("service") for it in logs["items"]}
        events_seen = {it.get("event") for it in logs["items"]}
        self.assertIn("node1_gateway", services_seen)
        self.assertIn("node2_worker", services_seen)
        self.assertIn("BATCH_INGESTED", events_seen)
        self.assertIn("TASK_COMPLETED", events_seen)

        # Strict telemetry & health assertions (dead worker-1 MUST NOT be listed)
        metrics = self.gateway_client.get("/api/v1/metrics").json()
        self.assertEqual(metrics["queues"]["pending"], 0)
        self.assertEqual(metrics["queues"]["inflight"], 0)
        self.assertGreater(metrics["inference_latency_ms"]["avg_ms"], 0.0)
        self.assertGreaterEqual(metrics["modules"]["processed_total"], 2)

        health = self.gateway_client.get("/api/v1/health/detailed").json()
        self.assertTrue(health["redis"]["connected"])
        self.assertEqual(health["workers"]["count"], 1)
        self.assertEqual([w["node_id"] for w in health["workers"]["nodes"]], ["worker-2"])


if __name__ == "__main__":
    unittest.main()
