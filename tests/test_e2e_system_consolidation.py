"""
End-to-End System Consolidation Suite (Issue #36)
===================================================
Covers the three integrated critical flows of LuminaPV:
  - Flow 1: OAuth 2.0 (GitHub & Google) + CSRF state + Encrypted tokens + RBAC & Anti-IDOR
  - Flow 2: Full Bulk Inference (6x10, 6x12, 6x24 Half-Cut) + 224x224 Letterbox + Active Learning + User Persistence
  - Flow 3: Worker Crash Fault Tolerance, Leader Failover, Orphan Task Reaper & Correlation ID Observability

Default mode runs against an in-process coordinated FastAPI cluster (Gateway + 2 Workers + FakeCoordinatorRedis)
with zero network dependencies and zero skipped tests.
Optional live mode against `docker compose` can be enabled with `E2E_LIVE_CLUSTER=true`.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Optional
import unittest
from unittest.mock import patch

import cv2
from fastapi.testclient import TestClient
import httpx
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "node1_gateway"))
sys.path.insert(0, str(ROOT_DIR / "node2_worker"))

import node1_gateway.auth as auth_module
import node1_gateway.main as gateway_module
from node1_gateway.main import app as gateway_app
from node1_gateway.observability import ring_buffer_handler
import node2_worker.main as worker_module
from node2_worker.sqs_task_consumer import (
    WorkerTaskConsumer,
    letterbox_cell_224,
    _SHARED_ACTIVE_LEARNING_QUEUE,
    _SHARED_DLQ_TASKS,
    _SHARED_INFLIGHT_TASKS,
    _SHARED_LOCAL_BATCH_STORE,
    _SHARED_LOCAL_RAW_STORAGE,
    _SHARED_LOCAL_TASK_QUEUE,
)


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

    async def delete(self, *keys: str) -> int:
        count = 0
        for k in keys:
            if k in self.kv:
                self.kv.pop(k, None)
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
        return lst.pop(0)

    async def lrange(self, key: str, start: int, stop: int) -> list[Any]:
        lst = self.lists.get(key, [])
        if stop == -1:
            return list(lst[start:])
        return list(lst[start: stop + 1])

    async def ltrim(self, key: str, start: int, stop: int) -> bool:
        lst = self.lists.get(key, [])
        self.lists[key] = lst[start:] if stop == -1 else lst[start: stop + 1]
        return True

    async def llen(self, key: str) -> int:
        return len(self.lists.get(key, []))

    async def lrem(self, key: str, count: int, value: Any) -> int:
        lst = self.lists.get(key, [])
        removed = 0
        new_lst = []
        for item in lst:
            if item == value and (count == 0 or removed < count):
                removed += 1
            else:
                new_lst.append(item)
        self.lists[key] = new_lst
        return removed

    async def eval(self, script: str, numkeys: int, *args: Any) -> int:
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
    """In-memory S3 mock storing uploaded objects so pre-signed URLs & keys can be verified E2E."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}

    def put_object(self, Bucket: str, Key: str, Body: bytes, ContentType: str = "application/octet-stream") -> dict:
        self.objects[(Bucket, Key)] = Body if isinstance(Body, (bytes, bytearray)) else str(Body).encode("utf-8")
        return {"ETag": '"mock-etag"'}

    def get_object(self, Bucket: str, Key: str) -> dict:
        import io
        if (Bucket, Key) not in self.objects:
            raise KeyError(Key)
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}

    def list_objects_v2(self, Bucket: str, Prefix: str = "") -> dict:
        contents = [
            {"Key": k}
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
        cls.gateway_client = TestClient(gateway_app)
        cls.live_cluster = os.getenv("E2E_LIVE_CLUSTER", "false").lower() in ("true", "1", "yes")
        cls.live_url = os.getenv("E2E_GATEWAY_URL", "http://localhost:8080").rstrip("/")

    def setUp(self):
        self.fake_s3 = _FakeS3Store()
        self.mock_sqs = unittest.mock.MagicMock()
        self.mock_sqs.send_message.return_value = {"MessageId": "msg-e2e"}

        _SHARED_LOCAL_TASK_QUEUE.clear()
        _SHARED_LOCAL_RAW_STORAGE.clear()
        _SHARED_LOCAL_BATCH_STORE.clear()
        _SHARED_INFLIGHT_TASKS.clear()
        _SHARED_DLQ_TASKS.clear()
        _SHARED_ACTIVE_LEARNING_QUEUE.clear()
        ring_buffer_handler.clear()
        asyncio.run(gateway_module.history_service.memory_repo.clear())

        self._orig_s3 = gateway_module.s3_client
        self._orig_sqs = gateway_module.sqs_client
        self._orig_res_redis = gateway_module.resolver.redis_client
        self._orig_lock_redis = gateway_module.lock_manager.redis_client
        self._orig_oauth_redis = auth_module._OAUTH_REDIS_CLIENT
        self._orig_worker_reg_redis = worker_module.registry.redis_client

        gateway_module.s3_client = self.fake_s3
        gateway_module.sqs_client = self.mock_sqs

    def tearDown(self):
        gateway_module.s3_client = self._orig_s3
        gateway_module.sqs_client = self._orig_sqs
        gateway_module.resolver.redis_client = self._orig_res_redis
        gateway_module.lock_manager.redis_client = self._orig_lock_redis
        auth_module._OAUTH_REDIS_CLIENT = self._orig_oauth_redis
        worker_module.registry.redis_client = self._orig_worker_reg_redis
        _SHARED_LOCAL_TASK_QUEUE.clear()
        _SHARED_LOCAL_RAW_STORAGE.clear()
        _SHARED_LOCAL_BATCH_STORE.clear()
        _SHARED_INFLIGHT_TASKS.clear()
        _SHARED_ACTIVE_LEARNING_QUEUE.clear()

    def test_e2e_flow1_oauth2_security_rbac_and_user_isolation(self):
        """
        Flow 1: OAuth 2.0 (GitHub + Google) handshake, CSRF state validation, encrypted tokens at rest,
        JWT revocation, RBAC role guards (401/403/200), and cross-user anti-IDOR isolation.
        """
        if self.live_cluster:
            with httpx.Client(base_url=self.live_url, timeout=10.0) as client:
                r = client.get("/health")
                self.assertEqual(r.status_code, 200)
                return

        coord_redis = FakeCoordinatorRedis()
        auth_module._OAUTH_REDIS_CLIENT = coord_redis
        gateway_module.resolver.redis_client = coord_redis

        # 1. Operator A authenticates via GitHub OAuth 2.0
        gh_auth = self.gateway_client.get(
            "/api/v1/auth/oauth/github/authorize",
            params={"mock_email": "e2e.opA@luminapv.local", "mock_name": "E2E OpA", "mock_role": "operator"},
        )
        self.assertEqual(gh_auth.status_code, 200)
        gh_data = gh_auth.json()
        self.assertIn("code_challenge=", gh_data["authorization_url"])
        self.assertIn("code_challenge_method=S256", gh_data["authorization_url"])

        # State exists in Redis until callback consumes it
        state_val = asyncio.run(coord_redis.get(f"luminapv:oauth:state:{gh_data['state']}"))
        self.assertIsNotNone(state_val)

        op_a_tok_resp = self.gateway_client.get(gh_data["mock_callback_url"])
        self.assertEqual(op_a_tok_resp.status_code, 200)
        op_a = op_a_tok_resp.json()
        tok_a = op_a["access_token"]
        self.assertEqual(op_a["user"]["auth_provider"], "github")

        # Anti-CSRF: state replay rejected (400) & state deleted from Redis
        self.assertIsNone(asyncio.run(coord_redis.get(f"luminapv:oauth:state:{gh_data['state']}")))
        self.assertEqual(self.gateway_client.get(gh_data["mock_callback_url"]).status_code, 400)

        # Verify OAuth tokens encrypted at rest
        repo = auth_module.get_user_repository()
        rec_a = asyncio.run(repo.get_user_by_email("e2e.opA@luminapv.local"))
        self.assertIsNotNone(rec_a)
        self.assertTrue(rec_a.encrypted_oauth_tokens.startswith("enc:v1:"))
        plain_tokens = json.loads(auth_module.decrypt_sensitive_data(rec_a.encrypted_oauth_tokens))
        self.assertEqual(plain_tokens["provider"], "github")

        # 2. Operator B authenticates via Google OAuth 2.0 & Viewer authenticates
        g_auth = self.gateway_client.get(
            "/api/v1/auth/oauth/google/authorize",
            params={"mock_email": "e2e.opB@luminapv.local", "mock_name": "E2E OpB", "mock_role": "operator"},
        ).json()
        tok_b = self.gateway_client.get(g_auth["mock_callback_url"]).json()["access_token"]

        v_auth = self.gateway_client.get(
            "/api/v1/auth/oauth/github/authorize",
            params={"mock_email": "e2e.viewer@luminapv.local", "mock_name": "E2E Viewer", "mock_role": "viewer"},
        ).json()
        tok_viewer = self.gateway_client.get(v_auth["mock_callback_url"]).json()["access_token"]

        admin_login = self.gateway_client.post(
            "/api/auth/login",
            json={"email": auth_module.DEFAULT_OPERATOR_EMAIL, "password": auth_module.DEFAULT_OPERATOR_PASSWORD},
        )
        self.assertEqual(admin_login.status_code, 200)
        tok_admin = admin_login.json()["access_token"]

        # 3. RBAC enforcement
        self.assertEqual(self.gateway_client.get("/api/v1/auth/users").status_code, 401)
        self.assertEqual(
            self.gateway_client.get("/api/v1/auth/users", headers={"Authorization": f"Bearer {tok_a}"}).status_code,
            403,
        )
        self.assertEqual(
            self.gateway_client.get("/api/v1/auth/users", headers={"Authorization": f"Bearer {tok_admin}"}).status_code,
            200,
        )

        img_bytes = (self.fixtures_dir / "scan_module_6x10_pass.png").read_bytes()
        # Viewer cannot submit batches (403)
        viewer_bulk = self.gateway_client.post(
            "/api/v1/analyze/bulk",
            files=[("files", ("viewer.png", img_bytes, "image/png"))],
            headers={"Authorization": f"Bearer {tok_viewer}"},
        )
        self.assertEqual(viewer_bulk.status_code, 403)

        # Operator A submits batch; Worker consumes; Operator B gets 403 anti-IDOR
        up_a = self.gateway_client.post(
            "/api/v1/analyze/bulk",
            files=[("files", ("opA_secret.png", img_bytes, "image/png"))],
            headers={"Authorization": f"Bearer {tok_a}"},
        )
        self.assertEqual(up_a.status_code, 202)
        batch_id = up_a.json()["batch_id"]

        consumer = WorkerTaskConsumer(node_id="worker-e2e-1", aws_ingestion_enabled=False)
        self.assertTrue(asyncio.run(consumer.poll_and_process_one()))

        self.assertEqual(
            self.gateway_client.get(f"/api/v1/user/batches/{batch_id}", headers={"Authorization": f"Bearer {tok_b}"}).status_code,
            403,
        )
        self.assertEqual(
            self.gateway_client.get(f"/api/v1/user/batches/{batch_id}", headers={"Authorization": f"Bearer {tok_a}"}).status_code,
            200,
        )

        # 4. Logout revokes JWT immediately
        self.assertEqual(
            self.gateway_client.post("/api/auth/logout", headers={"Authorization": f"Bearer {tok_b}"}).status_code,
            200,
        )
        self.assertEqual(
            self.gateway_client.get("/api/auth/me", headers={"Authorization": f"Bearer {tok_b}"}).status_code,
            401,
        )

    def test_e2e_flow2_full_inference_calibration_active_learning_and_user_persistence(self):
        """
        Flow 2: Bulk inference across Full-Cell (6x10, 6x12) and Half-Cut (6x24) modules,
        224x224 isotropic Letterbox verification, threshold calibration, Active Learning queue
        isolation (0.50-0.75) in tempdir, and cross-session user history restoration.
        """
        # Verify isotropic letterbox preserves rectangular Half-Cut aspect ratio (no stretching)
        half_cut_crop = np.full((60, 180), 190, dtype=np.uint8)
        half_cut_crop[20:40, 85:95] = 40  # Centered dark defect
        lb = letterbox_cell_224(half_cut_crop, target_size=224)
        self.assertEqual(lb.shape, (224, 224, 3))
        # Scaled height = round(60 * (224 / 180)) = 75 -> top/bot padded symmetrically with ~190 border median
        self.assertGreater(float(np.mean(lb[:40, :])), 150.0)
        self.assertLess(float(np.mean(lb[95:125, 105:118])), 90.0)

        # Login via OAuth as Operator A
        gh = self.gateway_client.get(
            "/api/v1/auth/oauth/github/authorize",
            params={"mock_email": "e2e.ai@luminapv.local", "mock_name": "AI Inspector", "mock_role": "engineer"},
        ).json()
        op = self.gateway_client.get(gh["mock_callback_url"]).json()
        tok = op["access_token"]
        uid = op["user"]["user_id"]

        b_6x10 = (self.fixtures_dir / "scan_module_6x10_pass.png").read_bytes()
        b_6x12 = (self.fixtures_dir / "scan_module_6x12_fail.png").read_bytes()
        b_6x24 = (self.fixtures_dir / "Electroluminescence+(EL)+Testing+for+PV+Modules.webp").read_bytes()

        with tempfile.TemporaryDirectory() as tmp_al_dir:
            with patch.dict(os.environ, {
                "ACTIVE_LEARNING_ENABLED": "true",
                "ACTIVE_LEARNING_DIR": tmp_al_dir,
                "ACTIVE_LEARNING_MIN_CONF": "0.50",
                "ACTIVE_LEARNING_MAX_CONF": "0.75",
                "YOLO_DEFECT_THRESHOLD": "0.68",
            }):
                up = self.gateway_client.post(
                    "/api/v1/analyze/bulk",
                    files=[
                        ("files", ("scan_module_6x10_pass.png", b_6x10, "image/png")),
                        ("files", ("scan_module_6x12_fail.png", b_6x12, "image/png")),
                        ("files", ("halfcut_6x24_panel.webp", b_6x24, "image/webp")),
                    ],
                    headers={"Authorization": f"Bearer {tok}"},
                )
                self.assertEqual(up.status_code, 202)
                batch_id = up.json()["batch_id"]

                consumer = WorkerTaskConsumer(
                    node_id="worker-e2e-ai",
                    aws_ingestion_enabled=False,
                    bucket_name="test-bucket",
                )
                consumer._s3_client = self.fake_s3
                for _ in range(3):
                    self.assertTrue(asyncio.run(consumer.poll_and_process_one()))

                poll = self.gateway_client.get(f"/api/v1/batches/{batch_id}", headers={"Authorization": f"Bearer {tok}"})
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
                self.assertTrue(by_name["halfcut_6x24_panel.webp"]["spatial_consistency_6x24"])
                self.assertEqual(by_name["halfcut_6x24_panel.webp"]["yolo_defect_threshold"], 0.68)

                # Verify Active Learning isolated grey-zone cells (0.50-0.75) in manifest + API
                al_resp = self.gateway_client.get(
                    "/api/v1/ai/active-learning/queue",
                    headers={"Authorization": f"Bearer {tok}"},
                )
                self.assertEqual(al_resp.status_code, 200)
                al_items = al_resp.json()["items"]
                manifest_path = Path(tmp_al_dir) / "manifest.jsonl"
                if any(
                    0.50 <= float(c.get("confidence", 0)) <= 0.75
                    for m in b_data["modules"]
                    for c in m.get("cells", [])
                ):
                    self.assertGreater(len(al_items), 0)
                    self.assertTrue(manifest_path.is_file())
                    for item in al_items:
                        self.assertGreaterEqual(item["prob_defeituosa"], 0.50)
                        self.assertLessEqual(item["prob_defeituosa"], 0.75)

        # Verify persisted batches & history belong strictly to Operator A with S3 keys
        batches_resp = self.gateway_client.get("/api/v1/user/batches", headers={"Authorization": f"Bearer {tok}"})
        self.assertEqual(batches_resp.status_code, 200)
        self.assertTrue(any(b["batch_id"] == batch_id and len(b["modules"]) == 3 for b in batches_resp.json()["batches"]))

        hist_resp = self.gateway_client.get("/api/v1/user/history", headers={"Authorization": f"Bearer {tok}"})
        self.assertEqual(hist_resp.status_code, 200)
        self.assertGreaterEqual(hist_resp.json()["total"], 3)
        for h_item in hist_resp.json()["items"]:
            self.assertTrue(str(h_item.get("s3_report_key", "")).startswith(f"users/{uid}/reports/"))

    def test_e2e_flow3_worker_crash_failover_reaper_and_observability(self):
        """
        Flow 3: Worker-1 (LEADER) claims a task into processing:worker-1 and crashes abruptly
        -> Worker-2 is automatically elected LEADER (term >= 2)
        -> Worker-2 reaps orphaned task and completes batch without data loss or duplicates
        -> X-Correlation-ID matches across Gateway & Worker logs, /metrics & /health/detailed are coherent.
        """
        coord_redis = FakeCoordinatorRedis()
        gateway_module.resolver.redis_client = coord_redis
        ring_buffer_handler.set_redis_provider(lambda: coord_redis)
        ring_buffer_handler.clear()

        # Prepare two independent worker registries + election managers against shared Redis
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
        c1 = WorkerTaskConsumer(node_id="worker-1", aws_ingestion_enabled=False)
        c2 = WorkerTaskConsumer(node_id="worker-2", aws_ingestion_enabled=False)
        c1.redis_client = coord_redis
        c2.redis_client = coord_redis

        asyncio.run(reg1.register_heartbeat())
        asyncio.run(reg2.register_heartbeat())
        r1 = asyncio.run(el1.elect_or_renew())
        r2 = asyncio.run(el2.elect_or_renew())
        self.assertEqual(r1["role"], "LEADER")
        self.assertEqual(r2["role"], "FOLLOWER")
        term1 = r1["term"]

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

        # Worker-1 claims task 1 into processing:worker-1, then crashes before finishing!
        claimed = asyncio.run(c1.claim_task_to_processing())
        self.assertIsNotNone(claimed)

        # Worker-2 completes task 2 normally while task 1 is still stuck on worker-1
        self.assertTrue(asyncio.run(c2.poll_and_process_one()))

        # Simulate abrupt crash of worker-1: expire its service heartbeat and leader lease in Redis
        coord_redis.force_expire("luminapv:services:vision-worker:worker-1")
        coord_redis.force_expire("luminapv:leader")

        # Worker-2 detects missing leader, takes over leadership (new term), and reaps worker-1's orphan task
        new_el = asyncio.run(el2.elect_or_renew())
        self.assertEqual(new_el["role"], "LEADER")
        self.assertEqual(new_el["leader_id"], "worker-2")
        self.assertGreater(new_el["term"], term1)

        reaped_count = asyncio.run(c2.reap_orphan_tasks(reg2))
        self.assertEqual(reaped_count, 1)

        # Worker-2 processes the rescued orphan task to complete the batch
        self.assertTrue(asyncio.run(c2.poll_and_process_one()))

        poll = self.gateway_client.get(f"/api/v1/batches/{batch_id}")
        self.assertEqual(poll.status_code, 200)
        b_data = poll.json()
        self.assertEqual(b_data["status"], "COMPLETED")
        self.assertEqual(b_data["completed_modules"], 2)
        self.assertEqual(b_data["failed_modules"], 0)
        scan_ids = [m.get("scan_id") for m in b_data["modules"]]
        self.assertEqual(len(scan_ids), len(set(scan_ids)))

        # Observability check: shared X-Correlation-ID across Gateway & Worker logs + coherent metrics/health
        logs = self.gateway_client.get("/api/v1/logs/recent", params={"correlation_id": cid, "limit": 50}).json()
        services_seen = {it.get("service") for it in logs["items"]}
        events_seen = {it.get("event") for it in logs["items"]}
        self.assertIn("node1_gateway", services_seen)
        self.assertIn("node2_worker", services_seen)
        self.assertIn("BATCH_INGESTED", events_seen)
        self.assertIn("ORPHAN_TASK_REAPED", events_seen)
        self.assertIn("TASK_COMPLETED", events_seen)

        metrics = self.gateway_client.get("/api/v1/metrics").json()
        self.assertEqual(metrics["queues"]["pending"], 0)
        self.assertEqual(metrics["queues"]["inflight"], 0)
        self.assertGreaterEqual(metrics["inference_latency_ms"]["avg_ms"], 0.0)

        health = self.gateway_client.get("/api/v1/health/detailed").json()
        self.assertEqual(health["redis"]["status"], "UP")
        self.assertGreaterEqual(len(health["workers"]), 1)


if __name__ == "__main__":
    unittest.main()
