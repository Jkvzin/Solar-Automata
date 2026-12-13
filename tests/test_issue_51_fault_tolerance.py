"""
Regression Tests for Issue #51 — Fault Tolerance, Lua Atomicity, Memory Bounds & S3 I/O
=======================================================================================
Verifies:
1. LeaderElectionManager uses atomic Lua scripts; step_down of worker-1 never deletes worker-10 lease.
2. Simulated Redis rpush failure during retry, Reaper, or self-recovery preserves task in processing:{node_id}.
3. Reaper DLQ branch forwards user_id and increments tasks_failed.
4. analyze_bulk persists initial_tracker BEFORE task enqueueing and avoids unbounded RAM writes when Redis is active.
5. fetch_raw_image reads and closes StreamingBody off the event loop; WorkerTaskConsumer.stop closes Redis client.
6. DLQ listing returns real total via LLEN, reprocess rejects max_items<=0 (422) and rolls back on rpush failure,
   and JPEG annotated images are stored as .jpg with ContentType='image/jpeg'.
"""

import asyncio
import base64
import json
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "node1_gateway"))
sys.path.insert(0, str(ROOT_DIR / "node2_worker"))

import node1_gateway.main as gateway_module
from node1_gateway.main import app as gateway_app
import node2_worker.main as worker_module
from node2_worker.main import (
    LEADER_KEY,
    LEADER_TERM_KEY,
    LeaderElectionManager,
    WorkerServiceRegistry,
)
from node2_worker.sqs_task_consumer import (
    DLQ_KEY,
    TASK_QUEUE_KEY,
    WorkerTaskConsumer,
    _SHARED_LOCAL_BATCH_STORE,
    _SHARED_LOCAL_DLQ,
    _SHARED_LOCAL_INFLIGHT_TASKS,
    _SHARED_LOCAL_PROCESSING_QUEUES,
    _SHARED_LOCAL_RAW_STORAGE,
    _SHARED_LOCAL_TASK_QUEUE,
)
from tests.test_e2e_system_consolidation import FakeCoordinatorRedis


class TestIssue51FaultTolerance(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.gateway_client = TestClient(gateway_app)

    def setUp(self) -> None:
        self.gateway_client.cookies.clear()
        _SHARED_LOCAL_RAW_STORAGE.clear()
        _SHARED_LOCAL_TASK_QUEUE.clear()
        _SHARED_LOCAL_BATCH_STORE.clear()
        _SHARED_LOCAL_PROCESSING_QUEUES.clear()
        _SHARED_LOCAL_INFLIGHT_TASKS.clear()
        _SHARED_LOCAL_DLQ.clear()

    def test_leader_election_lua_renew_and_step_down_no_prefix_collision(self) -> None:
        coord = FakeCoordinatorRedis()
        reg10 = WorkerServiceRegistry()
        reg10.node_id = "worker-10"
        reg10.dns_name = "worker-10.luminapv.local"
        reg10.redis_client = coord

        reg1 = WorkerServiceRegistry()
        reg1.node_id = "worker-1"
        reg1.dns_name = "worker-1.luminapv.local"
        reg1.redis_client = coord

        el10 = LeaderElectionManager(reg10)
        el1 = LeaderElectionManager(reg1)

        # worker-10 wins leadership
        res10 = asyncio.run(el10.elect_or_renew())
        self.assertEqual(res10["role"], "LEADER")
        self.assertEqual(res10["leader_id"], "worker-10")

        # worker-1 calls step_down; must NOT delete worker-10's lease via substring match
        asyncio.run(el1.step_down())
        lease_raw = asyncio.run(coord.get(LEADER_KEY))
        self.assertIsNotNone(lease_raw)
        self.assertEqual(json.loads(lease_raw)["leader_id"], "worker-10")

        # Even without eval (fallback path), worker-1 step_down must NOT delete worker-10's lease
        coord_no_eval = MagicMock()
        coord_no_eval.get = AsyncMock(return_value=lease_raw)
        coord_no_eval.delete = AsyncMock()
        del coord_no_eval.eval
        reg1.redis_client = coord_no_eval
        asyncio.run(el1.step_down())
        coord_no_eval.delete.assert_not_awaited()

        # If term in Redis changed behind worker-10's back before renew eval, Lua rejects renew -> FOLLOWER
        reg1.redis_client = coord
        el10_stale = LeaderElectionManager(reg10)
        el10_stale.term = 1

        async def _hijack_and_renew():
            # First get sees worker-10 term=1, then leader changes to worker-2 term=2 before Lua eval
            orig_get = coord.get

            async def _mutating_get(key):
                val = await orig_get(key)
                if key == LEADER_KEY and val and '"worker-10"' in str(val):
                    await coord.set(LEADER_KEY, json.dumps({"leader_id": "worker-2", "term": 2}), ex=8)
                return val

            with patch.object(coord, "get", side_effect=_mutating_get):
                return await el10_stale.elect_or_renew()

        out = asyncio.run(_hijack_and_renew())
        self.assertEqual(out["role"], "FOLLOWER")
        self.assertEqual(out["leader_id"], "worker-2")

    def test_rpush_failure_preserves_processing_task_and_reaper_dlq_forwards_user_id(self) -> None:
        coord = FakeCoordinatorRedis()
        consumer = WorkerTaskConsumer(node_id="worker-2", aws_ingestion_enabled=False, max_retries=2)
        consumer.redis_client = coord

        # 1. Retry rpush failure must NOT ack/remove from processing:worker-2
        task_retry = {"batch_id": "b-ret", "scan_id": "s-ret-1", "attempt": 1, "user_id": "usr-42"}
        raw_retry = json.dumps(task_retry).encode("utf-8")
        asyncio.run(coord.rpush(consumer.processing_queue_key, raw_retry))

        with patch.object(coord, "rpush", AsyncMock(side_effect=ConnectionError("redis down"))):
            asyncio.run(consumer._requeue_task_for_retry(task_retry, "redis", raw_retry, "transient"))

        self.assertEqual(asyncio.run(coord.llen(consumer.processing_queue_key)), 1)

        # 2. Reaper rpush failure must NOT remove dead worker-1's processing item
        orphan = {"batch_id": "b-orp", "scan_id": "s-orp-1", "attempt": 1, "user_id": "usr-99"}
        asyncio.run(coord.rpush("luminapv:queue:processing:worker-1", json.dumps(orphan).encode("utf-8")))
        with patch.object(coord, "rpush", AsyncMock(side_effect=ConnectionError("redis down"))):
            reap_fail = asyncio.run(consumer.reap_orphaned_tasks(active_node_ids={"worker-2"}))
        self.assertEqual(reap_fail["requeued"], 0)
        self.assertEqual(asyncio.run(coord.llen("luminapv:queue:processing:worker-1")), 1)

        # 3. Recover own processing queue also preserves task on rpush failure
        with patch.object(coord, "rpush", AsyncMock(side_effect=ConnectionError("redis down"))):
            rec_count = asyncio.run(consumer.recover_own_processing_queue())
        self.assertEqual(rec_count, 0)
        self.assertEqual(asyncio.run(coord.llen(consumer.processing_queue_key)), 1)

        # 4. Reaper moving exhausted task to DLQ forwards user_id and increments tasks_failed
        exhausted = {"batch_id": "b-dlq-u", "scan_id": "s-dlq-u", "attempt": 2, "user_id": "usr-owner-7"}
        asyncio.run(coord.rpush("luminapv:queue:processing:dead-node", json.dumps(exhausted).encode("utf-8")))
        before_failed = consumer.tasks_failed
        reap_ok = asyncio.run(consumer.reap_orphaned_tasks(active_node_ids={"worker-2"}))
        self.assertEqual(reap_ok["moved_to_dlq"], 1)
        self.assertEqual(consumer.tasks_failed, before_failed + 1)
        batch_raw = asyncio.run(coord.get("luminapv:batch:b-dlq-u"))
        self.assertIsNotNone(batch_raw)
        self.assertEqual(json.loads(batch_raw)["user_id"], "usr-owner-7")

    def test_analyze_bulk_persists_tracker_before_enqueue_and_avoids_ram_leak(self) -> None:
        coord = FakeCoordinatorRedis()
        events = []

        orig_save_batch = gateway_module.history_service.save_user_batch
        orig_rpush = coord.rpush

        async def _spy_save_batch(uid, record):
            events.append(("save_user_batch", record.get("status")))
            return await orig_save_batch(uid, record)

        async def _spy_rpush(key, val):
            if key == TASK_QUEUE_KEY:
                events.append(("rpush_task", key))
            return await orig_rpush(key, val)

        reg = self.gateway_client.post(
            "/api/auth/register",
            json={
                "name": "Bulk Order Tester",
                "email": "bulk.order.51@luminapv.local",
                "password": "StrongPassword#51",
                "role": "operator",
            },
        )
        self.assertIn(reg.status_code, (200, 201))
        tok = reg.json()["access_token"]

        with (
            patch.object(gateway_module.resolver, "get_client", AsyncMock(return_value=coord)),
            patch.object(gateway_module.history_service, "save_user_batch", side_effect=_spy_save_batch),
            patch.object(coord, "rpush", side_effect=_spy_rpush),
        ):
            resp = self.gateway_client.post(
                "/api/v1/analyze/bulk",
                headers={"Authorization": f"Bearer {tok}"},
                files=[("files", ("panel1.png", b"\x89PNG\r\n\x1a\nfake", "image/png"))],
            )
        self.assertEqual(resp.status_code, 202)
        self.assertEqual(events[0][0], "save_user_batch")
        self.assertEqual(events[1][0], "rpush_task")
        # When Redis succeeds, Gateway must NOT accumulate raw images or tasks in RAM fallback
        self.assertEqual(len(_SHARED_LOCAL_RAW_STORAGE), 0)
        self.assertEqual(len(_SHARED_LOCAL_TASK_QUEUE), 0)
        self.assertEqual(len(_SHARED_LOCAL_BATCH_STORE), 0)

    def test_fetch_raw_image_off_event_loop_and_consumer_stop_closes_redis(self) -> None:
        caller_thread_id = threading.get_ident()
        seen_threads = []
        closed_flags = []

        class _FakeBody:
            def read(self):
                seen_threads.append(("read", threading.get_ident()))
                return b"raw-s3-bytes"

            def close(self):
                seen_threads.append(("close", threading.get_ident()))
                closed_flags.append(True)

        mock_s3 = MagicMock()
        mock_s3.get_object.return_value = {"Body": _FakeBody()}

        consumer = WorkerTaskConsumer(node_id="worker-io", bucket_name="bkt", aws_ingestion_enabled=False)
        consumer._s3_client = mock_s3
        mock_redis = AsyncMock()
        mock_redis.aclose = AsyncMock()
        consumer.redis_client = mock_redis

        data = asyncio.run(consumer.fetch_raw_image("raw_uploads/b1/s1.png"))
        self.assertEqual(data, b"raw-s3-bytes")
        self.assertEqual(closed_flags, [True])
        self.assertEqual(len(seen_threads), 2)
        for op, tid in seen_threads:
            self.assertNotEqual(tid, caller_thread_id, f"{op}() blocked the event loop thread")

        asyncio.run(consumer.stop())
        mock_redis.aclose.assert_awaited_once()
        self.assertIsNone(consumer.redis_client)

    def test_dlq_real_count_atomic_reprocess_rollback_and_jpeg_mime(self) -> None:
        coord = FakeCoordinatorRedis()
        asyncio.run(coord.rpush(DLQ_KEY, json.dumps({"scan_id": "d1", "batch_id": "b1", "attempt": 3})))
        asyncio.run(coord.rpush(DLQ_KEY, json.dumps({"scan_id": "d2", "batch_id": "b1", "attempt": 3})))
        asyncio.run(coord.rpush(DLQ_KEY, json.dumps({"scan_id": "d3", "batch_id": "b1", "attempt": 3})))

        login = self.gateway_client.post(
            "/api/auth/login",
            json={"email": "operador@luminapv.local", "password": "LuminaPV@2026"},
        )
        self.assertEqual(login.status_code, 200)
        adm_hdr = {"Authorization": f"Bearer {login.json()['access_token']}"}

        with patch.object(gateway_module.resolver, "get_client", AsyncMock(return_value=coord)):
            # limit=1 still reports real dlq_count == 3
            dlq_list = self.gateway_client.get("/api/v1/cluster/dlq?limit=1", headers=adm_hdr)
            self.assertEqual(dlq_list.status_code, 200)
            self.assertEqual(dlq_list.json()["dlq_count"], 3)
            self.assertEqual(len(dlq_list.json()["items"]), 1)

            # max_items <= 0 rejected with 422
            bad_rep = self.gateway_client.post("/api/v1/cluster/dlq/reprocess?max_items=0", headers=adm_hdr)
            self.assertEqual(bad_rep.status_code, 422)

            # rpush failure during reprocess rolls item back to DLQ head via LPUSH
            with patch.object(coord, "rpush", AsyncMock(side_effect=ConnectionError("push failed"))):
                rep_fail = self.gateway_client.post("/api/v1/cluster/dlq/reprocess?max_items=2", headers=adm_hdr)
            self.assertEqual(rep_fail.status_code, 200)
            self.assertEqual(rep_fail.json()["requeued_count"], 0)
            self.assertEqual(asyncio.run(coord.llen(DLQ_KEY)), 3)

        # Annotated JPEG saved to S3 with .jpg and ContentType='image/jpeg'
        mock_s3 = MagicMock()
        consumer = WorkerTaskConsumer(
            node_id="worker-jpeg",
            bucket_name="test-bucket",
            aws_ingestion_enabled=False,
            replicator=worker_module.replicator,
        )
        consumer._s3_client = mock_s3
        jpeg_bytes = b"\xff\xd8\xff\xe0" + b"\x00" * 16
        fake_sha = "cd" * 32
        worker_module._LOCAL_REPLICA_STORE[fake_sha] = {
            "module_id": "MOD-JPEG-51",
            "filename": "jpeg_test.png",
            "status": "PASS",
            "rows": 6,
            "cols": 10,
            "total_cells": 60,
            "defective_cells_count": 0,
            "module_damage_percentage": 0.0,
            "rectified_image": f"data:image/jpeg;base64,{base64.b64encode(jpeg_bytes).decode('ascii')}",
            "model_sha256": worker_module.get_model_sha256(),
            "content_sha256": fake_sha,
            "cells": [],
        }
        try:
            ok = asyncio.run(consumer.process_task_payload({
                "task_type": "INSPECT_MODULE",
                "batch_id": "batch-jpg",
                "scan_id": "scan-jpg",
                "filename": "jpeg_test.png",
                "s3_image_key": "raw_uploads/batch-jpg/scan-jpg.png",
                "user_raw_uploaded_in_s3": True,
                "content_sha256": fake_sha,
                "user_id": "usr-jpg",
            }))
            self.assertTrue(ok)
            annot_calls = [
                c for c in mock_s3.put_object.call_args_list
                if "_annotated." in c.kwargs["Key"]
            ]
            self.assertEqual(len(annot_calls), 2)
            for c in annot_calls:
                self.assertTrue(c.kwargs["Key"].endswith("_annotated.jpg"))
                self.assertEqual(c.kwargs["ContentType"], "image/jpeg")
        finally:
            worker_module._LOCAL_REPLICA_STORE.pop(fake_sha, None)

    def test_leader_lease_renew_and_step_down_ignore_bumped_term_key_from_lost_race(self) -> None:
        """
        Regression for concurrent election race:
        If worker-1 holds term=1 and worker-2 bumps LEADER_TERM_KEY to 2 before losing SET NX,
        worker-1's subsequent elect_or_renew() and step_down() must still use held lease term=1
        so the leader does not spuriously demote itself on _LUA_RENEW_LEADER or fail _LUA_STEP_DOWN_LEADER.
        """
        coord = FakeCoordinatorRedis()
        reg1 = WorkerServiceRegistry()
        reg1.node_id = "worker-1"
        reg1.dns_name = "worker-1.luminapv.local"
        reg1.redis_client = coord

        reg2 = WorkerServiceRegistry()
        reg2.node_id = "worker-2"
        reg2.dns_name = "worker-2.luminapv.local"
        reg2.redis_client = coord

        el1 = LeaderElectionManager(reg1)
        el2 = LeaderElectionManager(reg2)

        # Simulate worker-1 winning term=1, while worker-2 lost SET NX after INCR bumped LEADER_TERM_KEY to 2
        asyncio.run(coord.set(LEADER_TERM_KEY, "2"))
        asyncio.run(coord.set(
            LEADER_KEY,
            json.dumps({"leader_id": "worker-1", "term": 1}),
            ex=8,
        ))
        el1.role = "LEADER"
        el1.leader_id = "worker-1"
        el1.term = 1
        el1._held_lease_term = 1

        # Follower check sees higher term while remaining FOLLOWER
        f_out = asyncio.run(el2.elect_or_renew())
        self.assertEqual(f_out["role"], "FOLLOWER")
        self.assertEqual(f_out["leader_id"], "worker-1")

        # Leader renew must NOT bump its Lua expected term to 2 from LEADER_TERM_KEY
        r_out = asyncio.run(el1.elect_or_renew())
        self.assertEqual(r_out["role"], "LEADER")
        self.assertEqual(r_out["term"], 1)
        self.assertEqual(r_out["leader_id"], "worker-1")
        lease_after_renew = asyncio.run(coord.get(LEADER_KEY))
        self.assertIsNotNone(lease_after_renew)
        self.assertEqual(json.loads(lease_after_renew)["term"], 1)

        # Step-down must also pass held term=1 and delete LEADER_KEY cleanly
        s_out = asyncio.run(el1.step_down())
        self.assertEqual(s_out["role"], "FOLLOWER")
        self.assertIsNone(asyncio.run(coord.get(LEADER_KEY)))

    def test_dlq_reprocess_skips_empty_string_entry_and_requeues_following_task(self) -> None:
        """reprocess_dlq_tasks_protected uses `if raw is None: break` so empty entries do not stop the loop."""
        coord = FakeCoordinatorRedis()
        asyncio.run(coord.rpush(DLQ_KEY, ""))
        asyncio.run(coord.rpush(DLQ_KEY, json.dumps({"scan_id": "d-valid", "batch_id": "b-valid", "attempt": 3})))

        login = self.gateway_client.post(
            "/api/auth/login",
            json={"email": "operador@luminapv.local", "password": "LuminaPV@2026"},
        )
        self.assertEqual(login.status_code, 200)
        adm_hdr = {"Authorization": f"Bearer {login.json()['access_token']}"}

        with patch.object(gateway_module.resolver, "get_client", AsyncMock(return_value=coord)):
            rep = self.gateway_client.post("/api/v1/cluster/dlq/reprocess?max_items=5", headers=adm_hdr)
        self.assertEqual(rep.status_code, 200)
        body = rep.json()
        self.assertGreaterEqual(body["skipped_malformed"], 1)
        self.assertEqual(body["requeued"], 1)
        self.assertEqual(asyncio.run(coord.llen(TASK_QUEUE_KEY)), 1)

    def test_analyze_bulk_partial_s3_failure_saves_user_raw_key_locally_only_when_needed(self) -> None:
        """When raw_uploads succeeds in S3 but users/{uid}/scans fails without Redis, store only user_image_key locally."""
        mock_s3 = MagicMock()

        def _selective_put_object(**kwargs):
            key = kwargs.get("Key", "")
            if key.startswith("users/"):
                raise RuntimeError("user prefix write error")
            return {}

        mock_s3.put_object.side_effect = _selective_put_object

        reg = self.gateway_client.post(
            "/api/auth/register",
            json={
                "name": "Partial S3 Tester",
                "email": "partial.s3.51@luminapv.local",
                "password": "StrongPassword#51",
                "role": "operator",
            },
        )
        self.assertIn(reg.status_code, (200, 201))
        tok = reg.json()["access_token"]
        uid = reg.json()["user"]["user_id"]

        with (
            patch.object(gateway_module.resolver, "get_client", AsyncMock(return_value=None)),
            patch.object(gateway_module, "AWS_INGESTION_ENABLED", True),
            patch.object(gateway_module, "s3_client", mock_s3),
            patch.object(gateway_module, "sqs_client", None),
        ):
            resp = self.gateway_client.post(
                "/api/v1/analyze/bulk",
                headers={"Authorization": f"Bearer {tok}"},
                files=[("files", ("partial.png", b"\x89PNG\r\n\x1a\nfake", "image/png"))],
            )

        self.assertEqual(resp.status_code, 202)
        raw_keys = [k for k in _SHARED_LOCAL_RAW_STORAGE if k.startswith("raw_uploads/")]
        user_keys = [k for k in _SHARED_LOCAL_RAW_STORAGE if k.startswith(f"users/{uid}/scans/")]
        self.assertEqual(raw_keys, [])
        self.assertEqual(len(user_keys), 1)


if __name__ == "__main__":
    unittest.main()
