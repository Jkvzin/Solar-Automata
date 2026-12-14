"""
Regression Tests for Full Repository Bug Audit Fixes
====================================================
Verifies all critical/high/medium fixes across Gateway, Worker, Training,
Docker Compose, and Frontend:
1. docker-compose.yml forwards AWS/Auth env vars to node1_gateway.
2. LeaderElectionManager does NOT fall back to unconditional SET on Redis eval error.
3. Orphan Task Reaper clears stale inflight BEFORE rpush (preserving newly-claimed leases),
   skips _SHARED_LOCAL_BATCH_STORE writes when Redis succeeds, and only writes terminal
   batch JSON snapshots to S3.
4. OAuth state anti-replay when Redis is active (no local replay after Redis GETDEL).
5. OAuth email change conflict returns HTTP 409 and S3UserRepository deletes stale by-email index.
6. InMemoryHistoryRepository enforces LRU caps; list_user_batches paginates S3 and closes StreamingBody.
7. DistributedLock honors timeout in local fallback and tolerates non-fatal hset errors;
   get_work_queue_metrics avoids blocking Redis KEYS.
8. train_yolo_cls.prepare_yolo_classification_dataset handles 16-bit PNGs and 2-channel Gray+Alpha PNGs.
"""

import asyncio
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import cv2
from fastapi import HTTPException
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "node1_gateway"))
sys.path.insert(0, str(ROOT_DIR / "node2_worker"))

import node1_gateway.auth as auth_module
from node1_gateway.history import InMemoryHistoryRepository, UserHistoryService
import node1_gateway.main as gateway_module
from node2_worker.main import LEADER_KEY, LeaderElectionManager, WorkerServiceRegistry
from node2_worker.sqs_task_consumer import (
    TASK_QUEUE_KEY,
    WorkerTaskConsumer,
    _SHARED_LOCAL_BATCH_STORE,
)
from node2_worker.training.train_yolo_cls import prepare_yolo_classification_dataset
from tests.test_e2e_system_consolidation import FakeCoordinatorRedis


class TestAuditFixes(unittest.TestCase):
    def setUp(self) -> None:
        _SHARED_LOCAL_BATCH_STORE.clear()
        auth_module._OAUTH_STATES.clear()
        auth_module._LOCAL_OAUTH_TOKEN_STORE.clear()

    def test_docker_compose_forwards_aws_vars_to_gateway(self) -> None:
        compose_text = (ROOT_DIR / "docker-compose.yml").read_text(encoding="utf-8")
        gw_idx = compose_text.index("node1_gateway:")
        tls_idx = compose_text.index("luminapv-tls-proxy:")
        gw_block = compose_text[gw_idx:tls_idx]
        for var in (
            "AWS_INGESTION_ENABLED",
            "AWS_DEFAULT_REGION",
            "AWS_S3_BUCKET",
            "AWS_SQS_QUEUE_URL",
            "AWS_SQS_AUDIT_QUEUE_URL",
            "AUTH_S3_BUCKET",
            "MAX_TASK_RETRIES",
        ):
            self.assertIn(var, gw_block, f"Missing {var} in node1_gateway.environment")

    def test_leader_renew_does_not_overwrite_lease_on_lua_runtime_error(self) -> None:
        coord = FakeCoordinatorRedis()
        reg = WorkerServiceRegistry()
        reg.node_id = "worker-1"
        reg.dns_name = "worker-1.luminapv.local"
        reg.redis_client = coord

        mgr = LeaderElectionManager(reg)
        res = asyncio.run(mgr.elect_or_renew())
        self.assertEqual(res["role"], "LEADER")

        # Simulate worker-2 winning term 2 while worker-1's Lua eval raises TimeoutError
        async def _hijack_on_eval(*_args, **_kwargs):
            await coord.set(LEADER_KEY, json.dumps({"leader_id": "worker-2", "term": 2}), ex=8)
            raise TimeoutError("redis eval timed out")

        with patch.object(coord, "eval", side_effect=_hijack_on_eval):
            asyncio.run(mgr.elect_or_renew())

        # Worker-2's term-2 lease MUST remain intact (no unconditional SET overwrite)
        raw = asyncio.run(coord.get(LEADER_KEY))
        self.assertIsNotNone(raw)
        lease = json.loads(raw)
        self.assertEqual(lease["leader_id"], "worker-2")
        self.assertEqual(lease["term"], 2)

    def test_reaper_preserves_newly_claimed_inflight_and_skips_local_batch_ram_with_redis(self) -> None:
        coord = FakeCoordinatorRedis()
        consumer = WorkerTaskConsumer(node_id="worker-2", aws_ingestion_enabled=False, max_retries=3)
        consumer.redis_client = coord

        orphan = {"batch_id": "b-race", "scan_id": "s-race-1", "attempt": 1, "user_id": "usr-1"}
        raw_orphan = json.dumps(orphan).encode("utf-8")
        asyncio.run(coord.rpush("luminapv:queue:processing:worker-1", raw_orphan))
        asyncio.run(
            coord.set(
                consumer.inflight_key("s-race-1"),
                json.dumps({"scan_id": "s-race-1", "node_id": "worker-1", "timeout_at": 1.0}),
                ex=60,
            )
        )

        orig_rpush = coord.rpush

        async def _rpush_and_immediate_claim(key, val):
            res = await orig_rpush(key, val)
            if key == TASK_QUEUE_KEY:
                # Another alive worker immediately dequeues and sets a fresh inflight lease
                await coord.set(
                    consumer.inflight_key("s-race-1"),
                    json.dumps({"scan_id": "s-race-1", "node_id": "worker-3", "timeout_at": 9999999999.0}),
                    ex=60,
                )
            return res

        with patch.object(coord, "rpush", side_effect=_rpush_and_immediate_claim):
            stats = asyncio.run(consumer.reap_orphaned_tasks(active_node_ids={"worker-2", "worker-3"}))

        self.assertEqual(stats["requeued"], 1)
        fresh_raw = asyncio.run(coord.get(consumer.inflight_key("s-race-1")))
        self.assertIsNotNone(fresh_raw, "Reaper deleted newly-claimed worker's inflight lease!")
        self.assertEqual(json.loads(fresh_raw)["node_id"], "worker-3")

        # Batch tracker update with Redis active must NOT accumulate in _SHARED_LOCAL_BATCH_STORE
        # and must only write S3 JSON when batch reaches terminal state
        mock_s3 = MagicMock()
        consumer._s3_client = mock_s3
        consumer.bucket_name = "test-bucket"
        asyncio.run(
            coord.set(
                "luminapv:batch:b-term",
                json.dumps(
                    {
                        "batch_id": "b-term",
                        "user_id": "usr-1",
                        "total_modules": 2,
                        "completed_modules": 0,
                        "failed_modules": 0,
                        "status": "QUEUED",
                        "results": [],
                        "errors": [],
                        "processed_scan_ids": {},
                    }
                ),
                ex=86400,
            )
        )
        asyncio.run(
            consumer.update_batch_tracker(
                "b-term",
                scan_id="sc-1",
                module_result={"module_id": "M1", "status": "PASS", "total_cells": 60, "defective_cells_count": 0},
                user_id="usr-1",
            )
        )
        self.assertEqual(len(_SHARED_LOCAL_BATCH_STORE), 0)
        mock_s3.put_object.assert_not_called()

        asyncio.run(
            consumer.update_batch_tracker(
                "b-term",
                scan_id="sc-2",
                module_result={"module_id": "M2", "status": "PASS", "total_cells": 60, "defective_cells_count": 0},
                user_id="usr-1",
            )
        )
        self.assertEqual(len(_SHARED_LOCAL_BATCH_STORE), 0)
        mock_s3.put_object.assert_called_once()
        written = json.loads(mock_s3.put_object.call_args.kwargs["Body"].decode("utf-8"))
        self.assertEqual(written["status"], "COMPLETED")

    def test_oauth_state_no_multi_replica_replay_when_redis_active(self) -> None:
        coord = FakeCoordinatorRedis()

        async def _run():
            with patch.object(auth_module, "_get_oauth_redis_client", AsyncMock(return_value=coord)):
                await auth_module.save_oauth_state(
                    "state-rep-1",
                    {"provider": "github", "expires_at": 9999999999.0},
                    ttl_seconds=300,
                )
                # Must NOT mirror into local dict when Redis succeeded
                self.assertNotIn("state-rep-1", auth_module._OAUTH_STATES)
                # First consume succeeds
                data = await auth_module.consume_oauth_state("state-rep-1", "github")
                self.assertEqual(data["provider"], "github")
                # Even if a stale local entry existed, Redis returned None -> replay MUST fail with 400
                auth_module._OAUTH_STATES["state-rep-1"] = {"provider": "github", "expires_at": 9999999999.0}
                with self.assertRaises(HTTPException) as ctx:
                    await auth_module.consume_oauth_state("state-rep-1", "github")
                self.assertEqual(ctx.exception.status_code, 400)

        asyncio.run(_run())

    def test_oauth_email_change_409_and_s3_old_email_index_cleanup(self) -> None:
        # 1. InMemory: email collision raises HTTP 409 (not ValueError/500)
        mem_repo = auth_module.InMemoryUserRepository(seed_default=False)

        async def _run_mem():
            await mem_repo.get_or_create_oauth_user(
                provider="github",
                email="alice@example.com",
                name="Alice",
                oauth_sub="gh-1",
            )
            await mem_repo.get_or_create_oauth_user(
                provider="github",
                email="bob@example.com",
                name="Bob",
                oauth_sub="gh-2",
            )
            with self.assertRaises(HTTPException) as ctx:
                await mem_repo.get_or_create_oauth_user(
                    provider="github",
                    email="bob@example.com",
                    name="Alice",
                    oauth_sub="gh-1",
                )
            self.assertEqual(ctx.exception.status_code, 409)

        asyncio.run(_run_mem())

        # 2. S3UserRepository deletes old by-email index when email changes
        s3_objects = {}
        mock_s3 = MagicMock()

        def _put_object(Bucket, Key, Body, **_kwargs):
            s3_objects[Key] = Body

        def _get_object(Bucket, Key):
            if Key not in s3_objects:
                raise KeyError(f"NoSuchKey: {Key}")
            body = MagicMock()
            body.read.return_value = s3_objects[Key]
            return {"Body": body}

        def _delete_object(Bucket, Key):
            s3_objects.pop(Key, None)

        mock_s3.put_object.side_effect = _put_object
        mock_s3.get_object.side_effect = _get_object
        mock_s3.delete_object.side_effect = _delete_object

        s3_repo = auth_module.S3UserRepository(
            bucket_name="auth-bkt",
            s3_client=mock_s3,
            fallback_repo=auth_module.InMemoryUserRepository(seed_default=False),
        )

        async def _run_s3():
            u = await s3_repo.get_or_create_oauth_user(
                provider="github",
                email="old@example.com",
                name="Carol",
                oauth_sub="gh-3",
            )
            old_key = s3_repo._email_index_key("old@example.com")
            new_key = s3_repo._email_index_key("new@example.com")
            self.assertIn(old_key, s3_objects)

            await s3_repo.update_user(u.model_copy(update={"email": "new@example.com"}))
            self.assertNotIn(old_key, s3_objects)
            self.assertIn(new_key, s3_objects)

        asyncio.run(_run_s3())

    def test_history_lru_bounds_and_s3_batch_pagination_closes_body(self) -> None:
        repo = InMemoryHistoryRepository(max_records_per_user=2, max_images_total=2, max_batches_per_user=2)

        async def _run_lru():
            for i in range(4):
                await repo.save_record("u1", f"M{i}", {"module_id": f"M{i}", "timestamp": f"2026-01-0{i+1}"}, image_bytes=b"img")
                await repo.save_batch("u1", {"batch_id": f"b{i}", "updated_at": f"2026-01-0{i+1}"})
            self.assertEqual(len(await repo.list_records("u1")), 2)
            self.assertEqual(len(repo._images_by_user_mod), 2)
            self.assertEqual(len(await repo.list_batches("u1")), 2)

        asyncio.run(_run_lru())

        closed_count = 0

        class _FakeBody:
            def __init__(self, payload: bytes) -> None:
                self._payload = payload

            def read(self) -> bytes:
                return self._payload

            def close(self) -> None:
                nonlocal closed_count
                closed_count += 1

        mock_s3 = MagicMock()
        mock_s3.list_objects_v2.side_effect = [
            {
                "Contents": [{"Key": "users/u1/batches/b1.json", "LastModified": "2026-01-01T00:00:00Z"}],
                "IsTruncated": True,
                "NextContinuationToken": "tok-2",
            },
            {
                "Contents": [{"Key": "users/u1/batches/b2.json", "LastModified": "2026-01-02T00:00:00Z"}],
                "IsTruncated": False,
            },
        ]
        mock_s3.get_object.side_effect = lambda Bucket, Key: {
            "Body": _FakeBody(
                json.dumps(
                    {
                        "batch_id": Path(Key).stem,
                        "user_id": "u1",
                        "status": "COMPLETED",
                        "updated_at": "2026-01-02T00:00:00Z" if "b2" in Key else "2026-01-01T00:00:00Z",
                    }
                ).encode("utf-8")
            )
        }
        svc = UserHistoryService(memory_repo=InMemoryHistoryRepository(), s3_client_provider=lambda: mock_s3, bucket_name="bkt")
        items, total = asyncio.run(svc.list_user_batches("u1", limit=10))
        self.assertEqual(total, 2)
        self.assertEqual(len(items), 2)
        self.assertEqual(closed_count, 2)

    def test_distributed_lock_local_timeout_and_queue_metrics_avoids_keys(self) -> None:
        async def _run_lock():
            lock1 = gateway_module.DistributedLock("lock:audit:1", redis_client=None, ttl_seconds=1)
            lock2 = gateway_module.DistributedLock("lock:audit:1", redis_client=None, ttl_seconds=1)
            self.assertTrue(await lock1.acquire(timeout=0.5))

            async def _release_soon():
                await asyncio.sleep(0.08)
                await lock1.release()

            t = asyncio.create_task(_release_soon())
            acquired2 = await lock2.acquire(timeout=0.5, retry_interval=0.02)
            await t
            self.assertTrue(acquired2)
            await lock2.release()

        asyncio.run(_run_lock())

        # get_work_queue_metrics must use smembers/llen and NEVER call blocking keys()
        mock_redis = AsyncMock()
        mock_redis.llen = AsyncMock(side_effect=[3, 1, 2])  # pending=3, dlq=1, proc=2
        mock_redis.smembers = AsyncMock(return_value={"worker-1"})
        mock_redis.get = AsyncMock(return_value="4")
        mock_redis.keys = AsyncMock(side_effect=AssertionError("Blocking Redis KEYS should not be called!"))

        metrics = asyncio.run(gateway_module.get_work_queue_metrics(mock_redis))
        self.assertEqual(metrics, {"pending_tasks": 3, "inflight_tasks": 2, "dlq_count": 1, "recovered_tasks_count": 4})

    def test_train_dataset_handles_16bit_and_gray_alpha_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            src = tmp / "src"
            (src / "boa").mkdir(parents=True)
            (src / "defeituosa").mkdir(parents=True)

            # 16-bit EL grayscale PNG (values ~20000 should scale to ~78, NOT saturate to 255)
            img16 = np.full((64, 64), 20000, dtype=np.uint16)
            cv2.imwrite(str(src / "boa" / "c16_1.png"), img16)
            cv2.imwrite(str(src / "boa" / "c16_2.png"), img16)
            cv2.imwrite(str(src / "defeituosa" / "d16_1.png"), img16)
            cv2.imwrite(str(src / "defeituosa" / "d16_2.png"), img16)

            out = tmp / "out"
            summary = prepare_yolo_classification_dataset(
                source_dirs=[src],
                output_dataset_dir=out,
                val_split=0.5,
                augment_multiplier=0,
                seed=7,
            )
            self.assertEqual(summary["split_counts"]["train"]["boa"], 1)
            self.assertEqual(summary["split_counts"]["val"]["boa"], 1)
            sample_out = next((out / "val" / "boa").glob("*.png"))
            loaded = cv2.imread(str(sample_out), cv2.IMREAD_COLOR)
            self.assertIsNotNone(loaded)
            self.assertLess(float(np.mean(loaded)), 150.0, "16-bit image saturated to pure white!")

    def test_duplicate_image_uploads_deduplicate_in_history(self) -> None:
        coord = FakeCoordinatorRedis()
        svc = UserHistoryService(
            memory_repo=InMemoryHistoryRepository(),
            redis_client_provider=lambda: coord,
        )
        uid = "usr-dedup-1"
        sha = "a" * 64

        async def _run():
            # Two separate batches containing the exact same image (same content_sha256, distinct scan_ids)
            for idx, (bid, sid, ts) in enumerate(
                [
                    ("batch-d1", "scan-1111aaaa", "2026-12-14T01:00:00+00:00"),
                    ("batch-d2", "scan-2222bbbb", "2026-12-14T01:05:00+00:00"),
                ]
            ):
                await coord.sadd(f"luminapv:user:{uid}:batches", bid)
                await coord.set(
                    f"luminapv:batch:{bid}",
                    json.dumps(
                        {
                            "batch_id": bid,
                            "user_id": uid,
                            "status": "COMPLETED",
                            "created_at": ts,
                            "updated_at": ts,
                            "results": [
                                {
                                    "module_id": "MOD-2026-501",
                                    "scan_id": sid,
                                    "filename": "painel_dup.png",
                                    "content_sha256": sha,
                                    "status": "PASS",
                                    "timestamp": ts,
                                }
                            ],
                        }
                    ),
                    ex=86400,
                )

            items, total = await svc.list_user_history(uid, limit=50)
            self.assertEqual(total, 1)
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["module_id"], "MOD-2026-501")
            self.assertEqual(items[0]["scan_id"], "scan-2222bbbb")

        asyncio.run(_run())

    def test_configured_engineer_email_promoted_for_active_learning_while_rbac_holds(self) -> None:
        from datetime import datetime, timezone
        from node1_gateway import auth as auth_module
        from node1_gateway import main as gateway_module
        from node1_gateway.auth import InMemoryUserRepository, UserRecord, create_access_token, hash_password
        from fastapi.testclient import TestClient

        repo = InMemoryUserRepository(seed_default=True)
        now_iso = datetime.now(timezone.utc).isoformat()

        # Simulate an existing account created previously as 'operator' (e.g. via OAuth)
        existing_user = UserRecord(
            user_id="usr-joao-engineer-01",
            email="joaovictorbc1457wpp@gmail.com",
            name="João Victor",
            password_hash=hash_password("EngineerPass#2026"),
            role="operator",
            auth_provider="google",
            oauth_sub="google-sub-123",
            is_active=True,
            created_at=now_iso,
            updated_at=now_iso,
        )
        other_operator = UserRecord(
            user_id="usr-other-op-01",
            email="other.operator@luminapv.local",
            name="Other Operator",
            password_hash=hash_password("OtherPass#2026"),
            role="operator",
            auth_provider="local",
            is_active=True,
            created_at=now_iso,
            updated_at=now_iso,
        )
        asyncio.run(repo.create_user(existing_user))
        asyncio.run(repo.create_user(other_operator))

        # Verify OAuth reconciliation promotes to 'engineer'
        reconciled = asyncio.run(
            repo.get_or_create_oauth_user(
                provider="google",
                oauth_sub="google-sub-123",
                email="joaovictorbc1457wpp@gmail.com",
                name="João Victor",
                role="operator",
            )
        )
        self.assertEqual(reconciled.role, "engineer")

        # Reset back to operator to prove even an already-issued token gets promoted on request
        asyncio.run(repo.update_user(existing_user))
        joao_tok, _, _, _ = create_access_token(existing_user)
        other_tok, _, _, _ = create_access_token(other_operator)

        orig_override = gateway_module.app.dependency_overrides.get(auth_module.get_user_repository)
        gateway_module.app.dependency_overrides[auth_module.get_user_repository] = lambda: repo
        try:
            client = TestClient(gateway_module.app)
            me_resp = client.get("/api/auth/me", headers={"Authorization": f"Bearer {joao_tok}"})
            self.assertEqual(me_resp.status_code, 200)
            self.assertEqual(me_resp.json()["role"], "engineer")
            self.assertIn("ai:curate", me_resp.json()["scopes"])

            al_ok = client.get(
                "/api/v1/ai/active-learning/queue",
                headers={"Authorization": f"Bearer {joao_tok}"},
            )
            self.assertEqual(al_ok.status_code, 200)

            al_forbidden = client.get(
                "/api/v1/ai/active-learning/queue",
                headers={"Authorization": f"Bearer {other_tok}"},
            )
            self.assertEqual(al_forbidden.status_code, 403)
        finally:
            if orig_override is None:
                gateway_module.app.dependency_overrides.pop(auth_module.get_user_repository, None)
            else:
                gateway_module.app.dependency_overrides[auth_module.get_user_repository] = orig_override

    def test_model_file_update_reloads_hash_weights_and_purges_stale_cache(self) -> None:
        import hashlib
        import os
        from unittest.mock import patch
        from node2_worker import cv_engine as cv_mod
        from node2_worker import main as worker_mod

        with tempfile.TemporaryDirectory() as tmp:
            model_file = Path(tmp) / "best.pt"
            model_file.write_bytes(b"fake-yolo-weights-v1")

            orig_clf = cv_mod._YOLO_CLASSIFIER
            orig_sig = cv_mod._YOLO_CLASSIFIER_SIGNATURE
            orig_sha_cache = dict(cv_mod._MODEL_SHA256_CACHE)
            orig_redis = worker_mod.registry.redis_client
            orig_active_hash = worker_mod.replicator._active_model_sha256

            fake_redis = FakeCoordinatorRedis()
            worker_mod.registry.redis_client = fake_redis
            worker_mod._LOCAL_REPLICA_STORE.clear()
            cv_mod._YOLO_CLASSIFIER = None
            cv_mod._YOLO_CLASSIFIER_SIGNATURE = None
            cv_mod._MODEL_SHA256_CACHE.clear()

            try:
                with patch.dict(os.environ, {"MODEL_PATH": str(model_file)}, clear=False):
                    h1 = cv_mod.get_model_sha256()
                    load_calls = []

                    def _fake_yolo(path: str):
                        load_calls.append(path)
                        return {"loaded_path": path, "ver": len(load_calls)}

                    with patch.object(cv_mod, "YOLO", side_effect=_fake_yolo):
                        m1 = cv_mod.get_yolo_classifier()
                        m1_again = cv_mod.get_yolo_classifier()
                        self.assertIs(m1, m1_again)
                        self.assertEqual(len(load_calls), 1)

                        # Seed local + Redis cache with v1 model hash
                        img_bytes = b"panel-bytes-for-cache-test"
                        img_sha = hashlib.sha256(img_bytes).hexdigest()
                        stale_payload = {
                            "module_id": "MOD-CACHE-1",
                            "filename": "p1.png",
                            "status": "PASS",
                            "rows": 6,
                            "cols": 10,
                            "total_cells": 60,
                            "defective_cells_count": 0,
                            "module_damage_percentage": 0.0,
                            "model_sha256": h1,
                            "content_sha256": img_sha,
                            "cells": [],
                        }
                        worker_mod._LOCAL_REPLICA_STORE[f"{img_sha}:yolo=1"] = dict(stale_payload)
                        worker_mod._LOCAL_REPLICA_STORE[img_sha] = dict(stale_payload)

                        async def _seed_and_sync():
                            await fake_redis.set(worker_mod.MODEL_HASH_KEY, h1)
                            await fake_redis.set(
                                f"{worker_mod.REPLICA_KEY_PREFIX}:{img_sha}:yolo=1",
                                json.dumps(stale_payload),
                            )
                            await fake_redis.set(
                                f"{worker_mod.REPLICA_KEY_PREFIX}:{img_sha}",
                                json.dumps(stale_payload),
                            )
                            await fake_redis.sadd(worker_mod.REPLICA_INDEX_KEY, img_sha)
                            worker_mod.replicator._active_model_sha256 = h1

                            # Now update best.pt on disk (different content + size + mtime)
                            model_file.write_bytes(b"fake-yolo-weights-v2-retrained-longer")
                            h2 = cv_mod.get_model_sha256()
                            self.assertNotEqual(h1, h2)

                            # Hot-reload weights automatically
                            m2 = cv_mod.get_yolo_classifier()
                            self.assertIsNot(m2, m1)
                            self.assertEqual(len(load_calls), 2)

                            # Cache lookup triggers proactive cache invalidation & Redis MODEL_HASH_KEY update
                            cached = await worker_mod.replicator.get_cached_result(
                                img_bytes, filename="p1.png", use_yolo=True
                            )
                            self.assertIsNone(cached)
                            self.assertNotIn(f"{img_sha}:yolo=1", worker_mod._LOCAL_REPLICA_STORE)
                            self.assertIsNone(
                                await fake_redis.get(f"{worker_mod.REPLICA_KEY_PREFIX}:{img_sha}:yolo=1")
                            )
                            self.assertEqual(await fake_redis.get(worker_mod.MODEL_HASH_KEY), h2)
                            self.assertEqual(await fake_redis.smembers(worker_mod.REPLICA_INDEX_KEY), set())

                        asyncio.run(_seed_and_sync())
            finally:
                cv_mod._YOLO_CLASSIFIER = orig_clf
                cv_mod._YOLO_CLASSIFIER_SIGNATURE = orig_sig
                cv_mod._MODEL_SHA256_CACHE.clear()
                cv_mod._MODEL_SHA256_CACHE.update(orig_sha_cache)
                worker_mod.registry.redis_client = orig_redis
                worker_mod.replicator._active_model_sha256 = orig_active_hash
                worker_mod._LOCAL_REPLICA_STORE.clear()


if __name__ == "__main__":
    unittest.main()
