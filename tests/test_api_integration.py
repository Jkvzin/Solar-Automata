"""
Integration Tests for Node 1 (Gateway) and Node 2 (Worker)
==========================================================
Verifies:
- Node 2 standalone endpoints (/health, /api/v1/registry/node, /api/v1/replicas/stats, /api/v1/process-module)
- Node 2 service discovery heartbeat registration (Redis + memory fallback)
- Node 2 Primary-Backup result replication, Read-Your-Writes distributed cache hit, and model consistency
- Node 1 static and console serving (/ and /fixtures/...)
- Node 1 bulk orchestrator (/api/v1/analyze/bulk) with concurrent dispatch
- Telemetry aggregation calculations and JSON contract conformity
"""

import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
import httpx

# Add paths to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "node1_gateway"))
sys.path.insert(0, str(ROOT_DIR / "node2_worker"))

import node1_gateway.auth as auth_module
import node1_gateway.main as gateway_module
from node1_gateway.main import app as gateway_app
import node2_worker.main as worker_module
from node2_worker.main import app as worker_app

ISOLATED_TEST_REDIS_URL = "redis://luminapv-test-isolated.invalid:6379/0"


class TestDistributedAPIIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixtures_dir = ROOT_DIR / "tests" / "fixtures"
        cls._al_temp_dir = tempfile.TemporaryDirectory()
        cls._orig_al_dir = os.environ.get("ACTIVE_LEARNING_DIR")
        os.environ["ACTIVE_LEARNING_DIR"] = cls._al_temp_dir.name

        # Issue #56: isolate REDIS_URL by default so local Redis on localhost:6379
        # cannot interfere with unmocked integration tests.
        cls._redis_patchers = [
            patch.dict(os.environ, {"REDIS_URL": ISOLATED_TEST_REDIS_URL}),
            patch.object(auth_module, "REDIS_URL", ISOLATED_TEST_REDIS_URL),
            patch.object(auth_module, "_AUTH_REDIS_CLIENT", None),
            patch.object(gateway_module, "REDIS_URL", ISOLATED_TEST_REDIS_URL),
            patch.object(gateway_module.lock_manager, "redis_url", ISOLATED_TEST_REDIS_URL),
            patch.object(gateway_module.lock_manager, "redis_client", None),
            patch.object(gateway_module.resolver, "redis_url", ISOLATED_TEST_REDIS_URL),
            patch.object(gateway_module.resolver, "redis_client", None),
            patch.object(worker_module, "REDIS_URL", ISOLATED_TEST_REDIS_URL),
            patch.object(worker_module.registry, "redis_url", ISOLATED_TEST_REDIS_URL),
            patch.object(worker_module.registry, "redis_client", None),
            patch.object(worker_module.task_consumer, "redis_url", ISOLATED_TEST_REDIS_URL),
            patch.object(worker_module.task_consumer, "redis_client", None),
        ]
        for p in cls._redis_patchers:
            p.start()
            cls.addClassCleanup(p.stop)

        def _cleanup_al_dir():
            try:
                worker_module.active_learning_collector.flush(timeout=2.0)
            except Exception:
                pass
            if cls._orig_al_dir is None:
                os.environ.pop("ACTIVE_LEARNING_DIR", None)
            else:
                os.environ["ACTIVE_LEARNING_DIR"] = cls._orig_al_dir
            cls._al_temp_dir.cleanup()

        cls.addClassCleanup(_cleanup_al_dir)

        # Mock AWS S3 & SQS clients to prevent network calls/timeouts in test environments
        patcher_s3 = patch.object(gateway_module, "s3_client")
        patcher_sqs = patch.object(gateway_module, "sqs_client")
        cls.mock_s3 = patcher_s3.start()
        cls.mock_sqs = patcher_sqs.start()
        cls.addClassCleanup(patcher_s3.stop)
        cls.addClassCleanup(patcher_sqs.stop)

        cls.worker_client = TestClient(worker_app)
        cls.gateway_client = TestClient(gateway_app)

    def setUp(self):
        self.gateway_client.cookies.clear()
        self.worker_client.cookies.clear()
        from node1_gateway.observability import metrics_collector
        metrics_collector.reset()
        worker_module._SHARED_LOCAL_TASK_QUEUE.clear()
        worker_module._SHARED_LOCAL_RAW_STORAGE.clear()
        worker_module._SHARED_LOCAL_BATCH_STORE.clear()
        worker_module._SHARED_LOCAL_PROCESSING_QUEUES.clear()
        worker_module._SHARED_LOCAL_INFLIGHT_TASKS.clear()
        worker_module._SHARED_LOCAL_DLQ.clear()
        worker_module._SHARED_LOCAL_QUEUE_METRICS["recovered_tasks_count"] = 0
        self.mock_s3.upload_fileobj.side_effect = None
        self.mock_s3.put_object.side_effect = None
        self.mock_sqs.send_message.side_effect = None
        self.mock_sqs.receive_message.side_effect = None
        self.mock_sqs.delete_message.side_effect = None

    # -------------------------------------------------------------------------
    # Node 2 (Worker), Service Discovery & Replication Tests
    # -------------------------------------------------------------------------
    def test_worker_health(self):
        """Worker /health probe returns 200, healthy status, naming, and consistency metadata."""
        response = self.worker_client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "healthy")
        self.assertEqual(data["service"], "node2_worker")
        self.assertIn("node_id", data)
        self.assertIn("service_name", data)
        self.assertIn("dns_name", data)
        self.assertIn("model_sha256", data)
        self.assertEqual(len(data["model_sha256"]), 64)
        self.assertEqual(data["consistency_model"], "read-your-writes")
        self.assertTrue(data["model_consistent"])

    def test_worker_registry_node_endpoint_and_redis_heartbeat(self):
        """Worker /api/v1/registry/node exposes naming metadata and supports Redis heartbeat."""
        response = self.worker_client.get("/api/v1/registry/node")
        self.assertEqual(response.status_code, 200)
        meta = response.json()
        self.assertEqual(meta["service_name"], "service://luminapv-vision-worker")
        self.assertTrue(meta["dns_name"].endswith(".luminapv.local"))
        self.assertEqual(meta["status"], "ONLINE")

        # Verify Redis heartbeat registration and clean shutdown (srem) with mocked Redis client
        mock_redis = AsyncMock()
        worker_module.registry.redis_client = mock_redis
        try:
            hb_meta = asyncio.run(worker_module.registry.register_heartbeat())
            self.assertEqual(hb_meta["registry_backend"], "redis")
            mock_redis.set.assert_awaited_once()
            mock_redis.sadd.assert_awaited_once()

            # Verify stop() removes node key and cleans node_id from Redis Set
            asyncio.run(worker_module.registry.stop())
            mock_redis.delete.assert_awaited_once_with(
                f"{worker_module.REGISTRY_KEY_PREFIX}:{worker_module.registry.node_id}"
            )
            mock_redis.srem.assert_awaited_once_with(
                f"{worker_module.REGISTRY_KEY_PREFIX}:nodes",
                worker_module.registry.node_id,
            )
            mock_redis.close.assert_awaited_once()
        finally:
            worker_module.registry.redis_client = None

    def test_worker_process_module_valid(self):
        """Worker processes valid module scan and returns contract conforming JSON with replication metadata."""
        worker_module._LOCAL_REPLICA_STORE.clear()
        img_path = self.fixtures_dir / "scan_module_6x10_pass.png"
        with open(img_path, "rb") as f:
            raw_bytes = f.read()

        files = {"file": ("scan_module_6x10_pass.png", raw_bytes, "image/png")}
        response = self.worker_client.post("/api/v1/process-module?use_yolo=false&use_cache=false", files=files)
        self.assertEqual(response.status_code, 200)
        data = response.json()

        self.assertIn("module_id", data)
        self.assertEqual(data["filename"], "scan_module_6x10_pass.png")
        self.assertEqual(data["rows"], 6)
        self.assertEqual(data["cols"], 10)
        self.assertEqual(data["total_cells"], 60)
        self.assertEqual(data["status"], "PASS")
        self.assertIn("processed_by_node", data)
        self.assertIn("model_sha256", data)
        self.assertIn("content_sha256", data)
        self.assertTrue(data["replicated"])
        self.assertFalse(data["cache_hit"])
        self.assertEqual(data["consistency_model"], "read-your-writes")
        self.assertEqual(len(data["cells"]), 60)

    def test_worker_distributed_replication_and_read_your_writes_cache(self):
        """Worker replicates ModuleResult and serves Read-Your-Writes cache hit on subsequent requests."""
        worker_module._LOCAL_REPLICA_STORE.clear()
        img_path = self.fixtures_dir / "scan_module_6x10_pass.png"
        with open(img_path, "rb") as f:
            raw_bytes = f.read()

        # 1st request: cache miss -> evaluates and replicates
        res1 = self.worker_client.post(
            "/api/v1/process-module?use_yolo=false&use_cache=true",
            files={"file": ("scan_01.png", raw_bytes, "image/png")}
        )
        self.assertEqual(res1.status_code, 200)
        d1 = res1.json()
        self.assertTrue(d1["replicated"])
        self.assertFalse(d1["cache_hit"])
        content_hash = d1["content_sha256"]

        # 2nd request with same image content: Read-Your-Writes cache HIT
        res2 = self.worker_client.post(
            "/api/v1/process-module?use_yolo=false&use_cache=true",
            files={"file": ("scan_02.png", raw_bytes, "image/png")}
        )
        self.assertEqual(res2.status_code, 200)
        d2 = res2.json()
        self.assertTrue(d2["replicated"])
        self.assertTrue(d2["cache_hit"])
        self.assertEqual(d2["content_sha256"], content_hash)
        self.assertEqual(d2["filename"], "scan_02.png")

        # Verify GET /api/v1/replicas/{content_sha256} (generic lookup + strict use_yolo isolation)
        replica_resp = self.worker_client.get(f"/api/v1/replicas/{content_hash}")
        self.assertEqual(replica_resp.status_code, 200)
        self.assertEqual(replica_resp.json()["content_sha256"], content_hash)
        self.assertEqual(
            self.worker_client.get(f"/api/v1/replicas/{content_hash}?use_yolo=false").status_code,
            200,
        )
        self.assertEqual(
            self.worker_client.get(f"/api/v1/replicas/{content_hash}?use_yolo=true").status_code,
            404,
        )

        # Verify GET /api/v1/replicas/stats
        stats_resp = self.worker_client.get("/api/v1/replicas/stats")
        self.assertEqual(stats_resp.status_code, 200)
        stats = stats_resp.json()
        self.assertEqual(stats["consistency_model"], "read-your-writes")
        self.assertEqual(stats["replication_strategy"], "primary-backup")
        self.assertTrue(stats["model_consistent"])
        self.assertGreaterEqual(stats["total_replicated_modules"], 1)
        self.assertGreaterEqual(stats["cache_hits"], 1)

    def test_worker_local_lru_replica_store_capacity_eviction(self):
        """Local LRUReplicaStore evicts least recently used items when capacity is exceeded."""
        lru = worker_module.LRUReplicaStore(max_size=3)
        lru["hash_1"] = {"id": 1}
        lru["hash_2"] = {"id": 2}
        lru["hash_3"] = {"id": 3}
        self.assertEqual(len(lru), 3)

        # Access hash_1 so it becomes most recently used (hash_2 becomes oldest)
        _ = lru.get("hash_1")

        # Insert hash_4 -> should evict hash_2
        lru["hash_4"] = {"id": 4}
        self.assertEqual(len(lru), 3)
        self.assertNotIn("hash_2", lru)
        self.assertIn("hash_1", lru)
        self.assertIn("hash_3", lru)
        self.assertIn("hash_4", lru)

    def test_worker_cache_invalid_schema_degrades_to_cache_miss(self):
        """get_cached_result safely degrades to cache miss when cached payload has incompatible schema."""
        worker_module._LOCAL_REPLICA_STORE.clear()
        img_path = self.fixtures_dir / "scan_module_6x10_pass.png"
        with open(img_path, "rb") as f:
            raw_bytes = f.read()

        import hashlib
        content_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        content_key = f"{content_sha256}:yolo=0"

        # Inject corrupted/incompatible schema payload into local replica store
        worker_module._LOCAL_REPLICA_STORE[content_key] = {
            "filename": "corrupted_schema.png",
            "model_sha256": worker_module.get_model_sha256(),
            "rows": "invalid_type_not_an_int",
            # missing required fields like cols, total_cells, status, etc.
        }

        misses_before = worker_module.replicator.cache_misses
        cached = asyncio.run(
            worker_module.replicator.get_cached_result(
                raw_bytes,
                filename="scan_module_6x10_pass.png",
                use_yolo=False,
            )
        )
        self.assertIsNone(cached)
        self.assertEqual(worker_module.replicator.cache_misses, misses_before + 1)
        self.assertNotIn(content_key, worker_module._LOCAL_REPLICA_STORE)

        # Full endpoint request should recompute cleanly (HTTP 200) after schema cache miss
        worker_module._LOCAL_REPLICA_STORE[content_key] = {
            "filename": "corrupted_schema.png",
            "model_sha256": worker_module.get_model_sha256(),
        }
        res = self.worker_client.post(
            "/api/v1/process-module?use_yolo=false&use_cache=true",
            files={"file": ("scan_module_6x10_pass.png", raw_bytes, "image/png")},
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertFalse(data["cache_hit"])
        self.assertTrue(data["replicated"])

    def test_worker_replication_stats_purges_expired_redis_hashes(self):
        """get_replication_stats purges expired hashes from REPLICA_INDEX_KEY in Redis."""
        worker_module._LOCAL_REPLICA_STORE.clear()
        mock_redis = AsyncMock()
        mock_redis.get.return_value = worker_module.get_model_sha256()
        mock_redis.smembers.return_value = {"valid_hash_aaa", "expired_hash_bbb"}
        mock_redis.exists.side_effect = lambda key: 1 if "valid_hash_aaa" in key else 0

        worker_module.registry.redis_client = mock_redis
        try:
            stats = asyncio.run(worker_module.replicator.get_replication_stats())
            self.assertEqual(stats["total_replicated_modules"], 1)
            self.assertEqual(stats["replicated_keys"], ["valid_hash_aaa"])
            mock_redis.srem.assert_awaited_once_with(
                worker_module.REPLICA_INDEX_KEY, "expired_hash_bbb"
            )
        finally:
            worker_module.registry.redis_client = None

    def test_worker_corrupted_image_returns_422(self):
        """Worker returns HTTP 422 with structured detail when image is corrupt."""
        files = {"file": ("corrupt.png", b"this is completely corrupted bytes", "image/png")}
        response = self.worker_client.post("/api/v1/process-module", files=files)
        self.assertEqual(response.status_code, 422)
        data = response.json()
        self.assertIn("detail", data)

    # -------------------------------------------------------------------------
    # Node 1 (Gateway) Tests
    # -------------------------------------------------------------------------
    def test_gateway_serves_console_html(self):
        """Gateway GET / serves frontend/index.html."""
        response = self.gateway_client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.headers.get("content-type", ""))
        self.assertIn("LuminaPV", response.text)
        self.assertIn("POST /api/v1/analyze/bulk", response.text)
        self.assertIn("css/variables.css", response.text)
        self.assertIn("js/app.js", response.text)

    def test_gateway_serves_modular_frontend_assets(self):
        """Gateway serves mounted static CSS and JS modules."""
        css_resp = self.gateway_client.get("/css/variables.css")
        self.assertEqual(css_resp.status_code, 200)
        self.assertIn("--defect", css_resp.text)

        layout_resp = self.gateway_client.get("/css/layout.css")
        self.assertEqual(layout_resp.status_code, 200)

        comp_resp = self.gateway_client.get("/css/components.css")
        self.assertEqual(comp_resp.status_code, 200)

        js_resp = self.gateway_client.get("/js/app.js")
        self.assertEqual(js_resp.status_code, 200)
        self.assertIn("LuminaPV", js_resp.text)

    def test_gateway_serves_legacy_console(self):
        """Gateway GET /legacy serves backwards-compatible monolithic console."""
        response = self.gateway_client.get("/legacy")
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.headers.get("content-type", ""))
        self.assertIn("LuminaPV", response.text)

    def test_gateway_serves_fixtures(self):
        """Gateway GET /fixtures/luminapv-batch-sample.json serves sample JSON."""
        response = self.gateway_client.get("/fixtures/luminapv-batch-sample.json")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("batch_summary", data)
        self.assertIn("modules", data)

    def test_gateway_bulk_analysis_end_to_end_mocked(self):
        """
        Tests Gateway POST /api/v1/analyze/bulk returning HTTP 202 Accepted with poll_url,
        and polling GET /api/v1/batches/{batch_id} returning aggregated batch metrics:
        total_modules = len(modules)
        defective_modules_count = count(status == 'FAIL')
        batch_failure_percentage = (defective_modules_count / total_modules) * 100
        average_cell_degradation_percentage = mean(module_damage_percentage)
        """
        mock_module_pass = {
            "module_id": "MOD-2026-001",
            "filename": "scan_01.png",
            "status": "PASS",
            "rows": 6,
            "cols": 10,
            "total_cells": 60,
            "defective_cells_count": 1,
            "module_damage_percentage": 1.7,
            "processed_by_node": "worker-1",
            "replicated": True,
            "consistency_model": "read-your-writes",
            "cells": []
        }
        mock_module_fail = {
            "module_id": "MOD-2026-002",
            "filename": "scan_02.png",
            "status": "FAIL",
            "rows": 6,
            "cols": 12,
            "total_cells": 72,
            "defective_cells_count": 12,
            "module_damage_percentage": 16.7,
            "processed_by_node": "worker-2",
            "replicated": True,
            "consistency_model": "read-your-writes",
            "cells": []
        }

        files = [
            ("files", ("scan_01.png", b"fake_bytes_1", "image/png")),
            ("files", ("scan_02.png", b"fake_bytes_2", "image/png"))
        ]
        # Ingestion returns HTTP 202 Accepted immediately
        response = self.gateway_client.post("/api/v1/analyze/bulk", files=files)
        self.assertEqual(response.status_code, 202)
        init_data = response.json()
        self.assertEqual(init_data["status"], "QUEUED")
        self.assertEqual(init_data["total_queued"], 2)
        batch_id = init_data["batch_id"]
        poll_url = init_data["poll_url"]
        self.assertIn(batch_id, poll_url)

        # Workers update batch state upon completion
        asyncio.run(worker_module.task_consumer.update_batch_tracker(batch_id, mock_module_pass))
        asyncio.run(worker_module.task_consumer.update_batch_tracker(batch_id, mock_module_fail))

        # Polling endpoint returns completed status and consolidated summary
        poll_resp = self.gateway_client.get(poll_url)
        self.assertEqual(poll_resp.status_code, 200)
        data = poll_resp.json()
        self.assertEqual(data["status"], "COMPLETED")
        self.assertEqual(data["progress_percentage"], 100.0)

        # Verify Batch Summary contract
        self.assertIn("batch_summary", data)
        summary = data["batch_summary"]
        self.assertEqual(summary["total_modules"], 2)
        self.assertEqual(summary["defective_modules_count"], 1)
        self.assertEqual(summary["batch_failure_percentage"], 50.0)
        # Average degradation: (1.7 + 16.7) / 2 = 9.2%
        self.assertEqual(summary["average_cell_degradation_percentage"], 9.2)

        # Verify modules list
        self.assertEqual(len(data["modules"]), 2)
        self.assertEqual(data["modules"][0]["module_id"], "MOD-2026-001")
        self.assertEqual(data["modules"][1]["module_id"], "MOD-2026-002")

    def test_gateway_bulk_analysis_with_real_worker_direct(self):
        """
        Tests asynchronous Work Queue ingestion and Competing Consumer execution
        using real module scans and verifying the batch polling contract.
        """
        img1_path = self.fixtures_dir / "scan_module_6x10_pass.png"
        img2_path = self.fixtures_dir / "scan_module_6x12_fail.png"

        with open(img1_path, "rb") as f1, open(img2_path, "rb") as f2:
            f1_bytes = f1.read()
            f2_bytes = f2.read()

        files = [
            ("files", ("scan_module_6x10_pass.png", f1_bytes, "image/png")),
            ("files", ("scan_module_6x12_fail.png", f2_bytes, "image/png"))
        ]
        # Ingestion returns HTTP 202 Accepted
        response = self.gateway_client.post("/api/v1/analyze/bulk", files=files)
        self.assertEqual(response.status_code, 202)
        init_data = response.json()
        batch_id = init_data["batch_id"]
        poll_url = init_data["poll_url"]

        # Worker consumes both tasks from the work queue
        p1 = asyncio.run(worker_module.task_consumer.poll_and_process_one())
        p2 = asyncio.run(worker_module.task_consumer.poll_and_process_one())
        self.assertTrue(p1)
        self.assertTrue(p2)

        # Poll batch status: must be COMPLETED with 2 modules
        poll_resp = self.gateway_client.get(poll_url)
        self.assertEqual(poll_resp.status_code, 200)
        data = poll_resp.json()

        self.assertEqual(data["status"], "COMPLETED")
        self.assertEqual(data["progress_percentage"], 100.0)
        summary = data["batch_summary"]
        self.assertEqual(summary["total_modules"], 2)
        self.assertEqual(summary["defective_modules_count"], 1)
        self.assertEqual(summary["batch_failure_percentage"], 50.0)
        self.assertGreater(summary["average_cell_degradation_percentage"], 0.0)

        modules = data["modules"]
        self.assertEqual(len(modules), 2)
        statuses = {m["status"] for m in modules}
        self.assertIn("PASS", statuses)
        self.assertIn("FAIL", statuses)

    # -------------------------------------------------------------------------
    # Issue #3: Leader Election & Coordination Tests
    # -------------------------------------------------------------------------
    def test_worker_health_leader_election_telemetry(self):
        """Worker /health probe exposes leader election metadata: role, term, and leader_id."""
        response = self.worker_client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("role", data)
        self.assertIn("term", data)
        self.assertIn("leader_id", data)
        self.assertIn(data["role"], ["LEADER", "FOLLOWER"])
        self.assertIsInstance(data["term"], int)
        self.assertGreaterEqual(data["term"], 1)

    def test_worker_cluster_election_step_down_and_reelect(self):
        """Worker POST /api/v1/cluster/election supports step_down simulation and re-election."""
        # 1. Step down
        resp_step = self.worker_client.post("/api/v1/cluster/election?action=step_down")
        self.assertEqual(resp_step.status_code, 200)
        step_data = resp_step.json()
        self.assertEqual(step_data["status"], "election_triggered")
        self.assertEqual(step_data["role"], "FOLLOWER")

        # 2. Re-elect
        resp_elect = self.worker_client.post("/api/v1/cluster/election?action=reelect")
        self.assertEqual(resp_elect.status_code, 200)
        elect_data = resp_elect.json()
        self.assertEqual(elect_data["status"], "election_evaluated")
        self.assertIn(elect_data["role"], ["LEADER", "FOLLOWER"])

    def test_worker_leader_election_with_mocked_redis(self):
        """Worker LeaderElectionManager acquires atomic lease (SET ... NX EX 8) and updates term in Redis."""
        mock_redis = AsyncMock()
        mock_redis.get.return_value = None  # No current leader
        mock_redis.incr.return_value = 2    # Term incremented
        mock_redis.set.return_value = True  # Lease acquired

        worker_module.registry.redis_client = mock_redis
        try:
            res = asyncio.run(worker_module.election_manager.elect_or_renew())
            self.assertEqual(res["role"], "LEADER")
            self.assertEqual(res["term"], 2)
            self.assertEqual(res["leader_id"], worker_module.registry.node_id)
            mock_redis.set.assert_awaited()
        finally:
            worker_module.registry.redis_client = None

    # -------------------------------------------------------------------------
    # Issue #3: Distributed Mutual Exclusion (DistributedLock) Tests
    # -------------------------------------------------------------------------
    def test_distributed_lock_acquisition_release_and_collision(self):
        """DistributedLock acquires lock, tracks active locks, and blocks conflicting concurrent acquires."""
        lock1 = gateway_module.lock_manager.create_lock("lock:module:test_hash_abc", ttl_seconds=10)
        lock2 = gateway_module.lock_manager.create_lock("lock:module:test_hash_abc", ttl_seconds=10)

        # 1. First acquire succeeds
        acquired1 = asyncio.run(lock1.acquire())
        self.assertTrue(acquired1)

        # 2. Verify active locks tracking
        active = asyncio.run(gateway_module.lock_manager.get_active_locks())
        self.assertTrue(any(item["resource"] == "lock:module:test_hash_abc" for item in active))

        # 3. Second acquire for the same resource fails while held
        acquired2 = asyncio.run(lock2.acquire(timeout=0.1))
        self.assertFalse(acquired2)

        # 4. Release lock 1
        released1 = asyncio.run(lock1.release())
        self.assertTrue(released1)

        # 5. Lock 2 can now acquire
        acquired2_after = asyncio.run(lock2.acquire(timeout=0.5))
        self.assertTrue(acquired2_after)
        asyncio.run(lock2.release())

    def test_distributed_lock_redis_lua_integration(self):
        """DistributedLock interacts with Redis SET NX and Lua atomic script correctly."""
        mock_redis = AsyncMock()
        mock_redis.set.return_value = True
        mock_redis.eval.return_value = 1

        lock = gateway_module.DistributedLock(
            resource="lock:module:redis_test_123",
            ttl_seconds=30,
            redis_client=mock_redis
        )

        acq = asyncio.run(lock.acquire())
        self.assertTrue(acq)
        mock_redis.set.assert_awaited_once()

        rel = asyncio.run(lock.release())
        self.assertTrue(rel)
        mock_redis.eval.assert_awaited_once()

    # -------------------------------------------------------------------------
    # Issue #3: AWS S3/SQS Ingestion Resilience Tests
    # -------------------------------------------------------------------------
    def test_gateway_bulk_analysis_aws_failure_resilience(self):
        """Gateway analyze_bulk enqueues into local fallback and does not fail with HTTP 500 if AWS S3/SQS encounters an error."""
        # Force mock S3 and SQS to raise exceptions to simulate missing AWS credentials / network outage
        self.mock_s3.upload_fileobj.side_effect = Exception("AWS Access Denied / Invalid Credentials")
        self.mock_sqs.send_message.side_effect = Exception("AWS SQS Unreachable")

        img1_path = self.fixtures_dir / "scan_module_6x10_pass.png"
        with open(img1_path, "rb") as f1:
            f1_bytes = f1.read()

        files = [("files", ("scan_module_6x10_pass.png", f1_bytes, "image/png"))]
        # Should succeed with HTTP 202 Accepted, safely enqueuing in fallback queue
        response = self.gateway_client.post("/api/v1/analyze/bulk", files=files)
        self.assertEqual(response.status_code, 202)
        data = response.json()
        self.assertEqual(data["status"], "QUEUED")
        self.assertEqual(data["total_queued"], 1)

        # Worker can consume from local fallback queue
        processed = asyncio.run(worker_module.task_consumer.poll_and_process_one())
        self.assertTrue(processed)

        # Polling status confirms completion
        poll_resp = self.gateway_client.get(data["poll_url"])
        self.assertEqual(poll_resp.status_code, 200)
        self.assertEqual(poll_resp.json()["status"], "COMPLETED")

        # Reset mocks side effect for subsequent tests
        self.mock_s3.upload_fileobj.side_effect = None
        self.mock_sqs.send_message.side_effect = None

    # -------------------------------------------------------------------------
    # Issue #4: Dynamic Name Resolution, Load Balancing & Failover Tests
    # -------------------------------------------------------------------------
    def test_service_catalog_resolver_dynamic_names(self):
        """ServiceCatalogResolver resolves logical service name to active healthy endpoints from Redis."""
        mock_redis = AsyncMock()
        mock_redis.smembers.return_value = {"worker-1", "worker-2"}
        node1_data = json.dumps({
            "node_id": "worker-1",
            "endpoint": "http://worker-1.luminapv.local:8001",
            "status": "ONLINE",
            "role": "LEADER"
        })
        node2_data = json.dumps({
            "node_id": "worker-2",
            "endpoint": "http://worker-2.luminapv.local:8002",
            "status": "ONLINE",
            "role": "FOLLOWER"
        })
        mock_redis.get.side_effect = lambda key: node1_data if "worker-1" in key else node2_data

        resolver = gateway_module.ServiceCatalogResolver(
            redis_url="redis://localhost:6379",
            default_url="http://localhost:8001",
            service_name="service://luminapv-vision-worker"
        )
        resolver.redis_client = mock_redis

        endpoints = asyncio.run(resolver.get_healthy_endpoints())
        self.assertEqual(len(endpoints), 2)
        self.assertIn("http://worker-1.luminapv.local:8001", endpoints)
        self.assertIn("http://worker-2.luminapv.local:8002", endpoints)

    def test_gateway_automatic_failover(self):
        """dispatch_module_to_worker performs automatic failover if the primary worker is unreachable."""
        calls = []

        async def mock_post(url, files, headers=None):
            calls.append(url)
            if "worker-1" in url:
                # Primary fails with connection error
                raise httpx.ConnectError("Connection refused to worker-1")
            # Failover worker succeeds
            mock_resp = unittest.mock.MagicMock()
            mock_resp.status_code = 200
            mock_resp.json.return_value = {
                "module_id": "MOD-FAILOVER",
                "filename": "scan.png",
                "status": "PASS",
                "processed_by_node": "worker-2"
            }
            return mock_resp

        mock_client = AsyncMock()
        mock_client.post.side_effect = mock_post

        result = asyncio.run(gateway_module.dispatch_module_to_worker(
            client=mock_client,
            file_bytes=b"fake_bytes",
            filename="scan.png",
            content_type="image/png",
            target_worker_url="http://worker-1.luminapv.local:8001",
            candidate_worker_urls=["http://worker-1.luminapv.local:8001", "http://worker-2.luminapv.local:8002"]
        ))

        self.assertEqual(result["module_id"], "MOD-FAILOVER")
        self.assertEqual(result["processed_by_node"], "worker-2")
        self.assertEqual(len(calls), 2)
        self.assertIn("worker-1.luminapv.local:8001", calls[0])
        self.assertIn("worker-2.luminapv.local:8002", calls[1])

    def test_gateway_round_robin_balancing(self):
        """Tests Competing Consumers work queue distribution across multiple worker nodes."""
        from node2_worker.sqs_task_consumer import WorkerTaskConsumer

        consumer_1 = WorkerTaskConsumer(node_id="worker-1", aws_ingestion_enabled=False)
        consumer_2 = WorkerTaskConsumer(node_id="worker-2", aws_ingestion_enabled=False)

        img_path = self.fixtures_dir / "scan_module_6x10_pass.png"
        with open(img_path, "rb") as f:
            raw_bytes = f.read()

        files = [
            ("files", ("scan_a.png", raw_bytes, "image/png")),
            ("files", ("scan_b.png", raw_bytes, "image/png")),
            ("files", ("scan_c.png", raw_bytes, "image/png")),
            ("files", ("scan_d.png", raw_bytes, "image/png"))
        ]
        resp = self.gateway_client.post("/api/v1/analyze/bulk", files=files)
        self.assertEqual(resp.status_code, 202)
        batch_id = resp.json()["batch_id"]

        # Consumers compete for tasks from the shared work queue
        p1 = asyncio.run(consumer_1.poll_and_process_one())
        p2 = asyncio.run(consumer_2.poll_and_process_one())
        p3 = asyncio.run(consumer_1.poll_and_process_one())
        p4 = asyncio.run(consumer_2.poll_and_process_one())
        self.assertTrue(p1)
        self.assertTrue(p2)
        self.assertTrue(p3)
        self.assertTrue(p4)

        # Check completed batch
        batch_resp = self.gateway_client.get(f"/api/v1/batches/{batch_id}")
        self.assertEqual(batch_resp.status_code, 200)
        b_data = batch_resp.json()
        self.assertEqual(b_data["status"], "COMPLETED")
        self.assertEqual(b_data["completed_modules"], 4)

        nodes_used = {m["processed_by_node"] for m in b_data["modules"]}
        self.assertIn("worker-1", nodes_used)
        self.assertIn("worker-2", nodes_used)

    # -------------------------------------------------------------------------
    # Issue #4: Cluster Telemetry Endpoint Tests
    # -------------------------------------------------------------------------
    def test_gateway_cluster_status_endpoint(self):
        """Gateway GET /api/v1/cluster/status exposes complete distributed telemetry."""
        response = self.gateway_client.get("/api/v1/cluster/status")
        self.assertEqual(response.status_code, 200)
        data = response.json()

        self.assertEqual(data["status"], "healthy")
        self.assertIn("leader_id", data)
        self.assertIn("term", data)
        self.assertIn("naming_scheme", data)
        self.assertEqual(data["naming_scheme"]["service_name"], "service://luminapv-vision-worker")
        self.assertEqual(data["naming_scheme"]["dns_domain"], "luminapv.local")
        self.assertIn("consistency_model", data)
        self.assertIn("nodes", data)
        self.assertIsInstance(data["nodes"], list)
        self.assertIn("active_locks", data)
        self.assertIsInstance(data["active_locks"], list)
        self.assertIn("replication_stats", data)

    def test_gateway_cluster_election_endpoint(self):
        """Gateway POST /api/v1/cluster/election requires admin RBAC and triggers re-election."""
        # Unauthenticated request must return 401
        unauth_resp = self.gateway_client.post("/api/v1/cluster/election?action=step_down")
        self.assertEqual(unauth_resp.status_code, 401)

        # Seeded admin logs in to authorize creating a dedicated admin account
        seed_login = self.gateway_client.post(
            "/api/auth/login",
            json={"email": "operador@luminapv.local", "password": "LuminaPV@2026"},
        )
        self.assertEqual(seed_login.status_code, 200)
        seed_admin_tok = seed_login.json()["access_token"]

        # Register an admin user (authorized by seeded admin) and trigger election
        reg_resp = self.gateway_client.post(
            "/api/auth/register",
            json={
                "name": "Admin Election",
                "email": f"admin.elec.{os.getpid()}.{id(self)}@luminapv.local",
                "password": "AdminPassword!123",
                "role": "admin",
            },
            headers={"Authorization": f"Bearer {seed_admin_tok}"},
        )
        if reg_resp.status_code == 201:
            admin_token = reg_resp.json()["access_token"]
        else:
            login_resp = self.gateway_client.post(
                "/api/auth/login",
                json={"email": f"admin.elec.{os.getpid()}.{id(self)}@luminapv.local", "password": "AdminPassword!123"},
            )
            admin_token = login_resp.json()["access_token"]

        response = self.gateway_client.post(
            "/api/v1/cluster/election?action=step_down",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "election_triggered")
        self.assertEqual(data["action"], "step_down")
        self.assertIn("message", data)

    # -------------------------------------------------------------------------
    # Issue #15: Authentication System & S3 Repository Adapter Tests
    # -------------------------------------------------------------------------
    def test_auth_login_default_operator_and_verify_me(self):
        """POST /api/auth/login authenticates default seeded operator and GET /api/auth/me validates JWT."""
        login_resp = self.gateway_client.post(
            "/api/auth/login",
            json={"email": "operador@luminapv.local", "password": "LuminaPV@2026"},
        )
        self.assertEqual(login_resp.status_code, 200)
        payload = login_resp.json()
        self.assertIn("access_token", payload)
        self.assertEqual(payload["token_type"], "Bearer")
        self.assertEqual(payload["user"]["email"], "operador@luminapv.local")

        token = payload["access_token"]
        me_resp = self.gateway_client.get(
            "/api/auth/me",
            headers={"Authorization": f"Bearer {token}"},
        )
        self.assertEqual(me_resp.status_code, 200)
        me_data = me_resp.json()
        self.assertEqual(me_data["email"], "operador@luminapv.local")

    def test_auth_register_duplicate_and_logout_revocation(self):
        """POST /api/auth/register creates new operator, rejects duplicate email (409), and POST /api/auth/logout revokes JWT."""
        seed_login = self.gateway_client.post(
            "/api/auth/login",
            json={"email": "operador@luminapv.local", "password": "LuminaPV@2026"},
        )
        self.assertEqual(seed_login.status_code, 200)
        admin_hdr = {"Authorization": f"Bearer {seed_login.json()['access_token']}"}

        reg_resp = self.gateway_client.post(
            "/api/auth/register",
            json={
                "name": "Engenheira Solar",
                "email": "eng.solar@luminapv.local",
                "password": "StrongPassword!123",
                "role": "engineer",
            },
            headers=admin_hdr,
        )
        self.assertEqual(reg_resp.status_code, 201)
        reg_data = reg_resp.json()
        token = reg_data["access_token"]
        self.assertEqual(reg_data["user"]["email"], "eng.solar@luminapv.local")
        self.assertEqual(reg_data["user"]["role"], "engineer")

        # Duplicate registration must return 409 Conflict
        dup_resp = self.gateway_client.post(
            "/api/auth/register",
            json={
                "name": "Engenheira Solar Dup",
                "email": "eng.solar@luminapv.local",
                "password": "StrongPassword!123",
                "role": "engineer",
            },
            headers=admin_hdr,
        )
        self.assertEqual(dup_resp.status_code, 409)

        # Logout revokes token jti
        logout_resp = self.gateway_client.post(
            "/api/auth/logout",
            headers={"Authorization": f"Bearer {token}"},
        )
        self.assertEqual(logout_resp.status_code, 200)
        self.assertEqual(logout_resp.json()["status"], "logged_out")

        # Subsequent /api/auth/me with revoked token must return 401
        me_after_logout = self.gateway_client.get(
            "/api/auth/me",
            headers={"Authorization": f"Bearer {token}"},
        )
        self.assertEqual(me_after_logout.status_code, 401)

    def test_s3_user_repository_adapter_contract(self):
        """S3UserRepository persists and retrieves user records via S3 object keys and falls back gracefully."""
        from node1_gateway.auth import S3UserRepository, InMemoryUserRepository, UserRecord, hash_password
        import io

        stored_objects = {}

        mock_s3 = unittest.mock.MagicMock()

        def fake_put_object(Bucket, Key, Body, ContentType, **kwargs):
            self.assertEqual(kwargs.get("ServerSideEncryption"), "AES256")
            stored_objects[(Bucket, Key)] = Body

        def fake_get_object(Bucket, Key):
            if (Bucket, Key) not in stored_objects:
                raise Exception("NoSuchKey")
            return {"Body": io.BytesIO(stored_objects[(Bucket, Key)])}

        mock_s3.put_object.side_effect = fake_put_object
        mock_s3.get_object.side_effect = fake_get_object

        repo = S3UserRepository(
            bucket_name="luminapv-auth-bucket",
            prefix="auth",
            s3_client=mock_s3,
            fallback_repo=InMemoryUserRepository(seed_default=False),
        )

        record = UserRecord(
            user_id="usr-test-s3-001",
            email="s3test@luminapv.local",
            name="S3 Test Operator",
            role="admin",
            password_hash=hash_password("S3SecretPass!99"),
            created_at="2026-04-17T12:00:00+00:00",
            updated_at="2026-04-17T12:00:00+00:00",
        )
        asyncio.run(repo.create_user(record))

        # Verify both primary object and email index object were written to S3
        self.assertTrue(
            any(k.endswith("auth/users/by-id/usr-test-s3-001.json") for (_, k) in stored_objects.keys())
        )
        self.assertTrue(
            any("auth/users/by-email/" in k for (_, k) in stored_objects.keys())
        )

        fetched_by_email = asyncio.run(repo.get_user_by_email("s3test@luminapv.local"))
        self.assertIsNotNone(fetched_by_email)
        self.assertEqual(fetched_by_email.user_id, "usr-test-s3-001")
        self.assertEqual(fetched_by_email.role, "admin")

    # -------------------------------------------------------------------------
    # User Analysis History & S3 Image Gallery Tests
    # -------------------------------------------------------------------------
    def test_user_bulk_upload_partitions_by_user_id(self):
        """Confirms S3 put_object is called with keys starting with users/<user_id>/ when authenticated, and anonymous/ when unauthenticated."""
        asyncio.run(gateway_module.history_service.memory_repo.clear())
        self.mock_s3.put_object.reset_mock()
        self.mock_s3.put_object.side_effect = None

        login_resp = self.gateway_client.post(
            "/api/auth/login",
            json={"email": "operador@luminapv.local", "password": "LuminaPV@2026"},
        )
        self.assertEqual(login_resp.status_code, 200)
        login_data = login_resp.json()
        token = login_data["access_token"]
        user_id = login_data["user"]["user_id"]

        mock_eval = worker_module.ModuleResult(
            module_id="MOD-PART-001",
            filename="module_el_01.png",
            rows=6,
            cols=10,
            total_cells=60,
            defective_cells_count=3,
            module_damage_percentage=5.0,
            status="FAIL",
            processed_by_node="worker-1",
            model_sha256="0" * 64,
            content_sha256="1" * 64,
            replicated=True,
            cache_hit=False,
            consistency_model="read-your-writes",
            cells=[{"index": 0, "row": 0, "col": 0, "is_defective": True, "defect_type": "micro-crack", "confidence": 0.92}],
        )

        with patch("node2_worker.sqs_task_consumer.evaluate_module", return_value=mock_eval):
            files = [("files", ("module_el_01.png", b"raw_image_bytes_01", "image/png"))]
            resp = self.gateway_client.post(
                "/api/v1/analyze/bulk",
                files=files,
                headers={"Authorization": f"Bearer {token}"},
            )
            self.assertEqual(resp.status_code, 202)
            init_data = resp.json()
            batch_id = init_data["batch_id"]
            poll_url = init_data["poll_url"]

            # Competing consumer drains task and writes reports
            p = asyncio.run(worker_module.task_consumer.poll_and_process_one())
            self.assertTrue(p)

            poll_resp = self.gateway_client.get(
                poll_url,
                headers={"Authorization": f"Bearer {token}"},
            )
            self.assertEqual(poll_resp.status_code, 200)
            body = poll_resp.json()
            self.assertEqual(len(body["modules"]), 1)
            mod = body["modules"][0]
            self.assertTrue(mod["s3_image_key"].startswith(f"users/{user_id}/scans/"))
            self.assertTrue(mod["s3_report_key"].startswith(f"users/{user_id}/reports/"))

            put_keys = [
                call.kwargs.get("Key") or (call.args[1] if len(call.args) > 1 else "")
                for call in self.mock_s3.put_object.call_args_list
            ]
            self.assertTrue(any(k.startswith(f"users/{user_id}/scans/") and k.endswith("_module_el_01.png") for k in put_keys))
            self.assertTrue(any(k.startswith(f"users/{user_id}/reports/") and k.endswith("_MOD-PART-001.json") for k in put_keys))

            # Verify unauthenticated upload is NOT persisted to S3 (kept local-only)
            self.gateway_client.cookies.clear()
            self.mock_s3.put_object.reset_mock()
            anon_resp = self.gateway_client.post(
                "/api/v1/analyze/bulk",
                files=[("files", ("anon_scan.png", b"anon_bytes", "image/png"))],
            )
            self.assertEqual(anon_resp.status_code, 202)
            p_anon = asyncio.run(worker_module.task_consumer.poll_and_process_one())
            self.assertTrue(p_anon)

            anon_poll = self.gateway_client.get(anon_resp.json()["poll_url"])
            self.assertEqual(anon_poll.status_code, 200)
            anon_mod = anon_poll.json()["modules"][0]

            # Verify syncing local unauthenticated modules upon login saves them to S3 without reprocessing
            sync_resp = self.gateway_client.post(
                "/api/v1/user/history/sync",
                json={"modules": [anon_mod]},
                headers={"Authorization": f"Bearer {token}"},
            )
            self.assertEqual(sync_resp.status_code, 200)
            sync_keys = [
                call.kwargs.get("Key") or (call.args[1] if len(call.args) > 1 else "")
                for call in self.mock_s3.put_object.call_args_list
            ]
            self.assertTrue(any(k.startswith(f"users/{user_id}/scans/") and k.endswith("_anon_scan.png") for k in sync_keys))
            self.assertTrue(any(k.startswith(f"users/{user_id}/reports/") and k.endswith(".json") for k in sync_keys))

    def test_get_user_history_requires_auth(self):
        """Confirms HTTP 401 when accessing /api/v1/user/history without a valid Bearer JWT token."""
        resp_list = self.gateway_client.get("/api/v1/user/history")
        self.assertEqual(resp_list.status_code, 401)

        resp_detail = self.gateway_client.get("/api/v1/user/history/MOD-2026-001")
        self.assertEqual(resp_detail.status_code, 401)

        resp_delete = self.gateway_client.delete("/api/v1/user/history/MOD-2026-001")
        self.assertEqual(resp_delete.status_code, 401)

    def test_get_user_history_returns_user_scans(self):
        """Verifies that history returns only the scans belonging to the logged-in operator, with pre-signed S3 URLs, full detail reload, and deletion."""
        asyncio.run(gateway_module.history_service.memory_repo.clear())

        # Authenticate Operator 1 (default operator)
        login_op1 = self.gateway_client.post(
            "/api/auth/login",
            json={"email": "operador@luminapv.local", "password": "LuminaPV@2026"},
        )
        self.assertEqual(login_op1.status_code, 200)
        token_op1 = login_op1.json()["access_token"]
        uid_op1 = login_op1.json()["user"]["user_id"]

        # Register & authenticate Operator 2
        reg_op2 = self.gateway_client.post(
            "/api/auth/register",
            json={
                "name": "Operador Dois",
                "email": "op2.history@luminapv.local",
                "password": "Op2Password!2026",
                "role": "operator",
            },
        )
        if reg_op2.status_code == 409:
            reg_op2 = self.gateway_client.post(
                "/api/auth/login",
                json={"email": "op2.history@luminapv.local", "password": "Op2Password!2026"},
            )
        self.assertIn(reg_op2.status_code, (200, 201))
        token_op2 = reg_op2.json()["access_token"]
        uid_op2 = reg_op2.json()["user"]["user_id"]

        self.mock_s3.generate_presigned_url.side_effect = (
            lambda method, Params, ExpiresIn=3600: f"https://{Params['Bucket']}.s3.us-east-2.amazonaws.com/{Params['Key']}?X-Amz-Expires={ExpiresIn}&sig=mock"
        )

        def make_eval_result(img_bytes, filename, **kwargs):
            mod_id = "MOD-OP1-SCAN" if "op1" in filename else "MOD-OP2-SCAN"
            return worker_module.ModuleResult(
                module_id=mod_id,
                filename=filename,
                status="FAIL" if "op1" in filename else "PASS",
                rows=6,
                cols=10,
                total_cells=60,
                defective_cells_count=4 if "op1" in filename else 0,
                module_damage_percentage=6.7 if "op1" in filename else 0.0,
                processed_by_node="worker-1",
                model_sha256="0" * 64,
                content_sha256="1" * 64,
                replicated=True,
                cache_hit=False,
                consistency_model="read-your-writes",
                cells=[
                    {
                        "index": 12,
                        "row": 1,
                        "col": 2,
                        "is_defective": True,
                        "defect_type": "micro-crack",
                        "confidence": 0.94,
                        "bbox": {"x": 10, "y": 20, "width": 50, "height": 50, "x_pct": 20.0, "y_pct": 16.6, "width_pct": 10.0, "height_pct": 16.6},
                    }
                ] if "op1" in filename else []
            )

        with patch("node2_worker.sqs_task_consumer.evaluate_module", side_effect=make_eval_result):
            # Upload scan as Operator 1
            up1 = self.gateway_client.post(
                "/api/v1/analyze/bulk",
                files=[("files", ("op1_panel.png", b"op1_img_bytes", "image/png"))],
                headers={"Authorization": f"Bearer {token_op1}"},
            )
            self.assertEqual(up1.status_code, 202)
            p1 = asyncio.run(worker_module.task_consumer.poll_and_process_one())
            self.assertTrue(p1)

            # Upload scan as Operator 2
            up2 = self.gateway_client.post(
                "/api/v1/analyze/bulk",
                files=[("files", ("op2_panel.png", b"op2_img_bytes", "image/png"))],
                headers={"Authorization": f"Bearer {token_op2}"},
            )
            self.assertEqual(up2.status_code, 202)
            p2 = asyncio.run(worker_module.task_consumer.poll_and_process_one())
            self.assertTrue(p2)

        # Operator 1 fetches their history -> must only see MOD-OP1-SCAN
        hist_op1 = self.gateway_client.get(
            "/api/v1/user/history?limit=50",
            headers={"Authorization": f"Bearer {token_op1}"},
        )
        self.assertEqual(hist_op1.status_code, 200)
        hist_data_1 = hist_op1.json()
        self.assertEqual(hist_data_1["user_id"], uid_op1)
        self.assertEqual(len(hist_data_1["items"]), 1)
        item1 = hist_data_1["items"][0]
        self.assertEqual(item1["module_id"], "MOD-OP1-SCAN")
        self.assertEqual(item1["filename"], "op1_panel.png")
        self.assertTrue(item1["s3_image_key"].startswith(f"users/{uid_op1}/scans/"))
        self.assertIn(f"users/{uid_op1}/scans/", item1["image_url"])
        self.assertIn("X-Amz-Expires=3600", item1["presigned_url"])

        # Operator 1 fetches full module detail for interactive canvas reload
        detail_op1 = self.gateway_client.get(
            "/api/v1/user/history/MOD-OP1-SCAN",
            headers={"Authorization": f"Bearer {token_op1}"},
        )
        self.assertEqual(detail_op1.status_code, 200)
        detail_json = detail_op1.json()
        self.assertEqual(detail_json["module_id"], "MOD-OP1-SCAN")
        self.assertEqual(len(detail_json["cells"]), 1)
        self.assertEqual(detail_json["cells"][0]["defect_type"], "micro-crack")

        # Operator 1 cannot access Operator 2's module detail
        forbidden_detail = self.gateway_client.get(
            "/api/v1/user/history/MOD-OP2-SCAN",
            headers={"Authorization": f"Bearer {token_op1}"},
        )
        self.assertEqual(forbidden_detail.status_code, 404)

        # Operator 1 deletes their scan
        del_resp = self.gateway_client.delete(
            "/api/v1/user/history/MOD-OP1-SCAN",
            headers={"Authorization": f"Bearer {token_op1}"},
        )
        self.assertEqual(del_resp.status_code, 200)
        self.assertEqual(del_resp.json()["status"], "deleted")

        # History for Operator 1 is now empty
        hist_after_del = self.gateway_client.get(
            "/api/v1/user/history",
            headers={"Authorization": f"Bearer {token_op1}"},
        )
        self.assertEqual(hist_after_del.status_code, 200)
        self.assertEqual(len(hist_after_del.json()["items"]), 0)

        self.mock_s3.generate_presigned_url.side_effect = None

    # -------------------------------------------------------------------------
    # AWS SQS Canonical Event Schema & Audit Consumer Tests
    # -------------------------------------------------------------------------
    def test_build_audit_event_canonical_schema(self):
        """Validates that build_audit_event_payload produces the canonical event schema."""
        from node1_gateway.history import build_audit_event_payload

        module_data = {
            "module_id": "MOD-TEST-001",
            "status": "FAIL",
            "module_damage_percentage": 12.5,
            "processed_by_node": "worker-2",
            "model_sha256": "abcd1234ef567890",
        }
        event = build_audit_event_payload(
            module_data=module_data,
            image_key="users/usr-1/scans/scan_01.png",
            scan_id="scan-xyz-123",
            timestamp="2026-11-10T12:00:00Z"
        )

        self.assertEqual(event["event_type"], "MODULE_INSPECTED")
        self.assertEqual(event["timestamp"], "2026-11-10T12:00:00Z")
        self.assertEqual(event["module_id"], "MOD-TEST-001")
        self.assertEqual(event["scan_id"], "scan-xyz-123")
        self.assertEqual(event["status"], "FAIL")
        self.assertEqual(event["damage_percentage"], 12.5)
        self.assertEqual(event["s3_image_key"], "users/usr-1/scans/scan_01.png")
        self.assertEqual(event["processed_by"], "worker-2")
        self.assertEqual(event["model_sha256"], "abcd1234ef567890")

    def test_persist_module_inspection_publishes_canonical_sqs_event(self):
        """Verifies that persist_module_inspection publishes valid canonical JSON to SQS queue."""
        mock_sqs = unittest.mock.MagicMock()
        gateway_module.history_service._sqs_client_provider = lambda: mock_sqs
        gateway_module.history_service.queue_url = "https://sqs.us-east-2.amazonaws.com/test-queue"

        try:
            module_data = {
                "module_id": "MOD-SQS-001",
                "status": "PASS",
                "module_damage_percentage": 0.0,
                "processed_by_node": "worker-1",
                "model_sha256": "sha256-test-hash",
            }
            test_user = gateway_module.UserRecord(
                user_id="usr-sqs-001",
                email="operador@luminapv.local",
                name="Operador",
                password_hash="",
                created_at="2026-01-01T00:00:00Z",
                updated_at="2026-01-01T00:00:00Z"
            )
            asyncio.run(gateway_module.history_service.persist_module_inspection(
                module_data=module_data,
                image_bytes=b"fake_image_bytes",
                filename="panel_test.png",
                content_type="image/png",
                user=test_user,
                scan_id="scan-abc-456"
            ))

            mock_sqs.send_message.assert_called_once()
            call_kwargs = mock_sqs.send_message.call_args.kwargs
            self.assertEqual(call_kwargs["QueueUrl"], "https://sqs.us-east-2.amazonaws.com/test-queue")
            payload = json.loads(call_kwargs["MessageBody"])
            self.assertEqual(payload["event_type"], "MODULE_INSPECTED")
            self.assertEqual(payload["module_id"], "MOD-SQS-001")
            self.assertEqual(payload["status"], "PASS")
            self.assertEqual(payload["damage_percentage"], 0.0)
            self.assertEqual(payload["processed_by"], "worker-1")
            self.assertEqual(payload["model_sha256"], "sha256-test-hash")
            self.assertTrue(payload["s3_image_key"].startswith("users/usr-sqs-001/scans/"))
        finally:
            gateway_module.history_service._sqs_client_provider = lambda: gateway_module.sqs_client
            gateway_module.history_service.queue_url = gateway_module.QUEUE_URL

    def test_sqs_audit_consumer_process_and_delete_message(self):
        """SQSAuditConsumer parses canonical event, logs structured audit, and deletes from queue via ReceiptHandle."""
        from node1_gateway.sqs_audit_consumer import SQSAuditConsumer

        mock_sqs = unittest.mock.MagicMock()
        consumer = SQSAuditConsumer(
            queue_url="https://sqs.us-east-2.amazonaws.com/test-queue",
            sqs_client_provider=lambda: mock_sqs,
            enabled=True
        )

        canonical_event = {
            "event_type": "MODULE_INSPECTED",
            "timestamp": "2026-11-10T12:00:00Z",
            "module_id": "MOD-2026-777",
            "scan_id": "scan-777",
            "status": "FAIL",
            "damage_percentage": 8.5,
            "s3_image_key": "users/u1/scans/scan_777.png",
            "processed_by": "worker-1",
            "model_sha256": "abc123"
        }
        mock_msg = {
            "MessageId": "msg-12345",
            "ReceiptHandle": "rh-token-xyz-987",
            "Body": json.dumps(canonical_event)
        }

        with self.assertLogs("node1_gateway.sqs_audit", level="INFO") as log_cm:
            processed = asyncio.run(consumer.process_message(mock_msg))

        self.assertIsNotNone(processed)
        self.assertEqual(processed["module_id"], "MOD-2026-777")
        self.assertEqual(processed["status"], "FAIL")
        self.assertEqual(consumer.messages_processed, 1)
        self.assertEqual(consumer.messages_deleted, 1)

        # Verify exact structured audit log
        self.assertTrue(
            any("AUDIT_EVENT: Módulo MOD-2026-777 processado com status FAIL" in log_msg for log_msg in log_cm.output)
        )

        # Verify SQS delete_message was invoked with the exact ReceiptHandle
        mock_sqs.delete_message.assert_called_once_with(
            QueueUrl="https://sqs.us-east-2.amazonaws.com/test-queue",
            ReceiptHandle="rh-token-xyz-987"
        )

    def test_sqs_audit_consumer_batch_and_legacy_fallback(self):
        """SQSAuditConsumer handles batch polling and legacy unstructured message bodies."""
        from node1_gateway.sqs_audit_consumer import SQSAuditConsumer

        mock_sqs = unittest.mock.MagicMock()
        mock_sqs.receive_message.return_value = {
            "Messages": [
                {
                    "MessageId": "m1",
                    "ReceiptHandle": "rh-1",
                    "Body": json.dumps({"event_type": "MODULE_INSPECTED", "module_id": "MOD-1", "status": "PASS", "damage_percentage": 0.0})
                },
                {
                    "MessageId": "m2",
                    "ReceiptHandle": "rh-2",
                    "Body": "legacy/raw/image/key.png"
                }
            ]
        }

        consumer = SQSAuditConsumer(
            queue_url="https://sqs.us-east-2.amazonaws.com/test-queue",
            sqs_client_provider=lambda: mock_sqs,
            enabled=True
        )

        events = asyncio.run(consumer.consume_batch(max_messages=10, wait_time=0))
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0]["module_id"], "MOD-1")
        self.assertEqual(events[0]["status"], "PASS")
        self.assertEqual(events[1]["module_id"], "legacy/raw/image/key.png")
        self.assertEqual(events[1]["event_type"], "MODULE_INSPECTED_LEGACY")

        self.assertEqual(mock_sqs.delete_message.call_count, 2)

    def test_sqs_audit_consumer_lifecycle_activation(self):
        """Verifies start() and stop() lifecycle under enabled and disabled states."""
        from node1_gateway.sqs_audit_consumer import SQSAuditConsumer

        # Disabled consumer should not start background task
        disabled_consumer = SQSAuditConsumer(queue_url="https://sqs/q", enabled=False)
        asyncio.run(disabled_consumer.start())
        self.assertFalse(disabled_consumer._running)
        self.assertIsNone(disabled_consumer._task)
        asyncio.run(disabled_consumer.stop())

        # Enabled consumer starts task and cancels it on stop
        mock_sqs = unittest.mock.MagicMock()
        mock_sqs.receive_message.return_value = {"Messages": []}
        enabled_consumer = SQSAuditConsumer(
            queue_url="https://sqs/q",
            sqs_client_provider=lambda: mock_sqs,
            enabled=True,
            poll_wait_time=0
        )
        asyncio.run(enabled_consumer.start())
        self.assertTrue(enabled_consumer._running)
        self.assertIsNotNone(enabled_consumer._task)

        # Stop should terminate cleanly without exceptions
        asyncio.run(enabled_consumer.stop())
        self.assertFalse(enabled_consumer._running)
        self.assertIsNone(enabled_consumer._task)

    # -------------------------------------------------------------------------
    # Work Queue Architecture & Competing Consumers Dedicated Tests
    # -------------------------------------------------------------------------
    def test_work_queue_ingestion_returns_202_and_emits_sqs_task_message(self):
        """
        Req 1: Ingestão com retorno 202 e emissão da mensagem na fila AWS SQS
        com o esquema canônico da tarefa de inspeção.
        """
        self.mock_sqs.send_message.reset_mock()
        self.mock_sqs.send_message.return_value = {"MessageId": "msg-12345"}

        files = [
            ("files", ("mod_a.png", b"test_bytes_a", "image/png")),
            ("files", ("mod_b.png", b"test_bytes_b", "image/png"))
        ]
        with patch.object(gateway_module, "AWS_INGESTION_ENABLED", True):
            resp = self.gateway_client.post("/api/v1/analyze/bulk", files=files)
        self.assertEqual(resp.status_code, 202)
        body = resp.json()

        self.assertIn("batch_id", body)
        self.assertEqual(body["status"], "QUEUED")
        self.assertEqual(body["total_queued"], 2)
        self.assertEqual(body["poll_url"], f"/api/v1/batches/{body['batch_id']}")

        # Verify SQS send_message calls and task schema
        self.assertEqual(self.mock_sqs.send_message.call_count, 2)
        for call_item in self.mock_sqs.send_message.call_args_list:
            body_str = call_item.kwargs.get("MessageBody") or call_item.args[1]
            task_data = json.loads(body_str)
            self.assertEqual(task_data["task_type"], "INSPECT_MODULE")
            self.assertEqual(task_data["batch_id"], body["batch_id"])
            self.assertIn("scan_id", task_data)
            self.assertTrue(task_data["s3_image_key"].startswith(f"raw_uploads/{body['batch_id']}/"))
            self.assertEqual(len(task_data["content_sha256"]), 64)
            self.assertIn("user_id", task_data)

    def test_worker_competing_consumer_receipt_handle_deletion(self):
        """
        Req 2: Consumo da tarefa pelo worker via SQS, processamento e exclusão
        do ReceiptHandle evitando acúmulo na fila.
        """
        from node2_worker.sqs_task_consumer import WorkerTaskConsumer

        mock_sqs_worker = unittest.mock.MagicMock()
        mock_s3_worker = unittest.mock.MagicMock()

        img_path = self.fixtures_dir / "scan_module_6x10_pass.png"
        with open(img_path, "rb") as f:
            valid_bytes = f.read()

        receipt_handle = "receipt-handle-test-xyz-987"
        task_payload = {
            "task_type": "INSPECT_MODULE",
            "batch_id": "batch-del-test",
            "scan_id": "scan-del-001",
            "filename": "scan_module_6x10_pass.png",
            "s3_image_key": "raw_uploads/batch-del-test/scan-del-001.png",
            "content_sha256": "abcdef123456",
            "user_id": "usr-test"
        }

        mock_sqs_worker.receive_message.return_value = {
            "Messages": [{
                "ReceiptHandle": receipt_handle,
                "Body": json.dumps(task_payload)
            }]
        }

        mock_body = unittest.mock.MagicMock()
        mock_body.read.return_value = valid_bytes
        mock_s3_worker.get_object.return_value = {"Body": mock_body}

        consumer = WorkerTaskConsumer(
            node_id="worker-test",
            queue_url="https://sqs.us-east-2.amazonaws.com/123/queue",
            bucket_name="test-bucket",
            aws_ingestion_enabled=True
        )
        consumer._sqs_client = mock_sqs_worker
        consumer._s3_client = mock_s3_worker

        processed = asyncio.run(consumer.poll_and_process_one())
        self.assertTrue(processed)

        # Confirm delete_message was invoked with the exact ReceiptHandle
        mock_sqs_worker.delete_message.assert_called_once_with(
            QueueUrl="https://sqs.us-east-2.amazonaws.com/123/queue",
            ReceiptHandle=receipt_handle
        )
        self.assertEqual(consumer.tasks_processed, 1)

    def test_batch_progressive_redis_state_updates(self):
        """
        Req 3: Atualização progressiva do estado do lote no Redis e via polling endpoint.
        """
        from node2_worker.sqs_task_consumer import WorkerTaskConsumer

        batch_id = "batch-prog-001"
        initial_tracker = {
            "batch_id": batch_id,
            "total_modules": 3,
            "completed_modules": 0,
            "failed_modules": 0,
            "status": "PROCESSING",
            "created_at": "2026-11-10T12:00:00Z",
            "updated_at": "2026-11-10T12:00:00Z",
            "results": []
        }
        worker_module._SHARED_LOCAL_BATCH_STORE[batch_id] = initial_tracker

        consumer = WorkerTaskConsumer(node_id="worker-1", aws_ingestion_enabled=False)

        # 1st module completed
        mod_1 = {"module_id": "M1", "status": "PASS", "module_damage_percentage": 1.0}
        asyncio.run(consumer.update_batch_tracker(batch_id, mod_1))
        r1 = self.gateway_client.get(f"/api/v1/batches/{batch_id}").json()
        self.assertEqual(r1["completed_modules"], 1)
        self.assertEqual(r1["status"], "PROCESSING")
        self.assertEqual(r1["progress_percentage"], 33.3)

        # 2nd module completed
        mod_2 = {"module_id": "M2", "status": "FAIL", "module_damage_percentage": 10.0}
        asyncio.run(consumer.update_batch_tracker(batch_id, mod_2))
        r2 = self.gateway_client.get(f"/api/v1/batches/{batch_id}").json()
        self.assertEqual(r2["completed_modules"], 2)
        self.assertEqual(r2["status"], "PROCESSING")
        self.assertEqual(r2["progress_percentage"], 66.7)

        # 3rd module completed -> triggers status = COMPLETED
        mod_3 = {"module_id": "M3", "status": "PASS", "module_damage_percentage": 2.0}
        asyncio.run(consumer.update_batch_tracker(batch_id, mod_3))
        r3 = self.gateway_client.get(f"/api/v1/batches/{batch_id}").json()
        self.assertEqual(r3["completed_modules"], 3)
        self.assertEqual(r3["status"], "COMPLETED")
        self.assertEqual(r3["progress_percentage"], 100.0)
        self.assertEqual(r3["batch_summary"]["total_modules"], 3)
        self.assertEqual(r3["batch_summary"]["defective_modules_count"], 1)

    def test_work_queue_offline_fallback_when_aws_disabled(self):
        """
        Req 4: Modo de fallback com AWS_INGESTION_ENABLED=false:
        opera 100% offline via filas em memória e Redis local sem credenciais AWS.
        """
        from node2_worker.sqs_task_consumer import WorkerTaskConsumer

        consumer = WorkerTaskConsumer(
            node_id="worker-offline",
            aws_ingestion_enabled=False
        )
        self.assertIsNone(consumer._s3_client)
        self.assertIsNone(consumer._sqs_client)

        img_path = self.fixtures_dir / "scan_module_6x10_pass.png"
        with open(img_path, "rb") as f:
            valid_bytes = f.read()

        # Gateway bulk post offline
        with patch.object(gateway_module, "AWS_INGESTION_ENABLED", False):
            files = [("files", ("offline_panel.png", valid_bytes, "image/png"))]
            resp = self.gateway_client.post("/api/v1/analyze/bulk", files=files)
            self.assertEqual(resp.status_code, 202)
            batch_id = resp.json()["batch_id"]

        # Worker offline consumer processes task directly from fallback queue
        did_work = asyncio.run(consumer.poll_and_process_one())
        self.assertTrue(did_work)

        # Status becomes COMPLETED
        poll_resp = self.gateway_client.get(f"/api/v1/batches/{batch_id}")
        self.assertEqual(poll_resp.status_code, 200)
        self.assertEqual(poll_resp.json()["status"], "COMPLETED")
        self.assertEqual(consumer.tasks_processed, 1)

    # -------------------------------------------------------------------------
    # Issue #29: Active Learning Queue Endpoint & S3 Persistence Tests
    # -------------------------------------------------------------------------
    def test_worker_active_learning_queue_endpoint_and_pagination(self):
        """Worker GET /api/v1/ai/active-learning/queue returns paginated pending samples and supports S3 upload."""
        import numpy as np
        from node2_worker.active_learning import ActiveLearningCollector

        with tempfile.TemporaryDirectory() as tmp_al:
            mock_s3_al = unittest.mock.MagicMock()
            test_collector = ActiveLearningCollector(
                base_dir=tmp_al,
                min_conf=0.50,
                max_conf=0.75,
                enabled=True,
                aws_ingestion_enabled=True,
                bucket_name="test-al-bucket",
                s3_client=mock_s3_al,
            )
            crop = np.full((48, 96), 155, dtype=np.uint8)

            # Enqueue 3 uncertain samples and 1 certain sample (ignored)
            self.assertTrue(test_collector.enqueue_if_uncertain(crop, "MOD-AL-1", "m1.png", 0, 1, 0.54, "boa", "sha-a"))
            self.assertTrue(test_collector.enqueue_if_uncertain(crop, "MOD-AL-2", "m2.png", 2, 5, 0.67, "boa", "sha-a"))
            self.assertTrue(test_collector.enqueue_if_uncertain(crop, "MOD-AL-3", "m3.png", 3, 8, 0.74, "defeituosa", "sha-a"))
            self.assertFalse(test_collector.enqueue_if_uncertain(crop, "MOD-AL-4", "m4.png", 4, 0, 0.91, "defeituosa", "sha-a"))
            test_collector.flush(timeout=5.0)

            # Verify S3 put_object called with active_learning/uncertain_crops/ prefix and AES256
            self.assertEqual(mock_s3_al.put_object.call_count, 3)
            for call_item in mock_s3_al.put_object.call_args_list:
                self.assertEqual(call_item.kwargs["Bucket"], "test-al-bucket")
                self.assertTrue(call_item.kwargs["Key"].startswith("active_learning/uncertain_crops/"))
                self.assertEqual(call_item.kwargs["ServerSideEncryption"], "AES256")

            with patch.object(worker_module, "active_learning_collector", test_collector):
                resp_p1 = self.worker_client.get("/api/v1/ai/active-learning/queue?review_status=pending&limit=2&offset=0")
                self.assertEqual(resp_p1.status_code, 200)
                d1 = resp_p1.json()
                self.assertTrue(d1["enabled"])
                self.assertEqual(d1["total_samples"], 3)
                self.assertEqual(d1["pending_count"], 3)
                self.assertNotIn("active_learning_dir", d1)
                self.assertEqual(len(d1["items"]), 2)

                resp_p2 = self.worker_client.get("/api/v1/ai/active-learning/queue?review_status=pending&limit=2&offset=2")
                self.assertEqual(resp_p2.status_code, 200)
                d2 = resp_p2.json()
                self.assertEqual(len(d2["items"]), 1)
                all_ids = {item["module_id"] for item in d1["items"]} | {item["module_id"] for item in d2["items"]}
                self.assertEqual(all_ids, {"MOD-AL-1", "MOD-AL-2", "MOD-AL-3"})

                # Gateway protected RBAC proxy tests: 401 unauthenticated, 403 operator, 200 engineer/admin
                self.assertEqual(self.gateway_client.get("/api/v1/ai/active-learning/queue").status_code, 401)

                admin_login = self.gateway_client.post(
                    "/api/auth/login",
                    json={"email": "operador@luminapv.local", "password": "LuminaPV@2026"},
                )
                self.assertEqual(admin_login.status_code, 200)
                admin_hdr = {"Authorization": f"Bearer {admin_login.json()['access_token']}"}

                def _reg_or_login(name: str, email: str, role: str) -> str:
                    hdr = admin_hdr if role in {"engineer", "auditor", "admin"} else None
                    r = self.gateway_client.post(
                        "/api/auth/register",
                        json={"name": name, "email": email, "password": "StrongPassword!123", "role": role},
                        headers=hdr,
                    )
                    if r.status_code == 201:
                        return r.json()["access_token"]
                    return self.gateway_client.post(
                        "/api/auth/login",
                        json={"email": email, "password": "StrongPassword!123"},
                    ).json()["access_token"]

                op_tok = _reg_or_login("Op AL", "al.op@luminapv.local", "operator")
                eng_tok = _reg_or_login("Eng AL", "al.eng@luminapv.local", "engineer")

                with patch.object(gateway_module, "_local_active_learning_collector", test_collector):
                    forb = self.gateway_client.get(
                        "/api/v1/ai/active-learning/queue",
                        headers={"Authorization": f"Bearer {op_tok}"},
                    )
                    self.assertEqual(forb.status_code, 403)

                    ok_gw = self.gateway_client.get(
                        "/api/v1/ai/active-learning/queue?review_status=pending&limit=10&offset=0",
                        headers={"Authorization": f"Bearer {eng_tok}"},
                    )
                    self.assertEqual(ok_gw.status_code, 200)
                    gw_body = ok_gw.json()
                    self.assertEqual(gw_body["total_samples"], 3)
                    self.assertNotIn("active_learning_dir", gw_body)

    # -------------------------------------------------------------------------
    # Issue #32: TLS/HTTPS Headers, AES-256-GCM At-Rest Encryption, Redis JTI & RBAC
    # -------------------------------------------------------------------------
    def test_security_data_encryptor_aes256gcm_and_oauth_redis_encryption(self):
        """
        Issue #32: DataEncryptor encrypts/decrypts text, JSON, and sensitive fields using AES-256-GCM,
        rejects tampered ciphertexts, and stores encrypted OAuth tokens in Redis without plaintext leaks.
        """
        from node1_gateway.security import DataEncryptor, SENSITIVE_USER_FIELDS
        from node1_gateway.auth import store_encrypted_oauth_tokens, load_encrypted_oauth_tokens

        enc = DataEncryptor(secret_key="super-strong-test-encryption-key-2026-luminapv")
        secret_text = "gho_secret_oauth_token_123456"
        ciphertext = enc.encrypt_text(secret_text)
        self.assertTrue(ciphertext.startswith("enc:v1:"))
        self.assertNotIn(secret_text, ciphertext)
        self.assertEqual(enc.decrypt_text(ciphertext), secret_text)

        # Tampered ciphertext must fail GCM authentication tag verification
        tampered = ciphertext[:-4] + ("AAAA" if ciphertext[-4:] != "AAAA" else "BBBB")
        with self.assertRaises(Exception):
            enc.decrypt_text(tampered)

        # Field-level encryption/decryption
        record = {
            "user_id": "usr-enc-1",
            "oauth_access_token": "ya29.access-token-raw",
            "oauth_refresh_token": "1//refresh-token-raw",
            "session_secret": "sess-secret-raw",
        }
        encrypted_rec = enc.encrypt_fields(record, SENSITIVE_USER_FIELDS)
        for f in SENSITIVE_USER_FIELDS:
            self.assertTrue(encrypted_rec[f].startswith("enc:v1:"))
        decrypted_rec = enc.decrypt_fields(encrypted_rec, SENSITIVE_USER_FIELDS)
        self.assertEqual(decrypted_rec, record)

        # OAuth token persistence in Redis stores only encrypted payload
        redis_kv = {}
        mock_redis = AsyncMock()

        async def fake_set(k, v, ex=None):
            redis_kv[k] = v

        async def fake_get(k):
            return redis_kv.get(k)

        mock_redis.set.side_effect = fake_set
        mock_redis.get.side_effect = fake_get

        raw_blob = asyncio.run(
            store_encrypted_oauth_tokens(
                user_id="usr-oauth-sec-1",
                access_token="oauth-access-abc",
                refresh_token="oauth-refresh-xyz",
                provider="github",
                redis_client=mock_redis,
            )
        )
        self.assertTrue(raw_blob.startswith("enc:v1:"))
        stored_val = redis_kv["luminapv:auth:oauth:usr-oauth-sec-1"]
        self.assertTrue(stored_val.startswith("enc:v1:"))
        self.assertNotIn("oauth-access-abc", stored_val)
        self.assertNotIn("oauth-refresh-xyz", stored_val)

        loaded = asyncio.run(load_encrypted_oauth_tokens("usr-oauth-sec-1", redis_client=mock_redis))
        self.assertEqual(loaded["access_token"], "oauth-access-abc")
        self.assertEqual(loaded["refresh_token"], "oauth-refresh-xyz")
        self.assertEqual(loaded["provider"], "github")

    def test_security_production_secret_validation(self):
        """
        Issue #32: validate_security_configuration rejects insecure/short secrets in production
        and allows strong >= 32-char keys.
        """
        from node1_gateway.security import (
            INSECURE_DEFAULT_DATA_KEY,
            INSECURE_DEFAULT_JWT_SECRET,
            validate_security_configuration,
        )

        # Development allows defaults
        validate_security_configuration(
            env="development",
            jwt_secret=INSECURE_DEFAULT_JWT_SECRET,
            data_key=INSECURE_DEFAULT_DATA_KEY,
        )

        # Production rejects default JWT secret
        with self.assertRaises(RuntimeError):
            validate_security_configuration(
                env="production",
                jwt_secret=INSECURE_DEFAULT_JWT_SECRET,
                data_key="x" * 40,
                internal_token="z" * 40,
            )

        # Production rejects default or short data key
        with self.assertRaises(RuntimeError):
            validate_security_configuration(
                env="production",
                jwt_secret="j" * 40,
                data_key="too-short",
                internal_token="z" * 40,
            )

        # Production rejects empty, default, or short INTERNAL_SERVICE_TOKEN
        with self.assertRaises(RuntimeError):
            validate_security_configuration(
                env="production",
                jwt_secret="j" * 40,
                data_key="x" * 40,
                internal_token="",
            )
        with self.assertRaises(RuntimeError):
            validate_security_configuration(
                env="production",
                jwt_secret="j" * 40,
                data_key="x" * 40,
                internal_token="luminapv-dev-internal-service-token-2026-change-in-prod",
            )

        # Production accepts strong secrets
        validate_security_configuration(
            env="production",
            jwt_secret="strong-prod-jwt-secret-key-at-least-32-chars",
            data_key="strong-prod-data-encryption-key-32-chars",
            internal_token="strong-prod-internal-service-token-32c",
        )

    def test_distributed_redis_jti_revocation_across_replicas(self):
        """
        Issue #32: Logout writes JTI revocation key to Redis with TTL; clearing local _REVOKED_TOKENS
        (simulating a second gateway replica) still blocks the token via Redis.
        """
        import node1_gateway.auth as auth_module

        redis_kv = {}
        mock_redis = AsyncMock()

        async def fake_set(k, v, ex=None):
            redis_kv[k] = (v, ex)

        async def fake_exists(k):
            return 1 if k in redis_kv else 0

        mock_redis.set.side_effect = fake_set
        mock_redis.exists.side_effect = fake_exists

        reg_resp = self.gateway_client.post(
            "/api/auth/register",
            json={
                "name": "Replica Logout User",
                "email": "replica.logout@luminapv.local",
                "password": "StrongPassword!123",
                "role": "operator",
            },
        )
        self.assertEqual(reg_resp.status_code, 201)
        token = reg_resp.json()["access_token"]

        auth_module.set_auth_redis_client(mock_redis)
        try:
            logout_resp = self.gateway_client.post(
                "/api/auth/logout",
                headers={"Authorization": f"Bearer {token}"},
            )
            self.assertEqual(logout_resp.status_code, 200)
            self.assertTrue(any(k.startswith("luminapv:auth:revoked:") for k in redis_kv))

            # Clear in-memory blacklist to simulate a different gateway replica
            auth_module._REVOKED_TOKENS.clear()

            me_resp = self.gateway_client.get(
                "/api/auth/me",
                headers={"Authorization": f"Bearer {token}"},
            )
            self.assertEqual(me_resp.status_code, 401)
        finally:
            auth_module.set_auth_redis_client(None)

    def test_security_headers_and_https_secure_cookie(self):
        """
        Issue #32: SecurityHeadersMiddleware sets HSTS, nosniff, X-Frame-Options, CSP, and
        X-Correlation-ID; login sets Secure cookie flag when X-Forwarded-Proto=https.
        """
        health_resp = self.gateway_client.get(
            "/api/v1/health/detailed",
            headers={"X-Correlation-ID": "corr-sec-check-01"},
        )
        self.assertEqual(health_resp.status_code, 200)
        self.assertEqual(health_resp.headers.get("Strict-Transport-Security"), "max-age=31536000; includeSubDomains")
        self.assertEqual(health_resp.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(health_resp.headers.get("X-Frame-Options"), "DENY")
        self.assertIn("Content-Security-Policy", health_resp.headers)
        self.assertEqual(health_resp.headers.get("X-Correlation-ID"), "corr-sec-check-01")
        self.assertEqual(health_resp.json()["correlation_id"], "corr-sec-check-01")

        login_resp = self.gateway_client.post(
            "/api/auth/login",
            json={"email": "operador@luminapv.local", "password": "LuminaPV@2026"},
            headers={"X-Forwarded-Proto": "https"},
        )
        self.assertEqual(login_resp.status_code, 200)
        set_cookie = login_resp.headers.get("set-cookie", "")
        self.assertIn("luminapv_token=", set_cookie)
        self.assertIn("HttpOnly", set_cookie)
        self.assertIn("Secure", set_cookie)

    def _register_or_login(self, name: str, email: str, role: str) -> tuple:
        headers = {}
        if role in ("admin", "auditor", "engineer"):
            seed_login = self.gateway_client.post(
                "/api/auth/login",
                json={"email": "operador@luminapv.local", "password": "LuminaPV@2026"},
            )
            if seed_login.status_code == 200:
                headers = {"Authorization": f"Bearer {seed_login.json()['access_token']}"}
        resp = self.gateway_client.post(
            "/api/auth/register",
            json={"name": name, "email": email, "password": "StrongPassword!123", "role": role},
            headers=headers,
        )
        if resp.status_code == 201:
            data = resp.json()
            self.gateway_client.cookies.clear()
            return data["access_token"], data["user"]["user_id"]
        login = self.gateway_client.post(
            "/api/auth/login",
            json={"email": email, "password": "StrongPassword!123"},
        )
        data = login.json()
        self.gateway_client.cookies.clear()
        return data["access_token"], data["user"]["user_id"]

    def test_rbac_matrix_enforcement_401_403_200(self):
        """
        Issue #32: Granular RBAC scopes enforce 401 (unauthenticated), 403 (insufficient role),
        and 200/202 (authorized role) across election, DLQ, telemetry, admin, and bulk endpoints.
        """
        viewer_tok, _ = self._register_or_login("Viewer User", "rbac.viewer@luminapv.local", "viewer")
        op_tok, _ = self._register_or_login("Operator User", "rbac.operator@luminapv.local", "operator")
        eng_tok, _ = self._register_or_login("Engineer User", "rbac.engineer@luminapv.local", "engineer")
        adm_tok, _ = self._register_or_login("Admin User", "rbac.admin@luminapv.local", "admin")

        # Unauthenticated -> 401
        self.assertEqual(self.gateway_client.get("/api/v1/telemetry/metrics").status_code, 401)
        self.assertEqual(self.gateway_client.get("/api/v1/cluster/dlq").status_code, 401)
        self.assertEqual(self.gateway_client.get("/api/v1/admin/users").status_code, 401)
        self.assertEqual(self.gateway_client.post("/api/v1/cluster/election").status_code, 401)

        # Viewer cannot submit bulk batches or view telemetry/admin
        self.assertEqual(
            self.gateway_client.post(
                "/api/v1/analyze/bulk",
                files=[("files", ("v.png", b"bytes", "image/png"))],
                headers={"Authorization": f"Bearer {viewer_tok}"},
            ).status_code,
            403,
        )
        self.assertEqual(
            self.gateway_client.get(
                "/api/v1/telemetry/metrics",
                headers={"Authorization": f"Bearer {viewer_tok}"},
            ).status_code,
            403,
        )

        # Operator can submit bulk batches (202), but is blocked (403) from telemetry, DLQ, election, admin
        with patch.object(gateway_module, "AWS_INGESTION_ENABLED", False):
            op_bulk = self.gateway_client.post(
                "/api/v1/analyze/bulk",
                files=[("files", ("op.png", b"bytes", "image/png"))],
                headers={"Authorization": f"Bearer {op_tok}"},
            )
            self.assertEqual(op_bulk.status_code, 202)
        self.assertEqual(
            self.gateway_client.get(
                "/api/v1/telemetry/metrics",
                headers={"Authorization": f"Bearer {op_tok}"},
            ).status_code,
            403,
        )
        self.assertEqual(
            self.gateway_client.get(
                "/api/v1/cluster/dlq",
                headers={"Authorization": f"Bearer {op_tok}"},
            ).status_code,
            403,
        )
        self.assertEqual(
            self.gateway_client.post(
                "/api/v1/cluster/election",
                headers={"Authorization": f"Bearer {op_tok}"},
            ).status_code,
            403,
        )

        # Engineer can read telemetry (200), but cannot trigger election or list users (403)
        self.assertEqual(
            self.gateway_client.get(
                "/api/v1/telemetry/metrics",
                headers={"Authorization": f"Bearer {eng_tok}"},
            ).status_code,
            200,
        )
        self.assertEqual(
            self.gateway_client.get(
                "/api/v1/admin/users",
                headers={"Authorization": f"Bearer {eng_tok}"},
            ).status_code,
            403,
        )

        # Admin succeeds on all privileged endpoints
        self.assertEqual(
            self.gateway_client.get(
                "/api/v1/cluster/dlq",
                headers={"Authorization": f"Bearer {adm_tok}"},
            ).status_code,
            200,
        )
        self.assertEqual(
            self.gateway_client.get(
                "/api/v1/admin/users",
                headers={"Authorization": f"Bearer {adm_tok}"},
            ).status_code,
            200,
        )
        self.assertEqual(
            self.gateway_client.post(
                "/api/v1/cluster/election?action=step_down",
                headers={"Authorization": f"Bearer {adm_tok}"},
            ).status_code,
            200,
        )

    def test_anti_idor_batches_and_history(self):
        """
        Issue #32: Operator B cannot read Operator A's batches or history (403 Forbidden),
        anonymous requests are rejected (401), while owner and auditor/admin are allowed (200).
        """
        tok_a, uid_a = self._register_or_login("Operator A", "idor.a@luminapv.local", "operator")
        tok_b, _ = self._register_or_login("Operator B", "idor.b@luminapv.local", "operator")
        tok_aud, _ = self._register_or_login("Auditor", "idor.auditor@luminapv.local", "auditor")

        with patch.object(gateway_module, "AWS_INGESTION_ENABLED", False):
            resp_a = self.gateway_client.post(
                "/api/v1/analyze/bulk",
                files=[("files", ("idor_a.png", b"bytes-a", "image/png"))],
                headers={"Authorization": f"Bearer {tok_a}"},
            )
            self.assertEqual(resp_a.status_code, 202)
            batch_id = resp_a.json()["batch_id"]

        # Unauthenticated -> 401
        self.assertEqual(self.gateway_client.get(f"/api/v1/batches/{batch_id}").status_code, 401)
        # Operator B -> 403 anti-IDOR
        self.assertEqual(
            self.gateway_client.get(
                f"/api/v1/batches/{batch_id}",
                headers={"Authorization": f"Bearer {tok_b}"},
            ).status_code,
            403,
        )
        # Operator A (owner) -> 200
        self.assertEqual(
            self.gateway_client.get(
                f"/api/v1/batches/{batch_id}",
                headers={"Authorization": f"Bearer {tok_a}"},
            ).status_code,
            200,
        )
        # Auditor -> 200
        self.assertEqual(
            self.gateway_client.get(
                f"/api/v1/batches/{batch_id}",
                headers={"Authorization": f"Bearer {tok_aud}"},
            ).status_code,
            200,
        )

        # History cross-user anti-IDOR
        self.assertEqual(
            self.gateway_client.get(
                f"/api/v1/user/history?user_id={uid_a}",
                headers={"Authorization": f"Bearer {tok_b}"},
            ).status_code,
            403,
        )
        self.assertEqual(
            self.gateway_client.get(
                f"/api/v1/user/history?user_id={uid_a}",
                headers={"Authorization": f"Bearer {tok_aud}"},
            ).status_code,
            200,
        )

    def test_internal_service_token_worker_middleware(self):
        """
        Issue #32: When INTERNAL_SERVICE_TOKEN is configured, worker /api/v1/* endpoints
        reject missing/wrong X-Internal-Service-Token with 403 and allow matching token.
        """
        with patch.dict(os.environ, {"INTERNAL_SERVICE_TOKEN": "shared-gateway-worker-secret-2026"}):
            no_hdr = self.worker_client.get("/api/v1/replicas/stats")
            self.assertEqual(no_hdr.status_code, 403)

            wrong_hdr = self.worker_client.get(
                "/api/v1/replicas/stats",
                headers={"X-Internal-Service-Token": "wrong-token"},
            )
            self.assertEqual(wrong_hdr.status_code, 403)

            valid_hdr = self.worker_client.get(
                "/api/v1/replicas/stats",
                headers={"X-Internal-Service-Token": "shared-gateway-worker-secret-2026"},
            )
            self.assertEqual(valid_hdr.status_code, 200)

    def test_sse_s3_aes256_on_gateway_history_and_worker(self):
        """
        Issue #32: S3 put_object calls in Gateway, UserHistoryService, and WorkerTaskConsumer
        explicitly specify ServerSideEncryption='AES256'.
        """
        from node2_worker.sqs_task_consumer import WorkerTaskConsumer

        op_tok, _ = self._register_or_login("SSE Operator", "sse.op@luminapv.local", "operator")
        self.mock_s3.put_object.reset_mock()
        with patch.object(gateway_module, "AWS_INGESTION_ENABLED", True):
            resp = self.gateway_client.post(
                "/api/v1/analyze/bulk",
                files=[("files", ("sse_test.png", b"raw-sse-bytes", "image/png"))],
                headers={"Authorization": f"Bearer {op_tok}"},
            )
            self.assertEqual(resp.status_code, 202)

        self.assertGreaterEqual(self.mock_s3.put_object.call_count, 2)
        for call in self.mock_s3.put_object.call_args_list:
            self.assertEqual(call.kwargs.get("ServerSideEncryption"), "AES256")

        # Worker annotated image upload uses ServerSideEncryption='AES256'
        mock_worker_s3 = unittest.mock.MagicMock()
        mock_worker_s3.get_object.return_value = {"Body": unittest.mock.MagicMock(read=lambda: b"raw-worker-bytes")}
        consumer = WorkerTaskConsumer(
            node_id="worker-sse-test",
            bucket_name="test-bucket",
            aws_ingestion_enabled=False,
        )
        consumer._s3_client = mock_worker_s3

        fake_result = worker_module.ModuleResult(
            module_id="MOD-SSE-1",
            filename="sse.png",
            status="PASS",
            rows=6,
            cols=10,
            total_cells=60,
            defective_cells_count=0,
            module_damage_percentage=0.0,
            rectified_image="data:image/png;base64,iVBORw0KGgo=",
            cells=[],
        )
        worker_module._SHARED_LOCAL_RAW_STORAGE["raw_uploads/batch-sse/scan-sse.png"] = b"raw-worker-bytes"
        with patch("node2_worker.sqs_task_consumer.evaluate_module", return_value=fake_result):
            ok = asyncio.run(
                consumer.process_task_payload(
                    {
                        "task_type": "INSPECT_MODULE",
                        "batch_id": "batch-sse",
                        "scan_id": "scan-sse",
                        "filename": "sse.png",
                        "s3_image_key": "raw_uploads/batch-sse/scan-sse.png",
                    },
                )
            )
            self.assertTrue(ok)
        mock_worker_s3.put_object.assert_called_once()
        self.assertEqual(mock_worker_s3.put_object.call_args.kwargs.get("ServerSideEncryption"), "AES256")

    def test_public_register_blocks_privileged_roles_and_allows_admin_creation(self):
        """
        Issue #32 Review Fix: Public registration cannot self-assign admin/auditor/engineer (403);
        only an authenticated admin ('users:admin') can create privileged accounts.
        """
        for priv_role in ("admin", "auditor", "engineer"):
            anon_resp = self.gateway_client.post(
                "/api/auth/register",
                json={
                    "name": f"Self {priv_role}",
                    "email": f"self.{priv_role}@luminapv.local",
                    "password": "StrongPassword!123",
                    "role": priv_role,
                },
            )
            self.assertEqual(anon_resp.status_code, 403)

        # Public operator registration succeeds (201)
        op_resp = self.gateway_client.post(
            "/api/auth/register",
            json={
                "name": "Regular Operator",
                "email": "regular.op.sec@luminapv.local",
                "password": "StrongPassword!123",
                "role": "operator",
            },
        )
        self.assertEqual(op_resp.status_code, 201)
        op_tok = op_resp.json()["access_token"]

        # Non-admin operator cannot elevate or create admin accounts (403)
        elev_resp = self.gateway_client.post(
            "/api/auth/register",
            json={
                "name": "Blocked Admin",
                "email": "blocked.admin@luminapv.local",
                "password": "StrongPassword!123",
                "role": "admin",
            },
            headers={"Authorization": f"Bearer {op_tok}"},
        )
        self.assertEqual(elev_resp.status_code, 403)

        # Authenticated admin can create auditor account (201)
        seed_login = self.gateway_client.post(
            "/api/auth/login",
            json={"email": "operador@luminapv.local", "password": "LuminaPV@2026"},
        )
        self.assertEqual(seed_login.status_code, 200)
        admin_tok = seed_login.json()["access_token"]
        aud_resp = self.gateway_client.post(
            "/api/auth/register",
            json={
                "name": "Approved Auditor",
                "email": "approved.auditor@luminapv.local",
                "password": "StrongPassword!123",
                "role": "auditor",
            },
            headers={"Authorization": f"Bearer {admin_tok}"},
        )
        self.assertEqual(aud_resp.status_code, 201)
        self.assertEqual(aud_resp.json()["user"]["role"], "auditor")

    def test_health_detailed_masks_redis_credentials(self):
        """
        Issue #32 Review Fix: /api/v1/health/detailed masks embedded credentials in REDIS_URL.
        """
        with patch.object(gateway_module, "REDIS_URL", "redis://default:super-secret-pass@redis.internal:6379/0"):
            resp = self.gateway_client.get("/api/v1/health/detailed")
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertNotIn("super-secret-pass", resp.text)
            self.assertEqual(data["redis"]["url"], "redis://***:***@redis.internal:6379/0")

    def test_httponly_cookie_auth_and_logout_cookie_attributes(self):
        """
        Issue #32 Review Fix: HttpOnly cookie 'luminapv_token' authenticates /api/auth/me and
        /api/auth/logout without Authorization header, and delete_cookie mirrors cookie attributes.
        """
        from fastapi.testclient import TestClient

        with TestClient(gateway_module.app, base_url="https://testserver") as cookie_client:
            login_resp = cookie_client.post(
                "/api/auth/login",
                json={"email": "operador@luminapv.local", "password": "LuminaPV@2026"},
                headers={"X-Forwarded-Proto": "https"},
            )
            self.assertEqual(login_resp.status_code, 200)
            login_set_cookie = login_resp.headers.get("set-cookie", "")
            self.assertIn("Path=/", login_set_cookie)
            self.assertIn("HttpOnly", login_set_cookie)
            self.assertIn("Secure", login_set_cookie)

            # Authenticate strictly via HttpOnly cookie (no Authorization header)
            me_resp = cookie_client.get("/api/auth/me")
            self.assertEqual(me_resp.status_code, 200)
            self.assertEqual(me_resp.json()["email"], "operador@luminapv.local")

            # Logout via cookie sets matching delete attributes and revokes JTI
            logout_resp = cookie_client.post(
                "/api/auth/logout",
                headers={"X-Forwarded-Proto": "https"},
            )
            self.assertEqual(logout_resp.status_code, 200)
            del_cookie = logout_resp.headers.get("set-cookie", "")
            self.assertIn("Path=/", del_cookie)
            self.assertIn("HttpOnly", del_cookie)
            self.assertIn("Secure", del_cookie)
            self.assertIn("SameSite=lax", del_cookie)

            # Revoked token is rejected even if cookie is still presented
            me_after = cookie_client.get("/api/auth/me")
            self.assertEqual(me_after.status_code, 401)

    def test_dlq_reprocess_resets_attempt_and_skips_malformed_json(self):
        """
        Issue #32 Round-2 review fix: GET /api/v1/cluster/dlq enforces limit=0 / FIFO order in
        local fallback, and POST /api/v1/cluster/dlq/reprocess resets attempt=1, returns
        requeued_count + requeued, and skips malformed Redis entries without local fallback leak.
        """
        adm_tok, _ = self._register_or_login("DLQ Admin", "dlq.adm.r2@luminapv.local", "admin")
        adm_hdr = {"Authorization": f"Bearer {adm_tok}"}

        # Local fallback FIFO order & limit=0
        gateway_module._SHARED_LOCAL_DLQ[:] = [
            {"scan_id": "fifo-1", "batch_id": "b1", "attempt": 3},
            {"scan_id": "fifo-2", "batch_id": "b2", "attempt": 3},
        ]
        try:
            with patch.object(gateway_module.resolver, "get_client", AsyncMock(return_value=None)):
                r0 = self.gateway_client.get("/api/v1/cluster/dlq?limit=0", headers=adm_hdr)
                self.assertEqual(r0.status_code, 200)
                self.assertEqual(r0.json()["dlq_count"], 2)
                self.assertEqual(r0.json()["items"], [])

                r2 = self.gateway_client.get("/api/v1/cluster/dlq?limit=2", headers=adm_hdr)
                self.assertEqual(r2.status_code, 200)
                self.assertEqual([i["scan_id"] for i in r2.json()["items"]], ["fifo-1", "fifo-2"])

            # Redis path: malformed JSON at index 0 + valid item at index 1, local DLQ must stay untouched
            dlq_items = [
                b"{malformed-dlq-json",
                json.dumps({"scan_id": "dlq-ok-1", "batch_id": "b-dlq", "attempt": 4}).encode("utf-8"),
            ]
            requeued_payloads = []
            mock_redis = AsyncMock()

            async def fake_llen(key):
                if key == "luminapv:queue:dlq":
                    return len(dlq_items)
                return 0

            async def fake_lpop(key):
                if key == "luminapv:queue:dlq" and dlq_items:
                    return dlq_items.pop(0)
                return None

            async def fake_rpush(key, val):
                if key == "luminapv:queue:tasks":
                    requeued_payloads.append(json.loads(val))
                    return len(requeued_payloads)
                if key == "luminapv:queue:dlq":
                    dlq_items.append(val)
                    return len(dlq_items)
                return 0

            async def fake_lpush(key, val):
                if key == "luminapv:queue:dlq":
                    dlq_items.insert(0, val)
                    return len(dlq_items)
                return 0

            mock_redis.llen.side_effect = fake_llen
            mock_redis.lpop.side_effect = fake_lpop
            mock_redis.rpush.side_effect = fake_rpush
            mock_redis.lpush.side_effect = fake_lpush

            with patch.object(gateway_module.resolver, "get_client", AsyncMock(return_value=mock_redis)):
                rep = self.gateway_client.post("/api/v1/cluster/dlq/reprocess?max_items=5", headers=adm_hdr)
                self.assertEqual(rep.status_code, 200)
                data = rep.json()
                self.assertEqual(data["requeued_count"], 1)
                self.assertEqual(data["requeued"], 1)
                self.assertEqual(data["skipped_malformed"], 1)
                self.assertEqual(len(requeued_payloads), 1)
                self.assertEqual(requeued_payloads[0]["attempt"], 1)
                self.assertEqual(len(gateway_module._SHARED_LOCAL_DLQ), 2)
        finally:
            gateway_module._SHARED_LOCAL_DLQ.clear()

    # -------------------------------------------------------------------------
    # Issue #31: Reliable Work Queue, Orphan Reaper, Lua Atomicity & DLQ Tests
    # -------------------------------------------------------------------------
    def test_reliable_queue_lmove_crash_and_leader_reaper_recovery(self):
        """
        Issue #31: Worker-1 moves a task to its processing queue and crashes before completion.
        Leader (worker-2) detects expired heartbeat/timeout, requeues the orphan task with
        incremented attempt, and completes the batch with zero module loss.
        """
        from node2_worker.sqs_task_consumer import WorkerTaskConsumer

        img_path = self.fixtures_dir / "scan_module_6x10_pass.png"
        with open(img_path, "rb") as f:
            raw_bytes = f.read()

        with patch.object(gateway_module, "AWS_INGESTION_ENABLED", False):
            resp = self.gateway_client.post(
                "/api/v1/analyze/bulk",
                files=[
                    ("files", ("panel_1.png", raw_bytes, "image/png")),
                    ("files", ("panel_2.png", raw_bytes, "image/png")),
                ],
            )
            self.assertEqual(resp.status_code, 202)
            batch_id = resp.json()["batch_id"]

        # Simulate worker-1 dequeuing task 1 into processing:worker-1 and crashing mid-inference
        crashed_task = worker_module._SHARED_LOCAL_TASK_QUEUE.pop(0)
        worker_module._SHARED_LOCAL_PROCESSING_QUEUES["worker-1"] = [crashed_task]
        worker_module._SHARED_LOCAL_INFLIGHT_TASKS[crashed_task["scan_id"]] = {
            "scan_id": crashed_task["scan_id"],
            "batch_id": batch_id,
            "node_id": "worker-1",
            "attempt": 1,
            "started_at": 100.0,
            "timeout_at": 160.0,
        }

        # Worker-2 is elected LEADER and runs Orphan Task Reaper (only worker-2 is alive)
        leader_consumer = WorkerTaskConsumer(node_id="worker-2", aws_ingestion_enabled=False)
        reap_stats = asyncio.run(leader_consumer.reap_orphaned_tasks(active_node_ids={"worker-2"}))
        self.assertEqual(reap_stats["requeued"], 1)
        self.assertEqual(reap_stats["moved_to_dlq"], 0)
        self.assertEqual(leader_consumer.recovered_tasks_count, 1)

        # Verify task was requeued with incremented attempt
        requeued_items = [
            t for t in worker_module._SHARED_LOCAL_TASK_QUEUE
            if t["scan_id"] == crashed_task["scan_id"]
        ]
        self.assertEqual(len(requeued_items), 1)
        self.assertEqual(requeued_items[0]["attempt"], 2)

        # Worker-2 drains both tasks (original task 2 + recovered task 1)
        self.assertTrue(asyncio.run(leader_consumer.poll_and_process_one()))
        self.assertTrue(asyncio.run(leader_consumer.poll_and_process_one()))

        batch_resp = self.gateway_client.get(f"/api/v1/batches/{batch_id}")
        self.assertEqual(batch_resp.status_code, 200)
        b_data = batch_resp.json()
        self.assertEqual(b_data["status"], "COMPLETED")
        self.assertEqual(b_data["total_modules"], 2)
        self.assertEqual(b_data["completed_modules"], 2)
        self.assertEqual(b_data["failed_modules"], 0)

    def test_reliable_queue_max_retries_moves_to_dlq_and_completes_batch(self):
        """
        Issue #31: Repeatedly failing tasks exceeding MAX_TASK_RETRIES move to DLQ,
        increment failed_modules, and transition batch to COMPLETED_WITH_ERRORS without stalling.
        """
        from node2_worker.sqs_task_consumer import WorkerTaskConsumer

        batch_id = "batch-dlq-001"
        scan_id = "scan-dlq-001"
        worker_module._SHARED_LOCAL_BATCH_STORE[batch_id] = {
            "batch_id": batch_id,
            "total_modules": 1,
            "completed_modules": 0,
            "failed_modules": 0,
            "status": "PROCESSING",
            "created_at": "2026-12-06T12:00:00Z",
            "updated_at": "2026-12-06T12:00:00Z",
            "results": [],
            "errors": [],
            "processed_scan_ids": {},
        }

        # Task already at attempt=3 (max_retries=3) orphaned in dead worker-1
        poison_task = {
            "task_type": "INSPECT_MODULE",
            "batch_id": batch_id,
            "scan_id": scan_id,
            "filename": "poison.png",
            "s3_image_key": f"raw_uploads/{batch_id}/{scan_id}.png",
            "attempt": 3,
        }
        worker_module._SHARED_LOCAL_PROCESSING_QUEUES["worker-1"] = [poison_task]
        worker_module._SHARED_LOCAL_INFLIGHT_TASKS[scan_id] = {
            "scan_id": scan_id,
            "batch_id": batch_id,
            "node_id": "worker-1",
            "attempt": 3,
            "timeout_at": 1.0,
        }

        leader = WorkerTaskConsumer(node_id="worker-2", aws_ingestion_enabled=False, max_retries=3)
        reap_stats = asyncio.run(leader.reap_orphaned_tasks(active_node_ids={"worker-2"}))
        self.assertEqual(reap_stats["moved_to_dlq"], 1)
        self.assertEqual(len(worker_module._SHARED_LOCAL_DLQ), 1)
        self.assertEqual(worker_module._SHARED_LOCAL_DLQ[0]["scan_id"], scan_id)

        # Batch must transition cleanly to COMPLETED_WITH_ERRORS instead of hanging
        poll_resp = self.gateway_client.get(f"/api/v1/batches/{batch_id}")
        self.assertEqual(poll_resp.status_code, 200)
        body = poll_resp.json()
        self.assertEqual(body["status"], "COMPLETED_WITH_ERRORS")
        self.assertEqual(body["failed_modules"], 1)
        self.assertEqual(body["progress_percentage"], 100.0)

        # DLQ endpoint lists the failed task (requires 'dlq:admin' scope per Issue #32)
        adm_tok, _ = self._register_or_login("DLQ Inspector", "dlq.inspect@luminapv.local", "admin")
        dlq_resp = self.gateway_client.get(
            "/api/v1/cluster/dlq",
            headers={"Authorization": f"Bearer {adm_tok}"},
        )
        self.assertEqual(dlq_resp.status_code, 200)
        self.assertEqual(dlq_resp.json()["dlq_count"], 1)

    def test_update_batch_tracker_lua_atomic_and_scan_id_idempotency(self):
        """
        Issue #31: update_batch_tracker invokes atomic Lua script in Redis and deduplicates
        repeated scan_ids (idempotency after failover) as well as concurrent worker updates.
        """
        from node2_worker.sqs_task_consumer import WorkerTaskConsumer, _LUA_UPDATE_BATCH_TRACKER

        batch_id = "batch-lua-001"
        worker_module._SHARED_LOCAL_BATCH_STORE[batch_id] = {
            "batch_id": batch_id,
            "total_modules": 2,
            "completed_modules": 0,
            "failed_modules": 0,
            "status": "PROCESSING",
            "created_at": "2026-12-06T12:00:00Z",
            "updated_at": "2026-12-06T12:00:00Z",
            "results": [],
            "errors": [],
            "processed_scan_ids": {},
        }

        mock_redis = AsyncMock()
        mock_redis.eval.return_value = "{}"

        consumer_1 = WorkerTaskConsumer(node_id="worker-1", aws_ingestion_enabled=False)
        consumer_2 = WorkerTaskConsumer(node_id="worker-2", aws_ingestion_enabled=False)
        consumer_1.redis_client = mock_redis
        consumer_2.redis_client = mock_redis

        async def run_updates():
            await asyncio.gather(
                consumer_1.update_batch_tracker(
                    batch_id,
                    {"module_id": "M1", "scan_id": "scan-1", "status": "PASS", "module_damage_percentage": 0.0},
                    scan_id="scan-1",
                ),
                consumer_2.update_batch_tracker(
                    batch_id,
                    {"module_id": "M2", "scan_id": "scan-2", "status": "FAIL", "module_damage_percentage": 8.0},
                    scan_id="scan-2",
                ),
            )
            # Duplicate replay of scan-1 (e.g. post-failover redelivery) must be ignored
            await consumer_2.update_batch_tracker(
                batch_id,
                {"module_id": "M1", "scan_id": "scan-1", "status": "PASS", "module_damage_percentage": 0.0},
                scan_id="scan-1",
            )

        asyncio.run(run_updates())

        self.assertEqual(mock_redis.eval.await_count, 3)
        first_call_args = mock_redis.eval.await_args_list[0].args
        self.assertEqual(first_call_args[0], _LUA_UPDATE_BATCH_TRACKER)
        self.assertEqual(first_call_args[1], 1)
        self.assertEqual(first_call_args[2], f"luminapv:batch:{batch_id}")

        batch_state = worker_module._SHARED_LOCAL_BATCH_STORE[batch_id]
        self.assertEqual(batch_state["completed_modules"], 2)
        self.assertEqual(len(batch_state["results"]), 2)
        self.assertEqual(batch_state["status"], "COMPLETED")

    def test_sqs_transient_error_preserves_receipt_handle(self):
        """
        Issue #31: Transient CV/S3/network errors in SQS consumption do NOT delete the
        ReceiptHandle (allowing VisibilityTimeout redelivery), while permanent errors delete it.
        """
        from node2_worker.sqs_task_consumer import WorkerTaskConsumer, TransientTaskError

        mock_sqs_worker = unittest.mock.MagicMock()
        consumer = WorkerTaskConsumer(
            node_id="worker-sqs-resilient",
            queue_url="https://sqs.us-east-2.amazonaws.com/123/queue",
            bucket_name="test-bucket",
            aws_ingestion_enabled=True,
        )
        consumer._sqs_client = mock_sqs_worker

        transient_task = {
            "task_type": "INSPECT_MODULE",
            "batch_id": "batch-sqs-trans",
            "scan_id": "scan-trans-1",
            "filename": "transient.png",
            "s3_image_key": "raw_uploads/batch-sqs-trans/scan-trans-1.png",
        }
        with patch.object(consumer, "fetch_raw_image", side_effect=TransientTaskError("S3 503 SlowDown")):
            ok = asyncio.run(
                consumer.process_task_payload(
                    transient_task,
                    receipt_handle="rh-keep-me",
                    source="sqs",
                )
            )
        self.assertFalse(ok)
        mock_sqs_worker.delete_message.assert_not_called()

        # Permanent error (corrupted bytes -> ValueError) must mark failure and delete SQS handle
        with patch.object(consumer, "fetch_raw_image", return_value=b"not-an-image"), patch(
            "node2_worker.sqs_task_consumer.evaluate_module",
            side_effect=ValueError("Corrupted EL frame"),
        ):
            ok_perm = asyncio.run(
                consumer.process_task_payload(
                    transient_task,
                    receipt_handle="rh-delete-perm",
                    source="sqs",
                )
            )
        self.assertFalse(ok_perm)
        mock_sqs_worker.delete_message.assert_called_once_with(
            QueueUrl="https://sqs.us-east-2.amazonaws.com/123/queue",
            ReceiptHandle="rh-delete-perm",
        )

    def test_cluster_status_and_health_expose_queue_metrics(self):
        """
        Issue #31: /api/v1/cluster/status and /health expose pending_tasks, inflight_tasks,
        dlq_count, and recovered_tasks_count.
        """
        worker_module._SHARED_LOCAL_TASK_QUEUE.append({"scan_id": "pending-1"})
        worker_module._SHARED_LOCAL_PROCESSING_QUEUES["worker-1"] = [{"scan_id": "inflight-1"}]
        worker_module._SHARED_LOCAL_DLQ.append({"scan_id": "dlq-1"})
        worker_module._SHARED_LOCAL_QUEUE_METRICS["recovered_tasks_count"] = 2

        cluster_resp = self.gateway_client.get("/api/v1/cluster/status")
        self.assertEqual(cluster_resp.status_code, 200)
        c_data = cluster_resp.json()
        self.assertEqual(c_data["pending_tasks"], 1)
        self.assertEqual(c_data["inflight_tasks"], 1)
        self.assertEqual(c_data["dlq_count"], 1)
        self.assertEqual(c_data["recovered_tasks_count"], 2)
        self.assertEqual(c_data["work_queue"]["recovered_tasks_count"], 2)

        worker_health = self.worker_client.get("/health")
        self.assertEqual(worker_health.status_code, 200)
        w_data = worker_health.json()
        self.assertEqual(w_data["queue_metrics"]["pending_tasks"], 1)
        self.assertEqual(w_data["queue_metrics"]["dlq_count"], 1)
        self.assertEqual(w_data["recovered_tasks_count"], 2)

    def test_dlq_reprocess_promotes_failed_scan_id_to_completed(self):
        """
        Issue #31 review fix: Reprocessing a DLQ task promotes processed_scan_ids[scan_id]
        from 'failed' -> 'completed', decrements failed_modules, populates modules & errors,
        and transitions batch status from COMPLETED_WITH_ERRORS to COMPLETED.
        """
        from node2_worker.sqs_task_consumer import WorkerTaskConsumer

        batch_id = "batch-dlq-reproc-01"
        scan_id = "scan-dlq-reproc-01"
        worker_module._SHARED_LOCAL_BATCH_STORE[batch_id] = {
            "batch_id": batch_id,
            "total_modules": 1,
            "completed_modules": 0,
            "failed_modules": 0,
            "status": "PROCESSING",
            "created_at": "2026-12-06T12:00:00Z",
            "updated_at": "2026-12-06T12:00:00Z",
            "results": [],
            "errors": [],
            "processed_scan_ids": {},
        }
        img_bytes = (self.fixtures_dir / "scan_module_6x10_pass.png").read_bytes()
        s3_key = f"raw_uploads/{batch_id}/{scan_id}.png"
        worker_module._SHARED_LOCAL_RAW_STORAGE[s3_key] = img_bytes

        # 1. Task hits max retries and lands in DLQ -> COMPLETED_WITH_ERRORS + errors list populated
        poison_task = {
            "task_type": "INSPECT_MODULE",
            "batch_id": batch_id,
            "scan_id": scan_id,
            "filename": "recover_me.png",
            "s3_image_key": s3_key,
            "attempt": 3,
        }
        worker_module._SHARED_LOCAL_PROCESSING_QUEUES["worker-1"] = [poison_task]
        leader = WorkerTaskConsumer(node_id="worker-2", aws_ingestion_enabled=False, max_retries=3)
        reap_stats = asyncio.run(leader.reap_orphaned_tasks(active_node_ids={"worker-2"}))
        self.assertEqual(reap_stats["moved_to_dlq"], 1)

        poll_err = self.gateway_client.get(f"/api/v1/batches/{batch_id}")
        self.assertEqual(poll_err.status_code, 200)
        err_body = poll_err.json()
        self.assertEqual(err_body["status"], "COMPLETED_WITH_ERRORS")
        self.assertEqual(err_body["failed_modules"], 1)
        self.assertGreaterEqual(len(err_body["errors"]), 1)

        # 2. Reprocess from DLQ (requires 'dlq:admin' scope) and drain task
        adm_tok, _ = self._register_or_login("DLQ Reproc Admin", "dlq.reproc@luminapv.local", "admin")
        reproc_resp = self.gateway_client.post(
            "/api/v1/cluster/dlq/reprocess?max_items=5",
            headers={"Authorization": f"Bearer {adm_tok}"},
        )
        self.assertEqual(reproc_resp.status_code, 200)
        self.assertEqual(reproc_resp.json()["requeued_count"], 1)
        self.assertEqual(len(worker_module._SHARED_LOCAL_DLQ), 0)

        self.assertTrue(asyncio.run(leader.poll_and_process_one()))

        poll_ok = self.gateway_client.get(f"/api/v1/batches/{batch_id}")
        self.assertEqual(poll_ok.status_code, 200)
        ok_body = poll_ok.json()
        self.assertEqual(ok_body["status"], "COMPLETED")
        self.assertEqual(ok_body["completed_modules"], 1)
        self.assertEqual(ok_body["failed_modules"], 0)
        self.assertEqual(len(ok_body["modules"]), 1)

    def test_worker_restart_recovers_own_processing_queue_and_missing_inflight(self):
        """
        Issue #31 review fix: WorkerTaskConsumer.recover_own_processing_queue() rescues leftover
        tasks on fast restart, and reap_orphaned_tasks() rescues items with missing inflight metadata
        across two consecutive scans even when owner_alive=True.
        """
        from node2_worker.sqs_task_consumer import WorkerTaskConsumer

        # Case A: fast worker restart in memory
        worker_module._SHARED_LOCAL_PROCESSING_QUEUES["worker-fast-restart"] = [
            {"task_type": "INSPECT_MODULE", "batch_id": "b-rest", "scan_id": "s-rest", "attempt": 1}
        ]
        restarted = WorkerTaskConsumer(node_id="worker-fast-restart", aws_ingestion_enabled=False)
        rec_count = asyncio.run(restarted.recover_own_processing_queue())
        self.assertEqual(rec_count, 1)
        self.assertEqual(len(worker_module._SHARED_LOCAL_PROCESSING_QUEUES.get("worker-fast-restart", [])), 0)
        self.assertEqual(len(worker_module._SHARED_LOCAL_TASK_QUEUE), 1)
        self.assertEqual(worker_module._SHARED_LOCAL_TASK_QUEUE[0]["attempt"], 2)

        # Case B: Redis item with owner_alive=True and missing inflight metadata (e.g. crash right after LMOVE)
        task_payload = json.dumps({"task_type": "INSPECT_MODULE", "batch_id": "b-zmb", "scan_id": "s-zmb", "attempt": 1}).encode("utf-8")
        mock_redis = AsyncMock()
        mock_redis.keys.return_value = [b"luminapv:queue:processing:worker-1"]
        mock_redis.exists.return_value = 1  # owner_alive=True
        mock_redis.lrange.return_value = [task_payload]
        mock_redis.get.return_value = None  # missing inflight metadata
        mock_redis.lrem.return_value = 1

        leader = WorkerTaskConsumer(node_id="worker-2", aws_ingestion_enabled=False)
        leader.redis_client = mock_redis

        scan1 = asyncio.run(leader.reap_orphaned_tasks(now_ts=100.0, active_node_ids={"worker-1", "worker-2"}))
        self.assertEqual(scan1["requeued"], 0)
        scan2 = asyncio.run(leader.reap_orphaned_tasks(now_ts=105.0, active_node_ids={"worker-1", "worker-2"}))
        self.assertEqual(scan2["requeued"], 1)
        mock_redis.rpush.assert_awaited()

    def test_analyze_bulk_does_not_double_enqueue_when_sqs_enabled_and_succeeds(self):
        """
        Issue #31 review fix: When AWS_INGESTION_ENABLED=True and SQS send_message succeeds,
        gateway must NOT duplicate the task into the Redis/memory fallback queue; on SQS error it falls back.
        """
        self.mock_sqs.send_message.reset_mock()
        self.mock_sqs.send_message.side_effect = None
        self.mock_sqs.send_message.return_value = {"MessageId": "msg-ok"}

        with patch.object(gateway_module, "AWS_INGESTION_ENABLED", True):
            resp_ok = self.gateway_client.post(
                "/api/v1/analyze/bulk",
                files=[("files", ("sqs_only.png", b"bytes-sqs", "image/png"))],
            )
            self.assertEqual(resp_ok.status_code, 202)
            self.assertEqual(len(worker_module._SHARED_LOCAL_TASK_QUEUE), 0)

            # Now simulate SQS failure -> must fall back to local/Redis queue
            self.mock_sqs.send_message.side_effect = RuntimeError("SQS outage")
            resp_fb = self.gateway_client.post(
                "/api/v1/analyze/bulk",
                files=[("files", ("sqs_fb.png", b"bytes-fb", "image/png"))],
            )
            self.assertEqual(resp_fb.status_code, 202)
            self.assertEqual(len(worker_module._SHARED_LOCAL_TASK_QUEUE), 1)

    def test_dlq_reprocess_skips_malformed_json_without_local_fallback(self):
        """
        Issue #31 Round-2 review fix: Malformed JSON at head of Redis DLQ must NOT block
        subsequent valid items or trigger _SHARED_LOCAL_DLQ fallback.
        """
        dlq_items = [
            b"{corrupt-json-head",
            json.dumps({"scan_id": "s-ok", "batch_id": "b-ok", "attempt": 3}).encode("utf-8"),
        ]
        queued_tasks = []
        worker_module._SHARED_LOCAL_DLQ.append({"scan_id": "sentinel-local", "batch_id": "b-local", "attempt": 3})

        mock_redis = AsyncMock()

        async def fake_llen(key):
            if key == "luminapv:queue:dlq":
                return len(dlq_items)
            return 0

        async def fake_lpop(key):
            if key == "luminapv:queue:dlq" and dlq_items:
                return dlq_items.pop(0)
            return None

        async def fake_rpush(key, val):
            if key == "luminapv:queue:tasks":
                queued_tasks.append(json.loads(val))
                return len(queued_tasks)
            if key == "luminapv:queue:dlq":
                dlq_items.append(val)
                return len(dlq_items)
            return 0

        async def fake_lpush(key, val):
            if key == "luminapv:queue:dlq":
                dlq_items.insert(0, val)
                return len(dlq_items)
            return 0

        mock_redis.llen.side_effect = fake_llen
        mock_redis.lpop.side_effect = fake_lpop
        mock_redis.rpush.side_effect = fake_rpush
        mock_redis.lpush.side_effect = fake_lpush

        adm_tok, _ = self._register_or_login("DLQ Poison Admin", "dlq.poison@luminapv.local", "admin")
        with patch.object(gateway_module.resolver, "get_client", AsyncMock(return_value=mock_redis)):
            resp = self.gateway_client.post(
                "/api/v1/cluster/dlq/reprocess?max_items=5",
                headers={"Authorization": f"Bearer {adm_tok}"},
            )
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(body["requeued_count"], 1)
            self.assertEqual(body["skipped_malformed"], 1)
            self.assertEqual(len(queued_tasks), 1)
            self.assertEqual(queued_tasks[0]["scan_id"], "s-ok")
            self.assertEqual(queued_tasks[0]["attempt"], 1)
            self.assertEqual(len(worker_module._SHARED_LOCAL_DLQ), 1)
            self.assertEqual(worker_module._SHARED_LOCAL_DLQ[0]["scan_id"], "sentinel-local")

    # Issue #34: OAuth 2.0 Federated Auth, Token Encryption, RBAC & User Batches
    # -------------------------------------------------------------------------
    def test_oauth2_authorize_callback_pkce_state_and_token_encryption(self):
        """
        Issue #34: Valida fluxo OAuth 2.0 (GitHub e Google) com PKCE S256, OAUTH_MOCK_ENABLED=false
        por padrao, rejeicao de e-mail nao verificado, bloqueio 409 cross-provider, cookie HttpOnly,
        criptografia AES-256-GCM de tokens OAuth e SSE-S3 em S3UserRepository.
        """
        from node1_gateway.auth import (
            S3UserRepository,
            InMemoryUserRepository,
            decrypt_sensitive_data,
            get_user_repository,
        )
        import io
        import time

        # 0. Unconfigured OAuth providers fail-fast with 503 on /authorize, and mock_* bypass is blocked even with credentials
        with patch.dict(os.environ, {
            "OAUTH_MOCK_ENABLED": "false",
            "GITHUB_CLIENT_ID": "",
            "GITHUB_CLIENT_SECRET": "",
            "GOOGLE_CLIENT_ID": "",
            "GOOGLE_CLIENT_SECRET": "",
        }):
            unconf_gh = self.gateway_client.get(
                "/api/v1/auth/oauth/github/authorize",
                params={"mock_email": "attacker@luminapv.local", "mock_role": "admin"},
            )
            self.assertEqual(unconf_gh.status_code, 503)
            self.assertIn("GITHUB_CLIENT_ID", unconf_gh.json().get("detail", ""))
            unconf_gg = self.gateway_client.get("/api/v1/auth/oauth/google/authorize")
            self.assertEqual(unconf_gg.status_code, 503)
            self.assertIn("GOOGLE_CLIENT_ID", unconf_gg.json().get("detail", ""))

        with patch.dict(os.environ, {
            "OAUTH_MOCK_ENABLED": "false",
            "GITHUB_CLIENT_ID": "Iv1.realgithubclient",
            "GITHUB_CLIENT_SECRET": "sec-gh-real",
        }):
            def_auth = self.gateway_client.get(
                "/api/v1/auth/oauth/github/authorize",
                params={"mock_email": "attacker@luminapv.local", "mock_role": "admin"},
            )
            self.assertEqual(def_auth.status_code, 200)
            self.assertFalse(def_auth.json()["mock_enabled"])
            self.assertIsNone(def_auth.json()["mock_callback_url"])

            class _RejectMockCodeClient:
                def __init__(self, *args, **kwargs):
                    pass
                async def __aenter__(self):
                    return self
                async def __aexit__(self, *args):
                    return False
                async def post(self, url, **kwargs):
                    return unittest.mock.MagicMock(status_code=400, json=lambda: {"error": "bad_verification_code"})

            with patch("node1_gateway.auth.httpx.AsyncClient", _RejectMockCodeClient):
                blocked_mock_cb = self.gateway_client.get(
                    "/api/v1/auth/oauth/github/callback",
                    params={"code": "mock_bypass_123", "state": def_auth.json()["state"]},
                )
                self.assertEqual(blocked_mock_cb.status_code, 502)

            # Without secret, callback also fails with 503 instead of accepting mock_* code
            auth2 = self.gateway_client.get("/api/v1/auth/oauth/github/authorize").json()
        blocked_no_secret_cb = self.gateway_client.get(
            "/api/v1/auth/oauth/github/callback",
            params={"code": "mock_bypass_123", "state": auth2["state"]},
        )
        self.assertEqual(blocked_no_secret_cb.status_code, 503)

        # 1. GitHub OAuth authorize -> callback (explicitly enabling mock mode for test)
        with patch.dict(os.environ, {"OAUTH_MOCK_ENABLED": "true"}):
            auth_resp = self.gateway_client.get(
                "/api/v1/auth/oauth/github/authorize",
                params={"mock_email": "dev.oauth.gh@luminapv.local", "mock_name": "Dev GitHub", "mock_role": "admin"},
            )
            self.assertEqual(auth_resp.status_code, 200)
            auth_data = auth_resp.json()
            self.assertEqual(auth_data["provider"], "github")
            self.assertEqual(auth_data["code_challenge_method"], "S256")
            self.assertIn("state=", auth_data["authorization_url"])
            self.assertTrue(auth_data["mock_enabled"])

            cb_resp = self.gateway_client.get(auth_data["mock_callback_url"])
            self.assertEqual(cb_resp.status_code, 200)
            cb_body = cb_resp.json()
            self.assertIn("access_token", cb_body)
            self.assertEqual(cb_body["user"]["email"], "dev.oauth.gh@luminapv.local")
            self.assertEqual(cb_body["user"]["auth_provider"], "github")
            # Mock OAuth must NEVER escalate to admin
            self.assertEqual(cb_body["user"]["role"], "operator")
            self.assertNotIn("encrypted_oauth_tokens", cb_body["user"])
            self.assertNotIn("password_hash", cb_body["user"])

            # Cross-provider email takeover blocked with 409 Conflict
            conflict_auth = self.gateway_client.get(
                "/api/v1/auth/oauth/google/authorize",
                params={"mock_email": "dev.oauth.gh@luminapv.local", "mock_name": "Attacker"},
            ).json()
            conflict_cb = self.gateway_client.get(conflict_auth["mock_callback_url"])
            self.assertEqual(conflict_cb.status_code, 409)

            # UI redirect uses HttpOnly cookie + /#oauth_login=success (no JWT leaked in URL fragment)
            ui_auth = self.gateway_client.get(
                "/api/v1/auth/oauth/google/authorize",
                params={"ui_redirect": "true", "mock_email": "ui.cookie@luminapv.local"},
            ).json()
            ui_redir = self.gateway_client.get(
                ui_auth["mock_callback_url"],
                headers={"Accept": "text/html"},
                follow_redirects=False,
            )
            self.assertEqual(ui_redir.status_code, 302)
            self.assertEqual(ui_redir.headers.get("location"), "/#oauth_login=success")
            session_resp = self.gateway_client.get("/api/v1/auth/session")
            self.assertEqual(session_resp.status_code, 200)
            self.assertEqual(session_resp.json()["user"]["email"], "ui.cookie@luminapv.local")

            # User cancellation (?error=access_denied) returns friendly 400 (not 422)
            cancel_resp = self.gateway_client.get(
                "/api/v1/auth/oauth/github/callback",
                params={"error": "access_denied"},
                headers={"Accept": "application/json"},
            )
            self.assertEqual(cancel_resp.status_code, 400)

            # Replay of used state must fail with HTTP 400 (anti-CSRF one-time use)
            replay_resp = self.gateway_client.get(auth_data["mock_callback_url"])
            self.assertEqual(replay_resp.status_code, 400)

            # Invalid/unknown state must fail with HTTP 400
            invalid_state_resp = self.gateway_client.get(
                "/api/v1/auth/oauth/google/callback",
                params={"code": "mock_google_123", "state": "forged-csrf-state-xyz"},
            )
            self.assertEqual(invalid_state_resp.status_code, 400)

            # Expired state must fail with HTTP 400
            from node1_gateway import auth as auth_mod
            asyncio.run(auth_mod.save_oauth_state("expired-state-001", {
                "provider": "google",
                "expires_at": time.time() - 10.0,
                "code_verifier": "v",
                "redirect_uri": "http://localhost:8080/api/v1/auth/oauth/google/callback",
            }))
            exp_resp = self.gateway_client.get(
                "/api/v1/auth/oauth/google/callback",
                params={"code": "mock_google_exp", "state": "expired-state-001"},
            )
            self.assertEqual(exp_resp.status_code, 400)

        # Unverified Google email rejected when using real provider exchange
        with patch.dict(os.environ, {
            "OAUTH_MOCK_ENABLED": "false",
            "GOOGLE_CLIENT_ID": "1234567890-test.apps.googleusercontent.com",
            "GOOGLE_CLIENT_SECRET": "sec-g",
        }):
            g_auth_real = self.gateway_client.get("/api/v1/auth/oauth/google/authorize").json()

            class _FakeHttpClient:
                def __init__(self, *args, **kwargs):
                    pass
                async def __aenter__(self):
                    return self
                async def __aexit__(self, *args):
                    return False
                async def post(self, url, **kwargs):
                    return unittest.mock.MagicMock(
                        status_code=200,
                        json=lambda: {"access_token": "tok-real-g"},
                    )
                async def get(self, url, **kwargs):
                    return unittest.mock.MagicMock(
                        status_code=200,
                        json=lambda: {"sub": "g-unverified", "email": "unver@gmail.com", "email_verified": False},
                    )

            with patch("node1_gateway.auth.httpx.AsyncClient", _FakeHttpClient):
                unver_resp = self.gateway_client.get(
                    "/api/v1/auth/oauth/google/callback",
                    params={"code": "real-code", "state": g_auth_real["state"]},
                )
                self.assertEqual(unver_resp.status_code, 400)

        # Verify encrypted_oauth_tokens is stored encrypted at rest and decrypts accurately
        repo = get_user_repository()
        stored_user = asyncio.run(repo.get_user_by_email("dev.oauth.gh@luminapv.local"))
        self.assertIsNotNone(stored_user)
        self.assertTrue(stored_user.encrypted_oauth_tokens.startswith("enc:v1:"))
        self.assertNotIn("mock_github_tok_", stored_user.encrypted_oauth_tokens)
        decrypted = json.loads(decrypt_sensitive_data(stored_user.encrypted_oauth_tokens))
        self.assertEqual(decrypted["provider"], "github")
        self.assertTrue(decrypted["access_token"].startswith("mock_github_tok_"))

        # Verify S3UserRepository reconciliation persists OAuth record with SSE-S3 AES256
        stored_s3 = {}
        mock_s3_repo_client = unittest.mock.MagicMock()

        def _s3_repo_put(Bucket, Key, Body, ContentType, **kwargs):
            self.assertEqual(kwargs.get("ServerSideEncryption"), "AES256")
            stored_s3[Key] = Body

        mock_s3_repo_client.put_object.side_effect = _s3_repo_put
        mock_s3_repo_client.get_object.side_effect = lambda Bucket, Key: {"Body": io.BytesIO(stored_s3[Key])}
        s3_repo = S3UserRepository(
            bucket_name="test-bucket",
            prefix="auth",
            s3_client=mock_s3_repo_client,
            fallback_repo=InMemoryUserRepository(seed_default=False),
        )
        s3_oauth_user = asyncio.run(s3_repo.get_or_create_oauth_user(
            provider="google",
            oauth_sub="google-sub-999",
            email="google.s3@luminapv.local",
            name="Google S3 User",
            avatar_url="https://example.com/av.png",
            oauth_tokens={"access_token": "ya29.secret-token"},
        ))
        self.assertEqual(s3_oauth_user.auth_provider, "google")
        self.assertTrue(any(k.endswith(f"auth/users/by-id/{s3_oauth_user.user_id}.json") for k in stored_s3))

    def test_user_batches_persistence_anti_idor_and_no_anonymous_s3(self):
        """
        Issue #34: Confirma vinculacao de lotes ao user_id, bloqueio de prefixo anonymous/* no S3,
        protecao anti-IDOR cross-user (401/403), persistencia direta no S3 pelo worker e restauracao.
        """
        asyncio.run(gateway_module.history_service.memory_repo.clear())
        self.mock_s3.put_object.reset_mock()
        self.mock_s3.generate_presigned_url.side_effect = (
            lambda method, Params, ExpiresIn=3600: f"https://{Params['Bucket']}.s3.us-east-2.amazonaws.com/{Params['Key']}?sig=mock"
        )

        # Authenticate Operator A and Operator B via OAuth 2.0 (GitHub / Google)
        with patch.dict(os.environ, {"OAUTH_MOCK_ENABLED": "true"}):
            a_auth = self.gateway_client.get(
                "/api/v1/auth/oauth/github/authorize",
                params={"mock_email": "opA.batch@luminapv.local", "mock_name": "Operator A", "mock_role": "operator"},
            ).json()
            op_a = self.gateway_client.get(a_auth["mock_callback_url"]).json()
            tok_a = op_a["access_token"]
            uid_a = op_a["user"]["user_id"]

            b_auth = self.gateway_client.get(
                "/api/v1/auth/oauth/google/authorize",
                params={"mock_email": "opB.batch@luminapv.local", "mock_name": "Operator B", "mock_role": "operator"},
            ).json()
            op_b = self.gateway_client.get(b_auth["mock_callback_url"]).json()
            tok_b = op_b["access_token"]

        self.gateway_client.cookies.clear()

        # RBAC checks: unauthenticated -> 401, operator on admin routes -> 403
        self.assertEqual(self.gateway_client.get("/api/v1/user/batches").status_code, 401)
        self.assertEqual(self.gateway_client.post("/api/v1/cluster/election").status_code, 401)
        self.assertEqual(
            self.gateway_client.get("/api/v1/auth/users", headers={"Authorization": f"Bearer {tok_a}"}).status_code,
            403,
        )
        self.assertEqual(
            self.gateway_client.post("/api/v1/cluster/election", headers={"Authorization": f"Bearer {tok_a}"}).status_code,
            403,
        )

        img_path = self.fixtures_dir / "scan_module_6x10_pass.png"
        with open(img_path, "rb") as f:
            valid_bytes = f.read()

        # Anonymous upload must NOT persist under anonymous/* in S3
        self.gateway_client.cookies.clear()
        self.mock_s3.put_object.reset_mock()
        anon_up = self.gateway_client.post(
            "/api/v1/analyze/bulk",
            files=[("files", ("anon_no_s3.png", valid_bytes, "image/png"))],
        )
        self.assertEqual(anon_up.status_code, 202)
        anon_keys = [
            c.kwargs.get("Key") or (c.args[1] if len(c.args) > 1 else "")
            for c in self.mock_s3.put_object.call_args_list
        ]
        self.assertFalse(any(str(k).startswith("anonymous/") for k in anon_keys))
        worker_module._SHARED_LOCAL_TASK_QUEUE.clear()

        # Operator A uploads authenticated batch
        self.mock_s3.put_object.reset_mock()
        up_a = self.gateway_client.post(
            "/api/v1/analyze/bulk",
            files=[("files", ("opA_panel.png", valid_bytes, "image/png"))],
            headers={"Authorization": f"Bearer {tok_a}"},
        )
        self.assertEqual(up_a.status_code, 202)
        batch_id = up_a.json()["batch_id"]

        processed = asyncio.run(worker_module.task_consumer.poll_and_process_one())
        self.assertTrue(processed)

        # Verify S3 batch key users/{uid_a}/batches/{batch_id}.json written with SSE-S3
        auth_calls = [
            (c.kwargs.get("Key") or (c.args[1] if len(c.args) > 1 else ""), c.kwargs.get("ServerSideEncryption"))
            for c in self.mock_s3.put_object.call_args_list
        ]
        self.assertTrue(any(k == f"users/{uid_a}/batches/{batch_id}.json" and sse == "AES256" for k, sse in auth_calls))

        # Unauthenticated poll on private batch MUST return 401 (no IDOR bypass by omitting header)
        self.assertEqual(self.gateway_client.get(f"/api/v1/batches/{batch_id}").status_code, 401)

        # Operator A retrieves their persisted batches and reloads cross-session without reprocessing
        list_a = self.gateway_client.get(
            "/api/v1/user/batches",
            headers={"Authorization": f"Bearer {tok_a}"},
        )
        self.assertEqual(list_a.status_code, 200)
        batches_a = list_a.json()["batches"]
        self.assertTrue(any(b["batch_id"] == batch_id and b["status"] == "COMPLETED" for b in batches_a))

        # Operator B cannot inspect Operator A's batch (anti-IDOR 403)
        idor_user_batch = self.gateway_client.get(
            f"/api/v1/user/batches/{batch_id}",
            headers={"Authorization": f"Bearer {tok_b}"},
        )
        self.assertEqual(idor_user_batch.status_code, 403)

        idor_poll = self.gateway_client.get(
            f"/api/v1/batches/{batch_id}",
            headers={"Authorization": f"Bearer {tok_b}"},
        )
        self.assertEqual(idor_poll.status_code, 403)

        # Operator B's batch list does not include Operator A's batch
        list_b = self.gateway_client.get(
            "/api/v1/user/batches",
            headers={"Authorization": f"Bearer {tok_b}"},
        )
        self.assertEqual(list_b.status_code, 200)
        self.assertFalse(any(b["batch_id"] == batch_id for b in list_b.json()["batches"]))

        # Verify isolated worker S3 persistence (without gateway history_service) on cache hit with s3_annotated_key
        from node2_worker.sqs_task_consumer import WorkerTaskConsumer
        worker_s3_store = {}
        worker_mock_s3 = unittest.mock.MagicMock()

        def _worker_put(Bucket, Key, Body, ContentType, **kwargs):
            self.assertEqual(kwargs.get("ServerSideEncryption"), "AES256")
            worker_s3_store[Key] = Body

        worker_mock_s3.put_object.side_effect = _worker_put
        cached_sample = asyncio.run(worker_module.replicator.get_cached_result(
            valid_bytes, filename="cached_panel.png", use_yolo=True
        ))
        self.assertIsNotNone(cached_sample)

        iso_consumer = WorkerTaskConsumer(node_id="worker-iso", aws_ingestion_enabled=False, bucket_name="test-bucket")
        iso_consumer._s3_client = worker_mock_s3
        iso_consumer.replicator = worker_module.replicator
        worker_module._SHARED_LOCAL_RAW_STORAGE["raw_uploads/batch-cache-iso/scan-cache-1.png"] = valid_bytes
        ok_cache = asyncio.run(iso_consumer.process_task_payload({
            "batch_id": "batch-cache-iso",
            "scan_id": "scan-cache-1",
            "filename": "../../etc/passwd_panel.png",
            "s3_image_key": "raw_uploads/batch-cache-iso/scan-cache-1.png",
            "content_sha256": cached_sample.content_sha256,
            "user_id": uid_a,
        }))
        self.assertTrue(ok_cache)
        batch_key_iso = f"users/{uid_a}/batches/batch-cache-iso.json"
        self.assertIn(batch_key_iso, worker_s3_store)
        rep_keys = [k for k in worker_s3_store if k.startswith(f"users/{uid_a}/reports/scan-cache-1_")]
        self.assertEqual(len(rep_keys), 1)
        rep_json = json.loads(worker_s3_store[rep_keys[0]].decode("utf-8"))
        self.assertEqual(rep_json.get("s3_annotated_key"), f"users/{uid_a}/scans/scan-cache-1_annotated.jpg")
        self.assertIn(f"users/{uid_a}/scans/scan-cache-1_annotated.jpg", worker_s3_store)
        self.mock_s3.generate_presigned_url.side_effect = None

    # -------------------------------------------------------------------------
    # Issue #35: Structured JSON Logs, Correlation ID & Observability Metrics
    # -------------------------------------------------------------------------
    def test_observability_correlation_id_propagation_json_logs_and_metrics(self):
        """
        Issue #35: Valida propagacao de X-Correlation-ID (e sanitizacao), zero duplicacao em loggers filhos,
        leitura Redis de luminapv:logs:recent, agregacao multi-container luminapv:metrics:workers,
        fallback standalone do worker e contrato unificado de /api/v1/health/detailed e /api/v1/metrics.
        """
        from node1_gateway.observability import (
            LOGS_REDIS_KEY,
            METRICS_WORKERS_HASH_KEY,
            json_formatter,
            metrics_collector,
            ring_buffer_handler,
        )
        import logging

        ring_buffer_handler.clear()
        metrics_collector.reset()

        img_path = self.fixtures_dir / "scan_module_6x10_pass.png"
        with open(img_path, "rb") as f:
            valid_bytes = f.read()

        # Malicious CRLF correlation ID must be sanitized / replaced safely
        bad_cid_resp = self.gateway_client.get(
            "/api/v1/health/detailed",
            headers={"X-Correlation-ID": "bad\r\nInjected: yes"},
        )
        self.assertEqual(bad_cid_resp.status_code, 200)
        self.assertNotIn("\r", bad_cid_resp.headers.get("X-Correlation-ID", ""))
        self.assertTrue(bad_cid_resp.headers.get("X-Correlation-ID", "").startswith("corr-"))

        custom_cid = "corr-obs-issue35-abc"
        up_resp = self.gateway_client.post(
            "/api/v1/analyze/bulk",
            files=[("files", ("obs_panel.png", valid_bytes, "image/png"))],
            headers={"X-Correlation-ID": custom_cid},
        )
        self.assertEqual(up_resp.status_code, 202)
        self.assertEqual(up_resp.headers.get("X-Correlation-ID"), custom_cid)
        batch_id = up_resp.json()["batch_id"]

        # Execute worker task consumer and ensure logs carry same correlation_id
        did_work = asyncio.run(worker_module.task_consumer.poll_and_process_one())
        self.assertTrue(did_work)

        # Verify child logger does NOT emit 2x duplicate entries into ring_buffer_handler
        ring_buffer_handler.clear()
        logging.getLogger("node2_worker.task_consumer").info("unique child logger probe")
        child_hits = [e for e in ring_buffer_handler.get_recent(limit=20) if "unique child logger probe" in e.get("message", "")]
        self.assertEqual(len(child_hits), 1)

        # Failed module inference must NOT pollute avg latency or cache_misses
        metrics_collector.record_module_inference(total_ms=9999.0, failed=True)
        snap_after_fail = metrics_collector.snapshot()
        self.assertEqual(snap_after_fail["modules"]["failed_total"], 1)
        self.assertLess(snap_after_fail["inference_latency_ms"]["avg_ms"], 5000.0)

        # Verify StructuredJsonFormatter produces valid JSON with required keys
        sample_rec = logging.LogRecord(
            name="node1_gateway",
            level=logging.WARNING,
            pathname=__file__,
            lineno=1,
            msg="teste estruturado",
            args=(),
            exc_info=None,
        )
        sample_rec.correlation_id = custom_cid
        sample_rec.latency_ms = 12.34
        parsed_json = json.loads(json_formatter.format(sample_rec))
        self.assertEqual(parsed_json["level"], "WARN")
        self.assertEqual(parsed_json["correlation_id"], custom_cid)
        self.assertEqual(parsed_json["latency_ms"], 12.34)
        self.assertEqual(parsed_json["message"], "teste estruturado")
        self.assertIn("timestamp", parsed_json)

        # Anonymous access to /api/v1/logs/recent must be rejected (401); operator without telemetry:read sees masked PII
        self.assertEqual(
            self.gateway_client.get("/api/v1/logs/recent", params={"correlation_id": custom_cid, "limit": 50}).status_code,
            401,
        )
        op_tok, _ = self._register_or_login("Obs Operator", "obs.op.logs@luminapv.local", "operator")
        op_hdr = {"Authorization": f"Bearer {op_tok}"}
        logs_resp = self.gateway_client.get(
            "/api/v1/logs/recent",
            params={"correlation_id": custom_cid, "limit": 50},
            headers=op_hdr,
        )
        self.assertEqual(logs_resp.status_code, 200)

        mock_obs_redis = unittest.mock.AsyncMock()
        mock_obs_redis.ping.return_value = True
        mock_obs_redis.llen.return_value = 0
        mock_obs_redis.keys.return_value = []
        mock_obs_redis.smembers.return_value = set()
        redis_log_item = json.dumps({
            "timestamp": "2026-12-06T20:00:00+00:00",
            "level": "INFO",
            "service": "node2_worker",
            "node_id": "worker-2",
            "correlation_id": custom_cid,
            "batch_id": batch_id,
            "module_id": "MOD-REDIS-OBS",
            "user_id": "usr-secret-999",
            "event": "TASK_COMPLETED",
            "latency_ms": 42.5,
            "message": "log vindo direto do Redis",
        })
        mock_obs_redis.lrange.return_value = [redis_log_item]
        mock_obs_redis.hgetall.return_value = {
            "worker-2": json.dumps({
                "node_id": "worker-2",
                "instance_id": "remote-container-worker-2",
                "updated_at": 9999999999.0,
                "batches_completed_total": 1,
                "modules_processed_total": 4,
                "modules_failed_total": 0,
                "cache_hits_total": 2,
                "cache_misses_total": 2,
                "total_module_ms": [80.0, 120.0],
                "per_cell_ms": [1.5, 2.0],
                "homography_ms": [10.0, 20.0],
                "grid_segmentation_ms": [15.0, 25.0],
                "yolo_inference_ms": [55.0, 75.0],
            })
        }

        ring_buffer_handler.clear()
        orig_res = gateway_module.resolver.redis_client
        gateway_module.resolver.redis_client = mock_obs_redis
        try:
            # Operator without telemetry:read sees masked user_id "***"
            redis_logs_resp = self.gateway_client.get(
                "/api/v1/logs/recent",
                params={"correlation_id": custom_cid, "limit": 50},
                headers=op_hdr,
            )
            self.assertEqual(redis_logs_resp.status_code, 200)
            redis_items = redis_logs_resp.json()["items"]
            self.assertTrue(any(it.get("message") == "log vindo direto do Redis" for it in redis_items))
            self.assertEqual(redis_items[0].get("user_id"), "***")

            # Unified detailed health schema (workers: {count, nodes}) without sensitive bucket/queue_url
            health_resp = self.gateway_client.get("/api/v1/health/detailed")
            self.assertEqual(health_resp.status_code, 200)
            h_data = health_resp.json()
            self.assertIn("gateway", h_data)
            self.assertTrue(h_data["redis"]["connected"])
            self.assertIn("count", h_data["workers"])
            self.assertIsInstance(h_data["workers"]["nodes"], list)
            self.assertNotIn("bucket", h_data["storage_s3"])
            self.assertNotIn("queue_url", h_data["sqs_queue"])

            # Verify multi-container remote worker metrics aggregation + Prometheus format
            metrics_resp = self.gateway_client.get("/api/v1/metrics")
            self.assertEqual(metrics_resp.status_code, 200)
            m_data = metrics_resp.json()
            self.assertGreaterEqual(m_data["modules"]["processed_total"], 5)
            self.assertGreaterEqual(m_data["modules"]["cache_hits"], 2)
            self.assertIn("stages_avg_ms", m_data["inference_latency_ms"])
            self.assertIn("queues", m_data)

            prom_resp = self.gateway_client.get("/api/v1/metrics", params={"format": "prometheus"})
            self.assertEqual(prom_resp.status_code, 200)
            self.assertIn("luminapv_modules_processed_total", prom_resp.text)
            self.assertIn("luminapv_inference_latency_avg_ms", prom_resp.text)
        finally:
            gateway_module.resolver.redis_client = orig_res

        # Viewer RBAC must be denied (403) on /api/v1/logs/recent
        with patch.dict(os.environ, {"OAUTH_MOCK_ENABLED": "true"}):
            v_auth = self.gateway_client.get(
                "/api/v1/auth/oauth/github/authorize",
                params={"mock_email": "obs.viewer@luminapv.local", "mock_role": "viewer"},
            ).json()
            v_tok = self.gateway_client.get(v_auth["mock_callback_url"]).json()["access_token"]
            self.gateway_client.cookies.clear()
            self.assertEqual(
                self.gateway_client.get("/api/v1/logs/recent", headers={"Authorization": f"Bearer {v_tok}"}).status_code,
                403,
            )

        # Verify standalone fallback of node2_worker/observability.py (isolated container behavior)
        import importlib.util
        worker_obs_path = ROOT_DIR / "node2_worker" / "observability.py"
        spec = importlib.util.spec_from_file_location("_test_standalone_worker_obs", worker_obs_path)
        standalone_obs = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"node1_gateway.observability": None}):
            assert spec and spec.loader
            spec.loader.exec_module(standalone_obs)
            sc = standalone_obs.MetricsCollector()
            sc.record_http_request(200, 10.0)
            sc.record_http_request(500, 20.0)
            sc.record_cache_hit()
            sc.record_module_inference(50.0, cell_count=60, stages={"homography_ms": 5.0}, cache_hit=False)
            ss = sc.snapshot()
            self.assertEqual(ss["modules"]["cache_hit_rate"], 0.5)
            self.assertEqual(ss["http"]["error_rate"], 0.5)
            filtered = standalone_obs.filter_log_entries(
                [{"level": "INFO", "correlation_id": "a", "message": "hello"}, {"level": "WARN", "correlation_id": "b", "message": "alert"}],
                level="WARN",
                correlation_id="b",
            )
            self.assertEqual(len(filtered), 1)
            prom_txt = standalone_obs.format_prometheus_metrics(ss)
            self.assertIn("luminapv_inference_latency_p95_ms", prom_txt)
            orig_root_fmts = [(h, h.formatter) for h in logging.getLogger().handlers]
            try:
                standalone_obs.configure_structured_logging("node2_worker", "worker-iso-1")
                self.assertTrue(any(
                    isinstance(h.formatter, standalone_obs.StructuredJsonFormatter)
                    for h in logging.getLogger().handlers
                ))
            finally:
                for h, fmt in orig_root_fmts:
                    h.setFormatter(fmt)

        # Verify batch completed cleanly
        b_poll = self.gateway_client.get(f"/api/v1/batches/{batch_id}")
        self.assertEqual(b_poll.status_code, 200)
        self.assertEqual(b_poll.json()["status"], "COMPLETED")
        self.assertEqual(b_poll.json()["modules"][0].get("correlation_id"), custom_cid)

    def test_oauth_aws_and_fail_fast_validation(self):
        """
        Issue #46: Validates fail-fast 503 when OAuth credentials are missing/placeholders,
        Google AWS URL rules (rejects raw EC2 IP, .local, non-localhost HTTP), AWS HTTPS/CloudFront
        forwarding, Host-header injection protection, /api/v1/auth/status provider availability,
        CSP avatar domains, S3UserRepository.list_users decryption, and HTML error redirect.
        """
        from node1_gateway import auth as auth_mod
        from node1_gateway.auth import (
            InMemoryUserRepository,
            S3UserRepository,
            SENSITIVE_USER_FIELDS,
        )
        from node1_gateway.security import data_encryptor
        import io
        import urllib.parse

        # 1. Empty env var (Docker Compose default) or placeholder client_id -> 503 fail-fast
        for bad_cid in ("", "luminapv-google-dev-client", "luminapv-github-dev-client"):
            with patch.dict(os.environ, {
                "OAUTH_MOCK_ENABLED": "false",
                "GOOGLE_CLIENT_ID": bad_cid,
                "GOOGLE_CLIENT_SECRET": "sec-g" if bad_cid else "",
            }):
                r = self.gateway_client.get("/api/v1/auth/oauth/google/authorize")
                self.assertEqual(r.status_code, 503)

        # 2. Google rejects raw EC2 IP, public HTTP domain, and .local hostnames -> 503 before redirect
        with patch.dict(os.environ, {
            "OAUTH_MOCK_ENABLED": "false",
            "GOOGLE_CLIENT_ID": "1234567890-aws.apps.googleusercontent.com",
            "GOOGLE_CLIENT_SECRET": "sec-aws",
            "OAUTH_ALLOWED_REDIRECT_BASES": "",
        }):
            for bad_base in (
                "http://3.14.15.92:8080",
                "http://ec2-3-14-15-92.us-east-2.compute.amazonaws.com:8080",
                "https://gateway.luminapv.local",
            ):
                with patch.dict(os.environ, {"OAUTH_REDIRECT_BASE_URL": bad_base}):
                    r = self.gateway_client.get("/api/v1/auth/oauth/google/authorize")
                    self.assertEqual(r.status_code, 503, f"Expected 503 for {bad_base}")

        # 3. Valid AWS HTTPS domain with X-Forwarded-Proto & CloudFront-Forwarded-Proto + Host-header protection
        with patch.dict(os.environ, {
            "LUMINAPV_ENV": "production",
            "OAUTH_MOCK_ENABLED": "false",
            "GOOGLE_CLIENT_ID": "1234567890-aws.apps.googleusercontent.com",
            "GOOGLE_CLIENT_SECRET": "sec-aws",
            "OAUTH_REDIRECT_BASE_URL": "https://luminapv.example.com",
            "OAUTH_ALLOWED_REDIRECT_BASES": "https://staging.example.com",
        }):
            r_alb = self.gateway_client.get(
                "/api/v1/auth/oauth/google/authorize",
                headers={"Host": "luminapv.example.com", "X-Forwarded-Proto": "https"},
            )
            self.assertEqual(r_alb.status_code, 200)
            self.assertEqual(
                r_alb.json()["redirect_uri"],
                "https://luminapv.example.com/api/v1/auth/oauth/google/callback",
            )
            self.assertIn("https://lh3.googleusercontent.com", r_alb.headers.get("content-security-policy", ""))
            self.assertIn("https://avatars.githubusercontent.com", r_alb.headers.get("content-security-policy", ""))
            set_cookie_hdr = "; ".join(r_alb.headers.get_list("set-cookie"))
            self.assertIn("luminapv_oauth_state=", set_cookie_hdr)
            self.assertIn("Secure", set_cookie_hdr)

            r_cf = self.gateway_client.get(
                "/api/v1/auth/oauth/google/authorize",
                headers={"Host": "luminapv.example.com", "CloudFront-Forwarded-Proto": "https"},
            )
            self.assertEqual(r_cf.status_code, 200)
            self.assertIn("Secure", "; ".join(r_cf.headers.get_list("set-cookie")))

            # Multi-domain allowlisted staging origin
            r_stg = self.gateway_client.get(
                "/api/v1/auth/oauth/google/authorize",
                headers={"X-Forwarded-Host": "staging.example.com", "X-Forwarded-Proto": "https"},
            )
            self.assertEqual(r_stg.status_code, 200)
            self.assertEqual(
                r_stg.json()["redirect_uri"],
                "https://staging.example.com/api/v1/auth/oauth/google/callback",
            )

            # Host-header injection attempt MUST fall back to canonical OAUTH_REDIRECT_BASE_URL
            r_evil = self.gateway_client.get(
                "/api/v1/auth/oauth/google/authorize",
                headers={
                    "Host": "evil.attacker.com",
                    "X-Forwarded-Host": "evil.attacker.com",
                    "X-Forwarded-Proto": "https",
                },
            )
            self.assertEqual(r_evil.status_code, 200)
            self.assertEqual(
                r_evil.json()["redirect_uri"],
                "https://luminapv.example.com/api/v1/auth/oauth/google/callback",
            )

        # 4. Local TLS proxy (https://localhost) with default OAUTH_REDIRECT_BASE_URL=http://localhost:8080
        with patch.dict(os.environ, {
            "LUMINAPV_ENV": "development",
            "OAUTH_MOCK_ENABLED": "false",
            "GOOGLE_CLIENT_ID": "1234567890-local.apps.googleusercontent.com",
            "GOOGLE_CLIENT_SECRET": "sec-local",
            "OAUTH_REDIRECT_BASE_URL": "http://localhost:8080",
            "OAUTH_ALLOWED_REDIRECT_BASES": "",
        }):
            r_tls = self.gateway_client.get(
                "/api/v1/auth/oauth/google/authorize",
                headers={"Host": "localhost", "X-Forwarded-Proto": "https"},
            )
            self.assertEqual(r_tls.status_code, 200)
            self.assertEqual(r_tls.json()["redirect_uri"], "https://localhost/api/v1/auth/oauth/google/callback")
            self.assertIn("Secure", "; ".join(r_tls.headers.get_list("set-cookie")))

        # 5. /api/v1/auth/status reports real per-provider availability across unconfigured / live / mock
        with patch.dict(os.environ, {
            "OAUTH_MOCK_ENABLED": "false",
            "GITHUB_CLIENT_ID": "",
            "GITHUB_CLIENT_SECRET": "",
            "GOOGLE_CLIENT_ID": "1234567890-live.apps.googleusercontent.com",
            "GOOGLE_CLIENT_SECRET": "sec-live",
        }):
            st_live = self.gateway_client.get("/api/v1/auth/status").json()["oauth_providers_status"]
            self.assertFalse(st_live["github"]["available"])
            self.assertEqual(st_live["github"]["mode"], "unconfigured")
            self.assertTrue(st_live["google"]["available"])
            self.assertEqual(st_live["google"]["mode"], "live")

        with patch.dict(os.environ, {"LUMINAPV_ENV": "development", "OAUTH_MOCK_ENABLED": "true"}):
            st_mock = self.gateway_client.get("/api/v1/auth/status").json()["oauth_providers_status"]
            self.assertTrue(st_mock["github"]["available"])
            self.assertTrue(st_mock["github"]["mock_enabled"])
            self.assertEqual(st_mock["github"]["mode"], "mock")

        # 6. Browser Accept: text/html callback error redirects cleanly to /#oauth_error=...
        html_err = self.gateway_client.get(
            "/api/v1/auth/oauth/google/callback",
            params={"code": "bad-code", "state": "non-existent-state"},
            headers={"Accept": "text/html,application/xhtml+xml"},
            follow_redirects=False,
        )
        self.assertEqual(html_err.status_code, 302)
        loc = html_err.headers.get("location", "")
        self.assertTrue(loc.startswith("/#oauth_error="))
        self.assertIn("state", urllib.parse.unquote(loc))

        # 7. S3UserRepository.list_users decrypts SENSITIVE_USER_FIELDS stored encrypted in S3
        s3_objs = {}
        mock_s3 = unittest.mock.MagicMock()
        mock_s3.put_object.side_effect = lambda Bucket, Key, Body, **kw: s3_objs.__setitem__(Key, Body)
        mock_s3.get_object.side_effect = lambda Bucket, Key: {"Body": io.BytesIO(s3_objs[Key])}
        mock_s3.list_objects_v2.side_effect = lambda Bucket, Prefix="": {
            "Contents": [{"Key": k} for k in s3_objs.keys() if k.startswith(Prefix)]
        }
        s3_repo = S3UserRepository(
            bucket_name="test-bucket",
            prefix="auth",
            s3_client=mock_s3,
            fallback_repo=InMemoryUserRepository(seed_default=False),
        )
        u_saved = asyncio.run(s3_repo.get_or_create_oauth_user(
            provider="google",
            oauth_sub="sub-list-1",
            email="list.decrypt@luminapv.local",
            name="Decrypt Check",
            oauth_tokens={"access_token": "ya29.tok"},
        ))
        user_key = f"auth/users/by-id/{u_saved.user_id}.json"
        raw_obj = json.loads(s3_objs[user_key].decode("utf-8"))
        raw_obj["session_secret"] = data_encryptor.encrypt_text("secret-session-value")
        s3_objs[user_key] = json.dumps(raw_obj).encode("utf-8")
        listed = asyncio.run(s3_repo.list_users())
        matched = [u for u in listed if u.user_id == u_saved.user_id]
        self.assertEqual(len(matched), 1)
        self.assertEqual(matched[0].session_secret, "secret-session-value")
        for f in SENSITIVE_USER_FIELDS:
            val = getattr(matched[0], f, None)
            if val:
                self.assertFalse(str(val).startswith("enc:v1:"))
        _ = auth_mod

    def test_sqs_audit_guard_reaper_set_skip_and_cache_hit_s3_dedup(self):
        """
        Verifies:
        1. SQSAuditConsumer never steals or deletes INSPECT_MODULE tasks (and releases visibility to 0).
        2. WorkerTaskConsumer skips redundant raw fetch/re-upload on cache hit when gateway already uploaded to S3.
        3. WorkerTaskConsumer.reap_orphaned_tasks skips the 'luminapv:queue:processing:workers' SET key.
        """
        from node1_gateway.sqs_audit_consumer import SQSAuditConsumer
        from node2_worker.sqs_task_consumer import WorkerTaskConsumer

        # 1. SQS audit guard against stealing INSPECT_MODULE tasks
        mock_sqs = unittest.mock.MagicMock()
        audit = SQSAuditConsumer(
            queue_url="https://sqs.us-east-2.amazonaws.com/123/shared",
            sqs_client_provider=lambda: mock_sqs,
            enabled=True,
        )
        res = asyncio.run(audit.process_message({
            "MessageId": "m-task-1",
            "ReceiptHandle": "rh-task-1",
            "Body": json.dumps({"task_type": "INSPECT_MODULE", "batch_id": "b1", "scan_id": "s1"}),
        }))
        self.assertIsNone(res)
        mock_sqs.delete_message.assert_not_called()
        mock_sqs.change_message_visibility.assert_called_once()
        self.assertEqual(audit.messages_processed, 0)
        self.assertEqual(audit.messages_deleted, 0)

        # 2. Cache hit with user_raw_uploaded_in_s3=True avoids redundant raw S3 get/put
        mock_s3 = unittest.mock.MagicMock()
        consumer = WorkerTaskConsumer(
            node_id="worker-cache-dedup",
            bucket_name="test-bucket",
            aws_ingestion_enabled=False,
            replicator=worker_module.replicator,
        )
        consumer._s3_client = mock_s3
        fake_sha = "ab" * 32
        cached_payload = {
            "module_id": "MOD-CACHE-DEDUP",
            "filename": "cached.png",
            "status": "PASS",
            "rows": 6,
            "cols": 10,
            "total_cells": 60,
            "defective_cells_count": 0,
            "module_damage_percentage": 0.0,
            "rectified_image": "data:image/jpeg;base64,/9j/4AAQ",
            "model_sha256": worker_module.get_model_sha256(),
            "content_sha256": fake_sha,
            "cells": [],
        }
        worker_module._LOCAL_REPLICA_STORE[fake_sha] = cached_payload
        try:
            ok = asyncio.run(consumer.process_task_payload({
                "task_type": "INSPECT_MODULE",
                "batch_id": "batch-dedup",
                "scan_id": "scan-dedup",
                "filename": "cached.png",
                "s3_image_key": "raw_uploads/batch-dedup/scan-dedup.png",
                "user_image_key": "users/usr-dedup/scans/scan-dedup_cached.png",
                "user_raw_uploaded_in_s3": True,
                "content_sha256": fake_sha,
                "user_id": "usr-dedup",
            }))
            self.assertTrue(ok)
            mock_s3.get_object.assert_not_called()
            uploaded_keys = [c.kwargs["Key"] for c in mock_s3.put_object.call_args_list]
            self.assertNotIn("users/usr-dedup/scans/scan-dedup_cached.png", uploaded_keys)
            self.assertIn("users/usr-dedup/scans/scan-dedup_annotated.jpg", uploaded_keys)
            self.assertTrue(any(k.startswith("users/usr-dedup/reports/scan-dedup_") for k in uploaded_keys))
        finally:
            worker_module._LOCAL_REPLICA_STORE.pop(fake_sha, None)

        # 3. Reaper skips the workers SET key (luminapv:queue:processing:workers) without WRONGTYPE
        class _StrictKeyTypeRedis:
            async def keys(self, pattern):
                return [b"luminapv:queue:processing:workers", b"luminapv:queue:processing:dead-worker"]

            async def exists(self, key):
                return 0

            async def lrange(self, key, start, stop):
                if key == "luminapv:queue:processing:workers":
                    raise RuntimeError("WRONGTYPE Operation against a key holding the wrong kind of value")
                return [json.dumps({"task_type": "INSPECT_MODULE", "batch_id": "b-r", "scan_id": "s-r", "attempt": 1}).encode("utf-8")]

            async def get(self, key):
                return None

            async def lrem(self, key, count, item):
                return 1

            async def delete(self, key):
                return 1

            async def rpush(self, key, val):
                return 1

            async def incr(self, key):
                return 1

        reaper_consumer = WorkerTaskConsumer(node_id="leader-reaper-test", aws_ingestion_enabled=False)
        reaper_consumer.redis_client = _StrictKeyTypeRedis()
        reap_out = asyncio.run(reaper_consumer.reap_orphaned_tasks())
        self.assertEqual(reap_out["requeued"], 1)
        self.assertEqual(reap_out["inspected"], 1)

    def test_issue_55_correlation_id_history_pagination_sanitization_and_sqs_poison_pill(self):
        """
        Issue #55: Verifies:
        1. Single consistent X-Correlation-ID across response header and logs when omitted on request.
        2. Cold S3 list_user_history pagination (ContinuationToken + LastModified sort + offset > 0).
        3. Path/query sanitization of scan_id in build_user_partition_keys and /api/v1/user/history/sync.
        4. SQSAuditConsumer resilience against non-numeric damage_percentage ('N/A') poison pill.
        5. /api/v1/metrics matches get_work_queue_metrics inflight & dlq counters in fallback mode.
        """
        from datetime import datetime, timezone, timedelta
        import io
        from node1_gateway.history import (
            InMemoryHistoryRepository,
            UserHistoryService,
            build_user_partition_keys,
        )
        from node1_gateway.observability import ring_buffer_handler
        from node1_gateway.sqs_audit_consumer import SQSAuditConsumer
        from node2_worker.sqs_task_consumer import (
            _SHARED_LOCAL_DLQ,
            _SHARED_LOCAL_INFLIGHT_TASKS,
            _SHARED_LOCAL_TASK_QUEUE,
        )

        # 1. X-Correlation-ID without incoming header must match between HTTP response, structured logs & queued task
        ring_buffer_handler.clear()
        _SHARED_LOCAL_TASK_QUEUE.clear()
        img_bytes = (self.fixtures_dir / "scan_module_6x10_pass.png").read_bytes()
        resp = self.gateway_client.post(
            "/api/v1/analyze/bulk",
            files=[("files", ("cid_check.png", img_bytes, "image/png"))],
        )
        self.assertEqual(resp.status_code, 202)
        resp_cid = resp.headers.get("X-Correlation-ID")
        self.assertTrue(resp_cid)
        all_logs = ring_buffer_handler.get_recent(limit=50)
        matching_logs = [entry for entry in all_logs if entry.get("event") == "BATCH_INGESTED"]
        self.assertEqual(len(matching_logs), 1)
        self.assertEqual(matching_logs[0].get("correlation_id"), resp_cid)
        if _SHARED_LOCAL_TASK_QUEUE:
            self.assertEqual(_SHARED_LOCAL_TASK_QUEUE[-1].get("correlation_id"), resp_cid)
            _SHARED_LOCAL_TASK_QUEUE.clear()

        # 2. Cold S3 list_user_history pagination across ContinuationToken sorted by LastModified desc
        base_dt = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)
        # Random UUID-style keys where alphabetical order != LastModified order
        fake_items = [
            ("users/usr-p55/reports/zzz_oldest.json", "MOD-1", base_dt + timedelta(minutes=1)),
            ("users/usr-p55/reports/aaa_second_oldest.json", "MOD-2", base_dt + timedelta(minutes=2)),
            ("users/usr-p55/reports/mmm_middle.json", "MOD-3", base_dt + timedelta(minutes=3)),
            ("users/usr-p55/reports/bbb_second_newest.json", "MOD-4", base_dt + timedelta(minutes=4)),
            ("users/usr-p55/reports/000_newest.json", "MOD-5", base_dt + timedelta(minutes=5)),
        ]
        s3_payloads = {
            k: json.dumps({
                "user_id": "usr-p55",
                "module_id": mid,
                "scan_id": mid.lower(),
                "status": "PASS",
                "timestamp": dt.isoformat(),
                "s3_image_key": f"users/usr-p55/scans/{mid.lower()}.png",
            }).encode("utf-8")
            for k, mid, dt in fake_items
        }
        mock_paginated_s3 = unittest.mock.MagicMock()

        def _paginated_list(Bucket, Prefix="", ContinuationToken=None):
            if ContinuationToken is None:
                return {
                    "IsTruncated": True,
                    "NextContinuationToken": "page-2",
                    "Contents": [
                        {"Key": fake_items[0][0], "LastModified": fake_items[0][2]},
                        {"Key": fake_items[1][0], "LastModified": fake_items[1][2]},
                        {"Key": fake_items[2][0], "LastModified": fake_items[2][2]},
                    ],
                }
            return {
                "IsTruncated": False,
                "Contents": [
                    {"Key": fake_items[3][0], "LastModified": fake_items[3][2]},
                    {"Key": fake_items[4][0], "LastModified": fake_items[4][2]},
                ],
            }

        mock_paginated_s3.list_objects_v2.side_effect = _paginated_list
        mock_paginated_s3.get_object.side_effect = lambda Bucket, Key: {"Body": io.BytesIO(s3_payloads[Key])}

        hist_svc = UserHistoryService(
            memory_repo=InMemoryHistoryRepository(),
            bucket_name="test-bucket",
            s3_client_provider=lambda: mock_paginated_s3,
        )
        page2_items, total_count = asyncio.run(hist_svc.list_user_history("usr-p55", limit=2, offset=2))
        self.assertEqual([it["module_id"] for it in page2_items], ["MOD-3", "MOD-2"])
        self.assertEqual(total_count, 5)

        # Sanitizes user_id prefix on S3 reads as well
        asyncio.run(hist_svc.list_user_history("../usr/bad?id"))
        last_prefix = mock_paginated_s3.list_objects_v2.call_args.kwargs["Prefix"]
        self.assertNotIn("..", last_prefix)
        self.assertNotIn("?", last_prefix)

        # Preserves S3 ContentType / extension in /api/v1/user/history/{module_id}/image
        webp_s3 = unittest.mock.MagicMock()
        webp_s3.get_object.return_value = {"Body": io.BytesIO(b"RIFFWEBP"), "ContentType": "image/webp"}
        orig_hist_prov = gateway_module.history_service._s3_client_provider
        try:
            gateway_module.history_service._s3_client_provider = lambda: webp_s3
            reg_img = self.gateway_client.post("/api/auth/register", json={
                "name": "Webp Check", "email": "issue55.webp@luminapv.local", "password": "Password55!1", "role": "operator"
            }).json()
            asyncio.run(gateway_module.history_service.memory_repo.save_record(
                user_id=reg_img["user"]["user_id"],
                module_id="MOD-WEBP-55",
                report={"module_id": "MOD-WEBP-55", "s3_image_key": f"users/{reg_img['user']['user_id']}/scans/halfcut.webp"},
            ))
            img_r = self.gateway_client.get(
                "/api/v1/user/history/MOD-WEBP-55/image",
                headers={"Authorization": f"Bearer {reg_img['access_token']}"},
            )
            self.assertEqual(img_r.status_code, 200)
            self.assertTrue(img_r.headers.get("content-type", "").startswith("image/webp"))
        finally:
            gateway_module.history_service._s3_client_provider = orig_hist_prov

        # 3. scan_id sanitization prevents key traversal / query injection
        img_k, rep_k = build_user_partition_keys("usr-sec", "../../etc/passwd?x=1#y", "panel.png", "MOD-9")
        self.assertTrue(img_k.startswith("users/usr-sec/scans/"))
        self.assertTrue(rep_k.startswith("users/usr-sec/reports/"))
        for segment in (img_k.split("/")[-1], rep_k.split("/")[-1]):
            for forbidden in ("..", "/", "?", "#"):
                self.assertNotIn(forbidden, segment)

        reg = self.gateway_client.post("/api/auth/register", json={
            "name": "Issue55 Sec", "email": "issue55.sec@luminapv.local", "password": "Password55!1", "role": "operator"
        })
        self.assertEqual(reg.status_code, 201)
        tok = reg.json()["access_token"]
        uid = reg.json()["user"]["user_id"]
        sync_resp = self.gateway_client.post(
            "/api/v1/user/history/sync",
            json={"modules": [{"module_id": "MOD-SEC-55", "scan_id": "../../escape?foo=bar#baz", "filename": "ok.png", "status": "PASS"}]},
            headers={"Authorization": f"Bearer {tok}"},
        )
        self.assertEqual(sync_resp.status_code, 200)
        synced_item = sync_resp.json()["items"][0]
        self.assertTrue(synced_item["s3_report_key"].startswith(f"users/{uid}/reports/"))
        self.assertNotIn("..", synced_item["s3_report_key"])
        self.assertNotIn("?", synced_item["s3_report_key"])
        self.assertNotIn("#", synced_item["s3_report_key"])

        # 4. SQSAuditConsumer isolates non-numeric damage_percentage ('N/A') poison pill without blocking batch
        mock_sqs = unittest.mock.MagicMock()
        mock_sqs.receive_message.return_value = {
            "Messages": [
                {
                    "MessageId": "m-poison",
                    "ReceiptHandle": "rh-poison",
                    "Body": json.dumps({"module_id": "MOD-POISON", "status": "FAIL", "damage_percentage": "N/A"}),
                },
                {
                    "MessageId": "m-ok",
                    "ReceiptHandle": "rh-ok",
                    "Body": json.dumps({"module_id": "MOD-OK", "status": "PASS", "damage_percentage": 1.5}),
                },
            ]
        }
        audit = SQSAuditConsumer(
            queue_url="https://sqs.us-east-2.amazonaws.com/123/audit",
            sqs_client_provider=lambda: mock_sqs,
            enabled=True,
        )
        events = asyncio.run(audit.consume_batch())
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0]["damage_percentage"], 0.0)
        self.assertEqual(events[1]["damage_percentage"], 1.5)
        self.assertEqual(mock_sqs.delete_message.call_count, 2)

        # 5. /api/v1/metrics fallback aligns with get_work_queue_metrics inflight & dlq counts
        orig_res = gateway_module.resolver.redis_client
        orig_inflight = dict(_SHARED_LOCAL_INFLIGHT_TASKS)
        orig_dlq = list(_SHARED_LOCAL_DLQ)
        try:
            gateway_module.resolver.redis_client = None
            _SHARED_LOCAL_INFLIGHT_TASKS["scan-fb-55"] = {"scan_id": "scan-fb-55"}
            _SHARED_LOCAL_DLQ.append({"scan_id": "scan-dlq-55"})
            met = self.gateway_client.get("/api/v1/metrics").json()
            wq = asyncio.run(gateway_module.get_work_queue_metrics(None))
            self.assertEqual(met["queues"]["inflight"], wq["inflight_tasks"])
            self.assertEqual(met["queues"]["dlq"], wq["dlq_count"])
            self.assertGreaterEqual(met["queues"]["inflight"], 1)
            self.assertGreaterEqual(met["queues"]["dlq"], 1)
        finally:
            gateway_module.resolver.redis_client = orig_res
            _SHARED_LOCAL_INFLIGHT_TASKS.clear()
            _SHARED_LOCAL_INFLIGHT_TASKS.update(orig_inflight)
            _SHARED_LOCAL_DLQ.clear()
            _SHARED_LOCAL_DLQ.extend(orig_dlq)

    def test_async_reopen_reconciles_redis_batch_history_without_s3_and_al_review_proxy(self):
        """
        Verifies:
        1. Browser-close async flow without S3: worker completes batch in Redis ->
           reopening the site calls GET /api/v1/user/history, /history/{id}, /image
           and receives the completed module; DELETE prevents Redis resurrection.
        2. Active Learning proxy RBAC + queue (with thumb) -> review -> pending->reviewed transition.
        """
        import base64
        import tempfile
        import numpy as np
        from node2_worker.active_learning import ActiveLearningCollector
        from tests.test_e2e_system_consolidation import FakeCoordinatorRedis

        # 1. Async reopen without S3 (Redis-only batch reconciliation into user history)
        reg = self.gateway_client.post(
            "/api/auth/register",
            json={
                "name": "Async Reopen Operator",
                "email": "async.reopen.redis@luminapv.local",
                "password": "StrongPassword!2026",
                "role": "operator",
            },
        )
        self.assertIn(reg.status_code, (200, 201))
        op_tok = reg.json()["access_token"]
        op_uid = reg.json()["user"]["user_id"]
        op_hdr = {"Authorization": f"Bearer {op_tok}"}
        self.gateway_client.cookies.clear()

        fake_redis = FakeCoordinatorRedis()
        jpeg_bytes = b"\xff\xd8\xff\xe0" + b"\x00" * 16
        completed_batch = {
            "batch_id": "batch-reopen-01",
            "user_id": op_uid,
            "status": "COMPLETED",
            "total_modules": 1,
            "completed_modules": 1,
            "failed_modules": 0,
            "created_at": "2026-12-13T17:00:00+00:00",
            "updated_at": "2026-12-13T17:00:05+00:00",
            "results": [
                {
                    "module_id": "MOD-REOPEN-01",
                    "scan_id": "scan-reopen-01",
                    "filename": "reopen_panel.png",
                    "status": "PASS",
                    "rows": 6,
                    "cols": 10,
                    "total_cells": 60,
                    "defective_cells_count": 0,
                    "module_damage_percentage": 0.0,
                    "rectified_image": f"data:image/jpeg;base64,{base64.b64encode(jpeg_bytes).decode('ascii')}",
                    "cells": [],
                }
            ],
        }
        asyncio.run(fake_redis.set("luminapv:batch:batch-reopen-01", json.dumps(completed_batch), ex=86400))
        asyncio.run(fake_redis.sadd(f"luminapv:user:{op_uid}:batches", "batch-reopen-01"))

        orig_s3_prov = gateway_module.history_service._s3_client_provider
        orig_redis_prov = gateway_module.history_service._redis_client_provider
        try:
            # Simulate separate gateway container with empty local RAM and S3 disabled
            gateway_module.history_service._s3_client_provider = lambda: None
            gateway_module.history_service._redis_client_provider = lambda: fake_redis

            hist_resp = self.gateway_client.get("/api/v1/user/history?limit=50", headers=op_hdr)
            self.assertEqual(hist_resp.status_code, 200)
            items = hist_resp.json()["items"]
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["module_id"], "MOD-REOPEN-01")
            self.assertEqual(items[0]["batch_id"], "batch-reopen-01")

            detail_resp = self.gateway_client.get("/api/v1/user/history/MOD-REOPEN-01", headers=op_hdr)
            self.assertEqual(detail_resp.status_code, 200)
            self.assertEqual(detail_resp.json()["scan_id"], "scan-reopen-01")

            img_resp = self.gateway_client.get("/api/v1/user/history/MOD-REOPEN-01/image", headers=op_hdr)
            self.assertEqual(img_resp.status_code, 200)
            self.assertTrue(img_resp.headers.get("content-type", "").startswith("image/jpeg"))

            # Deleting must prevent resurrection on subsequent history reads
            del_resp = self.gateway_client.delete("/api/v1/user/history/MOD-REOPEN-01", headers=op_hdr)
            self.assertEqual(del_resp.status_code, 200)
            hist_after = self.gateway_client.get("/api/v1/user/history?limit=50", headers=op_hdr)
            self.assertEqual(hist_after.status_code, 200)
            self.assertEqual(hist_after.json()["items"], [])
        finally:
            gateway_module.history_service._s3_client_provider = orig_s3_prov
            gateway_module.history_service._redis_client_provider = orig_redis_prov

        # 2. Active Learning proxy end-to-end: RBAC + queue with thumbs + review transition
        adm_login = self.gateway_client.post(
            "/api/auth/login",
            json={"email": "operador@luminapv.local", "password": "LuminaPV@2026"},
        )
        self.assertEqual(adm_login.status_code, 200)
        adm_hdr = {"Authorization": f"Bearer {adm_login.json()['access_token']}"}
        self.gateway_client.cookies.clear()

        with tempfile.TemporaryDirectory() as tmpdir:
            al_col = ActiveLearningCollector(
                base_dir=Path(tmpdir),
                enabled=True,
                min_conf=0.50,
                max_conf=0.75,
                aws_ingestion_enabled=False,
            )
            try:
                crop = np.full((32, 32, 3), 128, dtype=np.uint8)
                enq = al_col.enqueue_if_uncertain(
                    raw_crop=crop,
                    module_id="MOD-AL-E2E",
                    filename="al_e2e.png",
                    row=1,
                    col=2,
                    prob_defeituosa=0.64,
                    predicted_label="boa",
                    model_sha256="deadbeef",
                )
                self.assertTrue(enq)
                al_col.flush(timeout=5.0)

                with (
                    patch.object(gateway_module.resolver, "get_healthy_endpoints", AsyncMock(return_value=[])),
                    patch.object(gateway_module, "_local_active_learning_collector", al_col),
                ):
                    # RBAC: anonymous -> 401, operator -> 403, admin -> 200
                    self.assertEqual(
                        self.gateway_client.get("/api/v1/ai/active-learning/queue").status_code,
                        401,
                    )
                    self.assertEqual(
                        self.gateway_client.get("/api/v1/ai/active-learning/queue", headers=op_hdr).status_code,
                        403,
                    )

                    q_resp = self.gateway_client.get(
                        "/api/v1/ai/active-learning/queue?review_status=pending&include_thumbs=true",
                        headers=adm_hdr,
                    )
                    self.assertEqual(q_resp.status_code, 200)
                    q_body = q_resp.json()
                    self.assertEqual(q_body["pending_count"], 1)
                    self.assertEqual(len(q_body["items"]), 1)
                    sample = q_body["items"][0]
                    self.assertTrue(str(sample.get("thumb_data_uri", "")).startswith("data:image/png;base64,"))

                    rev_resp = self.gateway_client.post(
                        "/api/v1/ai/active-learning/review",
                        json={"sample_id": sample["sample_id"], "human_label": "defeituosa"},
                        headers=adm_hdr,
                    )
                    self.assertEqual(rev_resp.status_code, 200)
                    self.assertEqual(rev_resp.json()["status"], "reviewed")

                    q_after = self.gateway_client.get(
                        "/api/v1/ai/active-learning/queue?review_status=reviewed",
                        headers=adm_hdr,
                    )
                    self.assertEqual(q_after.status_code, 200)
                    self.assertEqual(q_after.json()["pending_count"], 0)
                    self.assertEqual(q_after.json()["reviewed_count"], 1)
                    self.assertEqual(q_after.json()["items"][0]["human_label"], "defeituosa")
            finally:
                al_col.shutdown(timeout=2.0)

    def test_issue_56_redis_url_is_isolated_from_local_redis(self):
        """
        Issue #56: Integration test suite must isolate REDIS_URL by default so
        a developer's local Redis on localhost:6379 is never touched unexpectedly.
        """
        self.assertEqual(os.environ.get("REDIS_URL"), ISOLATED_TEST_REDIS_URL)
        self.assertEqual(auth_module.REDIS_URL, ISOLATED_TEST_REDIS_URL)
        self.assertEqual(gateway_module.REDIS_URL, ISOLATED_TEST_REDIS_URL)
        self.assertEqual(gateway_module.lock_manager.redis_url, ISOLATED_TEST_REDIS_URL)
        self.assertEqual(gateway_module.resolver.redis_url, ISOLATED_TEST_REDIS_URL)
        self.assertEqual(worker_module.REDIS_URL, ISOLATED_TEST_REDIS_URL)
        self.assertEqual(worker_module.registry.redis_url, ISOLATED_TEST_REDIS_URL)
        self.assertEqual(worker_module.task_consumer.redis_url, ISOLATED_TEST_REDIS_URL)

    def test_issue_56_active_learning_review_failover_on_404(self):
        """
        Issue #56: proxy_active_learning_review must fail over to subsequent healthy
        workers when a worker returns 404 (sample stored on another node), return 404
        when no worker holds the sample, and return 502 on internal auth errors.
        """
        adm_login = self.gateway_client.post(
            "/api/auth/login",
            json={"email": "operador@luminapv.local", "password": "LuminaPV@2026"},
        )
        self.assertEqual(adm_login.status_code, 200)
        adm_hdr = {"Authorization": f"Bearer {adm_login.json()['access_token']}"}
        self.gateway_client.cookies.clear()

        called_urls: list[str] = []

        class _FakeResponse:
            def __init__(self, status_code: int, payload: dict):
                self.status_code = status_code
                self._payload = payload

            def json(self):
                return self._payload

        def _make_fake_client(responses_by_host: dict[str, _FakeResponse]):
            class _FakeAsyncClient:
                def __init__(self, *args, **kwargs):
                    pass

                async def __aenter__(self):
                    return self

                async def __aexit__(self, exc_type, exc, tb):
                    return False

                async def post(self, url: str, json=None, headers=None):
                    called_urls.append(url)
                    for host, resp in responses_by_host.items():
                        if url.startswith(host):
                            return resp
                    return _FakeResponse(404, {"detail": "not found"})

            return _FakeAsyncClient

        endpoints = ["http://worker-1.luminapv.local:8001", "http://worker-2.luminapv.local:8001"]

        # 1) Worker-1 returns 404 -> failover to Worker-2 returns 200
        called_urls.clear()
        fake_cls_failover = _make_fake_client(
            {
                endpoints[0]: _FakeResponse(404, {"detail": "Amostra não está no worker-1"}),
                endpoints[1]: _FakeResponse(
                    200,
                    {
                        "status": "reviewed",
                        "item": {
                            "sample_id": "sample-failover-404",
                            "human_label": "defeituosa",
                            "review_status": "reviewed",
                        },
                    },
                ),
            }
        )
        with (
            patch.object(gateway_module.resolver, "get_healthy_endpoints", AsyncMock(return_value=endpoints)),
            patch.object(gateway_module, "_local_active_learning_collector", None),
            patch.object(gateway_module.httpx, "AsyncClient", fake_cls_failover),
        ):
            resp = self.gateway_client.post(
                "/api/v1/ai/active-learning/review",
                json={"sample_id": "sample-failover-404", "human_label": "defeituosa"},
                headers=adm_hdr,
            )
            self.assertEqual(resp.status_code, 200, resp.text)
            self.assertEqual(resp.json()["status"], "reviewed")
            self.assertEqual(resp.json()["item"]["sample_id"], "sample-failover-404")
            self.assertEqual(len(called_urls), 2)
            self.assertTrue(called_urls[0].startswith(endpoints[0]))
            self.assertTrue(called_urls[1].startswith(endpoints[1]))

        # 2) All workers return 404 -> gateway propagates 404
        called_urls.clear()
        fake_cls_all_404 = _make_fake_client(
            {
                endpoints[0]: _FakeResponse(404, {"detail": "missing on worker-1"}),
                endpoints[1]: _FakeResponse(404, {"detail": "missing on worker-2"}),
            }
        )
        with (
            patch.object(gateway_module.resolver, "get_healthy_endpoints", AsyncMock(return_value=endpoints)),
            patch.object(gateway_module, "_local_active_learning_collector", None),
            patch.object(gateway_module.httpx, "AsyncClient", fake_cls_all_404),
        ):
            resp_404 = self.gateway_client.post(
                "/api/v1/ai/active-learning/review",
                json={"sample_id": "sample-missing", "human_label": "boa"},
                headers=adm_hdr,
            )
            self.assertEqual(resp_404.status_code, 404)
            self.assertIn("missing on worker-2", resp_404.json()["detail"])

        # 3) Workers return 403 internal auth error -> gateway returns 502
        called_urls.clear()
        fake_cls_auth_err = _make_fake_client(
            {
                endpoints[0]: _FakeResponse(403, {"detail": "invalid internal token"}),
                endpoints[1]: _FakeResponse(401, {"detail": "missing internal token"}),
            }
        )
        with (
            patch.object(gateway_module.resolver, "get_healthy_endpoints", AsyncMock(return_value=endpoints)),
            patch.object(gateway_module, "_local_active_learning_collector", None),
            patch.object(gateway_module.httpx, "AsyncClient", fake_cls_auth_err),
        ):
            resp_502 = self.gateway_client.post(
                "/api/v1/ai/active-learning/review",
                json={"sample_id": "sample-auth-err", "human_label": "boa"},
                headers=adm_hdr,
            )
            self.assertEqual(resp_502.status_code, 502)


if __name__ == "__main__":
    unittest.main()
