"""
LuminaPV Worker Work-Queue Task Consumer (Node 2 Worker)
========================================================
Implements:
- Competing Consumer pattern for asynchronous module inspection work queues
- AWS SQS Long Polling with transient-error VisibilityTimeout preservation
- Reliable Redis Work Queue (LMOVE to per-node processing list + inflight lease metadata)
- Leader-driven Orphan Task Reaper for automatic zero-loss failover & Dead-Letter Queue (DLQ)
- Atomic Lua script batch state updates with scan_id idempotency
- Distributed cache check (LRU & Redis) before running YOLOv8-cls inference
- S3 annotated image persistence
"""

import asyncio
from datetime import datetime, timezone
import json
import logging
import os
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

# Ensure identical module identity across different sys.path import roots
if __name__ == "node2_worker.sqs_task_consumer" and "sqs_task_consumer" not in sys.modules:
    sys.modules["sqs_task_consumer"] = sys.modules[__name__]
elif __name__ == "sqs_task_consumer" and "node2_worker.sqs_task_consumer" not in sys.modules:
    sys.modules["node2_worker.sqs_task_consumer"] = sys.modules[__name__]

import redis.asyncio as aioredis

from cv_engine import evaluate_module, get_model_sha256, ModuleResult

logger = logging.getLogger("node2_worker.task_consumer")

# -----------------------------------------------------------------------------
# Reliable Queue Keys & Fault-Tolerance Configuration (Issue #31)
# -----------------------------------------------------------------------------
TASK_QUEUE_KEY = "luminapv:queue:tasks"
PROCESSING_QUEUE_PREFIX = "luminapv:queue:processing"
INFLIGHT_KEY_PREFIX = "luminapv:task:inflight"
DLQ_KEY = "luminapv:queue:dlq"
RECOVERED_TASKS_COUNTER_KEY = "luminapv:queue:metrics:recovered_tasks"
HEARTBEAT_KEY_PREFIX = "luminapv:services:vision-worker"

TASK_PROCESSING_TIMEOUT_SECONDS = int(os.getenv("TASK_PROCESSING_TIMEOUT_SECONDS", "60"))
MAX_TASK_RETRIES = int(os.getenv("MAX_TASK_RETRIES", "3"))
REAPER_INTERVAL_SECONDS = float(os.getenv("REAPER_INTERVAL_SECONDS", "4.0"))

# Shared in-memory fallback storage for unit testing or single-process execution
_SHARED_LOCAL_RAW_STORAGE: Dict[str, bytes] = {}
_SHARED_LOCAL_TASK_QUEUE: List[Dict[str, Any]] = []
_SHARED_LOCAL_BATCH_STORE: Dict[str, Dict[str, Any]] = {}
_SHARED_LOCAL_PROCESSING_QUEUES: Dict[str, List[Dict[str, Any]]] = {}
_SHARED_LOCAL_INFLIGHT_TASKS: Dict[str, Dict[str, Any]] = {}
_SHARED_LOCAL_DLQ: List[Dict[str, Any]] = []
_SHARED_LOCAL_QUEUE_METRICS: Dict[str, int] = {"recovered_tasks_count": 0}
_SHARED_LOCK = asyncio.Lock()

# Atomic Lua script for batch tracker updates with scan_id deduplication (Issue #31)
_LUA_UPDATE_BATCH_TRACKER = """
local key = KEYS[1]
local scan_id = ARGV[1]
local is_fail = (ARGV[2] == "1")
local result_json = ARGV[3]
local error_msg = ARGV[4]
local now_iso = ARGV[5]
local ttl = tonumber(ARGV[6]) or 86400

local raw = redis.call("GET", key)
local batch
if raw then
    batch = cjson.decode(raw)
else
    batch = {
        batch_id = string.gsub(key, "^luminapv:batch:", ""),
        total_modules = 1,
        completed_modules = 0,
        failed_modules = 0,
        status = "PROCESSING",
        created_at = now_iso,
        results = {},
        errors = {},
        processed_scan_ids = {}
    }
end

if type(batch.processed_scan_ids) ~= "table" then
    batch.processed_scan_ids = {}
end
if type(batch.results) ~= "table" then
    batch.results = {}
end
if type(batch.errors) ~= "table" then
    batch.errors = {}
end

if scan_id ~= "" and batch.processed_scan_ids[scan_id] ~= nil then
    if not (batch.processed_scan_ids[scan_id] == "failed" and not is_fail) then
        return raw or cjson.encode(batch)
    end
    -- Promote previously failed scan_id after DLQ reprocessing
    batch.failed_modules = math.max(0, (tonumber(batch.failed_modules) or 0) - 1)
end

if scan_id ~= "" then
    batch.processed_scan_ids[scan_id] = is_fail and "failed" or "completed"
end

if is_fail then
    batch.failed_modules = (tonumber(batch.failed_modules) or 0) + 1
    if error_msg ~= "" then
        table.insert(batch.errors, error_msg)
    end
else
    batch.completed_modules = (tonumber(batch.completed_modules) or 0) + 1
    if result_json ~= "" then
        local ok, decoded_res = pcall(cjson.decode, result_json)
        if ok and type(decoded_res) == "table" then
            table.insert(batch.results, decoded_res)
        end
    end
end

batch.updated_at = now_iso
local total = tonumber(batch.total_modules) or 1
local completed = tonumber(batch.completed_modules) or 0
local failed = tonumber(batch.failed_modules) or 0
if (completed + failed) >= total and total > 0 then
    if failed > 0 then
        batch.status = "COMPLETED_WITH_ERRORS"
    else
        batch.status = "COMPLETED"
    end
end

if cjson.empty_array_mt then
    if #batch.results == 0 then
        setmetatable(batch.results, cjson.empty_array_mt)
    end
    if #batch.errors == 0 then
        setmetatable(batch.errors, cjson.empty_array_mt)
    end
end

local encoded = cjson.encode(batch)
redis.call("SET", key, encoded, "EX", ttl)
return encoded
"""


class TransientTaskError(Exception):
    """Represents a temporary I/O, network, timeout or S3/Redis glitch eligible for retry."""


class PermanentTaskError(Exception):
    """Represents a deterministic payload/image error that should not be retried indefinitely."""


def is_transient_error(exc: Exception) -> bool:
    """
    Distinguishes transient infrastructure/network errors (eligible for SQS VisibilityTimeout
    redelivery or Redis retry) from permanent CV/payload failures.
    """
    if isinstance(exc, PermanentTaskError):
        return False
    if isinstance(exc, (TransientTaskError, TimeoutError, asyncio.TimeoutError, ConnectionError)):
        return True
    if isinstance(exc, OSError) and not isinstance(exc, FileNotFoundError):
        return True
    if isinstance(exc, (ValueError, KeyError, json.JSONDecodeError)):
        return False

    # Inspect botocore / AWS ClientError and network exceptions without hard-importing botocore
    exc_name = type(exc).__name__
    if exc_name in {
        "EndpointConnectionError",
        "ConnectTimeoutError",
        "ReadTimeoutError",
        "ConnectionClosedError",
        "IncompleteReadError",
    }:
        return True

    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        meta = response.get("ResponseMetadata") or {}
        http_status = meta.get("HTTPStatusCode")
        err_code = str((response.get("Error") or {}).get("Code") or "")
        if http_status in (429, 500, 502, 503, 504):
            return True
        if err_code in {"SlowDown", "Throttling", "ThrottlingException", "RequestTimeout", "ServiceUnavailable"}:
            return True

    return False


class WorkerTaskConsumer:
    """
    Competing Consumer service that polls inspection task messages from AWS SQS
    or the reliable Redis work queue, coordinates cache verification, executes
    neural optical inspection, atomically updates batch state via Lua, and runs
    the leader-based orphan task reaper.
    """

    def __init__(
        self,
        node_id: str,
        redis_url: str = "redis://state.luminapv.local:6379/0",
        queue_url: Optional[str] = None,
        bucket_name: Optional[str] = None,
        aws_region: str = "us-east-2",
        aws_ingestion_enabled: bool = False,
        replicator: Optional[Any] = None,
        poll_interval: float = 0.5,
        election_manager: Optional[Any] = None,
        service_registry: Optional[Any] = None,
        task_timeout_seconds: int = TASK_PROCESSING_TIMEOUT_SECONDS,
        max_retries: int = MAX_TASK_RETRIES,
        reaper_interval: float = REAPER_INTERVAL_SECONDS,
    ) -> None:
        self.node_id = node_id
        self.redis_url = redis_url
        self.queue_url = queue_url or os.getenv(
            "AWS_SQS_QUEUE_URL",
            "https://sqs.us-east-2.amazonaws.com/058835009582/fila-imagens-paineis-solares"
        )
        self.bucket_name = bucket_name or os.getenv(
            "AWS_S3_BUCKET",
            "dataset-paineis-solares-joaoguilherme-joaovictor-gustavo-2026"
        )
        self.aws_region = aws_region
        self.aws_ingestion_enabled = aws_ingestion_enabled
        self.replicator = replicator
        self.poll_interval = poll_interval
        self.election_manager = election_manager
        self.service_registry = service_registry
        self.task_timeout_seconds = max(1, int(task_timeout_seconds))
        self.max_retries = max(1, int(max_retries))
        self.reaper_interval = max(0.2, float(reaper_interval))

        self.redis_client: Optional[aioredis.Redis] = None
        self._s3_client: Optional[Any] = None
        self._sqs_client: Optional[Any] = None

        self._running: bool = False
        self._task: Optional[asyncio.Task] = None
        self._reaper_task: Optional[asyncio.Task] = None
        self.tasks_processed: int = 0
        self.tasks_failed: int = 0
        self.cache_hits: int = 0
        self.recovered_tasks_count: int = 0
        self._missing_inflight_seen: Dict[str, float] = {}

        self._init_aws_clients()

    @property
    def processing_queue_key(self) -> str:
        return f"{PROCESSING_QUEUE_PREFIX}:{self.node_id}"

    @staticmethod
    def inflight_key(scan_id: str) -> str:
        return f"{INFLIGHT_KEY_PREFIX}:{scan_id}"

    def _init_aws_clients(self) -> None:
        if self.aws_ingestion_enabled:
            try:
                import boto3
                self._s3_client = boto3.client("s3", region_name=self.aws_region)
                self._sqs_client = boto3.client("sqs", region_name=self.aws_region)
                logger.info(f"[{self.node_id}] AWS S3 & SQS clients initialized for worker consumption.")
            except Exception as e:
                logger.warning(f"[{self.node_id}] Failed to initialize AWS clients in worker: {e}")
                self._s3_client = None
                self._sqs_client = None

    async def get_redis(self) -> Optional[aioredis.Redis]:
        if self.redis_client is None:
            try:
                self.redis_client = aioredis.from_url(
                    self.redis_url,
                    decode_responses=False,  # Byte-safe for raw image cache
                    socket_connect_timeout=1.0,
                    socket_timeout=1.0
                )
            except Exception:
                self.redis_client = None
        return self.redis_client

    async def fetch_raw_image(self, s3_image_key: str) -> Optional[bytes]:
        """
        Retrieves raw image binary from AWS S3, Redis buffer cache, or memory fallback.
        Propagates TransientTaskError on temporary S3 outages when fallback stores have no copy.
        """
        transient_s3_error: Optional[Exception] = None

        # 1. Try AWS S3 if enabled
        if self._s3_client is not None and self.bucket_name and s3_image_key:
            try:
                resp = await asyncio.to_thread(
                    self._s3_client.get_object,
                    Bucket=self.bucket_name,
                    Key=s3_image_key
                )
                body = resp.get("Body")
                if body:
                    data = body.read()
                    if data:
                        return data
            except Exception as exc:
                if is_transient_error(exc):
                    transient_s3_error = exc
                logger.debug(f"[{self.node_id}] S3 fetch error for '{s3_image_key}': {exc}")

        # 2. Try Redis raw buffer cache
        client = await self.get_redis()
        if client is not None:
            try:
                cached_bytes = await client.get(f"luminapv:raw:{s3_image_key}")
                if cached_bytes:
                    return cached_bytes
            except Exception:
                pass

        # 3. Fallback to in-memory shared store (unit tests / local fallback)
        async with _SHARED_LOCK:
            mem_bytes = _SHARED_LOCAL_RAW_STORAGE.get(s3_image_key)
            if mem_bytes:
                return mem_bytes

        if transient_s3_error is not None:
            raise TransientTaskError(
                f"Transient S3 error fetching '{s3_image_key}': {transient_s3_error}"
            ) from transient_s3_error

        return None

    async def update_batch_tracker(
        self,
        batch_id: str,
        module_result: Optional[Dict[str, Any]],
        is_failure: bool = False,
        error_msg: Optional[str] = None,
        scan_id: Optional[str] = None,
    ) -> None:
        """
        Atomically updates the batch status in Redis (luminapv:batch:{batch_id}) via Lua script
        with scan_id deduplication/idempotency, and synchronizes with the in-memory fallback.
        """
        now_iso = datetime.now(timezone.utc).isoformat()
        dedup_scan_id = str(
            scan_id
            or (module_result.get("scan_id") if isinstance(module_result, dict) else "")
            or ""
        ).strip()
        result_json_str = json.dumps(module_result) if module_result else ""
        err_str = str(error_msg or "")

        client = await self.get_redis()
        if client is not None:
            batch_key = f"luminapv:batch:{batch_id}"
            try:
                await client.eval(
                    _LUA_UPDATE_BATCH_TRACKER,
                    1,
                    batch_key,
                    dedup_scan_id,
                    "1" if is_failure else "0",
                    result_json_str,
                    err_str,
                    now_iso,
                    "86400",
                )
            except Exception as lua_err:
                logger.debug(f"[{self.node_id}] Redis Lua batch update fallback for '{batch_id}': {lua_err}")
                # Fallback to non-Lua Redis update only if eval is unsupported by a lightweight mock
                try:
                    raw = await client.get(batch_key)
                    if raw:
                        batch_dict = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
                    else:
                        batch_dict = {
                            "batch_id": batch_id,
                            "total_modules": 1,
                            "completed_modules": 0,
                            "failed_modules": 0,
                            "status": "PROCESSING",
                            "created_at": now_iso,
                            "results": [],
                            "errors": [],
                            "processed_scan_ids": {},
                        }
                    processed_ids = batch_dict.setdefault("processed_scan_ids", {})
                    prev_state = processed_ids.get(dedup_scan_id) if dedup_scan_id else None
                    can_promote_from_dlq = (prev_state == "failed" and not is_failure)
                    if not (dedup_scan_id and prev_state is not None and not can_promote_from_dlq):
                        if can_promote_from_dlq:
                            batch_dict["failed_modules"] = max(0, int(batch_dict.get("failed_modules", 0)) - 1)
                        if dedup_scan_id:
                            processed_ids[dedup_scan_id] = "failed" if is_failure else "completed"
                        if is_failure:
                            batch_dict["failed_modules"] = batch_dict.get("failed_modules", 0) + 1
                            if err_str:
                                batch_dict.setdefault("errors", []).append(err_str)
                        else:
                            batch_dict["completed_modules"] = batch_dict.get("completed_modules", 0) + 1
                            if module_result:
                                batch_dict.setdefault("results", []).append(module_result)
                        batch_dict["updated_at"] = now_iso
                        total = int(batch_dict.get("total_modules", 1))
                        completed = int(batch_dict.get("completed_modules", 0))
                        failed = int(batch_dict.get("failed_modules", 0))
                        if (completed + failed) >= total and total > 0:
                            batch_dict["status"] = "COMPLETED_WITH_ERRORS" if failed > 0 else "COMPLETED"
                        await client.set(batch_key, json.dumps(batch_dict), ex=86400)
                except Exception as e:
                    logger.debug(f"[{self.node_id}] Redis batch update fallback error for '{batch_id}': {e}")

        # Update in-memory fallback store atomically with scan_id idempotency & DLQ promotion
        async with _SHARED_LOCK:
            b = _SHARED_LOCAL_BATCH_STORE.setdefault(batch_id, {
                "batch_id": batch_id,
                "total_modules": 1,
                "completed_modules": 0,
                "failed_modules": 0,
                "status": "PROCESSING",
                "created_at": now_iso,
                "results": [],
                "errors": [],
                "processed_scan_ids": {},
            })
            processed_ids = b.setdefault("processed_scan_ids", {})
            prev_state = processed_ids.get(dedup_scan_id) if dedup_scan_id else None
            can_promote_from_dlq = (prev_state == "failed" and not is_failure)
            if dedup_scan_id and prev_state is not None and not can_promote_from_dlq:
                return
            if can_promote_from_dlq:
                b["failed_modules"] = max(0, int(b.get("failed_modules", 0)) - 1)
            if dedup_scan_id:
                processed_ids[dedup_scan_id] = "failed" if is_failure else "completed"

            if is_failure:
                b["failed_modules"] = b.get("failed_modules", 0) + 1
                if err_str:
                    b.setdefault("errors", []).append(err_str)
            else:
                b["completed_modules"] = b.get("completed_modules", 0) + 1
                if module_result:
                    b.setdefault("results", []).append(module_result)

            b["updated_at"] = now_iso
            total = int(b.get("total_modules", 1))
            completed = int(b.get("completed_modules", 0))
            failed = int(b.get("failed_modules", 0))
            if (completed + failed) >= total and total > 0:
                b["status"] = "COMPLETED_WITH_ERRORS" if failed > 0 else "COMPLETED"

    async def _register_inflight_task(self, task: Dict[str, Any], use_redis: bool = True) -> None:
        scan_id = str(task.get("scan_id") or "").strip()
        if not scan_id:
            return
        now_ts = time.time()
        meta = {
            "scan_id": scan_id,
            "batch_id": str(task.get("batch_id") or "batch-unknown"),
            "node_id": self.node_id,
            "attempt": int(task.get("attempt", 1)),
            "started_at": now_ts,
            "started_at_iso": datetime.now(timezone.utc).isoformat(),
            "timeout_at": now_ts + self.task_timeout_seconds,
        }
        async with _SHARED_LOCK:
            _SHARED_LOCAL_INFLIGHT_TASKS[scan_id] = meta

        if use_redis:
            client = await self.get_redis()
            if client is not None:
                try:
                    await client.set(
                        self.inflight_key(scan_id),
                        json.dumps(meta),
                        ex=86400,
                    )
                except Exception as exc:
                    logger.debug(f"[{self.node_id}] Failed to write inflight metadata for '{scan_id}': {exc}")

    async def _ack_processing_task(
        self,
        source: str,
        task: Dict[str, Any],
        raw_redis_payload: Optional[Any] = None,
    ) -> None:
        """
        Removes task from the per-node processing queue and deletes inflight metadata
        ONLY after replication and batch update have been confirmed.
        """
        scan_id = str(task.get("scan_id") or "").strip()

        if source == "redis":
            client = await self.get_redis()
            if client is not None:
                try:
                    if raw_redis_payload is not None:
                        await client.lrem(self.processing_queue_key, 1, raw_redis_payload)
                    if scan_id:
                        await client.delete(self.inflight_key(scan_id))
                except Exception as exc:
                    logger.debug(f"[{self.node_id}] Redis ack error for '{scan_id}': {exc}")

        async with _SHARED_LOCK:
            if scan_id:
                _SHARED_LOCAL_INFLIGHT_TASKS.pop(scan_id, None)
            proc_list = _SHARED_LOCAL_PROCESSING_QUEUES.get(self.node_id)
            if proc_list is not None:
                for idx, item in enumerate(proc_list):
                    if (scan_id and item.get("scan_id") == scan_id) or item == task:
                        proc_list.pop(idx)
                        break

    async def _move_to_dlq(self, task: Dict[str, Any], reason: str, use_redis: bool = True) -> None:
        dlq_entry = {
            **task,
            "dlq_reason": reason,
            "failed_by_node": task.get("failed_by_node") or self.node_id,
            "moved_to_dlq_at": datetime.now(timezone.utc).isoformat(),
        }
        async with _SHARED_LOCK:
            _SHARED_LOCAL_DLQ.append(dlq_entry)

        if use_redis:
            client = await self.get_redis()
            if client is not None:
                try:
                    await client.rpush(DLQ_KEY, json.dumps(dlq_entry))
                except Exception as exc:
                    logger.debug(f"[{self.node_id}] Redis DLQ push error: {exc}")

    async def _requeue_task_for_retry(
        self,
        task: Dict[str, Any],
        source: str,
        raw_redis_payload: Optional[Any],
        reason: str,
    ) -> None:
        next_attempt = int(task.get("attempt", 1)) + 1
        batch_id = str(task.get("batch_id") or "batch-unknown")
        scan_id = str(task.get("scan_id") or "scan-unknown")

        if next_attempt > self.max_retries:
            err = f"Max task retries ({self.max_retries}) exceeded for '{scan_id}': {reason}"
            logger.error(f"[{self.node_id}] Moving task '{scan_id}' to DLQ: {err}")
            await self._move_to_dlq(task, reason=err, use_redis=(source == "redis"))
            await self.update_batch_tracker(
                batch_id,
                None,
                is_failure=True,
                error_msg=err,
                scan_id=scan_id,
            )
            self.tasks_failed += 1
            await self._ack_processing_task(source, task, raw_redis_payload)
            return

        retry_task = {
            **task,
            "attempt": next_attempt,
            "last_error": reason,
            "retried_at": datetime.now(timezone.utc).isoformat(),
        }
        if source == "redis":
            client = await self.get_redis()
            if client is not None:
                try:
                    await client.rpush(TASK_QUEUE_KEY, json.dumps(retry_task))
                except Exception as exc:
                    logger.debug(f"[{self.node_id}] Failed to requeue '{scan_id}' in Redis: {exc}")
        else:
            async with _SHARED_LOCK:
                _SHARED_LOCAL_TASK_QUEUE.append(retry_task)

        await self._ack_processing_task(source, task, raw_redis_payload)
        logger.warning(
            f"[{self.node_id}] Requeued task '{scan_id}' (attempt {next_attempt}/{self.max_retries}) after transient failure: {reason}"
        )

    async def process_task_payload(
        self,
        task: Dict[str, Any],
        receipt_handle: Optional[str] = None,
        source: str = "memory",
        raw_redis_payload: Optional[Any] = None,
    ) -> bool:
        """
        Executes a single inspection task: cache lookup, raw image download,
        YOLOv8-cls inference, replication, atomic batch update, and reliable ack.
        """
        batch_id = str(task.get("batch_id") or "batch-unknown")
        scan_id = str(task.get("scan_id") or "scan-unknown")
        filename = str(task.get("filename") or f"{scan_id}.png")
        s3_image_key = str(task.get("s3_image_key") or f"raw_uploads/{batch_id}/{scan_id}.png")
        content_sha256 = task.get("content_sha256")
        correlation_id = task.get("correlation_id")

        logger.info(
            f"[{self.node_id}] Consuming task: batch={batch_id}, scan={scan_id}, "
            f"attempt={task.get('attempt', 1)}, file='{filename}', corr={correlation_id or 'none'}"
        )

        result_payload: Optional[Dict[str, Any]] = None

        try:
            # 1. Check distributed replica cache by content SHA-256 if available
            if self.replicator is not None and content_sha256:
                try:
                    cached_replica = await self.replicator.get_replica_by_sha256(content_sha256)
                    if cached_replica:
                        logger.info(
                            f"[{self.node_id}] Cache HIT for task '{scan_id}' (sha256={content_sha256[:12]}...)"
                        )
                        self.cache_hits += 1
                        result_payload = dict(cached_replica)
                        result_payload["filename"] = filename
                        result_payload["cache_hit"] = True
                except Exception:
                    pass

            # 2. If Cache Miss, fetch raw image bytes and execute CV inspection
            if result_payload is None:
                image_bytes = await self.fetch_raw_image(s3_image_key)
                if not image_bytes or len(image_bytes) == 0:
                    raise PermanentTaskError(f"Raw image stream not found for key: {s3_image_key}")

                if self.replicator is not None:
                    cached = await self.replicator.get_cached_result(
                        image_bytes,
                        filename=filename,
                        use_yolo=True
                    )
                    if cached is not None:
                        result_payload = json.loads(cached.model_dump_json())
                        self.cache_hits += 1

                if result_payload is None:
                    res = evaluate_module(
                        image_bytes,
                        filename=filename,
                        use_yolo=True,
                        node_id=self.node_id
                    )
                    if self.replicator is not None:
                        res = await self.replicator.replicate_result(res, use_yolo=True)
                    result_payload = json.loads(res.model_dump_json())

                    client = await self.get_redis()
                    if client is not None and res.content_sha256:
                        try:
                            await client.set(
                                f"luminapv:replica:result:{res.content_sha256}",
                                json.dumps(result_payload),
                                ex=86400
                            )
                        except Exception:
                            pass

                # Optionally persist to history service if available in runtime environment
                try:
                    from node1_gateway.history import history_service
                    from node1_gateway.auth import UserRecord
                    user_rec = UserRecord(
                        user_id=task.get("user_id", "anonymous"),
                        email=f"{task.get('user_id', 'anonymous')}@luminapv.local",
                        name="Operator",
                        password_hash="",
                        created_at=datetime.now(timezone.utc).isoformat(),
                        updated_at=datetime.now(timezone.utc).isoformat()
                    ) if task.get("user_id") and task.get("user_id") != "anonymous" else None
                    if history_service is not None:
                        await history_service.persist_module_inspection(
                            module_data=result_payload,
                            image_bytes=image_bytes or b"",
                            filename=filename,
                            content_type="image/png",
                            user=user_rec,
                            scan_id=scan_id
                        )
                except Exception as hist_err:
                    logger.debug(f"History persistence hook fallback: {hist_err}")

                # Optionally persist annotated image to S3 if available
                if self._s3_client is not None and self.bucket_name and result_payload.get("rectified_image"):
                    try:
                        import base64
                        b64_data = result_payload["rectified_image"].split(",")[-1]
                        annotated_bytes = base64.b64decode(b64_data)
                        annotated_key = f"inspections/{batch_id}/{scan_id}_annotated.png"
                        await asyncio.to_thread(
                            self._s3_client.put_object,
                            Bucket=self.bucket_name,
                            Key=annotated_key,
                            Body=annotated_bytes,
                            ContentType="image/png"
                        )
                    except Exception as s3_annot_err:
                        logger.debug(f"Failed to persist annotated image to S3: {s3_annot_err}")

            if isinstance(result_payload, dict):
                result_payload.setdefault("scan_id", scan_id)

            # 3. Update batch tracker atomically with scan_id idempotency
            await self.update_batch_tracker(
                batch_id,
                result_payload,
                is_failure=False,
                scan_id=scan_id,
            )
            self.tasks_processed += 1

            # 4. Acknowledge completion AFTER replication and batch update succeeded
            await self._ack_processing_task(source, task, raw_redis_payload)
            await self._delete_sqs_message(receipt_handle)
            logger.info(
                f"[{self.node_id}] Successfully inspected & acknowledged '{filename}' for batch '{batch_id}'"
            )
            return True

        except Exception as err:
            transient = is_transient_error(err)
            if transient:
                logger.warning(
                    f"[{self.node_id}] Transient error processing '{filename}' (source={source}): {err}"
                )
                if source == "sqs":
                    # Preserve SQS ReceiptHandle so message becomes visible again after VisibilityTimeout
                    return False
                await self._requeue_task_for_retry(task, source, raw_redis_payload, reason=str(err))
                return False

            # Permanent failure (corrupted image, missing raw payload, invalid contract)
            logger.error(f"[{self.node_id}] Permanent processing error for '{filename}': {err}")
            if source in ("redis", "memory"):
                await self._move_to_dlq(task, reason=str(err), use_redis=(source == "redis"))
            await self.update_batch_tracker(
                batch_id,
                None,
                is_failure=True,
                error_msg=str(err),
                scan_id=scan_id,
            )
            self.tasks_failed += 1
            await self._ack_processing_task(source, task, raw_redis_payload)
            await self._delete_sqs_message(receipt_handle)
            return False

    async def _delete_sqs_message(self, receipt_handle: Optional[str]) -> None:
        if self._sqs_client is not None and receipt_handle and self.queue_url:
            try:
                await asyncio.to_thread(
                    self._sqs_client.delete_message,
                    QueueUrl=self.queue_url,
                    ReceiptHandle=receipt_handle
                )
            except Exception as e:
                logger.warning(f"[{self.node_id}] SQS delete_message error: {e}")

    async def _atomic_move_redis_task(self, client: aioredis.Redis) -> Optional[bytes]:
        """Moves one task atomically from TASK_QUEUE_KEY to this worker's processing list."""
        lmove_fn = getattr(client, "lmove", None)
        if callable(lmove_fn):
            try:
                return await lmove_fn(TASK_QUEUE_KEY, self.processing_queue_key, "LEFT", "RIGHT")
            except TypeError:
                pass
        rpoplpush_fn = getattr(client, "rpoplpush", None)
        if callable(rpoplpush_fn):
            return await rpoplpush_fn(TASK_QUEUE_KEY, self.processing_queue_key)
        return None

    async def poll_and_process_one(self) -> bool:
        """
        Attempts to dequeue and process a single task from AWS SQS,
        the reliable Redis work queue (LMOVE -> processing:{node_id}),
        or the shared memory queue.
        Returns True if a task was processed, False if queue was empty.
        """
        # 1. Try polling from AWS SQS (if enabled)
        if self._sqs_client is not None and self.queue_url:
            try:
                resp = await asyncio.to_thread(
                    self._sqs_client.receive_message,
                    QueueUrl=self.queue_url,
                    MaxNumberOfMessages=1,
                    WaitTimeSeconds=1,
                    VisibilityTimeout=self.task_timeout_seconds,
                    AttributeNames=["All"]
                )
                messages = resp.get("Messages", []) if isinstance(resp, dict) else []
                if messages:
                    msg = messages[0]
                    body_raw = msg.get("Body", "{}")
                    task_data = json.loads(body_raw) if isinstance(body_raw, str) else body_raw
                    return await self.process_task_payload(
                        task_data,
                        receipt_handle=msg.get("ReceiptHandle"),
                        source="sqs",
                    )
            except Exception as sqs_err:
                logger.debug(f"[{self.node_id}] SQS receive_message error: {sqs_err}")

        # 2. Try reliable dequeue from Redis task list (LMOVE to processing:{node_id})
        client = await self.get_redis()
        if client is not None:
            try:
                raw_task = await self._atomic_move_redis_task(client)
                if raw_task:
                    task_str = raw_task.decode("utf-8") if isinstance(raw_task, bytes) else raw_task
                    task_data = json.loads(task_str)
                    await self._register_inflight_task(task_data, use_redis=True)
                    return await self.process_task_payload(
                        task_data,
                        source="redis",
                        raw_redis_payload=raw_task,
                    )
            except Exception as redis_err:
                logger.debug(f"[{self.node_id}] Redis reliable dequeue fallback: {redis_err}")

        # 3. Try reliable dequeue from shared in-memory task queue
        task_data: Optional[Dict[str, Any]] = None
        async with _SHARED_LOCK:
            if _SHARED_LOCAL_TASK_QUEUE:
                task_data = _SHARED_LOCAL_TASK_QUEUE.pop(0)
                _SHARED_LOCAL_PROCESSING_QUEUES.setdefault(self.node_id, []).append(task_data)

        if task_data is not None:
            await self._register_inflight_task(task_data, use_redis=False)
            return await self.process_task_payload(task_data, source="memory")

        return False

    async def _is_worker_heartbeat_alive(
        self,
        client: Optional[aioredis.Redis],
        owner_node_id: str,
        active_node_ids: Optional[Set[str]] = None,
    ) -> bool:
        if active_node_ids is not None:
            return owner_node_id in active_node_ids
        if client is not None:
            try:
                exists = await client.exists(f"{HEARTBEAT_KEY_PREFIX}:{owner_node_id}")
                return bool(exists)
            except Exception:
                pass
        return owner_node_id == self.node_id

    async def _reap_single_orphan(
        self,
        task: Dict[str, Any],
        reason: str,
        client: Optional[aioredis.Redis],
    ) -> Tuple[int, int]:
        """
        Requeues an orphaned task (incrementing attempt) or moves it to DLQ if
        MAX_TASK_RETRIES has been exceeded. Returns (requeued_delta, dlq_delta).
        """
        scan_id = str(task.get("scan_id") or "scan-unknown")
        batch_id = str(task.get("batch_id") or "batch-unknown")
        next_attempt = int(task.get("attempt", 1)) + 1

        if next_attempt <= self.max_retries:
            recovered_task = {
                **task,
                "attempt": next_attempt,
                "recovered_from_node": task.get("recovered_from_node") or "unknown",
                "recovered_by_leader": self.node_id,
                "recovered_at": datetime.now(timezone.utc).isoformat(),
                "recovery_reason": reason,
            }
            if client is not None:
                try:
                    await client.rpush(TASK_QUEUE_KEY, json.dumps(recovered_task))
                    await client.incr(RECOVERED_TASKS_COUNTER_KEY)
                except Exception as exc:
                    logger.debug(f"[{self.node_id}] Redis requeue error for orphan '{scan_id}': {exc}")
            else:
                async with _SHARED_LOCK:
                    _SHARED_LOCAL_TASK_QUEUE.append(recovered_task)

            self.recovered_tasks_count += 1
            async with _SHARED_LOCK:
                _SHARED_LOCAL_QUEUE_METRICS["recovered_tasks_count"] += 1

            logger.warning(
                f"[{self.node_id}] LEADER REAPER requeued orphaned task '{scan_id}' "
                f"(batch={batch_id}, attempt={next_attempt}/{self.max_retries}, reason={reason})"
            )
            return 1, 0

        err = (
            f"Task '{scan_id}' exceeded MAX_TASK_RETRIES={self.max_retries} "
            f"after worker failure/timeout ({reason})."
        )
        await self._move_to_dlq(task, reason=err, use_redis=(client is not None))
        await self.update_batch_tracker(
            batch_id,
            None,
            is_failure=True,
            error_msg=err,
            scan_id=scan_id,
        )
        logger.error(f"[{self.node_id}] LEADER REAPER moved task '{scan_id}' to DLQ: {err}")
        return 0, 1

    async def reap_orphaned_tasks(
        self,
        now_ts: Optional[float] = None,
        active_node_ids: Optional[Set[str]] = None,
    ) -> Dict[str, int]:
        """
        Scans processing queues and inflight metadata for tasks owned by dead workers
        (expired heartbeat) or exceeding TASK_PROCESSING_TIMEOUT_SECONDS.
        Requeues up to MAX_TASK_RETRIES or routes to Dead-Letter Queue (DLQ).
        """
        current_ts = now_ts if now_ts is not None else time.time()
        requeued = 0
        moved_to_dlq = 0
        inspected = 0

        client = await self.get_redis()
        if client is not None:
            try:
                proc_keys = await client.keys(f"{PROCESSING_QUEUE_PREFIX}:*")
                for raw_key in proc_keys or []:
                    proc_key = raw_key.decode("utf-8") if isinstance(raw_key, bytes) else str(raw_key)
                    owner_node = proc_key.split(f"{PROCESSING_QUEUE_PREFIX}:", 1)[-1]
                    owner_alive = await self._is_worker_heartbeat_alive(
                        client,
                        owner_node,
                        active_node_ids=active_node_ids,
                    )

                    items = await client.lrange(proc_key, 0, -1)
                    for raw_item in items or []:
                        inspected += 1
                        item_str = raw_item.decode("utf-8") if isinstance(raw_item, bytes) else str(raw_item)
                        try:
                            task = json.loads(item_str)
                        except Exception:
                            await client.lrem(proc_key, 1, raw_item)
                            continue

                        scan_id = str(task.get("scan_id") or "").strip()
                        seen_key = f"{owner_node}:{scan_id or item_str[:32]}"
                        timed_out = False
                        if scan_id:
                            raw_inf = await client.get(self.inflight_key(scan_id))
                            if raw_inf:
                                self._missing_inflight_seen.pop(seen_key, None)
                                try:
                                    inf = json.loads(
                                        raw_inf.decode("utf-8") if isinstance(raw_inf, bytes) else raw_inf
                                    )
                                    timed_out = current_ts >= float(inf.get("timeout_at", 0.0))
                                except Exception:
                                    timed_out = False
                            elif owner_alive:
                                # Guard against missing/expired inflight metadata even when worker restarted fast
                                if seen_key in self._missing_inflight_seen:
                                    timed_out = True
                                else:
                                    self._missing_inflight_seen[seen_key] = current_ts
                        elif owner_alive:
                            if seen_key in self._missing_inflight_seen:
                                timed_out = True
                            else:
                                self._missing_inflight_seen[seen_key] = current_ts

                        if not owner_alive or timed_out:
                            removed = await client.lrem(proc_key, 1, raw_item)
                            if removed:
                                self._missing_inflight_seen.pop(seen_key, None)
                                if scan_id:
                                    await client.delete(self.inflight_key(scan_id))
                                task_with_owner = {**task, "recovered_from_node": owner_node}
                                reason = "heartbeat_expired" if not owner_alive else "processing_timeout"
                                req_d, dlq_d = await self._reap_single_orphan(task_with_owner, reason, client)
                                requeued += req_d
                                moved_to_dlq += dlq_d
                return {"inspected": inspected, "requeued": requeued, "moved_to_dlq": moved_to_dlq}
            except Exception as exc:
                logger.debug(f"[{self.node_id}] Redis reaper fallback to memory: {exc}")

        # In-memory fallback scan
        orphans_to_process: List[Tuple[Dict[str, Any], str]] = []
        async with _SHARED_LOCK:
            for owner_node, proc_list in list(_SHARED_LOCAL_PROCESSING_QUEUES.items()):
                if not proc_list:
                    continue
                if active_node_ids is not None:
                    owner_alive = owner_node in active_node_ids
                else:
                    owner_alive = owner_node == self.node_id

                remaining: List[Dict[str, Any]] = []
                for task in proc_list:
                    inspected += 1
                    scan_id = str(task.get("scan_id") or "").strip()
                    inf = _SHARED_LOCAL_INFLIGHT_TASKS.get(scan_id)
                    timed_out = bool(inf and current_ts >= float(inf.get("timeout_at", 0.0)))
                    if not owner_alive or timed_out:
                        if scan_id:
                            _SHARED_LOCAL_INFLIGHT_TASKS.pop(scan_id, None)
                        reason = "heartbeat_expired" if not owner_alive else "processing_timeout"
                        orphans_to_process.append(({**task, "recovered_from_node": owner_node}, reason))
                    else:
                        remaining.append(task)
                _SHARED_LOCAL_PROCESSING_QUEUES[owner_node] = remaining

        for orphan_task, reason in orphans_to_process:
            req_d, dlq_d = await self._reap_single_orphan(orphan_task, reason, client=None)
            requeued += req_d
            moved_to_dlq += dlq_d

        return {"inspected": inspected, "requeued": requeued, "moved_to_dlq": moved_to_dlq}

    async def get_queue_metrics(self) -> Dict[str, int]:
        """
        Returns live reliable-queue metrics:
        pending_tasks, inflight_tasks, dlq_count, recovered_tasks_count.
        """
        client = await self.get_redis()
        if client is not None:
            try:
                pending = int(await client.llen(TASK_QUEUE_KEY) or 0)
                dlq_count = int(await client.llen(DLQ_KEY) or 0)
                inflight_keys = await client.keys(f"{INFLIGHT_KEY_PREFIX}:*")
                raw_rec = await client.get(RECOVERED_TASKS_COUNTER_KEY)
                recovered = int(raw_rec) if raw_rec else self.recovered_tasks_count
                return {
                    "pending_tasks": pending,
                    "inflight_tasks": len(inflight_keys or []),
                    "dlq_count": dlq_count,
                    "recovered_tasks_count": recovered,
                }
            except Exception:
                pass

        async with _SHARED_LOCK:
            inflight_total = sum(len(v) for v in _SHARED_LOCAL_PROCESSING_QUEUES.values())
            if inflight_total == 0:
                inflight_total = len(_SHARED_LOCAL_INFLIGHT_TASKS)
            return {
                "pending_tasks": len(_SHARED_LOCAL_TASK_QUEUE),
                "inflight_tasks": inflight_total,
                "dlq_count": len(_SHARED_LOCAL_DLQ),
                "recovered_tasks_count": max(
                    self.recovered_tasks_count,
                    _SHARED_LOCAL_QUEUE_METRICS.get("recovered_tasks_count", 0),
                ),
            }

    async def _consumer_loop(self) -> None:
        logger.info(f"[{self.node_id}] Work Queue Task Consumer started.")
        while self._running:
            try:
                did_work = await self.poll_and_process_one()
                if not did_work:
                    await asyncio.sleep(self.poll_interval)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.warning(f"[{self.node_id}] Error in worker task consumer loop: {e}")
                await asyncio.sleep(1.0)

        logger.info(f"[{self.node_id}] Work Queue Task Consumer stopped.")

    async def _reaper_loop(self) -> None:
        logger.info(f"[{self.node_id}] Orphan Task Reaper loop started (interval={self.reaper_interval}s).")
        while self._running:
            try:
                is_leader = (
                    self.election_manager is None
                    or getattr(self.election_manager, "role", "FOLLOWER") == "LEADER"
                )
                if is_leader:
                    active_nodes: Optional[Set[str]] = None
                    client = await self.get_redis()
                    if client is None:
                        # In memory-only mode, treat self as active unless registry specifies otherwise
                        active_nodes = {self.node_id}
                    await self.reap_orphaned_tasks(active_node_ids=active_nodes)
                await asyncio.sleep(self.reaper_interval)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning(f"[{self.node_id}] Error in Orphan Task Reaper loop: {exc}")
                await asyncio.sleep(self.reaper_interval)

    async def recover_own_processing_queue(self) -> int:
        """
        Recovers tasks left in this worker's own processing list after a fast container
        crash/restart before starting the consumer loop.
        """
        recovered = 0
        client = await self.get_redis()
        if client is not None:
            try:
                items = await client.lrange(self.processing_queue_key, 0, -1)
                for raw_item in items or []:
                    item_str = raw_item.decode("utf-8") if isinstance(raw_item, bytes) else str(raw_item)
                    try:
                        task = json.loads(item_str)
                    except Exception:
                        await client.lrem(self.processing_queue_key, 1, raw_item)
                        continue
                    removed = await client.lrem(self.processing_queue_key, 1, raw_item)
                    if removed:
                        scan_id = str(task.get("scan_id") or "").strip()
                        if scan_id:
                            await client.delete(self.inflight_key(scan_id))
                        req_d, _ = await self._reap_single_orphan(
                            {**task, "recovered_from_node": self.node_id},
                            "worker_restart_recovery",
                            client,
                        )
                        recovered += req_d
                return recovered
            except Exception as exc:
                logger.debug(f"[{self.node_id}] Redis self-recovery fallback: {exc}")

        orphans: List[Dict[str, Any]] = []
        async with _SHARED_LOCK:
            proc_list = _SHARED_LOCAL_PROCESSING_QUEUES.pop(self.node_id, [])
            for task in proc_list:
                scan_id = str(task.get("scan_id") or "").strip()
                if scan_id:
                    _SHARED_LOCAL_INFLIGHT_TASKS.pop(scan_id, None)
                orphans.append({**task, "recovered_from_node": self.node_id})

        for task in orphans:
            req_d, _ = await self._reap_single_orphan(task, "worker_restart_recovery", client=None)
            recovered += req_d
        return recovered

    async def start(self) -> None:
        if self._running or (self._task is not None and not self._task.done()):
            return
        await self.recover_own_processing_queue()
        self._running = True
        self._task = asyncio.create_task(self._consumer_loop())
        if self._reaper_task is None or self._reaper_task.done():
            self._reaper_task = asyncio.create_task(self._reaper_loop())

    async def stop(self) -> None:
        self._running = False
        for t in (self._task, self._reaper_task):
            if t and not t.done():
                t.cancel()
                try:
                    await t
                except asyncio.CancelledError:
                    pass
        self._task = None
        self._reaper_task = None

    def get_stats(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "running": self._running,
            "aws_ingestion_enabled": self.aws_ingestion_enabled,
            "tasks_processed": self.tasks_processed,
            "tasks_failed": self.tasks_failed,
            "cache_hits": self.cache_hits,
            "recovered_tasks_count": self.recovered_tasks_count,
            "dlq_count": len(_SHARED_LOCAL_DLQ),
            "task_timeout_seconds": self.task_timeout_seconds,
            "max_task_retries": self.max_retries,
        }
