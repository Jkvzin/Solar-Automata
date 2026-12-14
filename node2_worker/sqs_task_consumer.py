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
import base64
from datetime import datetime, timezone
import json
import logging
import os
import re
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

# Ensure identical module identity across different sys.path import roots
if __name__ == "node2_worker.sqs_task_consumer" and "sqs_task_consumer" not in sys.modules:
    sys.modules["sqs_task_consumer"] = sys.modules[__name__]
elif __name__ == "sqs_task_consumer" and "node2_worker.sqs_task_consumer" not in sys.modules:
    sys.modules["node2_worker.sqs_task_consumer"] = sys.modules[__name__]

import redis.asyncio as aioredis

from cv_engine import evaluate_module, generate_module_id, get_model_sha256, ModuleResult

try:
    from node2_worker.active_learning import active_learning_collector
except ImportError:
    from active_learning import active_learning_collector

try:
    from node2_worker.observability import (
        correlation_context,
        emit_event,
        get_correlation_id,
        metrics_collector,
        new_correlation_id,
    )
except ImportError:
    from observability import (
        correlation_context,
        emit_event,
        get_correlation_id,
        metrics_collector,
        new_correlation_id,
    )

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
MAX_LOCAL_BATCH_STORE_ITEMS = int(os.getenv("MAX_LOCAL_BATCH_STORE_ITEMS", "256"))

# Shared in-memory fallback storage for unit testing or single-process execution
_SHARED_LOCAL_RAW_STORAGE: Dict[str, bytes] = {}
_SHARED_LOCAL_TASK_QUEUE: List[Dict[str, Any]] = []
_SHARED_LOCAL_BATCH_STORE: Dict[str, Dict[str, Any]] = {}
_SHARED_LOCAL_PROCESSING_QUEUES: Dict[str, List[Dict[str, Any]]] = {}
_SHARED_LOCAL_INFLIGHT_TASKS: Dict[str, Dict[str, Any]] = {}
_SHARED_LOCAL_DLQ: List[Dict[str, Any]] = []
_SHARED_LOCAL_QUEUE_METRICS: Dict[str, int] = {"recovered_tasks_count": 0}
_SHARED_LOCK = asyncio.Lock()
_SAFE_S3_SEG_RE = re.compile(r"[^a-zA-Z0-9._-]+")
SSE_S3_ENCRYPTION_PARAMS: Dict[str, str] = {"ServerSideEncryption": "AES256"}

_LUA_UPDATE_BATCH_TRACKER = """
local key = KEYS[1]
local scan_id = ARGV[1]
local is_fail = (ARGV[2] == "1")
local result_json = ARGV[3]
local error_msg = ARGV[4]
local now_iso = ARGV[5]
local uid = ARGV[6]
local ttl = tonumber(ARGV[7]) or 86400

local raw = redis.call("GET", key)
local batch
if raw then
    batch = cjson.decode(raw)
else
    batch = {
        batch_id = string.gsub(key, "^luminapv:batch:", ""),
        user_id = (uid ~= "" and uid) or "anonymous",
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

if uid ~= "" and uid ~= "anonymous" then
    batch.user_id = uid
elseif not batch.user_id or batch.user_id == "" then
    batch.user_id = "anonymous"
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
    local prev_state = batch.processed_scan_ids[scan_id]
    if prev_state == "failed" and is_fail == false then
        -- Promote failed DLQ task upon successful reprocess
        batch.processed_scan_ids[scan_id] = "completed"
        batch.failed_modules = math.max(0, (tonumber(batch.failed_modules) or 0) - 1)
        batch.completed_modules = (tonumber(batch.completed_modules) or 0) + 1
        if result_json ~= "" then
            local ok, decoded_res = pcall(cjson.decode, result_json)
            if ok and type(decoded_res) == "table" then
                table.insert(batch.results, decoded_res)
            end
        end
    elseif is_fail == false and result_json ~= "" then
        local ok, decoded_res = pcall(cjson.decode, result_json)
        if ok and type(decoded_res) == "table" then
            for idx, prev in ipairs(batch.results) do
                if type(prev) == "table" and prev.scan_id == scan_id then
                    batch.results[idx] = decoded_res
                    break
                end
            end
        end
    end
else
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
end

batch.updated_at = now_iso
local total = tonumber(batch.total_modules) or 1
local completed = tonumber(batch.completed_modules) or 0
local failed = tonumber(batch.failed_modules) or 0
if (completed + failed) >= total and total > 0 then
    batch.status = (failed > 0) and "COMPLETED_WITH_ERRORS" or "COMPLETED"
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


def _safe_s3_segment(value: Optional[str], fallback: str = "item") -> str:
    cleaned = _SAFE_S3_SEG_RE.sub("_", str(value or "").strip()).strip("._")
    return cleaned or fallback


def _read_s3_object_bytes(s3_client: Any, bucket: str, key: str) -> Optional[bytes]:
    resp = s3_client.get_object(Bucket=bucket, Key=key)
    body = resp.get("Body") if isinstance(resp, dict) else None
    if body is None:
        return None
    try:
        return body.read()
    finally:
        close_fn = getattr(body, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass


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
        poll_interval: float = 0.15,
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
        self.active_learning_collector = active_learning_collector
        self.recovered_tasks_count: int = 0
        self._missing_inflight_seen: Dict[str, float] = {}

        self._init_aws_clients()
        self.active_learning_collector.set_s3_client(
            self._s3_client if self.aws_ingestion_enabled else None,
            bucket_name=self.bucket_name,
            aws_enabled=self.aws_ingestion_enabled,
        )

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
                data = await asyncio.to_thread(
                    _read_s3_object_bytes,
                    self._s3_client,
                    self.bucket_name,
                    s3_image_key,
                )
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

    @staticmethod
    def _compute_batch_summary(results: List[Dict[str, Any]]) -> Dict[str, Any]:
        total_m = len(results)
        defective_count = sum(1 for m in results if isinstance(m, dict) and m.get("status") == "FAIL")
        batch_failure_pct = round((defective_count / float(total_m)) * 100.0, 1) if total_m > 0 else 0.0
        total_damage = sum(float(m.get("module_damage_percentage", 0.0)) for m in results if isinstance(m, dict))
        avg_damage = round(total_damage / float(total_m), 1) if total_m > 0 else 0.0
        return {
            "total_modules": total_m,
            "defective_modules_count": defective_count,
            "batch_failure_percentage": batch_failure_pct,
            "average_cell_degradation_percentage": avg_damage,
        }

    async def update_batch_tracker(
        self,
        batch_id: str,
        module_result: Optional[Dict[str, Any]],
        is_failure: bool = False,
        error_msg: Optional[str] = None,
        user_id: Optional[str] = None,
        scan_id: Optional[str] = None,
    ) -> None:
        """
        Atomically updates the batch status in Redis (luminapv:batch:{batch_id}) via Lua script
        with scan_id deduplication/DLQ promotion, and synchronizes with in-memory fallback and
        S3 per-user persisted batch store.
        """
        now_iso = datetime.now(timezone.utc).isoformat()
        dedup_scan_id = str(
            scan_id
            or (module_result.get("scan_id") if isinstance(module_result, dict) else "")
            or ""
        ).strip()
        result_json_str = json.dumps(module_result) if module_result else ""
        err_str = str(error_msg or "")
        effective_uid = user_id
        merged_batch: Optional[Dict[str, Any]] = None

        def _apply_update(b: Dict[str, Any]) -> None:
            if effective_uid and effective_uid != "anonymous":
                b["user_id"] = effective_uid
            elif not b.get("user_id"):
                b["user_id"] = "anonymous"

            processed_map = b.setdefault("processed_scan_ids", {})
            results_list = b.setdefault("results", [])
            prev_state = processed_map.get(dedup_scan_id) if dedup_scan_id else None
            can_promote_from_dlq = (prev_state == "failed" and not is_failure)

            if dedup_scan_id and prev_state is not None and not can_promote_from_dlq:
                if not is_failure and isinstance(module_result, dict):
                    for idx, prev in enumerate(results_list):
                        if isinstance(prev, dict) and prev.get("scan_id") == dedup_scan_id:
                            results_list[idx] = module_result
                            break
                return

            if can_promote_from_dlq:
                b["failed_modules"] = max(0, int(b.get("failed_modules", 0)) - 1)
            if dedup_scan_id:
                processed_map[dedup_scan_id] = "failed" if is_failure else "completed"

            if is_failure:
                b["failed_modules"] = b.get("failed_modules", 0) + 1
                if err_str:
                    b.setdefault("errors", []).append(err_str)
            else:
                replaced = False
                if dedup_scan_id:
                    for idx, prev in enumerate(results_list):
                        if isinstance(prev, dict) and prev.get("scan_id") == dedup_scan_id:
                            results_list[idx] = module_result
                            replaced = True
                            break
                if not replaced:
                    b["completed_modules"] = b.get("completed_modules", 0) + 1
                    if module_result:
                        results_list.append(module_result)

            b["updated_at"] = now_iso
            total = int(b.get("total_modules", 1))
            completed = int(b.get("completed_modules", 0))
            failed = int(b.get("failed_modules", 0))
            if (completed + failed) >= total and total > 0:
                b["status"] = "COMPLETED_WITH_ERRORS" if failed > 0 else "COMPLETED"

        client = await self.get_redis()
        if client is not None:
            batch_key = f"luminapv:batch:{batch_id}"
            try:
                lua_done = False
                if hasattr(client, "eval"):
                    try:
                        lua_res = await client.eval(
                            _LUA_UPDATE_BATCH_TRACKER,
                            1,
                            batch_key,
                            dedup_scan_id,
                            "1" if is_failure else "0",
                            result_json_str,
                            err_str,
                            now_iso,
                            effective_uid or "",
                            "86400",
                        )
                        if isinstance(lua_res, (bytes, bytearray, str)):
                            raw_str = lua_res.decode("utf-8") if isinstance(lua_res, (bytes, bytearray)) else lua_res
                            if raw_str.strip().startswith("{"):
                                merged_batch = json.loads(raw_str)
                                lua_done = True
                    except Exception as lua_err:
                        logger.debug(f"[{self.node_id}] Redis Lua batch update fallback for '{batch_id}': {lua_err}")
                        lua_done = False

                if not lua_done:
                    raw = await client.get(batch_key)
                    if raw:
                        batch_dict = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
                    else:
                        batch_dict = {
                            "batch_id": batch_id,
                            "user_id": effective_uid or "anonymous",
                            "total_modules": 1,
                            "completed_modules": 0,
                            "failed_modules": 0,
                            "status": "PROCESSING",
                            "created_at": now_iso,
                            "results": [],
                            "errors": [],
                            "processed_scan_ids": {},
                        }
                    _apply_update(batch_dict)
                    await client.set(batch_key, json.dumps(batch_dict), ex=86400)
                    merged_batch = batch_dict
            except Exception as e:
                logger.debug(f"[{self.node_id}] Redis batch update fallback for '{batch_id}': {e}")

        # Update in-memory fallback store only when Redis failed OR batch_id was pre-seeded locally (avoids unbounded RAM leak)
        if merged_batch is None or batch_id in _SHARED_LOCAL_BATCH_STORE:
            async with _SHARED_LOCK:
                if batch_id not in _SHARED_LOCAL_BATCH_STORE and len(_SHARED_LOCAL_BATCH_STORE) >= max(1, MAX_LOCAL_BATCH_STORE_ITEMS):
                    overflow = len(_SHARED_LOCAL_BATCH_STORE) - max(1, MAX_LOCAL_BATCH_STORE_ITEMS) + 1
                    for old_bid in list(_SHARED_LOCAL_BATCH_STORE.keys())[:overflow]:
                        _SHARED_LOCAL_BATCH_STORE.pop(old_bid, None)
                b = _SHARED_LOCAL_BATCH_STORE.setdefault(batch_id, {
                    "batch_id": batch_id,
                    "user_id": effective_uid or "anonymous",
                    "total_modules": 1,
                    "completed_modules": 0,
                    "failed_modules": 0,
                    "status": "PROCESSING",
                    "created_at": now_iso,
                    "results": [],
                    "errors": [],
                    "processed_scan_ids": {},
                })
                _apply_update(b)
                if merged_batch is None:
                    merged_batch = json.loads(json.dumps(b))

        resolved_uid = (merged_batch or {}).get("user_id") or effective_uid
        is_terminal_batch = (merged_batch or {}).get("status") in ("COMPLETED", "COMPLETED_WITH_ERRORS")
        if is_terminal_batch:
            metrics_collector.record_batch_completed()
        if resolved_uid and resolved_uid != "anonymous" and merged_batch is not None:
            safe_uid = _safe_s3_segment(resolved_uid, "anonymous")
            safe_bid = _safe_s3_segment(batch_id, "batch")
            s3_batch_key = f"users/{safe_uid}/batches/{safe_bid}.json"
            mods = list(merged_batch.get("results") or merged_batch.get("modules") or [])
            persisted_record = {
                "batch_id": batch_id,
                "user_id": resolved_uid,
                "status": merged_batch.get("status", "PROCESSING"),
                "total_modules": int(merged_batch.get("total_modules", len(mods))),
                "completed_modules": int(merged_batch.get("completed_modules", 0)),
                "failed_modules": int(merged_batch.get("failed_modules", 0)),
                "created_at": merged_batch.get("created_at") or now_iso,
                "updated_at": merged_batch.get("updated_at") or now_iso,
                "s3_batch_key": s3_batch_key,
                "batch_summary": merged_batch.get("batch_summary") or self._compute_batch_summary(mods),
                "modules": mods,
                "results": mods,
            }
            if self._s3_client is not None and self.bucket_name:
                # Only persist terminal snapshots to S3 so concurrent workers cannot overwrite COMPLETED with PROCESSING
                if is_terminal_batch:
                    try:
                        await asyncio.to_thread(
                            self._s3_client.put_object,
                            Bucket=self.bucket_name,
                            Key=s3_batch_key,
                            Body=json.dumps(persisted_record, indent=2).encode("utf-8"),
                            ContentType="application/json",
                            **SSE_S3_ENCRYPTION_PARAMS,
                        )
                    except Exception as s3_b_err:
                        logger.debug(f"[{self.node_id}] Direct S3 batch persist fallback for '{batch_id}': {s3_b_err}")
                try:
                    from node1_gateway.history import history_service
                    if history_service is not None:
                        await history_service.memory_repo.save_batch(resolved_uid, persisted_record)
                except Exception:
                    pass
            else:
                try:
                    from node1_gateway.history import history_service
                    if history_service is not None:
                        if is_terminal_batch:
                            await history_service.save_user_batch(resolved_uid, persisted_record)
                        else:
                            await history_service.memory_repo.save_batch(resolved_uid, persisted_record)
                except Exception:
                    pass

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

    async def _move_to_dlq(self, task: Dict[str, Any], reason: str, use_redis: bool = True) -> bool:
        dlq_entry = {
            **task,
            "dlq_reason": reason,
            "failed_by_node": task.get("failed_by_node") or self.node_id,
            "moved_to_dlq_at": datetime.now(timezone.utc).isoformat(),
        }
        if use_redis:
            client = await self.get_redis()
            if client is None:
                logger.warning(f"[{self.node_id}] Redis unavailable while moving '{task.get('scan_id')}' to DLQ.")
                return False
            try:
                await client.rpush(DLQ_KEY, json.dumps(dlq_entry))
                return True
            except Exception as exc:
                logger.warning(f"[{self.node_id}] Redis DLQ push error: {exc}")
                return False

        async with _SHARED_LOCK:
            _SHARED_LOCAL_DLQ.append(dlq_entry)
        return True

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
        task_uid = task.get("user_id")

        if next_attempt > self.max_retries:
            err = f"Max task retries ({self.max_retries}) exceeded for '{scan_id}': {reason}"
            logger.error(f"[{self.node_id}] Moving task '{scan_id}' to DLQ: {err}")
            dlq_ok = await self._move_to_dlq(task, reason=err, use_redis=(source == "redis"))
            if source == "redis" and not dlq_ok:
                logger.error(
                    f"[{self.node_id}] Failed to push '{scan_id}' to Redis DLQ; preserving task in {self.processing_queue_key}."
                )
                return
            await self.update_batch_tracker(
                batch_id,
                None,
                is_failure=True,
                error_msg=err,
                user_id=task_uid,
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
            if client is None:
                logger.error(
                    f"[{self.node_id}] Redis unavailable during retry of '{scan_id}'; preserving task in {self.processing_queue_key}."
                )
                return
            try:
                await client.rpush(TASK_QUEUE_KEY, json.dumps(retry_task))
            except Exception as exc:
                logger.error(
                    f"[{self.node_id}] Failed to requeue '{scan_id}' in Redis ({exc}); preserving task in {self.processing_queue_key}."
                )
                return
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
        raw_filename = str(task.get("filename") or f"{scan_id}.png")
        filename = _safe_s3_segment(os.path.basename(raw_filename.replace("\\", "/")), f"{scan_id}.png")
        s3_image_key = str(task.get("s3_image_key") or f"raw_uploads/{batch_id}/{scan_id}.png")
        content_sha256 = task.get("content_sha256")
        task_uid = task.get("user_id")
        is_authenticated = bool(task_uid and task_uid != "anonymous")
        cid = str(task.get("correlation_id") or get_correlation_id() or new_correlation_id())
        t0 = time.perf_counter()

        with correlation_context(
            correlation_id=cid,
            batch_id=batch_id,
            user_id=task_uid,
            service="node2_worker",
        ):
            emit_event(
                logger,
                "INFO",
                "TASK_STARTED",
                f"[{self.node_id}] Consuming task: batch={batch_id}, scan={scan_id}, attempt={task.get('attempt', 1)}, file='{filename}'",
                batch_id=batch_id,
                user_id=task_uid,
                correlation_id=cid,
                service="node2_worker",
                node_id=self.node_id,
            )

            image_bytes: Optional[bytes] = None
            result_payload: Optional[Dict[str, Any]] = None

            try:
                # 1. Check distributed replica cache by content SHA-256 if available (YOLO mode)
                if self.replicator is not None and content_sha256:
                    try:
                        try:
                            cached_replica = await self.replicator.get_replica_by_sha256(
                                content_sha256, use_yolo=True
                            )
                        except TypeError:
                            cached_replica = await self.replicator.get_replica_by_sha256(content_sha256)
                        if cached_replica:
                            self.cache_hits += 1
                            metrics_collector.record_cache_hit()
                            result_payload = dict(cached_replica)
                            result_payload["filename"] = filename
                            result_payload["module_id"] = generate_module_id(filename)
                            result_payload["cache_hit"] = True
                            emit_event(
                                logger,
                                "INFO",
                                "MODULE_CACHE_HIT",
                                f"[{self.node_id}] Cache HIT for task '{scan_id}' (sha256={content_sha256[:12]}...)",
                                batch_id=batch_id,
                                module_id=result_payload.get("module_id"),
                                user_id=task_uid,
                                correlation_id=cid,
                                service="node2_worker",
                                node_id=self.node_id,
                            )
                    except Exception:
                        pass

                # 2. If Cache Miss, fetch raw image bytes and execute CV inspection
                if result_payload is None:
                    image_bytes = await self.fetch_raw_image(s3_image_key)
                    if not image_bytes or len(image_bytes) == 0:
                        raise PermanentTaskError(f"Raw image stream not found for key: {s3_image_key}")

                    # Check cache with raw bytes (validating model SHA-256 consistency)
                    if self.replicator is not None:
                        cached = await self.replicator.get_cached_result(
                            image_bytes,
                            filename=filename,
                            use_yolo=True
                        )
                        if cached is not None:
                            result_payload = json.loads(cached.model_dump_json())
                            result_payload["cache_hit"] = True
                            self.cache_hits += 1
                            metrics_collector.record_cache_hit()

                    if result_payload is None:
                        # Offload CPU-bound OpenCV/YOLOv8 inference to a worker thread so heartbeats & leader leases stay responsive
                        res = await asyncio.to_thread(
                            evaluate_module,
                            image_bytes,
                            filename=filename,
                            use_yolo=True,
                            node_id=self.node_id,
                        )
                        if self.replicator is not None:
                            res = await self.replicator.replicate_result(res, use_yolo=True)
                        result_payload = json.loads(res.model_dump_json())

                        # Persist secondary index in Redis: luminapv:replica:result:<content_sha256>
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

                # Stamp scan_id, batch_id & correlation_id before S3 persistence (runs on BOTH cache miss and cache hit)
                if isinstance(result_payload, dict):
                    result_payload["scan_id"] = scan_id
                    result_payload["batch_id"] = batch_id
                    result_payload["user_id"] = task_uid or "anonymous"
                    result_payload["correlation_id"] = cid

                user_raw_already_in_s3 = bool(task.get("user_raw_uploaded_in_s3"))

                # Only fetch raw bytes on cache hit if gateway did not already upload users/{uid}/scans/... to S3
                if is_authenticated and image_bytes is None and not user_raw_already_in_s3:
                    image_bytes = await self.fetch_raw_image(s3_image_key)

                # Run S3 uploads (annotated image, user annotated image, raw scan if missing, user report JSON) concurrently
                s3_upload_coros = []
                if self._s3_client is not None and self.bucket_name and isinstance(result_payload, dict):
                    async def _safe_s3_put(key: str, body: bytes, content_type: str, label: str) -> None:
                        try:
                            await asyncio.to_thread(
                                self._s3_client.put_object,
                                Bucket=self.bucket_name,
                                Key=key,
                                Body=body,
                                ContentType=content_type,
                                **SSE_S3_ENCRYPTION_PARAMS,
                            )
                        except Exception as s3_err:
                            logger.debug(f"[{self.node_id}] S3 write fallback ({label} -> '{key}'): {s3_err}")

                    if result_payload.get("rectified_image"):
                        try:
                            rect_uri = str(result_payload["rectified_image"])
                            b64_data = rect_uri.split(",")[-1]
                            annotated_bytes = base64.b64decode(b64_data)
                            is_png = (
                                rect_uri.lower().startswith("data:image/png")
                                or annotated_bytes.startswith(b"\x89PNG")
                            )
                            annot_ext = "png" if is_png else "jpg"
                            annot_mime = "image/png" if is_png else "image/jpeg"
                            annotated_key = f"inspections/{batch_id}/{scan_id}_annotated.{annot_ext}"
                            s3_upload_coros.append(
                                _safe_s3_put(annotated_key, annotated_bytes, annot_mime, "batch_annotated")
                            )
                            if is_authenticated:
                                safe_uid = _safe_s3_segment(task_uid, "anonymous")
                                user_annot_key = f"users/{safe_uid}/scans/{scan_id}_annotated.{annot_ext}"
                                result_payload["s3_annotated_key"] = user_annot_key
                                s3_upload_coros.append(
                                    _safe_s3_put(user_annot_key, annotated_bytes, annot_mime, "user_annotated")
                                )
                        except Exception as b64_err:
                            logger.debug(f"Failed to decode rectified_image for S3 upload: {b64_err}")

                    if is_authenticated:
                        safe_uid = _safe_s3_segment(task_uid, "anonymous")
                        mod_id = str(result_payload.get("module_id") or f"MOD-2026-{scan_id[:6].upper()}")
                        safe_mod_id = _safe_s3_segment(mod_id, "MOD")
                        user_img_key = str(task.get("user_image_key") or f"users/{safe_uid}/scans/{scan_id}_{filename}")
                        user_rep_key = f"users/{safe_uid}/reports/{scan_id}_{safe_mod_id}.json"
                        result_payload["s3_image_key"] = user_img_key
                        result_payload["s3_report_key"] = user_rep_key
                        result_payload["persisted_in_s3"] = True
                        result_payload["storage_scope"] = "s3"

                        # Avoid duplicating raw upload when Gateway already wrote user_image_key to S3
                        if image_bytes and not user_raw_already_in_s3:
                            s3_upload_coros.append(
                                _safe_s3_put(user_img_key, image_bytes, "image/png", "user_raw")
                            )
                        report_bytes = json.dumps(result_payload, indent=2).encode("utf-8")
                        s3_upload_coros.append(
                            _safe_s3_put(user_rep_key, report_bytes, "application/json", "user_report")
                        )

                    if s3_upload_coros:
                        await asyncio.gather(*s3_upload_coros)

                    if is_authenticated:
                        try:
                            from node1_gateway.history import history_service
                            if history_service is not None:
                                await history_service.memory_repo.save_record(
                                    user_id=str(task_uid),
                                    module_id=mod_id,
                                    report=result_payload,
                                    image_bytes=image_bytes,
                                    content_type="image/png",
                                )
                        except Exception:
                            pass
                elif isinstance(result_payload, dict):
                    try:
                        from node1_gateway.history import history_service
                        from node1_gateway.auth import UserRecord
                        user_rec = UserRecord(
                            user_id=str(task_uid or "anonymous"),
                            email=f"{task_uid or 'anonymous'}@luminapv.local",
                            name="Operator",
                            password_hash="",
                            created_at=datetime.now(timezone.utc).isoformat(),
                            updated_at=datetime.now(timezone.utc).isoformat()
                        ) if is_authenticated else None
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

                # 3. Update batch tracker atomically with scan_id idempotency & user batch persistence
                await self.update_batch_tracker(
                    batch_id, result_payload, is_failure=False, user_id=task_uid, scan_id=scan_id
                )
                self.tasks_processed += 1
                await metrics_collector.publish_worker_metrics(await self.get_redis(), self.node_id)

                # 4. Acknowledge completion AFTER replication and batch update succeeded
                await self._ack_processing_task(source, task, raw_redis_payload)
                await self._delete_sqs_message(receipt_handle)
                emit_event(
                    logger,
                    "INFO",
                    "TASK_COMPLETED",
                    f"[{self.node_id}] Successfully inspected & acknowledged '{filename}' for batch '{batch_id}'",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    batch_id=batch_id,
                    module_id=result_payload.get("module_id") if isinstance(result_payload, dict) else None,
                    user_id=task_uid,
                    correlation_id=cid,
                    service="node2_worker",
                    node_id=self.node_id,
                )
                return True

            except Exception as err:
                transient = is_transient_error(err)
                if transient:
                    emit_event(
                        logger,
                        "WARN",
                        "TASK_TRANSIENT_ERROR",
                        f"[{self.node_id}] Transient error processing '{filename}' (source={source}): {err}",
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        batch_id=batch_id,
                        user_id=task_uid,
                        correlation_id=cid,
                        service="node2_worker",
                        node_id=self.node_id,
                    )
                    if source == "sqs":
                        # Preserve SQS ReceiptHandle so message becomes visible again after VisibilityTimeout
                        return False
                    await self._requeue_task_for_retry(task, source, raw_redis_payload, reason=str(err))
                    return False

                # Permanent failure (corrupted image, missing raw payload, invalid contract)
                emit_event(
                    logger,
                    "ERROR",
                    "TASK_FAILED",
                    f"[{self.node_id}] Permanent processing error for '{filename}': {err}",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    batch_id=batch_id,
                    user_id=task_uid,
                    correlation_id=cid,
                    service="node2_worker",
                    node_id=self.node_id,
                )
                metrics_collector.record_module_inference(
                    total_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    failed=True,
                )
                await metrics_collector.publish_worker_metrics(await self.get_redis(), self.node_id)
                if source in ("redis", "memory"):
                    await self._move_to_dlq(task, reason=str(err), use_redis=(source == "redis"))
                await self.update_batch_tracker(
                    batch_id,
                    None,
                    is_failure=True,
                    error_msg=str(err),
                    user_id=task_uid,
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
        if hasattr(client, "sadd"):
            try:
                await client.sadd("luminapv:queue:processing:workers", self.node_id)
            except Exception:
                pass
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
                    # Skip non-task audit events if an audit event ever shares the SQS queue
                    if (
                        isinstance(task_data, dict)
                        and task_data.get("event_type") == "MODULE_INSPECTED"
                        and task_data.get("task_type") != "INSPECT_MODULE"
                    ):
                        await self._delete_sqs_message(msg.get("ReceiptHandle"))
                        return False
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
                except Exception as exc:
                    logger.warning(
                        f"[{self.node_id}] Redis requeue error for orphan '{scan_id}' ({exc}); preserving task in processing queue."
                    )
                    return 0, 0
                try:
                    await client.incr(RECOVERED_TASKS_COUNTER_KEY)
                except Exception as incr_exc:
                    logger.debug(f"[{self.node_id}] Failed to increment recovered counter: {incr_exc}")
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
        dlq_ok = await self._move_to_dlq(task, reason=err, use_redis=(client is not None))
        if client is not None and not dlq_ok:
            logger.warning(
                f"[{self.node_id}] Redis DLQ push error for orphan '{scan_id}'; preserving task in processing queue."
            )
            return 0, 0
        await self.update_batch_tracker(
            batch_id,
            None,
            is_failure=True,
            error_msg=err,
            user_id=task.get("user_id"),
            scan_id=scan_id,
        )
        self.tasks_failed += 1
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
                    # Skip the workers registry SET key (shares prefix luminapv:queue:processing:)
                    if proc_key == f"{PROCESSING_QUEUE_PREFIX}:workers":
                        continue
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
                            # Clear the stale inflight key BEFORE rpush so we never delete a newly-claimed worker's fresh inflight lease.
                            if scan_id:
                                try:
                                    await client.delete(self.inflight_key(scan_id))
                                except Exception:
                                    pass
                            task_with_owner = {**task, "recovered_from_node": owner_node}
                            reason = "heartbeat_expired" if not owner_alive else "processing_timeout"
                            req_d, dlq_d = await self._reap_single_orphan(task_with_owner, reason, client)
                            if (req_d + dlq_d) > 0:
                                await client.lrem(proc_key, 1, raw_item)
                                self._missing_inflight_seen.pop(seen_key, None)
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
                    scan_id = str(task.get("scan_id") or "").strip()
                    if scan_id:
                        try:
                            await client.delete(self.inflight_key(scan_id))
                        except Exception:
                            pass
                    req_d, dlq_d = await self._reap_single_orphan(
                        {**task, "recovered_from_node": self.node_id},
                        "worker_restart_recovery",
                        client,
                    )
                    if (req_d + dlq_d) > 0:
                        await client.lrem(self.processing_queue_key, 1, raw_item)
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
        client = await self.get_redis()
        if client is not None and hasattr(client, "sadd"):
            try:
                await client.sadd("luminapv:queue:processing:workers", self.node_id)
            except Exception:
                pass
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
        client = self.redis_client
        self.redis_client = None
        if client is not None:
            try:
                if hasattr(client, "aclose"):
                    await client.aclose()
                elif hasattr(client, "close"):
                    await client.close()
            except Exception as exc:
                logger.debug(f"[{self.node_id}] Error closing Redis client on stop: {exc}")

    def get_stats(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "running": self._running,
            "aws_ingestion_enabled": self.aws_ingestion_enabled,
            "tasks_processed": self.tasks_processed,
            "tasks_failed": self.tasks_failed,
            "cache_hits": self.cache_hits,
            "active_learning": self.active_learning_collector.get_stats(),
            "recovered_tasks_count": self.recovered_tasks_count,
            "dlq_count": len(_SHARED_LOCAL_DLQ),
            "task_timeout_seconds": self.task_timeout_seconds,
            "max_task_retries": self.max_retries,
        }
