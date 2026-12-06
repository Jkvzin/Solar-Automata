"""
LuminaPV Worker Work-Queue Task Consumer (Node 2 Worker)
========================================================
Implements:
- Competing Consumer pattern for asynchronous module inspection work queues
- AWS SQS Long Polling (WaitTimeSeconds=20, MaxNumberOfMessages=1)
- Seamless offline/local fallback via Redis List ('luminapv:queue:tasks') and shared memory queue
- Distributed cache check (LRU & Redis) before running YOLOv8-cls inference
- In-memory/S3 raw image fetching ('raw_uploads/{batch_id}/{scan_id}.png')
- Perspective homography, grid slicing & YOLOv8-cls execution via cv_engine
- S3 annotated image persistence ('inspections/{batch_id}/{scan_id}_annotated.png')
- Atomic distributed batch status update in Redis ('luminapv:batch:{batch_id}')
- Message deletion via SQS ReceiptHandle or Redis LPOP to ensure queue health
"""

import asyncio
import base64
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
import re
import sys
import time
from typing import Any, Callable, Dict, List, Optional

# Ensure identical module identity across different sys.path import roots
if __name__ == "node2_worker.sqs_task_consumer" and "sqs_task_consumer" not in sys.modules:
    sys.modules["sqs_task_consumer"] = sys.modules[__name__]
elif __name__ == "sqs_task_consumer" and "node2_worker.sqs_task_consumer" not in sys.modules:
    sys.modules["node2_worker.sqs_task_consumer"] = sys.modules[__name__]

import redis.asyncio as aioredis

from cv_engine import evaluate_module, get_model_sha256, ModuleResult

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

# Shared in-memory fallback storage for unit testing or single-process execution
_SHARED_LOCAL_RAW_STORAGE: Dict[str, bytes] = {}
_SHARED_LOCAL_TASK_QUEUE: List[Dict[str, Any]] = []
_SHARED_LOCAL_BATCH_STORE: Dict[str, Dict[str, Any]] = {}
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
    if is_fail == false and result_json ~= "" then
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
    batch.status = "COMPLETED"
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


class WorkerTaskConsumer:
    """
    Competing Consumer service that polls inspection task messages from AWS SQS
    or the Redis fallback task queue, coordinates cache verification, executes
    neural optical inspection, and atomically updates batch state.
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
        poll_interval: float = 0.5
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

        self.redis_client: Optional[aioredis.Redis] = None
        self._s3_client: Optional[Any] = None
        self._sqs_client: Optional[Any] = None

        self._running: bool = False
        self._task: Optional[asyncio.Task] = None
        self.tasks_processed: int = 0
        self.tasks_failed: int = 0
        self.cache_hits: int = 0

        self._init_aws_clients()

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
        """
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
        and synchronizes with in-memory fallback and S3 per-user persisted batch store.
        """
        now_iso = datetime.now(timezone.utc).isoformat()
        client = await self.get_redis()
        effective_uid = user_id
        resolved_scan_id = scan_id or (module_result.get("scan_id") if isinstance(module_result, dict) else None) or ""
        merged_batch: Optional[Dict[str, Any]] = None

        def _apply_update(b: Dict[str, Any]) -> None:
            if effective_uid and effective_uid != "anonymous":
                b["user_id"] = effective_uid
            elif not b.get("user_id"):
                b["user_id"] = "anonymous"

            processed_map = b.setdefault("processed_scan_ids", {})
            results_list = b.setdefault("results", [])
            if resolved_scan_id and resolved_scan_id in processed_map:
                if not is_failure and isinstance(module_result, dict):
                    for idx, prev in enumerate(results_list):
                        if isinstance(prev, dict) and prev.get("scan_id") == resolved_scan_id:
                            results_list[idx] = module_result
                            break
            else:
                if resolved_scan_id:
                    processed_map[resolved_scan_id] = "failed" if is_failure else "completed"
                if is_failure:
                    b["failed_modules"] = b.get("failed_modules", 0) + 1
                    if error_msg:
                        b.setdefault("errors", []).append(error_msg)
                else:
                    replaced = False
                    if resolved_scan_id:
                        for idx, prev in enumerate(results_list):
                            if isinstance(prev, dict) and prev.get("scan_id") == resolved_scan_id:
                                results_list[idx] = module_result
                                replaced = True
                                break
                    if not replaced:
                        b["completed_modules"] = b.get("completed_modules", 0) + 1
                        if module_result:
                            results_list.append(module_result)

            b["updated_at"] = now_iso
            total = b.get("total_modules", 1)
            done = b.get("completed_modules", 0) + b.get("failed_modules", 0)
            if done >= total and total > 0:
                b["status"] = "COMPLETED"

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
                            resolved_scan_id,
                            "1" if is_failure else "0",
                            json.dumps(module_result) if module_result else "",
                            error_msg or "",
                            now_iso,
                            effective_uid or "",
                            "86400",
                        )
                        if isinstance(lua_res, (bytes, bytearray, str)):
                            raw_str = lua_res.decode("utf-8") if isinstance(lua_res, (bytes, bytearray)) else lua_res
                            if raw_str.strip().startswith("{"):
                                merged_batch = json.loads(raw_str)
                                lua_done = True
                    except Exception:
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

        # Update in-memory fallback store
        async with _SHARED_LOCK:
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
        if (merged_batch or {}).get("status") == "COMPLETED":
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
                        await history_service.save_user_batch(resolved_uid, persisted_record)
                except Exception:
                    pass

    async def process_task_payload(
        self,
        task: Dict[str, Any],
        receipt_handle: Optional[str] = None
    ) -> bool:
        """
        Executes a single inspection task: cache lookup, raw image download,
        YOLOv8-cls inference, replication, batch update, and message deletion.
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
                f"[{self.node_id}] Consuming task: batch={batch_id}, scan={scan_id}, file='{filename}'",
                batch_id=batch_id,
                user_id=task_uid,
                correlation_id=cid,
                service="node2_worker",
                node_id=self.node_id,
            )

            image_bytes: Optional[bytes] = None
            result_payload: Optional[Dict[str, Any]] = None

            # 1. Check distributed replica cache by content SHA-256 if available
            if self.replicator is not None and content_sha256:
                try:
                    cached_replica = await self.replicator.get_replica_by_sha256(content_sha256)
                    if cached_replica:
                        self.cache_hits += 1
                        metrics_collector.record_cache_hit()
                        emit_event(
                            logger,
                            "INFO",
                            "MODULE_CACHE_HIT",
                            f"[{self.node_id}] Cache HIT for task '{scan_id}' (sha256={content_sha256[:12]}...)",
                            batch_id=batch_id,
                            module_id=cached_replica.get("module_id"),
                            user_id=task_uid,
                            correlation_id=cid,
                            service="node2_worker",
                            node_id=self.node_id,
                        )
                        result_payload = dict(cached_replica)
                        result_payload["filename"] = filename
                        result_payload["cache_hit"] = True
                except Exception:
                    pass

            # 2. If Cache Miss, fetch raw image bytes and execute CV inspection
            if result_payload is None:
                image_bytes = await self.fetch_raw_image(s3_image_key)
                if not image_bytes or len(image_bytes) == 0:
                    err = f"Raw image stream not found for key: {s3_image_key}"
                    emit_event(
                        logger,
                        "WARN",
                        "TASK_FAILED",
                        f"[{self.node_id}] Task failure: {err}",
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
                    await self.update_batch_tracker(
                        batch_id, None, is_failure=True, error_msg=err, user_id=task_uid, scan_id=scan_id
                    )
                    self.tasks_failed += 1
                    await self._delete_sqs_message(receipt_handle)
                    return False

                try:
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
                        # Run computer vision evaluation pipeline
                        res = evaluate_module(
                            image_bytes,
                            filename=filename,
                            use_yolo=True,
                            node_id=self.node_id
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

                except Exception as cv_err:
                    emit_event(
                        logger,
                        "ERROR",
                        "TASK_FAILED",
                        f"[{self.node_id}] CV processing error for '{filename}': {cv_err}",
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
                    await self.update_batch_tracker(
                        batch_id, None, is_failure=True, error_msg=str(cv_err), user_id=task_uid, scan_id=scan_id
                    )
                    self.tasks_failed += 1
                    await self._delete_sqs_message(receipt_handle)
                    return False

            # Stamp scan_id, batch_id & correlation_id before S3 persistence (runs on BOTH cache miss and cache hit)
            if isinstance(result_payload, dict):
                result_payload["scan_id"] = scan_id
                result_payload["batch_id"] = batch_id
                result_payload["user_id"] = task_uid or "anonymous"
                result_payload["correlation_id"] = cid

            # Best-effort fetch of raw image bytes on cache hit so authenticated user S3 scan/history remain complete
            if is_authenticated and image_bytes is None:
                image_bytes = await self.fetch_raw_image(s3_image_key)

            # Persist annotated image first so s3_annotated_key is included in the S3 report JSON
            if self._s3_client is not None and self.bucket_name and isinstance(result_payload, dict) and result_payload.get("rectified_image"):
                try:
                    b64_data = str(result_payload["rectified_image"]).split(",")[-1]
                    annotated_bytes = base64.b64decode(b64_data)
                    annotated_key = f"inspections/{batch_id}/{scan_id}_annotated.png"
                    await asyncio.to_thread(
                        self._s3_client.put_object,
                        Bucket=self.bucket_name,
                        Key=annotated_key,
                        Body=annotated_bytes,
                        ContentType="image/png",
                        **SSE_S3_ENCRYPTION_PARAMS,
                    )
                    if is_authenticated:
                        safe_uid = _safe_s3_segment(task_uid, "anonymous")
                        user_annot_key = f"users/{safe_uid}/scans/{scan_id}_annotated.png"
                        await asyncio.to_thread(
                            self._s3_client.put_object,
                            Bucket=self.bucket_name,
                            Key=user_annot_key,
                            Body=annotated_bytes,
                            ContentType="image/png",
                            **SSE_S3_ENCRYPTION_PARAMS,
                        )
                        result_payload["s3_annotated_key"] = user_annot_key
                except Exception as s3_annot_err:
                    logger.debug(f"Failed to persist annotated image to S3: {s3_annot_err}")

            # Persist user report & scan (directly via S3 in multi-container worker, or via history_service in tests)
            if isinstance(result_payload, dict) and self._s3_client is not None and self.bucket_name and is_authenticated:
                safe_uid = _safe_s3_segment(task_uid, "anonymous")
                mod_id = str(result_payload.get("module_id") or f"MOD-2026-{scan_id[:6].upper()}")
                safe_mod_id = _safe_s3_segment(mod_id, "MOD")
                user_img_key = str(task.get("user_image_key") or f"users/{safe_uid}/scans/{scan_id}_{filename}")
                user_rep_key = f"users/{safe_uid}/reports/{scan_id}_{safe_mod_id}.json"
                result_payload["s3_image_key"] = user_img_key
                result_payload["s3_report_key"] = user_rep_key
                result_payload["persisted_in_s3"] = True
                result_payload["storage_scope"] = "s3"
                try:
                    if image_bytes:
                        await asyncio.to_thread(
                            self._s3_client.put_object,
                            Bucket=self.bucket_name,
                            Key=user_img_key,
                            Body=image_bytes,
                            ContentType="image/png",
                            **SSE_S3_ENCRYPTION_PARAMS,
                        )
                    await asyncio.to_thread(
                        self._s3_client.put_object,
                        Bucket=self.bucket_name,
                        Key=user_rep_key,
                        Body=json.dumps(result_payload, indent=2).encode("utf-8"),
                        ContentType="application/json",
                        **SSE_S3_ENCRYPTION_PARAMS,
                    )
                except Exception as direct_s3_err:
                    logger.debug(f"[{self.node_id}] Worker direct user report S3 write fallback: {direct_s3_err}")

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

            # 3. Update batch tracker with inspection result
            await self.update_batch_tracker(
                batch_id, result_payload, is_failure=False, user_id=task_uid, scan_id=scan_id
            )
            self.tasks_processed += 1
            await metrics_collector.publish_worker_metrics(await self.get_redis(), self.node_id)

            # 4. Acknowledge and delete message from queue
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

    async def poll_and_process_one(self) -> bool:
        """
        Attempts to dequeue and process a single task from AWS SQS,
        the Redis task queue, or the shared memory queue.
        Returns True if a task was processed, False if queue was empty.
        """
        # 1. Try polling from AWS SQS (Long Polling if enabled)
        if self._sqs_client is not None and self.queue_url:
            try:
                resp = await asyncio.to_thread(
                    self._sqs_client.receive_message,
                    QueueUrl=self.queue_url,
                    MaxNumberOfMessages=1,
                    WaitTimeSeconds=1,  # Short polling loop in poll_and_process_one
                    VisibilityTimeout=60,
                    AttributeNames=["All"]
                )
                messages = resp.get("Messages", []) if isinstance(resp, dict) else []
                if messages:
                    msg = messages[0]
                    body_raw = msg.get("Body", "{}")
                    task_data = json.loads(body_raw) if isinstance(body_raw, str) else body_raw
                    return await self.process_task_payload(task_data, receipt_handle=msg.get("ReceiptHandle"))
            except Exception as sqs_err:
                logger.debug(f"[{self.node_id}] SQS receive_message error: {sqs_err}")

        # 2. Try polling from Redis task list (luminapv:queue:tasks)
        client = await self.get_redis()
        if client is not None:
            try:
                raw_task = await client.lpop("luminapv:queue:tasks")
                if raw_task:
                    task_str = raw_task.decode("utf-8") if isinstance(raw_task, bytes) else raw_task
                    task_data = json.loads(task_str)
                    return await self.process_task_payload(task_data)
            except Exception:
                pass

        # 3. Try polling from shared in-memory task queue
        task_data: Optional[Dict[str, Any]] = None
        async with _SHARED_LOCK:
            if _SHARED_LOCAL_TASK_QUEUE:
                task_data = _SHARED_LOCAL_TASK_QUEUE.pop(0)

        if task_data is not None:
            return await self.process_task_payload(task_data)

        return False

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

    async def start(self) -> None:
        if self._running or (self._task is not None and not self._task.done()):
            return
        self._running = True
        self._task = asyncio.create_task(self._consumer_loop())

    async def stop(self) -> None:
        self._running = False
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._task = None

    def get_stats(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "running": self._running,
            "aws_ingestion_enabled": self.aws_ingestion_enabled,
            "tasks_processed": self.tasks_processed,
            "tasks_failed": self.tasks_failed,
            "cache_hits": self.cache_hits
        }
