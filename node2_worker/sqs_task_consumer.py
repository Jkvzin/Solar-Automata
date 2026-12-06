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
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Optional
import uuid

# Ensure identical module identity across different sys.path import roots
if __name__ == "node2_worker.sqs_task_consumer" and "sqs_task_consumer" not in sys.modules:
    sys.modules["sqs_task_consumer"] = sys.modules[__name__]
elif __name__ == "sqs_task_consumer" and "node2_worker.sqs_task_consumer" not in sys.modules:
    sys.modules["node2_worker.sqs_task_consumer"] = sys.modules[__name__]

import cv2
import numpy as np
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
_SHARED_INFLIGHT_TASKS: Dict[str, Dict[str, Any]] = {}
_SHARED_DLQ_TASKS: List[Dict[str, Any]] = []
_SHARED_ACTIVE_LEARNING_QUEUE: List[Dict[str, Any]] = []
_SHARED_LOCK = asyncio.Lock()


def letterbox_cell_224(cell_crop: np.ndarray, target_size: int = 224) -> np.ndarray:
    """
    Isotropic resize + symmetric border padding to (target_size, target_size, 3)
    without stretching Half-Cut aspect ratios.
    """
    if cell_crop is None or cell_crop.size == 0:
        return np.zeros((target_size, target_size, 3), dtype=np.uint8)
    img = cell_crop
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    h, w = img.shape[:2]
    scale = float(target_size) / float(max(h, w, 1))
    new_w = max(1, min(target_size, int(round(w * scale))))
    new_h = max(1, min(target_size, int(round(h * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(img, (new_w, new_h), interpolation=interp)

    pad_w = target_size - new_w
    pad_h = target_size - new_h
    left = pad_w // 2
    right = pad_w - left
    top = pad_h // 2
    bottom = pad_h - top
    border_edges = np.concatenate([img[0, :], img[-1, :], img[:, 0], img[:, -1]], axis=0)
    fill_val = [int(v) for v in np.median(border_edges, axis=0)]
    return cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=fill_val)


def _collect_uncertain_cells_if_enabled(
    result_payload: Dict[str, Any],
    image_bytes: Optional[bytes],
    s3_client: Optional[Any] = None,
    bucket_name: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Isolates grey-zone cell predictions (0.50 <= conf <= 0.75) for Active Learning curation.
    Persists PNG crops & manifest.jsonl on disk when ACTIVE_LEARNING_DIR is configured.
    """
    enabled = os.getenv("ACTIVE_LEARNING_ENABLED", "true").strip().lower() in ("true", "1", "yes")
    if not enabled:
        return []
    min_c = float(os.getenv("ACTIVE_LEARNING_MIN_CONF", "0.50"))
    max_c = float(os.getenv("ACTIVE_LEARNING_MAX_CONF", "0.75"))
    al_dir_raw = os.getenv("ACTIVE_LEARNING_DIR", "").strip()

    cells = result_payload.get("cells") or []
    uncertain: List[Dict[str, Any]] = []
    for c in cells:
        if not isinstance(c, dict):
            continue
        conf = float(c.get("confidence", 0.0))
        prob_def = conf if c.get("is_defective") else (1.0 - conf)
        in_band = (min_c <= conf <= max_c) or (min_c <= prob_def <= max_c)
        if in_band:
            uncertain.append((c, round(prob_def if (min_c <= prob_def <= max_c) else conf, 4)))

    if not uncertain:
        return []

    gray_img = None
    if image_bytes:
        try:
            arr = np.frombuffer(image_bytes, dtype=np.uint8)
            gray_img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        except Exception:
            gray_img = None

    day_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    collected: List[Dict[str, Any]] = []
    al_root: Optional[Path] = None
    if al_dir_raw:
        try:
            al_root = Path(al_dir_raw)
            (al_root / "uncertain_crops" / day_str).mkdir(parents=True, exist_ok=True)
        except Exception:
            al_root = None

    for c, prob_score in uncertain:
        sample_id = f"al-{uuid.uuid4().hex[:12]}"
        mod_id = str(result_payload.get("module_id") or "MOD")
        row = int(c.get("row", 0))
        col = int(c.get("col", 0))
        crop_rel = f"uncertain_crops/{day_str}/{sample_id}_{mod_id}_r{row}_c{col}.png"
        crop_path_str = str(al_root / crop_rel) if al_root is not None else crop_rel

        if al_root is not None:
            try:
                bbox = c.get("bbox") or {}
                if gray_img is not None and bbox:
                    h_img, w_img = gray_img.shape[:2]
                    x0 = max(0, int(bbox.get("x", 0)))
                    y0 = max(0, int(bbox.get("y", 0)))
                    cw = max(8, int(bbox.get("width", 64)))
                    ch = max(8, int(bbox.get("height", 64)))
                    crop_arr = gray_img[y0:min(h_img, y0 + ch), x0:min(w_img, x0 + cw)]
                    if crop_arr.size == 0:
                        crop_arr = np.zeros((64, 64), dtype=np.uint8)
                else:
                    crop_arr = np.zeros((64, 64), dtype=np.uint8)
                cv2.imwrite(crop_path_str, crop_arr)
            except Exception:
                pass

        entry = {
            "sample_id": sample_id,
            "module_id": mod_id,
            "filename": result_payload.get("filename"),
            "row": row,
            "col": col,
            "prob_defeituosa": prob_score,
            "predicted_label": str(c.get("defect_type") or "none"),
            "model_sha256": result_payload.get("model_sha256"),
            "crop_path": crop_path_str,
            "s3_key": f"active_learning/{crop_rel}" if s3_client is not None else None,
            "review_status": "pending",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        if al_root is not None:
            try:
                with open(al_root / "manifest.jsonl", "a", encoding="utf-8") as mf:
                    mf.write(json.dumps(entry, ensure_ascii=False) + "\n")
            except Exception:
                pass
        _SHARED_ACTIVE_LEARNING_QUEUE.insert(0, entry)
        if len(_SHARED_ACTIVE_LEARNING_QUEUE) > 500:
            del _SHARED_ACTIVE_LEARNING_QUEUE[500:]
        collected.append(entry)

    return collected


def get_active_learning_queue_items(limit: int = 100, offset: int = 0) -> Dict[str, Any]:
    """Reads pending/recent Active Learning uncertain samples from manifest.jsonl and memory buffer."""
    items_by_id: Dict[str, Dict[str, Any]] = {}
    al_dir_raw = os.getenv("ACTIVE_LEARNING_DIR", "").strip()
    if al_dir_raw:
        manifest = Path(al_dir_raw) / "manifest.jsonl"
        if manifest.is_file():
            try:
                for line in manifest.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    sid = obj.get("sample_id")
                    if sid:
                        items_by_id[sid] = obj
            except Exception:
                pass
    for item in _SHARED_ACTIVE_LEARNING_QUEUE:
        sid = item.get("sample_id")
        if sid and sid not in items_by_id:
            items_by_id[sid] = item

    all_items = sorted(items_by_id.values(), key=lambda x: str(x.get("timestamp", "")), reverse=True)
    total = len(all_items)
    sliced = all_items[offset: offset + limit] if limit > 0 else all_items[offset:]
    return {"total": total, "limit": limit, "offset": offset, "items": sliced}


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

    async def update_batch_tracker(
        self,
        batch_id: str,
        module_result: Optional[Dict[str, Any]],
        is_failure: bool = False,
        error_msg: Optional[str] = None,
        user_id: Optional[str] = None
    ) -> None:
        """
        Atomically updates the batch status in Redis (luminapv:batch:{batch_id})
        and synchronizes with in-memory fallback and per-user persisted batch store.
        """
        now_iso = datetime.now(timezone.utc).isoformat()
        client = await self.get_redis()
        effective_uid = user_id
        merged_batch: Optional[Dict[str, Any]] = None

        def _apply_update(b: Dict[str, Any]) -> None:
            if effective_uid and effective_uid != "anonymous":
                b["user_id"] = effective_uid
            elif not b.get("user_id"):
                b["user_id"] = "anonymous"

            if is_failure:
                b["failed_modules"] = b.get("failed_modules", 0) + 1
                if error_msg:
                    b.setdefault("errors", []).append(error_msg)
            else:
                results_list = b.setdefault("results", [])
                scan_id = module_result.get("scan_id") if isinstance(module_result, dict) else None
                replaced = False
                if scan_id:
                    for idx, prev in enumerate(results_list):
                        if isinstance(prev, dict) and prev.get("scan_id") == scan_id:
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
            if done >= total:
                b["status"] = "COMPLETED"

        if client is not None:
            try:
                batch_key = f"luminapv:batch:{batch_id}"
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
                        "results": []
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
                "results": []
            })
            _apply_update(b)
            if merged_batch is None:
                merged_batch = json.loads(json.dumps(b))

        resolved_uid = (merged_batch or {}).get("user_id") or effective_uid
        if (merged_batch or {}).get("status") == "COMPLETED":
            metrics_collector.record_batch_completed()
        if resolved_uid and resolved_uid != "anonymous" and merged_batch is not None:
            try:
                from node1_gateway.history import history_service
                await history_service.save_user_batch(resolved_uid, merged_batch)
            except Exception:
                pass

    async def claim_task_to_processing(self) -> Optional[Dict[str, Any]]:
        """
        Atomically claims one pending task into 'luminapv:queue:processing:{node_id}'
        and registers inflight metadata for crash detection and orphan task reaping.
        """
        task_data: Optional[Dict[str, Any]] = None
        client = await self.get_redis()
        if client is not None:
            try:
                raw_task = await client.lpop("luminapv:queue:tasks")
                if isinstance(raw_task, (str, bytes, bytearray)) and raw_task:
                    task_str = raw_task.decode("utf-8") if isinstance(raw_task, (bytes, bytearray)) else raw_task
                    parsed = json.loads(task_str)
                    if isinstance(parsed, dict):
                        task_data = parsed
            except Exception:
                task_data = None

        if task_data is not None:
            sid_claimed = task_data.get("scan_id")
            if sid_claimed:
                async with _SHARED_LOCK:
                    _SHARED_LOCAL_TASK_QUEUE[:] = [
                        t for t in _SHARED_LOCAL_TASK_QUEUE
                        if t.get("scan_id") != sid_claimed
                    ]
        else:
            async with _SHARED_LOCK:
                if _SHARED_LOCAL_TASK_QUEUE:
                    task_data = _SHARED_LOCAL_TASK_QUEUE.pop(0)

        if task_data is None:
            return None

        scan_id = str(task_data.get("scan_id") or f"scan-{uuid.uuid4().hex[:8]}")
        task_data["scan_id"] = scan_id
        now_ts = time.time()
        inflight_entry = {
            "scan_id": scan_id,
            "batch_id": task_data.get("batch_id"),
            "node_id": self.node_id,
            "started_at": now_ts,
            "timeout_at": now_ts + float(os.getenv("TASK_PROCESSING_TIMEOUT_SECONDS", "60")),
            "task": task_data,
        }
        _SHARED_INFLIGHT_TASKS[scan_id] = inflight_entry

        if client is not None:
            try:
                await client.sadd("luminapv:queue:processing:workers", self.node_id)
                await client.rpush(f"luminapv:queue:processing:{self.node_id}", json.dumps(task_data))
                await client.set(f"luminapv:task:inflight:{scan_id}", json.dumps(inflight_entry), ex=3600)
            except Exception:
                pass

        return task_data

    async def _clear_inflight_task(self, task: Dict[str, Any], raw_json: Optional[str] = None) -> None:
        scan_id = str(task.get("scan_id") or "")
        if scan_id:
            _SHARED_INFLIGHT_TASKS.pop(scan_id, None)
        client = await self.get_redis()
        if client is not None:
            try:
                if scan_id:
                    await client.delete(f"luminapv:task:inflight:{scan_id}")
                proc_key = f"luminapv:queue:processing:{self.node_id}"
                items = await client.lrange(proc_key, 0, -1) if hasattr(client, "lrange") else []
                for raw in items or []:
                    s_val = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw
                    try:
                        parsed = json.loads(s_val)
                        if parsed.get("scan_id") == scan_id:
                            await client.lrem(proc_key, 1, raw)
                            break
                    except Exception:
                        pass
            except Exception:
                pass

    async def reap_orphan_tasks(self, registry: Optional[Any] = None, timeout_seconds: float = 60.0) -> int:
        """
        Orphan Task Reaper executed by the elected LEADER:
        Scans processing queues / inflight records for workers whose heartbeat expired
        or tasks exceeding processing timeout, and re-enqueues them to 'luminapv:queue:tasks'.
        """
        reaped = 0
        now_ts = time.time()
        client = None
        if registry is not None and getattr(registry, "redis_client", None) is not None:
            client = registry.redis_client
        if client is None:
            client = await self.get_redis()

        async def _is_worker_alive(owner_node: str) -> bool:
            if owner_node == self.node_id:
                return True
            if client is not None and hasattr(client, "get"):
                try:
                    hb = await client.get(f"luminapv:services:vision-worker:{owner_node}")
                    if hb:
                        return True
                except Exception:
                    pass
            return False

        # 1. Check Redis processing queues
        if client is not None and hasattr(client, "smembers") and hasattr(client, "lrange"):
            try:
                worker_ids = await client.smembers("luminapv:queue:processing:workers") or []
                for wid in list(worker_ids):
                    owner = wid.decode("utf-8") if isinstance(wid, (bytes, bytearray)) else str(wid)
                    proc_key = f"luminapv:queue:processing:{owner}"
                    raw_items = await client.lrange(proc_key, 0, -1) or []
                    alive = await _is_worker_alive(owner)
                    for raw in list(raw_items):
                        s_val = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw
                        try:
                            task_obj = json.loads(s_val)
                        except Exception:
                            continue
                        sid = str(task_obj.get("scan_id") or "")
                        inf_raw = await client.get(f"luminapv:task:inflight:{sid}") if sid else None
                        expired = False
                        if inf_raw:
                            try:
                                inf_obj = json.loads(inf_raw.decode("utf-8") if isinstance(inf_raw, (bytes, bytearray)) else inf_raw)
                                if float(inf_obj.get("timeout_at", now_ts + timeout_seconds)) <= now_ts:
                                    expired = True
                            except Exception:
                                pass
                        if (not alive) or expired:
                            await client.lrem(proc_key, 1, raw)
                            await client.rpush("luminapv:queue:tasks", json.dumps(task_obj))
                            if sid:
                                await client.delete(f"luminapv:task:inflight:{sid}")
                                _SHARED_INFLIGHT_TASKS.pop(sid, None)
                            if not any(t.get("scan_id") == sid for t in _SHARED_LOCAL_TASK_QUEUE):
                                _SHARED_LOCAL_TASK_QUEUE.append(task_obj)
                            reaped += 1
                            emit_event(
                                logger,
                                "WARN",
                                "ORPHAN_TASK_REAPED",
                                f"[{self.node_id}] Tarefa órfã resgatada de '{owner}' (scan_id={sid})",
                                batch_id=task_obj.get("batch_id"),
                                correlation_id=task_obj.get("correlation_id"),
                                service="node2_worker",
                                node_id=self.node_id,
                            )
            except Exception as exc:
                logger.debug(f"[{self.node_id}] Redis reaper fallback: {exc}")

        # 2. Check shared in-memory inflight fallback store (for tasks not already reaped via Redis)
        for sid, inf in list(_SHARED_INFLIGHT_TASKS.items()):
            owner = str(inf.get("node_id") or "")
            alive = await _is_worker_alive(owner)
            expired = float(inf.get("timeout_at", now_ts + timeout_seconds)) <= now_ts
            if (not alive) or expired:
                _SHARED_INFLIGHT_TASKS.pop(sid, None)
                task_obj = inf.get("task") or {}
                if task_obj:
                    _SHARED_LOCAL_TASK_QUEUE.append(task_obj)
                    reaped += 1
                    emit_event(
                        logger,
                        "WARN",
                        "ORPHAN_TASK_REAPED",
                        f"[{self.node_id}] Tarefa órfã resgatada de '{owner}' em memória (scan_id={sid})",
                        batch_id=task_obj.get("batch_id"),
                        correlation_id=task_obj.get("correlation_id"),
                        service="node2_worker",
                        node_id=self.node_id,
                    )

        return reaped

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
        filename = str(task.get("filename") or f"{scan_id}.png")
        s3_image_key = str(task.get("s3_image_key") or f"raw_uploads/{batch_id}/{scan_id}.png")
        content_sha256 = task.get("content_sha256")
        task_uid = task.get("user_id")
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
                        logger.info(
                            f"[{self.node_id}] Cache HIT for task '{scan_id}' (sha256={content_sha256[:12]}...)"
                        )
                        self.cache_hits += 1
                        metrics_collector.record_cache_hit()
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
                        correlation_id=cid,
                        service="node2_worker",
                        node_id=self.node_id,
                    )
                    metrics_collector.record_module_inference(
                        total_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        failed=True,
                    )
                    await self.update_batch_tracker(batch_id, None, is_failure=True, error_msg=err, user_id=task_uid)
                    self.tasks_failed += 1
                    await self._clear_inflight_task(task)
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

                    # Stamp calibration / Active Learning observability metadata
                    if isinstance(result_payload, dict):
                        r_cnt = int(result_payload.get("rows") or 0)
                        c_cnt = int(result_payload.get("cols") or 0)
                        result_payload.setdefault(
                            "yolo_defect_threshold",
                            float(os.getenv("YOLO_DEFECT_THRESHOLD", "0.68")),
                        )
                        result_payload.setdefault("letterbox_size", 224)
                        result_payload.setdefault("spatial_consistency_6x24", bool(r_cnt == 6 and c_cnt == 24))
                        al_items = _collect_uncertain_cells_if_enabled(
                            result_payload,
                            image_bytes,
                            s3_client=self._s3_client,
                            bucket_name=self.bucket_name,
                        )
                        if al_items:
                            result_payload["active_learning_queued"] = len(al_items)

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
                            if task_uid and task_uid != "anonymous":
                                user_annot_key = f"users/{task_uid}/scans/{scan_id}_annotated.png"
                                await asyncio.to_thread(
                                    self._s3_client.put_object,
                                    Bucket=self.bucket_name,
                                    Key=user_annot_key,
                                    Body=annotated_bytes,
                                    ContentType="image/png"
                                )
                                result_payload["s3_annotated_key"] = user_annot_key
                        except Exception as s3_annot_err:
                            logger.debug(f"Failed to persist annotated image to S3: {s3_annot_err}")

                except Exception as cv_err:
                    emit_event(
                        logger,
                        "ERROR",
                        "TASK_FAILED",
                        f"[{self.node_id}] CV processing error for '{filename}': {cv_err}",
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        batch_id=batch_id,
                        correlation_id=cid,
                        service="node2_worker",
                        node_id=self.node_id,
                    )
                    metrics_collector.record_module_inference(
                        total_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        failed=True,
                    )
                    await self.update_batch_tracker(batch_id, None, is_failure=True, error_msg=str(cv_err), user_id=task_uid)
                    self.tasks_failed += 1
                    await self._clear_inflight_task(task)
                    await self._delete_sqs_message(receipt_handle)
                    return False

            # Ensure scan_id, batch_id & correlation_id are stamped on result_payload
            if isinstance(result_payload, dict):
                result_payload.setdefault("scan_id", scan_id)
                result_payload.setdefault("batch_id", batch_id)
                result_payload["correlation_id"] = cid

            # 3. Update batch tracker with inspection result & clear inflight state
            await self.update_batch_tracker(batch_id, result_payload, is_failure=False, user_id=task_uid)
            self.tasks_processed += 1
            await self._clear_inflight_task(task)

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

        # 2 & 3. Claim task into reliable processing queue (Redis -> shared memory) and process
        claimed = await self.claim_task_to_processing()
        if claimed is not None:
            return await self.process_task_payload(claimed)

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
