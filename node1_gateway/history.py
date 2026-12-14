"""
LuminaPV User Analysis History & S3 Image Gallery Module (Node 1 Gateway)
=========================================================================
Implements:
- User-partitioned S3 object key builder:
  - Original Image: users/{user_id}/scans/{scan_id}_{filename} (or anonymous/scans/...)
  - Analysis Report: users/{user_id}/reports/{scan_id}_{module_id}.json (or anonymous/reports/...)
- Hexagonal Architecture (Ports & Adapters) for History & Media Persistence:
  - InMemoryHistoryRepository (Local/Test fallback with Read-Your-Writes consistency)
  - S3HistoryStorageService (Amazon S3 persistence + Pre-signed URL generation with automatic fallback)
- FastAPI Router exposing:
  - GET /api/v1/user/history (Paginated user scan history sorted by timestamp descending with S3 pre-signed URLs)
  - GET /api/v1/user/history/{module_id} (Full ModuleResult detail for reloading into the optical inspector canvas)
  - DELETE /api/v1/user/history/{module_id} (Delete an inspection from user history)
  - GET /api/v1/user/history/{module_id}/image (Raw image fallback stream for local/offline environments)
"""

import asyncio
import base64
from collections import OrderedDict
from datetime import datetime, timezone
import inspect
import json
import logging
import os
import re
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple
import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from pydantic import BaseModel, Field

SSE_S3_ENCRYPTION_PARAMS: Dict[str, str] = {"ServerSideEncryption": "AES256"}

if __name__ == "node1_gateway.history" and "history" not in sys.modules:
    sys.modules["history"] = sys.modules[__name__]
elif __name__ == "history" and "node1_gateway.history" not in sys.modules:
    sys.modules["node1_gateway.history"] = sys.modules[__name__]

try:
    from node1_gateway.auth import UserRecord, get_current_active_user, get_role_scopes, require_scopes
    from node1_gateway.security import SSE_S3_ENCRYPTION_PARAMS
except ImportError:
    from auth import UserRecord, get_current_active_user, get_role_scopes, require_scopes
    from security import SSE_S3_ENCRYPTION_PARAMS

logger = logging.getLogger("node1_gateway.history")

DEFAULT_S3_BUCKET = os.getenv(
    "AWS_S3_BUCKET",
    "dataset-paineis-solares-joaoguilherme-joaovictor-gustavo-2026"
)
DEFAULT_AWS_REGION = os.getenv("AWS_DEFAULT_REGION", os.getenv("AWS_REGION", "us-east-2"))
PRESIGNED_URL_EXPIRES_IN = int(os.getenv("S3_PRESIGNED_URL_EXPIRES_IN", "3600"))

_SAFE_FILENAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def sanitize_filename(filename: Optional[str]) -> str:
    """Normalizes a filename for safe S3 object key construction."""
    if not filename:
        return "module.png"
    base = os.path.basename(filename.strip().replace("\\", "/"))
    cleaned = _SAFE_FILENAME_RE.sub("_", base).strip("._")
    return cleaned or "module.png"


def _sanitize_user_id(user_id: Optional[str]) -> str:
    """Normalizes a user_id for safe S3 prefix construction across reads and writes."""
    raw_uid = (user_id or "").strip().replace("\\", "/")
    return _SAFE_FILENAME_RE.sub("_", raw_uid).strip("._")


def build_user_partition_keys(
    user_id: Optional[str],
    scan_id: str,
    filename: str,
    module_id: str
) -> Tuple[str, str]:
    """
    Constructs user-partitioned S3 object keys for an uploaded scan and its JSON analysis report.
    - Authenticated user:
        Image:  users/{user_id}/scans/{scan_id}_{filename}
        Report: users/{user_id}/reports/{scan_id}_{module_id}.json
    - Anonymous fallback:
        Image:  anonymous/scans/{scan_id}_{filename}
        Report: anonymous/reports/{scan_id}_{module_id}.json
    """
    clean_uid = _sanitize_user_id(user_id)
    prefix = f"users/{clean_uid}" if clean_uid and clean_uid != "anonymous" else "anonymous"
    safe_scan_id = _SAFE_FILENAME_RE.sub("_", str(scan_id or "").strip().replace("\\", "/")).strip("._") or "scan"
    safe_name = sanitize_filename(filename)
    safe_mod_id = _SAFE_FILENAME_RE.sub("_", str(module_id).strip().replace("\\", "/")).strip("._") or "MOD"
    image_key = f"{prefix}/scans/{safe_scan_id}_{safe_name}"
    report_key = f"{prefix}/reports/{safe_scan_id}_{safe_mod_id}.json"
    return image_key, report_key


def build_user_batch_key(user_id: str, batch_id: str) -> str:
    """Constructs standardized S3 key for per-user persisted batch metadata: users/{user_id}/batches/{batch_id}.json."""
    clean_uid = _SAFE_FILENAME_RE.sub("_", str(user_id or "anonymous").strip()) or "anonymous"
    clean_bid = _SAFE_FILENAME_RE.sub("_", str(batch_id or "batch").strip()) or "batch"
    return f"users/{clean_uid}/batches/{clean_bid}.json"


def build_audit_event_payload(
    module_data: Dict[str, Any],
    image_key: str,
    scan_id: str,
    timestamp: Optional[str] = None
) -> Dict[str, Any]:
    """
    Constructs standardized canonical event payload for AWS SQS audit queue.
    """
    ts = timestamp or module_data.get("timestamp") or datetime.now(timezone.utc).isoformat()
    module_id = str(module_data.get("module_id") or "UNKNOWN")
    status_val = str(module_data.get("status") or "PASS").upper()
    damage = float(module_data.get("module_damage_percentage", module_data.get("damage_percentage", 0.0)))
    processed_by = str(module_data.get("processed_by_node") or module_data.get("processed_by") or "worker-1")
    model_hash = str(module_data.get("model_sha256") or "N/A")

    return {
        "event_type": "MODULE_INSPECTED",
        "timestamp": ts,
        "module_id": module_id,
        "scan_id": scan_id,
        "status": status_val,
        "damage_percentage": round(damage, 2),
        "s3_image_key": image_key,
        "processed_by": processed_by,
        "model_sha256": model_hash
    }


# -----------------------------------------------------------------------------
# Pydantic DTOs for History Endpoints
# -----------------------------------------------------------------------------
class HistorySummaryItem(BaseModel):
    module_id: str
    scan_id: str
    user_id: str
    filename: str
    status: str
    rows: int = 6
    cols: int = 10
    total_cells: int = 60
    defective_cells_count: int = 0
    module_damage_percentage: float = 0.0
    processed_by_node: str = "worker-1"
    timestamp: str
    s3_image_key: str
    s3_report_key: str
    image_url: str = Field(..., description="S3 pre-signed URL for rendering the module scan.")
    presigned_url: str = Field(..., description="Alias for S3 pre-signed URL.")
    fallback_image_url: Optional[str] = Field(default=None, description="Local fallback image URL when S3 is unreachable.")


class UserHistoryListResponse(BaseModel):
    user_id: str
    total: int
    limit: int
    offset: int
    items: List[Dict[str, Any]]
    history: List[Dict[str, Any]]


class SyncHistoryRequest(BaseModel):
    modules: List[Dict[str, Any]] = Field(default_factory=list, description="Locally processed module inspections to sync to S3")


# -----------------------------------------------------------------------------
# In-Memory & S3 Hybrid History Repository (Ports & Adapters)
# -----------------------------------------------------------------------------
class InMemoryHistoryRepository:
    """
    Thread/Async-safe in-memory store for user scan reports and raw images.
    Guarantees Read-Your-Writes consistency and zero-crash local/test execution
    when AWS S3 is offline or mocked.
    """

    def __init__(
        self,
        max_records_per_user: int = int(os.getenv("MAX_HISTORY_MEMORY_RECORDS", "200")),
        max_images_total: int = int(os.getenv("MAX_HISTORY_MEMORY_IMAGES", "100")),
        max_batches_per_user: int = int(os.getenv("MAX_HISTORY_MEMORY_BATCHES", "100")),
    ) -> None:
        self._max_records_per_user = max(1, int(max_records_per_user))
        self._max_images_total = max(1, int(max_images_total))
        self._max_batches_per_user = max(1, int(max_batches_per_user))
        # Maps user_id -> OrderedDict(module_id -> full_report_dict)
        self._reports_by_user: Dict[str, OrderedDict] = {}
        # Maps (user_id, module_id) -> (image_bytes, content_type)
        self._images_by_user_mod: OrderedDict = OrderedDict()
        # Maps user_id -> OrderedDict(batch_id -> batch_dict)
        self._batches_by_user: Dict[str, OrderedDict] = {}
        # Tracks explicitly deleted module_id/scan_id per user to prevent Redis batch resurrection
        self._deleted_keys_by_user: Dict[str, set] = {}
        self._lock = asyncio.Lock()

    async def save_batch(self, user_id: str, batch_data: Dict[str, Any]) -> Dict[str, Any]:
        uid = (user_id or "").strip()
        bid = str(batch_data.get("batch_id") or "")
        batch_copy = json.loads(json.dumps(batch_data))
        async with self._lock:
            if uid and uid != "anonymous" and bid:
                user_batches = self._batches_by_user.setdefault(uid, OrderedDict())
                user_batches.pop(bid, None)
                user_batches[bid] = batch_copy
                while len(user_batches) > self._max_batches_per_user:
                    user_batches.popitem(last=False)
        return batch_copy

    async def list_batches(self, user_id: str) -> List[Dict[str, Any]]:
        uid = (user_id or "").strip()
        async with self._lock:
            items = list(self._batches_by_user.get(uid, {}).values())
        items.sort(key=lambda b: str(b.get("updated_at") or b.get("created_at") or ""), reverse=True)
        return [json.loads(json.dumps(b)) for b in items]

    async def get_batch(self, user_id: str, batch_id: str) -> Optional[Dict[str, Any]]:
        uid = (user_id or "").strip()
        async with self._lock:
            b = self._batches_by_user.get(uid, {}).get(batch_id)
            return json.loads(json.dumps(b)) if b is not None else None

    async def find_batch_owner(self, batch_id: str) -> Optional[str]:
        async with self._lock:
            for uid, bmap in self._batches_by_user.items():
                if batch_id in bmap:
                    return uid
        return None

    async def save_record(
        self,
        user_id: str,
        module_id: str,
        report: Dict[str, Any],
        image_bytes: Optional[bytes] = None,
        content_type: str = "image/png"
    ) -> Dict[str, Any]:
        uid = user_id or "anonymous"
        record_copy = json.loads(json.dumps(report))
        async with self._lock:
            user_bucket = self._reports_by_user.setdefault(uid, OrderedDict())
            user_bucket.pop(module_id, None)
            user_bucket[module_id] = record_copy
            while len(user_bucket) > self._max_records_per_user:
                evicted_mod, _ = user_bucket.popitem(last=False)
                self._images_by_user_mod.pop((uid, evicted_mod), None)
            deleted = self._deleted_keys_by_user.get(uid)
            if deleted:
                deleted.discard(module_id)
                sid_val = record_copy.get("scan_id")
                if sid_val:
                    deleted.discard(str(sid_val))
            if image_bytes is not None:
                img_key = (uid, module_id)
                self._images_by_user_mod.pop(img_key, None)
                self._images_by_user_mod[img_key] = (image_bytes, content_type or "image/png")
                while len(self._images_by_user_mod) > self._max_images_total:
                    self._images_by_user_mod.popitem(last=False)
        return record_copy

    async def list_records(self, user_id: str) -> List[Dict[str, Any]]:
        uid = user_id or "anonymous"
        async with self._lock:
            user_bucket = self._reports_by_user.get(uid, {})
            items = [json.loads(json.dumps(v)) for v in user_bucket.values()]
        items.sort(key=lambda x: str(x.get("timestamp", "")), reverse=True)
        return items

    async def get_record(self, user_id: str, module_id: str) -> Optional[Dict[str, Any]]:
        uid = user_id or "anonymous"
        async with self._lock:
            user_bucket = self._reports_by_user.get(uid, {})
            rec = user_bucket.get(module_id)
            if rec is not None:
                return json.loads(json.dumps(rec))
            # Also allow lookup by scan_id if module_id passed matches scan_id
            for candidate in user_bucket.values():
                if candidate.get("scan_id") == module_id:
                    return json.loads(json.dumps(candidate))
        return None

    async def delete_record(self, user_id: str, module_id: str) -> Optional[Dict[str, Any]]:
        uid = user_id or "anonymous"
        async with self._lock:
            user_bucket = self._reports_by_user.get(uid, {})
            removed = user_bucket.pop(module_id, None)
            if removed is None:
                for k, v in list(user_bucket.items()):
                    if v.get("scan_id") == module_id:
                        removed = user_bucket.pop(k, None)
                        module_id = k
                        break
            self._images_by_user_mod.pop((uid, module_id), None)
            if removed is not None:
                del_set = self._deleted_keys_by_user.setdefault(uid, set())
                del_set.add(module_id)
                if removed.get("scan_id"):
                    del_set.add(str(removed["scan_id"]))
            return removed

    async def is_deleted(self, user_id: str, module_id: Optional[str], scan_id: Optional[str] = None) -> bool:
        uid = user_id or "anonymous"
        async with self._lock:
            del_set = self._deleted_keys_by_user.get(uid)
            if not del_set:
                return False
            if module_id and str(module_id) in del_set:
                return True
            if scan_id and str(scan_id) in del_set:
                return True
        return False

    async def get_image(self, user_id: str, module_id: str) -> Optional[Tuple[bytes, str]]:
        uid = user_id or "anonymous"
        async with self._lock:
            direct = self._images_by_user_mod.get((uid, module_id))
            if direct is not None:
                return direct
            user_bucket = self._reports_by_user.get(uid, {})
            for k, v in user_bucket.items():
                if v.get("scan_id") == module_id:
                    return self._images_by_user_mod.get((uid, k))
        return None

    async def clear(self) -> None:
        async with self._lock:
            self._reports_by_user.clear()
            self._images_by_user_mod.clear()
            self._batches_by_user.clear()
            self._deleted_keys_by_user.clear()


class UserHistoryService:
    """
    Coordinates user-partitioned S3 persistence (put_object, get_object, list_objects_v2,
    delete_object, generate_presigned_url) with automatic fallback to InMemoryHistoryRepository.
    """

    def __init__(
        self,
        memory_repo: Optional[InMemoryHistoryRepository] = None,
        s3_client_provider: Optional[Callable[[], Any]] = None,
        sqs_client_provider: Optional[Callable[[], Any]] = None,
        redis_client_provider: Optional[Callable[[], Any]] = None,
        bucket_name: str = DEFAULT_S3_BUCKET,
        aws_region: str = DEFAULT_AWS_REGION,
        queue_url: Optional[str] = None
    ) -> None:
        self.memory_repo = memory_repo or InMemoryHistoryRepository()
        self._s3_client_provider = s3_client_provider
        self._sqs_client_provider = sqs_client_provider
        self._redis_client_provider = redis_client_provider
        self.bucket_name = bucket_name
        self.aws_region = aws_region
        self.queue_url = queue_url

    def get_s3_client(self) -> Any:
        if self._s3_client_provider is not None:
            return self._s3_client_provider()
        return None

    def get_sqs_client(self) -> Any:
        if self._sqs_client_provider is not None:
            return self._sqs_client_provider()
        return None

    async def get_redis_client(self) -> Any:
        if self._redis_client_provider is None:
            return None
        try:
            res = self._redis_client_provider()
            if inspect.isawaitable(res):
                return await res
            return res
        except Exception:
            return None

    def generate_presigned_image_url(
        self,
        s3_image_key: str,
        expires_in: int = PRESIGNED_URL_EXPIRES_IN
    ) -> str:
        """
        Generates a secure AWS S3 pre-signed URL for GET access to the original module image.
        Falls back to a canonical signed URL format if S3 client is unavailable or unconfigured in tests.
        """
        s3 = self.get_s3_client()
        if s3 is not None:
            try:
                url = s3.generate_presigned_url(
                    "get_object",
                    Params={"Bucket": self.bucket_name, "Key": s3_image_key},
                    ExpiresIn=expires_in
                )
                if isinstance(url, str) and url.strip():
                    return url
            except Exception as exc:
                logger.debug(f"S3 generate_presigned_url fallback for '{s3_image_key}': {exc}")

        return (
            f"https://{self.bucket_name}.s3.{self.aws_region}.amazonaws.com/{s3_image_key}"
            f"?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Expires={expires_in}&X-Amz-SignedHeaders=host"
        )

    async def persist_module_inspection(
        self,
        module_data: Dict[str, Any],
        image_bytes: bytes,
        filename: str,
        content_type: str,
        user: Optional[UserRecord] = None,
        scan_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Persists both the raw uploaded module scan image and the complete ModuleResult JSON
        under the user-partitioned S3 keys ONLY when the user is authenticated:
          - users/{user_id}/scans/{scan_id}_{filename}
          - users/{user_id}/reports/{scan_id}_{module_id}.json
        When unauthenticated (user is None), does NOT upload to S3 or SQS; keeps record
        as local-only so it can be persisted locally on the client and synced after login.
        """
        is_authenticated = (
            user is not None
            and bool(getattr(user, "user_id", None))
            and user.user_id != "anonymous"
        )
        user_id = user.user_id if is_authenticated else "anonymous"
        scan_uid = scan_id or str(module_data.get("scan_id") or "").strip() or uuid.uuid4().hex[:12]
        base_module_id = str(module_data.get("module_id") or f"MOD-2026-{scan_uid[:6].upper()}")
        now_iso = str(module_data.get("timestamp") or datetime.now(timezone.utc).isoformat())

        # Reuse existing module_id when the exact same image (content_sha256) is re-uploaded,
        # and only append a scan_id suffix when a different image collides on the same module_id.
        incoming_hash = str(module_data.get("content_sha256") or "").strip()
        existing = await self.memory_repo.get_record(user_id, base_module_id)
        if existing is None and incoming_hash:
            for cand in await self.memory_repo.list_records(user_id):
                if str(cand.get("content_sha256") or "").strip() == incoming_hash:
                    existing = cand
                    base_module_id = str(cand.get("module_id") or base_module_id)
                    break

        if existing is not None and existing.get("scan_id") and existing.get("scan_id") != scan_uid:
            existing_hash = str(existing.get("content_sha256") or "").strip()
            same_content = bool(incoming_hash and existing_hash and incoming_hash == existing_hash)
            same_without_hash = (not incoming_hash or not existing_hash) and (
                str(existing.get("filename") or "") == str(filename or module_data.get("filename") or "")
            )
            if same_content or same_without_hash:
                module_id = str(existing.get("module_id") or base_module_id)
            else:
                module_id = f"{base_module_id}-{scan_uid[:4].upper()}"
        else:
            module_id = base_module_id

        safe_filename = filename or str(module_data.get("filename") or "module.png")

        if not is_authenticated:
            # Unauthenticated mode: DO NOT save to S3 or SQS. Keep local-only metadata.
            module_data["module_id"] = module_id
            module_data["scan_id"] = scan_uid
            module_data["user_id"] = "anonymous"
            module_data["filename"] = safe_filename
            module_data["timestamp"] = now_iso
            module_data["s3_image_key"] = None
            module_data["s3_report_key"] = None
            module_data["persisted_in_s3"] = False
            module_data["storage_scope"] = "local"

            # Cache in ephemeral memory so if the user logs in during this session, raw bytes can be synced
            await self.memory_repo.save_record(
                user_id="anonymous",
                module_id=module_id,
                report=module_data,
                image_bytes=image_bytes,
                content_type=content_type or "image/png"
            )
            return module_data

        image_key, report_key = build_user_partition_keys(
            user_id=user_id,
            scan_id=scan_uid,
            filename=safe_filename,
            module_id=module_id
        )

        presigned = self.generate_presigned_image_url(image_key)

        # Enrich module payload with canonical metadata & S3 keys
        module_data["module_id"] = module_id
        module_data["scan_id"] = scan_uid
        module_data["user_id"] = user_id
        module_data["filename"] = safe_filename
        module_data["timestamp"] = now_iso
        module_data["s3_image_key"] = image_key
        module_data["s3_report_key"] = report_key
        module_data["persisted_in_s3"] = True
        module_data["storage_scope"] = "s3"
        module_data["image_url"] = presigned
        module_data["presigned_url"] = presigned
        module_data["fallback_image_url"] = f"/api/v1/user/history/{module_id}/image"

        # Always store in local fallback repository for Read-Your-Writes and offline resilience
        await self.memory_repo.save_record(
            user_id=user_id,
            module_id=module_id,
            report=module_data,
            image_bytes=image_bytes,
            content_type=content_type or "image/png"
        )

        # Persist to Amazon S3 & notify SQS if client is available
        s3 = self.get_s3_client()
        sqs = self.get_sqs_client()

        if s3 is not None:
            try:
                report_bytes = json.dumps(module_data, indent=2).encode("utf-8")
                if image_bytes:
                    await asyncio.to_thread(
                        s3.put_object,
                        Bucket=self.bucket_name,
                        Key=image_key,
                        Body=image_bytes,
                        ContentType=content_type or "image/png",
                        **SSE_S3_ENCRYPTION_PARAMS,
                    )
                await asyncio.to_thread(
                    s3.put_object,
                    Bucket=self.bucket_name,
                    Key=report_key,
                    Body=report_bytes,
                    ContentType="application/json",
                    **SSE_S3_ENCRYPTION_PARAMS,
                )
            except Exception as aws_err:
                logger.warning(
                    f"AWS S3 persistence fallback for module '{module_id}' (key='{image_key}'): {aws_err}. "
                    f"Inspection preserved in local fallback repository."
                )

        if sqs is not None and self.queue_url:
            try:
                event_payload = build_audit_event_payload(
                    module_data=module_data,
                    image_key=image_key,
                    scan_id=scan_uid,
                    timestamp=now_iso
                )
                await asyncio.to_thread(
                    sqs.send_message,
                    QueueUrl=self.queue_url,
                    MessageBody=json.dumps(event_payload)
                )
            except Exception as sqs_err:
                logger.warning(
                    f"AWS SQS notification fallback for module '{module_id}' (key='{image_key}'): {sqs_err}."
                )

        return module_data

    async def sync_local_modules_to_user(
        self,
        user: UserRecord,
        modules: List[Dict[str, Any]]
    ) -> Tuple[List[Dict[str, Any]], int]:
        """
        Synchronizes locally stored unauthenticated module inspections (including their
        already-processed JSON and image data) to the authenticated user's S3 partition
        without re-running computer vision inference.
        """
        existing_items, _ = await self.list_user_history(user_id=user.user_id, limit=500, offset=0)
        existing_scan_ids = {item.get("scan_id") for item in existing_items if item.get("scan_id")}

        async def _sync_single_module(mod: Dict[str, Any], scan_uid: str) -> None:
            mod_id = str(mod.get("module_id") or f"MOD-2026-{scan_uid[:6].upper()}")
            filename = str(mod.get("filename") or f"{mod_id}.png")

            # 1. Check if raw image bytes are cached in anonymous memory repository
            cached_img = (
                await self.memory_repo.get_image("anonymous", mod_id)
                or await self.memory_repo.get_image("anonymous", scan_uid)
            )
            img_bytes = b""
            ctype = "image/png"
            if cached_img is not None:
                img_bytes, ctype = cached_img
            else:
                # 2. Fallback: decode base64 rectified_image from client payload
                rect_b64 = str(mod.get("rectified_image") or "")
                if rect_b64:
                    try:
                        raw_b64 = rect_b64.split(",", 1)[1] if "," in rect_b64 else rect_b64
                        img_bytes = base64.b64decode(raw_b64)
                    except Exception:
                        img_bytes = b""

            await self.persist_module_inspection(
                module_data=dict(mod),
                image_bytes=img_bytes,
                filename=filename,
                content_type=ctype,
                user=user,
                scan_id=scan_uid
            )
            await self.memory_repo.delete_record("anonymous", mod_id)

        sync_tasks = []
        for mod in modules or []:
            if not isinstance(mod, dict):
                continue
            raw_scan = str(mod.get("scan_id") or "").strip().replace("\\", "/")
            scan_uid = _SAFE_FILENAME_RE.sub("_", raw_scan).strip("._") or uuid.uuid4().hex[:12]
            if scan_uid in existing_scan_ids:
                continue
            existing_scan_ids.add(scan_uid)
            sync_tasks.append(_sync_single_module(mod, scan_uid))

        if sync_tasks:
            await asyncio.gather(*sync_tasks)

        return await self.list_user_history(user_id=user.user_id, limit=100, offset=0)

    def _enrich_with_urls(self, record: Dict[str, Any]) -> Dict[str, Any]:
        enriched = dict(record)
        s3_image_key = enriched.get("s3_image_key") or ""
        module_id = enriched.get("module_id") or ""
        presigned = self.generate_presigned_image_url(s3_image_key) if s3_image_key else ""
        enriched["image_url"] = presigned
        enriched["presigned_url"] = presigned
        enriched["fallback_image_url"] = f"/api/v1/user/history/{module_id}/image" if module_id else None
        return enriched

    async def list_user_history(
        self,
        user_id: str,
        limit: int = 50,
        offset: int = 0
    ) -> Tuple[List[Dict[str, Any]], int]:
        """
        Lists past module inspections for a specific user_id, sorted by timestamp descending.
        Combines any records discovered in S3 under users/{user_id}/reports/ with the
        Read-Your-Writes local repository and generates fresh pre-signed S3 URLs.
        """
        records_by_key: Dict[str, Dict[str, Any]] = {}
        seen_scan_ids: set = set()
        seen_content_hashes: Dict[str, str] = {}

        def _merge_history_record(rec: Dict[str, Any]) -> Tuple[Optional[str], bool]:
            """
            Deduplicates history entries by scan_id and content_sha256 (or identical module_id
            without conflicting content_sha256) so re-uploading the same image updates the
            existing entry instead of spawning suffixed clones in the sidebar/history.
            Returns (resolved_module_id, is_new_or_fresher).
            """
            mid = str(rec.get("module_id") or "").strip()
            sid = str(rec.get("scan_id") or "").strip()
            chash = str(rec.get("content_sha256") or "").strip()
            if not mid:
                return None, False
            if sid and sid in seen_scan_ids:
                return None, False

            # Deduplicate identical image content by content_sha256
            if chash and chash in seen_content_hashes:
                existing_mid = seen_content_hashes[chash]
                existing_rec = records_by_key.get(existing_mid)
                if existing_rec is not None:
                    if str(rec.get("timestamp") or "") > str(existing_rec.get("timestamp") or ""):
                        updated = dict(rec)
                        updated["module_id"] = existing_mid
                        records_by_key[existing_mid] = updated
                        if sid:
                            seen_scan_ids.add(sid)
                        return existing_mid, True
                    if sid:
                        seen_scan_ids.add(sid)
                    return None, False

            if mid in records_by_key:
                existing_rec = records_by_key[mid]
                existing_sid = str(existing_rec.get("scan_id") or "").strip()
                existing_hash = str(existing_rec.get("content_sha256") or "").strip()
                same_content = bool(chash and existing_hash and chash == existing_hash)
                distinct_content = bool(chash and existing_hash and chash != existing_hash)
                if not distinct_content and (same_content or not existing_hash or not chash):
                    if str(rec.get("timestamp") or "") > str(existing_rec.get("timestamp") or ""):
                        updated = dict(rec)
                        updated["module_id"] = mid
                        records_by_key[mid] = updated
                        if sid:
                            seen_scan_ids.add(sid)
                        if chash:
                            seen_content_hashes[chash] = mid
                        return mid, True
                    if sid:
                        seen_scan_ids.add(sid)
                    return None, False
                if sid and existing_sid and existing_sid != sid:
                    mid = f"{mid}-{sid[:4].upper()}"
                    rec["module_id"] = mid

            records_by_key[mid] = rec
            if sid:
                seen_scan_ids.add(sid)
            if chash:
                seen_content_hashes[chash] = mid
            return mid, True

        # 1. Load from local Read-Your-Writes store
        local_records = await self.memory_repo.list_records(user_id)
        for rec in local_records:
            _merge_history_record(rec)

        # 1.5 Reconcile completed modules from user's asynchronous batches (Redis / memory fallback)
        # Ensures browser-close -> background worker completion -> reopen restores history even without S3
        batch_sources: Dict[str, Dict[str, Any]] = {}
        for b in await self.memory_repo.list_batches(user_id):
            bid = b.get("batch_id")
            if bid:
                batch_sources[bid] = self._pick_fresher_batch(batch_sources.get(bid), b)
        try:
            from node2_worker.sqs_task_consumer import _SHARED_LOCAL_BATCH_STORE
            for bid, b in list(_SHARED_LOCAL_BATCH_STORE.items()):
                if b.get("user_id") == user_id:
                    batch_sources[bid] = self._pick_fresher_batch(batch_sources.get(bid), json.loads(json.dumps(b)))
        except Exception:
            pass
        redis_client = await self.get_redis_client()
        if redis_client is not None:
            try:
                user_bids: set = set(batch_sources.keys())
                if hasattr(redis_client, "smembers"):
                    raw_bids = await redis_client.smembers(f"luminapv:user:{user_id}:batches") or []
                    for rb in raw_bids:
                        user_bids.add(rb.decode("utf-8") if isinstance(rb, (bytes, bytearray)) else str(rb))
                for bid in list(user_bids):
                    raw_b = await redis_client.get(f"luminapv:batch:{bid}")
                    if raw_b:
                        r_batch = json.loads(raw_b.decode("utf-8") if isinstance(raw_b, (bytes, bytearray)) else raw_b)
                        if isinstance(r_batch, dict) and r_batch.get("user_id") == user_id:
                            batch_sources[bid] = self._pick_fresher_batch(batch_sources.get(bid), r_batch)
            except Exception as rb_exc:
                logger.debug(f"Redis batch history reconciliation fallback for '{user_id}': {rb_exc}")

        for b in batch_sources.values():
            b_ts = str(b.get("updated_at") or b.get("created_at") or "")
            b_id = b.get("batch_id")
            for mod in list(b.get("results") or b.get("modules") or []):
                if not isinstance(mod, dict):
                    continue
                mid = str(mod.get("module_id") or "").strip()
                sid = str(mod.get("scan_id") or "").strip()
                if not mid:
                    continue
                if await self.memory_repo.is_deleted(user_id, mid, sid):
                    continue
                if sid and sid in seen_scan_ids:
                    continue
                rec = dict(mod)
                rec.setdefault("user_id", user_id)
                if b_ts and not rec.get("timestamp"):
                    rec["timestamp"] = b_ts
                if b_id and not rec.get("batch_id"):
                    rec["batch_id"] = b_id
                resolved_mid, changed = _merge_history_record(rec)
                if changed and resolved_mid:
                    await self.memory_repo.save_record(
                        user_id=user_id,
                        module_id=resolved_mid,
                        report=records_by_key[resolved_mid],
                    )

        # 2. Attempt to list from S3 under users/{user_id}/reports/ if S3 client is configured
        s3_total_reports = 0
        s3 = self.get_s3_client()
        if s3 is not None:
            safe_uid = _sanitize_user_id(user_id) or "anonymous"
            prefix = f"users/{safe_uid}/reports/"
            try:
                all_s3_objs: List[Dict[str, Any]] = []
                next_token: Optional[str] = None
                while True:
                    list_kwargs: Dict[str, Any] = {
                        "Bucket": self.bucket_name,
                        "Prefix": prefix,
                    }
                    if next_token:
                        list_kwargs["ContinuationToken"] = next_token
                    list_resp = await asyncio.to_thread(s3.list_objects_v2, **list_kwargs)
                    if not isinstance(list_resp, dict):
                        break
                    contents = list_resp.get("Contents")
                    if isinstance(contents, list):
                        for obj in contents:
                            key_str = obj.get("Key") if isinstance(obj, dict) else None
                            if isinstance(key_str, str) and key_str.endswith(".json"):
                                all_s3_objs.append(obj)
                    if list_resp.get("IsTruncated") and list_resp.get("NextContinuationToken"):
                        next_token = str(list_resp["NextContinuationToken"])
                    else:
                        break

                if all_s3_objs:
                    def _hist_obj_sort_key(obj: Dict[str, Any]) -> Tuple[str, str]:
                        lm = obj.get("LastModified")
                        lm_str = lm.isoformat() if hasattr(lm, "isoformat") else str(lm or "")
                        return (lm_str, str(obj.get("Key") or ""))

                    sorted_objs = sorted(all_s3_objs, key=_hist_obj_sort_key, reverse=True)
                    report_keys = [str(o["Key"]) for o in sorted_objs]
                    s3_total_reports = len(set(report_keys))
                    target_keys = report_keys[:offset + limit] if limit > 0 else report_keys

                    s3_sem = asyncio.Semaphore(16)

                    def _read_s3_json_sync(key: str) -> Optional[Dict[str, Any]]:
                        get_resp = s3.get_object(Bucket=self.bucket_name, Key=key)
                        body_stream = get_resp.get("Body") if isinstance(get_resp, dict) else None
                        if body_stream and hasattr(body_stream, "read"):
                            try:
                                raw_bytes = body_stream.read()
                                if isinstance(raw_bytes, (bytes, bytearray)):
                                    return json.loads(raw_bytes.decode("utf-8"))
                                if isinstance(raw_bytes, str):
                                    return json.loads(raw_bytes)
                            finally:
                                if hasattr(body_stream, "close"):
                                    body_stream.close()
                        return None

                    async def fetch_single_s3_report(key: str) -> Optional[Dict[str, Any]]:
                        async with s3_sem:
                            try:
                                s3_rec = await asyncio.to_thread(_read_s3_json_sync, key)
                                if isinstance(s3_rec, dict) and s3_rec.get("user_id", user_id) == user_id:
                                    return s3_rec
                            except Exception as item_exc:
                                logger.debug(f"Skipping unreadable S3 report '{key}': {item_exc}")
                            return None

                    fetched_reports = await asyncio.gather(*[fetch_single_s3_report(k) for k in target_keys])
                    for s3_rec in fetched_reports:
                        if s3_rec:
                            resolved_mid, changed = _merge_history_record(s3_rec)
                            if changed and resolved_mid:
                                await self.memory_repo.save_record(
                                    user_id=user_id,
                                    module_id=resolved_mid,
                                    report=records_by_key[resolved_mid],
                                )
            except Exception as list_exc:
                logger.debug(f"S3 list_objects_v2 fallback for user '{user_id}': {list_exc}")

        all_records = list(records_by_key.values())
        all_records.sort(key=lambda r: str(r.get("timestamp", "")), reverse=True)
        total = max(len(all_records), s3_total_reports)

        sliced = all_records[offset: offset + limit] if limit > 0 else all_records[offset:]
        enriched_items = [self._enrich_with_urls(item) for item in sliced]
        return enriched_items, total

    async def get_user_module_detail(self, user_id: str, module_id: str) -> Optional[Dict[str, Any]]:
        """
        Fetches the full ModuleResult inspection payload (including cell bounding boxes and defect classes)
        for the authenticated user.
        """
        rec = await self.memory_repo.get_record(user_id, module_id)
        if rec is not None:
            return self._enrich_with_urls(rec)

        # Fallback: scan S3 reports for this user if not cached in memory
        items, _ = await self.list_user_history(user_id=user_id, limit=500, offset=0)
        for item in items:
            if item.get("module_id") == module_id or item.get("scan_id") == module_id:
                return item
        return None

    async def delete_user_module(self, user_id: str, module_id: str) -> Optional[Dict[str, Any]]:
        """
        Deletes a module inspection record from both the local repository and S3.
        """
        removed = await self.memory_repo.delete_record(user_id, module_id)
        if removed is None:
            detail = await self.get_user_module_detail(user_id, module_id)
            if detail is not None:
                removed = detail
                await self.memory_repo.delete_record(user_id, detail.get("module_id", module_id))
        s3 = self.get_s3_client()
        if removed and s3 is not None:
            for key_field in ("s3_report_key", "s3_image_key"):
                s3_key = removed.get(key_field)
                if s3_key:
                    try:
                        await asyncio.to_thread(
                            s3.delete_object,
                            Bucket=self.bucket_name,
                            Key=s3_key
                        )
                    except Exception as del_exc:
                        logger.debug(f"S3 delete_object fallback for '{s3_key}': {del_exc}")
        return removed

    def _compute_batch_summary(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        total_m = len(results)
        defective_count = sum(1 for m in results if m.get("status") == "FAIL")
        batch_failure_pct = round((defective_count / float(total_m)) * 100.0, 1) if total_m > 0 else 0.0
        total_damage = sum(float(m.get("module_damage_percentage", 0.0)) for m in results)
        avg_damage = round(total_damage / float(total_m), 1) if total_m > 0 else 0.0
        return {
            "total_modules": total_m,
            "defective_modules_count": defective_count,
            "batch_failure_percentage": batch_failure_pct,
            "average_cell_degradation_percentage": avg_damage,
        }

    def _batch_rank(self, b: Dict[str, Any]) -> Tuple[int, int, str]:
        done = int(b.get("completed_modules", 0)) + int(b.get("failed_modules", 0))
        is_final = 1 if str(b.get("status", "")).upper() in ("COMPLETED", "COMPLETED_WITH_ERRORS") else 0
        upd = str(b.get("updated_at") or b.get("created_at") or "")
        return (done, is_final, upd)

    def _pick_fresher_batch(self, existing: Optional[Dict[str, Any]], candidate: Dict[str, Any]) -> Dict[str, Any]:
        if existing is None:
            return candidate
        return candidate if self._batch_rank(candidate) >= self._batch_rank(existing) else existing

    def _normalize_batch_payload(self, user_id: str, raw_batch: Dict[str, Any]) -> Dict[str, Any]:
        item = dict(raw_batch)
        raw_mods = list(item.get("modules") or item.get("results") or [])
        enriched_mods = [self._enrich_with_urls(m) for m in raw_mods if isinstance(m, dict)]
        item["modules"] = enriched_mods
        item["results"] = enriched_mods
        item["batch_summary"] = item.get("batch_summary") or self._compute_batch_summary(enriched_mods)
        item["s3_batch_key"] = item.get("s3_batch_key") or build_user_batch_key(
            user_id, str(item.get("batch_id", "batch"))
        )
        return item

    async def save_user_batch(self, user_id: str, batch_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Persists a batch summary + module list under users/{user_id}/batches/{batch_id}.json."""
        uid = (user_id or "").strip()
        if not uid or uid == "anonymous":
            return None
        batch_id = str(batch_data.get("batch_id") or "").strip()
        if not batch_id:
            return None

        results = list(batch_data.get("results") or batch_data.get("modules") or [])
        enriched_modules = [self._enrich_with_urls(m) for m in results if isinstance(m, dict)]
        record = {
            "batch_id": batch_id,
            "user_id": uid,
            "status": batch_data.get("status", "PROCESSING"),
            "total_modules": int(batch_data.get("total_modules", len(enriched_modules))),
            "completed_modules": int(batch_data.get("completed_modules", 0)),
            "failed_modules": int(batch_data.get("failed_modules", 0)),
            "created_at": batch_data.get("created_at") or datetime.now(timezone.utc).isoformat(),
            "updated_at": batch_data.get("updated_at") or datetime.now(timezone.utc).isoformat(),
            "s3_batch_key": build_user_batch_key(uid, batch_id),
            "batch_summary": batch_data.get("batch_summary") or self._compute_batch_summary(enriched_modules),
            "modules": enriched_modules,
            "results": enriched_modules,
        }
        await self.memory_repo.save_batch(uid, record)

        s3 = self.get_s3_client()
        if s3 is not None:
            try:
                await asyncio.to_thread(
                    s3.put_object,
                    Bucket=self.bucket_name,
                    Key=record["s3_batch_key"],
                    Body=json.dumps(record, indent=2).encode("utf-8"),
                    ContentType="application/json",
                    **SSE_S3_ENCRYPTION_PARAMS,
                )
            except Exception as exc:
                logger.warning(f"S3 save_user_batch fallback for '{batch_id}': {exc}")
        return record

    async def list_user_batches(
        self,
        user_id: str,
        limit: int = 50,
        offset: int = 0
    ) -> Tuple[List[Dict[str, Any]], int]:
        """Lists persisted inspection batches for an authenticated user_id reconciled across memory, Redis and S3."""
        batches_by_id: Dict[str, Dict[str, Any]] = {}

        for b in await self.memory_repo.list_batches(user_id):
            bid = b.get("batch_id")
            if bid:
                batches_by_id[bid] = self._pick_fresher_batch(batches_by_id.get(bid), b)

        try:
            from node2_worker.sqs_task_consumer import _SHARED_LOCAL_BATCH_STORE
            for bid, b in list(_SHARED_LOCAL_BATCH_STORE.items()):
                if b.get("user_id") == user_id:
                    batches_by_id[bid] = self._pick_fresher_batch(batches_by_id.get(bid), json.loads(json.dumps(b)))
        except Exception:
            pass

        redis_client = await self.get_redis_client()
        if redis_client is not None:
            try:
                user_bids: set = set()
                if hasattr(redis_client, "smembers"):
                    raw_bids = await redis_client.smembers(f"luminapv:user:{user_id}:batches") or []
                    for rb in raw_bids:
                        user_bids.add(rb.decode("utf-8") if isinstance(rb, (bytes, bytearray)) else str(rb))
                user_bids.update(batches_by_id.keys())
                for bid in list(user_bids):
                    raw_b = await redis_client.get(f"luminapv:batch:{bid}")
                    if raw_b:
                        r_batch = json.loads(raw_b.decode("utf-8") if isinstance(raw_b, (bytes, bytearray)) else raw_b)
                        if isinstance(r_batch, dict) and r_batch.get("user_id") == user_id:
                            batches_by_id[bid] = self._pick_fresher_batch(batches_by_id.get(bid), r_batch)
            except Exception as exc:
                logger.debug(f"Redis list_user_batches reconciliation fallback for '{user_id}': {exc}")

        s3 = self.get_s3_client()
        if s3 is not None:
            safe_uid = _sanitize_user_id(user_id) or "anonymous"
            prefix = f"users/{safe_uid}/batches/"
            try:
                all_s3_objs: List[Dict[str, Any]] = []
                continuation_token: Optional[str] = None
                while True:
                    list_kwargs: Dict[str, Any] = {
                        "Bucket": self.bucket_name,
                        "Prefix": prefix,
                    }
                    if continuation_token is not None:
                        list_kwargs["ContinuationToken"] = continuation_token
                    list_resp = await asyncio.to_thread(
                        s3.list_objects_v2,
                        **list_kwargs,
                    )
                    if not isinstance(list_resp, dict):
                        break
                    contents = list_resp.get("Contents")
                    if isinstance(contents, list):
                        all_s3_objs.extend(contents)
                    if list_resp.get("IsTruncated") and list_resp.get("NextContinuationToken"):
                        continuation_token = list_resp["NextContinuationToken"]
                    else:
                        break

                if all_s3_objs:
                    def _obj_sort_key(obj: Dict[str, Any]) -> Tuple[str, str]:
                        lm = obj.get("LastModified")
                        lm_str = lm.isoformat() if hasattr(lm, "isoformat") else str(lm or "")
                        return (lm_str, str(obj.get("Key") or ""))

                    sorted_objs = sorted(
                        [o for o in all_s3_objs if isinstance(o.get("Key"), str) and o["Key"].endswith(".json")],
                        key=_obj_sort_key,
                        reverse=True,
                    )
                    keys = [o["Key"] for o in sorted_objs][:max(limit + offset, 200)]
                    batch_sem = asyncio.Semaphore(16)

                    def _read_s3_batch_sync(key: str) -> Optional[Dict[str, Any]]:
                        resp = s3.get_object(Bucket=self.bucket_name, Key=key)
                        body_stream = resp.get("Body") if isinstance(resp, dict) else None
                        if body_stream and hasattr(body_stream, "read"):
                            try:
                                raw = body_stream.read()
                                return json.loads(raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw)
                            finally:
                                close_fn = getattr(body_stream, "close", None)
                                if callable(close_fn):
                                    try:
                                        close_fn()
                                    except Exception:
                                        pass
                        return None

                    async def _fetch_s3_batch(key: str) -> Optional[Dict[str, Any]]:
                        async with batch_sem:
                            try:
                                return await asyncio.to_thread(_read_s3_batch_sync, key)
                            except Exception:
                                return None

                    fetched_batches = await asyncio.gather(*[_fetch_s3_batch(k) for k in keys])
                    for s3_b in fetched_batches:
                        if isinstance(s3_b, dict):
                            bid = s3_b.get("batch_id")
                            if bid and s3_b.get("user_id", user_id) == user_id:
                                merged = self._pick_fresher_batch(batches_by_id.get(bid), s3_b)
                                batches_by_id[bid] = merged
                                await self.memory_repo.save_batch(user_id, merged)
            except Exception as exc:
                logger.debug(f"S3 list_user_batches fallback for '{user_id}': {exc}")

        all_batches = list(batches_by_id.values())
        all_batches.sort(key=lambda b: str(b.get("updated_at") or b.get("created_at") or ""), reverse=True)
        total = len(all_batches)
        sliced = all_batches[offset: offset + limit] if limit > 0 else all_batches[offset:]
        enriched_list = [self._normalize_batch_payload(user_id, b) for b in sliced]
        return enriched_list, total

    async def get_user_batch_detail(self, user_id: str, batch_id: str) -> Optional[Dict[str, Any]]:
        candidate: Optional[Dict[str, Any]] = await self.memory_repo.get_batch(user_id, batch_id)

        try:
            from node2_worker.sqs_task_consumer import _SHARED_LOCAL_BATCH_STORE
            shared_b = _SHARED_LOCAL_BATCH_STORE.get(batch_id)
            if shared_b and shared_b.get("user_id") == user_id:
                candidate = self._pick_fresher_batch(candidate, json.loads(json.dumps(shared_b)))
        except Exception:
            pass

        redis_client = await self.get_redis_client()
        if redis_client is not None:
            try:
                raw_b = await redis_client.get(f"luminapv:batch:{batch_id}")
                if raw_b:
                    r_batch = json.loads(raw_b.decode("utf-8") if isinstance(raw_b, (bytes, bytearray)) else raw_b)
                    if isinstance(r_batch, dict) and r_batch.get("user_id") == user_id:
                        candidate = self._pick_fresher_batch(candidate, r_batch)
            except Exception:
                pass

        s3 = self.get_s3_client()
        if s3 is not None:
            direct_key = build_user_batch_key(user_id, batch_id)
            try:
                def _read_batch_sync() -> Optional[Dict[str, Any]]:
                    resp = s3.get_object(Bucket=self.bucket_name, Key=direct_key)
                    body_stream = resp.get("Body") if isinstance(resp, dict) else None
                    if body_stream and hasattr(body_stream, "read"):
                        try:
                            raw = body_stream.read()
                            return json.loads(raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw)
                        finally:
                            if hasattr(body_stream, "close"):
                                body_stream.close()
                    return None

                s3_b = await asyncio.to_thread(_read_batch_sync)
                if isinstance(s3_b, dict) and s3_b.get("user_id", user_id) == user_id:
                    candidate = self._pick_fresher_batch(candidate, s3_b)
            except Exception:
                pass

        if candidate is None:
            return None
        normalized = self._normalize_batch_payload(user_id, candidate)
        await self.memory_repo.save_batch(user_id, normalized)
        return normalized


# Singleton History Repository & Service (wired to main gateway S3/SQS clients)
history_memory_repository = InMemoryHistoryRepository()
history_service = UserHistoryService(
    memory_repo=history_memory_repository,
    bucket_name=DEFAULT_S3_BUCKET,
    aws_region=DEFAULT_AWS_REGION
)


def get_history_service() -> UserHistoryService:
    return history_service


# -----------------------------------------------------------------------------
# FastAPI Router: /api/v1/user/history
# -----------------------------------------------------------------------------
history_router = APIRouter(tags=["User History & Gallery"])


@history_router.get(
    "/api/v1/user/history",
    response_model=UserHistoryListResponse,
    status_code=status.HTTP_200_OK,
    summary="List authenticated operator's past module inspections with S3 pre-signed image URLs"
)
async def get_user_history(
    limit: int = Query(default=50, ge=1, le=500, description="Max number of history items to return"),
    offset: int = Query(default=0, ge=0, description="Pagination offset"),
    user_id: Optional[str] = Query(default=None, description="Optional target user_id (requires admin/auditor)"),
    current_user: UserRecord = Depends(require_scopes("history:read")),
    service: UserHistoryService = Depends(get_history_service)
):
    target_user_id = current_user.user_id
    if user_id and user_id.strip() and user_id.strip() != current_user.user_id:
        if "history:read_all" not in get_role_scopes(current_user.role):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Acesso negado (anti-IDOR): você só pode consultar seu próprio histórico."
            )
        target_user_id = user_id.strip()

    items, total = await service.list_user_history(
        user_id=target_user_id,
        limit=limit,
        offset=offset
    )
    return UserHistoryListResponse(
        user_id=target_user_id,
        total=total,
        limit=limit,
        offset=offset,
        items=items,
        history=items
    )


@history_router.post(
    "/api/v1/user/history/sync",
    response_model=UserHistoryListResponse,
    status_code=status.HTTP_200_OK,
    summary="Sync locally processed unauthenticated inspections to the authenticated user's S3 bucket"
)
async def sync_user_history(
    payload: SyncHistoryRequest,
    current_user: UserRecord = Depends(require_scopes("history:write")),
    service: UserHistoryService = Depends(get_history_service)
):
    items, total = await service.sync_local_modules_to_user(
        user=current_user,
        modules=payload.modules
    )
    return UserHistoryListResponse(
        user_id=current_user.user_id,
        total=total,
        limit=100,
        offset=0,
        items=items,
        history=items
    )


@history_router.get(
    "/api/v1/user/history/{module_id}",
    status_code=status.HTTP_200_OK,
    summary="Fetch full detailed inspection report for a historical module scan"
)
async def get_user_history_detail(
    module_id: str,
    current_user: UserRecord = Depends(require_scopes("history:read")),
    service: UserHistoryService = Depends(get_history_service)
):
    detail = await service.get_user_module_detail(
        user_id=current_user.user_id,
        module_id=module_id
    )
    if detail is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Inspeção '{module_id}' não encontrada no histórico do operador."
        )
    return detail


@history_router.delete(
    "/api/v1/user/history/{module_id}",
    status_code=status.HTTP_200_OK,
    summary="Delete a module inspection from the authenticated operator's history"
)
async def delete_user_history_item(
    module_id: str,
    current_user: UserRecord = Depends(require_scopes("history:write")),
    service: UserHistoryService = Depends(get_history_service)
):
    removed = await service.delete_user_module(
        user_id=current_user.user_id,
        module_id=module_id
    )
    if removed is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Inspeção '{module_id}' não encontrada no histórico do operador."
        )
    return {
        "status": "deleted",
        "module_id": removed.get("module_id", module_id),
        "user_id": current_user.user_id,
        "s3_image_key": removed.get("s3_image_key"),
        "s3_report_key": removed.get("s3_report_key")
    }


@history_router.get(
    "/api/v1/user/history/{module_id}/image",
    status_code=status.HTTP_200_OK,
    summary="Serve raw module scan image from local fallback or S3"
)
async def get_user_history_image(
    module_id: str,
    current_user: UserRecord = Depends(get_current_active_user),
    service: UserHistoryService = Depends(get_history_service)
):
    cached = await service.memory_repo.get_image(current_user.user_id, module_id)
    if cached is not None:
        img_bytes, ctype = cached
        return Response(content=img_bytes, media_type=ctype or "image/png")

    detail = await service.get_user_module_detail(current_user.user_id, module_id)
    if detail and detail.get("s3_image_key"):
        s3 = service.get_s3_client()
        if s3 is not None:
            s3_key = str(detail["s3_image_key"])
            lower_key = s3_key.lower()
            inferred_ctype = (
                "image/webp" if lower_key.endswith(".webp")
                else "image/jpeg" if lower_key.endswith((".jpg", ".jpeg"))
                else "image/tiff" if lower_key.endswith((".tif", ".tiff"))
                else "image/png"
            )
            try:
                def _read_image_sync() -> Optional[Tuple[bytes, str]]:
                    resp = s3.get_object(Bucket=service.bucket_name, Key=s3_key)
                    body = resp.get("Body") if isinstance(resp, dict) else None
                    resp_ctype = resp.get("ContentType") if isinstance(resp, dict) else None
                    media_type = (
                        resp_ctype
                        if isinstance(resp_ctype, str) and resp_ctype.startswith("image/")
                        else inferred_ctype
                    )
                    if body and hasattr(body, "read"):
                        try:
                            raw = body.read()
                            if isinstance(raw, (bytes, bytearray)):
                                return bytes(raw), media_type
                        finally:
                            if hasattr(body, "close"):
                                body.close()
                    return None

                img_res = await asyncio.to_thread(_read_image_sync)
                if img_res is not None:
                    return Response(content=img_res[0], media_type=img_res[1])
            except Exception:
                pass

    if detail and detail.get("rectified_image"):
        try:
            rect_b64 = str(detail["rectified_image"])
            raw_b64 = rect_b64.split(",", 1)[1] if "," in rect_b64 else rect_b64
            img_bytes = base64.b64decode(raw_b64)
            is_jpeg = rect_b64.lower().startswith("data:image/jpeg") or img_bytes.startswith(b"\xff\xd8\xff")
            return Response(content=img_bytes, media_type="image/jpeg" if is_jpeg else "image/png")
        except Exception:
            pass

    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"Imagem da inspeção '{module_id}' não disponível."
    )


@history_router.get(
    "/api/v1/user/batches",
    status_code=status.HTTP_200_OK,
    summary="List authenticated operator's persisted inspection batches with pre-signed URLs"
)
async def get_user_batches(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    current_user: UserRecord = Depends(get_current_active_user),
    service: UserHistoryService = Depends(get_history_service),
):
    batches, total = await service.list_user_batches(
        user_id=current_user.user_id,
        limit=limit,
        offset=offset,
    )
    return {
        "user_id": current_user.user_id,
        "total": total,
        "limit": limit,
        "offset": offset,
        "batches": batches,
    }


@history_router.get(
    "/api/v1/user/batches/{batch_id}",
    status_code=status.HTTP_200_OK,
    summary="Fetch a specific persisted inspection batch belonging to the authenticated operator"
)
async def get_user_batch_by_id(
    batch_id: str,
    current_user: UserRecord = Depends(get_current_active_user),
    service: UserHistoryService = Depends(get_history_service),
):
    detail = await service.get_user_batch_detail(current_user.user_id, batch_id)
    if detail is not None:
        return detail

    # Anti-IDOR ownership check across repository, Redis, and shared batch store
    owner_uid = await service.memory_repo.find_batch_owner(batch_id)
    if owner_uid is None:
        redis_client = await service.get_redis_client()
        if redis_client is not None:
            try:
                raw_b = await redis_client.get(f"luminapv:batch:{batch_id}")
                if raw_b:
                    r_batch = json.loads(raw_b.decode("utf-8") if isinstance(raw_b, (bytes, bytearray)) else raw_b)
                    uid_cand = r_batch.get("user_id")
                    if uid_cand not in (None, "", "anonymous"):
                        owner_uid = uid_cand
            except Exception:
                pass
    if owner_uid is None:
        try:
            from node2_worker.sqs_task_consumer import _SHARED_LOCAL_BATCH_STORE
            shared_b = _SHARED_LOCAL_BATCH_STORE.get(batch_id)
            if shared_b and shared_b.get("user_id") not in (None, "", "anonymous"):
                owner_uid = shared_b.get("user_id")
        except Exception:
            pass

    if owner_uid and owner_uid != current_user.user_id:
        if (current_user.role or "").strip().lower() in ("admin", "auditor"):
            admin_detail = await service.get_user_batch_detail(owner_uid, batch_id)
            if admin_detail is not None:
                return admin_detail
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Acesso negado: este lote pertence a outro operador."
        )

    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"Lote '{batch_id}' não encontrado para o operador autenticado."
    )

