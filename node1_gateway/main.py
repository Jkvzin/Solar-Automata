"""
Node 1: API Gateway & Orchestrator Service (FastAPI)
===================================================
Author: Principal Distributed Systems Engineer & Senior Computer Vision Architect
Role:
- Serves the LuminaPV operator diagnostic console ('luminapv-el-console.html') at GET /
- Ingests bulk module image uploads via POST /api/v1/analyze/bulk
- Dispatches parallel HTTP multipart requests to Node 2 (Worker) using httpx.AsyncClient + asyncio.gather
- Aggregates individual module telemetry into the consolidated batch summary
- Proxies/serves static fixtures for sample loading
"""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import re
import socket
import time
from typing import Any, Dict, List, Optional, Annotated, Tuple
import uuid

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
import httpx
from pydantic import BaseModel, Field
import redis.asyncio as aioredis

try:
    from node1_gateway.auth import (
        SSE_S3_ENCRYPTION_PARAMS,
        UserRecord,
        UserRepository,
        auth_router,
        close_auth_redis_client,
        get_current_user,
        get_role_scopes,
        get_user_repository,
        has_scope,
        log_oauth_startup_diagnostics,
        require_roles,
        require_scopes,
        set_auth_redis_client,
        to_public_dto,
        verify_optional_or_enforced_auth,
    )
    from node1_gateway.history import history_router, history_service, sanitize_filename
    from node1_gateway.security import (
        LUMINAPV_ENV,
        SecurityHeadersMiddleware,
        SSE_S3_ENCRYPTION_PARAMS as _SEC_SSE_PARAMS,
        get_allowed_origins,
        get_internal_service_headers,
        mask_url_credentials,
    )
    from node1_gateway.sqs_audit_consumer import sqs_consumer, SQSAuditConsumer
    from node1_gateway.observability import (
        LOGS_REDIS_KEY,
        LOGS_RING_BUFFER_SIZE,
        METRICS_WORKERS_HASH_KEY,
        configure_structured_logging,
        correlation_context,
        emit_event,
        filter_log_entries,
        format_prometheus_metrics,
        get_correlation_id,
        metrics_collector,
        new_correlation_id,
        ring_buffer_handler,
        sanitize_correlation_id,
    )
except ImportError:
    from auth import (
        SSE_S3_ENCRYPTION_PARAMS,
        UserRecord,
        UserRepository,
        auth_router,
        close_auth_redis_client,
        get_current_user,
        get_role_scopes,
        get_user_repository,
        has_scope,
        log_oauth_startup_diagnostics,
        require_roles,
        require_scopes,
        set_auth_redis_client,
        to_public_dto,
        verify_optional_or_enforced_auth,
    )
    from history import history_router, history_service, sanitize_filename
    from security import (
        LUMINAPV_ENV,
        SecurityHeadersMiddleware,
        SSE_S3_ENCRYPTION_PARAMS as _SEC_SSE_PARAMS,
        get_allowed_origins,
        get_internal_service_headers,
        mask_url_credentials,
    )
    from sqs_audit_consumer import sqs_consumer, SQSAuditConsumer
    from observability import (
        LOGS_REDIS_KEY,
        LOGS_RING_BUFFER_SIZE,
        METRICS_WORKERS_HASH_KEY,
        configure_structured_logging,
        correlation_context,
        emit_event,
        filter_log_entries,
        format_prometheus_metrics,
        get_correlation_id,
        metrics_collector,
        new_correlation_id,
        ring_buffer_handler,
        sanitize_correlation_id,
    )

try:
    from node2_worker.active_learning import active_learning_collector as _local_active_learning_collector
except ImportError:
    try:
        from active_learning import active_learning_collector as _local_active_learning_collector
    except ImportError:
        _local_active_learning_collector = None

try:
    from node2_worker.sqs_task_consumer import (
        _SHARED_LOCAL_RAW_STORAGE,
        _SHARED_LOCAL_TASK_QUEUE,
        _SHARED_LOCAL_BATCH_STORE,
        _SHARED_LOCAL_PROCESSING_QUEUES,
        _SHARED_LOCAL_INFLIGHT_TASKS,
        _SHARED_LOCAL_DLQ,
        _SHARED_LOCAL_QUEUE_METRICS,
        _SHARED_LOCK,
        TASK_QUEUE_KEY,
        INFLIGHT_KEY_PREFIX,
        DLQ_KEY,
        RECOVERED_TASKS_COUNTER_KEY,
    )
except ImportError:
    try:
        from sqs_task_consumer import (
            _SHARED_LOCAL_RAW_STORAGE,
            _SHARED_LOCAL_TASK_QUEUE,
            _SHARED_LOCAL_BATCH_STORE,
            _SHARED_LOCAL_PROCESSING_QUEUES,
            _SHARED_LOCAL_INFLIGHT_TASKS,
            _SHARED_LOCAL_DLQ,
            _SHARED_LOCAL_QUEUE_METRICS,
            _SHARED_LOCK,
            TASK_QUEUE_KEY,
            INFLIGHT_KEY_PREFIX,
            DLQ_KEY,
            RECOVERED_TASKS_COUNTER_KEY,
        )
    except ImportError:
        _SHARED_LOCAL_RAW_STORAGE = {}
        _SHARED_LOCAL_TASK_QUEUE = []
        _SHARED_LOCAL_BATCH_STORE = {}
        _SHARED_LOCAL_PROCESSING_QUEUES = {}
        _SHARED_LOCAL_INFLIGHT_TASKS = {}
        _SHARED_LOCAL_DLQ = []
        _SHARED_LOCAL_QUEUE_METRICS = {"recovered_tasks_count": 0}
        _SHARED_LOCK = asyncio.Lock()
        TASK_QUEUE_KEY = "luminapv:queue:tasks"
        INFLIGHT_KEY_PREFIX = "luminapv:task:inflight"
        DLQ_KEY = "luminapv:queue:dlq"
        RECOVERED_TASKS_COUNTER_KEY = "luminapv:queue:metrics:recovered_tasks"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [node1-gateway] %(message)s"
)
logger = logging.getLogger("node1_gateway")
configure_structured_logging("node1_gateway", "gateway-1")

# -----------------------------------------------------------------------------
# Configuration: Service Discovery, Routing, AWS and Distributed Locks
# -----------------------------------------------------------------------------
WORKER_SERVICE_URL = os.getenv("WORKER_SERVICE_URL", "http://localhost:8001").rstrip("/")
WORKER_SERVICE_NAME = os.getenv("WORKER_SERVICE_NAME", "service://luminapv-vision-worker")
REDIS_URL = os.getenv("REDIS_URL", "redis://state.luminapv.local:6379/0")
GATEWAY_TIMEOUT_SECONDS = float(os.getenv("GATEWAY_TIMEOUT_SECONDS", "60.0"))
DEFAULT_LOCK_TTL_SECONDS = int(os.getenv("DEFAULT_LOCK_TTL_SECONDS", "30"))
MAX_TASK_RETRIES = int(os.getenv("MAX_TASK_RETRIES", "3"))
MAX_LOCAL_RAW_STORAGE_ITEMS = int(os.getenv("MAX_LOCAL_RAW_STORAGE_ITEMS", "128"))
MAX_LOCAL_BATCH_STORE_ITEMS = int(os.getenv("MAX_LOCAL_BATCH_STORE_ITEMS", "256"))


def _bounded_store_put(store: Dict[str, Any], key: str, value: Any, max_items: int) -> None:
    """Inserts/refreshes key in dict while enforcing a strict upper bound via FIFO/LRU eviction."""
    if key in store:
        store.pop(key, None)
    store[key] = value
    limit = max(1, int(max_items))
    while len(store) > limit:
        oldest_key = next(iter(store))
        store.pop(oldest_key, None)

# AWS Ingestion Configuration (protected and resilient)
AWS_INGESTION_ENABLED = os.getenv("AWS_INGESTION_ENABLED", "false").lower() in ("true", "1", "yes")
AWS_REGION = os.getenv("AWS_DEFAULT_REGION", os.getenv("AWS_REGION", "us-east-2"))
BUCKET_NAME = os.getenv("AWS_S3_BUCKET", "dataset-paineis-solares-joaoguilherme-joaovictor-gustavo-2026")
QUEUE_URL = os.getenv("AWS_SQS_QUEUE_URL", "https://sqs.us-east-2.amazonaws.com/058835009582/fila-imagens-paineis-solares")
AUDIT_QUEUE_URL = os.getenv("AWS_SQS_AUDIT_QUEUE_URL", "").strip()
_EXPLICIT_AUDIT_CONSUMER = os.getenv("SQS_AUDIT_CONSUMER_ENABLED", "").strip().lower()

try:
    import boto3
    s3_client = boto3.client('s3', region_name=AWS_REGION) if AWS_INGESTION_ENABLED else None
    sqs_client = boto3.client('sqs', region_name=AWS_REGION) if AWS_INGESTION_ENABLED else None
except Exception as _boto_err:
    logger.debug(f"AWS Boto3 initialization bypassed: {_boto_err}")
    s3_client = None
    sqs_client = None

# Bind dynamic S3/SQS providers to UserHistoryService and SQSAuditConsumer so runtime/test mocks of s3_client are honored
history_service._s3_client_provider = lambda: s3_client
history_service._sqs_client_provider = lambda: sqs_client
history_service.bucket_name = BUCKET_NAME
history_service.aws_region = AWS_REGION
history_service.queue_url = AUDIT_QUEUE_URL or QUEUE_URL

sqs_consumer._sqs_client_provider = lambda: sqs_client
sqs_consumer.queue_url = AUDIT_QUEUE_URL or QUEUE_URL
# Only poll SQS for audit events when a dedicated audit queue is configured (avoid stealing INSPECT_MODULE tasks)
sqs_consumer.enabled = bool(
    AWS_INGESTION_ENABLED
    and (
        _EXPLICIT_AUDIT_CONSUMER in ("true", "1", "yes")
        or (bool(AUDIT_QUEUE_URL) and AUDIT_QUEUE_URL != QUEUE_URL)
    )
)

# Distributed Lock & Service Discovery Storage
ACTIVE_LOCKS_KEY = "luminapv:active_locks"
_LOCAL_ACTIVE_LOCKS: Dict[str, Dict[str, Any]] = {}
_LOCAL_LOCK_SYNC = asyncio.Lock()

_LUA_RELEASE_LOCK = """
if redis.call("get", KEYS[1]) == ARGV[1] then
    redis.call("del", KEYS[1])
    redis.call("hdel", KEYS[2], KEYS[1])
    return 1
else
    return 0
end
"""


class DistributedLock:
    """
    Gerenciador de lock distribuído (Issue #3) com garantia de aquisição atômica no Redis
    (SET resource token NX EX ttl), timeout contra deadlocks, liberação garantida via Lua
    e fallback thread/async-safe em memória para testes unitários ou execução standalone.
    """

    def __init__(
        self,
        resource: str,
        ttl_seconds: int = DEFAULT_LOCK_TTL_SECONDS,
        redis_client: Optional[aioredis.Redis] = None,
        owner: Optional[str] = None
    ) -> None:
        self.resource = resource
        self.ttl_seconds = ttl_seconds
        self.redis_client = redis_client
        self.owner = owner or f"gateway-{socket.gethostname()}"
        self.token = str(uuid.uuid4())
        self.acquired = False
        self.acquired_at: Optional[str] = None

    async def acquire(self, timeout: float = 5.0, retry_interval: float = 0.05) -> bool:
        start_time = asyncio.get_event_loop().time()
        now_iso = datetime.now(timezone.utc).isoformat()
        lock_info = {
            "resource": self.resource,
            "token": self.token,
            "owner": self.owner,
            "acquired_at": now_iso,
            "ttl_seconds": self.ttl_seconds
        }

        while True:
            if self.redis_client is not None:
                try:
                    res = await self.redis_client.set(
                        self.resource,
                        self.token,
                        nx=True,
                        ex=self.ttl_seconds
                    )
                    if res:
                        self.acquired = True
                        self.acquired_at = now_iso
                        try:
                            await self.redis_client.hset(
                                ACTIVE_LOCKS_KEY,
                                self.resource,
                                json.dumps(lock_info)
                            )
                        except Exception as meta_exc:
                            logger.debug(f"Falha não-fatal ao registrar metadados de lock '{self.resource}': {meta_exc}")
                        return True
                except Exception as exc:
                    logger.debug(f"Redis indisponível para lock '{self.resource}' ({exc}); usando fallback local.")
                    break
            else:
                break

            if (asyncio.get_event_loop().time() - start_time) >= timeout:
                return False
            await asyncio.sleep(retry_interval)

        # Fallback local em memória (respeitando timeout e retry_interval)
        while True:
            async with _LOCAL_LOCK_SYNC:
                now_ts = asyncio.get_event_loop().time()
                entry = _LOCAL_ACTIVE_LOCKS.get(self.resource)
                if not entry or entry.get("expires_ts", 0) <= now_ts:
                    _LOCAL_ACTIVE_LOCKS[self.resource] = {
                        **lock_info,
                        "expires_ts": now_ts + self.ttl_seconds
                    }
                    self.acquired = True
                    self.acquired_at = now_iso
                    return True
            if (asyncio.get_event_loop().time() - start_time) >= timeout:
                return False
            await asyncio.sleep(retry_interval)

    async def release(self) -> bool:
        if not self.acquired:
            return False

        released = False
        if self.redis_client is not None:
            try:
                res = await self.redis_client.eval(
                    _LUA_RELEASE_LOCK,
                    2,
                    self.resource,
                    ACTIVE_LOCKS_KEY,
                    self.token
                )
                released = (res == 1)
            except Exception as exc:
                logger.debug(f"Redis unlock failed for '{self.resource}': {exc}")

        async with _LOCAL_LOCK_SYNC:
            local_entry = _LOCAL_ACTIVE_LOCKS.get(self.resource)
            if local_entry and local_entry.get("token") == self.token:
                del _LOCAL_ACTIVE_LOCKS[self.resource]
                released = True

        self.acquired = False
        return released

    async def __aenter__(self):
        ok = await self.acquire()
        if not ok:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Resource '{self.resource}' is currently locked by another worker/process."
            )
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.release()


class DistributedLockManager:
    def __init__(self, redis_url: str):
        self.redis_url = redis_url
        self.redis_client: Optional[aioredis.Redis] = None

    async def get_client(self) -> Optional[aioredis.Redis]:
        if self.redis_client is None:
            try:
                self.redis_client = aioredis.from_url(
                    self.redis_url,
                    decode_responses=True,
                    socket_connect_timeout=1.0,
                    socket_timeout=1.0
                )
            except Exception:
                self.redis_client = None
        return self.redis_client

    def create_lock(self, resource: str, ttl_seconds: int = DEFAULT_LOCK_TTL_SECONDS) -> DistributedLock:
        return DistributedLock(
            resource=resource,
            ttl_seconds=ttl_seconds,
            redis_client=self.redis_client
        )

    async def get_active_locks(self) -> List[Dict[str, Any]]:
        client = await self.get_client()
        active: List[Dict[str, Any]] = []
        if client is not None:
            try:
                raw_hash = await client.hgetall(ACTIVE_LOCKS_KEY)
                for res_key, val in raw_hash.items():
                    try:
                        ttl_rem = await client.ttl(res_key)
                        if ttl_rem > 0:
                            item = json.loads(val)
                            item["ttl_remaining_seconds"] = ttl_rem
                            active.append(item)
                        else:
                            await client.hdel(ACTIVE_LOCKS_KEY, res_key)
                    except Exception:
                        pass
                if active:
                    return active
            except Exception:
                pass

        now_ts = asyncio.get_event_loop().time()
        async with _LOCAL_LOCK_SYNC:
            for k, v in list(_LOCAL_ACTIVE_LOCKS.items()):
                rem = v.get("expires_ts", 0) - now_ts
                if rem > 0:
                    active.append({
                        "resource": v["resource"],
                        "token": v["token"],
                        "owner": v["owner"],
                        "acquired_at": v["acquired_at"],
                        "ttl_remaining_seconds": round(rem, 1)
                    })
                else:
                    del _LOCAL_ACTIVE_LOCKS[k]
        return active


class ServiceCatalogResolver:
    """
    Resolvedor dinâmico de nomes e descoberta de serviços (Issue #4).
    Traduz o nome lógico 'service://luminapv-vision-worker' em instâncias ativas
    registradas no catálogo Redis ('luminapv:services:vision-worker:nodes' e
    'luminapv:services:vision-worker:<node_id>'), mantendo balanceamento Round-Robin
    e fallback automático para WORKER_SERVICE_URL.
    """

    def __init__(self, redis_url: str, default_url: str, service_name: str) -> None:
        self.redis_url = redis_url
        self.default_url = default_url.rstrip("/")
        self.service_name = service_name
        self.redis_client: Optional[aioredis.Redis] = None
        self.rr_index: int = 0
        self._lock = asyncio.Lock()

    async def get_client(self) -> Optional[aioredis.Redis]:
        if self.redis_client is None:
            try:
                self.redis_client = aioredis.from_url(
                    self.redis_url,
                    decode_responses=True,
                    socket_connect_timeout=1.0,
                    socket_timeout=1.0
                )
            except Exception:
                self.redis_client = None
        return self.redis_client

    async def resolve_instances(self) -> List[Dict[str, Any]]:
        client = await self.get_client()
        healthy_nodes: List[Dict[str, Any]] = []

        if client is not None:
            try:
                node_ids = await client.smembers("luminapv:services:vision-worker:nodes")
                for nid in sorted(list(node_ids)):
                    raw_meta = await client.get(f"luminapv:services:vision-worker:{nid}")
                    if raw_meta:
                        node_data = json.loads(raw_meta)
                        if node_data.get("status") == "ONLINE":
                            healthy_nodes.append(node_data)
            except Exception as exc:
                logger.debug(f"Erro ao consultar catálogo Redis: {exc}")

        if not healthy_nodes:
            healthy_nodes = [{
                "node_id": "worker-1",
                "service_name": self.service_name,
                "dns_name": "worker-1.luminapv.local",
                "endpoint": self.default_url,
                "role": "LEADER",
                "status": "ONLINE",
                "model_sha256": "N/A",
                "last_seen": datetime.now(timezone.utc).isoformat(),
                "registry_backend": "fallback"
            }]

        return healthy_nodes

    async def get_healthy_endpoints(self) -> List[str]:
        nodes = await self.resolve_instances()
        endpoints = [n["endpoint"].rstrip("/") for n in nodes if "endpoint" in n]
        return endpoints or [self.default_url]


lock_manager = DistributedLockManager(REDIS_URL)
resolver = ServiceCatalogResolver(REDIS_URL, WORKER_SERVICE_URL, WORKER_SERVICE_NAME)
history_service._redis_client_provider = resolver.get_client
ring_buffer_handler.set_redis_provider(lambda: resolver.redis_client)


@asynccontextmanager
async def lifespan(app: FastAPI):
    ring_buffer_handler.bind_event_loop(asyncio.get_running_loop())
    log_oauth_startup_diagnostics()
    client = await resolver.get_client()
    set_auth_redis_client(client)
    await lock_manager.get_client()
    await sqs_consumer.start()
    yield
    await sqs_consumer.stop()
    await close_auth_redis_client(shared_client=resolver.redis_client)
    set_auth_redis_client(None)
    if resolver.redis_client is not None:
        try:
            await resolver.redis_client.close()
        except Exception:
            pass
    if lock_manager.redis_client is not None:
        try:
            await lock_manager.redis_client.close()
        except Exception:
            pass


app = FastAPI(
    title="LuminaPV API Gateway & Orchestrator (Node 1)",
    description="Distributed gateway orchestrator dispatching parallel CV tasks to Node 2 worker.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_allowed_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _build_internal_headers() -> Dict[str, str]:
    headers: Dict[str, str] = dict(get_internal_service_headers())
    cid = get_correlation_id()
    if cid:
        headers["X-Correlation-ID"] = cid
    return headers


@app.middleware("http")
async def correlation_id_and_metrics_middleware(request: Request, call_next):
    incoming_cid = (
        getattr(request.state, "correlation_id", None)
        or sanitize_correlation_id(request.headers.get("X-Correlation-ID"))
        or new_correlation_id()
    )
    request.state.correlation_id = incoming_cid
    t0 = time.perf_counter()
    status_code = 500
    response = None
    with correlation_context(correlation_id=incoming_cid, service="node1_gateway"):
        try:
            response = await call_next(request)
            status_code = response.status_code
        except Exception as exc:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            metrics_collector.record_http_request(500, latency_ms)
            emit_event(
                logger,
                "ERROR",
                "HTTP_500",
                f"Unhandled exception on {request.method} {request.url.path}: {type(exc).__name__}",
                latency_ms=latency_ms,
                correlation_id=incoming_cid,
                service="node1_gateway",
                node_id="gateway-1",
            )
            raise
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    metrics_collector.record_http_request(status_code, latency_ms)
    if response is not None:
        response.headers.setdefault("X-Correlation-ID", incoming_cid)
    return response

app.include_router(auth_router)
app.include_router(history_router)

# Determine paths for frontend console and fixtures
BASE_DIR = Path(__file__).resolve().parent

POSSIBLE_FRONTEND_DIRS = [
    BASE_DIR / "frontend",
    BASE_DIR.parent / "frontend",
    Path("/app/frontend")
]

POSSIBLE_CONSOLE_PATHS = [
    BASE_DIR / "luminapv-el-console.html",
    BASE_DIR.parent / "luminapv-el-console.html",
    Path("/app/luminapv-el-console.html")
]

POSSIBLE_FIXTURE_DIRS = [
    BASE_DIR / "fixtures",
    BASE_DIR.parent / "fixtures",
    Path("/app/fixtures")
]

frontend_dir: Optional[Path] = None
for fd in POSSIBLE_FRONTEND_DIRS:
    if (fd / "index.html").is_file():
        frontend_dir = fd
        break

console_file_path: Optional[Path] = None
for p in POSSIBLE_CONSOLE_PATHS:
    if p.is_file():
        console_file_path = p
        break

fixtures_dir_path: Optional[Path] = None
for f in POSSIBLE_FIXTURE_DIRS:
    if f.is_dir():
        fixtures_dir_path = f
        break

# Mount static frontend assets if available
if frontend_dir:
    css_dir = frontend_dir / "css"
    js_dir = frontend_dir / "js"
    if css_dir.is_dir():
        app.mount("/css", StaticFiles(directory=str(css_dir)), name="css")
    if js_dir.is_dir():
        app.mount("/js", StaticFiles(directory=str(js_dir)), name="js")


# -----------------------------------------------------------------------------
# Pydantic Contract Models
# -----------------------------------------------------------------------------
class BatchSummary(BaseModel):
    total_modules: int
    defective_modules_count: int
    batch_failure_percentage: float
    average_cell_degradation_percentage: float


class BulkAnalysisResponse(BaseModel):
    batch_summary: BatchSummary
    modules: List[Dict[str, Any]]


class BatchCreatedResponse(BaseModel):
    batch_id: str
    status: str = "QUEUED"
    total_queued: int
    poll_url: str


class BatchStatusResponse(BaseModel):
    batch_id: str
    user_id: Optional[str] = None
    status: str
    total_modules: int
    completed_modules: int
    failed_modules: int
    progress_percentage: float
    batch_summary: Optional[BatchSummary] = None
    modules: List[Dict[str, Any]] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


# -----------------------------------------------------------------------------
# Web & Static Asset Endpoints
# -----------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse, tags=["Console Frontend"])
async def serve_console():
    """
    Serves the LuminaPV Optical Diagnostic Console interface.
    Prioritizes the modular frontend (frontend/index.html), falling back to legacy single-file HTML.
    """
    if frontend_dir and (frontend_dir / "index.html").is_file():
        return FileResponse(frontend_dir / "index.html", media_type="text/html")
    if console_file_path and console_file_path.is_file():
        return FileResponse(console_file_path, media_type="text/html")
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail="LuminaPV console template not found on server."
    )


@app.get("/legacy", response_class=HTMLResponse, tags=["Console Frontend"])
async def serve_legacy_console():
    """
    Serves the legacy monolithic console ('luminapv-el-console.html') for backwards compatibility.
    """
    if console_file_path and console_file_path.is_file():
        return FileResponse(console_file_path, media_type="text/html")
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail="Legacy LuminaPV console 'luminapv-el-console.html' not found on server."
    )


@app.get("/fixtures/{filename:path}", tags=["Console Frontend"])
async def serve_fixture(filename: str):
    """
    Serves sample fixtures (e.g. fixtures/luminapv-batch-sample.json).
    """
    if fixtures_dir_path:
        file_path = (fixtures_dir_path / filename).resolve()
        if file_path.is_file() and file_path.is_relative_to(fixtures_dir_path.resolve()):
            return FileResponse(file_path, media_type="application/json")
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"Fixture file '{filename}' not found."
    )


async def get_work_queue_metrics(client: Optional[aioredis.Redis]) -> Dict[str, int]:
    """
    Collects reliable work-queue metrics (pending, inflight, dlq, recovered)
    from Redis with automatic fallback to shared in-memory stores.
    """
    if client is not None:
        try:
            pending = int(await client.llen(TASK_QUEUE_KEY) or 0)
            dlq_count = int(await client.llen(DLQ_KEY) or 0)
            inflight_count = 0
            if hasattr(client, "smembers"):
                worker_ids = await client.smembers("luminapv:queue:processing:workers")
                for wid in worker_ids or []:
                    wid_str = wid.decode("utf-8") if isinstance(wid, (bytes, bytearray)) else str(wid)
                    inflight_count += int(await client.llen(f"luminapv:queue:processing:{wid_str}") or 0)
            if inflight_count == 0 and hasattr(client, "scan_iter"):
                async for _ in client.scan_iter(match=f"{INFLIGHT_KEY_PREFIX}:*", count=100):
                    inflight_count += 1
            elif inflight_count == 0 and hasattr(client, "keys"):
                # Compatibilidade apenas para test doubles sem scan_iter
                inflight_keys = await client.keys(f"{INFLIGHT_KEY_PREFIX}:*")
                inflight_count = len(inflight_keys or [])
            raw_rec = await client.get(RECOVERED_TASKS_COUNTER_KEY)
            recovered = int(raw_rec) if raw_rec else int(_SHARED_LOCAL_QUEUE_METRICS.get("recovered_tasks_count", 0))
            return {
                "pending_tasks": pending,
                "inflight_tasks": inflight_count,
                "dlq_count": dlq_count,
                "recovered_tasks_count": recovered,
            }
        except Exception:
            pass

    inflight_total = sum(len(v) for v in _SHARED_LOCAL_PROCESSING_QUEUES.values())
    if inflight_total == 0:
        inflight_total = len(_SHARED_LOCAL_INFLIGHT_TASKS)
    return {
        "pending_tasks": len(_SHARED_LOCAL_TASK_QUEUE),
        "inflight_tasks": inflight_total,
        "dlq_count": len(_SHARED_LOCAL_DLQ),
        "recovered_tasks_count": int(_SHARED_LOCAL_QUEUE_METRICS.get("recovered_tasks_count", 0)),
    }


@app.get("/health", tags=["Telemetry"])
@app.get("/api/v1/health", tags=["Telemetry"])
async def health_check():
    """
    Gateway health probe, worker connectivity status, and reliable work-queue metrics.
    """
    worker_status = "unknown"
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(f"{WORKER_SERVICE_URL}/health", headers=_build_internal_headers())
            worker_status = "connected" if resp.status_code == 200 else f"status_{resp.status_code}"
    except Exception as e:
        worker_status = f"unreachable ({type(e).__name__})"

    redis_client = await resolver.get_client()
    queue_metrics = await get_work_queue_metrics(redis_client)

    return {
        "status": "healthy",
        "service": "node1_gateway",
        "environment": LUMINAPV_ENV,
        "worker_service_url": WORKER_SERVICE_URL,
        "worker_connectivity": worker_status,
        "aws_ingestion_enabled": AWS_INGESTION_ENABLED,
        "queue_metrics": queue_metrics,
        "sqs_audit_consumer": sqs_consumer.get_stats()
    }


# -----------------------------------------------------------------------------
# Core Bulk Analysis Orchestrator, Load Balancing & Failover
# -----------------------------------------------------------------------------
async def dispatch_module_to_worker(
    client: httpx.AsyncClient,
    file_bytes: bytes,
    filename: str,
    content_type: str,
    target_worker_url: Optional[str] = None,
    candidate_worker_urls: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Transfere um stream de imagem raw para um worker do Node 2 via REST interno,
    com failover automático transparente caso o worker alvo esteja indisponível
    ou retorne falha de rede/servidor (Issue #4).
    """
    primary_url = (target_worker_url or WORKER_SERVICE_URL).rstrip("/")
    candidates = list(candidate_worker_urls or [primary_url])
    if primary_url not in candidates:
        candidates.insert(0, primary_url)
    else:
        candidates.remove(primary_url)
        candidates.insert(0, primary_url)

    last_exception: Optional[Exception] = None
    files = {
        "file": (filename, file_bytes, content_type or "image/png")
    }

    for attempt_idx, base_url in enumerate(candidates):
        url = f"{base_url}/api/v1/process-module"
        try:
            logger.info(
                f"Dispatching '{filename}' to worker at {url} "
                f"(attempt {attempt_idx + 1}/{len(candidates)})"
            )
            internal_headers = _build_internal_headers()
            if internal_headers:
                try:
                    response = await client.post(url, files=files, headers=internal_headers)
                except TypeError:
                    response = await client.post(url, files=files)
            else:
                response = await client.post(url, files=files)

            if response.status_code == 422:
                err_body = response.json() if response.headers.get("content-type", "").startswith("application/json") else response.text
                logger.warning(f"Node 2 rejected module '{filename}' with HTTP 422: {err_body}")
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=f"Node 2 unprocessable module for '{filename}': {err_body}"
                )

            if response.status_code >= 500:
                logger.warning(f"Worker {base_url} returned error HTTP {response.status_code} for '{filename}'. Trying failover...")
                last_exception = HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=f"Worker {base_url} returned HTTP {response.status_code}: {response.text}"
                )
                continue

            return response.json()

        except HTTPException:
            raise
        except (httpx.RequestError, httpx.TimeoutException) as exc:
            logger.warning(
                f"Network failure calling Node 2 worker at {url} for '{filename}': {exc}. "
                f"Initiating automatic failover to remaining active workers..."
            )
            last_exception = exc

    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail=f"All available vision workers {candidates} failed for '{filename}'. Last error: {str(last_exception)}"
    )


@app.post(
    "/api/v1/analyze/bulk",
    response_model=BatchCreatedResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["Analysis"],
    summary="Asynchronous bulk ingestion of photovoltaic module scans via work queue"
)
async def analyze_bulk(
    files: list[UploadFile],
    request: Request,
    current_user: Optional[UserRecord] = Depends(verify_optional_or_enforced_auth)
):
    """
    Primary asynchronous ingestion endpoint for LuminaPV Work Queues.
    Receives N module images in a multipart request, persists raw uploads in S3 (or Redis/memory fallback),
    initializes the batch tracker in Redis ('luminapv:batch:{batch_id}'), publishes inspection task messages
    to AWS SQS (or Redis fallback task queue), and immediately returns HTTP 202 Accepted with a poll_url.
    """
    if current_user is not None and not has_scope(current_user, "batches:write"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Permissão insuficiente (RBAC): role '{current_user.role}' não pode submeter lotes."
        )

    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No files received in multipart request key 'files'."
        )

    batch_id = f"batch-{uuid.uuid4().hex[:12]}"
    now_iso = datetime.now(timezone.utc).isoformat()
    total_modules = len(files)
    user_id = current_user.user_id if current_user else "anonymous"
    is_authenticated = bool(current_user and user_id != "anonymous")
    cid = getattr(request.state, "correlation_id", None) or get_correlation_id() or new_correlation_id()

    metrics_collector.record_batch_queued()
    emit_event(
        logger,
        "INFO",
        "BATCH_INGESTED",
        f"Ingesting asynchronous batch '{batch_id}' with {total_modules} module scans (user={user_id}, corr={cid})...",
        batch_id=batch_id,
        user_id=user_id,
        correlation_id=cid,
        service="node1_gateway",
        node_id="gateway-1",
    )

    client = await resolver.get_client()

    # 1. Initialize batch tracker in Redis and shared memory fallback
    initial_tracker = {
        "batch_id": batch_id,
        "user_id": user_id,
        "correlation_id": cid,
        "total_modules": total_modules,
        "completed_modules": 0,
        "failed_modules": 0,
        "status": "PROCESSING",
        "created_at": now_iso,
        "updated_at": now_iso,
        "results": [],
        "errors": [],
        "processed_scan_ids": {},
    }
    redis_batch_saved = False
    if client is not None:
        try:
            await client.set(f"luminapv:batch:{batch_id}", json.dumps(initial_tracker), ex=86400)
            if is_authenticated and hasattr(client, "sadd"):
                await client.sadd(f"luminapv:user:{user_id}:batches", batch_id)
                if hasattr(client, "expire"):
                    await client.expire(f"luminapv:user:{user_id}:batches", 86400)
            redis_batch_saved = True
        except Exception as e:
            logger.debug(f"Redis batch tracker init fallback for '{batch_id}': {e}")

    if not redis_batch_saved:
        _bounded_store_put(
            _SHARED_LOCAL_BATCH_STORE,
            batch_id,
            initial_tracker,
            MAX_LOCAL_BATCH_STORE_ITEMS,
        )

    # Persist initial batch metadata BEFORE publishing worker tasks to avoid overwriting COMPLETED status
    if is_authenticated:
        await history_service.save_user_batch(user_id, initial_tracker)

    # 2. Read uploads and persist/enqueue all files concurrently (eliminating sequential S3/SQS RTT bottleneck)
    file_entries: List[Tuple[bytes, str, str]] = []
    for f in files:
        await f.seek(0)
        content = await f.read()
        raw_filename = f.filename or "module.png"
        file_entries.append((content, sanitize_filename(raw_filename), f.content_type or "image/png"))

    upload_sem = asyncio.Semaphore(8)

    async def _ingest_single_file(content: bytes, safe_filename: str, content_type: str) -> None:
        async with upload_sem:
            scan_id = uuid.uuid4().hex[:12]
            content_sha256 = hashlib.sha256(content).hexdigest()
            s3_image_key = f"raw_uploads/{batch_id}/{scan_id}.png"
            user_image_key = f"users/{user_id}/scans/{scan_id}_{safe_filename}" if is_authenticated else None
            raw_s3_ok = False
            user_raw_uploaded_in_s3 = False

            # Save raw image to S3 if enabled (in parallel when both raw_uploads & users/{uid}/scans are needed)
            if s3_client is not None and BUCKET_NAME:
                async def _put_s3(key: str) -> bool:
                    try:
                        await asyncio.to_thread(
                            s3_client.put_object,
                            Bucket=BUCKET_NAME,
                            Key=key,
                            Body=content,
                            ContentType=content_type,
                            **SSE_S3_ENCRYPTION_PARAMS,
                        )
                        return True
                    except Exception as s3_err:
                        logger.warning(f"S3 raw upload fallback for '{key}': {s3_err}")
                        return False

                if user_image_key:
                    raw_s3_ok, user_raw_uploaded_in_s3 = await asyncio.gather(
                        _put_s3(s3_image_key),
                        _put_s3(user_image_key),
                    )
                else:
                    raw_s3_ok = await _put_s3(s3_image_key)

            # Save raw image to Redis buffer cache for worker container retrieval
            redis_raw_saved = False
            if client is not None:
                try:
                    await client.set(f"luminapv:raw:{s3_image_key}", content, ex=86400)
                    if user_image_key:
                        await client.set(f"luminapv:raw:{user_image_key}", content, ex=86400)
                    redis_raw_saved = True
                except Exception:
                    pass

            need_local_raw = not redis_raw_saved and not (AWS_INGESTION_ENABLED and raw_s3_ok)
            need_local_user_raw = (
                bool(user_image_key)
                and not redis_raw_saved
                and not (AWS_INGESTION_ENABLED and user_raw_uploaded_in_s3)
            )
            if need_local_raw or need_local_user_raw:
                async with _SHARED_LOCK:
                    if need_local_raw:
                        _bounded_store_put(
                            _SHARED_LOCAL_RAW_STORAGE,
                            s3_image_key,
                            content,
                            MAX_LOCAL_RAW_STORAGE_ITEMS,
                        )
                    if need_local_user_raw:
                        _bounded_store_put(
                            _SHARED_LOCAL_RAW_STORAGE,
                            user_image_key,
                            content,
                            MAX_LOCAL_RAW_STORAGE_ITEMS,
                        )

            # Task message contract
            task_msg = {
                "task_type": "INSPECT_MODULE",
                "batch_id": batch_id,
                "scan_id": scan_id,
                "filename": safe_filename,
                "s3_image_key": s3_image_key,
                "user_image_key": user_image_key,
                "user_raw_uploaded_in_s3": user_raw_uploaded_in_s3,
                "content_sha256": content_sha256,
                "user_id": user_id,
                "attempt": 1,
                "max_retries": MAX_TASK_RETRIES,
                "correlation_id": cid,
            }

            # Publish to AWS SQS if enabled and client is active
            sqs_published = False
            if AWS_INGESTION_ENABLED and sqs_client is not None and QUEUE_URL:
                try:
                    await asyncio.to_thread(
                        sqs_client.send_message,
                        QueueUrl=QUEUE_URL,
                        MessageBody=json.dumps(task_msg)
                    )
                    sqs_published = True
                except Exception as sqs_err:
                    logger.warning(f"AWS SQS task publish fallback for '{s3_image_key}': {sqs_err}")

            # Enqueue into Redis/memory fallback queue ONLY when AWS SQS is disabled or publish failed
            if not AWS_INGESTION_ENABLED or not sqs_published:
                redis_task_enqueued = False
                if client is not None:
                    try:
                        await client.rpush(TASK_QUEUE_KEY, json.dumps(task_msg))
                        redis_task_enqueued = True
                    except Exception:
                        pass

                if not redis_task_enqueued:
                    async with _SHARED_LOCK:
                        _SHARED_LOCAL_TASK_QUEUE.append(task_msg)

    ingest_coros = [
        _ingest_single_file(content, safe_fn, ctype)
        for content, safe_fn, ctype in file_entries
    ]
    await asyncio.gather(*ingest_coros)

    return BatchCreatedResponse(
        batch_id=batch_id,
        status="QUEUED",
        total_queued=total_modules,
        poll_url=f"/api/v1/batches/{batch_id}"
    )


@app.get(
    "/api/v1/batches/{batch_id}",
    response_model=BatchStatusResponse,
    status_code=status.HTTP_200_OK,
    tags=["Analysis"],
    summary="Poll status and consolidated results of an asynchronous inspection batch"
)
async def get_batch_status(
    batch_id: str,
    current_user: Optional[UserRecord] = Depends(verify_optional_or_enforced_auth),
):
    """
    Returns the real-time progress and completed inspection results for batch_id.
    Enforces anti-IDOR ownership verification when a batch belongs to an authenticated operator.
    """
    batch = None
    client = await resolver.get_client()

    if client is not None:
        try:
            raw = await client.get(f"luminapv:batch:{batch_id}")
            if raw:
                batch = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
        except Exception:
            pass

    if not batch:
        batch = _SHARED_LOCAL_BATCH_STORE.get(batch_id)

    if not batch:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Batch '{batch_id}' not found."
        )

    batch_owner = str(batch.get("user_id") or "").strip()
    if batch_owner and batch_owner != "anonymous":
        if current_user is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Autenticação necessária para consultar este lote privado.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        if batch_owner != current_user.user_id and not has_scope(current_user, "batches:read_all"):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Acesso negado (anti-IDOR): este lote pertence a outro operador.",
            )

    total = int(batch.get("total_modules", 0))
    completed = int(batch.get("completed_modules", 0))
    failed = int(batch.get("failed_modules", 0))
    results = list(batch.get("results", []))

    if (completed + failed) >= total and total > 0:
        batch["status"] = "COMPLETED_WITH_ERRORS" if failed > 0 else "COMPLETED"
        progress_pct = 100.0
    else:
        progress_pct = round(((completed + failed) / float(total)) * 100.0, 1) if total > 0 else 0.0

    # Calculate batch summary metrics
    total_m = len(results)
    defective_count = sum(1 for m in results if m.get("status") == "FAIL")
    batch_failure_pct = round((defective_count / float(total_m)) * 100.0, 1) if total_m > 0 else 0.0
    total_damage = sum(float(m.get("module_damage_percentage", 0.0)) for m in results)
    avg_damage = round(total_damage / float(total_m), 1) if total_m > 0 else 0.0

    summary = BatchSummary(
        total_modules=total_m,
        defective_modules_count=defective_count,
        batch_failure_percentage=batch_failure_pct,
        average_cell_degradation_percentage=avg_damage
    )

    return BatchStatusResponse(
        batch_id=batch_id,
        user_id=batch.get("user_id"),
        status=batch.get("status", "PROCESSING"),
        total_modules=total,
        completed_modules=completed,
        failed_modules=failed,
        progress_percentage=progress_pct,
        batch_summary=summary,
        modules=results,
        errors=list(batch.get("errors", [])),
        created_at=batch.get("created_at"),
        updated_at=batch.get("updated_at")
    )


# -----------------------------------------------------------------------------
# Telemetry, Service Discovery & Election Endpoints
# -----------------------------------------------------------------------------
@app.get("/api/v1/cluster/status", tags=["Cluster Telemetry"])
async def get_cluster_status():
    """
    Retorna JSON consolidado contendo telemetria completa da arquitetura distribuída (Issue #4):
    leader_id, term, naming_scheme, consistency_model, lista de nodes (node_id, dns_name,
    endpoint, role, status, model_sha256, last_seen), active_locks e estatísticas de replicação.
    """
    nodes = await resolver.resolve_instances()
    active_locks = await lock_manager.get_active_locks()

    leader_id = None
    term = 1
    client = await resolver.get_client()

    if client is not None:
        try:
            raw_term = await client.get("luminapv:leader:term")
            if raw_term:
                term = int(raw_term)

            raw_leader = await client.get("luminapv:leader")
            if raw_leader:
                try:
                    lead_dict = json.loads(raw_leader)
                    leader_id = lead_dict.get("leader_id")
                    if "term" in lead_dict:
                        term = max(term, int(lead_dict["term"]))
                except Exception:
                    leader_id = raw_leader
        except Exception as exc:
            logger.debug(f"Erro ao buscar líder no Redis: {exc}")

    # Fallback se não encontrado diretamente no Redis
    if not leader_id and nodes:
        for n in nodes:
            if n.get("role") == "LEADER":
                leader_id = n.get("node_id")
                term = n.get("term", 1)
                break
        if not leader_id:
            leader_id = nodes[0].get("node_id", "worker-1")

    # Coletar estatísticas de replicação
    replication_stats: Dict[str, Any] = {
        "consistency_model": "read-your-writes",
        "secondary_replica_sync": "eventual",
        "total_replicated_modules": 0,
        "model_consistent": True,
    }

    if client is not None:
        try:
            reps = await client.smembers("luminapv:replica:modules:index")
            replication_stats["total_replicated_modules"] = len(reps)
            mod_hash = await client.get("luminapv:replica:model:sha256")
            if mod_hash:
                replication_stats["cluster_model_sha256"] = mod_hash
        except Exception:
            pass
    else:
        # Tenta consultar stats do primeiro nó ativo
        if nodes and nodes[0].get("endpoint"):
            try:
                async with httpx.AsyncClient(timeout=2.0) as http_c:
                    worker_stat_resp = await http_c.get(
                        f"{nodes[0]['endpoint']}/api/v1/replicas/stats",
                        headers=_build_internal_headers(),
                    )
                    if worker_stat_resp.status_code == 200:
                        replication_stats = worker_stat_resp.json()
            except Exception:
                pass

    queue_metrics = await get_work_queue_metrics(client)

    return {
        "status": "healthy",
        "cluster_name": "luminapv-distributed-cluster",
        "leader_id": leader_id,
        "term": term,
        "naming_scheme": {
            "service_name": WORKER_SERVICE_NAME,
            "dns_domain": "luminapv.local",
            "resolution_strategy": "redis-catalog-with-dns-fallback",
            "endpoints": [n.get("endpoint") for n in nodes if "endpoint" in n]
        },
        "consistency_model": "read-your-writes",
        "total_nodes": len(nodes),
        "nodes": nodes,
        "active_locks": active_locks,
        "replication_stats": replication_stats,
        "work_queue": queue_metrics,
        "pending_tasks": queue_metrics["pending_tasks"],
        "inflight_tasks": queue_metrics["inflight_tasks"],
        "dlq_count": queue_metrics["dlq_count"],
        "recovered_tasks_count": queue_metrics["recovered_tasks_count"],
        "sqs_audit": sqs_consumer.get_stats(),
        "timestamp": datetime.now(timezone.utc).isoformat()
    }


@app.post("/api/v1/cluster/election", tags=["Coordination"])
async def trigger_cluster_election(
    action: Optional[str] = "step_down",
    current_user: UserRecord = Depends(require_scopes("cluster:admin")),
):
    """
    Permite simular reeleição de líder no cluster LuminaPV a partir do Gateway (Issue #3 / #32).
    Ações suportadas: 'step_down' ou 'reelect'. Requer escopo RBAC 'cluster:admin' (role admin).
    """
    client = await resolver.get_client()
    previous_leader = None
    if client is not None:
        try:
            raw_lead = await client.get("luminapv:leader")
            if raw_lead:
                try:
                    previous_leader = json.loads(raw_lead).get("leader_id")
                except Exception:
                    previous_leader = raw_lead
            await client.delete("luminapv:leader")
        except Exception as e:
            logger.warning(f"Erro ao remover líder no Redis via gateway: {e}")

    # Notifica os nós workers ativos para abdicar ou reavaliar
    nodes = await resolver.resolve_instances()
    for n in nodes:
        if n.get("endpoint"):
            try:
                async with httpx.AsyncClient(timeout=2.0) as http_c:
                    await http_c.post(
                        f"{n['endpoint']}/api/v1/cluster/election?action={action}",
                        headers=_build_internal_headers(),
                    )
            except Exception:
                pass

    return {
        "status": "election_triggered",
        "action": action,
        "triggered_by": current_user.email,
        "previous_leader": previous_leader,
        "message": "Leader lease relinquished, failover election triggered across active workers."
    }


class ActiveLearningReviewBody(BaseModel):
    sample_id: str
    human_label: str


@app.get("/api/v1/ai/active-learning/queue", tags=["AI & Active Learning"])
async def proxy_active_learning_queue(
    review_status: Optional[str] = Query("pending", description="Filtrar por status: pending, reviewed, approved, curated ou all"),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    include_thumbs: bool = Query(False, description="Quando true, anexa miniatura base64 PNG de cada crop"),
    current_user: UserRecord = Depends(require_roles("engineer", "auditor", "admin")),
):
    """
    Proxy protegido por autenticação e RBAC (roles: engineer, auditor, admin) para
    consultar a fila de curadoria Active Learning dos workers de visão.
    """
    endpoints = await resolver.get_healthy_endpoints()
    params: Dict[str, Any] = {"limit": limit, "offset": offset}
    if review_status is not None:
        params["review_status"] = review_status
    if include_thumbs:
        params["include_thumbs"] = "true"
    internal_headers = _build_internal_headers()

    for ep in endpoints:
        try:
            async with httpx.AsyncClient(timeout=5.0) as http_c:
                resp = await http_c.get(
                    f"{ep.rstrip('/')}/api/v1/ai/active-learning/queue",
                    params=params,
                    headers=internal_headers,
                )
                if resp.status_code == 200:
                    return resp.json()
        except Exception:
            continue

    if _local_active_learning_collector is not None:
        return await asyncio.to_thread(
            _local_active_learning_collector.get_queue,
            review_status=review_status,
            limit=limit,
            offset=offset,
            flush_pending=False,
            include_thumbs=include_thumbs,
        )

    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="Nenhum worker ativo disponível para consultar a fila de Active Learning.",
    )


@app.post("/api/v1/ai/active-learning/review", tags=["AI & Active Learning"])
async def proxy_active_learning_review(
    body: ActiveLearningReviewBody,
    current_user: UserRecord = Depends(require_roles("engineer", "auditor", "admin")),
):
    """
    Proxy protegido por RBAC (engineer, auditor, admin) para registrar o rótulo humano
    ('boa' ou 'defeituosa') de uma amostra da fila Active Learning.
    """
    label = str(body.human_label or "").strip().lower()
    if label not in ("boa", "defeituosa"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="human_label deve ser 'boa' ou 'defeituosa'.",
        )

    endpoints = await resolver.get_healthy_endpoints()
    internal_headers = _build_internal_headers()
    req_payload = {
        "sample_id": body.sample_id,
        "human_label": label,
        "reviewed_by": current_user.email,
    }

    saw_404 = False
    last_404_detail = f"Amostra Active Learning '{body.sample_id}' não encontrada."
    saw_auth_error: Optional[int] = None

    for ep in endpoints:
        try:
            async with httpx.AsyncClient(timeout=5.0) as http_c:
                resp = await http_c.post(
                    f"{ep.rstrip('/')}/api/v1/ai/active-learning/review",
                    json=req_payload,
                    headers=internal_headers,
                )
                if resp.status_code == 200:
                    return resp.json()
                if resp.status_code == 400:
                    try:
                        detail = resp.json().get("detail", "Erro ao revisar amostra.")
                    except Exception:
                        detail = "Erro ao revisar amostra."
                    raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=detail)
                if resp.status_code == 404:
                    saw_404 = True
                    try:
                        last_404_detail = resp.json().get("detail", last_404_detail)
                    except Exception:
                        pass
                    continue
                if resp.status_code in (401, 403):
                    saw_auth_error = resp.status_code
                    continue
        except HTTPException:
            raise
        except Exception:
            continue

    if _local_active_learning_collector is not None:
        updated = await asyncio.to_thread(
            _local_active_learning_collector.review_sample,
            body.sample_id,
            label,
            current_user.email,
        )
        if updated is not None:
            return {"status": "reviewed", "item": updated}
        saw_404 = True

    if saw_404:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=last_404_detail)

    if saw_auth_error is not None:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Falha de autenticação interna (X-Internal-Service-Token) ao contatar workers Active Learning.",
        )

    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="Nenhum worker ativo disponível para registrar curadoria de Active Learning.",
    )


@app.get("/api/v1/cluster/dlq", tags=["Security & Administration"])
async def list_dlq_tasks_protected(
    limit: int = Query(default=50, ge=0, le=500),
    current_user: UserRecord = Depends(require_scopes("dlq:admin")),
):
    """Inspect Dead-Letter Queue (DLQ) tasks. Protected by RBAC scope 'dlq:admin'."""
    client = await resolver.get_client()
    items: List[Dict[str, Any]] = []
    dlq_count = 0
    used_redis = False
    if client is not None:
        try:
            raw_len = await client.llen(DLQ_KEY) if hasattr(client, "llen") else None
            has_real_len = isinstance(raw_len, int) and not isinstance(raw_len, bool)
            if has_real_len:
                dlq_count = int(raw_len)
            if limit > 0:
                raw_items = await client.lrange(DLQ_KEY, 0, limit - 1)
                used_redis = True
                for raw in raw_items or []:
                    s = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
                    try:
                        items.append(json.loads(s))
                    except Exception:
                        items.append({"raw": s})
                if not has_real_len:
                    dlq_count = len(items)
            elif has_real_len:
                used_redis = True
        except Exception:
            used_redis = False
    if not used_redis:
        async with _SHARED_LOCK:
            dlq_count = len(_SHARED_LOCAL_DLQ)
            items = list(_SHARED_LOCAL_DLQ[:limit]) if limit > 0 else []
    return {
        "status": "ok",
        "requested_by": current_user.user_id,
        "dlq_count": dlq_count,
        "items": items,
    }


@app.post("/api/v1/cluster/dlq/reprocess", tags=["Security & Administration"])
async def reprocess_dlq_tasks_protected(
    max_items: int = Query(default=10, ge=1, le=500),
    current_user: UserRecord = Depends(require_scopes("dlq:admin")),
):
    """Re-enqueue failed DLQ items back into the active worker queue atomically via LPOP. Protected by 'dlq:admin'."""
    client = await resolver.get_client()
    requeued = 0
    skipped_malformed = 0
    used_redis = False
    if client is not None:
        try:
            raw_len = await client.llen(DLQ_KEY) if hasattr(client, "llen") else None
            if isinstance(raw_len, int) and not isinstance(raw_len, bool):
                limit_scans = max(0, int(raw_len))
                if limit_scans == 0:
                    used_redis = True
            else:
                limit_scans = max_items

            inspected = 0
            while requeued < max_items and inspected < limit_scans:
                raw = await client.lpop(DLQ_KEY)
                used_redis = True
                if raw is None:
                    break
                inspected += 1
                s = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
                try:
                    payload = json.loads(s)
                    if not isinstance(payload, dict):
                        raise ValueError("DLQ payload is not a JSON object")
                except (json.JSONDecodeError, ValueError, TypeError) as parse_err:
                    logger.warning(f"Skipping malformed DLQ item during reprocess: {parse_err}")
                    skipped_malformed += 1
                    try:
                        await client.rpush(DLQ_KEY, raw)
                    except Exception:
                        pass
                    continue

                payload["attempt"] = 1
                payload.pop("dlq_reason", None)
                payload.pop("moved_to_dlq_at", None)
                payload["reprocessed_from_dlq"] = True
                payload["reprocessed_at"] = datetime.now(timezone.utc).isoformat()
                try:
                    await client.rpush(TASK_QUEUE_KEY, json.dumps(payload))
                except Exception as push_err:
                    logger.error(f"Failed to push DLQ item to {TASK_QUEUE_KEY} ({push_err}); rolling back to {DLQ_KEY}.")
                    try:
                        await client.lpush(DLQ_KEY, raw)
                    except Exception:
                        pass
                    break
                requeued += 1
        except Exception:
            if not used_redis:
                requeued = 0
    if not used_redis:
        async with _SHARED_LOCK:
            while requeued < max_items and _SHARED_LOCAL_DLQ:
                item = dict(_SHARED_LOCAL_DLQ.pop(0))
                item["attempt"] = 1
                item.pop("dlq_reason", None)
                item.pop("moved_to_dlq_at", None)
                item["reprocessed_from_dlq"] = True
                item["reprocessed_at"] = datetime.now(timezone.utc).isoformat()
                _SHARED_LOCAL_TASK_QUEUE.append(item)
                requeued += 1
    return {
        "status": "ok",
        "requested_by": current_user.user_id,
        "requeued_count": requeued,
        "requeued": requeued,
        "skipped_malformed": skipped_malformed,
    }


@app.get("/api/v1/telemetry/metrics", tags=["Cluster Telemetry"])
async def get_protected_telemetry_metrics(
    current_user: UserRecord = Depends(require_scopes("telemetry:read")),
):
    """Protected operational telemetry endpoint (engineer / auditor / admin)."""
    nodes = await resolver.resolve_instances()
    active_locks = await lock_manager.get_active_locks()
    return {
        "status": "ok",
        "viewer_role": current_user.role,
        "nodes_count": len(nodes),
        "active_locks_count": len(active_locks),
        "sqs_audit": sqs_consumer.get_stats(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/api/v1/admin/users", tags=["Administration"])
async def list_registered_users_admin(
    current_user: UserRecord = Depends(require_scopes("users:admin")),
    repo: UserRepository = Depends(get_user_repository),
):
    """Administrative endpoint listing operator accounts (admin only)."""
    users = await repo.list_users()
    return {
        "requested_by": current_user.user_id,
        "total": len(users),
        "users": [to_public_dto(u, repo).model_dump() for u in users],
    }


@app.get("/api/v1/health/detailed", tags=["Observability"])
async def get_detailed_health(request: Request):
    """Detailed healthcheck of Gateway, Redis (PING latency & masked URL), active Workers, S3, SQS & Security posture."""
    masked_redis_url = mask_url_credentials(REDIS_URL)
    redis_info: Dict[str, Any] = {
        "connected": False,
        "status": "FALLBACK_MEMORY",
        "latency_ms": None,
        "url": masked_redis_url,
    }
    client = await resolver.get_client()
    if client is not None:
        t0 = time.perf_counter()
        try:
            pong = await client.ping()
            lat = round((time.perf_counter() - t0) * 1000.0, 2)
            redis_info = {
                "connected": bool(pong),
                "status": "UP" if pong else "DEGRADED",
                "latency_ms": lat,
                "url": masked_redis_url,
            }
        except Exception as exc:
            redis_info = {
                "connected": False,
                "status": "DOWN",
                "latency_ms": None,
                "error": type(exc).__name__,
                "url": masked_redis_url,
            }

    nodes = await resolver.resolve_instances()
    overall = "healthy" if nodes else "degraded"
    correlation_id = (
        getattr(request.state, "correlation_id", None)
        or get_correlation_id()
        or request.headers.get("X-Correlation-ID")
    )
    return {
        "status": overall,
        "service": "node1_gateway",
        "environment": LUMINAPV_ENV,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "correlation_id": correlation_id,
        "gateway": {"status": "UP", "service": "node1_gateway"},
        "redis": redis_info,
        "workers": {"count": len(nodes), "nodes": nodes},
        "storage_s3": {
            "enabled": bool(s3_client is not None),
            "region": AWS_REGION,
        },
        "sqs_queue": {
            "enabled": AWS_INGESTION_ENABLED,
            "audit_consumer": sqs_consumer.get_stats(),
        },
        "security": {
            "at_rest_encryption": "AES-256-GCM + SSE-S3 (AES256)",
            "rbac_enforced": True,
            "internal_service_token_configured": bool(get_internal_service_headers()),
            "allowed_origins": get_allowed_origins(),
        },
    }


@app.get("/api/v1/metrics", tags=["Observability"])
async def get_system_metrics(format: Optional[str] = Query(default="json")):
    """Consolidated runtime metrics (batches, inference stage latencies, queues, remote workers, cache hit rate)."""
    remote_workers: List[Dict[str, Any]] = []
    client = await resolver.get_client()
    queue_metrics = await get_work_queue_metrics(client)
    pending = queue_metrics["pending_tasks"]
    inflight = queue_metrics["inflight_tasks"]
    dlq = queue_metrics["dlq_count"]
    if client is not None:
        try:
            if hasattr(client, "hgetall"):
                raw_workers = await client.hgetall(METRICS_WORKERS_HASH_KEY) or {}
                for raw_val in raw_workers.values():
                    try:
                        s_val = raw_val.decode("utf-8") if isinstance(raw_val, (bytes, bytearray)) else raw_val
                        parsed = json.loads(s_val)
                        if isinstance(parsed, dict):
                            remote_workers.append(parsed)
                    except Exception:
                        pass
        except Exception:
            pass

    snap = metrics_collector.snapshot(
        queue_pending=pending,
        queue_inflight=inflight,
        queue_dlq=dlq,
        remote_workers=remote_workers,
    )
    if (format or "").strip().lower() == "prometheus":
        return PlainTextResponse(content=format_prometheus_metrics(snap), media_type="text/plain; version=0.0.4")
    return snap


_LOG_PII_EMAIL_RE = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
_LOG_PII_BEARER_RE = re.compile(r"\bBearer\s+[A-Za-z0-9._~+/-]+=*", re.IGNORECASE)
_LOG_PII_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,}\b")
_LOG_PII_KV_RE = re.compile(
    r"\b(jti|role|token|access_token|refresh_token|secret|password)\s*([=:])\s*([^\s,;\)\]\}\"']+)",
    re.IGNORECASE,
)
_LOG_PII_USER_ID_RE = re.compile(r"\busr-[a-zA-Z0-9_-]{4,}\b")


def _sanitize_log_message_pii(message: Any) -> Any:
    if not isinstance(message, str) or not message:
        return message
    masked = _LOG_PII_EMAIL_RE.sub("[redacted-email]", message)
    masked = _LOG_PII_BEARER_RE.sub("Bearer [redacted-token]", masked)
    masked = _LOG_PII_JWT_RE.sub("[redacted-jwt]", masked)
    masked = _LOG_PII_KV_RE.sub(r"\1\2***", masked)
    masked = _LOG_PII_USER_ID_RE.sub("usr-***", masked)
    return masked


@app.get("/api/v1/logs/recent", tags=["Observability"])
async def get_recent_logs(
    limit: int = Query(default=100, ge=1, le=200),
    level: Optional[str] = Query(default=None),
    correlation_id: Optional[str] = Query(default=None),
    batch_id: Optional[str] = Query(default=None),
    q: Optional[str] = Query(default=None),
    current_user: UserRecord = Depends(get_current_user),
):
    """Returns recent structured JSON logs from Redis ring buffer + local ring buffer."""
    if (current_user.role or "").strip().lower() == "viewer":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Permissão insuficiente: perfil somente leitura não tem acesso aos logs operacionais.",
        )
    include_pii = bool(has_scope(current_user, "telemetry:read"))

    combined: List[Dict[str, Any]] = []
    client = await resolver.get_client()
    if client is not None:
        try:
            raw_list = await client.lrange(LOGS_REDIS_KEY, 0, LOGS_RING_BUFFER_SIZE - 1) if hasattr(client, "lrange") else []
            for raw in raw_list or []:
                try:
                    entry = json.loads(raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw)
                    if isinstance(entry, dict):
                        combined.append(entry)
                except Exception:
                    pass
        except Exception:
            pass

    local_entries = ring_buffer_handler.get_recent(limit=LOGS_RING_BUFFER_SIZE)
    seen = set()
    merged: List[Dict[str, Any]] = []
    for item in local_entries + combined:
        key = (item.get("timestamp"), item.get("correlation_id"), item.get("event"), item.get("message"))
        if key not in seen:
            seen.add(key)
            if not include_pii:
                sanitized = dict(item)
                if sanitized.get("user_id") not in (None, "", "anonymous"):
                    sanitized["user_id"] = "***"
                if "message" in sanitized:
                    sanitized["message"] = _sanitize_log_message_pii(sanitized["message"])
                merged.append(sanitized)
            else:
                merged.append(item)
    merged.sort(key=lambda x: str(x.get("timestamp", "")), reverse=True)
    filtered = filter_log_entries(
        merged,
        limit=limit,
        level=level,
        correlation_id=correlation_id,
        batch_id=batch_id,
        q=q,
    )
    return {"total": len(filtered), "items": filtered}


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8080"))
    ssl_certfile = os.getenv("SSL_CERTFILE") or None
    ssl_keyfile = os.getenv("SSL_KEYFILE") or None
    uvicorn_kwargs: Dict[str, Any] = {"host": "0.0.0.0", "port": port}
    if ssl_certfile and ssl_keyfile and os.path.isfile(ssl_certfile) and os.path.isfile(ssl_keyfile):
        uvicorn_kwargs["ssl_certfile"] = ssl_certfile
        uvicorn_kwargs["ssl_keyfile"] = ssl_keyfile
    uvicorn.run(app, **uvicorn_kwargs)
