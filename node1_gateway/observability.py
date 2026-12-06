"""
LuminaPV Observability, Structured JSON Logging, Correlation ID & Metrics Module
===============================================================================
Provides:
- ContextVar propagation for X-Correlation-ID, batch_id, module_id, and user_id
- Single-line JSON StructuredJsonFormatter (timestamp UTC ISO-8601, level, service,
  node_id, correlation_id, batch_id, module_id, user_id, event, latency_ms, message)
- RingBufferLogHandler (in-memory deque of last 200 events + async push to Redis
  list 'luminapv:logs:recent')
- Thread-safe MetricsCollector (HTTP requests, errors, batch counters, cache
  hits/misses, and CV stage latencies with avg & P95 percentiles)
- Prometheus exposition text formatter
"""

import asyncio
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import json
import logging
import math
import os
import sys
import threading
import time
from typing import Any, Callable, Deque, Dict, Iterator, List, Optional
import uuid

# Canonical module alias so single-process tests share one observability state
if __name__ == "node1_gateway.observability" and "observability" not in sys.modules:
    sys.modules["observability"] = sys.modules[__name__]
elif __name__ == "observability" and "node1_gateway.observability" not in sys.modules:
    sys.modules["node1_gateway.observability"] = sys.modules[__name__]

LOGS_REDIS_KEY = "luminapv:logs:recent"
LOGS_RING_BUFFER_SIZE = int(os.getenv("LOGS_RING_BUFFER_SIZE", "200"))

correlation_id_ctx: ContextVar[Optional[str]] = ContextVar("correlation_id", default=None)
batch_id_ctx: ContextVar[Optional[str]] = ContextVar("batch_id", default=None)
module_id_ctx: ContextVar[Optional[str]] = ContextVar("module_id", default=None)
user_id_ctx: ContextVar[Optional[str]] = ContextVar("user_id", default=None)
service_name_ctx: ContextVar[str] = ContextVar("service_name", default="node1_gateway")


def new_correlation_id(prefix: str = "corr") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


def get_correlation_id() -> Optional[str]:
    return correlation_id_ctx.get()


@contextmanager
def correlation_context(
    correlation_id: Optional[str] = None,
    batch_id: Optional[str] = None,
    module_id: Optional[str] = None,
    user_id: Optional[str] = None,
    service: Optional[str] = None,
) -> Iterator[str]:
    cid = correlation_id or get_correlation_id() or new_correlation_id()
    tokens = [correlation_id_ctx.set(cid)]
    if batch_id is not None:
        tokens.append(batch_id_ctx.set(batch_id))
    if module_id is not None:
        tokens.append(module_id_ctx.set(module_id))
    if user_id is not None:
        tokens.append(user_id_ctx.set(user_id))
    if service is not None:
        tokens.append(service_name_ctx.set(service))
    try:
        yield cid
    finally:
        for tok in reversed(tokens):
            tok.var.reset(tok)


def _normalize_level(level_name: str) -> str:
    up = str(level_name or "INFO").upper()
    if up == "WARNING":
        return "WARN"
    if up in ("CRITICAL", "FATAL"):
        return "ERROR"
    return up


def _p95(values: List[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil(0.95 * len(ordered))) - 1))
    return round(float(ordered[idx]), 2)


def _avg(values: List[float]) -> float:
    if not values:
        return 0.0
    return round(sum(values) / float(len(values)), 2)


class StructuredJsonFormatter(logging.Formatter):
    """Formats Python LogRecord objects into canonical single-line JSON."""

    def __init__(self, service: str = "node1_gateway", node_id: str = "gateway-1") -> None:
        super().__init__()
        self.service = service
        self.node_id = node_id

    def build_log_dict(self, record: logging.LogRecord) -> Dict[str, Any]:
        ts = datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat()
        svc = getattr(record, "service", None) or (
            "node2_worker" if "worker" in record.name or "cv_engine" in record.name else service_name_ctx.get() or self.service
        )
        nid = getattr(record, "node_id", None) or (
            os.getenv("NODE_ID", "worker-1") if svc == "node2_worker" else self.node_id
        )
        cid = getattr(record, "correlation_id", None) or correlation_id_ctx.get()
        bid = getattr(record, "batch_id", None) or batch_id_ctx.get()
        mid = getattr(record, "module_id", None) or module_id_ctx.get()
        uid = getattr(record, "user_id", None) or user_id_ctx.get()
        event = getattr(record, "event", None) or record.name
        latency_ms = getattr(record, "latency_ms", None)

        return {
            "timestamp": ts,
            "level": _normalize_level(record.levelname),
            "service": svc,
            "node_id": nid,
            "correlation_id": cid,
            "batch_id": bid,
            "module_id": mid,
            "user_id": uid,
            "event": event,
            "latency_ms": round(float(latency_ms), 2) if latency_ms is not None else None,
            "message": record.getMessage(),
        }

    def format(self, record: logging.LogRecord) -> str:
        return json.dumps(self.build_log_dict(record), ensure_ascii=False)


class RingBufferLogHandler(logging.Handler):
    """Stores recent structured log entries in a bounded ring buffer and mirrors to Redis."""

    def __init__(
        self,
        formatter: StructuredJsonFormatter,
        max_items: int = LOGS_RING_BUFFER_SIZE,
    ) -> None:
        super().__init__(level=logging.INFO)
        self.json_formatter = formatter
        self._buffer: Deque[Dict[str, Any]] = deque(maxlen=max_items)
        self._lock = threading.Lock()
        self._redis_provider: Optional[Callable[[], Any]] = None

    def set_redis_provider(self, provider: Callable[[], Any]) -> None:
        self._redis_provider = provider

    def append_entry(self, entry: Dict[str, Any]) -> None:
        with self._lock:
            self._buffer.appendleft(entry)
        self._schedule_redis_push(entry)

    def _schedule_redis_push(self, entry: Dict[str, Any]) -> None:
        if self._redis_provider is None:
            return
        try:
            client = self._redis_provider()
            if client is None:
                return
            loop = asyncio.get_running_loop()
            payload = json.dumps(entry, ensure_ascii=False)

            async def _push() -> None:
                try:
                    await client.lpush(LOGS_REDIS_KEY, payload)
                    await client.ltrim(LOGS_REDIS_KEY, 0, LOGS_RING_BUFFER_SIZE - 1)
                except Exception:
                    pass

            loop.create_task(_push())
        except Exception:
            pass

    def emit(self, record: logging.LogRecord) -> None:
        try:
            entry = self.json_formatter.build_log_dict(record)
            self.append_entry(entry)
        except Exception:
            pass

    def get_recent(
        self,
        limit: int = 100,
        level: Optional[str] = None,
        correlation_id: Optional[str] = None,
        batch_id: Optional[str] = None,
        q: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._buffer)
        return filter_log_entries(
            items,
            limit=limit,
            level=level,
            correlation_id=correlation_id,
            batch_id=batch_id,
            q=q,
        )

    def clear(self) -> None:
        with self._lock:
            self._buffer.clear()


def filter_log_entries(
    entries: List[Dict[str, Any]],
    limit: int = 100,
    level: Optional[str] = None,
    correlation_id: Optional[str] = None,
    batch_id: Optional[str] = None,
    q: Optional[str] = None,
) -> List[Dict[str, Any]]:
    lvl = _normalize_level(level) if level and level.upper() != "ALL" else None
    cid_q = correlation_id.strip() if correlation_id else None
    bid_q = batch_id.strip() if batch_id else None
    search_q = q.strip().lower() if q else None

    out: List[Dict[str, Any]] = []
    for item in entries:
        if lvl and _normalize_level(str(item.get("level", ""))) != lvl:
            continue
        if cid_q and item.get("correlation_id") != cid_q:
            continue
        if bid_q and item.get("batch_id") != bid_q:
            continue
        if search_q:
            haystack = " ".join([
                str(item.get("correlation_id") or ""),
                str(item.get("batch_id") or ""),
                str(item.get("module_id") or ""),
                str(item.get("event") or ""),
                str(item.get("message") or ""),
                str(item.get("service") or ""),
            ]).lower()
            if search_q not in haystack:
                continue
        out.append(item)
        if len(out) >= limit:
            break
    return out


class MetricsCollector:
    """Thread-safe collector for HTTP, Queue, Cache and CV Stage inference latencies."""

    def __init__(self, window_size: int = 500) -> None:
        self._lock = threading.Lock()
        self.http_requests_total: int = 0
        self.http_errors_total: int = 0
        self.http_latencies_ms: Deque[float] = deque(maxlen=window_size)

        self.batches_queued_total: int = 0
        self.batches_completed_total: int = 0

        self.modules_processed_total: int = 0
        self.modules_failed_total: int = 0
        self.cache_hits_total: int = 0
        self.cache_misses_total: int = 0

        self.homography_ms: Deque[float] = deque(maxlen=window_size)
        self.grid_segmentation_ms: Deque[float] = deque(maxlen=window_size)
        self.yolo_inference_ms: Deque[float] = deque(maxlen=window_size)
        self.total_module_ms: Deque[float] = deque(maxlen=window_size)
        self.per_cell_ms: Deque[float] = deque(maxlen=window_size)

    def record_http_request(self, status_code: int, latency_ms: float) -> None:
        with self._lock:
            self.http_requests_total += 1
            if status_code >= 400:
                self.http_errors_total += 1
            self.http_latencies_ms.append(max(0.0, float(latency_ms)))

    def record_batch_queued(self) -> None:
        with self._lock:
            self.batches_queued_total += 1

    def record_batch_completed(self) -> None:
        with self._lock:
            self.batches_completed_total += 1

    def record_module_inference(
        self,
        total_ms: float,
        cell_count: int = 60,
        stages: Optional[Dict[str, float]] = None,
        cache_hit: bool = False,
        failed: bool = False,
    ) -> None:
        with self._lock:
            if failed:
                self.modules_failed_total += 1
            else:
                self.modules_processed_total += 1
            if cache_hit:
                self.cache_hits_total += 1
            else:
                self.cache_misses_total += 1

            self.total_module_ms.append(max(0.0, float(total_ms)))
            per_cell = float(total_ms) / float(max(1, cell_count))
            self.per_cell_ms.append(max(0.0, per_cell))
            if stages:
                if "homography_ms" in stages:
                    self.homography_ms.append(max(0.0, float(stages["homography_ms"])))
                if "grid_segmentation_ms" in stages:
                    self.grid_segmentation_ms.append(max(0.0, float(stages["grid_segmentation_ms"])))
                if "yolo_inference_ms" in stages:
                    self.yolo_inference_ms.append(max(0.0, float(stages["yolo_inference_ms"])))

    def record_cache_hit(self) -> None:
        with self._lock:
            self.cache_hits_total += 1
            self.modules_processed_total += 1

    def snapshot(
        self,
        queue_pending: int = 0,
        queue_inflight: int = 0,
        queue_dlq: int = 0,
    ) -> Dict[str, Any]:
        with self._lock:
            http_lats = list(self.http_latencies_ms)
            tot_lats = list(self.total_module_ms)
            cell_lats = list(self.per_cell_ms)
            homo_lats = list(self.homography_ms)
            grid_lats = list(self.grid_segmentation_ms)
            yolo_lats = list(self.yolo_inference_ms)

            total_cache_ops = self.cache_hits_total + self.cache_misses_total
            cache_hit_rate = round(self.cache_hits_total / float(total_cache_ops), 4) if total_cache_ops > 0 else 0.0
            err_rate = round(self.http_errors_total / float(self.http_requests_total), 4) if self.http_requests_total > 0 else 0.0

            return {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "batches": {
                    "queued_total": self.batches_queued_total,
                    "completed_total": self.batches_completed_total,
                },
                "modules": {
                    "processed_total": self.modules_processed_total,
                    "failed_total": self.modules_failed_total,
                    "cache_hits": self.cache_hits_total,
                    "cache_misses": self.cache_misses_total,
                    "cache_hit_rate": cache_hit_rate,
                },
                "inference_latency_ms": {
                    "count": len(tot_lats),
                    "avg_ms": _avg(tot_lats),
                    "p95_ms": _p95(tot_lats),
                    "avg_per_cell_ms": _avg(cell_lats),
                    "stages_avg_ms": {
                        "homography_ms": _avg(homo_lats),
                        "grid_segmentation_ms": _avg(grid_lats),
                        "yolo_inference_ms": _avg(yolo_lats),
                    },
                },
                "queues": {
                    "pending": int(queue_pending),
                    "inflight": int(queue_inflight),
                    "dlq": int(queue_dlq),
                },
                "http": {
                    "requests_total": self.http_requests_total,
                    "errors_total": self.http_errors_total,
                    "error_rate": err_rate,
                    "avg_latency_ms": _avg(http_lats),
                    "p95_latency_ms": _p95(http_lats),
                },
            }


def format_prometheus_metrics(snap: Dict[str, Any]) -> str:
    """Renders collected metrics in Prometheus text exposition format."""
    m = snap.get("modules", {})
    b = snap.get("batches", {})
    inf = snap.get("inference_latency_ms", {})
    st = inf.get("stages_avg_ms", {})
    q = snap.get("queues", {})
    h = snap.get("http", {})
    lines = [
        "# HELP luminapv_batches_queued_total Total batches queued",
        "# TYPE luminapv_batches_queued_total counter",
        f"luminapv_batches_queued_total {b.get('queued_total', 0)}",
        "# HELP luminapv_modules_processed_total Total modules processed",
        "# TYPE luminapv_modules_processed_total counter",
        f"luminapv_modules_processed_total {m.get('processed_total', 0)}",
        "# HELP luminapv_modules_failed_total Total modules failed",
        "# TYPE luminapv_modules_failed_total counter",
        f"luminapv_modules_failed_total {m.get('failed_total', 0)}",
        "# HELP luminapv_cache_hits_total Total distributed cache hits",
        "# TYPE luminapv_cache_hits_total counter",
        f"luminapv_cache_hits_total {m.get('cache_hits', 0)}",
        "# HELP luminapv_inference_latency_avg_ms Average module inference latency in ms",
        "# TYPE luminapv_inference_latency_avg_ms gauge",
        f"luminapv_inference_latency_avg_ms {inf.get('avg_ms', 0.0)}",
        f"luminapv_inference_latency_p95_ms {inf.get('p95_ms', 0.0)}",
        f"luminapv_inference_stage_homography_ms {st.get('homography_ms', 0.0)}",
        f"luminapv_inference_stage_grid_ms {st.get('grid_segmentation_ms', 0.0)}",
        f"luminapv_inference_stage_yolo_ms {st.get('yolo_inference_ms', 0.0)}",
        f"luminapv_queue_pending {q.get('pending', 0)}",
        f"luminapv_queue_inflight {q.get('inflight', 0)}",
        f"luminapv_queue_dlq {q.get('dlq', 0)}",
        f"luminapv_http_requests_total {h.get('requests_total', 0)}",
        f"luminapv_http_errors_total {h.get('errors_total', 0)}",
    ]
    return "\n".join(lines) + "\n"


json_formatter = StructuredJsonFormatter()
ring_buffer_handler = RingBufferLogHandler(json_formatter)
metrics_collector = MetricsCollector()


def configure_structured_logging(service: str = "node1_gateway", node_id: str = "gateway-1") -> None:
    """Configures JSON formatting and ring-buffer log capture without breaking logger propagation."""
    json_formatter.service = service
    json_formatter.node_id = node_id
    target_loggers = [
        logging.getLogger("node1_gateway"),
        logging.getLogger("node1_gateway.auth"),
        logging.getLogger("node1_gateway.history"),
        logging.getLogger("node1_gateway.sqs_audit"),
        logging.getLogger("node2_worker"),
        logging.getLogger("node2_worker.task_consumer"),
        logging.getLogger("cv_engine"),
    ]
    for lg in target_loggers:
        lg.setLevel(logging.INFO)
        if ring_buffer_handler not in lg.handlers:
            lg.addHandler(ring_buffer_handler)
        lg.propagate = True

    root = logging.getLogger()
    for h in root.handlers:
        if isinstance(h, logging.StreamHandler) and not isinstance(h, RingBufferLogHandler):
            h.setFormatter(json_formatter)


def emit_event(
    logger_obj: logging.Logger,
    level: str,
    event: str,
    message: str,
    latency_ms: Optional[float] = None,
    batch_id: Optional[str] = None,
    module_id: Optional[str] = None,
    user_id: Optional[str] = None,
    correlation_id: Optional[str] = None,
    service: Optional[str] = None,
    node_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Emits a structured log record enriched with observability context fields."""
    lvl_up = _normalize_level(level)
    py_level = logging.ERROR if lvl_up == "ERROR" else (logging.WARNING if lvl_up == "WARN" else logging.INFO)
    extra = {
        "event": event,
        "latency_ms": latency_ms,
        "batch_id": batch_id or batch_id_ctx.get(),
        "module_id": module_id or module_id_ctx.get(),
        "user_id": user_id or user_id_ctx.get(),
        "correlation_id": correlation_id or correlation_id_ctx.get(),
        "service": service or service_name_ctx.get() or json_formatter.service,
        "node_id": node_id or json_formatter.node_id,
    }
    logger_obj.log(py_level, message, extra=extra)
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "level": lvl_up,
        "event": event,
        "correlation_id": extra["correlation_id"],
        "batch_id": extra["batch_id"],
        "module_id": extra["module_id"],
        "message": message,
        "latency_ms": latency_ms,
    }
