"""
LuminaPV Worker Observability Bridge (Node 2 Worker)
====================================================
In monorepo / unit / E2E test execution, binds to node1_gateway.observability so
ContextVars, RingBufferLogHandler, and MetricsCollector share a single process-wide state.
Inside isolated Node 2 Docker containers, provides the standalone implementation.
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
from typing import Any, Callable, Deque, Dict, Iterator, List, Optional
import uuid

try:
    from node1_gateway.observability import (
        LOGS_REDIS_KEY,
        LOGS_RING_BUFFER_SIZE,
        MetricsCollector,
        RingBufferLogHandler,
        StructuredJsonFormatter,
        batch_id_ctx,
        configure_structured_logging,
        correlation_context,
        correlation_id_ctx,
        emit_event,
        filter_log_entries,
        format_prometheus_metrics,
        get_correlation_id,
        json_formatter,
        metrics_collector,
        module_id_ctx,
        new_correlation_id,
        ring_buffer_handler,
        service_name_ctx,
        user_id_ctx,
    )
except ImportError:
    LOGS_REDIS_KEY = "luminapv:logs:recent"
    LOGS_RING_BUFFER_SIZE = int(os.getenv("LOGS_RING_BUFFER_SIZE", "200"))

    correlation_id_ctx: ContextVar[Optional[str]] = ContextVar("correlation_id", default=None)
    batch_id_ctx: ContextVar[Optional[str]] = ContextVar("batch_id", default=None)
    module_id_ctx: ContextVar[Optional[str]] = ContextVar("module_id", default=None)
    user_id_ctx: ContextVar[Optional[str]] = ContextVar("user_id", default=None)
    service_name_ctx: ContextVar[str] = ContextVar("service_name", default="node2_worker")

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
        return round(sum(values) / float(len(values)), 2) if values else 0.0

    class StructuredJsonFormatter(logging.Formatter):
        def __init__(self, service: str = "node2_worker", node_id: str = "worker-1") -> None:
            super().__init__()
            self.service = service
            self.node_id = node_id

        def build_log_dict(self, record: logging.LogRecord) -> Dict[str, Any]:
            ts = datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat()
            svc = getattr(record, "service", None) or service_name_ctx.get() or self.service
            nid = getattr(record, "node_id", None) or os.getenv("NODE_ID", self.node_id)
            latency_ms = getattr(record, "latency_ms", None)
            return {
                "timestamp": ts,
                "level": _normalize_level(record.levelname),
                "service": svc,
                "node_id": nid,
                "correlation_id": getattr(record, "correlation_id", None) or correlation_id_ctx.get(),
                "batch_id": getattr(record, "batch_id", None) or batch_id_ctx.get(),
                "module_id": getattr(record, "module_id", None) or module_id_ctx.get(),
                "user_id": getattr(record, "user_id", None) or user_id_ctx.get(),
                "event": getattr(record, "event", None) or record.name,
                "latency_ms": round(float(latency_ms), 2) if latency_ms is not None else None,
                "message": record.getMessage(),
            }

        def format(self, record: logging.LogRecord) -> str:
            return json.dumps(self.build_log_dict(record), ensure_ascii=False)

    def filter_log_entries(
        entries: List[Dict[str, Any]],
        limit: int = 100,
        level: Optional[str] = None,
        correlation_id: Optional[str] = None,
        batch_id: Optional[str] = None,
        q: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        return entries[:limit]

    class RingBufferLogHandler(logging.Handler):
        def __init__(self, formatter: StructuredJsonFormatter, max_items: int = LOGS_RING_BUFFER_SIZE) -> None:
            super().__init__(level=logging.INFO)
            self.json_formatter = formatter
            self._buffer: Deque[Dict[str, Any]] = deque(maxlen=max_items)
            self._lock = threading.Lock()
            self._redis_provider: Optional[Callable[[], Any]] = None

        def set_redis_provider(self, provider: Callable[[], Any]) -> None:
            self._redis_provider = provider

        def emit(self, record: logging.LogRecord) -> None:
            try:
                entry = self.json_formatter.build_log_dict(record)
                with self._lock:
                    self._buffer.appendleft(entry)
                if self._redis_provider is not None:
                    client = self._redis_provider()
                    if client is not None:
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

        def get_recent(self, limit: int = 100, **kwargs: Any) -> List[Dict[str, Any]]:
            with self._lock:
                return list(self._buffer)[:limit]

    class MetricsCollector:
        def __init__(self, window_size: int = 500) -> None:
            self._lock = threading.Lock()
            self.http_requests_total = 0
            self.http_errors_total = 0
            self.http_latencies_ms: Deque[float] = deque(maxlen=window_size)
            self.batches_queued_total = 0
            self.batches_completed_total = 0
            self.modules_processed_total = 0
            self.modules_failed_total = 0
            self.cache_hits_total = 0
            self.cache_misses_total = 0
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
                self.per_cell_ms.append(max(0.0, float(total_ms) / float(max(1, cell_count))))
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

        def snapshot(self, queue_pending: int = 0, queue_inflight: int = 0, queue_dlq: int = 0) -> Dict[str, Any]:
            with self._lock:
                return {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "batches": {"queued_total": self.batches_queued_total, "completed_total": self.batches_completed_total},
                    "modules": {
                        "processed_total": self.modules_processed_total,
                        "failed_total": self.modules_failed_total,
                        "cache_hits": self.cache_hits_total,
                        "cache_misses": self.cache_misses_total,
                        "cache_hit_rate": 0.0,
                    },
                    "inference_latency_ms": {
                        "count": len(self.total_module_ms),
                        "avg_ms": _avg(list(self.total_module_ms)),
                        "p95_ms": _p95(list(self.total_module_ms)),
                        "avg_per_cell_ms": _avg(list(self.per_cell_ms)),
                        "stages_avg_ms": {
                            "homography_ms": _avg(list(self.homography_ms)),
                            "grid_segmentation_ms": _avg(list(self.grid_segmentation_ms)),
                            "yolo_inference_ms": _avg(list(self.yolo_inference_ms)),
                        },
                    },
                    "queues": {"pending": queue_pending, "inflight": queue_inflight, "dlq": queue_dlq},
                    "http": {
                        "requests_total": self.http_requests_total,
                        "errors_total": self.http_errors_total,
                        "error_rate": 0.0,
                        "avg_latency_ms": _avg(list(self.http_latencies_ms)),
                        "p95_latency_ms": _p95(list(self.http_latencies_ms)),
                    },
                }

    def format_prometheus_metrics(snap: Dict[str, Any]) -> str:
        return f"luminapv_modules_processed_total {snap.get('modules', {}).get('processed_total', 0)}\n"

    json_formatter = StructuredJsonFormatter()
    ring_buffer_handler = RingBufferLogHandler(json_formatter)
    metrics_collector = MetricsCollector()

    def configure_structured_logging(service: str = "node2_worker", node_id: str = "worker-1") -> None:
        json_formatter.service = service
        json_formatter.node_id = node_id
        for name in ("node2_worker", "node2_worker.task_consumer", "cv_engine"):
            lg = logging.getLogger(name)
            lg.setLevel(logging.INFO)
            if ring_buffer_handler not in lg.handlers:
                lg.addHandler(ring_buffer_handler)
            lg.propagate = True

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
        return extra
