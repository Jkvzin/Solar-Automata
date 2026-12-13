"""
LuminaPV Active Learning Collector (Human-in-the-Loop)
======================================================
Isola e persiste de forma assíncrona (não-bloqueante e tolerante a falhas de I/O)
apenas recortes de células cuja probabilidade bruta P(defeituosa) esteja na
zona cinzenta configurável (padrão: 0.50 <= P(defeituosa) <= 0.75).

- Salva PNG sem perda do crop original (antes do resize 224x224) em:
    <ACTIVE_LEARNING_DIR>/uncertain_crops/<YYYY-MM-DD>/<sample>.png
- Upload opcional para AWS S3 sob:
    active_learning/uncertain_crops/<YYYY-MM-DD>/<sample>.png
- Registra metadados estruturados em <ACTIVE_LEARNING_DIR>/manifest.jsonl.
"""

import base64
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Dict, List, Optional
import uuid

import cv2
import numpy as np

# Ensure identical module identity across different sys.path import roots
if __name__ == "node2_worker.active_learning" and "active_learning" not in sys.modules:
    sys.modules["active_learning"] = sys.modules[__name__]
elif __name__ == "active_learning" and "node2_worker.active_learning" not in sys.modules:
    sys.modules["node2_worker.active_learning"] = sys.modules[__name__]

logger = logging.getLogger("node2_worker.active_learning")


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return str(raw).strip().lower() in ("true", "1", "yes", "on")


def _parse_float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


class ActiveLearningCollector:
    """
    Coletor assíncrono de amostras na zona cinzenta para curadoria humana (Active Learning).
    """

    def __init__(
        self,
        base_dir: Optional[str] = None,
        min_conf: Optional[float] = None,
        max_conf: Optional[float] = None,
        enabled: Optional[bool] = None,
        aws_ingestion_enabled: Optional[bool] = None,
        bucket_name: Optional[str] = None,
        s3_client: Optional[Any] = None,
        max_workers: int = 1,
        node_id: Optional[str] = None,
        max_pending_tasks: int = 256,
    ) -> None:
        self._base_dir_override = base_dir
        self._min_conf_override = min_conf
        self._max_conf_override = max_conf
        self._enabled_override = enabled
        self._aws_enabled_override = aws_ingestion_enabled
        self._bucket_override = bucket_name
        self._s3_client = s3_client
        self._node_id_override = node_id
        self._max_workers = max(1, int(max_workers))
        self.max_pending_tasks = max(1, int(max_pending_tasks))

        self._executor = ThreadPoolExecutor(max_workers=self._max_workers, thread_name_prefix="luminapv-al")
        self._executor_shutdown = False
        self._manifest_lock = threading.Lock()
        self._futures_lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._pending_futures: List[Future] = []

        self.samples_collected: int = 0
        self.samples_skipped: int = 0
        self.samples_dropped: int = 0
        self.s3_uploads: int = 0
        self.io_errors: int = 0

    @property
    def enabled(self) -> bool:
        if self._enabled_override is not None:
            return self._enabled_override
        return _parse_bool_env("ACTIVE_LEARNING_ENABLED", True)

    @property
    def min_conf(self) -> float:
        if self._min_conf_override is not None:
            return float(self._min_conf_override)
        return _parse_float_env("ACTIVE_LEARNING_MIN_CONF", 0.50)

    @property
    def max_conf(self) -> float:
        if self._max_conf_override is not None:
            return float(self._max_conf_override)
        return _parse_float_env("ACTIVE_LEARNING_MAX_CONF", 0.75)

    @property
    def base_dir(self) -> Path:
        raw_dir = self._base_dir_override or os.getenv("ACTIVE_LEARNING_DIR", "active_learning")
        return Path(raw_dir)

    @property
    def node_id(self) -> str:
        if self._node_id_override is not None:
            return str(self._node_id_override).strip()
        return os.getenv("NODE_ID", "").strip()

    @property
    def manifest_path(self) -> Path:
        nid = self.node_id
        if nid:
            safe_node = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in nid)
            if safe_node:
                return self.base_dir / f"manifest.{safe_node}.jsonl"
        return self.base_dir / "manifest.jsonl"

    @property
    def aws_ingestion_enabled(self) -> bool:
        if self._aws_enabled_override is not None:
            return self._aws_enabled_override
        return _parse_bool_env("AWS_INGESTION_ENABLED", False)

    @property
    def bucket_name(self) -> str:
        return self._bucket_override or os.getenv(
            "AWS_S3_BUCKET",
            "dataset-paineis-solares-joaoguilherme-joaovictor-gustavo-2026",
        )

    def set_s3_client(self, s3_client: Optional[Any], bucket_name: Optional[str] = None, aws_enabled: Optional[bool] = None) -> None:
        self._s3_client = s3_client
        if bucket_name is not None:
            self._bucket_override = bucket_name
        if aws_enabled is not None:
            self._aws_enabled_override = aws_enabled

    def is_uncertain_prob(self, prob_defeituosa: float) -> bool:
        """Retorna True somente se min_conf <= prob_defeituosa <= max_conf."""
        p = float(prob_defeituosa)
        return self.min_conf <= p <= self.max_conf

    def _ensure_executor(self) -> ThreadPoolExecutor:
        if self._executor_shutdown:
            self._executor = ThreadPoolExecutor(max_workers=self._max_workers, thread_name_prefix="luminapv-al")
            self._executor_shutdown = False
        return self._executor

    def _persist_single_sample(
        self,
        crop_copy: np.ndarray,
        module_id: str,
        filename: str,
        row: int,
        col: int,
        prob_defeituosa: float,
        predicted_label: str,
        model_sha256: str,
        base_dir: Path,
        manifest_file: Path,
        aws_enabled: bool,
        bucket_name: str,
        s3_client: Optional[Any],
    ) -> Optional[Dict[str, Any]]:
        try:
            now_dt = datetime.now(timezone.utc)
            date_str = now_dt.strftime("%Y-%m-%d")
            sample_id = uuid.uuid4().hex
            safe_mod = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in module_id)
            crop_filename = f"{safe_mod}_r{row:02d}_c{col:02d}_{sample_id[:8]}.png"
            rel_crop_path = Path("uncertain_crops") / date_str / crop_filename
            abs_crop_path = base_dir / rel_crop_path
            abs_crop_path.parent.mkdir(parents=True, exist_ok=True)

            ok, png_buf = cv2.imencode(".png", crop_copy)
            if not ok or png_buf is None:
                raise RuntimeError("cv2.imencode('.png', ...) returned False.")

            png_bytes = png_buf.tobytes()
            abs_crop_path.write_bytes(png_bytes)

            s3_key: Optional[str] = None
            if aws_enabled and s3_client is not None and bucket_name:
                candidate_s3_key = f"active_learning/uncertain_crops/{date_str}/{crop_filename}"
                try:
                    s3_client.put_object(
                        Bucket=bucket_name,
                        Key=candidate_s3_key,
                        Body=png_bytes,
                        ContentType="image/png",
                        ServerSideEncryption="AES256",
                    )
                    s3_key = candidate_s3_key
                    with self._stats_lock:
                        self.s3_uploads += 1
                except Exception as s3_exc:
                    s3_key = None
                    logger.warning(
                        "ActiveLearning S3 upload skipped due to I/O error (%s): %s",
                        candidate_s3_key,
                        s3_exc,
                    )
                    with self._stats_lock:
                        self.io_errors += 1

            record = {
                "sample_id": sample_id,
                "module_id": module_id,
                "filename": filename,
                "row": int(row),
                "col": int(col),
                "prob_defeituosa": round(float(prob_defeituosa), 4),
                "predicted_label": predicted_label,
                "model_sha256": model_sha256,
                "crop_path": rel_crop_path.as_posix(),
                "s3_key": s3_key,
                "review_status": "pending",
                "timestamp": now_dt.isoformat(),
            }

            manifest_file.parent.mkdir(parents=True, exist_ok=True)
            with self._manifest_lock:
                with manifest_file.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")

            with self._stats_lock:
                self.samples_collected += 1
            return record
        except Exception as exc:
            with self._stats_lock:
                self.io_errors += 1
            logger.warning("ActiveLearning persistence failure (non-blocking): %s", exc)
            return None

    def enqueue_if_uncertain(
        self,
        raw_crop: np.ndarray,
        module_id: str,
        filename: str,
        row: int,
        col: int,
        prob_defeituosa: float,
        predicted_label: str,
        model_sha256: str,
    ) -> bool:
        """
        Agenda persistência em background se Active Learning estiver habilitado e
        `min_conf <= prob_defeituosa <= max_conf`. Nunca propaga exceções de I/O.
        """
        if not self.enabled:
            return False
        if not self.is_uncertain_prob(prob_defeituosa):
            with self._stats_lock:
                self.samples_skipped += 1
            return False
        if raw_crop is None or raw_crop.size == 0:
            with self._stats_lock:
                self.samples_skipped += 1
            return False

        try:
            crop_copy = np.ascontiguousarray(raw_crop.copy(), dtype=np.uint8)
            with self._futures_lock:
                self._pending_futures = [f for f in self._pending_futures if not f.done()]
                if len(self._pending_futures) >= self.max_pending_tasks:
                    with self._stats_lock:
                        self.samples_dropped += 1
                    logger.warning(
                        "ActiveLearning backlog full (%d pending); dropping uncertain cell %s (%d,%d).",
                        len(self._pending_futures),
                        module_id,
                        row,
                        col,
                    )
                    return False

                executor = self._ensure_executor()
                fut = executor.submit(
                    self._persist_single_sample,
                    crop_copy,
                    module_id,
                    filename,
                    row,
                    col,
                    float(prob_defeituosa),
                    predicted_label,
                    model_sha256,
                    self.base_dir,
                    self.manifest_path,
                    self.aws_ingestion_enabled,
                    self.bucket_name,
                    self._s3_client,
                )
                self._pending_futures.append(fut)
            return True
        except Exception as exc:
            with self._stats_lock:
                self.io_errors += 1
            logger.warning("ActiveLearning enqueue error (non-blocking): %s", exc)
            return False

    def collect_module_uncertain_cells(
        self,
        segmented_cells: List[Dict[str, Any]],
        raw_defect_probs: Dict[tuple, float],
        cells: List[Any],
        module_id: str,
        filename: str,
        model_sha256: str,
    ) -> int:
        """
        Inspeciona todas as células de um módulo e agenda aquelas cuja probabilidade
        bruta P(defeituosa) caiu na zona cinzenta configurável.
        """
        if not self.enabled or not segmented_cells or not cells:
            return 0

        enqueued = 0
        cell_by_pos = {(int(c.row), int(c.col)): c for c in cells}
        for item in segmented_cells:
            r = int(item["row"])
            c = int(item["col"])
            if (r, c) not in raw_defect_probs:
                continue
            prob_def = float(raw_defect_probs[(r, c)])
            inspected = cell_by_pos.get((r, c))
            pred_label = "defeituosa" if (inspected and inspected.is_defective) else "boa"
            if self.enqueue_if_uncertain(
                raw_crop=item["image"],
                module_id=module_id,
                filename=filename,
                row=r,
                col=c,
                prob_defeituosa=prob_def,
                predicted_label=pred_label,
                model_sha256=model_sha256,
            ):
                enqueued += 1
        return enqueued

    def flush(self, timeout: float = 5.0) -> None:
        """Aguarda a conclusão das tarefas em background respeitando deadline global único."""
        with self._futures_lock:
            pending = list(self._pending_futures)
        deadline = time.monotonic() + max(0.0, float(timeout))
        for fut in pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                break
            try:
                fut.result(timeout=remaining)
            except Exception:
                pass
        with self._futures_lock:
            self._pending_futures = [f for f in self._pending_futures if not f.done()]

    def shutdown(self, timeout: float = 3.0) -> None:
        """Drena tarefas pendentes dentro do timeout e encerra o executor de I/O."""
        self.flush(timeout=timeout)
        with self._futures_lock:
            if not self._executor_shutdown:
                self._executor.shutdown(wait=False)
                self._executor_shutdown = True

    def _collect_manifest_files(self) -> List[Path]:
        files: List[Path] = []
        default_manifest = self.base_dir / "manifest.jsonl"
        if default_manifest.is_file():
            files.append(default_manifest)
        if self.base_dir.is_dir():
            for shard in sorted(self.base_dir.glob("manifest.*.jsonl")):
                if shard.is_file() and shard not in files:
                    files.append(shard)
        return files

    def _collect_review_files(self) -> List[Path]:
        files: List[Path] = []
        default_reviews = self.base_dir / "reviews.jsonl"
        if default_reviews.is_file():
            files.append(default_reviews)
        if self.base_dir.is_dir():
            for shard in sorted(self.base_dir.glob("reviews.*.jsonl")):
                if shard.is_file() and shard not in files:
                    files.append(shard)
        return files

    def _reviews_shard_path(self) -> Path:
        manifest_name = self.manifest_path.name
        if manifest_name.startswith("manifest.") and manifest_name.endswith(".jsonl") and manifest_name != "manifest.jsonl":
            shard_suffix = manifest_name[len("manifest."):]
            return self.base_dir / f"reviews.{shard_suffix}"
        return self.base_dir / "reviews.jsonl"

    def _load_review_overlay(self) -> Dict[str, Dict[str, Any]]:
        """Lê o journal append-only de revisões humanas (reviews*.jsonl) ordenado por timestamp."""
        overlay: Dict[str, Dict[str, Any]] = {}
        for rev_file in self._collect_review_files():
            try:
                lines = rev_file.read_text(encoding="utf-8").splitlines()
            except Exception:
                continue
            for line in lines:
                s = line.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                except Exception:
                    continue
                sid = str(rec.get("sample_id") or "").strip()
                if not sid:
                    continue
                prev = overlay.get(sid)
                if prev is None or str(rec.get("reviewed_at") or "") >= str(prev.get("reviewed_at") or ""):
                    overlay[sid] = rec
        return overlay

    def _read_crop_data_uri(self, crop_path_str: str) -> Optional[str]:
        if not crop_path_str:
            return None
        try:
            raw_path = Path(str(crop_path_str))
            if raw_path.is_absolute():
                return None
            resolved_base = self.base_dir.resolve()
            candidate = (resolved_base / raw_path).resolve()
            if not candidate.is_relative_to(resolved_base) or not candidate.is_file():
                return None
            b64 = base64.b64encode(candidate.read_bytes()).decode("ascii")
            return f"data:image/png;base64,{b64}"
        except Exception:
            return None

    def review_sample(
        self,
        sample_id: str,
        human_label: str,
        reviewed_by: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Registra o rótulo humano ('boa' ou 'defeituosa') e review_status='reviewed'
        de forma segura entre múltiplos workers usando journal append-only (reviews.<node>.jsonl),
        evitando reescrita destrutiva de manifestos de outros processos.
        """
        sid = str(sample_id or "").strip()
        label = str(human_label or "").strip().lower()
        if label not in ("boa", "defeituosa"):
            raise ValueError("human_label must be 'boa' or 'defeituosa'.")
        if not sid:
            return None

        now_iso = datetime.now(timezone.utc).isoformat()
        target_record: Optional[Dict[str, Any]] = None

        with self._manifest_lock:
            for manifest_file in self._collect_manifest_files():
                try:
                    lines = manifest_file.read_text(encoding="utf-8").splitlines()
                except Exception:
                    continue
                for line in lines:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        rec = json.loads(s)
                    except Exception:
                        continue
                    if str(rec.get("sample_id") or "") == sid:
                        target_record = dict(rec)
                        break
                if target_record is not None:
                    break

            if target_record is None:
                return None

            review_entry = {
                "sample_id": sid,
                "review_status": "reviewed",
                "human_label": label,
                "reviewed_label": label,
                "reviewed_by": reviewed_by or "operator",
                "reviewed_at": now_iso,
            }
            reviews_file = self._reviews_shard_path()
            reviews_file.parent.mkdir(parents=True, exist_ok=True)
            with reviews_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(review_entry, ensure_ascii=False) + "\n")

            target_record.update(review_entry)
            return target_record

    def get_queue(
        self,
        review_status: Optional[str] = "pending",
        limit: int = 50,
        offset: int = 0,
        flush_pending: bool = True,
        include_thumbs: bool = False,
    ) -> Dict[str, Any]:
        """
        Retorna estatísticas consolidadas e lista paginada dos manifestos JSONL (incluindo shards por NODE_ID).
        """
        if flush_pending:
            self.flush(timeout=0.5)

        all_records: List[Dict[str, Any]] = []
        seen_ids: set = set()
        with self._manifest_lock:
            review_overlay = self._load_review_overlay()
        for manifest_file in self._collect_manifest_files():
            try:
                with self._manifest_lock:
                    lines = manifest_file.read_text(encoding="utf-8").splitlines()
                for line in lines:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        rec = json.loads(s)
                    except Exception:
                        continue
                    sid = str(rec.get("sample_id") or "")
                    if sid:
                        if sid in seen_ids:
                            continue
                        seen_ids.add(sid)
                        if sid in review_overlay:
                            rec = {**rec, **review_overlay[sid]}
                    all_records.append(rec)
            except Exception as exc:
                logger.warning("Failed to read ActiveLearning manifest (%s): %s", manifest_file, exc)

        pending_count = sum(
            1 for r in all_records
            if str(r.get("review_status") or "pending").strip().lower() == "pending"
        )
        reviewed_count = sum(
            1 for r in all_records
            if str(r.get("review_status") or "").strip().lower() in ("reviewed", "approved", "curated")
        )

        status_filter = (review_status or "").strip().lower()
        if status_filter and status_filter != "all":
            filtered = [
                r for r in all_records
                if str(r.get("review_status") or "pending").strip().lower() == status_filter
            ]
        else:
            filtered = all_records

        # Mais recentes primeiro (ordenação determinística mesmo agregando múltiplos shards)
        ordered = sorted(
            filtered,
            key=lambda r: (str(r.get("timestamp", "")), str(r.get("sample_id", ""))),
            reverse=True,
        )
        paginated = ordered[offset:offset + limit]
        if include_thumbs:
            enriched_items: List[Dict[str, Any]] = []
            for rec in paginated:
                item_copy = dict(rec)
                thumb = self._read_crop_data_uri(str(item_copy.get("crop_path") or ""))
                if thumb:
                    item_copy["thumb_data_uri"] = thumb
                enriched_items.append(item_copy)
            paginated = enriched_items

        return {
            "enabled": self.enabled,
            "gray_zone": {"min_conf": self.min_conf, "max_conf": self.max_conf},
            "total_samples": len(all_records),
            "pending_count": pending_count,
            "reviewed_count": reviewed_count,
            "filtered_count": len(filtered),
            "limit": limit,
            "offset": offset,
            "items": paginated,
        }

    def get_stats(self) -> Dict[str, Any]:
        with self._stats_lock:
            collected = self.samples_collected
            skipped = self.samples_skipped
            dropped = self.samples_dropped
            uploads = self.s3_uploads
            errors = self.io_errors
        return {
            "enabled": self.enabled,
            "min_conf": self.min_conf,
            "max_conf": self.max_conf,
            "samples_collected": collected,
            "samples_skipped": skipped,
            "samples_dropped": dropped,
            "s3_uploads": uploads,
            "io_errors": errors,
        }


active_learning_collector = ActiveLearningCollector()
