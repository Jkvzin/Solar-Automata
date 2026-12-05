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

from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sys
import threading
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
    ) -> None:
        self._base_dir_override = base_dir
        self._min_conf_override = min_conf
        self._max_conf_override = max_conf
        self._enabled_override = enabled
        self._aws_enabled_override = aws_ingestion_enabled
        self._bucket_override = bucket_name
        self._s3_client = s3_client

        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="luminapv-al")
        self._manifest_lock = threading.Lock()
        self._futures_lock = threading.Lock()
        self._pending_futures: List[Future] = []

        self.samples_collected: int = 0
        self.samples_skipped: int = 0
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
    def manifest_path(self) -> Path:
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
                s3_key = f"active_learning/uncertain_crops/{date_str}/{crop_filename}"
                try:
                    s3_client.put_object(
                        Bucket=bucket_name,
                        Key=s3_key,
                        Body=png_bytes,
                        ContentType="image/png",
                        ServerSideEncryption="AES256",
                    )
                    self.s3_uploads += 1
                except Exception as s3_exc:
                    logger.warning(
                        "ActiveLearning S3 upload skipped due to I/O error (%s): %s",
                        s3_key,
                        s3_exc,
                    )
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

            manifest_file = base_dir / "manifest.jsonl"
            manifest_file.parent.mkdir(parents=True, exist_ok=True)
            with self._manifest_lock:
                with manifest_file.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")

            self.samples_collected += 1
            return record
        except Exception as exc:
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
            self.samples_skipped += 1
            return False
        if raw_crop is None or raw_crop.size == 0:
            self.samples_skipped += 1
            return False

        try:
            crop_copy = np.ascontiguousarray(raw_crop.copy(), dtype=np.uint8)
            fut = self._executor.submit(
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
                self.aws_ingestion_enabled,
                self.bucket_name,
                self._s3_client,
            )
            with self._futures_lock:
                self._pending_futures = [f for f in self._pending_futures if not f.done()]
                self._pending_futures.append(fut)
            return True
        except Exception as exc:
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
        """Aguarda a conclusão das tarefas em background (útil no shutdown e em testes)."""
        with self._futures_lock:
            pending = list(self._pending_futures)
        for fut in pending:
            try:
                fut.result(timeout=timeout)
            except Exception:
                pass
        with self._futures_lock:
            self._pending_futures = [f for f in self._pending_futures if not f.done()]

    def get_queue(
        self,
        review_status: Optional[str] = "pending",
        limit: int = 50,
        offset: int = 0,
    ) -> Dict[str, Any]:
        """
        Retorna estatísticas consolidadas e lista paginada do manifesto JSONL.
        """
        self.flush(timeout=2.0)
        manifest_file = self.manifest_path
        all_records: List[Dict[str, Any]] = []
        if manifest_file.is_file():
            try:
                with self._manifest_lock:
                    lines = manifest_file.read_text(encoding="utf-8").splitlines()
                for line in lines:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        all_records.append(json.loads(s))
                    except Exception:
                        continue
            except Exception as exc:
                logger.warning("Failed to read ActiveLearning manifest: %s", exc)

        pending_count = sum(1 for r in all_records if r.get("review_status", "pending") == "pending")
        reviewed_count = sum(1 for r in all_records if r.get("review_status") in ("reviewed", "approved", "curated"))

        if review_status and review_status.lower() != "all":
            filtered = [r for r in all_records if str(r.get("review_status", "")).lower() == review_status.lower()]
        else:
            filtered = all_records

        # Mais recentes primeiro
        ordered = list(reversed(filtered))
        paginated = ordered[offset:offset + limit]

        return {
            "enabled": self.enabled,
            "gray_zone": {"min_conf": self.min_conf, "max_conf": self.max_conf},
            "active_learning_dir": str(self.base_dir),
            "total_samples": len(all_records),
            "pending_count": pending_count,
            "reviewed_count": reviewed_count,
            "filtered_count": len(filtered),
            "limit": limit,
            "offset": offset,
            "items": paginated,
        }

    def get_stats(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "min_conf": self.min_conf,
            "max_conf": self.max_conf,
            "samples_collected": self.samples_collected,
            "samples_skipped": self.samples_skipped,
            "s3_uploads": self.s3_uploads,
            "io_errors": self.io_errors,
        }


active_learning_collector = ActiveLearningCollector()
