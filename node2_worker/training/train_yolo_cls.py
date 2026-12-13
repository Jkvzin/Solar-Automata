"""
LuminaPV - Pipeline Reproduzível de Fine-Tuning YOLOv8-cls com Augmentation Radiométrico
=======================================================================================
Alinhado 100% à inferência de produção (`node2_worker/cv_engine.py`):
- Padronização geométrica isotrópica `letterbox_square_pad` (224x224 sem distorção)
- Augmentation radiométrico estocástico:
    * CLAHE (`clipLimit` em [1.5, 4.0], `tileGridSize=(8, 8)`)
    * Ruído gaussiano de sensor NIR/InGaAs (`sigma` em [2.0, 10.0])
    * Variações leves de gama/exposição e flips geométricos (H/V)
- Ingestão conjunta de datasets (`1:1` e *Half-Cut*) + crops curados pelo Active Learning (`manifest.jsonl`)
- Relatório quantitativo pós-treino (Matriz de Confusão, Precision, Recall, F1 e threshold ótimo)
"""

import argparse
import json
import logging
from pathlib import Path
import random
import shutil
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

_WORKER_DIR = Path(__file__).resolve().parent.parent
if str(_WORKER_DIR) not in sys.path:
    sys.path.insert(0, str(_WORKER_DIR))

from cv_engine import (  # noqa: E402
    _extract_defect_probability,
    get_yolo_defect_threshold,
    letterbox_square_pad,
    resolve_model_path,
)

logger = logging.getLogger("node2_worker.training")

_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"})
_BOA_ALIASES = frozenset({"boa", "good", "healthy", "sem defeito", "sem_defeito", "normal", "pass"})
_DEF_ALIASES = frozenset({"defeituosa", "defeito", "defect", "defective", "bad", "fail"})
_CURATED_STATUSES = frozenset({"reviewed", "approved", "curated"})


def _ensure_uint8_image(img: np.ndarray) -> np.ndarray:
    if img is None or img.size == 0:
        raise ValueError("Cannot augment or process an empty image array.")
    if img.dtype != np.uint8:
        return np.clip(img, 0, 255).astype(np.uint8)
    return img


def _normalize_class_label(raw_label: str) -> Optional[str]:
    norm = str(raw_label or "").strip().lower().replace("-", " ")
    if norm in _BOA_ALIASES:
        return "boa"
    if norm in _DEF_ALIASES:
        return "defeituosa"
    return None


def apply_radiometric_clahe(
    img: np.ndarray,
    clip_limit_range: Tuple[float, float] = (1.5, 4.0),
    tile_grid_size: Tuple[int, int] = (8, 8),
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Aplica CLAHE com `clipLimit` estocástico em `[1.5, 4.0]` e `tileGridSize=(8, 8)`.
    Suporta imagens 2D (escala de cinza) e 3D (BGR via canal L em espaço LAB).
    """
    arr = _ensure_uint8_image(img)
    generator = rng if rng is not None else np.random.default_rng()
    low_clip, high_clip = float(clip_limit_range[0]), float(clip_limit_range[1])
    clip_limit = float(generator.uniform(min(low_clip, high_clip), max(low_clip, high_clip)))
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)

    if arr.ndim == 2:
        return np.ascontiguousarray(clahe.apply(arr), dtype=np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    if arr.ndim == 3 and arr.shape[2] == 3:
        lab = cv2.cvtColor(arr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_eq = clahe.apply(l_ch)
        merged = cv2.merge([l_eq, a_ch, b_ch])
        return np.ascontiguousarray(cv2.cvtColor(merged, cv2.COLOR_LAB2BGR), dtype=np.uint8)
    raise ValueError(f"Unsupported image shape for CLAHE: {arr.shape}")


def apply_sensor_gaussian_noise(
    img: np.ndarray,
    sigma_range: Tuple[float, float] = (2.0, 10.0),
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Injeta ruído gaussiano aditivo (sigma em [2.0, 10.0]) simulando ruído térmico/shot
    de sensores NIR/InGaAs e câmeras Si-CCD refrigeradas.
    """
    arr = _ensure_uint8_image(img)
    generator = rng if rng is not None else np.random.default_rng()
    low_s, high_s = float(sigma_range[0]), float(sigma_range[1])
    sigma = float(generator.uniform(min(low_s, high_s), max(low_s, high_s)))
    noise = generator.normal(0.0, sigma, size=arr.shape).astype(np.float32)
    noisy = np.clip(arr.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(noisy, dtype=np.uint8)


def apply_gamma_exposure_jitter(
    img: np.ndarray,
    gamma_range: Tuple[float, float] = (0.88, 1.12),
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Aplica ajuste leve não-linear de gama/exposição preservando faixa uint8."""
    arr = _ensure_uint8_image(img)
    generator = rng if rng is not None else np.random.default_rng()
    low_g, high_g = float(gamma_range[0]), float(gamma_range[1])
    gamma = max(0.2, float(generator.uniform(min(low_g, high_g), max(low_g, high_g))))
    lut = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.float32)
    lut_u8 = np.clip(lut, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(cv2.LUT(arr, lut_u8), dtype=np.uint8)


def augment_el_cell_sample(
    cell_img: np.ndarray,
    target_size: int = 224,
    clip_limit_range: Tuple[float, float] = (1.5, 4.0),
    sigma_range: Tuple[float, float] = (2.0, 10.0),
    p_clahe: float = 0.75,
    p_noise: float = 0.75,
    p_gamma: float = 0.40,
    p_hflip: float = 0.50,
    p_vflip: float = 0.50,
    seed: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Aplica o pipeline completo de padronização + augmentation radiométrico/geométrico
    sobre uma célula EL (escala de cinza ou BGR), retornando `(target_size, target_size, 3)` uint8.
    """
    arr = _ensure_uint8_image(cell_img)
    generator = rng if rng is not None else np.random.default_rng(seed)

    if arr.ndim == 2:
        bgr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        bgr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        bgr = arr.copy()
    else:
        raise ValueError(f"Unsupported cell image shape: {arr.shape}")

    # 1. Flips geométricos compatíveis com invariância de células EL (antes do letterbox)
    sample = bgr
    if float(generator.random()) < p_hflip:
        sample = cv2.flip(sample, 1)
    if float(generator.random()) < p_vflip:
        sample = cv2.flip(sample, 0)

    # 2. Variações radiométricas na célula real (evita ruído/halos de CLAHE nas barras de padding)
    if float(generator.random()) < p_clahe:
        sample = apply_radiometric_clahe(sample, clip_limit_range=clip_limit_range, rng=generator)
    if float(generator.random()) < p_gamma:
        sample = apply_gamma_exposure_jitter(sample, rng=generator)
    if float(generator.random()) < p_noise:
        sample = apply_sensor_gaussian_noise(sample, sigma_range=sigma_range, rng=generator)

    # 3. Padronização geométrica isotrópica alinhada à produção por último
    sample = letterbox_square_pad(sample, target_size=target_size)

    return np.ascontiguousarray(sample, dtype=np.uint8)


def _collect_labeled_images(
    source_dirs: Sequence[Path],
    active_learning_manifest: Optional[Path] = None,
) -> Tuple[Dict[str, List[Path]], Dict[str, int]]:
    grouped: Dict[str, List[Path]] = {"boa": [], "defeituosa": []}
    al_stats = {
        "curated_ingested": 0,
        "pending_skipped": 0,
        "missing_crops": 0,
        "rejected_unsafe_paths": 0,
    }

    for src_root in source_dirs:
        root_path = Path(src_root)
        if not root_path.is_dir():
            continue
        for child in sorted(root_path.iterdir()):
            if not child.is_dir():
                continue
            cls_name = _normalize_class_label(child.name)
            if cls_name is None:
                continue
            for file_path in sorted(child.rglob("*")):
                if file_path.is_file() and file_path.suffix.lower() in _IMAGE_EXTENSIONS:
                    grouped[cls_name].append(file_path)

    if active_learning_manifest is not None:
        manifest_path = Path(active_learning_manifest)
        base_dir = manifest_path.parent
        manifest_files: List[Path] = []
        if manifest_path.is_file():
            manifest_files.append(manifest_path)
        if manifest_path.name == "manifest.jsonl" and base_dir.is_dir():
            for shard in sorted(base_dir.glob("manifest.*.jsonl")):
                if shard.is_file() and shard not in manifest_files:
                    manifest_files.append(shard)

        review_overlay: Dict[str, Dict[str, Any]] = {}
        if base_dir.is_dir():
            review_files: List[Path] = []
            default_rev = base_dir / "reviews.jsonl"
            if default_rev.is_file():
                review_files.append(default_rev)
            for rshard in sorted(base_dir.glob("reviews.*.jsonl")):
                if rshard.is_file() and rshard not in review_files:
                    review_files.append(rshard)
            for rf in review_files:
                for raw_rline in rf.read_text(encoding="utf-8").splitlines():
                    rline = raw_rline.strip()
                    if not rline:
                        continue
                    try:
                        rrec = json.loads(rline)
                    except Exception:
                        continue
                    rsid = str(rrec.get("sample_id") or "").strip()
                    if not rsid:
                        continue
                    prev_r = review_overlay.get(rsid)
                    if prev_r is None or str(rrec.get("reviewed_at") or "") >= str(prev_r.get("reviewed_at") or ""):
                        review_overlay[rsid] = rrec

        resolved_base = base_dir.resolve()
        seen_ids: set = set()
        for mf in manifest_files:
            for raw_line in mf.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                sid = str(rec.get("sample_id") or "")
                if sid:
                    if sid in seen_ids:
                        continue
                    seen_ids.add(sid)
                    if sid in review_overlay:
                        rec = {**rec, **review_overlay[sid]}
                status_val = str(rec.get("review_status", "pending")).strip().lower()
                if status_val not in _CURATED_STATUSES:
                    al_stats["pending_skipped"] += 1
                    continue
                label_raw = (
                    rec.get("human_label")
                    or rec.get("reviewed_label")
                    or rec.get("curated_label")
                    or rec.get("label")
                )
                cls_name = _normalize_class_label(str(label_raw or ""))
                if cls_name is None:
                    continue
                raw_crop_path = str(rec.get("crop_path") or "").strip()
                if not raw_crop_path:
                    continue
                candidate = Path(raw_crop_path)
                if candidate.is_absolute() or bool(candidate.drive):
                    al_stats["rejected_unsafe_paths"] += 1
                    logger.warning("Rejected absolute crop_path in ActiveLearning manifest: %r", raw_crop_path)
                    continue
                resolved_candidate = (resolved_base / candidate).resolve()
                if not resolved_candidate.is_relative_to(resolved_base):
                    al_stats["rejected_unsafe_paths"] += 1
                    logger.warning("Rejected path-traversal crop_path in ActiveLearning manifest: %r", raw_crop_path)
                    continue
                if resolved_candidate.is_file():
                    grouped[cls_name].append(resolved_candidate)
                    al_stats["curated_ingested"] += 1
                else:
                    al_stats["missing_crops"] += 1

    return grouped, al_stats


def prepare_yolo_classification_dataset(
    source_dirs: Sequence[Path],
    output_dataset_dir: Path,
    active_learning_manifest: Optional[Path] = None,
    val_split: float = 0.2,
    augment_multiplier: int = 2,
    target_size: int = 224,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Constrói dataset estruturado no formato Ultralytics YOLO-cls (`train/{boa,defeituosa}`
    e `val/{boa,defeituosa}`) com `letterbox_square_pad`, ingestão de amostras curadas
    do Active Learning e augmentation radiométrico reproduzível no split de treino.
    """
    out_dir = Path(output_dataset_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)

    for split in ("train", "val"):
        for cls_name in ("boa", "defeituosa"):
            (out_dir / split / cls_name).mkdir(parents=True, exist_ok=True)

    grouped, al_stats = _collect_labeled_images(
        source_dirs=source_dirs,
        active_learning_manifest=active_learning_manifest,
    )

    py_rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    counts: Dict[str, Dict[str, int]] = {
        "train": {"boa": 0, "defeituosa": 0},
        "val": {"boa": 0, "defeituosa": 0},
    }

    for cls_name, paths in grouped.items():
        items = list(paths)
        py_rng.shuffle(items)
        if len(items) <= 1 or val_split <= 0.0:
            val_count = 0
        else:
            val_count = max(1, min(len(items) - 1, int(round(len(items) * val_split))))

        val_items = items[:val_count]
        train_items = items[val_count:]

        for idx, img_path in enumerate(val_items):
            raw = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
            if raw is None or raw.size == 0:
                continue
            bgr = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR) if raw.ndim == 2 else (
                cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR) if raw.shape[2] == 4 else raw
            )
            padded = letterbox_square_pad(bgr, target_size=target_size)
            dst = out_dir / "val" / cls_name / f"{cls_name}_val_{idx:05d}.png"
            cv2.imwrite(str(dst), padded)
            counts["val"][cls_name] += 1

        for idx, img_path in enumerate(train_items):
            raw = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
            if raw is None or raw.size == 0:
                continue
            bgr = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR) if raw.ndim == 2 else (
                cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR) if raw.shape[2] == 4 else raw
            )
            padded = letterbox_square_pad(bgr, target_size=target_size)
            base_dst = out_dir / "train" / cls_name / f"{cls_name}_tr_{idx:05d}_orig.png"
            cv2.imwrite(str(base_dst), padded)
            counts["train"][cls_name] += 1

            for aug_i in range(max(0, int(augment_multiplier))):
                aug_img = augment_el_cell_sample(
                    bgr,
                    target_size=target_size,
                    rng=np_rng,
                )
                aug_dst = out_dir / "train" / cls_name / f"{cls_name}_tr_{idx:05d}_aug{aug_i}.png"
                cv2.imwrite(str(aug_dst), aug_img)
                counts["train"][cls_name] += 1

    return {
        "dataset_dir": str(out_dir),
        "target_size": target_size,
        "val_split": val_split,
        "augment_multiplier": augment_multiplier,
        "source_counts": {k: len(v) for k, v in grouped.items()},
        "active_learning": al_stats,
        "split_counts": counts,
    }


def compute_classification_metrics(
    y_true: Sequence[int],
    y_prob_def: Sequence[float],
    threshold: float = 0.68,
) -> Dict[str, Any]:
    """
    Calcula Matriz de Confusão, Precision, Recall, F1-Score, Acurácia e FPR
    para uma lista de rótulos reais (`0=boa`, `1=defeituosa`) e probabilidades `P(defeituosa)`.
    """
    if len(y_true) != len(y_prob_def):
        raise ValueError("y_true and y_prob_def must have identical lengths.")

    tp = tn = fp = fn = 0
    for gt, prob in zip(y_true, y_prob_def):
        pred = 1 if float(prob) >= float(threshold) else 0
        if gt == 1 and pred == 1:
            tp += 1
        elif gt == 0 and pred == 0:
            tn += 1
        elif gt == 0 and pred == 1:
            fp += 1
        else:
            fn += 1

    total = len(y_true)
    precision = float(tp) / float(max(1, tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp) / float(max(1, tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (
        (2.0 * precision * recall) / (precision + recall)
        if (precision + recall) > 0.0
        else 0.0
    )
    accuracy = float(tp + tn) / float(max(1, total))
    fpr = float(fp) / float(max(1, fp + tn)) if (fp + tn) > 0 else 0.0

    return {
        "threshold": round(float(threshold), 4),
        "total_samples": total,
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "accuracy": round(accuracy, 4),
        "false_positive_rate": round(fpr, 4),
    }


def suggest_optimal_threshold(
    y_true: Sequence[int],
    y_prob_def: Sequence[float],
    candidate_thresholds: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """
    Varre uma grade de limiares candidatos e sugere o ponto ótimo maximizando F1-Score
    (com desempate favorecendo maior Precision e menor FPR).
    """
    candidates = (
        list(candidate_thresholds)
        if candidate_thresholds is not None
        else [round(0.50 + 0.02 * i, 2) for i in range(16)]  # 0.50 .. 0.80
    )
    evaluated = [
        compute_classification_metrics(y_true, y_prob_def, threshold=th)
        for th in candidates
    ]
    best = max(
        evaluated,
        key=lambda m: (m["f1_score"], m["precision"], -m["false_positive_rate"]),
    )
    return {
        "suggested_threshold": best["threshold"],
        "best_metrics": best,
        "threshold_sweep": evaluated,
    }


def evaluate_weights_on_val_dir(
    weights_path: str,
    val_dir: Path,
    report_path: Optional[Path] = None,
    active_threshold: Optional[float] = None,
    imgsz: int = 224,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """
    Avalia pesos YOLOv8-cls sobre um diretório `val/{boa,defeituosa}` já padronizado
    com letterbox `imgsz x imgsz` em lotes (`batch_size`) e gera relatório quantitativo JSON.
    """
    from ultralytics import YOLO

    model = YOLO(weights_path)
    threshold = get_yolo_defect_threshold(active_threshold)
    target_size = max(32, int(imgsz))
    chunk_size = max(1, int(batch_size))

    labeled_paths: List[Tuple[Path, int]] = []
    for folder_name, gt in (("boa", 0), ("defeituosa", 1)):
        cls_dir = Path(val_dir) / folder_name
        if not cls_dir.is_dir():
            continue
        for img_path in sorted(cls_dir.glob("*")):
            if img_path.suffix.lower() in _IMAGE_EXTENSIONS:
                labeled_paths.append((img_path, gt))

    y_true: List[int] = []
    probs: List[float] = []
    batch_imgs: List[np.ndarray] = []

    def _flush_batch() -> None:
        if not batch_imgs:
            return
        results = model(batch_imgs, verbose=False)
        probs.extend(_extract_defect_probability(r) for r in results)
        batch_imgs.clear()

    for img_path, gt in labeled_paths:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        batch_imgs.append(letterbox_square_pad(img, target_size=target_size))
        y_true.append(gt)
        if len(batch_imgs) >= chunk_size:
            _flush_batch()
    _flush_batch()

    if not y_true:
        raise ValueError(f"No validation images found under '{val_dir}'.")

    active_metrics = compute_classification_metrics(y_true, probs, threshold=threshold)
    sweep = suggest_optimal_threshold(y_true, probs)

    report = {
        "weights_path": str(weights_path),
        "val_dir": str(val_dir),
        "imgsz": target_size,
        "active_threshold_metrics": active_metrics,
        **sweep,
    }
    if report_path is not None:
        rp = Path(report_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_yolo_cls_finetuning(
    source_dirs: Sequence[Path],
    output_dir: Path,
    weights_path: Optional[str] = None,
    active_learning_manifest: Optional[Path] = None,
    epochs: int = 10,
    batch_size: int = 16,
    imgsz: int = 224,
    lr0: float = 0.001,
    val_split: float = 0.2,
    augment_multiplier: int = 2,
    seed: int = 42,
    prepare_only: bool = False,
    eval_only: bool = False,
) -> Dict[str, Any]:
    """
    Executa preparação de dataset radiométrico, fine-tuning de YOLOv8-cls (imgsz=224)
    e geração de relatório pós-treino em `output_dir/training_metrics_report.json`.
    """
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    dataset_dir = out_root / "dataset"

    prep_summary = prepare_yolo_classification_dataset(
        source_dirs=source_dirs,
        output_dataset_dir=dataset_dir,
        active_learning_manifest=active_learning_manifest,
        val_split=val_split,
        augment_multiplier=augment_multiplier,
        target_size=imgsz,
        seed=seed,
    )

    resolved_weights = weights_path or resolve_model_path()
    report: Dict[str, Any] = {
        "dataset_summary": prep_summary,
        "base_weights": resolved_weights,
        "trained_weights": None,
        "evaluation": None,
    }

    if prepare_only:
        report_file = out_root / "training_metrics_report.json"
        report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    eval_weights = resolved_weights
    if not eval_only:
        from ultralytics import YOLO

        model = YOLO(resolved_weights)
        runs_project = (out_root / "runs").resolve()
        train_res = model.train(
            data=str(dataset_dir),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch_size,
            lr0=lr0,
            seed=seed,
            project=str(runs_project),
            name="luminapv_cls",
            exist_ok=True,
            verbose=False,
            # Desabilita augmentations geométricas/cor padrão do Ultralytics para preservar letterbox 224x224
            scale=0.0,
            translate=0.0,
            degrees=0.0,
            shear=0.0,
            perspective=0.0,
            fliplr=0.0,
            flipud=0.0,
            hsv_h=0.0,
            hsv_s=0.0,
            hsv_v=0.0,
            erasing=0.0,
            auto_augment=None,
        )
        save_dir = Path(getattr(train_res, "save_dir", runs_project / "luminapv_cls"))
        candidate_best = save_dir / "weights" / "best.pt"
        candidate_last = save_dir / "weights" / "last.pt"
        if candidate_best.is_file():
            eval_weights = str(candidate_best)
        elif candidate_last.is_file():
            logger.warning("best.pt não encontrado em %s; usando last.pt para avaliação.", save_dir)
            eval_weights = str(candidate_last)
        else:
            raise FileNotFoundError(
                f"Treinamento finalizado sem gerar checkpoint em '{save_dir / 'weights'}'."
            )
        report["trained_weights"] = eval_weights

    report_path = out_root / "training_metrics_report.json"
    eval_summary = evaluate_weights_on_val_dir(
        weights_path=eval_weights,
        val_dir=dataset_dir / "val",
        report_path=None,
        imgsz=imgsz,
        batch_size=batch_size,
    )
    report["evaluation"] = eval_summary
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="LuminaPV YOLOv8-cls Fine-Tuning Pipeline with Radiometric Augmentation & Active Learning"
    )
    parser.add_argument(
        "--data-dir",
        nargs="+",
        required=True,
        help="Um ou mais diretórios contendo subpastas rotuladas (boa / defeituosa / Sem defeito / Defeito).",
    )
    parser.add_argument(
        "--active-learning-manifest",
        default=None,
        help="Caminho opcional para active_learning/manifest.jsonl com amostras curadas.",
    )
    parser.add_argument(
        "--output-dir",
        default="training_runs/latest",
        help="Diretório de saída para dataset preparado, checkpoints e relatório JSON.",
    )
    parser.add_argument("--weights", default=None, help="Caminho dos pesos base best.pt.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--lr0", type=float, default=0.001)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--augment-multiplier", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = build_arg_parser().parse_args(argv)
    summary = run_yolo_cls_finetuning(
        source_dirs=[Path(d) for d in args.data_dir],
        output_dir=Path(args.output_dir),
        weights_path=args.weights,
        active_learning_manifest=Path(args.active_learning_manifest) if args.active_learning_manifest else None,
        epochs=args.epochs,
        batch_size=args.batch,
        imgsz=args.imgsz,
        lr0=args.lr0,
        val_split=args.val_split,
        augment_multiplier=args.augment_multiplier,
        seed=args.seed,
        prepare_only=args.prepare_only,
        eval_only=args.eval_only,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
