"""
Curated Delivery 5 Sample Pack Generator (LuminaPV / Solar-Automata)
====================================================================
Generates deterministic EL solar module and cell images for live/automated demos:
1. 01_module_6x10_pass.png                 - 6x10 Full-Cell PASS (< 5% damage)
2. 02_module_6x12_fail_multicrack.png      - 6x12 Full-Cell FAIL multi-defect (>= 5% damage)
3. 03_module_6x10_tilted.png               - 6x10 tilted module (perspective homography)
4. 04_module_6x24_halfcut_fail.png         - 6x24 Half-Cut 144-cell landscape FAIL
5. 05_cell_active_learning_borderline.png  - 1x1 cell calibrated for Active Learning gray zone

Usage:
    python fixtures/demo_sample_pack/generate_sample_pack.py
"""

import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "tests"))
sys.path.insert(0, str(ROOT_DIR / "node2_worker"))

from generate_test_modules import create_synthetic_el_cell, generate_module_image  # noqa: E402
from cv_engine import evaluate_module  # noqa: E402


def generate_landscape_halfcut_6x24(
    rows: int = 6,
    cols: int = 24,
    cell_w: int = 42,
    cell_h: int = 76,
    gap_px: int = 5,
    central_gap_px: int = 18,
    outer_border_px: int = 24,
    defect_map: Optional[Dict[Tuple[int, int], str]] = None,
) -> np.ndarray:
    """
    Synthesizes a landscape 6x24 Half-Cut PV module (144 half-cells) with a wide
    central vertical junction busbar between columns 11 and 12.
    """
    if defect_map is None:
        defect_map = {}

    mid_col = cols // 2
    active_w = cols * cell_w + (cols - 2) * gap_px + central_gap_px
    active_h = rows * cell_h + (rows - 1) * gap_px

    total_w = active_w + outer_border_px * 2
    total_h = active_h + outer_border_px * 2
    module_img = np.full((total_h, total_w), 16, dtype=np.uint8)

    for r in range(rows):
        y_start = outer_border_px + r * (cell_h + gap_px)
        y_end = y_start + cell_h
        x_cursor = outer_border_px
        for c in range(cols):
            x_start = x_cursor
            x_end = x_start + cell_w
            dtype = defect_map.get((r, c), "none")
            module_img[y_start:y_end, x_start:x_end] = create_synthetic_el_cell(
                cell_w, cell_h, defect_type=dtype
            )
            x_cursor = x_end + (central_gap_px if (c + 1) == mid_col else gap_px)

    return module_img


def generate_borderline_cell_candidates() -> List[Tuple[str, np.ndarray]]:
    """
    Generates subtle borderline 1x1 cell candidates so we can deterministically select
    one whose YOLO confidence sits inside or closest to the Active Learning gray zone (0.50-0.75).
    """
    candidates: List[Tuple[str, np.ndarray]] = []
    # Sweep clean/mildly attenuated cells without harsh dark lines to hit the 0.50-0.75 TTA band
    for idx, (base_lum, noise_std, shade_drop, has_line, line_val) in enumerate([
        (178, 3.0, 0.96, False, 0),
        (172, 4.5, 0.90, False, 0),
        (168, 6.0, 0.85, False, 0),
        (185, 8.0, 0.92, True, 145),
        (160, 5.0, 0.80, True, 130),
        (175, 4.0, 0.88, True, 138),
        (150, 7.0, 0.82, False, 0),
        (182, 5.5, 0.86, True, 128),
    ]):
        np.random.seed(2026 + idx)
        cell = np.full((300, 300), base_lum, dtype=np.float32)
        cell += np.random.normal(0, noise_std, (300, 300))
        # Realistic busbar fingers
        for frac in (0.25, 0.50, 0.75):
            by = int(300 * frac)
            cell[by - 1:by + 2, :] -= 45.0
        # Gentle corner vignette
        for y in range(300):
            for x in range(300):
                d = ((x ** 2 + y ** 2) ** 0.5) / 210.0
                if d < 1.0:
                    cell[y, x] *= 1.0 - (1.0 - d) * (1.0 - shade_drop)
        if has_line:
            cv2.line(cell, (95, 115), (175, 165), color=float(line_val), thickness=1)
        candidates.append((f"cand_{idx}_b{base_lum}_s{shade_drop}_l{line_val}", np.clip(cell, 0, 255).astype(np.uint8)))
    return candidates


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(2026)

    samples_meta: List[Dict[str, Any]] = []

    # 1. 6x10 PASS
    img_6x10 = generate_module_image(
        rows=6,
        cols=10,
        defect_map={(2, 4): "hot-spot"},
    )
    p1 = out_dir / "01_module_6x10_pass.png"
    cv2.imwrite(str(p1), img_6x10)

    # 2. 6x12 FAIL multi-crack
    img_6x12 = generate_module_image(
        rows=6,
        cols=12,
        defect_map={
            (0, 1): "micro-crack",
            (1, 3): "dead",
            (2, 6): "grid-fault",
            (3, 8): "delamination",
            (4, 10): "hot-spot",
            (5, 2): "micro-crack",
            (2, 2): "dead",
        },
    )
    p2 = out_dir / "02_module_6x12_fail_multicrack.png"
    cv2.imwrite(str(p2), img_6x12)

    # 3. 6x10 Tilted (Perspective Homography)
    img_tilted = generate_module_image(
        rows=6,
        cols=10,
        defect_map={(1, 2): "micro-crack", (3, 5): "dead"},
        apply_perspective_tilt=True,
    )
    p3 = out_dir / "03_module_6x10_tilted.png"
    cv2.imwrite(str(p3), img_tilted)

    # 4. 6x24 Half-Cut FAIL (144 half-cells landscape)
    img_6x24 = generate_landscape_halfcut_6x24(
        defect_map={
            (0, 2): "dead",
            (1, 5): "micro-crack",
            (1, 14): "dead",
            (2, 8): "grid-fault",
            (2, 19): "micro-crack",
            (3, 3): "delamination",
            (3, 15): "dead",
            (4, 10): "micro-crack",
            (4, 21): "grid-fault",
            (5, 6): "dead",
            (5, 17): "micro-crack",
            (0, 22): "hot-spot",
        }
    )
    p4 = out_dir / "04_module_6x24_halfcut_fail.png"
    cv2.imwrite(str(p4), img_6x24)

    # 5. Borderline 1x1 cell for Active Learning gray zone (0.50-0.75)
    best_cell_img = None
    best_score_dist = 999.0
    best_cand_name = ""
    for cand_name, cand_img in generate_borderline_cell_candidates():
        _, buf = cv2.imencode(".png", cand_img)
        res_cand = evaluate_module(buf.tobytes(), filename=f"{cand_name}.png", use_yolo=True)
        conf = float(res_cand.cells[0].confidence) if res_cand.cells else 1.0
        # Target center of gray zone 0.625 (0.50-0.75)
        dist = 0.0 if (0.50 <= conf <= 0.75) else abs(conf - 0.625)
        print(f"  [AL candidate {cand_name}] status={res_cand.status}, conf={conf:.4f}")
        if dist < best_score_dist:
            best_score_dist = dist
            best_cell_img = cand_img
            best_cand_name = cand_name
        if 0.50 <= conf <= 0.75:
            break

    p5 = out_dir / "05_cell_active_learning_borderline.png"
    cv2.imwrite(str(p5), best_cell_img)
    print(f"Selected AL borderline candidate: {best_cand_name}")

    # Validate all 5 files with cv_engine.evaluate_module(..., use_yolo=True)
    specs = [
        (p1, "full-cell-6x10-pass", "Painel Full-Cell 6x10 saudável (PASS)"),
        (p2, "full-cell-6x12-fail", "Painel Full-Cell 6x12 com múltiplas fissuras/células mortas (FAIL)"),
        (p3, "tilted-6x10-homography", "Painel 6x10 inclinado para retificação homográfica"),
        (p4, "half-cut-6x24-fail", "Painel Half-Cut 6x24 (144 células) em paisagem com falhas (FAIL)"),
        (p5, "single-cell-active-learning", "Célula unitária 1x1 limítrofe para revisão Active Learning"),
    ]
    for fpath, scenario, desc in specs:
        raw = fpath.read_bytes()
        res = evaluate_module(raw, filename=fpath.name, use_yolo=True)
        h, w = cv2.imread(str(fpath), cv2.IMREAD_GRAYSCALE).shape[:2]
        confs = [c.confidence for c in res.cells]
        min_conf = min(confs) if confs else 0.0
        gray_zone_cells = [c.index for c in res.cells if 0.50 <= c.confidence <= 0.75]
        entry = {
            "filename": fpath.name,
            "scenario": scenario,
            "description": desc,
            "resolution": f"{w}x{h}",
            "validated_grid": f"{res.rows}x{res.cols}",
            "rows": res.rows,
            "cols": res.cols,
            "total_cells": res.total_cells,
            "defective_cells_count": res.defective_cells_count,
            "module_damage_percentage": res.module_damage_percentage,
            "validated_status": res.status,
            "min_cell_confidence": round(min_conf, 4),
            "gray_zone_cell_indices": gray_zone_cells,
        }
        samples_meta.append(entry)
        print(
            f"[VALIDATED] {fpath.name}: {res.rows}x{res.cols} ({res.total_cells} cells), "
            f"defects={res.defective_cells_count}, damage={res.module_damage_percentage}%, "
            f"status={res.status}, min_conf={min_conf:.4f}, gray_zone={gray_zone_cells}"
        )

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps({"pack_name": "luminapv-delivery-5-sample-pack", "samples": samples_meta}, indent=2),
        encoding="utf-8",
    )
    print(f"Manifest written to {manifest_path}")


if __name__ == "__main__":
    main()
