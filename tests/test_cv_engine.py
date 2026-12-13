"""
Unit Tests for Computer Vision & Signal Processing Engine (Node 2)
==================================================================
Covers:
- Legacy & standard module fixtures (6x10 PASS, 6x12 FAIL, 12x10 Half-Cut, Tilted)
- Mild rotations (+/- 10 degrees) with bench noise & frame reflections
- Trapezoidal perspective distortion (non-orthogonal camera homography)
- Panels with dark/dead border and corner cells (including full dark border row)
- Standard Full-Cell vs. Half-Cut (Split-Cell with wide central junction gap)
- Spatial traceability metadata contract: {"cell_id", "row", "col", "bbox", "image"}
- Geometric aspect-ratio fallback under severe noise & plausibility logging
- Strict preservation of YOLOv8-cls (best.pt) model input contract
"""

import json
import logging
import os
from pathlib import Path
import sys
import tempfile
from typing import Dict, Optional, Tuple
import unittest
from unittest.mock import MagicMock

import cv2
import numpy as np

# Add node2_worker and tests to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "node2_worker"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cv_engine import (
    CellBoundingBox,
    CellInspection,
    DefectType,
    _resolve_spatial_partitions,
    _trim_cell_gap_margins,
    apply_clahe_normalization,
    apply_spatial_grid_consistency,
    classify_cell_yolo,
    classify_cells_batch_yolo,
    classify_single_cell_tta_yolo,
    detect_grid_topology,
    detect_panel_quadrilateral,
    draw_defect_annotations,
    evaluate_module,
    get_model_sha256,
    get_yolo_classifier,
    get_yolo_defect_threshold,
    inspect_cell_region,
    letterbox_square_pad,
    normalize_perspective,
    preprocess_el_module,
    segment_panel_cells,
)
from generate_test_modules import create_synthetic_el_cell, generate_module_image


def _generate_half_cut_with_central_gap(
    rows: int = 12,
    cols: int = 10,
    cell_w: int = 60,
    cell_h: int = 35,
    gap_px: int = 4,
    central_gap_px: int = 22,
    outer_border_px: int = 24,
    defect_map: Optional[Dict[Tuple[int, int], str]] = None,
) -> np.ndarray:
    """
    Helper to synthesize a realistic Half-Cut (Split-Cell) PV module with a wider
    central horizontal gap where the central junction box / inter-string busbar sits.
    """
    if defect_map is None:
        defect_map = {}

    mid_row = rows // 2
    active_w = cols * cell_w + (cols - 1) * gap_px
    active_h = rows * cell_h + (rows - 2) * gap_px + central_gap_px

    total_w = active_w + outer_border_px * 2
    total_h = active_h + outer_border_px * 2

    module_img = np.full((total_h, total_w), 18, dtype=np.uint8)

    y_cursor = outer_border_px
    for r in range(rows):
        y_start = y_cursor
        y_end = y_start + cell_h
        for c in range(cols):
            x_start = outer_border_px + c * (cell_w + gap_px)
            x_end = x_start + cell_w
            dtype = defect_map.get((r, c), "none")
            module_img[y_start:y_end, x_start:x_end] = create_synthetic_el_cell(
                cell_w, cell_h, defect_type=dtype
            )
        y_cursor = y_end + (central_gap_px if (r + 1) == mid_row else gap_px)

    return module_img


def _rotate_module_on_canvas(module_img: np.ndarray, angle_deg: float, add_bench_noise: bool = True) -> np.ndarray:
    """
    Places a PV module on a dark test-bench canvas and rotates it by `angle_deg` degrees,
    optionally injecting small background bench noise blobs.
    """
    h, w = module_img.shape[:2]
    pad = int(max(h, w) * 0.25)
    canvas_h = h + pad * 2
    canvas_w = w + pad * 2
    canvas = np.full((canvas_h, canvas_w), 5, dtype=np.uint8)
    canvas[pad:pad + h, pad:pad + w] = module_img

    center = (canvas_w / 2.0, canvas_h / 2.0)
    rot_mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    rotated = cv2.warpAffine(
        canvas,
        rot_mat,
        (canvas_w, canvas_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=5,
    )

    if add_bench_noise:
        # Inject isolated bench reflection specks in the outer corners
        rotated[10:14, 10:15] = 190
        rotated[canvas_h - 15:canvas_h - 11, canvas_w - 16:canvas_w - 11] = 210

    return rotated


class TestCVEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixtures_dir = Path(__file__).resolve().parent / "fixtures"
        cls._al_temp_dir = tempfile.TemporaryDirectory()
        cls._orig_al_dir = os.environ.get("ACTIVE_LEARNING_DIR")
        os.environ["ACTIVE_LEARNING_DIR"] = cls._al_temp_dir.name

        def _cleanup_al_dir():
            try:
                from active_learning import active_learning_collector
                active_learning_collector.flush(timeout=2.0)
            except Exception:
                pass
            if cls._orig_al_dir is None:
                os.environ.pop("ACTIVE_LEARNING_DIR", None)
            else:
                os.environ["ACTIVE_LEARNING_DIR"] = cls._orig_al_dir
            cls._al_temp_dir.cleanup()

        cls.addClassCleanup(_cleanup_al_dir)

    def test_corrupted_image_handling(self):
        """Verify that invalid/corrupted bytes raise ValueError cleanly."""
        with self.assertRaises(ValueError):
            evaluate_module(b"not an image", filename="corrupt.png")

        with self.assertRaises(ValueError):
            evaluate_module(b"", filename="empty.png")

    def test_evaluate_6x10_pass_module(self):
        """Verify dynamic detection and evaluation of 6x10 module (PASS)."""
        img_path = self.fixtures_dir / "scan_module_6x10_pass.png"
        self.assertTrue(img_path.is_file(), f"Fixture missing: {img_path}")

        with open(img_path, "rb") as f:
            data = f.read()

        result = evaluate_module(
            data,
            filename="scan_module_6x10_pass.png",
            use_yolo=False,
            node_id="worker-1"
        )

        self.assertEqual(result.rows, 6)
        self.assertEqual(result.cols, 10)
        self.assertEqual(result.total_cells, 60)
        self.assertEqual(len(result.cells), 60)
        self.assertEqual(result.processed_by_node, "worker-1")
        self.assertIsNotNone(result.model_sha256)
        self.assertEqual(len(result.model_sha256), 64)
        self.assertIsNotNone(result.content_sha256)
        self.assertEqual(len(result.content_sha256), 64)
        self.assertEqual(result.consistency_model, "read-your-writes")
        # Verify strict enum types
        valid_enums = {e.value for e in DefectType}
        for cell in result.cells:
            self.assertIn(cell.defect_type.value, valid_enums)
            self.assertGreaterEqual(cell.confidence, 0.0)
            self.assertLessEqual(cell.confidence, 1.0)

        # Damage should be under 5% -> PASS
        self.assertLess(result.module_damage_percentage, 5.0)
        self.assertEqual(result.status, "PASS")

    def test_evaluate_6x12_fail_module(self):
        """Verify dynamic detection and evaluation of 6x12 module (FAIL)."""
        img_path = self.fixtures_dir / "scan_module_6x12_fail.png"
        self.assertTrue(img_path.is_file(), f"Fixture missing: {img_path}")

        with open(img_path, "rb") as f:
            data = f.read()

        result = evaluate_module(data, filename="scan_module_6x12_fail.png")

        self.assertEqual(result.rows, 6)
        self.assertEqual(result.cols, 12)
        self.assertEqual(result.total_cells, 72)
        self.assertGreaterEqual(result.defective_cells_count, 4)
        self.assertGreaterEqual(result.module_damage_percentage, 5.0)
        self.assertEqual(result.status, "FAIL")

    def test_evaluate_12x10_half_cut_module(self):
        """Verify dynamic detection on half-cut 12x10 module."""
        img_path = self.fixtures_dir / "scan_module_12x10_fail.png"
        self.assertTrue(img_path.is_file(), f"Fixture missing: {img_path}")

        with open(img_path, "rb") as f:
            data = f.read()

        result = evaluate_module(data, filename="scan_module_12x10_fail.png")

        self.assertEqual(result.rows, 12)
        self.assertEqual(result.cols, 10)
        self.assertEqual(result.total_cells, 120)
        self.assertGreater(result.defective_cells_count, 0)
        self.assertEqual(result.status, "FAIL")

    def test_perspective_homography_tilted(self):
        """Verify perspective rectification on tilted scan."""
        img_path = self.fixtures_dir / "scan_module_tilted_6x10.png"
        self.assertTrue(img_path.is_file(), f"Fixture missing: {img_path}")

        with open(img_path, "rb") as f:
            data = f.read()

        result = evaluate_module(data, filename="scan_module_tilted_6x10.png", use_yolo=False)
        # Should rectify and resolve the grid
        self.assertEqual(result.rows, 6)
        self.assertEqual(result.cols, 10)
        self.assertEqual(result.total_cells, 60)

    def test_rotation_plus_and_minus_10_degrees(self):
        """Verify homography rectification and grid segmentation under +/- 10 degree rotations."""
        base_panel = generate_module_image(
            rows=6,
            cols=10,
            defect_map={(1, 3): "dead", (4, 7): "hot-spot"},
            apply_perspective_tilt=False,
        )

        for angle in (10.0, -10.0):
            with self.subTest(angle_deg=angle):
                rotated = _rotate_module_on_canvas(base_panel, angle_deg=angle, add_bench_noise=True)
                _, buf = cv2.imencode(".png", rotated)
                result = evaluate_module(
                    buf.tobytes(),
                    filename=f"scan_rot_{int(angle)}.png",
                    use_yolo=False,
                )
                self.assertEqual(result.rows, 6)
                self.assertEqual(result.cols, 10)
                self.assertEqual(result.total_cells, 60)
                self.assertEqual(len(result.cells), 60)

    def test_trapezoidal_perspective_distortion(self):
        """Verify rectification of severe trapezoidal perspective distortion (non-orthogonal camera)."""
        base_panel = generate_module_image(
            rows=6,
            cols=10,
            defect_map={(2, 2): "dead", (3, 8): "micro-crack"},
            apply_perspective_tilt=False,
        )
        ph, pw = base_panel.shape[:2]
        pad = 90
        canvas_w = pw + pad * 2
        canvas_h = ph + pad * 2
        canvas = np.full((canvas_h, canvas_w), 5, dtype=np.uint8)
        canvas[pad:pad + ph, pad:pad + pw] = base_panel

        src_pts = np.array([
            [pad, pad],
            [pad + pw, pad],
            [pad + pw, pad + ph],
            [pad, pad + ph],
        ], dtype=np.float32)

        # Strong trapezoidal foreshortening: top edge narrowed by 110px, bottom widened, vertical skew
        dst_pts = np.array([
            [pad + 60, pad + 45],
            [pad + pw - 55, pad + 30],
            [pad + pw + 15, pad + ph - 10],
            [pad - 15, pad + ph - 25],
        ], dtype=np.float32)

        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        trapezoid_img = cv2.warpPerspective(canvas, M, (canvas_w, canvas_h), borderValue=5)

        preproc = preprocess_el_module(trapezoid_img)
        self.assertEqual(preproc["rows"], 6)
        self.assertEqual(preproc["cols"], 10)
        self.assertEqual(preproc["total_cells"], 60)
        self.assertTrue(preproc["is_plausible_topology"])
        self.assertEqual(len(preproc["cells"]), 60)

    def test_panel_with_dark_border_and_corner_cells(self):
        """
        Verify that panels with dead/dark peripheral and corner cells (even when tilted
        or when an entire border row is dead) do not lose outer rows or columns.
        """
        # Case A: All 4 corners and multiple border cells are dead on a tilted module
        dark_border_defects = {
            (0, 0): "dead",
            (0, 1): "dead",
            (0, 9): "dead",
            (5, 0): "dead",
            (5, 9): "dead",
            (2, 0): "dead",
            (3, 9): "dead",
        }
        panel_a = generate_module_image(
            rows=6,
            cols=10,
            defect_map=dark_border_defects,
            apply_perspective_tilt=True,
        )
        # Even if corner (0,0) is completely blacked out to canvas level (0), 4-line hull
        # intersection reconstructs the missing corner
        preproc_a = preprocess_el_module(panel_a)
        self.assertEqual(preproc_a["rows"], 6)
        self.assertEqual(preproc_a["cols"], 10)
        self.assertEqual(preproc_a["total_cells"], 60)

        # Case B: Unframed tilted active grid where corner (0,0) and (5,9) are completely black (intensity 5)
        unframed = generate_module_image(
            rows=6,
            cols=10,
            outer_border_px=0,
            defect_map={(0, 0): "dead", (5, 9): "dead"},
            apply_perspective_tilt=False,
        )
        # Force dead corners to exact canvas background intensity (5)
        unframed[:70, :70] = 5
        unframed[-70:, -70:] = 5
        rotated_unframed = _rotate_module_on_canvas(unframed, angle_deg=7.5, add_bench_noise=True)
        quad = detect_panel_quadrilateral(rotated_unframed)
        self.assertIsNotNone(quad)
        self.assertEqual(quad.shape, (4, 2))
        rectified_unframed = normalize_perspective(rotated_unframed)
        r_u, c_u, _, _ = detect_grid_topology(rectified_unframed)
        self.assertEqual(r_u, 6)
        self.assertEqual(c_u, 10)

        # Case C: Entire top border row (all 10 cells in row 0) is 100% dead/dark
        all_top_row_dead = {(0, c): "dead" for c in range(10)}
        panel_c = generate_module_image(
            rows=6,
            cols=10,
            defect_map=all_top_row_dead,
            apply_perspective_tilt=False,
        )
        r_c, c_c, y_b, x_b = detect_grid_topology(panel_c)
        self.assertEqual(r_c, 6)
        self.assertEqual(c_c, 10)
        self.assertEqual(len(y_b), 7)
        self.assertEqual(len(x_b), 11)

    def test_standard_full_cell_vs_half_cut_with_central_gap(self):
        """
        Verify dynamic segmentation of Full-Cell (6x10) vs. Half-Cut (12x10 and 12x12)
        modules with a wide central horizontal junction-box gap, checking spatial metadata.
        """
        # 1. Standard Full-Cell 6x10
        full_cell_img = generate_module_image(rows=6, cols=10)
        res_full = preprocess_el_module(full_cell_img)
        self.assertEqual(res_full["rows"], 6)
        self.assertEqual(res_full["cols"], 10)
        self.assertEqual(res_full["total_cells"], 60)
        self.assertEqual(res_full["panel_type"], "full-cell")

        # 2. Half-Cut 12x10 (120 half-cells) with wide 22px central horizontal gap
        half_cut_120 = _generate_half_cut_with_central_gap(
            rows=12,
            cols=10,
            cell_w=60,
            cell_h=35,
            gap_px=4,
            central_gap_px=22,
            defect_map={(0, 2): "dead", (5, 4): "hot-spot", (6, 4): "micro-crack", (11, 9): "dead"},
        )
        res_hc120 = preprocess_el_module(half_cut_120)
        self.assertEqual(res_hc120["rows"], 12)
        self.assertEqual(res_hc120["cols"], 10)
        self.assertEqual(res_hc120["total_cells"], 120)
        self.assertEqual(res_hc120["panel_type"], "half-cut")
        self.assertTrue(res_hc120["is_plausible_topology"])
        self.assertEqual(len(res_hc120["cells"]), 120)

        # 3. Half-Cut 12x12 (144 half-cells) with wide 22px central horizontal gap
        half_cut_144 = _generate_half_cut_with_central_gap(
            rows=12,
            cols=12,
            cell_w=56,
            cell_h=34,
            gap_px=4,
            central_gap_px=22,
        )
        res_hc144 = preprocess_el_module(half_cut_144)
        self.assertEqual(res_hc144["rows"], 12)
        self.assertEqual(res_hc144["cols"], 12)
        self.assertEqual(res_hc144["total_cells"], 144)
        self.assertEqual(res_hc144["panel_type"], "half-cut")
        self.assertTrue(res_hc144["is_plausible_topology"])

        # Validate spatial traceability metadata dictionary structure on every cell
        for expected_id, cell_meta in enumerate(res_hc120["cells"]):
            self.assertEqual(set(cell_meta.keys()), {"cell_id", "row", "col", "bbox", "image"})
            self.assertEqual(cell_meta["cell_id"], expected_id)
            self.assertEqual(cell_meta["row"], expected_id // 10)
            self.assertEqual(cell_meta["col"], expected_id % 10)
            bbox = cell_meta["bbox"]
            self.assertEqual(len(bbox), 4)
            self.assertGreater(bbox[2], 0)
            self.assertGreater(bbox[3], 0)
            crop = cell_meta["image"]
            self.assertIsInstance(crop, np.ndarray)
            self.assertEqual(crop.dtype, np.uint8)
            self.assertEqual(crop.shape, (bbox[3], bbox[2]))

    def test_geometric_fallback_on_severe_noise(self):
        """
        Verify that when an image contains severe noise without discernible cell gaps,
        detect_grid_topology falls back cleanly to standard aspect-ratio geometry.
        """
        rng = np.random.default_rng(42)
        # Landscape ~1.67 aspect ratio noisy image -> should fallback to 6x10 (60 cells)
        noisy_6x10 = rng.integers(90, 140, size=(480, 800), dtype=np.uint8)
        rows, cols, y_b, x_b = detect_grid_topology(noisy_6x10)
        self.assertEqual(rows, 6)
        self.assertEqual(cols, 10)
        self.assertEqual(len(y_b), 7)
        self.assertEqual(len(x_b), 11)

        # Landscape ~2.0 aspect ratio noisy image -> should fallback to 6x12 (72 cells)
        noisy_6x12 = rng.integers(90, 140, size=(450, 900), dtype=np.uint8)
        rows_72, cols_72, _, _ = detect_grid_topology(noisy_6x12)
        self.assertEqual(rows_72, 6)
        self.assertEqual(cols_72, 12)

    def test_yolo_classifier_loading_and_inference(self):
        """Verify YOLOv8-cls model loads and classifies single & batch cell crops correctly."""
        model = get_yolo_classifier()
        self.assertIsNotNone(model)
        self.assertEqual(model.task, "classify")
        self.assertIn("boa", model.names.values())
        self.assertIn("defeituosa", model.names.values())

        model_hash = get_model_sha256()
        self.assertEqual(len(model_hash), 64)

        # Verify preprocessed cell crops feed directly into YOLO without contract changes
        sample_panel = generate_module_image(rows=6, cols=10, apply_perspective_tilt=True)
        preproc = preprocess_el_module(sample_panel)
        first_crop = preproc["cells"][0]["image"]
        self.assertEqual(first_crop.dtype, np.uint8)

        is_defective, defect_type, confidence = classify_cell_yolo(first_crop, model=model)
        self.assertIsInstance(is_defective, bool)
        self.assertIsInstance(defect_type, DefectType)
        self.assertGreaterEqual(confidence, 0.0)
        self.assertLessEqual(confidence, 1.0)

        # Test vectorized batch inference on multiple cell crops
        batch_crops = [c["image"] for c in preproc["cells"][:4]]
        batch_preds = classify_cells_batch_yolo(batch_crops, model=model)
        self.assertEqual(len(batch_preds), 4)
        for pred_def, pred_type, pred_conf in batch_preds:
            self.assertIsInstance(pred_def, bool)
            self.assertIsInstance(pred_type, DefectType)
            self.assertGreaterEqual(pred_conf, 0.0)
            self.assertLessEqual(pred_conf, 1.0)

    def test_draw_defect_annotations(self):
        """Verify drawing bounding boxes on defective cells."""
        img = np.full((200, 200, 3), 128, dtype=np.uint8)
        from cv_engine import CellInspection, CellBoundingBox
        cells = [
            CellInspection(
                index=0, row=0, col=0, is_defective=True,
                defect_type=DefectType.DEFEITUOSA, confidence=0.92,
                bbox=CellBoundingBox(x=10, y=10, width=80, height=80, x_pct=5.0, y_pct=5.0, width_pct=40.0, height_pct=40.0)
            ),
            CellInspection(
                index=1, row=0, col=1, is_defective=False,
                defect_type=DefectType.NONE, confidence=0.98,
                bbox=CellBoundingBox(x=100, y=10, width=80, height=80, x_pct=50.0, y_pct=5.0, width_pct=40.0, height_pct=40.0)
            )
        ]
        annotated = draw_defect_annotations(img, cells, draw_banner=True)
        self.assertIsNotNone(annotated)
        self.assertEqual(len(annotated.shape), 3)
        # Should have banner height added
        self.assertGreater(annotated.shape[0], 200)

    def test_trim_cell_gap_margins_preserves_central_wafer(self):
        """
        Verify that _trim_cell_gap_margins strips dark inter-cell gap borders
        while preserving the central active silicon wafer.
        """
        # Synthesize a 64x64 cell with a 3px dark inter-cell gap border (intensity 18)
        # surrounding a bright uniform silicon wafer (intensity 175)
        cell_with_gap = np.full((64, 64), 175, dtype=np.uint8)
        cell_with_gap[:3, :] = 18
        cell_with_gap[-3:, :] = 18
        cell_with_gap[:, :3] = 18
        cell_with_gap[:, -3:] = 18

        trimmed = _trim_cell_gap_margins(cell_with_gap, trim_ratio=0.05)
        self.assertLess(trimmed.shape[0], 64)
        self.assertLess(trimmed.shape[1], 64)
        self.assertGreaterEqual(trimmed.shape[0], 50)
        self.assertGreaterEqual(trimmed.shape[1], 50)
        # All dark border pixels (18) must be removed, leaving only the 175 wafer
        self.assertEqual(int(trimmed.min()), 175)
        self.assertEqual(int(trimmed.max()), 175)

    def test_grid_topology_ignores_internal_cell_busbars(self):
        """
        Verify that internal horizontal busbars inside EL cells do not cause
        _detect_1d_dividers to double the row count (e.g., 6x10 mistaken for 12x10).
        """
        rows, cols = 6, 10
        cell_w, cell_h = 80, 80
        gap_px, border_px = 6, 20
        total_w = cols * cell_w + (cols - 1) * gap_px + 2 * border_px
        total_h = rows * cell_h + (rows - 1) * gap_px + 2 * border_px
        panel = np.full((total_h, total_w), 14, dtype=np.uint8)

        rng = np.random.default_rng(123)
        for r in range(rows):
            for c in range(cols):
                y0 = border_px + r * (cell_h + gap_px)
                x0 = border_px + c * (cell_w + gap_px)
                wafer = rng.normal(172, 9, size=(cell_h, cell_w)).clip(120, 220).astype(np.uint8)
                # Add 3 horizontal internal busbars inside each cell (shallower than deep inter-cell gaps)
                for frac in (0.25, 0.50, 0.75):
                    by = int(cell_h * frac)
                    wafer[max(0, by - 1):min(cell_h, by + 2), :] = 95
                panel[y0:y0 + cell_h, x0:x0 + cell_w] = wafer

        det_rows, det_cols, y_bounds, x_bounds = detect_grid_topology(panel)
        self.assertEqual(det_rows, 6)
        self.assertEqual(det_cols, 10)
        self.assertEqual(len(y_bounds), 7)
        self.assertEqual(len(x_bounds), 11)

    def test_evaluate_module_with_yolo_false_alarm_resilience(self):
        """
        Verify that evaluate_module(..., use_yolo=True) suppresses false positives on
        clean/tilted synthetic scans (PASS) while accurately flagging defective modules (FAIL).
        """
        pass_fixtures = [
            ("scan_module_6x10_pass.png", 6, 10),
            ("scan_module_tilted_6x10.png", 6, 10),
        ]
        for fname, exp_r, exp_c in pass_fixtures:
            with self.subTest(fixture=fname):
                fpath = self.fixtures_dir / fname
                with open(fpath, "rb") as f:
                    data = f.read()
                res = evaluate_module(data, filename=fname, use_yolo=True)
                self.assertEqual(res.rows, exp_r)
                self.assertEqual(res.cols, exp_c)
                self.assertLess(res.module_damage_percentage, 5.0)
                self.assertEqual(res.status, "PASS")

        fail_fixtures = [
            ("scan_module_6x12_fail.png", 6, 12),
            ("scan_module_12x10_fail.png", 12, 10),
        ]
        for fname, exp_r, exp_c in fail_fixtures:
            with self.subTest(fixture=fname):
                fpath = self.fixtures_dir / fname
                with open(fpath, "rb") as f:
                    data = f.read()
                res = evaluate_module(data, filename=fname, use_yolo=True)
                self.assertEqual(res.rows, exp_r)
                self.assertEqual(res.cols, exp_c)
                self.assertGreaterEqual(res.module_damage_percentage, 5.0)
                self.assertEqual(res.status, "FAIL")

    def test_single_cell_1x1_topology_and_tta_evaluation(self):
        """
        Verify that an isolated square/near-square EL cell image (e.g., 300x300 single cell)
        is detected as rows=1, cols=1 (total_cells=1) without triggering spurious 6x10 slicing,
        and is evaluated via TTA with 0.0% (PASS) or 100.0% (FAIL) damage percentage.
        """
        single_good_cell = create_synthetic_el_cell(300, 300, defect_type="none")
        # Add 3 horizontal busbars typical of a 300x300 single EL cell
        for frac in (0.25, 0.50, 0.75):
            by = int(300 * frac)
            single_good_cell[by - 1:by + 2, :] = 85

        rows, cols, y_b, x_b = detect_grid_topology(single_good_cell)
        self.assertEqual(rows, 1)
        self.assertEqual(cols, 1)
        self.assertEqual(y_b, [0, 300])
        self.assertEqual(x_b, [0, 300])

        _, buf_good = cv2.imencode(".png", single_good_cell)
        res_good = evaluate_module(buf_good.tobytes(), filename="cell_good_300x300.png", use_yolo=True)
        self.assertEqual(res_good.rows, 1)
        self.assertEqual(res_good.cols, 1)
        self.assertEqual(res_good.total_cells, 1)
        self.assertIn(res_good.module_damage_percentage, (0.0, 100.0))
        self.assertEqual(res_good.status, "FAIL" if res_good.defective_cells_count == 1 else "PASS")

    def test_half_cut_6x24_landscape_module_with_central_busbar(self):
        """
        Verify that a landscape 6x24 Half-Cut EL module (144 half-cells divided by a thick
        central vertical busbar) preserves its native landscape orientation, detects the exact
        6x24 grid, and marks only genuinely cracked cells instead of the entire panel.
        """
        webp_path = self.fixtures_dir / "Electroluminescence+(EL)+Testing+for+PV+Modules.webp"
        if not webp_path.is_file():
            self.skipTest("6x24 WebP fixture not present.")
        with open(webp_path, "rb") as f:
            raw_bytes = f.read()

        res = evaluate_module(raw_bytes, filename=webp_path.name, use_yolo=True)
        self.assertEqual(res.rows, 6)
        self.assertEqual(res.cols, 24)
        self.assertEqual(res.total_cells, 144)
        self.assertGreater(res.image_width, res.image_height)
        self.assertEqual(res.status, "FAIL")
        self.assertGreaterEqual(res.defective_cells_count, 15)
        self.assertLessEqual(res.defective_cells_count, 45)

    def test_letterbox_square_pad_preserves_geometry_without_stretch(self):
        """
        Verify letterbox_square_pad always produces exact (224, 224, 3) uint8 outputs across
        grayscale, BGR, BGRA, rectangular Half-Cut (6x24, 12x10), extreme aspect ratios,
        and 300x300 cells without geometric stretch, and rejects invalid border_mode.
        """
        # 1. Half-Cut 6x24 portrait-like cell (96x42), 12x10 (35x60), extreme & BGRA
        for shape in [(96, 42), (35, 60, 3), (40, 80, 4), (20, 180), (300, 300, 3)]:
            with self.subTest(shape=shape):
                crop = np.full(shape, 165, dtype=np.uint8)
                padded_const = letterbox_square_pad(crop, target_size=224, border_mode=cv2.BORDER_CONSTANT)
                padded_refl = letterbox_square_pad(crop, target_size=224, border_mode=cv2.BORDER_REFLECT_101)
                self.assertEqual(padded_const.shape, (224, 224, 3))
                self.assertEqual(padded_refl.shape, (224, 224, 3))
                self.assertEqual(padded_const.dtype, np.uint8)
                self.assertEqual(padded_refl.dtype, np.uint8)

        with self.assertRaises(ValueError):
            letterbox_square_pad(np.full((32, 32, 3), 150, dtype=np.uint8), border_mode=99999)

        # 2. Verify a 45-degree diagonal crack on a 50x100 Half-Cut crop keeps 1:1 slope (no stretch)
        rect_crop = np.full((50, 100), 180, dtype=np.uint8)
        cv2.line(rect_crop, (25, 5), (65, 45), color=10, thickness=2)
        padded = letterbox_square_pad(rect_crop, target_size=224, border_mode=cv2.BORDER_CONSTANT)
        self.assertEqual(padded.shape, (224, 224, 3))
        dark_pts = np.column_stack(np.where(padded[:, :, 0] < 60))
        self.assertGreater(len(dark_pts), 20)
        dy = float(dark_pts[:, 0].max() - dark_pts[:, 0].min())
        dx = float(dark_pts[:, 1].max() - dark_pts[:, 1].min())
        slope_ratio = dy / max(dx, 1.0)
        # Under stretch (without letterbox) slope would be distorted to ~2.0; isotropic letterbox preserves ~1.0
        self.assertAlmostEqual(slope_ratio, 1.0, delta=0.15)

    def test_yolo_defect_threshold_explicit_class_prob_extraction(self):
        """
        Verify classify_cell_yolo, classify_cells_batch_yolo and classify_single_cell_tta_yolo
        extract probs.data[def_idx] explicitly and apply YOLO_DEFECT_THRESHOLD.
        """
        class _FakeProbs:
            def __init__(self, p_boa: float, p_def: float):
                self.data = np.array([p_boa, p_def], dtype=np.float32)
                self.top1 = 0 if p_boa >= p_def else 1
                self.top1conf = max(p_boa, p_def)

        class _FakeResult:
            def __init__(self, p_boa: float, p_def: float):
                self.names = {0: "boa", 1: "defeituosa"}
                self.probs = _FakeProbs(p_boa, p_def)

        class _FakeModel:
            def __init__(self, prob_def: float):
                self.prob_def = prob_def
                self.last_input_shapes = []

            def __call__(self, inputs, verbose=False):
                if isinstance(inputs, list):
                    self.last_input_shapes = [arr.shape for arr in inputs]
                    return [_FakeResult(1.0 - self.prob_def, self.prob_def) for _ in inputs]
                self.last_input_shapes = [inputs.shape]
                return [_FakeResult(1.0 - self.prob_def, self.prob_def)]

        crop = create_synthetic_el_cell(90, 45, defect_type="none")
        borderline_model = _FakeModel(prob_def=0.60)
        strong_model = _FakeModel(prob_def=0.72)

        orig_env = os.environ.get("YOLO_DEFECT_THRESHOLD")
        try:
            os.environ["YOLO_DEFECT_THRESHOLD"] = "0.68"
            self.assertAlmostEqual(get_yolo_defect_threshold(), 0.68, places=4)

            # 0.60 < 0.68 -> suppressed as healthy (boa) across single, batch, and TTA
            is_def_s, dtype_s, conf_s = classify_cell_yolo(crop, model=borderline_model)
            self.assertFalse(is_def_s)
            self.assertEqual(dtype_s, DefectType.NONE)
            self.assertAlmostEqual(conf_s, 0.40, places=3)
            self.assertEqual(borderline_model.last_input_shapes, [(224, 224, 3)])

            batch_res = classify_cells_batch_yolo([crop, crop], model=borderline_model)
            self.assertEqual(len(batch_res), 2)
            self.assertTrue(all((not r[0]) and r[1] == DefectType.NONE for r in batch_res))
            self.assertEqual(borderline_model.last_input_shapes, [(224, 224, 3), (224, 224, 3)])

            tta_res = classify_single_cell_tta_yolo(crop, model=borderline_model)
            self.assertFalse(tta_res[0])
            self.assertEqual(tta_res[1], DefectType.NONE)
            self.assertEqual(borderline_model.last_input_shapes, [(224, 224, 3), (224, 224, 3), (224, 224, 3)])

            # 0.72 >= 0.68 -> defective across single, batch, and TTA
            self.assertTrue(classify_cell_yolo(crop, model=strong_model)[0])
            self.assertTrue(classify_cells_batch_yolo([crop], model=strong_model)[0][0])
            self.assertTrue(classify_single_cell_tta_yolo(crop, model=strong_model)[0])

            # Explicit threshold override 0.55 flips 0.60 -> True
            self.assertTrue(classify_cell_yolo(crop, model=borderline_model, defect_threshold=0.55)[0])

            # Inverted class ordering ({0: "defeituosa", 1: "boa"} and string keys)
            for names_map in ({0: "defeituosa", 1: "boa"}, {"0": "defeituosa", "1": "boa"}):
                inv_res = type("_InvRes", (), {})()
                inv_res.names = names_map
                inv_probs = type("_InvProbs", (), {})()
                inv_probs.data = np.array([0.74, 0.26], dtype=np.float32)
                inv_probs.top1 = 0
                inv_probs.top1conf = 0.74
                inv_res.probs = inv_probs
                inv_model = type("_InvModel", (), {"__call__": lambda _self, _inp, verbose=False, _r=inv_res: [_r]})()
                is_def_inv, dtype_inv, conf_inv = classify_cell_yolo(crop, model=inv_model)
                self.assertTrue(is_def_inv)
                self.assertEqual(dtype_inv, DefectType.DEFEITUOSA)
                self.assertAlmostEqual(conf_inv, 0.74, places=3)

            # Non-finite values (NaN / inf) must safely fall back to 0.68 instead of disabling detection
            for bad_val in ("nan", "inf", "-inf"):
                os.environ["YOLO_DEFECT_THRESHOLD"] = bad_val
                self.assertAlmostEqual(get_yolo_defect_threshold(), 0.68, places=4)
            self.assertAlmostEqual(get_yolo_defect_threshold(override=float("nan")), 0.68, places=4)
        finally:
            if orig_env is None:
                os.environ.pop("YOLO_DEFECT_THRESHOLD", None)
            else:
                os.environ["YOLO_DEFECT_THRESHOLD"] = orig_env

    def test_spatial_grid_consistency_6x24_central_busbar_and_filtering(self):
        """
        Verify apply_spatial_grid_consistency on a 6x24 (144 half-cells) grid:
        - Isolates left half (cols 0..11) from right half (cols 12..23) across central busbar;
        - Suppresses isolated borderline false positives without radiometric support;
        - Reinforces contiguous borderline crack cells bridged inside the same half;
        - Preserves DEAD and high-confidence defects even when isolated.
        """
        rows, cols = 6, 24
        cells = []
        raw_probs = {}
        for r in range(rows):
            for c in range(cols):
                idx = r * cols + c
                is_def = False
                dtype = DefectType.NONE
                conf = 0.92
                p_def = 0.08
                bbox = CellBoundingBox(
                    x=c * 20, y=r * 40, width=20, height=40,
                    x_pct=4.0, y_pct=16.0, width_pct=4.0, height_pct=16.0
                )
                cells.append(
                    CellInspection(
                        index=idx, row=r, col=c, is_defective=is_def,
                        defect_type=dtype, confidence=conf, bbox=bbox
                    )
                )
                raw_probs[(r, c)] = p_def

        def _set_cell(r: int, c: int, is_def: bool, dtype: DefectType, p_def: float):
            idx = r * cols + c
            raw_probs[(r, c)] = p_def
            cells[idx] = cells[idx].model_copy(
                update={
                    "is_defective": is_def,
                    "defect_type": dtype,
                    "confidence": round(p_def if is_def else (1.0 - p_def), 4),
                }
            )

        # 1. Isolated borderline FP at (1, 2) -> should be filtered out
        _set_cell(1, 2, True, DefectType.DEFEITUOSA, 0.70)
        # 2. Isolated DEAD cell at (4, 20) -> must be preserved
        _set_cell(4, 20, True, DefectType.DEAD, 0.90)
        # 3. Contiguous crack on left half: (2, 5)=defective, (2, 6)=borderline False (P=0.60), (2, 7)=defective
        _set_cell(2, 5, True, DefectType.DEFEITUOSA, 0.85)
        _set_cell(2, 6, False, DefectType.NONE, 0.60)
        _set_cell(2, 7, True, DefectType.DEFEITUOSA, 0.82)
        # 4. Central busbar isolation: defects at (0, 10) & (0, 11) must NOT bleed into (0, 12) (right half)
        _set_cell(0, 10, True, DefectType.DEFEITUOSA, 0.86)
        _set_cell(0, 11, True, DefectType.DEFEITUOSA, 0.86)
        _set_cell(0, 12, False, DefectType.NONE, 0.63)

        refined = apply_spatial_grid_consistency(
            cells,
            rows=rows,
            cols=cols,
            raw_defect_probs=raw_probs,
            defect_threshold=0.68,
        )
        by_pos = {(c.row, c.col): c for c in refined}

        self.assertFalse(by_pos[(1, 2)].is_defective)
        self.assertEqual(by_pos[(1, 2)].defect_type, DefectType.NONE)

        self.assertTrue(by_pos[(4, 20)].is_defective)
        self.assertEqual(by_pos[(4, 20)].defect_type, DefectType.DEAD)

        self.assertTrue(by_pos[(2, 6)].is_defective)
        self.assertEqual(by_pos[(2, 6)].defect_type, DefectType.DEFEITUOSA)

        self.assertFalse(by_pos[(0, 12)].is_defective)

    def test_spatial_grid_two_pass_radiometric_veto_and_12x10_partitions(self):
        """
        Verify:
        - Two-pass spatial consistency: suppressed isolated FP does NOT reinforce adjacent borderline cell;
        - Separation of radiometric_support vs radiometric_veto (no dead branch on threshold - 0.08);
        - Symmetric Half-Cut partitions (6x12 vs 12x6 = 1 partition; 6x18 vs 18x6 = 2 partitions)
          and vertical morphological closing (closed_v) on 12x10 without bleeding across central busbar.
        """
        # Partition symmetry checks
        self.assertEqual(len(_resolve_spatial_partitions(6, 12)), 1)
        self.assertEqual(len(_resolve_spatial_partitions(12, 6)), 1)
        self.assertEqual(len(_resolve_spatial_partitions(6, 18)), 2)
        self.assertEqual(len(_resolve_spatial_partitions(18, 6)), 2)
        self.assertEqual(len(_resolve_spatial_partitions(12, 10)), 2)

        def _make_grid(rows: int, cols: int):
            grid_cells = []
            probs = {}
            for r in range(rows):
                for c in range(cols):
                    idx = r * cols + c
                    bbox = CellBoundingBox(
                        x=c * 20, y=r * 40, width=20, height=40,
                        x_pct=4.0, y_pct=8.0, width_pct=4.0, height_pct=8.0,
                    )
                    grid_cells.append(
                        CellInspection(
                            index=idx, row=r, col=c, is_defective=False,
                            defect_type=DefectType.NONE, confidence=0.92, bbox=bbox,
                        )
                    )
                    probs[(r, c)] = 0.08
            return grid_cells, probs

        # A. Two-pass paradox & radiometric_support vs radiometric_veto on 6x10
        cells_a, probs_a = _make_grid(6, 10)
        rad_sup_a = {(r, c): False for r in range(6) for c in range(10)}
        rad_veto_a = {(r, c): False for r in range(6) for c in range(10)}

        def _set_a(r: int, c: int, is_def: bool, dtype: DefectType, p_def: float):
            idx = r * 10 + c
            probs_a[(r, c)] = p_def
            cells_a[idx] = cells_a[idx].model_copy(
                update={
                    "is_defective": is_def,
                    "defect_type": dtype,
                    "confidence": round(p_def if is_def else (1.0 - p_def), 4),
                }
            )

        # Two-pass test: [FP_isolado(0,0), borderline(0,1, p=0.56), Anchor(0,2)] -> only Anchor survives
        _set_a(0, 0, True, DefectType.DEFEITUOSA, 0.70)
        _set_a(0, 1, False, DefectType.NONE, 0.56)
        _set_a(0, 2, True, DefectType.DEFEITUOSA, 0.90)

        # Anchor at (3, 5) with 4-adjacent neighbors testing radiometric_support vs threshold - 0.08 (0.60)
        _set_a(3, 5, True, DefectType.DEFEITUOSA, 0.90)
        _set_a(3, 4, False, DefectType.NONE, 0.56)  # neutral, < 0.60 -> stays False
        _set_a(3, 6, False, DefectType.NONE, 0.62)  # neutral, >= 0.60 -> reinforced True
        _set_a(2, 5, False, DefectType.NONE, 0.56)  # positive radiometric support -> reinforced True
        rad_sup_a[(2, 5)] = True
        _set_a(4, 5, False, DefectType.NONE, 0.65)  # explicit veto -> stays False
        rad_veto_a[(4, 5)] = True

        refined_a = apply_spatial_grid_consistency(
            cells_a,
            rows=6,
            cols=10,
            raw_defect_probs=probs_a,
            radiometric_support=rad_sup_a,
            radiometric_veto=rad_veto_a,
            defect_threshold=0.68,
        )
        by_a = {(c.row, c.col): c for c in refined_a}
        self.assertFalse(by_a[(0, 0)].is_defective)
        self.assertFalse(by_a[(0, 1)].is_defective)
        self.assertTrue(by_a[(0, 2)].is_defective)
        self.assertFalse(by_a[(3, 4)].is_defective)
        self.assertTrue(by_a[(3, 6)].is_defective)
        self.assertTrue(by_a[(2, 5)].is_defective)
        self.assertFalse(by_a[(4, 5)].is_defective)

        # B. Vertical closing (closed_v) and central busbar isolation on 12x10 Half-Cut
        cells_b, probs_b = _make_grid(12, 10)
        for r, p in [(1, 0.85), (2, 0.58), (3, 0.84), (4, 0.85), (5, 0.85)]:
            idx = r * 10 + 4
            is_d = (r != 2)
            probs_b[(r, 4)] = p
            cells_b[idx] = cells_b[idx].model_copy(
                update={
                    "is_defective": is_d,
                    "defect_type": DefectType.DEFEITUOSA if is_d else DefectType.NONE,
                    "confidence": p if is_d else (1.0 - p),
                }
            )
        # Cell (6, 4) across central busbar (row 5 -> row 6) must NOT be reinforced
        probs_b[(6, 4)] = 0.64
        refined_b = apply_spatial_grid_consistency(
            cells_b,
            rows=12,
            cols=10,
            raw_defect_probs=probs_b,
            defect_threshold=0.68,
        )
        by_b = {(c.row, c.col): c for c in refined_b}
        self.assertTrue(by_b[(2, 4)].is_defective)
        self.assertFalse(by_b[(6, 4)].is_defective)

    def test_model_sha256_invalidates_on_threshold_change(self):
        """Verify get_model_sha256 incorporates calibration parameters to auto-invalidate Redis cache."""
        orig_env = os.environ.get("YOLO_DEFECT_THRESHOLD")
        try:
            os.environ["YOLO_DEFECT_THRESHOLD"] = "0.68"
            h_68 = get_model_sha256()
            os.environ["YOLO_DEFECT_THRESHOLD"] = "0.70"
            h_70 = get_model_sha256()
            self.assertEqual(len(h_68), 64)
            self.assertEqual(len(h_70), 64)
            self.assertNotEqual(h_68, h_70)
        finally:
            if orig_env is None:
                os.environ.pop("YOLO_DEFECT_THRESHOLD", None)
            else:
                os.environ["YOLO_DEFECT_THRESHOLD"] = orig_env

    def test_amostra_real_dataset_calibration_benchmark(self):
        """
        Validate letterbox 224x224 + calibrated threshold (0.68) on real EL cell dataset
        (datasets/amostra) when present locally, or on reference repository fixtures otherwise.
        """
        repo_amostra = Path(__file__).resolve().parent.parent / "datasets" / "amostra"
        parent_amostra = Path(__file__).resolve().parent.parent.parent / "datasets" / "amostra"
        amostra_dir = repo_amostra if repo_amostra.is_dir() else parent_amostra
        if amostra_dir.is_dir():
            model = get_yolo_classifier()
            crops, y_true = [], []
            for label_dir, gt in [("Defeito", 1), ("Sem defeito", 0)]:
                for p in sorted((amostra_dir / label_dir).glob("*.png")):
                    img = cv2.imread(str(p))
                    if img is not None:
                        crops.append(img)
                        y_true.append(gt)

            self.assertGreaterEqual(len(crops), 200)
            preds = classify_cells_batch_yolo(crops, model=model, defect_threshold=0.68, apply_letterbox=True)
            tp = sum(1 for y, (is_def, _, _) in zip(y_true, preds) if y == 1 and is_def)
            tn = sum(1 for y, (is_def, _, _) in zip(y_true, preds) if y == 0 and not is_def)
            fp = sum(1 for y, (is_def, _, _) in zip(y_true, preds) if y == 0 and is_def)
            fn = sum(1 for y, (is_def, _, _) in zip(y_true, preds) if y == 1 and not is_def)
            precision = tp / max(1, tp + fp)
            recall = tp / max(1, tp + fn)
            f1 = 2 * precision * recall / max(1e-9, precision + recall)
            self.assertGreaterEqual(precision, 0.95)
            self.assertGreaterEqual(recall, 0.95)
            self.assertGreaterEqual(f1, 0.95)
            self.assertGreaterEqual((tp + tn) / len(y_true), 0.94)
        else:
            # Clean CI clone without external datasets/ folder: validate calibrated batch YOLO on fixtures
            model = get_yolo_classifier()
            pass_img = (self.fixtures_dir / "scan_module_6x10_pass.png").read_bytes()
            res = evaluate_module(pass_img, filename="scan_module_6x10_pass.png", use_yolo=True, model=model)
            self.assertEqual(res.status, "PASS")

    def test_radiometric_augmentation_clahe_and_gaussian_noise(self):
        """
        Verify radiometric CLAHE, NIR Gaussian noise, and augment_el_cell_sample
        handle grayscale and BGR crops (1:1 and Half-Cut) cleanly and feed into YOLOv8-cls.
        """
        from training.train_yolo_cls import (
            apply_radiometric_clahe,
            apply_sensor_gaussian_noise,
            augment_el_cell_sample,
        )

        rng = np.random.default_rng(123)
        gray_cell = create_synthetic_el_cell(90, 45, defect_type="micro-crack")
        bgr_cell = cv2.cvtColor(gray_cell, cv2.COLOR_GRAY2BGR)

        clahe_gray = apply_radiometric_clahe(gray_cell, clip_limit_range=(1.5, 4.0), rng=rng)
        clahe_bgr = apply_radiometric_clahe(bgr_cell, clip_limit_range=(1.5, 4.0), rng=rng)
        self.assertEqual(clahe_gray.shape, gray_cell.shape)
        self.assertEqual(clahe_bgr.shape, bgr_cell.shape)
        self.assertEqual(clahe_gray.dtype, np.uint8)
        self.assertEqual(clahe_bgr.dtype, np.uint8)

        noisy_gray = apply_sensor_gaussian_noise(gray_cell, sigma_range=(2.0, 10.0), rng=rng)
        noisy_bgr = apply_sensor_gaussian_noise(bgr_cell, sigma_range=(2.0, 10.0), rng=rng)
        diff_std = float(np.std(noisy_gray.astype(np.float32) - gray_cell.astype(np.float32)))
        self.assertGreater(diff_std, 1.0)
        self.assertLess(diff_std, 15.0)
        self.assertEqual(noisy_bgr.shape, bgr_cell.shape)

        aug_from_gray = augment_el_cell_sample(gray_cell, target_size=224, seed=7)
        aug_from_bgr = augment_el_cell_sample(bgr_cell, target_size=224, seed=7)
        self.assertEqual(aug_from_gray.shape, (224, 224, 3))
        self.assertEqual(aug_from_bgr.shape, (224, 224, 3))
        self.assertEqual(aug_from_gray.dtype, np.uint8)

        # Compatibility with production YOLOv8-cls inference
        is_def, dtype, conf = classify_cell_yolo(aug_from_gray, model=get_yolo_classifier())
        self.assertIsInstance(is_def, bool)
        self.assertIn(dtype, (DefectType.DEFEITUOSA, DefectType.NONE))
        self.assertGreaterEqual(conf, 0.0)
        self.assertLessEqual(conf, 1.0)

    def test_training_dataset_preparation_and_metrics_report(self):
        """
        Verify prepare_yolo_classification_dataset ingests labeled directories + curated
        Active Learning samples (ignoring 'pending' ones) and computes post-train metrics.
        """
        from training.train_yolo_cls import (
            compute_classification_metrics,
            prepare_yolo_classification_dataset,
            suggest_optimal_threshold,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_dir = root / "raw_dataset"
            (src_dir / "Sem defeito").mkdir(parents=True)
            (src_dir / "Defeito").mkdir(parents=True)

            for i in range(4):
                cv2.imwrite(
                    str(src_dir / "Sem defeito" / f"good_{i}.png"),
                    create_synthetic_el_cell(100, 100, defect_type="none"),
                )
                cv2.imwrite(
                    str(src_dir / "Defeito" / f"def_{i}.png"),
                    create_synthetic_el_cell(100, 100, defect_type="dead"),
                )

            # Active Learning manifest with 1 curated sample and 1 pending sample
            al_dir = root / "al"
            (al_dir / "crops").mkdir(parents=True)
            curated_crop = al_dir / "crops" / "curated_def.png"
            pending_crop = al_dir / "crops" / "pending_ignored.png"
            cv2.imwrite(str(curated_crop), create_synthetic_el_cell(80, 40, defect_type="micro-crack"))
            cv2.imwrite(str(pending_crop), create_synthetic_el_cell(80, 40, defect_type="none"))

            manifest_path = al_dir / "manifest.jsonl"
            manifest_records = [
                {
                    "sample_id": "al-1",
                    "crop_path": "crops/curated_def.png",
                    "review_status": "reviewed",
                    "reviewed_label": "defeituosa",
                },
                {
                    "sample_id": "al-2",
                    "crop_path": "crops/pending_ignored.png",
                    "review_status": "pending",
                    "reviewed_label": "boa",
                },
            ]
            manifest_path.write_text("\n".join(json.dumps(r) for r in manifest_records) + "\n", encoding="utf-8")

            out_ds = root / "prepared_ds"
            summary = prepare_yolo_classification_dataset(
                source_dirs=[src_dir],
                output_dataset_dir=out_ds,
                active_learning_manifest=manifest_path,
                val_split=0.25,
                augment_multiplier=1,
                target_size=224,
                seed=42,
            )
            self.assertEqual(summary["active_learning"]["curated_ingested"], 1)
            self.assertEqual(summary["active_learning"]["pending_skipped"], 1)
            self.assertEqual(summary["source_counts"]["boa"], 4)
            self.assertEqual(summary["source_counts"]["defeituosa"], 5)
            self.assertTrue((out_ds / "train" / "boa").is_dir())
            self.assertTrue((out_ds / "val" / "defeituosa").is_dir())

            # Metrics & threshold suggestion verification
            y_true = [0, 0, 0, 1, 1, 1]
            y_prob = [0.10, 0.42, 0.62, 0.71, 0.85, 0.94]
            m68 = compute_classification_metrics(y_true, y_prob, threshold=0.68)
            self.assertEqual(m68["confusion_matrix"], {"tp": 3, "tn": 3, "fp": 0, "fn": 0})
            self.assertEqual(m68["f1_score"], 1.0)
            sweep = suggest_optimal_threshold(y_true, y_prob)
            self.assertGreaterEqual(sweep["suggested_threshold"], 0.64)
            self.assertLessEqual(sweep["suggested_threshold"], 0.70)

    def test_active_learning_gray_zone_isolation_and_io_resilience(self):
        """
        Verify ActiveLearningCollector isolates ONLY crops with 0.50 <= P(defeituosa) <= 0.75,
        ignores < 0.50 and > 0.75, integrates cleanly with evaluate_module, and never
        raises on disk/S3 I/O errors.
        """
        from active_learning import ActiveLearningCollector

        with tempfile.TemporaryDirectory() as tmp:
            collector = ActiveLearningCollector(
                base_dir=tmp,
                min_conf=0.50,
                max_conf=0.75,
                enabled=True,
                aws_ingestion_enabled=False,
            )
            crop = create_synthetic_el_cell(64, 32, defect_type="micro-crack")

            # Outside gray zone -> must be rejected
            self.assertFalse(collector.enqueue_if_uncertain(crop, "MOD-1", "p.png", 0, 0, 0.49, "boa", "sha"))
            self.assertFalse(collector.enqueue_if_uncertain(crop, "MOD-1", "p.png", 0, 1, 0.76, "defeituosa", "sha"))
            self.assertFalse(collector.enqueue_if_uncertain(crop, "MOD-1", "p.png", 0, 2, 0.95, "defeituosa", "sha"))

            # Inside gray zone (including boundaries 0.50 and 0.75) -> must be saved
            self.assertTrue(collector.enqueue_if_uncertain(crop, "MOD-1", "p.png", 1, 0, 0.50, "boa", "sha1"))
            self.assertTrue(collector.enqueue_if_uncertain(crop, "MOD-1", "p.png", 1, 1, 0.63, "boa", "sha1"))
            self.assertTrue(collector.enqueue_if_uncertain(crop, "MOD-1", "p.png", 1, 2, 0.75, "defeituosa", "sha1"))
            collector.flush(timeout=5.0)

            queue_data = collector.get_queue(review_status="pending", limit=50, offset=0)
            self.assertEqual(queue_data["total_samples"], 3)
            self.assertEqual(queue_data["pending_count"], 3)
            self.assertEqual(collector.samples_skipped, 3)

            for rec in queue_data["items"]:
                self.assertEqual(rec["review_status"], "pending")
                self.assertGreaterEqual(rec["prob_defeituosa"], 0.50)
                self.assertLessEqual(rec["prob_defeituosa"], 0.75)
                saved_png = Path(tmp) / rec["crop_path"]
                self.assertTrue(saved_png.is_file())
                loaded = cv2.imread(str(saved_png), cv2.IMREAD_UNCHANGED)
                self.assertEqual(loaded.shape[:2], (32, 64))

            # Check S3 failure resets s3_key=None in manifest, no internal path leaked, and real disk failure is non-blocking
            bad_s3 = MagicMock()
            bad_s3.put_object.side_effect = OSError("Simulated S3 timeout")
            s3_fail_dir = Path(tmp) / "s3_fail_case"
            resilient_collector = ActiveLearningCollector(
                base_dir=str(s3_fail_dir),
                min_conf=0.50,
                max_conf=0.75,
                enabled=True,
                aws_ingestion_enabled=True,
                bucket_name="test-bucket",
                s3_client=bad_s3,
            )
            self.assertTrue(resilient_collector.enqueue_if_uncertain(crop, "MOD-ERR", "err.png", 0, 0, 0.62, "boa", "sha"))
            resilient_collector.flush(timeout=5.0)
            self.assertGreaterEqual(resilient_collector.io_errors, 1)
            q_s3_fail = resilient_collector.get_queue(review_status="all", limit=10, offset=0)
            self.assertNotIn("active_learning_dir", q_s3_fail)
            self.assertEqual(len(q_s3_fail["items"]), 1)
            self.assertIsNone(q_s3_fail["items"][0]["s3_key"])

            # Real disk write failure (base_dir points to an existing regular file so mkdir fails)
            blocked_file = Path(tmp) / "blocked_file"
            blocked_file.write_text("not-a-directory", encoding="utf-8")
            disk_fail_collector = ActiveLearningCollector(
                base_dir=str(blocked_file),
                min_conf=0.50,
                max_conf=0.75,
                enabled=True,
                aws_ingestion_enabled=False,
            )
            self.assertTrue(disk_fail_collector.enqueue_if_uncertain(crop, "MOD-DISK", "d.png", 0, 0, 0.60, "boa", "sha"))
            disk_fail_collector.flush(timeout=5.0)
            self.assertGreaterEqual(disk_fail_collector.io_errors, 1)

            # Backpressure limit drops excess tasks cleanly without raising
            bp_collector = ActiveLearningCollector(
                base_dir=str(Path(tmp) / "bp_case"),
                min_conf=0.50,
                max_conf=0.75,
                enabled=True,
                aws_ingestion_enabled=False,
                max_pending_tasks=1,
            )
            with bp_collector._futures_lock:
                pending_f = unittest.mock.MagicMock()
                pending_f.done.return_value = False
                bp_collector._pending_futures = [pending_f]
            self.assertFalse(bp_collector.enqueue_if_uncertain(crop, "MOD-BP", "bp.png", 0, 0, 0.60, "boa", "sha"))
            self.assertEqual(bp_collector.get_stats()["samples_dropped"], 1)

            # Multi-shard NODE_ID manifests aggregated transparently
            shard_base = Path(tmp) / "sharded"
            c_w1 = ActiveLearningCollector(base_dir=str(shard_base), enabled=True, aws_ingestion_enabled=False, node_id="worker-1")
            c_w2 = ActiveLearningCollector(base_dir=str(shard_base), enabled=True, aws_ingestion_enabled=False, node_id="worker-2")
            self.assertTrue(c_w1.enqueue_if_uncertain(crop, "MOD-W1", "w1.png", 0, 0, 0.58, "boa", "sha"))
            self.assertTrue(c_w2.enqueue_if_uncertain(crop, "MOD-W2", "w2.png", 0, 1, 0.66, "boa", "sha"))
            c_w1.flush(timeout=5.0)
            c_w2.flush(timeout=5.0)
            self.assertTrue((shard_base / "manifest.worker-1.jsonl").is_file())
            self.assertTrue((shard_base / "manifest.worker-2.jsonl").is_file())
            agg = c_w1.get_queue(review_status="pending", limit=10, offset=0)
            self.assertEqual(agg["total_samples"], 2)
            self.assertEqual({it["module_id"] for it in agg["items"]}, {"MOD-W1", "MOD-W2"})

            # Hook inside evaluate_module must also remain non-blocking even if collector fails
            with unittest.mock.patch("cv_engine.active_learning_collector.collect_module_uncertain_cells", side_effect=RuntimeError("Disk full")):
                panel_bytes = (self.fixtures_dir / "scan_module_6x10_pass.png").read_bytes()
                res = evaluate_module(panel_bytes, filename="scan_module_6x10_pass.png", use_yolo=True)
                self.assertEqual(res.status, "PASS")

    def test_evaluate_module_end_to_end_real_active_learning_collection(self):
        """
        End-to-end test (without mocking collect_module_uncertain_cells):
        evaluate_module triggers ActiveLearningCollector for gray-zone cells [0.50, 0.75]
        and ignores cells outside the band, writing PNG crops and manifest.jsonl.
        """
        from active_learning import ActiveLearningCollector

        class _FakeProbs:
            def __init__(self, p_def: float):
                self.data = np.array([1.0 - p_def, p_def], dtype=np.float32)
                self.top1 = 1 if p_def >= 0.5 else 0
                self.top1conf = p_def if p_def >= 0.5 else (1.0 - p_def)

        class _FakeResult:
            def __init__(self, p_def: float):
                self.names = {0: "boa", 1: "defeituosa"}
                self.probs = _FakeProbs(p_def)

        class _FakeGrayZoneModel:
            def __call__(self, inputs, verbose=False):
                # 60 cells: assign cell 0 -> 0.55 (gray), cell 1 -> 0.72 (gray), rest -> 0.10 (healthy)
                res = []
                for idx in range(len(inputs)):
                    if idx == 0:
                        res.append(_FakeResult(0.55))
                    elif idx == 1:
                        res.append(_FakeResult(0.72))
                    else:
                        res.append(_FakeResult(0.10))
                return res

        with tempfile.TemporaryDirectory() as tmp:
            real_collector = ActiveLearningCollector(
                base_dir=tmp,
                min_conf=0.50,
                max_conf=0.75,
                enabled=True,
                aws_ingestion_enabled=False,
                node_id="worker-e2e",
            )
            panel_bytes = (self.fixtures_dir / "scan_module_6x10_pass.png").read_bytes()
            with unittest.mock.patch("cv_engine.active_learning_collector", real_collector):
                res = evaluate_module(
                    panel_bytes,
                    filename="scan_module_6x10_pass.png",
                    use_yolo=True,
                    model=_FakeGrayZoneModel(),
                )
            self.assertEqual(res.rows, 6)
            self.assertEqual(res.cols, 10)
            real_collector.flush(timeout=5.0)
            q = real_collector.get_queue(review_status="pending", limit=20, offset=0)
            self.assertEqual(q["total_samples"], 2)
            self.assertEqual(sorted(it["prob_defeituosa"] for it in q["items"]), [0.55, 0.72])
            for it in q["items"]:
                self.assertTrue((Path(tmp) / it["crop_path"]).is_file())

    def test_training_path_traversal_augmentation_order_gamma_eval_and_finetune_mocks(self):
        """
        Verify:
        - _collect_labeled_images rejects path-traversal and absolute crop_path entries;
        - augment_el_cell_sample applies radiometric noise/CLAHE BEFORE letterbox_square_pad
          (keeping constant padding bars clean on rectangular Half-Cut crops);
        - apply_gamma_exposure_jitter, evaluate_weights_on_val_dir (custom imgsz + batching),
          and run_yolo_cls_finetuning (--prepare-only & mocked train/eval) work cleanly.
        """
        from training.train_yolo_cls import (
            _collect_labeled_images,
            apply_gamma_exposure_jitter,
            augment_el_cell_sample,
            evaluate_weights_on_val_dir,
            run_yolo_cls_finetuning,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outside_img = root / "outside_secret.png"
            cv2.imwrite(str(outside_img), create_synthetic_el_cell(64, 64, defect_type="dead"))

            al_dir = root / "al"
            (al_dir / "crops").mkdir(parents=True)
            valid_img = al_dir / "crops" / "ok.png"
            cv2.imwrite(str(valid_img), create_synthetic_el_cell(64, 64, defect_type="none"))

            manifest_path = al_dir / "manifest.jsonl"
            records = [
                {
                    "sample_id": "s-abs",
                    "crop_path": str(outside_img.resolve()),
                    "review_status": "reviewed",
                    "reviewed_label": "defeituosa",
                },
                {
                    "sample_id": "s-rel-escape",
                    "crop_path": "../outside_secret.png",
                    "review_status": "reviewed",
                    "reviewed_label": "defeituosa",
                },
                {
                    "sample_id": "s-ok",
                    "crop_path": "crops/ok.png",
                    "review_status": "approved",
                    "reviewed_label": "boa",
                },
            ]
            manifest_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

            grouped, stats = _collect_labeled_images(source_dirs=[], active_learning_manifest=manifest_path)
            self.assertEqual(stats["rejected_unsafe_paths"], 2)
            self.assertEqual(stats["curated_ingested"], 1)
            self.assertEqual(len(grouped["boa"]), 1)
            self.assertEqual(len(grouped["defeituosa"]), 0)

            # Radiometric noise must run BEFORE letterbox_square_pad so padding bars stay uniform
            rect = np.full((40, 120, 3), 180, dtype=np.uint8)
            aug = augment_el_cell_sample(
                rect,
                target_size=224,
                p_clahe=0.0,
                p_gamma=0.0,
                p_noise=1.0,
                p_hflip=0.0,
                p_vflip=0.0,
                seed=99,
            )
            self.assertEqual(aug.shape, (224, 224, 3))
            # Top padding region (rows 0..60) must be uniform (std == 0) because padding is added last
            self.assertEqual(float(np.std(aug[:60, :, :])), 0.0)

            # Gamma exposure jitter preserves shape and dtype
            gamma_out = apply_gamma_exposure_jitter(rect, rng=np.random.default_rng(5))
            self.assertEqual(gamma_out.shape, rect.shape)
            self.assertEqual(gamma_out.dtype, np.uint8)

            # Prepare-only + mocked YOLO train/eval with custom imgsz & batch_size
            src_dir = root / "ds"
            (src_dir / "boa").mkdir(parents=True)
            (src_dir / "defeituosa").mkdir(parents=True)
            for i in range(3):
                cv2.imwrite(str(src_dir / "boa" / f"b{i}.png"), create_synthetic_el_cell(64, 64, defect_type="none"))
                cv2.imwrite(str(src_dir / "defeituosa" / f"d{i}.png"), create_synthetic_el_cell(64, 64, defect_type="dead"))

            out_run = root / "run_out"
            prep_rep = run_yolo_cls_finetuning(
                source_dirs=[src_dir],
                output_dir=out_run,
                augment_multiplier=1,
                imgsz=160,
                prepare_only=True,
            )
            self.assertTrue((out_run / "training_metrics_report.json").is_file())
            self.assertIsNone(prep_rep["evaluation"])

            class _FakeProbs:
                def __init__(self, p: float):
                    self.data = np.array([1.0 - p, p], dtype=np.float32)
                    self.top1 = 1 if p >= 0.5 else 0
                    self.top1conf = p if p >= 0.5 else (1.0 - p)

            class _FakeRes:
                def __init__(self, p: float):
                    self.names = {0: "boa", 1: "defeituosa"}
                    self.probs = _FakeProbs(p)

            batch_calls = []

            class _FakeYOLO:
                def __init__(self, _weights: str):
                    pass

                def __call__(self, imgs, verbose=False):
                    batch_calls.append([arr.shape for arr in imgs])
                    return [_FakeRes(0.80) for _ in imgs]

                def train(self, **kwargs):
                    save_dir = Path(kwargs["project"]) / kwargs["name"]
                    (save_dir / "weights").mkdir(parents=True, exist_ok=True)
                    (save_dir / "weights" / "best.pt").write_bytes(b"fake-weights")
                    res_obj = type("_TrainRes", (), {"save_dir": str(save_dir)})()
                    return res_obj

            with unittest.mock.patch("ultralytics.YOLO", _FakeYOLO):
                val_eval = evaluate_weights_on_val_dir(
                    weights_path="best.pt",
                    val_dir=out_run / "dataset" / "val",
                    imgsz=160,
                    batch_size=1,
                )
                self.assertEqual(val_eval["imgsz"], 160)
                self.assertEqual(len(batch_calls), 2)
                self.assertTrue(all(shapes == [(160, 160, 3)] for shapes in batch_calls))

                ft_rep = run_yolo_cls_finetuning(
                    source_dirs=[src_dir],
                    output_dir=root / "ft_out",
                    weights_path="best.pt",
                    epochs=1,
                    batch_size=2,
                    imgsz=160,
                    augment_multiplier=0,
                    eval_only=False,
                )
                self.assertIsNotNone(ft_rep["trained_weights"])
                self.assertTrue(ft_rep["trained_weights"].endswith("best.pt"))
                self.assertIsNotNone(ft_rep["evaluation"])

    def test_false_negative_recovery_across_all_defect_categories(self):
        """
        Verifies that evaluate_module(..., use_yolo=True) recovers all 5 physical defect
        categories (dead, hot-spot, grid-fault, micro-crack, delamination) without dropping
        high-contrast micro-cracks or hot-spots and without introducing false positives.
        """
        np.random.seed(77)
        defect_map = {
            (0, 2): "dead",
            (1, 5): "hot-spot",
            (2, 3): "grid-fault",
            (3, 7): "micro-crack",
            (4, 1): "micro-crack",
            (5, 8): "delamination",
        }
        img = generate_module_image(6, 10, defect_map=defect_map)
        _, buf = cv2.imencode(".png", img)
        res = evaluate_module(buf.tobytes(), filename="recall_all_categories.png", use_yolo=True)
        by_rc = {(c.row, c.col): c for c in res.cells}

        for rc, kind in defect_map.items():
            self.assertTrue(
                by_rc[rc].is_defective,
                f"Expected defect '{kind}' at {rc} was missed (false negative)",
            )
        false_positives = [
            (c.row, c.col) for c in res.cells if c.is_defective and (c.row, c.col) not in defect_map
        ]
        self.assertEqual(false_positives, [])
        self.assertEqual(res.status, "FAIL")

    def test_real_pvel_panels_grid_topology_and_classification(self):
        """
        Issue #48 / #49: Validates adaptive grid segmentation (Half-Cut portrait 20x6 / 24x6,
        5-busbar MBB 12x6, and low-res LRF 12x6) and classification on real PVEL panels.
        """
        fixtures_dir = Path(__file__).resolve().parent / "fixtures"
        expected = [
            ("04022_4a_size_PVEL_opt.jpeg", 20, 6, "PASS"),
            ("04022_4b_size_PVEL_opt.jpeg", 24, 6, "FAIL"),
            ("04022_6b_MBB_PVEL_opt.jpeg", 12, 6, "FAIL"),
            ("04022_7b_LRF_PVEL_opt.jpeg", 12, 6, "FAIL"),
        ]
        for fname, exp_r, exp_c, exp_status in expected:
            fpath = fixtures_dir / fname
            if not fpath.is_file():
                continue
            res = evaluate_module(fpath.read_bytes(), filename=fname, use_yolo=True)
            self.assertEqual(
                (res.rows, res.cols),
                (exp_r, exp_c),
                f"Wrong grid topology for real PVEL panel {fname}: got {res.rows}x{res.cols}",
            )
            self.assertEqual(res.total_cells, exp_r * exp_c)
            self.assertEqual(res.status, exp_status, f"Unexpected status for {fname}: {res.status}")

    def test_small_valid_image_under_32px_does_not_crash(self):
        """
        Issue #48: Ensures valid PNG images smaller than 32px in one or both dimensions
        do not crash letterbox_square_pad with empty crops.
        """
        for h, w in [(8, 8), (16, 16), (6, 48)]:
            arr = np.full((h, w), 180, dtype=np.uint8)
            _, buf = cv2.imencode(".png", arr)
            res = evaluate_module(buf.tobytes(), filename=f"tiny_{h}x{w}.png", use_yolo=True)
            self.assertGreaterEqual(res.total_cells, 1)
            self.assertEqual(len(res.cells), res.total_cells)

    def test_yolo_classifier_thread_safety_under_concurrent_threads(self):
        """
        Issue #49: Runs evaluate_module(..., use_yolo=True) concurrently across 4 threads
        to confirm _YOLO_LOCK prevents race conditions on the shared Ultralytics predictor.
        """
        from concurrent.futures import ThreadPoolExecutor

        fixture_path = Path(__file__).resolve().parent / "fixtures" / "scan_module_6x10_pass.png"
        img_bytes = fixture_path.read_bytes()

        def _run_once(idx: int):
            r = evaluate_module(img_bytes, filename=f"concurrent_{idx}.png", use_yolo=True)
            return (r.rows, r.cols, r.defective_cells_count, r.status)

        with ThreadPoolExecutor(max_workers=4) as pool:
            outputs = list(pool.map(_run_once, range(4)))

        self.assertEqual(len(outputs), 4)
        self.assertEqual(len(set(outputs)), 1)
        self.assertEqual(outputs[0][:2], (6, 10))
        self.assertEqual(outputs[0][3], "PASS")

    def test_active_learning_review_sample_append_only_and_training_ingestion(self):
        """
        Issue #49: Verifies ActiveLearningCollector.review_sample() writes append-only
        reviews.<node>.jsonl without rewriting manifest shards, and train_yolo_cls ingests
        100% of human-reviewed samples via human_label/reviewed_label.
        """
        from node2_worker.active_learning import ActiveLearningCollector
        from node2_worker.training.train_yolo_cls import _collect_labeled_images

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            collector = ActiveLearningCollector(
                base_dir=base,
                enabled=True,
                min_conf=0.50,
                max_conf=0.75,
                node_id="worker-1",
            )
            try:
                crop = create_synthetic_el_cell(64, 64, defect_type="micro-crack")
                collector.enqueue_if_uncertain(
                    raw_crop=crop,
                    module_id="MOD-AL-TEST",
                    filename="al_panel.png",
                    row=1,
                    col=2,
                    prob_defeituosa=0.64,
                    predicted_label="boa",
                    model_sha256="test-hash",
                )
                collector.flush(timeout=5.0)
                manifest_before = (base / "manifest.worker-1.jsonl").read_text(encoding="utf-8")

                q_before = collector.get_queue(review_status="pending", include_thumbs=True)
                self.assertEqual(q_before["pending_count"], 1)
                self.assertEqual(len(q_before["items"]), 1)
                self.assertTrue(q_before["items"][0].get("thumb_data_uri", "").startswith("data:image/png;base64,"))
                sid = q_before["items"][0]["sample_id"]

                updated = collector.review_sample(sid, "defeituosa", reviewed_by="eng@luminapv.local")
                self.assertIsNotNone(updated)
                self.assertEqual(updated["human_label"], "defeituosa")
                self.assertEqual(updated["reviewed_label"], "defeituosa")
                self.assertEqual(updated["review_status"], "reviewed")

                # Original manifest shard must remain untouched (append-only reviews shard used)
                manifest_after = (base / "manifest.worker-1.jsonl").read_text(encoding="utf-8")
                self.assertEqual(manifest_before, manifest_after)
                self.assertTrue((base / "reviews.worker-1.jsonl").is_file())

                q_after = collector.get_queue(review_status="reviewed")
                self.assertEqual(q_after["pending_count"], 0)
                self.assertEqual(q_after["reviewed_count"], 1)
                self.assertEqual(q_after["items"][0]["human_label"], "defeituosa")

                # Fine-tuning collector must ingest the reviewed crop from reviews shard
                grouped, al_stats = _collect_labeled_images(
                    source_dirs=[],
                    active_learning_manifest=base / "manifest.jsonl",
                )
                self.assertEqual(al_stats["curated_ingested"], 1)
                self.assertEqual(len(grouped["defeituosa"]), 1)
            finally:
                collector.shutdown(timeout=3.0)


if __name__ == "__main__":
    unittest.main()
