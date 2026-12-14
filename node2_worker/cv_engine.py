"""
LuminaPV Computer Vision & Signal Processing Engine (Node 2 Worker)
===================================================================
Author: Principal Distributed Systems Engineer & Senior Computer Vision Architect
Purpose: Performs local contrast normalization (CLAHE), robust quadrilateral contour
         and corner detection with perspective homography rectification, adaptive
         projection-profile grid segmentation (supporting Full-Cell and Half-Cut
         photovoltaic topologies with geometric fallback), in-memory cell slicing,
         and electroluminescence (EL) defect classification.
"""

import base64
from enum import Enum
import hashlib
import logging
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple, Union

# Ensure identical module identity across different sys.path import roots
if __name__ == "node2_worker.cv_engine" and "cv_engine" not in sys.modules:
    sys.modules["cv_engine"] = sys.modules[__name__]
elif __name__ == "cv_engine" and "node2_worker.cv_engine" not in sys.modules:
    sys.modules["node2_worker.cv_engine"] = sys.modules[__name__]

import cv2
import numpy as np
from pydantic import BaseModel, Field
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from ultralytics import YOLO

try:
    from node2_worker.active_learning import active_learning_collector
except ImportError:
    from active_learning import active_learning_collector

try:
    from node2_worker.observability import (
        emit_event as obs_emit_event,
        metrics_collector as obs_metrics_collector,
    )
except ImportError:
    try:
        from observability import (
            emit_event as obs_emit_event,
            metrics_collector as obs_metrics_collector,
        )
    except ImportError:
        obs_emit_event = None
        obs_metrics_collector = None

logger = logging.getLogger("cv_engine")

# Standard commercial PV module cell counts (Full-cell, Half-cut & 1x1 Single-Cell)
PLAUSIBLE_CELL_COUNTS = {1, 36, 48, 54, 60, 66, 72, 96, 108, 120, 132, 144}
STANDARD_FAMILIES = {60, 72, 120, 144}


class DefectType(str, Enum):
    DEFEITUOSA = "defeituosa"
    NONE = "none"
    MICRO_CRACK = "micro-crack"
    DEAD = "dead"
    HOT_SPOT = "hot-spot"
    DELAMINATION = "delamination"
    GRID_FAULT = "grid-fault"


class CellBoundingBox(BaseModel):
    x: int
    y: int
    width: int
    height: int
    x_pct: float
    y_pct: float
    width_pct: float
    height_pct: float


class CellInspection(BaseModel):
    index: int
    row: int
    col: int
    is_defective: bool
    defect_type: DefectType
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: Optional[CellBoundingBox] = None


class ModuleResult(BaseModel):
    module_id: str
    filename: str
    status: str  # "FAIL" | "PASS"
    rows: int
    cols: int
    total_cells: int
    defective_cells_count: int
    module_damage_percentage: float
    image_width: Optional[int] = None
    image_height: Optional[int] = None
    x_bounds: Optional[List[int]] = None
    y_bounds: Optional[List[int]] = None
    active_area: Optional[Dict[str, Any]] = None
    rectified_image: Optional[str] = None
    processed_by_node: Optional[str] = None
    model_sha256: Optional[str] = None
    content_sha256: Optional[str] = None
    replicated: bool = False
    consistency_model: str = "read-your-writes"
    cache_hit: bool = False
    stage_latencies_ms: Optional[Dict[str, float]] = None
    cells: List[CellInspection]


# -----------------------------------------------------------------------------
# 1. Local Contrast Normalization (CLAHE) & Geometric Helpers
# -----------------------------------------------------------------------------
def apply_clahe_normalization(
    gray_img: np.ndarray,
    clip_limit: float = 2.5,
    tile_grid_size: Tuple[int, int] = (8, 8)
) -> np.ndarray:
    """
    Applies Contrast Limited Adaptive Histogram Equalization (CLAHE) to normalize
    local contrast prior to binarization, edge detection, and structural profiling.
    Preserves uint8 data type and prevents losses under non-uniform EL illumination.
    """
    if gray_img is None or gray_img.size == 0:
        raise ValueError("Cannot apply CLAHE to an empty image.")
    if len(gray_img.shape) == 3:
        gray_img = cv2.cvtColor(gray_img, cv2.COLOR_BGR2GRAY)
    if gray_img.dtype != np.uint8:
        gray_img = np.clip(gray_img, 0, 255).astype(np.uint8)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(gray_img)


def order_quad_points(pts: np.ndarray) -> np.ndarray:
    """
    Orders 4 quadrilateral coordinates in strict clockwise order:
    [top-left, top-right, bottom-right, bottom-left].
    Uses centroid polar-angle sorting combined with principal edge orientation
    to prevent self-intersecting (bowtie) quads under rotation up to +/- 45 deg.
    """
    pts_arr = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    center = np.mean(pts_arr, axis=0)

    # Sort vertices clockwise around centroid: atan2 in image coords (y down, x right)
    angles = np.arctan2(pts_arr[:, 1] - center[1], pts_arr[:, 0] - center[0])
    sort_idx = np.argsort(angles)
    cw_pts = pts_arr[sort_idx]

    # Identify top-left (TL) such that the edge TL -> TR is the uppermost horizontal-ish edge
    best_k = 0
    best_score = float("inf")
    for k in range(4):
        p0 = cw_pts[k]
        p1 = cw_pts[(k + 1) % 4]
        edge_vec = p1 - p0
        edge_angle = abs(math.degrees(math.atan2(float(edge_vec[1]), float(edge_vec[0]))))
        mid_y = 0.5 * (p0[1] + p1[1])
        # Top edge must point roughly rightward (angle < 45 deg) and lie above center
        if edge_angle <= 45.0 and mid_y <= center[1]:
            if edge_angle < best_score:
                best_score = edge_angle
                best_k = k

    if best_score == float("inf"):
        # Fallback to classical sum/diff heuristic for extreme aspect ratios
        rect = np.zeros((4, 2), dtype="float32")
        s = pts_arr.sum(axis=1)
        rect[0] = pts_arr[np.argmin(s)]
        rect[2] = pts_arr[np.argmax(s)]
        diff = np.diff(pts_arr, axis=1)
        rect[1] = pts_arr[np.argmin(diff)]
        rect[3] = pts_arr[np.argmax(diff)]
        return rect

    ordered = np.roll(cw_pts, -best_k, axis=0).astype(np.float32)
    return ordered


def _intersect_lines(
    line1: Tuple[float, float, float, float],
    line2: Tuple[float, float, float, float]
) -> Optional[np.ndarray]:
    """
    Computes the analytical intersection (x, y) of two 2D lines represented as
    (vx, vy, x0, y0) where (vx, vy) is a unit direction vector and (x0, y0) is a point.
    """
    vx1, vy1, x1, y1 = line1
    vx2, vy2, x2, y2 = line2
    det = vx1 * vy2 - vy1 * vx2
    if abs(det) < 1e-6:
        return None
    dx = x2 - x1
    dy = y2 - y1
    t = (dx * vy2 - dy * vx2) / det
    ix = x1 + t * vx1
    iy = y1 + t * vy1
    return np.array([ix, iy], dtype=np.float32)


def _fit_quad_from_hull_lines(hull: np.ndarray, img_shape: Tuple[int, int]) -> Optional[np.ndarray]:
    """
    Reconstructs the exact 4-corner perspective quadrilateral from a Convex Hull
    by decomposing hull segments into the 4 dominant directional families
    (Top, Right, Bottom, Left) and intersecting the fitted boundary lines.

    This guarantees accurate corner recovery even when:
    - Corner solar cells are completely dark/dead (producing chamfered 5-8 vertex hulls),
    - The panel suffers trapezoidal perspective distortion, or
    - Minor aluminum frame reflections create localized bumps along an edge.
    """
    h, w = img_shape[:2]
    peri = cv2.arcLength(hull, True)
    if peri <= 0:
        return None

    # Fine polygonal approximation of convex hull to extract linear boundary segments
    approx = cv2.approxPolyDP(hull, 0.003 * peri, True).reshape(-1, 2).astype(np.float32)
    n_pts = len(approx)
    if n_pts < 4:
        return None

    center = np.mean(approx, axis=0)
    segments = []
    for i in range(n_pts):
        p0 = approx[i]
        p1 = approx[(i + 1) % n_pts]
        vec = p1 - p0
        length = float(np.linalg.norm(vec))
        if length < 4.0:
            continue
        angle = math.atan2(float(vec[1]), float(vec[0]))  # (-pi, pi]
        mid = 0.5 * (p0 + p1)
        segments.append((length, angle, mid, p0, p1))

    if len(segments) < 4:
        return None

    # Estimate dominant orientation modulo 90 degrees (pi/2) using 4x angle circular mean
    sin_sum = sum(seg[0] * math.sin(4.0 * seg[1]) for seg in segments)
    cos_sum = sum(seg[0] * math.cos(4.0 * seg[1]) for seg in segments)
    dom_angle = 0.25 * math.atan2(sin_sum, cos_sum)  # in (-pi/4, pi/4]

    cos_a = math.cos(-dom_angle)
    sin_a = math.sin(-dom_angle)

    # Group segments into 4 side buckets: top, right, bottom, left
    # Diagonal chamfers from missing dark corner cells (~45 deg) are naturally rejected
    buckets: Dict[str, List[Tuple[float, float, np.ndarray, np.ndarray, np.ndarray]]] = {
        "top": [],
        "right": [],
        "bottom": [],
        "left": [],
    }

    for length, angle, mid, p0, p1 in segments:
        rel_angle = math.degrees(angle - dom_angle)
        rel_angle = (rel_angle + 180.0) % 360.0 - 180.0  # (-180, 180]

        rel_mid = mid - center
        rx = rel_mid[0] * cos_a - rel_mid[1] * sin_a
        ry = rel_mid[0] * sin_a + rel_mid[1] * cos_a

        abs_rel = abs(rel_angle)
        if abs_rel <= 28.0 or abs_rel >= 152.0:
            # Horizontal-family edge
            if ry < 0:
                buckets["top"].append((length, angle, mid, p0, p1))
            else:
                buckets["bottom"].append((length, angle, mid, p0, p1))
        elif 62.0 <= abs_rel <= 118.0:
            # Vertical-family edge
            if rx > 0:
                buckets["right"].append((length, angle, mid, p0, p1))
            else:
                buckets["left"].append((length, angle, mid, p0, p1))

    if any(len(b) == 0 for b in buckets.values()):
        return None

    fitted_lines: Dict[str, Tuple[float, float, float, float]] = {}
    for side, seg_list in buckets.items():
        # Sort by segment length descending to pick the primary collinear boundary
        seg_list.sort(key=lambda s: s[0], reverse=True)
        best_len, best_ang, best_mid, bp0, bp1 = seg_list[0]
        base_dir = (bp1 - bp0) / max(best_len, 1e-6)
        base_norm = np.array([-base_dir[1], base_dir[0]], dtype=np.float32)

        # Collect inlier points from collinear segments on the same side (RANSAC consensus)
        sampled_pts = []
        for s_len, s_ang, _, sp0, sp1 in seg_list:
            ang_diff = abs((math.degrees(s_ang - best_ang) + 180.0) % 360.0 - 180.0)
            if ang_diff > 180.0:
                ang_diff = 360.0 - ang_diff
            dist_p0 = abs(float(np.dot(sp0 - bp0, base_norm)))
            dist_p1 = abs(float(np.dot(sp1 - bp0, base_norm)))
            if (ang_diff <= 8.0 or abs(ang_diff - 180.0) <= 8.0) and max(dist_p0, dist_p1) <= 8.5:
                n_samples = max(2, int(s_len // 5))
                for t in np.linspace(0.0, 1.0, n_samples):
                    sampled_pts.append(sp0 * (1.0 - t) + sp1 * t)

        pts_array = np.array(sampled_pts, dtype=np.float32)
        if len(pts_array) >= 2:
            line_params = cv2.fitLine(pts_array, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
            fitted_lines[side] = (
                float(line_params[0]),
                float(line_params[1]),
                float(line_params[2]),
                float(line_params[3]),
            )
        else:
            fitted_lines[side] = (
                float(base_dir[0]),
                float(base_dir[1]),
                float(bp0[0]),
                bp0[1],
            )

    tl = _intersect_lines(fitted_lines["top"], fitted_lines["left"])
    tr = _intersect_lines(fitted_lines["top"], fitted_lines["right"])
    br = _intersect_lines(fitted_lines["bottom"], fitted_lines["right"])
    bl = _intersect_lines(fitted_lines["bottom"], fitted_lines["left"])

    if any(pt is None for pt in (tl, tr, br, bl)):
        return None

    quad = np.array([tl, tr, br, bl], dtype=np.float32)
    # Sanity check: intersections must lie within reasonable image margin
    margin_lim = 0.30 * max(w, h)
    if (
        np.any(quad[:, 0] < -margin_lim)
        or np.any(quad[:, 0] > w + margin_lim)
        or np.any(quad[:, 1] < -margin_lim)
        or np.any(quad[:, 1] > h + margin_lim)
    ):
        return None

    ordered = order_quad_points(quad)
    if not cv2.isContourConvex(ordered.reshape(-1, 1, 2)):
        return None

    return ordered


def _is_quad_already_orthogonal_full_frame(
    ordered_quad: np.ndarray,
    img_shape: Tuple[int, int]
) -> bool:
    """
    Checks whether a detected 4-point quadrilateral already occupies the frame
    in an upright, orthogonal orientation (no significant rotation or trapezoidal skew),
    including external bench captures with a uniform dark perimeter border.
    """
    h, w = img_shape[:2]
    tl, tr, br, bl = ordered_quad

    margin_thresh = max(48.0, float(max(w, h)) * 0.10)
    corners_near_frame = (
        -4.0 <= tl[0] <= margin_thresh
        and -4.0 <= tl[1] <= margin_thresh
        and -4.0 <= (w - tr[0]) <= margin_thresh
        and -4.0 <= tr[1] <= margin_thresh
        and -4.0 <= (w - br[0]) <= margin_thresh
        and -4.0 <= (h - br[1]) <= margin_thresh
        and -4.0 <= bl[0] <= margin_thresh
        and -4.0 <= (h - bl[1]) <= margin_thresh
    )
    if not corners_near_frame:
        return False

    # Check edge angles for rotation
    top_angle = abs(math.degrees(math.atan2(float(tr[1] - tl[1]), float(tr[0] - tl[0]))))
    bot_angle = abs(math.degrees(math.atan2(float(br[1] - bl[1]), float(br[0] - bl[0]))))
    left_angle = abs(math.degrees(math.atan2(float(bl[1] - tl[1]), float(bl[0] - tl[0]))) - 90.0)
    right_angle = abs(math.degrees(math.atan2(float(br[1] - tr[1]), float(br[0] - tr[0]))) - 90.0)

    if max(top_angle, bot_angle, left_angle, right_angle) > 1.0:
        return False

    # Check trapezoidal length symmetry
    w_top = float(np.linalg.norm(tr - tl))
    w_bot = float(np.linalg.norm(br - bl))
    h_left = float(np.linalg.norm(bl - tl))
    h_right = float(np.linalg.norm(br - tr))

    if abs(w_top - w_bot) > max(8.0, 0.018 * w) or abs(h_left - h_right) > max(8.0, 0.018 * h):
        return False

    return True


def detect_panel_quadrilateral(gray_img: np.ndarray) -> Optional[np.ndarray]:
    """
    Robustly detects the 4 outer corners [TL, TR, BR, BL] of the PV module using:
    1. Local contrast normalization (CLAHE) + bilateral/Gaussian smoothing.
    2. Multi-stage segmentation:
       - Substrate-aware foreground extraction (handles dark/dead peripheral cells
         and anodized module frames against dark test-bench backgrounds).
       - Adaptive Canny edge + CLAHE Otsu active matrix segmentation with
         morphological bridging and reflection/bench-noise suppression.
       - Multi-Otsu active luminescent matrix isolation for external camera captures.
    3. Convex Hull + 4-side collinear line fitting & intersection to reconstruct
       missing corners caused by dead corner cells or perspective distortion.
    """
    h, w = gray_img.shape[:2]
    img_area = float(w * h)

    clahe_img = apply_clahe_normalization(gray_img, clip_limit=2.5, tile_grid_size=(8, 8))
    blurred_raw = cv2.GaussianBlur(gray_img, (5, 5), 0)
    blurred_clahe = cv2.GaussianBlur(clahe_img, (5, 5), 0)

    # Estimate test-bench background from outermost 2px perimeter
    top_b = blurred_raw[:2, :].ravel()
    bot_b = blurred_raw[-2:, :].ravel()
    left_b = blurred_raw[:, :2].ravel()
    right_b = blurred_raw[:, -2:].ravel()
    border_pixels = np.concatenate([top_b, bot_b, left_b, right_b])
    bg_p15 = float(np.percentile(border_pixels, 15))
    bg_median = float(np.median(border_pixels))

    k_close_size = max(15, int(min(w, h) * 0.045))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (k_close_size, k_close_size))
    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    candidate_hulls: List[np.ndarray] = []

    # Stage A: Substrate + frame segmentation when module sits on a darker test bench
    # Captures the entire panel board including dark/dead border cells (intensity ~15-35)
    if bg_p15 < 14.0:
        sub_thresh_val = max(bg_p15 + 6.0, min(bg_median + 5.0, 14.0))
        _, sub_mask = cv2.threshold(blurred_raw, int(sub_thresh_val), 255, cv2.THRESH_BINARY)
        sub_opened = cv2.morphologyEx(sub_mask, cv2.MORPH_OPEN, kernel_open)
        sub_closed = cv2.morphologyEx(sub_opened, cv2.MORPH_CLOSE, kernel_close)
        cnts_sub, _ = cv2.findContours(sub_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts_sub:
            largest_sub = max(cnts_sub, key=cv2.contourArea)
            if cv2.contourArea(largest_sub) > 0.15 * img_area:
                candidate_hulls.append(cv2.convexHull(largest_sub))

    # Stage B: CLAHE + Adaptive Otsu + Adaptive Canny Edges
    _, otsu_clahe = cv2.threshold(blurred_clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    med_val = float(np.median(blurred_clahe))
    canny_low = int(max(15.0, 0.45 * med_val))
    canny_high = int(min(240.0, max(60.0, 1.35 * med_val)))
    edges = cv2.Canny(blurred_clahe, canny_low, canny_high)

    # Combine CLAHE binary mask with internal/boundary Canny edges, suppress bench noise
    cleaned_mask = cv2.morphologyEx(otsu_clahe, cv2.MORPH_OPEN, kernel_open)
    bridged_mask = cv2.morphologyEx(
        cv2.bitwise_or(cleaned_mask, edges),
        cv2.MORPH_CLOSE,
        kernel_close
    )

    cnts_clahe, _ = cv2.findContours(bridged_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts_clahe:
        # Filter out small background bench noise blobs (< 0.4% of frame area)
        valid_cnts = [c for c in cnts_clahe if cv2.contourArea(c) > 0.004 * img_area]
        if valid_cnts:
            largest_clahe = max(valid_cnts, key=cv2.contourArea)
            if cv2.contourArea(largest_clahe) > 0.12 * img_area:
                candidate_hulls.append(cv2.convexHull(largest_clahe))

    # Stage C: Multi-Otsu active luminescent matrix isolation for external camera captures
    # Separates illuminated photovoltaic cells from dark/gray test-bench surroundings
    otsu_val, otsu_raw = cv2.threshold(blurred_raw, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg_pixels = blurred_raw[blurred_raw > max(12.0, float(otsu_val) * 0.55)]
    if fg_pixels.size > 100:
        multi_otsu_val, _ = cv2.threshold(fg_pixels, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        eff_thresh = int(max(otsu_val, min(multi_otsu_val * 0.85, np.percentile(blurred_raw, 72))))
    else:
        eff_thresh = int(otsu_val)

    _, active_otsu = cv2.threshold(blurred_raw, eff_thresh, 255, cv2.THRESH_BINARY)
    active_otsu = cv2.morphologyEx(active_otsu, cv2.MORPH_OPEN, kernel_open)
    active_otsu = cv2.morphologyEx(active_otsu, cv2.MORPH_CLOSE, kernel_close)
    cnts_otsu, _ = cv2.findContours(active_otsu, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts_otsu:
        valid_otsu = [c for c in cnts_otsu if cv2.contourArea(c) > 0.08 * img_area]
        if valid_otsu:
            largest_otsu = max(valid_otsu, key=cv2.contourArea)
            candidate_hulls.append(cv2.convexHull(largest_otsu))

    if not candidate_hulls:
        return None

    # Score candidate quads: prefer clean in-bounds rectangular quads over out-of-bounds skewed hulls
    best_quad: Optional[np.ndarray] = None
    best_score = -1.0

    for hull in candidate_hulls:
        quad = _fit_quad_from_hull_lines(hull, (h, w))
        if quad is None:
            rect = cv2.minAreaRect(hull)
            quad = order_quad_points(cv2.boxPoints(rect).astype(np.float32))

        q_area = float(cv2.contourArea(quad.reshape(-1, 1, 2)))
        if q_area <= 0.12 * img_area:
            continue

        # Penalize vertices that extrapolate outside the physical image canvas
        oob_x = np.maximum(0.0, -quad[:, 0]) + np.maximum(0.0, quad[:, 0] - (w - 1))
        oob_y = np.maximum(0.0, -quad[:, 1]) + np.maximum(0.0, quad[:, 1] - (h - 1))
        max_oob = float(np.max(oob_x + oob_y))
        oob_factor = 1.0 if max_oob <= 4.0 else max(0.35, 1.0 - (max_oob / float(max(w, h))) * 6.0)

        tl, tr, br, bl = quad
        w_top = float(np.linalg.norm(tr - tl))
        w_bot = float(np.linalg.norm(br - bl))
        h_left = float(np.linalg.norm(bl - tl))
        h_right = float(np.linalg.norm(br - tr))
        sym_err = (
            abs(w_top - w_bot) / max(w_top, w_bot, 1.0)
            + abs(h_left - h_right) / max(h_left, h_right, 1.0)
        )
        sym_factor = max(0.5, 1.0 - sym_err * 2.0)

        score = q_area * oob_factor * sym_factor
        if score > best_score:
            best_score = score
            best_quad = quad

    return best_quad


def _normalize_low_gain_capture(gray_img: np.ndarray) -> np.ndarray:
    """
    Applies 1% to 99% percentile Min-Max contrast/gain stretching on underexposed
    external EL camera captures so that low global illumination is not mistaken
    for an inactive/dead silicon wafer.
    """
    p1 = float(np.percentile(gray_img, 1))
    p99 = float(np.percentile(gray_img, 99))
    p85 = float(np.percentile(gray_img, 85))

    # Only stretch if the capture has valid dynamic range but is globally dim (underexposed)
    if p99 < 145.0 and (p99 - p1) >= 18.0 and (p85 - p1) >= 8.0:
        clipped = np.clip(gray_img.astype(np.float32), p1, p99)
        stretched = 12.0 + ((clipped - p1) / max(p99 - p1, 1.0)) * 203.0
        return np.clip(stretched, 0, 255).astype(np.uint8)

    return gray_img


def normalize_perspective(gray_img: np.ndarray) -> np.ndarray:
    """
    Detects the outer boundary of the photovoltaic module using CLAHE contrast
    normalization, Otsu/multi-Otsu active matrix isolation, Canny edge / Convex Hull
    4-line intersection, and performs homography rectification via perspective transform
    if the module is rotated or trapezoidally distorted.
    Preserves native image orientation (landscape vs. portrait) and avoids warping
    captures that are already orthogonal.
    """
    if gray_img is None or gray_img.size == 0:
        raise ValueError("Input image to normalize_perspective is empty.")

    if len(gray_img.shape) == 3:
        gray_img = cv2.cvtColor(gray_img, cv2.COLOR_BGR2GRAY)

    gray_img = _normalize_low_gain_capture(gray_img)

    h, w = gray_img.shape[:2]
    # Isolated single-cell crops (e.g., 300x300 ELPV cells) are already ortho-cropped
    if max(h, w) <= 360 and (0.82 <= (float(w) / float(max(1, h))) <= 1.22):
        return gray_img

    ordered = detect_panel_quadrilateral(gray_img)
    if ordered is None:
        return gray_img

    # Preserve original raster if already orthogonal (including upright bench captures)
    if _is_quad_already_orthogonal_full_frame(ordered, (h, w)):
        return gray_img

    tl, tr, br, bl = ordered

    width_a = float(np.linalg.norm(br - bl))
    width_b = float(np.linalg.norm(tr - tl))
    max_w = int(round(max(width_a, width_b)))

    height_a = float(np.linalg.norm(tr - br))
    height_b = float(np.linalg.norm(tl - bl))
    max_h = int(round(max(height_a, height_b)))

    # Preserve native landscape/portrait orientation: never rotate a clearly horizontal
    # capture into vertical (or vice-versa) during perspective rectification
    if (w > h * 1.15 and max_h > max_w * 1.15) or (h > w * 1.15 and max_w > max_h * 1.15):
        ordered = np.roll(ordered, -1, axis=0)
        tl, tr, br, bl = ordered
        width_a = float(np.linalg.norm(br - bl))
        width_b = float(np.linalg.norm(tr - tl))
        max_w = int(round(max(width_a, width_b)))
        height_a = float(np.linalg.norm(tr - br))
        height_b = float(np.linalg.norm(tl - bl))
        max_h = int(round(max(height_a, height_b)))

    if max_w > 100 and max_h > 100:
        dst = np.array([
            [0, 0],
            [max_w - 1, 0],
            [max_w - 1, max_h - 1],
            [0, max_h - 1]
        ], dtype="float32")

        M = cv2.getPerspectiveTransform(ordered, dst)
        rectified = cv2.warpPerspective(
            gray_img,
            M,
            (max_w, max_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=int(np.min(gray_img))
        )
        return rectified

    return gray_img


# -----------------------------------------------------------------------------
# 2. Adaptive Projection-Profile Grid Segmentation & Geometric Fallback
# -----------------------------------------------------------------------------
def _geometric_grid_fallback(
    active_h: int,
    active_w: int,
    y_start: int,
    y_end: int,
    x_start: int,
    x_end: int
) -> Tuple[int, int, List[int], List[int]]:
    """
    Deterministic geometric fallback based on classical photovoltaic module
    aspect ratios when extreme noise or severe corruption prevents automatic
    projection profile peak resolution.
    """
    aspect_ratio = float(active_w) / float(max(1, active_h))

    if aspect_ratio >= 1.0:
        # Landscape orientation
        if aspect_ratio >= 2.35:
            rows, cols = 6, 20  # 120 half-cut landscape
        elif aspect_ratio >= 1.82:
            rows, cols = 6, 12  # 72 full-cell commercial
        else:
            rows, cols = 6, 10  # 60 full-cell standard
    else:
        # Portrait orientation
        inv_ar = 1.0 / max(aspect_ratio, 1e-6)
        if inv_ar >= 2.35:
            rows, cols = 20, 6
        elif inv_ar >= 1.82:
            rows, cols = 12, 6
        else:
            rows, cols = 10, 6

    rows = max(1, min(rows, max(1, active_h)))
    cols = max(1, min(cols, max(1, active_w)))

    logger.warning(
        "Applying geometric aspect-ratio fallback for grid segmentation "
        "(active_w=%d, active_h=%d, AR=%.2f -> fallback=%dx%d).",
        active_w, active_h, aspect_ratio, rows, cols
    )

    y_bounds = [int(round(y)) for y in np.linspace(y_start, y_end + 1, rows + 1)]
    x_bounds = [int(round(x)) for x in np.linspace(x_start, x_end + 1, cols + 1)]
    return rows, cols, y_bounds, x_bounds


def _normalize_interior_profile(
    prof: np.ndarray,
    margin: int,
    robust_hi_pct: Optional[float] = None,
) -> np.ndarray:
    """
    Normalizes a 1D profile using only the interior [margin : L - margin] so dark outer
    aluminum frames cannot suppress interior inter-cell valleys. When robust_hi_pct is None,
    uses the exact interior max (preserving sharp unclipped peak apexes for find_peaks).
    """
    length = len(prof)
    if length == 0:
        return np.zeros(0, dtype=np.float32)
    if length > 2 * margin + 4:
        interior = prof[margin:length - margin]
    else:
        interior = prof
    lo = float(np.min(interior))
    hi = float(np.percentile(interior, robust_hi_pct)) if robust_hi_pct is not None else float(np.max(interior))
    span = hi - lo
    if span < 1e-4:
        lo = float(np.min(prof))
        hi = float(np.max(prof))
        span = hi - lo
    if span < 1e-4:
        return np.zeros(length, dtype=np.float32)
    return np.clip((prof - lo) / (span + 1e-6), 0.0, 1.0).astype(np.float32)


def _prune_subharmonic_dividers(
    divs: List[int],
    spans: List[Tuple[int, int]],
    length: int,
    norm_vp80: np.ndarray,
    p80_prof: Optional[np.ndarray] = None,
    p50_prof: Optional[np.ndarray] = None,
    is_wide_axis: bool = True,
) -> Tuple[List[int], List[Tuple[int, int]]]:
    """
    Removes spurious sub-pitch dividers caused by strong internal Multi-Busbar (MBB)
    lines (~0.5x pitch from a true inter-cell gap or module edge) while preserving
    genuine periodic inter-cell dividers.
    """
    if len(divs) < 3:
        return divs, spans

    cur_divs = list(divs)
    cur_spans = list(spans)

    # 0. Alternating-lattice MBB center-busbar rejection:
    # When every cell has a prominent centered busbar, peaks alternate:
    # [busbar_0, gap_1, busbar_1, gap_2, ..., busbar_{k-1}] (odd count >= 7, all ~0.5x pitch).
    # True inter-cell gaps (odd indices) are systematically darker in both P50 and P80 than
    # internal busbars (even indices).
    if (
        not is_wide_axis
        and len(cur_divs) >= 7
        and len(cur_divs) % 2 == 1
        and p80_prof is not None
        and p50_prof is not None
    ):
        even_divs = cur_divs[0::2]
        odd_divs = cur_divs[1::2]
        odd_pts = [0] + odd_divs + [length]
        odd_diffs = np.diff(odd_pts).astype(np.float32)
        odd_cv = float(np.std(odd_diffs) / (np.mean(odd_diffs) + 1e-6))
        even_p80_m = float(np.mean([p80_prof[d] for d in even_divs]))
        odd_p80_m = float(np.mean([p80_prof[d] for d in odd_divs]))
        even_p50_m = float(np.mean([p50_prof[d] for d in even_divs]))
        odd_p50_m = float(np.mean([p50_prof[d] for d in odd_divs]))
        if (
            odd_cv < 0.12
            and (even_p80_m - odd_p80_m) >= 8.0
            and (even_p50_m - odd_p50_m) >= 10.0
        ):
            cur_divs = odd_divs
            cur_spans = cur_spans[1::2]

    for _ in range(4):
        if len(cur_divs) < 3:
            break
        pts = [0] + cur_divs + [length]
        diffs = np.diff(pts).astype(np.float32)
        p75 = float(np.percentile(diffs, 75))
        upper_diffs = diffs[diffs >= 0.72 * p75]
        dominant_pitch = float(np.median(upper_diffs)) if upper_diffs.size > 0 else float(np.median(diffs))
        if dominant_pitch < 10.0:
            break

        removed_any = False

        # 1. Spurious leading busbar peak (~0.5x pitch from start edge while next peak is ~1.0x pitch)
        if len(cur_divs) >= 2:
            first_step = float(cur_divs[0])
            combined_lead = float(cur_divs[1])
            if (
                first_step < 0.65 * dominant_pitch
                and abs(combined_lead - dominant_pitch) <= 0.25 * dominant_pitch
                and norm_vp80[cur_divs[0]] <= norm_vp80[cur_divs[1]] * 1.15
            ):
                cur_divs.pop(0)
                cur_spans.pop(0)
                removed_any = True

        # 2. Spurious trailing busbar peak (~0.5x pitch from end edge while prev peak is ~1.0x pitch)
        if len(cur_divs) >= 2:
            last_step = float(length - cur_divs[-1])
            combined_tail = float(length - cur_divs[-2])
            if (
                last_step < 0.65 * dominant_pitch
                and abs(combined_tail - dominant_pitch) <= 0.25 * dominant_pitch
                and norm_vp80[cur_divs[-1]] <= norm_vp80[cur_divs[-2]] * 1.15
            ):
                cur_divs.pop()
                cur_spans.pop()
                removed_any = True

        # 3. Interior sub-pitch peaks where (step_left + step_right) ≈ dominant_pitch
        idx = 0
        while idx < len(cur_divs) and len(cur_divs) >= 3:
            prev_p = 0 if idx == 0 else cur_divs[idx - 1]
            next_p = length if idx == len(cur_divs) - 1 else cur_divs[idx + 1]
            step_l = float(cur_divs[idx] - prev_p)
            step_r = float(next_p - cur_divs[idx])
            if (
                min(step_l, step_r) < 0.65 * dominant_pitch
                and abs((step_l + step_r) - dominant_pitch) <= 0.28 * dominant_pitch
            ):
                cur_divs.pop(idx)
                cur_spans.pop(idx)
                removed_any = True
                continue
            idx += 1

        if not removed_any:
            break

    return cur_divs, cur_spans


def _detect_1d_dividers(
    active_sub: np.ndarray,
    axis: int,
    min_cells: int = 4,
    max_cells: int = 26
) -> Tuple[List[int], List[Tuple[int, int]]]:
    """
    Detects cell dividers along a given axis (axis=1 for rows along Y, axis=0 for cols along X)
    using a hybrid of:
    - High-percentile & mean intensity projection valleys (resistant to dead cells),
    - Border-free interior normalization (resistant to dark aluminum frames & wide central gaps),
    - Directional Sobel edge energy,
    - Continuous dark-trough coalescing (prevents splitting wide Half-Cut central junction
      gaps into double Sobel peaks),
    - Sub-harmonic MBB busbar pruning, and
    - Harmonic pitch interpolation (recovers missing dividers between adjacent dead/low-contrast cells).

    Returns:
      (dividers, gap_spans) where dividers are relative coordinates in [0, L]
      and gap_spans are (gap_start, gap_end) intervals for each divider.
    """
    length = active_sub.shape[0] if axis == 1 else active_sub.shape[1]
    if length < 32:
        return [], []

    # 1. Projection profiles along perpendicular axis
    mean_prof = np.mean(active_sub, axis=axis).astype(np.float32)
    p50_prof = np.percentile(active_sub, 50, axis=axis).astype(np.float32)
    p80_prof = np.percentile(active_sub, 80, axis=axis).astype(np.float32)
    # Blending p80 with mean ensures inter-cell gaps stay dark while rows/cols
    # containing several dead cells remain bright in the profile
    intensity_prof = 0.50 * mean_prof + 0.50 * p80_prof

    is_wide_axis = (axis == 0 and active_sub.shape[1] >= active_sub.shape[0]) or (
        axis == 1 and active_sub.shape[0] > active_sub.shape[1]
    )
    # Resolution-adaptive smoothing: preserves narrow 1-2px gaps on tightly packed long axes
    # (e.g. 20-24 half-cut rows in ~400px) and very narrow short axes (< 260px), while keeping
    # smooth gap centering (sigma >= 2.0) on standard 400-1700px panels
    if (is_wide_axis and length < 520) or length < 260:
        sigma = max(0.95, min(2.2, length * 0.0028))
    else:
        sigma = max(2.0, length * 0.003)
    if axis == 1:
        sobel = np.abs(cv2.Sobel(active_sub, cv2.CV_32F, 0, 1, ksize=3))
    else:
        sobel = np.abs(cv2.Sobel(active_sub, cv2.CV_32F, 1, 0, ksize=3))

    grad_prof = gaussian_filter1d(np.mean(sobel, axis=axis), sigma=sigma)
    valley_prof = gaussian_filter1d(np.max(intensity_prof) - intensity_prof, sigma=sigma)
    valley_p80 = gaussian_filter1d(np.max(p80_prof) - p80_prof, sigma=sigma)

    margin = int(length * (0.025 if is_wide_axis else 0.035))

    # Check if the interior 1D projection profile has sufficient valley contrast (SNR) above noise
    v80_int = valley_p80[margin:length - margin] if length > 2 * margin + 4 else valley_p80
    vp_int = valley_prof[margin:length - margin] if length > 2 * margin + 4 else valley_prof
    if float(np.ptp(v80_int)) < 8.0 and float(np.ptp(vp_int)) < 8.0:
        return [], []

    norm_g = _normalize_interior_profile(grad_prof, margin, robust_hi_pct=None)
    norm_v = _normalize_interior_profile(valley_prof, margin, robust_hi_pct=None)
    norm_vp80 = _normalize_interior_profile(valley_p80, margin, robust_hi_pct=98.5)

    combined = 0.45 * norm_g + 0.55 * norm_v

    default_max_cells = 28 if is_wide_axis else 17
    min_dist = max(12 if is_wide_axis else 20, int(length // default_max_cells))
    peaks, _ = find_peaks(combined, distance=min_dist, prominence=0.06 if is_wide_axis else 0.08)
    # Require that any valid divider is a genuine dark valley in the interior-normalized P80 profile
    # (rejects thin internal cell fingers and single-cell half-dark grid faults)
    raw_divs = [
        int(p) for p in peaks
        if margin < p < (length - margin) and norm_vp80[p] >= 0.22
    ]

    if not raw_divs:
        return [], []

    # Reject internal cell busbars: true inter-cell gaps exhibit deep P80 valleys
    # (norm_vp80 >= 0.72), whereas shallow internal busbars are significantly weaker.
    strong_divs = [d for d in raw_divs if norm_vp80[d] >= 0.72]
    if len(strong_divs) >= 3:
        s_pts = [0] + strong_divs + [length]
        s_diffs = np.diff(s_pts).astype(np.float32)
        s_cv = float(np.std(s_diffs) / (np.mean(s_diffs) + 1e-6))
        if s_cv < 0.24:
            min_valid_vp80 = 0.62 * float(np.median([norm_vp80[d] for d in strong_divs]))
            raw_divs = [d for d in raw_divs if norm_vp80[d] >= min_valid_vp80]

    # 2. Coalesce double-peaks caused by wide Half-Cut central junction gaps
    # Only merge two adjacent peaks if they are close AND the entire span between them
    # stays strictly dark (well below bright cell body intensity).
    p80_int = p80_prof[margin:length - margin] if length > 2 * margin + 4 else p80_prof
    cell_bright_ref = float(np.percentile(p80_int, 75))
    dark_thresh = min(
        float(np.min(p80_prof) + 0.35 * np.ptp(p80_prof)),
        cell_bright_ref * 0.62,
    )
    max_merge_span = max(24, int(length * 0.045))
    coalesced_divs: List[int] = []
    coalesced_spans: List[Tuple[int, int]] = []

    i = 0
    while i < len(raw_divs):
        d_curr = raw_divs[i]
        # Measure local dark trough span around d_curr
        g_left = d_curr
        while g_left > 0 and p80_prof[g_left - 1] <= dark_thresh:
            g_left -= 1
        g_right = d_curr
        while g_right < length - 1 and p80_prof[g_right + 1] <= dark_thresh:
            g_right += 1

        if i + 1 < len(raw_divs):
            d_next = raw_divs[i + 1]
            span_between = p80_prof[d_curr:d_next + 1]
            # Check if the region between d_curr and d_next is a single narrow dark junction trough
            if (
                (d_next - d_curr) <= max_merge_span
                and len(span_between) > 0
                and float(np.percentile(span_between, 75)) <= dark_thresh * 1.08
            ):
                merged_center = int(round(0.5 * (d_curr + d_next)))
                g_right_next = d_next
                while g_right_next < length - 1 and p80_prof[g_right_next + 1] <= dark_thresh:
                    g_right_next += 1
                coalesced_divs.append(merged_center)
                coalesced_spans.append((min(g_left, d_curr), max(g_right_next, d_next)))
                i += 2
                continue

        coalesced_divs.append(d_curr)
        coalesced_spans.append((g_left, g_right))
        i += 1

    # 2.5 Prune spurious sub-harmonic peaks caused by prominent MBB internal busbars
    coalesced_divs, coalesced_spans = _prune_subharmonic_dividers(
        coalesced_divs,
        coalesced_spans,
        length,
        norm_vp80,
        p80_prof=p80_prof,
        p50_prof=p50_prof,
        is_wide_axis=is_wide_axis,
    )

    # 3. Harmonic Pitch Regularization: interpolate missing dividers if adjacent dead/low-contrast
    # cells suppressed a valley
    if len(coalesced_divs) >= 2:
        pts_all = [0] + coalesced_divs + [length]
        diffs = np.diff(pts_all).astype(np.float32)
        median_pitch = float(np.median(diffs))

        if median_pitch > min_dist:
            refined_divs: List[int] = []
            refined_spans: List[Tuple[int, int]] = []
            prev_pos = 0
            for d_pos, d_span in zip(coalesced_divs, coalesced_spans):
                step = d_pos - prev_pos
                # If a gap is ~2x, ~3x or ~4x the median cell pitch, interpolate the missing divider(s)
                n_missing = int(round(step / median_pitch)) - 1
                if 1 <= n_missing <= 3 and abs(step - (n_missing + 1) * median_pitch) <= 0.30 * median_pitch:
                    for m_idx in range(1, n_missing + 1):
                        interp_d = int(round(prev_pos + m_idx * (step / float(n_missing + 1))))
                        refined_divs.append(interp_d)
                        refined_spans.append((max(0, interp_d - 2), min(length - 1, interp_d + 2)))
                refined_divs.append(d_pos)
                refined_spans.append(d_span)
                prev_pos = d_pos

            # Also check trailing interval from last divider to `length`
            tail_step = length - prev_pos
            n_tail_missing = int(round(tail_step / median_pitch)) - 1
            if 1 <= n_tail_missing <= 3 and abs(tail_step - (n_tail_missing + 1) * median_pitch) <= 0.30 * median_pitch:
                for m_idx in range(1, n_tail_missing + 1):
                    interp_d = int(round(prev_pos + m_idx * (tail_step / float(n_tail_missing + 1))))
                    refined_divs.append(interp_d)
                    refined_spans.append((max(0, interp_d - 2), min(length - 1, interp_d + 2)))

            coalesced_divs = refined_divs
            coalesced_spans = refined_spans

    # 3.5 Post-interpolation alternating-lattice check: catches MBB internal busbars
    # that became a full 2x alternating lattice after harmonic interpolation
    coalesced_divs, coalesced_spans = _prune_subharmonic_dividers(
        coalesced_divs,
        coalesced_spans,
        length,
        norm_vp80,
        p80_prof=p80_prof,
        p50_prof=p50_prof,
        is_wide_axis=is_wide_axis,
    )

    return coalesced_divs, coalesced_spans


def _locate_active_area(rectified_img: np.ndarray) -> Tuple[int, int, int, int]:
    """
    Identifies the active cell matrix bounding region [y_start, y_end, x_start, x_end]
    using high-percentile (P88) + mean intensity projections so that border rows/columns
    with up to 85% dead/dark cells are still accurately included.
    """
    h, w = rectified_img.shape[:2]

    # Blend 88th percentile with mean: immune to up to 85% dead cells in a border row/col
    # while rejecting localized small reflection specks on the outer frame
    proj_y_mean = np.mean(rectified_img, axis=1)
    proj_y_p88 = np.percentile(rectified_img, 88, axis=1)
    prof_y = 0.40 * proj_y_mean + 0.60 * proj_y_p88
    th_y = (np.max(prof_y) + np.min(prof_y)) * 0.35
    act_y = np.where(prof_y > th_y)[0]
    y_start, y_end = (int(act_y[0]), int(act_y[-1])) if len(act_y) else (0, h - 1)

    proj_x_mean = np.mean(rectified_img, axis=0)
    proj_x_p88 = np.percentile(rectified_img, 88, axis=0)
    prof_x = 0.40 * proj_x_mean + 0.60 * proj_x_p88
    th_x = (np.max(prof_x) + np.min(prof_x)) * 0.35
    act_x = np.where(prof_x > th_x)[0]
    x_start, x_end = (int(act_x[0]), int(act_x[-1])) if len(act_x) else (0, w - 1)

    return y_start, y_end, x_start, x_end


def _recover_dark_border_bands(
    bounds: List[int],
    full_length: int
) -> List[int]:
    """
    Checks margin symmetry of the detected grid bounds `[b_0, b_1, ..., b_k]` inside
    `[0, full_length]`. If an entire border row or column of cells is 100% dead/dark,
    one margin (`b_0` or `full_length - b_k`) will be larger than the opposite frame
    margin by an integer multiple of the median cell pitch `T`.
    Prepends or appends the missing dark border row/col bounds automatically.
    """
    if len(bounds) < 3:
        return bounds

    pitches = np.diff(bounds).astype(np.float32)
    median_pitch = float(np.median(pitches))
    if median_pitch < 15.0:
        return bounds

    start_margin = bounds[0]
    end_margin = full_length - bounds[-1]
    updated = list(bounds)

    # Check if start_margin hides 1 or 2 completely dark border rows/cols compared to end_margin
    if start_margin - end_margin >= 0.78 * median_pitch:
        n_extra = int(round((start_margin - end_margin) / median_pitch))
        if 1 <= n_extra <= 2:
            for _ in range(n_extra):
                new_b0 = max(end_margin, int(round(updated[0] - median_pitch)))
                if updated[0] - new_b0 >= 0.70 * median_pitch:
                    updated.insert(0, new_b0)

    # Symmetrically check if end_margin hides 1 or 2 completely dark border rows/cols
    if end_margin - start_margin >= 0.78 * median_pitch:
        n_extra = int(round((end_margin - start_margin) / median_pitch))
        if 1 <= n_extra <= 2:
            for _ in range(n_extra):
                new_end = min(full_length - start_margin, int(round(updated[-1] + median_pitch)))
                if new_end - updated[-1] >= 0.70 * median_pitch:
                    updated.append(new_end)

    return updated


def detect_grid_topology(rectified_img: np.ndarray) -> Tuple[int, int, List[int], List[int]]:
    """
    Computes horizontal and vertical projection profiles to dynamically detect
    rows (R) and columns (C), along with precise pixel divider boundaries.
    Supports both Full-Cell (e.g. 6x10, 6x12) and Half-Cut / Split-Cell (e.g. 12x10, 12x12)
    modules, recovers dark peripheral rows/columns, validates cell count plausibility,
    and falls back to aspect-ratio geometry under extreme noise.
    """
    if rectified_img is None or rectified_img.size == 0:
        raise ValueError("Cannot detect grid topology on an empty image.")

    if len(rectified_img.shape) == 3:
        rectified_img = cv2.cvtColor(rectified_img, cv2.COLOR_BGR2GRAY)

    h, w = rectified_img.shape[:2]

    # 1. Identify active luminescent matrix area (resilient to dark border cells)
    y_start, y_end, x_start, x_end = _locate_active_area(rectified_img)
    active_sub = rectified_img[y_start:y_end + 1, x_start:x_end + 1]
    ah, aw = active_sub.shape[:2]

    img_ar = float(w) / float(max(1, h))
    active_ar = float(aw) / float(max(1, ah))
    is_square_like = (0.82 <= img_ar <= 1.22) or (0.82 <= active_ar <= 1.22)

    if ah < 32 or aw < 32:
        if min(h, w) < 32 and (is_square_like or min(h, w) < 12):
            return 1, 1, [0, h], [0, w]
        return _geometric_grid_fallback(h, w, 0, h - 1, 0, w - 1)

    # 2. Dynamic 1D projection valley & edge detection along Y (rows) and X (cols)
    row_divs, _ = _detect_1d_dividers(active_sub, axis=1, min_cells=4, max_cells=26)
    col_divs, _ = _detect_1d_dividers(active_sub, axis=0, min_cells=4, max_cells=26)

    y_bounds = [y_start] + [y_start + d for d in row_divs] + [y_end + 1]
    x_bounds = [x_start] + [x_start + d for d in col_divs] + [x_end + 1]

    # 3. Recover 100%-dead border rows or columns via frame-margin symmetry
    y_bounds = _recover_dark_border_bands(y_bounds, h)
    x_bounds = _recover_dark_border_bands(x_bounds, w)

    rows = len(y_bounds) - 1
    cols = len(x_bounds) - 1

    # Single-Cell (1x1) EL Image Detection:
    # When an isolated square/near-square cell image (e.g., 300x300 from ELPV/amostra) is uploaded,
    # it lacks a valid commercial multi-cell grid topology. Return 1x1 directly instead of slicing into 6x10.
    multi_cell_families = PLAUSIBLE_CELL_COUNTS - {1}
    if is_square_like and (
        max(h, w) <= 360
        or rows < 4
        or cols < 4
        or (rows * cols) not in multi_cell_families
    ):
        return 1, 1, [0, h], [0, w]

    # 4. Integrity & Plausibility Validation + Geometric Fallback on Severe Noise
    mean_cell_h = float(y_bounds[-1] - y_bounds[0]) / max(1, rows)
    mean_cell_w = float(x_bounds[-1] - x_bounds[0]) / max(1, cols)
    cell_ar = mean_cell_w / max(1.0, mean_cell_h)

    # Trigger geometric fallback if grid resolution failed or produced impossible cell aspect ratio
    if (
        rows < 4
        or cols < 4
        or rows > 26
        or cols > 26
        or cell_ar < 0.25
        or cell_ar > 4.0
    ):
        return _geometric_grid_fallback(ah, aw, y_start, y_end, x_start, x_end)

    total_cells = rows * cols
    if total_cells not in PLAUSIBLE_CELL_COUNTS:
        logger.warning(
            "Grid plausibility warning: detected %dx%d (%d cells), which is outside "
            "standard commercial PV families (60, 72, 120, 144).",
            rows, cols, total_cells
        )

    return rows, cols, y_bounds, x_bounds


def segment_panel_cells(
    rectified_img: np.ndarray,
    y_bounds: Optional[List[int]] = None,
    x_bounds: Optional[List[int]] = None
) -> List[Dict[str, Any]]:
    """
    Dynamically slices the rectified photovoltaic module image into individual cells
    using projection-profile divider bounds (handling wide Half-Cut central busbar gaps
    by trimming excess dark gap margins) and returns spatial traceability metadata:

        {
            "cell_id": int,
            "row": int,
            "col": int,
            "bbox": [x, y, w, h],
            "image": np.ndarray (uint8)
        }
    """
    if rectified_img is None or rectified_img.size == 0:
        raise ValueError("Cannot segment cells from an empty image.")

    if len(rectified_img.shape) == 3:
        rectified_img = cv2.cvtColor(rectified_img, cv2.COLOR_BGR2GRAY)

    if y_bounds is None or x_bounds is None:
        _, _, y_bounds, x_bounds = detect_grid_topology(rectified_img)

    rows = len(y_bounds) - 1
    cols = len(x_bounds) - 1

    # Detect if there is a wide central half-cut gap along Y or X so we can trim
    # the extra dark junction-box strip from adjacent cell crops
    y_trim_top = [0] * rows
    y_trim_bot = [0] * rows
    if rows >= 6 and rows % 2 == 0:
        mid_r = rows // 2
        center_div_y = y_bounds[mid_r]
        cell_h_above = max(1, y_bounds[mid_r] - y_bounds[mid_r - 1])
        cell_h_below = max(1, y_bounds[mid_r + 1] - y_bounds[mid_r])
        min_cell_h = min(cell_h_above, cell_h_below)
        half_band_y = min(25, max(6, int(round(min_cell_h * 0.45))))
        band_y0 = max(0, center_div_y - half_band_y)
        band_y1 = min(rectified_img.shape[0], center_div_y + half_band_y + 1)
        prof_y = np.mean(rectified_img[band_y0:band_y1, x_bounds[0]:x_bounds[-1]], axis=1)
        if prof_y.size > 0:
            dark_th = float(np.min(prof_y) + 0.40 * np.ptp(prof_y))
            dark_idx = np.where(prof_y <= dark_th)[0]
            min_gap_px = 10 if min_cell_h >= 45 else max(4, int(round(min_cell_h * 0.18)))
            if len(dark_idx) >= min_gap_px:
                # Wide central half-cut gap detected along Y
                gap_start_y = band_y0 + int(dark_idx[0])
                gap_end_y = band_y0 + int(dark_idx[-1]) + 1
                trim_above = max(0, center_div_y - gap_start_y)
                trim_below = max(0, gap_end_y - center_div_y)
                y_trim_bot[mid_r - 1] = min(trim_above, int(cell_h_above * 0.25))
                y_trim_top[mid_r] = min(trim_below, int(cell_h_below * 0.25))

    x_trim_left = [0] * cols
    x_trim_right = [0] * cols
    if cols >= 10 and cols % 2 == 0:
        mid_c = cols // 2
        center_div_x = x_bounds[mid_c]
        band_x0 = max(0, center_div_x - 25)
        band_x1 = min(rectified_img.shape[1], center_div_x + 25)
        prof_x = np.mean(rectified_img[y_bounds[0]:y_bounds[-1], band_x0:band_x1], axis=0)
        if prof_x.size > 0:
            dark_th_x = float(np.min(prof_x) + 0.45 * np.ptp(prof_x))
            dark_idx_x = np.where(prof_x <= dark_th_x)[0]
            if len(dark_idx_x) >= 6:
                # Wide central half-cut gap detected along X (e.g. 6x20 or 6x24 landscape)
                half_gap_x = max(0, (int(dark_idx_x[-1] - dark_idx_x[0]) - 2) // 2)
                cell_w_left = x_bounds[mid_c] - x_bounds[mid_c - 1]
                cell_w_right = x_bounds[mid_c + 1] - x_bounds[mid_c]
                x_trim_right[mid_c - 1] = min(half_gap_x, int(cell_w_left * 0.22))
                x_trim_left[mid_c] = min(half_gap_x, int(cell_w_right * 0.22))

    segmented_cells: List[Dict[str, Any]] = []
    for r in range(rows):
        y0 = int(y_bounds[r] + y_trim_top[r])
        y1 = int(y_bounds[r + 1] - y_trim_bot[r])
        if y1 <= y0:
            y0, y1 = int(y_bounds[r]), int(y_bounds[r + 1])

        for c in range(cols):
            x0 = int(x_bounds[c] + x_trim_left[c])
            x1 = int(x_bounds[c + 1] - x_trim_right[c])
            if x1 <= x0:
                x0, x1 = int(x_bounds[c]), int(x_bounds[c + 1])
            cell_id = r * cols + c
            w = int(x1 - x0)
            h = int(y1 - y0)
            cell_crop = np.ascontiguousarray(rectified_img[y0:y1, x0:x1], dtype=np.uint8)

            segmented_cells.append({
                "cell_id": cell_id,
                "row": r,
                "col": c,
                "bbox": [x0, y0, w, h],
                "image": cell_crop,
            })

    return segmented_cells


def preprocess_el_module(image_input: Union[bytes, np.ndarray]) -> Dict[str, Any]:
    """
    End-to-end modular preprocessing pipeline for electroluminescence (EL) PV panels:
    1. Decodes or validates grayscale uint8 raster.
    2. Applies CLAHE local contrast normalization & perspective homography rectification.
    3. Dynamically segments the cell grid (Full-cell or Half-cut) with fallback safety.
    4. Returns rectified raster, topology metadata, and spatially indexed cell crops.
    """
    if isinstance(image_input, (bytes, bytearray)):
        if len(image_input) < 32:
            raise ValueError("Empty or corrupted image byte stream.")
        np_buffer = np.frombuffer(image_input, dtype=np.uint8)
        gray_img = cv2.imdecode(np_buffer, cv2.IMREAD_GRAYSCALE)
        if gray_img is None or gray_img.size == 0:
            raise ValueError("OpenCV failed to decode image byte stream.")
    elif isinstance(image_input, np.ndarray):
        if image_input.size == 0:
            raise ValueError("Empty numpy array provided to preprocess_el_module.")
        gray_img = (
            cv2.cvtColor(image_input, cv2.COLOR_BGR2GRAY)
            if len(image_input.shape) == 3
            else image_input.copy()
        )
        if gray_img.dtype != np.uint8:
            gray_img = np.clip(gray_img, 0, 255).astype(np.uint8)
    else:
        raise TypeError("image_input must be bytes or numpy.ndarray.")

    rectified = normalize_perspective(gray_img)
    rows, cols, y_bounds, x_bounds = detect_grid_topology(rectified)
    cells = segment_panel_cells(rectified, y_bounds=y_bounds, x_bounds=x_bounds)
    total_cells = rows * cols

    mean_cell_h = float(y_bounds[-1] - y_bounds[0]) / max(1, rows)
    mean_cell_w = float(x_bounds[-1] - x_bounds[0]) / max(1, cols)
    cell_aspect = mean_cell_w / max(1.0, mean_cell_h)
    is_half_cut = (
        total_cells >= 108
        or rows >= 12
        or cols >= 20
        or cell_aspect >= 1.45
        or cell_aspect <= 0.68
    )

    return {
        "rectified_image": rectified,
        "rows": rows,
        "cols": cols,
        "total_cells": total_cells,
        "panel_type": "half-cut" if is_half_cut else "full-cell",
        "is_plausible_topology": total_cells in PLAUSIBLE_CELL_COUNTS,
        "x_bounds": x_bounds,
        "y_bounds": y_bounds,
        "cells": cells,
    }


def inspect_cell_region(
    cell_img: np.ndarray,
    module_median_int: float,
    module_std_int: float
) -> Tuple[bool, DefectType, float]:
    """
    Analyzes an in-memory cropped cell for electroluminescence anomalies:
    intensity drops, hot-spots, micro-cracks, delamination, and grid/busbar faults.
    Returns: (is_defective, defect_type, confidence)
    """
    ch, cw = cell_img.shape[:2]
    if ch < 4 or cw < 4:
        return False, DefectType.NONE, 0.95

    # Crop inner active area to avoid divider borders & frame shadows (10% border margin)
    my = max(2, int(ch * 0.10))
    mx = max(2, int(cw * 0.10))
    inner = cell_img[my:ch - my, mx:cw - mx]
    if inner.size == 0:
        inner = cell_img

    cell_mean = float(np.mean(inner))
    cell_std = float(np.std(inner))
    cell_min = float(np.min(inner))
    cell_max = float(np.max(inner))

    # Reference ratio compared to healthy module luminescence
    ref_int = max(module_median_int, 20.0)
    rel_brightness = cell_mean / ref_int

    # 1. DEAD CELL: Complete disconnection or inactive crystal (< 40% of module baseline)
    if rel_brightness < 0.40:
        confidence = float(min(0.99, max(0.88, 1.0 - rel_brightness * 0.7)))
        return True, DefectType.DEAD, round(confidence, 2)

    # 2. HOT-SPOT: Localized current crowding / shunting causing abnormal high luminescence
    if rel_brightness > 1.25 or (cell_max > 235 and (cell_max - cell_mean) > 35):
        confidence = float(min(0.98, max(0.82, 0.75 + (cell_max / 255.0) * 0.2)))
        return True, DefectType.HOT_SPOT, round(confidence, 2)

    # 3. GRID-FAULT / BUSBAR FAULT:
    # Asymmetry where half of the cell (or a distinct quadrant) is deactivated due to busbar interruption
    mid_x = inner.shape[1] // 2
    left_half = inner[:, :mid_x]
    right_half = inner[:, mid_x:]
    mean_left = float(np.mean(left_half)) if left_half.size else cell_mean
    mean_right = float(np.mean(right_half)) if right_half.size else cell_mean
    asymmetry_h = abs(mean_left - mean_right) / (max(mean_left, mean_right) + 1e-5)

    mid_y = inner.shape[0] // 2
    top_half = inner[:mid_y, :]
    bot_half = inner[mid_y:, :]
    mean_top = float(np.mean(top_half)) if top_half.size else cell_mean
    mean_bot = float(np.mean(bot_half)) if bot_half.size else cell_mean
    asymmetry_v = abs(mean_top - mean_bot) / (max(mean_top, mean_bot) + 1e-5)

    if max(asymmetry_h, asymmetry_v) > 0.42:
        confidence = float(min(0.96, max(0.75, 0.70 + max(asymmetry_h, asymmetry_v) * 0.35)))
        return True, DefectType.GRID_FAULT, round(confidence, 2)

    # 4. MICRO-CRACK:
    # High-frequency dark lines traversing the crystalline silicon matrix (both thick and 1-2px hairline cracks)
    laplacian_var = float(cv2.Laplacian(inner, cv2.CV_32F).var())
    crack_thresh = max(5.0, cell_mean - 1.8 * cell_std)
    dark_mask = (inner < crack_thresh).astype(np.uint8) * 255
    kernel_line = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    dark_lines = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, kernel_line)
    crack_pixel_ratio = float(np.count_nonzero(dark_lines)) / float(inner.size)

    # Hairline crack detection via morphological black-hat (preserves 1-2px cracks erased by 3x3 opening)
    bh_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    blackhat = cv2.morphologyEx(inner, cv2.MORPH_BLACKHAT, bh_kernel)
    bh_thresh = max(42.0, cell_mean * 0.32)
    hairline_ratio = float(np.count_nonzero(blackhat > bh_thresh)) / float(inner.size)

    if (
        (laplacian_var > 350.0 and crack_pixel_ratio > 0.015)
        or (crack_pixel_ratio > 0.025 and cell_std > 18.0)
        or (laplacian_var > 280.0 and hairline_ratio > 0.012 and cell_std > 15.0)
    ):
        effective_ratio = max(crack_pixel_ratio, hairline_ratio)
        confidence = float(min(0.97, max(0.68, 0.65 + effective_ratio * 4.0)))
        return True, DefectType.MICRO_CRACK, round(confidence, 2)

    # 5. DELAMINATION / SEVERELY DIMMED CELL:
    # Moisture ingress / encapsulant decay causing hazy contrast drops at edges/corners or strong overall dimming
    corner_size = max(2, int(min(inner.shape) * 0.25))
    c_tl = np.mean(inner[:corner_size, :corner_size])
    c_tr = np.mean(inner[:corner_size, -corner_size:])
    c_bl = np.mean(inner[-corner_size:, :corner_size])
    c_br = np.mean(inner[-corner_size:, -corner_size:])
    min_corner = min(c_tl, c_tr, c_bl, c_br)
    corner_drop = (cell_mean - min_corner) / (cell_mean + 1e-5)

    if (corner_drop > 0.35 and rel_brightness < 0.90) or rel_brightness < 0.68:
        confidence = float(min(0.94, max(0.72, 0.60 + max(corner_drop, 1.0 - rel_brightness) * 0.5)))
        return True, DefectType.DELAMINATION, round(confidence, 2)

    # 6. NOMINAL / HEALTHY CELL
    # Homogeneous luminescence with expected busbar pattern
    confidence = float(min(0.99, max(0.85, 1.0 - abs(rel_brightness - 1.0) * 0.25)))
    return False, DefectType.NONE, round(confidence, 2)


# -----------------------------------------------------------------------------
# YOLOv8-cls Classification Engine (best.pt) & Model Hash Verification
# -----------------------------------------------------------------------------
DEFAULT_YOLO_DEFECT_THRESHOLD = 0.68
_DEFECTIVE_CLASS_LABELS = frozenset({"defeituosa", "defeito", "defect", "defective"})
_YOLO_CLASSIFIER: Optional[YOLO] = None
_YOLO_CLASSIFIER_SIGNATURE: Optional[Tuple[str, int, int]] = None
_YOLO_LOCK = threading.RLock()
_MODEL_SHA256_CACHE: Dict[Tuple[str, int, int, int, int, float], str] = {}


def _file_stat_signature(path: Union[str, Path]) -> Tuple[int, int]:
    """Returns (mtime_ns, size_bytes) for fast on-disk change detection."""
    try:
        st = os.stat(path)
        return (int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return (0, 0)


def get_yolo_defect_threshold(override: Optional[float] = None) -> float:
    """
    Retorna o limiar calibrado da classe 'defeituosa' (padrão 0.68, configurável
    via variável de ambiente YOLO_DEFECT_THRESHOLD ou parâmetro explícito).
    """
    if override is not None:
        try:
            val = float(override)
            if not math.isfinite(val):
                raise ValueError("Non-finite threshold override")
            return float(max(0.05, min(0.99, val)))
        except (TypeError, ValueError):
            logger.warning(
                "Valor inválido para override de YOLO_DEFECT_THRESHOLD=%r; utilizando padrão %.2f.",
                override,
                DEFAULT_YOLO_DEFECT_THRESHOLD,
            )
            return DEFAULT_YOLO_DEFECT_THRESHOLD

    raw_val = os.getenv("YOLO_DEFECT_THRESHOLD")
    if raw_val is None or not str(raw_val).strip():
        return DEFAULT_YOLO_DEFECT_THRESHOLD
    try:
        parsed = float(raw_val)
        if not math.isfinite(parsed):
            raise ValueError("Non-finite threshold env value")
        return float(max(0.05, min(0.99, parsed)))
    except (TypeError, ValueError):
        logger.warning(
            "Valor inválido para YOLO_DEFECT_THRESHOLD=%r; utilizando padrão %.2f.",
            raw_val,
            DEFAULT_YOLO_DEFECT_THRESHOLD,
        )
        return DEFAULT_YOLO_DEFECT_THRESHOLD


YOLO_DEFECT_THRESHOLD = get_yolo_defect_threshold()


def resolve_model_path(weights_path: Optional[str] = None) -> str:
    """
    Localiza o arquivo de pesos 'best.pt' nos diretórios candidatos padrão.
    """
    target_path = weights_path or os.getenv("MODEL_PATH")
    if not target_path or not os.path.exists(target_path):
        candidate_paths = [
            Path(__file__).resolve().parent / "models" / "best.pt",
            Path(__file__).resolve().parent.parent / "models" / "best.pt",
            Path(__file__).resolve().parent.parent / "weights" / "best.pt",
            Path(__file__).resolve().parent.parent / "model" / "best.pt",
            Path("models/best.pt"),
            Path("weights/best.pt"),
            Path("model/best.pt"),
        ]
        for p in candidate_paths:
            if p.is_file():
                target_path = str(p)
                break

    if not target_path or not os.path.exists(target_path):
        raise FileNotFoundError(
            "Arquivo de pesos 'best.pt' não encontrado nos caminhos padrão."
        )
    return target_path


def get_model_sha256(weights_path: Optional[str] = None) -> str:
    """
    Calcula e mantém em cache o hash SHA-256 combinado do arquivo de pesos 'best.pt',
    da revisão do motor de visão computacional ('cv_engine.py') e dos parâmetros de
    calibração (threshold/letterbox/consistência espacial) para invalidação automática
    de cache distribuído no Redis. Recalcula automaticamente quando 'best.pt' ou
    'cv_engine.py' são modificados em disco (mtime_ns / tamanho).
    """
    threshold = round(get_yolo_defect_threshold(), 4)

    try:
        path = resolve_model_path(weights_path)
        model_mtime_ns, model_size = _file_stat_signature(path)
        engine_path = Path(__file__).resolve()
        engine_mtime_ns, engine_size = _file_stat_signature(engine_path)
        cache_key = (path, model_mtime_ns, model_size, engine_mtime_ns, engine_size, threshold)
        if weights_path is None and cache_key in _MODEL_SHA256_CACHE:
            return _MODEL_SHA256_CACHE[cache_key]

        sha = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                sha.update(chunk)
        # Inclui o código do pipeline CV e parâmetros ativos de calibração para invalidar
        # automaticamente caches Redis antigos quando pesos ou calibração mudarem.
        try:
            sha.update(engine_path.read_bytes())
        except Exception:
            pass
        sha.update(
            f"|threshold={threshold:.4f}|letterbox=224|spatial=v2".encode("utf-8")
        )
        digest = sha.hexdigest()
        if weights_path is None:
            _MODEL_SHA256_CACHE.clear()
            _MODEL_SHA256_CACHE[cache_key] = digest
        return digest
    except Exception as exc:
        logger.warning(f"Não foi possível calcular SHA-256 do modelo: {exc}")
        return "heuristic-fallback"


def get_yolo_classifier(weights_path: Optional[str] = None) -> YOLO:
    """
    Carrega e mantém em cache o modelo YOLOv8-cls (best.pt) de forma thread-safe.
    Detecta automaticamente atualizações do arquivo de pesos em disco (hot-reload)
    via assinatura (caminho, mtime_ns, tamanho).
    """
    global _YOLO_CLASSIFIER, _YOLO_CLASSIFIER_SIGNATURE
    target_path = resolve_model_path(weights_path)
    mtime_ns, file_size = _file_stat_signature(target_path)
    sig = (str(Path(target_path).resolve()), mtime_ns, file_size)

    if _YOLO_CLASSIFIER is not None and weights_path is None and _YOLO_CLASSIFIER_SIGNATURE == sig:
        return _YOLO_CLASSIFIER

    with _YOLO_LOCK:
        target_path = resolve_model_path(weights_path)
        mtime_ns, file_size = _file_stat_signature(target_path)
        sig = (str(Path(target_path).resolve()), mtime_ns, file_size)
        if _YOLO_CLASSIFIER is not None and weights_path is None and _YOLO_CLASSIFIER_SIGNATURE == sig:
            return _YOLO_CLASSIFIER
        if _YOLO_CLASSIFIER is not None and _YOLO_CLASSIFIER_SIGNATURE != sig:
            logger.info(f"Atualização do modelo YOLOv8-cls detectada em disco; recarregando pesos de: {target_path}")
        else:
            logger.info(f"Carregando modelo YOLOv8-cls a partir de: {target_path}")
        _YOLO_CLASSIFIER = YOLO(target_path)
        _YOLO_CLASSIFIER_SIGNATURE = sig
        return _YOLO_CLASSIFIER


def _trim_cell_gap_margins(cell_crop: np.ndarray, trim_ratio: float = 0.05) -> np.ndarray:
    """
    Remove a margem periférica correspondente às frestas inter-células (cell gaps)
    e sombras de moldura (~4 a 5 pixels), garantindo que apenas a área útil
    do wafer de silício seja enviada ao classificador YOLOv8-cls.
    """
    h, w = cell_crop.shape[:2]
    if h < 16 or w < 16:
        return cell_crop
    ty = 4 if h <= 100 else max(4, min(6, int(round(h * trim_ratio))))
    tx = 4 if w <= 100 else max(4, min(6, int(round(w * trim_ratio))))
    if (h - 2 * ty) < 8 or (w - 2 * tx) < 8:
        return cell_crop
    return np.ascontiguousarray(cell_crop[ty:h - ty, tx:w - tx])


def _extract_border_median_value(img: np.ndarray) -> Union[int, List[int]]:
    """Computa a mediana das bordas para padding constante sem artefatos abruptos."""
    top = img[0, :]
    bottom = img[-1, :]
    left = img[:, 0]
    right = img[:, -1]
    if img.ndim == 2:
        border = np.concatenate([top, bottom, left, right])
        return int(round(float(np.median(border))))
    border = np.concatenate([top, bottom, left, right], axis=0)
    return [int(round(float(v))) for v in np.median(border, axis=0)]


def letterbox_square_pad(
    cell_crop: np.ndarray,
    target_size: int = 224,
    border_mode: int = cv2.BORDER_CONSTANT
) -> np.ndarray:
    """
    Redimensiona um recorte de célula mantendo a razão de aspecto original (escala
    isotrópica s = target_size / max(h, w)) e aplica padding simétrico até
    target_size x target_size x 3 (uint8) sem distorção geométrica (stretch),
    preservando ângulos de microfissuras em meias-células Half-Cut (6x24 e 12x10).
    """
    if cell_crop is None or cell_crop.size == 0:
        raise ValueError("Cannot apply letterbox_square_pad to an empty cell crop.")
    if target_size <= 0:
        raise ValueError("target_size must be a positive integer.")
    if border_mode not in (cv2.BORDER_CONSTANT, cv2.BORDER_REFLECT_101, cv2.BORDER_REPLICATE):
        raise ValueError(f"Unsupported border_mode: {border_mode}")

    img = cell_crop
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    elif img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Unsupported image shape for letterbox_square_pad: {img.shape}")

    h, w = img.shape[:2]
    scale = float(target_size) / float(max(h, w))
    new_w = max(1, min(target_size, int(round(w * scale))))
    new_h = max(1, min(target_size, int(round(h * scale))))

    if new_w != w or new_h != h:
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        resized = cv2.resize(img, (new_w, new_h), interpolation=interp)
    else:
        resized = img.copy()

    pad_h = target_size - new_h
    pad_w = target_size - new_w
    rem_top = pad_h // 2
    rem_bottom = pad_h - rem_top
    rem_left = pad_w // 2
    rem_right = pad_w - rem_left

    if rem_top == 0 and rem_bottom == 0 and rem_left == 0 and rem_right == 0:
        return np.ascontiguousarray(resized, dtype=np.uint8)

    if border_mode == cv2.BORDER_CONSTANT:
        fill_val = _extract_border_median_value(resized)
        padded = cv2.copyMakeBorder(
            resized,
            rem_top,
            rem_bottom,
            rem_left,
            rem_right,
            borderType=cv2.BORDER_CONSTANT,
            value=fill_val,
        )
        return np.ascontiguousarray(padded, dtype=np.uint8)

    # cv2.BORDER_REFLECT_101 exige padding < dimensão atual e dimensão > 1.
    # Aplicamos em passos iterativos para suportar razões de aspecto extremas.
    padded = resized
    while rem_top > 0 or rem_bottom > 0 or rem_left > 0 or rem_right > 0:
        curr_h, curr_w = padded.shape[:2]
        if border_mode == cv2.BORDER_REFLECT_101 and curr_h > 1 and curr_w > 1:
            step_t = min(rem_top, curr_h - 1)
            step_b = min(rem_bottom, curr_h - 1)
            step_l = min(rem_left, curr_w - 1)
            step_r = min(rem_right, curr_w - 1)
            padded = cv2.copyMakeBorder(
                padded,
                step_t,
                step_b,
                step_l,
                step_r,
                borderType=cv2.BORDER_REFLECT_101,
            )
        else:
            step_t, step_b, step_l, step_r = rem_top, rem_bottom, rem_left, rem_right
            padded = cv2.copyMakeBorder(
                padded,
                step_t,
                step_b,
                step_l,
                step_r,
                borderType=cv2.BORDER_REPLICATE,
            )
        rem_top -= step_t
        rem_bottom -= step_b
        rem_left -= step_l
        rem_right -= step_r

    return np.ascontiguousarray(padded, dtype=np.uint8)


def _format_cell_crop_bgr(
    cell_crop: np.ndarray,
    trim_border: bool = True,
    apply_letterbox: bool = True,
    target_size: int = 224
) -> np.ndarray:
    """
    Garante que o crop da célula tenha as margens de fresta aparadas, possua 3 canais (BGR),
    tipo uint8 e opcionalmente padronização isotrópica 224x224 via letterbox_square_pad.
    """
    if trim_border:
        cell_crop = _trim_cell_gap_margins(cell_crop)
    if cell_crop.dtype != np.uint8:
        cell_crop = np.clip(cell_crop, 0, 255).astype(np.uint8)
    if len(cell_crop.shape) == 2:
        bgr = cv2.cvtColor(cell_crop, cv2.COLOR_GRAY2BGR)
    elif cell_crop.shape[2] == 4:
        bgr = cv2.cvtColor(cell_crop, cv2.COLOR_BGRA2BGR)
    else:
        bgr = cell_crop

    if apply_letterbox:
        bgr = letterbox_square_pad(bgr, target_size=target_size)
    return np.ascontiguousarray(bgr, dtype=np.uint8)


def _extract_defect_probability(res: Any) -> float:
    """
    Extrai explicitamente probs.data[def_idx] correspondente à classe 'defeituosa'
    na saída do classificador YOLOv8-cls, com fallback seguro para top1/top1conf.
    """
    probs = res.probs
    names = getattr(res, "names", {}) or {}
    def_idx = next(
        (
            int(k) for k, v in names.items()
            if str(v).strip().lower() in _DEFECTIVE_CLASS_LABELS
        ),
        None
    )
    if def_idx is not None and getattr(probs, "data", None) is not None:
        raw_prob = probs.data[int(def_idx)]
        prob_val = float(raw_prob.item() if hasattr(raw_prob, "item") else raw_prob)
        return float(max(0.0, min(1.0, prob_val)))

    top1_idx = int(probs.top1)
    pred_label = str(names.get(top1_idx, names.get(str(top1_idx), ""))).strip().lower()
    conf = float(max(0.0, min(1.0, float(probs.top1conf))))
    raw_fallback = conf if pred_label in _DEFECTIVE_CLASS_LABELS else (1.0 - conf)
    return float(max(0.0, min(1.0, raw_fallback)))


def _decision_from_defect_prob(
    prob_def: float,
    threshold: float
) -> Tuple[bool, DefectType, float]:
    """Converte probabilidade bruta P(defeituosa) em decisão calibrada pelo limiar."""
    is_defective = prob_def >= threshold
    defect_type = DefectType.DEFEITUOSA if is_defective else DefectType.NONE
    confidence = prob_def if is_defective else (1.0 - prob_def)
    return is_defective, defect_type, round(float(confidence), 4)


def classify_cell_yolo(
    cell_crop: np.ndarray,
    model: Optional[YOLO] = None,
    defect_threshold: Optional[float] = None,
    apply_letterbox: bool = True
) -> Tuple[bool, DefectType, float]:
    """
    Classifica uma célula solar cortada (crop) utilizando a API de classificação YOLOv8-cls,
    padronização letterbox 224x224 sem distorção e limiar calibrado (probs.data[def_idx] >= threshold).

    Retorna:
      Tuple[bool, DefectType, float]: (is_defective, defect_type, confidence)
    """
    if model is None:
        model = get_yolo_classifier()

    threshold = get_yolo_defect_threshold(defect_threshold)
    cell_input = _format_cell_crop_bgr(
        cell_crop,
        trim_border=True,
        apply_letterbox=apply_letterbox
    )

    with _YOLO_LOCK:
        results = model(cell_input, verbose=False)
    prob_def = _extract_defect_probability(results[0])
    is_defective, defect_type, confidence = _decision_from_defect_prob(prob_def, threshold)

    if 0.50 <= prob_def < threshold:
        logger.debug(
            "YOLO threshold calibration suppressed borderline cell: P(defeituosa)=%.4f < threshold=%.4f",
            prob_def,
            threshold,
        )

    return is_defective, defect_type, confidence


def _classify_cells_batch_yolo_detailed(
    cell_crops: List[np.ndarray],
    model: Optional[YOLO] = None,
    defect_threshold: Optional[float] = None,
    apply_letterbox: bool = True
) -> List[Tuple[bool, DefectType, float, float]]:
    """
    Executa inferência em lote retornando (is_defective, defect_type, confidence, prob_defeituosa).
    """
    if not cell_crops:
        return []

    if model is None:
        model = get_yolo_classifier()

    threshold = get_yolo_defect_threshold(defect_threshold)
    batch_inputs = [
        _format_cell_crop_bgr(crop, trim_border=True, apply_letterbox=apply_letterbox)
        for crop in cell_crops
    ]
    with _YOLO_LOCK:
        results = model(batch_inputs, verbose=False)

    detailed_preds: List[Tuple[bool, DefectType, float, float]] = []
    suppressed_count = 0
    for res in results:
        prob_def = _extract_defect_probability(res)
        if 0.50 <= prob_def < threshold:
            suppressed_count += 1
        is_defective, defect_type, confidence = _decision_from_defect_prob(prob_def, threshold)
        detailed_preds.append((is_defective, defect_type, confidence, round(prob_def, 4)))

    if suppressed_count > 0:
        logger.debug(
            "Batch YOLO threshold calibration suppressed %d borderline cell(s) in [0.50, %.2f).",
            suppressed_count,
            threshold,
        )

    return detailed_preds


def classify_cells_batch_yolo(
    cell_crops: List[np.ndarray],
    model: Optional[YOLO] = None,
    defect_threshold: Optional[float] = None,
    apply_letterbox: bool = True
) -> List[Tuple[bool, DefectType, float]]:
    """
    Realiza inferência vetorizada em lote (Batch Inference) sobre todas as células
    recortadas de um módulo fotovoltaico com letterbox 224x224 e limiar calibrado.
    """
    detailed = _classify_cells_batch_yolo_detailed(
        cell_crops,
        model=model,
        defect_threshold=defect_threshold,
        apply_letterbox=apply_letterbox,
    )
    return [(is_def, dtype, conf) for is_def, dtype, conf, _ in detailed]


def _classify_single_cell_tta_detailed(
    cell_crop: np.ndarray,
    model: Optional[YOLO] = None,
    defect_threshold: Optional[float] = None,
    apply_letterbox: bool = True
) -> Tuple[bool, DefectType, float, float]:
    """
    TTA para células unitárias (1x1) retornando também a probabilidade média bruta P(defeituosa).
    """
    if model is None:
        model = get_yolo_classifier()

    threshold = get_yolo_defect_threshold(defect_threshold)
    orig_bgr = _format_cell_crop_bgr(cell_crop, trim_border=False, apply_letterbox=apply_letterbox)
    hflip_bgr = _format_cell_crop_bgr(cv2.flip(cell_crop, 1), trim_border=False, apply_letterbox=apply_letterbox)
    vflip_bgr = _format_cell_crop_bgr(cv2.flip(cell_crop, 0), trim_border=False, apply_letterbox=apply_letterbox)

    with _YOLO_LOCK:
        results = model([orig_bgr, hflip_bgr, vflip_bgr], verbose=False)
    def_probs = [_extract_defect_probability(res) for res in results]

    mean_def_prob = float(np.mean(def_probs)) if def_probs else 0.0
    if 0.50 <= mean_def_prob < threshold:
        logger.debug(
            "TTA YOLO threshold calibration suppressed borderline 1x1 cell: P(defeituosa)=%.4f < threshold=%.4f",
            mean_def_prob,
            threshold,
        )
    is_defective, defect_type, confidence = _decision_from_defect_prob(mean_def_prob, threshold)
    return is_defective, defect_type, confidence, round(mean_def_prob, 4)


def classify_single_cell_tta_yolo(
    cell_crop: np.ndarray,
    model: Optional[YOLO] = None,
    defect_threshold: Optional[float] = None,
    apply_letterbox: bool = True
) -> Tuple[bool, DefectType, float]:
    """
    Executa inferência com Test-Time Augmentation (TTA: original + espelhamento
    horizontal + espelhamento vertical) para células unitárias (1x1).
    Consolida a probabilidade média da classe defeituosa utilizando o limiar calibrado.
    """
    is_defective, defect_type, confidence, _ = _classify_single_cell_tta_detailed(
        cell_crop,
        model=model,
        defect_threshold=defect_threshold,
        apply_letterbox=apply_letterbox,
    )
    return is_defective, defect_type, confidence


def _resolve_spatial_partitions(rows: int, cols: int) -> List[Tuple[int, int, int, int]]:
    """
    Retorna sub-grades independentes (r0, r1, c0, c1) respeitando a divisão física
    do barramento central em painéis Half-Cut (>= 108 células: 6x18/6x24 paisagem ou
    12x10/18x6 retrato), mantendo painéis Full-Cell (< 108 células) como grade única.
    """
    if (rows * cols) >= 108:
        if cols >= 18 and cols % 2 == 0 and cols > rows:
            mid_c = cols // 2
            return [(0, rows, 0, mid_c), (0, rows, mid_c, cols)]
        if rows >= 18 and rows % 2 == 0 and rows > cols:
            mid_r = rows // 2
            return [(0, mid_r, 0, cols), (mid_r, rows, 0, cols)]
        if rows >= 12 and rows % 2 == 0 and rows >= cols:
            mid_r = rows // 2
            return [(0, mid_r, 0, cols), (mid_r, rows, 0, cols)]
        if cols >= 12 and cols % 2 == 0 and cols > rows:
            mid_c = cols // 2
            return [(0, rows, 0, mid_c), (0, rows, mid_c, cols)]
    return [(0, rows, 0, cols)]


def apply_spatial_grid_consistency(
    cells: List[CellInspection],
    rows: int,
    cols: int,
    raw_defect_probs: Optional[Dict[Tuple[int, int], float]] = None,
    radiometric_support: Optional[Dict[Tuple[int, int], bool]] = None,
    defect_threshold: Optional[float] = None,
    radiometric_veto: Optional[Dict[Tuple[int, int], bool]] = None,
) -> List[CellInspection]:
    """
    Valida consistência morfológica e topológica de vizinhança (4/8-vizinhos) sobre
    a grade reconstruída R x C em 2 passos (1: supressão de FPs isolados; 2: recálculo
    morfológico + reforço de vizinhos contíguos), respeitando a barreira física do
    barramento central em painéis Half-Cut:
    - Filtra falsos positivos isolados limítrofes sem suporte radiométrico ou espacial;
    - Reforça células adjacentes com score limítrofe alinhadas a fissuras/strings contíguas;
    - Preserva integralmente células DEAD, hot-spots, grid-faults e detecções de alta confiança.
    """
    if not cells or rows <= 0 or cols <= 0 or (rows * cols) <= 1 or len(cells) != (rows * cols):
        return cells

    threshold = get_yolo_defect_threshold(defect_threshold)
    strong_conf_floor = min(0.95, max(threshold + 0.10, 0.78))
    borderline_reinforce_floor = max(0.52, threshold - 0.14)
    rad_support = radiometric_support or {}
    rad_veto = radiometric_veto or {}
    probs_map = raw_defect_probs or {}

    grid: List[List[Optional[CellInspection]]] = [[None for _ in range(cols)] for _ in range(rows)]
    for cell in cells:
        if 0 <= cell.row < rows and 0 <= cell.col < cols:
            grid[cell.row][cell.col] = cell

    updated_map: Dict[Tuple[int, int], CellInspection] = {
        (cell.row, cell.col): cell for cell in cells
    }

    kernel_8 = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.float32)
    kernel_4 = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.float32)
    kernel_h = np.ones((1, 3), dtype=np.uint8)
    kernel_v = np.ones((3, 1), dtype=np.uint8)

    for r0, r1, c0, c1 in _resolve_spatial_partitions(rows, cols):
        sub_h = r1 - r0
        sub_w = c1 - c0
        if sub_h <= 0 or sub_w <= 0:
            continue

        binary_mat = np.zeros((sub_h, sub_w), dtype=np.uint8)
        prob_mat = np.zeros((sub_h, sub_w), dtype=np.float32)
        anchor_mat = np.zeros((sub_h, sub_w), dtype=np.uint8)

        for lr in range(sub_h):
            gr = r0 + lr
            for lc in range(sub_w):
                gc = c0 + lc
                cell = grid[gr][gc]
                if cell is None:
                    continue
                p_val = probs_map.get(
                    (gr, gc),
                    float(cell.confidence) if cell.is_defective else float(1.0 - cell.confidence),
                )
                prob_mat[lr, lc] = float(max(0.0, min(1.0, p_val)))
                if cell.is_defective:
                    binary_mat[lr, lc] = 1
                    has_physical_type = cell.defect_type != DefectType.DEFEITUOSA
                    has_rad = bool(rad_support.get((gr, gc), False))
                    if has_physical_type or has_rad or p_val >= strong_conf_floor:
                        anchor_mat[lr, lc] = 1

        # Passo 1: suprimir falsos positivos isolados antes de computar conectividade de reforço
        neighbors_8_init = cv2.filter2D(
            binary_mat.astype(np.float32),
            cv2.CV_32F,
            kernel_8,
            borderType=cv2.BORDER_CONSTANT,
        )
        for lr in range(sub_h):
            gr = r0 + lr
            for lc in range(sub_w):
                gc = c0 + lc
                cell = grid[gr][gc]
                if cell is None or binary_mat[lr, lc] != 1:
                    continue
                n8_init = int(round(float(neighbors_8_init[lr, lc])))
                if n8_init == 0 and anchor_mat[lr, lc] == 0:
                    p_val = float(prob_mat[lr, lc])
                    binary_mat[lr, lc] = 0
                    new_conf = round(max(0.50, 1.0 - p_val), 4)
                    updated_map[(gr, gc)] = cell.model_copy(
                        update={
                            "is_defective": False,
                            "defect_type": DefectType.NONE,
                            "confidence": new_conf,
                        }
                    )

        # Passo 2: recalcular vizinhança e fechamentos morfológicos sobre binary_mat já limpo
        neighbors_8 = cv2.filter2D(
            binary_mat.astype(np.float32),
            cv2.CV_32F,
            kernel_8,
            borderType=cv2.BORDER_CONSTANT,
        )
        neighbors_4_anchor = cv2.filter2D(
            anchor_mat.astype(np.float32),
            cv2.CV_32F,
            kernel_4,
            borderType=cv2.BORDER_CONSTANT,
        )
        closed_h = cv2.morphologyEx(
            binary_mat,
            cv2.MORPH_CLOSE,
            kernel_h,
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        closed_v = cv2.morphologyEx(
            binary_mat,
            cv2.MORPH_CLOSE,
            kernel_v,
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

        for lr in range(sub_h):
            gr = r0 + lr
            for lc in range(sub_w):
                gc = c0 + lc
                cell = grid[gr][gc]
                if cell is None or cell.is_defective:
                    continue

                p_val = float(prob_mat[lr, lc])
                n8 = int(round(float(neighbors_8[lr, lc])))
                n4_anc = int(round(float(neighbors_4_anchor[lr, lc])))
                is_vetoed = bool(rad_veto.get((gr, gc), False))
                has_pos_rad = bool(rad_support.get((gr, gc), False))

                if not is_vetoed and p_val >= borderline_reinforce_floor:
                    bridged = (closed_h[lr, lc] == 1) or (closed_v[lr, lc] == 1)
                    adjacent_to_anchor = n4_anc >= 1 and (
                        p_val >= (threshold - 0.08) or has_pos_rad
                    )
                    if bridged or n8 >= 2 or adjacent_to_anchor:
                        new_conf = round(max(p_val, 0.65), 4)
                        updated_map[(gr, gc)] = cell.model_copy(
                            update={
                                "is_defective": True,
                                "defect_type": DefectType.DEFEITUOSA,
                                "confidence": new_conf,
                            }
                        )

    return [updated_map[(cell.row, cell.col)] for cell in cells]


def draw_defect_annotations(
    image: np.ndarray,
    cells: List[CellInspection],
    highlight_color: Tuple[int, int, int] = (0, 0, 255),  # Vermelho BGR para defeituosas
    box_thickness: int = 2,
    draw_banner: bool = False
) -> np.ndarray:
    """
    Desenha retângulos visuais de destaque demarcando as células defeituosas
    e adiciona um overlay translúcido para rápida identificação visual.
    """
    annotated = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if len(image.shape) == 2 else image.copy()
    overlay = annotated.copy()

    defective_cells = [c for c in cells if c.is_defective and c.bbox]
    healthy_cells = [c for c in cells if not c.is_defective and c.bbox]

    # Contorno sutil semitransparente (#3a4454 / BGR 84, 68, 58) nas células sadias (PASS) em painéis multi-células
    if len(cells) > 1 and healthy_cells:
        grid_layer = annotated.copy()
        for cell in healthy_cells:
            bbox = cell.bbox
            cv2.rectangle(
                grid_layer,
                (bbox.x, bbox.y),
                (bbox.x + bbox.width, bbox.y + bbox.height),
                (84, 68, 58),
                1
            )
        cv2.addWeighted(grid_layer, 0.45, annotated, 0.55, 0, annotated)
        overlay = annotated.copy()

    # Preenchimento translúcido das células com defeito
    for cell in defective_cells:
        bbox = cell.bbox
        cv2.rectangle(
            overlay,
            (bbox.x, bbox.y),
            (bbox.x + bbox.width, bbox.y + bbox.height),
            highlight_color,
            -1
        )

    # Mescla o preenchimento com 25% de opacidade
    cv2.addWeighted(overlay, 0.25, annotated, 0.75, 0, annotated)

    # Contorno sólido e rótulo de confiança
    for cell in defective_cells:
        bbox = cell.bbox
        x, y, w, h = bbox.x, bbox.y, bbox.width, bbox.height
        cv2.rectangle(annotated, (x, y), (x + w, y + h), highlight_color, box_thickness)

        label = f"{cell.confidence:.0%}"
        font_scale = max(0.35, min(w, h) / 130.0)
        cv2.putText(
            annotated,
            label,
            (x + 4, y + max(12, int(14 * (font_scale / 0.35)))),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            highlight_color,
            1,
            cv2.LINE_AA
        )

    if draw_banner:
        total = len(cells)
        defective = len(defective_cells)
        damage_pct = round((defective / float(total)) * 100.0, 1) if total > 0 else 0.0
        status_text = "REPROVADO (FAIL)" if damage_pct >= 5.0 else "APROVADO (PASS)"

        banner_h = 36
        banner = np.zeros((banner_h, annotated.shape[1], 3), dtype=np.uint8)
        header_text = f"Dano: {damage_pct:.1f}% ({defective}/{total} defeituosas) | Status: {status_text}"
        cv2.putText(banner, header_text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        annotated = np.vstack([banner, annotated])

    return annotated


def generate_module_id(filename: str, fallback_idx: int = 1) -> str:
    """
    Generates or extracts a standardized module ID (e.g. MOD-2026-001).
    """
    match = re.search(r'(MOD-\d{4}-\d{3,4})', filename, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    
    # Check for scan_XX or panel_XX sequence pattern (excluding grid dimensions like 6x10 or 12x10)
    match_seq = re.search(r'(?:scan|panel|module|scan_module)[_-](\d{1,4})(?![xX0-9])', filename, re.IGNORECASE)
    if match_seq:
        num = int(match_seq.group(1))
        return f"MOD-2026-{num:03d}"

    # Use deterministic SHA-256 hash of filename to guarantee distinct IDs across different files
    digest = hashlib.sha256(filename.encode("utf-8")).hexdigest()
    h = (int(digest[:8], 16) % 900) + 100
    return f"MOD-2026-{h:03d}"


def evaluate_module(
    image_bytes: bytes,
    filename: str,
    fallback_idx: int = 1,
    use_yolo: bool = True,
    model: Optional[YOLO] = None,
    node_id: Optional[str] = None
) -> ModuleResult:
    """
    Complete end-to-end computer vision processing pipeline for a single PV module:
    1. Memory decoding & validation
    2. Perspective normalization (CLAHE + Convex Hull 4-Line Homography Rectification)
    3. Dynamic grid topology detection (arbitrary R rows x C cols, Full-Cell & Half-Cut)
    4. Adaptive in-memory cell slicing with spatial traceability metadata
    5. Vectorized batch YOLOv8-cls classification per cell (best.pt)
    6. Module damage % computation and FAIL/PASS classification
    7. Visual reconstruction with defect bounding boxes
    """
    if not image_bytes or len(image_bytes) < 32:
        raise ValueError("Empty or corrupted image byte stream.")

    t_total_start = time.perf_counter()
    content_hash = hashlib.sha256(image_bytes).hexdigest()

    np_buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(np_buffer, cv2.IMREAD_GRAYSCALE)
    if img is None or img.size == 0:
        raise ValueError(f"OpenCV failed to decode image '{filename}' as a valid graphical raster.")

    # 1. Perspective Normalization
    t_homo_start = time.perf_counter()
    rectified = normalize_perspective(img)
    homography_ms = round((time.perf_counter() - t_homo_start) * 1000.0, 2)
    h, w = rectified.shape[:2]

    # 2. Dynamic Grid Topology Detection (R rows x C cols)
    t_grid_start = time.perf_counter()
    rows, cols, y_bounds, x_bounds = detect_grid_topology(rectified)
    total_cells = rows * cols

    x_start = x_bounds[0]
    x_end = x_bounds[-1]
    y_start = y_bounds[0]
    y_end = y_bounds[-1]
    active_area = {
        "x": int(x_start),
        "y": int(y_start),
        "width": int(x_end - x_start),
        "height": int(y_end - y_start),
        "x_pct": round((x_start / float(w)) * 100.0, 2),
        "y_pct": round((y_start / float(h)) * 100.0, 2),
        "width_pct": round(((x_end - x_start) / float(w)) * 100.0, 2),
        "height_pct": round(((y_end - y_start) / float(h)) * 100.0, 2)
    }

    # Baseline statistics across active cells for fallback heuristic
    active_crop = rectified[y_start:y_end, x_start:x_end]
    if active_crop.size > 0:
        # Use upper-half luminescence to avoid bias when many border cells are dead
        bright_pixels = active_crop[active_crop > np.percentile(active_crop, 35)]
        module_median_int = float(np.median(bright_pixels)) if bright_pixels.size > 0 else float(np.median(rectified))
        module_std_int = float(np.std(active_crop))
    else:
        module_median_int = float(np.median(rectified))
        module_std_int = float(np.std(rectified))

    # 3. Adaptive Cell Slicing and Batch YOLOv8-cls Inspection
    cells: List[CellInspection] = []
    raw_defect_probs: Dict[Tuple[int, int], float] = {}
    radiometric_support: Dict[Tuple[int, int], bool] = {}
    radiometric_veto: Dict[Tuple[int, int], bool] = {}
    yolo_model: Optional[YOLO] = model

    if use_yolo and yolo_model is None:
        try:
            yolo_model = get_yolo_classifier()
        except Exception as exc:
            logger.warning(
                f"YOLOv8-cls model could not be loaded ({exc}). Falling back to heuristic inspection."
            )
            yolo_model = None

    segmented_cells = segment_panel_cells(rectified, y_bounds=y_bounds, x_bounds=x_bounds)
    grid_segmentation_ms = round((time.perf_counter() - t_grid_start) * 1000.0, 2)
    active_threshold = get_yolo_defect_threshold()
    t_infer_start = time.perf_counter()

    if yolo_model is not None and segmented_cells:
        if total_cells == 1:
            single_img = segmented_cells[0]["image"]
            is_def_tta, dtype_tta, conf_tta, prob_tta = _classify_single_cell_tta_detailed(
                single_img,
                model=yolo_model,
                defect_threshold=active_threshold,
            )
            if not is_def_tta and prob_tta >= max(0.54, active_threshold - 0.14):
                inner_single = _trim_cell_gap_margins(single_img, trim_ratio=0.10)
                if inner_single.size > 0:
                    p2_s, p50_s = np.percentile(inner_single, [2, 50])
                    drop_p2_s = float(p50_s - p2_s) / max(float(p50_s), 1.0)
                    if drop_p2_s >= 0.35:
                        is_def_tta = True
                        dtype_tta = DefectType.DEFEITUOSA
                        conf_tta = round(float(prob_tta), 4)
            batch_preds = [(is_def_tta, dtype_tta, conf_tta)]
            raw_defect_probs[(int(segmented_cells[0]["row"]), int(segmented_cells[0]["col"]))] = prob_tta
        else:
            raw_yolo_preds = _classify_cells_batch_yolo_detailed(
                [item["image"] for item in segmented_cells],
                model=yolo_model,
                defect_threshold=active_threshold,
            )
            inner_crops = [
                _trim_cell_gap_margins(it["image"], trim_ratio=0.10)
                for it in segmented_cells
            ]
            inner_stds = [float(np.std(ic)) for ic in inner_crops]
            median_cell_std = float(np.median(inner_stds)) if inner_stds else 15.0
            std_clean_limit = max(9.5, median_cell_std * 1.32)
            inner_drop_p2_list: List[float] = []
            for ic in inner_crops:
                if ic.size > 0:
                    p2_i, p50_i = np.percentile(ic, [2, 50])
                    inner_drop_p2_list.append(float(p50_i - p2_i) / max(float(p50_i), 1.0))
                else:
                    inner_drop_p2_list.append(0.0)
            median_drop_p2 = float(np.median(inner_drop_p2_list)) if inner_drop_p2_list else 0.15
            # Adapts cleanly to 5-busbar/MBB panels where even healthy cells have higher baseline drop_p2
            drop_p2_clean_limit = max(0.29, min(0.42, median_drop_p2 * 1.25))

            # Diagonal edge energy min(|Gx|, |Gy|) isolates 45°/135° crystalline micro-cracks
            # while suppressing purely horizontal busbars and purely vertical grid fingers
            diag_p99_list: List[float] = []
            diag_max_list: List[float] = []
            for ic in inner_crops:
                if ic.size > 0 and ic.shape[0] >= 5 and ic.shape[1] >= 5:
                    sm = cv2.GaussianBlur(ic, (3, 3), 0.6)
                    gx = np.abs(cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3))
                    gy = np.abs(cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3))
                    diag = np.minimum(gx, gy)
                    diag_p99_list.append(float(np.percentile(diag, 99)))
                    diag_max_list.append(float(np.max(diag)))
                else:
                    diag_p99_list.append(0.0)
                    diag_max_list.append(0.0)
            median_diag_p99 = float(np.median(diag_p99_list)) if diag_p99_list else 20.0
            median_diag_max = float(np.median(diag_max_list)) if diag_max_list else 40.0
            diag_p99_thresh = max(54.0, median_diag_p99 * 1.22)
            diag_max_thresh = max(118.0, median_diag_max * 1.28)

            batch_preds = []
            for item, inner, drop_p2, dp99, dmax, (y_def, y_type, y_conf, prob_def) in zip(
                segmented_cells, inner_crops, inner_drop_p2_list, diag_p99_list, diag_max_list, raw_yolo_preds
            ):
                cell_img = item["image"]
                r_idx, c_idx = int(item["row"]), int(item["col"])
                raw_defect_probs[(r_idx, c_idx)] = prob_def

                h_def, h_type, h_conf = inspect_cell_region(cell_img, module_median_int, module_std_int)
                c_mean = float(np.mean(inner)) if inner.size > 0 else float(np.mean(cell_img))
                c_std = float(np.std(inner)) if inner.size > 0 else float(np.std(cell_img))
                rel_b = c_mean / max(module_median_int, 20.0)

                has_diag_crack = bool(dp99 >= diag_p99_thresh and dmax >= diag_max_thresh)
                has_diag_borderline = bool(
                    dmax >= diag_max_thresh and (dp99 >= max(46.0, median_diag_p99 * 1.05) and c_std >= median_cell_std * 1.25)
                )
                has_rad_support = bool(
                    h_def or has_diag_crack or drop_p2 >= drop_p2_clean_limit or rel_b < 0.85 or rel_b > 1.15
                )
                is_rad_clean_veto = bool(
                    not h_def
                    and not has_diag_crack
                    and not has_diag_borderline
                    and c_std < std_clean_limit
                    and drop_p2 < drop_p2_clean_limit
                    and (0.85 <= rel_b <= 1.15)
                )
                radiometric_support[(r_idx, c_idx)] = has_rad_support
                radiometric_veto[(r_idx, c_idx)] = is_rad_clean_veto

                if y_def:
                    # Cross-validate with radiometric & gradient consistency to suppress false alarms
                    # caused by perspective warp interpolation, half-cut aspect ratios, or borderline scores
                    if is_rad_clean_veto:
                        batch_preds.append((False, DefectType.NONE, h_conf))
                    else:
                        # Delega filtragem de falsos positivos isolados limítrofes em [active_threshold, strong_conf_floor)
                        # para apply_spatial_grid_consistency, preservando active_threshold em defeitos contíguos.
                        batch_preds.append((True, y_type, y_conf))
                else:
                    # Recover subtle & severe physical defects missed by YOLO (dead cells, hot-spots,
                    # grid-faults, delamination, high-contrast micro-cracks, and radiometrically supported gray-zone cells)
                    if h_def and (
                        h_type in (DefectType.DEAD, DefectType.HOT_SPOT, DefectType.GRID_FAULT, DefectType.DELAMINATION)
                        or rel_b < 0.85
                        or rel_b > 1.15
                        or (
                            h_type == DefectType.MICRO_CRACK
                            and (
                                h_conf >= 0.72
                                or drop_p2 >= 0.35
                                or prob_def >= max(0.45, active_threshold - 0.18)
                                or c_std >= max(24.0, median_cell_std * 1.45)
                            )
                        )
                        or (median_cell_std < 13.5 and h_conf >= 0.65)
                        or (c_std < 17.5 and h_conf >= 0.65)
                    ):
                        resolved_type = (
                            h_type
                            if h_type in (
                                DefectType.DEAD,
                                DefectType.HOT_SPOT,
                                DefectType.GRID_FAULT,
                                DefectType.DELAMINATION,
                                DefectType.MICRO_CRACK,
                            )
                            else DefectType.DEFEITUOSA
                        )
                        batch_preds.append((True, resolved_type, round(max(h_conf, prob_def), 4)))
                    elif (
                        prob_def >= max(0.54, active_threshold - 0.12)
                        and has_rad_support
                        and not is_rad_clean_veto
                        and (drop_p2 >= 0.32 or rel_b < 0.82 or rel_b > 1.18)
                    ):
                        batch_preds.append((True, DefectType.DEFEITUOSA, round(prob_def, 4)))
                    else:
                        batch_preds.append((False, DefectType.NONE, y_conf))
    else:
        batch_preds = [
            inspect_cell_region(item["image"], module_median_int, module_std_int)
            for item in segmented_cells
        ]
        for item, (h_def, _, h_conf) in zip(segmented_cells, batch_preds):
            r_idx, c_idx = int(item["row"]), int(item["col"])
            radiometric_support[(r_idx, c_idx)] = bool(h_def)
            raw_defect_probs[(r_idx, c_idx)] = float(h_conf) if h_def else float(1.0 - h_conf)
    yolo_inference_ms = round((time.perf_counter() - t_infer_start) * 1000.0, 2)

    for cell_meta, (is_defective, defect_type, confidence) in zip(segmented_cells, batch_preds):
        idx = int(cell_meta["cell_id"])
        r = int(cell_meta["row"])
        c = int(cell_meta["col"])
        x0, y0, cell_w, cell_h = [int(v) for v in cell_meta["bbox"]]

        bbox = CellBoundingBox(
            x=x0,
            y=y0,
            width=cell_w,
            height=cell_h,
            x_pct=round((x0 / float(w)) * 100.0, 3),
            y_pct=round((y0 / float(h)) * 100.0, 3),
            width_pct=round((cell_w / float(w)) * 100.0, 3),
            height_pct=round((cell_h / float(h)) * 100.0, 3)
        )

        cells.append(
            CellInspection(
                index=idx,
                row=r,
                col=c,
                is_defective=is_defective,
                defect_type=defect_type,
                confidence=confidence,
                bbox=bbox
            )
        )

    # 3.1 Consistência espacial na grade R x C (respeitando barramento central Half-Cut)
    cells = apply_spatial_grid_consistency(
        cells,
        rows=rows,
        cols=cols,
        raw_defect_probs=raw_defect_probs,
        radiometric_support=radiometric_support,
        defect_threshold=active_threshold,
        radiometric_veto=radiometric_veto,
    )
    defective_count = sum(1 for cell in cells if cell.is_defective)

    # 4. Classification & Metrics
    module_damage_pct = round((defective_count / float(total_cells)) * 100.0, 1) if total_cells > 0 else 0.0
    status = "FAIL" if module_damage_pct >= 5.0 else "PASS"
    module_id = generate_module_id(filename, fallback_idx)
    resolved_node_id = node_id or os.getenv("NODE_ID", "worker-1")
    model_hash = get_model_sha256()

    # 3.2 Coleta assíncrona (não-bloqueante) de Active Learning na zona cinzenta [0.50, 0.75]
    if yolo_model is not None and segmented_cells and raw_defect_probs:
        try:
            active_learning_collector.collect_module_uncertain_cells(
                segmented_cells=segmented_cells,
                raw_defect_probs=raw_defect_probs,
                cells=cells,
                module_id=module_id,
                filename=filename,
                model_sha256=model_hash,
            )
        except Exception as al_exc:
            logger.debug("ActiveLearning hook skipped safely: %s", al_exc)

    # Reconstructed / visual raster with bounding boxes highlighting defective cells
    annotated_panel = draw_defect_annotations(rectified, cells, draw_banner=False)
    _, buf = cv2.imencode('.jpg', annotated_panel, [cv2.IMWRITE_JPEG_QUALITY, 85])
    rectified_image = f"data:image/jpeg;base64,{base64.b64encode(buf).decode('ascii')}"
    total_module_ms = round((time.perf_counter() - t_total_start) * 1000.0, 2)
    stage_latencies = {
        "homography_ms": homography_ms,
        "grid_segmentation_ms": grid_segmentation_ms,
        "yolo_inference_ms": yolo_inference_ms,
        "total_module_ms": total_module_ms,
        "per_cell_ms": round(total_module_ms / float(max(1, total_cells)), 2),
    }

    if obs_metrics_collector is not None:
        obs_metrics_collector.record_module_inference(
            total_ms=total_module_ms,
            cell_count=total_cells,
            stages=stage_latencies,
            cache_hit=False,
            failed=False,
        )
    if obs_emit_event is not None:
        obs_emit_event(
            logger,
            "INFO",
            "MODULE_INFERENCE_COMPLETED",
            f"[{resolved_node_id}] Inferência concluída para '{filename}' ({rows}x{cols}, status={status}, dano={module_damage_pct}%)",
            latency_ms=total_module_ms,
            module_id=module_id,
            service="node2_worker",
            node_id=resolved_node_id,
        )

    return ModuleResult(
        module_id=module_id,
        filename=filename,
        status=status,
        rows=rows,
        cols=cols,
        total_cells=total_cells,
        defective_cells_count=defective_count,
        module_damage_percentage=module_damage_pct,
        image_width=int(w),
        image_height=int(h),
        x_bounds=x_bounds,
        y_bounds=y_bounds,
        active_area=active_area,
        rectified_image=rectified_image,
        processed_by_node=resolved_node_id,
        model_sha256=model_hash,
        content_sha256=content_hash,
        replicated=False,
        consistency_model="read-your-writes",
        cache_hit=False,
        stage_latencies_ms=stage_latencies,
        cells=cells
    )
