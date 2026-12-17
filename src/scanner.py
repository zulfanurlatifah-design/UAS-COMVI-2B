"""Pipeline inti Automatic Document Scanner (P01) dengan multi-strategi deteksi & kalibrasi."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from src.config import ScannerCalibration


@dataclass
class ScanResult:
    """Hasil lengkap satu proses pemindaian dokumen beserta citra tiap tahapan."""

    success: bool
    corners: Optional[np.ndarray]  # Shape (4, 2) float32 pada resolusi asli: TL, TR, BR, BL
    strategy_used: str
    confidence: float
    runtime_ms: float
    stage_timings_ms: Dict[str, float] = field(default_factory=dict)
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    # Citra tahapan (disimpan pada skala proses / akhir untuk visualisasi & penyimpanan)
    original_bgr: Optional[np.ndarray] = None
    gray: Optional[np.ndarray] = None
    filtered: Optional[np.ndarray] = None
    edges: Optional[np.ndarray] = None
    corner_overlay: Optional[np.ndarray] = None
    warped_bgr: Optional[np.ndarray] = None
    scanned: Optional[np.ndarray] = None


def load_image_exif_safe(image_path: str | Path) -> np.ndarray:
    """Memuat citra BGR dengan orientasi EXIF yang konsisten."""
    pil_img = Image.open(image_path)
    pil_img = ImageOps.exif_transpose(pil_img)
    rgb = np.array(pil_img.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Mengurutkan 4 titik sudut menjadi [top-left, top-right, bottom-right, bottom-left]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def apply_gamma(gray_or_bgr: np.ndarray, gamma: float) -> np.ndarray:
    """Koreksi gamma berbasis lookup table (gamma < 1 menerangkan citra gelap)."""
    if abs(gamma - 1.0) < 1e-3:
        return gray_or_bgr
    inv_gamma = 1.0 / max(gamma, 0.05)
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(gray_or_bgr, table)


def apply_filter(img: np.ndarray, filter_type: str, ksize: int, sigma: float = 0.0) -> np.ndarray:
    """Menerapkan filtering spasial (Gaussian, Median, atau Bilateral)."""
    k = max(3, int(ksize))
    if k % 2 == 0:
        k += 1
    if filter_type == "median":
        return cv2.medianBlur(img, k)
    if filter_type == "bilateral":
        return cv2.bilateralFilter(img, d=k, sigmaColor=55, sigmaSpace=55)
    return cv2.GaussianBlur(img, (k, k), sigmaX=sigma)


def auto_canny(img: np.ndarray, sigma: float = 0.33) -> np.ndarray:
    """Menghitung ambang Canny secara adaptif berbasis median intensitas."""
    v = float(np.median(img))
    lower = int(max(8, (1.0 - sigma) * v))
    upper = int(min(255, max(lower + 25, (1.0 + sigma) * v)))
    return cv2.Canny(img, lower, upper)


def _polygon_angles_deg(quad: np.ndarray) -> List[float]:
    """Menghitung keempat sudut dalam (derajat) dari poligon 4 titik terurut."""
    angles: List[float] = []
    for i in range(4):
        p_prev = quad[(i - 1) % 4]
        p_curr = quad[i]
        p_next = quad[(i + 1) % 4]
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        n1 = np.linalg.norm(v1)
        n2 = np.linalg.norm(v2)
        if n1 < 1e-6 or n2 < 1e-6:
            return [0.0, 0.0, 0.0, 0.0]
        cos_val = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
        angles.append(float(np.degrees(np.arccos(cos_val))))
    return angles


def _simplify_hull_to_quad(hull: np.ndarray) -> Optional[np.ndarray]:
    """Menyederhanakan convex hull menjadi 4 titik sudut paling ekstrem bila approxPolyDP belum 4 titik."""
    pts = hull.reshape(-1, 2).astype(np.float32)
    if len(pts) < 4:
        return None
    rect = cv2.minAreaRect(pts)
    box = cv2.boxPoints(rect)
    snapped = []
    for bp in box:
        dists = np.linalg.norm(pts - bp, axis=1)
        snapped.append(pts[int(np.argmin(dists))])
    return order_corners(np.array(snapped, dtype=np.float32))


def _is_valid_quad(
    quad: np.ndarray,
    img_shape: Tuple[int, int],
    min_area_ratio: float,
    max_area_ratio: float,
) -> Tuple[bool, float]:
    """Memvalidasi geometri segi empat konveks dalam batas frame."""
    if quad is None or quad.shape != (4, 2):
        return False, 0.0
    h, w = img_shape
    img_area = float(h * w)
    ordered = order_corners(quad)
    # Tolak titik yang melenceng jauh keluar frame
    if (
        np.any(ordered[:, 0] < -0.05 * w)
        or np.any(ordered[:, 0] > 1.05 * w)
        or np.any(ordered[:, 1] < -0.05 * h)
        or np.any(ordered[:, 1] > 1.05 * h)
    ):
        return False, 0.0
    ordered[:, 0] = np.clip(ordered[:, 0], 0, w - 1)
    ordered[:, 1] = np.clip(ordered[:, 1], 0, h - 1)

    if not cv2.isContourConvex(ordered.astype(np.int32)):
        return False, 0.0
    area = float(cv2.contourArea(ordered))
    ratio = area / max(img_area, 1.0)
    if ratio < min_area_ratio or ratio > max_area_ratio:
        return False, area
    angles = _polygon_angles_deg(ordered)
    if any(a < 45.0 or a > 135.0 for a in angles):
        return False, area
    for i in range(4):
        side_len = float(np.linalg.norm(ordered[(i + 1) % 4] - ordered[i]))
        if side_len < 40.0:
            return False, area
    return True, area


def _score_quad_candidate(
    quad: np.ndarray,
    grad_mag: np.ndarray,
    gray_proc: np.ndarray,
    img_shape: Tuple[int, int],
) -> Tuple[float, Dict[str, float]]:
    """Menilai kualitas kandidat 4 titik sudut berdasarkan dukungan tepi, homogenitas pita tepi, & geometri."""
    h, w = img_shape
    img_area = float(h * w)
    ordered = order_corners(quad)
    area = float(cv2.contourArea(ordered))
    area_ratio = area / img_area

    # 1. Edge gradient support di sepanjang keempat sisi poligon
    edge_scores: List[float] = []
    samples_per_side = 56
    grad_dil = cv2.dilate(grad_mag, np.ones((5, 5), np.uint8))
    p98 = max(float(np.percentile(grad_dil, 98)), 1.0)
    grad_norm = np.clip(grad_dil.astype(np.float32) / p98, 0.0, 1.5)

    for i in range(4):
        p1 = ordered[i]
        p2 = ordered[(i + 1) % 4]
        ts = np.linspace(0.06, 0.94, samples_per_side)[:, None]
        pts = p1[None, :] * (1.0 - ts) + p2[None, :] * ts
        xs = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
        ys = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
        vals = grad_norm[ys, xs]
        support_frac = float(np.mean(vals > 0.18))
        mean_strength = float(np.mean(vals))
        edge_scores.append(0.68 * support_frac + 0.32 * min(mean_strength, 1.0))

    min_side_support = min(edge_scores)
    mean_side_support = float(np.mean(edge_scores))

    # 2. Homogenitas pita dalam setiap sisi vs pusat dokumen (mencegah overshoot ke kayu/bayangan gelap)
    center = np.mean(ordered, axis=0)
    inner_band_means: List[float] = []
    outer_band_means: List[float] = []
    for i in range(4):
        p1 = ordered[i]
        p2 = ordered[(i + 1) % 4]
        mid = 0.5 * (p1 + p2)
        inward_dir = center - mid
        norm_in = float(np.linalg.norm(inward_dir))
        if norm_in < 1e-3:
            continue
        u_in = inward_dir / norm_in
        ts = np.linspace(0.15, 0.85, 24)[:, None]
        base_pts = p1[None, :] * (1.0 - ts) + p2[None, :] * ts
        in_pts = base_pts + u_in[None, :] * 12.0
        out_pts = base_pts - u_in[None, :] * 14.0
        ix = np.clip(np.round(in_pts[:, 0]).astype(int), 0, w - 1)
        iy = np.clip(np.round(in_pts[:, 1]).astype(int), 0, h - 1)
        ox = np.clip(np.round(out_pts[:, 0]).astype(int), 0, w - 1)
        oy = np.clip(np.round(out_pts[:, 1]).astype(int), 0, h - 1)
        inner_band_means.append(float(np.percentile(gray_proc[iy, ix], 25)))
        outer_band_means.append(float(np.mean(gray_proc[oy, ox])))

    cx, cy = int(np.clip(round(center[0]), 10, w - 11)), int(np.clip(round(center[1]), 10, h - 11))
    center_med = float(np.mean(gray_proc[cy - 10 : cy + 11, cx - 10 : cx + 11]))
    min_inner_band = min(inner_band_means) if inner_band_means else center_med
    overshoot_drop = max(0.0, (center_med - min_inner_band) / max(center_med, 25.0))
    overshoot_penalty = 0.85 * max(0.0, overshoot_drop - 0.18)

    side_contrasts = [ib - ob for ib, ob in zip(inner_band_means, outer_band_means)]
    pos_contrast_frac = float(np.mean([1.0 if sc > 3.0 else 0.0 for sc in side_contrasts])) if side_contrasts else 0.0

    # 3. Regularitas sudut (ideal ~90 derajat, toleran perspektif miring ~60-120)
    angles = _polygon_angles_deg(ordered)
    angle_dev = float(np.mean([abs(a - 90.0) for a in angles]))
    angle_score = max(0.0, 1.0 - angle_dev / 45.0)

    # 4. Rasio aspek dokumen (mendekati A4 ~ 1.414)
    w_top = np.linalg.norm(ordered[1] - ordered[0])
    w_bot = np.linalg.norm(ordered[2] - ordered[3])
    h_left = np.linalg.norm(ordered[3] - ordered[0])
    h_right = np.linalg.norm(ordered[2] - ordered[1])
    est_w = 0.5 * (w_top + w_bot)
    est_h = 0.5 * (h_left + h_right)
    aspect = max(est_w, est_h) / max(min(est_w, est_h), 1.0)
    aspect_score = float(np.exp(-((aspect - 1.414) ** 2) / (2.0 * 0.42 ** 2)))

    # 5. Skor luas area: kertas dokumen A4 umumnya menempati 18% - 58% frame
    if area_ratio < 0.16:
        area_score = (area_ratio / 0.16) * 0.30
    elif area_ratio <= 0.60:
        area_score = 0.85 + 0.15 * min((area_ratio - 0.16) / 0.22, 1.0)
    else:
        area_score = max(0.15, 0.85 - (area_ratio - 0.60) * 2.5)

    # 6. Kontras kecerahan interior vs ring tepi luar (cepat tanpa dilate full-image)
    in_mean = float(np.mean(inner_band_means)) if inner_band_means else center_med
    out_mean = float(np.mean(outer_band_means)) if outer_band_means else center_med
    brightness_bonus = float(np.clip((0.5 * (center_med + in_mean) - out_mean) / 90.0, -0.15, 0.22))

    # 7. Penalti keras bila sudut menempel tepi frame (indikasi bocor ke latar/sprei)
    border_margin = 6
    on_border = int(
        np.sum(
            (ordered[:, 0] <= border_margin)
            | (ordered[:, 0] >= w - 1 - border_margin)
            | (ordered[:, 1] <= border_margin)
            | (ordered[:, 1] >= h - 1 - border_margin)
        )
    )
    border_penalty = 0.45 * float(on_border)

    total_score = (
        0.46 * mean_side_support
        + 0.20 * min_side_support
        + 0.14 * area_score
        + 0.08 * angle_score
        + 0.08 * aspect_score
        + 0.10 * pos_contrast_frac
        + brightness_bonus
        - overshoot_penalty
        - border_penalty
    )
    details = {
        "total": float(total_score),
        "mean_edge": mean_side_support,
        "min_edge": min_side_support,
        "area_ratio": area_ratio,
        "angle_score": angle_score,
        "aspect_score": aspect_score,
        "overshoot_penalty": float(overshoot_penalty),
        "brightness_bonus": brightness_bonus,
        "on_border": float(on_border),
    }
    return float(total_score), details


def _extract_quads_from_binary(
    binary_map: np.ndarray,
    img_shape: Tuple[int, int],
    cal: ScannerCalibration,
    source_name: str,
) -> List[Tuple[np.ndarray, str]]:
    """Mengekstrak kandidat 4-sudut dari peta tepi atau peta segmentasi biner."""
    h, w = img_shape
    img_area = float(h * w)
    candidates: List[Tuple[np.ndarray, str]] = []

    contours_ext, _ = cv2.findContours(binary_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours_list, _ = cv2.findContours(binary_map, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours_ext + contours_list, key=cv2.contourArea, reverse=True)[:12]
    eps_values = np.linspace(cal.approx_eps_min, cal.approx_eps_max, 6)

    for cnt in contours:
        cnt_area = float(cv2.contourArea(cnt))
        if cnt_area < img_area * cal.min_area_ratio * 0.65:
            continue
        if cnt_area > img_area * 0.96:
            continue

        peri = cv2.arcLength(cnt, True)
        found_direct = False
        for eps in eps_values:
            approx = cv2.approxPolyDP(cnt, eps * peri, True)
            if len(approx) == 4:
                ok, _ = _is_valid_quad(approx, img_shape, cal.min_area_ratio, cal.max_area_ratio)
                if ok:
                    candidates.append((order_corners(approx), f"{source_name}_approx"))
                    found_direct = True
                    break

        hull = cv2.convexHull(cnt)
        hull_peri = cv2.arcLength(hull, True)
        found_hull = False
        for eps in eps_values:
            approx_h = cv2.approxPolyDP(hull, eps * hull_peri, True)
            if len(approx_h) == 4:
                ok, _ = _is_valid_quad(approx_h, img_shape, cal.min_area_ratio, cal.max_area_ratio)
                if ok:
                    candidates.append((order_corners(approx_h), f"{source_name}_hull"))
                    found_hull = True
                    break

        if not found_direct and not found_hull and cnt_area >= img_area * cal.min_area_ratio:
            quad_fb = _simplify_hull_to_quad(hull)
            if quad_fb is not None:
                ok, _ = _is_valid_quad(quad_fb, img_shape, cal.min_area_ratio, cal.max_area_ratio)
                if ok:
                    candidates.append((quad_fb, f"{source_name}_hullbox"))

    return candidates


def _line_intersection(l1: Tuple[float, float, float, float], l2: Tuple[float, float, float, float]) -> Optional[np.ndarray]:
    """Menghitung titik potong dua garis yang didefinisikan oleh (x1, y1, x2, y2)."""
    x1, y1, x2, y2 = l1
    x3, y3, x4, y4 = l2
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-6:
        return None
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom
    return np.array([px, py], dtype=np.float32)


def _extract_hough_quads(
    edge_map: np.ndarray,
    img_shape: Tuple[int, int],
    cal: ScannerCalibration,
    source_name: str = "hough_lines",
) -> List[Tuple[np.ndarray, str]]:
    """Mendeteksi garis lurus dominan (HoughLinesP) dan membentuk kandidat segi empat dari perpotongannya.

    Sangat efektif ketika satu sudut atau satu tepi dokumen terputus (mis. latar putih berkerut).
    """
    h, w = img_shape
    lines = cv2.HoughLinesP(
        edge_map,
        rho=1,
        theta=np.pi / 180.0,
        threshold=max(45, int(min(h, w) * 0.09)),
        minLineLength=max(55, int(min(h, w) * 0.12)),
        maxLineGap=28,
    )
    if lines is None or len(lines) < 4:
        return []

    def _nms_lines(items: List[Tuple[float, float, Tuple[float, float, float, float]]], min_sep: float = 16.0, k: int = 6):
        selected = []
        for length, pos, seg in sorted(items, key=lambda x: x[0], reverse=True):
            if all(abs(pos - s_pos) >= min_sep for _, s_pos, _ in selected):
                selected.append((length, pos, seg))
                if len(selected) >= k:
                    break
        return selected

    horiz_top_raw: List[Tuple[float, float, Tuple[float, float, float, float]]] = []
    horiz_bot_raw: List[Tuple[float, float, Tuple[float, float, float, float]]] = []
    vert_left_raw: List[Tuple[float, float, Tuple[float, float, float, float]]] = []
    vert_right_raw: List[Tuple[float, float, Tuple[float, float, float, float]]] = []

    for seg in lines.reshape(-1, 4):
        x1, y1, x2, y2 = map(float, seg)
        if (
            (x1 < 6 and x2 < 6)
            or (x1 > w - 7 and x2 > w - 7)
            or (y1 < 6 and y2 < 6)
            or (y1 > h - 7 and y2 > h - 7)
        ):
            continue
        dx, dy = x2 - x1, y2 - y1
        length = float(np.hypot(dx, dy))
        angle = abs(np.degrees(np.arctan2(dy, dx)))
        if angle > 90:
            angle = 180 - angle
        mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

        if angle <= 28.0:
            if 0.04 * h <= my <= 0.48 * h:
                horiz_top_raw.append((length, my, (x1, y1, x2, y2)))
            elif 0.52 * h <= my <= 0.96 * h:
                horiz_bot_raw.append((length, my, (x1, y1, x2, y2)))
        elif angle >= 62.0:
            if 0.03 * w <= mx <= 0.46 * w:
                vert_left_raw.append((length, mx, (x1, y1, x2, y2)))
            elif 0.54 * w <= mx <= 0.97 * w:
                vert_right_raw.append((length, mx, (x1, y1, x2, y2)))

    horiz_top = _nms_lines(horiz_top_raw, min_sep=16.0, k=4)
    horiz_bot = _nms_lines(horiz_bot_raw, min_sep=16.0, k=4)
    vert_left = _nms_lines(vert_left_raw, min_sep=14.0, k=4)
    vert_right = _nms_lines(vert_right_raw, min_sep=14.0, k=4)

    if not (horiz_top and horiz_bot and vert_left and vert_right):
        return []

    candidates: List[Tuple[np.ndarray, str]] = []
    for _, yt, lt in horiz_top:
        for _, yb, lb in horiz_bot:
            if yb - yt < 0.25 * h:
                continue
            for _, xl, ll in vert_left:
                for _, xr, lr in vert_right:
                    if xr - xl < 0.22 * w:
                        continue
                    tl = _line_intersection(lt, ll)
                    tr = _line_intersection(lt, lr)
                    br = _line_intersection(lb, lr)
                    bl = _line_intersection(lb, ll)
                    if tl is None or tr is None or br is None or bl is None:
                        continue
                    quad = np.stack([tl, tr, br, bl], axis=0)
                    ok, _ = _is_valid_quad(quad, img_shape, cal.min_area_ratio, cal.max_area_ratio)
                    if ok:
                        candidates.append((order_corners(quad), source_name))
    return candidates


def _deduplicate_candidates(
    candidates: List[Tuple[np.ndarray, str]],
    tol_px: float = 14.0,
) -> List[Tuple[np.ndarray, str]]:
    """Menghapus kandidat duplikat yang keempat sudutnya berdekatan."""
    unique: List[Tuple[np.ndarray, str]] = []
    for quad, name in candidates:
        is_dup = False
        for u_quad, _ in unique:
            if float(np.mean(np.linalg.norm(quad - u_quad, axis=1))) < tol_px:
                is_dup = True
                break
        if not is_dup:
            unique.append((quad, name))
    return unique


def _compute_warp_size(ordered: np.ndarray, cal: ScannerCalibration) -> Tuple[int, int]:
    """Menentukan dimensi output hasil perspective transform sesuai kalibrasi aspek."""
    w_top = np.linalg.norm(ordered[1] - ordered[0])
    w_bot = np.linalg.norm(ordered[2] - ordered[3])
    h_left = np.linalg.norm(ordered[3] - ordered[0])
    h_right = np.linalg.norm(ordered[2] - ordered[1])

    max_w = max(int(round(max(w_top, w_bot))), 100)
    max_h = max(int(round(max(h_left, h_right))), 100)

    if cal.output_aspect_mode == "a4_portrait":
        target_w = cal.output_dpi_width
        target_h = int(round(target_w * 1.41421356))
        return target_w, target_h
    if cal.output_aspect_mode == "a4_landscape":
        target_w = int(round(cal.output_dpi_width * 1.41421356))
        target_h = cal.output_dpi_width
        return target_w, target_h
    return max_w, max_h


def enhance_and_threshold(warped_bgr: np.ndarray, cal: ScannerCalibration) -> np.ndarray:
    """Menerapkan koreksi pencahayaan/bayangan dan thresholding (Global vs Adaptive vs Enhanced Color)."""
    gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)

    if cal.shadow_removal and cal.threshold_mode != "enhanced_color":
        bg = cv2.dilate(gray, np.ones((15, 15), np.uint8))
        bg = cv2.medianBlur(bg, 31)
        norm = 255 - cv2.absdiff(gray, bg)
        gray_clean = cv2.normalize(norm, None, 0, 255, cv2.NORM_MINMAX)
    else:
        gray_clean = gray

    if cal.threshold_mode == "global_otsu":
        blur = cv2.GaussianBlur(gray_clean, (5, 5), 0)
        _, out = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return out

    if cal.threshold_mode == "global_manual":
        _, out = cv2.threshold(gray_clean, int(cal.global_thresh_value), 255, cv2.THRESH_BINARY)
        return out

    if cal.threshold_mode == "adaptive_mean":
        bs = max(3, int(cal.adaptive_block_size))
        if bs % 2 == 0:
            bs += 1
        return cv2.adaptiveThreshold(
            gray_clean, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, bs, int(cal.adaptive_c)
        )

    if cal.threshold_mode == "adaptive_gaussian":
        bs = max(3, int(cal.adaptive_block_size))
        if bs % 2 == 0:
            bs += 1
        return cv2.adaptiveThreshold(
            gray_clean, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, bs, int(cal.adaptive_c)
        )

    lab = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    if cal.shadow_removal:
        bg_l = cv2.GaussianBlur(cv2.dilate(l_ch, np.ones((15, 15), np.uint8)), (51, 51), 0)
        l_norm = np.clip((l_ch.astype(np.float32) / np.maximum(bg_l.astype(np.float32), 1.0)) * 245.0, 0, 255).astype(np.uint8)
    else:
        l_norm = l_ch
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    l_enh = clahe.apply(l_norm)
    merged = cv2.cvtColor(cv2.merge([l_enh, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
    if cal.sharpen_amount > 0:
        blur_m = cv2.GaussianBlur(merged, (0, 0), 1.5)
        merged = cv2.addWeighted(merged, 1.0 + cal.sharpen_amount, blur_m, -cal.sharpen_amount, 0)
    return merged


def scan_document(
    bgr_image: np.ndarray,
    cal: Optional[ScannerCalibration] = None,
    manual_corners: Optional[np.ndarray] = None,
) -> ScanResult:
    """Menjalankan seluruh tahapan pemindaian dokumen dari deteksi sudut hingga citra hasil scan."""
    if cal is None:
        cal = ScannerCalibration()

    t_total_start = time.perf_counter()
    timings: Dict[str, float] = {}

    orig_h, orig_w = bgr_image.shape[:2]
    scale = cal.process_width / float(orig_w)
    proc_w = cal.process_width
    proc_h = max(1, int(round(orig_h * scale)))
    proc_bgr = cv2.resize(bgr_image, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
    img_shape = (proc_h, proc_w)

    # --- Tahap 1: Preprocessing (Grayscale, Gamma, CLAHE, Filtering) ---
    t0 = time.perf_counter()
    gray = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2GRAY)
    gray_work = gray.copy()

    mean_lum = float(np.mean(gray_work))
    effective_gamma = cal.gamma
    if cal.auto_gamma and mean_lum < 95.0:
        effective_gamma = float(np.clip(0.50 + (mean_lum / 95.0) * 0.45, 0.50, 0.95))
    gray_work = apply_gamma(gray_work, effective_gamma)

    if cal.use_clahe:
        gsize = max(2, int(cal.clahe_grid_size))
        clahe = cv2.createCLAHE(clipLimit=float(cal.clahe_clip_limit), tileGridSize=(gsize, gsize))
        gray_work = clahe.apply(gray_work)

    filtered = apply_filter(gray_work, cal.filter_type, cal.filter_ksize, cal.gaussian_sigma)

    mk = max(3, int(cal.morph_close_ksize))
    if mk % 2 == 0:
        mk += 1
    morph_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (mk, mk))
    suppressed = cv2.morphologyEx(filtered, cv2.MORPH_CLOSE, morph_kernel)
    timings["preprocess_ms"] = (time.perf_counter() - t0) * 1000.0

    # --- Tahap 2: Edge Detection & Multi-Strategy Contour/Line Detection ---
    t1 = time.perf_counter()
    gray_smooth_raw = apply_filter(gray, cal.filter_type, max(5, cal.filter_ksize), cal.gaussian_sigma)
    gray_smooth_clean = cv2.morphologyEx(gray_smooth_raw, cv2.MORPH_CLOSE, morph_kernel)

    # Gradien Scharr utama pada suppressed (CLAHE + Auto-Gamma + MORPH_CLOSE agar teks dalam tidak mengganggu)
    gx_s = cv2.Scharr(suppressed, cv2.CV_32F, 1, 0)
    gy_s = cv2.Scharr(suppressed, cv2.CV_32F, 0, 1)
    grad_mag = cv2.magnitude(gx_s, gy_s)
    grad_u8 = np.clip(grad_mag / max(float(np.percentile(grad_mag, 99.5)), 1.0) * 255.0, 0, 255).astype(np.uint8)

    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cal.edge_close_ksize, cal.edge_close_ksize))
    dil_k = np.ones((3, 3), np.uint8)

    def _refine_edges(e: np.ndarray) -> np.ndarray:
        out = cv2.dilate(e, dil_k, iterations=max(0, int(cal.edge_dilate_iter)))
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, close_k)
        return out

    if cal.edge_mode == "canny_fixed":
        raw_edges = cv2.Canny(suppressed, cal.canny_low, cal.canny_high)
    else:
        raw_edges = auto_canny(suppressed, cal.auto_canny_sigma)
    edges_vis = _refine_edges(raw_edges)

    best_quad: Optional[np.ndarray] = None
    best_strategy = "none"
    best_score = -10.0
    best_details: Dict[str, float] = {}

    if manual_corners is not None:
        best_quad = order_corners(manual_corners) * scale
        best_strategy = "manual_calibrated"
        best_score = 1.0
    else:
        # Pass 1: Strategi cepat & presisi tinggi untuk kontras baik/sedang (H, M, PG)
        all_candidates: List[Tuple[np.ndarray, str]] = []
        all_candidates.extend(_extract_quads_from_binary(edges_vis, img_shape, cal, cal.edge_mode))

        if cal.edge_mode == "multi_calibrated":
            raw_clean_edges = cv2.Canny(gray_smooth_clean, 20, 65)
            all_candidates.extend(_extract_quads_from_binary(_refine_edges(raw_clean_edges), img_shape, cal, "canny_clean"))
            all_candidates.extend(_extract_hough_quads(raw_clean_edges, img_shape, cal, "hough_clean"))
            all_candidates.extend(_extract_hough_quads(raw_edges, img_shape, cal, "hough_suppressed"))

            bilat_clean = cv2.bilateralFilter(gray_smooth_raw, 9, 45, 45)
            raw_bilat_low = cv2.Canny(bilat_clean, 14, 42)
            all_candidates.extend(_extract_quads_from_binary(_refine_edges(raw_bilat_low), img_shape, cal, "bilat_low"))

            # Peta Whiteness LAB (L - chroma) untuk latar kayu coklat (M)
            lab_raw = cv2.cvtColor(cv2.bilateralFilter(proc_bgr, 9, 55, 55), cv2.COLOR_BGR2LAB).astype(np.float32)
            l_r, a_r, b_r = cv2.split(lab_raw)
            chroma = np.abs(a_r - 128.0) + np.abs(b_r - 128.0)
            whiteness = np.clip(l_r - 1.3 * chroma + 40.0, 0, 255).astype(np.uint8)
            whiteness_clean = cv2.morphologyEx(whiteness, cv2.MORPH_CLOSE, morph_kernel)
            _, white_otsu = cv2.threshold(whiteness_clean, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            white_otsu = cv2.morphologyEx(white_otsu, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
            all_candidates.extend(_extract_quads_from_binary(white_otsu, img_shape, cal, "lab_whiteness"))

            # Segmentasi Otsu pada suppressed (kuat untuk latar gelap H & M)
            _, otsu_bin = cv2.threshold(suppressed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            otsu_bin = cv2.morphologyEx(otsu_bin, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
            otsu_bin = cv2.morphologyEx(otsu_bin, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
            all_candidates.extend(_extract_quads_from_binary(otsu_bin, img_shape, cal, "otsu_region"))

        unique_candidates = _deduplicate_candidates(all_candidates, tol_px=12.0)
        for quad, strat in unique_candidates:
            sc, det = _score_quad_candidate(quad, grad_u8, gray_smooth_raw, img_shape)
            if sc > best_score:
                best_score = sc
                best_quad = quad
                best_strategy = strat
                best_details = det

        # Pass 2 (Low-Confidence / White-on-White Recovery): aktif bila Pass 1 < 1.15
        if cal.edge_mode == "multi_calibrated" and best_score < 1.15:
            extra_candidates: List[Tuple[np.ndarray, str]] = []
            extra_candidates.extend(_extract_hough_quads(raw_bilat_low, img_shape, cal, "hough_bilat_low"))

            # Z-score cool-whiteness map (L vs b*) untuk kertas putih di atas kain krem (PT)
            zn_l = (l_r - float(np.mean(l_r))) / max(float(np.std(l_r)), 1.0)
            zn_b = (b_r - float(np.mean(b_r))) / max(float(np.std(b_r)), 1.0)
            z_score = zn_l - 1.5 * zn_b
            paper_map = np.clip((z_score - float(np.min(z_score))) / max(float(np.max(z_score) - np.min(z_score)), 1e-5) * 255.0, 0, 255).astype(np.uint8)
            paper_map_clean = cv2.morphologyEx(cv2.GaussianBlur(paper_map, (5, 5), 0), cv2.MORPH_CLOSE, morph_kernel)
            raw_pmap_edges = cv2.Canny(paper_map_clean, 18, 52)
            extra_candidates.extend(_extract_quads_from_binary(_refine_edges(raw_pmap_edges), img_shape, cal, "lab_pmap"))
            extra_candidates.extend(_extract_hough_quads(raw_pmap_edges, img_shape, cal, "hough_lab_pmap"))

            # Strategi E: Illumination-normalized Canny + Hough (juga di Pass 2)
            illum_bg = cv2.GaussianBlur(gray_smooth_clean, (65, 65), 0)
            illum_ratio = np.clip(
                (gray_smooth_clean.astype(np.float32) / np.maximum(illum_bg.astype(np.float32), 1.0)) * 128.0,
                0,
                255,
            ).astype(np.uint8)
            e_illum_raw = auto_canny(illum_ratio, 0.28)
            extra_candidates.extend(_extract_quads_from_binary(_refine_edges(e_illum_raw), img_shape, cal, "illum_norm"))
            extra_candidates.extend(_extract_hough_quads(e_illum_raw, img_shape, cal, "hough_illum"))

            # Evaluasi Pass 2 dengan gradien gabungan suppressed + paper_map
            gx_p = cv2.Scharr(paper_map_clean, cv2.CV_32F, 1, 0)
            gy_p = cv2.Scharr(paper_map_clean, cv2.CV_32F, 0, 1)
            grad_pm = cv2.magnitude(gx_p, gy_p)
            grad_pm_u8 = np.clip(grad_pm / max(float(np.percentile(grad_pm, 99.5)), 1.0) * 255.0, 0, 255).astype(np.uint8)
            grad_pass2 = cv2.addWeighted(grad_u8, 0.55, grad_pm_u8, 0.45, 0)

            for quad, strat in _deduplicate_candidates(extra_candidates, tol_px=12.0):
                sc, det = _score_quad_candidate(quad, grad_pass2, paper_map_clean, img_shape)
                if sc > best_score:
                    best_score = sc
                    best_quad = quad
                    best_strategy = strat
                    best_details = det

    timings["detect_ms"] = (time.perf_counter() - t1) * 1000.0

    # --- Tahap 3: Visualisasi Corner & Perspective Transform ---
    t2 = time.perf_counter()
    corner_overlay = proc_bgr.copy()
    if best_quad is not None:
        pts_int = best_quad.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(corner_overlay, [pts_int], isClosed=True, color=(0, 230, 118), thickness=3)
        labels = ["TL", "TR", "BR", "BL"]
        for pt, lbl in zip(best_quad, labels):
            cx, cy = int(round(pt[0])), int(round(pt[1]))
            cv2.circle(corner_overlay, (cx, cy), 9, (0, 140, 255), -1)
            cv2.circle(corner_overlay, (cx, cy), 9, (255, 255, 255), 2)
            cv2.putText(
                corner_overlay,
                lbl,
                (cx + 10, cy - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

        corners_orig = order_corners(best_quad / scale)
        target_w, target_h = _compute_warp_size(corners_orig, cal)
        dst_pts = np.array(
            [[0, 0], [target_w - 1, 0], [target_w - 1, target_h - 1], [0, target_h - 1]],
            dtype=np.float32,
        )
        H_mat = cv2.getPerspectiveTransform(corners_orig, dst_pts)
        warped_bgr = cv2.warpPerspective(bgr_image, H_mat, (target_w, target_h), flags=cv2.INTER_CUBIC)
        timings["warp_ms"] = (time.perf_counter() - t2) * 1000.0

        # --- Tahap 4: Thresholding & Enhancement ---
        t3 = time.perf_counter()
        scanned = enhance_and_threshold(warped_bgr, cal)
        timings["enhance_ms"] = (time.perf_counter() - t3) * 1000.0
        success = True
    else:
        corners_orig = None
        warped_bgr = None
        scanned = None
        timings["warp_ms"] = 0.0
        timings["enhance_ms"] = 0.0
        success = False

    total_ms = (time.perf_counter() - t_total_start) * 1000.0
    return ScanResult(
        success=success,
        corners=corners_orig,
        strategy_used=best_strategy,
        confidence=float(max(0.0, best_score)),
        runtime_ms=float(total_ms),
        stage_timings_ms=timings,
        diagnostics={
            "mean_luminance": mean_lum,
            "effective_gamma": effective_gamma,
            "scale": scale,
            **best_details,
        },
        original_bgr=proc_bgr,
        gray=gray,
        filtered=filtered,
        edges=edges_vis,
        corner_overlay=corner_overlay,
        warped_bgr=warped_bgr,
        scanned=scanned,
    )
