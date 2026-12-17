"""Metrik evaluasi kuantitatif untuk Automatic Document Scanner (P01)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

import cv2
import numpy as np

from src.scanner import order_corners


def load_ground_truth(gt_path: str | Path) -> Dict[str, Dict[str, Any]]:
    """Memuat anotasi ground truth 4 sudut dokumen dari file JSON."""
    p = Path(gt_path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def compute_corner_metrics(
    pred_corners: Optional[np.ndarray],
    gt_corners: np.ndarray,
    img_width: int,
    img_height: int,
    success_iou_thresh: float = 0.80,
    success_err_pct_thresh: float = 5.0,
) -> Dict[str, Any]:
    """Menghitung corner error (MAE, RMSE, % diagonal), polygon IoU, dan status keberhasilan."""
    diag = float(np.hypot(img_width, img_height))
    if pred_corners is None:
        return {
            "detected": False,
            "corner_mae_px": float(diag),
            "corner_rmse_px": float(diag),
            "corner_max_px": float(diag),
            "corner_error_pct": 100.0,
            "iou": 0.0,
            "success_strict": False,
        }

    p = order_corners(pred_corners)
    g = order_corners(gt_corners)
    dists = np.linalg.norm(p - g, axis=1)

    mae_px = float(np.mean(dists))
    rmse_px = float(np.sqrt(np.mean(dists ** 2)))
    max_px = float(np.max(dists))
    err_pct = (mae_px / max(diag, 1.0)) * 100.0

    # Hitung IoU poligon pada kanvas terskala agar cepat dan akurat
    scale = 450.0 / max(float(img_width), 1.0)
    cw = max(1, int(round(img_width * scale)))
    ch = max(1, int(round(img_height * scale)))

    mask_p = np.zeros((ch, cw), dtype=np.uint8)
    mask_g = np.zeros((ch, cw), dtype=np.uint8)
    cv2.fillPoly(mask_p, [(p * scale).astype(np.int32)], 1)
    cv2.fillPoly(mask_g, [(g * scale).astype(np.int32)], 1)

    inter = float(np.sum((mask_p & mask_g) > 0))
    union = float(np.sum((mask_p | mask_g) > 0))
    iou = inter / max(union, 1.0)

    is_success = (iou >= success_iou_thresh) or (err_pct <= success_err_pct_thresh and iou >= 0.72)

    return {
        "detected": True,
        "corner_mae_px": round(mae_px, 2),
        "corner_rmse_px": round(rmse_px, 2),
        "corner_max_px": round(max_px, 2),
        "corner_error_pct": round(err_pct, 3),
        "iou": round(iou, 4),
        "success_strict": bool(is_success),
    }


def compute_readability_metrics(scanned_img: Optional[np.ndarray]) -> Dict[str, float]:
    """Mengukur metrik kualitas keterbacaan hasil scan (kontras Michelson & rasio piksel latar putih)."""
    if scanned_img is None:
        return {"contrast_std": 0.0, "white_bg_ratio": 0.0, "sharpness_lap_var": 0.0}
    gray = cv2.cvtColor(scanned_img, cv2.COLOR_BGR2GRAY) if scanned_img.ndim == 3 else scanned_img
    # Resize ke lebar 800 untuk konsistensi ukuran Laplace variance
    h, w = gray.shape[:2]
    if w != 800:
        gray = cv2.resize(gray, (800, max(1, int(round(h * 800.0 / w)))), interpolation=cv2.INTER_AREA)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    contrast_std = float(np.std(gray))
    white_bg_ratio = float(np.mean(gray > 200))
    return {
        "contrast_std": round(contrast_std, 2),
        "white_bg_ratio": round(white_bg_ratio, 4),
        "sharpness_lap_var": round(lap_var, 2),
    }
