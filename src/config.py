"""Konfigurasi dan preset kalibrasi untuk P01 Automatic Document Scanner."""

from dataclasses import dataclass, asdict
from typing import Dict, Any, Tuple


@dataclass
class ScannerCalibration:
    """Parameter kalibrasi lengkap untuk pipeline pemindaian dokumen."""

    # 1. Skala pemrosesan & koreksi pencahayaan
    process_width: int = 720
    use_clahe: bool = True
    clahe_clip_limit: float = 2.5
    clahe_grid_size: int = 8
    gamma: float = 1.0  # < 1.0 menerangkan area gelap, 1.0 = auto/netral
    auto_gamma: bool = True

    # 2. Filtering (Eksperimen wajib: Gaussian vs Median)
    filter_type: str = "gaussian"  # "gaussian" | "median" | "bilateral"
    filter_ksize: int = 5
    gaussian_sigma: float = 0.0
    morph_close_ksize: int = 9  # Menekan teks internal sebelum deteksi tepi

    # 3. Edge Detection & Contour Calibration
    edge_mode: str = "multi_calibrated"  # "canny_fixed" | "canny_auto" | "multi_calibrated"
    canny_low: int = 50
    canny_high: int = 150
    auto_canny_sigma: float = 0.33
    edge_dilate_iter: int = 2
    edge_close_ksize: int = 5
    min_area_ratio: float = 0.12
    max_area_ratio: float = 0.92
    approx_eps_min: float = 0.015
    approx_eps_max: float = 0.065

    # 4. Perspective Transform Calibration
    output_aspect_mode: str = "auto"  # "auto" | "a4_portrait" | "a4_landscape"
    output_dpi_width: int = 1240  # Dipakai bila aspect mode A4 atau normalisasi resolusi

    # 5. Thresholding & Enhancement (Eksperimen wajib: Global vs Adaptive)
    threshold_mode: str = "adaptive_gaussian"  # "global_otsu" | "global_manual" | "adaptive_gaussian" | "adaptive_mean" | "enhanced_color"
    global_thresh_value: int = 127
    adaptive_block_size: int = 25
    adaptive_c: int = 11
    shadow_removal: bool = True
    sharpen_amount: float = 0.35

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# Preset kalibrasi siap pakai untuk berbagai kondisi pengambilan foto (untuk Web UI & CLI)
CALIBRATION_PRESETS: Dict[str, ScannerCalibration] = {
    "Optimal Multi-Calibrated (Default)": ScannerCalibration(),
    "Pencahayaan Rendah (Low-Light / Gelap)": ScannerCalibration(
        use_clahe=True,
        clahe_clip_limit=3.5,
        auto_gamma=True,
        gamma=0.75,
        filter_type="median",
        filter_ksize=5,
        edge_mode="multi_calibrated",
        edge_dilate_iter=2,
        threshold_mode="adaptive_gaussian",
        adaptive_block_size=29,
        adaptive_c=9,
        shadow_removal=True,
    ),
    "Latar Putih / Berkerut (Low-Contrast)": ScannerCalibration(
        use_clahe=True,
        clahe_clip_limit=2.0,
        auto_gamma=True,
        filter_type="gaussian",
        filter_ksize=7,
        morph_close_ksize=13,
        edge_mode="multi_calibrated",
        edge_dilate_iter=3,
        edge_close_ksize=7,
        threshold_mode="adaptive_gaussian",
        adaptive_block_size=25,
        adaptive_c=11,
        shadow_removal=True,
    ),
    "Latar Kayu / Bertekstur": ScannerCalibration(
        use_clahe=True,
        clahe_clip_limit=2.2,
        filter_type="median",
        filter_ksize=7,
        morph_close_ksize=11,
        edge_mode="multi_calibrated",
        edge_dilate_iter=2,
        threshold_mode="adaptive_gaussian",
        adaptive_block_size=25,
        adaptive_c=12,
        shadow_removal=True,
    ),
    "Sudut Miring Ekstrem (Perspektif Kuat)": ScannerCalibration(
        use_clahe=True,
        clahe_clip_limit=2.8,
        filter_type="gaussian",
        filter_ksize=5,
        edge_mode="multi_calibrated",
        edge_dilate_iter=2,
        approx_eps_max=0.075,
        output_aspect_mode="a4_portrait",
        threshold_mode="adaptive_gaussian",
        shadow_removal=True,
    ),
    "Scan Berwarna Bersih (Logo & Teks)": ScannerCalibration(
        threshold_mode="enhanced_color",
        shadow_removal=True,
        sharpen_amount=0.45,
    ),
}


def parse_dataset_filename(filename: str) -> Dict[str, str]:
    """Memecah kode nama file dataset (misal '2PGC.jpg') menjadi atribut eksperimen."""
    stem = filename.rsplit(".", 1)[0].upper()
    if len(stem) >= 4 and stem[0] in ("1", "2"):
        doc_map = {"1": "Dokumen 1 (LPJ Teks Padat)", "2": "Dokumen 2 (Cover Logo)"}
        bg_map = {"H": "Hitam (Kontras Tinggi)", "M": "Motif Kayu (Tekstur)", "P": "Putih (Kontras Rendah)"}
        light_map = {"G": "Gelap (Low-Light)", "T": "Terang (Normal)"}
        angle_map = {"A": "Sudut A (Tegak/Ringan)", "B": "Sudut B (Miring Sedang)", "C": "Sudut C (Miring Ekstrem)"}
        return {
            "doc_code": stem[0],
            "doc_label": doc_map.get(stem[0], stem[0]),
            "bg_code": stem[1],
            "bg_label": bg_map.get(stem[1], stem[1]),
            "light_code": stem[2],
            "light_label": light_map.get(stem[2], stem[2]),
            "angle_code": stem[3],
            "angle_label": angle_map.get(stem[3], stem[3]),
        }
    return {
        "doc_code": "X",
        "doc_label": "Custom",
        "bg_code": "X",
        "bg_label": "Custom",
        "light_code": "X",
        "light_label": "Custom",
        "angle_code": "X",
        "angle_label": "Custom",
    }
