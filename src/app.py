"""Aplikasi Web Interaktif Streamlit untuk Proyek P01 — Automatic Document Scanner."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CALIBRATION_PRESETS, ScannerCalibration, parse_dataset_filename
from src.evaluation import compute_corner_metrics, compute_readability_metrics, load_ground_truth
from src.scanner import enhance_and_threshold, load_image_exif_safe, scan_document


st.set_page_config(
    page_title="Automatic Document Scanner — Kelompok 2",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Styling dashboard modern: sidebar indigo gelap, kanvas terang, kartu statistik berwarna
st.markdown(
    """
    <style>
    /* Kanvas utama */
    .stApp {
        background-color: #f6f7fb;
        color: #1e293b;
    }
    .block-container {
        padding-top: 3.25rem;
        padding-bottom: 2.5rem;
        padding-left: 2rem;
        padding-right: 2rem;
    }

    /* Sidebar menu bergaya indigo gelap seperti referensi */
    [data-testid="stSidebar"] {
        background-color: #281e6d;
        border-right: none;
    }
    [data-testid="stSidebar"] * {
        color: #f1f5f9;
    }
    [data-testid="stSidebar"] .stSelectbox label,
    [data-testid="stSidebar"] .stSlider label,
    [data-testid="stSidebar"] .stCheckbox label,
    [data-testid="stSidebar"] .stRadio label {
        color: #e2e8f0 !important;
        font-size: 0.86rem;
    }
    [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background-color: rgba(255, 255, 255, 0.12) !important;
        border: 1px solid rgba(255, 255, 255, 0.22) !important;
        border-radius: 10px !important;
        color: #ffffff !important;
    }
    [data-testid="stSidebar"] [data-baseweb="select"] svg {
        fill: #ffffff !important;
    }
    [data-testid="stSidebar"] details {
        background-color: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(255, 255, 255, 0.14);
        border-radius: 10px;
        margin-bottom: 0.45rem;
        padding: 0.1rem 0.35rem;
    }
    [data-testid="stSidebar"] summary {
        color: #ffffff !important;
        font-weight: 600;
        font-size: 0.88rem;
    }

    /* Menu navigasi radio di sidebar */
    [data-testid="stSidebar"] div[role="radiogroup"] {
        gap: 6px;
    }
    [data-testid="stSidebar"] div[role="radiogroup"] label {
        background-color: transparent;
        padding: 8px 12px;
        border-radius: 10px;
        transition: background-color 0.15s ease;
        margin: 0;
        width: 100%;
    }
    [data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        background-color: rgba(255, 255, 255, 0.12);
    }
    [data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"],
    [data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
        background-color: rgba(255, 255, 255, 0.20) !important;
        font-weight: 700;
    }

    /* Brand header di sidebar */
    .sidebar-brand {
        padding: 0.25rem 0.2rem 0.9rem 0.2rem;
        border-bottom: 1px solid rgba(255, 255, 255, 0.16);
        margin-bottom: 0.9rem;
    }
    .sidebar-brand-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #ffffff;
        margin: 0;
    }
    .sidebar-brand-sub {
        font-size: 0.78rem;
        color: #cbd5e1;
        margin: 2px 0 0 0;
    }
    .sidebar-section-label {
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #a5b4fc !important;
        margin: 0.75rem 0 0.35rem 0;
    }

    /* Header halaman utama */
    .dash-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 10px;
        margin-bottom: 1.1rem;
    }
    .dash-title {
        font-size: 1.65rem;
        font-weight: 700;
        color: #1e293b;
        margin: 0;
    }
    .dash-subtitle {
        font-size: 0.9rem;
        color: #64748b;
        margin: 2px 0 0 0;
    }
    .dash-pill {
        background: #281e6d;
        color: #ffffff;
        padding: 7px 16px;
        border-radius: 10px;
        font-size: 0.84rem;
        font-weight: 600;
    }

    /* Quick Stats Cards (4 warna seperti referensi) */
    .stat-card {
        border-radius: 14px;
        padding: 1rem 1.15rem;
        color: #ffffff;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.06);
        margin-bottom: 0.9rem;
    }
    .stat-purple { background: linear-gradient(135deg, #a78bfa, #8b5cf6); }
    .stat-teal   { background: linear-gradient(135deg, #2dd4bf, #06b6d4); }
    .stat-green  { background: linear-gradient(135deg, #86efac, #4ade80); color: #064e3b; }
    .stat-green .stat-label, .stat-green .stat-sub { color: #065f46; }
    .stat-coral  { background: linear-gradient(135deg, #fda4af, #f87171); }
    .stat-label {
        font-size: 0.78rem;
        font-weight: 600;
        opacity: 0.92;
        margin-bottom: 4px;
    }
    .stat-value {
        font-size: 1.55rem;
        font-weight: 800;
        line-height: 1.15;
    }
    .stat-sub {
        font-size: 0.76rem;
        opacity: 0.9;
        margin-top: 4px;
    }

    /* Kartu konten putih & panel kanan */
    .white-card {
        background: #ffffff;
        border: 1px solid #e8ecf4;
        border-radius: 14px;
        padding: 1rem 1.15rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
        margin-bottom: 0.9rem;
    }
    .right-panel-card {
        background: #faf8f5;
        border: 1px solid #ede9e0;
        border-radius: 14px;
        padding: 1.1rem 1.2rem;
        margin-bottom: 0.9rem;
    }
    .right-panel-banner {
        background: #281e6d;
        color: #ffffff;
        border-radius: 12px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.9rem;
    }
    .diag-row {
        display: flex;
        justify-content: space-between;
        padding: 7px 10px;
        background: #ffffff;
        border: 1px solid #eceef4;
        border-radius: 8px;
        margin-bottom: 6px;
        font-size: 0.85rem;
    }
    .diag-key { color: #64748b; font-weight: 500; }
    .diag-val { color: #1e293b; font-weight: 700; }

    /* Sembunyikan menu/footer bawaan Streamlit agar bersih */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _to_rgb(img: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if img is None:
        return None
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _encode_png(img: np.ndarray) -> bytes:
    rgb = _to_rgb(img)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return buf.tobytes() if ok else b""


@st.cache_data
def _load_gt_cached() -> dict:
    return load_ground_truth(PROJECT_ROOT / "dataset" / "annotations" / "corners_gt.json")


@st.cache_data
def _load_metrics_cached() -> Optional[pd.DataFrame]:
    p = PROJECT_ROOT / "results" / "metrics.csv"
    if p.exists():
        return pd.read_csv(p)
    return None


@st.cache_data
def _load_summary_cached() -> Optional[dict]:
    p = PROJECT_ROOT / "results" / "summary_metrics.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


def _render_stat_card(col, label: str, value: str, sub: str, variant: str) -> None:
    with col:
        st.markdown(
            f"""
            <div class="stat-card {variant}">
                <div class="stat-label">{label}</div>
                <div class="stat-value">{value}</div>
                <div class="stat-sub">{sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_header(title: str, subtitle: str, badge: str = "Kelompok 2 • P01") -> None:
    st.markdown(
        f"""
        <div class="dash-header">
            <div>
                <div class="dash-title">{title}</div>
                <div class="dash-subtitle">{subtitle}</div>
            </div>
            <div class="dash-pill">{badge}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_sidebar() -> tuple[str, ScannerCalibration]:
    """Membangun menu navigasi utama dan panel kalibrasi parameter di sidebar."""
    st.sidebar.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-brand-title">Document Scanner</div>
            <div class="sidebar-brand-sub">Computer Vision • Kelompok 2</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.markdown('<div class="sidebar-section-label">Menu Utama</div>', unsafe_allow_html=True)
    menu = st.sidebar.radio(
        "Navigasi",
        [
            "Dashboard Pemindai",
            "Komparasi Filter & Threshold",
            "Evaluasi Kuantitatif (36 Citra)",
            "Galeri & Analisis Kegagalan",
        ],
        label_visibility="collapsed",
    )

    st.sidebar.markdown('<div class="sidebar-section-label">Kalibrasi Pipeline</div>', unsafe_allow_html=True)
    preset_name = st.sidebar.selectbox("Preset Skenario", list(CALIBRATION_PRESETS.keys()))
    cal = copy.deepcopy(CALIBRATION_PRESETS[preset_name])

    with st.sidebar.expander("1. Skala & Pencahayaan", expanded=False):
        cal.process_width = st.slider("Lebar Pemrosesan (px)", 480, 1080, int(cal.process_width), 40)
        cal.auto_gamma = st.checkbox("Auto-Gamma (Low-Light)", value=cal.auto_gamma)
        cal.gamma = st.slider("Gamma Manual", 0.35, 1.80, float(cal.gamma), 0.05)
        cal.use_clahe = st.checkbox("Aktifkan CLAHE", value=cal.use_clahe)
        cal.clahe_clip_limit = st.slider("CLAHE Clip Limit", 1.0, 6.0, float(cal.clahe_clip_limit), 0.2)
        cal.clahe_grid_size = st.slider("CLAHE Grid Size", 4, 16, int(cal.clahe_grid_size), 2)

    with st.sidebar.expander("2. Filtering Spasial", expanded=False):
        cal.filter_type = st.selectbox(
            "Metode Filtering",
            ["gaussian", "median", "bilateral"],
            index=["gaussian", "median", "bilateral"].index(cal.filter_type),
        )
        cal.filter_ksize = st.select_slider("Kernel Size Filter", options=[3, 5, 7, 9, 11], value=int(cal.filter_ksize))
        if cal.filter_type == "gaussian":
            cal.gaussian_sigma = st.slider("Gaussian Sigma (0 = auto)", 0.0, 4.0, float(cal.gaussian_sigma), 0.2)
        cal.morph_close_ksize = st.select_slider(
            "Morph Close Kernel", options=[3, 5, 7, 9, 11, 13, 15, 17], value=int(cal.morph_close_ksize)
        )

    with st.sidebar.expander("3. Deteksi Tepi & Kontur", expanded=False):
        cal.edge_mode = st.selectbox(
            "Strategi Deteksi Batas",
            ["multi_calibrated", "canny_auto", "canny_fixed"],
            index=["multi_calibrated", "canny_auto", "canny_fixed"].index(cal.edge_mode),
        )
        if cal.edge_mode == "canny_fixed":
            cal.canny_low = st.slider("Canny Low Threshold", 10, 180, int(cal.canny_low), 5)
            cal.canny_high = st.slider("Canny High Threshold", 40, 300, int(cal.canny_high), 5)
        else:
            cal.auto_canny_sigma = st.slider("Auto-Canny Sigma", 0.10, 0.70, float(cal.auto_canny_sigma), 0.03)
        cal.edge_dilate_iter = st.slider("Iterasi Dilasi Tepi", 0, 5, int(cal.edge_dilate_iter), 1)
        cal.edge_close_ksize = st.select_slider("Kernel Close Tepi", options=[3, 5, 7, 9], value=int(cal.edge_close_ksize))
        cal.min_area_ratio = st.slider("Min Rasio Luas", 0.05, 0.40, float(cal.min_area_ratio), 0.01)
        cal.max_area_ratio = st.slider("Max Rasio Luas", 0.60, 0.98, float(cal.max_area_ratio), 0.02)

    with st.sidebar.expander("4. Perspective & Aspek", expanded=False):
        cal.output_aspect_mode = st.selectbox(
            "Mode Aspek Output",
            ["auto", "a4_portrait", "a4_landscape"],
            index=["auto", "a4_portrait", "a4_landscape"].index(cal.output_aspect_mode),
        )
        if cal.output_aspect_mode != "auto":
            cal.output_dpi_width = st.slider("Lebar Output A4 (px)", 800, 2000, int(cal.output_dpi_width), 40)

    with st.sidebar.expander("5. Thresholding & Hasil", expanded=True):
        modes = ["adaptive_gaussian", "adaptive_mean", "global_otsu", "global_manual", "enhanced_color"]
        cal.threshold_mode = st.selectbox("Metode Thresholding", modes, index=modes.index(cal.threshold_mode))
        cal.shadow_removal = st.checkbox("Shadow Removal", value=cal.shadow_removal)
        if cal.threshold_mode == "global_manual":
            cal.global_thresh_value = st.slider("Nilai Ambang Global (T)", 30, 220, int(cal.global_thresh_value), 2)
        elif cal.threshold_mode in ("adaptive_gaussian", "adaptive_mean"):
            cal.adaptive_block_size = st.select_slider(
                "Block Size Adaptive", options=[11, 15, 19, 25, 29, 35, 45, 55], value=int(cal.adaptive_block_size)
            )
            cal.adaptive_c = st.slider("Konstanta C Adaptive", 2, 25, int(cal.adaptive_c), 1)
        elif cal.threshold_mode == "enhanced_color":
            cal.sharpen_amount = st.slider("Ketajaman (Unsharp)", 0.0, 1.0, float(cal.sharpen_amount), 0.05)

    return menu, cal


def _load_active_image(dataset_files: list[Path]) -> tuple[str, Optional[np.ndarray], Optional[dict]]:
    raw_dir = PROJECT_ROOT / "dataset" / "raw"
    col_src1, col_src2 = st.columns([1.1, 1.9])
    with col_src1:
        source_mode = st.radio("Sumber Citra:", ["Dataset Uji (36 Foto)", "Unggah Foto Sendiri"], horizontal=True)
    selected_name = ""
    bgr_input: Optional[np.ndarray] = None
    meta: Optional[dict] = None

    if source_mode == "Dataset Uji (36 Foto)" and dataset_files:
        names = [f.name for f in dataset_files]
        with col_src2:
            selected_name = st.selectbox(
                "Pilih Foto Dataset:", names, index=names.index("1PGA.jpg") if "1PGA.jpg" in names else 0
            )
        bgr_input = load_image_exif_safe(raw_dir / selected_name)
        meta = parse_dataset_filename(selected_name)
    else:
        with col_src2:
            up = st.file_uploader("Unggah gambar dokumen (.jpg / .jpeg / .png)", type=["jpg", "jpeg", "png"])
        if up is not None:
            pil_img = ImageOps.exif_transpose(Image.open(up))
            bgr_input = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
            selected_name = up.name
    return selected_name, bgr_input, meta


def render_dashboard_page(cal: ScannerCalibration, dataset_files: list[Path], gt_data: dict) -> None:
    _render_header(
        "Dashboard Pemindai Dokumen",
        "Deteksi batas multi-strategi, koreksi perspektif, dan adaptive thresholding",
    )

    main_col, side_col = st.columns([2.25, 0.95], gap="large")

    with main_col:
        selected_name, bgr_input, meta = _load_active_image(dataset_files)
        if bgr_input is None:
            st.info("Pilih foto dari dataset atau unggah gambar dokumen untuk memulai pemindaian.")
            return

        h_orig, w_orig = bgr_input.shape[:2]
        auto_res = scan_document(bgr_input, cal)

        use_manual = st.checkbox("Sesuaikan 4 Sudut Manual (jika hasil deteksi otomatis meleset)", value=False)
        if use_manual:
            init_pts = (
                auto_res.corners
                if auto_res.corners is not None
                else np.array(
                    [[w_orig * 0.2, h_orig * 0.2], [w_orig * 0.8, h_orig * 0.2], [w_orig * 0.8, h_orig * 0.8], [w_orig * 0.2, h_orig * 0.8]],
                    dtype=np.float32,
                )
            )
            st.caption(
                "Geser posisi masing-masing sudut dalam persen (0% = ujung kiri/atas, 100% = ujung kanan/bawah). "
                "Tata letak di bawah mengikuti posisi 4 sudut kertas pada foto."
            )
            reset_key = f"reset_corners_{selected_name}"
            if st.button("Reset ke Posisi Deteksi Otomatis", key=reset_key):
                for k in ["tl_x", "tl_y", "tr_x", "tr_y", "bl_x", "bl_y", "br_x", "br_y"]:
                    st.session_state.pop(f"{selected_name}_{k}", None)

            def _pct_x(px: float) -> float:
                return float(np.clip(round(px / max(w_orig - 1, 1) * 100.0, 1), 0.0, 100.0))

            def _pct_y(py: float) -> float:
                return float(np.clip(round(py / max(h_orig - 1, 1) * 100.0, 1), 0.0, 100.0))

            row_top_l, row_top_r = st.columns(2)
            with row_top_l:
                st.markdown("**Sudut Kiri Atas**")
                tl_xp = st.slider("Kiri → Kanan (%)", 0.0, 100.0, _pct_x(init_pts[0][0]), 0.5, key=f"{selected_name}_tl_x")
                tl_yp = st.slider("Atas → Bawah (%)", 0.0, 100.0, _pct_y(init_pts[0][1]), 0.5, key=f"{selected_name}_tl_y")
            with row_top_r:
                st.markdown("**Sudut Kanan Atas**")
                tr_xp = st.slider("Kiri → Kanan (%)", 0.0, 100.0, _pct_x(init_pts[1][0]), 0.5, key=f"{selected_name}_tr_x")
                tr_yp = st.slider("Atas → Bawah (%)", 0.0, 100.0, _pct_y(init_pts[1][1]), 0.5, key=f"{selected_name}_tr_y")

            row_bot_l, row_bot_r = st.columns(2)
            with row_bot_l:
                st.markdown("**Sudut Kiri Bawah**")
                bl_xp = st.slider("Kiri → Kanan (%)", 0.0, 100.0, _pct_x(init_pts[3][0]), 0.5, key=f"{selected_name}_bl_x")
                bl_yp = st.slider("Atas → Bawah (%)", 0.0, 100.0, _pct_y(init_pts[3][1]), 0.5, key=f"{selected_name}_bl_y")
            with row_bot_r:
                st.markdown("**Sudut Kanan Bawah**")
                br_xp = st.slider("Kiri → Kanan (%)", 0.0, 100.0, _pct_x(init_pts[2][0]), 0.5, key=f"{selected_name}_br_x")
                br_yp = st.slider("Atas → Bawah (%)", 0.0, 100.0, _pct_y(init_pts[2][1]), 0.5, key=f"{selected_name}_br_y")

            manual_pts = np.array(
                [
                    [tl_xp / 100.0 * (w_orig - 1), tl_yp / 100.0 * (h_orig - 1)],
                    [tr_xp / 100.0 * (w_orig - 1), tr_yp / 100.0 * (h_orig - 1)],
                    [br_xp / 100.0 * (w_orig - 1), br_yp / 100.0 * (h_orig - 1)],
                    [bl_xp / 100.0 * (w_orig - 1), bl_yp / 100.0 * (h_orig - 1)],
                ],
                dtype=np.float32,
            )
            res = scan_document(bgr_input, cal, manual_corners=manual_pts)
        else:
            res = auto_res

        # Quick Stats Row (4 warna seperti referensi)
        gt_entry = gt_data.get(selected_name)
        s_cols = st.columns(4)
        if gt_entry is not None:
            cm = compute_corner_metrics(res.corners, np.array(gt_entry["corners"], dtype=np.float32), w_orig, h_orig)
            _render_stat_card(s_cols[0], "Status Deteksi", "BERHASIL" if cm["success_strict"] else "PARSIAL", res.strategy_used, "stat-purple")
            _render_stat_card(s_cols[1], "Polygon IoU", f"{cm['iou']:.3f}", f"Confidence {res.confidence:.2f}", "stat-teal")
            _render_stat_card(s_cols[2], "Corner MAE", f"{cm['corner_mae_px']:.1f} px", f"Error {cm['corner_error_pct']:.2f}% diag", "stat-green")
            _render_stat_card(s_cols[3], "Waktu Proses", f"{res.runtime_ms:.0f} ms", f"{w_orig} x {h_orig} px", "stat-coral")
        else:
            _render_stat_card(s_cols[0], "Status Deteksi", "BERHASIL" if res.success else "GAGAL", res.strategy_used, "stat-purple")
            _render_stat_card(s_cols[1], "Confidence", f"{res.confidence:.2f}", "Skor poligon kandidat", "stat-teal")
            _render_stat_card(s_cols[2], "Filter Aktif", cal.filter_type.upper(), f"Kernel {cal.filter_ksize}x{cal.filter_ksize}", "stat-green")
            _render_stat_card(s_cols[3], "Waktu Proses", f"{res.runtime_ms:.0f} ms", f"{w_orig} x {h_orig} px", "stat-coral")

        # Kartu Before vs After
        col_left, col_right = st.columns(2)
        with col_left:
            st.markdown('<div class="white-card"><b>Citra Asli + Deteksi 4 Sudut</b></div>', unsafe_allow_html=True)
            st.image(_to_rgb(res.corner_overlay), use_container_width=True)
        with col_right:
            st.markdown(f'<div class="white-card"><b>Hasil Scan Akhir ({cal.threshold_mode})</b></div>', unsafe_allow_html=True)
            if res.scanned is not None:
                st.image(_to_rgb(res.scanned), use_container_width=True)
            else:
                st.error("Batas dokumen gagal dideteksi. Coba ganti preset atau aktifkan penyesuaian manual.")

        st.markdown("#### Tahapan Pemrosesan Citra")
        stage_cols = st.columns(6)
        stages = [
            ("1. Input", res.original_bgr),
            ("2. Grayscale", res.gray),
            (f"3. {cal.filter_type.title()}", res.filtered),
            ("4. Edge Map", res.edges),
            ("5. Corner", res.corner_overlay),
            ("6. Warped", res.warped_bgr),
        ]
        for col, (st_lbl, st_img) in zip(stage_cols, stages):
            with col:
                st.caption(st_lbl)
                if st_img is not None:
                    st.image(_to_rgb(st_img), use_container_width=True)

    with side_col:
        st.markdown(
            f"""
            <div class="right-panel-card">
                <div style="font-size:1.05rem; font-weight:700; color:#1e293b; margin-bottom:4px;">Ringkasan Citra</div>
                <div style="font-size:0.84rem; color:#64748b; margin-bottom:10px;">
                    Berkas aktif: <b>{selected_name}</b>
                </div>
                <div class="right-panel-banner">
                    <div style="font-size:0.75rem; opacity:0.85;">Strategi Terpilih</div>
                    <div style="font-size:1.05rem; font-weight:700;">{res.strategy_used}</div>
                </div>
                <div class="diag-row"><span class="diag-key">Luminansi Rata-rata</span><span class="diag-val">{res.diagnostics.get('mean_luminance', 0):.1f}</span></div>
                <div class="diag-row"><span class="diag-key">Effective Gamma</span><span class="diag-val">{res.diagnostics.get('effective_gamma', 1.0):.2f}</span></div>
                <div class="diag-row"><span class="diag-key">Preprocess</span><span class="diag-val">{res.stage_timings_ms.get('preprocess_ms', 0):.1f} ms</span></div>
                <div class="diag-row"><span class="diag-key">Deteksi Batas</span><span class="diag-val">{res.stage_timings_ms.get('detect_ms', 0):.1f} ms</span></div>
                <div class="diag-row"><span class="diag-key">Perspective Warp</span><span class="diag-val">{res.stage_timings_ms.get('warp_ms', 0):.1f} ms</span></div>
                <div class="diag-row"><span class="diag-key">Enhancement</span><span class="diag-val">{res.stage_timings_ms.get('enhance_ms', 0):.1f} ms</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if meta is not None:
            st.markdown(
                f"""
                <div class="right-panel-card">
                    <div style="font-size:0.95rem; font-weight:700; color:#1e293b; margin-bottom:8px;">Atribut Sampel</div>
                    <div class="diag-row"><span class="diag-key">Dokumen</span><span class="diag-val">{meta['doc_label']}</span></div>
                    <div class="diag-row"><span class="diag-key">Latar</span><span class="diag-val">{meta['bg_label']}</span></div>
                    <div class="diag-row"><span class="diag-key">Cahaya</span><span class="diag-val">{meta['light_label']}</span></div>
                    <div class="diag-row"><span class="diag-key">Sudut</span><span class="diag-val">{meta['angle_label']}</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        if res.scanned is not None:
            st.download_button(
                "Unduh Hasil Scan (PNG)",
                data=_encode_png(res.scanned),
                file_name=f"{Path(selected_name).stem}_scanned.png",
                mime="image/png",
                use_container_width=True,
            )


def render_comparison_page(cal: ScannerCalibration, dataset_files: list[Path], gt_data: dict) -> None:
    _render_header(
        "Komparasi Filter & Thresholding",
        "Perbandingan langsung metode spatial filtering dan binerisasi pada citra aktif",
    )
    selected_name, bgr_input, _ = _load_active_image(dataset_files)
    if bgr_input is None:
        st.info("Pilih foto atau unggah gambar untuk menjalankan komparasi.")
        return

    h_orig, w_orig = bgr_input.shape[:2]
    gt_entry = gt_data.get(selected_name)
    res = scan_document(bgr_input, cal)

    st.markdown("#### A. Perbandingan Filtering (Gaussian vs Median vs Bilateral)")
    f_cols = st.columns(3)
    for col, ftype in zip(f_cols, ["gaussian", "median", "bilateral"]):
        cal_f = copy.deepcopy(cal)
        cal_f.filter_type = ftype
        res_f = scan_document(bgr_input, cal_f)
        with col:
            st.markdown(f"**{ftype.upper()}** — `{res_f.runtime_ms:.0f} ms` | conf `{res_f.confidence:.2f}`")
            if gt_entry is not None:
                cm_f = compute_corner_metrics(res_f.corners, np.array(gt_entry["corners"], dtype=np.float32), w_orig, h_orig)
                st.caption(f"IoU: {cm_f['iou']:.3f} | Corner MAE: {cm_f['corner_mae_px']:.1f} px ({cm_f['corner_error_pct']:.2f}%)")
            st.image(_to_rgb(res_f.corner_overlay), caption="Deteksi Sudut", use_container_width=True)
            st.image(_to_rgb(res_f.edges), caption="Peta Tepi", use_container_width=True)

    st.markdown("---")
    st.markdown("#### B. Perbandingan 5 Metode Thresholding")
    if res.warped_bgr is not None:
        t_modes = [
            ("Global Manual (T=127)", "global_manual", False),
            ("Global Otsu", "global_otsu", False),
            ("Adaptive Mean (+Shadow)", "adaptive_mean", True),
            ("Adaptive Gaussian (+Shadow)", "adaptive_gaussian", True),
            ("Enhanced Color", "enhanced_color", True),
        ]
        t_cols = st.columns(5)
        for col, (lbl, tmode, srem) in zip(t_cols, t_modes):
            cal_t = copy.deepcopy(cal)
            cal_t.threshold_mode = tmode
            cal_t.shadow_removal = srem
            out_t = enhance_and_threshold(res.warped_bgr, cal_t)
            rm = compute_readability_metrics(out_t)
            with col:
                st.markdown(f"**{lbl}**")
                st.caption(f"Std={rm['contrast_std']:.1f} | Putih={rm['white_bg_ratio']*100:.1f}%")
                st.image(_to_rgb(out_t), use_container_width=True)
    else:
        st.info("Dokumen belum berhasil di-warp dengan parameter aktif.")


def render_evaluation_page() -> None:
    _render_header(
        "Evaluasi Kuantitatif (36 Citra)",
        "Rekapitulasi metrik IoU, Corner Error, Runtime, dan grafik hasil eksperimen",
    )
    df = _load_metrics_cached()
    summary = _load_summary_cached()
    if df is None or summary is None:
        st.warning("Jalankan `python src/main.py --mode experiments` untuk menghasilkan `results/metrics.csv`.")
        return

    g_sum = summary["by_experiment"]["gaussian_multi"]
    m_sum = summary["by_experiment"]["median_multi"]
    b_sum = summary["by_experiment"]["baseline_canny_fixed"]

    k_cols = st.columns(4)
    _render_stat_card(k_cols[0], "Success Rate (Gaussian)", f"{g_sum['success_rate_pct']:.1f}%", f"+{g_sum['success_rate_pct'] - b_sum['success_rate_pct']:.1f}% vs Baseline", "stat-purple")
    _render_stat_card(k_cols[1], "Success Rate (Median)", f"{m_sum['success_rate_pct']:.1f}%", f"Mean IoU {m_sum['mean_iou']:.3f}", "stat-teal")
    _render_stat_card(k_cols[2], "Corner Error (Gaussian)", f"{g_sum['mean_corner_err_pct']:.2f}%", f"MAE {g_sum['mean_corner_mae_px']:.1f} px", "stat-green")
    _render_stat_card(k_cols[3], "Runtime (Gaussian)", f"{g_sum['mean_runtime_ms']:.0f} ms", f"Baseline {b_sum['mean_runtime_ms']:.0f} ms", "stat-coral")

    exp_dir = PROJECT_ROOT / "results" / "images" / "experiments"
    for chart_name, cap in [
        ("exp1_filter_comparison.png", "Perbandingan Filtering & Kalibrasi (Gaussian vs Median vs Baseline)"),
        ("exp2_condition_breakdown.png", "Performa Berdasarkan Latar (H/M/P), Pencahayaan (G/T), dan Sudut (A/B/C)"),
        ("exp3_threshold_comparison.png", "Perbandingan Global vs Adaptive Thresholding pada Citra Low-Light"),
    ]:
        cp = exp_dir / chart_name
        if cp.exists():
            st.image(str(cp), caption=cap, use_container_width=True)

    st.subheader("Tabel Lengkap results/metrics.csv")
    c1, c2 = st.columns(2)
    with c1:
        exp_filter = st.multiselect("Filter Eksperimen:", sorted(df["experiment"].unique()), default=["gaussian_multi", "median_multi"])
    with c2:
        bg_filter = st.multiselect("Filter Latar:", ["H", "M", "P"], default=["H", "M", "P"])
    df_view = df[df["experiment"].isin(exp_filter) & df["bg_code"].isin(bg_filter)]
    st.dataframe(df_view, use_container_width=True, height=420)


def render_gallery_page() -> None:
    _render_header(
        "Galeri & Analisis Kegagalan",
        "Visualisasi pipeline lengkap dan inspeksi panel Before/After per sampel",
    )
    exp_dir = PROJECT_ROOT / "results" / "images" / "experiments"
    for img_name, cap in [
        ("exp4_pipeline_showcase.png", "Tahapan Pipeline Lengkap pada Sampel Latar Putih Low-Light (1PGA)"),
        ("exp5_failure_analysis.png", "Analisis Keberhasilan vs Kasus Sulit (Putih-di-atas-Putih)"),
    ]:
        p = exp_dir / img_name
        if p.exists():
            st.image(str(p), caption=cap, use_container_width=True)

    ba_dir = PROJECT_ROOT / "results" / "images" / "before_after"
    ba_files = sorted(ba_dir.glob("*_compare.jpg"))
    if ba_files:
        chosen_ba = st.selectbox("Inspeksi Panel Before/After per Citra:", [f.name for f in ba_files])
        st.image(str(ba_dir / chosen_ba), use_container_width=True)


def main() -> None:
    menu, cal = build_sidebar()
    raw_dir = PROJECT_ROOT / "dataset" / "raw"
    dataset_files = sorted(raw_dir.glob("*.jpg"))
    gt_data = _load_gt_cached()

    if menu == "Dashboard Pemindai":
        render_dashboard_page(cal, dataset_files, gt_data)
    elif menu == "Komparasi Filter & Threshold":
        render_comparison_page(cal, dataset_files, gt_data)
    elif menu == "Evaluasi Kuantitatif (36 Citra)":
        render_evaluation_page()
    elif menu == "Galeri & Analisis Kegagalan":
        render_gallery_page()


if __name__ == "__main__":
    main()
