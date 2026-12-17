"""Eksperimen kuantitatif & visualisasi hasil untuk Proyek P01 Automatic Document Scanner."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Any

import cv2
import numpy as np

from src.config import ScannerCalibration, parse_dataset_filename
from src.evaluation import compute_corner_metrics, compute_readability_metrics, load_ground_truth
from src.scanner import load_image_exif_safe, scan_document, enhance_and_threshold, order_corners


def _ensure_dirs(results_dir: Path) -> Dict[str, Path]:
    dirs = {
        "root": results_dir,
        "before_after": results_dir / "images" / "before_after",
        "corners": results_dir / "images" / "corners",
        "scanned": results_dir / "images" / "scanned",
        "experiments": results_dir / "images" / "experiments",
        "videos": results_dir / "videos",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def _make_before_after_panel(
    orig_bgr: np.ndarray,
    corner_overlay: np.ndarray,
    warped_bgr: np.ndarray | None,
    scanned: np.ndarray | None,
    title: str,
) -> np.ndarray:
    """Membuat panel 4-kolom (Asli | Deteksi Sudut | Warp | Hasil Scan) berukuran seragam."""
    target_h, target_w = 640, 360

    def _fit(im: np.ndarray | None, label: str) -> np.ndarray:
        if im is None:
            canvas = np.full((target_h, target_w, 3), 40, dtype=np.uint8)
            cv2.putText(canvas, "Gagal Deteksi", (65, target_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (80, 80, 255), 2)
        else:
            if im.ndim == 2:
                im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
            canvas = cv2.resize(im, (target_w, target_h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(canvas, (0, 0), (target_w, 34), (20, 24, 33), -1)
        cv2.putText(canvas, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
        return canvas

    p1 = _fit(orig_bgr, f"1. Asli ({title})")
    p2 = _fit(corner_overlay, "2. Deteksi 4 Sudut")
    p3 = _fit(warped_bgr, "3. Perspective Warp")
    p4 = _fit(scanned, "4. Adaptive Scan")
    return np.hstack([p1, p2, p3, p4])


def run_all_experiments(project_root: str | Path) -> Dict[str, Any]:
    """Menjalankan eksperimen lengkap P01 pada 36 foto, menyimpan metrics.csv, citra hasil, dan grafik."""
    root = Path(project_root)
    raw_dir = root / "dataset" / "raw"
    gt_path = root / "dataset" / "annotations" / "corners_gt.json"
    results_dir = root / "results"
    dirs = _ensure_dirs(results_dir)

    gt_data = load_ground_truth(gt_path)
    image_files = sorted(raw_dir.glob("*.jpg"))
    if not image_files:
        raise FileNotFoundError(f"Tidak ada file .jpg di {raw_dir}")

    configs: Dict[str, ScannerCalibration] = {
        "gaussian_multi": ScannerCalibration(filter_type="gaussian", filter_ksize=5, edge_mode="multi_calibrated"),
        "median_multi": ScannerCalibration(filter_type="median", filter_ksize=5, edge_mode="multi_calibrated"),
        "baseline_canny_fixed": ScannerCalibration(
            use_clahe=False,
            auto_gamma=False,
            filter_type="gaussian",
            filter_ksize=5,
            edge_mode="canny_fixed",
            canny_low=75,
            canny_high=200,
        ),
    }

    rows: List[Dict[str, Any]] = []
    thresh_rows: List[Dict[str, Any]] = []

    # Simpan data sampel untuk visualisasi laporan
    sample_pipeline: Dict[str, Any] = {}
    sample_failure: List[Dict[str, Any]] = []
    sample_thresh_images: Dict[str, Dict[str, np.ndarray]] = {}
    thresh_sample_names = {"1HGA.jpg", "1PGA.jpg", "2MGA.jpg", "1HTA.jpg"}

    for img_path in image_files:
        fname = img_path.name
        meta = parse_dataset_filename(fname)
        bgr = load_image_exif_safe(img_path)
        h, w = bgr.shape[:2]
        gt_entry = gt_data.get(fname)
        gt_corners = np.array(gt_entry["corners"], dtype=np.float32) if gt_entry else None

        for exp_name, cal in configs.items():
            res = scan_document(bgr, cal)
            if gt_corners is not None:
                c_metrics = compute_corner_metrics(res.corners, gt_corners, w, h)
            else:
                c_metrics = {
                    "detected": res.success,
                    "corner_mae_px": 0.0,
                    "corner_rmse_px": 0.0,
                    "corner_max_px": 0.0,
                    "corner_error_pct": 0.0,
                    "iou": 1.0 if res.success else 0.0,
                    "success_strict": res.success,
                }
            r_metrics = compute_readability_metrics(res.scanned)

            row = {
                "filename": fname,
                "experiment": exp_name,
                "doc_code": meta["doc_code"],
                "bg_code": meta["bg_code"],
                "light_code": meta["light_code"],
                "angle_code": meta["angle_code"],
                "filter_type": cal.filter_type,
                "edge_mode": cal.edge_mode,
                "strategy_used": res.strategy_used,
                "confidence": round(res.confidence, 4),
                "runtime_ms": round(res.runtime_ms, 2),
                "preprocess_ms": round(res.stage_timings_ms.get("preprocess_ms", 0.0), 2),
                "detect_ms": round(res.stage_timings_ms.get("detect_ms", 0.0), 2),
                "warp_ms": round(res.stage_timings_ms.get("warp_ms", 0.0), 2),
                "enhance_ms": round(res.stage_timings_ms.get("enhance_ms", 0.0), 2),
                **c_metrics,
                **r_metrics,
            }
            rows.append(row)

            # Simpan output visual utama dari konfigurasi terbaik ("gaussian_multi")
            if exp_name == "gaussian_multi":
                cv2.imwrite(str(dirs["corners"] / f"{img_path.stem}_corners.jpg"), res.corner_overlay)
                if res.scanned is not None:
                    cv2.imwrite(str(dirs["scanned"] / f"{img_path.stem}_scanned.jpg"), res.scanned)
                panel = _make_before_after_panel(res.original_bgr, res.corner_overlay, res.warped_bgr, res.scanned, img_path.stem)
                cv2.imwrite(str(dirs["before_after"] / f"{img_path.stem}_compare.jpg"), panel)

                if fname == "1PGA.jpg":
                    sample_pipeline = {
                        "original": res.original_bgr,
                        "gray": res.gray,
                        "filtered": res.filtered,
                        "edges": res.edges,
                        "corners": res.corner_overlay,
                        "warped": res.warped_bgr,
                        "scanned": res.scanned,
                    }
                if fname in ("1HGC.jpg", "1PGC.jpg", "2MGA.jpg", "1PTA.jpg", "2PGB.jpg", "2PTC.jpg"):
                    sample_failure.append(
                        {
                            "name": img_path.stem,
                            "overlay": res.corner_overlay,
                            "iou": c_metrics["iou"],
                            "err_pct": c_metrics["corner_error_pct"],
                            "ok": c_metrics["success_strict"],
                        }
                    )

        # Eksperimen Thresholding (Global vs Adaptive) pada dokumen hasil warp menggunakan GT corners
        if gt_corners is not None:
            pts_ord = order_corners(gt_corners)
            w_gt = int(round(max(np.linalg.norm(pts_ord[1] - pts_ord[0]), np.linalg.norm(pts_ord[2] - pts_ord[3]))))
            h_gt = int(round(max(np.linalg.norm(pts_ord[3] - pts_ord[0]), np.linalg.norm(pts_ord[2] - pts_ord[1]))))
            dst = np.array([[0, 0], [w_gt - 1, 0], [w_gt - 1, h_gt - 1], [0, h_gt - 1]], dtype=np.float32)
            H_gt = cv2.getPerspectiveTransform(pts_ord, dst)
            warped_gt = cv2.warpPerspective(bgr, H_gt, (w_gt, h_gt), flags=cv2.INTER_CUBIC)

            thresh_modes = [
                ("global_manual", ScannerCalibration(threshold_mode="global_manual", global_thresh_value=127, shadow_removal=False)),
                ("global_otsu", ScannerCalibration(threshold_mode="global_otsu", shadow_removal=False)),
                ("adaptive_mean", ScannerCalibration(threshold_mode="adaptive_mean", shadow_removal=True)),
                ("adaptive_gaussian", ScannerCalibration(threshold_mode="adaptive_gaussian", shadow_removal=True)),
                ("enhanced_color", ScannerCalibration(threshold_mode="enhanced_color", shadow_removal=True)),
            ]
            if fname in thresh_sample_names:
                sample_thresh_images[img_path.stem] = {"warped": warped_gt}

            for t_name, t_cal in thresh_modes:
                out_t = enhance_and_threshold(warped_gt, t_cal)
                rm = compute_readability_metrics(out_t)
                thresh_rows.append(
                    {
                        "filename": fname,
                        "light_code": meta["light_code"],
                        "bg_code": meta["bg_code"],
                        "threshold_mode": t_name,
                        **rm,
                    }
                )
                if fname in thresh_sample_names:
                    sample_thresh_images[img_path.stem][t_name] = out_t

    # Tulis metrics.csv
    csv_path = results_dir / "metrics.csv"
    fieldnames = list(rows[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Hitung ringkasan statistik eksak
    summary = _compute_summary(rows, thresh_rows)
    (results_dir / "summary_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Generate grafik Matplotlib jika tersedia
    _generate_plots(summary, rows, sample_pipeline, sample_failure, sample_thresh_images, dirs["experiments"])
    return summary


def _agg_rows(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(sub)
    if n == 0:
        return {}
    return {
        "n": n,
        "detect_rate_pct": round(100.0 * sum(1 for r in sub if r["detected"]) / n, 2),
        "success_rate_pct": round(100.0 * sum(1 for r in sub if r["success_strict"]) / n, 2),
        "mean_iou": round(float(np.mean([r["iou"] for r in sub])), 4),
        "mean_corner_mae_px": round(float(np.mean([r["corner_mae_px"] for r in sub])), 2),
        "mean_corner_err_pct": round(float(np.mean([r["corner_error_pct"] for r in sub])), 3),
        "median_corner_err_pct": round(float(np.median([r["corner_error_pct"] for r in sub])), 3),
        "mean_runtime_ms": round(float(np.mean([r["runtime_ms"] for r in sub])), 1),
    }


def _compute_summary(rows: List[Dict[str, Any]], thresh_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_exp: Dict[str, Any] = {}
    for exp in ("gaussian_multi", "median_multi", "baseline_canny_fixed"):
        sub = [r for r in rows if r["experiment"] == exp]
        by_exp[exp] = _agg_rows(sub)

    # Breakdown pada gaussian_multi dan median_multi per kondisi
    breakdown: Dict[str, Dict[str, Any]] = {}
    for exp in ("gaussian_multi", "median_multi", "baseline_canny_fixed"):
        sub_e = [r for r in rows if r["experiment"] == exp]
        breakdown[exp] = {
            "by_bg": {k: _agg_rows([r for r in sub_e if r["bg_code"] == k]) for k in ("H", "M", "P")},
            "by_light": {k: _agg_rows([r for r in sub_e if r["light_code"] == k]) for k in ("G", "T")},
            "by_angle": {k: _agg_rows([r for r in sub_e if r["angle_code"] == k]) for k in ("A", "B", "C")},
            "by_doc": {k: _agg_rows([r for r in sub_e if r["doc_code"] == k]) for k in ("1", "2")},
        }

    thresh_summary: Dict[str, Any] = {}
    for mode in ("global_manual", "global_otsu", "adaptive_mean", "adaptive_gaussian", "enhanced_color"):
        sub_t = [r for r in thresh_rows if r["threshold_mode"] == mode]
        if sub_t:
            thresh_summary[mode] = {
                "n": len(sub_t),
                "mean_contrast_std": round(float(np.mean([r["contrast_std"] for r in sub_t])), 2),
                "mean_white_bg_ratio": round(float(np.mean([r["white_bg_ratio"] for r in sub_t])), 4),
                "mean_sharpness_lap_var": round(float(np.mean([r["sharpness_lap_var"] for r in sub_t])), 1),
                "low_light_white_bg_ratio": round(
                    float(np.mean([r["white_bg_ratio"] for r in sub_t if r["light_code"] == "G"])), 4
                ),
            }

    return {
        "total_images": len({r["filename"] for r in rows}),
        "by_experiment": by_exp,
        "breakdown": breakdown,
        "thresholding": thresh_summary,
    }


def _generate_plots(
    summary: Dict[str, Any],
    rows: List[Dict[str, Any]],
    sample_pipeline: Dict[str, Any],
    sample_failure: List[Dict[str, Any]],
    sample_thresh_images: Dict[str, Dict[str, np.ndarray]],
    exp_dir: Path,
) -> None:
    """Membuat grafik kuantitatif dan panel visual eksperimen menggunakan Matplotlib."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cbd5e1", "axes.linewidth": 0.8})

    # 1. Exp 1: Perbandingan Gaussian vs Median vs Baseline Canny Fixed
    exps = ["baseline_canny_fixed", "gaussian_multi", "median_multi"]
    labels = ["Baseline\n(Canny Fixed)", "Gaussian\n(Multi-Calibrated)", "Median\n(Multi-Calibrated)"]
    succ = [summary["by_experiment"][e]["success_rate_pct"] for e in exps]
    ious = [summary["by_experiment"][e]["mean_iou"] * 100.0 for e in exps]
    errs = [summary["by_experiment"][e]["mean_corner_err_pct"] for e in exps]
    rts = [summary["by_experiment"][e]["mean_runtime_ms"] for e in exps]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=220)
    colors = ["#94a3b8", "#2563eb", "#0d9488"]

    b0 = axes[0].bar(labels, succ, color=colors, width=0.55)
    axes[0].set_title("Success Rate (%) [IoU >= 0.80]", fontweight="bold")
    axes[0].set_ylim(0, 108)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(b0, succ):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 2.0, f"{val:.1f}%", ha="center", fontweight="bold")

    b1 = axes[1].bar(labels, errs, color=colors, width=0.55)
    axes[1].set_title("Mean Corner Error (% Diagonal)", fontweight="bold")
    axes[1].set_ylim(0, max(errs) * 1.28 + 1)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(b1, errs):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + max(errs) * 0.03, f"{val:.2f}%", ha="center", fontweight="bold")

    b2 = axes[2].bar(labels, rts, color=colors, width=0.55)
    axes[2].set_title("Mean Runtime (ms / citra)", fontweight="bold")
    axes[2].set_ylim(0, max(rts) * 1.25 + 50)
    axes[2].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(b2, rts):
        axes[2].text(bar.get_x() + bar.get_width() / 2, val + max(rts) * 0.03, f"{val:.0f} ms", ha="center", fontweight="bold")

    plt.suptitle("Eksperimen 1: Perbandingan Filtering & Kalibrasi Deteksi Batas Dokumen (36 Citra)", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(exp_dir / "exp1_filter_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 2. Exp 2: Breakdown per Latar (H/M/P), Pencahayaan (G/T), dan Sudut (A/B/C)
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.4), dpi=220)
    bd_g = summary["breakdown"]["gaussian_multi"]
    bd_m = summary["breakdown"]["median_multi"]
    bd_b = summary["breakdown"]["baseline_canny_fixed"]

    def _plot_grouped(ax, key: str, cats: List[str], cat_names: List[str], title: str):
        x = np.arange(len(cats))
        w_bar = 0.25
        v_b = [bd_b[key][c]["success_rate_pct"] for c in cats]
        v_g = [bd_g[key][c]["success_rate_pct"] for c in cats]
        v_m = [bd_m[key][c]["success_rate_pct"] for c in cats]
        ax.bar(x - w_bar, v_b, w_bar, label="Baseline Canny", color="#94a3b8")
        ax.bar(x, v_g, w_bar, label="Gaussian Multi", color="#2563eb")
        ax.bar(x + w_bar, v_m, w_bar, label="Median Multi", color="#0d9488")
        ax.set_xticks(x)
        ax.set_xticklabels(cat_names, fontsize=9)
        ax.set_ylim(0, 114)
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        for xi, vg, vm in zip(x, v_g, v_m):
            ax.text(xi, vg + 2, f"{vg:.0f}%", ha="center", fontsize=8, fontweight="bold", color="#1e3a8a")
            ax.text(xi + w_bar, vm + 2, f"{vm:.0f}%", ha="center", fontsize=8, fontweight="bold", color="#115e59")

    _plot_grouped(axes[0], "by_bg", ["H", "M", "P"], ["Hitam (H)", "Kayu (M)", "Putih (P)"], "Success Rate per Latar")
    _plot_grouped(axes[1], "by_light", ["G", "T"], ["Gelap (G)", "Terang (T)"], "Success Rate per Pencahayaan")
    _plot_grouped(axes[2], "by_angle", ["A", "B", "C"], ["Sudut A", "Sudut B", "Sudut C"], "Success Rate per Sudut Miring")
    axes[2].legend(loc="lower right", fontsize=8)
    plt.suptitle("Eksperimen 2: Pengaruh Variasi Latar, Pencahayaan Rendah, dan Sudut Kemiringan", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(exp_dir / "exp2_condition_breakdown.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 3. Exp 3: Perbandingan Global vs Adaptive Thresholding (visual + metrik)
    if sample_thresh_images:
        chosen_key = "1PGA" if "1PGA" in sample_thresh_images else next(iter(sample_thresh_images))
        imgs_t = sample_thresh_images[chosen_key]
        modes_order = [
            ("warped", "1. Warped Asli"),
            ("global_manual", "2. Global Manual\n(T=127)"),
            ("global_otsu", "3. Global Otsu"),
            ("adaptive_mean", "4. Adaptive Mean\n(+Shadow Norm)"),
            ("adaptive_gaussian", "5. Adaptive Gaussian\n(+Shadow Norm)"),
            ("enhanced_color", "6. Enhanced Color"),
        ]
        fig, axes = plt.subplots(1, 6, figsize=(15, 4.2), dpi=200)
        for ax, (mk, mtitle) in zip(axes, modes_order):
            im = imgs_t[mk]
            if im.ndim == 2:
                ax.imshow(im, cmap="gray")
            else:
                ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            ax.set_title(mtitle, fontsize=9, fontweight="bold")
            ax.axis("off")
        plt.suptitle(f"Eksperimen 3: Perbandingan Global vs Adaptive Thresholding pada Citra Low-Light ({chosen_key})", fontsize=11.5, fontweight="bold")
        plt.tight_layout()
        plt.savefig(exp_dir / "exp3_threshold_comparison.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    # 4. Exp 4: Visualisasi Tahapan Pipeline pada 1PGA
    if sample_pipeline:
        stages = [
            ("original", "1. Input Asli"),
            ("gray", "2. Grayscale"),
            ("filtered", "3. CLAHE + Filter"),
            ("edges", "4. Edges (Canny)"),
            ("corners", "5. Deteksi 4 Sudut"),
            ("warped", "6. Perspective Warp"),
            ("scanned", "7. Adaptive Scan"),
        ]
        fig, axes = plt.subplots(1, 7, figsize=(16, 3.8), dpi=200)
        for ax, (sk, stitle) in zip(axes, stages):
            im = sample_pipeline[sk]
            if im.ndim == 2:
                ax.imshow(im, cmap="gray")
            else:
                ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            ax.set_title(stitle, fontsize=9, fontweight="bold")
            ax.axis("off")
        plt.suptitle("Visualisasi Tahapan Pipeline Automatic Document Scanner (Sampel 1PGA — Latar Putih Low-Light)", fontsize=11.5, fontweight="bold")
        plt.tight_layout()
        plt.savefig(exp_dir / "exp4_pipeline_showcase.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    # 5. Exp 5: Analisis Keberhasilan vs Kegagalan
    if sample_failure:
        fig, axes = plt.subplots(1, len(sample_failure), figsize=(2.6 * len(sample_failure), 4.4), dpi=200)
        if len(sample_failure) == 1:
            axes = [axes]
        for ax, item in zip(axes, sample_failure):
            ax.imshow(cv2.cvtColor(item["overlay"], cv2.COLOR_BGR2RGB))
            status = "BERHASIL" if item["ok"] else "GAGAL/PARSIAL"
            color = "#15803d" if item["ok"] else "#b91c1c"
            ax.set_title(f"{item['name']}\n{status} (IoU={item['iou']:.2f})", fontsize=9, fontweight="bold", color=color)
            ax.axis("off")
        plt.suptitle("Analisis Keberhasilan (1HGC, 1PGC, 2MGA) vs Kasus Sulit Putih-di-atas-Putih (1PTA, 2PGB, 2PTC)", fontsize=11, fontweight="bold")
        plt.tight_layout()
        plt.savefig(exp_dir / "exp5_failure_analysis.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
