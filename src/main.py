"""Entry point program CLI untuk Proyek P01 — Automatic Document Scanner."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

# Pastikan root proyek berada di sys.path saat dijalankan sebagai skrip langsung
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CALIBRATION_PRESETS, ScannerCalibration
from src.experiments import run_all_experiments
from src.scanner import load_image_exif_safe, scan_document


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="P01 Automatic Document Scanner — Pemindai Dokumen Otomatis dengan Koreksi Perspektif"
    )
    parser.add_argument(
        "--mode",
        choices=["experiments", "scan", "batch"],
        default="experiments",
        help="Mode eksekusi: 'experiments' (evaluasi lengkap 36 citra + grafik), 'scan' (1 citra), atau 'batch'.",
    )
    parser.add_argument("--input", type=str, default="", help="Path citra input untuk mode 'scan'.")
    parser.add_argument("--output", type=str, default="results/scan_output.jpg", help="Path output untuk mode 'scan'.")
    parser.add_argument(
        "--preset",
        type=str,
        default="Optimal Multi-Calibrated (Default)",
        choices=list(CALIBRATION_PRESETS.keys()),
        help="Preset kalibrasi yang digunakan.",
    )
    parser.add_argument("--filter", type=str, default="", choices=["", "gaussian", "median", "bilateral"])
    parser.add_argument(
        "--threshold",
        type=str,
        default="",
        choices=["", "adaptive_gaussian", "adaptive_mean", "global_otsu", "global_manual", "enhanced_color"],
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    cal: ScannerCalibration = CALIBRATION_PRESETS[args.preset]
    if args.filter:
        cal.filter_type = args.filter
    if args.threshold:
        cal.threshold_mode = args.threshold

    if args.mode == "scan":
        if not args.input:
            parser.error("--input wajib diisi saat --mode scan")
        in_path = Path(args.input)
        bgr = load_image_exif_safe(in_path)
        res = scan_document(bgr, cal)
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if res.scanned is not None:
            cv2.imwrite(str(out_path), res.scanned)
        cv2.imwrite(str(out_path.with_name(out_path.stem + "_corners" + out_path.suffix)), res.corner_overlay)
        print(
            json.dumps(
                {
                    "input": str(in_path),
                    "success": res.success,
                    "strategy": res.strategy_used,
                    "confidence": round(res.confidence, 4),
                    "runtime_ms": round(res.runtime_ms, 2),
                    "output": str(out_path),
                },
                indent=2,
            )
        )
        return

    if args.mode == "batch":
        raw_dir = PROJECT_ROOT / "dataset" / "raw"
        out_dir = PROJECT_ROOT / "results" / "images"
        (out_dir / "corners").mkdir(parents=True, exist_ok=True)
        (out_dir / "scanned").mkdir(parents=True, exist_ok=True)
        files = sorted(raw_dir.glob("*.jpg"))
        ok_count = 0
        for f in files:
            bgr = load_image_exif_safe(f)
            res = scan_document(bgr, cal)
            ok_count += int(res.success)
            cv2.imwrite(str(out_dir / "corners" / f"{f.stem}_corners.jpg"), res.corner_overlay)
            if res.scanned is not None:
                cv2.imwrite(str(out_dir / "scanned" / f"{f.stem}_scanned.jpg"), res.scanned)
            print(f"[{f.name}] ok={res.success} strat={res.strategy_used} conf={res.confidence:.3f} ms={res.runtime_ms:.1f}")
        print(f"Batch selesai: {ok_count}/{len(files)} berhasil dipindai.")
        return

    # Default: mode == "experiments"
    print("Menjalankan seluruh eksperimen kuantitatif & visualisasi P01...")
    summary = run_all_experiments(PROJECT_ROOT)
    print(json.dumps(summary, indent=2))
    print(f"\nSelesai! Hasil tersimpan di: {PROJECT_ROOT / 'results'}")


if __name__ == "__main__":
    main()
