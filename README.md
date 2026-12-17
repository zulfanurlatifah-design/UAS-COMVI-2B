# Final Project Computer Vision — P01: Automatic Document Scanner

Proyek ini mengimplementasikan sistem **Automatic Document Scanner** berbasis *Computer Vision* (Python, OpenCV, NumPy, Matplotlib, Pillow, Streamlit) untuk mendeteksi batas dokumen dari foto berkondisi bervariasi, melakukan koreksi perspektif (*perspective transform*), serta meningkatkan keterbacaan teks melalui normalisasi bayangan dan *adaptive thresholding*.

## Struktur Folder

```text
FinalProject_Kelompok2/
├── requirements.txt          # Dependensi Python
├── run_web.bat               # Launcher sekali klik untuk Web App Streamlit (Windows)
├── src/
│   ├── main.py               # Entry point program CLI
│   ├── app.py                # Aplikasi Web interaktif (Streamlit) untuk demo & kalibrasi
│   ├── config.py             # Preset & parameter kalibrasi pipeline
│   ├── scanner.py            # Core pipeline: preprocessing, deteksi sudut multi-strategi, warp, enhancement
│   ├── evaluation.py         # Metrik Corner MAE/RMSE/% Diagonal, Polygon IoU, Success Rate, Runtime
│   └── experiments.py        # Skrip eksperimen wajib & pembangkit grafik/metrics.csv
├── dataset/
│   ├── raw/                  # 36 foto dokumen asli (2 dokumen x 3 latar x 2 cahaya x 3 sudut)
│   └── annotations/
│       └── corners_gt.json   # Anotasi ground truth 4 titik sudut untuk 36 foto
├── results/
│   ├── images/
│   │   ├── before_after/     # Perbandingan 4 tahap (Asli | Sudut | Warp | Scan) untuk 36 foto
│   │   ├── corners/          # Visualisasi 4 corner dan poligon batas dokumen
│   │   ├── scanned/          # Hasil scan akhir terkoreksi perspektif
│   │   └── experiments/      # Grafik perbandingan & analisis kegagalan
│   └── metrics.csv           # Tabel evaluasi kuantitatif seluruh 36 foto & metode
├── report/
│   └── laporan.pdf           # Laporan proyek (11 halaman)
├── presentation/
│   └── presentasi.pdf        # Slide presentasi (8 menit)
└── demo/
    ├── demo.mp4              # Video demonstrasi pipeline & aplikasi
    └── DEMO_SCRIPT.md        # Naskah panduan demo 4 menit
```

## Cara Menjalankan Program

### 1. Menjalankan Aplikasi Web (Untuk Demo & Penggunaan Interaktif)
Cukup klik dua kali file `run_web.bat`, **atau** jalankan melalui terminal di dalam folder proyek:

```bash
python -m streamlit run src/app.py
```

Setelah dijalankan, browser akan terbuka otomatis di `http://localhost:8501` dengan 4 tab utama:
1. **Pemindai & Kalibrasi**: Uji langsung pada 36 foto dataset atau unggah foto baru, pilih *preset* kalibrasi (*Low-Light*, *Latar Putih*, *Latar Kayu*, *Sudut Miring*, *Scan Berwarna*), ubah slider parameter di sidebar, atau aktifkan *Fine-Tuning 4 Sudut Manual*.
2. **Komparasi Filter & Thresholding**: Bandingkan *Gaussian vs Median vs Bilateral* serta *Global Manual vs Global Otsu vs Adaptive Mean vs Adaptive Gaussian vs Enhanced Color* secara berdampingan.
3. **Evaluasi Kuantitatif (36 Citra)**: Tampilkan metrik `results/metrics.csv` dan grafik eksperimen.
4. **Galeri & Analisis Kegagalan**: Inspeksi visual seluruh 36 citra sebelum vs sesudah.

### 2. Menjalankan Program CLI (`src/main.py`)
- **Menjalankan seluruh eksperimen & menghasilkan ulang `results/metrics.csv` dan grafik:**
  ```bash
  python src/main.py --mode experiments
  ```
- **Memindai satu foto tertentu:**
  ```bash
  python src/main.py --mode scan --input dataset/raw/1PGA.jpg --output results/test_scan.png
  ```
- **Memindai seluruh folder `dataset/raw/` secara batch:**
  ```bash
  python src/main.py --mode batch
  ```

> **Catatan Environment Python:** Jika menggunakan Python dengan `matplotlib` terpasang (atau setelah `pip install -r requirements.txt`), mode `experiments` juga menghasilkan seluruh grafik `.png` di `results/images/experiments/`.

