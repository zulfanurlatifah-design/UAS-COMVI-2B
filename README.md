# Final Project Computer Vision — P01: Automatic Document Scanner

Proyek ini mengimplementasikan sistem **Automatic Document Scanner** berbasis *Computer Vision* (Python, OpenCV, NumPy, Matplotlib, Pillow, Streamlit) untuk mendeteksi batas dokumen dari foto berkondisi bervariasi, melakukan koreksi perspektif (*perspective transform*), serta meningkatkan keterbacaan teks melalui normalisasi bayangan dan *adaptive thresholding*.

**Judul Laporan:** Automatic Document Scanner Berbasis Multi-Strategi Deteksi Batas, Koreksi Perspektif, dan Adaptive Thresholding

## Informasi Proyek

| Keterangan | Detail |
| :--- | :--- |
| **Mata Kuliah** | Computer Vision |
| **Dosen Pengampu** | Elysa Nensy Irawan, S.Si., M.Si. |
| **Program Studi** | Mekatronika dan Kecerdasan Buatan |
| **Kampus** | Kampus di Purwakarta, Universitas Pendidikan Indonesia |
| **Tahun** | 2026 |
| **Kelompok** | Kelompok 2 |
| **Repositori** | [github.com/zulfanurlatifah-design/UAS-COMVI-2B](https://github.com/zulfanurlatifah-design/UAS-COMVI-2B) |

## Anggota Kelompok

| No | Nama Lengkap | NIM |
| :-: | :--- | :---: |
| 1 | Zulfa Nurlatifah | `2401346` |
| 2 | Muhamad Rifai Ayatulloh | `2400789` |
| 3 | Arya Adimanggala | `2403676` |
| 4 | Muhammad Ganesh Alifadito | `2406123` |
| 5 | Dhavin Radithya Dhuha | `2404287` |

## Pembagian Tugas

Setiap anggota memegang satu modul kode utama, satu bagian *dataset*/pengujian/dokumentasi, dan satu bab laporan, sehingga beban kerja terbagi merata. Seluruh anggota juga ikut meninjau dan menguji hasil kerja satu sama lain.

| No | Nama | Modul Kode | Data, Pengujian & Dokumentasi | Bab Laporan |
| :-: | :--- | :--- | :--- | :--- |
| 1 | **Zulfa Nurlatifah** | `src/scanner.py` (deteksi sudut multi-strategi berbasis *edge/contour*, *thresholding*, dan operasi morfologi beserta mekanisme *fallback*; pengurutan 4 titik sudut; *perspective transform*/*warp*; integrasi seluruh tahap *pipeline*), `src/config.py` (definisi *preset* dan parameter kalibrasi) | Perancangan diagram alur *pipeline*, pengujian integrasi *pipeline* pada 36 citra, pembuatan visualisasi hasil (`results/images/corners/`, `before_after/`, `scanned/`), penulisan dan penyuntingan akhir `report/laporan.pdf`, penyusunan `README.md`, serta pembuatan repositori dan pengunggahan (*upload*/*push*) seluruh berkas proyek ke GitHub | Abstrak, Pendahuluan, Landasan Teori, Metodologi *Pipeline* (deteksi sudut & transformasi perspektif) |
| 2 | **Muhamad Rifai Ayatulloh** | `src/evaluation.py` (perhitungan Corner MAE, RMSE, dan error sebagai % diagonal; Polygon IoU antara prediksi dan *ground truth*; Success Rate dengan ambang batas tertentu; pengukuran Runtime per citra), `src/experiments.py` (skrip eksperimen wajib untuk membandingkan metode/filter/*threshold* secara otomatis dan pembangkit grafik) | Menjalankan eksperimen pada 36 citra, menghasilkan `results/metrics.csv`, membuat grafik perbandingan di `results/images/experiments/`, menganalisis tabel metrik per kondisi (latar, pencahayaan, sudut pengambilan), serta menyusun tabel dan grafik hasil untuk laporan dan presentasi | Hasil & Analisis Evaluasi Kuantitatif, Pembahasan |
| 3 | **Arya Adimanggala** | Skrip pendukung anotasi *ground truth* (pemilihan 4 titik sudut dokumen dan penyimpanan ke format JSON), serta skrip pemeriksaan kelengkapan dan kesesuaian nama berkas *dataset* dengan anotasi | Perancangan skema variasi *dataset* (2 dokumen x 3 latar x 2 pencahayaan x 3 sudut), pengambilan dan kurasi 36 foto (`dataset/raw/`), penamaan berkas yang konsisten, anotasi *ground truth* 4 titik sudut (`dataset/annotations/corners_gt.json`), pengujian dan pendokumentasian kasus gagal beserta penyebabnya, serta penyusunan galeri analisis kegagalan di `results/images/experiments/` | Dataset, Skema Pengambilan Data, Analisis Kegagalan |
| 4 | **Muhammad Ganesh Alifadito** | Fungsi *preprocessing* dan *enhancement* pada `src/scanner.py`: koreksi pencahayaan (Auto-Gamma), peningkatan kontras lokal (CLAHE), *spatial filtering* (Gaussian, Median, Bilateral), normalisasi bayangan (*shadow removal*), serta *thresholding* (Global Manual, Global Otsu, Adaptive Mean, Adaptive Gaussian) dan *enhanced color* untuk hasil scan berwarna | Kalibrasi parameter tiap *preset* di `src/config.py` (*Low-Light*, *Latar Putih*, *Latar Kayu*, *Sudut Miring*, *Scan Berwarna*), eksperimen perbandingan filter dan *threshold* pada kondisi cahaya berbeda, pemilihan metode terbaik berdasarkan keterbacaan teks, serta penyiapan contoh gambar perbandingan untuk laporan dan menu "Komparasi Filter & Threshold" | *Preprocessing*, *Spatial Filtering* & *Adaptive Thresholding* |
| 5 | **Dhavin Radithya Dhuha** | `src/main.py` (program CLI dengan mode `experiments`, `scan`, dan `batch`), `src/app.py` (aplikasi web Streamlit dengan 4 menu: Dashboard Pemindai, Komparasi Filter & Threshold, Evaluasi Kuantitatif, Galeri & Analisis Kegagalan, termasuk fitur unggah foto, pemilihan *preset*, *slider* parameter, dan penyesuaian 4 sudut manual), `run_web.bat`, `requirements.txt` | Pengujian CLI dan aplikasi web pada berbagai kondisi input, pencatatan dan pelaporan *bug* ke anggota terkait, pembuatan video demo (`demo/demo.mp4`), serta penyusunan slide presentasi 10 slide (`presentation/presentasi.pdf`) | Implementasi Aplikasi, Kesimpulan & Saran, Penutup |

## Struktur Folder

```text
UAS-COMVI-2B/
├── README.md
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
│   └── laporan.pdf           # Laporan proyek (15 halaman)
├── presentation/
│   └── presentasi.pdf        # Slide presentasi (10 slide)
└── demo/
    └── demo.mp4              # Video demonstrasi pipeline & aplikasi
```

## Cara Menjalankan Program

### 0. Persiapan

```bash
git clone https://github.com/zulfanurlatifah-design/UAS-COMVI-2B.git
cd UAS-COMVI-2B
pip install -r requirements.txt
```

### 1. Menjalankan Aplikasi Web (Untuk Demo & Penggunaan Interaktif)
Cukup klik dua kali file `run_web.bat`, **atau** jalankan melalui terminal di dalam folder proyek:

```bash
python -m streamlit run src/app.py
```

Setelah dijalankan, browser akan terbuka otomatis di `http://localhost:8501` dengan 4 menu utama di sidebar:
1. **Dashboard Pemindai**: Uji langsung pada 36 foto dataset atau unggah foto baru, pilih *preset* kalibrasi (*Low-Light*, *Latar Putih*, *Latar Kayu*, *Sudut Miring*, *Scan Berwarna*), ubah slider parameter di sidebar, atau aktifkan *Sesuaikan 4 Sudut Manual*.
2. **Komparasi Filter & Threshold**: Bandingkan *Gaussian vs Median vs Bilateral* serta *Global Manual vs Global Otsu vs Adaptive Mean vs Adaptive Gaussian vs Enhanced Color* secara berdampingan.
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
