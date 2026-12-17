# Naskah Demonstrasi Aplikasi (Durasi: 4 Menit)

**Persiapan sebelum demo:**
1. Buka terminal di folder `FinalProject_Kelompok2/` atau klik dua kali `run_web.bat`.
2. Pastikan aplikasi web terbuka di `http://localhost:8501`.

---

## Alur Demo (4 Menit)

### Menit 0:00 – 0:45 | Pengenalan Antarmuka & Dataset
- Tunjukkan Tab **Pemindai & Kalibrasi** pada `src/app.py`.
- Jelaskan bahwa dataset terdiri dari **36 foto** (`2 dokumen × 3 latar [Hitam, Kayu, Putih] × 2 pencahayaan [Gelap, Terang] × 3 sudut [A, B, C]`).
- Pilih **`1HGC.jpg`** (Latar Hitam, Low-Light, Sudut Miring C). Tunjukkan bahwa sistem langsung mendeteksi 4 sudut (`TL, TR, BR, BL`) dengan **IoU = 1.000** dan meluruskan perspektifnya menjadi hasil scan bersih.

### Menit 0:45 – 1:45 | Tantangan Latar Putih & Low-Light + Kalibrasi Sidebar
- Pilih **`1PGA.jpg`** (Latar Putih Berkerut + Low-Light).
- Tunjukkan **6 Tahapan Pipeline** di bagian bawah Tab 1 (`Input -> Grayscale -> Gaussian + CLAHE -> Edges -> Deteksi 4 Sudut -> Warped Color -> Adaptive Scan`).
- Jelaskan peran **Auto-Gamma + CLAHE** untuk mengangkat kontras area gelap dan **Hough Line Quad + Morphological Close** untuk menyatukan tepi kertas meski latar kain berkerut.
- Ubah mode thresholding di sidebar dari `adaptive_gaussian` ke `enhanced_color` untuk menunjukkan logo HIMATRONIKA-AI tetap berwarna tajam di atas kertas putih bersih.

### Menit 1:45 – 2:45 | Eksperimen Wajib di Tab Komparasi
- Pindah ke Tab **Komparasi Filter & Thresholding**.
- Bagian A: Tunjukkan perbandingan **Gaussian vs Median vs Bilateral** pada citra aktif (perbandingan peta tepi, IoU, dan runtime).
- Bagian B: Tunjukkan perbandingan **5 mode thresholding** berdampingan pada `1PGA.jpg`:
  - **Global Manual (T=127)** gagal total (hitam semua di low-light).
  - **Global Otsu** menghitamkan bagian bawah yang berbayang.
  - **Adaptive Gaussian (+Shadow Norm)** menghasilkan teks tajam dengan latar putih bersih merata.

### Menit 2:45 – 3:30 | Evaluasi Kuantitatif 36 Citra & Kasus Kegagalan
- Buka Tab **Evaluasi Kuantitatif (36 Citra)**: tunjukkan peningkatan **Success Rate dari 66.7% (Baseline Canny Fixed) menjadi 86.1% (Multi-Calibrated)**, serta **100% pada kondisi Low-Light (18/18)** dan **100% pada Latar Hitam (12/12)**.
- Pindah ke Tab **Galeri & Analisis Kegagalan**: tunjukkan mengapa kasus **Putih-di-atas-Putih Terang (`1PTA`, `2PTC`)** menantang (gradien tepi sangat tipis & garis teks/logo internal lebih kuat), lalu tunjukkan fitur **Fine-Tuning 4 Sudut Manual** di Tab 1 sebagai mekanisme kalibrasi interaktif pada web.

### Menit 3:30 – 4:00 | Penutup & Unduh Hasil
- Klik tombol **Unduh Hasil Scan (PNG)** dan tutup dengan ringkasan keunggulan sistem.

