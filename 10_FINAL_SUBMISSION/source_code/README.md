# ROOMSENSE — Occupancy Intelligence System

**Judul Penelitian:** Implementasi Backpropagation Neural Network untuk Klasifikasi Keterisian Ruangan Berdasarkan Parameter Lingkungan  
**Mata Kuliah:** Data Sains (Project 3 — Kelompok)  
**Periode Kerja Rencana:** Jumat, 4 Desember 2026 – Kamis, 17 Desember 2026 (14 Hari)

---

## Ringkasan Proyek

Proyek ini membangun model **Backpropagation Neural Network (BPNN)** untuk mengklasifikasikan status keterisian ruangan kantor (`0 = Not Occupied`, `1 = Occupied`) berdasarkan parameter lingkungan dari dataset publik **UCI Occupancy Detection (ID 357)**, serta mengimplementasikan model terpilih ke dalam prototipe aplikasi klasifikasi manual berbasis **Streamlit** dengan custom CSS (**ROOMSENSE**).

> **Catatan Batasan:** Aplikasi ROOMSENSE adalah prototipe klasifikasi berbasis input manual parameter lingkungan untuk keperluan akademik, bukan sistem sensor IoT real-time atau sistem kontrol HVAC otomatis. Hasil model merepresentasikan kondisi pengumpulan data ruang kantor pada dataset publik dan tidak otomatis berlaku untuk seluruh gedung atau ruangan nyata.

---

## Spesifikasi Utama

| Komponen | Keputusan |
|---|---|
| **Dataset** | UCI Occupancy Detection (ID 357) — DOI: `10.24432/C5X01N` (Lisensi CC BY 4.0) |
| **Jenis Tugas** | Supervised Binary Classification |
| **Metode Utama** | Backpropagation Neural Network (TensorFlow / Keras) |
| **Fitur Utama (4 Fitur)** | `Temperature` (°C), `Humidity` (%), `Light` (Lux), `CO2` (ppm) |
| **Fitur Eksperimen Tambahan** | `HumidityRatio` (kg water-vapor/kg-air) — hanya untuk eksperimen komparatif |
| **Target** | `Occupancy` (`0 = Not Occupied`, `1 = Occupied`) |
| **Evaluasi** | Accuracy, Precision, Recall, F1-score, Confusion Matrix |
| **Aplikasi** | Streamlit + Custom CSS |

---

## Struktur Direktori

- `PROJECT_3_OCCUPANCY_BPNN_MASTER_GUIDE.md` — Dokumen induk spesifikasi, metodologi, dan aturan proyek.
- `CHECKPOINTS.md` — Status kelulusan setiap checkpoint (`CP-01` s.d. `CP-09`).
- `PROJECT_LOG.md` — Catatan aktivitas, hasil aktual, dan keputusan teknis per tahap.
- `01_RESEARCH/` — Blueprint penelitian (`research_blueprint.md`) dan daftar referensi terverifikasi (`references.md`).
- `02_DATASET/` — Data mentah (`raw/`), data terproses (`processed/`), dan laporan audit dataset (`dataset_audit.md`).
- `03_EDA/` — Notebook dan grafik Exploratory Data Analysis.
- `04_PREPROCESSING/` — Pipeline preprocessing dan artefak scaler bebas *data leakage*.
- `05_MODEL/` — Skrip pelatihan, konfigurasi minimal 3 arsitektur BPNN, dan model terpilih.
- `06_EVALUATION/` — Evaluasi terpisah pada `datatest.txt` dan `datatest2.txt`.
- `07_APPLICATION/` — Aplikasi prototipe Streamlit ROOMSENSE.
- `08_REPORT/` — Dokumen laporan akademik BAB I–V.
- `09_PRESENTATION/` — Materi presentasi kelompok.
- `10_FINAL_SUBMISSION/` — Paket pengumpulan akhir.

---

## Persiapan & Menjalankan Proyek

### 1. Aktivasi Virtual Environment
```bash
source .venv/bin/activate
```

### 2. Verifikasi Dependensi
```bash
python -c "import pandas, numpy, sklearn, tensorflow, streamlit; print('Semua library utama berhasil diimpor')"
```

### 3. Menjalankan Aplikasi (Setelah Tahap CP-07 Selesai)
```bash
streamlit run 07_APPLICATION/app.py
```

---

## Atribusi Dataset & Referensi Utama

- **Dataset:** Candanedo, L. (2016). *Occupancy Detection* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5X01N (CC BY 4.0).
- **Artikel Jurnal Utama:** Candanedo, L. M., & Feldheim, V. (2016). Accurate occupancy detection of an office room from light, temperature, humidity and CO2 measurements using statistical learning models. *Energy and Buildings, 112*, 28–39. https://doi.org/10.1016/j.enbuild.2015.11.071
- **Referensi Teori BPNN:** Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature, 323*, 533–536. https://doi.org/10.1038/323533a0
