# Checklist Paket Pengumpulan Akhir (`10_FINAL_SUBMISSION`)

| Komponen Produk Akhir | Folder | Status Saat Ini | Keterangan |
|---|---|---|---|
| 1. Dataset Resmi + Audit | `dataset/` | **SIAP** | 3 file mentah UCI (`20.560` baris) + `dataset_audit.md` + atribusi CC BY 4.0 |
| 2. Source Code & Artefak Model | `source_code/` | **SIAP** | Seluruh skrip Python, notebook `.ipynb`, `best_model.keras`, `scaler.pkl`, `model_metadata.json`, `requirements.txt` |
| 3. Aplikasi Dapat Dijalankan | `application/` | **SIAP** | Aplikasi Streamlit ROOMSENSE 5 halaman + `.streamlit/config.toml` + `CARA_MENJALANKAN.md` |
| 4. Laporan Project BAB I–V | `report/` | **SIAP (BUTUH SAMPUL & 5 SCREENSHOT)** | `laporan_project.docx` (`4,57 MB`, 14 tabel, 15 grafik 300 DPI); lengkapi Nama/NIM kelompok & 5 screenshot browser |
| 5. Slide Presentasi | `presentation/` | **MENUNGGU FILE PPTX** | `outline_presentasi.md` tersedia; menunggu `presentasi.pptx` dari anggota kelompok |
| 6. Dokumentasi Hasil Pengujian | `testing_documentation/` | **SIAP** | Laporan uji aplikasi (`100/100` paritas, `0` error), laporan evaluasi model terpisah, dan grafik Confusion Matrix |

## Perintah Sinkronisasi Ulang Sebelum Upload ke Google Drive
Setelah teman Anda menambahkan `09_PRESENTATION/presentasi.pptx` dan Anda menambahkan 5 screenshot aplikasi (`app_01_dashboard.png` s.d. `app_05_evaluation.png`) ke `08_REPORT/figures/`:
```bash
.venv/bin/python 08_REPORT/generate_report.py
.venv/bin/python 10_FINAL_SUBMISSION/assemble_and_verify.py
```
