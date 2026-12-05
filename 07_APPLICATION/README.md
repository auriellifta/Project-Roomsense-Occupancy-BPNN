# ROOMSENSE — Occupancy Intelligence System (Aplikasi Streamlit)

Prototipe aplikasi klasifikasi keterisian ruangan kantor menggunakan model **Backpropagation Neural Network (BPNN)** terlatih berdasarkan empat parameter lingkungan (`Temperature`, `Humidity`, `Light`, `CO2`).

> **Catatan Batasan:** Aplikasi ini merupakan prototipe klasifikasi berbasis input manual pengguna, bukan sistem pembacaan sensor IoT *real-time*.

---

## Struktur Modul Aplikasi

- `app.py` — Entrypoint utama Streamlit dan navigasi 5 halaman.
- `assets/styles.css` — Custom CSS formal minimal (palet navy, putih, dan aksen cyan).
- `components/inference.py` — Mesin inferensi bebas kebocoran data, validasi kecocokan artefak (`best_model.keras`, `scaler.pkl`, `model_metadata.json`), dan validasi input.
- `components/ui_helpers.py` — Komponen tata letak dan cache artefak bersama.
- `pages/` — Lima halaman terstruktur:
  1. `01_dashboard.py` (*Dashboard*)
  2. `02_classification.py` (*Classification*)
  3. `03_model_info.py` (*Model Information*)
  4. `04_evaluation.py` (*Evaluation*)
  5. `05_about.py` (*About*)
- `test_application.py` — Pengujian otomatis konsistensi prediksi, validasi batas input, dan *headless UI test* kelima halaman.

---

## Cara Menjalankan Aplikasi

Dari direktori root proyek:

```bash
source .venv/bin/activate
streamlit run 07_APPLICATION/app.py
```

## Cara Menjalankan Pengujian Otomatis Aplikasi

```bash
.venv/bin/python 07_APPLICATION/test_application.py
```
