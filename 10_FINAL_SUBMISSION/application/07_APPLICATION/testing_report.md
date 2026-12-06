# Dokumentasi Pengujian Aplikasi ROOMSENSE (CP-07)

> **Tanggal Pengujian:** Sabtu, 5 Desember 2026  
> **Skrip Uji Otomatis:** `07_APPLICATION/test_application.py`  
> **Bukti Mesin (JSON):** `07_APPLICATION/test_results.json`  
> **Status Keseluruhan:** `PASS` (100% skenario lulus tanpa *exception*)

---

## 1. Uji Konsistensi Artefak & Paritas Prediksi terhadap Pipeline Model

| Komponen Uji | Metode Pengujian | Hasil Aktual | Status |
|---|---|---|---|
| Kecocokan Metadata, Model, & Scaler | Pemeriksaan `model_metadata.json`, dimensi input `best_model.keras` (`4`), dan `scaler.feature_names_in_` | Urutan kolom identik `["Temperature", "Humidity", "Light", "CO2"]` | LULUS |
| Paritas Probabilitas Sigmoid (`100` sampel `datatest` & `datatest2`) | Membandingkan output satuan `predict_occupancy()` terhadap prediksi batch `model.predict(scaler.transform(X))` | Selisih absolut maksimum = `9,7e-8` (`< 1e-5`), selisih kelas prediksi = `0 / 100` | LULUS |

---

## 2. Uji Validasi Batas Input & Peringatan Ekstrapolasi Domain

| Kasus Uji Input | Nilai Uji (`Temp, Hum, Light, CO2`) | Perilaku yang Diharapkan | Hasil Aktual | Status |
|---|---|---|---|---|
| Suhu di luar batas fisik | `(85.0, 25.0, 300.0, 600.0)` | Ditolak (`ValueError`) | Ditolak dengan pesan batas fisik | LULUS |
| Kelembapan negatif | `(21.0, -2.0, 300.0, 600.0)` | Ditolak (`ValueError`) | Ditolak dengan pesan batas fisik | LULUS |
| Kelembapan > 100% | `(21.0, 105.0, 300.0, 600.0)` | Ditolak (`ValueError`) | Ditolak dengan pesan batas fisik | LULUS |
| Intensitas cahaya negatif | `(21.0, 25.0, -10.0, 600.0)` | Ditolak (`ValueError`) | Ditolak dengan pesan batas fisik | LULUS |
| Konsentrasi CO2 tidak wajar (< 250 ppm) | `(21.0, 25.0, 300.0, 100.0)` | Ditolak (`ValueError`) | Ditolak dengan pesan batas fisik | LULUS |
| Nilai `NaN` / `Inf` / `Boolean` | `NaN`, `Inf`, `True` | Ditolak (`ValueError`) | Seluruh 3 kasus tipe/numerik cacat ditolak | LULUS |
| Input sah namun di luar domain latih UCI | `(26.5, 55.0, 450.0, 2400.0)` | Prediksi jalan + muncul 3 peringatan ekstrapolasi | Tepat 3 peringatan ekstrapolasi muncul | LULUS |

---

## 3. Uji Render & Interaksi Antarmuka 5 Halaman (`streamlit.testing.v1.AppTest`)

| Halaman / Skenario UI | Pemeriksaan | Hasil Aktual | Status |
|---|---|---|---|
| Entrypoint `app.py` | Injeksi custom CSS, sidebar navigasi, pemuatan artefak | `0` exception | LULUS |
| `01_dashboard.py` (*Dashboard*) | Kartu ringkasan, tabel subset, spesifikasi model, grafik target | `0` exception | LULUS |
| `02_classification.py` (*Classification*) | Form 4 fitur, preset skenario, submit kasus *Occupied* (`22.1 °C, 27.2%, 454 Lux, 980 ppm`) & *Not Occupied* (`20.1 °C, 25.4%, 0 Lux, 445 ppm`) | Menampilkan `Occupied (Kelas 1)` dan `Not Occupied (Kelas 0)` secara akurat (`0` exception) | LULUS |
| `03_model_info.py` (*Model Information*) | Tabel layer Keras, parameter `StandardScaler`, hiperparameter, kurva pelatihan | `0` exception | LULUS |
| `04_evaluation.py` (*Evaluation*) | Tabel evaluasi terpisah `datatest` & `datatest2`, *Confusion Matrix*, tab komparasi eksperimen | `0` exception | LULUS |
| `05_about.py` (*About*) | Tujuan, atribusi UCI CC BY 4.0, referensi APA 7, batasan prototipe non-IoT | `0` exception | LULUS |
