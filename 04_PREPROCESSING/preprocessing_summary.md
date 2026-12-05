# Ringkasan Preprocessing & Pembagian Data (CP-04)

> **Tanggal Eksekusi:** Sabtu, 5 Desember 2026 (mencakup target Hari ke-5 `CP-04 Preprocessing`)  
> **Skrip Reproduksi:** `04_PREPROCESSING/run_preprocessing.py`  
> **Notebook Reproduksi:** `04_PREPROCESSING/preprocessing.ipynb`  
> **Artefak Tersimpan:** `scaler_4feat.pkl`, `scaler_5feat.pkl`, `preprocessing_metadata.json`, `scaling_comparison_train.png` di `04_PREPROCESSING/artifacts/`, serta `splits_4feat.npz`, `splits_5feat.npz`, `train_unscaled.csv`, `val_unscaled.csv` di `02_DATASET/processed/`

---

## 1. Keputusan Pembersihan Data & Seleksi Fitur

1. **Penanganan Missing Value, Duplikasi, dan Outlier:**
   - **Missing Value:** `0` pada seluruh kolom ketiga file -> tidak dilakukan imputasi.
   - **Duplikasi:** `0` duplikasi baris penuh maupun duplikasi timestamp -> tidak ada baris yang dihapus.
   - **Outlier:** Seluruh observasi dipertahankan karena nilai ekstrem pada `Light` dan `CO2` terbukti merupakan sinyal lingkungan nyata (paparan sinar matahari ruang kosong akhir pekan vs akumulasi pernapasan penghuni pada jam kerja).
2. **Urutan Baku Fitur Input:**
   - **Skema Utama (4 Fitur — Model BPNN 1, 2, 3 & Aplikasi ROOMSENSE):**  
     `["Temperature", "Humidity", "Light", "CO2"]`
   - **Skema Komparatif (5 Fitur — Eksperimen Tambahan):**  
     `["Temperature", "Humidity", "Light", "CO2", "HumidityRatio"]`
   - **Kolom yang Dilarang Masuk sebagai Fitur:** `id` (indeks baris R), `date` (stempel waktu), dan `Occupancy` (target).

---

## 2. Pembagian Data Kronologis Bebas Kebocoran Temporal

File `datatraining.txt` (`8.143` baris) dibagi secara kronologis berdasarkan `date` dengan rasio **80% periode awal untuk Training** dan **20% periode akhir untuk Validation**, sedangkan `datatest.txt` dan `datatest2.txt` dijaga terpisah sepenuhnya:

| Subset | Sumber File | Rentang Waktu Aktual | Jumlah Baris | Kelas `0` (*Not Occupied*) | Kelas `1` (*Occupied*) |
|---|---|---|---:|---|---|
| **Training Set (80% Awal)** | `datatraining.txt[:6514]` | `2015-02-04 17:51:00` – `2015-02-09 06:23:59` | `6.514` | `5.373` (`82,48%`) | `1.141` (`17,52%`) |
| **Validation Set (20% Akhir)** | `datatraining.txt[6514:]` | `2015-02-09 06:24:59` – `2015-02-10 09:33:00` | `1.629` | `1.041` (`63,90%`) | `588` (`36,10%`) |
| **Test Set 1** | `datatest.txt` | `2015-02-02 14:19:00` – `2015-02-04 10:43:00` | `2.665` | `1.693` (`63,53%`) | `972` (`36,47%`) |
| **Test Set 2** | `datatest2.txt` | `2015-02-11 14:48:00` – `2015-02-18 09:19:00` | `9.752` | `7.703` (`78,99%`) | `2.049` (`21,01%`) |

---

## 3. Parameter Standardisasi (`StandardScaler`)

Objek `StandardScaler` di-*fit* **hanya pada `X_train` (`n = 6.514`)** menggunakan rumus $z = \frac{x - \mu_{\text{train}}}{\sigma_{\text{train}}}$:

| Fitur | $\mu_{\text{train}}$ (`mean_`) | $\sigma_{\text{train}}$ (`scale_`, `ddof=0`) | Mean `Z_train` | Std `Z_train` | Mean `Z_val` | Mean `Z_test1` | Mean `Z_test2` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Temperature` (°C) | `20,60307660` | `1,07275080` | `0,0000` | `1,0000` | `0,0746` | `0,7745` | `0,3717` |
| `Humidity` (%) | `23,83286626` | `4,24727668` | `0,0000` | `1,0000` | `2,2346` | `0,3581` | `1,4266` |
| `Light` (Lux) | `108,73627571` | `187,80103371` | `0,0000` | `1,0000` | `0,2870` | `0,4499` | `0,0763` |
| `CO2` (ppm) | `535,57390876` | `183,16248415` | `0,0000` | `1,0000` | `1,9369` | `0,9955` | `1,1883` |
| `HumidityRatio`* | `0,00356460` | `0,00059600` | `0,0000` | `1,0000` | `2,4986` | `0,7759` | `1,7184` |

*\*Catatan: Baris `HumidityRatio` hanya terdapat pada `scaler_5feat.pkl` untuk skenario eksperimen komparatif.*

---

## 4. Verifikasi 10 Pemeriksaan Otomatis Anti-Data-Leakage

1. `train_plus_val_equals_datatraining` (`6.514 + 1.629 == 8.143`): **`True`**
2. `chronological_train_strictly_before_val` (`2015-02-09 06:23:59 < 2015-02-09 06:24:59`): **`True`**
3. `zero_timestamp_overlap_train_val`: **`True`**
4. `zero_timestamp_overlap_with_datatest`: **`True`**
5. `zero_timestamp_overlap_with_datatest2`: **`True`**
6. `id_excluded_from_features`: **`True`**
7. `date_excluded_from_features`: **`True`**
8. `target_excluded_from_features`: **`True`**
9. `humidity_ratio_excluded_from_main_4`: **`True`**
10. `both_classes_present_in_all_splits`: **`True`**
