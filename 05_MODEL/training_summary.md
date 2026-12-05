# Ringkasan Pelatihan BPNN & Pemilihan Model Berbasis Validasi (CP-05)

> **Tanggal Eksekusi:** Sabtu, 5 Desember 2026 (mencakup target Hari ke-6 & Hari ke-7 `CP-05 BPNN`)  
> **Skrip Reproduksi:** `05_MODEL/experiment_config.py` dan `05_MODEL/train.py`  
> **Tabel Hasil:** `05_MODEL/model_comparison.csv`  
> **Artefak Model Terpilih:** `05_MODEL/artifacts/best_model.keras`, `05_MODEL/artifacts/scaler.pkl`, `05_MODEL/artifacts/model_metadata.json`  
> **Status Data Uji (`datatest.txt` & `datatest2.txt`):** **Belum disentuh sama sekali (`test_metrics = null`)** — dijaga murni untuk evaluasi final pada `CP-06`.

---

## 1. Protokol Pengendalian Eksperimen

- **Random Seed Deterministik:** `42` (`Python`, `NumPy`, `TensorFlow`, dan `Keras` `GlorotUniform` per lapisan).
- **Lingkungan Komputasi:** `Python 3.12.16`, `TensorFlow 2.22.0`, `Keras 3.16.0`, `Scikit-learn 1.9.1`.
- **Dataset Pelatihan & Validasi:**
  - `Training Set`: `6.514` baris (80% awal kronologis `datatraining.txt`).
  - `Validation Set`: `1.629` baris (20% akhir kronologis `datatraining.txt`).
- **Fungsi Loss & Threshold Keputusan:** `binary_crossentropy`, aktivasi output `Sigmoid`, threshold klasifikasi `0,50`.
- **Pengendalian Overfitting (`EarlyStopping`):** Memantau `val_loss` dengan `patience = 15` dan `restore_best_weights = True`.

---

## 2. Perbandingan Aktual Tiga Konfigurasi Utama BPNN (4 Fitur) dan Skenario 5 Fitur

| Eksperimen | Arsitektur (`Input -> Hidden -> Out`) | Optimizer & LR | Batch | Max Epoch | Epoch Aktual (`Best Epoch`) | Param | Waktu Latih (dtk) | Train Loss | Train F1 | Val Loss | Val Acc | Val Precision | Val Recall | Val F1-Score | Val CM (`TN, FP, FN, TP`) |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Model 1** (`experiment_01`) | `4 -> 8 -> 1` (4 fitur) | Adam `0.01` | 16 | 100 | `40` (`25`) | 49 | 38,08 | 0,0306 | 0,9659 | **0,0885** | 0,9595 | 0,9981 | 0,8895 | 0,9406 | `1040, 1, 65, 523` |
| **Model 2** (`experiment_02`) **[TERPILIH]** | `4 -> 16 -> 8 -> 1` (4 fitur) | Adam `0.01` | 16 | 100 | `17` (`2`) | 225 | 17,74 | 0,0477 | 0,9641 | 0,1085 | **0,9638** | 0,9981 | **0,9014** | **0,9473** | `1040, 1, 58, 530` |
| **Model 3** (`experiment_03`) | `4 -> 32 -> 16 -> 1` (4 fitur) | Adam `0.001` | 16 | 200 | `16` (`1`) | 705 | 16,28 | 0,0512 | 0,9641 | 0,1205 | 0,9626 | **1,0000** | 0,8963 | 0,9453 | `1041, 0, 61, 527` |
| **Eksperimen 4** (`experiment_04_5feat`) | `5 -> 16 -> 8 -> 1` (5 fitur `+HR`) | Adam `0.01` | 16 | 100 | `16` (`1`) | 241 | 16,30 | 0,0456 | 0,9641 | 0,3101 | 0,9472 | 1,0000 | 0,8537 | 0,9211 | `1041, 0, 86, 502` |

---

## 3. Analisis Konvergensi, Overfitting, dan Alasan Pemilihan Model Terbaik

1. **Mengapa Konvergensi Tercapai Cepat per Epoch:**  
   Dengan `batch_size = 16` pada `6.514` baris *training*, setiap `1` epoch menjalankan **408 langkah pembaruan gradien Adam**. Pada ruang berdimensi rendah (4 fitur terstandardisasi), ratusan pembaruan gradien per epoch sudah cukup membawa bobot menuju batas keputusan optimal.
2. **Analisis Kurva Pelatihan & Peran Kritis `EarlyStopping`:**
   - **Model 1 (`[8]`, 49 parameter):** Kapasitas terkecil membuat penurunan `val_loss` berlangsung halus hingga mencapai titik terendah pada `epoch = 25` (`val_loss = 0,0885`), namun sensitivitas deteksi kelas positifnya paling rendah (`val_recall = 0,8895`, `FN = 65`) sehingga `val_f1` tertahan di `0,9406`.
   - **Model 2 (`[16, 8]`, 225 parameter — TERPILIH):** Dua lapisan tersembunyi memberikan fleksibilitas non-linear yang pas untuk menangkap interaksi 4 sensor pada `best_epoch = 2`, menghasilkan **`Val F1-score` tertinggi (`0,9473`)**, **`Val Accuracy` tertinggi (`0,9638`)**, **`Val Balanced Accuracy` tertinggi (`0,9502`)**, dan **`Val Recall` tertinggi (`0,9014`, `FN` paling sedikit yaitu `58` dengan hanya `1` `FP`)**. Selepas epoch ke-2, kurva `val_loss` mulai menanjak sementara `train_loss` terus turun (indikasi awal *overfitting* terhadap kondisi udara periode *training*), sehingga `EarlyStopping` dengan `restore_best_weights = True` mengembalikan bobot optimal epoch ke-2 secara otomatis.
   - **Model 3 (`[32, 16]`, 705 parameter):** Kapasitas 705 parameter sedikit berlebih untuk 4 fitur tabular sehingga langsung memuncak pada `best_epoch = 1` (`val_f1 = 0,9453`, `val_loss = 0,1205`) dan mengalami kenaikan `val_loss` pada epoch berikutnya.

---

## 4. Analisis Validasi Eksperimen Fitur Tambahan (`HumidityRatio` — 5 Fitur)

Menggunakan arsitektur pemenang validasi (**Model 2: `16 -> 8`, Adam `lr = 0.01`**), penambahan `HumidityRatio` sebagai fitur kelima justru **menurunkan kinerja validasi secara nyata**:
- `Val F1-score` turun dari **`0,9473` menjadi `0,9211`** (`-0,0262` poin).
- `Val Recall` turun dari **`0,9014` menjadi `0,8537`** (`False Negative` bertambah dari `58` menjadi `86` baris).
- `Val Loss` meningkat hampir tiga kali lipat dari **`0,1085` menjadi `0,3101`**.

**Penjelasan Ilmiah Berbasis Bukti Tahap Sebelumnya (`CP-03` & `CP-04`):**  
Pada tahap EDA (`CP-03`), `HumidityRatio` terbukti sangat kolinear dengan `Humidity` (`Pearson r = 0,955`). Pada tahap Preprocessing (`CP-04`), periode `Validation Set` memiliki pergeseran kelembapan alami (`Mean Z_val Humidity = +2,23` dan `Mean Z_val HumidityRatio = +2,50`). Memasukkan kedua variabel kelembapan yang redundan secara bersamaan menggandakan sensitivitas jaringan terhadap pergeseran kelembapan ruangan antar-hari (*covariate shift*), sehingga memperburuk generalisasi. Hasil ini selaras dengan temuan Candanedo dan Feldheim (2016) bahwa penggunaan seluruh fitur tidak otomatis menghasilkan akurasi terbaik. Perbandingan pada kedua data uji (`datatest.txt` & `datatest2.txt`) akan diverifikasi lebih lanjut pada tahap **`CP-06 Evaluasi`**.
