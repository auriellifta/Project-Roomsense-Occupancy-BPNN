# Dataset Audit Report (CP-02) — UCI Occupancy Detection (ID 357)

> **Tanggal Eksekusi Audit:** Sabtu, 5 Desember 2026 (Hari ke-2)  
> **Skrip Reproduksi:** `02_DATASET/audit_dataset.py`  
> **Output Mesin (JSON):** `02_DATASET/processed/dataset_audit_summary.json`  
> **Status File Mentah:** Utuh dan tidak dimodifikasi di `02_DATASET/raw/`

---

## 1. Ringkasan Verifikasi Umum terhadap Metadata UCI

| Parameter Verifikasi | Pencatatan Metadata UCI | Hasil Audit Lokal Python | Status Kecocokan |
|---|---|---|---|
| **Jumlah File Data** | 3 file (`datatraining.txt`, `datatest.txt`, `datatest2.txt`) | 3 file tersedia dan terbaca penuh | Cocok |
| **Total Observasi Gabungan** | 20.560 observasi | **20.560 baris data** (`8.143 + 2.665 + 9.752`) | Cocok 100% |
| **Keberadaan Missing Value** | Tidak ada (*No*) | **0 `NaN`/NA**, **0 string kosong**, **0 nilai non-numerik** | Cocok 100% |
| **Nilai Unik Target `Occupancy`** | Biner (`0`, `1`) | Murni `[0, 1]` pada ketiga file | Valid |
| **Tumpang Tindih Waktu Antar-File** | Tiga periode terpisah | **0 overlap rentang waktu** dan **0 timestamp sama** | Valid |

---

## 2. Struktur Fisik File dan Cara Pembacaan Parser

Pemeriksaan baris mentah menunjukkan bahwa ketiga file diekspor dari lingkungan bahasa **R** (`write.table` / `write.csv` dengan *row names* aktif):

1. **Baris Header (7 token):**  
   `"date","Temperature","Humidity","Light","CO2","HumidityRatio","Occupancy"`
2. **Baris Data (8 token dipisahkan koma):**  
   Token pertama adalah nomor urut baris R (*implicit row identifier* / `id`), diikuti 7 nilai yang berkorespondensi dengan ketujuh nama kolom pada header:
   - `datatraining.txt` (596.674 byte, 8.144 baris fisik = 1 header + **8.143 baris data**): `id` berurutan `1` s.d. `8143`, nilai `date` diapit tanda kutip ganda.
   - `datatest.txt` (200.766 byte, 2.666 baris fisik = 1 header + **2.665 baris data**): `id` berurutan `140` s.d. `2804`, nilai `date` diapit tanda kutip ganda.
   - `datatest2.txt` (699.664 byte, 9.753 baris fisik = 1 header + **9.752 baris data**): `id` berurutan `1` s.d. `9752`, nilai `date` **tidak** diapit tanda kutip ganda pada teks mentah.
3. **Perilaku `pandas.read_csv()`:**  
   Karena baris data memiliki tepat satu token lebih banyak di awal dibanding baris header, `pandas.read_csv()` secara otomatis menempatkan token pertama sebagai `DataFrame.index` (`int64`) dan membaca **7 kolom eksplisit** dengan tipe data identik di ketiga file:
   - `date`: `str` (seluruhnya valid dikonversi ke `datetime64` dengan format `%Y-%m-%d %H:%M:%S`, kegagalan parsing = `0`)
   - `Temperature`: `float64` (Fitur Utama 1 — °C)
   - `Humidity`: `float64` (Fitur Utama 2 — %)
   - `Light`: `float64` (Fitur Utama 3 — Lux)
   - `CO2`: `float64` (Fitur Utama 4 — ppm)
   - `HumidityRatio`: `float64` (Fitur Eksperimen Tambahan — kg water-vapor/kg-air)
   - `Occupancy`: `int64` (Target biner `0` / `1`)

> **Keputusan Pipeline:** Indeks bawaan (`id`) dan kolom `date` tetap dikecualikan dari matriks fitur model BPNN sesuai aturan anti-*data leakage* pada Master Guide Bagian 3.3.

---

## 3. Audit Kronologi Waktu, Interval Sampling, dan Duplikasi

### 3.1 Kronologi dan Urutan Waktu Antar-File

Ketiga file berada pada urutan kronologis berikut (perhatikan bahwa `datatest.txt` secara kalender direkam **sebelum** `datatraining.txt`, sedangkan `datatest2.txt` direkam **setelah** `datatraining.txt`):

| Urutan Kalender | Nama File | Peran Metodologis | Waktu Mulai | Waktu Selesai | Durasi | Monotonik Naik Ketat | Interval Antar-Baris (Detik) |
|---:|---|---|---|---|---|---|---|
| 1 | `datatest.txt` | Test Set 1 | `2015-02-02 14:19:00` | `2015-02-04 10:43:00` | 1 hari 20 jam 24 mnt | Ya (`True`) | 59 dtk (534), 60 dtk (1.596), 61 dtk (534) |
| 2 | `datatraining.txt` | Sumber Train & Val | `2015-02-04 17:51:00` | `2015-02-10 09:33:00` | 5 hari 15 jam 42 mnt | Ya (`True`) | 59 dtk (1.629), 60 dtk (4.884), 61 dtk (1.629) |
| 3 | `datatest2.txt` | Test Set 2 | `2015-02-11 14:48:00` | `2015-02-18 09:19:00` | 6 hari 18 jam 31 mnt | Ya (`True`) | 59 dtk (1.951), 60 dtk (5.849), 61 dtk (1.951) |

- Tidak ditemukan lompatan waktu mundur (`negative_time_jumps = 0`) maupun celah waktu hilang (*missing time gaps* > 61 detik = `0`) di dalam masing-masing file. Seluruh variasi selisih 59–61 detik berasal dari pembulatan detik pencatatan sensor ~1 menit.

### 3.2 Pemeriksaan Duplikasi

| Jenis Pemeriksaan Duplikasi | `datatraining.txt` | `datatest.txt` | `datatest2.txt` | Keputusan Penanganan |
|---|---:|---:|---:|---|
| Duplikasi seluruh baris (termasuk `id`) | `0` | `0` | `0` | Tidak ada baris yang dihapus |
| Duplikasi baris (`date` + seluruh fitur + `Occupancy`) | `0` | `0` | `0` | Tidak ada baris yang dihapus |
| Duplikasi timestamp `date` | `0` | `0` | `0` | Setiap menit bersifat unik |
| Duplikasi nilai `id` di dalam satu file | `0` | `0` | `0` | Indeks unik per file |
| Nilai sensor & target identik pada timestamp berbeda | `867` | `82` | `488` | **Dipertahankan** (kondisi fisik tunak alami pada *time-series*, mis. ruangan gelap/kosong malam hari) |

---

## 4. Statistik Rentang Nilai per File

### 4.1 `datatraining.txt` (`n = 8.143`)

| Variabel | Min | Q25 | Median | Mean | Std | Q75 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Temperature` (°C) | 19,0000 | 19,7000 | 20,3900 | 20,6191 | 1,0169 | 21,3900 | 23,1800 |
| `Humidity` (%) | 16,7450 | 20,2000 | 26,2225 | 25,7315 | 5,5312 | 30,5333 | 39,1175 |
| `Light` (Lux) | 0,0000 | 0,0000 | 0,0000 | 119,5194 | 194,7558 | 256,3750 | 1546,3333 |
| `CO2` (ppm) | 412,7500 | 439,0000 | 453,5000 | 606,5462 | 314,3209 | 638,8333 | 2028,5000 |
| `HumidityRatio` | 0,002674 | 0,003078 | 0,003801 | 0,003863 | 0,000852 | 0,004352 | 0,006476 |

### 4.2 `datatest.txt` (`n = 2.665`)

| Variabel | Min | Q25 | Median | Mean | Std | Q75 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Temperature` (°C) | 20,2000 | 20,6500 | 20,8900 | 21,4339 | 1,0280 | 22,3567 | 24,4083 |
| `Humidity` (%) | 22,1000 | 23,2600 | 25,0000 | 25,3539 | 2,4368 | 26,8567 | 31,4725 |
| `Light` (Lux) | 0,0000 | 0,0000 | 0,0000 | 193,2276 | 250,2109 | 442,5000 | 1697,2500 |
| `CO2` (ppm) | 427,5000 | 466,0000 | 580,5000 | 717,9065 | 292,6817 | 956,3333 | 1402,2500 |
| `HumidityRatio` | 0,003303 | 0,003529 | 0,003815 | 0,004027 | 0,000611 | 0,004532 | 0,005378 |

### 4.3 `datatest2.txt` (`n = 9.752`)

| Variabel | Min | Q25 | Median | Mean | Std | Q75 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Temperature` (°C) | 19,5000 | 20,2900 | 20,7900 | 21,0018 | 1,0207 | 21,5333 | 24,3900 |
| `Humidity` (%) | 21,8650 | 26,6421 | 30,2000 | 29,8919 | 3,9528 | 32,7000 | 39,5000 |
| `Light` (Lux) | 0,0000 | 0,0000 | 0,0000 | 123,0679 | 208,2213 | 208,2500 | 1581,0000 |
| `CO2` (ppm) | 484,6667 | 542,3125 | 639,0000 | 753,2248 | 297,0961 | 831,1250 | 2076,5000 |
| `HumidityRatio` | 0,003275 | 0,004196 | 0,004593 | 0,004589 | 0,000531 | 0,004998 | 0,005769 |

---

## 5. Distribusi Kelas Target (`Occupancy`) dan Evaluasi Kelayakan Split

### 5.1 Distribusi Kelas per File dan Gabungan

| Subset / File | Total Baris | Kelas `0` (*Not Occupied*) | Persentase Kelas `0` | Kelas `1` (*Occupied*) | Persentase Kelas `1` |
|---|---:|---:|---:|---:|---:|
| `datatraining.txt` | 8.143 | 6.414 | 78,77% | 1.729 | 21,23% |
| `datatest.txt` | 2.665 | 1.693 | 63,53% | 972 | 36,47% |
| `datatest2.txt` | 9.752 | 7.703 | 78,99% | 2.049 | 21,01% |
| **Total Gabungan (3 File)** | **20.560** | **15.810** | **76,90%** | **4.750** | **23,10%** |

### 5.2 Pratinjau Split Kronologis 80% Awal / 20% Akhir pada `datatraining.txt`

Untuk memverifikasi apakah strategi pembagian kronologis (Master Guide Bagian 4.2) layak tanpa menyebabkan hilangnya salah satu kelas di Validation Set:

| Subset dari `datatraining.txt` | Rentang Waktu | Jumlah Baris | Kelas `0` (*Not Occupied*) | Kelas `1` (*Occupied*) |
|---|---|---:|---|---|
| **Training Set (80% Awal)** | `2015-02-04 17:51:00` – `2015-02-09 06:23:59` | 6.514 | 5.373 (82,48%) | 1.141 (17,52%) |
| **Validation Set (20% Akhir)** | `2015-02-09 06:24:59` – `2015-02-10 09:33:00` | 1.629 | 1.041 (63,90%) | 588 (36,10%) |

---

## 6. Temuan Penting & Keputusan Teknis untuk Tahap Berikutnya (`CP-03` & `CP-04`)

1. **Tidak Diperlukan Imputasi maupun Penghapusan Duplikasi:** Ketiga file bersih sepenuhnya dari *missing value*, string kosong, kesalahan format numerik, maupun duplikasi baris/timestamp.
2. **Ketidakseimbangan Kelas (*Class Imbalance*) Terkonfirmasi:** Kelas `0` mendominasi (~78,8% pada `datatraining.txt` dan `datatest2.txt` karena mencakup malam hari dan akhir pekan; ~63,5% pada `datatest.txt` yang hanya mencakup hari kerja Senin–Rabu). Oleh karena itu, pemilihan model terbaik pada tahap `CP-05`/`CP-06` **wajib memprioritaskan F1-score, Precision, Recall, dan Confusion Matrix**, bukan hanya Accuracy.
3. **Strategi Split Kronologis 80/20 Terbukti Layak:** Pembagian 80% awal (`6.514` baris; `1.141` kelas positif) dan 20% akhir (`1.629` baris; `588` kelas positif) menghasilkan proporsi kelas positif yang representatif pada kedua subset tanpa kebocoran informasi temporal.
4. **Indikasi Pergeseran Distribusi Lingkungan Antar-Periode (*Covariate Shift*):** Nilai median `Humidity` (`30,20%`) dan `CO2` (`639,0 ppm`) pada `datatest2.txt` lebih tinggi dibanding `datatraining.txt` (`26,22%` dan `453,5 ppm`), serta nilai maksimum `Light` mencapai `1.546–1.697 Lux` (jauh di atas Q75 `208–442 Lux`). Pola distribusi dan *outlier* fisik ini akan divisualisasikan serta dianalisis secara mendalam pada tahap **EDA (`CP-03`)** tanpa menghapus *outlier* secara sembarangan.
