# Laporan Evaluasi Final Model BPNN (CP-06)

> **Tanggal Eksekusi:** Sabtu, 5 Desember 2026 (mencakup target Hari ke-8 `CP-06 Evaluation`)  
> **Skrip Reproduksi:** `05_MODEL/evaluate.py`  
> **Artefak Model yang Diuji:** `05_MODEL/artifacts/best_model.keras` (**Model 2: `4 -> 16 -> 8 -> 1`, ReLU/Sigmoid, Adam `lr = 0.01`, `threshold = 0,50`**) dan `05_MODEL/artifacts/scaler.pkl`  
> **Data Hasil Terstruktur:** `06_EVALUATION/results/selected_model_test_evaluation.json`, `06_EVALUATION/results/all_models_val_and_test_comparison.csv`, `misclassified_datatest.csv`, `misclassified_datatest2.csv`

---

## 1. Kepatuhan Protokol Evaluasi Bebas Data Leakage

1. **Pemilihan Model Murni dari Validasi:** Model utama (**Model 2 — `experiment_02`**) telah dikunci pada tahap `CP-05` berdasarkan skor `Validation F1-score` tertinggi (`0,9473`).
2. **Tanpa Tuning pada Test Set:** Tidak dilakukan perubahan bobot, hiperparameter, pilihan arsitektur, maupun nilai *threshold* (`0,50`) setelah melihat hasil `datatest.txt` dan `datatest2.txt`.
3. **Konsistensi Pipeline Inferensi:** Skrip `05_MODEL/evaluate.py` memverifikasi bahwa transformasi langsung file mentah menggunakan `05_MODEL/artifacts/scaler.pkl` identik presisi *floating-point* (`atol = 1e-6`) terhadap array `splits_4feat.npz`.
4. **Pelaporan Terpisah Dua File Uji:** Hasil pada `datatest.txt` (`n = 2.665`) dan `datatest2.txt` (`n = 9.752`) dilaporkan secara terpisah sebagai acuan utama evaluasi.

---

## 2. Hasil Evaluasi Final Model Terpilih (**Model 2: `4 -> 16 -> 8 -> 1`**)

### 2.1 Tabel Metrik Utama per Subset Evaluasi (Pelaporan Terpisah)

| Subset Evaluasi | Jumlah Baris (`n`) | BCE Loss | Accuracy | Precision | Recall | F1-Score | Balanced Accuracy | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Validation Set** *(Dasar Pemilihan Model)* | `1.629` | `0,1085` | `0,9638` (`96,38%`) | `0,9981` (`99,81%`) | `0,9014` (`90,14%`) | `0,9473` (`94,73%`) | `0,9502` (`95,02%`) | `0,9991` |
| **Test Set 1 (`datatest.txt`)** *(Terpisah)* | `2.665` | `0,0784` | **`0,9786` (`97,86%`)** | **`0,9455` (`94,55%`)** | **`0,9990` (`99,90%`)** | **`0,9715` (`97,15%`)** | `0,9829` (`98,29%`) | `0,9929` |
| **Test Set 2 (`datatest2.txt`)** *(Terpisah)* | `9.752` | `0,0565` | **`0,9849` (`98,49%`)** | **`0,9419` (`94,19%`)** | **`0,9893` (`98,93%`)** | **`0,9650` (`96,50%`)** | `0,9865` (`98,65%`) | `0,9966` |
| *Agregasi Tambahan (`datatest` + `datatest2`)*\* | *`12.417`* | *`0,0612`* | *`0,9836` (`98,36%`)* | *`0,9431` (`94,31%`)* | *`0,9924` (`99,24%`)* | *`0,9671` (`96,71%`)* | *`0,9866` (`98,66%`)* | *`0,9959`* |

*\*Catatan: Baris agregasi 12.417 sampel hanya disajikan sebagai ringkasan pelengkap gabungan dua periode uji dan tidak menggantikan evaluasi terpisah di atas.*

### 2.2 Rincian Confusion Matrix Model Terpilih (`01_confusion_matrices_selected_model.png`)

| File Uji | True Negative (`TN`) | False Positive (`FP`) | False Negative (`FN`) | True Positive (`TP`) | Total Kesalahan (`FP + FN`) | Tingkat Kesalahan |
|---|---:|---:|---:|---:|---:|---:|
| **`datatest.txt` (`n = 2.665`)** | `1.637` (`96,69%` dari kelas `0`) | `56` (`3,31%` dari kelas `0`) | `1` (`0,10%` dari kelas `1`) | `971` (`99,90%` dari kelas `1`) | `57` | `2,14%` |
| **`datatest2.txt` (`n = 9.752`)** | `7.578` (`98,38%` dari kelas `0`) | `125` (`1,62%` dari kelas `0`) | `22` (`1,07%` dari kelas `1`) | `2.027` (`98,93%` dari kelas `1`) | `147` | `1,51%` |

---

## 3. Perbandingan Komparatif Seluruh Konfigurasi Eksperimen pada Test Set

Tabel berikut mendokumentasikan kinerja aktual ketiga konfigurasi utama 4 fitur dan skenario komparatif 5 fitur (`02_metrics_comparison_3models_4feat.png` & `03_feature_comparison_4feat_vs_5feat.png`):

| Eksperimen | Arsitektur | Fitur | Val F1 | `datatest` Acc | `datatest` Prec | `datatest` Rec | `datatest` F1 | `datatest2` Acc | `datatest2` Prec | `datatest2` Rec | `datatest2` F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Model 1** | `4 -> 8 -> 1` (`lr=0.01`) | 4 | 0,9406 | 0,9527 | 0,9388 | 0,9311 | 0,9349 | 0,8921 | 0,7307 | 0,7706 | 0,7501 |
| **Model 2 [Terpilih]** | `4 -> 16 -> 8 -> 1` (`lr=0.01`) | 4 | **0,9473** | **0,9786** | **0,9455** | **0,9990** | **0,9715** | 0,9849 | 0,9419 | **0,9893** | 0,9650 |
| **Model 3** | `4 -> 32 -> 16 -> 1` (`lr=0.001`) | 4 | 0,9453 | 0,9782 | 0,9446 | 0,9990 | 0,9710 | **0,9856** | **0,9574** | 0,9751 | **0,9662** |
| **Eksperimen 4 (`+HR`)** | `5 -> 16 -> 8 -> 1` (`lr=0.01`) | 5 | 0,9211 | 0,9707 | 0,9265 | 0,9990 | 0,9614 | 0,9200 | 0,7487 | 0,9322 | 0,8304 |

### Temuan Kunci dari Perbandingan Antar-Model & Eksperimen `HumidityRatio`:
1. **Keunggulan Jaringan Dua Hidden Layer dibanding Satu Hidden Layer:** Model 1 (`[8]`, 1 hidden layer) mengalami penurunan performa yang tajam pada `datatest2.txt` (`F1 = 0,7501`, `Accuracy = 89,21%`, `582 FP` dan `470 FN`), sedangkan arsitektur dua hidden layer (**Model 2** & **Model 3**) mampu mempertahankan `F1 > 0,965` dan `Accuracy ~ 98,5%` pada `datatest2.txt`. Model 2 yang dipilih murni dari validasi memberikan `BCE Loss` terendah di kedua file uji (`0,0784` dan `0,0565`), `Balanced Accuracy` tertinggi di kedua file uji (`98,29%` dan `98,65%`), serta `Recall` paling sensitif (`99,90%` dan `98,93%`).
2. **Pembuktian Konsisten Eksperimen Komparatif 4 Fitur vs 5 Fitur (`+ HumidityRatio`):**  
   Pada arsitektur identik (`16 -> 8 -> 1`, `lr = 0.01`), **4 fitur utama mengungguli 5 fitur secara konsisten di seluruh subset** (`Validation`, `datatest.txt`, maupun `datatest2.txt`):
   - Pada `datatest.txt`, penambahan `HumidityRatio` menurunkan `F1-score` dari **`0,9715` menjadi `0,9614`** (`FP` naik dari `56` menjadi `77`).
   - Pada `datatest2.txt` (periode uji 11–18 Feb 2015 yang memiliki kelembapan ruangan lebih tinggi), penambahan `HumidityRatio` menyebabkan penurunan drastis **`F1-score` dari `0,9650` menjadi `0,8304` (`-13,46%`)** dan **`Accuracy` dari `98,49%` menjadi `92,00%`** (`FP` melonjak dari `125` menjadi `641`, `FN` naik dari `22` menjadi `139`).  
   Hal ini membuktikan secara empiris bahwa kolinearitas kuat antara `Humidity` dan `HumidityRatio` (`r = 0,955`) merusak ketahanan generalisasi jaringan saraf terhadap perubahan kelembapan antar-minggu.

---

## 4. Analisis Kesalahan Prediksi (*Error Analysis*) pada Model Terpilih

Berdasarkan audit baris salah klasifikasi di `misclassified_datatest.csv` (`57` baris) dan `misclassified_datatest2.csv` (`147` baris) serta grafik `04_error_analysis_probability_distribution.png`:

1. **Nol Kesalahan pada Kondisi Ruangan Gelap (`Light = 0 Lux`):**  
   Pada `datatest.txt` (`1.615` baris gelap) dan `datatest2.txt` (`5.996` baris gelap), **0 baris `False Positive`** terjadi saat `Light = 0 Lux` (dan hanya `1` baris transisi `FN` di `datatest2.txt`). Selain itu, `1.582` baris siang hari yang terang namun kosong pada `datatest2.txt` (mis. sinar matahari akhir pekan 14–15 Februari 2015) berhasil diklasifikasikan dengan tepat sebagai `True Negative`!
2. **Karakteristik *False Positives* (`FP = 56` di `datatest.txt`, `FP = 125` di `datatest2.txt`):**  
   - Seluruh `FP` terjadi ketika ruangan berlabel kosong (`Occupancy = 0`), namun **lampu ruangan masih menyala terang (`median Light = 422,15 Lux` di `datatest` dan `351,75 Lux` di `datatest2`) disertai sisa konsentrasi $\text{CO}_2$ tinggi (`median CO2 = 809,4 ppm` dan `638,0 ppm`) serta suhu hangat (`~22,4 °C`)**.  
   - Contoh aktual: `2015-02-02 17:34:00` s.d. `17:38:00` pada `datatest.txt` (`Light ~ 425 Lux`, `CO2 ~ 853 ppm`, `Temperature = 22,6 °C`) dan `2015-02-11 15:23:59` pada `datatest2.txt` (`Light = 436,5 Lux`, `CO2 = 1.047 ppm`). Secara fisik, ini terjadi pada **menit-menit jeda ketika penghuni keluar ruangan sebentar (istirahat/pulang) tanpa mematikan lampu kantor**, sehingga jejak termal, cahaya, dan gas $\text{CO}_2$ ruangan masih identik dengan kondisi berpenghuni.
3. **Karakteristik *False Negatives* (`FN = 1` di `datatest.txt`, `FN = 22` di `datatest2.txt`):**  
   - Pada `datatest.txt`, satu-satunya `FN` terjadi tepat pada **`2015-02-03 07:36:00`** (`Temperature = 20,29 °C`, `Light = 217,2 Lux`, `CO2 = 441,6 ppm`, `prob = 0,0411`) — yaitu menit pertama kedatangan penghuni di pagi hari ketika lampu utama belum menyala penuh dan gas $\text{CO}_2$ serta suhu ruangan belum sempat meningkat dari level malam hari.  
   - Pada `datatest2.txt`, `22` baris `FN` didominasi oleh kondisi pencahayaan redup/transisi (`mean Light = 337,4 Lux`, contohnya `2015-02-12 14:32:59` dengan `Light = 87,0 Lux` dan `CO2 = 599,7 ppm`) ketika pencahayaan buatan sebagian dimatikan atau ventilasi pintu terbuka menurunkan akumulasi $\text{CO}_2$.

---

## 5. Keterbatasan Evaluasi

Meskipun akurasi dan *F1-score* pada kedua dataset uji independen melampaui `96,5%`, pengujian ini berasal dari satu ruang kantor dengan konfigurasi posisi sensor dan pola pencahayaan yang sama. Pada gedung nyata dengan lampu otomatis berbasis gerak, ventilasi mekanis berkecepatan tinggi, atau ruang rapat berkapasitas besar, distribusi ambang `Light` dan `CO2` dapat berbeda sehingga model memerlukan kalibrasi ulang sebelum diterapkan secara operasional.
