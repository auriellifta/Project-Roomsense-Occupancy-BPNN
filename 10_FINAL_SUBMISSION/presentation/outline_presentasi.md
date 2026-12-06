# Outline & Poin-Poin Slide Presentasi — Project 3 Data Sains

> **Panduan untuk Penyusun Slide (Canva / PowerPoint / Google Slides):**  
> - **Arah Visual Disarankan:** Formal, bersih, minimal; palet **Navy (`#0F2744` / `#1B365D`)**, **Putih (`#FFFFFF`)**, dan aksen **Cyan (`#00809D`)** agar serasi dengan aplikasi ROOMSENSE.  
> - **Sumber Gambar Siap Pakai (300 DPI):** Seluruh grafik yang dirujuk di bawah sudah tersedia di folder `08_REPORT/figures/`.  
> - **Kesesuaian Tugas:** Mencakup seluruh 8 poin wajib Bagian 10 pada `TUGAS PROJECT 3 Revisi.pdf`.

---

## Slide 1 — Judul & Identitas Kelompok
- **Judul:** Implementasi Backpropagation Neural Network (BPNN) untuk Klasifikasi Keterisian Ruangan Berdasarkan Parameter Lingkungan
- **Nama Prototipe Sistem:** **ROOMSENSE — Occupancy Intelligence System**
- **Subjudul:** Tugas Project 3 — Mata Kuliah Data Sains (Desember 2026)
- **Identitas:** Daftar Nama & NIM Anggota Kelompok, Program Studi, Universitas.

---

## Slide 2 — Latar Belakang & Permasalahan *(Poin Wajib 1)*
- **Masalah Utama:** Sistem pencahayaan dan HVAC gedung perkantoran sering beroperasi dengan jadwal statis meski ruangan kosong -> boros energi listrik.
- **Tantangan Solusi Kamera:** Deteksi berbasis kamera memiliki biaya tinggi dan isu privasi penghuni.
- **Solusi Non-Intrusif:** Mengklasifikasikan status ruangan (`Occupied` vs `Not Occupied`) menggunakan parameter sensor lingkungan ruang secara multivariat.
- **Tujuan Proyek:** Membangun model **Backpropagation Neural Network (BPNN)** pada dataset publik UCI, membandingkan 3 konfigurasi arsitektur + uji fitur tambahan, dan mengintegrasikan model terbaik ke aplikasi **ROOMSENSE**.

---

## Slide 3 — Sumber Dataset & Hasil Audit Data *(Poin Wajib 1)*
- **Dataset Resmi:** UCI Machine Learning Repository — *Occupancy Detection* (ID `357`, DOI: `10.24432/C5X01N`, Lisensi `CC BY 4.0`).
- **Hasil Audit Aktual (`20.560` Observasi, 0 Missing Value, 0 Duplikasi Baris/Timestamp, 0 Overlap Waktu):**
  - `datatraining.txt`: `8.143` baris (`4–10 Feb 2015`) -> Kelas 0: `78,77%`, Kelas 1: `21,23%`.
  - `datatest.txt`: `2.665` baris (`2–4 Feb 2015`, hari kerja) -> Kelas 0: `63,53%`, Kelas 1: `36,47%`.
  - `datatest2.txt`: `9.752` baris (`11–18 Feb 2015`, kerja + akhir pekan) -> Kelas 0: `78,99%`, Kelas 1: `21,01%`.
- **Ketidakseimbangan Kelas:** Kelas `0` dominan (~78,8%), sehingga evaluasi wajib memakai **Precision, Recall, F1-Score, dan Confusion Matrix** (bukan hanya Accuracy).
- **Gambar Siap Pakai:** `08_REPORT/figures/01_target_distribution.png`

---

## Slide 4 — Fitur Input & Referensi Ilmiah Tiap Fitur *(Poin Wajib 2)*
- **Empat Fitur Utama Model BPNN (Referensi: Candanedo & Feldheim, 2016, *Energy and Buildings*):**
  1. `Temperature` (°C): Panas metabolisme penghuni & perangkat kerja menaikkan suhu ruang (`r = 0,538`).
  2. `Humidity` (%): Respirasi & transpirasi penghuni memengaruhi kelembapan relatif (`r = 0,133`).
  3. `Light` (Lux): Pencahayaan ruang kerja saat digunakan (`r = 0,907`), namun butuh sensor lain untuk membedakan sinar matahari akhir pekan.
  4. `CO2` (ppm): Emisi langsung pernapasan manusia di ruang tertutup (`r = 0,712`).
- **Fitur Komparatif (Diuji Terpisah):** `HumidityRatio` (variabel turunan suhu & kelembapan; kolinearitas sangat tinggi `r = 0,955` terhadap `Humidity`).
- **Fitur Dikecualikan:** `id` dan `date` (mencegah *data leakage*).
- **Gambar Siap Pakai:** `08_REPORT/figures/06_correlation_heatmap.png`

---

## Slide 5 — Temuan Kunci EDA: Mengapa Butuh Multi-Sensor & BPNN? *(Poin Wajib 1 & 2)*
- **Fakta Aktual pada `datatraining.txt` (`n = 8.143`):**
  - `100%` kondisi gelap (`Light = 0 Lux`, `5.160` baris) berstatus `Not Occupied (0)`.
  - Namun dari `2.983` baris terang (`Light > 0 Lux`), sebanyak **`1.254` baris (`42,04%`) berstatus `Not Occupied (0)`**!
- **Fenomena Fisik Sabtu, 7 Februari 2015 (Ruangan Kosong Akhir Pekan):**
  - Sinar matahari menembus jendela -> `Light` melonjak ke **`1.546,33 Lux`** dan `Temperature` naik ke **`23,10 °C`**, **tetapi `CO2` tetap datar ~`450 ppm`**.
- **Kesimpulan EDA:**
  - *Outlier* tidak dihapus karena merupakan sinyal fisik nyata.
  - Diperlukan model non-linear (BPNN) yang memadukan keempat sensor sekaligus.
- **Gambar Siap Pakai:** `08_REPORT/figures/08_temporal_feature_relationship.png`

---

## Slide 6 — Preprocessing & Strategi Anti-Data-Leakage *(Poin Wajib 3)*
- **Pembagian Kronologis (Bukan Acak) pada `datatraining.txt`:**
  - **Training Set (80% Awal):** `6.514` baris (`4–9 Feb 2015`).
  - **Validation Set (20% Akhir):** `1.629` baris (`9–10 Feb 2015`) -> khusus untuk memilih model terbaik.
  - **Test Set 1 & 2 (`datatest.txt` & `datatest2.txt`):** Terpisah total, tidak pernah dipakai *fitting* maupun *tuning*.
- **Standardisasi (`StandardScaler`):** $z = (x - \mu_{\text{train}}) / \sigma_{\text{train}}$, di-*fit* **hanya pada `6.514` baris Training** (`Mean Z_train = 0`, `Std Z_train = 1`; `Mean Z_val / Z_test ≠ 0`).
- **Gambar Siap Pakai:** `08_REPORT/figures/scaling_comparison_train.png`

---

## Slide 7 — Metode Backpropagation Neural Network (BPNN) & 3 Skenario Eksperimen *(Poin Wajib 3)*
- **Landasan Teori:** Rumelhart, Hinton, & Williams (1986) — *forward propagation* -> *loss* `Binary Crossentropy` -> *backpropagation* (aturan rantai) -> pembaruan bobot `Adam`.
- **Aktivasi & Pengendalian:** Hidden layer `ReLU`, Output `1` neuron `Sigmoid` (`threshold = 0,50`), `batch_size = 16`, `random_seed = 42`, `EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)`.
- **3 Konfigurasi Utama (4 Fitur) + 1 Komparasi (5 Fitur):**
  - **Model 1:** `4 -> 8 -> 1` (1 hidden layer, `49` param, `lr = 0,01`, maks `100` epoch).
  - **Model 2:** `4 -> 16 -> 8 -> 1` (2 hidden layer, `225` param, `lr = 0,01`, maks `100` epoch).
  - **Model 3:** `4 -> 32 -> 16 -> 1` (2 hidden layer, `705` param, `lr = 0,001`, maks `200` epoch).
  - **Eksperimen 4 (Komparatif):** Arsitektur terbaik + fitur ke-5 `HumidityRatio`.

---

## Slide 8 — Hasil Pelatihan & Pemilihan Model Terbaik (Validation Set) *(Poin Wajib 6 & 7)*
- **Tabel Ringkas Hasil Validation Set (`n = 1.629`):**
  - **Model 1 (`[8]`):** Best Epoch `25` | Val Acc `95,95%` | Val F1 `94,06%` | Val Loss `0,0885`
  - **Model 2 (`[16, 8]`) — TERPILIH:** Best Epoch `2` | Val Acc **`96,38%`** | Val Recall **`90,14%`** | **Val F1 `94,73%`** | Val Loss `0,1085`
  - **Model 3 (`[32, 16]`):** Best Epoch `1` | Val Acc `96,26%` | Val F1 `94,53%` | Val Loss `0,1205`
  - **Eksperimen 4 (`5 Fitur +HR`):** Best Epoch `1` | Val Acc `94,72%` | Val F1 `92,11%` | Val Loss `0,3101`
- **Alasan Model 2 Terbaik:** Meraih **Val F1-Score, Val Accuracy, Val Recall, dan Balanced Accuracy tertinggi** dengan kapasitas ringkas (`225` parameter), dipilih murni sebelum melihat *test set*.
- **Gambar Siap Pakai:** `08_REPORT/figures/validation_comparison_curves.png` & `08_REPORT/figures/learning_curves.png`

---

## Slide 9 — Hasil Evaluasi Final Terpisah & Confusion Matrix *(Poin Wajib 6)*
- **Evaluasi Satu Arah Model Terpilih (`Model 2: 4 -> 16 -> 8 -> 1`) Tanpa Tuning Ulang:**
  - **`datatest.txt` (`n = 2.665`):** Accuracy **`97,86%`** | Precision `94,55%` | Recall **`99,90%`** | **F1-Score `97,15%`** (`TN=1.637, FP=56, FN=1, TP=971`).
  - **`datatest2.txt` (`n = 9.752`):** Accuracy **`98,49%`** | Precision `94,19%` | Recall **`98,93%`** | **F1-Score `96,50%`** (`TN=7.578, FP=125, FN=22, TP=2.027`).
- **Analisis Kesalahan Utama:**
  - `0` False Positive pada `7.611` menit gelap (`Light = 0 Lux`).
  - `FP` terjadi saat penghuni keluar sebentar tetapi **lampu kantor dibiarkan menyala terang (~352–422 Lux) dan sisa CO2 masih tinggi (~638–809 ppm)**.
  - `FN` tunggal di `datatest` terjadi di menit awal masuk pagi (`07:36:00`) saat suhu & CO2 belum naik.
- **Gambar Siap Pakai:** `08_REPORT/figures/01_confusion_matrices_selected_model.png`

---

## Slide 10 — Perbandingan 3 Model & Dampak Penambahan `HumidityRatio` *(Poin Wajib 6 & 7)*
- **1 Hidden Layer vs 2 Hidden Layer:** Model 1 (`[8]`) turun tajam ke `F1 = 75,01%` (`Acc = 89,21%`) pada `datatest2.txt`, sedangkan Model 2 (`[16, 8]`) konsisten tinggi (`F1 = 96,50%`, `Acc = 98,49%`, BCE Loss terendah `0,0565`).
- **4 Fitur Utama vs 5 Fitur (`+ HumidityRatio`):**
  - `Validation`: `94,73%` vs `92,11%`
  - `datatest.txt`: `97,15%` vs `96,14%`
  - `datatest2.txt`: **`96,50%` vs `83,04%`** (`-13,46%` F1; `FP` melonjak `125 -> 641`!)
- **Kesimpulan Ilmiah:** Kolinearitas tinggi `Humidity`–`HumidityRatio` (`r = 0,955`) merusak generalisasi saat kelembapan udara bergeser antar-minggu — mengonfirmasi temuan Candanedo & Feldheim (2016).
- **Gambar Siap Pakai:** `08_REPORT/figures/03_feature_comparison_4feat_vs_5feat.png` (dan opsional `02_metrics_comparison_3models_4feat.png`)

---

## Slide 11 — Pengembangan Aplikasi ROOMSENSE & Uji Konsistensi *(Poin Wajib 4)*
- **Arsitektur Aplikasi:** Streamlit (`1.68.0`) + Custom CSS (`styles.css`, palet Navy–Putih–Cyan formal minimal).
- **5 Halaman Terstruktur:** `Dashboard`, `Classification` (input manual 4 fitur + prasetel cepat + validasi batas fisik & peringatan ekstrapolasi), `Model Information`, `Evaluation`, dan `About`.
- **Hasil Pengujian Otomatis (`07_APPLICATION/test_application.py`):**
  - Paritas prediksi aplikasi vs pipeline (`100` sampel): selisih probabilitas maks **`9,7e-8`**, salah kelas **`0 / 100`**.
  - Validasi input cacat: **`8 / 8`** skenario ditolak tepat.
  - Uji render & interaksi 5 halaman: **`0` error / exception**.
- **Batasan Transparan:** Prototipe input manual akademik, bukan sistem sensor IoT *real-time*.
- **Gambar Siap Pakai:** Sisipkan 1–2 *screenshot* terbaik halaman `Dashboard` dan `Classification` dari browser Anda.

---

## Slide 12 — Skenario Demo Langsung Aplikasi ROOMSENSE *(Poin Wajib 5)*
*(Slide pengantar sebelum pindah layar ke browser `http://localhost:8501`)*
1. Buka halaman **Dashboard** -> tunjukkan ringkasan dataset `20.560` baris dan performa model terpilih.
2. Buka halaman **Classification** -> demonstrasikan 3 skenario nyata:
   - **Skenario 1 (Jam Kerja Terisi):** `22,10 °C | 27,20% | 454 Lux | 980 ppm` -> Output **`Occupied` (Kelas 1)**.
   - **Skenario 2 (Malam Hari Gelap):** `20,10 °C | 25,40% | 0 Lux | 445 ppm` -> Output **`Not Occupied` (Kelas 0)**.
   - **Skenario 3 (Akhir Pekan Terpapar Matahari):** `22,80 °C | 18,50% | 1.150 Lux | 452 ppm` -> Tunjukkan kemampuan BPNN membedakan ruang terang tanpa manusia!
3. Buka singkat halaman **Model Information** dan **Evaluation** -> tunjukkan kurva training, Confusion Matrix, dan grafik 4 vs 5 fitur.

---

## Slide 13 — Kesimpulan, Keterbatasan & Diskusi *(Poin Wajib 7 & 8)*
- **Kesimpulan Utama:**
  - BPNN **Model 2 (`4 -> 16 -> 8 -> 1`, Adam `lr = 0,01`)** dengan **4 fitur utama** paling optimal dan efisien (`225` parameter), mencapai **Accuracy `97,86%` (`F1 97,15%`)** pada `datatest.txt` dan **Accuracy `98,49%` (`F1 96,50%`)** pada `datatest2.txt`.
  - Penambahan `HumidityRatio` tidak direkomendasikan karena menurunkan ketahanan generalisasi akibat kolinearitas tinggi.
  - Aplikasi **ROOMSENSE** tervalidasi 100% konsisten dengan model terlatih.
- **Keterbatasan & Pengembangan:** Data berasal dari 1 ruang kantor (perlu kalibrasi ulang untuk gedung/iklim berbeda) dan belum menggunakan fitur dinamika laju perubahan $\Delta \text{CO}_2$ untuk mengurangi `FP` saat lampu dibiarkan menyala.
- **Referensi Utama (APA 7):** Candanedo (2016); Candanedo & Feldheim (2016); Rumelhart, Hinton, & Williams (1986).

---

## Bonus: Antisipasi Pertanyaan Dosen (Bekal Poin Wajib 8 — Q&A)
1. **Mengapa split data pakai kronologis 80/20 bukan random split?**  
   *Jawab:* Karena data direkam per menit (*time-series*). *Random split* akan menempatkan menit ke-10 di *training* dan menit ke-11 (yang nilainya hampir sama) di *validation*, menyebabkan *data leakage* temporal dan evaluasi terlalu optimistis.
2. **Kenapa epoch berhenti di epoch ke-17 (best epoch 2) padahal max epoch 100?**  
   *Jawab:* Dengan `batch_size = 16` pada `6.514` sampel, `1` epoch sudah menjalankan `408` kali pembaruan bobot Adam. Setelah epoch ke-2, `val_loss` mulai naik (tanda *overfitting* ke pola kelembapan hari latih), sehingga `EarlyStopping(patience=15, restore_best_weights=True)` mengembalikan bobot optimal epoch ke-2.
3. **Kenapa `HumidityRatio` tidak langsung dimasukkan jadi fitur utama?**  
   *Jawab:* Karena secara fisika merupakan turunan dari `Temperature` dan `Humidity` dengan korelasi `r = 0,955` terhadap `Humidity`. Hasil eksperimen komparatif kita membuktikan penambahannya justru menjatuhkan `F1-score` di `datatest2.txt` dari `96,50%` ke `83,04%`.
4. **Apakah aplikasi ini sudah real-time IoT?**  
   *Jawab:* Belum; ROOMSENSE dirancang jujur sebagai prototipe klasifikasi input manual untuk menguji inferensi model BPNN terlatih. Untuk *real-time* IoT dibutuhkan integrasi perangkat sensor fisik dan kalibrasi lokal ruangan target.
