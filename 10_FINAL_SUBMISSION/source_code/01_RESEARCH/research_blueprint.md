# Research Blueprint — Project 3 Data Sains

> **Status Dokumen:** Disetujui untuk eksekusi tahap awal (`CP-01`)  
> **Tanggal Penyusunan:** Jumat, 4 Desember 2026 (Hari ke-1)  
> **Catatan Metodologis:** Seluruh angka hasil eksperimen belum diklaim pada dokumen ini dan wajib diisi berdasarkan output komputasi aktual pada tahap berikutnya (`CP-02` s.d. `CP-06`).

---

## 1. Identitas dan Ruang Lingkup Penelitian

| Komponen | Ketetapan Proyek |
|---|---|
| **Nama Sistem Aplikasi** | ROOMSENSE — Occupancy Intelligence System |
| **Judul Penelitian / Laporan** | Implementasi Backpropagation Neural Network untuk Klasifikasi Keterisian Ruangan Berdasarkan Parameter Lingkungan |
| **Topik Domain** | Occupancy Detection (Deteksi Keterisian Ruangan Kantor) |
| **Jenis Pembelajaran** | Supervised Learning — Binary Classification |
| **Metode Utama** | Backpropagation Neural Network (BPNN) dengan TensorFlow / Keras |
| **Dataset** | UCI Occupancy Detection (Dataset ID 357), DOI: `https://doi.org/10.24432/C5X01N` |
| **Fitur Input Utama (4 Fitur)** | `Temperature`, `Humidity`, `Light`, `CO2` |
| **Fitur Eksperimen Tambahan** | `HumidityRatio` (hanya diuji sebagai skenario komparatif 5 fitur) |
| **Variabel Target** | `Occupancy` (`0 = Not Occupied`, `1 = Occupied`) |
| **Framework Aplikasi** | Streamlit dengan Custom CSS |
| **Periode Rencana Kerja** | Jumat, 4 Desember 2026 – Kamis, 17 Desember 2026 (14 Hari Kalender) |

---

## 2. Identifikasi Masalah (Selaras Ketentuan Tugas Bagian 4.A)

1. **Permasalahan yang Ingin Diselesaikan:**  
   Menentukan secara akurat apakah suatu ruang tertutup (khususnya ruang kantor) sedang berada dalam kondisi terisi (`Occupied`) atau kosong (`Not Occupied`) secara non-intrusif berdasarkan pembacaan parameter lingkungan ruangan (suhu, kelembapan relatif, intensitas cahaya, dan konsentrasi karbon dioksida) menggunakan pendekatan *Backpropagation Neural Network* (BPNN).
2. **Mengapa Permasalahan Tersebut Penting:**  
   Sistem tata udara (*Heating, Ventilation, and Air Conditioning* / HVAC) dan pencahayaan gedung menyumbang porsi konsumsi energi yang besar pada bangunan komersial dan perkantoran. Sebagaimana dipaparkan oleh Candanedo dan Feldheim (2016), informasi keterisian ruangan yang akurat dibutuhkan sebagai dasar pengambilan keputusan pengelolaan pencahayaan dan ventilasi tanpa harus bergantung pada kamera pengawas yang menimbulkan isu privasi penghuni.
3. **Pihak yang Membutuhkan Hasil Klasifikasi:**  
   Pengelola fasilitas gedung (*building/facility managers*), perancang sistem manajemen energi gedung (*Building Energy Management Systems* / BEMS), dan peneliti efisiensi energi bangunan.
4. **Tujuan Aplikasi (ROOMSENSE):**  
   Menyediakan prototipe aplikasi klasifikasi berbasis antarmuka web (Streamlit) tempat pengguna dapat memasukkan nilai empat parameter lingkungan secara manual untuk memperoleh prediksi status keterisian ruangan (`Occupied` / `Not Occupied`) beserta probabilitas prediksi dari model BPNN terpilih.
5. **Batasan Klaim dan Penelitian:**  
   - Dataset berasal dari pengukuran satu ruang kantor pada kondisi pengumpulan data spesifik (Candanedo & Feldheim, 2016); performa model tidak dapat digeneralisasi secara otomatis ke seluruh gedung, tata letak ruangan, tipe sensor, atau iklim berbeda tanpa kalibrasi dan validasi ulang.
   - Aplikasi ROOMSENSE adalah **prototipe klasifikasi input manual**, bukan sistem pemantauan sensor IoT *real-time* maupun pengendali HVAC otomatis.

---

## 3. Sumber Dataset Resmi

- **Nama Dataset:** Occupancy Detection (UCI Machine Learning Repository, Dataset ID 357)
- **Penyusun:** Luis M. Candanedo (Université de Mons)
- **DOI Resmi:** https://doi.org/10.24432/C5X01N
- **URL Utama:** https://archive.ics.uci.edu/dataset/357/occupancy+detection
- **Lisensi:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Tanggal Akses Lokal:** 30 November 2026 pukul 21.48 WIB (file mentah disalin ke `02_DATASET/raw/` pada 4 Desember 2026)
- **Komposisi File Mentah:**
  1. `datatraining.txt` — Sumber data pelatihan dan validasi model.
  2. `datatest.txt` — Data uji independen pertama (dipertahankan terpisah).
  3. `datatest2.txt` — Data uji independen kedua (dipertahankan terpisah).
- **Keterangan Metadata vs Kewajiban Audit:**  
  Metadata resmi UCI mencantumkan total 20.560 observasi bertipe *multivariate time-series* dan menyatakan tidak terdapat *missing values*. Sesuai protokol ilmiah proyek, jumlah baris aktual per file, nama kolom fisik, tipe data, duplikasi, rentang waktu, dan distribusi kelas **tidak diasumsikan dari metadata**, melainkan wajib diverifikasi langsung menggunakan skrip Python pada tahap **CP-02 (Dataset Audit)**.

---

## 4. Definisi Variabel dan Justifikasi Referensi Setiap Fitur (Selaras Ketentuan Tugas Bagian 3)

Sesuai ketentuan tugas mata kuliah Data Sains, setiap fitur input wajib disertai penjelasan fisis dan referensi ilmiah pendukung yang eksplisit.

### 4.1 Empat Fitur Utama (Model Utama BPNN)

| Urutan | Nama Fitur | Satuan | Peran | Penjelasan dan Referensi Ilmiah Pendukung |
|---|---|---|---|---|
| 1 | `Temperature` | °C | Fitur Utama 1 | Mengukur suhu udara di dalam ruang kantor. Berdasarkan penelitian Candanedo dan Feldheim (2016), keberadaan penghuni manusia beserta pengoperasian perangkat kerja menghasilkan beban panas internal (*sensible heat gain*) yang memengaruhi dinamika suhu ruangan, sehingga suhu menjadi salah satu dari empat parameter sensor lingkungan dasar untuk deteksi keterisian ruang. |
| 2 | `Humidity` | % (RH) | Fitur Utama 2 | Mengukur kelembapan relatif udara ruangan dalam persen. Candanedo dan Feldheim (2016) menggunakan pengukuran kelembapan relatif bersama suhu, cahaya, dan $\text{CO}_2$ karena aktivitas pernapasan dan transpirasi penghuni serta kondisi ventilasi ruangan memengaruhi kandungan uap air di udara dalam ruang. |
| 3 | `Light` | Lux | Fitur Utama 3 | Mengukur tingkat pencahayaan (iluminansi) ruangan dalam satuan Lux. Dalam eksperimen Candanedo dan Feldheim (2016), sensor cahaya tercatat sebagai prediktor dengan kontribusi diskriminatif yang sangat kuat terhadap status keterisian ruang kantor karena pencahayaan buatan umumnya dinyalakan saat ruangan digunakan pada jam kerja, meskipun tetap memerlukan kombinasi dengan sensor lain untuk meminimalkan kesalahan akibat cahaya alami atau pintu terbuka. |
| 4 | `CO2` | ppm | Fitur Utama 4 | Mengukur konsentrasi gas karbon dioksida di dalam ruangan dalam *parts per million* (ppm). Berdasarkan Candanedo dan Feldheim (2016), manusia mengemisikan $\text{CO}_2$ secara langsung melalui proses respirasi, sehingga peningkatan dan akumulasi konsentrasi $\text{CO}_2$ di atas ambang udara luar merupakan indikator fisik utama keberadaan penghuni di ruang tertutup. |

### 4.2 Fitur Eksperimen Tambahan (Komparatif)

| Nama Fitur | Satuan | Peran | Penjelasan dan Alasan Pemisahan |
|---|---|---|---|
| `HumidityRatio` | kg water-vapor / kg-air | Fitur Eksperimen Tambahan | Rasio kelembapan absolut yang dihitung sebagai besaran turunan psikrometrik dari suhu (`Temperature`) dan kelembapan relatif (`Humidity`) sebagaimana didokumentasikan oleh Candanedo dan Feldheim (2016). Karena bersifat variabel turunan dari dua fitur utama yang sudah ada (berpotensi menimbulkan multikolinearitas/redundansi informasi) dan Candanedo serta Feldheim (2016) melaporkan bahwa penambahan seluruh fitur tidak selalu meningkatkan akurasi klasifikasi, `HumidityRatio` **tidak dimasukkan ke dalam 4 fitur utama**, melainkan diuji secara khusus pada **eksperimen komparatif 5 fitur** menggunakan arsitektur BPNN terbaik hasil validasi. |

### 4.3 Variabel Target dan Kolom Non-Fitur

- **Target (`Occupancy`):** Variabel biner bernilai `0` (*Not Occupied* / ruangan tidak terisi) dan `1` (*Occupied* / ruangan terisi). Pada publikasi asli Candanedo dan Feldheim (2016), label kebenaran dasar (*ground truth*) diperoleh dari kamera digital berstempel waktu setiap menit selama periode pengumpulan data.
- **Kolom yang Dikecualikan dari Input Model Utama:**
  - `id` / indeks baris: Hanya penanda urutan baris (*identifier*), tidak memuat informasi fisis lingkungan dan berisiko menyebabkan penghafalan urutan (*data leakage*).
  - `date`: Stempel waktu pengukuran; digunakan secara ketat untuk pengurutan kronologis dan pembagian *training–validation* bebas kebocoran temporal, bukan sebagai fitur input model utama agar klasifikasi murni berbasis parameter lingkungan ruangan.

---

## 5. Metodologi Preprocessing dan Pencegahan Data Leakage

1. **Pemisahan File Asli:**  
   - `datatraining.txt` digunakan sebagai sumber pembentukan **Training Set** dan **Validation Set**.  
   - `datatest.txt` dan `datatest2.txt` dipertahankan terpisah sepenuhnya sebagai dua **Test Set** independen dan tidak pernah disentuh untuk perhitungan statistik preprocessing maupun pemilihan hiperparameter.
2. **Strategi Split Training–Validation (Kronologis):**  
   - Karena data berstruktur runtun waktu (*time-series*), `datatraining.txt` diurutkan berdasarkan `date` (setelah pemeriksaan integritas timestamp pada tahap audit/preprocessing), lalu dibagi secara **kronologis**: **80% periode waktu awal sebagai Training Set** dan **20% periode waktu akhir sebagai Validation Set**.  
   - Pembagian acak (*random split*) dihindari pada rancangan awal agar observasi pada menit yang berdekatan tidak bocor antar-subset. Jika audit struktur pada CP-02/CP-04 menemukan anomali distribusi ekstrem pada 20% akhir, temuan wajib dilaporkan dan didiskusikan terlebih dahulu sebelum mengubah strategi.
3. **Standardisasi Fitur (`StandardScaler`):**  
   - Seluruh fitur input numerik distandardisasi menggunakan rumus:
     $$z = \frac{x - \mu_{\text{train}}}{\sigma_{\text{train}}}$$
   - Objek `StandardScaler` di-*fit* **hanya pada fitur Training Set**.  
   - Validation Set, `datatest.txt`, `datatest2.txt`, dan input pengguna pada aplikasi ROOMSENSE hanya dikenai operasi `transform` menggunakan $\mu_{\text{train}}$ dan $\sigma_{\text{train}}$ tersebut.
   - Urutan kolom fitur utama dikunci secara eksplisit sebagai: `["Temperature", "Humidity", "Light", "CO2"]` (dan `["Temperature", "Humidity", "Light", "CO2", "HumidityRatio"]` khusus untuk scaler terpisah pada eksperimen tambahan 5 fitur).

---

## 6. Rancangan Arsitektur dan Skenario Eksperimen BPNN

Seluruh model diimplementasikan secara konsisten menggunakan API `Sequential` TensorFlow/Keras dengan pengendalian *random seed* yang dicatat secara eksplisit.

### 6.1 Tiga Konfigurasi Utama (4 Fitur Input)

| Parameter | Model 1 (Baseline Ringkas) | Model 2 (Dua Hidden Layer Sedang) | Model 3 (Kapasitas Lebih Besar, LR Lebih Kecil) |
|---|---|---|---|
| **Jumlah Fitur Input** | 4 | 4 | 4 |
| **Jumlah Hidden Layer** | 1 | 2 | 2 |
| **Neuron per Hidden Layer** | `8` | `16, 8` | `32, 16` |
| **Aktivasi Hidden Layer** | ReLU | ReLU | ReLU |
| **Jumlah Output Neuron** | 1 | 1 | 1 |
| **Aktivasi Output Layer** | Sigmoid | Sigmoid | Sigmoid |
| **Fungsi Loss** | Binary Crossentropy | Binary Crossentropy | Binary Crossentropy |
| **Optimizer** | Adam | Adam | Adam |
| **Learning Rate Awal** | `0.01` | `0.01` | `0.001` |
| **Batch Size Awal** | `16` | `16` | `16` |
| **Maximum Epochs** | `100` | `100` | `200` |

- *Catatan Pengendalian Pelatihan:* Pemantauan kurva *training loss* vs *validation loss* wajib dilakukan pada setiap model untuk mendeteksi *overfitting*. Jika *Early Stopping* digunakan (memantau `val_loss` dengan `restore_best_weights=True`), nilai *patience* dan *epoch* berhenti aktual dicatat berdampingan dengan *maximum epochs*.

### 6.2 Skenario Eksperimen Komparatif (5 Fitur Input)

- Setelah ketiga model utama dievaluasi pada **Validation Set** dan satu konfigurasi terbaik dipilih, arsitektur terbaik tersebut dilatih ulang dari awal dengan protokol identik menggunakan **5 fitur** (`Temperature`, `Humidity`, `Light`, `CO2`, `HumidityRatio`) dan scaler 5 fitur yang di-*fit* pada data training.
- Hasil validasi dan pengujian 4 fitur vs 5 fitur dibandingkan secara objektif tanpa mengasumsikan bahwa penambahan `HumidityRatio` pasti lebih unggul.

---

## 7. Protokol Evaluasi dan Pemilihan Model

1. **Metrik Evaluasi Wajib:**  
   - **Accuracy**
   - **Precision** (dengan parameter `zero_division` eksplisit)
   - **Recall** (dengan parameter `zero_division` eksplisit)
   - **F1-Score** (pertimbangan utama bersama *validation loss* dan keseimbangan Precision–Recall mengingat potensi ketidakseimbangan kelas pada ruangan kantor di luar jam kerja)
   - **Confusion Matrix** (`TN`, `FP`, `FN`, `TP`)
2. **Aturan Pemilihan Model:**  
   - Pemilihan model terbaik dari ketiga konfigurasi BPNN dilakukan **murni berdasarkan kinerja pada Validation Set** (bukan dari `datatest.txt` atau `datatest2.txt`).
3. **Pelaporan Evaluasi Final:**  
   - Model terpilih diuji satu kali secara jujur pada `datatest.txt` dan `datatest2.txt`, serta **dilaporkan secara terpisah** untuk masing-masing file uji.

---

## 8. Spesifikasi Prototipe Aplikasi ROOMSENSE

- **Teknologi:** Streamlit + Custom CSS (`07_APPLICATION/assets/styles.css`).
- **Identitas Visual:** Formal, bersih, minimal, terstruktur (palet navy, putih, dan aksen cyan terukur; tanpa gradien mencolok, emoji berlebihan, atau klaim sensor IoT *real-time*).
- **Struktur 5 Halaman:**
  1. `Dashboard` — Ringkasan sistem, dataset, model terpilih, dan metrik utama.
  2. `Classification` — Form input manual 4 parameter lingkungan (`Temperature`, `Humidity`, `Light`, `CO2`) dengan validasi rentang wajar, tombol klasifikasi, output kelas (`Occupied` / `Not Occupied`), probabilitas prediksi, dan catatan eksplisit prototipe manual.
  3. `Model Information` — Rincian arsitektur BPNN terpilih, fungsi aktivasi, hiperparameter, versi pustaka, dan metadata pelatihan (`model_metadata.json`).
  4. `Evaluation` — Tabel perbandingan 3 eksperimen utama (+ eksperimen 5 fitur), *confusion matrix*, dan rincian evaluasi terpisah `datatest.txt` serta `datatest2.txt`.
  5. `About` — Tujuan akademik proyek, atribusi dataset UCI & jurnal referensi, serta batasan sistem.

---

## 9. Pemetaan Struktur Laporan Akademik (Selaras Ketentuan Dosen & Master Guide)

Mengikuti struktur resmi pada dokumen tugas dosen (`TUGAS PROJECT 3 Revisi.pdf` Bagian 9) yang dipadukan dengan substansi Master Guide:

- **BAB I – PENDAHULUAN:** `1.1 Latar Belakang`, `1.2 Rumusan Masalah`, `1.3 Tujuan`, `1.4 Manfaat` *(disertai ruang lingkup dan batasan penelitian)*.
- **BAB II – TINJAUAN PUSTAKA:** `2.1 Data Science`, `2.2 Machine Learning`, `2.3 Backpropagation Neural Network`, `2.4 Permasalahan/Domain yang Diteliti (Occupancy Detection)`, `2.5 Dataset`, `2.6 Fitur yang Digunakan (Beserta Referensi Ilmiah Tiap Fitur)`, `2.7 Penelitian Terdahulu`.
- **BAB III – METODOLOGI:** `3.1 Tahapan Penelitian`, `3.2 Sumber Data`, `3.3 Deskripsi Dataset`, `3.4 Pemilihan Fitur`, `3.5 Preprocessing`, `3.6 Pembagian Data`, `3.7 Perancangan Arsitektur BPNN`, `3.8 Parameter Model`, `3.9 Skenario Eksperimen`, `3.10 Metode Evaluasi`, `3.11 Perancangan Aplikasi`.
- **BAB IV – HASIL DAN PEMBAHASAN:** `4.1 Hasil Data Understanding (Audit & EDA)`, `4.2 Hasil Preprocessing`, `4.3 Hasil Training`, `4.4 Hasil Eksperimen Model`, `4.5 Evaluasi Model (datatest & datatest2 terpisah)`, `4.6 Perbandingan Model (3 Konfigurasi BPNN & Eksperimen Komparatif HumidityRatio)`, `4.7 Analisis Hasil`, `4.8 Implementasi Aplikasi`, `4.9 Screenshot Aplikasi`, `4.10 Pembahasan (termasuk keterbatasan penelitian)`.
- **BAB V – KESIMPULAN:** `5.1 Kesimpulan`, `5.2 Saran/Pengembangan`.
- **DAFTAR PUSTAKA:** Format APA Edisi ke-7.

---

## 10. Jadwal Kerja 14 Hari dan Peta Checkpoint

| Hari ke- | Tanggal | Hari | Fokus Kerja | Target Output / Checkpoint |
|---:|---|---|---|---|
| 1 | 4 Des 2026 | Jumat | Finalisasi blueprint, sumber, environment | Blueprint, struktur proyek, dan `.venv` siap (`CP-01`) |
| 2 | 5 Des 2026 | Sabtu | Salin/verifikasi dataset dan audit | Skrip audit & `02_DATASET/dataset_audit.md` (`CP-02`) |
| 3 | 6 Des 2026 | Minggu | Data understanding dan statistik | Ringkasan statistik deskriptif & analisis awal data |
| 4 | 7 Des 2026 | Senin | EDA dan visualisasi | `03_EDA/eda.ipynb` & seluruh grafik EDA (`CP-03`) |
| 5 | 8 Des 2026 | Selasa | Preprocessing dan split | Pipeline & artefak preprocessing tervalidasi (`CP-04`) |
| 6 | 9 Des 2026 | Rabu | Training Model 1 dan Model 2 | Artefak, kurva history, & metrik validasi Model 1–2 |
| 7 | 10 Des 2026 | Kamis | Training Model 3 dan fitur tambahan | Hasil Model 3 & skenario 5 fitur (`CP-05`) |
| 8 | 11 Des 2026 | Jumat | Evaluasi dan pemilihan model | Evaluasi final `datatest` & `datatest2` (`CP-06`) |
| 9 | 12 Des 2026 | Sabtu | Desain aplikasi Streamlit | Kerangka 5 halaman UI & custom CSS ROOMSENSE |
| 10 | 13 Des 2026 | Minggu | Integrasi model dan uji aplikasi | Aplikasi terintegrasi & lulus uji konsistensi (`CP-07`) |
| 11 | 14 Des 2026 | Senin | Penulisan BAB I–III | Draf lengkap Pendahuluan, Pustaka, & Metodologi |
| 12 | 15 Des 2026 | Selasa | Penulisan BAB IV–V | Draf lengkap Hasil, Pembahasan, & Kesimpulan (`CP-08`) |
| 13 | 16 Des 2026 | Rabu | Revisi, referensi, screenshot, slide | Kandidat laporan final & slide `presentasi.pptx` |
| 14 | 17 Des 2026 | Kamis | Final testing dan pengumpulan | Paket lengkap `10_FINAL_SUBMISSION/` (`CP-09`) |
