# ROOMSENSE — Occupancy Intelligence System

**Implementasi Backpropagation Neural Network (BPNN) untuk Klasifikasi Keterisian Ruangan Berdasarkan Parameter Lingkungan**

![Python](https://img.shields.io/badge/Python-3.12-1B365D?style=flat-square)
![TensorFlow](https://img.shields.io/badge/TensorFlow%2FKeras-2.22.0-00809D?style=flat-square)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.9.1-1B365D?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-1.68.0-00809D?style=flat-square)
![Dataset](https://img.shields.io/badge/Dataset-UCI%20ID%20357%20(CC%20BY%204.0)-334155?style=flat-square)

---

## Ringkasan Proyek

**ROOMSENSE** adalah proyek riset terapan Data Sains yang membangun, membandingkan, dan mengevaluasi model **Backpropagation Neural Network (BPNN)** untuk klasifikasi biner keterisian ruang kantor (`0 = Not Occupied`, `1 = Occupied`) berdasarkan empat parameter fisik lingkungan: **`Temperature`**, **`Humidity`**, **`Light`**, dan **`CO2`**. Model terpilih hasil validasi bebas *data leakage* selanjutnya diintegrasikan ke dalam prototipe aplikasi web interaktif berbasis **Streamlit + Custom CSS**.

Proyek ini menerapkan protokol eksperimen yang ketat:
- Audit integritas penuh terhadap seluruh `20.560` observasi dataset resmi **UCI Occupancy Detection (ID 357)**.
- Pembagian **Training–Validation secara kronologis** (80% awal / 20% akhir) untuk mencegah kebocoran informasi temporal (*temporal data leakage*).
- Standardisasi `StandardScaler` yang di-*fit* **murni pada Training Set** dan digunakan konsisten hingga inferensi aplikasi.
- Evaluasi tiga konfigurasi arsitektur BPNN ditambah **eksperimen komparatif fitur turunan `HumidityRatio`** (4 fitur vs 5 fitur).
- Pengujian akhir **satu arah secara terpisah** pada `datatest.txt` dan `datatest2.txt` tanpa *tuning* ulang.

> **Batasan Klaim & Ruang Lingkup:** Aplikasi **ROOMSENSE** dirancang sebagai prototipe klasifikasi berbasis **input manual pengguna** untuk keperluan akademik, bukan sistem sensor IoT *real-time* maupun sistem pengendali HVAC otomatis. Model dilatih pada pengukuran satu ruang kantor (Februari 2015) sehingga penerapan pada gedung atau iklim berbeda memerlukan kalibrasi ulang.

---

## Arsitektur Pipeline & Model BPNN

### 1. Alur Pipeline Data Sains (Bebas Data Leakage)

```mermaid
flowchart LR
    A["UCI Raw Dataset<br/>(20.560 baris, 3 file)"] --> B["Dataset Audit<br/>(0 Missing, 0 Dup)"]
    B --> C["Chronological Split<br/>Train 80% (6.514)<br/>Val 20% (1.629)"]
    B --> D["Test Set Terpisah<br/>datatest (2.665)<br/>datatest2 (9.752)"]
    C --> E["StandardScaler<br/>Fit pada X_train saja"]
    E --> F["Training 3 Model BPNN<br/>(4 Fitur) + 5 Fitur (+HR)"]
    F --> G["Pemilihan Model Terbaik<br/>Murni dari Validation Set"]
    G --> H["Evaluasi Final Terpisah<br/>(Tanpa Tuning Ulang)"]
    D --> H
    H --> I["Aplikasi Streamlit<br/>ROOMSENSE (5 Halaman)"]
```

### 2. Arsitektur Model BPNN Terpilih (`Model 2 — experiment_02`)

```mermaid
flowchart LR
    subgraph Input["Input Layer (4 Fitur Terstandardisasi)"]
        I1["Temperature (z)"]
        I2["Humidity (z)"]
        I3["Light (z)"]
        I4["CO2 (z)"]
    end

    subgraph H1["Hidden Layer 1"]
        L1["Dense: 16 Neuron<br/>Aktivasi: ReLU<br/>80 Parameter"]
    end

    subgraph H2["Hidden Layer 2"]
        L2["Dense: 8 Neuron<br/>Aktivasi: ReLU<br/>136 Parameter"]
    end

    subgraph Out["Output Layer"]
        O1["Dense: 1 Neuron<br/>Aktivasi: Sigmoid<br/>9 Parameter"]
    end

    subgraph Dec["Keputusan (Threshold = 0.50)"]
        D1["0: Not Occupied<br/>1: Occupied"]
    end

    I1 & I2 & I3 & I4 --> L1 --> L2 --> O1 --> D1
```

---

## Landasan Materi Backpropagation Neural Network (BPNN)

**Backpropagation Neural Network (BPNN)** merupakan jaringan saraf umpan-maju berlapis banyak (*multilayer feedforward neural network*) yang belajar melalui perambatan balik gradien kesalahan (*error backpropagation*) sebagaimana dirumuskan oleh Rumelhart, Hinton, dan Williams (1986).

1. **Forward Propagation:** Setiap neuron menghitung kombinasi linear dari bobot $W$, input terstandardisasi $a^{(l-1)}$, dan bias $b$, lalu menerapkan fungsi aktivasi non-linear:
   $$z^{(l)} = W^{(l)} a^{(l-1)} + b^{(l)}, \qquad a^{(l)} = f\!\left(z^{(l)}\right)$$
   - **Hidden Layers (`ReLU`):** $f(z) = \max(0, z)$ untuk memodelkan batas keputusan non-linear antar-sensor secara efisien.
   - **Output Layer (`Sigmoid`):** $\sigma(z) = \frac{1}{1 + e^{-z}}$ untuk menghasilkan probabilitas keterisian $P(\text{Occupancy} = 1 \mid \mathbf{x}) \in [0, 1]$.
2. **Fungsi Kerugian (`Binary Crossentropy`):**
   $$\mathcal{L}_{\text{BCE}} = -\frac{1}{N} \sum_{i=1}^{N} \left[ y_i \ln(\hat{y}_i) + (1 - y_i)\ln(1 - \hat{y}_i) \right]$$
3. **Backpropagation & Optimisasi (`Adam`):** Gradien $\frac{\partial \mathcal{L}}{\partial W^{(l)}}$ dan $\frac{\partial \mathcal{L}}{\partial b^{(l)}}$ dihitung mundur menggunakan aturan rantai (*chain rule*) dan diperbarui secara iteratif oleh optimizer **Adam** (`batch_size = 16`, `random_seed = 42`).
4. **Pengendalian Overfitting (`EarlyStopping`):** Pelatihan memantau `val_loss` dengan `patience = 15` dan `restore_best_weights = True` sehingga bobot akhir selalu dikembalikan ke *epoch* dengan generalisasi validasi terbaik.

---

## Sumber Dataset Resmi & Justifikasi Fitur

### 1. Identitas Dataset UCI
- **Nama Dataset:** Occupancy Detection — UCI Machine Learning Repository (**Dataset ID 357**)
- **Penyusun:** Luis M. Candanedo (Université de Mons)
- **URL Resmi:** https://archive.ics.uci.edu/dataset/357/occupancy+detection
- **DOI Dataset:** https://doi.org/10.24432/C5X01N
- **Lisensi:** Creative Commons Attribution 4.0 International (`CC BY 4.0`)
- **Repositori Pendamping Penulis:** https://github.com/LuisM78/Occupancy-detection-data

### 2. Ringkasan Hasil Audit Aktual (`20.560` Observasi)

| File Dataset | Peran Metodologis | Rentang Waktu Aktual | Baris | Missing / Duplikasi | Kelas `0` (*Not Occupied*) | Kelas `1` (*Occupied*) |
|---|---|---|---:|---:|---|---|
| `datatraining.txt` | Sumber Train (`6.514`) & Val (`1.629`) | `2015-02-04 17:51` – `2015-02-10 09:33` | `8.143` | `0 / 0` | `6.414` (`78,77%`) | `1.729` (`21,23%`) |
| `datatest.txt` | Test Set Independen 1 | `2015-02-02 14:19` – `2015-02-04 10:43` | `2.665` | `0 / 0` | `1.693` (`63,53%`) | `972` (`36,47%`) |
| `datatest2.txt` | Test Set Independen 2 | `2015-02-11 14:48` – `2015-02-18 09:19` | `9.752` | `0 / 0` | `7.703` (`78,99%`) | `2.049` (`21,01%`) |

### 3. Definisi & Referensi Ilmiah Setiap Fitur

| Urutan | Fitur | Satuan | Peran | Korelasi ke Target (`r`) | Dasar Fisik & Referensi (Candanedo & Feldheim, 2016) |
|---:|---|---|---|---:|---|
| 1 | `Temperature` | °C | Fitur Utama | `0,538` | Beban kalor metabolisme penghuni dan perangkat kerja menaikkan suhu ruang kantor. |
| 2 | `Humidity` | % | Fitur Utama | `0,133` | Transpirasi/respirasi penghuni dan pertukaran udara memengaruhi kelembapan relatif. |
| 3 | `Light` | Lux | Fitur Utama | `0,907` | Pencahayaan ruang kerja aktif menyala saat ditempati; perlu dikombinasikan dengan sensor lain untuk membedakan sinar matahari akhir pekan. |
| 4 | `CO2` | ppm | Fitur Utama | `0,712` | Emisi pernapasan manusia meningkatkan konsentrasi gas $\text{CO}_2$ di ruang tertutup. |
| — | `HumidityRatio` | kg/kg | Komparatif (5 Fitur) | `0,300` | Variabel turunan psikrometrik dari suhu & kelembapan (`r = 0,955` terhadap `Humidity`); diuji terpisah untuk mengevaluasi efek kolinearitas. |

*(Kolom `id` dan `date` tidak dimasukkan sebagai fitur model untuk mencegah kebocoran informasi.)*

---

## Ringkasan Hasil Eksperimen & Evaluasi Aktual

### 1. Perbandingan Konfigurasi BPNN (Validation & Evaluasi Terpisah Data Uji)

| Eksperimen | Arsitektur (`In -> Hidden -> Out`) | LR | Best Epoch (`Aktual/Maks`) | Param | Val F1 | `datatest` Acc | `datatest` F1 | `datatest2` Acc | `datatest2` F1 |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| **Model 1** (4 Fitur) | `4 -> 8 -> 1` | `0,01` | `25` (`40/100`) | `49` | `94,06%` | `95,27%` | `93,49%` | `89,21%` | `75,01%` |
| **Model 2 (Terpilih)** | `4 -> 16 -> 8 -> 1` | `0,01` | `2` (`17/100`) | `225` | **`94,73%`** | **`97,86%`** | **`97,15%`** | `98,49%` | `96,50%` |
| **Model 3** (4 Fitur) | `4 -> 32 -> 16 -> 1` | `0,001` | `1` (`16/200`) | `705` | `94,53%` | `97,82%` | `97,10%` | **`98,56%`** | **`96,62%`** |
| **Eksperimen 4 (`+HR`)** | `5 -> 16 -> 8 -> 1` | `0,01` | `1` (`16/100`) | `241` | `92,11%` | `97,07%` | `96,14%` | `92,00%` | `83,04%` |

- **Model Terpilih (`Model 2`, `225` parameter):** Dipilih murni dari *Validation Set* (`Val F1 = 94,73%`, `Val Accuracy = 96,38%`) dan mencatat *BCE Loss* terendah pada kedua file uji (`0,0784` di `datatest.txt` dan `0,0565` di `datatest2.txt`) dengan *Recall* `99,90%` (`datatest.txt`) dan `98,93%` (`datatest2.txt`).
- **Temuan Eksperimen `HumidityRatio`:** Menambahkan `HumidityRatio` justru menurunkan `F1-Score` di seluruh subset — paling tajam pada `datatest2.txt` dari **`96,50%` turun ke `83,04%`** (`FP` melonjak dari `125` menjadi `641`) akibat kolinearitas kuat (`r = 0,955`) saat terjadi pergeseran kelembapan udara antar-minggu.

### 2. Visualisasi Evaluasi Utama

![Confusion Matrix Evaluasi Terpisah Model Terpilih](06_EVALUATION/figures/01_confusion_matrices_selected_model.png)

![Perbandingan 4 Fitur Utama vs 5 Fitur (+HumidityRatio)](06_EVALUATION/figures/03_feature_comparison_4feat_vs_5feat.png)

---

## Aplikasi Prototipe ROOMSENSE (Streamlit)

Aplikasi terdiri atas **5 halaman terstruktur** dengan *custom CSS* formal minimal (palet navy `#0F2744`, putih, dan aksen cyan `#00809D`):
1. **Dashboard** — Ringkasan sistem, struktur dataset, spesifikasi model terpilih, dan metrik evaluasi utama.
2. **Classification** — Form input manual 4 parameter lingkungan (dilengkapi prasetel cepat, validasi batas fisik, peringatan ekstrapolasi domain, output kelas `Occupied`/`Not Occupied`, probabilitas Sigmoid, dan vektor $z$-score terurut).
3. **Model Information** — Rincian lapisan Keras, parameter `StandardScaler` ($\mu_{\text{train}}$, $\sigma_{\text{train}}$), hiperparameter, versi pustaka, dan kurva pelatihan.
4. **Evaluation** — Pelaporan terpisah `datatest.txt` dan `datatest2.txt`, *Confusion Matrix*, perbandingan 3 model + skenario 5 fitur, dan distribusi probabilitas kesalahan.
5. **About** — Tujuan akademik, atribusi dataset UCI (CC BY 4.0), referensi APA 7, dan batasan prototipe.

**Hasil Uji Otomatis Aplikasi (`07_APPLICATION/test_application.py`):**
- Paritas prediksi aplikasi vs pipeline model (`100` sampel): selisih probabilitas maksimum **`9,7e-8`**, salah kelas **`0 / 100`**.
- Validasi penolakan input cacat/di luar batas fisik: **`8 / 8`** lulus.
- Pengujian *headless UI* (`streamlit.testing.v1.AppTest`): **`0` exception** pada seluruh 5 halaman.

---

## Struktur Direktori

```text
Project-Roomsense-Occupancy-BPNN/
├── README.md                                  # Dokumentasi utama proyek
├── PROJECT_3_OCCUPANCY_BPNN_MASTER_GUIDE.md   # Spesifikasi induk, metodologi & checkpoint
├── CHECKPOINTS.md                             # Status kelulusan CP-01 s.d. CP-09
├── PROJECT_LOG.md                             # Log kronologis aktivitas & hasil aktual
├── requirements.txt                           # Daftar dependensi terkunci (Python 3.12)
├── .streamlit/config.toml                     # Konfigurasi tema visual Streamlit
├── 01_RESEARCH/                               # Research blueprint & referensi terverifikasi
├── 02_DATASET/                                # Raw dataset UCI, skrip audit, & data terproses
├── 03_EDA/                                    # Notebook eda.ipynb, skrip, & 8 grafik 300 DPI
├── 04_PREPROCESSING/                          # Notebook preprocessing, pipeline, & StandardScaler
├── 05_MODEL/                                  # Konfigurasi, train.py, evaluate.py, & best_model.keras
├── 06_EVALUATION/                             # Laporan evaluasi, hasil CSV/JSON, & 4 grafik 300 DPI
├── 07_APPLICATION/                            # Aplikasi Streamlit ROOMSENSE & uji otomatis
├── 08_REPORT/                                 # Laporan akademik BAB I–V (.docx, .md) & generator
├── 09_PRESENTATION/                           # Outline 13 slide presentasi kelompok
└── 10_FINAL_SUBMISSION/                       # Paket pengumpulan akhir terstruktur
```

---

## Cara Instalasi & Reproduksi Proyek

> **Prasyarat:** Gunakan **Python 3.12** (atau Python 3.10–3.13 yang kompatibel dengan TensorFlow 2.22).

### 1. Clone Repositori & Siapkan Virtual Environment
```bash
git clone https://github.com/auriellifta/Project-Roomsense-Occupancy-BPNN.git
cd Project-Roomsense-Occupancy-BPNN

python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Menjalankan Aplikasi ROOMSENSE
```bash
streamlit run 07_APPLICATION/app.py
```

### 3. Menjalankan Ulang Seluruh Pipeline Eksperimen & Pengujian
```bash
# Audit Dataset (CP-02)
python 02_DATASET/audit_dataset.py

# Exploratory Data Analysis (CP-03)
python 03_EDA/run_eda_analysis.py

# Preprocessing & Chronological Split (CP-04)
python 04_PREPROCESSING/run_preprocessing.py

# Pelatihan 3 Model BPNN + Eksperimen 5 Fitur (CP-05)
python 05_MODEL/train.py

# Evaluasi Final Terpisah pada datatest & datatest2 (CP-06)
python 05_MODEL/evaluate.py

# Uji Otomatis Paritas & UI 5 Halaman Aplikasi (CP-07)
python 07_APPLICATION/test_application.py
```

---

## Daftar Pustaka Utama (APA Edisi ke-7)

- Candanedo, L. (2016). *Occupancy Detection* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5X01N
- Candanedo, L. M., & Feldheim, V. (2016). Accurate occupancy detection of an office room from light, temperature, humidity and CO2 measurements using statistical learning models. *Energy and Buildings*, *112*, 28–39. https://doi.org/10.1016/j.enbuild.2015.11.071
- Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature*, *323*(6088), 533–536. https://doi.org/10.1038/323533a0
