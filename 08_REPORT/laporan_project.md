# IMPLEMENTASI BACKPROPAGATION NEURAL NETWORK UNTUK KLASIFIKASI KETERISIAN RUANGAN BERDASARKAN PARAMETER LINGKUNGAN
## Laporan Tugas Project 3 — Mata Kuliah Data Sains (Sistem ROOMSENSE)

> **Catatan Sampul:** Lengkapi nama lengkap, NIM anggota kelompok, program studi, fakultas, dan universitas pada halaman sampul `laporan_project.docx` sebelum pengumpulan akhir.

---


# BAB I — PENDAHULUAN


## 1.1 Latar Belakang

Pengelolaan energi pada bangunan perkantoran modern sangat bergantung pada kemampuan sistem manajemen gedung dalam menyesuaikan operasi pencahayaan dan tata udara (Heating, Ventilation, and Air Conditioning / HVAC) terhadap keberadaan penghuni di dalam ruangan. Pada banyak gedung komersial, sistem pencahayaan dan ventilasi masih dioperasikan mengikuti jadwal statis harian tanpa mempertimbangkan apakah ruang kerja benar-benar sedang ditempati atau kosong, sehingga menimbulkan pemborosan energi listrik yang signifikan.

Pendekatan pendeteksian keterisian ruangan (occupancy detection) berbasis kamera visual memang dapat memberikan informasi keberadaan manusia secara langsung, namun pendekatan tersebut kerap terkendala biaya instalasi tinggi serta permasalahan privasi penghuni di lingkungan kerja. Sebagai alternatif non-intrusif yang menjaga privasi, Candanedo dan Feldheim (2016) menunjukkan bahwa perubahan parameter fisik lingkungan dalam ruang—meliputi suhu ruangan (Temperature), kelembapan relatif (Humidity), intensitas cahaya (Light), dan konsentrasi gas karbon dioksida (CO2)—berkaitan erat dengan keberadaan serta aktivitas metabolisme penghuni ruang kantor.

Meskipun hubungan antara parameter lingkungan dan keterisian ruangan tampak intuitif, batas pemisahan antar-kelas di dunia nyata bersifat non-linear dan bersyarat. Sebagai contoh, intensitas cahaya tinggi di dalam ruangan dapat disebabkan oleh lampu kantor saat ruangan dihuni maupun oleh paparan sinar matahari melalui jendela pada akhir pekan ketika ruangan kosong; demikian pula konsentrasi CO2 dapat tetap tinggi beberapa saat setelah penghuni meninggalkan ruangan. Oleh karena itu, diperlukan model pembelajaran mesin yang mampu mempelajari interaksi non-linear antar-sensor secara simultan. Metode Backpropagation Neural Network (BPNN) yang diperkenalkan oleh Rumelhart, Hinton, dan Williams (1986) memiliki lapisan tersembunyi beraktivasi non-linear yang relevan untuk memodelkan pola multivariat tersebut.

Berdasarkan latar belakang tersebut, proyek ini mengimplementasikan dan mengevaluasi secara sistematis metode Backpropagation Neural Network pada dataset publik UCI Occupancy Detection (ID 357) dengan membandingkan tiga konfigurasi arsitektur jaringan pada empat fitur sensor utama serta menguji skenario komparatif penambahan variabel turunan HumidityRatio. Model terpilih hasil validasi selanjutnya diintegrasikan ke dalam prototipe aplikasi web bernama ROOMSENSE berbasis Streamlit dengan desain antarmuka formal yang konsisten terhadap pipeline pelatihan.


## 1.2 Rumusan Masalah

1. Bagaimana karakteristik distribusi, korelasi, dan kualitas data parameter lingkungan pada dataset UCI Occupancy Detection (ID 357)?
2. Bagaimana merancang tahapan preprocessing dan pembagian data kronologis yang bebas dari kebocoran informasi (data leakage) untuk pelatihan model BPNN?
3. Bagaimana perbandingan kinerja klasifikasi dari tiga konfigurasi arsitektur Backpropagation Neural Network pada empat fitur lingkungan utama (Temperature, Humidity, Light, dan CO2), serta bagaimana pengaruh penambahan fitur turunan HumidityRatio?
4. Bagaimana kinerja generalisasi model BPNN terpilih ketika diuji secara terpisah pada dua dataset pengujian independen (datatest.txt dan datatest2.txt)?
5. Bagaimana mengimplementasikan model BPNN dan objek standardisasi terpilih ke dalam aplikasi prototipe klasifikasi manual ROOMSENSE yang terverifikasi konsisten?


## 1.3 Tujuan

1. Melakukan audit kualitas data dan Exploratory Data Analysis (EDA) secara menyeluruh pada dataset UCI Occupancy Detection.
2. Membangun pipeline preprocessing menggunakan pembagian waktu kronologis dan standardisasi StandardScaler yang di-fit khusus pada data pelatihan.
3. Melatih serta membandingkan tiga konfigurasi arsitektur BPNN menggunakan empat fitur utama dan memilih model terbaik berdasarkan kinerja Validation Set, diikuti pengujian komparatif lima fitur dengan HumidityRatio.
4. Mengevaluasi model BPNN terpilih pada datatest.txt dan datatest2.txt secara terpisah menggunakan metrik Accuracy, Precision, Recall, F1-Score, dan Confusion Matrix beserta analisis kesalahan prediksi.
5. Mengembangkan dan menguji aplikasi prototipe ROOMSENSE berbasis Streamlit dan custom CSS untuk klasifikasi keterisian ruangan berdasarkan input manual empat parameter lingkungan.


## 1.4 Manfaat

1. Manfaat Akademis: Menyajikan bukti empiris yang dapat direproduksi mengenai penerapan BPNN pada masalah klasifikasi biner sensor lingkungan, termasuk dampak kolinearitas fitur turunan terhadap ketahanan generalisasi model lintas periode waktu.
2. Manfaat Praktis: Menghasilkan prototipe perangkat lunak klasifikasi keterisian ruangan (ROOMSENSE) yang dapat dijadikan acuan awal studi kelayakan pemanfaatan sensor lingkungan non-intrusif untuk mendukung efisiensi pengelolaan bangunan.
3. Batasan Penelitian: Dataset berasal dari pengukuran satu ruang kantor pada kondisi pengumpulan data tertentu (Candanedo & Feldheim, 2016), dan aplikasi ROOMSENSE merupakan prototipe klasifikasi input manual—bukan sistem sensor IoT real-time maupun pengendali otomatis HVAC—sehingga hasil model tidak otomatis berlaku untuk seluruh jenis gedung tanpa kalibrasi ulang.


# BAB II — TINJAUAN PUSTAKA


## 2.1 Data Science

Data Science merupakan disiplin ilmu antardisiplin yang memadukan metode statistika, ilmu komputer, algoritma pembelajaran mesin, serta pemahaman domain untuk mengekstraksi pengetahuan yang valid dan dapat ditindaklanjuti dari sekumpulan data terstruktur maupun tidak terstruktur. Alur kerja Data Science yang baik menuntut ketelitian mulai dari perumusan masalah, audit integritas data mentah, eksplorasi pola distribusi, prapemrosesan bebas kebocoran informasi, eksperimen pemodelan terkendali, evaluasi objektif, hingga penyajian produk data berupa aplikasi yang transparan.


## 2.2 Machine Learning

Machine Learning adalah cabang kecerdasan buatan yang memungkinkan sistem komputer mempelajari pola pemetaan dari data historis tanpa diprogram menggunakan aturan kondisional eksplisit satu per satu. Dalam paradigma Supervised Learning, algoritma dilatih menggunakan pasangan matriks fitur input X dan label kebenaran dasar (ground truth) y. Ketika variabel target y hanya memiliki dua kategori diskret yang saling lepas—seperti ruangan tidak terisi (0 = Not Occupied) dan ruangan terisi (1 = Occupied)—tugas pembelajaran tersebut dikategorikan sebagai klasifikasi biner (binary classification).


## 2.3 Backpropagation Neural Network

Backpropagation Neural Network (BPNN) adalah arsitektur jaringan saraf tiruan umpan-maju berlapis banyak (multilayer feedforward perceptron) yang dilatih menggunakan algoritma perambatan balik kesalahan (Rumelhart, Hinton, & Williams, 1986). Jaringan ini tersusun atas lapisan masukan (input layer), satu atau lebih lapisan tersembunyi (hidden layers), serta lapisan keluaran (output layer). Pada tahap perambatan maju (forward propagation), setiap neuron pada lapisan ke-l menghitung kombinasi linear bobot W, vektor masukan a^(l-1), dan bias b, lalu menerapkannya pada fungsi aktivasi non-linear f:

> *z^(l) = W^(l) a^(l-1) + b^(l),    a^(l) = f(z^(l))*  `(2.1)`

Pada lapisan tersembunyi, fungsi aktivasi Rectified Linear Unit (ReLU), yaitu f(z) = max(0, z), digunakan untuk memungkinkan pemelajaran batas keputusan non-linear sekaligus meredam peluruhan gradien. Pada lapisan keluaran klasifikasi biner, digunakan fungsi aktivasi Sigmoid, yaitu σ(z) = 1 / (1 + e^(-z)), yang memetakan keluaran menjadi estimasi probabilitas P(y = 1 | x) pada rentang [0, 1]. Selisih antara probabilitas prediksi y_hat dan label aktual y diukur menggunakan fungsi kerugian Binary Crossentropy (BCE):

> *L_BCE = - (1/N) Σ [ y_i ln(y_hat_i) + (1 - y_i) ln(1 - y_hat_i) ]*  `(2.2)`

Pada tahap backpropagation, turunan parsial fungsi kerugian terhadap setiap bobot dan bias dihitung secara mundur dari lapisan keluaran ke lapisan tersembunyi menggunakan aturan rantai kalkulus (chain rule). Gradien tersebut kemudian digunakan oleh algoritma optimisasi seperti Adaptive Moment Estimation (Adam) untuk memperbarui parameter jaringan secara iteratif dengan laju belajar (learning rate) tertentu.


## 2.4 Permasalahan / Domain yang Diteliti (Occupancy Detection)

Deteksi keterisian ruangan (occupancy detection) bertujuan mengidentifikasi status kehadiran manusia di dalam suatu zona bangunan pada waktu tertentu. Berdasarkan kajian Candanedo dan Feldheim (2016), kehadiran manusia di ruang kantor tertutup memicu perubahan terukur pada kondisi mikro-iklim ruangan: metabolisme tubuh manusia dan pengoperasian komputer menambah beban panas sensibel, proses pernapasan mengemisikan gas CO2 dan uap air secara kontinu, serta aktivitas kerja umumnya membutuhkan penyalaan lampu ruangan.


## 2.5 Dataset

Penelitian ini menggunakan dataset publik resmi Occupancy Detection (Dataset ID 357) yang dipublikasikan oleh Candanedo (2016) pada UCI Machine Learning Repository di bawah lisensi Creative Commons Attribution 4.0 International (CC BY 4.0) dengan pengenal objek digital https://doi.org/10.24432/C5X01N. Data direkam pada sebuah ruang kantor berdimensi 5,85 m × 3,50 m × 3,53 m di Mons, Belgia pada bulan Februari 2015 dengan interval pencatatan sekitar satu menit, sementara label kebenaran dasar (Occupancy 0/1) diverifikasi dari foto kamera digital berstempel waktu.


## 2.6 Fitur yang Digunakan

Pemilihan setiap fitur input pada proyek ini tidak didasarkan pada asumsi subjektif, melainkan merujuk langsung pada bukti ilmiah penelitian Candanedo dan Feldheim (2016). Empat parameter sensor murni ditetapkan sebagai fitur utama model BPNN, sedangkan satu variabel turunan psikrometrik diuji secara khusus pada skenario eksperimen tambahan sebagaimana dirangkum pada Tabel 2.1.

**Tabel 2.1** Penjelasan Fisis, Peran, dan Referensi Ilmiah Setiap Variabel Fitur

| Nama Variabel | Satuan | Peran dalam Proyek | Alasan Pemilihan & Referensi Pendukung |
| --- | --- | --- | --- |
| Temperature | °C | Fitur Utama 1 | Mengukur suhu udara ruang. Beban kalor dari tubuh penghuni dan perangkat kerja menaikkan suhu ruang kantor saat ditempati (Candanedo & Feldheim, 2016). |
| Humidity | % (RH) | Fitur Utama 2 | Mengukur kelembapan relatif udara ruang. Transpirasi dan respirasi penghuni serta pertukaran udara memengaruhi dinamika uap air ruangan (Candanedo & Feldheim, 2016). |
| Light | Lux | Fitur Utama 3 | Mengukur iluminansi cahaya ruang. Pencahayaan buatan dinyalakan saat ruang kerja aktif digunakan, menjadikannya indikator pembeda kuat namun tetap membutuhkan sensor pendamping saat terkena cahaya matahari alami (Candanedo & Feldheim, 2016). |
| CO2 | ppm | Fitur Utama 4 | Mengukur konsentrasi karbon dioksida dalam ruang. Respirasi manusia menghasilkan emisi langsung CO2 sehingga konsentrasinya terakumulasi di atas level udara latar saat ruangan berpenghuni (Candanedo & Feldheim, 2016). |
| HumidityRatio | kg/kg-air | Fitur Eksperimen Tambahan | Besaran turunan yang dihitung secara matematis dari Temperature dan Humidity. Dipisahkan dari 4 fitur utama untuk menguji efek redundansi/kolinearitas sesuai temuan Candanedo & Feldheim (2016) bahwa pemakaian seluruh fitur tidak selalu meningkatkan akurasi. |


## 2.7 Penelitian Terdahulu

**Tabel 2.2** Ringkasan Penelitian Terdahulu yang Menjadi Rujukan Utama Domain dan Dataset

| Peneliti & Tahun | Judul & Jurnal | Metode yang Diteliti | Temuan Utama & Posisi Penelitian Ini |
| --- | --- | --- | --- |
| Candanedo & Feldheim (2016) | Accurate occupancy detection of an office room from light, temperature, humidity and CO2 measurements using statistical learning models (Energy and Buildings, 112, 28–39) | Linear Discriminant Analysis (LDA), CART, dan Random Forest (RF) | Kombinasi sensor cahaya, suhu, kelembapan, dan CO2 efektif mendeteksi keterisian ruang kantor; pemilihan subset fitur yang tepat sering kali lebih akurat dibanding memakai semua fitur sekaligus. Penelitian kami menggunakan dataset yang sama namun menerapkan metode utama Backpropagation Neural Network (BPNN) serta mengembangkannya menjadi prototipe aplikasi ROOMSENSE. |
| Rumelhart, Hinton, & Williams (1986) | Learning representations by back-propagating errors (Nature, 323, 533–536) | Backpropagation pada Jaringan Saraf Berlapis | Merumuskan perambatan balik gradien kesalahan yang memungkinkan lapisan tersembunyi mempelajari representasi non-linear dari fitur masukan. Menjadi landasan algoritma pemodelan utama proyek ini. |


# BAB III — METODOLOGI


## 3.1 Tahapan Penelitian

Penelitian kuantitatif eksperimental ini dilaksanakan secara bertahap dengan pengendalian titik periksa (checkpoint) ketat yang meliputi: (1) identifikasi masalah dan penyusunan research blueprint, (2) penyalinan dan audit menyeluruh ketiga file dataset mentah tanpa modifikasi, (3) pemahaman data dan Exploratory Data Analysis khusus pada data pengembangan, (4) pembagian kronologis serta standardisasi fitur bebas data leakage, (5) perancangan dan pelatihan tiga konfigurasi utama BPNN serta eksperimen komparatif fitur tambahan, (6) pemilihan model terbaik murni berdasarkan Validation Set diikuti evaluasi satu arah terpisah pada kedua data uji UCI, serta (7) implementasi dan pengujian terotomatisasi prototipe aplikasi Streamlit ROOMSENSE.


## 3.2 Sumber Data

Sumber data primer penelitian ini adalah repositori resmi UCI Machine Learning Repository untuk dataset Occupancy Detection (ID 357, https://archive.ics.uci.edu/dataset/357/occupancy+detection, diakses pada 30 November 2026). Paket data terdiri atas tiga file teks berformat comma-separated values hasil ekspor bahasa R, yaitu datatraining.txt, datatest.txt, dan datatest2.txt yang disimpan secara utuh pada direktori 02_DATASET/raw/.


## 3.3 Deskripsi Dataset

**Tabel 3.1** Struktur Kolom Aktual Hasil Pembacaan File Dataset UCI Occupancy Detection

| Nama Kolom / Indeks | Tipe Data | Satuan | Peran Metodologis |
| --- | --- | --- | --- |
| id (Indeks baris R) | int64 | - | Penanda urut baris mentah; dikecualikan dari fitur model |
| date | str / datetime | YYYY-MM-DD HH:MM:SS | Stempel waktu pengukuran (~1 menit); acuan urut kronologis, bukan fitur model |
| Temperature | float64 | °C | Fitur input utama ke-1 |
| Humidity | float64 | % | Fitur input utama ke-2 |
| Light | float64 | Lux | Fitur input utama ke-3 |
| CO2 | float64 | ppm | Fitur input utama ke-4 |
| HumidityRatio | float64 | kg/kg-air | Fitur tambahan khusus eksperimen komparatif 5 fitur |
| Occupancy | int64 | Biner {0, 1} | Variabel target (0 = Not Occupied, 1 = Occupied) |


## 3.4 Pemilihan Fitur

Matriks fitur utama dikunci pada urutan baku ['Temperature', 'Humidity', 'Light', 'CO2']. Kolom id dan date dilarang masuk ke dalam model untuk mencegah penghafalan urutan indeks maupun kebocoran waktu spesifik, sehingga model murni mengambil keputusan dari kondisi fisik lingkungan ruangan. Variabel HumidityRatio hanya dimasukkan pada skenario eksperimen komparatif lima fitur ['Temperature', 'Humidity', 'Light', 'CO2', 'HumidityRatio'] menggunakan konfigurasi arsitektur terbaik hasil validasi.


## 3.5 Preprocessing

Tahap preprocessing memeriksa ketiadaan missing value, string kosong, kesalahan tipe numerik, serta duplikasi baris dan stempel waktu. Berdasarkan analisis fisik pada tahap EDA, nilai ekstrem (outlier) tidak dihapus karena merepresentasikan fenomena lingkungan nyata seperti paparan sinar matahari siang hari dan akumulasi respirasi jam kerja. Untuk mengatasi perbedaan rentang satuan yang mencapai ribuan satuan (misalnya CO2 412,75–2.028,50 ppm dibanding Temperature 19,00–23,18 °C), diterapkan standardisasi z-score menggunakan StandardScaler:

> *z = (x - μ_train) / σ_train*  `(3.1)`

Untuk mencegah data leakage secara mutlak, parameter rata-rata μ_train dan simpangan baku σ_train dihitung (fit) hanya dari subset Training. Subset Validation, datatest.txt, datatest2.txt, dan input pengguna pada aplikasi hanya dikenai operasi transform menggunakan objek scaler yang sama persis.


## 3.6 Pembagian Data

Mengingat dataset bersifat runtun waktu (time-series) dengan interval satu menit, pembagian acak (random split) dihindari karena akan menempatkan menit-menit bersebelahan secara bergantian di training dan validation. Oleh sebab itu, datatraining.txt diurutkan berdasarkan date dan dibagi secara kronologis dengan proporsi 80% awal sebagai Training Set dan 20% akhir sebagai Validation Set, sementara kedua file uji resmi UCI dipertahankan terpisah sepenuhnya sebagaimana dirinci pada Tabel 3.2.

**Tabel 3.2** Skema Pembagian Data Kronologis dan Distribusi Kelas Setiap Subset

| Subset Data | Sumber File | Rentang Waktu Aktual | Jumlah Baris | Kelas 0 (Not Occupied) | Kelas 1 (Occupied) |
| --- | --- | --- | --- | --- | --- |
| Training Set (80% Awal) | datatraining.txt | 2015-02-04 17:51:00 – 2015-02-09 06:23:59 | 6,514 | 5,373 (82.48%) | 1,141 (17.52%) |
| Validation Set (20% Akhir) | datatraining.txt | 2015-02-09 06:24:59 – 2015-02-10 09:33:00 | 1,629 | 1,041 (63.90%) | 588 (36.10%) |
| Test Set 1 (Terpisah) | datatest.txt | 2015-02-02 14:19:00 – 2015-02-04 10:43:00 | 2,665 | 1,693 (63.53%) | 972 (36.47%) |
| Test Set 2 (Terpisah) | datatest2.txt | 2015-02-11 14:48:00 – 2015-02-18 09:19:00 | 9,752 | 7,703 (78.99%) | 2,049 (21.01%) |


## 3.7 Perancangan Arsitektur BPNN

Seluruh model BPNN diimplementasikan menggunakan API Sequential pada TensorFlow 2.22.0 / Keras 3.16.0. Lapisan masukan menerima vektor berdimensi 4 (atau 5 pada eksperimen komparatif), diteruskan ke satu atau dua lapisan Dense tersembunyi beraktivasi ReLU dengan inisialisasi bobot GlorotUniform deterministik, dan diakhiri lapisan keluaran tunggal beraktivasi Sigmoid.


## 3.8 Parameter Model

Seluruh eksperimen dikendalikan menggunakan random_seed = 42, fungsi kerugian binary_crossentropy, algoritma optimisasi Adam, ukuran batch awal 16, serta ambang keputusan klasifikasi (threshold) 0,50. Untuk mencegah overfitting, diterapkan mekanisme EarlyStopping yang memantau val_loss dengan patience = 15 epoch dan restore_best_weights = True sehingga bobot jaringan yang disimpan selalu berasal dari epoch dengan nilai validation loss terendah.


## 3.9 Skenario Eksperimen

**Tabel 3.3** Konfigurasi Tiga Eksperimen Utama BPNN (4 Fitur) dan Skenario Komparatif (5 Fitur)

| ID Eksperimen | Jumlah Fitur | Hidden Layer | Neuron Hidden | Aktivasi | Optimizer & LR | Batch Size | Maks. Epoch |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Model 1 (experiment_01) | 4 Fitur Utama | 1 | 8 | ReLU -> Sigmoid | Adam (0,01) | 16 | 100 |
| Model 2 (experiment_02) | 4 Fitur Utama | 2 | 16 -> 8 | ReLU -> Sigmoid | Adam (0,01) | 16 | 100 |
| Model 3 (experiment_03) | 4 Fitur Utama | 2 | 32 -> 16 | ReLU -> Sigmoid | Adam (0,001) | 16 | 200 |
| Eksperimen 4 (experiment_04_5feat) | 5 Fitur (+HR) | Mengikuti Terbaik | Mengikuti Terbaik | ReLU -> Sigmoid | Mengikuti Terbaik | 16 | Mengikuti Terbaik |


## 3.10 Metode Evaluasi

Mengingat proporsi kelas tidak seimbang (~78,8% kelas 0 berbanding ~21,2% kelas 1 pada datatraining.txt dan datatest2.txt), kinerja model dievaluasi menggunakan lima komponen utama berdasarkan elemen Confusion Matrix (True Positive / TP, True Negative / TN, False Positive / FP, dan False Negative / FN):

> *Accuracy = (TP + TN) / (TP + TN + FP + FN)*  `(3.2)`

> *Precision = TP / (TP + FP),    Recall = TP / (TP + FN)*  `(3.3)`

> *F1-Score = 2 × (Precision × Recall) / (Precision + Recall)*  `(3.4)`

Pemilihan model utama terbaik dilakukan murni berdasarkan Validation F1-Score tertinggi (dengan Validation Loss sebagai pemutus imbang). Pengujian pada datatest.txt dan datatest2.txt dilakukan satu kali di tahap akhir dan dilaporkan secara terpisah.


## 3.11 Perancangan Aplikasi

Prototipe aplikasi ROOMSENSE — Occupancy Intelligence System dibangun menggunakan kerangka kerja Streamlit 1.68.0 dengan penataan gaya khusus (custom CSS) berpalet formal navy (#0F2744 / #1B365D), putih, dan aksen cyan (#00809D). Aplikasi terdiri atas lima halaman terstruktur: (1) Dashboard, (2) Classification untuk input manual keempat fitur utama beserta validasi batas fisik dan tampilan probabilitas prediksi, (3) Model Information, (4) Evaluation, dan (5) About. Modul inferensi aplikasi memuat langsung best_model.keras, scaler.pkl, dan model_metadata.json serta memverifikasi kesamaan urutan kolom fitur sebelum menjalankan prediksi.


# BAB IV — HASIL DAN PEMBAHASAN


## 4.1 Hasil Data Understanding

Hasil eksekusi skrip audit 02_DATASET/audit_dataset.py membuktikan bahwa total observasi gabungan dari ketiga file mentah adalah tepat 20,560 baris (8.143 pada datatraining.txt, 2.665 pada datatest.txt, dan 9.752 pada datatest2.txt), cocok 100% dengan pencatatan metadata UCI. Seluruh file memiliki 0 missing value, 0 string kosong, 0 nilai non-numerik, 0 duplikasi baris penuh, 0 duplikasi timestamp, serta 0 tumpang tindih rentang waktu antar-file sebagaimana dirangkum pada Tabel 4.1.

**Tabel 4.1** Hasil Audit Aktual Ketiga File Dataset UCI Occupancy Detection

| Nama File | Jumlah Baris | Periode Waktu Aktual | Missing / Duplikasi | Kelas 0 (Not Occupied) | Kelas 1 (Occupied) |
| --- | --- | --- | --- | --- | --- |
| datatraining.txt | 8,143 | 2015-02-04 17:51:00 s.d. 2015-02-10 09:33:00 | 0 / 0 | 6,414 (78.77%) | 1,729 (21.23%) |
| datatest.txt | 2,665 | 2015-02-02 14:19:00 s.d. 2015-02-04 10:43:00 | 0 / 0 | 1,693 (63.53%) | 972 (36.47%) |
| datatest2.txt | 9,752 | 2015-02-11 14:48:00 s.d. 2015-02-18 09:19:00 | 0 / 0 | 7,703 (78.99%) | 2,049 (21.01%) |

**Tabel 4.2** Statistik Deskriptif dan Pemeriksaan Nilai Ekstrem (1,5 × IQR) pada datatraining.txt (n = 8.143)

| Variabel | Mean | Std | Min | Median | Max | Skewness | Nilai > Pagar IQR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Temperature (°C) | 20.6191 | 1.0169 | 19.0000 | 20.3900 | 23.1800 | 0.451 | 0 (0.00%) |
| Humidity (%) | 25.7315 | 5.5312 | 16.7450 | 26.2225 | 39.1175 | 0.272 | 0 (0.00%) |
| Light (Lux) | 119.5194 | 194.7558 | 0.0000 | 0.0000 | 1546.3333 | 1.237 | 15 (0.18%) |
| CO2 (ppm) | 606.5462 | 314.3209 | 412.7500 | 453.5000 | 2028.5000 | 2.381 | 1,063 (13.05%) |
| HumidityRatio (kg/kg) | 0.0039 | 0.0009 | 0.0027 | 0.0038 | 0.0065 | 0.617 | 118 (1.45%) |

**Tabel 4.3** Perbandingan Statistik Fitur per Kelas Target dan Korelasi Pearson terhadap Occupancy pada datatraining.txt

| Fitur | Kelas 0 (Mean ± Std) | Kelas 0 Median | Kelas 1 (Mean ± Std) | Kelas 1 Median | Korelasi Pearson (r) |
| --- | --- | --- | --- | --- | --- |
| Temperature (°C) | 20.33 ± 0.91 | 20.20 | 21.67 ± 0.62 | 21.77 | 0.538 |
| Humidity (%) | 25.35 ± 5.29 | 26.19 | 27.15 ± 6.13 | 26.44 | 0.133 |
| Light (Lux) | 27.78 ± 89.60 | 0.00 | 459.85 ± 42.29 | 454.00 | 0.907 |
| CO2 (ppm) | 490.32 ± 152.92 | 446.00 | 1037.70 ± 377.60 | 944.00 | 0.712 |
| HumidityRatio (kg/kg) | 0.00 ± 0.00 | 0.00 | 0.00 ± 0.00 | 0.00 | 0.300 |

![Gambar 4.1](figures/01_target_distribution.png)
*Gambar 4.1 Distribusi Variabel Target Occupancy pada datatraining.txt dan Perbandingan Lintas File UCI*

![Gambar 4.2](figures/02_hist_temperature.png)
*Gambar 4.2 Histogram dan Kepadatan Distribusi Temperature (°C) Berdasarkan Kelas Occupancy*

![Gambar 4.3](figures/03_hist_humidity.png)
*Gambar 4.3 Histogram dan Kepadatan Distribusi Humidity (%) Berdasarkan Kelas Occupancy*

![Gambar 4.4](figures/04_hist_light.png)
*Gambar 4.4 Histogram dan Kepadatan Distribusi Light (Lux) Berdasarkan Kelas Occupancy*

![Gambar 4.5](figures/05_hist_co2.png)
*Gambar 4.5 Histogram dan Kepadatan Distribusi CO2 (ppm) Berdasarkan Kelas Occupancy*

![Gambar 4.6](figures/06_correlation_heatmap.png)
*Gambar 4.6 Matriks Korelasi Pearson dan Spearman Antar-Fitur Lingkungan dan Target Occupancy*

![Gambar 4.7](figures/07_boxplots_by_occupancy.png)
*Gambar 4.7 Boxplot Perbandingan Kuartil Keempat Fitur Utama Berdasarkan Kelas Occupancy*

![Gambar 4.8](figures/08_temporal_feature_relationship.png)
*Gambar 4.8 Profil Runtun Waktu Parameter Lingkungan dan Status Occupancy (4–10 Februari 2015)*

Berdasarkan Gambar 4.1 hingga Gambar 4.8 serta Tabel 4.3, ditemukan tiga pola analitis utama. Pertama, seluruh 5.160 observasi dengan Light = 0 Lux berstatus Not Occupied (0), namun dari 2.983 observasi dengan Light > 0 Lux terdapat 1.254 observasi (42,04%) yang berstatus Not Occupied (0). Gambar 4.8 membuktikan bahwa pada Sabtu siang, 7 Februari 2015 (akhir pekan ketika ruang kantor kosong), sinar matahari langsung menembus jendela sehingga Light melonjak hingga 1.546,33 Lux dan Temperature naik ke 23,10 °C, tetapi konsentrasi CO2 tetap datar di sekitar 450 ppm karena tidak ada aktivitas pernapasan manusia. Kedua, korelasi Pearson antara Humidity dan HumidityRatio sangat tinggi (r = 0,955; Spearman ρ = 0,940), memvalidasi pemisahan HumidityRatio dari 4 fitur utama. Ketiga, seluruh nilai di atas pagar IQR pada Light (15 baris) dan CO2 (1.063 baris) terbukti merupakan fenomena fisik nyata sehingga tidak dihapus.


## 4.2 Hasil Preprocessing

**Tabel 4.4** Parameter StandardScaler (Fit pada Training Set, n = 6.514) dan Statistik Rata-Rata Pasca-Transformasi

| Fitur Utama | μ_train | σ_train | Mean Z_train | Std Z_train | Mean Z_val | Mean Z_test1 | Mean Z_test2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Temperature | 20.603077 | 1.072751 | 0.0000 | 1.0000 | +0.0746 | +0.7745 | +0.3717 |
| Humidity | 23.832866 | 4.247277 | 0.0000 | 1.0000 | +2.2346 | +0.3581 | +1.4266 |
| Light | 108.736276 | 187.801034 | 0.0000 | 1.0000 | +0.2870 | +0.4499 | +0.0763 |
| CO2 | 535.573909 | 183.162484 | -0.0000 | 1.0000 | +1.9369 | +0.9955 | +1.1883 |

![Gambar 4.9](figures/scaling_comparison_train.png)
*Gambar 4.9 Perbandingan Skala Empat Fitur Utama Sebelum dan Sesudah StandardScaler pada Training Set*

Tabel 4.4 dan Gambar 4.9 memperlihatkan bahwa setelah transformasi StandardScaler, keempat fitur pada Z_train memiliki rata-rata tepat 0,0000 dan simpangan baku 1,0000, sedangkan Z_val, Z_test1, dan Z_test2 memiliki rata-rata tak-nol (misalnya Mean Z_val CO2 = +1,9369 dan Mean Z_test2 Humidity = +1,4266). Hal ini menjadi bukti matematis bahwa proses fitting scaler murni menggunakan 6.514 baris Training Set tanpa kebocoran data dari subset validasi maupun pengujian.


## 4.3 Hasil Training

Pelatihan tiga konfigurasi utama BPNN (4 fitur) dan satu konfigurasi komparatif (5 fitur) dijalankan pada lingkungan Python 3.12.16 dan TensorFlow 2.22.0 dengan random_seed = 42. Karena setiap 1 epoch pada 6.514 sampel dengan batch_size = 16 mengeksekusi 408 langkah pembaruan gradien Adam, konvergensi batas keputusan tercapai pada epoch awal. Mekanisme EarlyStopping (patience = 15, restore_best_weights = True) menghentikan pelatihan secara otomatis ketika val_loss mulai meningkat akibat perbedaan kondisi kelembapan periode latih dan validasi, serta mengembalikan bobot dari epoch validasi terbaik.

![Gambar 4.10](figures/learning_curves.png)
*Gambar 4.10 Kurva Binary Crossentropy Loss dan Accuracy pada Model Terpilih (Model 2: 4 -> 16 -> 8 -> 1)*


## 4.4 Hasil Eksperimen Model

**Tabel 4.5** Hasil Pelatihan dan Metrik Validation Set (n = 1.629) Seluruh Konfigurasi Eksperimen BPNN

| Eksperimen | Arsitektur | LR | Epoch (Best) | Param | Waktu | Val Loss | Val Acc | Val Prec | Val Rec | Val F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| experiment_01 | 4 fitur (8) | 0.01 | 40/100 (best=25) | 49 | 38.08 dtk | 0.0885 | 95.95% | 99.81% | 88.95% | 94.06% |
| experiment_02 | 4 fitur (16-8) | 0.01 | 17/100 (best=2) | 225 | 17.74 dtk | 0.1085 | 96.38% | 99.81% | 90.14% | 94.73% |
| experiment_03 | 4 fitur (32-16) | 0.001 | 16/200 (best=1) | 705 | 16.28 dtk | 0.1205 | 96.26% | 100.00% | 89.63% | 94.53% |
| experiment_04_5feat | 5 fitur (16-8) | 0.01 | 16/100 (best=1) | 241 | 16.30 dtk | 0.3101 | 94.72% | 100.00% | 85.37% | 92.11% |

![Gambar 4.11](figures/validation_comparison_curves.png)
*Gambar 4.11 Perbandingan Kurva Validation Loss dan Skor Metrik Validasi Antar-Eksperimen*

Berdasarkan Tabel 4.5, Model 2 (experiment_02: 4 -> 16 -> 8 -> 1, Adam lr = 0,01, 225 parameter) meraih kinerja terbaik pada Validation Set dengan Validation F1-Score tertinggi sebesar 94,73% (0,947274), Validation Accuracy tertinggi sebesar 96,38%, Validation Recall tertinggi sebesar 90,14% (TN = 1.040, FP = 1, FN = 58, TP = 530), dan Balanced Accuracy tertinggi sebesar 95,02%. Oleh karena itu, Model 2 ditetapkan sebagai model utama terpilih sebelum menyentuh dataset pengujian.


## 4.5 Evaluasi Model

**Tabel 4.6** Hasil Evaluasi Final Terpisah Model Terpilih (Model 2: 4 -> 16 -> 8 -> 1) pada Validation, datatest.txt, dan datatest2.txt

| Subset Evaluasi | Jumlah Sampel | BCE Loss | Accuracy | Precision | Recall | F1-Score | Confusion Matrix (TN, FP, FN, TP) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Validation Set | 1.629 | 0.1085 | 96.38% | 99.81% | 90.14% | 94.73% | TN=1,040, FP=1, FN=58, TP=530 |
| datatest.txt (Test Set 1) | 2,665 | 0.0784 | 97.86% | 94.55% | 99.90% | 97.15% | TN=1,637, FP=56, FN=1, TP=971 |
| datatest2.txt (Test Set 2) | 9,752 | 0.0565 | 98.49% | 94.19% | 98.93% | 96.50% | TN=7,578, FP=125, FN=22, TP=2,027 |

![Gambar 4.12](figures/01_confusion_matrices_selected_model.png)
*Gambar 4.12 Confusion Matrix Evaluasi Final Terpisah Model Terpilih pada datatest.txt dan datatest2.txt*

Hasil pengujian independen pada Tabel 4.6 dan Gambar 4.12 menunjukkan generalisasi yang sangat kuat. Pada datatest.txt (n = 2.665), model terpilih mencapai Accuracy 97,86%, Precision 94,55%, Recall 99,90% (hanya 1 False Negative dari 972 observasi berpenghuni), dan F1-Score 97,15%. Pada datatest2.txt (n = 9.752), model mencapai Accuracy 98,49%, Precision 94,19%, Recall 98,93%, dan F1-Score 96,50% dengan tingkat kesalahan keseluruhan hanya 1,51% (147 dari 9.752 baris).


## 4.6 Perbandingan Model

**Tabel 4.7** Perbandingan Kinerja Ketiga Model Utama (4 Fitur) dan Eksperimen Tambahan (5 Fitur +HumidityRatio) pada Data Uji

| Model | Fitur (Hidden) | Val F1 | datatest Acc | datatest F1 | datatest Loss | datatest2 Acc | datatest2 F1 | datatest2 Loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Model 1 | 4 (8) | 94.06% | 95.27% | 93.49% | 0.1438 | 89.21% | 75.01% | 0.2047 |
| Model 2 | 4 (16-8) | 94.73% | 97.86% | 97.15% | 0.0784 | 98.49% | 96.50% | 0.0565 |
| Model 3 | 4 (32-16) | 94.53% | 97.82% | 97.10% | 0.0896 | 98.56% | 96.62% | 0.0950 |
| Eksperimen Tambahan 5 Fitur | 5 (16-8) | 92.11% | 97.07% | 96.14% | 0.0853 | 92.00% | 83.04% | 0.1784 |

![Gambar 4.13](figures/02_metrics_comparison_3models_4feat.png)
*Gambar 4.13 Perbandingan Kinerja Tiga Arsitektur Utama BPNN (4 Fitur) pada Validation, datatest, dan datatest2*

![Gambar 4.14](figures/03_feature_comparison_4feat_vs_5feat.png)
*Gambar 4.14 Perbandingan Kinerja 4 Fitur Utama vs 5 Fitur (+HumidityRatio) pada Arsitektur Terbaik [16, 8]*

Perbandingan pada Tabel 4.7, Gambar 4.13, dan Gambar 4.14 mengungkapkan dua temuan krusial. Pertama, arsitektur satu lapisan tersembunyi (Model 1: [8]) mengalami penurunan performa signifikan pada datatest2.txt (F1-Score turun ke 75,01% dengan 582 FP dan 470 FN), sedangkan arsitektur dua lapisan tersembunyi (Model 2 dan Model 3) mampu mempertahankan F1-Score di atas 96,50%. Model 2 unggul dengan BCE Loss terendah pada kedua dataset uji (0,0784 dan 0,0565) serta jumlah parameter 3,1 kali lebih hemat dibanding Model 3 (225 berbanding 705 parameter). Kedua, pada eksperimen komparatif fitur tambahan, penambahan HumidityRatio justru menurunkan performa di seluruh subset evaluasi—terutama pada datatest2.txt di mana F1-Score turun drastis dari 96,50% menjadi 83,04% (FP melonjak dari 125 menjadi 641). Hal ini disebabkan oleh kolinearitas tinggi antara Humidity dan HumidityRatio (r = 0,955) yang menggandakan kepekaan bobot jaringan terhadap peningkatan kelembapan udara pada periode pengujian minggu kedua.


## 4.7 Analisis Hasil

**Tabel 4.8** Profil Nilai Median Sensor dan Rata-Rata Probabilitas Prediksi Berdasarkan Kelompok Hasil Klasifikasi (TN, FP, FN, TP)

| Dataset Uji | Kategori | Jumlah Baris | Mean Prob | Median Temp (°C) | Median Hum (%) | Median Light (Lux) | Median CO2 (ppm) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| datatest.txt | TN | 1,637 | 0.0025 | 20.70 | 24.15 | 0.00 | 475.75 |
| datatest.txt | FP | 56 | 0.9319 | 22.40 | 25.08 | 422.15 | 809.40 |
| datatest.txt | FN | 1 | 0.0411 | 20.29 | 22.79 | 217.20 | 441.60 |
| datatest.txt | TP | 971 | 0.9544 | 22.68 | 27.14 | 461.00 | 1038.50 |
| datatest2.txt | TN | 7,578 | 0.0139 | 20.55 | 30.29 | 0.00 | 584.58 |
| datatest2.txt | FP | 125 | 0.8253 | 22.36 | 28.60 | 351.75 | 638.00 |
| datatest2.txt | FN | 22 | 0.3382 | 21.29 | 32.60 | 419.00 | 574.50 |
| datatest2.txt | TP | 2,027 | 0.9468 | 21.89 | 29.00 | 449.00 | 896.50 |

![Gambar 4.15](figures/04_error_analysis_probability_distribution.png)
*Gambar 4.15 Distribusi Probabilitas Output Sigmoid Model Terpilih pada datatest.txt dan datatest2.txt*

Analisis kesalahan pada Tabel 4.8 menunjukkan bahwa dari total 7.611 menit gelap (Light = 0 Lux) gabungan di kedua data uji, tidak terdapat satu pun kesalahan False Positive (0 FP). Seluruh kesalahan False Positive (56 baris di datatest.txt dan 125 baris di datatest2.txt) terjadi pada menit-menit jeda ketika ruangan berlabel kosong namun lampu kantor masih dibiarkan menyala terang (median Light 422,15 Lux dan 351,75 Lux) disertai sisa konsentrasi CO2 yang masih tinggi (median 809,40 ppm dan 638,00 ppm), misalnya pada pukul 17:34–17:38 sesaat setelah penghuni keluar ruangan. Sebaliknya, satu-satunya False Negative pada datatest.txt terjadi tepat pada 2015-02-03 07:36:00 (Light = 217,2 Lux, CO2 = 441,6 ppm, Temperature = 20,29 °C), yaitu menit pertama kedatangan pagi hari sebelum suhu dan akumulasi CO2 meningkat.


## 4.8 Implementasi Aplikasi

Model terpilih (best_model.keras), objek standardisasi (scaler.pkl), dan berkas metadata (model_metadata.json) diimplementasikan ke dalam aplikasi web prototipe ROOMSENSE pada direktori 07_APPLICATION/. Aplikasi menyediakan lima halaman navigasi: Dashboard, Classification, Model Information, Evaluation, dan About. Pada halaman Classification, pengguna memasukkan nilai Temperature, Humidity, Light, dan CO2 secara manual atau memilih tombol prasetel skenario terukur, lalu modul components/inference.py memvalidasi batas fisik input, menyusun DataFrame dengan urutan kolom terkunci, menerapkan transformasi scaler.pkl, serta menampilkan status prediksi Occupied / Not Occupied beserta nilai probabilitas dan z-score keempat fitur.

**Tabel 4.9** Hasil Pengujian Otomatis Aplikasi ROOMSENSE (07_APPLICATION/test_application.py)

| Aspek Pengujian | Prosedur Verifikasi | Hasil Aktual | Status |
| --- | --- | --- | --- |
| Kecocokan Artefak & Urutan Fitur | Validasi silang model_metadata.json, best_model.keras, dan scaler.pkl | Dimensi input 4; urutan kolom identik ['Temperature', 'Humidity', 'Light', 'CO2'] | LULUS |
| Paritas Prediksi vs Pipeline | Uji konsistensi pada 100 sampel datatest & datatest2 | Selisih probabilitas maks = 9.7e-08; salah kelas = 0 | LULUS |
| Validasi Batas Input & Domain | Uji 8 input cacat & uji ekstrapolasi di luar rentang latih | 8/8 input cacat ditolak; peringatan ekstrapolasi aktif | LULUS |
| Uji Render & Interaksi 5 Halaman | Eksekusi headless streamlit.testing.v1.AppTest pada app.py dan 5 halaman | 0 exception; simulasi klasifikasi Occupied & Not Occupied akurat | LULUS |


## 4.9 Screenshot Aplikasi

Tampilan antarmuka kelima halaman aplikasi prototipe ROOMSENSE — Occupancy Intelligence System disajikan pada rangkaian tangkapan layar berikut (jalankan perintah `streamlit run 07_APPLICATION/app.py` untuk demonstrasi interaktif langsung).

> *[Tempat Sisip Gambar 4.16: Tampilan Halaman Dashboard Aplikasi ROOMSENSE (`08_REPORT/figures/app_01_dashboard.png`)]*

> *[Tempat Sisip Gambar 4.17: Tampilan Halaman Classification untuk Skenario Ruangan Terisi (Occupied) (`08_REPORT/figures/app_02_classification_occupied.png`)]*

> *[Tempat Sisip Gambar 4.18: Tampilan Halaman Classification untuk Skenario Ruangan Kosong (Not Occupied) (`08_REPORT/figures/app_03_classification_empty.png`)]*

> *[Tempat Sisip Gambar 4.19: Tampilan Halaman Model Information Aplikasi ROOMSENSE (`08_REPORT/figures/app_04_model_info.png`)]*

> *[Tempat Sisip Gambar 4.20: Tampilan Halaman Evaluation Aplikasi ROOMSENSE (`08_REPORT/figures/app_05_evaluation.png`)]*


## 4.10 Pembahasan

Secara keseluruhan, rangkaian eksperimen membuktikan bahwa Backpropagation Neural Network dua lapisan tersembunyi (4 -> 16 -> 8 -> 1) mampu memisahkan kondisi keterisian ruangan secara akurat baik pada kondisi hari kerja maupun akhir pekan. Keberhasilan model mengklasifikasikan 1.582 menit siang hari yang terang namun kosong pada datatest2.txt sebagai True Negative membuktikan bahwa jaringan saraf tidak sekadar mengandalkan ambang tunggal sensor Light, melainkan memadukan sinyal Light dengan konsentrasi CO2 dan Temperature secara non-linear. Temuan bahwa empat fitur murni sensor mengungguli lima fitur (+HumidityRatio) juga memperkuat kesimpulan ilmiah Candanedo dan Feldheim (2016) bahwa penyertaan variabel redundan justru menurunkan kemampuan generalisasi model pada periode waktu baru.

Meskipun demikian, terdapat keterbatasan penelitian yang perlu dicermati secara objektif. Pertama, model bekerja berdasarkan pengamatan satu titik waktu (point-in-time) tanpa fitur selisih laju perubahan (turunan waktu CO2), sehingga mengalami keterlambatan deteksi singkat (False Positive) ketika lampu kantor dibiarkan menyala sesaat setelah penghuni keluar ruangan. Kedua, seluruh data pelatihan dan pengujian berasal dari satu ruang kantor pada musim dingin di Eropa; penerapan pada ruangan dengan pencahayaan otomatis, ventilasi mekanis kuat, atau iklim tropis seperti di Indonesia membutuhkan pengambilan data kalibrasi lokal. Ketiga, aplikasi ROOMSENSE merupakan prototipe klasifikasi input manual untuk demonstrasi akademik dan belum terhubung ke perangkat keras sensor secara waktu nyata.


# BAB V — KESIMPULAN


## 5.1 Kesimpulan

1. Audit lokal terhadap dataset resmi UCI Occupancy Detection (ID 357) memverifikasi total 20.560 observasi (8.143 baris datatraining.txt, 2.665 baris datatest.txt, dan 9.752 baris datatest2.txt) tanpa missing value, tanpa duplikasi baris/stempel waktu, serta tanpa tumpang tindih waktu antar-file.
2. Pipeline preprocessing dengan pembagian kronologis 80% Training (6.514 baris) dan 20% Validation (1.629 baris) serta penerapan StandardScaler yang di-fit murni pada data pelatihan terbukti bebas dari data leakage dan mampu menyetarakan perbedaan skala keempat parameter lingkungan.
3. Dari tiga konfigurasi utama BPNN 4 fitur yang diuji, Model 2 (arsitektur 4 -> 16 -> 8 -> 1, aktivasi ReLU/Sigmoid, optimizer Adam lr = 0,01, 225 parameter) terpilih sebagai model terbaik berdasarkan Validation Set dengan skor Validation F1-Score 94,73% dan Validation Accuracy 96,38%. Penambahan fitur kelima HumidityRatio terbukti menurunkan performa validasi (F1-Score turun ke 92,11%) dan pengujian (F1-Score datatest2 turun ke 83,04%) akibat kolinearitas tinggi dengan Humidity (r = 0,955).
4. Pada evaluasi final terpisah tanpa tuning ulang, model BPNN terpilih menghasilkan Accuracy 97,86%, Precision 94,55%, Recall 99,90%, dan F1-Score 97,15% pada datatest.txt, serta Accuracy 98,49%, Precision 94,19%, Recall 98,93%, dan F1-Score 96,50% pada datatest2.txt.
5. Prototipe aplikasi Streamlit ROOMSENSE berhasil diimplementasikan dalam lima halaman terstruktur dan lulus pengujian otomatis 100% dengan selisih probabilitas maksimum 9,7e-8 serta 0 perbedaan kelas terhadap pipeline evaluasi model.


## 5.2 Saran / Pengembangan

1. Penelitian selanjutnya dapat mengeksplorasi penambahan fitur dinamika temporal yang dihitung secara kausal (seperti selisih konsentrasi CO2 antar-menit sebelumnya, ΔCO2) untuk mereduksi False Positive ketika lampu ruangan dibiarkan menyala sesaat setelah penghuni keluar.
2. Untuk penerapan praktis pada bangunan di iklim tropis atau ruang kelas berkapasitas besar, disarankan melakukan pengumpulan data primer lokal dan kalibrasi ulang bobot jaringan saraf (transfer learning / fine-tuning) agar sesuai dengan karakteristik ventilasi gedung setempat.
3. Pengembangan perangkat lunak ke tahap lanjut dapat memisahkan layanan inferensi ke dalam REST API yang terhubung dengan mikrokontroler sensor lingkungan terkalibrasi melalui protokol pengujian lapangan bertahap.


# DAFTAR PUSTAKA

- Candanedo, L. (2016). Occupancy Detection [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5X01N

- Candanedo, L. M., & Feldheim, V. (2016). Accurate occupancy detection of an office room from light, temperature, humidity and CO2 measurements using statistical learning models. Energy and Buildings, 112, 28–39. https://doi.org/10.1016/j.enbuild.2015.11.071

- Keras Team. (2026). Keras documentation: Getting started developer guides. https://keras.io/getting_started/

- Matplotlib Development Team. (2026). Matplotlib documentation. https://matplotlib.org/stable/

- Pandas Development Team. (2026). pandas documentation. https://pandas.pydata.org/docs/

- Python Software Foundation. (2026). Python language documentation. https://www.python.org/

- Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by back-propagating errors. Nature, 323(6088), 533–536. https://doi.org/10.1038/323533a0

- Scikit-learn Developers. (2026). Scikit-learn: Machine learning in Python documentation. https://scikit-learn.org/stable/

- Seaborn Developers. (2026). Seaborn: Statistical data visualization documentation. https://seaborn.pydata.org/

- Streamlit Inc. (2026). Streamlit documentation: Main concepts and installation. https://docs.streamlit.io/get-started/fundamentals/main-concepts

- TensorFlow Developers. (2026). TensorFlow documentation and installation guide. https://www.tensorflow.org/install
