# Daftar Referensi Terverifikasi — Project 3 Data Sains

> **Aturan Sitasi Proyek:**  
> 1. Seluruh referensi menggunakan format **APA Edisi ke-7**.  
> 2. Dilarang menambahkan jurnal, buku, DOI, atau URL yang belum diverifikasi kebenarannya.  
> 3. Hasil akurasi pada artikel penelitian terdahulu (metode LDA, CART, RF) **tidak boleh** diklaim sebagai hasil metode BPNN pada penelitian ini.

---

## 1. Sumber Dataset Utama

- **Sitasi APA 7:**  
  Candanedo, L. (2016). *Occupancy Detection* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5X01N
- **Detail Teknis & Lisensi:**  
  - Dataset ID: `357`  
  - URL Halaman Utama: https://archive.ics.uci.edu/dataset/357/occupancy+detection  
  - URL Arsip File: https://archive.ics.uci.edu/static/public/357/occupancy+detection.zip  
  - Lisensi: Creative Commons Attribution 4.0 International (`CC BY 4.0`)  
  - Tanggal Akses Proyek: 30 November 2026 (21.48 WIB)
- **Digunakan pada Bagian:**  
  BAB I (Konteks data), BAB II (`2.5 Dataset`), BAB III (`3.2 Sumber Data`, `3.3 Deskripsi Dataset`), halaman `Dashboard` dan `About` aplikasi ROOMSENSE.

---

## 2. Artikel Jurnal Utama (Domain Occupancy Detection & Referensi Fitur)

- **Sitasi APA 7:**  
  Candanedo, L. M., & Feldheim, V. (2016). Accurate occupancy detection of an office room from light, temperature, humidity and CO2 measurements using statistical learning models. *Energy and Buildings*, *112*, 28–39. https://doi.org/10.1016/j.enbuild.2015.11.071
- **Tautan Pendukung Resmi:**  
  - Halaman Penerbit (ScienceDirect): https://www.sciencedirect.com/science/article/pii/S0378778815304357  
  - Repositori Institusi (Université de Mons): https://orbi.umons.ac.be/handle/20.500.12907/17305  
  - Repositori Pendamping Data & Skrip Penulis: https://github.com/LuisM78/Occupancy-detection-data
- **Peran Referensi dalam Proyek (Termasuk Kewajiban Referensi Fitur):**  
  1. Menjelaskan urgensi deteksi keterisian ruangan bagi efisiensi energi sistem HVAC dan pencahayaan gedung.  
  2. Menjadi dasar ilmiah pemilihan **keempat fitur utama**:
     - `Temperature` (°C) — dinamika panas ruang akibat keberadaan penghuni dan peralatan kantor.
     - `Humidity` (%) — perubahan kelembapan relatif ruang tertutup.
     - `Light` (Lux) — indikator pencahayaan ruang kerja saat digunakan.
     - `CO2` (ppm) — akumulasi gas hasil respirasi penghuni di dalam ruangan.
  3. Menjelaskan definisi `HumidityRatio` sebagai variabel turunan dari suhu dan kelembapan, sekaligus mendasari pentingnya menguji kombinasi fitur (karena penggunaan seluruh fitur secara serentak tidak selalu menghasilkan peningkatan akurasi).  
  4. Menjelaskan cara pengambilan label kebenaran dasar (*ground truth* `Occupancy` 0/1) melalui kamera berstempel waktu pada pengumpulan dataset asli.  
  5. Menjadi pembanding konteks **Penelitian Terdahulu** (yang menggunakan LDA, CART, dan Random Forest — bukan BPNN).

---

## 3. Referensi Teori Utama Backpropagation Neural Network (BPNN)

- **Sitasi APA 7:**  
  Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature*, *323*(6088), 533–536. https://doi.org/10.1038/323533a0
- **Peran Referensi dalam Proyek:**  
  1. Landasan teori mekanisme *forward propagation*, perhitungan fungsi kesalahan (*error/loss*), dan perambatan balik gradien (*error backpropagation*) menggunakan aturan rantai (*chain rule*) untuk memperbarui bobot dan bias lapisan tersembunyi (*hidden layers*).  
  2. Digunakan pada BAB II (`2.3 Backpropagation Neural Network`) dan BAB III (`3.7 Perancangan Arsitektur BPNN`).

---

## 4. Dokumentasi Resmi Perangkat Lunak dan Pustaka Komputasi

Gunakan referensi dokumentasi resmi berikut untuk menjelaskan perkakas implementasi pada BAB III dan `README.md` (versi spesifik yang digunakan dalam eksperimen merujuk pada `requirements.txt` hasil aktual `.venv`):

1. **Python Software Foundation.** *Python Language Documentation*. https://www.python.org/
2. **TensorFlow Developers.** *TensorFlow Documentation & Installation Guide*. https://www.tensorflow.org/install
3. **Keras Team.** *Keras Getting Started Developer Guides*. https://keras.io/getting_started/
4. **Scikit-learn Developers.** *Scikit-learn: Machine Learning in Python User Guide* (`StandardScaler`, `confusion_matrix`, `accuracy_score`, `precision_score`, `recall_score`, `f1_score`). https://scikit-learn.org/stable/
5. **Pandas Development Team.** *Pandas Documentation*. https://pandas.pydata.org/docs/
6. **Matplotlib Development Team.** *Matplotlib Documentation*. https://matplotlib.org/stable/
7. **Waskom, M.** *Seaborn: Statistical Data Visualization*. https://seaborn.pydata.org/
8. **Streamlit Inc.** *Streamlit Documentation — Main Concepts & Installation*. https://docs.streamlit.io/get-started/fundamentals/main-concepts
9. **Microsoft.** *Visual Studio Code Documentation*. https://code.visualstudio.com/docs
