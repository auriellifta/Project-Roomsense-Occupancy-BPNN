# Ringkasan Data Understanding & Exploratory Data Analysis (CP-03)

> **Tanggal Eksekusi:** Sabtu, 5 Desember 2026 (mencakup target Hari ke-3 Data Understanding & Hari ke-4 `CP-03 EDA`)  
> **Sumber Data Analisis:** `02_DATASET/raw/datatraining.txt` (`n = 8.143` observasi)  
> **Artefak Pendukung:** `03_EDA/eda.ipynb`, `03_EDA/run_eda_analysis.py`, `03_EDA/eda_metrics.json`, dan 8 grafik 300 DPI di `03_EDA/figures/`

---

## 1. Protokol Anti-Data-Leakage pada EDA

Seluruh eksplorasi fitur, statistik deskriptif per kelas, analisis kuartil/*outlier*, korelasi, dan pola runtun waktu dijalankan **secara ketat pada `datatraining.txt` (`n = 8.143`)**. Dua file uji independen (`datatest.txt` dan `datatest2.txt`) tidak digunakan untuk menganalisis hubungan fitur–target agar perancangan preprocessing dan arsitektur BPNN bebas sepenuhnya dari kebocoran informasi data uji.

---

## 2. Informasi Bentuk Data, Tipe Data, Missing Value, dan Duplikasi

- **Dimensi `datatraining.txt`:** `8.143` baris × `7` kolom eksplisit (ditambah indeks `int64` `1..8143` dari penomoran baris R).
- **Tipe Data:** `date` (`str` -> valid `datetime64` interval ~1 menit dari `2015-02-04 17:51:00` s.d. `2015-02-10 09:33:00`), `Temperature` (`float64`), `Humidity` (`float64`), `Light` (`float64`), `CO2` (`float64`), `HumidityRatio` (`float64`), dan `Occupancy` (`int64`).
- **Missing Value & Nilai Non-Numerik:** `0` pada seluruh kolom (tidak diperlukan imputasi).
- **Duplikasi Baris Penuh & Duplikasi Timestamp:** `0` pada seluruh baris. Sebanyak `867` baris memiliki kombinasi angka sensor dan label yang sama pada menit berbeda (terutama malam hari saat `Light = 0 Lux` dan ruangan kosong tunak); baris-baris ini merupakan rekaman fisik valid dan **dipertahankan**.

---

## 3. Statistik Deskriptif Keseluruhan dan Pemeriksaan Outlier IQR (`datatraining.txt`)

| Fitur | Satuan | Mean | Std | Min | Q25 | Median | Q75 | Max | Skewness | Baris di Luar Pagar $1{,}5 \times \text{IQR}$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Temperature` | °C | 20,6191 | 1,0169 | 19,0000 | 19,7000 | 20,3900 | 21,3900 | 23,1800 | 0,4509 | `0` (0,00%) |
| `Humidity` | % | 25,7315 | 5,5312 | 16,7450 | 20,2000 | 26,2225 | 30,5333 | 39,1175 | 0,2720 | `0` (0,00%) |
| `Light` | Lux | 119,5194 | 194,7558 | 0,0000 | 0,0000 | 0,0000 | 256,3750 | 1.546,3333 | 1,2374 | `15` di atas `640,94` (0,18%) |
| `CO2` | ppm | 606,5462 | 314,3209 | 412,7500 | 439,0000 | 453,5000 | 638,8333 | 2.028,5000 | 2,3809 | `1.063` di atas `938,58` (13,05%) |
| `HumidityRatio`* | kg/kg | 0,003863 | 0,000852 | 0,002674 | 0,003078 | 0,003801 | 0,004352 | 0,006476 | 0,6167 | `118` di atas `0,006262` (1,45%) |

*\*Catatan: `HumidityRatio` hanya digunakan untuk skenario eksperimen komparatif 5 fitur.*

---

## 4. Perbandingan Statistik Fitur Berdasarkan Kelas `Occupancy`

| Fitur | Kelas `0` (*Not Occupied*, `n = 6.414`) Mean ± Std | Kelas `0` Median (Q25 – Q75) | Kelas `1` (*Occupied*, `n = 1.729`) Mean ± Std | Kelas `1` Median (Q25 – Q75) |
|---|---|---|---|---|
| `Temperature` (°C) | `20,33 ± 0,91` | `20,20` (`19,50 – 20,89`) | `21,67 ± 0,62` | `21,77` (`21,29 – 22,10`) |
| `Humidity` (%) | `25,35 ± 5,29` | `26,19` (`19,50 – 30,00`) | `27,15 ± 6,13` | `26,44` (`21,24 – 32,98`) |
| `Light` (Lux) | `27,78 ± 89,60` | `0,00` (`0,00 – 0,00`) | `459,85 ± 42,29` | `454,00` (`433,00 – 477,75`) |
| `CO2` (ppm) | `490,32 ± 152,92` | `446,00` (`437,00 – 464,50`) | `1.037,70 ± 377,60` | `944,00` (`796,00 – 1.131,25`) |
| `HumidityRatio` (kg/kg) | `0,00373 ± 0,00075` | `0,00378` (`0,00300 – 0,00427`) | `0,00436 ± 0,00101` | `0,00435` (`0,00342 – 0,00511`) |

---

## 5. Interpretasi Setiap Visualisasi Berdasarkan Pola Aktual

1. **Distribusi Target (`01_target_distribution.png`):**  
   Pada `datatraining.txt`, kelas `0` (*Not Occupied*) berjumlah **6.414 baris (78,77%)** dan kelas `1` (*Occupied*) berjumlah **1.729 baris (21,23%)** — rasio sekitar `3,71 : 1`. Pola serupa muncul pada `datatest2.txt` (`78,99%` vs `21,01%`) karena keduanya mencakup malam hari dan akhir pekan penuh, sedangkan `datatest.txt` memiliki porsi kelas `1` lebih tinggi (`36,47%`) karena direkam pada hari kerja (Senin siang – Rabu pagi). Ketidakseimbangan kelas ini menegaskan kewajiban penggunaan *F1-score*, *Precision*, *Recall*, dan *Confusion Matrix* selain *Accuracy*.

2. **Histogram `Temperature` (`02_hist_temperature.png`):**  
   Suhu berkisar antara `19,00 °C` hingga `23,18 °C` dengan distribusi agak miring ke kanan (*skewness* `0,45`). Saat ruangan tidak terisi (`Occupancy = 0`), distribusi terpusat di sekitar median `20,20 °C`, sedangkan saat terisi (`Occupancy = 1`) bergeser jelas ke kanan dengan median `21,77 °C` akibat panas tubuh penghuni, peralatan kantor, dan pemanasan ruang kerja. Meski demikian, terdapat tumpang tindih di rentang `20,5–23,1 °C`.

3. **Histogram `Humidity` (`03_hist_humidity.png`):**  
   Kelembapan relatif berkisar dari `16,745%` hingga `39,1175%` dengan pola multimodal (beberapa puncak sekitar `19–21%`, `26–27%`, dan `33%`) yang mencerminkan perubahan kondisi cuaca harian selama 6 hari pengukuran. Distribusi kelas `0` (median `26,19%`) dan kelas `1` (median `26,44%`) sangat bertumpuk sehingga `Humidity` secara tunggal memiliki daya pisah linear yang paling lemah, namun tetap berperan memberi konteks kondisi udara ruangan bersama suhu dan $\text{CO}_2$.

4. **Histogram `Light` (`04_hist_light.png`):**  
   Sebanyak **5.160 baris (63,37%)** memiliki nilai tepat `0,00 Lux` (kondisi gelap malam hari), dan **100% dari baris `Light = 0 Lux` berstatus `Not Occupied (0)`** (`0` baris `Occupied` pada kondisi gelap total). Saat ruangan terisi (`Occupancy = 1`), `Light` terkonsentrasi rapat di sekitar pencahayaan lampu kantor standar (`Q25 = 433,0 Lux`, `median = 454,0 Lux`, `Q75 = 477,75 Lux`, `min = 31,0 Lux`, `max = 744,0 Lux`). Sebaliknya, terdapat **1.254 baris berstatus `Not Occupied (0)` yang memiliki `Light > 0 Lux`** (bahkan mencapai nilai maksimum keseluruhan **`1.546,33 Lux`**!), yang membuktikan bahwa `Light > 0` saja tidak cukup untuk menyimpulkan ruangan terisi.

5. **Histogram `CO2` (`05_hist_co2.png`):**  
   Distribusi `CO2` sangat miring ke kanan (*skewness* `2,38`, *kurtosis* `5,78`), dengan puncak tajam di kisaran konsentrasi latar belakang `435–465 ppm` saat ruangan kosong (`median` kelas `0` = `446,0 ppm`). Saat ruangan terisi (`Occupancy = 1`), konsentrasi `CO2` meningkat tajam dengan `median = 944,0 ppm` (`Q25 = 796,0 ppm`, `Q75 = 1.131,25 ppm`, hingga `2.028,5 ppm`). Ekor atas pada kelas `0` (hingga `1.784,5 ppm`) terjadi karena gas $\text{CO}_2$ membutuhkan waktu peluruhan ventilasi setelah penghuni meninggalkan ruangan pada sore hari.

6. **Correlation Heatmap (`06_correlation_heatmap.png`):**  
   - Terhadap `Occupancy`, asosiasi linear Pearson terkuat ditunjukkan oleh **`Light` (`r = 0,907`; Spearman `ρ = 0,805`)**, diikuti **`CO2` (`r = 0,712`; `ρ = 0,657`)**, **`Temperature` (`r = 0,538`; `ρ = 0,533`)**, dan paling rendah **`Humidity` (`r = 0,133`; `ρ = 0,129`)**. *(Korelasi ini menunjukkan asosiasi statistik pada dataset, bukan hubungan sebab-akibat langsung satu arah).*  
   - Antar-fitur, ditemukan kolinearitas sangat tinggi antara **`Humidity` dan `HumidityRatio` (`r = 0,955`; `ρ = 0,940`)**. Fakta aktual ini memvalidasi secara empiris keputusan metodologis proyek untuk tidak memasukkan `HumidityRatio` ke dalam 4 fitur utama, melainkan mengujinya secara terpisah sebagai eksperimen komparatif 5 fitur.

7. **Boxplot per Kelas & Konteks Fisik Outlier (`07_boxplots_by_occupancy.png` & `08_temporal_feature_relationship.png`):**  
   - Profil runtun waktu (`08_temporal_feature_relationship.png`) mengungkap fenomena kunci pada **Sabtu siang, 7 Februari 2015** (akhir pekan, ruangan kosong `Occupancy = 0`): paparan sinar matahari langsung melalui jendela menyebabkan `Light` melonjak hingga **`1.546,33 Lux`** dan `Temperature` naik ke **`23,10 °C`**, **tetapi `CO2` tetap datar di ~`450 ppm`** karena tidak ada aktivitas pernapasan manusia di dalam ruangan.  
   - Fenomena ini memberikan dua kesimpulan krusial bagi pemodelan BPNN:
     1. **Sinergi Multi-Sensor Non-Linear:** Kombinasi `Light`, `Temperature`, `Humidity`, dan `CO2` sangat penting agar jaringan saraf dapat membedakan antara *"ruangan terang & hangat karena sinar matahari akhir pekan (kosong, $\text{CO}_2$ rendah)"* dan *"ruangan terang & hangat karena dihuni pekerja ($\text{CO}_2$ meningkat)"*, serta menangani fase peluruhan $\text{CO}_2$ sore hari ketika lampu sudah dimatikan (`Light = 0`).
     2. **Keputusan Penanganan Outlier:** Seluruh nilai di luar pagar $1{,}5 \times \text{IQR}$ pada `Light` (`15` baris) dan `CO2` (`1.063` baris) merupakan fenomena fisik nyata (cahaya matahari siang hari dan akumulasi respirasi penghuni jam kerja), **bukan kesalahan sensor**. Oleh sebab itu, **tidak ada baris outlier yang dihapus** pada tahap preprocessing (`CP-04`); perbedaan skala satuan antar-fitur (`0–2.028,5 ppm` vs `19–23,18 °C`) akan ditangani melalui standardisasi `StandardScaler` yang di-*fit* khusus pada data *training*.
