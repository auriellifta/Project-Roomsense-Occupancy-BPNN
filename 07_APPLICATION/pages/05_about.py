"""Halaman 5 — About (Tujuan, Sumber Dataset, Referensi, & Batasan Sistem)."""

from __future__ import annotations

import sys
from pathlib import Path
import streamlit as st

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from components.ui_helpers import render_note_box, render_page_header, render_section_title


render_page_header(
    kicker="Documentation, Attribution & Limitations",
    title="Tentang Proyek ROOMSENSE",
    description=(
        "Informasi akademik penelitian Implementasi Backpropagation Neural Network untuk Klasifikasi "
        "Keterisian Ruangan Berdasarkan Parameter Lingkungan (Project 3 Mata Kuliah Data Sains)."
    ),
)

col1, col2 = st.columns([1.05, 1.0], gap="large")

with col1:
    render_section_title("Tujuan Sistem & Penelitian")
    st.markdown(
        """
        1. Mengimplementasikan metode **Backpropagation Neural Network (BPNN)** untuk klasifikasi biner
           keterisian ruang kantor (`0 = Not Occupied`, `1 = Occupied`) berdasarkan empat parameter
           lingkungan (`Temperature`, `Humidity`, `Light`, dan `CO2`).
        2. Mengevaluasi dan membandingkan minimal tiga konfigurasi arsitektur BPNN secara terkendali
           serta menguji dampak penambahan variabel turunan `HumidityRatio` secara objektif.
        3. Menyediakan prototipe antarmuka klasifikasi manual yang menjaga konsistensi penuh terhadap
           urutan fitur, parameter standardisasi `StandardScaler`, dan ambang keputusan hasil validasi.
        """
    )

    render_section_title("Sumber Dataset Resmi")
    st.markdown(
        """
        - **Nama Dataset:** Occupancy Detection (UCI Machine Learning Repository, Dataset ID 357)
        - **Penyusun:** Luis M. Candanedo (Université de Mons)
        - **DOI Resmi:** [https://doi.org/10.24432/C5X01N](https://doi.org/10.24432/C5X01N)
        - **Lisensi:** Creative Commons Attribution 4.0 International (`CC BY 4.0`)
        - **Jumlah Observasi Terverifikasi:** `20.560` baris (`datatraining.txt`: `8.143`, `datatest.txt`: `2.665`, `datatest2.txt`: `9.752`)
        """
    )

with col2:
    render_section_title("Batasan Metodologis dan Operasional Aplikasi")
    st.markdown(
        """
        - **Prototipe Input Manual (Bukan IoT Real-Time):** Aplikasi ini menerima input angka secara
          manual dari pengguna dan tidak membaca aliran sensor perangkat keras secara langsung maupun
          mengendalikan sistem HVAC/pencahayaan gedung.
        - **Spesifisitas Lingkungan Pengukuran:** Model dilatih pada data satu ruang kantor pada kondisi
          pencahayaan dan ventilasi tertentu (Februari 2015). Penerapan pada gedung berbeda dengan ukuran
          ruang, posisi sensor, kapasitas penghuni, atau sistem ventilasi berbeda memerlukan kalibrasi
          dan pelatihan ulang.
        - **Efek Transisi Waktu Nyata:** Kesalahan prediksi model terutama muncul pada menit-menit
          transisi singkat ketika penghuni keluar ruangan sementara lampu kantor dibiarkan tetap menyala
          dan sisa konsentrasi CO2 masih tinggi.
        """
    )

render_section_title("Daftar Referensi Utama (Format APA Edisi ke-7)")
st.markdown(
    """
    - Candanedo, L. (2016). *Occupancy Detection* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5X01N
    - Candanedo, L. M., & Feldheim, V. (2016). Accurate occupancy detection of an office room from light, temperature, humidity and CO2 measurements using statistical learning models. *Energy and Buildings*, *112*, 28–39. https://doi.org/10.1016/j.enbuild.2015.11.071
    - Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature*, *323*(6088), 533–536. https://doi.org/10.1038/323533a0
    """
)

render_note_box(
    "Seluruh metrik, kurva, dan parameter yang ditampilkan di aplikasi ini dimuat langsung dari "
    "artefak hasil eksperimen aktual proyek (<code>05_MODEL/artifacts/model_metadata.json</code> dan "
    "<code>06_EVALUATION/results/</code>)."
)
