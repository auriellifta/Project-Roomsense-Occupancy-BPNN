"""Halaman 2 — Classification (Input Manual 4 Fitur Utama)."""

from __future__ import annotations

import sys
from pathlib import Path
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from components.inference import (
    EXPECTED_MAIN_FEATURES,
    TRAINING_DOMAIN_RANGES,
    predict_occupancy,
)
from components.ui_helpers import (
    get_cached_bundle,
    render_note_box,
    render_page_header,
    render_section_title,
)


PRESETS = {
    "Ruang Kantor Aktif (Jam Kerja)": {
        "Temperature": 22.10,
        "Humidity": 27.20,
        "Light": 454.0,
        "CO2": 980.0,
    },
    "Ruang Kosong (Malam Hari Gelap)": {
        "Temperature": 20.10,
        "Humidity": 25.40,
        "Light": 0.0,
        "CO2": 445.0,
    },
    "Ruang Kosong Akhir Pekan (Sinar Matahari Siang)": {
        "Temperature": 22.80,
        "Humidity": 18.50,
        "Light": 1150.0,
        "CO2": 452.0,
    },
}

bundle = get_cached_bundle()
meta = bundle["metadata"]

for col, default_val in [
    ("Temperature", 21.50),
    ("Humidity", 26.00),
    ("Light", 420.0),
    ("CO2", 750.0),
]:
    st.session_state.setdefault(f"in_{col}", default_val)

render_page_header(
    kicker="Manual Environmental Inference",
    title="Klasifikasi Keterisian Ruangan",
    description=(
        "Masukkan nilai empat parameter lingkungan ruangan untuk memperoleh prediksi kelas keterisian "
        "(Occupied / Not Occupied) beserta probabilitas output dari model BPNN terpilih."
    ),
)

render_section_title("Skenario Contoh Terukur (Opsional untuk Pengujian Cepat)")
preset_cols = st.columns(len(PRESETS))
for idx, (preset_name, vals) in enumerate(PRESETS.items()):
    if preset_cols[idx].button(preset_name, width="stretch"):
        for k, v in vals.items():
            st.session_state[f"in_{k}"] = float(v)
        st.rerun()

col_form, col_output = st.columns([1.05, 1.0], gap="large")

with col_form:
    render_section_title("Form Input Parameter Lingkungan (4 Fitur Utama)")
    with st.form("classification_form", clear_on_submit=False):
        c1, c2 = st.columns(2)
        with c1:
            temp_val = st.number_input(
                "1. Temperature (°C)",
                min_value=-10.0,
                max_value=60.0,
                step=0.1,
                format="%.2f",
                key="in_Temperature",
                help=f"Rentang observasi data latih UCI: {TRAINING_DOMAIN_RANGES['Temperature'][0]:.2f} – {TRAINING_DOMAIN_RANGES['Temperature'][1]:.2f} °C",
            )
            light_val = st.number_input(
                "3. Light (Lux)",
                min_value=0.0,
                max_value=100000.0,
                step=5.0,
                format="%.2f",
                key="in_Light",
                help=f"Rentang observasi data latih UCI: {TRAINING_DOMAIN_RANGES['Light'][0]:.2f} – {TRAINING_DOMAIN_RANGES['Light'][1]:.2f} Lux",
            )
        with c2:
            hum_val = st.number_input(
                "2. Humidity (%)",
                min_value=0.0,
                max_value=100.0,
                step=0.25,
                format="%.2f",
                key="in_Humidity",
                help=f"Rentang observasi data latih UCI: {TRAINING_DOMAIN_RANGES['Humidity'][0]:.2f} – {TRAINING_DOMAIN_RANGES['Humidity'][1]:.2f} %",
            )
            co2_val = st.number_input(
                "4. CO2 (ppm)",
                min_value=250.0,
                max_value=10000.0,
                step=10.0,
                format="%.2f",
                key="in_CO2",
                help=f"Rentang observasi data latih UCI: {TRAINING_DOMAIN_RANGES['CO2'][0]:.2f} – {TRAINING_DOMAIN_RANGES['CO2'][1]:.2f} ppm",
            )

        submitted = st.form_submit_button("Jalankan Klasifikasi BPNN", width="stretch")

with col_output:
    render_section_title("Hasil Klasifikasi Model BPNN")
    try:
        result = predict_occupancy(
            bundle=bundle,
            temperature=temp_val,
            humidity=hum_val,
            light=light_val,
            co2=co2_val,
        )
        status_css = "occupied" if result.predicted_class == 1 else "not-occupied"
        st.markdown(
            f"""
            <div class="rs-result-box {status_css}">
                <div class="rs-result-tag">Status Prediksi Ruangan (Kelas {result.predicted_class})</div>
                <div class="rs-result-status">{result.predicted_label}</div>
                <p class="rs-result-prob">
                    Probabilitas <strong>Occupied (Kelas 1)</strong>: <code>{result.probability_occupied*100:.2f}%</code>
                    &nbsp;|&nbsp;
                    Probabilitas <strong>Not Occupied (Kelas 0)</strong>: <code>{result.probability_not_occupied*100:.2f}%</code><br/>
                    Ambang Keputusan (Threshold Validasi): <code>{result.threshold:.2f}</code>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(min(max(result.probability_occupied, 0.0), 1.0))

        if result.domain_warnings:
            for w in result.domain_warnings:
                st.warning(w)

        vec_rows = []
        units_map = {"Temperature": "°C", "Humidity": "%", "Light": "Lux", "CO2": "ppm"}
        for idx, feat in enumerate(EXPECTED_MAIN_FEATURES, start=1):
            vec_rows.append(
                {
                    "Urutan": idx,
                    "Fitur": feat,
                    "Nilai Input": f"{result.raw_features[feat]:.2f} {units_map[feat]}",
                    "Nilai Terstandardisasi (z-score)": f"{result.scaled_features[feat]:+.4f}",
                }
            )
        st.caption("Vektor Fitur Terurut yang Masuk ke Jaringan BPNN:")
        st.dataframe(pd.DataFrame(vec_rows), width="stretch", hide_index=True)

    except ValueError as exc:
        st.error(f"Validasi input gagal: {exc}")

render_note_box(
    "<strong>Keterangan Sumber Prediksi:</strong> Hasil klasifikasi dan nilai probabilitas di atas "
    "dihasilkan oleh model terlatih <code>best_model.keras</code> dengan transformasi <code>scaler.pkl</code> "
    "berdasarkan angka yang dimasukkan pengguna secara manual (bukan pembacaan sensor fisik langsung)."
)
