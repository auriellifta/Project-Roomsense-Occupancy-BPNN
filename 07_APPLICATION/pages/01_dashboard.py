"""Halaman 1 — Dashboard ROOMSENSE."""

from __future__ import annotations

import sys
from pathlib import Path
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from components.inference import EDA_FIG_DIR
from components.ui_helpers import (
    get_cached_bundle,
    render_metric_cards,
    render_note_box,
    render_page_header,
    render_section_title,
)


bundle = get_cached_bundle()
meta = bundle["metadata"]
prep_meta = bundle["prep_metadata"]
val_m = meta["validation_metrics"]
t1_m = meta["test_metrics"]["datatest"]
t2_m = meta["test_metrics"]["datatest2"]

render_page_header(
    kicker="System Overview",
    title="ROOMSENSE — Occupancy Intelligence System",
    description=(
        "Prototipe klasifikasi keterisian ruangan kantor menggunakan metode Backpropagation Neural Network "
        "(BPNN) berdasarkan empat parameter lingkungan: suhu, kelembapan relatif, intensitas cahaya, dan CO2."
    ),
)

render_note_box(
    "<strong>Catatan Batasan Sistem:</strong> Aplikasi ini adalah prototipe akademik berbasis input manual "
    "pengguna untuk mendemonstrasikan inferensi model BPNN terlatih. Sistem ini tidak terhubung dengan "
    "sensor IoT fisik secara real-time dan bukan pengendali otomatis HVAC."
)

render_metric_cards(
    [
        {
            "label": "Total Observasi Dataset UCI",
            "value": "20.560",
            "sub": "3 file resmi (Train+Val, datatest, datatest2)",
        },
        {
            "label": "Fitur Utama Input BPNN",
            "value": "4 Parameter",
            "sub": "Temperature, Humidity, Light, CO2",
            "accent": True,
        },
        {
            "label": "F1-Score Uji 1 (datatest)",
            "value": f"{t1_m['f1_score']*100:.2f}%",
            "sub": f"Accuracy {t1_m['accuracy']*100:.2f}% (n = {t1_m['n_samples']:,})",
        },
        {
            "label": "F1-Score Uji 2 (datatest2)",
            "value": f"{t2_m['f1_score']*100:.2f}%",
            "sub": f"Accuracy {t2_m['accuracy']*100:.2f}% (n = {t2_m['n_samples']:,})",
            "accent": True,
        },
    ]
)

col_left, col_right = st.columns([1.15, 1.0], gap="large")

with col_left:
    render_section_title("Informasi Dataset & Pembagian Kronologis")
    subset_rows = []
    for key in ["train", "validation", "datatest", "datatest2"]:
        s = prep_meta["subsets"][key]
        subset_rows.append(
            {
                "Subset": s["subset"],
                "Baris": f"{s['rows']:,}",
                "Periode Pengukuran": f"{s['start_date']} s.d. {s['end_date']}",
                "Kelas 0 (Empty)": f"{s['class_0_pct']:.2f}%",
                "Kelas 1 (Occupied)": f"{s['class_1_pct']:.2f}%",
            }
        )
    st.dataframe(pd.DataFrame(subset_rows), width="stretch", hide_index=True)

with col_right:
    render_section_title("Ringkasan Model BPNN Terpilih")
    arch = meta["architecture"]
    summary_spec = pd.DataFrame(
        [
            {"Komponen": "Nama Konfigurasi", "Spesifikasi": meta["selected_model_name"]},
            {"Komponen": "Susunan Lapisan", "Spesifikasi": "Input(4) -> Dense(16, ReLU) -> Dense(8, ReLU) -> Output(1, Sigmoid)"},
            {"Komponen": "Total Parameter", "Spesifikasi": f"{arch['total_parameters']} parameter terlatih"},
            {"Komponen": "Optimizer & Learning Rate", "Spesifikasi": f"{arch['optimizer']} (lr = {arch['learning_rate']})"},
            {"Komponen": "Epoch Aktual / Best Epoch", "Spesifikasi": f"{arch['epochs_ran']} dari maks {arch['max_epochs']} epoch (Best Epoch = {arch['best_epoch']})"},
            {"Komponen": "Validation F1 / Accuracy", "Spesifikasi": f"{val_m['f1_score']*100:.2f}% / {val_m['accuracy']*100:.2f}%"},
        ]
    )
    st.dataframe(summary_spec, width="stretch", hide_index=True)

render_section_title("Distribusi Kelas Target pada Dataset Resmi UCI")
target_fig = EDA_FIG_DIR / "01_target_distribution.png"
if target_fig.exists():
    st.image(str(target_fig), width="stretch")
