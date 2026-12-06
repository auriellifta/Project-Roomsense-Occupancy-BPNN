"""Halaman 3 — Model Information."""

from __future__ import annotations

import sys
from pathlib import Path
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from components.inference import MODEL_EXP_DIR
from components.ui_helpers import (
    get_cached_bundle,
    render_metric_cards,
    render_page_header,
    render_section_title,
)


bundle = get_cached_bundle()
meta = bundle["metadata"]
prep_meta = bundle["prep_metadata"]
model = bundle["model"]
arch = meta["architecture"]

render_page_header(
    kicker="Neural Network Specification",
    title="Informasi Arsitektur & Konfigurasi Model BPNN",
    description=(
        "Rincian struktur lapisan jaringan saraf tiruan Backpropagation, fungsi aktivasi, parameter "
        "standardisasi fitur, pengendalian pelatihan, serta versi pustaka komputasi."
    ),
)

render_metric_cards(
    [
        {
            "label": "ID Model Terpilih",
            "value": meta["selected_experiment_id"],
            "sub": meta["selected_model_name"],
        },
        {
            "label": "Susunan Neuron",
            "value": "4 -> 16 -> 8 -> 1",
            "sub": "2 Hidden Layer (ReLU) + Output Sigmoid",
            "accent": True,
        },
        {
            "label": "Total Parameter",
            "value": f"{arch['total_parameters']}",
            "sub": f"Dilatih dalam {arch['training_time_seconds']:.2f} detik",
        },
        {
            "label": "Konvergensi Terbaik",
            "value": f"Epoch {arch['best_epoch']}",
            "sub": f"Berhenti di epoch {arch['epochs_ran']} (Patience = {arch['early_stopping_patience']})",
            "accent": True,
        },
    ]
)

col_a, col_b = st.columns([1.15, 1.0], gap="large")

with col_a:
    render_section_title("Struktur Lapisan Jaringan (Keras Sequential)")
    layer_rows = []
    for lyr in model.layers:
        cfg = lyr.get_config()
        out_dim = int(lyr.output.shape[-1])
        in_dim = int(lyr.input.shape[-1])
        layer_rows.append(
            {
                "Nama Layer": lyr.name,
                "Tipe": lyr.__class__.__name__,
                "Dimensi (In -> Out)": f"{in_dim} -> {out_dim}",
                "Aktivasi": cfg.get("activation", "-"),
                "Jumlah Parameter": int(lyr.count_params()),
            }
        )
    st.dataframe(pd.DataFrame(layer_rows), width="stretch", hide_index=True)

    render_section_title("Urutan Baku Fitur Input & Parameter StandardScaler")
    s4 = prep_meta["schemas"]["main_4_features"]
    units = {"Temperature": "°C", "Humidity": "%", "Light": "Lux", "CO2": "ppm"}
    scaler_rows = []
    for idx, feat in enumerate(meta["features"], start=1):
        scaler_rows.append(
            {
                "Urutan": idx,
                "Nama Fitur": feat,
                "Satuan": units[feat],
                "Mean Training (μ_train)": f"{s4['scaler_mean_train'][feat]:.6f}",
                "Std Training (σ_train)": f"{s4['scaler_scale_std_ddof0_train'][feat]:.6f}",
            }
        )
    st.dataframe(pd.DataFrame(scaler_rows), width="stretch", hide_index=True)

with col_b:
    render_section_title("Hiperparameter Pelatihan & Reproducibility")
    hp_df = pd.DataFrame(
        [
            {"Parameter": "Metode Pembelajaran", "Nilai": "Backpropagation Neural Network (BPNN)"},
            {"Parameter": "Optimizer", "Nilai": arch["optimizer"]},
            {"Parameter": "Learning Rate Awal", "Nilai": str(arch["learning_rate"])},
            {"Parameter": "Fungsi Loss", "Nilai": arch["loss"]},
            {"Parameter": "Batch Size", "Nilai": str(arch["batch_size"])},
            {"Parameter": "Maximum Epochs", "Nilai": str(arch["max_epochs"])},
            {"Parameter": "Epoch Aktual Dijalankan", "Nilai": str(arch["epochs_ran"])},
            {"Parameter": "Epoch Bobot Terbaik (Restored)", "Nilai": str(arch["best_epoch"])},
            {"Parameter": "Decision Threshold", "Nilai": f"{meta['threshold']:.2f}"},
            {"Parameter": "Random Seed", "Nilai": str(meta["random_seed"])},
            {"Parameter": "Tanggal Pelatihan (UTC)", "Nilai": meta["training_date"]},
        ]
    )
    st.dataframe(hp_df, width="stretch", hide_index=True)

    render_section_title("Versi Pustaka Lingkungan Eksekusi")
    lib_df = pd.DataFrame(
        [{"Pustaka": k, "Versi Aktual": v} for k, v in meta["library_versions"].items()]
    )
    st.dataframe(lib_df, width="stretch", hide_index=True)

render_section_title("Kurva Loss dan Accuracy Pelatihan Model Terpilih")
curve_img = MODEL_EXP_DIR / meta["selected_experiment_id"] / "learning_curves.png"
if curve_img.exists():
    st.image(str(curve_img), width="stretch")
