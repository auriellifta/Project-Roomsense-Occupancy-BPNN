"""Halaman 4 — Evaluation (Metrik Terpisah, Confusion Matrix, & Perbandingan Eksperimen)."""

from __future__ import annotations

import sys
from pathlib import Path
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from components.inference import EVAL_FIG_DIR
from components.ui_helpers import (
    get_cached_bundle,
    render_metric_cards,
    render_note_box,
    render_page_header,
    render_section_title,
)


bundle = get_cached_bundle()
meta = bundle["metadata"]
comp_df = bundle["comparison_df"]
val_m = meta["validation_metrics"]
t1_m = meta["test_metrics"]["datatest"]
t2_m = meta["test_metrics"]["datatest2"]

render_page_header(
    kicker="Validation & Independent Test Performance",
    title="Evaluasi Kinerja Model & Perbandingan Eksperimen",
    description=(
        "Hasil evaluasi terpisah pada Validation Set, datatest.txt, dan datatest2.txt, lengkap dengan "
        "Confusion Matrix serta perbandingan tiga konfigurasi BPNN dan eksperimen fitur tambahan HumidityRatio."
    ),
)

render_note_box(
    "<strong>Keterangan Test Set:</strong> Sesuai protokol anti-data-leakage, pemilihan model terbaik "
    "(<strong>Model 2: 4 -> 16 -> 8 -> 1</strong>) ditetapkan murni dari <em>Validation Set</em>. "
    "Kedua file uji resmi UCI (<code>datatest.txt</code> dan <code>datatest2.txt</code>) dievaluasi satu arah "
    "secara terpisah tanpa tuning ulang."
)

render_metric_cards(
    [
        {
            "label": "datatest.txt — Accuracy",
            "value": f"{t1_m['accuracy']*100:.2f}%",
            "sub": f"2.665 baris (2–4 Feb 2015, hari kerja)",
        },
        {
            "label": "datatest.txt — F1-Score",
            "value": f"{t1_m['f1_score']*100:.2f}%",
            "sub": f"Precision {t1_m['precision']*100:.2f}% | Recall {t1_m['recall']*100:.2f}%",
            "accent": True,
        },
        {
            "label": "datatest2.txt — Accuracy",
            "value": f"{t2_m['accuracy']*100:.2f}%",
            "sub": f"9.752 baris (11–18 Feb 2015, kerja + akhir pekan)",
        },
        {
            "label": "datatest2.txt — F1-Score",
            "value": f"{t2_m['f1_score']*100:.2f}%",
            "sub": f"Precision {t2_m['precision']*100:.2f}% | Recall {t2_m['recall']*100:.2f}%",
            "accent": True,
        },
    ]
)

render_section_title("Metrik Evaluasi Terpisah Model Terpilih (Model 2 — 4 Fitur Utama)")
sep_rows = []
for name, n_rows, m in [
    ("Validation Set (20% Akhir datatraining.txt)", 1629, val_m),
    ("Test Set 1 — datatest.txt (Terpisah)", t1_m["n_samples"], t1_m),
    ("Test Set 2 — datatest2.txt (Terpisah)", t2_m["n_samples"], t2_m),
]:
    cm = m["confusion_matrix"]
    sep_rows.append(
        {
            "Subset Evaluasi": name,
            "Baris": f"{n_rows:,}",
            "BCE Loss": f"{m['loss_bce']:.4f}",
            "Accuracy": f"{m['accuracy']*100:.2f}%",
            "Precision": f"{m['precision']*100:.2f}%",
            "Recall": f"{m['recall']*100:.2f}%",
            "F1-Score": f"{m['f1_score']*100:.2f}%",
            "TN": cm["tn"],
            "FP": cm["fp"],
            "FN": cm["fn"],
            "TP": cm["tp"],
        }
    )
st.dataframe(pd.DataFrame(sep_rows), width="stretch", hide_index=True)

render_section_title("Confusion Matrix Model Terpilih pada Kedua Data Uji")
cm_fig = EVAL_FIG_DIR / "01_confusion_matrices_selected_model.png"
if cm_fig.exists():
    st.image(str(cm_fig), width="stretch")

render_section_title("Tabel Perbandingan Seluruh Eksperimen BPNN (3 Model Utama & Eksperimen 5 Fitur)")
exp_table = []
for _, r in comp_df.iterrows():
    exp_table.append(
        {
            "Eksperimen": r["display_name"],
            "Fitur": int(r["n_features"]),
            "Hidden": str(r["hidden_units"]),
            "LR": r["learning_rate"],
            "Epoch (Best)": f"{int(r['epochs_ran'])} ({int(r['best_epoch'])})",
            "Val F1": f"{r['val_f1']*100:.2f}%",
            "datatest Acc": f"{r['datatest_accuracy']*100:.2f}%",
            "datatest F1": f"{r['datatest_f1']*100:.2f}%",
            "datatest2 Acc": f"{r['datatest2_accuracy']*100:.2f}%",
            "datatest2 F1": f"{r['datatest2_f1']*100:.2f}%",
            "Status": "Terpilih (Utama)" if bool(r["is_selected_main_4feat_model"]) else "Pembanding",
        }
    )
st.dataframe(pd.DataFrame(exp_table), width="stretch", hide_index=True)

tab1, tab2, tab3 = st.tabs(
    [
        "Perbandingan 3 Konfigurasi Utama (4 Fitur)",
        "Komparasi 4 Fitur vs 5 Fitur (+HumidityRatio)",
        "Distribusi Probabilitas & Analisis Kesalahan",
    ]
)
with tab1:
    fig2 = EVAL_FIG_DIR / "02_metrics_comparison_3models_4feat.png"
    if fig2.exists():
        st.image(str(fig2), width="stretch")
with tab2:
    fig3 = EVAL_FIG_DIR / "03_feature_comparison_4feat_vs_5feat.png"
    if fig3.exists():
        st.image(str(fig3), width="stretch")
with tab3:
    fig4 = EVAL_FIG_DIR / "04_error_analysis_probability_distribution.png"
    if fig4.exists():
        st.image(str(fig4), width="stretch")
