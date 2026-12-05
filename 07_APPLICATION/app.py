"""
ROOMSENSE — Occupancy Intelligence System
Entrypoint aplikasi prototipe klasifikasi keterisian ruangan berbasis BPNN (Streamlit + Custom CSS).

Perintah menjalankan dari root proyek:
    streamlit run 07_APPLICATION/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from components.ui_helpers import get_cached_bundle, inject_custom_css


st.set_page_config(
    page_title="ROOMSENSE — Occupancy Intelligence System",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()

# Pastikan bundel artefak terverifikasi saat inisialisasi aplikasi
bundle = get_cached_bundle()
meta = bundle["metadata"]

with st.sidebar:
    st.markdown(
        """
        <div class="rs-sidebar-brand">
            <p class="rs-sidebar-title">ROOMSENSE</p>
            <div class="rs-sidebar-subtitle">
                Occupancy Intelligence System<br/>
                BPNN Environmental Classification Prototype
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

pages = [
    st.Page(str(APP_DIR / "pages" / "01_dashboard.py"), title="Dashboard", default=True),
    st.Page(str(APP_DIR / "pages" / "02_classification.py"), title="Classification"),
    st.Page(str(APP_DIR / "pages" / "03_model_info.py"), title="Model Information"),
    st.Page(str(APP_DIR / "pages" / "04_evaluation.py"), title="Evaluation"),
    st.Page(str(APP_DIR / "pages" / "05_about.py"), title="About"),
]

nav = st.navigation(pages)

with st.sidebar:
    st.markdown("---")
    st.caption(
        f"**Model Aktif:** {meta['selected_experiment_id']} (`4 -> 16 -> 8 -> 1`)\n\n"
        f"**Threshold:** `{meta['threshold']:.2f}`\n\n"
        "**Mode Sistem:** Prototipe Input Manual (Non-IoT)"
    )

nav.run()
