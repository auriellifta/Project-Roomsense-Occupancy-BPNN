"""Komponen UI Bersama untuk Aplikasi Streamlit ROOMSENSE."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import streamlit as st

from components.inference import load_verified_bundle


ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"


@st.cache_resource(show_spinner="Memuat model BPNN dan artefak terverifikasi...")
def get_cached_bundle() -> dict[str, Any]:
    return load_verified_bundle()


def inject_custom_css() -> None:
    css_path = ASSETS_DIR / "styles.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def render_page_header(kicker: str, title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="rs-page-header">
            <div class="rs-page-kicker">{kicker}</div>
            <h1 class="rs-page-title">{title}</h1>
            <p class="rs-page-desc">{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_title(title: str) -> None:
    st.markdown(f'<div class="rs-section-title">{title}</div>', unsafe_allow_html=True)


def render_note_box(html_text: str) -> None:
    st.markdown(f'<div class="rs-note-box">{html_text}</div>', unsafe_allow_html=True)


def render_metric_cards(cards: list[dict[str, Any]]) -> None:
    items_html = []
    for c in cards:
        accent_cls = " accent" if c.get("accent") else ""
        items_html.append(
            f'<div class="rs-metric-card{accent_cls}">'
            f'<div class="rs-metric-label">{c["label"]}</div>'
            f'<div class="rs-metric-value">{c["value"]}</div>'
            f'<div class="rs-metric-sub">{c.get("sub", "")}</div>'
            f'</div>'
        )
    grid_html = '<div class="rs-metric-grid">' + "".join(items_html) + '</div>'
    st.markdown(grid_html, unsafe_allow_html=True)
