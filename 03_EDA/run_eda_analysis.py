"""
EDA & Data Understanding Computation Script (CP-03) — Project 3 Data Sains (ROOMSENSE)
Menghitung statistik deskriptif, pemeriksaan outlier IQR, matriks korelasi, statistik per kelas,
dan menghasilkan 8 visualisasi analitis beresolusi tinggi (300 DPI) di 03_EDA/figures/.

Catatan Anti-Data-Leakage:
- Seluruh analisis fitur, korelasi, outlier, dan hubungan fitur-target dilakukan secara ketat
  pada `datatraining.txt` (n = 8.143).
- `datatest.txt` dan `datatest2.txt` hanya ditampilkan pada ringkasan konteks ukuran sampel
  dan proporsi kelas target dari hasil audit sebelumnya.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-roomsense")

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "02_DATASET" / "raw"
FIG_DIR = PROJECT_ROOT / "03_EDA" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

MAIN_FEATURES = ["Temperature", "Humidity", "Light", "CO2"]
ALL_SENSOR_FEATURES = ["Temperature", "Humidity", "Light", "CO2", "HumidityRatio"]
FEATURE_META = {
    "Temperature": {"unit": "°C", "label": "Temperature (°C)", "title_id": "Suhu Ruangan (Temperature)"},
    "Humidity": {"unit": "%", "label": "Humidity (%)", "title_id": "Kelembapan Relatif (Humidity)"},
    "Light": {"unit": "Lux", "label": "Light (Lux)", "title_id": "Intensitas Cahaya (Light)"},
    "CO2": {"unit": "ppm", "label": "CO2 (ppm)", "title_id": "Konsentrasi Karbon Dioksida (CO2)"},
    "HumidityRatio": {
        "unit": "kg/kg",
        "label": "HumidityRatio (kg water-vapor/kg-air)",
        "title_id": "Rasio Kelembapan (HumidityRatio)",
    },
}

# Palet warna formal sesuai arah desain ROOMSENSE (Navy & Cyan)
COLOR_NAVY = "#1B365D"
COLOR_CYAN = "#00809D"
COLOR_SLATE = "#64748B"
COLOR_AMBER = "#D97706"
CLASS_PALETTE = {0: COLOR_NAVY, 1: COLOR_CYAN}
CLASS_LABELS = {0: "0 — Not Occupied", 1: "1 — Occupied"}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": "#CBD5E1",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def add_source_caption(fig: plt.Figure, text: str) -> None:
    fig.text(
        0.01,
        0.008,
        text,
        fontsize=8.5,
        color="#475569",
        style="italic",
    )


def compute_iqr_outliers(series: pd.Series) -> dict:
    q1 = float(series.quantile(0.25))
    q3 = float(series.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    below = int((series < lower).sum())
    above = int((series > upper).sum())
    total = below + above
    return {
        "q1": round(q1, 6),
        "q3": round(q3, 6),
        "iqr": round(iqr, 6),
        "lower_fence": round(lower, 6),
        "upper_fence": round(upper, 6),
        "below_lower_count": below,
        "above_upper_count": above,
        "total_iqr_outliers": total,
        "outlier_pct": round(total / len(series) * 100.0, 2),
    }


def plot_target_distribution(
    df_train: pd.DataFrame, df_test1: pd.DataFrame, df_test2: pd.DataFrame
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=300)

    # Panel A: Jumlah observasi pada datatraining.txt
    counts = df_train["Occupancy"].value_counts().sort_index()
    total = len(df_train)
    bars = axes[0].bar(
        [CLASS_LABELS[0], CLASS_LABELS[1]],
        [counts[0], counts[1]],
        color=[COLOR_NAVY, COLOR_CYAN],
        width=0.52,
        edgecolor="#0F172A",
        linewidth=0.8,
    )
    axes[0].set_title("A. Distribusi Kelas pada datatraining.txt (n = 8.143)")
    axes[0].set_xlabel("Kelas Target Occupancy")
    axes[0].set_ylabel("Jumlah Observasi (Baris)")
    axes[0].set_ylim(0, max(counts) * 1.18)
    for bar, c in zip(bars, [counts[0], counts[1]]):
        pct = c / total * 100.0
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 130,
            f"{c:,} baris\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#0F172A",
        )

    # Panel B: Proporsi kelas pada ketiga file UCI
    subsets = [
        ("datatraining.txt\n(n = 8.143)", df_train),
        ("datatest.txt\n(n = 2.665)", df_test1),
        ("datatest2.txt\n(n = 9.752)", df_test2),
    ]
    x = np.arange(len(subsets))
    pct_0 = [ (d["Occupancy"] == 0).mean() * 100.0 for _, d in subsets ]
    pct_1 = [ (d["Occupancy"] == 1).mean() * 100.0 for _, d in subsets ]

    b0 = axes[1].bar(x, pct_0, width=0.5, label=CLASS_LABELS[0], color=COLOR_NAVY)
    b1 = axes[1].bar(x, pct_1, width=0.5, bottom=pct_0, label=CLASS_LABELS[1], color=COLOR_CYAN)
    axes[1].set_title("B. Perbandingan Proporsi Kelas Lintas File Dataset (%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([lbl for lbl, _ in subsets])
    axes[1].set_xlabel("File Dataset Resmi UCI")
    axes[1].set_ylabel("Persentase Observasi (%)")
    axes[1].set_ylim(0, 118)
    axes[1].legend(loc="upper center", ncol=2, frameon=True)

    for idx in range(len(subsets)):
        axes[1].text(
            x[idx],
            pct_0[idx] / 2,
            f"{pct_0[idx]:.2f}%",
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
            fontsize=9,
        )
        axes[1].text(
            x[idx],
            pct_0[idx] + pct_1[idx] / 2,
            f"{pct_1[idx]:.2f}%",
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
            fontsize=9,
        )

    fig.suptitle(
        "Distribusi Variabel Target Keterisian Ruangan (Occupancy)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.93])
    add_source_caption(
        fig,
        "Sumber data: UCI Occupancy Detection Dataset (ID 357) — Candanedo & Feldheim (2016), total 20.560 observasi.",
    )
    fig.savefig(FIG_DIR / "01_target_distribution.png", dpi=300)
    plt.close(fig)


def plot_single_feature_histogram(df_train: pd.DataFrame, col: str, fig_filename: str) -> None:
    meta = FEATURE_META[col]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.9), dpi=300)

    series = df_train[col]
    mean_val = float(series.mean())
    median_val = float(series.median())

    # Panel kiri: Distribusi keseluruhan
    sns.histplot(
        series,
        bins=35,
        kde=(col != "Light"),
        color=COLOR_NAVY,
        alpha=0.78,
        edgecolor="white",
        ax=axes[0],
    )
    axes[0].axvline(mean_val, color="#DC2626", linestyle="--", linewidth=1.6, label=f"Mean: {mean_val:.2f} {meta['unit']}")
    axes[0].axvline(median_val, color=COLOR_AMBER, linestyle="-.", linewidth=1.6, label=f"Median: {median_val:.2f} {meta['unit']}")
    axes[0].set_title(f"A. Distribusi Keseluruhan {col}")
    axes[0].set_xlabel(meta["label"])
    axes[0].set_ylabel("Frekuensi Observasi")
    axes[0].legend(loc="upper right", frameon=True)

    # Panel kanan: Distribusi dipisah berdasarkan kelas Occupancy
    for cls in [0, 1]:
        sub = df_train.loc[df_train["Occupancy"] == cls, col]
        sns.histplot(
            sub,
            bins=35,
            stat="density",
            kde=(col != "Light"),
            color=CLASS_PALETTE[cls],
            alpha=0.48,
            edgecolor="white",
            label=f"{CLASS_LABELS[cls]} (n={len(sub):,})",
            ax=axes[1],
        )
    axes[1].set_title(f"B. Kepadatan Distribusi {col} per Kelas Occupancy")
    axes[1].set_xlabel(meta["label"])
    axes[1].set_ylabel("Kepadatan Relatif (Density)")
    axes[1].set_ylim(0, axes[1].get_ylim()[1] * 1.18)
    axes[1].legend(loc="upper right", frameon=True)

    fig.suptitle(
        f"Distribusi Fitur Utama: {meta['title_id']}",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.93])
    add_source_caption(
        fig,
        f"Sumber data: UCI Occupancy Detection (ID 357) — datatraining.txt (n = {len(df_train):,} observasi).",
    )
    fig.savefig(FIG_DIR / fig_filename, dpi=300)
    plt.close(fig)


def plot_correlation_heatmap(df_train: pd.DataFrame) -> None:
    cols = ["Temperature", "Humidity", "Light", "CO2", "HumidityRatio", "Occupancy"]
    corr_pearson = df_train[cols].corr(method="pearson")
    corr_spearman = df_train[cols].corr(method="spearman")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), dpi=300)
    cmap = sns.diverging_palette(220, 195, s=85, l=40, as_cmap=True)

    sns.heatmap(
        corr_pearson,
        annot=True,
        fmt=".3f",
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        square=True,
        linewidths=0.6,
        cbar_kws={"shrink": 0.82, "label": "Koefisien Korelasi (r)"},
        ax=axes[0],
    )
    axes[0].set_title("A. Matriks Korelasi Linear (Pearson)")
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].tick_params(axis="y", rotation=0)

    sns.heatmap(
        corr_spearman,
        annot=True,
        fmt=".3f",
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        square=True,
        linewidths=0.6,
        cbar_kws={"shrink": 0.82, "label": "Koefisien Korelasi (ρ)"},
        ax=axes[1],
    )
    axes[1].set_title("B. Matriks Korelasi Peringkat Monotonik (Spearman)")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].tick_params(axis="y", rotation=0)

    fig.suptitle(
        "Matriks Korelasi Antar-Fitur Lingkungan dan Target Occupancy",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.05, 1, 0.93])
    add_source_caption(
        fig,
        "Sumber data: UCI Occupancy Detection (ID 357) — datatraining.txt (n = 8.143). Catatan: HumidityRatio hanya fitur eksperimen komparatif.",
    )
    fig.savefig(FIG_DIR / "06_correlation_heatmap.png", dpi=300)
    plt.close(fig)


def plot_boxplots_by_occupancy(df_train: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8), dpi=300)
    axes = axes.flatten()

    df_plot = df_train.copy()
    df_plot["Kelas"] = df_plot["Occupancy"].map(CLASS_LABELS)
    order = [CLASS_LABELS[0], CLASS_LABELS[1]]
    palette = {CLASS_LABELS[0]: COLOR_NAVY, CLASS_LABELS[1]: COLOR_CYAN}

    for idx, col in enumerate(MAIN_FEATURES):
        meta = FEATURE_META[col]
        sns.boxplot(
            data=df_plot,
            x="Kelas",
            y=col,
            hue="Kelas",
            order=order,
            palette=palette,
            width=0.45,
            fliersize=2.5,
            legend=False,
            ax=axes[idx],
        )
        axes[idx].set_title(f"{idx + 1}. {meta['title_id']}")
        axes[idx].set_xlabel("Status Keterisian Ruangan (Occupancy)")
        axes[idx].set_ylabel(meta["label"])

    fig.suptitle(
        "Perbandingan Distribusi Kuartil dan Outlier Empat Fitur Utama Berdasarkan Kelas Occupancy",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.94])
    add_source_caption(
        fig,
        "Sumber data: UCI Occupancy Detection (ID 357) — datatraining.txt (n = 8.143). Titik di luar whisker menunjukkan nilai ekstrem (> 1,5 × IQR).",
    )
    fig.savefig(FIG_DIR / "07_boxplots_by_occupancy.png", dpi=300)
    plt.close(fig)


def plot_temporal_profile(df_train: pd.DataFrame) -> None:
    df_ts = df_train.copy()
    df_ts["dt"] = pd.to_datetime(df_ts["date"])

    fig, axes = plt.subplots(5, 1, figsize=(13.5, 10.2), sharex=True, dpi=300)

    series_specs = [
        ("Temperature", "Temperature\n(°C)", "#0F4C81"),
        ("Humidity", "Humidity\n(%)", "#0284C7"),
        ("Light", "Light\n(Lux)", "#D97706"),
        ("CO2", "CO2\n(ppm)", "#0F766E"),
    ]

    for idx, (col, ylabel, color) in enumerate(series_specs):
        axes[idx].plot(df_ts["dt"], df_ts[col], color=color, linewidth=0.9)
        axes[idx].set_ylabel(ylabel)
        # Arsir latar belakang saat ruangan Occupied = 1
        axes[idx].fill_between(
            df_ts["dt"],
            df_ts[col].min(),
            df_ts[col].max(),
            where=(df_ts["Occupancy"] == 1),
            color=COLOR_CYAN,
            alpha=0.14,
            label="Periode Occupied (Kelas 1)" if idx == 0 else None,
        )
        if idx == 0:
            axes[idx].legend(loc="upper right", frameon=True)

    axes[4].step(df_ts["dt"], df_ts["Occupancy"], where="post", color=COLOR_NAVY, linewidth=1.2)
    axes[4].fill_between(df_ts["dt"], 0, df_ts["Occupancy"], step="post", color=COLOR_CYAN, alpha=0.35)
    axes[4].set_ylabel("Occupancy\n(0 / 1)")
    axes[4].set_yticks([0, 1])
    axes[4].set_yticklabels(["0 (Empty)", "1 (Occupied)"])
    axes[4].set_xlabel("Waktu Pengukuran (4 Februari 2015 – 10 Februari 2015)")
    axes[4].xaxis.set_major_formatter(mdates.DateFormatter("%d Feb\n%H:%M"))

    fig.suptitle(
        "Profil Runtun Waktu Parameter Lingkungan dan Status Occupancy pada datatraining.txt",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.96])
    add_source_caption(
        fig,
        "Sumber data: UCI Occupancy Detection (ID 357) — datatraining.txt (n = 8.143; mencakup hari kerja dan akhir pekan 7–8 Februari 2015).",
    )
    fig.savefig(FIG_DIR / "08_temporal_feature_relationship.png", dpi=300)
    plt.close(fig)


def main() -> None:
    df_train = pd.read_csv(RAW_DIR / "datatraining.txt")
    df_test1 = pd.read_csv(RAW_DIR / "datatest.txt")
    df_test2 = pd.read_csv(RAW_DIR / "datatest2.txt")

    # Statistik deskriptif keseluruhan pada datatraining.txt
    desc_overall = {}
    for col in ALL_SENSOR_FEATURES:
        s = df_train[col]
        desc_overall[col] = {
            "count": int(s.count()),
            "mean": round(float(s.mean()), 6),
            "std": round(float(s.std()), 6),
            "min": round(float(s.min()), 6),
            "q25": round(float(s.quantile(0.25)), 6),
            "median": round(float(s.median()), 6),
            "q75": round(float(s.quantile(0.75)), 6),
            "max": round(float(s.max()), 6),
            "skewness": round(float(s.skew()), 6),
            "kurtosis": round(float(s.kurt()), 6),
            "iqr_outlier_check": compute_iqr_outliers(s),
        }

    # Statistik per kelas Occupancy pada datatraining.txt
    desc_by_class = {"0": {}, "1": {}}
    for cls in [0, 1]:
        sub = df_train[df_train["Occupancy"] == cls]
        for col in ALL_SENSOR_FEATURES:
            s = sub[col]
            desc_by_class[str(cls)][col] = {
                "count": int(s.count()),
                "mean": round(float(s.mean()), 6),
                "std": round(float(s.std()), 6),
                "min": round(float(s.min()), 6),
                "q25": round(float(s.quantile(0.25)), 6),
                "median": round(float(s.median()), 6),
                "q75": round(float(s.quantile(0.75)), 6),
                "max": round(float(s.max()), 6),
            }

    # Proporsi Light == 0 per kelas (fakta analitis penting)
    light_zero_overall = int((df_train["Light"] == 0).sum())
    light_zero_cls0 = int(((df_train["Occupancy"] == 0) & (df_train["Light"] == 0)).sum())
    light_zero_cls1 = int(((df_train["Occupancy"] == 1) & (df_train["Light"] == 0)).sum())
    light_gt0_cls0 = int(((df_train["Occupancy"] == 0) & (df_train["Light"] > 0)).sum())
    light_gt0_cls1 = int(((df_train["Occupancy"] == 1) & (df_train["Light"] > 0)).sum())

    # Korelasi Pearson & Spearman
    corr_cols = ["Temperature", "Humidity", "Light", "CO2", "HumidityRatio", "Occupancy"]
    pearson_dict = df_train[corr_cols].corr(method="pearson").round(6).to_dict()
    spearman_dict = df_train[corr_cols].corr(method="spearman").round(6).to_dict()

    # Hasilkan 8 grafik
    plot_target_distribution(df_train, df_test1, df_test2)
    plot_single_feature_histogram(df_train, "Temperature", "02_hist_temperature.png")
    plot_single_feature_histogram(df_train, "Humidity", "03_hist_humidity.png")
    plot_single_feature_histogram(df_train, "Light", "04_hist_light.png")
    plot_single_feature_histogram(df_train, "CO2", "05_hist_co2.png")
    plot_correlation_heatmap(df_train)
    plot_boxplots_by_occupancy(df_train)
    plot_temporal_profile(df_train)

    eda_metrics = {
        "dataset_analyzed": "datatraining.txt",
        "row_count": int(len(df_train)),
        "descriptive_overall": desc_overall,
        "descriptive_by_occupancy": desc_by_class,
        "light_threshold_insights": {
            "light_eq_0_total": light_zero_overall,
            "light_eq_0_pct": round(light_zero_overall / len(df_train) * 100.0, 2),
            "light_eq_0_when_not_occupied": light_zero_cls0,
            "light_eq_0_when_occupied": light_zero_cls1,
            "light_gt_0_when_not_occupied": light_gt0_cls0,
            "light_gt_0_when_occupied": light_gt0_cls1,
        },
        "correlation_pearson": pearson_dict,
        "correlation_spearman": spearman_dict,
        "generated_figures": sorted(p.name for p in FIG_DIR.glob("*.png")),
    }

    out_path = PROJECT_ROOT / "03_EDA" / "eda_metrics.json"
    out_path.write_text(json.dumps(eda_metrics, indent=2), encoding="utf-8")
    print(f"EDA selesai! {len(eda_metrics['generated_figures'])} grafik tersimpan di {FIG_DIR}")
    print(f"Metrik EDA tersimpan di {out_path}")


if __name__ == "__main__":
    main()
