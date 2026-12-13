"""
Evaluasi Final Model BPNN pada datatest.txt dan datatest2.txt Secara Terpisah
Project 3 Data Sains — ROOMSENSE

Aturan Metodologis Evaluasi Final:
1. Model utama telah dikunci dari hasil Validation Set pada tahap pelatihan (`best_model.keras` = Model 2).
   TIDAK ADA tuning ulang hiperparameter, arsitektur, maupun threshold menggunakan data test.
2. Evaluasi pada `datatest.txt` (n = 2.665) dan `datatest2.txt` (n = 9.752) dihitung dan
   dilaporkan SECARA TERPISAH (agregasi gabungan hanya disajikan sebagai informasi tambahan
   dengan keterangan eksplisit dan tidak menggantikan pelaporan terpisah).
3. Membandingkan pula secara transparan ketiga konfigurasi BPNN 4 fitur serta skenario
   komparatif 5 fitur (`+ HumidityRatio`) pada Validation, `datatest.txt`, dan `datatest2.txt`.
4. Melakukan analisis kesalahan prediksi (False Positives & False Negatives) pada model terpilih.
"""

from __future__ import annotations

import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-roomsense")

from pathlib import Path
import joblib
import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "02_DATASET" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "02_DATASET" / "processed"
PREP_ARTIFACTS_DIR = PROJECT_ROOT / "04_PREPROCESSING" / "artifacts"
EXPERIMENTS_DIR = PROJECT_ROOT / "05_MODEL" / "experiments"
MODEL_ARTIFACTS_DIR = PROJECT_ROOT / "05_MODEL" / "artifacts"
EVAL_RESULTS_DIR = PROJECT_ROOT / "06_EVALUATION" / "results"
EVAL_FIG_DIR = PROJECT_ROOT / "06_EVALUATION" / "figures"

EVAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
EVAL_FIG_DIR.mkdir(parents=True, exist_ok=True)

COLOR_NAVY = "#1B365D"
COLOR_CYAN = "#00809D"
COLOR_AMBER = "#D97706"
COLOR_PURPLE = "#7C3AED"


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    y_prob_flat = np.clip(y_prob.reshape(-1).astype(np.float64), 1e-7, 1.0 - 1e-7)
    y_pred = (y_prob_flat >= threshold).astype(np.int64)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    return {
        "n_samples": int(len(y_true)),
        "loss_bce": round(float(log_loss(y_true, y_prob_flat, labels=[0, 1])), 6),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 6),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob_flat)), 6),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "total_errors": int(fp + fn),
        "error_rate_pct": round(float(fp + fn) / len(y_true) * 100.0, 4),
    }


def analyze_errors_on_file(
    dataset_name: str,
    df_raw: pd.DataFrame,
    y_prob: np.ndarray,
    threshold: float,
    features: list[str],
    out_csv: Path,
) -> dict:
    df_eval = df_raw.copy()
    probs = y_prob.reshape(-1).astype(np.float64)
    preds = (probs >= threshold).astype(np.int64)
    actual = df_eval["Occupancy"].to_numpy(dtype=np.int64)

    df_eval["pred_prob"] = np.round(probs, 6)
    df_eval["pred_label"] = preds

    outcomes = np.where(
        (actual == 1) & (preds == 1),
        "TP",
        np.where(
            (actual == 0) & (preds == 0),
            "TN",
            np.where((actual == 0) & (preds == 1), "FP", "FN"),
        ),
    )
    df_eval["outcome"] = outcomes

    errors_df = df_eval[df_eval["outcome"].isin(["FP", "FN"])].copy()
    errors_df.to_csv(out_csv, index_label="id")

    group_summary = {}
    for code in ["TN", "FP", "FN", "TP"]:
        sub = df_eval[df_eval["outcome"] == code]
        if len(sub) == 0:
            group_summary[code] = {"count": 0}
            continue
        group_summary[code] = {
            "count": int(len(sub)),
            "prob_mean": round(float(sub["pred_prob"].mean()), 4),
            "prob_min": round(float(sub["pred_prob"].min()), 4),
            "prob_max": round(float(sub["pred_prob"].max()), 4),
            "feature_means": {
                col: round(float(sub[col].mean()), 4) for col in features
            },
            "feature_medians": {
                col: round(float(sub[col].median()), 4) for col in features
            },
            "light_eq_0_count": int((sub["Light"] == 0).sum()),
            "light_gt_0_count": int((sub["Light"] > 0).sum()),
        }

    # Contoh hingga 5 baris kesalahan untuk inspeksi kualitatif
    sample_fp = (
        errors_df[errors_df["outcome"] == "FP"]
        .head(5)[["date", *features, "Occupancy", "pred_prob", "pred_label", "outcome"]]
        .to_dict(orient="records")
    )
    sample_fn = (
        errors_df[errors_df["outcome"] == "FN"]
        .head(5)[["date", *features, "Occupancy", "pred_prob", "pred_label", "outcome"]]
        .to_dict(orient="records")
    )

    return {
        "dataset": dataset_name,
        "total_rows": int(len(df_eval)),
        "fp_count": int((outcomes == "FP").sum()),
        "fn_count": int((outcomes == "FN").sum()),
        "outcome_profiles": group_summary,
        "sample_fp_rows": sample_fp,
        "sample_fn_rows": sample_fn,
    }


def plot_confusion_matrices_selected(
    model_title: str,
    m_test1: dict,
    m_test2: dict,
    out_path: Path,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), dpi=300)
    specs = [
        ("A. Test Set 1 — datatest.txt (n = 2.665)", m_test1),
        ("B. Test Set 2 — datatest2.txt (n = 9.752)", m_test2),
    ]
    class_names = ["0 — Not Occupied", "1 — Occupied"]

    for ax, (title, m) in zip(axes, specs):
        cm_d = m["confusion_matrix"]
        mat = np.array([[cm_d["tn"], cm_d["fp"]], [cm_d["fn"], cm_d["tp"]]], dtype=int)
        row_sums = mat.sum(axis=1, keepdims=True)
        pct_mat = mat / row_sums * 100.0

        annot = np.empty_like(mat, dtype=object)
        labels_tag = [["TN", "FP"], ["FN", "TP"]]
        for i in range(2):
            for j in range(2):
                annot[i, j] = f"{labels_tag[i][j]}\n{mat[i, j]:,}\n({pct_mat[i, j]:.2f}%)"

        sns.heatmap(
            mat,
            annot=annot,
            fmt="",
            cmap="Blues",
            cbar=False,
            xticklabels=class_names,
            yticklabels=class_names,
            linewidths=1.2,
            linecolor="white",
            annot_kws={"fontsize": 10.5, "fontweight": "bold"},
            ax=ax,
        )
        ax.set_title(
            f"{title}\nAcc={m['accuracy']*100:.2f}% | Prec={m['precision']*100:.2f}% | "
            f"Rec={m['recall']*100:.2f}% | F1={m['f1_score']*100:.2f}%",
            fontsize=10.5,
        )
        ax.set_xlabel("Kelas Prediksi Model BPNN")
        ax.set_ylabel("Kelas Aktual (Ground Truth)")
        ax.tick_params(axis="y", rotation=0)

    fig.suptitle(
        f"Confusion Matrix Evaluasi Final Terpisah — {model_title}",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.92])
    fig.text(
        0.01,
        0.008,
        "Sumber: Evaluasi final satu arah menggunakan model terpilih dari Validation Set (threshold = 0,50) pada data uji UCI Occupancy Detection.",
        fontsize=8.5,
        color="#475569",
        style="italic",
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_three_models_comparison(comp_df: pd.DataFrame, out_path: Path) -> None:
    sub = comp_df[comp_df["feature_schema"] == "main_4_features"].copy()
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 5.0), sharey=True, dpi=300)

    splits = [
        ("val", "A. Validation Set (n = 1.629)\n[Dasar Pemilihan Model]"),
        ("datatest", "B. datatest.txt (n = 2.665)\n[Evaluasi Final Terpisah 1]"),
        ("datatest2", "C. datatest2.txt (n = 9.752)\n[Evaluasi Final Terpisah 2]"),
    ]
    model_short = ["Model 1\n[8]", "Model 2*\n[16, 8]", "Model 3\n[32, 16]"]
    x = np.arange(len(sub))
    w = 0.20

    for ax, (prefix, title) in zip(axes, splits):
        acc = sub[f"{prefix}_accuracy"].to_numpy()
        prec = sub[f"{prefix}_precision"].to_numpy()
        rec = sub[f"{prefix}_recall"].to_numpy()
        f1 = sub[f"{prefix}_f1"].to_numpy()

        ax.bar(x - 1.5 * w, acc, w, label="Accuracy", color=COLOR_NAVY)
        ax.bar(x - 0.5 * w, prec, w, label="Precision", color="#0284C7")
        ax.bar(x + 0.5 * w, rec, w, label="Recall", color=COLOR_AMBER)
        ax.bar(x + 1.5 * w, f1, w, label="F1-Score", color=COLOR_CYAN)

        for idx, val in enumerate(f1):
            ax.text(x[idx] + 1.5 * w, val + 0.004, f"{val:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

        ax.set_title(title, fontsize=10.5)
        ax.set_xticks(x)
        ax.set_xticklabels(model_short)
        ax.set_ylim(0.68, 1.05)
        ax.grid(True, linestyle="--", alpha=0.3)
        if prefix == "val":
            ax.set_ylabel("Skor Metrik Evaluasi")
        if prefix == "datatest2":
            ax.legend(loc="lower right", frameon=True, fontsize=8.5)

    fig.suptitle(
        "Perbandingan Kinerja Tiga Arsitektur Utama BPNN (4 Fitur) pada Validation, datatest, dan datatest2",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.92])
    fig.text(
        0.01,
        0.008,
        "Catatan: *Model 2 ([16, 8], lr=0.01) dipilih murni berdasarkan kinerja Validation Set sebelum melihat hasil datatest maupun datatest2.",
        fontsize=8.5,
        color="#475569",
        style="italic",
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_4feat_vs_5feat_comparison(comp_df: pd.DataFrame, out_path: Path) -> None:
    r4 = comp_df[comp_df["experiment_id"] == "experiment_02"].iloc[0]
    r5 = comp_df[comp_df["experiment_id"] == "experiment_04_5feat"].iloc[0]

    datasets = [
        ("val", "Validation Set\n(n = 1.629)"),
        ("datatest", "datatest.txt\n(n = 2.665)"),
        ("datatest2", "datatest2.txt\n(n = 9.752)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), dpi=300)
    x = np.arange(len(datasets))
    w = 0.34

    f1_4 = [float(r4[f"{k}_f1"]) for k, _ in datasets]
    f1_5 = [float(r5[f"{k}_f1"]) for k, _ in datasets]
    acc_4 = [float(r4[f"{k}_accuracy"]) for k, _ in datasets]
    acc_5 = [float(r5[f"{k}_accuracy"]) for k, _ in datasets]

    b1 = axes[0].bar(x - w / 2, f1_4, w, label="4 Fitur Utama (Tanpa HumidityRatio)", color=COLOR_NAVY)
    b2 = axes[0].bar(x + w / 2, f1_5, w, label="5 Fitur (+ HumidityRatio)", color=COLOR_PURPLE)
    axes[0].set_title("A. Perbandingan F1-Score: 4 Fitur vs 5 Fitur")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl for _, lbl in datasets])
    axes[0].set_ylim(0.76, 1.04)
    axes[0].set_ylabel("F1-Score")
    axes[0].legend(loc="upper right", fontsize=8.8, frameon=True)
    axes[0].grid(True, linestyle="--", alpha=0.3)
    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.004, f"{h:.4f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    b3 = axes[1].bar(x - w / 2, acc_4, w, label="4 Fitur Utama (Tanpa HumidityRatio)", color=COLOR_CYAN)
    b4 = axes[1].bar(x + w / 2, acc_5, w, label="5 Fitur (+ HumidityRatio)", color=COLOR_AMBER)
    axes[1].set_title("B. Perbandingan Accuracy: 4 Fitur vs 5 Fitur")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([lbl for _, lbl in datasets])
    axes[1].set_ylim(0.88, 1.03)
    axes[1].set_ylabel("Accuracy")
    axes[1].legend(loc="upper right", fontsize=8.8, frameon=True)
    axes[1].grid(True, linestyle="--", alpha=0.3)
    for bars in [b3, b4]:
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.003, f"{h:.4f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    fig.suptitle(
        "Evaluasi Eksperimen Komparatif Penambahan Fitur HumidityRatio pada Arsitektur Terbaik [16, 8]",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.92])
    fig.text(
        0.01,
        0.008,
        "Sumber: Perbandingan arsitektur identik BPNN (16 -> 8 -> 1, Adam lr=0.01, seed=42) dengan 4 fitur utama vs 5 fitur (+HumidityRatio).",
        fontsize=8.5,
        color="#475569",
        style="italic",
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_probability_error_distribution(
    df_test1: pd.DataFrame,
    prob_test1: np.ndarray,
    df_test2: pd.DataFrame,
    prob_test2: np.ndarray,
    threshold: float,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.9), dpi=300)

    for ax, (title, df_t, prob) in zip(
        axes,
        [
            ("A. Distribusi Probabilitas Prediksi — datatest.txt", df_test1, prob_test1.reshape(-1)),
            ("B. Distribusi Probabilitas Prediksi — datatest2.txt", df_test2, prob_test2.reshape(-1)),
        ],
    ):
        y_true = df_t["Occupancy"].to_numpy()
        ax.hist(
            prob[y_true == 0],
            bins=30,
            alpha=0.72,
            color=COLOR_NAVY,
            label=f"Aktual 0 — Not Occupied (n={(y_true==0).sum():,})",
        )
        ax.hist(
            prob[y_true == 1],
            bins=30,
            alpha=0.72,
            color=COLOR_CYAN,
            label=f"Aktual 1 — Occupied (n={(y_true==1).sum():,})",
        )
        ax.axvline(threshold, color="#DC2626", linestyle="--", linewidth=1.5, label=f"Threshold = {threshold:.2f}")
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("Probabilitas Prediksi P(Occupancy = 1)")
        ax.set_ylabel("Jumlah Observasi (Skala Logaritmik)")
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend(loc="upper center", fontsize=8.5, frameon=True)

    fig.suptitle(
        "Pemisahan Probabilitas Output Sigmoid Model Terpilih pada Kedua Data Uji",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.92])
    fig.text(
        0.01,
        0.008,
        "Catatan: Skala vertikal logaritmik digunakan agar observasi di sekitar batas keputusan (0,20 – 0,80) terlihat jelas.",
        fontsize=8.5,
        color="#475569",
        style="italic",
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    meta_path = MODEL_ARTIFACTS_DIR / "model_metadata.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    features_4 = metadata["features"]
    threshold = float(metadata["threshold"])

    # 1. Muat artefak resmi model terpilih & scaler resmi (jalur yang sama persis dengan aplikasi)
    best_model = keras.models.load_model(MODEL_ARTIFACTS_DIR / metadata["model_file"])
    scaler_4 = joblib.load(MODEL_ARTIFACTS_DIR / metadata["scaler_file"])
    if list(scaler_4.feature_names_in_) != features_4:
        raise AssertionError("Urutan fitur pada scaler.pkl tidak cocok dengan model_metadata.json!")

    # 2. Baca file mentah test dan verifikasi konsistensi identik terhadap file splits_4feat.npz
    df_test1 = pd.read_csv(RAW_DIR / "datatest.txt")
    df_test2 = pd.read_csv(RAW_DIR / "datatest2.txt")

    X_test1_from_scaler = scaler_4.transform(df_test1[features_4]).astype(np.float32)
    X_test2_from_scaler = scaler_4.transform(df_test2[features_4]).astype(np.float32)
    y_test1 = df_test1["Occupancy"].to_numpy(dtype=np.int64)
    y_test2 = df_test2["Occupancy"].to_numpy(dtype=np.int64)

    with np.load(PROCESSED_DIR / "splits_4feat.npz", allow_pickle=False) as s4:
        if not np.allclose(X_test1_from_scaler, s4["X_test1"], atol=1e-6):
            raise AssertionError("Transformasi langsung datatest.txt berbeda dari splits_4feat.npz!")
        if not np.allclose(X_test2_from_scaler, s4["X_test2"], atol=1e-6):
            raise AssertionError("Transformasi langsung datatest2.txt berbeda dari splits_4feat.npz!")

    # 3. Evaluasi model utama terpilih secara terpisah pada datatest.txt dan datatest2.txt
    prob_test1_best = best_model.predict(X_test1_from_scaler, batch_size=256, verbose=0)
    prob_test2_best = best_model.predict(X_test2_from_scaler, batch_size=256, verbose=0)

    metrics_test1_best = compute_metrics(y_test1, prob_test1_best, threshold)
    metrics_test2_best = compute_metrics(y_test2, prob_test2_best, threshold)

    # Agregasi gabungan dua test set hanya sebagai informasi pelengkap (tidak menggantikan pelaporan terpisah)
    y_combined = np.concatenate([y_test1, y_test2])
    prob_combined = np.concatenate([prob_test1_best, prob_test2_best])
    metrics_combined_info = compute_metrics(y_combined, prob_combined, threshold)

    # 4. Analisis kesalahan detail pada datatest.txt dan datatest2.txt
    err_test1 = analyze_errors_on_file(
        "datatest.txt",
        df_test1,
        prob_test1_best,
        threshold,
        features_4,
        EVAL_RESULTS_DIR / "misclassified_datatest.csv",
    )
    err_test2 = analyze_errors_on_file(
        "datatest2.txt",
        df_test2,
        prob_test2_best,
        threshold,
        features_4,
        EVAL_RESULTS_DIR / "misclassified_datatest2.csv",
    )

    # 5. Evaluasi komparatif seluruh eksperimen (Model 1, Model 2, Model 3, dan Eksperimen 4 5-fitur)
    with np.load(PROCESSED_DIR / "splits_5feat.npz", allow_pickle=False) as s5:
        X_test1_5 = s5["X_test1"].astype(np.float32)
        X_test2_5 = s5["X_test2"].astype(np.float32)

    base_comp_df = pd.read_csv(PROJECT_ROOT / "05_MODEL" / "model_comparison.csv")
    full_rows = []
    comp_5_test_metrics = {}

    for _, row in base_comp_df.iterrows():
        eid = row["experiment_id"]
        schema = row["feature_schema"]
        m_exp = keras.models.load_model(EXPERIMENTS_DIR / eid / "model.keras")

        X1 = X_test1_from_scaler if schema == "main_4_features" else X_test1_5
        X2 = X_test2_from_scaler if schema == "main_4_features" else X_test2_5

        p1 = m_exp.predict(X1, batch_size=256, verbose=0)
        p2 = m_exp.predict(X2, batch_size=256, verbose=0)
        mt1 = compute_metrics(y_test1, p1, threshold)
        mt2 = compute_metrics(y_test2, p2, threshold)

        if eid == "experiment_04_5feat":
            comp_5_test_metrics = {"datatest": mt1, "datatest2": mt2}

        row_dict = row.to_dict()
        for prefix, mt in [("datatest", mt1), ("datatest2", mt2)]:
            cm_m = mt["confusion_matrix"]
            row_dict[f"{prefix}_loss"] = mt["loss_bce"]
            row_dict[f"{prefix}_accuracy"] = mt["accuracy"]
            row_dict[f"{prefix}_precision"] = mt["precision"]
            row_dict[f"{prefix}_recall"] = mt["recall"]
            row_dict[f"{prefix}_f1"] = mt["f1_score"]
            row_dict[f"{prefix}_balanced_accuracy"] = mt["balanced_accuracy"]
            row_dict[f"{prefix}_roc_auc"] = mt["roc_auc"]
            row_dict[f"{prefix}_tn"] = cm_m["tn"]
            row_dict[f"{prefix}_fp"] = cm_m["fp"]
            row_dict[f"{prefix}_fn"] = cm_m["fn"]
            row_dict[f"{prefix}_tp"] = cm_m["tp"]
        full_rows.append(row_dict)

    full_comp_df = pd.DataFrame(full_rows)
    full_comp_csv = EVAL_RESULTS_DIR / "all_models_val_and_test_comparison.csv"
    full_comp_df.to_csv(full_comp_csv, index=False)

    # 6. Hasilkan 4 visualisasi evaluasi resolusi 300 DPI
    plot_confusion_matrices_selected(
        model_title=metadata["selected_model_name"],
        m_test1=metrics_test1_best,
        m_test2=metrics_test2_best,
        out_path=EVAL_FIG_DIR / "01_confusion_matrices_selected_model.png",
    )
    plot_three_models_comparison(
        comp_df=full_comp_df,
        out_path=EVAL_FIG_DIR / "02_metrics_comparison_3models_4feat.png",
    )
    plot_4feat_vs_5feat_comparison(
        comp_df=full_comp_df,
        out_path=EVAL_FIG_DIR / "03_feature_comparison_4feat_vs_5feat.png",
    )
    plot_probability_error_distribution(
        df_test1=df_test1,
        prob_test1=prob_test1_best,
        df_test2=df_test2,
        prob_test2=prob_test2_best,
        threshold=threshold,
        out_path=EVAL_FIG_DIR / "04_error_analysis_probability_distribution.png",
    )

    # 7. Perbarui test_metrics di model_metadata.json (sebelumnya null pada tahap pelatihan)
    metadata["test_metrics"] = {
        "datatest": metrics_test1_best,
        "datatest2": metrics_test2_best,
        "combined_aggregate_note": "Agregasi dua test set disajikan hanya sebagai informasi pelengkap; pelaporan utama tetap terpisah pada datatest dan datatest2.",
        "combined_aggregate": metrics_combined_info,
    }
    metadata["comparative_5feat_experiment"]["test_metrics"] = comp_5_test_metrics
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    eval_summary_payload = {
        "selected_model": metadata["selected_model_name"],
        "selected_experiment_id": metadata["selected_experiment_id"],
        "threshold": threshold,
        "validation_metrics": metadata["validation_metrics"],
        "datatest_metrics": metrics_test1_best,
        "datatest2_metrics": metrics_test2_best,
        "combined_aggregate_supplementary": metrics_combined_info,
        "comparative_5feat_test_metrics": comp_5_test_metrics,
        "error_analysis": {
            "datatest": err_test1,
            "datatest2": err_test2,
        },
    }
    (EVAL_RESULTS_DIR / "selected_model_test_evaluation.json").write_text(
        json.dumps(eval_summary_payload, indent=2), encoding="utf-8"
    )

    print("=== EVALUASI FINAL MODEL TERPILIH SELESAI ===")
    for label, m in [
        ("datatest.txt  (n=2.665)", metrics_test1_best),
        ("datatest2.txt (n=9.752)", metrics_test2_best),
    ]:
        cm_d = m["confusion_matrix"]
        print(
            f"- {label}: Acc={m['accuracy']:.4f}, Prec={m['precision']:.4f}, "
            f"Rec={m['recall']:.4f}, F1={m['f1_score']:.4f}, Loss={m['loss_bce']:.4f} | "
            f"CM=(TN={cm_d['tn']}, FP={cm_d['fp']}, FN={cm_d['fn']}, TP={cm_d['tp']})"
        )


if __name__ == "__main__":
    main()
