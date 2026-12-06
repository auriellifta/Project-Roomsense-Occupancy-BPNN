"""
Pelatihan Eksperimen BPNN & Pemilihan Model Berbasis Validasi (CP-05)
Project 3 Data Sains — ROOMSENSE

Aturan Anti-Data-Leakage pada CP-05:
- Skrip ini HANYA memuat `X_train`, `y_train`, `X_val`, dan `y_val` dari file `.npz` terproses.
- `X_test1` (`datatest.txt`) dan `X_test2` (`datatest2.txt`) SAMA SEKALI TIDAK DIMUAT
  atau dievaluasi pada skrip ini; evaluasi data uji dilakukan terpisah di `05_MODEL/evaluate.py` (CP-06).
- Pemilihan model utama terbaik dari Model 1, Model 2, dan Model 3 dilakukan murni berdasarkan
  kinerja Validation Set (prioritas utama: Validation F1-score, tie-breaker: Validation Loss terendah).
- Setelah konfigurasi terbaik 4 fitur terpilih dari Validation Set, konfigurasi tersebut digunakan
  untuk melatih skenario komparatif 5 fitur (`experiment_04_5feat` dengan `HumidityRatio`).
"""

from __future__ import annotations

import os
import random

os.environ["PYTHONHASHSEED"] = "42"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-roomsense")

import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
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
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "05_MODEL") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "05_MODEL"))

from experiment_config import (
    BPNNExperimentSpec,
    EARLY_STOPPING_MONITOR,
    MAIN_EXPERIMENTS,
    TARGET_NAME,
    make_comparative_5feat_spec,
)


PROCESSED_DIR = PROJECT_ROOT / "02_DATASET" / "processed"
PREP_ARTIFACTS_DIR = PROJECT_ROOT / "04_PREPROCESSING" / "artifacts"
EXPERIMENTS_DIR = PROJECT_ROOT / "05_MODEL" / "experiments"
MODEL_ARTIFACTS_DIR = PROJECT_ROOT / "05_MODEL" / "artifacts"

EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
MODEL_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

COLOR_NAVY = "#1B365D"
COLOR_CYAN = "#00809D"
COLOR_RED = "#DC2626"


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


def load_train_val_only(schema_name: str, expected_features: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    npz_name = "splits_4feat.npz" if schema_name == "main_4_features" else "splits_5feat.npz"
    npz_path = PROCESSED_DIR / npz_name
    if not npz_path.exists():
        raise FileNotFoundError(f"File split tidak ditemukan: {npz_path}")

    with np.load(npz_path, allow_pickle=False) as data:
        stored_features = tuple(str(x) for x in data["feature_names"].tolist())
        if stored_features != expected_features:
            raise ValueError(
                f"Urutan fitur di {npz_name} ({stored_features}) tidak cocok dengan {expected_features}"
            )
        # HANYA memuat train dan val — TIDAK memuat test1 / test2
        X_train = data["X_train"].astype(np.float32)
        y_train = data["y_train"].astype(np.int64)
        X_val = data["X_val"].astype(np.float32)
        y_val = data["y_val"].astype(np.int64)

    return X_train, y_train, X_val, y_val


def build_sequential_bpnn(spec: BPNNExperimentSpec) -> keras.Model:
    layers = [keras.layers.Input(shape=(len(spec.features),), name="input_features")]
    for idx, units in enumerate(spec.hidden_units, start=1):
        layers.append(
            keras.layers.Dense(
                units,
                activation=spec.hidden_activation,
                kernel_initializer=keras.initializers.GlorotUniform(seed=spec.random_seed + idx),
                bias_initializer="zeros",
                name=f"hidden_{idx}",
            )
        )
    layers.append(
        keras.layers.Dense(
            spec.output_units,
            activation=spec.output_activation,
            kernel_initializer=keras.initializers.GlorotUniform(seed=spec.random_seed + 99),
            bias_initializer="zeros",
            name="output_occupancy",
        )
    )

    model = keras.Sequential(layers, name=spec.experiment_id)
    optimizer = keras.optimizers.Adam(learning_rate=spec.learning_rate)
    model.compile(
        optimizer=optimizer,
        loss=spec.loss_name,
        metrics=[keras.metrics.BinaryAccuracy(name="accuracy", threshold=spec.threshold)],
    )
    return model


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    y_prob_flat = np.clip(y_prob.reshape(-1).astype(np.float64), 1e-7, 1.0 - 1e-7)
    y_pred = (y_prob_flat >= threshold).astype(np.int64)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    return {
        "loss_bce": round(float(log_loss(y_true, y_prob_flat, labels=[0, 1])), 6),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 6),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob_flat)), 6),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "predicted_positive_count": int(y_pred.sum()),
    }


def plot_experiment_learning_curves(
    spec: BPNNExperimentSpec,
    hist_df: pd.DataFrame,
    best_epoch_1idx: int,
    out_path: Path,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
        }
    )

    epochs = hist_df["epoch"].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.9), dpi=300)

    axes[0].plot(epochs, hist_df["loss"], color=COLOR_NAVY, linewidth=1.8, label="Training Loss")
    axes[0].plot(epochs, hist_df["val_loss"], color=COLOR_CYAN, linewidth=1.8, label="Validation Loss")
    axes[0].axvline(
        best_epoch_1idx,
        color=COLOR_RED,
        linestyle="--",
        linewidth=1.3,
        label=f"Best Epoch ({best_epoch_1idx})",
    )
    axes[0].set_title("A. Kurva Binary Crossentropy Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Binary Crossentropy Loss")
    y_max_loss = float(max(hist_df["loss"].max(), hist_df["val_loss"].max()))
    axes[0].set_ylim(0.0, y_max_loss * 1.22)
    axes[0].legend(loc="upper right", frameon=True)

    axes[1].plot(epochs, hist_df["accuracy"], color=COLOR_NAVY, linewidth=1.8, label="Training Accuracy")
    axes[1].plot(epochs, hist_df["val_accuracy"], color=COLOR_CYAN, linewidth=1.8, label="Validation Accuracy")
    axes[1].axvline(
        best_epoch_1idx,
        color=COLOR_RED,
        linestyle="--",
        linewidth=1.3,
        label=f"Best Epoch ({best_epoch_1idx})",
    )
    axes[1].set_title("B. Kurva Binary Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(max(0.70, float(min(hist_df["accuracy"].min(), hist_df["val_accuracy"].min())) - 0.03), 1.005)
    axes[1].legend(loc="lower right", frameon=True)

    fig.suptitle(
        f"Kurva Pelatihan & Validasi — {spec.display_name}",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.93])
    fig.text(
        0.01,
        0.008,
        (
            f"Sumber: Pelatihan BPNN pada subset Training (n = 6.514) & Validation (n = 1.629), "
            f"max_epochs = {spec.max_epochs}, actual_epochs = {len(hist_df)}, best_epoch = {best_epoch_1idx}."
        ),
        fontsize=8.5,
        color="#475569",
        style="italic",
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_all_validation_curves(results: list[dict], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2), dpi=300)
    colors = ["#1B365D", "#00809D", "#D97706", "#7C3AED"]

    for idx, res in enumerate(results):
        hist_df = pd.read_csv(EXPERIMENTS_DIR / res["experiment_id"] / "history.csv")
        lbl = f"{res['experiment_id']} (best ep={res['best_epoch']}, F1={res['val_metrics']['f1_score']:.4f})"
        axes[0].plot(hist_df["epoch"], hist_df["val_loss"], linewidth=1.7, color=colors[idx % len(colors)], label=lbl)

    axes[0].set_title("A. Perbandingan Validation Loss Antar-Eksperimen")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation Loss (BCE)")
    axes[0].legend(loc="upper right", fontsize=8.5, frameon=True)

    exp_labels = [
        "Model 1\n[8], lr=0.01\n(4 Fitur)",
        "Model 2\n[16,8], lr=0.01\n(4 Fitur)",
        "Model 3\n[32,16], lr=0.001\n(4 Fitur)",
        "Eksperimen 4\nBest Arch\n(5 Fitur +HR)",
    ]
    x = np.arange(len(results))
    width = 0.25
    accs = [r["val_metrics"]["accuracy"] for r in results]
    f1s = [r["val_metrics"]["f1_score"] for r in results]
    recalls = [r["val_metrics"]["recall"] for r in results]

    axes[1].bar(x - width, accs, width, label="Val Accuracy", color=COLOR_NAVY)
    axes[1].bar(x, f1s, width, label="Val F1-Score", color=COLOR_CYAN)
    axes[1].bar(x + width, recalls, width, label="Val Recall", color="#D97706")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(exp_labels[: len(results)], fontsize=8.8)
    axes[1].set_ylim(0.80, 1.045)
    axes[1].set_ylabel("Skor Metrik pada Validation Set")
    axes[1].set_title("B. Perbandingan Metrik Validation Set (n = 1.629)")
    axes[1].legend(loc="upper right", ncol=3, fontsize=8.3, frameon=True)

    for i, f1_v in enumerate(f1s):
        axes[1].text(x[i], f1_v + 0.003, f"{f1_v:.4f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    fig.suptitle(
        "Perbandingan Kinerja Validasi Tiga Konfigurasi BPNN (4 Fitur) & Eksperimen Tambahan (5 Fitur)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.93])
    fig.text(
        0.01,
        0.008,
        "Sumber: Evaluasi Validation Set (20% akhir kronologis datatraining.txt, n = 1.629). Data Test belum disentuh pada tahap CP-05.",
        fontsize=8.5,
        color="#475569",
        style="italic",
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def run_single_experiment(spec: BPNNExperimentSpec, library_versions: dict) -> dict:
    keras.backend.clear_session()
    set_reproducible_seed(spec.random_seed)

    X_train, y_train, X_val, y_val = load_train_val_only(spec.feature_schema, spec.features)

    exp_dir = EXPERIMENTS_DIR / spec.experiment_id
    exp_dir.mkdir(parents=True, exist_ok=True)

    model = build_sequential_bpnn(spec)
    total_params = int(model.count_params())

    early_stop = keras.callbacks.EarlyStopping(
        monitor=EARLY_STOPPING_MONITOR,
        patience=spec.early_stopping_patience,
        restore_best_weights=spec.restore_best_weights,
        verbose=0,
    )

    t0 = time.perf_counter()
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=spec.max_epochs,
        batch_size=spec.batch_size,
        shuffle=True,
        callbacks=[early_stop],
        verbose=0,
    )
    elapsed_sec = round(time.perf_counter() - t0, 4)

    hist_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    epochs_ran = len(hist_dict["val_loss"])
    best_epoch_0idx = int(np.argmin(hist_dict["val_loss"]))
    best_epoch_1idx = best_epoch_0idx + 1
    stopped_early = epochs_ran < spec.max_epochs

    hist_df = pd.DataFrame(
        {
            "epoch": np.arange(1, epochs_ran + 1, dtype=int),
            "loss": hist_dict["loss"],
            "accuracy": hist_dict["accuracy"],
            "val_loss": hist_dict["val_loss"],
            "val_accuracy": hist_dict["val_accuracy"],
        }
    )
    hist_df.to_csv(exp_dir / "history.csv", index=False)
    (exp_dir / "history.json").write_text(json.dumps(hist_dict, indent=2), encoding="utf-8")

    # Prediksi probabilitas dengan bobot terbaik yang sudah di-restore
    train_prob = model.predict(X_train, batch_size=256, verbose=0)
    val_prob = model.predict(X_val, batch_size=256, verbose=0)

    train_metrics = compute_binary_metrics(y_train, train_prob, spec.threshold)
    val_metrics = compute_binary_metrics(y_val, val_prob, spec.threshold)

    # Simpan model & konfigurasi
    model_path = exp_dir / "model.keras"
    model.save(model_path)

    cfg_payload = {
        **spec.to_dict(),
        "early_stopping_monitor": EARLY_STOPPING_MONITOR,
        "total_parameters": total_params,
        "library_versions": library_versions,
    }
    (exp_dir / "config.json").write_text(json.dumps(cfg_payload, indent=2), encoding="utf-8")

    plot_experiment_learning_curves(
        spec=spec,
        hist_df=hist_df,
        best_epoch_1idx=best_epoch_1idx,
        out_path=exp_dir / "learning_curves.png",
    )

    result_payload = {
        "experiment_id": spec.experiment_id,
        "display_name": spec.display_name,
        "feature_schema": spec.feature_schema,
        "features": list(spec.features),
        "n_features": len(spec.features),
        "hidden_units": list(spec.hidden_units),
        "learning_rate": spec.learning_rate,
        "batch_size": spec.batch_size,
        "max_epochs": spec.max_epochs,
        "epochs_ran": epochs_ran,
        "best_epoch": best_epoch_1idx,
        "stopped_early": stopped_early,
        "early_stopping_patience": spec.early_stopping_patience,
        "training_time_seconds": elapsed_sec,
        "total_parameters": total_params,
        "threshold": spec.threshold,
        "random_seed": spec.random_seed,
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "generalization_gap_loss": round(val_metrics["loss_bce"] - train_metrics["loss_bce"], 6),
        "generalization_gap_f1": round(train_metrics["f1_score"] - val_metrics["f1_score"], 6),
    }
    (exp_dir / "validation_metrics.json").write_text(
        json.dumps(result_payload, indent=2), encoding="utf-8"
    )

    print(
        f"[{spec.experiment_id}] selesai dalam {elapsed_sec:.2f}s | "
        f"epochs={epochs_ran}/{spec.max_epochs} (best={best_epoch_1idx}) | "
        f"val_loss={val_metrics['loss_bce']:.4f}, val_acc={val_metrics['accuracy']:.4f}, "
        f"val_prec={val_metrics['precision']:.4f}, val_rec={val_metrics['recall']:.4f}, "
        f"val_f1={val_metrics['f1_score']:.4f}"
    )
    return result_payload


def select_best_main_experiment(main_results: list[dict]) -> tuple[dict, str]:
    """
    Memilih model terbaik di antara eksperimen utama 4 fitur murni berdasarkan Validation Set:
    1. Validation F1-score tertinggi (mengatasi ketidakseimbangan kelas)
    2. Jika selisih F1 sangat dekat (< 1e-6), pilih Validation Loss (BCE) terendah
    3. Jika masih imbang, pilih jumlah parameter lebih ringkas (parsimoni)
    """
    ranked = sorted(
        main_results,
        key=lambda r: (
            round(r["val_metrics"]["f1_score"], 6),
            -round(r["val_metrics"]["loss_bce"], 6),
            -r["total_parameters"],
        ),
        reverse=True,
    )
    winner = ranked[0]
    rationale = (
        f"Dipilih berdasarkan skor Validation F1-score tertinggi ({winner['val_metrics']['f1_score']:.6f}) "
        f"dengan Validation Loss ({winner['val_metrics']['loss_bce']:.6f}), Validation Accuracy "
        f"({winner['val_metrics']['accuracy']:.6f}), Precision ({winner['val_metrics']['precision']:.6f}), "
        f"dan Recall ({winner['val_metrics']['recall']:.6f}) tanpa melihat data test."
    )
    return winner, rationale


def main() -> None:
    library_versions = {
        "python": sys.version.split()[0],
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
    }

    print("=== MEMULAI PELATIHAN 3 KONFIGURASI UTAMA BPNN (4 FITUR) ===")
    main_results = []
    spec_map = {}
    for spec in MAIN_EXPERIMENTS:
        spec_map[spec.experiment_id] = spec
        res = run_single_experiment(spec, library_versions)
        main_results.append(res)

    best_main_res, selection_rationale = select_best_main_experiment(main_results)
    best_main_spec = spec_map[best_main_res["experiment_id"]]
    print(f"\n>>> MODEL UTAMA TERPILIH (4 FITUR): {best_main_res['display_name']}")
    print(f"    Alasan: {selection_rationale}\n")

    print("=== MEMULAI EKSPERIMEN TAMBAHAN 5 FITUR (+HumidityRatio) ===")
    comp_5_spec = make_comparative_5feat_spec(best_main_spec)
    comp_5_res = run_single_experiment(comp_5_spec, library_versions)

    all_results = main_results + [comp_5_res]

    # Simpan model_comparison.csv di 05_MODEL/model_comparison.csv
    comparison_rows = []
    for r in all_results:
        cm_v = r["val_metrics"]["confusion_matrix"]
        comparison_rows.append(
            {
                "experiment_id": r["experiment_id"],
                "display_name": r["display_name"],
                "feature_schema": r["feature_schema"],
                "n_features": r["n_features"],
                "hidden_layers": len(r["hidden_units"]),
                "hidden_units": "-".join(str(u) for u in r["hidden_units"]),
                "learning_rate": r["learning_rate"],
                "batch_size": r["batch_size"],
                "max_epochs": r["max_epochs"],
                "epochs_ran": r["epochs_ran"],
                "best_epoch": r["best_epoch"],
                "stopped_early": r["stopped_early"],
                "total_parameters": r["total_parameters"],
                "training_time_sec": r["training_time_seconds"],
                "train_loss": r["train_metrics"]["loss_bce"],
                "train_accuracy": r["train_metrics"]["accuracy"],
                "train_f1": r["train_metrics"]["f1_score"],
                "val_loss": r["val_metrics"]["loss_bce"],
                "val_accuracy": r["val_metrics"]["accuracy"],
                "val_precision": r["val_metrics"]["precision"],
                "val_recall": r["val_metrics"]["recall"],
                "val_f1": r["val_metrics"]["f1_score"],
                "val_balanced_accuracy": r["val_metrics"]["balanced_accuracy"],
                "val_roc_auc": r["val_metrics"]["roc_auc"],
                "val_tn": cm_v["tn"],
                "val_fp": cm_v["fp"],
                "val_fn": cm_v["fn"],
                "val_tp": cm_v["tp"],
                "is_selected_main_4feat_model": r["experiment_id"] == best_main_res["experiment_id"],
            }
        )
    comp_df = pd.DataFrame(comparison_rows)
    comp_csv_path = PROJECT_ROOT / "05_MODEL" / "model_comparison.csv"
    comp_df.to_csv(comp_csv_path, index=False)

    # Buat grafik perbandingan validasi lintas eksperimen
    plot_all_validation_curves(all_results, EXPERIMENTS_DIR / "validation_comparison_curves.png")

    # Salin model 4 fitur terpilih & scaler 4 fitur ke 05_MODEL/artifacts/ untuk konsistensi aplikasi & evaluasi
    shutil.copy2(
        EXPERIMENTS_DIR / best_main_res["experiment_id"] / "model.keras",
        MODEL_ARTIFACTS_DIR / "best_model.keras",
    )
    shutil.copy2(
        PREP_ARTIFACTS_DIR / "scaler_4feat.pkl",
        MODEL_ARTIFACTS_DIR / "scaler.pkl",
    )

    # Simpan model_metadata.json sesuai Master Guide Bagian 14 (test_metrics diisi null hingga CP-06 selesai!)
    training_timestamp = datetime.now(timezone.utc).isoformat()
    model_metadata = {
        "project": "ROOMSENSE",
        "method": "BPNN",
        "selected_experiment_id": best_main_res["experiment_id"],
        "selected_model_name": best_main_res["display_name"],
        "selection_rationale": selection_rationale,
        "features": list(best_main_spec.features),
        "target": TARGET_NAME,
        "class_mapping": {"0": "Not Occupied", "1": "Occupied"},
        "threshold": best_main_spec.threshold,
        "architecture": {
            "n_input_features": len(best_main_spec.features),
            "hidden_layers": len(best_main_spec.hidden_units),
            "hidden_units": list(best_main_spec.hidden_units),
            "hidden_activation": best_main_spec.hidden_activation,
            "output_units": best_main_spec.output_units,
            "output_activation": best_main_spec.output_activation,
            "optimizer": best_main_spec.optimizer_name,
            "learning_rate": best_main_spec.learning_rate,
            "loss": best_main_spec.loss_name,
            "batch_size": best_main_spec.batch_size,
            "max_epochs": best_main_spec.max_epochs,
            "epochs_ran": best_main_res["epochs_ran"],
            "best_epoch": best_main_res["best_epoch"],
            "early_stopping_patience": best_main_spec.early_stopping_patience,
            "restore_best_weights": best_main_spec.restore_best_weights,
            "total_parameters": best_main_res["total_parameters"],
            "training_time_seconds": best_main_res["training_time_seconds"],
        },
        "model_file": "best_model.keras",
        "scaler_file": "scaler.pkl",
        "training_date": training_timestamp,
        "random_seed": best_main_spec.random_seed,
        "library_versions": library_versions,
        "train_metrics": best_main_res["train_metrics"],
        "validation_metrics": best_main_res["val_metrics"],
        "comparative_5feat_experiment": {
            "experiment_id": comp_5_res["experiment_id"],
            "features": comp_5_res["features"],
            "epochs_ran": comp_5_res["epochs_ran"],
            "best_epoch": comp_5_res["best_epoch"],
            "validation_metrics": comp_5_res["val_metrics"],
        },
        "test_metrics": None,
    }
    meta_out = MODEL_ARTIFACTS_DIR / "model_metadata.json"
    meta_out.write_text(json.dumps(model_metadata, indent=2), encoding="utf-8")

    print(f"\nTabel perbandingan tersimpan di : {comp_csv_path}")
    print(f"Artefak model terpilih disimpan : {MODEL_ARTIFACTS_DIR / 'best_model.keras'}")
    print(f"Metadata model disimpan         : {meta_out}")


if __name__ == "__main__":
    main()
