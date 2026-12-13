"""
Preprocessing & Chronological Split Pipeline — Project 3 Data Sains (ROOMSENSE)

Aturan Ketat Anti-Data-Leakage:
1. `datatraining.txt` diurutkan secara kronologis berdasarkan `date`, lalu dibagi 80% awal
   sebagai Training Set dan 20% akhir sebagai Validation Set.
2. `datatest.txt` dan `datatest2.txt` dipertahankan terpisah sepenuhnya sebagai dua Test Set.
3. Kolom `id` (indeks baris R) dan `date` dikecualikan dari matriks fitur input.
4. `StandardScaler` di-fit HANYA pada Training Set (`X_train`), lalu digunakan hanya untuk
   `transform` pada Validation Set, `datatest.txt`, dan `datatest2.txt`.
5. Disiapkan dua skema artefak terpisah dengan baris split yang identik:
   - Skema Utama (4 Fitur): ["Temperature", "Humidity", "Light", "CO2"]
   - Skema Komparatif (5 Fitur): ["Temperature", "Humidity", "Light", "CO2", "HumidityRatio"]
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-roomsense")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "02_DATASET" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "02_DATASET" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "04_PREPROCESSING" / "artifacts"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

MAIN_FEATURES_4 = ["Temperature", "Humidity", "Light", "CO2"]
COMP_FEATURES_5 = ["Temperature", "Humidity", "Light", "CO2", "HumidityRatio"]
TARGET_COL = "Occupancy"
FORBIDDEN_COLS = ["id", "date", "Occupancy"]
TRAIN_RATIO = 0.80

COLOR_NAVY = "#1B365D"
COLOR_CYAN = "#00809D"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_and_validate_raw(filename: str) -> pd.DataFrame:
    filepath = RAW_DIR / filename
    if not filepath.exists():
        raise FileNotFoundError(f"File mentah tidak ditemukan: {filepath}")

    df = pd.read_csv(filepath)
    expected_cols = ["date", "Temperature", "Humidity", "Light", "CO2", "HumidityRatio", "Occupancy"]
    if list(df.columns) != expected_cols:
        raise ValueError(f"Kolom {filename} tidak sesuai ekspektasi: {list(df.columns)}")

    if int(df.isna().sum().sum()) != 0:
        raise ValueError(f"Ditemukan missing value pada {filename}!")

    unique_targets = sorted(df[TARGET_COL].unique().tolist())
    if unique_targets not in ([0, 1], [0], [1]):
        raise ValueError(f"Target Occupancy tidak valid pada {filename}: {unique_targets}")

    df = df.copy()
    df["parsed_date"] = pd.to_datetime(df["date"], format="%Y-%m-%d %H:%M:%S", errors="raise")
    # Urutkan secara kronologis dengan mergesort yang stabil bila belum berurutan
    if not df["parsed_date"].is_monotonic_increasing:
        df = df.sort_values("parsed_date", kind="mergesort")

    if df["parsed_date"].duplicated().any():
        raise ValueError(f"Ditemukan duplikasi timestamp pada {filename}!")

    return df


def summarize_subset(name: str, df_sub: pd.DataFrame) -> dict:
    n = len(df_sub)
    vc = df_sub[TARGET_COL].value_counts().sort_index().to_dict()
    c0 = int(vc.get(0, 0))
    c1 = int(vc.get(1, 0))
    return {
        "subset": name,
        "rows": n,
        "start_date": str(df_sub["parsed_date"].iloc[0]),
        "end_date": str(df_sub["parsed_date"].iloc[-1]),
        "class_0_count": c0,
        "class_0_pct": round(c0 / n * 100.0, 4),
        "class_1_count": c1,
        "class_1_pct": round(c1 / n * 100.0, 4),
    }


def fit_and_transform_schema(
    schema_name: str,
    feature_cols: list[str],
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test1: pd.DataFrame,
    df_test2: pd.DataFrame,
    scaler_filename: str,
    npz_filename: str,
) -> tuple[StandardScaler, dict]:
    # Pastikan tidak ada kolom terlarang yang masuk
    for col in feature_cols:
        if col in FORBIDDEN_COLS:
            raise ValueError(f"Kolom terlarang '{col}' tidak boleh masuk fitur!")
    if schema_name == "main_4_features" and "HumidityRatio" in feature_cols:
        raise ValueError("HumidityRatio dilarang masuk ke model utama 4 fitur!")

    X_train_df = df_train[feature_cols]
    X_val_df = df_val[feature_cols]
    X_test1_df = df_test1[feature_cols]
    X_test2_df = df_test2[feature_cols]

    y_train = df_train[TARGET_COL].to_numpy(dtype=np.int64)
    y_val = df_val[TARGET_COL].to_numpy(dtype=np.int64)
    y_test1 = df_test1[TARGET_COL].to_numpy(dtype=np.int64)
    y_test2 = df_test2[TARGET_COL].to_numpy(dtype=np.int64)

    # FIT MURNI HANYA PADA X_TRAIN
    scaler = StandardScaler()
    scaler.fit(X_train_df)

    # Verifikasi matematis anti-leakage: mean_ dan scale_ harus sama persis dengan statistik X_train_df (ddof=0)
    expected_mean = X_train_df.to_numpy(dtype=np.float64).mean(axis=0)
    expected_scale = X_train_df.to_numpy(dtype=np.float64).std(axis=0, ddof=0)
    if not np.allclose(scaler.mean_, expected_mean, rtol=1e-12, atol=1e-12):
        raise AssertionError("Scaler mean_ tidak cocok dengan X_train murni!")
    if not np.allclose(scaler.scale_, expected_scale, rtol=1e-12, atol=1e-12):
        raise AssertionError("Scaler scale_ tidak cocok dengan X_train murni!")
    if int(scaler.n_samples_seen_) != len(X_train_df):
        raise AssertionError("Jumlah sampel yang dilihat scaler tidak sama dengan ukuran X_train!")
    if list(scaler.feature_names_in_) != feature_cols:
        raise AssertionError("Urutan feature_names_in_ pada scaler tidak cocok!")

    # TRANSFORM SEMUA SUBSET MENGGUNAKAN SCALER YANG SAMA
    X_train_scaled = scaler.transform(X_train_df).astype(np.float32)
    X_val_scaled = scaler.transform(X_val_df).astype(np.float32)
    X_test1_scaled = scaler.transform(X_test1_df).astype(np.float32)
    X_test2_scaled = scaler.transform(X_test2_df).astype(np.float32)

    # Verifikasi pasca-transformasi
    if np.isnan(X_train_scaled).any() or np.isnan(X_val_scaled).any() or np.isnan(X_test1_scaled).any() or np.isnan(X_test2_scaled).any():
        raise AssertionError("Ditemukan NaN setelah transformasi StandardScaler!")

    train_scaled_mean = X_train_scaled.mean(axis=0, dtype=np.float64)
    train_scaled_std = X_train_scaled.std(axis=0, ddof=0, dtype=np.float64)
    if not np.allclose(train_scaled_mean, 0.0, atol=1e-6):
        raise AssertionError(f"Rata-rata X_train_scaled tidak mendekati 0: {train_scaled_mean}")
    if not np.allclose(train_scaled_std, 1.0, atol=1e-6):
        raise AssertionError(f"Std X_train_scaled tidak mendekati 1: {train_scaled_std}")

    # Simpan objek scaler dan paket array .npz
    scaler_path = ARTIFACTS_DIR / scaler_filename
    joblib.dump(scaler, scaler_path)

    npz_path = PROCESSED_DIR / npz_filename
    np.savez_compressed(
        npz_path,
        feature_names=np.array(feature_cols),
        X_train=X_train_scaled,
        y_train=y_train,
        date_train=df_train["date"].to_numpy(dtype=str),
        X_val=X_val_scaled,
        y_val=y_val,
        date_val=df_val["date"].to_numpy(dtype=str),
        X_test1=X_test1_scaled,
        y_test1=y_test1,
        date_test1=df_test1["date"].to_numpy(dtype=str),
        X_test2=X_test2_scaled,
        y_test2=y_test2,
        date_test2=df_test2["date"].to_numpy(dtype=str),
    )

    info = {
        "schema_name": schema_name,
        "feature_order": feature_cols,
        "n_features": len(feature_cols),
        "scaler_file": f"04_PREPROCESSING/artifacts/{scaler_filename}",
        "npz_file": f"02_DATASET/processed/{npz_filename}",
        "n_samples_seen_by_scaler": int(scaler.n_samples_seen_),
        "scaler_mean_train": {
            col: round(float(m), 8) for col, m in zip(feature_cols, scaler.mean_)
        },
        "scaler_scale_std_ddof0_train": {
            col: round(float(s), 8) for col, s in zip(feature_cols, scaler.scale_)
        },
        "post_transform_stats": {
            "X_train_mean": {
                col: round(float(v), 8) for col, v in zip(feature_cols, X_train_scaled.mean(axis=0, dtype=np.float64))
            },
            "X_train_std_ddof0": {
                col: round(float(v), 8) for col, v in zip(feature_cols, X_train_scaled.std(axis=0, ddof=0, dtype=np.float64))
            },
            "X_val_mean": {
                col: round(float(v), 6) for col, v in zip(feature_cols, X_val_scaled.mean(axis=0, dtype=np.float64))
            },
            "X_val_std_ddof0": {
                col: round(float(v), 6) for col, v in zip(feature_cols, X_val_scaled.std(axis=0, ddof=0, dtype=np.float64))
            },
            "X_test1_mean": {
                col: round(float(v), 6) for col, v in zip(feature_cols, X_test1_scaled.mean(axis=0, dtype=np.float64))
            },
            "X_test1_std_ddof0": {
                col: round(float(v), 6) for col, v in zip(feature_cols, X_test1_scaled.std(axis=0, ddof=0, dtype=np.float64))
            },
            "X_test2_mean": {
                col: round(float(v), 6) for col, v in zip(feature_cols, X_test2_scaled.mean(axis=0, dtype=np.float64))
            },
            "X_test2_std_ddof0": {
                col: round(float(v), 6) for col, v in zip(feature_cols, X_test2_scaled.std(axis=0, ddof=0, dtype=np.float64))
            },
        },
    }
    return scaler, info


def plot_scaling_effect(df_train: pd.DataFrame, scaler_4: StandardScaler) -> None:
    X_raw = df_train[MAIN_FEATURES_4]
    X_scaled = pd.DataFrame(
        scaler_4.transform(X_raw),
        columns=MAIN_FEATURES_4,
        index=X_raw.index,
    )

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

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=300)

    bp1 = axes[0].boxplot(
        [X_raw[c] for c in MAIN_FEATURES_4],
        tick_labels=["Temperature\n(°C)", "Humidity\n(%)", "Light\n(Lux)", "CO2\n(ppm)"],
        patch_artist=True,
        widths=0.48,
        flierprops={"markersize": 2, "alpha": 0.4},
    )
    for patch in bp1["boxes"]:
        patch.set_facecolor(COLOR_NAVY)
        patch.set_alpha(0.8)
    axes[0].set_title("A. Sebelum Scaling (Skala Asli pada X_train)")
    axes[0].set_ylabel("Nilai Satuan Asli Sensor")

    bp2 = axes[1].boxplot(
        [X_scaled[c] for c in MAIN_FEATURES_4],
        tick_labels=["Temperature\n(z-score)", "Humidity\n(z-score)", "Light\n(z-score)", "CO2\n(z-score)"],
        patch_artist=True,
        widths=0.48,
        flierprops={"markersize": 2, "alpha": 0.4},
    )
    for patch in bp2["boxes"]:
        patch.set_facecolor(COLOR_CYAN)
        patch.set_alpha(0.8)
    axes[1].axhline(0.0, color="#DC2626", linestyle="--", linewidth=1.2, label="Mean z = 0")
    axes[1].set_title("B. Sesudah StandardScaler (μ_train = 0, σ_train = 1)")
    axes[1].set_ylabel("Nilai Terstandardisasi (z-score)")
    axes[1].legend(loc="upper right", frameon=True)

    fig.suptitle(
        "Perbandingan Skala Empat Fitur Utama Sebelum dan Sesudah StandardScaler pada Training Set (n = 6.514)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.93])
    fig.text(
        0.01,
        0.008,
        "Sumber data: Subset Training (80% awal kronologis datatraining.txt, n = 6.514) — UCI Occupancy Detection (ID 357).",
        fontsize=8.5,
        color="#475569",
        style="italic",
    )
    fig.savefig(ARTIFACTS_DIR / "scaling_comparison_train.png", dpi=300)
    plt.close(fig)


def main() -> None:
    df_datatraining = load_and_validate_raw("datatraining.txt")
    df_test1 = load_and_validate_raw("datatest.txt")
    df_test2 = load_and_validate_raw("datatest2.txt")

    # Split kronologis 80% awal (Training) dan 20% akhir (Validation)
    split_idx = int(len(df_datatraining) * TRAIN_RATIO)
    df_train = df_datatraining.iloc[:split_idx].copy()
    df_val = df_datatraining.iloc[split_idx:].copy()

    # Pemeriksaan ketat anti-leakage pada pembagian kronologis
    leakage_checks = {
        "train_plus_val_equals_datatraining": len(df_train) + len(df_val) == len(df_datatraining),
        "chronological_train_strictly_before_val": bool(
            df_train["parsed_date"].max() < df_val["parsed_date"].min()
        ),
        "zero_timestamp_overlap_train_val": len(
            set(df_train["parsed_date"]).intersection(set(df_val["parsed_date"]))
        ) == 0,
        "zero_timestamp_overlap_with_datatest": (
            len(set(df_datatraining["parsed_date"]).intersection(set(df_test1["parsed_date"]))) == 0
        ),
        "zero_timestamp_overlap_with_datatest2": (
            len(set(df_datatraining["parsed_date"]).intersection(set(df_test2["parsed_date"]))) == 0
        ),
        "id_excluded_from_features": "id" not in MAIN_FEATURES_4 and "id" not in COMP_FEATURES_5,
        "date_excluded_from_features": "date" not in MAIN_FEATURES_4 and "date" not in COMP_FEATURES_5,
        "target_excluded_from_features": TARGET_COL not in MAIN_FEATURES_4 and TARGET_COL not in COMP_FEATURES_5,
        "humidity_ratio_excluded_from_main_4": "HumidityRatio" not in MAIN_FEATURES_4,
        "both_classes_present_in_all_splits": all(
            set(d[TARGET_COL].unique().tolist()) == {0, 1}
            for d in [df_train, df_val, df_test1, df_test2]
        ),
    }

    for check_name, passed in leakage_checks.items():
        if not passed:
            raise AssertionError(f"Pemeriksaan anti-leakage GAGAL pada: {check_name}")

    # Simpan CSV unscaled dari hasil split kronologis datatraining untuk transparansi audit
    cols_export = ["date", "Temperature", "Humidity", "Light", "CO2", "HumidityRatio", "Occupancy"]
    df_train[cols_export].to_csv(PROCESSED_DIR / "train_unscaled.csv", index_label="id")
    df_val[cols_export].to_csv(PROCESSED_DIR / "val_unscaled.csv", index_label="id")

    # Fit & Transform skema utama 4 fitur dan skema komparatif 5 fitur secara terpisah
    scaler_4, schema_4_info = fit_and_transform_schema(
        schema_name="main_4_features",
        feature_cols=MAIN_FEATURES_4,
        df_train=df_train,
        df_val=df_val,
        df_test1=df_test1,
        df_test2=df_test2,
        scaler_filename="scaler_4feat.pkl",
        npz_filename="splits_4feat.npz",
    )

    _, schema_5_info = fit_and_transform_schema(
        schema_name="comparative_5_features",
        feature_cols=COMP_FEATURES_5,
        df_train=df_train,
        df_val=df_val,
        df_test1=df_test1,
        df_test2=df_test2,
        scaler_filename="scaler_5feat.pkl",
        npz_filename="splits_5feat.npz",
    )

    plot_scaling_effect(df_train, scaler_4)

    metadata = {
        "project": "ROOMSENSE",
        "stage": "Data Preprocessing & Chronological Split",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "library_versions": {
            "python": "3.12.16",
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "raw_file_sha256": {
            fname: sha256_file(RAW_DIR / fname)
            for fname in ["datatraining.txt", "datatest.txt", "datatest2.txt"]
        },
        "split_strategy": {
            "method": "chronological_by_date_on_datatraining",
            "train_ratio": TRAIN_RATIO,
            "val_ratio": round(1.0 - TRAIN_RATIO, 2),
            "split_index_on_datatraining": split_idx,
            "missing_value_imputation": "none_needed (0 missing values)",
            "duplicate_removal": "none_needed (0 row/timestamp duplicates)",
            "outlier_removal": "none (physical solar & respiratory signals preserved)",
            "resampling": "none (original temporal class distribution preserved)",
        },
        "subsets": {
            "train": summarize_subset("train (80% early datatraining)", df_train),
            "validation": summarize_subset("validation (20% late datatraining)", df_val),
            "datatest": summarize_subset("datatest.txt (Test Set 1)", df_test1),
            "datatest2": summarize_subset("datatest2.txt (Test Set 2)", df_test2),
        },
        "schemas": {
            "main_4_features": schema_4_info,
            "comparative_5_features": schema_5_info,
        },
        "anti_leakage_checks": leakage_checks,
    }

    meta_path = ARTIFACTS_DIR / "preprocessing_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("=== PIPELINE PREPROCESSING BERHASIL ===")
    for k, sub in metadata["subsets"].items():
        print(
            f"- {k:10s}: {sub['rows']:5d} baris | {sub['start_date']} -> {sub['end_date']} | "
            f"Kelas 0: {sub['class_0_count']} ({sub['class_0_pct']}%), "
            f"Kelas 1: {sub['class_1_count']} ({sub['class_1_pct']}%)"
        )
    print(f"- Seluruh {len(leakage_checks)} pemeriksaan otomatis anti-leakage: LULUS")
    print(f"- Metadata tersimpan di: {meta_path}")


if __name__ == "__main__":
    main()
