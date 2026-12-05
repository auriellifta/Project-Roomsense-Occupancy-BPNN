"""
Modul Inferensi & Validasi Artefak ROOMSENSE (CP-07)
Menjamin konsistensi 100% antara aplikasi Streamlit dan pipeline pelatihan BPNN:
- Urutan fitur terkunci: ["Temperature", "Humidity", "Light", "CO2"]
- Memverifikasi kesesuaian model_metadata.json, best_model.keras, dan scaler.pkl
- Melakukan validasi batas fisik dan pemeriksaan rentang domain data pelatihan
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import keras
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MODEL_ARTIFACTS_DIR = PROJECT_ROOT / "05_MODEL" / "artifacts"
PREP_METADATA_PATH = PROJECT_ROOT / "04_PREPROCESSING" / "artifacts" / "preprocessing_metadata.json"
EVAL_RESULTS_DIR = PROJECT_ROOT / "06_EVALUATION" / "results"
EVAL_FIG_DIR = PROJECT_ROOT / "06_EVALUATION" / "figures"
EDA_FIG_DIR = PROJECT_ROOT / "03_EDA" / "figures"
MODEL_EXP_DIR = PROJECT_ROOT / "05_MODEL" / "experiments"

EXPECTED_MAIN_FEATURES = ["Temperature", "Humidity", "Light", "CO2"]

# Batas fisik wajar untuk menolak input yang mustahil/rusak pada ruang dalam gedung
PHYSICAL_LIMITS = {
    "Temperature": (-10.0, 60.0, "°C"),
    "Humidity": (0.0, 100.0, "%"),
    "Light": (0.0, 100000.0, "Lux"),
    "CO2": (250.0, 10000.0, "ppm"),
}

# Rentang aktual pada datatraining.txt (dari hasil CP-02 / CP-03) untuk peringatan ekstrapolasi domain
TRAINING_DOMAIN_RANGES = {
    "Temperature": (19.00, 23.18, "°C"),
    "Humidity": (16.745, 39.1175, "%"),
    "Light": (0.00, 1546.3333, "Lux"),
    "CO2": (412.75, 2028.50, "ppm"),
}


@dataclass(frozen=True)
class InferenceResult:
    predicted_class: int
    predicted_label: str
    probability_occupied: float
    probability_not_occupied: float
    threshold: float
    raw_features: dict[str, float]
    scaled_features: dict[str, float]
    domain_warnings: list[str]


class ArtifactConsistencyError(RuntimeError):
    """Dilempar apabila model, scaler, dan metadata tidak saling cocok."""


def load_verified_bundle() -> dict[str, Any]:
    """Memuat dan memvalidasi kecocokan model_metadata.json, best_model.keras, dan scaler.pkl."""
    meta_path = MODEL_ARTIFACTS_DIR / "model_metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Metadata model tidak ditemukan: {meta_path}")

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    features = metadata.get("features")
    if features != EXPECTED_MAIN_FEATURES:
        raise ArtifactConsistencyError(
            f"Urutan fitur di metadata ({features}) tidak sesuai standar {EXPECTED_MAIN_FEATURES}!"
        )

    model_path = MODEL_ARTIFACTS_DIR / metadata["model_file"]
    scaler_path = MODEL_ARTIFACTS_DIR / metadata["scaler_file"]
    if not model_path.exists():
        raise FileNotFoundError(f"File model tidak ditemukan: {model_path}")
    if not scaler_path.exists():
        raise FileNotFoundError(f"File scaler tidak ditemukan: {scaler_path}")

    scaler = joblib.load(scaler_path)
    scaler_features = list(getattr(scaler, "feature_names_in_", []))
    if scaler_features != EXPECTED_MAIN_FEATURES:
        raise ArtifactConsistencyError(
            f"Urutan fitur pada scaler.pkl ({scaler_features}) tidak cocok dengan {EXPECTED_MAIN_FEATURES}!"
        )

    model = keras.models.load_model(model_path)
    model_input_dim = int(model.input_shape[-1])
    if model_input_dim != len(EXPECTED_MAIN_FEATURES):
        raise ArtifactConsistencyError(
            f"Dimensi input model ({model_input_dim}) tidak cocok dengan jumlah fitur ({len(EXPECTED_MAIN_FEATURES)})!"
        )

    prep_meta = json.loads(PREP_METADATA_PATH.read_text(encoding="utf-8"))
    eval_summary = json.loads(
        (EVAL_RESULTS_DIR / "selected_model_test_evaluation.json").read_text(encoding="utf-8")
    )
    comp_df = pd.read_csv(EVAL_RESULTS_DIR / "all_models_val_and_test_comparison.csv")

    return {
        "model": model,
        "scaler": scaler,
        "metadata": metadata,
        "prep_metadata": prep_meta,
        "eval_summary": eval_summary,
        "comparison_df": comp_df,
    }


def validate_environmental_inputs(
    temperature: float,
    humidity: float,
    light: float,
    co2: float,
) -> tuple[dict[str, float], list[str]]:
    """Memvalidasi tipe numerik, batas fisik mutlak, dan memeriksa batas domain pelatihan."""
    raw_map = {
        "Temperature": temperature,
        "Humidity": humidity,
        "Light": light,
        "CO2": co2,
    }

    cleaned: dict[str, float] = {}
    for name in EXPECTED_MAIN_FEATURES:
        val = raw_map[name]
        if val is None or isinstance(val, bool):
            raise ValueError(f"Nilai '{name}' wajib berupa angka numerik yang valid.")
        try:
            fval = float(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Nilai '{name}' tidak dapat dikonversi menjadi angka.") from exc

        if math.isnan(fval) or math.isinf(fval):
            raise ValueError(f"Nilai '{name}' tidak boleh bernilai NaN atau tak hingga (Inf).")

        low_phys, high_phys, unit = PHYSICAL_LIMITS[name]
        if not (low_phys <= fval <= high_phys):
            raise ValueError(
                f"Nilai {name} ({fval} {unit}) berada di luar batas fisik yang diizinkan "
                f"({low_phys} s.d. {high_phys} {unit})."
            )
        cleaned[name] = fval

    domain_warnings: list[str] = []
    for name in EXPECTED_MAIN_FEATURES:
        fval = cleaned[name]
        d_min, d_max, unit = TRAINING_DOMAIN_RANGES[name]
        if fval < d_min or fval > d_max:
            domain_warnings.append(
                f"{name} ({fval:.2f} {unit}) berada di luar rentang observasi data pelatihan UCI "
                f"({d_min:.2f} – {d_max:.2f} {unit}); prediksi melibatkan ekstrapolasi di luar distribusi latih."
            )

    return cleaned, domain_warnings


def predict_occupancy(
    bundle: dict[str, Any],
    temperature: float,
    humidity: float,
    light: float,
    co2: float,
) -> InferenceResult:
    """Menjalankan inferensi satu observasi dengan urutan fitur, scaler, model, dan threshold identik."""
    cleaned, domain_warnings = validate_environmental_inputs(
        temperature=temperature,
        humidity=humidity,
        light=light,
        co2=co2,
    )

    # Susun DataFrame 1 baris dengan urutan kolom eksplisit yang persis sama dengan saat fit StandardScaler
    input_df = pd.DataFrame([[cleaned[col] for col in EXPECTED_MAIN_FEATURES]], columns=EXPECTED_MAIN_FEATURES)

    scaler = bundle["scaler"]
    model = bundle["model"]
    metadata = bundle["metadata"]
    threshold = float(metadata["threshold"])

    scaled_arr = scaler.transform(input_df).astype(np.float32)
    prob_occ = float(model.predict(scaled_arr, verbose=0).reshape(-1)[0])
    prob_occ = max(0.0, min(1.0, prob_occ))

    pred_cls = 1 if prob_occ >= threshold else 0
    pred_label = metadata["class_mapping"][str(pred_cls)]

    scaled_dict = {
        col: round(float(scaled_arr[0, idx]), 6)
        for idx, col in enumerate(EXPECTED_MAIN_FEATURES)
    }

    return InferenceResult(
        predicted_class=pred_cls,
        predicted_label=pred_label,
        probability_occupied=prob_occ,
        probability_not_occupied=1.0 - prob_occ,
        threshold=threshold,
        raw_features=cleaned,
        scaled_features=scaled_dict,
        domain_warnings=domain_warnings,
    )
