"""
Pengujian Otomatis Aplikasi ROOMSENSE (CP-07)
Menguji:
1. Kecocokan artefak model, scaler, urutan fitur, dan metadata.
2. Konsistensi numerik 100% antara `predict_occupancy()` aplikasi dan prediksi batch pipeline model
   pada 100 sampel uji dari `datatest.txt` dan `datatest2.txt`.
3. Penolakan input tidak valid serta peringatan ekstrapolasi domain pelatihan.
4. Render & interaksi seluruh 5 halaman Streamlit menggunakan `streamlit.testing.v1.AppTest`
   tanpa satu pun exception.
"""

from __future__ import annotations

import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-roomsense")

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from components.inference import (
    EXPECTED_MAIN_FEATURES,
    load_verified_bundle,
    predict_occupancy,
    validate_environmental_inputs,
)


def test_artifact_and_pipeline_parity(bundle: dict) -> dict:
    raw_dir = PROJECT_ROOT / "02_DATASET" / "raw"
    df_t1 = pd.read_csv(raw_dir / "datatest.txt")
    df_t2 = pd.read_csv(raw_dir / "datatest2.txt")

    # Ambil 50 sampel tersebar merata dari masing-masing file uji
    idx_1 = np.linspace(0, len(df_t1) - 1, 50, dtype=int)
    idx_2 = np.linspace(0, len(df_t2) - 1, 50, dtype=int)
    sample_df = pd.concat([df_t1.iloc[idx_1], df_t2.iloc[idx_2]], ignore_index=True)

    scaler = bundle["scaler"]
    model = bundle["model"]
    threshold = float(bundle["metadata"]["threshold"])

    # Prediksi batch langsung (pipeline referensi)
    X_batch = scaler.transform(sample_df[EXPECTED_MAIN_FEATURES]).astype(np.float32)
    batch_probs = model.predict(X_batch, batch_size=100, verbose=0).reshape(-1)
    batch_preds = (batch_probs >= threshold).astype(int)

    max_abs_diff = 0.0
    mismatched_classes = 0
    for i, row in sample_df.iterrows():
        res = predict_occupancy(
            bundle=bundle,
            temperature=float(row["Temperature"]),
            humidity=float(row["Humidity"]),
            light=float(row["Light"]),
            co2=float(row["CO2"]),
        )
        diff = abs(res.probability_occupied - float(batch_probs[i]))
        max_abs_diff = max(max_abs_diff, diff)
        if res.predicted_class != int(batch_preds[i]):
            mismatched_classes += 1

    if max_abs_diff > 1e-5 or mismatched_classes != 0:
        raise AssertionError(
            f"Ketidakcocokan inferensi terdeteksi! max_abs_diff={max_abs_diff}, mismatched_classes={mismatched_classes}"
        )

    return {
        "samples_tested": int(len(sample_df)),
        "max_probability_abs_diff": round(float(max_abs_diff), 9),
        "class_mismatches": mismatched_classes,
        "passed": True,
    }


def test_input_validation_rules(bundle: dict) -> dict:
    invalid_cases = [
        ("temperature_too_high", {"temperature": 85.0, "humidity": 25.0, "light": 300.0, "co2": 600.0}),
        ("humidity_negative", {"temperature": 21.0, "humidity": -2.0, "light": 300.0, "co2": 600.0}),
        ("humidity_over_100", {"temperature": 21.0, "humidity": 105.0, "light": 300.0, "co2": 600.0}),
        ("light_negative", {"temperature": 21.0, "humidity": 25.0, "light": -10.0, "co2": 600.0}),
        ("co2_below_ambient_limit", {"temperature": 21.0, "humidity": 25.0, "light": 300.0, "co2": 100.0}),
        ("nan_value", {"temperature": float("nan"), "humidity": 25.0, "light": 300.0, "co2": 600.0}),
        ("inf_value", {"temperature": 21.0, "humidity": 25.0, "light": float("inf"), "co2": 600.0}),
        ("bool_rejected", {"temperature": True, "humidity": 25.0, "light": 300.0, "co2": 600.0}),
    ]

    rejected_count = 0
    for case_name, kwargs in invalid_cases:
        try:
            validate_environmental_inputs(**kwargs)
            raise AssertionError(f"Kasus input tidak valid '{case_name}' seharusnya ditolak!")
        except ValueError:
            rejected_count += 1

    # Kasus sah secara fisik tetapi di luar domain data latih UCI -> harus mengeluarkan domain_warnings
    extrap_res = predict_occupancy(
        bundle=bundle,
        temperature=26.5,
        humidity=55.0,
        light=450.0,
        co2=2400.0,
    )
    if len(extrap_res.domain_warnings) != 3:
        raise AssertionError(
            f"Peringatan ekstrapolasi domain tidak sesuai ekspektasi: {extrap_res.domain_warnings}"
        )

    return {
        "invalid_cases_tested": len(invalid_cases),
        "invalid_cases_properly_rejected": rejected_count,
        "domain_warning_triggered_count": len(extrap_res.domain_warnings),
        "passed": True,
    }


def test_streamlit_pages_headless() -> dict:
    # 1. Uji entrypoint utama app.py
    at_main = AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=60)
    at_main.run()
    if len(at_main.exception) > 0:
        raise AssertionError(f"Exception pada app.py: {at_main.exception}")

    # 2. Uji masing-masing dari 5 halaman secara langsung
    page_files = [
        "01_dashboard.py",
        "02_classification.py",
        "03_model_info.py",
        "04_evaluation.py",
        "05_about.py",
    ]
    page_status = {}
    for pf in page_files:
        at_page = AppTest.from_file(str(APP_DIR / "pages" / pf), default_timeout=60)
        at_page.run()
        if len(at_page.exception) > 0:
            raise AssertionError(f"Exception pada halaman {pf}: {at_page.exception}")
        page_status[pf] = "OK (0 exceptions)"

    # 3. Uji interaksi form klasifikasi pada 02_classification.py (kasus Occupied & Not Occupied)
    at_cls = AppTest.from_file(str(APP_DIR / "pages" / "02_classification.py"), default_timeout=60)
    at_cls.run()

    # Skenario A: Ruangan Kantor Aktif -> harus memprediksi Occupied
    at_cls.number_input(key="in_Temperature").set_value(22.10)
    at_cls.number_input(key="in_Humidity").set_value(27.20)
    at_cls.number_input(key="in_Light").set_value(454.00)
    at_cls.number_input(key="in_CO2").set_value(980.00)
    # Klik tombol submit form (indeks tombol terakhir setelah 3 tombol preset)
    at_cls.button[-1].click().run()
    if len(at_cls.exception) > 0:
        raise AssertionError(f"Exception saat submit skenario Occupied: {at_cls.exception}")
    rendered_html_occ = "\n".join(m.value for m in at_cls.markdown)
    if "Occupied" not in rendered_html_occ or "Kelas 1" not in rendered_html_occ:
        raise AssertionError("Output UI tidak menampilkan status 'Occupied (Kelas 1)' pada skenario jam kerja!")

    # Skenario B: Ruangan Kosong Malam Hari -> harus memprediksi Not Occupied
    at_cls.number_input(key="in_Temperature").set_value(20.10)
    at_cls.number_input(key="in_Humidity").set_value(25.40)
    at_cls.number_input(key="in_Light").set_value(0.00)
    at_cls.number_input(key="in_CO2").set_value(445.00)
    at_cls.button[-1].click().run()
    if len(at_cls.exception) > 0:
        raise AssertionError(f"Exception saat submit skenario Not Occupied: {at_cls.exception}")
    rendered_html_empty = "\n".join(m.value for m in at_cls.markdown)
    if "Not Occupied" not in rendered_html_empty or "Kelas 0" not in rendered_html_empty:
        raise AssertionError("Output UI tidak menampilkan status 'Not Occupied (Kelas 0)' pada skenario malam hari!")

    return {
        "entrypoint_app_py": "OK (0 exceptions)",
        "pages_tested": page_status,
        "interactive_classification_scenarios": {
            "office_occupied_case": "PASS (Displayed Occupied / Kelas 1)",
            "night_empty_case": "PASS (Displayed Not Occupied / Kelas 0)",
        },
        "passed": True,
    }


def main() -> None:
    bundle = load_verified_bundle()
    parity_res = test_artifact_and_pipeline_parity(bundle)
    validation_res = test_input_validation_rules(bundle)
    ui_res = test_streamlit_pages_headless()

    report = {
        "tested_at_utc": datetime.now(timezone.utc).isoformat(),
        "overall_status": "PASS",
        "artifact_and_pipeline_parity": parity_res,
        "input_validation_and_domain_checks": validation_res,
        "headless_ui_tests": ui_res,
    }

    out_json = APP_DIR / "test_results.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== PENGUJIAN OTOMATIS APLIKASI ROOMSENSE (CP-07) LULUS 100% ===")
    print(f"- Paritas prediksi vs pipeline ({parity_res['samples_tested']} sampel): max_diff={parity_res['max_probability_abs_diff']}, mismatches={parity_res['class_mismatches']}")
    print(f"- Penolakan input tidak valid: {validation_res['invalid_cases_properly_rejected']}/{validation_res['invalid_cases_tested']} kasus ditolak dengan benar")
    print(f"- Render headless 5 halaman + interaksi form klasifikasi: 0 exception")
    print(f"- Bukti JSON tersimpan di: {out_json}")


if __name__ == "__main__":
    main()
