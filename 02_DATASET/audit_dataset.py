"""
Dataset Audit Script (CP-02) — Project 3 Data Sains (ROOMSENSE)
Memeriksa secara menyeluruh ketiga file mentah UCI Occupancy Detection (ID 357)
di dalam 02_DATASET/raw/ tanpa mengubah file asli sedikit pun.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "02_DATASET" / "raw"
FILES = [
    ("datatraining.txt", "Sumber data Training & Validation"),
    ("datatest.txt", "Test Set 1 (independen, dipertahankan terpisah)"),
    ("datatest2.txt", "Test Set 2 (independen, dipertahankan terpisah)"),
]

EXPECTED_COLUMNS = [
    "date",
    "Temperature",
    "Humidity",
    "Light",
    "CO2",
    "HumidityRatio",
    "Occupancy",
]

NUMERIC_COLUMNS = [
    "Temperature",
    "Humidity",
    "Light",
    "CO2",
    "HumidityRatio",
    "Occupancy",
]


def inspect_raw_text_structure(filepath: Path) -> dict:
    """Memeriksa struktur fisik baris mentah sebelum diparse oleh pandas."""
    with filepath.open("r", encoding="utf-8") as f:
        lines = [line.rstrip("\r\n") for line in f]

    non_empty_lines = [ln for ln in lines if ln.strip() != ""]
    empty_line_count = len(lines) - len(non_empty_lines)
    header_raw = lines[0] if lines else ""
    first_data_raw = lines[1] if len(lines) > 1 else ""

    header_tokens = header_raw.split(",") if header_raw else []
    first_row_tokens = first_data_raw.split(",") if first_data_raw else []

    return {
        "size_bytes": filepath.stat().st_size,
        "total_physical_lines": len(lines),
        "empty_lines": empty_line_count,
        "header_raw": header_raw,
        "header_token_count": len(header_tokens),
        "first_data_raw": first_data_raw,
        "first_data_token_count": len(first_row_tokens),
        "has_implicit_r_rowname_id": len(first_row_tokens) == len(header_tokens) + 1,
    }


def audit_single_file(filename: str, role: str) -> tuple[dict, pd.DataFrame]:
    """Menjalankan audit komprehensif terhadap satu file dataset."""
    filepath = RAW_DIR / filename
    if not filepath.exists():
        raise FileNotFoundError(f"File mentah tidak ditemukan: {filepath}")

    raw_struct = inspect_raw_text_structure(filepath)

    # Baca sebagai string terlebih dahulu untuk cek string kosong & non-numerik
    df_str = pd.read_csv(filepath, dtype=str, keep_default_na=False)
    # Baca secara normal dengan pandas
    df = pd.read_csv(filepath)

    # Simpan indeks bawaan (kolom id implisit dari format R) sebagai kolom eksplisit untuk audit
    df_audit = df.copy()
    df_audit.insert(0, "id_index", df.index)

    # Cek kolom sesuai ekspektasi
    actual_columns = list(df.columns)
    columns_match_expected = actual_columns == EXPECTED_COLUMNS

    # Cek missing values (NaN/NA)
    na_counts = {col: int(df[col].isna().sum()) for col in df.columns}
    na_index_count = int(pd.isna(df.index).sum())

    # Cek string kosong / spasi kosong
    empty_str_counts = {
        col: int((df_str[col].str.strip() == "").sum()) for col in df_str.columns
    }
    empty_index_str_count = int(
        (pd.Series(df_str.index.astype(str)).str.strip() == "").sum()
    )

    # Cek konversi numerik dan nilai non-numerik pada kolom sensor & target
    non_numeric_counts = {}
    for col in NUMERIC_COLUMNS:
        coerced = pd.to_numeric(df_str[col], errors="coerce")
        non_numeric_counts[col] = int(coerced.isna().sum())

    # Cek validitas parsing timestamp
    parsed_dates = pd.to_datetime(df["date"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    invalid_date_count = int(parsed_dates.isna().sum())
    df_audit["parsed_date"] = parsed_dates

    # Cek urutan kronologis dan selisih waktu antar-baris
    is_monotonic_increasing = bool(parsed_dates.is_monotonic_increasing)
    is_strictly_increasing = bool(
        parsed_dates.is_monotonic_increasing and not parsed_dates.duplicated().any()
    )
    time_diffs_sec = parsed_dates.diff().dt.total_seconds().dropna()
    diff_value_counts = (
        time_diffs_sec.round().astype(int).value_counts().head(10).to_dict()
    )
    diff_summary = {str(k): int(v) for k, v in diff_value_counts.items()}
    negative_time_jumps = int((time_diffs_sec < 0).sum())
    max_gap_seconds = float(time_diffs_sec.max()) if len(time_diffs_sec) > 0 else 0.0
    min_gap_seconds = float(time_diffs_sec.min()) if len(time_diffs_sec) > 0 else 0.0

    # Cek duplikasi
    dup_full_with_id = int(df_audit.drop(columns=["parsed_date"]).duplicated().sum())
    dup_full_without_id = int(df.duplicated().sum())  # termasuk date + semua fitur + target
    dup_timestamp = int(df["date"].duplicated().sum())
    dup_parsed_timestamp = int(parsed_dates.duplicated().sum())
    dup_id_index = int(pd.Series(df.index).duplicated().sum())
    dup_sensor_and_target_only = int(df[NUMERIC_COLUMNS].duplicated().sum())

    # Cek nilai unik target Occupancy
    unique_targets = sorted(df["Occupancy"].unique().tolist())
    valid_binary_target = unique_targets in ([0, 1], [0], [1])
    class_counts = df["Occupancy"].value_counts().sort_index().to_dict()
    total_rows = len(df)
    class_distribution = {
        str(int(k)): {
            "count": int(v),
            "percentage": round(float(v) / total_rows * 100.0, 4),
        }
        for k, v in class_counts.items()
    }

    # Statistik rentang nilai kolom numerik
    numeric_stats = {}
    for col in NUMERIC_COLUMNS:
        series = df[col]
        numeric_stats[col] = {
            "dtype": str(series.dtype),
            "min": float(series.min()),
            "q25": float(series.quantile(0.25)),
            "median": float(series.median()),
            "mean": float(series.mean()),
            "std": float(series.std()),
            "q75": float(series.quantile(0.75)),
            "max": float(series.max()),
        }

    # Cek indeks / id
    id_series = pd.Series(df.index)
    id_info = {
        "dtype": str(id_series.dtype),
        "first_id": str(id_series.iloc[0]),
        "last_id": str(id_series.iloc[-1]),
        "min_id": int(id_series.min()) if pd.api.types.is_numeric_dtype(id_series) else str(id_series.min()),
        "max_id": int(id_series.max()) if pd.api.types.is_numeric_dtype(id_series) else str(id_series.max()),
        "is_contiguous_from_first": bool(
            pd.api.types.is_integer_dtype(id_series)
            and (id_series.to_numpy() == np.arange(id_series.iloc[0], id_series.iloc[0] + len(id_series))).all()
        ),
    }

    report = {
        "filename": filename,
        "role": role,
        "raw_structure": raw_struct,
        "row_count": total_rows,
        "explicit_column_count": len(actual_columns),
        "explicit_columns": actual_columns,
        "columns_match_expected": columns_match_expected,
        "dtypes": {col: str(df[col].dtype) for col in df.columns},
        "id_index_info": id_info,
        "missing_values_na": na_counts,
        "missing_index_na": na_index_count,
        "empty_string_counts": empty_str_counts,
        "empty_index_string_count": empty_index_str_count,
        "non_numeric_counts": non_numeric_counts,
        "date_audit": {
            "invalid_date_count": invalid_date_count,
            "start_date": str(parsed_dates.min()),
            "end_date": str(parsed_dates.max()),
            "duration": str(parsed_dates.max() - parsed_dates.min()),
            "is_monotonic_increasing": is_monotonic_increasing,
            "is_strictly_increasing": is_strictly_increasing,
            "negative_time_jumps": negative_time_jumps,
            "min_gap_seconds": min_gap_seconds,
            "max_gap_seconds": max_gap_seconds,
            "top_interval_seconds_counts": diff_summary,
        },
        "duplicates": {
            "full_row_including_id": dup_full_with_id,
            "full_row_date_features_target": dup_full_without_id,
            "raw_date_string_duplicates": dup_timestamp,
            "parsed_timestamp_duplicates": dup_parsed_timestamp,
            "id_index_duplicates": dup_id_index,
            "identical_sensor_and_target_rows_diff_time": dup_sensor_and_target_only,
        },
        "target_audit": {
            "unique_values": [int(x) for x in unique_targets],
            "is_valid_binary_0_1": valid_binary_target,
            "distribution": class_distribution,
        },
        "numeric_summary": numeric_stats,
    }

    if not valid_binary_target:
        raise ValueError(
            f"Target Occupancy pada {filename} memuat nilai di luar {{0, 1}}: {unique_targets}"
        )

    return report, df_audit


def check_cross_file_relations(dfs: dict[str, pd.DataFrame]) -> dict:
    """Memeriksa overlap waktu dan baris antar-file dataset."""
    names = list(dfs.keys())
    overlaps = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            f1, f2 = names[i], names[j]
            d1, d2 = dfs[f1], dfs[f2]

            ts1 = set(d1["parsed_date"])
            ts2 = set(d2["parsed_date"])
            shared_timestamps = len(ts1.intersection(ts2))

            # Cek overlap rentang interval waktu [min, max]
            range_overlap = max(d1["parsed_date"].min(), d2["parsed_date"].min()) <= min(
                d1["parsed_date"].max(), d2["parsed_date"].max()
            )

            overlaps[f"{f1}__vs__{f2}"] = {
                "range_interval_overlap": bool(range_overlap),
                "exact_shared_timestamps": int(shared_timestamps),
            }

    # Pratinjau informasi distribusi kelas jika datatraining dibagi kronologis 80/20
    train_df = dfs["datatraining.txt"].sort_values("parsed_date", kind="mergesort")
    split_idx = int(len(train_df) * 0.8)
    tr_part = train_df.iloc[:split_idx]
    val_part = train_df.iloc[split_idx:]

    def dist_helper(sub: pd.DataFrame) -> dict:
        vc = sub["Occupancy"].value_counts().sort_index().to_dict()
        n = len(sub)
        return {
            "rows": n,
            "start_date": str(sub["parsed_date"].min()),
            "end_date": str(sub["parsed_date"].max()),
            "class_0_count": int(vc.get(0, 0)),
            "class_0_pct": round(vc.get(0, 0) / n * 100.0, 4),
            "class_1_count": int(vc.get(1, 0)),
            "class_1_pct": round(vc.get(1, 0) / n * 100.0, 4),
        }

    chronological_preview = {
        "train_80pct_early": dist_helper(tr_part),
        "val_20pct_late": dist_helper(val_part),
    }

    return {
        "pairwise_temporal_overlap": overlaps,
        "chronological_80_20_preview_on_datatraining": chronological_preview,
    }


def main() -> None:
    file_reports = []
    loaded_dfs = {}

    for fname, role in FILES:
        rep, df_audit = audit_single_file(fname, role)
        file_reports.append(rep)
        loaded_dfs[fname] = df_audit

    total_rows_all = sum(r["row_count"] for r in file_reports)
    total_class_0 = sum(
        r["target_audit"]["distribution"].get("0", {}).get("count", 0)
        for r in file_reports
    )
    total_class_1 = sum(
        r["target_audit"]["distribution"].get("1", {}).get("count", 0)
        for r in file_reports
    )

    cross_check = check_cross_file_relations(loaded_dfs)

    summary = {
        "uci_reported_observations": 20560,
        "actual_total_observations": total_rows_all,
        "matches_uci_observation_count": total_rows_all == 20560,
        "aggregate_target_distribution": {
            "0": {
                "count": total_class_0,
                "percentage": round(total_class_0 / total_rows_all * 100.0, 4),
            },
            "1": {
                "count": total_class_1,
                "percentage": round(total_class_1 / total_rows_all * 100.0, 4),
            },
        },
        "files": file_reports,
        "cross_file_checks": cross_check,
    }

    out_json = PROJECT_ROOT / "02_DATASET" / "processed" / "dataset_audit_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== RINGKASAN AUDIT DATASET (CP-02) ===")
    print(f"Total baris seluruh 3 file : {total_rows_all} (UCI metadata: 20560)")
    for r in file_reports:
        d0 = r["target_audit"]["distribution"]["0"]
        d1 = r["target_audit"]["distribution"]["1"]
        na_total = sum(r["missing_values_na"].values())
        empty_total = sum(r["empty_string_counts"].values())
        print(
            f"- {r['filename']}: {r['row_count']} baris | "
            f"Periode: {r['date_audit']['start_date']} s.d. {r['date_audit']['end_date']} | "
            f"Missing(NA): {na_total}, EmptyStr: {empty_total} | "
            f"DupBaris: {r['duplicates']['full_row_date_features_target']}, "
            f"DupTimestamp: {r['duplicates']['parsed_timestamp_duplicates']} | "
            f"Kelas 0: {d0['count']} ({d0['percentage']}%), "
            f"Kelas 1: {d1['count']} ({d1['percentage']}%)"
        )
    print(f"Output JSON tersimpan di: {out_json}")


if __name__ == "__main__":
    main()
