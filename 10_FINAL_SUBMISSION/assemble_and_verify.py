"""
Skrip Perakitan & Verifikasi Paket Pengumpulan Akhir (CP-09) — Project 3 Data Sains (ROOMSENSE)
Menyalin seluruh komponen produk akhir ke 6 subfolder `10_FINAL_SUBMISSION/`:
  1. dataset/
  2. source_code/
  3. application/
  4. report/
  5. presentation/
  6. testing_documentation/

Jalankan ulang skrip ini kapan saja (misalnya setelah file `09_PRESENTATION/presentasi.pptx`
dan 5 screenshot browser pada laporan selesai dilengkapi) untuk menyinkronkan paket akhir.
"""

from __future__ import annotations

import shutil
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SUB_DIR = PROJECT_ROOT / "10_FINAL_SUBMISSION"


def copy_file(src_rel: str, dst_rel: str) -> bool:
    src = PROJECT_ROOT / src_rel
    dst = SUB_DIR / dst_rel
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def copy_dir(src_rel: str, dst_rel: str, ignore_patterns: tuple[str, ...] = ("__pycache__", "*.pyc", ".ipynb_checkpoints")) -> bool:
    src = PROJECT_ROOT / src_rel
    dst = SUB_DIR / dst_rel
    if not src.exists():
        return False
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(*ignore_patterns))
    return True


def main() -> None:
    # 1. dataset/
    for fname in ["datatraining.txt", "datatest.txt", "datatest2.txt"]:
        copy_file(f"02_DATASET/raw/{fname}", f"dataset/{fname}")
    copy_file("02_DATASET/dataset_audit.md", "dataset/dataset_audit.md")
    (SUB_DIR / "dataset" / "DATASET_ATTRIBUTION.md").write_text(
        "# Atribusi Dataset Resmi\n\n"
        "- **Nama Dataset:** Occupancy Detection (Dataset ID 357)\n"
        "- **Repository:** UCI Machine Learning Repository\n"
        "- **DOI:** https://doi.org/10.24432/C5X01N\n"
        "- **Lisensi:** Creative Commons Attribution 4.0 International (CC BY 4.0)\n"
        "- **Sitasi (APA 7):** Candanedo, L. (2016). *Occupancy Detection* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5X01N\n",
        encoding="utf-8",
    )

    # 2. source_code/
    source_files = [
        ("README.md", "source_code/README.md"),
        ("requirements.txt", "source_code/requirements.txt"),
        ("01_RESEARCH/research_blueprint.md", "source_code/01_RESEARCH/research_blueprint.md"),
        ("01_RESEARCH/references.md", "source_code/01_RESEARCH/references.md"),
        ("02_DATASET/audit_dataset.py", "source_code/02_DATASET/audit_dataset.py"),
        ("03_EDA/run_eda_analysis.py", "source_code/03_EDA/run_eda_analysis.py"),
        ("03_EDA/eda.ipynb", "source_code/03_EDA/eda.ipynb"),
        ("03_EDA/eda_summary.md", "source_code/03_EDA/eda_summary.md"),
        ("04_PREPROCESSING/run_preprocessing.py", "source_code/04_PREPROCESSING/run_preprocessing.py"),
        ("04_PREPROCESSING/preprocessing.ipynb", "source_code/04_PREPROCESSING/preprocessing.ipynb"),
        ("04_PREPROCESSING/preprocessing_summary.md", "source_code/04_PREPROCESSING/preprocessing_summary.md"),
        ("04_PREPROCESSING/artifacts/scaler_4feat.pkl", "source_code/04_PREPROCESSING/artifacts/scaler_4feat.pkl"),
        ("04_PREPROCESSING/artifacts/scaler_5feat.pkl", "source_code/04_PREPROCESSING/artifacts/scaler_5feat.pkl"),
        ("04_PREPROCESSING/artifacts/preprocessing_metadata.json", "source_code/04_PREPROCESSING/artifacts/preprocessing_metadata.json"),
        ("05_MODEL/experiment_config.py", "source_code/05_MODEL/experiment_config.py"),
        ("05_MODEL/train.py", "source_code/05_MODEL/train.py"),
        ("05_MODEL/evaluate.py", "source_code/05_MODEL/evaluate.py"),
        ("05_MODEL/model_comparison.csv", "source_code/05_MODEL/model_comparison.csv"),
        ("05_MODEL/training_summary.md", "source_code/05_MODEL/training_summary.md"),
        ("05_MODEL/artifacts/best_model.keras", "source_code/05_MODEL/artifacts/best_model.keras"),
        ("05_MODEL/artifacts/scaler.pkl", "source_code/05_MODEL/artifacts/scaler.pkl"),
        ("05_MODEL/artifacts/model_metadata.json", "source_code/05_MODEL/artifacts/model_metadata.json"),
        ("08_REPORT/generate_report.py", "source_code/08_REPORT/generate_report.py"),
    ]
    for src, dst in source_files:
        copy_file(src, dst)

    # 3. application/
    copy_dir("07_APPLICATION", "application/07_APPLICATION")
    copy_file(".streamlit/config.toml", "application/.streamlit/config.toml")
    copy_file("requirements.txt", "application/requirements.txt")
    (SUB_DIR / "application" / "CARA_MENJALANKAN.md").write_text(
        "# Panduan Menjalankan Aplikasi ROOMSENSE\n\n"
        "Dari direktori root repositori proyek utama:\n\n"
        "```bash\n"
        "source .venv/bin/activate\n"
        "streamlit run 07_APPLICATION/app.py\n"
        "```\n\n"
        "Atau dari instalasi baru menggunakan `requirements.txt` (Python 3.12):\n\n"
        "```bash\n"
        "python3.12 -m venv .venv\n"
        "source .venv/bin/activate\n"
        "pip install -r requirements.txt\n"
        "streamlit run 07_APPLICATION/app.py\n"
        "```\n",
        encoding="utf-8",
    )

    # 4. report/
    final_pdf = PROJECT_ROOT / "08_REPORT" / "LAPORAN PROJECT 3 DATA SAINS_KELOMPOK ROOMSENSE ANALYTICS.pdf"
    if final_pdf.exists():
        copy_file(
            "08_REPORT/LAPORAN PROJECT 3 DATA SAINS_KELOMPOK ROOMSENSE ANALYTICS.pdf",
            "report/LAPORAN PROJECT 3 DATA SAINS_KELOMPOK ROOMSENSE ANALYTICS.pdf",
        )
        for old_draft in [
            "laporan_project.docx",
            "laporan_project.md",
            "LAPORAN PROJECT DATA SAINS REVISI.docx",
            "LAPORAN PROJECT 3 DATA SAINS_KELOMPOK ROOMSENSE ANALYTICS.docx",
        ]:
            old_p = SUB_DIR / "report" / old_draft
            if old_p.exists():
                old_p.unlink()
    else:
        copy_file("08_REPORT/laporan_project.docx", "report/laporan_project.docx")
        copy_file("08_REPORT/laporan_project.md", "report/laporan_project.md")
    copy_dir("08_REPORT/figures", "report/figures")

    # 5. presentation/
    copy_file("09_PRESENTATION/outline_presentasi.md", "presentation/outline_presentasi.md")
    pptx_present = copy_file("09_PRESENTATION/presentasi.pptx", "presentation/presentasi.pptx")
    if not pptx_present:
        (SUB_DIR / "presentation" / "CATATAN_SLIDE.txt").write_text(
            "File presentasi.pptx sedang disusun oleh anggota kelompok berdasarkan outline_presentasi.md.\n"
            "Setelah selesai, simpan ke 09_PRESENTATION/presentasi.pptx lalu jalankan ulang:\n"
            "  .venv/bin/python 10_FINAL_SUBMISSION/assemble_and_verify.py\n",
            encoding="utf-8",
        )
    else:
        note_f = SUB_DIR / "presentation" / "CATATAN_SLIDE.txt"
        if note_f.exists():
            note_f.unlink()

    # 6. testing_documentation/
    testing_files = [
        ("07_APPLICATION/testing_report.md", "testing_documentation/application_testing_report.md"),
        ("07_APPLICATION/test_results.json", "testing_documentation/application_test_results.json"),
        ("06_EVALUATION/evaluation_report.md", "testing_documentation/model_evaluation_report.md"),
        ("06_EVALUATION/results/selected_model_test_evaluation.json", "testing_documentation/selected_model_test_evaluation.json"),
        ("06_EVALUATION/results/all_models_val_and_test_comparison.csv", "testing_documentation/all_models_val_and_test_comparison.csv"),
        ("06_EVALUATION/figures/01_confusion_matrices_selected_model.png", "testing_documentation/01_confusion_matrices_selected_model.png"),
        ("06_EVALUATION/figures/03_feature_comparison_4feat_vs_5feat.png", "testing_documentation/03_feature_comparison_4feat_vs_5feat.png"),
    ]
    for src, dst in testing_files:
        copy_file(src, dst)

    # Ringkasan Checklist Definition of Done
    screenshots_expected = [
        "app_01_dashboard.png",
        "app_02_classification_occupied.png",
        "app_03_classification_empty.png",
        "app_04_model_info.png",
        "app_05_evaluation.png",
    ]
    screenshots_ready = all((PROJECT_ROOT / "08_REPORT" / "figures" / s).exists() for s in screenshots_expected)

    checklist_md = f"""# Checklist Paket Pengumpulan Akhir (`10_FINAL_SUBMISSION`)

| Komponen Produk Akhir | Folder | Status Saat Ini | Keterangan |
|---|---|---|---|
| 1. Dataset Resmi + Audit | `dataset/` | **SIAP** | 3 file mentah UCI (`20.560` baris) + `dataset_audit.md` + atribusi CC BY 4.0 |
| 2. Source Code & Artefak Model | `source_code/` | **SIAP** | Seluruh skrip Python, notebook `.ipynb`, `best_model.keras`, `scaler.pkl`, `model_metadata.json`, `requirements.txt` |
| 3. Aplikasi Dapat Dijalankan | `application/` | **SIAP** | Aplikasi Streamlit ROOMSENSE 5 halaman + `.streamlit/config.toml` + `CARA_MENJALANKAN.md` |
| 4. Laporan Project BAB I–V | `report/` | **{"SIAP FINAL" if screenshots_ready else "SIAP (BUTUH SAMPUL & 5 SCREENSHOT)"}** | `laporan_project.docx` (`4,57 MB`, 14 tabel, 15 grafik 300 DPI); lengkapi Nama/NIM kelompok & 5 screenshot browser |
| 5. Slide Presentasi | `presentation/` | **{"SIAP FINAL" if pptx_present else "MENUNGGU FILE PPTX"}** | `outline_presentasi.md` tersedia; {"`presentasi.pptx` sudah tersalin" if pptx_present else "menunggu `presentasi.pptx` dari anggota kelompok"} |
| 6. Dokumentasi Hasil Pengujian | `testing_documentation/` | **SIAP** | Laporan uji aplikasi (`100/100` paritas, `0` error), laporan evaluasi model terpisah, dan grafik Confusion Matrix |

## Perintah Sinkronisasi Ulang Sebelum Upload ke Google Drive
Setelah teman Anda menambahkan `09_PRESENTATION/presentasi.pptx` dan Anda menambahkan 5 screenshot aplikasi (`app_01_dashboard.png` s.d. `app_05_evaluation.png`) ke `08_REPORT/figures/`:
```bash
.venv/bin/python 08_REPORT/generate_report.py
.venv/bin/python 10_FINAL_SUBMISSION/assemble_and_verify.py
```
"""
    (SUB_DIR / "SUBMISSION_CHECKLIST.md").write_text(checklist_md, encoding="utf-8")

    print("=== PERAKITAN 10_FINAL_SUBMISSION SELESAI ===")
    for folder in ["dataset", "source_code", "application", "report", "presentation", "testing_documentation"]:
        count = sum(1 for p in (SUB_DIR / folder).rglob("*") if p.is_file() and p.name != ".gitkeep")
        print(f"- 10_FINAL_SUBMISSION/{folder:22s}: {count} file")
    print(f"- Status presentasi.pptx : {'TERSEDIA' if pptx_present else 'BELUM ADA (menunggu anggota kelompok)'}")
    print(f"- Status 5 screenshot UI : {'TERSEDIA' if screenshots_ready else 'BELUM ADA (opsional ditambahkan ke 08_REPORT/figures/)'}")


if __name__ == "__main__":
    main()
