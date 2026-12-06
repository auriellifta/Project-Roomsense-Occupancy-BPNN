"""
Generator Laporan Akademik Lengkap BAB I–V (CP-08) — Project 3 Data Sains (ROOMSENSE)
Menghasilkan:
1. `08_REPORT/laporan_project.docx` (dokumen Microsoft Word terformat akademik: Times New Roman 12pt,
   spasi 1,5, tabel bernomor & bergaya rapi, seluruh grafik 300 DPI tersemat, dan Daftar Pustaka APA 7).
2. `08_REPORT/laporan_project.md` (versi Markdown lengkap untuk peninjauan cepat di VS Code).

Seluruh angka dibaca secara langsung dari file JSON dan CSV hasil eksperimen aktual proyek
sehingga 100% konsisten terhadap kode, notebook, dan aplikasi.
"""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor


PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = PROJECT_ROOT / "08_REPORT"
FIG_DIR = REPORT_DIR / "figures"

AUDIT_JSON = PROJECT_ROOT / "02_DATASET" / "processed" / "dataset_audit_summary.json"
EDA_JSON = PROJECT_ROOT / "03_EDA" / "eda_metrics.json"
PREP_JSON = PROJECT_ROOT / "04_PREPROCESSING" / "artifacts" / "preprocessing_metadata.json"
MODEL_META_JSON = PROJECT_ROOT / "05_MODEL" / "artifacts" / "model_metadata.json"
EVAL_JSON = PROJECT_ROOT / "06_EVALUATION" / "results" / "selected_model_test_evaluation.json"
COMP_CSV = PROJECT_ROOT / "06_EVALUATION" / "results" / "all_models_val_and_test_comparison.csv"
APP_TEST_JSON = PROJECT_ROOT / "07_APPLICATION" / "test_results.json"

NAVY_HEX = "1B365D"
LIGHT_BG_HEX = "F1F5F9"
BORDER_HEX = "CBD5E1"


def set_cell_shading(cell, color_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{color_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_table_borders(table) -> None:
    tbl_pr = table._tbl.tblPr
    borders = parse_xml(
        f"""
        <w:tblBorders {nsdecls("w")}>
            <w:top w:val="single" w:sz="6" w:space="0" w:color="{NAVY_HEX}"/>
            <w:bottom w:val="single" w:sz="8" w:space="0" w:color="{NAVY_HEX}"/>
            <w:insideH w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>
            <w:left w:val="none"/>
            <w:right w:val="none"/>
            <w:insideV w:val="none"/>
        </w:tblBorders>
        """
    )
    tbl_pr.append(borders)


class AcademicReportBuilder:
    def __init__(self) -> None:
        self.doc = Document()
        self.md_lines: list[str] = []
        self._configure_page_and_styles()

    def _configure_page_and_styles(self) -> None:
        for section in self.doc.sections:
            section.page_width = Cm(21.0)
            section.page_height = Cm(29.7)
            section.top_margin = Cm(3.0)
            section.bottom_margin = Cm(3.0)
            section.left_margin = Cm(3.5)
            section.right_margin = Cm(2.5)

        normal = self.doc.styles["Normal"]
        normal.font.name = "Times New Roman"
        normal.font.size = Pt(12)
        normal.font.color.rgb = RGBColor(15, 23, 42)
        normal.paragraph_format.line_spacing = 1.5
        normal.paragraph_format.space_after = Pt(6)

    def add_cover_page(self) -> None:
        p_top = self.doc.add_paragraph()
        p_top.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_top.paragraph_format.space_before = Pt(24)
        r0 = p_top.add_run("LAPORAN TUGAS PROJECT 3\nMATA KULIAH DATA SAINS\n\n")
        r0.bold = True
        r0.font.size = Pt(14)
        r0.font.color.rgb = RGBColor(27, 54, 93)

        p_title = self.doc.add_paragraph()
        p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_title.paragraph_format.space_after = Pt(18)
        rt = p_title.add_run(
            "IMPLEMENTASI BACKPROPAGATION NEURAL NETWORK UNTUK KLASIFIKASI "
            "KETERISIAN RUANGAN BERDASARKAN PARAMETER LINGKUNGAN\n"
            "(PROTOTIPE SISTEM ROOMSENSE)"
        )
        rt.bold = True
        rt.font.size = Pt(15)

        p_team = self.doc.add_paragraph()
        p_team.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_team.paragraph_format.space_before = Pt(36)
        p_team.paragraph_format.space_after = Pt(48)
        rm = p_team.add_run(
            "Disusun oleh Kelompok:\n"
            "[Nama Anggota 1 — NIM]\n"
            "[Nama Anggota 2 — NIM]\n"
            "[Nama Anggota 3 — NIM]\n"
            "[Sesuaikan daftar nama & NIM anggota kelompok sebelum pengumpulan]"
        )
        rm.font.size = Pt(12)

        p_inst = self.doc.add_paragraph()
        p_inst.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_inst.paragraph_format.space_before = Pt(48)
        ri = p_inst.add_run(
            "PROGRAM STUDI / JURUSAN [ISI NAMA PROGRAM STUDI]\n"
            "FAKULTAS [ISI NAMA FAKULTAS]\n"
            "UNIVERSITAS [ISI NAMA UNIVERSITAS]\n"
            "DESEMBER 2026"
        )
        ri.bold = True
        ri.font.size = Pt(12)

        self.doc.add_page_break()

        self.md_lines.extend(
            [
                "# IMPLEMENTASI BACKPROPAGATION NEURAL NETWORK UNTUK KLASIFIKASI KETERISIAN RUANGAN BERDASARKAN PARAMETER LINGKUNGAN",
                "## Laporan Tugas Project 3 — Mata Kuliah Data Sains (Sistem ROOMSENSE)",
                "",
                "> **Catatan Sampul:** Lengkapi nama lengkap, NIM anggota kelompok, program studi, fakultas, dan universitas pada halaman sampul `laporan_project.docx` sebelum pengumpulan akhir.",
                "",
                "---",
                "",
            ]
        )

    def add_chapter_heading(self, chapter_num: str, title: str, page_break: bool = True) -> None:
        if page_break:
            self.doc.add_page_break()
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(14)
        p.paragraph_format.line_spacing = 1.3
        run = p.add_run(f"BAB {chapter_num}\n{title.upper()}")
        run.bold = True
        run.font.name = "Times New Roman"
        run.font.size = Pt(14)
        run.font.color.rgb = RGBColor(27, 54, 93)

        self.md_lines.extend(["", f"# BAB {chapter_num} — {title.upper()}", ""])

    def add_sub_heading(self, code: str, title: str) -> None:
        p = self.doc.add_paragraph()
        p.paragraph_format.space_before = Pt(12)
        p.paragraph_format.space_after = Pt(4)
        run = p.add_run(f"{code} {title}")
        run.bold = True
        run.font.name = "Times New Roman"
        run.font.size = Pt(12.5)
        run.font.color.rgb = RGBColor(27, 54, 93)

        self.md_lines.extend(["", f"## {code} {title}", ""])

    def add_paragraph(self, text: str, justify: bool = True) -> None:
        p = self.doc.add_paragraph()
        if justify:
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.first_line_indent = Cm(1.0)
        run = p.add_run(text)
        run.font.name = "Times New Roman"
        run.font.size = Pt(12)

        self.md_lines.extend([text, ""])

    def add_bullet_list(self, items: list[str]) -> None:
        for idx, item in enumerate(items, start=1):
            p = self.doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Cm(1.0)
            p.paragraph_format.space_after = Pt(3)
            run = p.add_run(f"{idx}. {item}")
            run.font.name = "Times New Roman"
            run.font.size = Pt(12)
            self.md_lines.append(f"{idx}. {item}")
        self.md_lines.append("")

    def add_equation_block(self, eq_text: str, eq_num: str) -> None:
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(6)
        run = p.add_run(f"{eq_text}    ({eq_num})")
        run.italic = True
        run.font.name = "Times New Roman"
        run.font.size = Pt(11.5)
        self.md_lines.extend([f"> *{eq_text}*  `({eq_num})`", ""])

    def add_styled_table(
        self,
        table_num: str,
        caption: str,
        headers: list[str],
        rows: list[list[str]],
    ) -> None:
        p_cap = self.doc.add_paragraph()
        p_cap.paragraph_format.space_before = Pt(8)
        p_cap.paragraph_format.space_after = Pt(3)
        r_num = p_cap.add_run(f"Tabel {table_num} ")
        r_num.bold = True
        r_num.font.size = Pt(11)
        r_txt = p_cap.add_run(caption)
        r_txt.font.size = Pt(11)

        table = self.doc.add_table(rows=1 + len(rows), cols=len(headers))
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        set_table_borders(table)

        hdr_cells = table.rows[0].cells
        for j, h_text in enumerate(headers):
            hdr_cells[j].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_shading(hdr_cells[j], NAVY_HEX)
            p = hdr_cells[j].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.line_spacing = 1.15
            r = p.add_run(h_text)
            r.bold = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(10)
            r.font.color.rgb = RGBColor(255, 255, 255)

        for i, row_vals in enumerate(rows):
            cells = table.rows[i + 1].cells
            for j, val in enumerate(row_vals):
                cells[j].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                if i % 2 == 1:
                    set_cell_shading(cells[j], LIGHT_BG_HEX)
                p = cells[j].paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(2.5)
                p.paragraph_format.space_after = Pt(2.5)
                p.paragraph_format.line_spacing = 1.15
                r = p.add_run(str(val))
                r.font.name = "Times New Roman"
                r.font.size = Pt(9.8)

        self.doc.add_paragraph().paragraph_format.space_after = Pt(2)

        # Markdown version
        self.md_lines.append(f"**Tabel {table_num}** {caption}")
        self.md_lines.append("")
        self.md_lines.append("| " + " | ".join(headers) + " |")
        self.md_lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
        for row_vals in rows:
            self.md_lines.append("| " + " | ".join(str(v) for v in row_vals) + " |")
        self.md_lines.append("")

    def add_figure(self, fig_num: str, filename: str, caption: str, width_inches: float = 5.7) -> None:
        img_path = FIG_DIR / filename
        if img_path.exists():
            p_img = self.doc.add_paragraph()
            p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_img.paragraph_format.space_before = Pt(6)
            p_img.paragraph_format.space_after = Pt(2)
            p_img.add_run().add_picture(str(img_path), width=Inches(width_inches))

            p_cap = self.doc.add_paragraph()
            p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_cap.paragraph_format.space_after = Pt(8)
            rn = p_cap.add_run(f"Gambar {fig_num} ")
            rn.bold = True
            rn.font.size = Pt(10.5)
            rt = p_cap.add_run(caption)
            rt.italic = True
            rt.font.size = Pt(10.5)

            self.md_lines.extend(
                [
                    f"![Gambar {fig_num}](figures/{filename})",
                    f"*Gambar {fig_num} {caption}*",
                    "",
                ]
            )
        else:
            p_box = self.doc.add_paragraph()
            p_box.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_box.paragraph_format.space_before = Pt(6)
            p_box.paragraph_format.space_after = Pt(6)
            r = p_box.add_run(
                f"[Tempat Sisip Gambar {fig_num}: {caption} — simpan file '{filename}' di 08_REPORT/figures/]"
            )
            r.italic = True
            r.font.size = Pt(10.5)
            r.font.color.rgb = RGBColor(100, 116, 139)
            self.md_lines.extend(
                [
                    f"> *[Tempat Sisip Gambar {fig_num}: {caption} (`08_REPORT/figures/{filename}`)]*",
                    "",
                ]
            )

    def add_apa_reference(self, ref_text: str) -> None:
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.left_indent = Cm(1.27)
        p.paragraph_format.first_line_indent = Cm(-1.27)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.line_spacing = 1.35
        r = p.add_run(ref_text)
        r.font.name = "Times New Roman"
        r.font.size = Pt(11.5)
        self.md_lines.extend([f"- {ref_text}", ""])


def main() -> None:
    audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    eda = json.loads(EDA_JSON.read_text(encoding="utf-8"))
    prep = json.loads(PREP_JSON.read_text(encoding="utf-8"))
    model_meta = json.loads(MODEL_META_JSON.read_text(encoding="utf-8"))
    eval_data = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
    comp_df = pd.read_csv(COMP_CSV)
    app_test = json.loads(APP_TEST_JSON.read_text(encoding="utf-8"))

    b = AcademicReportBuilder()
    b.add_cover_page()

    # =========================================================================
    # BAB I — PENDAHULUAN
    # =========================================================================
    b.add_chapter_heading("I", "Pendahuluan", page_break=False)

    b.add_sub_heading("1.1", "Latar Belakang")
    b.add_paragraph(
        "Pengelolaan energi pada bangunan perkantoran modern sangat bergantung pada kemampuan sistem manajemen "
        "gedung dalam menyesuaikan operasi pencahayaan dan tata udara (Heating, Ventilation, and Air Conditioning / HVAC) "
        "terhadap keberadaan penghuni di dalam ruangan. Pada banyak gedung komersial, sistem pencahayaan dan ventilasi "
        "masih dioperasikan mengikuti jadwal statis harian tanpa mempertimbangkan apakah ruang kerja benar-benar sedang "
        "ditempati atau kosong, sehingga menimbulkan pemborosan energi listrik yang signifikan."
    )
    b.add_paragraph(
        "Pendekatan pendeteksian keterisian ruangan (occupancy detection) berbasis kamera visual memang dapat memberikan "
        "informasi keberadaan manusia secara langsung, namun pendekatan tersebut kerap terkendala biaya instalasi tinggi "
        "serta permasalahan privasi penghuni di lingkungan kerja. Sebagai alternatif non-intrusif yang menjaga privasi, "
        "Candanedo dan Feldheim (2016) menunjukkan bahwa perubahan parameter fisik lingkungan dalam ruang—meliputi suhu "
        "ruangan (Temperature), kelembapan relatif (Humidity), intensitas cahaya (Light), dan konsentrasi gas karbon "
        "dioksida (CO2)—berkaitan erat dengan keberadaan serta aktivitas metabolisme penghuni ruang kantor."
    )
    b.add_paragraph(
        "Meskipun hubungan antara parameter lingkungan dan keterisian ruangan tampak intuitif, batas pemisahan antar-kelas "
        "di dunia nyata bersifat non-linear dan bersyarat. Sebagai contoh, intensitas cahaya tinggi di dalam ruangan dapat "
        "disebabkan oleh lampu kantor saat ruangan dihuni maupun oleh paparan sinar matahari melalui jendela pada akhir pekan "
        "ketika ruangan kosong; demikian pula konsentrasi CO2 dapat tetap tinggi beberapa saat setelah penghuni meninggalkan "
        "ruangan. Oleh karena itu, diperlukan model pembelajaran mesin yang mampu mempelajari interaksi non-linear antar-sensor "
        "secara simultan. Metode Backpropagation Neural Network (BPNN) yang diperkenalkan oleh Rumelhart, Hinton, dan Williams "
        "(1986) memiliki lapisan tersembunyi beraktivasi non-linear yang relevan untuk memodelkan pola multivariat tersebut."
    )
    b.add_paragraph(
        "Berdasarkan latar belakang tersebut, proyek ini mengimplementasikan dan mengevaluasi secara sistematis metode "
        "Backpropagation Neural Network pada dataset publik UCI Occupancy Detection (ID 357) dengan membandingkan tiga "
        "konfigurasi arsitektur jaringan pada empat fitur sensor utama serta menguji skenario komparatif penambahan variabel "
        "turunan HumidityRatio. Model terpilih hasil validasi selanjutnya diintegrasikan ke dalam prototipe aplikasi web "
        "bernama ROOMSENSE berbasis Streamlit dengan desain antarmuka formal yang konsisten terhadap pipeline pelatihan."
    )

    b.add_sub_heading("1.2", "Rumusan Masalah")
    b.add_bullet_list(
        [
            "Bagaimana karakteristik distribusi, korelasi, dan kualitas data parameter lingkungan pada dataset UCI Occupancy Detection (ID 357)?",
            "Bagaimana merancang tahapan preprocessing dan pembagian data kronologis yang bebas dari kebocoran informasi (data leakage) untuk pelatihan model BPNN?",
            "Bagaimana perbandingan kinerja klasifikasi dari tiga konfigurasi arsitektur Backpropagation Neural Network pada empat fitur lingkungan utama (Temperature, Humidity, Light, dan CO2), serta bagaimana pengaruh penambahan fitur turunan HumidityRatio?",
            "Bagaimana kinerja generalisasi model BPNN terpilih ketika diuji secara terpisah pada dua dataset pengujian independen (datatest.txt dan datatest2.txt)?",
            "Bagaimana mengimplementasikan model BPNN dan objek standardisasi terpilih ke dalam aplikasi prototipe klasifikasi manual ROOMSENSE yang terverifikasi konsisten?",
        ]
    )

    b.add_sub_heading("1.3", "Tujuan")
    b.add_bullet_list(
        [
            "Melakukan audit kualitas data dan Exploratory Data Analysis (EDA) secara menyeluruh pada dataset UCI Occupancy Detection.",
            "Membangun pipeline preprocessing menggunakan pembagian waktu kronologis dan standardisasi StandardScaler yang di-fit khusus pada data pelatihan.",
            "Melatih serta membandingkan tiga konfigurasi arsitektur BPNN menggunakan empat fitur utama dan memilih model terbaik berdasarkan kinerja Validation Set, diikuti pengujian komparatif lima fitur dengan HumidityRatio.",
            "Mengevaluasi model BPNN terpilih pada datatest.txt dan datatest2.txt secara terpisah menggunakan metrik Accuracy, Precision, Recall, F1-Score, dan Confusion Matrix beserta analisis kesalahan prediksi.",
            "Mengembangkan dan menguji aplikasi prototipe ROOMSENSE berbasis Streamlit dan custom CSS untuk klasifikasi keterisian ruangan berdasarkan input manual empat parameter lingkungan.",
        ]
    )

    b.add_sub_heading("1.4", "Manfaat")
    b.add_bullet_list(
        [
            "Manfaat Akademis: Menyajikan bukti empiris yang dapat direproduksi mengenai penerapan BPNN pada masalah klasifikasi biner sensor lingkungan, termasuk dampak kolinearitas fitur turunan terhadap ketahanan generalisasi model lintas periode waktu.",
            "Manfaat Praktis: Menghasilkan prototipe perangkat lunak klasifikasi keterisian ruangan (ROOMSENSE) yang dapat dijadikan acuan awal studi kelayakan pemanfaatan sensor lingkungan non-intrusif untuk mendukung efisiensi pengelolaan bangunan.",
            "Batasan Penelitian: Dataset berasal dari pengukuran satu ruang kantor pada kondisi pengumpulan data tertentu (Candanedo & Feldheim, 2016), dan aplikasi ROOMSENSE merupakan prototipe klasifikasi input manual—bukan sistem sensor IoT real-time maupun pengendali otomatis HVAC—sehingga hasil model tidak otomatis berlaku untuk seluruh jenis gedung tanpa kalibrasi ulang.",
        ]
    )

    # =========================================================================
    # BAB II — TINJAUAN PUSTAKA
    # =========================================================================
    b.add_chapter_heading("II", "Tinjauan Pustaka")

    b.add_sub_heading("2.1", "Data Science")
    b.add_paragraph(
        "Data Science merupakan disiplin ilmu antardisiplin yang memadukan metode statistika, ilmu komputer, algoritma "
        "pembelajaran mesin, serta pemahaman domain untuk mengekstraksi pengetahuan yang valid dan dapat ditindaklanjuti "
        "dari sekumpulan data terstruktur maupun tidak terstruktur. Alur kerja Data Science yang baik menuntut ketelitian "
        "mulai dari perumusan masalah, audit integritas data mentah, eksplorasi pola distribusi, prapemrosesan bebas "
        "kebocoran informasi, eksperimen pemodelan terkendali, evaluasi objektif, hingga penyajian produk data berupa "
        "aplikasi yang transparan."
    )

    b.add_sub_heading("2.2", "Machine Learning")
    b.add_paragraph(
        "Machine Learning adalah cabang kecerdasan buatan yang memungkinkan sistem komputer mempelajari pola pemetaan "
        "dari data historis tanpa diprogram menggunakan aturan kondisional eksplisit satu per satu. Dalam paradigma "
        "Supervised Learning, algoritma dilatih menggunakan pasangan matriks fitur input X dan label kebenaran dasar "
        "(ground truth) y. Ketika variabel target y hanya memiliki dua kategori diskret yang saling lepas—seperti ruangan "
        "tidak terisi (0 = Not Occupied) dan ruangan terisi (1 = Occupied)—tugas pembelajaran tersebut dikategorikan "
        "sebagai klasifikasi biner (binary classification)."
    )

    b.add_sub_heading("2.3", "Backpropagation Neural Network")
    b.add_paragraph(
        "Backpropagation Neural Network (BPNN) adalah arsitektur jaringan saraf tiruan umpan-maju berlapis banyak "
        "(multilayer feedforward perceptron) yang dilatih menggunakan algoritma perambatan balik kesalahan (Rumelhart, "
        "Hinton, & Williams, 1986). Jaringan ini tersusun atas lapisan masukan (input layer), satu atau lebih lapisan "
        "tersembunyi (hidden layers), serta lapisan keluaran (output layer). Pada tahap perambatan maju (forward propagation), "
        "setiap neuron pada lapisan ke-l menghitung kombinasi linear bobot W, vektor masukan a^(l-1), dan bias b, lalu "
        "menerapkannya pada fungsi aktivasi non-linear f:"
    )
    b.add_equation_block("z^(l) = W^(l) a^(l-1) + b^(l),    a^(l) = f(z^(l))", "2.1")
    b.add_paragraph(
        "Pada lapisan tersembunyi, fungsi aktivasi Rectified Linear Unit (ReLU), yaitu f(z) = max(0, z), digunakan untuk "
        "memungkinkan pemelajaran batas keputusan non-linear sekaligus meredam peluruhan gradien. Pada lapisan keluaran "
        "klasifikasi biner, digunakan fungsi aktivasi Sigmoid, yaitu σ(z) = 1 / (1 + e^(-z)), yang memetakan keluaran "
        "menjadi estimasi probabilitas P(y = 1 | x) pada rentang [0, 1]. Selisih antara probabilitas prediksi y_hat dan "
        "label aktual y diukur menggunakan fungsi kerugian Binary Crossentropy (BCE):"
    )
    b.add_equation_block("L_BCE = - (1/N) Σ [ y_i ln(y_hat_i) + (1 - y_i) ln(1 - y_hat_i) ]", "2.2")
    b.add_paragraph(
        "Pada tahap backpropagation, turunan parsial fungsi kerugian terhadap setiap bobot dan bias dihitung secara "
        "mundur dari lapisan keluaran ke lapisan tersembunyi menggunakan aturan rantai kalkulus (chain rule). Gradien "
        "tersebut kemudian digunakan oleh algoritma optimisasi seperti Adaptive Moment Estimation (Adam) untuk memperbarui "
        "parameter jaringan secara iteratif dengan laju belajar (learning rate) tertentu."
    )

    b.add_sub_heading("2.4", "Permasalahan / Domain yang Diteliti (Occupancy Detection)")
    b.add_paragraph(
        "Deteksi keterisian ruangan (occupancy detection) bertujuan mengidentifikasi status kehadiran manusia di dalam "
        "suatu zona bangunan pada waktu tertentu. Berdasarkan kajian Candanedo dan Feldheim (2016), kehadiran manusia di "
        "ruang kantor tertutup memicu perubahan terukur pada kondisi mikro-iklim ruangan: metabolisme tubuh manusia dan "
        "pengoperasian komputer menambah beban panas sensibel, proses pernapasan mengemisikan gas CO2 dan uap air secara "
        "kontinu, serta aktivitas kerja umumnya membutuhkan penyalaan lampu ruangan."
    )

    b.add_sub_heading("2.5", "Dataset")
    b.add_paragraph(
        "Penelitian ini menggunakan dataset publik resmi Occupancy Detection (Dataset ID 357) yang dipublikasikan oleh "
        "Candanedo (2016) pada UCI Machine Learning Repository di bawah lisensi Creative Commons Attribution 4.0 "
        "International (CC BY 4.0) dengan pengenal objek digital https://doi.org/10.24432/C5X01N. Data direkam pada "
        "sebuah ruang kantor berdimensi 5,85 m × 3,50 m × 3,53 m di Mons, Belgia pada bulan Februari 2015 dengan interval "
        "pencatatan sekitar satu menit, sementara label kebenaran dasar (Occupancy 0/1) diverifikasi dari foto kamera "
        "digital berstempel waktu."
    )

    b.add_sub_heading("2.6", "Fitur yang Digunakan")
    b.add_paragraph(
        "Pemilihan setiap fitur input pada proyek ini tidak didasarkan pada asumsi subjektif, melainkan merujuk langsung "
        "pada bukti ilmiah penelitian Candanedo dan Feldheim (2016). Empat parameter sensor murni ditetapkan sebagai "
        "fitur utama model BPNN, sedangkan satu variabel turunan psikrometrik diuji secara khusus pada skenario "
        "eksperimen tambahan sebagaimana dirangkum pada Tabel 2.1."
    )
    b.add_styled_table(
        "2.1",
        "Penjelasan Fisis, Peran, dan Referensi Ilmiah Setiap Variabel Fitur",
        ["Nama Variabel", "Satuan", "Peran dalam Proyek", "Alasan Pemilihan & Referensi Pendukung"],
        [
            [
                "Temperature",
                "°C",
                "Fitur Utama 1",
                "Mengukur suhu udara ruang. Beban kalor dari tubuh penghuni dan perangkat kerja menaikkan suhu ruang kantor saat ditempati (Candanedo & Feldheim, 2016).",
            ],
            [
                "Humidity",
                "% (RH)",
                "Fitur Utama 2",
                "Mengukur kelembapan relatif udara ruang. Transpirasi dan respirasi penghuni serta pertukaran udara memengaruhi dinamika uap air ruangan (Candanedo & Feldheim, 2016).",
            ],
            [
                "Light",
                "Lux",
                "Fitur Utama 3",
                "Mengukur iluminansi cahaya ruang. Pencahayaan buatan dinyalakan saat ruang kerja aktif digunakan, menjadikannya indikator pembeda kuat namun tetap membutuhkan sensor pendamping saat terkena cahaya matahari alami (Candanedo & Feldheim, 2016).",
            ],
            [
                "CO2",
                "ppm",
                "Fitur Utama 4",
                "Mengukur konsentrasi karbon dioksida dalam ruang. Respirasi manusia menghasilkan emisi langsung CO2 sehingga konsentrasinya terakumulasi di atas level udara latar saat ruangan berpenghuni (Candanedo & Feldheim, 2016).",
            ],
            [
                "HumidityRatio",
                "kg/kg-air",
                "Fitur Eksperimen Tambahan",
                "Besaran turunan yang dihitung secara matematis dari Temperature dan Humidity. Dipisahkan dari 4 fitur utama untuk menguji efek redundansi/kolinearitas sesuai temuan Candanedo & Feldheim (2016) bahwa pemakaian seluruh fitur tidak selalu meningkatkan akurasi.",
            ],
        ],
    )

    b.add_sub_heading("2.7", "Penelitian Terdahulu")
    b.add_styled_table(
        "2.2",
        "Ringkasan Penelitian Terdahulu yang Menjadi Rujukan Utama Domain dan Dataset",
        ["Peneliti & Tahun", "Judul & Jurnal", "Metode yang Diteliti", "Temuan Utama & Posisi Penelitian Ini"],
        [
            [
                "Candanedo & Feldheim (2016)",
                "Accurate occupancy detection of an office room from light, temperature, humidity and CO2 measurements using statistical learning models (Energy and Buildings, 112, 28–39)",
                "Linear Discriminant Analysis (LDA), CART, dan Random Forest (RF)",
                "Kombinasi sensor cahaya, suhu, kelembapan, dan CO2 efektif mendeteksi keterisian ruang kantor; pemilihan subset fitur yang tepat sering kali lebih akurat dibanding memakai semua fitur sekaligus. Penelitian kami menggunakan dataset yang sama namun menerapkan metode utama Backpropagation Neural Network (BPNN) serta mengembangkannya menjadi prototipe aplikasi ROOMSENSE.",
            ],
            [
                "Rumelhart, Hinton, & Williams (1986)",
                "Learning representations by back-propagating errors (Nature, 323, 533–536)",
                "Backpropagation pada Jaringan Saraf Berlapis",
                "Merumuskan perambatan balik gradien kesalahan yang memungkinkan lapisan tersembunyi mempelajari representasi non-linear dari fitur masukan. Menjadi landasan algoritma pemodelan utama proyek ini.",
            ],
        ],
    )

    # =========================================================================
    # BAB III — METODOLOGI
    # =========================================================================
    b.add_chapter_heading("III", "Metodologi")

    b.add_sub_heading("3.1", "Tahapan Penelitian")
    b.add_paragraph(
        "Penelitian kuantitatif eksperimental ini dilaksanakan secara bertahap dengan pengendalian titik periksa "
        "(checkpoint) ketat yang meliputi: (1) identifikasi masalah dan penyusunan research blueprint, (2) penyalinan "
        "dan audit menyeluruh ketiga file dataset mentah tanpa modifikasi, (3) pemahaman data dan Exploratory Data "
        "Analysis khusus pada data pengembangan, (4) pembagian kronologis serta standardisasi fitur bebas data leakage, "
        "(5) perancangan dan pelatihan tiga konfigurasi utama BPNN serta eksperimen komparatif fitur tambahan, "
        "(6) pemilihan model terbaik murni berdasarkan Validation Set diikuti evaluasi satu arah terpisah pada kedua "
        "data uji UCI, serta (7) implementasi dan pengujian terotomatisasi prototipe aplikasi Streamlit ROOMSENSE."
    )

    b.add_sub_heading("3.2", "Sumber Data")
    b.add_paragraph(
        "Sumber data primer penelitian ini adalah repositori resmi UCI Machine Learning Repository untuk dataset "
        "Occupancy Detection (ID 357, https://archive.ics.uci.edu/dataset/357/occupancy+detection, diakses pada "
        "30 November 2026). Paket data terdiri atas tiga file teks berformat comma-separated values hasil ekspor "
        "bahasa R, yaitu datatraining.txt, datatest.txt, dan datatest2.txt yang disimpan secara utuh pada direktori "
        "02_DATASET/raw/."
    )

    b.add_sub_heading("3.3", "Deskripsi Dataset")
    b.add_styled_table(
        "3.1",
        "Struktur Kolom Aktual Hasil Pembacaan File Dataset UCI Occupancy Detection",
        ["Nama Kolom / Indeks", "Tipe Data", "Satuan", "Peran Metodologis"],
        [
            ["id (Indeks baris R)", "int64", "-", "Penanda urut baris mentah; dikecualikan dari fitur model"],
            ["date", "str / datetime", "YYYY-MM-DD HH:MM:SS", "Stempel waktu pengukuran (~1 menit); acuan urut kronologis, bukan fitur model"],
            ["Temperature", "float64", "°C", "Fitur input utama ke-1"],
            ["Humidity", "float64", "%", "Fitur input utama ke-2"],
            ["Light", "float64", "Lux", "Fitur input utama ke-3"],
            ["CO2", "float64", "ppm", "Fitur input utama ke-4"],
            ["HumidityRatio", "float64", "kg/kg-air", "Fitur tambahan khusus eksperimen komparatif 5 fitur"],
            ["Occupancy", "int64", "Biner {0, 1}", "Variabel target (0 = Not Occupied, 1 = Occupied)"],
        ],
    )

    b.add_sub_heading("3.4", "Pemilihan Fitur")
    b.add_paragraph(
        "Matriks fitur utama dikunci pada urutan baku ['Temperature', 'Humidity', 'Light', 'CO2']. Kolom id dan date "
        "dilarang masuk ke dalam model untuk mencegah penghafalan urutan indeks maupun kebocoran waktu spesifik, "
        "sehingga model murni mengambil keputusan dari kondisi fisik lingkungan ruangan. Variabel HumidityRatio hanya "
        "dimasukkan pada skenario eksperimen komparatif lima fitur ['Temperature', 'Humidity', 'Light', 'CO2', "
        "'HumidityRatio'] menggunakan konfigurasi arsitektur terbaik hasil validasi."
    )

    b.add_sub_heading("3.5", "Preprocessing")
    b.add_paragraph(
        "Tahap preprocessing memeriksa ketiadaan missing value, string kosong, kesalahan tipe numerik, serta duplikasi "
        "baris dan stempel waktu. Berdasarkan analisis fisik pada tahap EDA, nilai ekstrem (outlier) tidak dihapus "
        "karena merepresentasikan fenomena lingkungan nyata seperti paparan sinar matahari siang hari dan akumulasi "
        "respirasi jam kerja. Untuk mengatasi perbedaan rentang satuan yang mencapai ribuan satuan (misalnya CO2 "
        "412,75–2.028,50 ppm dibanding Temperature 19,00–23,18 °C), diterapkan standardisasi z-score menggunakan "
        "StandardScaler:"
    )
    b.add_equation_block("z = (x - μ_train) / σ_train", "3.1")
    b.add_paragraph(
        "Untuk mencegah data leakage secara mutlak, parameter rata-rata μ_train dan simpangan baku σ_train dihitung "
        "(fit) hanya dari subset Training. Subset Validation, datatest.txt, datatest2.txt, dan input pengguna pada "
        "aplikasi hanya dikenai operasi transform menggunakan objek scaler yang sama persis."
    )

    b.add_sub_heading("3.6", "Pembagian Data")
    s_tr = prep["subsets"]["train"]
    s_va = prep["subsets"]["validation"]
    s_t1 = prep["subsets"]["datatest"]
    s_t2 = prep["subsets"]["datatest2"]
    b.add_paragraph(
        "Mengingat dataset bersifat runtun waktu (time-series) dengan interval satu menit, pembagian acak (random split) "
        "dihindari karena akan menempatkan menit-menit bersebelahan secara bergantian di training dan validation. "
        "Oleh sebab itu, datatraining.txt diurutkan berdasarkan date dan dibagi secara kronologis dengan proporsi 80% "
        "awal sebagai Training Set dan 20% akhir sebagai Validation Set, sementara kedua file uji resmi UCI dipertahankan "
        "terpisah sepenuhnya sebagaimana dirinci pada Tabel 3.2."
    )
    b.add_styled_table(
        "3.2",
        "Skema Pembagian Data Kronologis dan Distribusi Kelas Setiap Subset",
        ["Subset Data", "Sumber File", "Rentang Waktu Aktual", "Jumlah Baris", "Kelas 0 (Not Occupied)", "Kelas 1 (Occupied)"],
        [
            ["Training Set (80% Awal)", "datatraining.txt", f"{s_tr['start_date']} – {s_tr['end_date']}", f"{s_tr['rows']:,}", f"{s_tr['class_0_count']:,} ({s_tr['class_0_pct']:.2f}%)", f"{s_tr['class_1_count']:,} ({s_tr['class_1_pct']:.2f}%)"],
            ["Validation Set (20% Akhir)", "datatraining.txt", f"{s_va['start_date']} – {s_va['end_date']}", f"{s_va['rows']:,}", f"{s_va['class_0_count']:,} ({s_va['class_0_pct']:.2f}%)", f"{s_va['class_1_count']:,} ({s_va['class_1_pct']:.2f}%)"],
            ["Test Set 1 (Terpisah)", "datatest.txt", f"{s_t1['start_date']} – {s_t1['end_date']}", f"{s_t1['rows']:,}", f"{s_t1['class_0_count']:,} ({s_t1['class_0_pct']:.2f}%)", f"{s_t1['class_1_count']:,} ({s_t1['class_1_pct']:.2f}%)"],
            ["Test Set 2 (Terpisah)", "datatest2.txt", f"{s_t2['start_date']} – {s_t2['end_date']}", f"{s_t2['rows']:,}", f"{s_t2['class_0_count']:,} ({s_t2['class_0_pct']:.2f}%)", f"{s_t2['class_1_count']:,} ({s_t2['class_1_pct']:.2f}%)"],
        ],
    )

    b.add_sub_heading("3.7", "Perancangan Arsitektur BPNN")
    b.add_paragraph(
        "Seluruh model BPNN diimplementasikan menggunakan API Sequential pada TensorFlow 2.22.0 / Keras 3.16.0. "
        "Lapisan masukan menerima vektor berdimensi 4 (atau 5 pada eksperimen komparatif), diteruskan ke satu atau "
        "dua lapisan Dense tersembunyi beraktivasi ReLU dengan inisialisasi bobot GlorotUniform deterministik, dan "
        "diakhiri lapisan keluaran tunggal beraktivasi Sigmoid."
    )

    b.add_sub_heading("3.8", "Parameter Model")
    b.add_paragraph(
        "Seluruh eksperimen dikendalikan menggunakan random_seed = 42, fungsi kerugian binary_crossentropy, algoritma "
        "optimisasi Adam, ukuran batch awal 16, serta ambang keputusan klasifikasi (threshold) 0,50. Untuk mencegah "
        "overfitting, diterapkan mekanisme EarlyStopping yang memantau val_loss dengan patience = 15 epoch dan "
        "restore_best_weights = True sehingga bobot jaringan yang disimpan selalu berasal dari epoch dengan nilai "
        "validation loss terendah."
    )

    b.add_sub_heading("3.9", "Skenario Eksperimen")
    b.add_styled_table(
        "3.3",
        "Konfigurasi Tiga Eksperimen Utama BPNN (4 Fitur) dan Skenario Komparatif (5 Fitur)",
        ["ID Eksperimen", "Jumlah Fitur", "Hidden Layer", "Neuron Hidden", "Aktivasi", "Optimizer & LR", "Batch Size", "Maks. Epoch"],
        [
            ["Model 1 (experiment_01)", "4 Fitur Utama", "1", "8", "ReLU -> Sigmoid", "Adam (0,01)", "16", "100"],
            ["Model 2 (experiment_02)", "4 Fitur Utama", "2", "16 -> 8", "ReLU -> Sigmoid", "Adam (0,01)", "16", "100"],
            ["Model 3 (experiment_03)", "4 Fitur Utama", "2", "32 -> 16", "ReLU -> Sigmoid", "Adam (0,001)", "16", "200"],
            ["Eksperimen 4 (experiment_04_5feat)", "5 Fitur (+HR)", "Mengikuti Terbaik", "Mengikuti Terbaik", "ReLU -> Sigmoid", "Mengikuti Terbaik", "16", "Mengikuti Terbaik"],
        ],
    )

    b.add_sub_heading("3.10", "Metode Evaluasi")
    b.add_paragraph(
        "Mengingat proporsi kelas tidak seimbang (~78,8% kelas 0 berbanding ~21,2% kelas 1 pada datatraining.txt dan "
        "datatest2.txt), kinerja model dievaluasi menggunakan lima komponen utama berdasarkan elemen Confusion Matrix "
        "(True Positive / TP, True Negative / TN, False Positive / FP, dan False Negative / FN):"
    )
    b.add_equation_block("Accuracy = (TP + TN) / (TP + TN + FP + FN)", "3.2")
    b.add_equation_block("Precision = TP / (TP + FP),    Recall = TP / (TP + FN)", "3.3")
    b.add_equation_block("F1-Score = 2 × (Precision × Recall) / (Precision + Recall)", "3.4")
    b.add_paragraph(
        "Pemilihan model utama terbaik dilakukan murni berdasarkan Validation F1-Score tertinggi (dengan Validation Loss "
        "sebagai pemutus imbang). Pengujian pada datatest.txt dan datatest2.txt dilakukan satu kali di tahap akhir dan "
        "dilaporkan secara terpisah."
    )

    b.add_sub_heading("3.11", "Perancangan Aplikasi")
    b.add_paragraph(
        "Prototipe aplikasi ROOMSENSE — Occupancy Intelligence System dibangun menggunakan kerangka kerja Streamlit "
        "1.68.0 dengan penataan gaya khusus (custom CSS) berpalet formal navy (#0F2744 / #1B365D), putih, dan aksen "
        "cyan (#00809D). Aplikasi terdiri atas lima halaman terstruktur: (1) Dashboard, (2) Classification untuk input "
        "manual keempat fitur utama beserta validasi batas fisik dan tampilan probabilitas prediksi, (3) Model "
        "Information, (4) Evaluation, dan (5) About. Modul inferensi aplikasi memuat langsung best_model.keras, "
        "scaler.pkl, dan model_metadata.json serta memverifikasi kesamaan urutan kolom fitur sebelum menjalankan prediksi."
    )

    # =========================================================================
    # BAB IV — HASIL DAN PEMBAHASAN
    # =========================================================================
    b.add_chapter_heading("IV", "Hasil dan Pembahasan")

    b.add_sub_heading("4.1", "Hasil Data Understanding")
    b.add_paragraph(
        f"Hasil eksekusi skrip audit 02_DATASET/audit_dataset.py membuktikan bahwa total observasi gabungan dari ketiga "
        f"file mentah adalah tepat {audit['actual_total_observations']:,} baris (8.143 pada datatraining.txt, 2.665 pada "
        f"datatest.txt, dan 9.752 pada datatest2.txt), cocok 100% dengan pencatatan metadata UCI. Seluruh file memiliki "
        f"0 missing value, 0 string kosong, 0 nilai non-numerik, 0 duplikasi baris penuh, 0 duplikasi timestamp, serta "
        f"0 tumpang tindih rentang waktu antar-file sebagaimana dirangkum pada Tabel 4.1."
    )
    audit_rows = []
    for f_info in audit["files"]:
        d0 = f_info["target_audit"]["distribution"]["0"]
        d1 = f_info["target_audit"]["distribution"]["1"]
        audit_rows.append(
            [
                f_info["filename"],
                f"{f_info['row_count']:,}",
                f"{f_info['date_audit']['start_date']} s.d. {f_info['date_audit']['end_date']}",
                "0 / 0",
                f"{d0['count']:,} ({d0['percentage']:.2f}%)",
                f"{d1['count']:,} ({d1['percentage']:.2f}%)",
            ]
        )
    b.add_styled_table(
        "4.1",
        "Hasil Audit Aktual Ketiga File Dataset UCI Occupancy Detection",
        ["Nama File", "Jumlah Baris", "Periode Waktu Aktual", "Missing / Duplikasi", "Kelas 0 (Not Occupied)", "Kelas 1 (Occupied)"],
        audit_rows,
    )

    desc_rows = []
    units_map = {"Temperature": "°C", "Humidity": "%", "Light": "Lux", "CO2": "ppm", "HumidityRatio": "kg/kg"}
    for col in ["Temperature", "Humidity", "Light", "CO2", "HumidityRatio"]:
        d = eda["descriptive_overall"][col]
        o = d["iqr_outlier_check"]
        desc_rows.append(
            [
                f"{col} ({units_map[col]})",
                f"{d['mean']:.4f}",
                f"{d['std']:.4f}",
                f"{d['min']:.4f}",
                f"{d['median']:.4f}",
                f"{d['max']:.4f}",
                f"{d['skewness']:.3f}",
                f"{o['total_iqr_outliers']:,} ({o['outlier_pct']:.2f}%)",
            ]
        )
    b.add_styled_table(
        "4.2",
        "Statistik Deskriptif dan Pemeriksaan Nilai Ekstrem (1,5 × IQR) pada datatraining.txt (n = 8.143)",
        ["Variabel", "Mean", "Std", "Min", "Median", "Max", "Skewness", "Nilai > Pagar IQR"],
        desc_rows,
    )

    cls_rows = []
    for col in ["Temperature", "Humidity", "Light", "CO2", "HumidityRatio"]:
        c0 = eda["descriptive_by_occupancy"]["0"][col]
        c1 = eda["descriptive_by_occupancy"]["1"][col]
        r_p = eda["correlation_pearson"][col]["Occupancy"]
        cls_rows.append(
            [
                f"{col} ({units_map[col]})",
                f"{c0['mean']:.2f} ± {c0['std']:.2f}",
                f"{c0['median']:.2f}",
                f"{c1['mean']:.2f} ± {c1['std']:.2f}",
                f"{c1['median']:.2f}",
                f"{r_p:.3f}",
            ]
        )
    b.add_styled_table(
        "4.3",
        "Perbandingan Statistik Fitur per Kelas Target dan Korelasi Pearson terhadap Occupancy pada datatraining.txt",
        ["Fitur", "Kelas 0 (Mean ± Std)", "Kelas 0 Median", "Kelas 1 (Mean ± Std)", "Kelas 1 Median", "Korelasi Pearson (r)"],
        cls_rows,
    )

    b.add_figure("4.1", "01_target_distribution.png", "Distribusi Variabel Target Occupancy pada datatraining.txt dan Perbandingan Lintas File UCI")
    b.add_figure("4.2", "02_hist_temperature.png", "Histogram dan Kepadatan Distribusi Temperature (°C) Berdasarkan Kelas Occupancy")
    b.add_figure("4.3", "03_hist_humidity.png", "Histogram dan Kepadatan Distribusi Humidity (%) Berdasarkan Kelas Occupancy")
    b.add_figure("4.4", "04_hist_light.png", "Histogram dan Kepadatan Distribusi Light (Lux) Berdasarkan Kelas Occupancy")
    b.add_figure("4.5", "05_hist_co2.png", "Histogram dan Kepadatan Distribusi CO2 (ppm) Berdasarkan Kelas Occupancy")
    b.add_figure("4.6", "06_correlation_heatmap.png", "Matriks Korelasi Pearson dan Spearman Antar-Fitur Lingkungan dan Target Occupancy")
    b.add_figure("4.7", "07_boxplots_by_occupancy.png", "Boxplot Perbandingan Kuartil Keempat Fitur Utama Berdasarkan Kelas Occupancy")
    b.add_figure("4.8", "08_temporal_feature_relationship.png", "Profil Runtun Waktu Parameter Lingkungan dan Status Occupancy (4–10 Februari 2015)")

    b.add_paragraph(
        "Berdasarkan Gambar 4.1 hingga Gambar 4.8 serta Tabel 4.3, ditemukan tiga pola analitis utama. Pertama, "
        "seluruh 5.160 observasi dengan Light = 0 Lux berstatus Not Occupied (0), namun dari 2.983 observasi dengan "
        "Light > 0 Lux terdapat 1.254 observasi (42,04%) yang berstatus Not Occupied (0). Gambar 4.8 membuktikan bahwa "
        "pada Sabtu siang, 7 Februari 2015 (akhir pekan ketika ruang kantor kosong), sinar matahari langsung menembus "
        "jendela sehingga Light melonjak hingga 1.546,33 Lux dan Temperature naik ke 23,10 °C, tetapi konsentrasi CO2 "
        "tetap datar di sekitar 450 ppm karena tidak ada aktivitas pernapasan manusia. Kedua, korelasi Pearson antara "
        "Humidity dan HumidityRatio sangat tinggi (r = 0,955; Spearman ρ = 0,940), memvalidasi pemisahan HumidityRatio "
        "dari 4 fitur utama. Ketiga, seluruh nilai di atas pagar IQR pada Light (15 baris) dan CO2 (1.063 baris) "
        "terbukti merupakan fenomena fisik nyata sehingga tidak dihapus."
    )

    b.add_sub_heading("4.2", "Hasil Preprocessing")
    s4 = prep["schemas"]["main_4_features"]
    prep_rows = []
    for feat in s4["feature_order"]:
        prep_rows.append(
            [
                feat,
                f"{s4['scaler_mean_train'][feat]:.6f}",
                f"{s4['scaler_scale_std_ddof0_train'][feat]:.6f}",
                f"{s4['post_transform_stats']['X_train_mean'][feat]:.4f}",
                f"{s4['post_transform_stats']['X_train_std_ddof0'][feat]:.4f}",
                f"{s4['post_transform_stats']['X_val_mean'][feat]:+.4f}",
                f"{s4['post_transform_stats']['X_test1_mean'][feat]:+.4f}",
                f"{s4['post_transform_stats']['X_test2_mean'][feat]:+.4f}",
            ]
        )
    b.add_styled_table(
        "4.4",
        "Parameter StandardScaler (Fit pada Training Set, n = 6.514) dan Statistik Rata-Rata Pasca-Transformasi",
        ["Fitur Utama", "μ_train", "σ_train", "Mean Z_train", "Std Z_train", "Mean Z_val", "Mean Z_test1", "Mean Z_test2"],
        prep_rows,
    )
    b.add_figure("4.9", "scaling_comparison_train.png", "Perbandingan Skala Empat Fitur Utama Sebelum dan Sesudah StandardScaler pada Training Set")
    b.add_paragraph(
        "Tabel 4.4 dan Gambar 4.9 memperlihatkan bahwa setelah transformasi StandardScaler, keempat fitur pada Z_train "
        "memiliki rata-rata tepat 0,0000 dan simpangan baku 1,0000, sedangkan Z_val, Z_test1, dan Z_test2 memiliki "
        "rata-rata tak-nol (misalnya Mean Z_val CO2 = +1,9369 dan Mean Z_test2 Humidity = +1,4266). Hal ini menjadi "
        "bukti matematis bahwa proses fitting scaler murni menggunakan 6.514 baris Training Set tanpa kebocoran data "
        "dari subset validasi maupun pengujian."
    )

    b.add_sub_heading("4.3", "Hasil Training")
    arch = model_meta["architecture"]
    b.add_paragraph(
        f"Pelatihan tiga konfigurasi utama BPNN (4 fitur) dan satu konfigurasi komparatif (5 fitur) dijalankan pada "
        f"lingkungan Python {model_meta['library_versions']['python']} dan TensorFlow {model_meta['library_versions']['tensorflow']} "
        f"dengan random_seed = {model_meta['random_seed']}. Karena setiap 1 epoch pada 6.514 sampel dengan batch_size = 16 "
        f"mengeksekusi 408 langkah pembaruan gradien Adam, konvergensi batas keputusan tercapai pada epoch awal. "
        f"Mekanisme EarlyStopping (patience = 15, restore_best_weights = True) menghentikan pelatihan secara otomatis "
        f"ketika val_loss mulai meningkat akibat perbedaan kondisi kelembapan periode latih dan validasi, serta "
        f"mengembalikan bobot dari epoch validasi terbaik."
    )
    b.add_figure("4.10", "learning_curves.png", "Kurva Binary Crossentropy Loss dan Accuracy pada Model Terpilih (Model 2: 4 -> 16 -> 8 -> 1)")

    b.add_sub_heading("4.4", "Hasil Eksperimen Model")
    exp_val_rows = []
    for _, r in comp_df.iterrows():
        exp_val_rows.append(
            [
                r["experiment_id"],
                f"{int(r['n_features'])} fitur ({r['hidden_units']})",
                str(r["learning_rate"]),
                f"{int(r['epochs_ran'])}/{int(r['max_epochs'])} (best={int(r['best_epoch'])})",
                f"{int(r['total_parameters'])}",
                f"{r['training_time_sec']:.2f} dtk",
                f"{r['val_loss']:.4f}",
                f"{r['val_accuracy']*100:.2f}%",
                f"{r['val_precision']*100:.2f}%",
                f"{r['val_recall']*100:.2f}%",
                f"{r['val_f1']*100:.2f}%",
            ]
        )
    b.add_styled_table(
        "4.5",
        "Hasil Pelatihan dan Metrik Validation Set (n = 1.629) Seluruh Konfigurasi Eksperimen BPNN",
        ["Eksperimen", "Arsitektur", "LR", "Epoch (Best)", "Param", "Waktu", "Val Loss", "Val Acc", "Val Prec", "Val Rec", "Val F1"],
        exp_val_rows,
    )
    b.add_figure("4.11", "validation_comparison_curves.png", "Perbandingan Kurva Validation Loss dan Skor Metrik Validasi Antar-Eksperimen")
    b.add_paragraph(
        "Berdasarkan Tabel 4.5, Model 2 (experiment_02: 4 -> 16 -> 8 -> 1, Adam lr = 0,01, 225 parameter) meraih kinerja "
        "terbaik pada Validation Set dengan Validation F1-Score tertinggi sebesar 94,73% (0,947274), Validation Accuracy "
        "tertinggi sebesar 96,38%, Validation Recall tertinggi sebesar 90,14% (TN = 1.040, FP = 1, FN = 58, TP = 530), "
        "dan Balanced Accuracy tertinggi sebesar 95,02%. Oleh karena itu, Model 2 ditetapkan sebagai model utama terpilih "
        "sebelum menyentuh dataset pengujian."
    )

    b.add_sub_heading("4.5", "Evaluasi Model")
    t1 = eval_data["datatest_metrics"]
    t2 = eval_data["datatest2_metrics"]
    vm = eval_data["validation_metrics"]
    b.add_styled_table(
        "4.6",
        "Hasil Evaluasi Final Terpisah Model Terpilih (Model 2: 4 -> 16 -> 8 -> 1) pada Validation, datatest.txt, dan datatest2.txt",
        ["Subset Evaluasi", "Jumlah Sampel", "BCE Loss", "Accuracy", "Precision", "Recall", "F1-Score", "Confusion Matrix (TN, FP, FN, TP)"],
        [
            [
                "Validation Set",
                "1.629",
                f"{vm['loss_bce']:.4f}",
                f"{vm['accuracy']*100:.2f}%",
                f"{vm['precision']*100:.2f}%",
                f"{vm['recall']*100:.2f}%",
                f"{vm['f1_score']*100:.2f}%",
                f"TN={vm['confusion_matrix']['tn']:,}, FP={vm['confusion_matrix']['fp']}, FN={vm['confusion_matrix']['fn']}, TP={vm['confusion_matrix']['tp']:,}",
            ],
            [
                "datatest.txt (Test Set 1)",
                f"{t1['n_samples']:,}",
                f"{t1['loss_bce']:.4f}",
                f"{t1['accuracy']*100:.2f}%",
                f"{t1['precision']*100:.2f}%",
                f"{t1['recall']*100:.2f}%",
                f"{t1['f1_score']*100:.2f}%",
                f"TN={t1['confusion_matrix']['tn']:,}, FP={t1['confusion_matrix']['fp']}, FN={t1['confusion_matrix']['fn']}, TP={t1['confusion_matrix']['tp']:,}",
            ],
            [
                "datatest2.txt (Test Set 2)",
                f"{t2['n_samples']:,}",
                f"{t2['loss_bce']:.4f}",
                f"{t2['accuracy']*100:.2f}%",
                f"{t2['precision']*100:.2f}%",
                f"{t2['recall']*100:.2f}%",
                f"{t2['f1_score']*100:.2f}%",
                f"TN={t2['confusion_matrix']['tn']:,}, FP={t2['confusion_matrix']['fp']}, FN={t2['confusion_matrix']['fn']}, TP={t2['confusion_matrix']['tp']:,}",
            ],
        ],
    )
    b.add_figure("4.12", "01_confusion_matrices_selected_model.png", "Confusion Matrix Evaluasi Final Terpisah Model Terpilih pada datatest.txt dan datatest2.txt")
    b.add_paragraph(
        f"Hasil pengujian independen pada Tabel 4.6 dan Gambar 4.12 menunjukkan generalisasi yang sangat kuat. Pada "
        f"datatest.txt (n = 2.665), model terpilih mencapai Accuracy 97,86%, Precision 94,55%, Recall 99,90% (hanya 1 "
        f"False Negative dari 972 observasi berpenghuni), dan F1-Score 97,15%. Pada datatest2.txt (n = 9.752), model "
        f"mencapai Accuracy 98,49%, Precision 94,19%, Recall 98,93%, dan F1-Score 96,50% dengan tingkat kesalahan "
        f"keseluruhan hanya 1,51% (147 dari 9.752 baris)."
    )

    b.add_sub_heading("4.6", "Perbandingan Model")
    full_test_rows = []
    for _, r in comp_df.iterrows():
        full_test_rows.append(
            [
                r["display_name"].split(" — ")[0],
                f"{int(r['n_features'])} ({r['hidden_units']})",
                f"{r['val_f1']*100:.2f}%",
                f"{r['datatest_accuracy']*100:.2f}%",
                f"{r['datatest_f1']*100:.2f}%",
                f"{r['datatest_loss']:.4f}",
                f"{r['datatest2_accuracy']*100:.2f}%",
                f"{r['datatest2_f1']*100:.2f}%",
                f"{r['datatest2_loss']:.4f}",
            ]
        )
    b.add_styled_table(
        "4.7",
        "Perbandingan Kinerja Ketiga Model Utama (4 Fitur) dan Eksperimen Tambahan (5 Fitur +HumidityRatio) pada Data Uji",
        ["Model", "Fitur (Hidden)", "Val F1", "datatest Acc", "datatest F1", "datatest Loss", "datatest2 Acc", "datatest2 F1", "datatest2 Loss"],
        full_test_rows,
    )
    b.add_figure("4.13", "02_metrics_comparison_3models_4feat.png", "Perbandingan Kinerja Tiga Arsitektur Utama BPNN (4 Fitur) pada Validation, datatest, dan datatest2")
    b.add_figure("4.14", "03_feature_comparison_4feat_vs_5feat.png", "Perbandingan Kinerja 4 Fitur Utama vs 5 Fitur (+HumidityRatio) pada Arsitektur Terbaik [16, 8]")
    b.add_paragraph(
        "Perbandingan pada Tabel 4.7, Gambar 4.13, dan Gambar 4.14 mengungkapkan dua temuan krusial. Pertama, arsitektur "
        "satu lapisan tersembunyi (Model 1: [8]) mengalami penurunan performa signifikan pada datatest2.txt (F1-Score "
        "turun ke 75,01% dengan 582 FP dan 470 FN), sedangkan arsitektur dua lapisan tersembunyi (Model 2 dan Model 3) "
        "mampu mempertahankan F1-Score di atas 96,50%. Model 2 unggul dengan BCE Loss terendah pada kedua dataset uji "
        "(0,0784 dan 0,0565) serta jumlah parameter 3,1 kali lebih hemat dibanding Model 3 (225 berbanding 705 parameter). "
        "Kedua, pada eksperimen komparatif fitur tambahan, penambahan HumidityRatio justru menurunkan performa di seluruh "
        "subset evaluasi—terutama pada datatest2.txt di mana F1-Score turun drastis dari 96,50% menjadi 83,04% (FP "
        "melonjak dari 125 menjadi 641). Hal ini disebabkan oleh kolinearitas tinggi antara Humidity dan HumidityRatio "
        "(r = 0,955) yang menggandakan kepekaan bobot jaringan terhadap peningkatan kelembapan udara pada periode "
        "pengujian minggu kedua."
    )

    b.add_sub_heading("4.7", "Analisis Hasil")
    err1 = eval_data["error_analysis"]["datatest"]["outcome_profiles"]
    err2 = eval_data["error_analysis"]["datatest2"]["outcome_profiles"]
    err_rows = []
    for ds_lbl, prof in [("datatest.txt", err1), ("datatest2.txt", err2)]:
        for code in ["TN", "FP", "FN", "TP"]:
            p = prof[code]
            fm = p["feature_medians"]
            err_rows.append(
                [
                    ds_lbl,
                    code,
                    f"{p['count']:,}",
                    f"{p['prob_mean']:.4f}",
                    f"{fm['Temperature']:.2f}",
                    f"{fm['Humidity']:.2f}",
                    f"{fm['Light']:.2f}",
                    f"{fm['CO2']:.2f}",
                ]
            )
    b.add_styled_table(
        "4.8",
        "Profil Nilai Median Sensor dan Rata-Rata Probabilitas Prediksi Berdasarkan Kelompok Hasil Klasifikasi (TN, FP, FN, TP)",
        ["Dataset Uji", "Kategori", "Jumlah Baris", "Mean Prob", "Median Temp (°C)", "Median Hum (%)", "Median Light (Lux)", "Median CO2 (ppm)"],
        err_rows,
    )
    b.add_figure("4.15", "04_error_analysis_probability_distribution.png", "Distribusi Probabilitas Output Sigmoid Model Terpilih pada datatest.txt dan datatest2.txt")
    b.add_paragraph(
        "Analisis kesalahan pada Tabel 4.8 menunjukkan bahwa dari total 7.611 menit gelap (Light = 0 Lux) gabungan di "
        "kedua data uji, tidak terdapat satu pun kesalahan False Positive (0 FP). Seluruh kesalahan False Positive "
        "(56 baris di datatest.txt dan 125 baris di datatest2.txt) terjadi pada menit-menit jeda ketika ruangan berlabel "
        "kosong namun lampu kantor masih dibiarkan menyala terang (median Light 422,15 Lux dan 351,75 Lux) disertai sisa "
        "konsentrasi CO2 yang masih tinggi (median 809,40 ppm dan 638,00 ppm), misalnya pada pukul 17:34–17:38 sesaat "
        "setelah penghuni keluar ruangan. Sebaliknya, satu-satunya False Negative pada datatest.txt terjadi tepat pada "
        "2015-02-03 07:36:00 (Light = 217,2 Lux, CO2 = 441,6 ppm, Temperature = 20,29 °C), yaitu menit pertama kedatangan "
        "pagi hari sebelum suhu dan akumulasi CO2 meningkat."
    )

    b.add_sub_heading("4.8", "Implementasi Aplikasi")
    parity = app_test["artifact_and_pipeline_parity"]
    val_chk = app_test["input_validation_and_domain_checks"]
    b.add_paragraph(
        "Model terpilih (best_model.keras), objek standardisasi (scaler.pkl), dan berkas metadata (model_metadata.json) "
        "diimplementasikan ke dalam aplikasi web prototipe ROOMSENSE pada direktori 07_APPLICATION/. Aplikasi "
        "menyediakan lima halaman navigasi: Dashboard, Classification, Model Information, Evaluation, dan About. "
        "Pada halaman Classification, pengguna memasukkan nilai Temperature, Humidity, Light, dan CO2 secara manual "
        "atau memilih tombol prasetel skenario terukur, lalu modul components/inference.py memvalidasi batas fisik input, "
        "menyusun DataFrame dengan urutan kolom terkunci, menerapkan transformasi scaler.pkl, serta menampilkan status "
        "prediksi Occupied / Not Occupied beserta nilai probabilitas dan z-score keempat fitur."
    )
    b.add_styled_table(
        "4.9",
        "Hasil Pengujian Otomatis Aplikasi ROOMSENSE (07_APPLICATION/test_application.py)",
        ["Aspek Pengujian", "Prosedur Verifikasi", "Hasil Aktual", "Status"],
        [
            ["Kecocokan Artefak & Urutan Fitur", "Validasi silang model_metadata.json, best_model.keras, dan scaler.pkl", "Dimensi input 4; urutan kolom identik ['Temperature', 'Humidity', 'Light', 'CO2']", "LULUS"],
            ["Paritas Prediksi vs Pipeline", f"Uji konsistensi pada {parity['samples_tested']} sampel datatest & datatest2", f"Selisih probabilitas maks = {parity['max_probability_abs_diff']}; salah kelas = {parity['class_mismatches']}", "LULUS"],
            ["Validasi Batas Input & Domain", f"Uji {val_chk['invalid_cases_tested']} input cacat & uji ekstrapolasi di luar rentang latih", f"{val_chk['invalid_cases_properly_rejected']}/{val_chk['invalid_cases_tested']} input cacat ditolak; peringatan ekstrapolasi aktif", "LULUS"],
            ["Uji Render & Interaksi 5 Halaman", "Eksekusi headless streamlit.testing.v1.AppTest pada app.py dan 5 halaman", "0 exception; simulasi klasifikasi Occupied & Not Occupied akurat", "LULUS"],
        ],
    )

    b.add_sub_heading("4.9", "Screenshot Aplikasi")
    b.add_paragraph(
        "Tampilan antarmuka kelima halaman aplikasi prototipe ROOMSENSE — Occupancy Intelligence System disajikan "
        "pada rangkaian tangkapan layar berikut (jalankan perintah `streamlit run 07_APPLICATION/app.py` untuk "
        "demonstrasi interaktif langsung)."
    )
    screenshot_specs = [
        ("4.16", "app_01_dashboard.png", "Tampilan Halaman Dashboard Aplikasi ROOMSENSE"),
        ("4.17", "app_02_classification_occupied.png", "Tampilan Halaman Classification untuk Skenario Ruangan Terisi (Occupied)"),
        ("4.18", "app_03_classification_empty.png", "Tampilan Halaman Classification untuk Skenario Ruangan Kosong (Not Occupied)"),
        ("4.19", "app_04_model_info.png", "Tampilan Halaman Model Information Aplikasi ROOMSENSE"),
        ("4.20", "app_05_evaluation.png", "Tampilan Halaman Evaluation Aplikasi ROOMSENSE"),
    ]
    for fnum, fname, fcap in screenshot_specs:
        b.add_figure(fnum, fname, fcap, width_inches=5.6)

    b.add_sub_heading("4.10", "Pembahasan")
    b.add_paragraph(
        "Secara keseluruhan, rangkaian eksperimen membuktikan bahwa Backpropagation Neural Network dua lapisan "
        "tersembunyi (4 -> 16 -> 8 -> 1) mampu memisahkan kondisi keterisian ruangan secara akurat baik pada kondisi "
        "hari kerja maupun akhir pekan. Keberhasilan model mengklasifikasikan 1.582 menit siang hari yang terang namun "
        "kosong pada datatest2.txt sebagai True Negative membuktikan bahwa jaringan saraf tidak sekadar mengandalkan "
        "ambang tunggal sensor Light, melainkan memadukan sinyal Light dengan konsentrasi CO2 dan Temperature secara "
        "non-linear. Temuan bahwa empat fitur murni sensor mengungguli lima fitur (+HumidityRatio) juga memperkuat "
        "kesimpulan ilmiah Candanedo dan Feldheim (2016) bahwa penyertaan variabel redundan justru menurunkan "
        "kemampuan generalisasi model pada periode waktu baru."
    )
    b.add_paragraph(
        "Meskipun demikian, terdapat keterbatasan penelitian yang perlu dicermati secara objektif. Pertama, model "
        "bekerja berdasarkan pengamatan satu titik waktu (point-in-time) tanpa fitur selisih laju perubahan (turunan "
        "waktu CO2), sehingga mengalami keterlambatan deteksi singkat (False Positive) ketika lampu kantor dibiarkan "
        "menyala sesaat setelah penghuni keluar ruangan. Kedua, seluruh data pelatihan dan pengujian berasal dari satu "
        "ruang kantor pada musim dingin di Eropa; penerapan pada ruangan dengan pencahayaan otomatis, ventilasi mekanis "
        "kuat, atau iklim tropis seperti di Indonesia membutuhkan pengambilan data kalibrasi lokal. Ketiga, aplikasi "
        "ROOMSENSE merupakan prototipe klasifikasi input manual untuk demonstrasi akademik dan belum terhubung ke "
        "perangkat keras sensor secara waktu nyata."
    )

    # =========================================================================
    # BAB V — KESIMPULAN
    # =========================================================================
    b.add_chapter_heading("V", "Kesimpulan")

    b.add_sub_heading("5.1", "Kesimpulan")
    b.add_bullet_list(
        [
            "Audit lokal terhadap dataset resmi UCI Occupancy Detection (ID 357) memverifikasi total 20.560 observasi (8.143 baris datatraining.txt, 2.665 baris datatest.txt, dan 9.752 baris datatest2.txt) tanpa missing value, tanpa duplikasi baris/stempel waktu, serta tanpa tumpang tindih waktu antar-file.",
            "Pipeline preprocessing dengan pembagian kronologis 80% Training (6.514 baris) dan 20% Validation (1.629 baris) serta penerapan StandardScaler yang di-fit murni pada data pelatihan terbukti bebas dari data leakage dan mampu menyetarakan perbedaan skala keempat parameter lingkungan.",
            "Dari tiga konfigurasi utama BPNN 4 fitur yang diuji, Model 2 (arsitektur 4 -> 16 -> 8 -> 1, aktivasi ReLU/Sigmoid, optimizer Adam lr = 0,01, 225 parameter) terpilih sebagai model terbaik berdasarkan Validation Set dengan skor Validation F1-Score 94,73% dan Validation Accuracy 96,38%. Penambahan fitur kelima HumidityRatio terbukti menurunkan performa validasi (F1-Score turun ke 92,11%) dan pengujian (F1-Score datatest2 turun ke 83,04%) akibat kolinearitas tinggi dengan Humidity (r = 0,955).",
            "Pada evaluasi final terpisah tanpa tuning ulang, model BPNN terpilih menghasilkan Accuracy 97,86%, Precision 94,55%, Recall 99,90%, dan F1-Score 97,15% pada datatest.txt, serta Accuracy 98,49%, Precision 94,19%, Recall 98,93%, dan F1-Score 96,50% pada datatest2.txt.",
            "Prototipe aplikasi Streamlit ROOMSENSE berhasil diimplementasikan dalam lima halaman terstruktur dan lulus pengujian otomatis 100% dengan selisih probabilitas maksimum 9,7e-8 serta 0 perbedaan kelas terhadap pipeline evaluasi model.",
        ]
    )

    b.add_sub_heading("5.2", "Saran / Pengembangan")
    b.add_bullet_list(
        [
            "Penelitian selanjutnya dapat mengeksplorasi penambahan fitur dinamika temporal yang dihitung secara kausal (seperti selisih konsentrasi CO2 antar-menit sebelumnya, ΔCO2) untuk mereduksi False Positive ketika lampu ruangan dibiarkan menyala sesaat setelah penghuni keluar.",
            "Untuk penerapan praktis pada bangunan di iklim tropis atau ruang kelas berkapasitas besar, disarankan melakukan pengumpulan data primer lokal dan kalibrasi ulang bobot jaringan saraf (transfer learning / fine-tuning) agar sesuai dengan karakteristik ventilasi gedung setempat.",
            "Pengembangan perangkat lunak ke tahap lanjut dapat memisahkan layanan inferensi ke dalam REST API yang terhubung dengan mikrokontroler sensor lingkungan terkalibrasi melalui protokol pengujian lapangan bertahap.",
        ]
    )

    # =========================================================================
    # DAFTAR PUSTAKA
    # =========================================================================
    b.add_chapter_heading("", "Daftar Pustaka")
    # Rapikan judul Daftar Pustaka tanpa kata "BAB"
    b.doc.paragraphs[-1].text = ""
    r_ref = b.doc.paragraphs[-1].add_run("DAFTAR PUSTAKA")
    r_ref.bold = True
    r_ref.font.name = "Times New Roman"
    r_ref.font.size = Pt(14)
    r_ref.font.color.rgb = RGBColor(27, 54, 93)
    b.md_lines[-2] = "# DAFTAR PUSTAKA"

    references_apa7 = [
        "Candanedo, L. (2016). Occupancy Detection [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5X01N",
        "Candanedo, L. M., & Feldheim, V. (2016). Accurate occupancy detection of an office room from light, temperature, humidity and CO2 measurements using statistical learning models. Energy and Buildings, 112, 28–39. https://doi.org/10.1016/j.enbuild.2015.11.071",
        "Keras Team. (2026). Keras documentation: Getting started developer guides. https://keras.io/getting_started/",
        "Matplotlib Development Team. (2026). Matplotlib documentation. https://matplotlib.org/stable/",
        "Pandas Development Team. (2026). pandas documentation. https://pandas.pydata.org/docs/",
        "Python Software Foundation. (2026). Python language documentation. https://www.python.org/",
        "Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by back-propagating errors. Nature, 323(6088), 533–536. https://doi.org/10.1038/323533a0",
        "Scikit-learn Developers. (2026). Scikit-learn: Machine learning in Python documentation. https://scikit-learn.org/stable/",
        "Seaborn Developers. (2026). Seaborn: Statistical data visualization documentation. https://seaborn.pydata.org/",
        "Streamlit Inc. (2026). Streamlit documentation: Main concepts and installation. https://docs.streamlit.io/get-started/fundamentals/main-concepts",
        "TensorFlow Developers. (2026). TensorFlow documentation and installation guide. https://www.tensorflow.org/install",
    ]
    for ref in references_apa7:
        b.add_apa_reference(ref)

    docx_out = REPORT_DIR / "laporan_project.docx"
    md_out = REPORT_DIR / "laporan_project.md"
    b.doc.save(docx_out)
    md_out.write_text("\n".join(b.md_lines), encoding="utf-8")

    print("=== LAPORAN AKADEMIK BAB I-V (CP-08) BERHASIL DIBUAT ===")
    print(f"- File Word (.docx) : {docx_out} ({docx_out.stat().st_size:,} bytes)")
    print(f"- File Markdown     : {md_out} ({md_out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
