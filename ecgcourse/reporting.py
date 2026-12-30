"""Generate the English course report and README PDFs."""

from __future__ import annotations

import html
import json
import re
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from .config import PROJECT_ROOT, load_config


PAGE_WIDTH, PAGE_HEIGHT = A4
IMAGE_PATTERN = re.compile(r"^!\[(.*?)\]\((.*?)\)$")


def _styles() -> Dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    styles = {name: base[name] for name in ("BodyText", "Heading1", "Heading2", "Title", "Code")}
    styles = dict(styles)
    styles["BodyText"] = ParagraphStyle(
        "ProjectBody",
        parent=base["BodyText"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13.5,
        alignment=TA_JUSTIFY,
        spaceAfter=6,
    )
    styles["Heading1"] = ParagraphStyle(
        "ProjectHeading1",
        parent=base["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=15,
        leading=19,
        textColor=colors.HexColor("#12355b"),
        spaceBefore=10,
        spaceAfter=8,
    )
    styles["Heading2"] = ParagraphStyle(
        "ProjectHeading2",
        parent=base["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11.5,
        leading=15,
        textColor=colors.HexColor("#0f766e"),
        spaceBefore=8,
        spaceAfter=5,
    )
    styles["Title"] = ParagraphStyle(
        "ProjectTitle",
        parent=base["Title"],
        fontName="Helvetica-Bold",
        fontSize=21,
        leading=26,
        textColor=colors.HexColor("#12355b"),
        alignment=TA_CENTER,
        spaceAfter=20,
    )
    styles["CoverMeta"] = ParagraphStyle(
        "CoverMeta",
        parent=styles["BodyText"],
        fontSize=11,
        leading=17,
        alignment=TA_CENTER,
        spaceAfter=3,
    )
    styles["Bullet"] = ParagraphStyle(
        "ProjectBullet",
        parent=styles["BodyText"],
        leftIndent=14,
        firstLineIndent=-9,
        bulletIndent=2,
        spaceAfter=3,
        alignment=TA_LEFT,
    )
    styles["CodeBlock"] = ParagraphStyle(
        "ProjectCodeBlock",
        parent=base["Code"],
        fontName="Courier",
        fontSize=7.5,
        leading=9.5,
        leftIndent=8,
        rightIndent=8,
        borderColor=colors.HexColor("#cbd5e1"),
        borderWidth=0.5,
        borderPadding=6,
        backColor=colors.HexColor("#f8fafc"),
        spaceBefore=4,
        spaceAfter=8,
    )
    return styles


def _inline(text: str) -> str:
    """Escape paragraph text and render Markdown backticks as monospace."""
    parts = text.split("`")
    rendered: List[str] = []
    for index, part in enumerate(parts):
        escaped = html.escape(part)
        if index % 2:
            rendered.append(f'<font name="Courier">{escaped}</font>')
        else:
            escaped = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped)
            rendered.append(escaped)
    return "".join(rendered)


def _table_from_lines(lines: Sequence[str], body_style: ParagraphStyle | None = None) -> Table:
    rows: List[List[str]] = []
    for line in lines:
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
            continue
        style = body_style or _styles()["BodyText"]
        rows.append([Paragraph(_inline(cell), style) for cell in cells])
    table = Table(rows, repeatRows=1, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#12355b")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#94a3b8")),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
            ]
        )
    )
    return table


def markdown_to_story(markdown_path: Path, max_image_width: float = 6.5 * inch, custom_styles: Dict[str, ParagraphStyle] | None = None) -> List[Any]:
    """Convert the limited Markdown used by this project into ReportLab flowables."""
    styles = custom_styles or _styles()
    lines = markdown_path.read_text(encoding="utf-8").splitlines()
    story: List[Any] = []
    paragraph: List[str] = []
    index = 0

    def flush_paragraph() -> None:
        if paragraph:
            story.append(Paragraph(_inline(" ".join(paragraph)), styles["BodyText"]))
            paragraph.clear()

    while index < len(lines):
        line = lines[index]
        stripped = line.strip()

        if not stripped:
            flush_paragraph()
            index += 1
            continue

        if stripped == "<!-- PAGEBREAK -->":
            flush_paragraph()
            story.append(PageBreak())
            index += 1
            continue

        if stripped.startswith("```"):
            flush_paragraph()
            code_lines: List[str] = []
            index += 1
            while index < len(lines) and not lines[index].strip().startswith("```"):
                code_lines.append(lines[index])
                index += 1
            index += 1
            story.append(Preformatted("\n".join(code_lines), styles["CodeBlock"]))
            continue

        image_match = IMAGE_PATTERN.match(stripped)
        if image_match:
            flush_paragraph()
            caption, relative_path = image_match.groups()
            image_path = (markdown_path.parent / relative_path).resolve()
            if not image_path.is_file():
                raise FileNotFoundError(f"Report image is missing: {image_path}")
            from PIL import Image as PILImage

            with PILImage.open(image_path) as pil_image:
                width_px, height_px = pil_image.size
            width = min(max_image_width, 6.5 * inch)
            height = width * height_px / width_px
            story.append(
                KeepTogether(
                    [
                        Image(str(image_path), width=width, height=height),
                        Paragraph(
                            html.escape(caption),
                            ParagraphStyle(
                                "Caption",
                                parent=styles["BodyText"],
                                fontSize=8,
                                leading=10,
                                alignment=TA_CENTER,
                                textColor=colors.HexColor("#475569"),
                                spaceBefore=2,
                                spaceAfter=10,
                            ),
                        ),
                    ]
                )
            )
            index += 1
            continue

        if stripped.startswith("|") and index + 1 < len(lines):
            flush_paragraph()
            table_lines = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                table_lines.append(lines[index])
                index += 1
            story.append(_table_from_lines(table_lines, styles["BodyText"]))
            story.append(Spacer(1, 6))
            continue

        heading = re.match(r"^(#{1,3}) (.+)$", stripped)
        if heading:
            flush_paragraph()
            level = len(heading.group(1))
            text = heading.group(2)
            if level == 1:
                style = styles["Title"] if len(story) == 0 else styles["Heading1"]
            elif level == 2:
                style = styles["Heading1"]
            else:
                style = styles["Heading2"]
            story.append(Paragraph(_inline(text), style))
            index += 1
            continue

        bullet = re.match(r"^[-*] (.+)$", stripped)
        if bullet:
            flush_paragraph()
            story.append(
                Paragraph(
                    _inline(bullet.group(1)),
                    styles["Bullet"],
                    bulletText="\u2022",
                )
            )
            index += 1
            continue

        numbered = re.match(r"^(\d+)\. (.+)$", stripped)
        if numbered:
            flush_paragraph()
            story.append(
                Paragraph(
                    _inline(numbered.group(2)),
                    styles["Bullet"],
                    bulletText=f"{numbered.group(1)}.",
                )
            )
            index += 1
            continue

        paragraph.append(stripped)
        index += 1

    flush_paragraph()
    return story


def _page_decorator(canvas: Any, doc: Any, title: str, header_font: str = "Helvetica") -> None:
    canvas.saveState()
    canvas.setFont(header_font, 8)
    canvas.setFillColor(colors.HexColor("#64748b"))
    if doc.page > 1:
        canvas.drawString(0.7 * inch, PAGE_HEIGHT - 0.48 * inch, title)
        canvas.drawRightString(PAGE_WIDTH - 0.7 * inch, 0.38 * inch, f"Page {doc.page}")
    canvas.restoreState()


def markdown_to_pdf(markdown_path: Path, pdf_path: Path, title: str, custom_styles: Dict[str, ParagraphStyle] | None = None, header_font: str = "Helvetica") -> None:
    """Render a project Markdown document to an A4 PDF."""
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        rightMargin=0.7 * inch,
        leftMargin=0.7 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.62 * inch,
        title=title,
        author="Course Project",
    )
    story = markdown_to_story(markdown_path, custom_styles=custom_styles)
    document.build(
        story,
        onFirstPage=lambda canvas, doc: _page_decorator(canvas, doc, title, header_font),
        onLaterPages=lambda canvas, doc: _page_decorator(canvas, doc, title, header_font),
    )


def _fmt(value: float, digits: int = 4) -> str:
    return f"{float(value):.{digits}f}"


def build_course_report_markdown(
    config: Dict[str, Any],
    results: Dict[str, Any],
    destination: Path,
) -> str:
    """Create the full English course report from generated results."""
    project = config["project"]
    lr = results["models"]["logistic"]
    rf = results["models"]["random_forest"]
    det = results["detection"]
    counts = results["sample_counts"]
    github_url = project.get("github_url") or "Not published yet (replace before submission)"
    artifacts_relative = Path("../../artifacts")

    def image(name: str, caption: str) -> str:
        # The Markdown source is stored under artifacts/report_source so that
        # paths remain stable and no copied figures are required.
        return f"![{caption}]({artifacts_relative.as_posix()}/figures/{name})"

    low_rows = results["worst_test_records"][:5]
    worst_table = "\n".join(
        [
            "| Record | Beats | Abnormal | Macro F1 | Balanced accuracy |",
            "|---|---:|---:|---:|---:|",
            *[
                f"| {row['record']} | {row['beats']:,} | {row['abnormal']:,} | "
                f"{_fmt(row['random_forest_macro_f1'])} | "
                f"{_fmt(row['random_forest_balanced_accuracy'])} |"
                for row in low_rows
            ],
        ]
    )
    feature_rows = "\n".join(
        [
            "| Predictor | Importance |",
            "|---|---:|",
            *[
                f"| {html.escape(row['feature'])} | {row['importance']:.6f} |"
                for row in results["top_features"][:8]
            ],
        ]
    )

    report = f"""# {project['title']}

**Course:** {project['course']}

**Student name:** {project['student_name']}

**Student ID:** {project['student_id']}

**Date:** {project['submission_date']}

**Public GitHub repository:** {github_url}

<!-- PAGEBREAK -->

# Abstract

This project investigates whether compact handcrafted waveform and RR-interval features can distinguish normal from abnormal heartbeats in the MIT-BIH Arrhythmia Database under an inter-patient split. Each recording is linearly detrended and filtered with a fourth-order 0.5-40 Hz zero-phase Butterworth band-pass filter. A Pan-Tompkins pipeline detects R peaks, which are matched one-to-one with expert annotations within 150 ms. Each included beat is represented by 64 normalized waveform samples and three rhythm features. Logistic regression is compared with a 300-tree random forest. On the held-out records, the random forest achieved a macro F1 of {_fmt(rf['macro_f1'])}, balanced accuracy of {_fmt(rf['balanced_accuracy'])}, and PR-AUC of {_fmt(rf['pr_auc'])}. These results demonstrate a complete course-level signal-processing workflow while highlighting detection errors and heterogeneous abnormal beats as major sources of uncertainty.

**Keywords:** ECG; MIT-BIH; Pan-Tompkins; heartbeat classification; class imbalance

# 1. Introduction

The MIT-BIH Arrhythmia Database is a widely used ECG benchmark containing ambulatory two-lead recordings and expert beat annotations. It supports a complete pipeline from raw waveform acquisition through signal preprocessing, feature extraction, and supervised classification.

The research question is: **Can handcrafted morphology and RR-interval features distinguish normal from abnormal heartbeats when training and test records come from disjoint subjects?** A record-wise split is used to prevent leakage between beats belonging to the same recording.

The project objectives are to acquire and validate the public dataset, suppress baseline wander and high-frequency noise, detect R peaks, match detections with reference annotations, construct beat-level features, compare two classifiers, and evaluate class-imbalanced performance with F1, balanced accuracy, PR-AUC, per-record metrics, and error analysis.

# 2. Dataset

The MIT-BIH Arrhythmia Database contains 48 half-hour, two-lead ECG recordings sampled at 360 Hz. This project uses a standard record-wise split with 22 training records and 21 test records. Only the first channel of each record is analyzed.

The original annotation symbols are grouped into a binary task. Symbols N, L, R, e, and j are assigned to the normal class. Symbols A, a, J, S, V, r, F, and E are assigned to the abnormal class. Q-class, paced-fusion, unclassifiable, and non-beat annotations are excluded from classifier training and evaluation. They remain available for R-peak detector evaluation where applicable.

| Split | Normal beats | Abnormal beats | Total included beats |
|---|---:|---:|---:|
| Training | {counts['train_normal']:,} | {counts['train_abnormal']:,} | {counts['train_total']:,} |
| Test | {counts['test_normal']:,} | {counts['test_abnormal']:,} | {counts['test_total']:,} |

{image('example_record.png', 'Figure 1. Example test record before and after 0.5-40 Hz zero-phase filtering, with detected R peaks.')}

# 3. Methodology

## 3.1 Preprocessing

Each signal is linearly detrended and passed through a fourth-order Butterworth band-pass filter with cutoffs of 0.5 and 40 Hz. The filter is applied with forward-backward second-order-section filtering, which produces zero phase distortion and reduces the chance that filtering shifts R-peak locations. Samples are converted to physical units by WFDB before preprocessing.

## 3.2 Pan-Tompkins R-peak detection

The Pan-Tompkins implementation applies a 5-15 Hz Butterworth band-pass filter, differentiation, squaring, and a 150 ms moving-window integrator. Candidate energies are separated into QRS and non-QRS groups using the largest gap in log energy within the 35th-85th percentile range, giving a recording-specific adaptive threshold. T-wave-like candidates are suppressed when they occur within 0.36 s and have less than half the integrated amplitude of the previous accepted peak. A 200 ms refractory interval prevents duplicate detections. Integrated peaks are finally moved to the largest nearby QRS slope within a 120 ms search radius.

Detected peaks are compared with expert annotations in the training and test records separately. A one-to-one greedy matcher accepts a pair only when the absolute sample difference is at most 54 samples, corresponding to 150 ms at 360 Hz.

{image('pan_tompkins_stages.png', 'Figure 2. Selected Pan-Tompkins intermediate signals and detected peaks for a held-out record.')}

## 3.3 Beat segmentation and feature extraction

For each detected peak matched to an included annotation, a segment from 0.25 s before to 0.45 s after the peak is extracted from the 0.5-40 Hz signal. The 253-sample segment is linearly resampled to 64 points and standardized to zero mean and unit variance. Three rhythm features are added: the previous RR interval, the previous RR interval divided by the local median RR interval, and the local RR standard deviation divided by the local median. Local intervals cover neighboring beats within a radius of three intervals.

The first beat of each record lacks a previous RR and therefore receives missing rhythm features. Training-set column medians fill missing values in both splits. Rhythm features are standardized with training-set means and standard deviations only. The final feature matrix has {results['feature_count']} columns: 64 morphology values and three rhythm values.

## 3.4 Classification models

A logistic regression baseline is trained with balanced class weights, L2 regularization, and a maximum of 2,000 iterations. The final model is a random forest with 300 trees, maximum depth 15, minimum leaf size five, balanced subsampling weights, and a fixed random seed of {project['random_seed']}. No synthetic minority oversampling is used.

Evaluation reports accuracy, balanced accuracy, macro precision, macro recall, macro F1, average precision (reported as PR-AUC), confusion matrices, and per-record metrics. Accuracy is treated as secondary because the two classes are highly imbalanced and abnormal beats are heterogeneous.

# 4. Results

## 4.1 R-peak detection

| Split | Sensitivity | PPV | F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| Training | {_fmt(det['train']['micro_sensitivity'])} | {_fmt(det['train']['micro_ppv'])} | {_fmt(det['train']['micro_f1'])} | {det['train']['tp']:,} | {det['train']['fp']:,} | {det['train']['fn']:,} |
| Test | {_fmt(det['test']['micro_sensitivity'])} | {_fmt(det['test']['micro_ppv'])} | {_fmt(det['test']['micro_f1'])} | {det['test']['tp']:,} | {det['test']['fp']:,} | {det['test']['fn']:,} |

Micro-averaged detection results combine counts across records. False positives include T waves, noise peaks, and peaked abnormal morphologies. False negatives occur when integration energy is weak or threshold adaptation is unfavorable.

## 4.2 Heartbeat classification

| Model | Accuracy | Balanced accuracy | Macro precision | Macro recall | Macro F1 | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression | {_fmt(lr['accuracy'])} | {_fmt(lr['balanced_accuracy'])} | {_fmt(lr['macro_precision'])} | {_fmt(lr['macro_recall'])} | {_fmt(lr['macro_f1'])} | {_fmt(lr['pr_auc'])} |
| Random forest | {_fmt(rf['accuracy'])} | {_fmt(rf['balanced_accuracy'])} | {_fmt(rf['macro_precision'])} | {_fmt(rf['macro_recall'])} | {_fmt(rf['macro_f1'])} | {_fmt(rf['pr_auc'])} |

For the final random forest, normal-beat precision, recall, and F1 are {_fmt(rf['per_class']['normal']['precision'])}, {_fmt(rf['per_class']['normal']['recall'])}, and {_fmt(rf['per_class']['normal']['f1'])}. For abnormal beats, the corresponding values are {_fmt(rf['per_class']['abnormal']['precision'])}, {_fmt(rf['per_class']['abnormal']['recall'])}, and {_fmt(rf['per_class']['abnormal']['f1'])}. The confusion matrix contains {rf['confusion_matrix']['tn']:,} true negatives, {rf['confusion_matrix']['fp']:,} false positives, {rf['confusion_matrix']['fn']:,} false negatives, and {rf['confusion_matrix']['tp']:,} true positives.

{image('class_distribution.png', 'Figure 3. Included normal and abnormal beats in the training and test splits.')}

{image('confusion_matrix_random_forest.png', 'Figure 4. Random forest confusion matrix on the held-out records.')}

{image('precision_recall_curves.png', 'Figure 5. Precision-recall curves of the two classifiers on held-out records.')}

## 4.3 Error analysis and feature importance

The five lowest-performing held-out records for the random forest are listed below. Records with very few abnormal beats can have unstable macro metrics because one error changes class recall substantially.

{worst_table}

{image('per_record_macro_f1.png', 'Figure 6. Random forest macro F1 for each held-out record.')}

The strongest impurity-based random forest predictors are listed below. Waveform indices refer to the normalized 64-point morphology representation; the three final indices represent RR timing. High waveform importance indicates that shape distinctions contribute strongly, while rhythm features provide timing context for ectopic beats.

{feature_rows}

{image('feature_importance.png', 'Figure 7. Most important predictors in the random forest model.')}

# 5. Discussion

The experiment implements the complete sequence required for a biomedical signal-processing project: data acquisition understanding, preprocessing, QRS detection, annotation matching, feature extraction, classification, and error analysis. The record-wise training/test split avoids same-record leakage and gives a more meaningful estimate of generalization than randomly splitting individual beats.

Balanced accuracy and macro F1 are appropriate because normal beats dominate the database and the abnormal class contains several distinct morphologies. PR-AUC complements F1 by summarizing precision across decision thresholds. The logistic baseline clarifies whether nonlinear interactions in the random forest are useful; the final model is selected a priori as the random forest rather than chosen using test performance.

Detection errors propagate into classification. A missed expert beat removes a possible training example. A false detected peak near a true beat may be matched, while a distant false peak remains unmatched and does not enter classification. Beat windows near record edges are excluded because a complete morphology segment is unavailable.

The binary grouping also makes interpretation difficult: supraventricular ectopy, ventricular ectopy, and fusion beats have different mechanisms and frequencies. Combining them increases abnormal-class heterogeneity and may reduce performance compared with beat-type-specific analysis.

# 6. Limitations

Only the first ECG channel is used. The Pan-Tompkins parameters are fixed after training-set design and are not adapted to every individual recording. The detector can mistake unusual T waves or peaked artifacts for QRS complexes. Feature engineering is deliberately compact and does not include wavelet, interval-template, or deep representation features.

The MIT-BIH database contains a limited number of subjects and reflects specific recording equipment and historical clinical populations. The project performs no external validation, calibration analysis, or clinical outcome assessment. Results describe the public benchmark only and must not be interpreted as evidence of clinical safety or effectiveness.

# 7. Conclusion

This project completed a reproducible, record-wise ECG heartbeat classification experiment using the MIT-BIH Arrhythmia Database. It combines 0.5-40 Hz zero-phase filtering, Pan-Tompkins detection, one-to-one annotation matching, normalized beat morphology, RR-interval features, logistic regression, and random forest classification. The final random forest achieved macro F1 {_fmt(rf['macro_f1'])}, balanced accuracy {_fmt(rf['balanced_accuracy'])}, and PR-AUC {_fmt(rf['pr_auc'])} on the held-out records.

Future improvements include multi-lead fusion, beat-type-specific labels, signal-quality assessment, adaptive threshold searchback, and external validation on other ECG datasets. The complete code, configuration, generated metrics, and figures are available in the public repository listed on the cover page.

# References

1. Moody G B, Mark R G. The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in Medicine and Biology Magazine*, 2001, 20(3): 45-50.
2. Pan J, Tompkins W J. A real-time QRS detection algorithm. *IEEE Transactions on Biomedical Engineering*, 1985, 32(3): 230-236.
3. Goldberger A L, Amaral L A N, Glass L, et al. PhysioBank, PhysioToolkit, and PhysioNet: components of a new research resource for complex physiologic signals. *Circulation*, 2000, 101(23): e215-e220.
4. Pedregosa F, Varoquaux G, Gramfort A, et al. Scikit-learn: machine learning in Python. *Journal of Machine Learning Research*, 2011, 12: 2825-2830.
5. Virtanen P, Gommers R, Oliphant T E, et al. SciPy 1.0: fundamental algorithms for scientific computing in Python. *Nature Methods*, 2020, 17: 261-272.

# Reproducibility statement

The random seed, record identifiers, preprocessing settings, model hyperparameters, and output locations are defined in configs/default.yaml. Raw data are downloaded from PhysioNet and excluded from version control. Running python -m ecgcourse train-evaluate regenerates all metrics and figures. Running python -m ecgcourse build-documents regenerates this report and the README PDF from the generated results.
"""
    destination.write_text(report, encoding="utf-8")
    return report


def build_documents(config_path: str | Path | None = None) -> Dict[str, str]:
    """Build both required English PDFs from generated results and README.md."""
    config = load_config(config_path)
    artifacts = Path(config["paths"]["artifacts_dir"])
    reports = Path(config["paths"]["reports_dir"])
    results_path = artifacts / "results.json"
    if not results_path.is_file():
        raise FileNotFoundError(
            "results.json was not found. Run train-evaluate before build-documents."
        )
    results = json.loads(results_path.read_text(encoding="utf-8"))

    source_dir = artifacts / "report_source"
    source_dir.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)

    report_markdown_path = source_dir / "ECG_Beat_Classification_Report.md"
    build_course_report_markdown(config, results, report_markdown_path)
    report_pdf = reports / "ECG_Beat_Classification_Report.pdf"
    markdown_to_pdf(
        report_markdown_path,
        report_pdf,
        config["project"]["title"],
    )

    readme_path = PROJECT_ROOT / "README.md"
    readme_pdf = reports / "README_Code_Documentation.pdf"
    markdown_to_pdf(readme_path, readme_pdf, "Code Documentation and README")

    shutil.copy2(report_markdown_path, reports / "ECG_Beat_Classification_Report.md")
    return {
        "course_report_pdf": str(report_pdf),
        "readme_pdf": str(readme_pdf),
        "course_report_markdown": str(reports / "ECG_Beat_Classification_Report.md"),
    }
