import io
import json
import sys
import zipfile
from pathlib import Path

import pandas as pd
from pypdf import PdfReader, PdfWriter
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle


ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
OUTPUT = Path(sys.argv[1])
OUTPUT.mkdir(parents=True, exist_ok=True)
DATA = json.loads((REPORTS / "course_checks.json").read_text())
WIDTH, HEIGHT = 960, 540
INK = colors.HexColor("#182537")
BLUE = colors.HexColor("#234E99")
TEAL = colors.HexColor("#116B70")
MUTED = colors.HexColor("#506077")
LINE = colors.HexColor("#D8E2EF")
PALE = colors.HexColor("#EFF5FB")
WHITE = colors.white
MAIN = OUTPUT / "Team-Maple001-Main-Report.pdf"
APPENDIX = OUTPUT / "Team-Maple001-Appendix.pdf"
doc = canvas.Canvas(str(MAIN), pagesize=(WIDTH, HEIGHT))
doc.setTitle("Can Customer History Improve Promotional Email Targeting?")
doc.setAuthor("Team Maple001")


def paragraph(text, x, top, width, size=16, color=INK, bold=False, leading=None):
    style = ParagraphStyle("body", fontName="Helvetica-Bold" if bold else "Helvetica",
                           fontSize=size, leading=leading or size * 1.3, textColor=color)
    item = Paragraph(text, style)
    _, height = item.wrap(width, HEIGHT)
    if top + height > 504:
        raise ValueError(f"Text outside body: {text[:45]}")
    item.drawOn(doc, x, HEIGHT - top - height)
    return top + height


def rectangle(x, top, width, height, fill):
    doc.setFillColor(fill)
    doc.rect(x, HEIGHT - top - height, width, height, fill=1, stroke=0)


def base(number, section, title, speaker="", duration="", total=10):
    rectangle(0, 0, WIDTH, 6, BLUE)
    paragraph(section.upper(), 48, 22, 640, 10, BLUE, True)
    if speaker:
        paragraph(f"{speaker}  |  {duration}", 740, 22, 175, 10, MUTED)
    paragraph(title, 48, 43, 864, 30, INK, True, 36)
    doc.setStrokeColor(LINE)
    doc.line(48, 31, 912, 31)
    doc.setFont("Helvetica", 10)
    doc.setFillColor(MUTED)
    doc.drawString(48, 16, "DSC5001  |  Team Maple001  |  Email targeting")
    doc.drawRightString(912, 16, f"{number} / {total}")


def label(text, x, top, width):
    return paragraph(text, x, top, width, 15, BLUE, True)


def callout(text, top=433, height=54):
    rectangle(48, top, 864, height, PALE)
    paragraph(text, 64, top + 9, 832, 15)


def picture(name, x, top, width, height):
    image = ImageReader(str(REPORTS / "figures" / name))
    original_w, original_h = image.getSize()
    scale = min(width / original_w, height / original_h)
    actual_w, actual_h = original_w * scale, original_h * scale
    doc.drawImage(image, x + (width - actual_w) / 2, HEIGHT - top - actual_h,
                  actual_w, actual_h, mask="auto")


def table(rows, widths, x, top, size=13, padding=8):
    values = []
    for index, row in enumerate(rows):
        style = ParagraphStyle("cell", fontName="Helvetica-Bold" if not index else "Helvetica",
                               fontSize=size, leading=size * 1.2,
                               textColor=WHITE if not index else INK)
        values.append([Paragraph(str(cell), style) for cell in row])
    item = Table(values, colWidths=widths)
    item.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), BLUE),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [PALE, WHITE]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), padding),
        ("BOTTOMPADDING", (0, 0), (-1, -1), padding),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
    ]))
    _, height = item.wrap(WIDTH, HEIGHT)
    if top + height > 504:
        raise ValueError(f"Table outside body: {rows[0]}")
    item.drawOn(doc, x, HEIGHT - top - height)
    return top + height


def bars(values, x, top, width, height, max_value, formatter):
    each = height / len(values)
    for index, (name, value) in enumerate(values):
        y = top + index * each
        paragraph(name, x, y, width, 13)
        bar_width = (width - 74) * value / max_value
        rectangle(x, y + 23, bar_width, 13, TEAL if index else BLUE)
        paragraph(formatter(value), x + bar_width + 7, y + 19, 65, 12, MUTED)


base(1, "DSC5001  |  Statistical Machine Learning I  |  Project Report",
     "Can customer history improve<br/>promotional email targeting?")
paragraph("A time-based comparison of context, customer history, and recent event sequences",
          49, 135, 790, 19, MUTED)
table([["Member", "UID", "Member", "UID"],
       ["ZHANG Tiankuo", "60300288", "LIU Fengqiong", "60951466"],
       ["ZU Zeyuan", "60219542", "ZHOU Liangpu", "60933701"],
       ["MENG Quanlin", "61061314", "", ""]],
      [233, 144, 233, 144], 48, 213, 15, 12)
paragraph("Team Maple001  |  19 Nov 2026", 48, 392, 780, 17, BLUE, True)
doc.showPage()

base(2, "Motivation and research questions", "A fixed contact budget makes ranking matter",
     "ZHANG Tiankuo", "0:45")
label("The decision", 48, 114, 410)
paragraph("An email campaign manager can contact only a fraction of eligible recipients. "
          "Which customers should be prioritised?", 48, 146, 405, 19)
label("What we do not know", 48, 232, 410)
paragraph("Campaign details describe the email, not the individual. Customer history may help, "
          "but it is unclear whether a richer sequence model improves on a simple historical score.",
          48, 264, 405, 17)
for index, (question, content) in enumerate([
    ("RQ1 / Context", "Can campaign and calendar information beat a constant score?"),
    ("RQ2 / History", "Does adding customer history improve ranking under the same algorithm and split?"),
    ("RQ3 / Budget", "At 10%, 20% and 30% capacity, how many observed clicks can each ranking recover?"),
]):
    top = 107 + index * 108
    rectangle(494, top, 418, 93, PALE)
    label(question, 512, top + 12, 380)
    paragraph(content, 512, top + 37, 378, 15)
callout("<b>V1</b> tests whether history is useful. <b>V2</b> tests how much complexity is warranted.", 443, 38)
doc.showPage()

base(3, "Data and cleaning", "595,246 first sends form the analysis sample", "ZHANG Tiankuo", "0:45")
label("REES46 Direct Messaging, 2021-2023", 48, 108, 382)
paragraph('<link href="https://rees46.com/en/datasets" color="#234E99">Publisher archive</link> / '
          '<link href="https://www.kaggle.com/datasets/mkechinov/direct-messaging" color="#234E99">dataset documentation</link>'
          " (accessed 5 Nov 2026).<br/>Analysis sends: 19 May 2021 to 14 Apr 2023.",
          48, 136, 387, 14)
paragraph("<b>Unit:</b> one customer and bulk email campaign, keeping the first send.<br/><br/>"
          "<b>Target:</b> recorded first click within seven days of that send.<br/><br/>"
          "<b>Predictors:</b> campaign metadata, calendar context, and prior contact or engagement.",
          48, 211, 392, 15)
table([["Cleaning step", "Removed", "Rows left"],
       ["All email for hash-sampled customers", "-", "670,636"],
       ["Keep bulk email", "65,188", "605,448"],
       ["Drop missing send time or keys", "146", "605,302"],
       ["Keep the first send per pair", "1,043", "604,259"],
       ["Drop clicks timestamped before send", "0", "604,259"],
       ["Require a fully observed 7-day window", "9,013", "595,246"]],
      [288, 80, 95], 449, 108)
callout("The 24-day demo was too short for history building. We retained all available emails for "
        "hash-sampled customers; only bulk emails are prediction targets.", 432, 55)
doc.showPage()

base(4, "Exploratory analysis", "Clicks are rare, but past engagement separates recipients",
     "ZHANG Tiankuo", "0:45")
label("Positive label rate", 48, 116, 393)
label("Development click rate by prior clicks", 495, 116, 417)
bars(list(DATA["eda_rate"].items()), 48, 158, 381, 117,
     max(DATA["eda_rate"].values()) * 1.05, lambda value: f"{value:.2%}")
groups = DATA["eda_history"]
bars([(f"{key} prior clicks  (n = {value['size']:,})", value["mean"])
      for key, value in groups.items()], 495, 158, 398, 188,
     max(value["mean"] for value in groups.values()) * 1.05, lambda value: f"{value:.2%}")
paragraph("Accuracy would reward predicting no click. We use average precision (AP) "
          "as the primary ranking metric.", 48, 371, 392, 15)
paragraph("The development-period association motivates an explicit test of customer history. "
          "It does not establish a causal effect.", 495, 371, 417, 15)
paragraph("Bars start at zero; scales differ by panel. Development bars use eligible training rows; "
          "the holdout rate is displayed for context, not tuning.", 48, 461, 860, 12, MUTED)
doc.showPage()

base(5, "Model and validation design", "Compare models on matched time splits and budgets",
     "ZU Zeyuan", "0:50")
for index, (title, content) in enumerate([
    ("Baseline", "A constant score from training click prevalence. Random selection is the capacity benchmark."),
    ("V1 / Feature test", "L2 logistic regression, random forest and histogram boosting compare context only (A) with context plus history (B)."),
    ("V2 / Complexity test", "Smoothed rate, mean pooling and GRU. Pool and GRU see the same context, summaries and 32 recent events."),
]):
    x = 48 + index * 292
    rectangle(x, 113, 280, 136, PALE)
    label(title, x + 13, 125, 253)
    paragraph(content, x + 13, 156, 253, 15)
label("Campaign-based time split", 48, 276, 840)
rectangle(48, 308, 680, 38, BLUE)
rectangle(733, 308, 179, 38, TEAL)
paragraph("Development: 309 campaigns / three expanding validation folds", 61, 316, 660, 14, WHITE, True)
paragraph("Holdout: 78 campaigns", 744, 316, 160, 13, WHITE, True)
paragraph("The first 30 days build history only. Event time must precede campaign first send; "
          "training labels need seven days to mature. V1 chooses settings by mean development AP "
          "across A and B; V2 early-stops on a separate campaign-based development split.",
          48, 365, 862, 15)
paragraph("Seed: 20261105. The same holdout was inspected before implementation corrections; "
          "this is a corrected rerun, not a new blind test.", 48, 452, 864, 13, MUTED)
doc.showPage()

base(6, "Interpretable models", "Logistic regression confirms the value of history",
     "ZU Zeyuan", "0:40")
summary = pd.read_csv(REPORTS / "results_lr_coefficients.csv").set_index("feature")
terms = [("Historical open rate", "hist_open_rate"), ("Historical click count", "hist_click_count"),
         ("Historical click rate", "hist_click_rate"), ("Emails in prior 30 days", "hist_emails_30d"),
         ("Historical open count", "hist_open_count")]
label("Selected signed coefficients in Set B", 48, 109, 510)
doc.setStrokeColor(LINE)
doc.line(385, 182, 385, 390)
for index, (name, key) in enumerate(terms):
    value = float(summary.loc["num__" + key, "coefficient"])
    y = 150 + index * 43
    paragraph(name, 48, y, 225, 14)
    extent = value * 230
    rectangle(min(385, 385 + extent), y + 2, abs(extent), 14, TEAL if value > 0 else BLUE)
    paragraph(f"{value:+.2f}", 517, y, 60, 13, MUTED)
label("Holdout AP", 609, 113, 303)
table([["Score", "AP"], ["Training-rate constant", "0.0064"],
       ["Logistic / context only", "0.0055"], ["Logistic / plus history", "0.0840"]],
      [216, 85], 609, 141, 13, 10)
paragraph("Coefficients describe associations conditional on other inputs. Count and rate for the "
          "same event can be correlated; the negative open-count coefficient is not a causal claim.",
          48, 382, 864, 15)
callout("A one-standard-deviation increase in historical open rate corresponds to about "
        "1.64 times the fitted odds, holding the other logistic inputs fixed.", 445, 49)
doc.showPage()

base(7, "Model comparison", "Set B improves ranking across all V1 models",
     "MENG Quanlin", "0:55")
settings = {"constant": "-", "LR-A": "C = 0.01", "LR-B": "C = 0.01",
            "RF-B": "300 trees; min leaf 20", "HGB-B": "300 iterations; rate 0.05"}
metric_rows = [["Model", "Setting", "Dev AP: mean ± SD", "Holdout AP [95% interval]", "Fit + score"]]
for name, mean, sd, point, (lower, upper), elapsed in DATA["metrics"]:
    title = "Constant" if name == "constant" else name
    metric_rows.append([title, settings[name], f"{mean:.4f} ± {sd:.4f}",
                        f"{point:.4f} [{lower:.4f}, {upper:.4f}]",
                        "-" if name == "constant" else f"{elapsed:.1f} s"])
table(metric_rows, [104, 211, 171, 256, 122], 48, 105, 13, 7)
paragraph("Intervals hold fitted scores fixed and resample the 21 campaign-start weeks (1,000 draws). "
          "Development SD is descriptive across three folds. Times are from one local rerun.",
          48, 304, 864, 12, MUTED)
label("V2 extension / overall AP vs. budget", 48, 353, 864)
paragraph("Rule <b>0.0866</b>  |  Pool <b>0.0943</b>  |  GRU <b>0.1037</b>. At 10% capacity, they recover "
          "<b>688 / 714 / 725</b> observed clicks, respectively. V2 uses development early stopping, "
          "not V1 cross-validation; its AP figures here are descriptive.", 48, 381, 864, 15)
callout("RF-B has the largest V1 point AP, but the Set B intervals overlap. Holdout AP gains "
        "from adding history: +0.0785 (LR), +0.0824 (RF), and +0.0713 (HGB).", 443, 51)
doc.showPage()

base(8, "Model interpretation", "Past engagement carries more signal than contact volume",
     "LIU Fengqiong", "0:55")
label("Sensitivity to permuting a feature group", 48, 109, 411)
importance = sorted(DATA["importance"].items(), key=lambda pair: pair[1], reverse=True)
bars(importance, 48, 147, 395, 181, max(DATA["importance"].values()) * 1.1,
     lambda value: f"{value:.3f} AP")
paragraph("Mean loss of LR-B holdout AP over four shuffles per group. Related inputs within a "
          "group move together; correlated groups can share signal.", 48, 350, 395, 14)
label("Model response to historical open rate", 493, 109, 416)
curve = DATA["response"]
curve_rows = [["Open rate set to", "Mean fitted score"]] + [
    [f"{x:.0%}", f"{y:.2%}"] for x, y in curve]
table(curve_rows, [179, 237], 493, 143, 13, 6)
paragraph("Each row replaces open rate for every holdout record and leaves other inputs fixed. "
          "Some combinations may be uncommon in practice.", 493, 350, 416, 14)
callout("These checks describe the fitted model, not how a customer would respond if their "
        "historical engagement could be changed.", 439, 49)
doc.showPage()

base(9, "Sensitivity and subgroup checks", "History holds up; sequence gains remain uncertain",
     "LIU Fengqiong", "0:40")
label("RF-B at 10% capacity", 48, 126, 431)
checks = DATA["robustness"]
rows = [["Evaluation subset", "Campaigns", "RF-B hits", "Random exp."]]
for name, (count, hits, expected, k) in checks.items():
    rows.append([name.replace("Campaigns with at least", "At least"), count, hits, f"{expected:.1f}"])
table(rows, [178, 80, 74, 89], 48, 150, 11, 8)
paragraph("The early/late halves are ordered by campaign start. The alternative filter excludes "
          "campaigns with fewer than 100 recorded recipients; models and per-campaign budgets are unchanged.",
          48, 315, 418, 14)
picture("v2_gap.png", 496, 127, 415, 275)
callout("RF-B exceeds random expectation in both time halves and after the filter. "
        "For GRU vs Pool, the paired activity-mean precision interval includes zero at every capacity.", 435, 55)
doc.showPage()

base(10, "Conclusions and recommendations", "Use customer history; benchmark complexity",
     "ZHOU Liangpu", "0:50")
label("Answers", 48, 115, 465)
paragraph("<b>RQ1:</b> Context alone ranked weakly: AP 0.0055-0.0068 vs 0.0064 for the constant.<br/><br/>"
          "<b>RQ2:</b> History improved all V1 models. RF rose from 0.0067 to 0.0890 AP.<br/><br/>"
          "<b>RQ3:</b> At 10% capacity, RF-B recovered 707 of 1,228 observed clicks vs 123 expected at random. "
          "GRU recovered 725, but its activity-level advantage over Pool was uncertain.",
          48, 147, 470, 15)
label("Recommendations", 558, 115, 349)
paragraph("Use pre-send engagement history. Keep the smoothed rate as a low-cost benchmark; "
          "adopt a more complex ranker only if it improves the metric at the operating budget.",
          558, 147, 348, 15)
label("Limits and next step", 558, 266, 348)
paragraph("One retailer, recorded recipients only, and no subject or body text. "
          "Recovered clicks are not incremental clicks. Validate in a new time period before deployment.",
          558, 296, 348, 15)
rectangle(48, 353, 468, 100, PALE)
paragraph("57.6%", 63, 365, 179, 32, BLUE, True)
paragraph("of all recorded clicks recovered by RF-B at the 10% contact budget.",
          213, 370, 280, 16)
paragraph("Source and reproduction:<br/><b>Team-Maple001-Appendix.pdf</b>", 558, 434, 348, 13, MUTED)
doc.showPage()
doc.save()


project = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT
payload = io.BytesIO()
with zipfile.ZipFile(payload, "w", zipfile.ZIP_DEFLATED) as archive:
    for directory in ("src", "scripts", "tests", "docs"):
        for file in (project / directory).rglob("*"):
            if file.is_file() and "__pycache__" not in file.parts and file.name != "course_checks.py":
                archive.write(file, file.relative_to(project))
    for name in ("README.md", "CODE_APPENDIX.md", "environment.yml", "requirements.txt"):
        archive.write(project / name, name)
    for pattern in ("results_*.csv", "course_checks.json", "*.md"):
        for file in REPORTS.glob(pattern):
            if not file.stem.endswith("_decay"):
                archive.write(file, Path("reports") / file.name)
    archive.write(ROOT / "src/course_checks.py", "src/course_checks.py")
    archive.write(ROOT / "build_course_report.py", "build_course_report.py")
    for file in (REPORTS / "figures").glob("*.png"):
        archive.write(file, Path("reports/figures") / file.name)

memory = io.BytesIO()
doc = canvas.Canvas(memory, pagesize=(WIDTH, HEIGHT))
doc.setTitle("Team Maple001 Project Code Appendix")
base(1, "DSC5001  |  Statistical Machine Learning I", "Code appendix and reproducibility", total=1)
paragraph("The attached ZIP contains the exact project snapshot, supplemental analyses and figure inputs. "
          "Open this PDF in a viewer that supports file attachments to extract <b>Team-Maple001-Source.zip</b>. "
          "Raw data and model weights are not included.", 48, 105, 858, 15)
table([["Report content", "Source or command"],
       ["Data labels and cleaning", "src.sample_full_archive, src.prepare_data, src.audit_data"],
       ["Time cutoffs, splits, V1 models", "src.features, src.split, src.models, src.run_experiments"],
       ["Selection comparisons and coefficients", "src.evaluate, src.report_v1"],
       ["Model scores, development EDA, and sensitivity checks", "python -m src.course_checks (after V1)"],
       ["Event history and V2 models", "src.sequences, src.models_v2, python -m src.train_v2"],
       ["Figures and PDF", "src.plot_report; python build_course_report.py output"]],
      [387, 477], 48, 178, 13, 7)
paragraph("Follow README.md to prepare both Parquet files and rerun the experiments. "
          "The archive includes the figure inputs and summary CSVs to inspect without training. "
          "Build the two PDFs using the included Python builder with pandas, ReportLab and pypdf.",
          48, 443, 864, 13, MUTED)
doc.showPage()
doc.save()
writer = PdfWriter(clone_from=PdfReader(memory))
writer.add_attachment("Team-Maple001-Source.zip", payload.getvalue())
with APPENDIX.open("wb") as file:
    writer.write(file)
