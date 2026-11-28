import json
import os
import sys
from functools import lru_cache
from itertools import groupby
from pathlib import Path

import pandas as pd
import reportlab
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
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
     "Can customer history improve<br/>promotional email targeting?", "ZHANG Tiankuo", "0:20")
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
     "ZHANG Tiankuo", "1:10")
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
callout("We test whether customer history helps and whether recent-event models improve on a simple rule.", 443, 38)
doc.showPage()

base(3, "Data and cleaning", "595,246 first sends form the analysis sample", "ZU Zeyuan", "0:50")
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
     "ZU Zeyuan", "0:40")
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
     "MENG Quanlin", "0:50")
for index, (title, content) in enumerate([
    ("Baseline", "A constant score from training click prevalence. Random selection is the capacity benchmark."),
    ("Context vs. customer history", "L2 logistic regression, random forest and histogram boosting compare context only (A) with context plus history (B)."),
    ("Simple rule vs. event models", "Smoothed rate, mean pooling and GRU. Pool and GRU see the same context, summaries and 32 recent events."),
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
          "training labels need seven days to mature. Tabular models use mean validation AP across "
          "A and B for tuning. Pool and GRU use a later development subset for early stopping.",
          48, 365, 862, 15)
doc.showPage()

base(6, "Interpretable models", "Logistic regression confirms the value of history",
     "MENG Quanlin", "0:40")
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

base(7, "Model comparison", "Customer history improves ranking across models",
     "LIU Fengqiong", "0:50")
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
label("Historical rule and recent-event models", 48, 353, 864)
paragraph("Rule <b>0.0866</b>  |  Pool <b>0.0943</b>  |  GRU <b>0.1037</b>. At 10% capacity, they recover "
          "<b>688 / 714 / 725</b> observed clicks, respectively. All three scores are evaluated on "
          "the same test campaigns as the tabular models.", 48, 381, 864, 15)
callout("RF-B has the highest AP among tabular models, but the Set B intervals overlap. Holdout AP gains "
        "from adding history: +0.0785 (LR), +0.0824 (RF), and +0.0713 (HGB).", 443, 51)
doc.showPage()

base(8, "Model interpretation", "Past engagement carries more signal than contact volume",
     "LIU Fengqiong", "0:40")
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
     "ZHOU Liangpu", "0:45")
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
     "ZHOU Liangpu", "0:45")
label("Answers", 48, 115, 465)
paragraph("<b>RQ1:</b> Context alone ranked weakly: AP 0.0055-0.0068 vs 0.0064 for the constant.<br/><br/>"
          "<b>RQ2:</b> Adding history improved all three tabular models. RF rose from 0.0067 to 0.0890 AP.<br/><br/>"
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


def appendix_sources(project):
    sources = {
        file.relative_to(project).as_posix(): file
        for directory, pattern in (("src", "*.py"), ("scripts", "*.sh"), ("tests", "*.py"))
        for file in sorted((project / directory).rglob(pattern))
    }
    sources["src/course_checks.py"] = ROOT / "src/course_checks.py"
    sources["build_course_report.py"] = Path(__file__).resolve()
    for name in ("environment.yml", "requirements.txt"):
        sources[name] = project / name
    return sources


def register_code_fonts():
    override = os.environ.get("APPENDIX_UNICODE_FONT")
    candidates = [Path(override)] if override else [
        Path("/Applications/Microsoft Word.app/Contents/Resources/DFonts/Deng.ttf"),
        Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
        Path("C:/Windows/Fonts/Deng.ttf"),
    ]
    unicode_path = next((path for path in candidates if path.is_file()), None)
    if unicode_path is None:
        raise RuntimeError("Set APPENDIX_UNICODE_FONT to a TrueType font with Chinese glyphs")
    pdfmetrics.registerFont(TTFont("CodeUnicode", str(unicode_path)))
    vera = Path(reportlab.__file__).resolve().parent / "fonts" / "Vera.ttf"
    pdfmetrics.registerFont(TTFont("CodeSymbols", str(vera)))


CODE_WIDTH, CODE_HEIGHT = 792, 612
CODE_MARGIN, CODE_GAP, CODE_GUTTER = 32, 18, 26
CODE_COLUMN = (CODE_WIDTH - 2 * CODE_MARGIN - CODE_GAP) / 2
CODE_SIZE, CODE_LEADING = 8.2, 9.2
CODE_TOP, CODE_ROWS = 526, 53


@lru_cache(maxsize=None)
def glyph_font(character):
    if " " <= character <= "~":
        return "Courier"
    for name in ("CodeUnicode", "CodeSymbols"):
        if ord(character) in pdfmetrics.getFont(name).face.charToGlyph:
            return name
    raise ValueError(f"Missing font glyph for {character!r} (U+{ord(character):04X})")


@lru_cache(maxsize=None)
def glyph_width(character):
    return pdfmetrics.stringWidth(character, glyph_font(character), CODE_SIZE)


def code_rows(source):
    rows = []
    for number, line in enumerate(source.splitlines(), start=1):
        text = line.expandtabs(4)
        start, width = 0, 0
        for position, character in enumerate(text):
            next_width = glyph_width(character)
            if width + next_width > CODE_COLUMN - CODE_GUTTER - 2:
                rows.append((number if start == 0 else None, text[start:position]))
                start, width = position, 0
            width += next_width
        rows.append((number if start == 0 else None, text[start:]))
    return rows or [(None, "")]


def layout_code_columns(listings):
    columns, source_pages = [], []
    column, used = [], 0
    for index, (name, rows) in enumerate(listings):
        offset = 0
        while offset < len(rows):
            if CODE_ROWS - used < 3:
                columns.append(column)
                column, used = [], 0
            if offset == 0:
                source_pages.append(3 + len(columns) // 2)
            size = min(len(rows) - offset, CODE_ROWS - used - 1)
            column.append((index, name, offset == 0, rows[offset:offset + size]))
            offset += size
            used += size + 1
    if column:
        columns.append(column)
    return columns, source_pages


def code_frame(pdf, page, total, title, subtitle):
    pdf.setPageSize((CODE_WIDTH, CODE_HEIGHT))
    left, right = CODE_MARGIN, CODE_WIDTH - CODE_MARGIN
    pdf.setFillColor(BLUE)
    pdf.rect(0, CODE_HEIGHT - 6, CODE_WIDTH, 6, fill=1, stroke=0)
    pdf.setFont("Helvetica-Bold", 9)
    pdf.drawString(left, 586, "DSC5001  |  TEAM MAPLE001  |  CODE APPENDIX")
    pdf.setFillColor(INK)
    pdf.setFont("Helvetica-Bold", 17)
    pdf.drawString(left, 560, title)
    pdf.setFillColor(MUTED)
    pdf.setFont("Helvetica", 9)
    pdf.drawString(left, 543, subtitle)
    pdf.setStrokeColor(LINE)
    pdf.line(left, 536, right, 536)
    pdf.line(left, 34, right, 34)
    pdf.drawRightString(right, 20, f"{page} / {total}")


def draw_source_index(pdf, listings, source_pages, total):
    code_frame(pdf, 2, total, "Source file index", "Click a filename to open its listing.")
    pdf.bookmarkPage("source-index")
    pdf.addOutlineEntry("Source file index", "source-index")
    half = (len(listings) + 1) // 2
    for index, ((name, _), start_page) in enumerate(zip(listings, source_pages)):
        column, row = divmod(index, half)
        x = CODE_MARGIN + column * (CODE_COLUMN + CODE_GAP)
        y = 510 - row * 29
        if row % 2 == 0:
            pdf.setFillColor(PALE)
            pdf.rect(x, y - 7, CODE_COLUMN, 22, fill=1, stroke=0)
        pdf.setFont("Courier", 11)
        pdf.setFillColor(INK)
        pdf.drawString(x + 10, y, name)
        pdf.setFont("Helvetica", 10)
        pdf.drawRightString(x + CODE_COLUMN - 10, y, str(start_page))
        pdf.linkRect("", f"source-{index}", (x, y - 7, x + CODE_COLUMN, y + 15), thickness=0)
    pdf.showPage()


def draw_code_listings(pdf, columns, total):
    for start in range(0, len(columns), 2):
        page = 3 + start // 2
        code_frame(pdf, page, total, "Source listings",
                   "Read left column, then right. Unnumbered rows continue a long line.")
        for position, column in enumerate(columns[start:start + 2]):
            left = CODE_MARGIN + position * (CODE_COLUMN + CODE_GAP)
            gutter = left + CODE_GUTTER
            pdf.setStrokeColor(LINE)
            pdf.line(gutter - 4, 44, gutter - 4, CODE_TOP + 5)
            y = CODE_TOP
            for index, name, first, rows in column:
                if first:
                    pdf.bookmarkPage(f"source-{index}", fit="XYZ", left=left, top=y + 10, zoom=0)
                    pdf.addOutlineEntry(name, f"source-{index}", level=1)
                pdf.setFillColor(PALE)
                pdf.rect(left, y - 2, CODE_COLUMN, CODE_LEADING, fill=1, stroke=0)
                pdf.setFont("Helvetica-Bold", 8.4)
                pdf.setFillColor(BLUE)
                pdf.drawString(left + 4, y, name if first else f"{name}  (continued)")
                y -= CODE_LEADING
                for number, line in rows:
                    if number is not None:
                        pdf.setFont("Courier", CODE_SIZE)
                        pdf.setFillColor(MUTED)
                        pdf.drawRightString(gutter - 8, y, str(number))
                    pdf.setFillColor(INK)
                    x = gutter
                    for font, characters in groupby(line, key=glyph_font):
                        part = "".join(characters)
                        pdf.setFont(font, CODE_SIZE)
                        pdf.drawString(x, y, part)
                        x += pdfmetrics.stringWidth(part, font, CODE_SIZE)
                    y -= CODE_LEADING
        pdf.setFont("Helvetica", 9)
        pdf.setFillColor(BLUE)
        pdf.drawString(CODE_MARGIN, 20, "Source file index")
        pdf.linkRect("", "source-index", (CODE_MARGIN, 17, 110, 32), thickness=0)
        pdf.showPage()


project = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT
sources = appendix_sources(project)
register_code_fonts()
listings = [(name, code_rows(path.read_text(encoding="utf-8"))) for name, path in sources.items()]
columns, source_pages = layout_code_columns(listings)
total_pages = 2 + (len(columns) + 1) // 2
doc = canvas.Canvas(str(APPENDIX), pagesize=(WIDTH, HEIGHT))
doc.setTitle("Team Maple001 Project Code Appendix")
base(1, "DSC5001  |  Statistical Machine Learning I", "Code appendix and reproducibility", total=total_pages)
doc.bookmarkPage("appendix-overview")
doc.addOutlineEntry("Reproducibility overview", "appendix-overview")
paragraph(f"Pages 3-{total_pages} list all {len(sources)} source and configuration files with line numbers. "
          "Use the file index on page 2 to jump to a listing, or the PDF bookmarks to browse the files.",
          48, 105, 858, 15)
paragraph('GitHub repository: <link href="https://github.com/ztk1111/dsc5001-project" '
          'color="#234E99">github.com/ztk1111/dsc5001-project</link>', 48, 153, 858, 14)
table([["Report content", "Source or command"],
       ["Data labels and cleaning", "src.sample_full_archive, src.prepare_data, src.audit_data"],
       ["Time cutoffs, splits, tabular models", "src.features, src.split, src.models, src.run_experiments"],
       ["Selection comparisons and coefficients", "src.evaluate, src.report_v1"],
       ["Model scores, development EDA, and sensitivity checks", "python -m src.course_checks (after tabular models)"],
       ["Event history and sequence models", "src.sequences, src.models_v2, python -m src.train_v2"],
       ["Figures and PDF", "src.plot_report; python build_course_report.py output"]],
      [387, 477], 48, 178, 13, 7)
paragraph("Follow the project README.md to prepare both Parquet files and rerun the experiments. "
          "The report builder uses pandas and ReportLab. Set APPENDIX_UNICODE_FONT if needed "
          "to select a TrueType font for Chinese comments.",
          48, 443, 864, 13, MUTED)
doc.showPage()
draw_source_index(doc, listings, source_pages, total_pages)
draw_code_listings(doc, columns, total_pages)
doc.save()
