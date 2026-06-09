"""
Build Mohammed's CV/VLM interview-prep PDF.

Creates: docs/CV_Models_Interview_Guide.pdf

A short, tip-focused interview guide. Written in very simple English.
"""

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, mm
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)


# ── styling ──────────────────────────────────────────────────────────────────
NAVY = colors.HexColor("#0B2545")
ACCENT = colors.HexColor("#1F6FEB")
SOFT_GRAY = colors.HexColor("#F2F4F7")
DARK_GRAY = colors.HexColor("#374151")
ROW_ALT = colors.HexColor("#F8FAFC")
GREEN = colors.HexColor("#15803D")
TIP_BG = colors.HexColor("#FFF8E1")
TIP_BORDER = colors.HexColor("#E0A800")

styles = getSampleStyleSheet()

title_style = ParagraphStyle(
    "Title", parent=styles["Title"], fontName="Helvetica-Bold",
    fontSize=24, textColor=NAVY, leading=28, alignment=TA_CENTER, spaceAfter=10,
)
subtitle_style = ParagraphStyle(
    "Subtitle", parent=styles["Normal"], fontName="Helvetica",
    fontSize=12, textColor=DARK_GRAY, alignment=TA_CENTER, spaceAfter=18,
)
h1 = ParagraphStyle(
    "H1", parent=styles["Heading1"], fontName="Helvetica-Bold",
    fontSize=18, textColor=NAVY, leading=22, spaceBefore=16, spaceAfter=8,
)
h2 = ParagraphStyle(
    "H2", parent=styles["Heading2"], fontName="Helvetica-Bold",
    fontSize=13, textColor=ACCENT, leading=17, spaceBefore=10, spaceAfter=5,
)
h3 = ParagraphStyle(
    "H3", parent=styles["Heading3"], fontName="Helvetica-Bold",
    fontSize=11, textColor=NAVY, leading=14, spaceBefore=6, spaceAfter=3,
)
body = ParagraphStyle(
    "Body", parent=styles["BodyText"], fontName="Helvetica",
    fontSize=10.5, textColor=DARK_GRAY, leading=14, alignment=TA_JUSTIFY,
    spaceAfter=5,
)
bullet = ParagraphStyle(
    "Bullet", parent=body, leftIndent=14, bulletIndent=2, spaceAfter=3,
)
tip_para = ParagraphStyle(
    "Tip", parent=body, fontSize=10.2, leading=13.5,
    textColor=colors.HexColor("#6B4F00"),
)
small = ParagraphStyle(
    "Small", parent=body, fontSize=9.2, leading=12, textColor=DARK_GRAY,
)
table_cell = ParagraphStyle(
    "TableCell", parent=styles["Normal"], fontName="Helvetica",
    fontSize=9.5, leading=12, textColor=DARK_GRAY,
)
table_cell_bold = ParagraphStyle(
    "TableCellBold", parent=table_cell, fontName="Helvetica-Bold",
    textColor=NAVY,
)
table_header = ParagraphStyle(
    "TableHeader", parent=table_cell, fontName="Helvetica-Bold",
    textColor=colors.white, fontSize=10,
)


def P(text, style=body):
    return Paragraph(text, style)


def B(text):
    return Paragraph(f"&bull;&nbsp;&nbsp;{text}", bullet)


def make_table(rows, col_widths, header=True):
    """Build a styled table. Strings are wrapped in Paragraphs so text wraps."""
    cooked = []
    for r_idx, row in enumerate(rows):
        cooked_row = []
        for c_idx, cell in enumerate(row):
            if isinstance(cell, str):
                if header and r_idx == 0:
                    cooked_row.append(Paragraph(cell, table_header))
                elif c_idx == 0:
                    cooked_row.append(Paragraph(cell, table_cell_bold))
                else:
                    cooked_row.append(Paragraph(cell, table_cell))
            else:
                cooked_row.append(cell)
        cooked.append(cooked_row)

    t = Table(cooked, colWidths=col_widths, repeatRows=1 if header else 0)
    style = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D0D7DE")),
    ]
    if header:
        style += [
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ]
        for i in range(2, len(cooked), 2):
            style.append(("BACKGROUND", (0, i), (-1, i), ROW_ALT))
    else:
        for i in range(1, len(cooked), 2):
            style.append(("BACKGROUND", (0, i), (-1, i), ROW_ALT))
    t.setStyle(TableStyle(style))
    return t


def tip_box(text):
    """Yellow tip box."""
    inner = Paragraph(f"<b>Tip:</b> {text}", tip_para)
    t = Table([[inner]], colWidths=[17.5 * cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), TIP_BG),
        ("LINEBEFORE", (0, 0), (0, -1), 3, TIP_BORDER),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    return t


# ── header / footer ─────────────────────────────────────────────────────────
def header_footer(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(NAVY)
    canvas.rect(0, A4[1] - 8 * mm, A4[0], 8 * mm, stroke=0, fill=1)
    canvas.setFillColor(colors.white)
    canvas.setFont("Helvetica-Bold", 9)
    canvas.drawString(15 * mm, A4[1] - 5.5 * mm,
                      "CV & VLM Interview Guide  -  Mohammed Haitham Mohammed")
    canvas.drawRightString(A4[0] - 15 * mm, A4[1] - 5.5 * mm,
                           "AI / CV Engineer")
    canvas.setFillColor(DARK_GRAY)
    canvas.setFont("Helvetica", 8)
    canvas.drawString(15 * mm, 10 * mm,
                      "Prepared for: Master-Works (Nabeh) SDE-1 Computer Vision Engineer")
    canvas.drawRightString(A4[0] - 15 * mm, 10 * mm, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf(out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = BaseDocTemplate(
        str(out_path), pagesize=A4,
        leftMargin=18 * mm, rightMargin=18 * mm,
        topMargin=20 * mm, bottomMargin=18 * mm,
        title="CV & VLM Interview Guide - Mohammed Haitham",
        author="Mohammed Haitham Mohammed",
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin,
                  doc.width, doc.height, id="normal")
    doc.addPageTemplates([PageTemplate(id="all", frames=frame,
                                       onPage=header_footer)])

    story = []

    # ─── TITLE PAGE ──────────────────────────────────────────────────────────
    story.append(Spacer(1, 50))
    story.append(P("Top CV &amp; VLM Models", title_style))
    story.append(P("Short Interview Tips Guide", subtitle_style))
    story.append(Spacer(1, 6))
    story.append(P(
        "<b>By:</b> Mohammed Haitham Mohammed &nbsp;|&nbsp; AI Engineer &nbsp;|&nbsp; Cairo",
        subtitle_style,
    ))
    story.append(P(
        "<b>For:</b> Master-Works / Nabeh &mdash; SDE-1 Computer Vision Engineer (Riyadh, KSA)",
        subtitle_style,
    ))
    story.append(Spacer(1, 12))
    story.append(P(
        "This is a short guide for my interview. It uses simple words. "
        "It shows the top 5 CV models, the top 5 VLMs, my tech stack, my 4 "
        "best projects, and quick answers I can use in the room.",
        body,
    ))

    story.append(Spacer(1, 8))
    story.append(P("What is inside", h2))
    for line in [
        "1.  Top 5 Computer Vision models (and when to use each)",
        "2.  Top 5 Vision-Language models (VLMs) and where Groq fits",
        "3.  My tech stack",
        "4.  My top 4 production projects (with tech-stack tables)",
        "5.  How my work maps to the Nabeh job",
        "6.  Quick interview answers",
    ]:
        story.append(P(line, bullet))

    story.append(PageBreak())

    # ─── 1. TOP 5 CV MODELS ──────────────────────────────────────────────────
    story.append(P("1. Top 5 Computer Vision Models", h1))
    story.append(P(
        "There is no one &ldquo;best&rdquo; model. The right pick depends on "
        "the task. These are the five I reach for first.",
        body,
    ))

    cv_rows = [
        ["#", "Use case", "Best model", "Why it wins (easy words)"],
        ["1", "Object detection<br/>(boxes around things)",
         "<b>YOLOv8</b><br/>(or RT-DETR if you need more accuracy)",
         "Very fast. Easy to train. Used everywhere in real apps. "
         "Has ready Docker and ONNX exports. This is what I use in "
         "<b>AeroVision</b> and the heavy-equipment project."],
        ["2", "Segmentation<br/>(pixel-level masks)",
         "<b>SAM 2</b> (zero-shot)<br/><b>Attention U-Net</b> for medical",
         "SAM 2 can mask almost anything with no training. For medical "
         "images, U-Net with a strong encoder gives high Dice on small "
         "datasets. I used U-Net for the fetal ultrasound project."],
        ["3", "Object tracking<br/>(follow a thing across frames)",
         "<b>ByteTrack</b><br/>(or BoT-SORT)",
         "ByteTrack is simple and very strong. It handles people walking "
         "in and out of view. Easy to plug on top of YOLO."],
        ["4", "Image classification<br/>(one label per image)",
         "<b>EfficientNet v2</b><br/>(or ConvNeXt v2)",
         "Small, fast, accurate. Works very well with transfer learning "
         "on small datasets. I used this for my IEEE fruit disease paper "
         "(98.47% accuracy)."],
        ["5", "Style transfer / GANs<br/>(make new images)",
         "<b>CycleGAN</b><br/><b>ControlNet</b> (Stable Diffusion)",
         "CycleGAN turns one style into another with no paired data "
         "(summer&hairsp;to&hairsp;winter, horse&hairsp;to&hairsp;zebra). "
         "ControlNet adds full control to image generation."],
    ]
    story.append(make_table(
        cv_rows,
        col_widths=[0.7 * cm, 3.6 * cm, 4.6 * cm, 8.5 * cm],
    ))

    story.append(Spacer(1, 6))
    story.append(tip_box(
        "If the interviewer asks &ldquo;which detector do you use?&rdquo; say: "
        "<b>YOLOv8 first because it is fast and easy to ship. RT-DETR if I "
        "need more accuracy.</b> Don't list 10 models &mdash; pick one and "
        "explain why."
    ))

    story.append(Spacer(1, 8))
    story.append(P("Three quick rules I follow", h3))
    for t in [
        "<b>Start with YOLOv8.</b> If the result is good enough, ship it. "
        "Don't waste time on fancy models.",
        "<b>For small data, use transfer learning.</b> Take a pretrained "
        "model. Freeze the start. Train the end.",
        "<b>For medical or any serious domain, add Grad-CAM.</b> People trust "
        "a model when they see what it looks at.",
    ]:
        story.append(B(t))

    story.append(PageBreak())

    # ─── 2. TOP 5 VLMs ───────────────────────────────────────────────────────
    story.append(P("2. Top 5 Vision-Language Models (VLMs)", h1))
    story.append(P(
        "A VLM looks at an image (or video) and answers in normal text. "
        "You write a question, the VLM reads the image and replies. "
        "Below are the top 5 I trust today (late 2025 / early 2026).",
        body,
    ))

    vlm_rows = [
        ["#", "VLM", "Best for", "Why I pick it"],
        ["1", "<b>GPT-5 / GPT-4o</b><br/>(OpenAI)",
         "Hardest tasks. Mixed images, text, audio. Arabic OCR.",
         "Highest accuracy. Big toolkit around it. Closed and not cheap, "
         "but the safest pick when accuracy must be top."],
        ["2", "<b>Claude Sonnet 4.6 / Opus 4.7</b><br/>(Anthropic)",
         "Long PDFs, charts, tables, invoices. Document AI.",
         "Best in class for reading long documents and many pages. "
         "Opus 4.7 reads up to 1M tokens. Closed."],
        ["3", "<b>Gemini 2.5 Pro / Flash</b><br/>(Google)",
         "Long video (hours), audio + image together.",
         "Native video support. Huge context. Flash is cheap. "
         "Good if you live inside Google Cloud."],
        ["4", "<b>Llama 4 Scout</b> on <b>Groq</b><br/>(Meta + Groq)",
         "Cheap, very fast batch / streaming. <b>This is what I use in "
         "AeroVision today.</b>",
         "Open weights. Groq is a special chip (LPU) that runs LLMs "
         "<i>much</i> faster than normal GPUs &mdash; sub-second replies. "
         "Best price for high volume. Trade-off: lower accuracy than "
         "GPT-5 / Claude on hard charts."],
        ["5", "<b>Qwen2.5-VL</b><br/>(Alibaba)",
         "Open-source. Arabic + Chinese + English OCR. Self-hosted.",
         "The best open VLM for many languages. Apache-style license. "
         "Good pick for KSA on-prem and regulated data."],
    ]
    story.append(make_table(
        vlm_rows,
        col_widths=[0.7 * cm, 3.9 * cm, 4.6 * cm, 8.2 * cm],
    ))

    story.append(Spacer(1, 6))
    story.append(tip_box(
        "<b>About Groq:</b> Groq is not a model &mdash; it is a chip company. "
        "Their LPU runs open models like Llama 4 Scout up to 10x faster than "
        "a normal GPU. So when I say &ldquo;Groq + Llama 4 Scout&rdquo; I "
        "mean: open model, super-fast hardware, very low cost per call. "
        "If asked &ldquo;why Groq?&rdquo; say: <b>speed and price.</b>"
    ))

    story.append(Spacer(1, 6))
    story.append(P("Cheat sheet &mdash; what to pick", h3))
    pick_rows = [
        ["Situation", "Pick"],
        ["Need top accuracy, budget is fine",
         "GPT-5 or Claude Opus 4.7"],
        ["Need fast and cheap at scale",
         "Llama 4 Scout on Groq (AeroVision setup)"],
        ["Reading long PDFs / invoices",
         "Claude Sonnet 4.6"],
        ["Long video",
         "Gemini 2.5 Pro"],
        ["Must self-host (KSA on-prem, healthcare)",
         "Qwen2.5-VL or InternVL 2.5"],
        ["Arabic + English OCR",
         "GPT-4o or Qwen2.5-VL"],
    ]
    story.append(make_table(pick_rows, col_widths=[8.5 * cm, 9.0 * cm]))

    story.append(PageBreak())

    # ─── 3. TECH STACK ───────────────────────────────────────────────────────
    story.append(P("3. My Tech Stack", h1))
    story.append(P(
        "All of this I have used in real shipped products, not just tutorials. "
        "Bold items are the ones I use most.",
        body,
    ))

    stack_rows = [
        ["Area", "Tools I use"],
        ["Languages", "<b>Python</b>, <b>C++</b>, SQL, JavaScript, HTML, CSS"],
        ["Deep learning",
         "<b>PyTorch</b>, TensorFlow, Keras, <b>Hugging Face Transformers</b>, "
         "Ultralytics (YOLOv8)"],
        ["Computer vision",
         "<b>OpenCV</b>, YOLOv8, YOLOv8-seg, U-Net / Attention U-Net, "
         "ResNet, EfficientNet, ConvNeXt, ByteTrack, optical flow, Grad-CAM"],
        ["LLM &amp; agents",
         "<b>OpenAI API</b>, Anthropic Claude, <b>Groq (Llama-4 Scout)</b>, "
         "Microsoft Copilot Studio, n8n, vector DBs, RAG"],
        ["MLOps &amp; deployment",
         "<b>Docker</b>, <b>Docker Compose</b>, microservices, <b>Kafka</b>, "
         "<b>PostgreSQL</b>, SQLite, Pydantic, Git / GitHub"],
        ["Training tricks",
         "AMP mixed precision, two-stage transfer learning, custom losses, "
         "TTA, patient-level splits, copy-paste augmentation"],
        ["Web / UI", "Streamlit, React.js, Flask"],
        ["Cloud", "AWS SageMaker, AWS S3"],
    ]
    story.append(make_table(stack_rows, col_widths=[4.2 * cm, 13.3 * cm]))

    story.append(PageBreak())

    # ─── 4. TOP 4 PRODUCTION PROJECTS ───────────────────────────────────────
    story.append(P("4. My Top 4 Production Projects", h1))
    story.append(P(
        "Each project has a short brief, a tech-stack table with the reason "
        "for each tool, and one line on why it matters for Nabeh.",
        body,
    ))

    def project_block(num, title, brief, stack_rows_inner, why_nabeh):
        block = []
        block.append(P(f"Project {num} &mdash; {title}", h2))
        block.append(P(f"<b>What it does:</b> {brief}", body))
        block.append(P("Tech stack and why I used each tool:", h3))
        full_rows = [["Tool", "Why I used it"]] + stack_rows_inner
        block.append(make_table(full_rows, col_widths=[5.0 * cm, 12.5 * cm]))
        block.append(Spacer(1, 4))
        block.append(P(f"<b>Why it matters for Nabeh:</b> {why_nabeh}", body))
        block.append(Spacer(1, 10))
        return KeepTogether(block)

    # Project 1 — AeroVision
    story.append(project_block(
        num=1,
        title="AeroVision &mdash; Aerospace CV + VLM Pipeline",
        brief=(
            "I built a tool that takes a short video of a parked plane and "
            "tells you: is it a wide-body or narrow-body? Is a jet bridge "
            "connected? Are stairs there? What model is the plane likely to "
            "be? It shows a clear green / red status banner for ground staff."
        ),
        stack_rows_inner=[
            ["YOLOv8 (detection)",
             "Finds the plane in each frame. Fast and very accurate. "
             "I tuned it to ignore small carts and tugs."],
            ["YOLOv8-seg (segmentation)",
             "Cuts the plane out of the background. The VLM sees a clean "
             "plane, not a messy airport scene."],
            ["Llama 4 Scout on <b>Groq</b>",
             "The VLM that reads the scene. Groq is super fast (less than "
             "a second per image) and cheap. Perfect for many frames at once."],
            ["OpenCV",
             "Frame extraction, cropping, masking, and image work."],
            ["Streamlit",
             "Quick web UI so non-technical staff can drop a video and see "
             "the result."],
            ["Docker",
             "One image to run anywhere. No &ldquo;works on my machine&rdquo;."],
            ["SQLite",
             "Saves every past analysis so users can review history."],
            ["Pydantic + tenacity",
             "Pydantic checks the LLM JSON output. Tenacity retries when the "
             "Groq API has a hiccup (429 / 5xx)."],
        ],
        why_nabeh=(
            "Covers <b>object detection + segmentation + Docker + a VLM</b> "
            "in one repo. Plus 1,931 passing tests. Shows I ship "
            "production-quality CV."
        ),
    ))

    story.append(PageBreak())

    # Project 2 — Heavy Equipment
    story.append(project_block(
        num=2,
        title="Heavy-Equipment Activity Classification (Microservices CV)",
        brief=(
            "I built a system that watches site cameras of excavators, "
            "loaders and trucks, and tells site managers in real time if "
            "each machine is <b>idle</b> or <b>working</b>. Events go to a "
            "live dashboard so managers see how busy the site is."
        ),
        stack_rows_inner=[
            ["YOLOv8",
             "Detects every machine in every frame."],
            ["Custom hybrid tracker",
             "Centroid + IoU + color histogram + mask overlap. Pure IoU "
             "fails when machines stand still &mdash; histograms fix the ID "
             "problem."],
            ["Masked Farneback optical flow",
             "Measures motion inside the machine mask only. So wind, dust "
             "and trees in the background don't fool the &lsquo;working&rsquo; "
             "label."],
            ["<b>Kafka</b>",
             "Streams every change (idle to working) to all listeners in "
             "real time. Scales to many cameras."],
            ["<b>PostgreSQL</b>",
             "Stores all activity events for reports and history."],
            ["<b>Docker Compose</b>",
             "Runs the four services (detector, tracker, dashboard, DB) "
             "together. Each one can scale alone."],
            ["Streamlit",
             "Live dashboard for site managers."],
        ],
        why_nabeh=(
            "Direct hit on the JD: <b>Object Detection (must), Object "
            "Tracking, microservices, Docker, Kafka.</b> Shows I can design "
            "a full pipeline, not just train a model."
        ),
    ))

    # Project 3 — Fetal Ultrasound
    story.append(project_block(
        num=3,
        title="Fetal Ultrasound Multi-Class Segmentation (GraviLog)",
        brief=(
            "I trained a model to mask four parts inside a baby's belly "
            "(artery, liver, stomach, vein) on ultrasound. Got 0.75 mean "
            "Dice on 1,588 images from 169 patients. Then wired the model "
            "into a full clinical pipeline (measurements + reports)."
        ),
        stack_rows_inner=[
            ["PyTorch",
             "Main deep-learning framework. Easy to debug. Great for "
             "custom losses."],
            ["<b>Attention U-Net</b> + EfficientNet-B3 encoder",
             "U-Net is the gold standard for medical segmentation. "
             "EfficientNet-B3 gives a strong pretrained backbone."],
            ["5-part composite loss<br/>(Dice + BCE + Focal Tversky + Soft IoU + Boundary)",
             "Each part fixes one weak spot: class imbalance, hard pixels, "
             "edges. Together they push Dice up by a lot."],
            ["AMP mixed precision",
             "2x faster training, half the GPU memory. Same accuracy."],
            ["TTA at test time",
             "Run the image with flip and at multiple sizes, average the "
             "answers. Free +1 to 2 Dice points."],
            ["Patient-level 70/15/15 split",
             "No patient is in both train and test. A must for medical ML, "
             "or the score is a lie."],
            ["Grad-CAM",
             "Shows the doctor what the model looks at. Builds trust."],
            ["SQLite + Pydantic",
             "Stores reports with full traceability."],
        ],
        why_nabeh=(
            "Shows I can ship <b>segmentation</b> in a hard domain and design "
            "<b>custom losses</b> &mdash; both rare and valued skills."
        ),
    ))

    story.append(PageBreak())

    # Project 4 — Fruit Disease (IEEE)
    story.append(project_block(
        num=4,
        title="Fruit Disease Detection &mdash; IEEE 2026 Paper (98.47% accuracy)",
        brief=(
            "I built a deep-learning system that looks at a photo of a fruit "
            "and tells you if it has a disease, and which one. We got "
            "<b>98.47% accuracy</b> with full <b>Grad-CAM</b> explanations. "
            "Published as a paper at <b>IMCOM 2026, IEEE</b>."
        ),
        stack_rows_inner=[
            ["PyTorch",
             "All training and inference."],
            ["Ensemble of CNNs<br/>(EfficientNet, ResNet, DenseNet)",
             "One model can miss a class. Many models vote. The mistakes "
             "cancel out and accuracy goes up."],
            ["Transfer learning (ImageNet)",
             "Started from pretrained weights. Reached high accuracy with "
             "a small fruit dataset."],
            ["Strong data augmentation",
             "Flips, rotations, color jitter, crops. Makes the model "
             "robust to real-world phone photos."],
            ["<b>Grad-CAM</b>",
             "Shows farmers which part of the fruit the model is looking "
             "at. People only trust a model they can see."],
            ["scikit-learn",
             "Cross-validation, metrics (precision, recall, F1), "
             "confusion matrices."],
            ["Matplotlib + Seaborn",
             "Clear plots for the paper."],
        ],
        why_nabeh=(
            "Shows <b>classification</b> at IEEE-published level + the "
            "<b>ensembling + explainability</b> skills that strong CV teams "
            "want."
        ),
    ))

    story.append(PageBreak())

    # ─── 5. MAPPING TO NABEH JD ──────────────────────────────────────────────
    story.append(P("5. How My Work Maps to the Nabeh Job", h1))
    story.append(P(
        "A direct match between each item in the job ad and where I have "
        "already done it.",
        body,
    ))

    map_rows = [
        ["Nabeh requirement", "Where I have done it"],
        ["C++ (must)",
         "Used in vision coursework and the AI Olympiad CV track "
         "(2nd in Egypt). Comfortable reading and editing C++ CV code."],
        ["Python (must)",
         "Daily for 4 years. All 4 projects above are Python. "
         "Wrote 1,931 tests for AeroVision."],
        ["Image processing (must)",
         "OpenCV in every project: masks, optical flow, color spaces, crops."],
        ["Computer vision (must)",
         "Three production CV systems + two IEEE deep-learning papers."],
        ["Deep learning (Keras / TF / PyTorch)",
         "<b>PyTorch is my main one.</b> Used Keras / TF in earlier internships."],
        ["Object Detection (must)",
         "YOLOv8 in AeroVision and heavy-equipment. Tuned to drop false "
         "positives in real footage."],
        ["Segmentation",
         "YOLOv8-seg + Attention U-Net (0.75 mean Dice on fetal ultrasound)."],
        ["Classification",
         "ResNet for plants, ensemble for fruit (IEEE, 98.47%)."],
        ["Object Tracking",
         "Custom hybrid tracker in the heavy-equipment project."],
        ["Style Transfer",
         "CycleGAN on PyTorch + GPU."],
        ["GANs",
         "CycleGAN. Familiar with StyleGAN-3 and ControlNet."],
        ["Docker, Kubernetes, model compression",
         "Docker + Compose in 2 projects. K8s I know in theory; ready to ship. "
         "Used AMP and ONNX for compression."],
        ["Microservices",
         "Heavy-equipment is a Kafka multi-service system. AeroVision is "
         "built in clean swap-able layers."],
        ["Research / POCs",
         "2 IEEE papers + LSTM POC with the Egyptian Space Agency."],
        ["Flask, SQL",
         "SQL daily (SQLite, PostgreSQL). Flask in Exavo internal tools."],
    ]
    story.append(make_table(map_rows, col_widths=[5.0 * cm, 12.5 * cm]))

    story.append(PageBreak())

    # ─── 6. QUICK INTERVIEW ANSWERS ──────────────────────────────────────────
    story.append(P("6. Quick Interview Answers", h1))
    story.append(P("Short answers in simple words.", body))

    qa = [
        ("Which detector do you use first and why?",
         "<b>YOLOv8.</b> It is fast, easy to train, easy to ship with Docker "
         "and ONNX. If I need more accuracy, I move to <b>RT-DETR</b>."),
        ("How do you build segmentation for a medical client?",
         "Start with <b>nnU-Net</b> as a baseline. For more control, use "
         "<b>Attention U-Net + EfficientNet-B3</b> with a composite loss "
         "and a patient-level split. That gave me 0.75 mean Dice."),
        ("How do you stop YOLO from labelling carts as airplanes?",
         "Two filters: raise confidence to <b>0.35</b>, and drop any box "
         "smaller than <b>5%</b> of the frame. Real planes are big."),
        ("When do you pick a VLM over a custom CNN?",
         "When the task is open-ended or labels are hard to get. A VLM also "
         "gives a natural-language reason &mdash; great for users. A CNN wins "
         "when I need real-time on a small device."),
        ("Which VLM do you trust now?",
         "Top accuracy: <b>Claude Sonnet 4.6</b> or <b>GPT-4o</b>. "
         "Cheap and fast at scale: <b>Llama 4 Scout on Groq</b> "
         "(what AeroVision uses). Self-hosted: <b>Qwen2.5-VL</b>."),
        ("Why Groq?",
         "<b>Speed and price.</b> Groq's LPU chip runs open models much "
         "faster than a normal GPU. So I get sub-second answers at a "
         "lower cost per call. Best for high-volume pipelines."),
        ("How do you make a CV model easy to trust?",
         "<b>Grad-CAM</b> heatmaps on top of the input. Plus a short text "
         "reason from a VLM. People trust what they can see."),
        ("Why microservices for CV?",
         "Each part scales alone (detection needs a GPU, the DB does not). "
         "If one part breaks, the rest still works. I can swap a model "
         "without breaking the UI."),
    ]
    for q, a in qa:
        story.append(P(f"<b>Q. {q}</b>", h3))
        story.append(P(f"A. {a}", body))

    story.append(Spacer(1, 12))
    story.append(P(
        "<i>End of guide. Read it once the night before. Good luck.</i>",
        small,
    ))

    doc.build(story)
    print(f"PDF written: {out_path}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    out = root / "docs" / "CV_Models_Interview_Guide.pdf"
    build_pdf(out)
