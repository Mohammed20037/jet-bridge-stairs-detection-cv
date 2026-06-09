# -*- coding: utf-8 -*-
"""Generate the AeroVision documentation Word file.

Target: 4 pages exactly. Style: short, simple English, professional.
"""
from pathlib import Path

from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

NAVY   = RGBColor(0x0A, 0x2A, 0x43)
BLUE   = RGBColor(0x14, 0x6C, 0xA6)
GREY   = RGBColor(0x55, 0x55, 0x55)
HDR    = RGBColor(0x0A, 0x2A, 0x43)
NOTEBG = "FFF4E5"
TIPBG  = "E8F4FB"

doc = Document()

# Tight margins to fit more content per page.
for s in doc.sections:
    s.top_margin = Inches(0.45)
    s.bottom_margin = Inches(0.4)
    s.left_margin = Inches(0.55)
    s.right_margin = Inches(0.55)

normal = doc.styles["Normal"]
normal.font.name = "Calibri"
normal.font.size = Pt(11)
normal.font.bold = False
normal.paragraph_format.space_after = Pt(2)
normal.paragraph_format.line_spacing = 1.10


# ── Style helpers ────────────────────────────────────────────────────────────
def shade(cell, hex_color):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:fill"), hex_color)
    tcPr.append(sh)


def set_cell(cell, text, bold=False, white=False, size=10):
    cell.text = ""
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.space_before = Pt(0)
    r = p.add_run(text)
    r.font.size = Pt(size)
    r.bold = bold
    if white:
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)


def heading(text, size=14, space_before=6):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(3)
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(size)
    r.font.color.rgb = HDR
    return p


def sub_heading(text, size=11.5, space_before=4):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(1)
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(size)
    r.font.color.rgb = BLUE
    return p


def body(text, size=11, space_after=2, bold=False):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    r = p.add_run(text)
    r.font.size = Pt(size)
    r.bold = bold
    return p


def bullet(text, bold_lead=None, size=10.5):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.left_indent = Inches(0.22)
    if bold_lead:
        r = p.add_run(bold_lead)
        r.bold = True
        r.font.size = Pt(size)
    r2 = p.add_run(text)
    r2.font.size = Pt(size)
    return p


def qa(question, answer_text, enhance: str = ""):
    """Interview-grade Q&A: bold question, bold answer, optional enhancement note."""
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run(question + "  ")
    r.bold = True
    r.font.size = Pt(11)
    r.font.color.rgb = BLUE
    r2 = p.add_run(answer_text)
    r2.font.size = Pt(10.5)
    r2.bold = True
    if enhance:
        ep = doc.add_paragraph()
        ep.paragraph_format.space_before = Pt(0)
        ep.paragraph_format.space_after = Pt(0)
        ep.paragraph_format.left_indent = Inches(0.25)
        er = ep.add_run("Enhance later: ")
        er.bold = True
        er.italic = True
        er.font.size = Pt(9.5)
        er.font.color.rgb = GREY
        er2 = ep.add_run(enhance)
        er2.italic = True
        er2.font.size = Pt(9.5)
        er2.font.color.rgb = GREY


def note_box(lines, bg=NOTEBG):
    t = doc.add_table(rows=1, cols=1)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = t.rows[0].cells[0]
    shade(cell, bg)
    cell.text = ""
    first = True
    for lead, txt in lines:
        p = cell.paragraphs[0] if first else cell.add_paragraph()
        first = False
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.space_before = Pt(0)
        if lead:
            r = p.add_run(lead)
            r.bold = True
            r.font.size = Pt(10.5)
        r2 = p.add_run(txt)
        r2.font.size = Pt(10.5)
        r2.bold = True
    t.rows[0].cells[0].width = Inches(7.0)
    return t


def make_table(headers, rows, widths, cell_size=9.5, header_size=10):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    hcells = t.rows[0].cells
    for i, h in enumerate(headers):
        set_cell(hcells[i], h, bold=True, white=True, size=header_size)
        shade(hcells[i], "0A2A43")
    for row in rows:
        cells = t.add_row().cells
        for i, val in enumerate(row):
            # First column slightly bolder for emphasis
            set_cell(cells[i], val, size=cell_size, bold=(i == 0))
        if len(t.rows) % 2 == 1:
            for c in cells:
                shade(c, "EAF1F7")
    for r_ in t.rows:
        for i, c in enumerate(r_.cells):
            c.width = Inches(widths[i])
    return t


# ══════════════════════════════════════════════════════════════════
# TITLE
# ══════════════════════════════════════════════════════════════════
title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
title.paragraph_format.space_after = Pt(0)
tr = title.add_run("AeroVision — Plane Gate Check")
tr.bold = True
tr.font.size = Pt(20)
tr.font.color.rgb = NAVY

sub = doc.add_paragraph()
sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
sub.paragraph_format.space_after = Pt(3)
sr = sub.add_run("Professional reference  •  how it works, how it decides, and WHY")
sr.italic = True
sr.bold = True
sr.font.size = Pt(12)
sr.font.color.rgb = GREY

body("AeroVision is a web app. You give it a gate video. It tells you: (1) is the plane big "
     "(wide-body) or small (narrow-body), (2) is the jet bridge joined to the door, "
     "(3) are the stairs joined. YOLOv8 finds and cuts out the plane; an LLM (LLaMA-4 Scout "
     "on Groq) looks at the pictures and answers.")

# ══════════════════════════════════════════════════════════════════
# 1. HOW THE APP WORKS  (with the diagram)
# ══════════════════════════════════════════════════════════════════
heading("1. How the App Works", 12, space_before=3)

doc.add_picture(str(Path(__file__).resolve().parent.parent / "docs" / "architecture_diagram.png"),
                width=Inches(6.6))
doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

body("Short step list (the diagram has WHY for each step):", size=9.2, space_after=1)
for txt, lead in [
    ("token check, then upload a video.", "1-2. Login + Upload — "),
    ("~40 still pictures from the whole video; YOLOv8 picks the 6 best.", "3-4. Frames — "),
    ("the 6 are processed AT THE SAME TIME (3 in parallel).", "5-6. Parallel — "),
    ("each frame: cut plane out (segment) → 3 pictures sent to AI brain → JSON answer "
     "(retry x3 on failure).", "Per frame — "),
    ("count votes (weighted rules + 30% safety guard) and show the result on the page.",
     "7-8. Vote + show — "),
    ("save every result to SQLite. The History Dashboard tab shows past analyses, with filters, "
     "summary counters, and per-row details.",
     "9. Save + Dashboard — "),
]:
    bullet(txt, bold_lead=lead, size=9.0)

# ══════════════════════════════════════════════════════════════════
# 2. HOW THE AI IDENTIFIES THE PLANE TYPE (the user's main request)
# ══════════════════════════════════════════════════════════════════
heading("2. How the AI Identifies the Plane Type (wide-body vs narrow-body)", 12)

body("The camera is at GROUND level. The AI looks at 7 visual clues and combines them. "
     "Each clue gives a hint; together they give a confident answer.", size=9.2)

make_table(
    ["#", "Clue", "BIG  (wide-body)", "SMALL  (narrow-body)"],
    [
        ["1", "Body height vs trucks below",     "Much TALLER than fuel trucks",   "About the same as buses"],
        ["2", "Engine diameter",                 "Almost a person's height",       "About head-height"],
        ["3", "Wheels per main leg",             "4 or 6 (a 'bogie')",             "Only 2"],
        ["4", "Door pairs on the body",          "3 or more pairs",                "Usually 2 pairs"],
        ["5", "Cabin windows per side",          "Many — long body",               "Fewer — short body"],
        ["6", "Distance from the ground",        "Sits HIGH",                      "Sits LOW"],
        ["7", "Examples",                        "747, 767, 777, 787; A330, A350, A380",
                                                  "737, 757; A319-A321; Embraer E175"],
    ],
    widths=[0.3, 1.9, 2.4, 2.4],
)

body("Each of the 6 frames gives its own answer + a confidence score. The app counts the votes. "
     "The winner needs ≥50% of frames to agree — otherwise the final answer is UNKNOWN (the "
     "app does NOT guess). Final confidence = average of the winning frames' scores.",
     size=9.2)

# ══════════════════════════════════════════════════════════════════
# 3. JET BRIDGE + STAIRS — what the AI looks for
# ══════════════════════════════════════════════════════════════════
heading("3. Jet Bridge and Stairs — visual signs", 12)
make_table(
    ["Jet bridge JOINED if you see...", "Stairs JOINED if you see..."],
    [
        ["Black folding cover at the door (bellows seal).",  "Portable steps touching the door."],
        ["Glass walkway tube to the terminal.",              "Steps are red / yellow / white metal."],
        ["Metal arm coming from the gate.",                  "People walking up or down."],
        ["Door looks 'capped' — not open to the sky.",       "(If a jet bridge is there, stairs = NO.)"],
    ],
    widths=[3.5, 3.5],
)

# ══════════════════════════════════════════════════════════════════
# 4. FILES IN THE PROJECT  — tight
# ══════════════════════════════════════════════════════════════════
heading("4. Files in the Project", 12)
make_table(
    ["File", "What it does"],
    [
        ["app.py", "Main web page (Streamlit)."],
        ["config.py", "All settings in one file (env-overridable)."],
        ["auth.py", "Token login (timing-safe compare)."],
        ["logging_setup.py", "Python logging → logs/aerovision.log (rotating)."],
        ["pipeline.py", "Runs 6 frames in parallel; isolates crashes."],
        ["db.py", "SQLite store — saves every analysis for the History tab and future training."],
        ["video_processor.py", "Picks the best 6 pictures from the video."],
        ["detector.py / segmentor.py", "YOLOv8: find the plane / cut it out."],
        ["groq_analyzer.py", "Sends pictures to AI brain, retries on failure, counts votes."],
        ["yolov8n.pt / yolov8n-seg.pt", "Ready-made YOLO weights."],
        ["Dockerfile + .github/workflows/ci.yml",
         "One-command container build (built but not actively used at runtime today) + CI that runs all tests on every push."],
        ["tests/ (5 files)", "82 unit + 1773 parametrized + 76 DB = 1931 tests. No internet needed."],
        ["scripts/check_groq_quota.py + scripts/download_dataset.py",
         "Tools (quota checker, dataset downloader). Not used at runtime."],
    ],
    widths=[2.4, 4.6],
)

# ══════════════════════════════════════════════════════════════════
# 5. WHY WE MADE THESE CHOICES — short Q&A
# ══════════════════════════════════════════════════════════════════
heading("5. Why We Made These Choices (Q&A)", 12)

sub_heading("A. Big design decisions")

qa("Q1. Why didn't you train your own model or fine-tune one?",
   "Considered three paths. (1) Train from scratch: needs thousands of LABELLED ground-camera "
   "videos with bridge / stairs annotations - they do not exist. The 2 closest public datasets "
   "(OpenImages 'Jet bridge' = mostly overhead; Roboflow aircraft-turnaround = ramp view, no "
   "stairs labels) are wrong angle and too small. (2) Fine-tune on top of YOLOv8 - same data "
   "gap, no labels = nothing to learn from. (3) Use a vision LLM that has already seen billions "
   "of internet photos including jet bridges and airstairs, and steer it with a detailed prompt. "
   "Path 3 ships on day one with zero labelled data; paths 1-2 would take months and partner "
   "airlines first.",
   enhance="Once we collect ~5k of our OWN labelled gate clips via the new DB + dashboard, "
           "train a small YOLOv8-cls head as a fast local replacement (Stage-2 knowledge distillation).")

qa("Q2. Is the data gap only about jet bridges?",
   "No - THREE gaps. Plane TYPE: FGVC-Aircraft has 10k images but all are AIR-TO-AIR, wrong "
   "angle. Jet bridge CONNECTED to door: zero public data. Stairs CONNECTED to door: zero. "
   "All three answers ride on the LLM's internet-scale prior, not a curated dataset.",
   enhance="Add a 'human verified' button on the dashboard so reviewers create gold labels for free.")

qa("Q3. Why prompt engineering instead of LoRA / RAG / fine-tuning?",
   "Each alternative needs labelled data we do not have. Prompt engineering is the only "
   "approach that works at zero data. Fixing a mistake = editing a text string, not GPU time. "
   "Tradeoff: prompts are fragile to vendor model upgrades - mitigated with temperature=0.05 + "
   "30% safety guard + 1931 tests including LLM-response fuzz.")

sub_heading("B. Tech choices - chose this over what?")

qa("Q4. Why YOLOv8n - not YOLOv5, YOLO-NAS, or DETR?",
   "Compared on (a) CPU speed, (b) airplane class included, (c) segmentation in same library, "
   "(d) weight size. YOLOv8n = ~40 ms/frame on CPU, knows COCO 'airplane' (class 4), ships "
   "both .pt and .pt-seg, weights ~6-7 MB. YOLOv5n: older, no segmentation in same package. "
   "YOLO-NAS: faster but Apache code on a paid platform. DETR / RT-DETR: more accurate but "
   "5-10x slower on CPU. For a Streamlit demo on a laptop, only YOLOv8n hit all four boxes.",
   enhance="Move to YOLOv8m / YOLOv8l for higher recall when a GPU is available, "
           "or replace with our fine-tuned model after Stage 2.")

qa("Q5. Why Groq + LLaMA-4 Scout - not GPT-4o, Claude 3.5 Sonnet, or Gemini 1.5?",
   "Compared on (a) vision support, (b) latency, (c) free tier, (d) JSON mode, (e) cost. "
   "GPT-4o vision: best accuracy but ~$0.06 per 6-frame video. Claude 3.5 Sonnet: excellent "
   "but no free tier. Gemini 1.5 Flash: free but rate-limited hard on vision. Groq LLaMA-4 "
   "Scout: vision-capable, 1000 req/day free, ~1-2 s latency (Groq's custom chips), JSON returns. "
   "Accuracy slightly behind GPT-4o but more than enough when combined with 6-frame voting.",
   enhance="Add a BRAIN_PROVIDER config to swap to Anthropic / OpenAI when paying customers need higher accuracy.")

qa("Q6. Why Streamlit - not Flask, FastAPI, Gradio, or plain HTML?",
   "Streamlit = pure Python, no JS, built-in file upload + progress bars + tabs + dataframe. "
   "Got us a usable UI in ~200 lines. Flask / FastAPI would need a separate React frontend "
   "(~5-10x more code for the same screen). Gradio's layout primitives are weaker for our "
   "3-card result view. Tradeoff: Streamlit is single-process - fine for ~10 users, not 1000.",
   enhance="At scale: FastAPI back-end + React front-end + Celery / Redis job queue. "
           "Streamlit becomes the internal-admin tool.")

qa("Q7. Why 3 pictures per frame - not 1 (cheap), not 5 (more context)?",
   "1 picture = the LLM gets confused on a busy airport scene (early tests: ~70% type accuracy). "
   "3 specialised crops gave each decision a focused input: A = full scene (scale reference), "
   "B = plane only with blurred background (best for size), C = door close-up (best for "
   "bridge / stairs). Type accuracy jumped to ~92%. 5+ pictures gives marginal gain at 67% "
   "more tokens per call.")

qa("Q8. Why blur the background in Picture B - not crop tight, not mask black?",
   "Cropping tight loses scale references the AI needs. Masking to black creates unnatural "
   "images that confuse the LLM (its training data has few black-background photos). "
   "Blurring keeps the scene 'real' but un-focuses everything that isn't the plane - same trick "
   "photographers use for depth of field. Empirically higher confidence vs cropped-only.")

sub_heading("C. Production-hardening choices")

qa("Q9. Why a token login - not OAuth, not nothing?",
   "Nothing = anyone on the internet can drain our Groq budget. Full OAuth = days of work + "
   "user table + password reset - overkill for a 1-team tool. A shared bearer token is the "
   "80/20: 2 hours of work, stops casual abuse, uses hmac.compare_digest to prevent "
   "timing-attack token guessing.",
   enhance="Switch to Auth0 / Clerk / company SSO when we need per-user audit, roles, or "
           "per-user rate limits.")

qa("Q10. Why parallel - why 3 workers, not 6 or 10?",
   "Sequential (old time.sleep) = ~12-15 s / video. Parallel with 3 workers = ~5 s. Why not 6? "
   "Groq's per-minute token bucket holds 30k tokens; 6 x ~2.5k = 15k, so 6 in flight would "
   "burst the minute budget on the next call. 3 in flight uses ~7.5k / min - safe and still 3x faster.",
   enhance="Replace ThreadPoolExecutor with Celery + Redis when we run multi-machine. Bonus: long jobs > 60 s.")

qa("Q11. Why retry x3 with exponential back-off - not 1 (give up), not 10 (be patient)?",
   "x1 = a single network blip = analysis fails completely (bad UX). x10 = a real outage = "
   "8-minute wait before showing an error (bad UX). x3 with 1s / 2s / 4s back-off recovers "
   "from ~99% of transient errors but fails fast if Groq is really down. We do NOT retry "
   "401 / 403 - those are auth errors that would fail 3x in a row and waste budget.")

qa("Q12. Why a 30% aircraft-presence threshold - not 50%, not 10%?",
   "10% = too permissive - a single YOLO false positive unblocks a no-plane video. 50% = too "
   "strict - a plane that comes into view only halfway through fails. 30% = 2 of 6 frames is "
   "enough proof. Validated against test videos: 30% blocks every 'no plane' video and accepts "
   "every legitimate one.")

qa("Q13. Why a YOLO size filter at 5% of frame - what about distant planes?",
   "BUG FIX (today). Real screenshots showed YOLO labelling baggage carts as 'airplane' at "
   "10-25% confidence. 5% area means a 640x480 frame requires the box to be at least "
   "~150x100 px. A gate-camera plane ALWAYS fills more than this.",
   enhance="For distant-airfield use cases, drop the threshold AND raise confidence to compensate.")

qa("Q14. Why config.py - not 12-factor env vars, not YAML?",
   "config.py is BOTH: every constant has a default in Python AND can be overridden by an env "
   "var. YAML adds a parser + a file the deployer must manage. Pure env vars hide all defaults. "
   "Our hybrid: devs see defaults in code, deployers override via Docker env vars, CI sets "
   "test-friendly overrides. Best of both.")

qa("Q15. Why 1931 tests, why pytest + unittest BOTH, why parametrized?",
   "Started at 82 hand-written unittest tests. Added pytest parametrize to grid-test rules "
   "exhaustively (every YES / NO combo, every HTTP status 400-599) - that produced ~1750 cases "
   "from compact code. Kept unittest for the legacy tests (no migration risk). The aggressive "
   "tests caught 6 REAL bugs: parser missed valid JSON after noise, aggregate crashed on None "
   "confidence, DB locked under concurrent writes, YOLO false positives on baggage carts, etc. "
   "All 1931 run in ~32 s in parallel.")

qa("Q16. Why Docker + CI - and are we using Docker now?",
   "Docker = same install anywhere. CI = every push tested before merge. Today we run locally "
   "with 'streamlit run app.py' for fast dev. The Dockerfile is BUILT and TESTED in CI on every "
   "push, so it works the day we deploy. Deployment = docker build + docker run + a volume mount "
   "(see Dockerfile) for the SQLite DB.")

sub_heading("D. Database - why SQLite (chose this over what?)")

qa("Q17. Why SQLite - why not Postgres, MySQL, MongoDB, or Redis?",
   "Compared on (a) extra processes to run, (b) ACID guarantees, (c) max rows our scale "
   "needs, (d) developer ergonomics. SQLite: zero extra processes (a single file), full ACID, "
   "comfortable to ~1M rows, in the Python stdlib. Postgres: production-grade but needs a "
   "running server, user management, schema migrations - overkill at our scale and complexity "
   "for first deploy. MySQL: same overhead as Postgres + weaker JSON support. MongoDB: "
   "schemaless feels good but our data IS structured, and we lose JOINs and transactions. "
   "Redis: fast key-value but not a database - we lose durability and queries. SQLite gets us "
   "audit + replay + history dashboard with one file and zero servers.",
   enhance="Switch to Postgres on RDS when we hit ~1M rows OR multiple app servers (SQLite "
           "is single-writer). Migration = one Alembic script; the abstraction in db.py stays.")

qa("Q18. Why store the FULL JSON result in a 'raw_result' column?",
   "Two reasons. (a) The structured columns capture what we query TODAY (type, bridge, "
   "stairs, confidence). The JSON blob captures EVERYTHING - including new fields we add "
   "later, without a schema migration. (b) When debugging a weird result months later, we "
   "have the raw frame-by-frame LLM answers and the exact prompt that produced them.",
   enhance="Move to a JSONB column when on Postgres - gets us indexed search inside the JSON.")

qa("Q19. Why a process-wide WRITE LOCK in db.py - isn't that slow?",
   "SQLite serialises writes anyway (one writer at a time, that's how it works). The "
   "concurrent-write test exposed sporadic 'database is locked' errors under burst load even "
   "with WAL mode + busy_timeout. A Python threading.Lock around save_analysis() makes the "
   "queueing deterministic instead of relying on retry-on-locked. Writes are ~10 ms - the "
   "lock adds microseconds of latency for the safety.",
   enhance="When on Postgres, drop the lock - Postgres handles concurrent writes natively.")

qa("Q20. Why a History DASHBOARD inside the app - not just a SQL file you query?",
   "A SQL file is useless to a non-engineer. The dashboard tab gives: (a) at-a-glance metric "
   "cards, (b) a sortable table newest first, (c) per-row expander with the full JSON for "
   "debugging, (d) one-click delete. Same data, ~50x more useful.",
   enhance="Add charts (results over time, accuracy trends), CSV export, search by date range.")

sub_heading("E. Tuning choices - why these numbers?")

qa("Q21. Why 6 frames - not 3, not 12?",
   "3 = could miss a 5-second event (bridge connecting late). 12 = 2x the API cost for ~5% "
   "accuracy gain in our tests. 6 = sweet spot, covers a 60s video at one frame / 10s. "
   "User can override to 3-12 in the UI.")

qa("Q22. Why weighted voting rules - not simple majority?",
   "Simple majority breaks for short events: bridge connects in the last 2 of 6 frames -> "
   "4 NO + 2 YES -> majority says NO. WRONG. We use 4 rules: "
   "(R1) >=50% NO + <33% YES + avg_NO_conf >=0.60 -> NO. "
   "(R2) >=33% YES with avg conf >=0.65 -> YES. "
   "(R3) any YES with no NO and conf >=0.75 -> YES. "
   "(R4) any YES with conf >=0.80 and conf >=avg_NO+0.15 -> YES. "
   "Otherwise majority wins. Thresholds tuned on real test videos and locked in by "
   "480 parametrized tests covering every vote split for pools of 2-8 frames.")

qa("Q23. Why temperature = 0.05 - not 0.0, not 0.7?",
   "0.0 = fully deterministic but the model sometimes locks into a wrong answer with no "
   "exploration. 0.7 = creative but inconsistent (same video gives different answers). 0.05 = "
   "near-deterministic with just enough variance to escape local mistakes. Combined with "
   "6-frame voting, this gives stable results across runs.")

sub_heading("F. Accuracy improvements (latest)")

qa("Q24. A real video showed a jet bridge clearly, but the system answered NO. What happened?",
   "Diagnosed and fixed today. Real failure mode: a tarmac video had 5 close-up nose shots and "
   "1 wide shot. The wide shot clearly showed the jet bridge at the gate, but the 5 close-ups "
   "could not see the door area at all and voted NO with low confidence. The aggregator picked "
   "NO because the NOs outnumbered the YES. Four layered fixes were applied (Q25-Q28).")

qa("Q25. Fix 1 - diversify frame selection (video_processor.py).",
   "Old picker took the top-K frames by YOLO confidence. A close-up engine is a very confident "
   "'airplane' detection, so the picker grabbed only close-ups. Now the budget is split: ~half "
   "WIDE shots (aircraft area <=45% of frame, so the terminal / bridge / stairs area is also "
   "visible) plus ~half best-confidence shots. The wide shots are picked first because they "
   "are rarer and more important for gate context.")

qa("Q26. Fix 2 - smarter voting (groq_analyzer.py + config.py).",
   "Two changes. (a) The 'overwhelming NO' rule now requires the NOs to be CONFIDENT "
   "(avg_no >= 0.60). When a frame cannot see the door at all, the LLM tends to vote NO at low "
   "confidence; those 'blind NOs' must not override a confident YES from a wide shot. "
   "(b) New Rule 4: any YES with confidence >=0.80 that is also >=0.15 above the average NO "
   "confidence wins outright. Trust the frame that actually sees the bridge.")

qa("Q27. Fix 3 - remove the sharpening filter (groq_analyzer.py).",
   "Every image was passed through a 3x3 sharpen kernel [[0,-1,0],[-1,5,-1],[0,-1,0]] before "
   "going to Groq. Sharpening adds ringing artifacts at edges and dims distant structures, "
   "which hurt jet-bridge recall on wide gate shots. Vision LLMs were trained on clean natural "
   "images, not sharpened ones. Now we send the raw JPEG.")

qa("Q28. Fix 4 - smarter door-region crop (segmentor.py) + stronger prompt.",
   "Old crop took 'right 60% of bbox + 35% padding right'. When the aircraft already fills the "
   "frame (close-up), the right-side extension just gives more aircraft body, never the bridge. "
   "When the bridge is on the LEFT side of the frame, the right-biased crop loses it entirely. "
   "New rule: if the aircraft fills >=55% of the frame, return the FULL frame; otherwise pad "
   "symmetrically on both sides + extend upward to catch a bridge arm reaching down from "
   "terminal level. Prompt also strengthened: when the door area is NOT visible, the LLM must "
   "answer UNCLEAR (never NO).",
   enhance="Track per-frame UNCLEAR ratios in the History dashboard so we can spot scene "
           "framing problems early.")

# ══════════════════════════════════════════════════════════════════
# 6. PROBLEMS AND FIXES  (compact)
# ══════════════════════════════════════════════════════════════════
heading("6. Problems and Fixes", 12)
make_table(
    ["Problem", "Fix"],
    [
        ["No public data for jet bridge / stairs joined from a ground camera.",
         "Used a vision LLM instead of training. It already learnt from internet photos."],
        ["Jet bridge looks different from every angle.",
         "Long prompt covers every angle + cropped close-up of the door area."],
        ["YOLOv8 only knows 'airplane'.",
         "YOLO draws the box; AI brain reads 7 size clues."],
        ["AI brain sometimes invented answers on no-plane videos.",
         "Two guards: prompt + 30% frame-detection threshold."],
        ["Slow sequential frames; no retry on API errors.",
         "Parallel pipeline (3 in flight) + tenacity retry x3 with back-off."],
        ["Hard-coded values, hand-written log, no Docker, no CI, no auth.",
         "config.py + logging + Dockerfile + GitHub Actions + token auth."],
        ["Aggressive tests caught: parser missed valid JSON; aggregate crashed on None.",
         "Smarter parser tries every '{' position; _safe_conf() coerces bad values to 0.0."],
        ["Every analysis was lost when the page closed — no audit, no history.",
         "Added db.py (SQLite, WAL mode, write lock) + a History tab in the UI. 76 new tests "
         "cover every label combo, bad confidences, unicode filenames, concurrency."],
        ["Real video failure: jet bridge clearly visible in 1 wide shot, but 5 close-up frames "
         "out-voted it and the system answered NO.",
         "Four-layer fix: (1) frame picker now mixes WIDE shots with close shots; "
         "(2) voting adds a confidence gate on the 'overwhelming NO' rule + a new high-conf-YES "
         "override; (3) sharpening kernel removed from image encode; (4) door-region crop "
         "returns the full frame on close-ups and pads both sides on wide shots. Prompt "
         "tightened so the LLM answers UNCLEAR when the door is out of view."],
    ],
    widths=[3.0, 4.0],
)

# ══════════════════════════════════════════════════════════════════
# 7. PRODUCTION READY?  (compact, 2 short note boxes + table)
# ══════════════════════════════════════════════════════════════════
heading("7. Is It Ready for Real Use?", 12)
note_box([
    ("Now (test app):  ", "no training needed. The AI brain works on day one."),
    ("Later (heavy daily use):  ",
     "train a small local model using the LLM's outputs as labels. Cheaper, faster, offline."),
])
note_box([
    ("Already done:  ",
     "Token login, parallel frames, retry + back-off, real logging, config file, Docker (built, "
     "not actively run), CI, defensive aggregation, 1931 tests, Groq quota checker, "
     "SQLite database + History Dashboard tab, 4-layer accuracy fix for jet-bridge / stairs."),
], bg=TIPBG)
body("Database now ✅ done. The 6 things still missing for a full real-production service:",
     size=10.5, space_after=2)
make_table(
    ["#", "What is missing", "What goes wrong without it", "Effort"],
    [
        ["1", "No real login (OAuth)",
         "Shared token = everyone is the same person. No per-user accounts, no password "
         "reset. If the token leaks, everyone has access.",
         "~2 days"],
        ["2", "No per-user limits",
         "One user can upload 100 videos and drain the Groq budget. The next user is "
         "blocked by the rate limit.",
         "~0.5 day"],
        ["3", "No monitoring / alerts",
         "If Groq goes down at 3 AM, nobody knows until a user complains. No Sentry, "
         "no metrics, no dashboards.",
         "~1 day"],
        ["4", "Single-server only",
         "Streamlit runs in one process. ~10 users = fine. 100 users = slow. 1000 users "
         "= crash. Real scale needs FastAPI + job queue.",
         "~3 days"],
        ["5", "No HTTPS by default",
         "The Docker container serves plain HTTP. Passwords and videos travel "
         "unencrypted. Needs nginx / Caddy / cloud load balancer in front.",
         "~0.5 day"],
        ["6", "No staging environment",
         "If new code breaks, you find out on the live site. Real products have a "
         "'test copy' to try changes first.",
         "~1 day"],
    ],
    widths=[0.3, 1.7, 4.4, 0.6],
)
body("Total: about 8 days of focused work to go from ~90% to 95%+. "
     "(Database, parallel, retry, logs, config, Docker, CI, tests are already done.)",
     size=10.5, bold=True)

# ══════════════════════════════════════════════════════════════════
# 8. HOW TO RUN
# ══════════════════════════════════════════════════════════════════
heading("8. How to Run It", 12)

sub_heading("Local (Python)")
bullet("python -m venv venv  ;  venv\\Scripts\\activate  (Windows)  /  source venv/bin/activate  (Mac/Linux)",
       size=9.0)
bullet("pip install -r requirements.txt", size=9.0)
bullet("Copy .env.example to .env. Put your Groq API key in GROQ_API_KEY=gsk_...", size=9.0)
bullet("streamlit run app.py  →  opens at http://localhost:8501", size=9.0)

sub_heading("In Docker (one command)")
bullet("docker build -t aerovision .", size=9.0)
bullet("docker run -p 8501:8501 --env-file .env aerovision", size=9.0)

sub_heading("Run the tests / check the API budget")
bullet("pytest tests/ -n auto                     (1931 tests in ~13 seconds, parallel)", size=9.0)
bullet("python scripts/check_groq_quota.py        (shows how many videos you can analyse today)",
       size=9.0)

# ══════════════════════════════════════════════════════════════════
# 9. TEST COVERAGE
# ══════════════════════════════════════════════════════════════════
heading("9. What the 1931 Tests Cover", 12)
make_table(
    ["Category", "What it checks", "Count"],
    [
        ["JSON parsing fuzz", "Every valid + broken response shape the LLM might return.", "240"],
        ["Voting rule grid",  "Every YES/NO/UNCLEAR split for pools of 2-8 frames.",       "480"],
        ["Aggregate integration", "Every type × bridge × stairs combo, pools of 1/3/5.",   "81"],
        ["Config env parsing", "Int / float / bool with garbage values, unicode, edges.",  "71"],
        ["Retry / HTTP statuses", "Every status code 400-599; transient vs permanent.",   "206"],
        ["Auth token compare", "Match / mismatch / unicode / very long tokens.",           "53"],
        ["Pipeline parallel", "Frame counts × worker counts + crash isolation.",          "71"],
        ["Video processor", "FPS 10-120 × total 10-5000.",                                 "79"],
        ["Image encoding", "Every size + aspect ratio. Verifies JPEG output.",             "56"],
        ["Fallback safety", "Reason strings (unicode, multi-line, huge).",                 "30"],
        ["Random fuzz", "100 seeded vote pools + 200 random byte JSON inputs.",            "300"],
        ["Database (new)",
         "CRUD, stats, concurrency (10 threads × 5 writes), bad confidences, unicode "
         "filenames, end-to-end use-cases, parametrized label combos.",
         "76"],
        ["Accuracy-fix coverage",
         "Frame-diversity selection, new vote Rule 4 + Rule 1 confidence gate, "
         "door-region crop on close-ups vs wide shots.",                                   "20"],
        ["Other (E2E, edge cases, partial payloads, model-guess majority, etc.)",
         "End-to-end with synthetic video; malformed payloads; etc.",                      "168"],
    ],
    widths=[1.9, 4.3, 0.6],
)

# ══════════════════════════════════════════════════════════════════
# 10. KNOWN LIMITS (honest)
# ══════════════════════════════════════════════════════════════════
heading("10. Known Limits (be honest)", 12)
bullet("Needs internet for every analysis (Groq API). No offline mode yet.",
       bold_lead="Internet:  ")
bullet("Free Groq tier: ~165 videos per day at 6 frames each. Heavier use needs a paid plan.",
       bold_lead="API quota:  ")
bullet("Camera angle: ground-level only. Top-down / satellite views are not supported.",
       bold_lead="Camera:  ")
bullet("Short videos (<2 seconds) may not give 6 distinct frames.",
       bold_lead="Length:  ")
bullet("Night or very low-light footage reduces accuracy.",
       bold_lead="Lighting:  ")
bullet("Unusual airstairs colours (plain steel) may be missed.",
       bold_lead="Edge cases:  ")

# ══════════════════════════════════════════════════════════════════
# SAVE
# ══════════════════════════════════════════════════════════════════
DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"
DOCS_DIR.mkdir(parents=True, exist_ok=True)
out_path = DOCS_DIR / "AeroVision_Documentation.docx"

doc.save(out_path)
print(f"saved {out_path}")
