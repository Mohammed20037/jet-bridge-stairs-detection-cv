"""Generate the AeroVision flow diagram as a PNG.

Landscape layout (wider than tall) so it fits on a single Word page
next to the intro text.

Left column   = Part 1 (the flow with WHY for every step).
Right column  = Part 2 (BIG vs SMALL plane visual clues)
              + Part 3 (jet bridge / stairs)
              + Part 4 (3 pictures per frame).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# ── Colours ──────────────────────────────────────────────────────────────────
NAVY   = "#0a1a30"
RED    = "#ef5350"
BLUE   = "#4fc3f7"
PURPLE = "#9575cd"
ORANGE = "#ff7043"
GREEN  = "#66bb6a"
WHITE  = "#ffffff"

# Landscape — fits on one Word page with the intro text above it.
fig, ax = plt.subplots(figsize=(16.0, 11.0), dpi=170)
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")
fig.patch.set_facecolor(WHITE)


def box(x, y, w, h, text, fc, tc=WHITE, fs=9.5, bold=True):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.3,rounding_size=1.6",
        linewidth=1.3, edgecolor="#1c3a5e", facecolor=fc, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color=tc, fontweight="bold" if bold else "normal",
            zorder=3)


def down_arrow(x, y_top, y_bottom, color="#37474f"):
    ax.add_patch(FancyArrowPatch(
        (x, y_top), (x, y_bottom), arrowstyle="-|>", mutation_scale=14,
        linewidth=1.6, color=color, zorder=1))


# ══════════════════════════════════════════════════════════════════
# TITLE
# ══════════════════════════════════════════════════════════════════
ax.text(50, 97.5, "AeroVision — How It Works (with WHY for every choice)",
        ha="center", va="center", fontsize=18, fontweight="bold", color=NAVY)

# Vertical separator between left and right columns
ax.plot([49.5, 49.5], [3, 94], color="#cfd8dc", linewidth=0.8)

# ══════════════════════════════════════════════════════════════════
# LEFT COLUMN — Part 1: the flow with WHY for every step
# ══════════════════════════════════════════════════════════════════
ax.text(2, 93, "PART 1.  The Flow — every step and WHY",
        fontsize=12, fontweight="bold", color=NAVY)
ax.plot([2, 48], [92.3, 92.3], color="#90a4ae", linewidth=0.7)

steps = [
    (RED,    "1.  Login (token check)",
     "Stops random people wasting our Groq budget."),
    (BLUE,   "2.  Upload a plane video",
     "Ground-camera videos = real gate data."),
    (PURPLE, "3.  Take ~40 still pictures",
     "Cover the WHOLE video, not just the start."),
    (ORANGE, "4.  YOLOv8 picks the 6 best",
     "Balance: accuracy vs API cost."),
]

# Steps 1-4 (above parallel zone)
y_top = 88.0
ROW_H = 4.5
GAP = 0.8
for i, (fc, step_text, why_text) in enumerate(steps):
    y = y_top - i * (ROW_H + GAP)
    box(2, y, 22, ROW_H, step_text, fc, fs=9.5)
    ax.add_patch(FancyBboxPatch(
        (25, y), 23, ROW_H,
        boxstyle="round,pad=0.25,rounding_size=1.2",
        linewidth=0.6, edgecolor="#b0bec5", facecolor="#f5f7fa", zorder=2))
    ax.text(36.5, y + ROW_H / 2, "WHY: " + why_text, ha="center", va="center",
            fontsize=8.5, color="#37474f", style="italic", zorder=3)
    if i < len(steps) - 1:
        down_arrow(13, y, y - GAP + 0.1)

# Arrow into parallel zone
last_y = y_top - (len(steps) - 1) * (ROW_H + GAP)
down_arrow(13, last_y, last_y - GAP + 0.1)

# Parallel zone
pz_top = last_y - GAP - 0.3
pz_h = 11.5
pz_bot = pz_top - pz_h

ax.add_patch(FancyBboxPatch(
    (2, pz_bot), 46, pz_h,
    boxstyle="round,pad=0.3,rounding_size=1.8",
    linewidth=1.6, edgecolor=GREEN, facecolor="#f1f9f1", linestyle="--", zorder=0))
ax.text(25, pz_top - 0.5, "All 6 pictures at the same time  (3 in parallel)",
        ha="center", fontsize=10, fontweight="bold", color="#1b5e20")

# Step 5
y5 = pz_top - 5.0
box(4, y5, 20, ROW_H - 0.8, "5.  Cut plane out", ORANGE, fs=9.5)
ax.add_patch(FancyBboxPatch(
    (26, y5), 20, ROW_H - 0.8,
    boxstyle="round,pad=0.25,rounding_size=1.2",
    linewidth=0.6, edgecolor="#b0bec5", facecolor="#f5f7fa", zorder=2))
ax.text(36, y5 + (ROW_H - 0.8) / 2,
        "WHY: clean plane is easier to judge.",
        ha="center", va="center", fontsize=8.2, color="#37474f", style="italic")

# Step 6
y6 = pz_top - 8.5
box(4, y6, 20, ROW_H - 0.8, "6.  AI brain answers", NAVY, fs=9.5)
ax.add_patch(FancyBboxPatch(
    (26, y6), 20, ROW_H - 0.8,
    boxstyle="round,pad=0.25,rounding_size=1.2",
    linewidth=0.6, edgecolor="#b0bec5", facecolor="#f5f7fa", zorder=2))
ax.text(36, y6 + (ROW_H - 0.8) / 2,
        "WHY: LLM already knows planes & bridges.",
        ha="center", va="center", fontsize=8.2, color="#37474f", style="italic")

# Arrow inside zone
down_arrow(14, y5, y6 + ROW_H - 0.8 + 0.2)

# Out of zone arrow
down_arrow(13, pz_bot, pz_bot - GAP - 0.2)

# Step 7 + 8
y7 = pz_bot - GAP - ROW_H
box(2, y7, 22, ROW_H, "7.  Count the 6 votes", GREEN, fs=9.5)
ax.add_patch(FancyBboxPatch(
    (25, y7), 23, ROW_H,
    boxstyle="round,pad=0.25,rounding_size=1.2",
    linewidth=0.6, edgecolor="#b0bec5", facecolor="#f5f7fa", zorder=2))
ax.text(36.5, y7 + ROW_H / 2,
        "WHY: 6 votes safer than 1.",
        ha="center", va="center", fontsize=8.5, color="#37474f", style="italic")

down_arrow(13, y7, y7 - GAP + 0.1)

y8 = y7 - ROW_H - GAP
box(2, y8, 22, ROW_H, "8.  Show + log result", BLUE, fs=9.5)
ax.add_patch(FancyBboxPatch(
    (25, y8), 23, ROW_H,
    boxstyle="round,pad=0.25,rounding_size=1.2",
    linewidth=0.6, edgecolor="#b0bec5", facecolor="#f5f7fa", zorder=2))
ax.text(36.5, y8 + ROW_H / 2,
        "WHY: logs help debug; user sees clear result.",
        ha="center", va="center", fontsize=8.5, color="#37474f", style="italic")

down_arrow(13, y8, y8 - GAP + 0.1)

# Step 9 — Save to DB
y9 = y8 - ROW_H - GAP
box(2, y9, 22, ROW_H, "9.  Save to SQLite DB", "#8e24aa", fs=9.5)
ax.add_patch(FancyBboxPatch(
    (25, y9), 23, ROW_H,
    boxstyle="round,pad=0.25,rounding_size=1.2",
    linewidth=0.6, edgecolor="#b0bec5", facecolor="#f5f7fa", zorder=2))
ax.text(36.5, y9 + ROW_H / 2,
        "WHY: dashboard + audit + replay + future training data.",
        ha="center", va="center", fontsize=8.5, color="#37474f", style="italic")

# Dashboard panel directly under step 9 — visually attached, same width as step boxes
ax.add_patch(FancyBboxPatch(
    (2, y9 - 5.8), 46, 4.5,
    boxstyle="round,pad=0.3,rounding_size=1.5",
    linewidth=1.4, edgecolor="#8e24aa", facecolor="#f3e5f5", zorder=0))
# Connect step 9 -> dashboard with a short arrow flush to the box edge
down_arrow(13, y9 - 0.1, y9 - 1.4, color="#8e24aa")
ax.text(25, y9 - 2.9, "History Dashboard tab  -  reads from the same DB",
        ha="center", fontsize=10, fontweight="bold", color="#4a148c")
ax.text(25, y9 - 4.5,
        "metric cards  +  filter  +  table  +  per-row details  +  delete",
        ha="center", fontsize=8.3, color="#6a1b9a", style="italic")

# ══════════════════════════════════════════════════════════════════
# RIGHT COLUMN — Parts 2, 3, 4
# ══════════════════════════════════════════════════════════════════

# ── PART 2 — Plane size visual clues (top of right column) ───────────────────
ax.text(51, 93, "PART 2.  How the AI Tells BIG vs SMALL Planes",
        fontsize=12, fontweight="bold", color=NAVY)
ax.plot([51, 98], [92.3, 92.3], color="#90a4ae", linewidth=0.7)

# Big container
ax.add_patch(FancyBboxPatch(
    (51, 56), 47, 35,
    boxstyle="round,pad=0.4,rounding_size=1.8",
    linewidth=1.2, edgecolor="#01579b", facecolor="#f5fbff", zorder=0))

# Column labels
ax.text(63, 89.5, "BIG  (wide-body)", ha="center", fontsize=10.5,
        fontweight="bold", color="#0d47a1")
ax.text(86, 89.5, "SMALL  (narrow-body)", ha="center", fontsize=10.5,
        fontweight="bold", color="#bf360c")
ax.plot([74.5, 74.5], [57.5, 88.5], color="#cfd8dc", linewidth=0.6)

# Helper for clue rows
def clue_row(y_off, label, big, small):
    base = 87.5 - y_off
    ax.text(74.5, base + 1.4, label, ha="center", fontsize=8.0,
            fontweight="bold", color="#37474f")
    ax.text(63, base, big, ha="center", fontsize=8.4, color="#1a237e")
    ax.text(86, base, small, ha="center", fontsize=8.4, color="#3e2723")
    ax.plot([52, 97], [base - 1.4, base - 1.4], color="#cfd8dc", linewidth=0.4)

clue_row(0.5,  "1. Body height vs trucks",        "Taller than fuel trucks",   "Same as buses")
clue_row(4.0,  "2. Engine diameter",              "Person's height",            "Head-height")
clue_row(7.5,  "3. Wheels per main leg",          "4 or 6 (a 'bogie')",         "Only 2")
clue_row(11.0, "4. Door pairs",                   "3 or more",                  "Usually 2")
clue_row(14.5, "5. Cabin windows per side",       "Many (long body)",           "Fewer (short body)")
clue_row(18.0, "6. Distance from ground",         "Sits HIGH",                  "Sits LOW")
clue_row(21.5, "7. Examples",
         "747 / 767 / 777 / 787\nA330 / A350 / A380",
         "737 / 757\nA319-A321, E175")

# ── PART 3 — Jet bridge + stairs ────────────────────────────────────────────
ax.text(51, 53, "PART 3.  Jet Bridge and Stairs — visual signs",
        fontsize=12, fontweight="bold", color=NAVY)
ax.plot([51, 98], [52.3, 52.3], color="#90a4ae", linewidth=0.7)

# Jet bridge
ax.add_patch(FancyBboxPatch(
    (51, 31), 22.5, 20,
    boxstyle="round,pad=0.3,rounding_size=1.6",
    linewidth=1.2, edgecolor="#2e7d32", facecolor="#e8f5e9", zorder=0))
ax.text(62.25, 48.8, "Jet bridge JOINED?",
        ha="center", fontsize=10.5, fontweight="bold", color="#1b5e20")
for i, t in enumerate([
    "• Black folding cover at door",
    "• Glass walkway tube",
    "• Metal arm from gate",
    "• Door 'capped', not open to sky",
]):
    ax.text(62.25, 46.0 - i * 2.4, t, ha="center", fontsize=8.5, color="#1b5e20")
ax.text(62.25, 33, "Answer: YES / NO / NOT CLEAR",
        ha="center", fontsize=8.2, color="#37474f", fontweight="bold")

# Stairs
ax.add_patch(FancyBboxPatch(
    (75.5, 31), 22.5, 20,
    boxstyle="round,pad=0.3,rounding_size=1.6",
    linewidth=1.2, edgecolor="#ef6c00", facecolor="#fff8e1", zorder=0))
ax.text(86.75, 48.8, "Stairs JOINED?",
        ha="center", fontsize=10.5, fontweight="bold", color="#bf360c")
for i, t in enumerate([
    "• Portable steps at door",
    "• Red / yellow / white metal",
    "• People walking up or down",
    "• If bridge is there, stairs = NO",
]):
    ax.text(86.75, 46.0 - i * 2.4, t, ha="center", fontsize=8.5, color="#bf360c")
ax.text(86.75, 33, "Answer: YES / NO / NOT CLEAR",
        ha="center", fontsize=8.2, color="#37474f", fontweight="bold")

# ── PART 4 — The 3 pictures per frame ───────────────────────────────────────
ax.text(51, 28, "PART 4.  The 3 pictures sent to the AI per frame",
        fontsize=12, fontweight="bold", color=NAVY)
ax.plot([51, 98], [27.3, 27.3], color="#90a4ae", linewidth=0.7)

box(51, 18, 15.0, 7, "Picture A:\nFull scene", "#e3f2fd", "#0d3a55", fs=9.5)
ax.text(58.5, 15.5, "(context: angle, scale)", ha="center", fontsize=8.0,
        color="#37474f", style="italic")

box(67.5, 18, 15.0, 7, "Picture B:\nPlane only\n(blurred bg)",
    "#e8f5e9", "#1b5e20", fs=9.0)
ax.text(75, 15.5, "(best for plane size)", ha="center", fontsize=8.0,
        color="#37474f", style="italic")

box(83, 18, 15.0, 7, "Picture C:\nDoor close-up",
    "#fff3e0", "#5d3a00", fs=9.5)
ax.text(90.5, 15.5, "(best for bridge / stairs)", ha="center", fontsize=8.0,
        color="#37474f", style="italic")


from pathlib import Path

DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"
DOCS_DIR.mkdir(parents=True, exist_ok=True)
out_path = DOCS_DIR / "architecture_diagram.png"

plt.tight_layout()
fig.savefig(out_path, dpi=170, bbox_inches="tight", facecolor=WHITE)
print(f"saved {out_path}")
