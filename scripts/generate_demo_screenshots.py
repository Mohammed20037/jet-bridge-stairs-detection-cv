"""
Generate three repo-ready demo screenshots by running the AeroVision pipeline
end-to-end on a real test video.

Writes:
  screenshots/ui_overview.png  — input frame + YOLO box + masked + door crop
  screenshots/results.png      — final result card (mimics Streamlit UI)
  screenshots/timeline.png     — multi-frame timeline grid

Only purpose: produce static visuals for the README. Not part of runtime.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from video_processor import VideoProcessor  # noqa: E402
from detector import AircraftDetector  # noqa: E402
from segmentor import AircraftSegmentor  # noqa: E402
from groq_analyzer import GroqAnalyzer  # noqa: E402

OUT = ROOT / "screenshots"
OUT.mkdir(exist_ok=True)

VIDEO = ROOT / "video_tests" / "videoplayback.mp4"
NUM_FRAMES = 6

BG = "#040d19"
PANEL = "#0a1929"
ACCENT = "#4fc3f7"
TEXT = "#e3f2fd"
MUTED = "#78909c"
GOOD = "#66bb6a"
WARN = "#ef5350"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "axes.edgecolor": "#1a2d40",
    "axes.labelcolor": TEXT,
    "text.color": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "font.family": "DejaVu Sans",
})


def bgr2rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def main() -> None:
    if not VIDEO.exists():
        print(f"Video not found: {VIDEO}")
        sys.exit(1)

    api_key = os.environ.get("GROQ_API_KEY", "")
    if not api_key:
        print("GROQ_API_KEY missing — cannot produce results.png")
        sys.exit(1)

    print(f"Loading video: {VIDEO.name}")
    detector = AircraftDetector()
    segmentor = AircraftSegmentor()
    analyzer = GroqAnalyzer(api_key=api_key)

    vp = VideoProcessor()
    frames = vp.extract_best_frames(str(VIDEO),
                                    num_frames=NUM_FRAMES,
                                    detector=detector)
    print(f"Selected {len(frames)} frames.")

    # Per-frame artefacts: segmentation + door crop
    per_frame = []
    for f in frames:
        img = f["frame"]
        seg_dets = segmentor.segment(img)
        best_seg = segmentor.best_detection(seg_dets)
        masked = None
        door = None
        if best_seg is not None:
            masked = segmentor.masked_aircraft_image(img, best_seg["mask"])
            door = segmentor.door_region_image(
                img, best_seg["mask"], best_seg["bbox"]
            )
        per_frame.append({
            "frame_info": f,
            "seg": best_seg,
            "masked": masked,
            "door": door,
        })

    # Pick the highest YOLO-score frame for the LLM call
    per_frame_sorted = sorted(
        per_frame,
        key=lambda a: a["frame_info"].get("yolo_score", 0.0),
        reverse=True,
    )
    best = per_frame_sorted[0]
    print(f"Best frame at t={best['frame_info']['timestamp']:.1f}s "
          f"(YOLO score={best['frame_info']['yolo_score']:.2f})")

    print("Calling Groq LLM on best frame ...")
    llm = analyzer.analyze_frame(
        best["frame_info"]["frame"],
        aircraft_bbox=best["frame_info"].get("aircraft_bbox"),
        masked_aircraft=best["masked"],
        door_region=best["door"],
    )
    print(f"LLM: type={llm.get('aircraft_type')} "
          f"bridge={llm.get('jet_bridge_connected')} "
          f"stairs={llm.get('stairs_connected')}")

    # ---------------- SCREENSHOT 1: pipeline overview ----------------
    fig = plt.figure(figsize=(15, 6))
    fig.suptitle("AeroVision — Pipeline Output on a Real Gate Video",
                 fontsize=18, color=ACCENT, fontweight="bold", y=0.98)
    gs = GridSpec(1, 3, figure=fig, wspace=0.06,
                  left=0.02, right=0.98, top=0.86, bottom=0.04)

    titles = [
        "Input frame  +  YOLOv8n detection",
        "YOLOv8n-seg masked aircraft",
        "Door-region crop  (LLM input)",
    ]
    img_a = best["frame_info"]["frame"].copy()
    bbox = best["frame_info"].get("aircraft_bbox")
    if bbox is not None:
        x1, y1, x2, y2 = [int(v) for v in bbox]
        cv2.rectangle(img_a, (x1, y1), (x2, y2), (0, 195, 247), 4)
        score = best["frame_info"].get("yolo_score", 0.0)
        label = f"airplane {score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(img_a, (x1, max(0, y1 - th - 12)),
                      (x1 + tw + 12, y1), (0, 195, 247), -1)
        cv2.putText(img_a, label, (x1 + 6, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (4, 13, 25), 2)

    imgs = [img_a,
            best["masked"] if best["masked"] is not None else img_a,
            best["door"] if best["door"] is not None else img_a]

    for i, (t, im) in enumerate(zip(titles, imgs)):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(bgr2rgb(im))
        ax.set_title(t, color=ACCENT, fontsize=12, pad=8)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.savefig(OUT / "ui_overview.png", dpi=150,
                facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    print("Wrote screenshots/ui_overview.png")

    # ---------------- SCREENSHOT 2: results card ----------------
    fig = plt.figure(figsize=(14, 8))
    fig.suptitle("AEROVISION   —   DETECTION RESULTS",
                 fontsize=22, color=ACCENT, fontweight="bold", y=0.96)
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1, 0.35],
                  left=0.04, right=0.96, top=0.86, bottom=0.05,
                  hspace=0.35, wspace=0.15)

    def status_text(field: str) -> str:
        v = llm.get(field, "UNCLEAR")
        if v == "YES":
            return "CONNECTED"
        if v == "NO":
            return "NOT CONNECTED"
        return "UNCLEAR"

    body_type = llm.get("aircraft_type", "UNKNOWN")
    body_model = llm.get("aircraft_model_guess", "—") or "—"
    body_conf = int(llm.get("aircraft_type_confidence", 0) * 100)
    bridge = status_text("jet_bridge_connected")
    bridge_conf = int(llm.get("jet_bridge_confidence", 0) * 100)
    stairs = status_text("stairs_connected")
    stairs_conf = int(llm.get("stairs_confidence", 0) * 100)

    cards = [
        ("Body Type", body_type, f"Model: {body_model}", f"{body_conf}% confidence"),
        ("Jet Bridge", bridge, "Passenger boarding bridge", f"{bridge_conf}% confidence"),
        ("Stairs", stairs, "Mobile airstairs", f"{stairs_conf}% confidence"),
    ]
    for i, (title, value, sub, conf) in enumerate(cards):
        ax = fig.add_subplot(gs[0, i])
        ax.set_facecolor(PANEL)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor("#1a2d40")
            s.set_linewidth(1.5)
        ax.text(0.5, 0.88, title, ha="center", va="center",
                fontsize=15, color=ACCENT, fontweight="bold")
        colour = GOOD if value == "CONNECTED" else (
            WARN if value == "NOT CONNECTED" else TEXT)
        ax.text(0.5, 0.56, value, ha="center", va="center",
                fontsize=22, color=colour, fontweight="bold")
        ax.text(0.5, 0.30, sub, ha="center", va="center",
                fontsize=11, color=MUTED)
        ax.text(0.5, 0.13, conf, ha="center", va="center",
                fontsize=11, color=TEXT)

    # Status banner
    status_ax = fig.add_subplot(gs[1, :])
    status_ax.set_facecolor(PANEL)
    status_ax.set_xticks([])
    status_ax.set_yticks([])
    for s in status_ax.spines.values():
        s.set_edgecolor("#1a2d40")
        s.set_linewidth(1.5)

    if llm.get("jet_bridge_connected") == "YES":
        banner = "Jet bridge CONNECTED — aircraft is at gate"
        sub = "Boarding in progress. Not ready for pushback."
        colour = GOOD
    elif llm.get("stairs_connected") == "YES":
        banner = "Stairs CONNECTED — apron boarding in progress"
        sub = "Mobile airstairs attached at door."
        colour = "#fbc02d"
    elif (llm.get("jet_bridge_connected") == "NO"
          and llm.get("stairs_connected") == "NO"):
        banner = "Neither connected — aircraft may be preparing for pushback"
        sub = "All boarding equipment retracted."
        colour = WARN
    else:
        banner = "Status UNCLEAR"
        sub = "Insufficient visual evidence."
        colour = MUTED

    status_ax.text(0.5, 0.62, banner, ha="center", va="center",
                   fontsize=18, color=colour, fontweight="bold")
    status_ax.text(0.5, 0.22, sub, ha="center", va="center",
                   fontsize=12, color=MUTED)

    fig.savefig(OUT / "results.png", dpi=150,
                facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    print("Wrote screenshots/results.png")

    # ---------------- SCREENSHOT 3: timeline ----------------
    n = len(per_frame)
    cols = 3
    rows = (n + cols - 1) // cols

    fig = plt.figure(figsize=(15, 4.2 * rows + 1))
    fig.suptitle(f"Frame Timeline   —   {n} frames analysed",
                 fontsize=18, color=ACCENT, fontweight="bold", y=0.97)
    gs = GridSpec(rows, cols, figure=fig, hspace=0.30, wspace=0.06,
                  left=0.02, right=0.98, top=0.92, bottom=0.04)

    by_time = sorted(per_frame,
                     key=lambda a: a["frame_info"]["timestamp"])
    for i, a in enumerate(by_time):
        r, c = divmod(i, cols)
        ax = fig.add_subplot(gs[r, c])
        img = a["frame_info"]["frame"].copy()
        bbox = a["frame_info"].get("aircraft_bbox")
        if bbox is not None:
            x1, y1, x2, y2 = [int(v) for v in bbox]
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 195, 247), 3)
        ax.imshow(bgr2rgb(img))
        ax.set_xticks([])
        ax.set_yticks([])
        ts = a["frame_info"]["timestamp"]
        ys = a["frame_info"].get("yolo_score", 0.0)
        ax.set_title(f"t = {ts:.1f}s   ·   YOLO {ys:.2f}",
                     color=TEXT, fontsize=11, pad=6)

    fig.savefig(OUT / "timeline.png", dpi=130,
                facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    print("Wrote screenshots/timeline.png")

    print("\nAll three screenshots generated.")


if __name__ == "__main__":
    main()
