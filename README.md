# AeroVision — Aircraft Pre-Takeoff Gate Analysis System

A production-grade computer-vision pipeline that analyses airport gate video to determine:

- **Aircraft body type** — wide-body vs. narrow-body
- **Jet bridge connection** — is the passenger boarding bridge physically attached?
- **Boarding stairs connection** — are mobile airstairs physically attached?

All three are detected simultaneously from a single uploaded video, across multiple frames, with a majority-vote aggregation strategy and a built-in anti-hallucination guard.

![System Architecture](screenshots/architecture.png)

---

## Demo

Real outputs from running the pipeline on a gate-side aircraft video.

### Pipeline output — YOLO detection, segmentation mask, door-region crop
![Pipeline output](screenshots/ui_overview.png)

### Detection result card
![Detection results](screenshots/results.png)

### Frame-by-frame timeline
![Frame timeline](screenshots/timeline.png)

---

## Table of Contents

1. [Why This Exists](#1-why-this-exists)
2. [Architecture Overview](#2-architecture-overview)
3. [Pipeline Deep-Dive](#3-pipeline-deep-dive)
4. [File Structure](#4-file-structure)
5. [Setup & Installation](#5-setup--installation)
6. [Running the App](#6-running-the-app)
7. [Running the Tests](#7-running-the-tests)
8. [Configuration](#8-configuration)
9. [Detection Logic Explained](#9-detection-logic-explained)
10. [Anti-Hallucination Guard](#10-anti-hallucination-guard)
11. [Confidence & Voting Policy](#11-confidence--voting-policy)
12. [GUI Walkthrough](#12-gui-walkthrough)
13. [Known Limitations](#13-known-limitations)
14. [Why Not Train a Custom Model?](#14-why-not-train-a-custom-model)
15. [Future Roadmap](#15-future-roadmap)

---

## 1. Why This Exists

At an airport gate, two critical questions must be answered before pushback:

1. **What kind of aircraft is this?** (Wide-body needs different ground equipment than narrow-body.)
2. **Has all boarding equipment been disconnected?** (Jet bridge and/or mobile stairs must be retracted before the aircraft can move.)

Answering these questions from CCTV or tarmac camera footage — without any manual labelling, any custom-trained model, or any per-airport configuration — is what AeroVision does.

---

## 2. Architecture Overview

```
                        ┌─────────────────────────────────┐
                        │          VIDEO FILE              │
                        │   (MP4 / AVI / MOV / MKV / WMV) │
                        └────────────────┬────────────────┘
                                         │
                              ┌──────────▼──────────┐
                              │   VideoProcessor     │
                              │  Smart frame sampler │
                              │  (YOLO-guided, full  │
                              │   video coverage)    │
                              └──────────┬──────────┘
                                         │  N best frames
                         ┌───────────────▼───────────────┐
                         │        AircraftSegmentor        │
                         │   YOLOv8n-seg (COCO class 4)   │
                         │   • Pixel-level aircraft mask   │
                         │   • Background blur/dim         │
                         │   • Door-region crop            │
                         └───────────────┬───────────────┘
                                         │  3 images per frame:
                                         │  full frame + masked + door crop
                         ┌───────────────▼───────────────┐
                         │          GroqAnalyzer           │
                         │   Groq LLaMA-4 Scout (vision)  │
                         │   Zero-shot reasoning on all   │
                         │   3 images simultaneously      │
                         │   → JSON with 8 fields         │
                         └───────────────┬───────────────┘
                                         │  Per-frame JSON results
                         ┌───────────────▼───────────────┐
                         │         Aggregator             │
                         │   Weighted majority vote       │
                         │   across all frames            │
                         │   Anti-hallucination guard     │
                         └───────────────┬───────────────┘
                                         │
                         ┌───────────────▼───────────────┐
                         │         Streamlit UI           │
                         │   3 result cards + status      │
                         │   banner + frame timeline      │
                         └───────────────────────────────┘
```

### Why this architecture?

The system deliberately avoids a custom-trained neural network. See [Section 14](#14-why-not-train-a-custom-model) for a detailed explanation. The short answer: there is no labelled training dataset for jet bridges or airstairs, and building one would take months. The LLM vision approach delivers production-quality results from day one with zero labelled data.

---

## 3. Pipeline Deep-Dive

### Step 1 — Smart Frame Extraction (`video_processor.py`)

Naively sampling every N-th frame fails for two reasons:
- If the jet bridge connects in the last 10 seconds of a 2-minute video, naive sampling at the start misses it.
- Some frames have terrible aircraft visibility (aircraft partially off-screen, obscured by vehicles, etc.).

**What AeroVision does instead:**

1. Sample a large **pool** of candidate frames from `linspace(0, total_frames-1, pool_size)` where `pool_size = max(num_frames × 5, 40)`. This guarantees coverage of the entire video.
2. Run **YOLOv8n** on every candidate frame to score it by aircraft detection confidence.
3. Pick the top `num_frames` highest-scoring frames (i.e., those where the aircraft is most clearly visible).
4. Sort the chosen frames chronologically so the timeline makes sense.
5. **Fallback:** if YOLO detects nothing (unusual camera angle, very small aircraft), fall back to evenly-spaced sampling rather than returning an empty set.

Result: you always get frames from across the full video, biased toward the frames where the aircraft is clearest.

### Step 2 — Segmentation (`segmentor.py`)

For each chosen frame, `AircraftSegmentor` runs **YOLOv8n-seg** (the segmentation variant of YOLOv8 nano) on COCO class 4 (`airplane`). This produces a **pixel-level mask** of the aircraft body.

Three derived images are produced:

| Image | Purpose |
|---|---|
| **Masked aircraft** | Aircraft pixels kept sharp; background blurred to 70% brightness. Removes terminal buildings, vehicles, and ground clutter so the LLM sees only the aircraft shape. |
| **Door-region crop** | A tight crop of the aircraft's forward door area (top-right quarter of bounding box, extended outward to capture the jet bridge arm or stair unit). Best image for connection detection. |
| **Full frame** | Kept for overall context — camera angle, surrounding equipment, scale reference. |

All three are sent to the LLM simultaneously per frame.

### Step 3 — LLM Visual Reasoning (`groq_analyzer.py`)

**Model:** `meta-llama/llama-4-scout-17b-16e-instruct` via Groq's inference API.

The prompt instructs the model to perform three independent tasks on the provided images:

**Task 1 — Body type:**
Judges wide-body vs. narrow-body from ground-level cues: fuselage height relative to ground vehicles, engine diameter, landing gear bogie size, number of door pairs. These are reliable even from oblique camera angles.

**Task 2 — Jet bridge:**
Looks for the accordion/bellows fabric hood, enclosed walkway with windows, metal arm from terminal, or "capped" door area. Instructs the model to answer YES even if only partial evidence is present (bridge may be off-camera in some frames).

**Task 3 — Boarding stairs:**
Looks for a portable stair unit (typically red/yellow/orange/white metal steps) physically touching the aircraft door sill, or passengers walking up/down steps to the aircraft. Specifically distinct from jet bridge — stairs are mobile, open-air, and roll up from the apron.

The model returns a single JSON object per frame:

```json
{
  "aircraft_detected": true,
  "aircraft_type": "NARROW-BODY",
  "aircraft_type_confidence": 0.87,
  "aircraft_model_guess": "Airbus A320",
  "jet_bridge_connected": "YES",
  "jet_bridge_confidence": 0.91,
  "stairs_connected": "NO",
  "stairs_confidence": 0.88,
  "key_visual_clues": "accordion seal visible at L1 door, compact fuselage",
  "reasoning": "Bellows seal at forward door confirms jet bridge. Narrow fuselage profile."
}
```

**JSON parsing is robust:** handles plain JSON, markdown-fenced JSON (` ```json ... ``` `), JSON inside prose, and JSON arrays. If the model returns something unparseable, the frame falls back to a safe all-UNKNOWN/UNCLEAR response — never crashing the pipeline.

### Step 4 — Aggregation (`groq_analyzer.py → aggregate()`)

The aggregator collects all per-frame results and applies a **weighted voting policy** separately for each of the three detection targets.

See [Section 11](#11-confidence--voting-policy) for the full voting rules.

---

## 4. File Structure

```
aircraft_cv_project/
│
├── app.py                       # Streamlit web app (entry point)
├── config.py                    # All settings + env-var overrides
├── auth.py                      # Token gate for the UI
├── logging_setup.py             # Rotating file + stderr logging
├── pipeline.py                  # Parallel per-frame analyser
├── groq_analyzer.py             # LLM prompt, JSON parsing, aggregation
├── video_processor.py           # YOLO-guided smart frame sampling
├── detector.py                  # YOLOv8n detection wrapper
├── segmentor.py                 # YOLOv8n-seg segmentation wrapper
│
├── requirements.txt             # Runtime dependencies
├── requirements-dev.txt         # Test/dev dependencies (pytest, etc.)
├── Dockerfile  .dockerignore    # One-command container build
│
├── screenshots/                 # Architecture diagram + demo screenshots
│   ├── architecture.png         # System architecture diagram
│   ├── ui_overview.png          # Pipeline output: YOLO + mask + door crop
│   ├── results.png              # Detection result card
│   └── timeline.png             # Frame-by-frame timeline
│
├── scripts/                     # One-off helper scripts (not runtime)
│   ├── download_dataset.py      # FGVC-Aircraft + OpenImages downloader
│   ├── make_diagram.py          # Regenerates the architecture PNG
│   └── make_doc.py              # Regenerates the .docx documentation
│
├── tests/
│   ├── test_suite.py            # 62 original unit + scenario tests
│   ├── test_production.py       # 20 production-hardening tests
│   └── test_aggressive.py       # 1000+ parametrized pytest cases
│
├── .github/workflows/ci.yml     # GitHub Actions: tests + Docker build
│
├── yolov8n.pt  yolov8n-seg.pt   # YOLO weights (auto-downloaded if missing)
│
├── dataset/                     # Optional local training data (gitignored)
├── video_tests/                 # Optional local sample videos (gitignored)
├── logs/                        # Runtime log output (gitignored)
│
├── .env                         # GROQ_API_KEY (never commit)
└── .env.example                 # Safe template of every env var
```

**Every file's role:**

| File | Role | Can you delete it? |
|---|---|---|
| `app.py` | Streamlit UI + orchestration | No — entry point |
| `config.py` | Central tuning constants | No — imported everywhere |
| `auth.py` | Optional token gate | No (no-op if no token set) |
| `logging_setup.py` | Real Python logging | No |
| `pipeline.py` | Parallel frame analysis | No |
| `groq_analyzer.py` | LLM call + JSON + aggregation | No — core logic |
| `video_processor.py` | Frame sampling | No — core logic |
| `detector.py` | YOLO bounding-box wrapper | No |
| `segmentor.py` | YOLO segmentation wrapper | No |
| `scripts/download_dataset.py` | One-off dataset downloader | Optional |
| `scripts/make_diagram.py` | Regenerates architecture PNG | Optional |
| `scripts/make_doc.py` | Regenerates the .docx | Optional |
| `tests/*.py` | Test suites | Keep |
| `yolov8n*.pt` | Model weights | Required at runtime (auto-downloads if missing) |
| `.env` | Your API key | Required at runtime |
| `.env.example` | Template of all env vars | Keep |
| `requirements.txt` | Runtime deps | Required |
| `requirements-dev.txt` | Test deps | Required for CI / running tests |

---

## 5. Setup & Installation

### Prerequisites

- Python 3.9 or higher
- A free [Groq API key](https://console.groq.com) (LLaMA-4 Scout is free-tier eligible)

### Install

```bash
# Clone the repo
git clone <your-repo-url>
cd aircraft_cv_project

# Create and activate a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Linux / Mac
venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt
```

### Configure your API key

```bash
# Copy the template
cp .env.example .env

# Edit .env and replace the placeholder
# GROQ_API_KEY=gsk_your_actual_key_here
```

The `.env` file is loaded automatically by `python-dotenv` when the app starts. **Never commit `.env` to version control** — it contains your secret key. The `.gitignore` should already exclude it.

### Model weights

`yolov8n.pt` and `yolov8n-seg.pt` are included in the repository. If they are missing, Ultralytics will auto-download them on first run (requires internet access).

---

## 6. Running the App

```bash
streamlit run app.py
```

The app opens at **http://localhost:8501** in your browser.

### What to upload

Upload any ground-level airport gate video in MP4, AVI, MOV, MKV, or WMV format. The video should show an aircraft at a terminal gate or remote stand. The system works best with:

- Duration: 5 seconds to 10 minutes
- Camera angle: ground level, tarmac or gate level (NOT satellite or overhead)
- Visibility: aircraft clearly in frame for at least some portion of the video

### Workflow

1. Upload a video — video metadata (duration, resolution, FPS, frame count) appears immediately.
2. Optionally expand **Analysis Settings** to adjust frame count (3–12) and YOLO confidence threshold (0.1–0.9).
3. Click **Analyze Aircraft**.
4. Watch the progress bar as each frame is processed.
5. View the three detection result cards and the pre-takeoff status banner.
6. Expand **Frame Timeline** to see the per-frame breakdown with annotated images.

---

## 7. Running the Tests

The test suite runs entirely **without** a Groq API key or internet connection. All Groq API calls are mocked.

```bash
python tests/test_suite.py
```

Expected output: **62 tests, 0 failures**.

### What the tests cover

| Test Class | Count | What it tests |
|---|---|---|
| `TestJsonParsing` | 9 | JSON extraction from plain, fenced, prefixed, array, incomplete, and empty responses |
| `TestFallback` | 4 | Fallback dict has all required keys, correct defaults, and error message |
| `TestAggregate` | 20 | Aircraft presence threshold, body type voting, jet bridge rules, stairs rules, output keys, frame preservation |
| `TestAnalyzeFrame` | 8 | API errors → fallback, non-JSON → fallback, no aircraft in frame, with/without bbox and crops, stairs field |
| `TestVideoProcessor` | 6 | Full-video frame coverage, frame count, even spacing, YOLO fallback, YOLO-guided selection |
| `TestEdgeCases` | 8 | Single frame, all-UNCLEAR, zero confidence, no-aircraft hallucination, stairs midway, bridge last frame |
| `TestConfidencePolicy` | 7 | All three weighted voting rules verified precisely |

---

## 8. Configuration

### Environment variables (`.env`)

| Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | Yes | Your Groq API key (`gsk_...`). Get one free at console.groq.com |

### In-app settings (Analysis Settings expander)

| Setting | Default | Range | Effect |
|---|---|---|---|
| Frames to sample | 6 | 3–12 | How many frames to send to the LLM. More = more accurate but slower and costs more API tokens. |
| YOLO confidence threshold | 0.20 | 0.1–0.9 | Minimum YOLO detection confidence for a frame to count as "aircraft detected". Lower = detect more candidate frames; raise if you get too many false positives on busy scenes. |

### Model settings (`groq_analyzer.py`)

| Constant | Value | Description |
|---|---|---|
| `MODEL` | `meta-llama/llama-4-scout-17b-16e-instruct` | The Groq-hosted vision LLM. LLaMA-4 Scout supports multi-image inputs. |
| `temperature` | `0.05` | Near-zero temperature for deterministic, consistent responses. |
| `max_tokens` | `500` | Enough for the JSON response with reasoning. |

---

## 9. Detection Logic Explained

### Aircraft body type

Detected from ground-level visual cues, not from the aircraft registration number or markings:

| Feature | Wide-body clue | Narrow-body clue |
|---|---|---|
| Fuselage height | Dwarfs ground vehicles and people | More compact, closer to ground |
| Engine diameter | Enormous — nearly as tall as a person | Smaller, more modest |
| Landing gear | 4-wheel or 6-wheel bogies | Simple 2-wheel per leg |
| Doors | Multiple pairs along the fuselage | Fewer, smaller doors |

Model examples:
- **Wide-body:** Boeing 747, 767, 777, 787 · Airbus A330, A340, A350, A380
- **Narrow-body:** Boeing 737, 757 · Airbus A319, A320, A321 · Embraer E-jets

### Jet bridge connection

The jet bridge (also called jetway or passenger boarding bridge) is an enclosed walkway that extends from the terminal building to the aircraft door. From ground level it appears as:

- A black accordion/bellows fabric hood around the forward door
- A gray or white metal arm extending from the terminal
- The door area looks "capped" or funnelled rather than open to sky
- From the side: an enclosed walkway with windows connecting terminal to aircraft

The system answers **YES** if any of these signs are visible. It answers **NO** only if the door area is clearly open to the air with no bridge structure at all.

### Boarding stairs connection

Passenger boarding stairs (airstairs) are mobile stairways that roll up to the aircraft door when no jet bridge is available. They are the alternative boarding method used at:

- Remote stands (aircraft parked away from the terminal)
- Smaller airports without jet bridges
- Low-cost carrier operations

They appear as a portable metal staircase (commonly red, yellow, white, or orange) physically touching or attached to the aircraft door sill. The system distinguishes these from jet bridges — if a jet bridge is present, stairs are reported as NOT connected.

---

## 10. Anti-Hallucination Guard

A key production concern with any LLM-based system is **hallucination** — the model confidently reporting things that aren't in the image.

AeroVision implements a frame-level and aggregate-level guard:

**Frame level:** The prompt explicitly instructs the model: *"If the image does NOT contain an aircraft, set aircraft_detected: false and use UNKNOWN/UNCLEAR for all other fields. Do NOT hallucinate an aircraft that is not present."*

**Aggregate level:** After all frames are processed, the system computes the **aircraft presence ratio** = (frames where `aircraft_detected: true`) ÷ (total frames).

- If this ratio is **< 30%**, `aircraft_present` is set to `False` and the UI shows a red warning banner asking the user to upload a valid aircraft video.
- No body type, jet bridge, or stairs result is shown.

This means: even if the LLM hallucinates a narrow-body aircraft with a connected jet bridge in 5 out of 6 frames of a video showing an empty runway, but YOLO also detects no aircraft in those frames, the system blocks the result rather than displaying a false finding.

---

## 11. Confidence & Voting Policy

For each of the three binary detections (jet bridge YES/NO/UNCLEAR and stairs YES/NO/UNCLEAR), the aggregator applies a three-rule weighted policy — because a connection might only be visible in some frames (camera angle, occlusion, timing):

### Rule 1 — Overwhelming NO
If ≥ 50% of frames say NO and < 33% say YES → report **NO**.

*Rationale: when most frames clearly show no connection, it's not connected.*

### Rule 2 — High-confidence YES minority
If ≥ 33% of frames say YES **and** the average YES confidence ≥ 0.65 → report **YES**.

*Rationale: a jet bridge or stair unit may only be visible from certain angles. One third of frames with high confidence is strong enough evidence.*

### Rule 3 — Isolated YES with no contradictions
If at least 1 frame says YES, zero frames say NO, and the average YES confidence ≥ 0.75 → report **YES**.

*Rationale: if no frame directly contradicts the YES claim and confidence is high, it's almost certainly connected.*

### Fallback — Majority vote
If none of the three rules fire, the label with the most votes wins. This is the safe default for ambiguous situations.

### Aircraft body type
Uses a simpler rule: the most-voted type wins, but only if it appears in ≥ 50% of frames (consistency ≥ 50%). If the type vote is too split, the system reports **UNKNOWN** rather than guessing.

---

## 12. GUI Walkthrough

The UI has no sidebar — everything is on a single page.

```
┌──────────────────────────────────────────────────────────┐
│                     ✈ AEROVISION                         │  ← Hero banner
│    Aircraft Pre-Takeoff Gate Analysis · Multi-Frame AI   │
│  [YOLOv8n-seg] [Groq LLaMA-4 Scout] [Jet Bridge] ...    │  ← Feature tags
└──────────────────────────────────────────────────────────┘

UPLOAD VIDEO ─────────────────────────────────────────────
[ Drop file here ]
▶ ⚙ Analysis Settings   ← collapsed by default

VIDEO INFO ────────────────────────────────────────────────
[ 37.7s ] [ 360×640 ] [ 30.0 FPS ] [ 1131 frames ] [ 6 ]

[ 🚀 Analyze Aircraft ]  ← big red primary button

Analysis complete ✓  ████████████████████████████████ 100%

DETECTION RESULTS ─────────────────────────────────────────
┌──────────────┐  ┌──────────────┐  ┌──────────────┐
│ ✈ Body Type  │  │ 🚪 Jet Bridge│  │ 🪜 Stairs    │
│ NARROW-BODY  │  │ JET BRIDGE   │  │ NOT          │
│              │  │ CONNECTED    │  │ CONNECTED    │
│ Model: A320  │  │ 6 frames     │  │ Jet bridge   │
│ 87% conf     │  │ 90% conf     │  │ used instead │
│ Consistency  │  │ Consistency  │  │ 88% conf     │
│    100%      │  │    50%       │  │              │
└──────────────┘  └──────────────┘  └──────────────┘

PRE-TAKEOFF STATUS ────────────────────────────────────────
🟢 Jet bridge CONNECTED — aircraft is at gate
   Boarding in progress. Not ready for pushback.

FRAME TIMELINE ────────────────────────────────────────────
▶ Frame-by-Frame Analysis — 6 frames across full 37.7s video
   [frame 0.0s]  [frame 7.5s]  [frame 15.0s]
   [frame 22.5s] [frame 30.0s] [frame 37.7s]
```

### Pre-takeoff status banner states

| State | Icon | Colour | Meaning |
|---|---|---|---|
| Jet bridge connected | 🟢 | Green | Boarding in progress via jet bridge |
| Stairs connected | 🟡 | Yellow-green | Apron boarding in progress via stairs |
| Both connected | 🟢 | Green | Unusual — verify footage |
| Neither connected | 🔴 | Red | Aircraft may be preparing for pushback |
| Unclear | ⚪ | Grey | Insufficient visual evidence |

---

## 13. Known Limitations

| Limitation | Detail |
|---|---|
| **API dependency** | Every analysis requires a Groq API call. No internet = no analysis. |
| **Rate limits** | Groq free tier has per-minute token limits. With 12 frames × 3 images each, large batches may hit limits. Add a longer `time.sleep` between frames or reduce frame count. |
| **Video angle** | The system expects ground-level, gate-facing footage. Overhead / satellite / cockpit views will produce unreliable results. |
| **Very short videos** | Videos under 2 seconds may not produce enough frames for reliable voting. |
| **Resolution** | Very low-resolution video (below 360p) reduces both YOLO detection accuracy and LLM visual reasoning quality. |
| **Night / poor lighting** | Very dark footage degrades segmentation and LLM reasoning. |
| **Stairs colour** | Unusual stair colours (unpainted metal, white) may be harder for the LLM to identify. |
| **Consistency variability** | The LLM is stochastic even at temperature 0.05 — identical frames may occasionally produce different results. |

---

## 14. Why Not Train a Custom Model?

This is the most important architectural question in the project. Here is the honest answer:

### The traditional ML pipeline would look like this:

1. Collect thousands of labelled airport gate images
2. Annotate each image with: body type, jet bridge bounding box (present/absent), stairs bounding box (present/absent)
3. Train a classification head + object detector on this data
4. Validate on a held-out test set
5. Monitor precision/recall in production

### Why we chose the LLM vision approach instead:

**A usable labelled dataset does not practically exist.**
A small Roboflow dataset (`aircraft-turnaround-dataset`) does include a "Connected Bridge" class with jet bridge connection annotations. However it has three critical limitations for this project:

1. **Wrong camera angle** — the images are predominantly overhead/ramp-level views, not ground-level gate footage. A model trained on it would perform poorly on tarmac-facing CCTV.
2. **Too small** — not large enough to train a reliable detector without significant augmentation and validation work.
3. **No boarding stairs labels** — zero annotation of mobile airstairs connection status anywhere in any public dataset.

The FGVC-Aircraft dataset has body type labels, but nothing about ground equipment. A production-ready training dataset would require:
- Collecting thousands of ground-level airport CCTV clips (requires airline/airport partnerships)
- Manually annotating each frame for bridge AND stairs connection status (expensive, time-consuming)
- Maintaining the dataset as airport equipment changes

**LLM vision models can reason about this task zero-shot.**
LLaMA-4 Scout was trained on internet-scale image-text pairs that include countless aviation photographs with captions describing jet bridges, airstairs, and aircraft types. It already "knows" what these things look like and can identify them without any fine-tuning.

**The LLM approach is extensible at near-zero cost.**
Adding boarding stairs detection (which we did) required one prompt update. Adding detection of GPU carts, fuel trucks, or chocks would require the same. A trained model would require new labels, new training runs, and new validation.

### When would a custom-trained model be better?

Once this system runs at scale (thousands of videos per day), two things happen:

1. **Cost becomes a concern.** LLM API calls per frame cost more than local inference.
2. **Labelled data becomes available.** The LLM pipeline's outputs can be used to auto-generate training labels.

The optimal long-term path is:
```
Stage 1 (now):    LLM pipeline → accurate results, zero training data needed
Stage 2 (scale):  Use Stage 1 outputs as weak labels → train a small local model
Stage 3 (mature): Local model for speed + cost, LLM for edge cases + verification
```

This is called **knowledge distillation from a teacher LLM** and is the state-of-the-art approach in applied computer vision. What we built is Stage 1 — the correct starting point.

**The current architecture is not a shortcut. It is the professionally correct approach for this stage of the project.**

---

## 15. Future Roadmap

| Priority | Feature | Effort |
|---|---|---|
| High | Multi-GPU cart / fuel truck / chock detection | Low — add to prompt |
| High | Real-time RTSP stream support | Medium |
| High | PostgreSQL result logging + dashboard | Medium |
| Medium | Fine-tuned local model (Stage 2) | High — needs data pipeline |
| Medium | Pushback prediction timer | Medium |
| Medium | Multi-aircraft scene handling | Medium |
| Low | Slack / webhook alerts on status change | Low |
| Low | PDF report export | Low |

---

## Quick Reference

```bash
# Run the app
streamlit run app.py

# Run all tests (no API key needed)
python tests/test_suite.py

# Download training datasets (optional)
pip install fiftyone requests tqdm
python scripts/download_dataset.py
```

**App URL:** http://localhost:8501  
**Groq console:** https://console.groq.com  
**Model used:** `meta-llama/llama-4-scout-17b-16e-instruct`
