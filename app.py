import os
import sys

# ── Allow `python app.py` to start the app ─────────────────────────────────────
# Streamlit apps normally need `streamlit run app.py`. This lets you just run
# `python app.py`: if we're not inside Streamlit yet, relaunch through it BEFORE
# loading the heavy AI libraries (torch / ultralytics), so they load only once.
import streamlit as st
from streamlit import runtime

if not runtime.exists():
    from streamlit.web import cli as stcli

    sys.argv = ["streamlit", "run", __file__, *sys.argv[1:]]
    sys.exit(stcli.main())

import tempfile
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

import cv2
import numpy as np
from PIL import Image

import config
from logging_setup import get_logger
from auth import require_auth
from video_processor import VideoProcessor
from detector import AircraftDetector
from groq_analyzer import GroqAnalyzer
from segmentor import AircraftSegmentor
from pipeline import analyse_frames_parallel
import db

log = get_logger(__name__)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AeroVision | Aircraft Detection",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Hide sidebar and its toggle button completely */
[data-testid="stSidebar"]        { display: none !important; }
[data-testid="collapsedControl"] { display: none !important; }

#MainMenu, footer, header { visibility: hidden; }
.block-container {
    padding-top: 1.5rem;
    padding-left: 2.5rem;
    padding-right: 2.5rem;
    max-width: 1400px;
}

/* ── Hero ────────────────────────────────────────────────────────────── */
.hero {
    background: linear-gradient(135deg, #020a14 0%, #061220 55%, #0a1a30 100%);
    border: 1px solid rgba(79,195,247,0.18);
    border-radius: 20px;
    padding: 2.8rem 2rem 2.2rem;
    text-align: center;
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute; top: -60%; left: -60%;
    width: 220%; height: 220%;
    background: radial-gradient(ellipse at center, rgba(79,195,247,0.05) 0%, transparent 55%);
    pointer-events: none;
}
.hero-title { color: #4fc3f7; font-size: 2.6rem; font-weight: 900;
              letter-spacing: 7px; margin: 0; text-shadow: 0 0 40px rgba(79,195,247,0.3); }
.hero-sub   { color: #546e7a; font-size: 0.9rem; margin-top: 0.35rem; letter-spacing: 1.5px; }
.hero-tags  { margin-top: 1rem; display: flex; gap: 8px; justify-content: center; flex-wrap: wrap; }
.htag {
    background: rgba(79,195,247,0.07);
    border: 1px solid rgba(79,195,247,0.2);
    color: #4fc3f7;
    border-radius: 20px;
    padding: 3px 14px;
    font-size: 0.73rem;
    letter-spacing: 1px;
}

/* ── Section headers ────────────────────────────────────────────────── */
.sec-hdr {
    display: flex; align-items: center; gap: 0.8rem;
    margin: 1.8rem 0 1rem;
}
.sec-hdr-txt {
    color: #4fc3f7; font-size: 0.78rem; font-weight: 700;
    text-transform: uppercase; letter-spacing: 3px; white-space: nowrap;
}
.sec-hdr-line { flex: 1; height: 1px; background: linear-gradient(90deg, #1a3558 0%, transparent 100%); }

/* ── Metrics strip ──────────────────────────────────────────────────── */
.metric-strip { display: flex; gap: 0.9rem; margin-bottom: 1.5rem; flex-wrap: wrap; }
.mbox {
    flex: 1; min-width: 100px;
    background: #040d19;
    border: 1px solid #1a2d40;
    border-radius: 12px;
    padding: 0.9rem 1.1rem;
    text-align: center;
}
.mval { color: #4fc3f7; font-size: 1.45rem; font-weight: 800; }
.mlbl { color: #455a64; font-size: 0.68rem; text-transform: uppercase;
        letter-spacing: 2px; margin-top: 3px; }

/* ── Result cards ───────────────────────────────────────────────────── */
.result-card {
    border-radius: 16px;
    padding: 1.8rem 1.4rem 1.4rem;
    text-align: center;
    border: 2px solid;
    background: linear-gradient(180deg, #060f1e 0%, #030c17 100%);
    margin-bottom: 1rem;
}
.card-icon  { font-size: 1.8rem; margin-bottom: 0.3rem; }
.card-label {
    color: #455a64; font-size: 0.68rem;
    text-transform: uppercase; letter-spacing: 2.5px; margin-bottom: 0.9rem;
}
.badge {
    display: inline-block;
    border-radius: 22px; padding: 7px 20px;
    font-weight: 800; font-size: 0.95rem; letter-spacing: 1px;
    margin: 4px 0 10px;
}
.cbar-bg   { background: #0c1d2e; border-radius: 4px; height: 6px; margin-top: 0.8rem; }
.cbar-fill { height: 6px; border-radius: 4px; }
.cbar-pct  { text-align: right; color: #37474f; font-size: 0.7rem; margin-top: 3px; }
.vote-row  { color: #37474f; font-size: 0.7rem; margin-top: 0.55rem; line-height: 1.7; }
.model-hint { color: #546e7a; font-size: 0.8rem; margin-top: 6px; }

/* ── Status banner ──────────────────────────────────────────────────── */
.status-banner {
    border-radius: 14px; padding: 1.3rem 1.8rem;
    margin: 0.8rem 0 0; border-left: 4px solid;
    display: flex; align-items: flex-start; gap: 1rem;
}
.s-icon { font-size: 1.8rem; margin-top: 2px; }
.s-main { font-size: 1.05rem; font-weight: 700; }
.s-sub  { font-size: 0.84rem; color: #78909c; margin-top: 3px; }

/* ── No-aircraft alert ──────────────────────────────────────────────── */
.no-aircraft {
    background: #180808; border: 2px solid #b71c1c;
    border-radius: 16px; padding: 2.2rem; text-align: center; margin: 1.5rem 0;
}
.no-aircraft h2 { color: #ef5350; margin: 0 0 0.5rem; font-size: 1.5rem; }
.no-aircraft p  { color: #78909c; margin: 0; font-size: 0.92rem; line-height: 1.6; }

/* ── Landing info grid ──────────────────────────────────────────────── */
.info-grid { display: grid; grid-template-columns: repeat(3,1fr); gap: 1.1rem; }
.info-card {
    background: #040d19; border: 1px solid #1a2d40;
    border-radius: 14px; padding: 1.5rem;
}
.info-card h3 { color: #4fc3f7; font-size: 0.95rem; margin: 0 0 0.6rem; }
.info-card p  { color: #78909c; font-size: 0.84rem; margin: 0; line-height: 1.65; }

/* ── Frame cards in timeline ────────────────────────────────────────── */
.frame-status {
    background: #040d19; border: 1px solid #1a2d40;
    border-radius: 10px; padding: 0.6rem 0.8rem; margin-top: 0.4rem;
    font-size: 0.78rem; color: #78909c; line-height: 1.7;
}
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────
def bgr_to_pil(frame: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def _badge(label: str, bg: str, fg: str) -> str:
    return f'<span class="badge" style="background:{bg};color:{fg};">{label}</span>'


def conf_bar(val: float, color: str) -> str:
    pct = int(val * 100)
    return (
        f"<div class='cbar-bg'>"
        f"<div class='cbar-fill' style='width:{pct}%;background:{color};'></div></div>"
        f"<div class='cbar-pct'>{pct}% confidence</div>"
    )


def type_badge(t: str) -> str:
    cfg = {
        "WIDE-BODY":   ("#0b2550", "#4fc3f7", "✈  WIDE-BODY"),
        "NARROW-BODY": ("#3d1400", "#ff7043", "✈  NARROW-BODY"),
        "UNKNOWN":     ("#18202e", "#90a4ae", "✈  UNKNOWN"),
    }
    bg, fg, label = cfg.get(t, cfg["UNKNOWN"])
    return _badge(label, bg, fg)


def bridge_badge(s: str) -> str:
    cfg = {
        "YES":     ("#083512", "#66bb6a", "✓  JET BRIDGE CONNECTED"),
        "NO":      ("#3d0909", "#ef5350", "✗  NOT CONNECTED"),
        "UNCLEAR": ("#1a1a2e", "#90a4ae", "?  UNCLEAR"),
    }
    bg, fg, label = cfg.get(s, cfg["UNCLEAR"])
    return _badge(label, bg, fg)


def stairs_badge(s: str) -> str:
    cfg = {
        "YES":     ("#1e2d08", "#aed581", "✓  STAIRS CONNECTED"),
        "NO":      ("#2d1900", "#ffa726", "✗  NOT CONNECTED"),
        "UNCLEAR": ("#1a1a2e", "#90a4ae", "?  UNCLEAR"),
    }
    bg, fg, label = cfg.get(s, cfg["UNCLEAR"])
    return _badge(label, bg, fg)


def section(title: str):
    st.markdown(
        f'<div class="sec-hdr">'
        f'<span class="sec-hdr-txt">{title}</span>'
        f'<div class="sec-hdr-line"></div></div>',
        unsafe_allow_html=True,
    )


# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <div class="hero-title">✈ AEROVISION</div>
  <div class="hero-sub">Aircraft Pre-Takeoff Gate Analysis &nbsp;·&nbsp; Multi-Frame AI Detection</div>
  <div class="hero-tags">
    <span class="htag">YOLOv8n-seg</span>
    <span class="htag">Groq LLaMA-4 Scout</span>
    <span class="htag">Jet Bridge Detection</span>
    <span class="htag">Boarding Stairs Detection</span>
    <span class="htag">Anti-Hallucination Guard</span>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Auth gate (no-op when APP_ACCESS_TOKEN is unset) ──────────────────────────
if not require_auth():
    st.stop()

# ── API key (env only — not exposed in UI) ────────────────────────────────────
api_key = os.environ.get("GROQ_API_KEY", "")
if not api_key:
    st.error(
        "**Groq API key not found.** "
        "Add `GROQ_API_KEY=gsk_...` to your `.env` file and restart the app."
    )

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_analyze, tab_history = st.tabs(["🔍  Analyze a Video", "📊  History Dashboard"])

with tab_analyze:
    # ── Upload ────────────────────────────────────────────────────────────────
    section("Upload Video")
    uploaded = st.file_uploader(
    "Drop an airport / aircraft video here",
    type=["mp4", "avi", "mov", "mkv", "wmv"],
    help="Ground-level footage of an aircraft at a terminal gate before departure",
    label_visibility="collapsed",
)

# ── Analysis settings (collapsed by default) ──────────────────────────────────
    with st.expander("⚙️  Analysis Settings", expanded=False):
        sc1, sc2, _ = st.columns([1, 1, 2])
        with sc1:
            num_frames = st.slider(
                "Frames to sample",
                min_value=config.MIN_FRAMES, max_value=config.MAX_FRAMES,
                value=config.DEFAULT_NUM_FRAMES,
                help="More frames → more accurate, but slower",
            )
        with sc2:
            conf_thresh = st.slider(
                "YOLO confidence threshold", min_value=0.1, max_value=0.9,
                value=config.YOLO_CONF_THRESHOLD,
                help="Lower = detect more candidates; raise if too many false positives",
            )

    # ── Processing ────────────────────────────────────────────────────────────────
    if uploaded:
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix) as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name

        processor = VideoProcessor()
        info = processor.get_video_info(tmp_path)

        section("Video Info")
        st.markdown(f"""
    <div class="metric-strip">
      <div class="mbox"><div class="mval">{info['duration']:.1f}s</div><div class="mlbl">Duration</div></div>
      <div class="mbox"><div class="mval">{info['width']}×{info['height']}</div><div class="mlbl">Resolution</div></div>
      <div class="mbox"><div class="mval">{info['fps']}</div><div class="mlbl">FPS</div></div>
      <div class="mbox"><div class="mval">{info['total_frames']}</div><div class="mlbl">Total Frames</div></div>
      <div class="mbox"><div class="mval">{num_frames}</div><div class="mlbl">Frames to Analyse</div></div>
    </div>
    """, unsafe_allow_html=True)

        if not api_key:
            st.warning("⚠️ Groq API key not configured — set it in `.env` to enable analysis.")
        elif st.button("🚀  Analyze Aircraft", type="primary", use_container_width=True):

            detector  = AircraftDetector(model_size="n")
            segmentor = AircraftSegmentor()
            analyzer  = GroqAnalyzer(api_key=api_key)

            progress = st.progress(0, text="Starting…")
            status   = st.empty()

            try:
                # 1 ── Smart frame extraction (YOLO-guided, covers full video)
                status.info("📷 Selecting best frames distributed across full video…")
                frames_data = processor.extract_best_frames(
                    tmp_path, num_frames=num_frames, detector=detector,
                )
                progress.progress(0.10, text=f"Selected {len(frames_data)} frames spanning full video")

                # 2 ── Analyse each frame (in parallel — Groq calls are network-bound)
                status.info(
                    f"🔍 Analysing {len(frames_data)} frames in parallel "
                    f"(up to {config.MAX_PARALLEL_FRAMES} at once)…"
                )

                def _progress_cb(done: int, total: int) -> None:
                    prog_val = 0.10 + 0.85 * done / total
                    progress.progress(prog_val, text=f"{done}/{total} frames analysed")

                pipeline_out = analyse_frames_parallel(
                    frames_data,
                    segmentor=segmentor,
                    analyzer=analyzer,
                    on_progress=_progress_cb,
                )

                all_results = [p["result"] for p in pipeline_out]
                annotated_frames = [
                    {"frame": p["annotated"], "timestamp": p["timestamp"], "dets": p["seg_dets"]}
                    for p in pipeline_out
                ]

                # 3 ── Aggregate
                status.info("📊 Aggregating results across all frames…")
                final = analyzer.aggregate(all_results)
                progress.progress(1.0, text="Analysis complete ✓")
                status.empty()

                # 3b ── Persist to the local SQLite DB (best-effort).
                # If the save fails (e.g. permissions), do NOT block the user
                # from seeing the result — just log it.
                try:
                    saved_id = db.save_analysis(
                        result=final,
                        video_filename=uploaded.name,
                        video_duration_s=info.get("duration"),
                    )
                    log.info("Persisted analysis id=%d", saved_id)
                except Exception as save_exc:
                    log.exception("Failed to persist analysis: %s", save_exc)
                    st.warning(f"Result saved to dashboard could not be written: {save_exc}")

                # ── Anti-hallucination guard ──────────────────────────────────────
                if not final.get("aircraft_present", True):
                    st.markdown(f"""
    <div class="no-aircraft">
      <h2>⚠️  No Aircraft Detected</h2>
      <p>
        Only <b>{int(final.get('aircraft_present_ratio', 0) * 100)}%</b> of analysed frames
        contained a detectable aircraft (threshold: 30%).<br>
        Please upload a video clearly showing an aircraft at a terminal gate.
      </p>
    </div>
    """, unsafe_allow_html=True)

                else:
                    # ── Detection result cards ────────────────────────────────────
                    section("Detection Results")
                    col_type, col_bridge, col_stairs = st.columns(3)

                    at  = final["aircraft_type"]
                    atc = final["aircraft_type_confidence"]
                    tv  = final["aircraft_type_votes"]
                    type_color = (
                        "#4fc3f7" if at == "WIDE-BODY"
                        else "#ff7043" if at == "NARROW-BODY"
                        else "#90a4ae"
                    )
                    with col_type:
                        st.markdown(f"""
    <div class="result-card" style="border-color:{type_color};">
      <div class="card-icon">✈️</div>
      <div class="card-label">Aircraft Body Type</div>
      {type_badge(at)}
      <div class="model-hint">
        Model estimate: <b style="color:#90a4ae;">{final.get("aircraft_model_guess","UNKNOWN")}</b>
      </div>
      {conf_bar(atc, type_color)}
      <div class="vote-row">
        Wide-body: {tv.get("WIDE-BODY",0)} &nbsp;·&nbsp;
        Narrow-body: {tv.get("NARROW-BODY",0)} &nbsp;·&nbsp;
        Unknown: {tv.get("UNKNOWN",0)}<br>
        Consistency: {final.get("aircraft_type_consistency",0)}%
      </div>
    </div>""", unsafe_allow_html=True)

                    jb  = final["jet_bridge_connected"]
                    jbc = final["jet_bridge_confidence"]
                    bv  = final["jet_bridge_votes"]
                    bridge_color = (
                        "#66bb6a" if jb == "YES"
                        else "#ef5350" if jb == "NO"
                        else "#90a4ae"
                    )
                    with col_bridge:
                        st.markdown(f"""
    <div class="result-card" style="border-color:{bridge_color};">
      <div class="card-icon">🚪</div>
      <div class="card-label">Jet Bridge Connection</div>
      {bridge_badge(jb)}
      <div class="model-hint">
        Frames analysed: <b style="color:#90a4ae;">{final["frames_analyzed"]}</b>
      </div>
      {conf_bar(jbc, bridge_color)}
      <div class="vote-row">
        Connected: {bv.get("YES",0)} &nbsp;·&nbsp;
        Not connected: {bv.get("NO",0)} &nbsp;·&nbsp;
        Unclear: {bv.get("UNCLEAR",0)}<br>
        Consistency: {final.get("jet_bridge_consistency",0)}%
      </div>
    </div>""", unsafe_allow_html=True)

                    sc  = final.get("stairs_connected", "UNCLEAR")
                    scc = final.get("stairs_confidence", 0.0)
                    sv  = final.get("stairs_votes", {})
                    stairs_color = (
                        "#aed581" if sc == "YES"
                        else "#ffa726" if sc == "NO"
                        else "#90a4ae"
                    )
                    boarding_method = (
                        "Jet bridge" if jb == "YES"
                        else "Airstairs" if sc == "YES"
                        else "None / Unknown"
                    )
                    with col_stairs:
                        st.markdown(f"""
    <div class="result-card" style="border-color:{stairs_color};">
      <div class="card-icon">🪜</div>
      <div class="card-label">Boarding Stairs</div>
      {stairs_badge(sc)}
      <div class="model-hint">
        Boarding method: <b style="color:#90a4ae;">{boarding_method}</b>
      </div>
      {conf_bar(scc, stairs_color)}
      <div class="vote-row">
        Connected: {sv.get("YES",0)} &nbsp;·&nbsp;
        Not connected: {sv.get("NO",0)} &nbsp;·&nbsp;
        Unclear: {sv.get("UNCLEAR",0)}<br>
        Consistency: {final.get("stairs_consistency",0)}%
      </div>
    </div>""", unsafe_allow_html=True)

                    # ── Pre-takeoff status banner ─────────────────────────────────
                    section("Pre-Takeoff Status")

                    if jb == "YES" and sc == "YES":
                        bb, bc = "#071a08", "#66bb6a"
                        bi, bt = "🟢", "Jet bridge AND stairs both connected"
                        bs = "Unusual dual-connection — verify footage. Boarding appears to be in progress."
                    elif jb == "YES":
                        bb, bc = "#071a08", "#66bb6a"
                        bi, bt = "🟢", "Jet bridge CONNECTED — aircraft is at gate"
                        bs = "Boarding in progress via jet bridge. Aircraft not yet cleared for pushback."
                    elif sc == "YES":
                        bb, bc = "#111d06", "#aed581"
                        bi, bt = "🟡", "Boarding stairs CONNECTED — apron boarding in progress"
                        bs = "Passengers boarding via mobile airstairs. Aircraft not ready for departure."
                    elif jb == "NO" and sc == "NO":
                        bb, bc = "#190808", "#ef5350"
                        bi, bt = "🔴", "No boarding connection — aircraft may be preparing for pushback"
                        bs = "Neither jet bridge nor stairs detected. Departure sequence may be imminent."
                    else:
                        bb, bc = "#0d1218", "#78909c"
                        bi, bt = "⚪", "Gate connection status could not be determined"
                        bs = "Insufficient visual evidence in available frames to confirm boarding status."

                    st.markdown(f"""
    <div class="status-banner" style="background:{bb};border-left-color:{bc};">
      <div class="s-icon">{bi}</div>
      <div>
        <div class="s-main" style="color:{bc};">{bt}</div>
        <div class="s-sub">{bs}</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

                # ── Frame-by-frame timeline ───────────────────────────────────────
                section("Frame Timeline")
                dur = info["duration"]
                with st.expander(
                    f"🎞️  Frame-by-Frame Analysis — {len(annotated_frames)} frames "
                    f"across full {dur:.1f}s video",
                    expanded=False,
                ):
                    n_cols = min(3, len(annotated_frames))
                    cols = st.columns(n_cols)
                    for idx, (af, res) in enumerate(zip(annotated_frames, all_results)):
                        with cols[idx % n_cols]:
                            pct_v = (af["timestamp"] / dur * 100) if dur > 0 else 0
                            det_ok = res.get("aircraft_detected", False)
                            jb_i  = res.get("jet_bridge_connected", "?")
                            sc_i  = res.get("stairs_connected", "?")
                            at_i  = res.get("aircraft_type", "?")
                            at_c  = int(res.get("aircraft_type_confidence", 0) * 100)
                            jb_c  = int(res.get("jet_bridge_confidence", 0) * 100)
                            sc_c  = int(res.get("stairs_confidence", 0) * 100)
                            st.image(
                                bgr_to_pil(af["frame"]),
                                caption=(
                                    f"t={af['timestamp']:.1f}s  ({pct_v:.0f}% through)  "
                                    f"· YOLO: {len(af['dets'])} aircraft"
                                ),
                                use_container_width=True,
                            )
                            det_icon = "✅" if det_ok else "❌"
                            st.markdown(
                                f"<div class='frame-status'>"
                                f"{det_icon} <b>Aircraft</b>: {at_i} ({at_c}%)<br>"
                                f"🚪 <b>Bridge</b>: {jb_i} ({jb_c}%)<br>"
                                f"🪜 <b>Stairs</b>: {sc_i} ({sc_c}%)"
                                f"</div>",
                                unsafe_allow_html=True,
                            )
                            note = res.get("reasoning", "")
                            if note:
                                st.caption(note[:180] + ("…" if len(note) > 180 else ""))

            except Exception as exc:
                log.exception("Analysis failed: %s", exc)
                st.error(f"Analysis failed: {exc}")
            finally:
                try:
                    os.unlink(tmp_path)
                except Exception:
                    pass

    else:
        # ── Landing page ──────────────────────────────────────────────────────────
        section("What AeroVision Detects")
        st.markdown("""
    <div class="info-grid">
      <div class="info-card">
        <h3>✈  Aircraft Classification</h3>
        <p>Identifies <b>wide-body</b> (B747, A380, B777) vs. <b>narrow-body</b>
        (B737, A320) from ground-level footage using fuselage profile, engine
        diameter, and landing gear geometry extracted from each frame.</p>
      </div>
      <div class="info-card">
        <h3>🚪  Jet Bridge Detection</h3>
        <p>Determines whether the <b>passenger boarding bridge (jetway)</b> is
        physically attached to the aircraft door — the primary sign that boarding
        is in progress at a terminal gate.</p>
      </div>
      <div class="info-card">
        <h3>🪜  Boarding Stairs Detection</h3>
        <p>Detects portable <b>airstairs / mobile stairways</b> connected to the
        aircraft door — the alternative boarding method used at remote stands,
        smaller airports, or when no jet bridge is available.</p>
      </div>
    </div>
    <div class="info-grid" style="margin-top:1.1rem;">
      <div class="info-card">
        <h3>🛡️  Anti-Hallucination Guard</h3>
        <p>If fewer than 30% of analysed frames detect an aircraft, the system
        refuses to report results and asks you to upload a valid airport video —
        preventing false-positive detections.</p>
      </div>
      <div class="info-card">
        <h3>🎞️  Full-Video Coverage</h3>
        <p>Frames are sampled <b>across the entire video duration</b>, not just
        the beginning. If a jet bridge connects or stairs attach partway through,
        those late-video events are captured and counted.</p>
      </div>
      <div class="info-card">
        <h3>🧠  How It Works</h3>
        <p>1. <b>YOLOv8n-seg</b> localises &amp; segments the aircraft<br>
           2. <b>Groq LLaMA-4 Scout</b> reasons about body type, jet bridge,
              and stair connection per frame<br>
           3. <b>Weighted majority vote</b> across all frames → final answer</p>
      </div>
    </div>
    """, unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# HISTORY DASHBOARD TAB
# ──────────────────────────────────────────────────────────────────────────────
with tab_history:
    section("History Dashboard")

    try:
        stats = db.summary_stats()
    except Exception as exc:
        log.exception("Could not read DB stats: %s", exc)
        st.error(f"Could not read the database: {exc}")
        stats = None

    if stats:
        # ── Summary strip ────────────────────────────────────────────────────
        st.markdown(f"""
<div class="metric-strip">
  <div class="mbox"><div class="mval">{stats['total']}</div><div class="mlbl">Total analyses</div></div>
  <div class="mbox"><div class="mval">{stats['with_aircraft']}</div><div class="mlbl">With aircraft</div></div>
  <div class="mbox"><div class="mval">{stats['wide_body']}</div><div class="mlbl">Wide-body</div></div>
  <div class="mbox"><div class="mval">{stats['narrow_body']}</div><div class="mlbl">Narrow-body</div></div>
  <div class="mbox"><div class="mval">{stats['bridge_yes']}</div><div class="mlbl">Bridge YES</div></div>
  <div class="mbox"><div class="mval">{stats['stairs_yes']}</div><div class="mlbl">Stairs YES</div></div>
</div>
""", unsafe_allow_html=True)

        # ── Filter + refresh ─────────────────────────────────────────────────
        fc1, fc2, fc3 = st.columns([2, 1, 1])
        with fc1:
            only_present = st.checkbox(
                "Only show analyses where an aircraft was detected", value=False
            )
        with fc2:
            limit = st.number_input("Show last N", min_value=10, max_value=500,
                                     value=50, step=10)
        with fc3:
            if st.button("🔄  Refresh"):
                st.rerun()

        rows = db.list_analyses(limit=int(limit), only_present=only_present)

        if not rows:
            st.info("No analyses yet. Switch to the **Analyze** tab and upload a video.")
        else:
            # ── Table view (pandas DataFrame) ────────────────────────────────
            try:
                import pandas as pd
                df = pd.DataFrame(rows)
                # Re-order + rename for display
                display_cols = {
                    "id": "ID",
                    "created_at": "When (UTC)",
                    "video_filename": "Video",
                    "aircraft_type": "Plane type",
                    "jet_bridge_connected": "Bridge",
                    "stairs_connected": "Stairs",
                    "frames_analyzed": "Frames",
                }
                df = df[list(display_cols.keys())].rename(columns=display_cols)
                st.dataframe(df, use_container_width=True, hide_index=True)
            except Exception as exc:
                log.exception("Could not render history table: %s", exc)
                st.json(rows)

            # ── Detail expander per row ──────────────────────────────────────
            st.markdown("---")
            st.caption("Click a row below to inspect or delete a single analysis.")
            for r in rows[:20]:  # limit details to 20 most recent
                label = (f"#{r['id']}  •  {r['created_at']}  •  {r['video_filename']}  •  "
                         f"{r['aircraft_type']}  •  bridge={r['jet_bridge_connected']}  •  "
                         f"stairs={r['stairs_connected']}")
                with st.expander(label):
                    full = db.get_analysis(r["id"])
                    if full is None:
                        st.warning("Row no longer exists.")
                        continue
                    cda, cdb = st.columns([3, 1])
                    with cda:
                        st.json(full)
                    with cdb:
                        if st.button("🗑  Delete this row", key=f"del_{r['id']}"):
                            db.delete_analysis(r["id"])
                            st.success(f"Deleted #{r['id']}. Refreshing…")
                            st.rerun()
