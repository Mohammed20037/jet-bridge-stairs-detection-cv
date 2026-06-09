"""
Central configuration for AeroVision.

All tunable constants live here. Read once at import time; override
via environment variables where it makes sense for deployment.
"""

import os
from pathlib import Path


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
LOG_DIR = PROJECT_ROOT / "logs"

# ── Groq LLM ──────────────────────────────────────────────────────────────────
GROQ_MODEL = os.environ.get("GROQ_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct")
GROQ_TEMPERATURE = _env_float("GROQ_TEMPERATURE", 0.05)
GROQ_MAX_TOKENS = _env_int("GROQ_MAX_TOKENS", 500)
GROQ_TIMEOUT_S = _env_float("GROQ_TIMEOUT_S", 30.0)

# ── Retry policy for Groq calls ───────────────────────────────────────────────
GROQ_MAX_ATTEMPTS = _env_int("GROQ_MAX_ATTEMPTS", 3)
GROQ_RETRY_INITIAL_WAIT_S = _env_float("GROQ_RETRY_INITIAL_WAIT_S", 1.0)
GROQ_RETRY_MAX_WAIT_S = _env_float("GROQ_RETRY_MAX_WAIT_S", 8.0)

# ── Image encoding ────────────────────────────────────────────────────────────
JPEG_QUALITY = _env_int("JPEG_QUALITY", 90)
IMAGE_MAX_SIDE = _env_int("IMAGE_MAX_SIDE", 1280)

# ── Frame sampling ────────────────────────────────────────────────────────────
DEFAULT_NUM_FRAMES = _env_int("DEFAULT_NUM_FRAMES", 6)
MIN_FRAMES = 3
MAX_FRAMES = 12
FRAME_POOL_MULTIPLIER = _env_int("FRAME_POOL_MULTIPLIER", 5)
FRAME_POOL_MIN_SIZE = _env_int("FRAME_POOL_MIN_SIZE", 40)

# ── YOLO ──────────────────────────────────────────────────────────────────────
# Raised from 0.20/0.10 to 0.35/0.35 after seeing real footage: YOLO was
# reporting baggage carts and ground crew as 'airplane' at 0.10-0.25 confidence.
# At 0.35 we keep the obvious airplane and drop the clutter.
YOLO_CONF_THRESHOLD = _env_float("YOLO_CONF_THRESHOLD", 0.35)
YOLO_SEG_CONF_THRESHOLD = _env_float("YOLO_SEG_CONF_THRESHOLD", 0.35)
# Minimum detection area as a fraction of the frame. Airplanes are large;
# ground equipment is small. 0.05 = 5% — a real aircraft always exceeds this.
YOLO_MIN_AREA_FRACTION = _env_float("YOLO_MIN_AREA_FRACTION", 0.05)
YOLO_DETECT_WEIGHTS = os.environ.get("YOLO_DETECT_WEIGHTS", "yolov8n.pt")
YOLO_SEG_WEIGHTS = os.environ.get("YOLO_SEG_WEIGHTS", "yolov8n-seg.pt")
COCO_AIRPLANE_CLASS = 4

# ── Concurrency ───────────────────────────────────────────────────────────────
# Parallel Groq calls per analysis. Keep modest to respect rate limits.
MAX_PARALLEL_FRAMES = _env_int("MAX_PARALLEL_FRAMES", 3)

# ── Aggregation / voting thresholds ───────────────────────────────────────────
AIRCRAFT_PRESENCE_THRESHOLD = _env_float("AIRCRAFT_PRESENCE_THRESHOLD", 0.30)
TYPE_CONSISTENCY_THRESHOLD = _env_float("TYPE_CONSISTENCY_THRESHOLD", 0.50)
VOTE_NO_DOMINANT_RATIO = _env_float("VOTE_NO_DOMINANT_RATIO", 0.50)
VOTE_NO_DOMINANT_MAX_YES_RATIO = _env_float("VOTE_NO_DOMINANT_MAX_YES_RATIO", 0.33)
# Minimum average NO confidence required to apply the "overwhelming NO" rule.
# When a close-up frame cannot see the door area, the LLM tends to vote NO
# at low confidence. We do NOT want those "blind" NOs to override a confident
# YES from a wide-shot frame that actually sees the bridge.
VOTE_NO_DOMINANT_MIN_CONF = _env_float("VOTE_NO_DOMINANT_MIN_CONF", 0.60)
VOTE_YES_MIN_RATIO = _env_float("VOTE_YES_MIN_RATIO", 0.33)
VOTE_YES_MIN_AVG_CONF = _env_float("VOTE_YES_MIN_AVG_CONF", 0.65)
VOTE_ISOLATED_YES_MIN_CONF = _env_float("VOTE_ISOLATED_YES_MIN_CONF", 0.75)
# A very confident YES (jet bridge clearly visible in at least one frame) wins
# over a weaker NO majority. Requires avg_yes well above avg_no.
VOTE_HIGH_CONF_YES_OVERRIDE = _env_float("VOTE_HIGH_CONF_YES_OVERRIDE", 0.80)
VOTE_HIGH_CONF_YES_MARGIN = _env_float("VOTE_HIGH_CONF_YES_MARGIN", 0.15)

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()
LOG_FILE = os.environ.get("LOG_FILE", str(LOG_DIR / "aerovision.log"))
LOG_MAX_BYTES = _env_int("LOG_MAX_BYTES", 5_000_000)
LOG_BACKUP_COUNT = _env_int("LOG_BACKUP_COUNT", 3)

# ── Database ──────────────────────────────────────────────────────────────────
DB_PATH = os.environ.get("DB_PATH", str(LOG_DIR / "aerovision.db"))

# ── Auth ──────────────────────────────────────────────────────────────────────
# If set, the Streamlit UI requires this token before allowing any analysis.
# Leave empty / unset to disable auth (useful for local dev).
APP_ACCESS_TOKEN = os.environ.get("APP_ACCESS_TOKEN", "")
AUTH_ENABLED = bool(APP_ACCESS_TOKEN)
