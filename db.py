"""
SQLite persistence layer for AeroVision.

Stores every analysis so the dashboard can show history, the team can
audit results, and future training pipelines have real labelled data.

Design choices:
  - SQLite (single file, no server) — perfect for one-server deployments.
  - One row per analysis; full result kept as JSON in `raw_result` so we
    never lose information when we add new fields.
  - Schema is idempotent (CREATE TABLE IF NOT EXISTS).
  - Thread-safe via per-call connections (Streamlit runs in threads).
  - All time is stored as UTC ISO strings — easy to read and sort.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import config
from logging_setup import get_logger

log = get_logger(__name__)

_INIT_LOCK = threading.Lock()
_INITIALISED: set[str] = set()
# SQLite serialises writes anyway. Enforcing that at the Python level avoids
# the rare 'database is locked' burst when many threads write at once.
_WRITE_LOCK = threading.Lock()

_SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id                         INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at                 TEXT    NOT NULL,
    video_filename             TEXT    NOT NULL,
    video_duration_s           REAL,
    aircraft_present           INTEGER NOT NULL,
    aircraft_present_ratio     REAL,
    aircraft_type              TEXT,
    aircraft_type_confidence   REAL,
    aircraft_model_guess       TEXT,
    jet_bridge_connected       TEXT,
    jet_bridge_confidence      REAL,
    stairs_connected           TEXT,
    stairs_confidence          REAL,
    frames_analyzed            INTEGER,
    raw_result                 TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_analyses_created_at ON analyses(created_at DESC);
"""


def _db_path() -> Path:
    p = Path(getattr(config, "DB_PATH", config.PROJECT_ROOT / "logs" / "aerovision.db"))
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


@contextlib.contextmanager
def _connect():
    """Yield a SQLite connection. Closes it whatever happens."""
    path = str(_db_path())
    init_db(path)  # idempotent + cheap once initialised
    conn = sqlite3.connect(path, isolation_level=None, timeout=10.0,
                            check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        # Better concurrency: WAL lets readers run while a writer commits.
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        # Wait up to 10s on a 'database is locked' before raising. This is
        # what makes concurrent writes safe with many short-lived connections.
        conn.execute("PRAGMA busy_timeout = 10000")
        yield conn
    finally:
        conn.close()


def init_db(path: Optional[str] = None) -> None:
    """Create the schema once per (process, path). Safe to call many times."""
    if path is None:
        path = str(_db_path())
    if path in _INITIALISED:
        return
    with _INIT_LOCK:
        if path in _INITIALISED:
            return
        conn = sqlite3.connect(path, timeout=10.0)
        try:
            conn.executescript(_SCHEMA)
            conn.commit()
        finally:
            conn.close()
        _INITIALISED.add(path)
        log.info("DB initialised at %s", path)


def save_analysis(result: Dict[str, Any],
                  video_filename: str,
                  video_duration_s: Optional[float] = None) -> int:
    """Insert one analysis row. Returns the new row id."""
    row = {
        "created_at":             datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "video_filename":         str(video_filename)[:255],
        "video_duration_s":       float(video_duration_s) if video_duration_s is not None else None,
        "aircraft_present":       1 if result.get("aircraft_present") else 0,
        "aircraft_present_ratio": _safe_float(result.get("aircraft_present_ratio")),
        "aircraft_type":          str(result.get("aircraft_type", "UNKNOWN")),
        "aircraft_type_confidence": _safe_float(result.get("aircraft_type_confidence")),
        "aircraft_model_guess":   str(result.get("aircraft_model_guess", "UNKNOWN")),
        "jet_bridge_connected":   str(result.get("jet_bridge_connected", "UNCLEAR")),
        "jet_bridge_confidence":  _safe_float(result.get("jet_bridge_confidence")),
        "stairs_connected":       str(result.get("stairs_connected", "UNCLEAR")),
        "stairs_confidence":      _safe_float(result.get("stairs_confidence")),
        "frames_analyzed":        int(result.get("frames_analyzed", 0) or 0),
        "raw_result":             json.dumps(_sanitise(result), default=str),
    }
    with _WRITE_LOCK, _connect() as conn:
        cur = conn.execute(
            """INSERT INTO analyses (
                created_at, video_filename, video_duration_s,
                aircraft_present, aircraft_present_ratio,
                aircraft_type, aircraft_type_confidence, aircraft_model_guess,
                jet_bridge_connected, jet_bridge_confidence,
                stairs_connected, stairs_confidence,
                frames_analyzed, raw_result
            ) VALUES (
                :created_at, :video_filename, :video_duration_s,
                :aircraft_present, :aircraft_present_ratio,
                :aircraft_type, :aircraft_type_confidence, :aircraft_model_guess,
                :jet_bridge_connected, :jet_bridge_confidence,
                :stairs_connected, :stairs_confidence,
                :frames_analyzed, :raw_result
            )""",
            row,
        )
        new_id = int(cur.lastrowid)
    log.info("Analysis saved id=%d file=%s present=%s",
             new_id, row["video_filename"], bool(row["aircraft_present"]))
    return new_id


def list_analyses(limit: int = 100,
                  offset: int = 0,
                  only_present: bool = False) -> List[Dict[str, Any]]:
    """Return recent analyses, newest first."""
    where = "WHERE aircraft_present = 1" if only_present else ""
    sql = f"""
        SELECT id, created_at, video_filename, video_duration_s,
               aircraft_present, aircraft_present_ratio,
               aircraft_type, aircraft_type_confidence, aircraft_model_guess,
               jet_bridge_connected, jet_bridge_confidence,
               stairs_connected, stairs_confidence, frames_analyzed
        FROM analyses
        {where}
        ORDER BY created_at DESC, id DESC
        LIMIT ? OFFSET ?
    """
    with _connect() as conn:
        rows = conn.execute(sql, (max(1, min(limit, 1000)), max(0, offset))).fetchall()
    return [dict(r) for r in rows]


def get_analysis(analysis_id: int) -> Optional[Dict[str, Any]]:
    """Return one row by id (with the raw_result JSON parsed), or None."""
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM analyses WHERE id = ?", (int(analysis_id),)
        ).fetchone()
    if row is None:
        return None
    d = dict(row)
    try:
        d["raw_result"] = json.loads(d["raw_result"])
    except Exception:
        pass
    return d


def delete_analysis(analysis_id: int) -> bool:
    """Delete one row. Returns True if it existed."""
    with _WRITE_LOCK, _connect() as conn:
        cur = conn.execute("DELETE FROM analyses WHERE id = ?", (int(analysis_id),))
        return cur.rowcount > 0


def count_analyses() -> int:
    with _connect() as conn:
        row = conn.execute("SELECT COUNT(*) AS n FROM analyses").fetchone()
    return int(row["n"])


def summary_stats() -> Dict[str, Any]:
    """Aggregate stats for the dashboard header."""
    with _connect() as conn:
        cur = conn.execute("""
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN aircraft_present = 1 THEN 1 ELSE 0 END) AS with_aircraft,
                SUM(CASE WHEN aircraft_type = 'WIDE-BODY' THEN 1 ELSE 0 END) AS wide_body,
                SUM(CASE WHEN aircraft_type = 'NARROW-BODY' THEN 1 ELSE 0 END) AS narrow_body,
                SUM(CASE WHEN jet_bridge_connected = 'YES' THEN 1 ELSE 0 END) AS bridge_yes,
                SUM(CASE WHEN stairs_connected = 'YES' THEN 1 ELSE 0 END) AS stairs_yes
            FROM analyses
        """).fetchone()
    return {k: (cur[k] or 0) for k in cur.keys()}


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _safe_float(value: Any) -> Optional[float]:
    """Coerce to float in [0, 1]. Returns None for non-numeric / NaN inputs.

    Confidence values from the LLM are expected to be in [0, 1] but we
    clamp defensively in case the model returns a stray 1.2 or -0.1.
    """
    try:
        f = float(value)
        if f != f:  # NaN
            return None
        return max(0.0, min(1.0, f))
    except (TypeError, ValueError):
        return None


def _sanitise(obj: Any) -> Any:
    """Strip non-JSON-serialisable values (numpy arrays, frames, etc.)."""
    import numbers
    if isinstance(obj, dict):
        # Drop heavy 'frame_results' nested 'frame' arrays if present
        clean = {}
        for k, v in obj.items():
            if k == "frame" or (isinstance(v, bytes) and len(v) > 1024):
                continue
            clean[k] = _sanitise(v)
        return clean
    if isinstance(obj, list):
        return [_sanitise(x) for x in obj]
    if isinstance(obj, (str, bool)) or obj is None:
        return obj
    if isinstance(obj, numbers.Number):
        try:
            f = float(obj)
            if f != f:
                return None
            return f
        except Exception:
            return str(obj)
    return str(obj)
