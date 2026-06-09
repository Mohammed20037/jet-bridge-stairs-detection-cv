"""
Database tests.

Mix of plain unittest, parametrized pytest, and end-to-end use-cases.
Every test runs against a TEMPORARY SQLite file so the real
logs/aerovision.db is never touched.

Run:
    python tests/test_db.py            # unittest mode
    pytest tests/test_db.py -v         # pytest mode (also runs the parametrized cases)
"""

import importlib
import json
import os
import random
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Dict

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def _fresh_db_module(tmpdir: Path):
    """Reload config + db so they pick up a new DB_PATH env var."""
    os.environ["DB_PATH"] = str(tmpdir / "test.db")
    import config; importlib.reload(config)
    import db; importlib.reload(db)
    return sys.modules["db"]


def _sample_result(**over) -> Dict:
    base = {
        "aircraft_present": True,
        "aircraft_present_ratio": 1.0,
        "aircraft_type": "NARROW-BODY",
        "aircraft_type_confidence": 0.87,
        "aircraft_model_guess": "Airbus A320",
        "jet_bridge_connected": "YES",
        "jet_bridge_confidence": 0.91,
        "stairs_connected": "NO",
        "stairs_confidence": 0.88,
        "frames_analyzed": 6,
        "frame_results": [
            {"timestamp": 0.0, "aircraft_type": "NARROW-BODY"},
            {"timestamp": 1.0, "aircraft_type": "NARROW-BODY"},
        ],
    }
    base.update(over)
    return base


# ═════════════════════════════════════════════════════════════════════════════
# 1. CORE UNIT TESTS  (unittest)
# ═════════════════════════════════════════════════════════════════════════════

class TestDbCore(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tmpdir = Path(self.tmp.name)
        self.db = _fresh_db_module(self.tmpdir)

    def tearDown(self):
        os.environ.pop("DB_PATH", None)
        self.tmp.cleanup()

    # ── init ────────────────────────────────────────────────────────────────
    def test_init_creates_file(self):
        self.db.init_db()
        # File created lazily on first connect; force one:
        self.db.count_analyses()
        self.assertTrue((self.tmpdir / "test.db").exists())

    def test_init_is_idempotent(self):
        for _ in range(5):
            self.db.init_db()
        self.assertEqual(self.db.count_analyses(), 0)

    # ── save ────────────────────────────────────────────────────────────────
    def test_save_returns_increasing_id(self):
        a = self.db.save_analysis(_sample_result(), "video1.mp4", 30.0)
        b = self.db.save_analysis(_sample_result(), "video2.mp4", 45.0)
        self.assertEqual(b, a + 1)

    def test_save_persists_all_fields(self):
        _id = self.db.save_analysis(_sample_result(), "test.mp4", 12.3)
        row = self.db.get_analysis(_id)
        self.assertEqual(row["video_filename"], "test.mp4")
        self.assertAlmostEqual(row["video_duration_s"], 12.3)
        self.assertEqual(row["aircraft_type"], "NARROW-BODY")
        self.assertEqual(row["jet_bridge_connected"], "YES")
        self.assertEqual(row["stairs_connected"], "NO")
        self.assertAlmostEqual(row["aircraft_type_confidence"], 0.87)
        self.assertEqual(row["frames_analyzed"], 6)
        self.assertEqual(row["aircraft_present"], 1)
        # raw_result is JSON-parsed by get_analysis
        self.assertIsInstance(row["raw_result"], dict)
        self.assertEqual(row["raw_result"]["aircraft_model_guess"], "Airbus A320")

    def test_save_handles_missing_optional_duration(self):
        _id = self.db.save_analysis(_sample_result(), "no_duration.mp4")
        row = self.db.get_analysis(_id)
        self.assertIsNone(row["video_duration_s"])

    def test_save_sanitises_unparseable_confidence(self):
        bad = _sample_result(aircraft_type_confidence="not_a_number")
        _id = self.db.save_analysis(bad, "bad.mp4")
        row = self.db.get_analysis(_id)
        # Coerced to None by _safe_float
        self.assertIsNone(row["aircraft_type_confidence"])

    def test_save_truncates_very_long_filename(self):
        long_name = "x" * 1000 + ".mp4"
        _id = self.db.save_analysis(_sample_result(), long_name)
        row = self.db.get_analysis(_id)
        self.assertLessEqual(len(row["video_filename"]), 255)

    # ── list ────────────────────────────────────────────────────────────────
    def test_list_empty(self):
        self.assertEqual(self.db.list_analyses(), [])

    def test_list_returns_newest_first(self):
        ids = []
        for i in range(5):
            ids.append(self.db.save_analysis(_sample_result(), f"v{i}.mp4"))
            time.sleep(0.001)
        rows = self.db.list_analyses()
        # Newest first → last inserted should be first
        self.assertEqual(rows[0]["id"], ids[-1])
        self.assertEqual(rows[-1]["id"], ids[0])

    def test_list_respects_limit(self):
        for i in range(20):
            self.db.save_analysis(_sample_result(), f"v{i}.mp4")
        self.assertEqual(len(self.db.list_analyses(limit=5)), 5)
        self.assertEqual(len(self.db.list_analyses(limit=1000)), 20)

    def test_list_only_present_filter(self):
        self.db.save_analysis(_sample_result(aircraft_present=True), "yes1.mp4")
        self.db.save_analysis(_sample_result(aircraft_present=False), "no1.mp4")
        self.db.save_analysis(_sample_result(aircraft_present=True), "yes2.mp4")
        all_rows = self.db.list_analyses()
        present_rows = self.db.list_analyses(only_present=True)
        self.assertEqual(len(all_rows), 3)
        self.assertEqual(len(present_rows), 2)
        for r in present_rows:
            self.assertEqual(r["aircraft_present"], 1)

    # ── get ─────────────────────────────────────────────────────────────────
    def test_get_returns_none_for_missing(self):
        self.assertIsNone(self.db.get_analysis(99999))

    def test_get_returns_full_row(self):
        _id = self.db.save_analysis(_sample_result(), "x.mp4")
        row = self.db.get_analysis(_id)
        self.assertEqual(row["id"], _id)
        self.assertIn("raw_result", row)

    # ── delete ──────────────────────────────────────────────────────────────
    def test_delete_existing_row_returns_true(self):
        _id = self.db.save_analysis(_sample_result(), "x.mp4")
        self.assertTrue(self.db.delete_analysis(_id))
        self.assertIsNone(self.db.get_analysis(_id))

    def test_delete_missing_returns_false(self):
        self.assertFalse(self.db.delete_analysis(99999))

    # ── stats ───────────────────────────────────────────────────────────────
    def test_summary_stats_zero_when_empty(self):
        s = self.db.summary_stats()
        for k in ("total", "with_aircraft", "wide_body", "narrow_body",
                  "bridge_yes", "stairs_yes"):
            self.assertEqual(s[k], 0)

    def test_summary_stats_counts_correctly(self):
        # NB: _sample_result() defaults to jet_bridge_connected="YES", stairs_connected="NO"
        self.db.save_analysis(_sample_result(aircraft_type="WIDE-BODY",
                                              jet_bridge_connected="YES",
                                              stairs_connected="NO"), "w1.mp4")
        self.db.save_analysis(_sample_result(aircraft_type="WIDE-BODY",
                                              jet_bridge_connected="NO",
                                              stairs_connected="NO"), "w2.mp4")
        self.db.save_analysis(_sample_result(aircraft_type="NARROW-BODY",
                                              jet_bridge_connected="NO",
                                              stairs_connected="YES"), "n1.mp4")
        self.db.save_analysis(_sample_result(aircraft_present=False,
                                              aircraft_type="UNKNOWN",
                                              jet_bridge_connected="UNCLEAR",
                                              stairs_connected="UNCLEAR"), "empty.mp4")
        s = self.db.summary_stats()
        self.assertEqual(s["total"], 4)
        self.assertEqual(s["with_aircraft"], 3)
        self.assertEqual(s["wide_body"], 2)
        self.assertEqual(s["narrow_body"], 1)
        self.assertEqual(s["bridge_yes"], 1)
        self.assertEqual(s["stairs_yes"], 1)

    # ── concurrency ─────────────────────────────────────────────────────────
    def test_concurrent_writes_do_not_crash(self):
        """SQLite + WAL should handle 10 threads writing at once."""
        errors = []

        def worker(i):
            try:
                for _ in range(5):
                    self.db.save_analysis(_sample_result(), f"thread_{i}.mp4")
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [], f"Concurrent writes raised: {errors}")
        self.assertEqual(self.db.count_analyses(), 50)


# ═════════════════════════════════════════════════════════════════════════════
# 2. PARAMETRIZED FUZZ  (pytest)
# ═════════════════════════════════════════════════════════════════════════════

@pytest.fixture
def fresh_db(tmp_path):
    os.environ["DB_PATH"] = str(tmp_path / "fuzz.db")
    import config; importlib.reload(config)
    import db; importlib.reload(db)
    yield sys.modules["db"]
    os.environ.pop("DB_PATH", None)


@pytest.mark.parametrize("plane_type",
                         ["WIDE-BODY", "NARROW-BODY", "UNKNOWN"])
@pytest.mark.parametrize("bridge", ["YES", "NO", "UNCLEAR"])
@pytest.mark.parametrize("stairs", ["YES", "NO", "UNCLEAR"])
def test_db_roundtrip_every_label_combo(fresh_db, plane_type, bridge, stairs):
    """Every type × bridge × stairs combo must roundtrip cleanly."""
    res = _sample_result(aircraft_type=plane_type,
                         jet_bridge_connected=bridge,
                         stairs_connected=stairs)
    _id = fresh_db.save_analysis(res, f"{plane_type}_{bridge}_{stairs}.mp4")
    row = fresh_db.get_analysis(_id)
    assert row is not None
    assert row["aircraft_type"] == plane_type
    assert row["jet_bridge_connected"] == bridge
    assert row["stairs_connected"] == stairs


@pytest.mark.parametrize("conf", [0.0, 0.1, 0.33, 0.5, 0.65, 0.75, 0.9, 1.0,
                                    -0.5, 1.5, None, "bad", float("nan")])
def test_db_tolerates_bad_confidences(fresh_db, conf):
    """Bad / out-of-range / non-numeric confidences must not crash."""
    res = _sample_result(aircraft_type_confidence=conf,
                         jet_bridge_confidence=conf,
                         stairs_confidence=conf)
    _id = fresh_db.save_analysis(res, "edge.mp4")
    row = fresh_db.get_analysis(_id)
    assert row is not None
    for k in ("aircraft_type_confidence", "jet_bridge_confidence", "stairs_confidence"):
        v = row[k]
        if v is not None:
            assert 0.0 <= float(v) <= 1.0 or v is None  # _safe_float clamps


@pytest.mark.parametrize("filename", [
    "simple.mp4",
    "with space.mp4",
    "пример.mp4",          # cyrillic
    "中文.mp4",             # chinese
    "🛬.mp4",               # emoji
    "spec'ial\".mp4",      # quote characters (SQL injection probe)
    "../../etc/passwd",    # path traversal probe (stored as text)
    "x" * 500 + ".mp4",    # very long
    "",                    # empty (allowed, will be stored as empty string)
])
def test_db_filename_edge_cases(fresh_db, filename):
    _id = fresh_db.save_analysis(_sample_result(), filename)
    row = fresh_db.get_analysis(_id)
    assert row is not None
    # Either stored verbatim, or truncated to <= 255 chars
    assert len(row["video_filename"]) <= 255


@pytest.mark.parametrize("n_rows", [0, 1, 5, 25, 100])
def test_db_count_matches_inserts(fresh_db, n_rows):
    for i in range(n_rows):
        fresh_db.save_analysis(_sample_result(), f"v{i}.mp4")
    assert fresh_db.count_analyses() == n_rows
    assert len(fresh_db.list_analyses(limit=1000)) == n_rows


# ═════════════════════════════════════════════════════════════════════════════
# 3. USE-CASE TESTS  (full scenarios)
# ═════════════════════════════════════════════════════════════════════════════

class TestUseCases(unittest.TestCase):
    """End-to-end scenarios a user would actually do."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tmpdir = Path(self.tmp.name)
        self.db = _fresh_db_module(self.tmpdir)

    def tearDown(self):
        os.environ.pop("DB_PATH", None)
        self.tmp.cleanup()

    def test_usecase_user_analyses_three_videos_then_views_dashboard(self):
        """User analyses 3 videos; dashboard shows the right numbers."""
        # 1) Three analyses with mixed outcomes
        self.db.save_analysis(
            _sample_result(aircraft_type="WIDE-BODY",
                           jet_bridge_connected="YES",
                           stairs_connected="NO"),
            "gate_A_777.mp4", 45.2)
        self.db.save_analysis(
            _sample_result(aircraft_type="NARROW-BODY",
                           jet_bridge_connected="NO",
                           stairs_connected="YES"),
            "remote_stand_320.mp4", 60.0)
        self.db.save_analysis(
            _sample_result(aircraft_present=False,
                           aircraft_type="UNKNOWN",
                           jet_bridge_connected="UNCLEAR",
                           stairs_connected="UNCLEAR"),
            "empty_runway.mp4", 12.0)

        # 2) Dashboard summary should reflect this
        s = self.db.summary_stats()
        self.assertEqual(s["total"], 3)
        self.assertEqual(s["with_aircraft"], 2)
        self.assertEqual(s["wide_body"], 1)
        self.assertEqual(s["narrow_body"], 1)
        self.assertEqual(s["bridge_yes"], 1)
        self.assertEqual(s["stairs_yes"], 1)

        # 3) The history list shows them newest-first with the right filenames
        rows = self.db.list_analyses()
        self.assertEqual([r["video_filename"] for r in rows],
                         ["empty_runway.mp4", "remote_stand_320.mp4", "gate_A_777.mp4"])

    def test_usecase_user_deletes_a_bad_result(self):
        good = self.db.save_analysis(_sample_result(), "good.mp4")
        bad = self.db.save_analysis(_sample_result(), "bad.mp4")
        self.assertTrue(self.db.delete_analysis(bad))
        rows = self.db.list_analyses()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["id"], good)

    def test_usecase_history_survives_process_restart(self):
        """Save in one 'session', re-import db, history is still there."""
        self.db.save_analysis(_sample_result(), "persistent.mp4")
        # Simulate restart: reimport
        import importlib, db as db_mod
        importlib.reload(db_mod)
        rows = db_mod.list_analyses()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["video_filename"], "persistent.mp4")

    def test_usecase_filter_only_present(self):
        """User toggles 'Only show with aircraft' and sees the filter work."""
        for _ in range(3):
            self.db.save_analysis(_sample_result(aircraft_present=True), "y.mp4")
        for _ in range(2):
            self.db.save_analysis(_sample_result(aircraft_present=False), "n.mp4")
        all_ = self.db.list_analyses()
        present = self.db.list_analyses(only_present=True)
        self.assertEqual(len(all_), 5)
        self.assertEqual(len(present), 3)


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    unittest.main(verbosity=2)
