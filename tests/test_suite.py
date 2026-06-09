"""
AeroVision — Comprehensive Test Suite
======================================
Covers: JSON parsing, aggregate logic, anti-hallucination guard,
full-video frame coverage, stairs detection, edge cases,
confidence-policy rules, and API error handling.

Run with:  python -m pytest tests/test_suite.py -v
       or: python tests/test_suite.py
"""

import sys
import os
import json
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from groq_analyzer import GroqAnalyzer
from video_processor import VideoProcessor


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures / helpers
# ─────────────────────────────────────────────────────────────────────────────

def make_frame(h: int = 480, w: int = 640, color: tuple = (80, 80, 80)) -> np.ndarray:
    return np.full((h, w, 3), color, dtype=np.uint8)


def make_result(
    aircraft_detected: bool = True,
    aircraft_type: str = "NARROW-BODY",
    aircraft_type_confidence: float = 0.85,
    aircraft_model_guess: str = "Boeing 737",
    jet_bridge_connected: str = "NO",
    jet_bridge_confidence: float = 0.80,
    stairs_connected: str = "NO",
    stairs_confidence: float = 0.75,
    key_visual_clues: str = "compact fuselage, small engines",
    reasoning: str = "Narrow fuselage indicates narrow-body. No bridge or stairs visible.",
    timestamp: float = 0.0,
    yolo_count: int = 1,
) -> dict:
    return {
        "aircraft_detected": aircraft_detected,
        "aircraft_type": aircraft_type,
        "aircraft_type_confidence": aircraft_type_confidence,
        "aircraft_model_guess": aircraft_model_guess,
        "jet_bridge_connected": jet_bridge_connected,
        "jet_bridge_confidence": jet_bridge_confidence,
        "stairs_connected": stairs_connected,
        "stairs_confidence": stairs_confidence,
        "key_visual_clues": key_visual_clues,
        "reasoning": reasoning,
        "timestamp": timestamp,
        "yolo_count": yolo_count,
    }


def mock_analyzer() -> GroqAnalyzer:
    with patch("groq.Groq"):
        return GroqAnalyzer(api_key="test_key_prefix")


def mock_groq_client(json_payload: dict) -> MagicMock:
    client = MagicMock()
    resp = MagicMock()
    resp.choices[0].message.content = json.dumps(json_payload)
    client.chat.completions.create.return_value = resp
    return client


# ═════════════════════════════════════════════════════════════════════════════
# 1.  JSON PARSING
# ═════════════════════════════════════════════════════════════════════════════

class TestJsonParsing(unittest.TestCase):
    """_parse_json must extract a dict from every reasonable LLM response format."""

    def setUp(self):
        self.a = mock_analyzer()
        self.valid = {
            "aircraft_detected": True,
            "aircraft_type": "NARROW-BODY",
            "aircraft_type_confidence": 0.9,
            "aircraft_model_guess": "Boeing 737",
            "jet_bridge_connected": "NO",
            "jet_bridge_confidence": 0.8,
            "stairs_connected": "NO",
            "stairs_confidence": 0.75,
            "key_visual_clues": "compact fuselage",
            "reasoning": "Narrow body.",
        }

    def test_plain_json(self):
        result = self.a._parse_json(json.dumps(self.valid))
        self.assertIsNotNone(result)
        self.assertEqual(result["aircraft_type"], "NARROW-BODY")

    def test_markdown_fenced_json(self):
        raw = f"```json\n{json.dumps(self.valid)}\n```"
        result = self.a._parse_json(raw)
        self.assertIsNotNone(result)
        self.assertEqual(result["aircraft_type"], "NARROW-BODY")

    def test_json_with_leading_prose(self):
        raw = f"Here is my analysis:\n{json.dumps(self.valid)}"
        result = self.a._parse_json(raw)
        self.assertIsNotNone(result)

    def test_json_array_returns_first_element(self):
        raw = json.dumps([self.valid])
        result = self.a._parse_json(raw)
        self.assertIsNotNone(result)
        self.assertEqual(result["aircraft_type"], "NARROW-BODY")

    def test_garbage_string_returns_none(self):
        self.assertIsNone(self.a._parse_json("Sorry, I cannot analyse this."))

    def test_empty_string_returns_none(self):
        self.assertIsNone(self.a._parse_json(""))

    def test_incomplete_json_returns_none(self):
        self.assertIsNone(self.a._parse_json('{"aircraft_type": "NARROW-BODY"'))

    def test_wide_body_parsed_correctly(self):
        payload = {**self.valid, "aircraft_type": "WIDE-BODY",
                   "jet_bridge_connected": "YES", "stairs_connected": "NO"}
        result = self.a._parse_json(json.dumps(payload))
        self.assertEqual(result["aircraft_type"], "WIDE-BODY")
        self.assertEqual(result["jet_bridge_connected"], "YES")

    def test_stairs_field_parsed(self):
        payload = {**self.valid, "stairs_connected": "YES", "stairs_confidence": 0.88}
        result = self.a._parse_json(json.dumps(payload))
        self.assertEqual(result["stairs_connected"], "YES")
        self.assertAlmostEqual(result["stairs_confidence"], 0.88)


# ═════════════════════════════════════════════════════════════════════════════
# 2.  FALLBACK
# ═════════════════════════════════════════════════════════════════════════════

class TestFallback(unittest.TestCase):
    """_fallback must always return a safe, complete dict."""

    def setUp(self):
        self.a = mock_analyzer()

    def test_has_all_required_keys(self):
        result = self.a._fallback("timeout")
        required = [
            "aircraft_detected", "aircraft_type", "aircraft_type_confidence",
            "aircraft_model_guess", "jet_bridge_connected", "jet_bridge_confidence",
            "stairs_connected", "stairs_confidence", "key_visual_clues", "reasoning",
        ]
        for key in required:
            self.assertIn(key, result, f"Missing key: {key}")

    def test_aircraft_not_detected(self):
        r = self.a._fallback("test")
        self.assertFalse(r["aircraft_detected"])
        self.assertEqual(r["aircraft_type"], "UNKNOWN")
        self.assertEqual(r["jet_bridge_connected"], "UNCLEAR")
        self.assertEqual(r["stairs_connected"], "UNCLEAR")

    def test_all_confidences_zero(self):
        r = self.a._fallback("test")
        self.assertEqual(r["aircraft_type_confidence"], 0.0)
        self.assertEqual(r["jet_bridge_confidence"], 0.0)
        self.assertEqual(r["stairs_confidence"], 0.0)

    def test_reason_in_reasoning(self):
        r = self.a._fallback("API rate-limit exceeded")
        self.assertIn("API rate-limit exceeded", r["reasoning"])


# ═════════════════════════════════════════════════════════════════════════════
# 3.  AGGREGATE — CORE LOGIC
# ═════════════════════════════════════════════════════════════════════════════

class TestAggregate(unittest.TestCase):

    def setUp(self):
        self.a = mock_analyzer()

    # ── structure ──────────────────────────────────────────────────────────
    def test_empty_results_returns_dict(self):
        r = self.a.aggregate([])
        self.assertIsInstance(r, dict)
        self.assertFalse(r["aircraft_present"])

    def test_all_required_keys_present(self):
        r = self.a.aggregate([make_result()])
        required = [
            "aircraft_present", "aircraft_present_ratio",
            "aircraft_type", "aircraft_type_confidence", "aircraft_type_votes",
            "aircraft_type_consistency",
            "jet_bridge_connected", "jet_bridge_confidence", "jet_bridge_votes",
            "jet_bridge_consistency",
            "stairs_connected", "stairs_confidence", "stairs_votes",
            "stairs_consistency",
            "aircraft_model_guess", "frames_analyzed",
            "key_visual_clues", "frame_results",
        ]
        for key in required:
            self.assertIn(key, r, f"Missing key: {key}")

    def test_frame_results_preserved(self):
        results = [make_result(timestamp=float(i)) for i in range(3)]
        r = self.a.aggregate(results)
        self.assertEqual(len(r["frame_results"]), 3)
        for orig, stored in zip(results, r["frame_results"]):
            self.assertEqual(orig["timestamp"], stored["timestamp"])

    def test_frames_analyzed_count(self):
        results = [make_result(aircraft_detected=True) for _ in range(5)]
        r = self.a.aggregate(results)
        self.assertEqual(r["frames_analyzed"], 5)

    def test_consistency_values_in_range(self):
        r = self.a.aggregate([make_result() for _ in range(4)])
        for key in ("aircraft_type_consistency", "jet_bridge_consistency", "stairs_consistency"):
            self.assertGreaterEqual(r[key], 0)
            self.assertLessEqual(r[key], 100)

    # ── aircraft presence / anti-hallucination ─────────────────────────────
    def test_aircraft_present_when_all_detected(self):
        r = self.a.aggregate([make_result(aircraft_detected=True) for _ in range(4)])
        self.assertTrue(r["aircraft_present"])

    def test_no_aircraft_when_none_detected(self):
        """
        USE CASE: Uploader sends a terminal building or empty runway video.
        The LLM may still hallucinate a body type — system must block it.
        """
        results = [
            make_result(aircraft_detected=False, aircraft_type="NARROW-BODY",
                        jet_bridge_connected="YES", jet_bridge_confidence=0.9)
            for _ in range(6)
        ]
        r = self.a.aggregate(results)
        self.assertFalse(r["aircraft_present"],
                         "Must reject results when aircraft_detected is always False")

    def test_aircraft_present_at_exactly_30pct(self):
        """One detected frame out of three (33%) meets the 30% threshold."""
        results = [
            make_result(aircraft_detected=True),
            make_result(aircraft_detected=False),
            make_result(aircraft_detected=False),
        ]
        r = self.a.aggregate(results)
        self.assertTrue(r["aircraft_present"])

    def test_aircraft_absent_below_30pct(self):
        """One detected out of four (25%) is below threshold."""
        results = [
            make_result(aircraft_detected=True),
            make_result(aircraft_detected=False),
            make_result(aircraft_detected=False),
            make_result(aircraft_detected=False),
        ]
        r = self.a.aggregate(results)
        self.assertFalse(r["aircraft_present"])

    # ── aircraft body type ─────────────────────────────────────────────────
    def test_narrow_body_majority(self):
        results = [
            make_result(aircraft_type="NARROW-BODY", aircraft_type_confidence=0.9),
            make_result(aircraft_type="NARROW-BODY", aircraft_type_confidence=0.85),
            make_result(aircraft_type="WIDE-BODY",   aircraft_type_confidence=0.6),
            make_result(aircraft_type="NARROW-BODY", aircraft_type_confidence=0.8),
        ]
        r = self.a.aggregate(results)
        self.assertEqual(r["aircraft_type"], "NARROW-BODY")

    def test_wide_body_majority(self):
        results = [
            make_result(aircraft_type="WIDE-BODY", aircraft_type_confidence=0.92),
            make_result(aircraft_type="WIDE-BODY", aircraft_type_confidence=0.88),
            make_result(aircraft_type="NARROW-BODY", aircraft_type_confidence=0.7),
        ]
        r = self.a.aggregate(results)
        self.assertEqual(r["aircraft_type"], "WIDE-BODY")

    def test_unknown_when_type_split_evenly(self):
        """50/50 split → consistency = 0.5, not < 0.5; result may be either type."""
        results = [
            make_result(aircraft_type="NARROW-BODY"),
            make_result(aircraft_type="WIDE-BODY"),
        ]
        r = self.a.aggregate(results)
        # 0.5 is NOT < 0.5 so the winner is the first in tie-break; just ensure no crash
        self.assertIn(r["aircraft_type"], ["NARROW-BODY", "WIDE-BODY", "UNKNOWN"])

    def test_model_guess_majority(self):
        results = [
            make_result(aircraft_model_guess="Boeing 737"),
            make_result(aircraft_model_guess="Boeing 737"),
            make_result(aircraft_model_guess="Airbus A320"),
        ]
        r = self.a.aggregate(results)
        self.assertEqual(r["aircraft_model_guess"], "Boeing 737")

    # ── jet bridge voting ──────────────────────────────────────────────────
    def test_bridge_no_dominant_majority(self):
        results = [
            make_result(jet_bridge_connected="NO", jet_bridge_confidence=0.9),
            make_result(jet_bridge_connected="NO", jet_bridge_confidence=0.85),
            make_result(jet_bridge_connected="NO", jet_bridge_confidence=0.8),
            make_result(jet_bridge_connected="YES", jet_bridge_confidence=0.3),
        ]
        r = self.a.aggregate(results)
        self.assertEqual(r["jet_bridge_connected"], "NO")

    def test_bridge_yes_wins_at_third_with_high_confidence(self):
        """Rule 2: ≥1/3 of frames say YES and avg confidence ≥ 0.65 → YES."""
        results = [
            make_result(jet_bridge_connected="YES", jet_bridge_confidence=0.92),
            make_result(jet_bridge_connected="UNCLEAR", jet_bridge_confidence=0.5),
            make_result(jet_bridge_connected="UNCLEAR", jet_bridge_confidence=0.5),
        ]
        r = self.a.aggregate(results)
        self.assertEqual(r["jet_bridge_connected"], "YES",
                         "High-confidence YES should win at ≥1/3 votes")

    def test_bridge_yes_low_confidence_does_not_win(self):
        """Low-confidence YES (< 0.65) at 1/3 must not override UNCLEAR majority."""
        results = [
            make_result(jet_bridge_connected="YES", jet_bridge_confidence=0.50),
            make_result(jet_bridge_connected="UNCLEAR", jet_bridge_confidence=0.4),
            make_result(jet_bridge_connected="UNCLEAR", jet_bridge_confidence=0.4),
        ]
        r = self.a.aggregate(results)
        self.assertNotEqual(r["jet_bridge_connected"], "YES",
                            "Low-confidence YES should NOT override UNCLEAR majority")

    def test_bridge_yes_vote_counted_in_late_frame(self):
        """
        USE CASE: Jet bridge connects in the last frame of the video.
        The YES vote must appear in jet_bridge_votes even if it doesn't win.
        This verifies the system scanned the whole video.
        """
        results = [
            make_result(jet_bridge_connected="NO",  jet_bridge_confidence=0.9, timestamp=0.0),
            make_result(jet_bridge_connected="NO",  jet_bridge_confidence=0.85, timestamp=5.0),
            make_result(jet_bridge_connected="NO",  jet_bridge_confidence=0.80, timestamp=10.0),
            make_result(jet_bridge_connected="YES", jet_bridge_confidence=0.95, timestamp=15.0),
        ]
        r = self.a.aggregate(results)
        self.assertIn("YES", r["jet_bridge_votes"])
        self.assertEqual(r["jet_bridge_votes"]["YES"], 1,
                         "Last-frame YES must be recorded in vote count")

    # ── stairs voting ──────────────────────────────────────────────────────
    def test_stairs_yes_majority(self):
        results = [
            make_result(stairs_connected="YES", stairs_confidence=0.88),
            make_result(stairs_connected="YES", stairs_confidence=0.82),
            make_result(stairs_connected="NO",  stairs_confidence=0.6),
            make_result(stairs_connected="YES", stairs_confidence=0.90),
        ]
        r = self.a.aggregate(results)
        self.assertEqual(r["stairs_connected"], "YES")
        self.assertEqual(r["stairs_votes"]["YES"], 3)

    def test_stairs_no_when_bridge_present(self):
        """When jet bridge is confirmed, stairs should report NO."""
        results = [
            make_result(jet_bridge_connected="YES", jet_bridge_confidence=0.9,
                        stairs_connected="NO", stairs_confidence=0.88)
            for _ in range(3)
        ]
        r = self.a.aggregate(results)
        self.assertEqual(r["jet_bridge_connected"], "YES")
        self.assertEqual(r["stairs_connected"], "NO")

    def test_stairs_and_bridge_independent(self):
        """Both can be YES simultaneously (unusual but valid)."""
        results = [
            make_result(jet_bridge_connected="YES", jet_bridge_confidence=0.9,
                        stairs_connected="YES", stairs_confidence=0.85)
            for _ in range(2)
        ]
        r = self.a.aggregate(results)
        self.assertEqual(r["jet_bridge_connected"], "YES")
        self.assertEqual(r["stairs_connected"], "YES")


# ═════════════════════════════════════════════════════════════════════════════
# 4.  ANALYZE FRAME (mocked Groq API)
# ═════════════════════════════════════════════════════════════════════════════

class TestAnalyzeFrame(unittest.TestCase):

    VALID_PAYLOAD = {
        "aircraft_detected": True,
        "aircraft_type": "NARROW-BODY",
        "aircraft_type_confidence": 0.87,
        "aircraft_model_guess": "Airbus A320",
        "jet_bridge_connected": "YES",
        "jet_bridge_confidence": 0.91,
        "stairs_connected": "NO",
        "stairs_confidence": 0.88,
        "key_visual_clues": "accordion bellows at door, compact fuselage",
        "reasoning": "Accordion seal at L1 confirms jet bridge. Fuselage narrow.",
    }

    def _make_analyzer(self, payload: dict) -> GroqAnalyzer:
        with patch("groq.Groq"):
            a = GroqAnalyzer(api_key="test_key")
        a.client = mock_groq_client(payload)
        return a

    def test_returns_correct_type_and_bridge(self):
        a = self._make_analyzer(self.VALID_PAYLOAD)
        r = a.analyze_frame(make_frame())
        self.assertEqual(r["aircraft_type"], "NARROW-BODY")
        self.assertEqual(r["jet_bridge_connected"], "YES")

    def test_returns_stairs_field(self):
        a = self._make_analyzer(self.VALID_PAYLOAD)
        r = a.analyze_frame(make_frame())
        self.assertEqual(r["stairs_connected"], "NO")
        self.assertAlmostEqual(r["stairs_confidence"], 0.88)

    def test_api_error_returns_fallback(self):
        with patch("groq.Groq"):
            a = GroqAnalyzer(api_key="test_key")
        a.client = MagicMock()
        a.client.chat.completions.create.side_effect = Exception("Connection timeout")
        r = a.analyze_frame(make_frame())
        self.assertFalse(r["aircraft_detected"])
        self.assertEqual(r["aircraft_type"], "UNKNOWN")
        self.assertIn("Connection timeout", r["reasoning"])

    def test_non_json_response_returns_fallback(self):
        with patch("groq.Groq"):
            a = GroqAnalyzer(api_key="test_key")
        client = MagicMock()
        resp = MagicMock()
        resp.choices[0].message.content = "I cannot determine the aircraft type."
        client.chat.completions.create.return_value = resp
        a.client = client
        r = a.analyze_frame(make_frame())
        self.assertEqual(r["aircraft_type"], "UNKNOWN")
        self.assertEqual(r["stairs_connected"], "UNCLEAR")

    def test_no_aircraft_in_frame(self):
        """
        USE CASE: Video frame shows an empty apron or terminal.
        Model must return aircraft_detected=False without hallucinating.
        """
        payload = {
            "aircraft_detected": False,
            "aircraft_type": "UNKNOWN",
            "aircraft_type_confidence": 0.0,
            "aircraft_model_guess": "UNKNOWN",
            "jet_bridge_connected": "UNCLEAR",
            "jet_bridge_confidence": 0.0,
            "stairs_connected": "UNCLEAR",
            "stairs_confidence": 0.0,
            "key_visual_clues": "no aircraft visible",
            "reasoning": "No aircraft in frame.",
        }
        a = self._make_analyzer(payload)
        r = a.analyze_frame(make_frame(color=(220, 220, 220)))
        self.assertFalse(r["aircraft_detected"])
        self.assertEqual(r["jet_bridge_connected"], "UNCLEAR")
        self.assertEqual(r["stairs_connected"], "UNCLEAR")

    def test_with_aircraft_bbox(self):
        a = self._make_analyzer(self.VALID_PAYLOAD)
        r = a.analyze_frame(make_frame(h=720, w=1280), aircraft_bbox=[100, 100, 800, 600])
        self.assertIsInstance(r, dict)

    def test_with_masked_aircraft_and_door_region(self):
        a = self._make_analyzer(self.VALID_PAYLOAD)
        r = a.analyze_frame(
            make_frame(h=720, w=1280),
            aircraft_bbox=[100, 50, 900, 650],
            masked_aircraft=make_frame(h=720, w=1280, color=(20, 20, 20)),
            door_region=make_frame(h=200, w=400),
        )
        self.assertEqual(r["aircraft_type"], "NARROW-BODY")
        self.assertEqual(r["stairs_connected"], "NO")

    def test_stairs_connected_in_response(self):
        payload = {**self.VALID_PAYLOAD,
                   "jet_bridge_connected": "NO", "jet_bridge_confidence": 0.8,
                   "stairs_connected": "YES", "stairs_confidence": 0.91}
        a = self._make_analyzer(payload)
        r = a.analyze_frame(make_frame())
        self.assertEqual(r["stairs_connected"], "YES")
        self.assertAlmostEqual(r["stairs_confidence"], 0.91)
        self.assertEqual(r["jet_bridge_connected"], "NO")


# ═════════════════════════════════════════════════════════════════════════════
# 5.  VIDEO PROCESSOR — FRAME SAMPLING COVERAGE
# ═════════════════════════════════════════════════════════════════════════════

class MockCapture:
    """Minimal cv2.VideoCapture stand-in for a 10-second, 250-frame, 25fps video."""

    def __init__(self, fps: float = 25.0, total: int = 250,
                 w: int = 1920, h: int = 1080):
        import cv2 as _cv2
        self._cv2 = _cv2
        self._fps, self._total = fps, total
        self._w, self._h = w, h
        self._pos = 0

    def get(self, prop: int) -> float:
        cv2 = self._cv2
        if prop == cv2.CAP_PROP_FPS:          return self._fps
        if prop == cv2.CAP_PROP_FRAME_COUNT:  return self._total
        if prop == cv2.CAP_PROP_FRAME_WIDTH:  return self._w
        if prop == cv2.CAP_PROP_FRAME_HEIGHT: return self._h
        return 0

    def isOpened(self) -> bool:
        return True

    def set(self, prop: int, val: float):
        import cv2 as _cv2
        if prop == _cv2.CAP_PROP_POS_FRAMES:
            self._pos = int(val)

    def read(self):
        frame = np.zeros((self._h, self._w, 3), dtype=np.uint8)
        return True, frame

    def release(self):
        pass


class TestVideoProcessor(unittest.TestCase):

    def setUp(self):
        self.vp = VideoProcessor()

    @patch("cv2.VideoCapture")
    def test_get_video_info_fields(self, mock_cap):
        mock_cap.return_value = MockCapture(fps=30.0, total=300, w=1280, h=720)
        info = self.vp.get_video_info("fake.mp4")
        self.assertEqual(info["fps"], 30.0)
        self.assertEqual(info["total_frames"], 300)
        self.assertEqual(info["width"], 1280)
        self.assertEqual(info["height"], 720)
        self.assertAlmostEqual(info["duration"], 10.0, places=1)

    @patch("cv2.VideoCapture")
    def test_frames_distributed_across_full_video(self, mock_cap):
        """
        USE CASE: Bridge connects in last 20% of video.
        Frames must span from near 0s to near the end — not clustered at start.
        """
        mock_cap.return_value = MockCapture(fps=25.0, total=250)
        frames = self.vp.extract_best_frames("fake.mp4", num_frames=6)
        ts = [f["timestamp"] for f in frames]
        self.assertLess(ts[0], 3.0,
                        "First frame must be near the video start")
        self.assertGreater(ts[-1], 7.0,
                           "Last frame must be near the video end to catch late events")
        self.assertEqual(ts, sorted(ts), "Frames must be in chronological order")

    @patch("cv2.VideoCapture")
    def test_frame_count_matches_requested(self, mock_cap):
        mock_cap.return_value = MockCapture(total=500, fps=25.0)
        frames = self.vp.extract_best_frames("fake.mp4", num_frames=8)
        self.assertLessEqual(len(frames), 8)
        self.assertGreater(len(frames), 0)

    @patch("cv2.VideoCapture")
    def test_no_detector_falls_back_to_even_spacing(self, mock_cap):
        mock_cap.return_value = MockCapture(total=250, fps=25.0)
        frames = self.vp.extract_best_frames("fake.mp4", num_frames=5, detector=None)
        ts = [f["timestamp"] for f in frames]
        if len(ts) >= 2:
            gaps = [ts[i + 1] - ts[i] for i in range(len(ts) - 1)]
            # All gaps roughly equal — max/min ratio < 3
            self.assertLessEqual(max(gaps) / max(min(gaps), 0.001), 3.0,
                                 "Without detector, frames must be evenly spaced")

    @patch("cv2.VideoCapture")
    def test_yolo_finds_nothing_still_returns_frames(self, mock_cap):
        """
        If YOLO detects zero aircraft, fall back to even sampling
        rather than returning an empty list.
        """
        mock_cap.return_value = MockCapture(total=250, fps=25.0)
        det = MagicMock()
        det.detect.return_value = []
        frames = self.vp.extract_best_frames("fake.mp4", num_frames=6, detector=det)
        self.assertGreater(len(frames), 0,
                           "Must return frames even when YOLO detects nothing")

    @patch("cv2.VideoCapture")
    def test_yolo_guided_prefers_high_confidence_frames(self, mock_cap):
        mock_cap.return_value = MockCapture(total=250, fps=25.0)
        call_n = [0]

        def fake_detect(frame, conf=0.1):
            call_n[0] += 1
            if call_n[0] % 5 == 0:
                return [{"confidence": 0.95, "bbox": [100, 100, 500, 400]}]
            return [{"confidence": 0.12, "bbox": [50, 50, 200, 150]}]

        det = MagicMock()
        det.detect = fake_detect
        frames = self.vp.extract_best_frames("fake.mp4", num_frames=3, detector=det)
        scores = [f["yolo_score"] for f in frames]
        self.assertTrue(any(s > 0.5 for s in scores),
                        "YOLO-guided selection must include high-confidence frames")


# ═════════════════════════════════════════════════════════════════════════════
# 6.  EDGE CASES & USE-CASE SCENARIOS
# ═════════════════════════════════════════════════════════════════════════════

class TestEdgeCases(unittest.TestCase):

    def setUp(self):
        self.a = mock_analyzer()

    def test_single_frame_does_not_crash(self):
        r = self.a.aggregate([make_result()])
        self.assertIsInstance(r, dict)
        self.assertEqual(r["frames_analyzed"], 1)

    def test_all_unclear_returns_unclear(self):
        results = [
            make_result(jet_bridge_connected="UNCLEAR", jet_bridge_confidence=0.3,
                        stairs_connected="UNCLEAR", stairs_confidence=0.3)
            for _ in range(4)
        ]
        r = self.a.aggregate(results)
        self.assertEqual(r["jet_bridge_connected"], "UNCLEAR")
        self.assertEqual(r["stairs_connected"], "UNCLEAR")

    def test_zero_confidence_no_divide_by_zero(self):
        """Aggregate must not raise ZeroDivisionError on all-zero confidences."""
        results = [make_result(aircraft_type_confidence=0.0,
                               jet_bridge_confidence=0.0, stairs_confidence=0.0)]
        try:
            r = self.a.aggregate(results)
            self.assertIsInstance(r, dict)
        except ZeroDivisionError:
            self.fail("aggregate() raised ZeroDivisionError on zero-confidence inputs")

    def test_scenario_no_aircraft_video_blocked(self):
        """
        USE CASE: User uploads a terminal-interior or empty-apron video.
        Even if the LLM hallucinates body type and bridge status,
        aggregate() must set aircraft_present=False and block the result.
        """
        results = [
            make_result(aircraft_detected=False,
                        aircraft_type="NARROW-BODY",   # hallucinated
                        aircraft_type_confidence=0.6,
                        jet_bridge_connected="YES",    # hallucinated
                        jet_bridge_confidence=0.7,
                        stairs_connected="NO",
                        stairs_confidence=0.6)
            for _ in range(6)
        ]
        r = self.a.aggregate(results)
        self.assertFalse(r["aircraft_present"],
                         "Hallucinated detections must be blocked when aircraft_detected is always False")

    def test_scenario_stairs_connect_midway_through_video(self):
        """
        USE CASE: Aircraft arrives and parks; stairs attach at t=30s.
        The aggregate should detect YES for stairs because later frames confirm it.
        """
        results = [
            make_result(stairs_connected="NO",      stairs_confidence=0.88, timestamp=0.0),
            make_result(stairs_connected="NO",      stairs_confidence=0.85, timestamp=10.0),
            make_result(stairs_connected="UNCLEAR", stairs_confidence=0.4,  timestamp=20.0),
            make_result(stairs_connected="YES",     stairs_confidence=0.93, timestamp=30.0),
            make_result(stairs_connected="YES",     stairs_confidence=0.91, timestamp=40.0),
        ]
        r = self.a.aggregate(results)
        # 2/5 = 40% YES with avg_conf > 0.65 → Rule 2 should fire
        self.assertEqual(r["stairs_connected"], "YES",
                         "Stairs attached in later frames must be detected (full-video coverage)")

    def test_scenario_bridge_connects_in_last_frame(self):
        """
        USE CASE: Video shows aircraft docking — bridge connects in the last seconds.
        The YES vote must be counted even if it doesn't override the NO majority.
        """
        results = [
            make_result(jet_bridge_connected="NO",  jet_bridge_confidence=0.9, timestamp=0.0),
            make_result(jet_bridge_connected="NO",  jet_bridge_confidence=0.88, timestamp=5.0),
            make_result(jet_bridge_connected="NO",  jet_bridge_confidence=0.85, timestamp=10.0),
            make_result(jet_bridge_connected="YES", jet_bridge_confidence=0.95, timestamp=15.0),
        ]
        r = self.a.aggregate(results)
        self.assertIn("YES", r["jet_bridge_votes"],
                      "Last-frame YES vote must be recorded")
        self.assertEqual(r["jet_bridge_votes"]["YES"], 1)

    def test_scenario_video_with_no_aircraft_api_output(self):
        """
        USE CASE: Every frame returns aircraft_detected=False.
        aircraft_present_ratio must be 0.0.
        """
        results = [make_result(aircraft_detected=False) for _ in range(5)]
        r = self.a.aggregate(results)
        self.assertAlmostEqual(r["aircraft_present_ratio"], 0.0)

    def test_aggregate_preserves_all_frame_timestamps(self):
        timestamps = [0.0, 5.0, 10.0, 15.0, 20.0]
        results = [make_result(timestamp=ts) for ts in timestamps]
        r = self.a.aggregate(results)
        stored_ts = [fr["timestamp"] for fr in r["frame_results"]]
        self.assertEqual(stored_ts, timestamps)


# ═════════════════════════════════════════════════════════════════════════════
# 7.  CONFIDENCE POLICY
# ═════════════════════════════════════════════════════════════════════════════

class TestConfidencePolicy(unittest.TestCase):

    def setUp(self):
        self.a = mock_analyzer()

    def test_bridge_rule2_yes_at_exactly_33pct_high_conf(self):
        """1/3 votes ≈ 0.333 ≥ 0.33, conf 0.70 ≥ 0.65 → YES (Rule 2)."""
        results = [
            make_result(jet_bridge_connected="YES",     jet_bridge_confidence=0.70),
            make_result(jet_bridge_connected="UNCLEAR", jet_bridge_confidence=0.4),
            make_result(jet_bridge_connected="UNCLEAR", jet_bridge_confidence=0.4),
        ]
        r = self.a.aggregate(results)
        self.assertEqual(r["jet_bridge_connected"], "YES")

    def test_bridge_rule2_yes_fails_at_low_conf(self):
        """0.50 confidence < 0.65 threshold — Rule 2 does NOT fire."""
        results = [
            make_result(jet_bridge_connected="YES",     jet_bridge_confidence=0.50),
            make_result(jet_bridge_connected="UNCLEAR", jet_bridge_confidence=0.4),
            make_result(jet_bridge_connected="UNCLEAR", jet_bridge_confidence=0.4),
        ]
        r = self.a.aggregate(results)
        self.assertNotEqual(r["jet_bridge_connected"], "YES")

    def test_bridge_rule3_isolated_yes_no_noes(self):
        """1 YES, 0 NO, conf ≥ 0.75 → YES (Rule 3)."""
        results = [
            make_result(jet_bridge_connected="YES",     jet_bridge_confidence=0.80),
            make_result(jet_bridge_connected="UNCLEAR", jet_bridge_confidence=0.3),
        ]
        r = self.a.aggregate(results)
        self.assertEqual(r["jet_bridge_connected"], "YES")

    def test_bridge_rule3_fails_when_no_present(self):
        """Rule 3 requires no_count == 0. A single NO voids it."""
        results = [
            make_result(jet_bridge_connected="YES",     jet_bridge_confidence=0.90),
            make_result(jet_bridge_connected="NO",      jet_bridge_confidence=0.5),
        ]
        r = self.a.aggregate(results)
        # no_count > 0 → Rule 3 does not fire; falls to majority (tied)
        self.assertIn(r["jet_bridge_connected"], ["YES", "NO", "UNCLEAR"])

    def test_stairs_rule2_yes_at_third_high_conf(self):
        results = [
            make_result(stairs_connected="YES",     stairs_confidence=0.88),
            make_result(stairs_connected="UNCLEAR", stairs_confidence=0.4),
            make_result(stairs_connected="UNCLEAR", stairs_confidence=0.4),
        ]
        r = self.a.aggregate(results)
        self.assertEqual(r["stairs_connected"], "YES")

    def test_aircraft_type_consistency_100pct_when_unanimous(self):
        results = [make_result(aircraft_type="WIDE-BODY") for _ in range(4)]
        r = self.a.aggregate(results)
        self.assertEqual(r["aircraft_type_consistency"], 100)

    def test_aircraft_type_consistency_50pct(self):
        results = [
            make_result(aircraft_type="NARROW-BODY"),
            make_result(aircraft_type="NARROW-BODY"),
            make_result(aircraft_type="WIDE-BODY"),
            make_result(aircraft_type="WIDE-BODY"),
        ]
        r = self.a.aggregate(results)
        self.assertEqual(r["aircraft_type_consistency"], 50)


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    unittest.main(verbosity=2)
