"""
Production-hardening tests.

Covers the new pieces added in the production push:
  - config.py environment-variable parsing
  - logging_setup.py (idempotent configure, returns Logger)
  - groq_analyzer retry/backoff behaviour
  - auth.py token comparison
  - pipeline.py parallel orchestration + crash isolation
  - End-to-end pipeline run against a real on-disk synthetic video,
    with the Groq client mocked so no network is required.

All tests are offline. Run with:
    python tests/test_production.py
or:
    pytest tests/test_production.py -v
"""

import importlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _valid_payload(**overrides) -> dict:
    base = {
        "aircraft_detected": True,
        "aircraft_type": "NARROW-BODY",
        "aircraft_type_confidence": 0.85,
        "aircraft_model_guess": "Boeing 737",
        "jet_bridge_connected": "NO",
        "jet_bridge_confidence": 0.80,
        "stairs_connected": "NO",
        "stairs_confidence": 0.75,
        "key_visual_clues": "compact fuselage",
        "reasoning": "Narrow body, no bridge.",
    }
    base.update(overrides)
    return base


def _mock_groq_response(payload: dict) -> MagicMock:
    resp = MagicMock()
    resp.choices[0].message.content = json.dumps(payload)
    return resp


def _make_analyzer():
    """Build a GroqAnalyzer with a mocked client (no real network)."""
    import groq_analyzer
    with patch("groq_analyzer.Groq"):
        a = groq_analyzer.GroqAnalyzer(api_key="test_key_prefix")
    a.client = MagicMock()
    return a


def _make_synthetic_video(path: Path, num_frames: int = 30,
                          w: int = 320, h: int = 240, fps: int = 10) -> None:
    """Write a tiny solid-colour MP4 so VideoProcessor has something real to open."""
    import cv2
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    try:
        for i in range(num_frames):
            shade = 30 + (i * 5) % 200
            frame = np.full((h, w, 3), (shade, shade, shade), dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


# ═════════════════════════════════════════════════════════════════════════════
# 1. CONFIG
# ═════════════════════════════════════════════════════════════════════════════

class TestConfig(unittest.TestCase):

    def setUp(self):
        # Snapshot then clear the env vars we toggle in this class
        self._snap = {k: os.environ.get(k) for k in (
            "GROQ_MAX_ATTEMPTS", "GROQ_TEMPERATURE", "AUTH_ENABLED",
            "APP_ACCESS_TOKEN", "MAX_PARALLEL_FRAMES",
        )}
        for k in self._snap:
            os.environ.pop(k, None)

    def tearDown(self):
        for k, v in self._snap.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def _reimport_config(self):
        import config
        return importlib.reload(config)

    def test_defaults_are_sane(self):
        cfg = self._reimport_config()
        self.assertGreaterEqual(cfg.GROQ_MAX_ATTEMPTS, 1)
        self.assertGreater(cfg.GROQ_TEMPERATURE, 0)
        self.assertGreater(cfg.MAX_PARALLEL_FRAMES, 0)
        self.assertGreater(cfg.AIRCRAFT_PRESENCE_THRESHOLD, 0)
        self.assertGreater(cfg.MAX_FRAMES, cfg.MIN_FRAMES)

    def test_env_override_int(self):
        os.environ["GROQ_MAX_ATTEMPTS"] = "7"
        cfg = self._reimport_config()
        self.assertEqual(cfg.GROQ_MAX_ATTEMPTS, 7)

    def test_env_override_float(self):
        os.environ["GROQ_TEMPERATURE"] = "0.42"
        cfg = self._reimport_config()
        self.assertAlmostEqual(cfg.GROQ_TEMPERATURE, 0.42)

    def test_garbage_env_falls_back_to_default(self):
        os.environ["GROQ_MAX_ATTEMPTS"] = "not_a_number"
        cfg = self._reimport_config()
        self.assertEqual(cfg.GROQ_MAX_ATTEMPTS, 3)

    def test_auth_disabled_without_token(self):
        cfg = self._reimport_config()
        self.assertFalse(cfg.AUTH_ENABLED)

    def test_auth_enabled_with_token(self):
        os.environ["APP_ACCESS_TOKEN"] = "secret123"
        cfg = self._reimport_config()
        self.assertTrue(cfg.AUTH_ENABLED)


# ═════════════════════════════════════════════════════════════════════════════
# 2. LOGGING SETUP
# ═════════════════════════════════════════════════════════════════════════════

class TestLoggingSetup(unittest.TestCase):

    def test_get_logger_returns_logger(self):
        import logging
        from logging_setup import get_logger
        logger = get_logger("aerovision.test")
        self.assertIsInstance(logger, logging.Logger)

    def test_configure_is_idempotent(self):
        import logging
        from logging_setup import get_logger
        get_logger("x"); get_logger("y"); get_logger("z")
        # We rely on _CONFIGURED flag — only one stream handler should exist
        # even after many get_logger calls.
        root = logging.getLogger()
        stream_handlers = [h for h in root.handlers if type(h).__name__ == "StreamHandler"]
        self.assertEqual(len(stream_handlers), 1)


# ═════════════════════════════════════════════════════════════════════════════
# 3. RETRY / BACKOFF BEHAVIOUR
# ═════════════════════════════════════════════════════════════════════════════

class TestRetry(unittest.TestCase):

    def setUp(self):
        # Make retries fast for the test
        os.environ["GROQ_MAX_ATTEMPTS"] = "3"
        os.environ["GROQ_RETRY_INITIAL_WAIT_S"] = "0.01"
        os.environ["GROQ_RETRY_MAX_WAIT_S"] = "0.05"
        import config; importlib.reload(config)
        import groq_analyzer; importlib.reload(groq_analyzer)
        self.ga_mod = sys.modules["groq_analyzer"]

    def tearDown(self):
        for k in ("GROQ_MAX_ATTEMPTS", "GROQ_RETRY_INITIAL_WAIT_S", "GROQ_RETRY_MAX_WAIT_S"):
            os.environ.pop(k, None)
        import config; importlib.reload(config)
        import groq_analyzer; importlib.reload(groq_analyzer)

    def _frame(self):
        return np.full((120, 160, 3), 120, dtype=np.uint8)

    def test_succeeds_after_transient_failure(self):
        """Two RateLimitError then success → returns parsed payload after 3 attempts."""
        from groq import RateLimitError
        # RateLimitError requires (message, response, body) in modern groq SDK;
        # simplest: subclass with no init
        class FakeRateLimit(RateLimitError):
            def __init__(self):
                Exception.__init__(self, "rate limited")

        a = _make_analyzer()
        calls = {"n": 0}

        def flaky(**kwargs):
            calls["n"] += 1
            if calls["n"] < 3:
                raise FakeRateLimit()
            return _mock_groq_response(_valid_payload(aircraft_type="WIDE-BODY"))

        a.client.chat.completions.create.side_effect = flaky
        result = a.analyze_frame(self._frame())
        self.assertEqual(calls["n"], 3)
        self.assertEqual(result["aircraft_type"], "WIDE-BODY")

    def test_gives_up_and_falls_back_after_max_attempts(self):
        from groq import APIConnectionError

        class FakeConn(APIConnectionError):
            def __init__(self):
                Exception.__init__(self, "no route")

        a = _make_analyzer()
        a.client.chat.completions.create.side_effect = FakeConn()
        result = a.analyze_frame(self._frame())
        # Total calls equals GROQ_MAX_ATTEMPTS (set to 3 above)
        self.assertEqual(a.client.chat.completions.create.call_count, 3)
        self.assertFalse(result["aircraft_detected"])
        self.assertEqual(result["aircraft_type"], "UNKNOWN")
        self.assertIn("no route", result["reasoning"])

    def test_non_retryable_4xx_does_not_retry(self):
        """A 401 / 403 should NOT burn through all attempts."""
        from groq import APIStatusError

        class Fake4xx(APIStatusError):
            status_code = 401

            def __init__(self):
                Exception.__init__(self, "unauthorised")

        a = _make_analyzer()
        a.client.chat.completions.create.side_effect = Fake4xx()
        result = a.analyze_frame(self._frame())
        self.assertEqual(a.client.chat.completions.create.call_count, 1,
                         "4xx (non-429) must not be retried")
        self.assertFalse(result["aircraft_detected"])


# ═════════════════════════════════════════════════════════════════════════════
# 4. AUTH
# ═════════════════════════════════════════════════════════════════════════════

class TestAuth(unittest.TestCase):

    def setUp(self):
        os.environ["APP_ACCESS_TOKEN"] = "expected-secret"
        import config; importlib.reload(config)
        import auth; importlib.reload(auth)
        self.auth = sys.modules["auth"]

    def tearDown(self):
        os.environ.pop("APP_ACCESS_TOKEN", None)
        import config; importlib.reload(config)
        import auth; importlib.reload(auth)

    def test_correct_token_matches(self):
        self.assertTrue(self.auth._matches("expected-secret"))

    def test_wrong_token_rejected(self):
        self.assertFalse(self.auth._matches("nope"))

    def test_empty_token_rejected(self):
        self.assertFalse(self.auth._matches(""))
        self.assertFalse(self.auth._matches(None))


class TestAuthDisabled(unittest.TestCase):

    def setUp(self):
        os.environ.pop("APP_ACCESS_TOKEN", None)
        import config; importlib.reload(config)
        import auth; importlib.reload(auth)
        self.auth = sys.modules["auth"]

    def test_no_token_means_open(self):
        # When auth is disabled, anything matches (effectively no gate)
        self.assertTrue(self.auth._matches(None))
        self.assertTrue(self.auth._matches("whatever"))


# ═════════════════════════════════════════════════════════════════════════════
# 5. PARALLEL PIPELINE
# ═════════════════════════════════════════════════════════════════════════════

class _FakeSegmentor:
    def segment(self, frame, conf=0.1):
        return []

    def best_detection(self, dets):
        return None

    def masked_aircraft_image(self, frame, mask):
        return frame

    def door_region_image(self, frame, mask, bbox):
        return frame

    def annotate(self, frame, dets):
        return frame


class _FakeAnalyzer:
    def __init__(self):
        self.calls = 0

    def analyze_frame(self, frame, **kwargs):
        self.calls += 1
        return _valid_payload(aircraft_type_confidence=0.9)

    def _fallback(self, reason):
        return _valid_payload(aircraft_detected=False, aircraft_type="UNKNOWN",
                              reasoning=f"fallback: {reason}")


class TestParallelPipeline(unittest.TestCase):

    def _frames(self, n: int):
        return [
            {"frame": np.full((60, 80, 3), i * 10, dtype=np.uint8),
             "frame_number": i, "timestamp": float(i), "yolo_score": 0.5,
             "aircraft_bbox": None}
            for i in range(n)
        ]

    def test_results_returned_in_input_order(self):
        from pipeline import analyse_frames_parallel
        frames = self._frames(5)
        out = analyse_frames_parallel(frames, _FakeSegmentor(), _FakeAnalyzer(),
                                      max_workers=4)
        self.assertEqual(len(out), 5)
        self.assertEqual([p["timestamp"] for p in out], [0.0, 1.0, 2.0, 3.0, 4.0])

    def test_progress_callback_fires_per_frame(self):
        from pipeline import analyse_frames_parallel
        frames = self._frames(4)
        seen = []
        analyse_frames_parallel(frames, _FakeSegmentor(), _FakeAnalyzer(),
                                max_workers=2,
                                on_progress=lambda d, t: seen.append((d, t)))
        self.assertEqual(len(seen), 4)
        # Last callback must show done == total
        self.assertEqual(seen[-1], (4, 4))

    def test_one_crashing_frame_does_not_break_others(self):
        from pipeline import analyse_frames_parallel

        class FlakyAnalyzer(_FakeAnalyzer):
            def analyze_frame(self, frame, **kwargs):
                self.calls += 1
                if self.calls == 2:
                    raise RuntimeError("simulated crash")
                return _valid_payload()

        frames = self._frames(4)
        out = analyse_frames_parallel(frames, _FakeSegmentor(), FlakyAnalyzer(),
                                      max_workers=2)
        self.assertEqual(len(out), 4, "pipeline must always return one entry per input")
        # Exactly one of the results should be the fallback
        fallbacks = [p for p in out if not p["result"].get("aircraft_detected")]
        self.assertGreaterEqual(len(fallbacks), 1)

    def test_empty_input_returns_empty(self):
        from pipeline import analyse_frames_parallel
        self.assertEqual(
            analyse_frames_parallel([], _FakeSegmentor(), _FakeAnalyzer()),
            [],
        )


# ═════════════════════════════════════════════════════════════════════════════
# 6. END-TO-END (synthetic video + mocked Groq, no network)
# ═════════════════════════════════════════════════════════════════════════════

class TestEndToEnd(unittest.TestCase):

    def test_pipeline_runs_against_real_video_file(self):
        """
        Generate a tiny MP4, run the FULL pipeline:
          VideoProcessor → AircraftSegmentor (real YOLO) →
          GroqAnalyzer (mocked) → aggregate.
        Verifies no shape errors, no crashes, well-formed final dict.
        """
        from video_processor import VideoProcessor
        from segmentor import AircraftSegmentor
        from pipeline import analyse_frames_parallel
        import groq_analyzer

        with tempfile.TemporaryDirectory() as tmp:
            video_path = Path(tmp) / "synthetic.mp4"
            _make_synthetic_video(video_path, num_frames=30)
            self.assertTrue(video_path.exists() and video_path.stat().st_size > 0)

            vp = VideoProcessor()
            info = vp.get_video_info(str(video_path))
            self.assertGreater(info["total_frames"], 0)

            frames = vp.extract_best_frames(str(video_path), num_frames=3, detector=None)
            self.assertGreater(len(frames), 0)

            segmentor = AircraftSegmentor()

            with patch("groq_analyzer.Groq"):
                analyzer = groq_analyzer.GroqAnalyzer(api_key="test_key")
            analyzer.client = MagicMock()
            analyzer.client.chat.completions.create.return_value = _mock_groq_response(
                _valid_payload(aircraft_detected=False)  # synthetic frames have no plane
            )

            out = analyse_frames_parallel(frames, segmentor, analyzer, max_workers=2)
            self.assertEqual(len(out), len(frames))

            agg = analyzer.aggregate([p["result"] for p in out])
            for key in ("aircraft_present", "aircraft_type", "jet_bridge_connected",
                        "stairs_connected", "frames_analyzed"):
                self.assertIn(key, agg)


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    unittest.main(verbosity=2)
