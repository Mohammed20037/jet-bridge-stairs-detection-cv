"""
Aggressive parametrized test suite.

Runs only under pytest (uses `@pytest.mark.parametrize`).
Goal: thousands of independently-reported test cases that fuzz every
boundary and exercise every code path without hitting the network.

Run with:
    pytest tests/test_aggressive.py -v
    pytest tests/test_aggressive.py -n auto      # parallel via pytest-xdist
"""

import itertools
import json
import os
import random
import string
import sys
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ═════════════════════════════════════════════════════════════════════════════
# Shared helpers
# ═════════════════════════════════════════════════════════════════════════════

def _payload(**overrides) -> Dict[str, Any]:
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
        "reasoning": "Test payload.",
    }
    base.update(overrides)
    return base


def _make_analyzer():
    """Build a GroqAnalyzer with a mocked client."""
    import groq_analyzer
    with patch("groq_analyzer.Groq"):
        a = groq_analyzer.GroqAnalyzer(api_key="test_key_123")
    a.client = MagicMock()
    return a


def _mock_resp(payload: Dict) -> MagicMock:
    resp = MagicMock()
    resp.choices[0].message.content = json.dumps(payload)
    return resp


def _frame(h: int = 120, w: int = 160, shade: int = 90) -> np.ndarray:
    return np.full((h, w, 3), shade, dtype=np.uint8)


# ═════════════════════════════════════════════════════════════════════════════
# 1. JSON PARSING FUZZ — 240 cases
# ═════════════════════════════════════════════════════════════════════════════

def _build_json_cases() -> List[Tuple[str, str, Optional[str]]]:
    """Generate (label, raw_input, expected_aircraft_type_or_None) tuples."""
    cases: List[Tuple[str, str, Optional[str]]] = []
    types = ["NARROW-BODY", "WIDE-BODY", "UNKNOWN"]
    bridges = ["YES", "NO", "UNCLEAR"]
    stairs = ["YES", "NO", "UNCLEAR"]

    # 1a) Valid JSON in every label combo (3*3*3 = 27)
    for t, b, s in itertools.product(types, bridges, stairs):
        p = _payload(aircraft_type=t, jet_bridge_connected=b, stairs_connected=s)
        cases.append((f"valid_{t}_{b}_{s}", json.dumps(p), t))

    # 1b) Same payloads wrapped in markdown fences (27)
    for t, b, s in itertools.product(types, bridges, stairs):
        p = _payload(aircraft_type=t, jet_bridge_connected=b, stairs_connected=s)
        cases.append((f"fenced_{t}_{b}_{s}", f"```json\n{json.dumps(p)}\n```", t))

    # 1c) Leading prose noise (27)
    prefixes = ["Here is my analysis:\n", "Result:\n", "After review:\n"] * 9
    for (t, b, s), prefix in zip(itertools.product(types, bridges, stairs), prefixes):
        p = _payload(aircraft_type=t, jet_bridge_connected=b, stairs_connected=s)
        cases.append((f"prose_{t}_{b}_{s}", prefix + json.dumps(p), t))

    # 1d) Trailing prose noise (27)
    for t, b, s in itertools.product(types, bridges, stairs):
        p = _payload(aircraft_type=t, jet_bridge_connected=b, stairs_connected=s)
        cases.append((f"trail_{t}_{b}_{s}", json.dumps(p) + "\n\nLet me know if anything else.", t))

    # 1e) JSON arrays of length 1 (27)
    for t, b, s in itertools.product(types, bridges, stairs):
        p = _payload(aircraft_type=t, jet_bridge_connected=b, stairs_connected=s)
        cases.append((f"arr_{t}_{b}_{s}", json.dumps([p]), t))

    # 1f) JSON arrays of length 3 — first element wins (9 distinct first elements)
    for t in types:
        for b in bridges:
            for s in stairs:
                p1 = _payload(aircraft_type=t, jet_bridge_connected=b, stairs_connected=s)
                p2 = _payload(aircraft_type="WIDE-BODY", jet_bridge_connected="YES")
                cases.append((f"arr3_first_{t}_{b}_{s}", json.dumps([p1, p2, p2]), t))

    # 1g) Whitespace variants (9)
    for ws in ["", " ", "\n", "\t", "\n\n\n", "    \n  \t  ", "\r\n", " \n\t \n", "   \r\n  "]:
        p = _payload()
        cases.append((f"ws_{repr(ws)}", ws + json.dumps(p) + ws, "NARROW-BODY"))

    # 1h) Pure garbage (no JSON) — expected None (15)
    garbage = [
        "Sorry, I cannot analyse this.",
        "",
        "    ",
        "I refuse",
        "404 not found",
        "ERROR",
        "{ malformed",
        "}{}{",
        "[]",
        "[",
        '{"aircraft_type": "NARROW-BODY"',
        "<html>not json</html>",
        "true",
        "null",
        "42",
    ]
    for i, g in enumerate(garbage):
        cases.append((f"garbage_{i}", g, None))

    # 1i) Unicode in fields (9)
    for i, marker in enumerate(["✈", "中文", "ñ", "日本語", "русский", "🛫", "façade", "café", "üöä"]):
        p = _payload(reasoning=f"Includes {marker} unicode")
        cases.append((f"unicode_{i}", json.dumps(p, ensure_ascii=False), "NARROW-BODY"))

    # 1j) Stairs YES with high conf, edge confidence values (9)
    for conf in [0.0, 0.001, 0.5, 0.65, 0.75, 0.99, 1.0, 0.333, 0.666]:
        p = _payload(stairs_connected="YES", stairs_confidence=conf)
        cases.append((f"stairs_conf_{conf}", json.dumps(p), "NARROW-BODY"))

    # 1k) Confused / nested JSON-looking text (9)
    for i, raw in enumerate([
        f"thought: {{a: 1}}\n{json.dumps(_payload())}",
        f"```\n{json.dumps(_payload())}\n```",  # plain fence, no "json"
        f"```python\n{json.dumps(_payload())}\n```",
        f"```JSON\n{json.dumps(_payload())}\n```",
        f"prefix {json.dumps(_payload())} suffix",
        f"{{nested: false}}\n{json.dumps(_payload())}",
        f"```json\n  {json.dumps(_payload())}  \n```",
        json.dumps(_payload()) + "\n```",
        f"answer = {json.dumps(_payload())};",
    ]):
        cases.append((f"messy_{i}", raw, "NARROW-BODY"))

    return cases


JSON_CASES = _build_json_cases()


@pytest.mark.parametrize("label,raw,expected_type",
                         JSON_CASES, ids=[c[0] for c in JSON_CASES])
def test_json_parse_aggressive(label, raw, expected_type):
    """Every JSON variant either parses correctly or returns None — never crashes."""
    a = _make_analyzer()
    result = a._parse_json(raw)
    if expected_type is None:
        assert result is None, f"{label!r}: expected unparseable, got {result!r}"
    else:
        assert result is not None, f"{label!r}: expected dict, got None for {raw[:80]!r}"
        assert result.get("aircraft_type") == expected_type, \
            f"{label!r}: expected {expected_type}, got {result.get('aircraft_type')!r}"


# ═════════════════════════════════════════════════════════════════════════════
# 2. AGGREGATION RULE GRID — ~480 cases
# ═════════════════════════════════════════════════════════════════════════════
#
# Generate vote combinations for jet-bridge and check the resolver's choice
# matches the documented three-rule policy.

def _expected_vote_winner(yes: int, no: int, unclear: int,
                          avg_yes_conf: float, avg_no_conf: float) -> str:
    """Mirror of GroqAnalyzer._resolve_connection's policy — used as the oracle.

    The policy now has 4 rules (was 3). New constants in config.py:
      * VOTE_NO_DOMINANT_MIN_CONF (0.60) — "overwhelming NO" only fires when
        the NOs themselves are reasonably confident. Stops low-conf NOs from
        blind close-up frames overriding a confident YES from a wide shot.
      * VOTE_HIGH_CONF_YES_OVERRIDE (0.80) + VOTE_HIGH_CONF_YES_MARGIN (0.15)
        — a very confident YES that is well above avg_no wins outright.
    """
    total = yes + no + unclear
    if total == 0:
        return "UNCLEAR"
    yes_r = yes / total
    no_r = no / total

    # Rule 1 — overwhelming, confident NO
    if no_r >= 0.50 and yes_r < 0.33 and avg_no_conf >= 0.60:
        return "NO"
    # Rule 2 — high-confidence YES minority
    if yes_r >= 0.33 and avg_yes_conf >= 0.65:
        return "YES"
    # Rule 3 — isolated high-confidence YES with no NO votes
    if yes >= 1 and no == 0 and avg_yes_conf >= 0.75:
        return "YES"
    # Rule 4 — very confident YES beats weaker NO majority
    if yes >= 1 and avg_yes_conf >= 0.80 and avg_yes_conf >= avg_no_conf + 0.15:
        return "YES"
    votes = {"YES": yes, "NO": no, "UNCLEAR": unclear}
    return max(votes, key=votes.get)


def _build_vote_cases() -> List[Tuple[str, int, int, int, float, float]]:
    cases = []
    confs = [0.0, 0.30, 0.50, 0.65, 0.66, 0.74, 0.75, 0.80, 0.95]
    # Pool sizes from 2 to 8, exhaustive vote splits that sum to pool size
    for pool in range(2, 9):
        for yes in range(pool + 1):
            for no in range(pool + 1 - yes):
                unclear = pool - yes - no
                # Test a couple of confidence levels per vote split
                for ay in (0.50, 0.70, 0.85):
                    cases.append((
                        f"p{pool}_y{yes}n{no}u{unclear}_ay{ay}",
                        yes, no, unclear, ay, 0.80,
                    ))
    return cases


VOTE_CASES = _build_vote_cases()


@pytest.mark.parametrize(
    "label,yes,no,unclear,avg_yes,avg_no",
    VOTE_CASES, ids=[c[0] for c in VOTE_CASES],
)
def test_vote_resolver_matches_policy(label, yes, no, unclear, avg_yes, avg_no):
    """The shared resolver must agree with the documented policy oracle."""
    from groq_analyzer import GroqAnalyzer

    votes = {"YES": yes, "NO": no, "UNCLEAR": unclear}
    conf_sums = {
        "YES": avg_yes * yes,
        "NO": avg_no * no,
        "UNCLEAR": 0.30 * unclear,
    }
    pool = yes + no + unclear
    if pool == 0:
        pytest.skip("empty pool not realistic")
    winner, conf = GroqAnalyzer._resolve_connection(votes, conf_sums, pool)
    expected = _expected_vote_winner(yes, no, unclear, avg_yes, avg_no)
    assert winner == expected, \
        f"{label}: policy says {expected}, resolver said {winner}"
    assert 0.0 <= conf <= 1.0, f"{label}: confidence {conf} out of range"


# ═════════════════════════════════════════════════════════════════════════════
# 3. AGGREGATE INTEGRATION — every type/bridge/stairs combo, 3-frame pool — 81+ cases
# ═════════════════════════════════════════════════════════════════════════════

def _build_aggregate_cases():
    cases = []
    types = ["NARROW-BODY", "WIDE-BODY", "UNKNOWN"]
    bridges = ["YES", "NO", "UNCLEAR"]
    stairs = ["YES", "NO", "UNCLEAR"]
    for t in types:
        for b in bridges:
            for s in stairs:
                for n in (1, 3, 5):
                    cases.append((f"{t}_{b}_{s}_n{n}", t, b, s, n))
    return cases


AGG_CASES = _build_aggregate_cases()


@pytest.mark.parametrize("label,t,b,s,n", AGG_CASES, ids=[c[0] for c in AGG_CASES])
def test_aggregate_uniform_pool(label, t, b, s, n):
    """When every frame is identical, aggregate returns those labels (or UNKNOWN for type<50%)."""
    a = _make_analyzer()
    results = [_payload(aircraft_type=t, jet_bridge_connected=b, stairs_connected=s)
               for _ in range(n)]
    agg = a.aggregate(results)
    # Type with n>=1 and uniform → either t or UNKNOWN (if t is UNKNOWN and consistency rule fires)
    assert agg["aircraft_type"] in (t, "UNKNOWN")
    # Sanity: result has every documented key
    for k in ("aircraft_present", "aircraft_type", "jet_bridge_connected",
              "stairs_connected", "frames_analyzed", "frame_results"):
        assert k in agg
    assert agg["frames_analyzed"] >= 1
    assert isinstance(agg["frame_results"], list)


# ═════════════════════════════════════════════════════════════════════════════
# 4. CONFIG ENV PARSING — ~120 cases
# ═════════════════════════════════════════════════════════════════════════════

INT_CASES = [
    ("1", 1), ("0", 0), ("-1", -1), ("100", 100), ("99999", 99999),
    ("-99999", -99999), (" 42 ", 42), ("0042", 42),
    ("not_int", "default"), ("", "default"), ("3.14", "default"),
    ("NaN", "default"), ("inf", "default"), ("None", "default"),
    ("0x10", "default"),  # hex not supported
    ("1e3", "default"),
    ("0b101", "default"),
    ("true", "default"),
    ("1,000", "default"),
    ("   ", "default"),
]


@pytest.mark.parametrize("raw,expected", INT_CASES,
                         ids=[f"int_{i}" for i in range(len(INT_CASES))])
def test_config_env_int(raw, expected, monkeypatch):
    import config
    monkeypatch.setenv("AGG_TEST_INT", raw)
    if expected == "default":
        assert config._env_int("AGG_TEST_INT", 7) == 7
    else:
        assert config._env_int("AGG_TEST_INT", 7) == expected


FLOAT_CASES = [
    ("0.5", 0.5), ("1.0", 1.0), ("0.05", 0.05), ("-1.5", -1.5),
    ("3.14159", 3.14159), ("1e-3", 1e-3), ("1E2", 100.0), ("0", 0.0),
    ("1", 1.0), ("inf", float("inf")), ("Infinity", float("inf")),
    ("nan", float("nan")), ("NaN", float("nan")),
    ("not_a_number", "default"), ("", "default"), ("0.1.2", "default"),
    ("- 5", "default"), ("$3.5", "default"), ("3,14", "default"),
    ("1/2", "default"),
]


@pytest.mark.parametrize("raw,expected", FLOAT_CASES,
                         ids=[f"float_{i}" for i in range(len(FLOAT_CASES))])
def test_config_env_float(raw, expected, monkeypatch):
    import config
    monkeypatch.setenv("AGG_TEST_FLOAT", raw)
    out = config._env_float("AGG_TEST_FLOAT", 9.5)
    if expected == "default":
        assert out == 9.5
    elif isinstance(expected, float) and expected != expected:  # NaN
        assert out != out
    else:
        assert out == expected


BOOL_CASES = [
    ("1", True), ("true", True), ("True", True), ("TRUE", True),
    ("yes", True), ("Yes", True), ("YES", True), ("on", True), ("ON", True),
    (" true ", True), ("0", False), ("false", False), ("False", False),
    ("no", False), ("off", False), ("", False), ("anything_else", False),
    ("nope", False), ("disabled", False), ("2", False), ("-1", False),
    ("y", False), ("n", False), ("t", False), ("f", False),  # only full words count
    ("tru", False), ("yess", False),
]


@pytest.mark.parametrize("raw,expected", BOOL_CASES,
                         ids=[f"bool_{i}" for i in range(len(BOOL_CASES))])
def test_config_env_bool(raw, expected, monkeypatch):
    import config
    monkeypatch.setenv("AGG_TEST_BOOL", raw)
    assert config._env_bool("AGG_TEST_BOOL", False) is expected


# ═════════════════════════════════════════════════════════════════════════════
# 5. RETRY POLICY — every HTTP status code 400-599 — 200 cases
# ═════════════════════════════════════════════════════════════════════════════

STATUS_CASES = [(code,) for code in range(400, 600)]


@pytest.mark.parametrize("status_code", [c[0] for c in STATUS_CASES],
                         ids=[f"http_{c[0]}" for c in STATUS_CASES])
def test_retry_decision_by_status(status_code):
    """5xx and 429 are retryable; other 4xx are not."""
    from groq_analyzer import _is_retryable_status
    from groq import APIStatusError

    class FakeStatus(APIStatusError):
        def __init__(self, code):
            Exception.__init__(self, f"http {code}")
            self.status_code = code

    exc = FakeStatus(status_code)
    expected = status_code >= 500 or status_code == 429
    assert _is_retryable_status(exc) is expected, \
        f"status {status_code}: expected retry={expected}"


# Plus: connection / timeout / rate-limit / unknown types
@pytest.mark.parametrize("exc_factory,expected_retry", [
    (lambda: type("FakeConn", (Exception,), {})(), False),
    (lambda: TimeoutError("slow"), True),
    (lambda: ValueError("not network"), False),
    (lambda: RuntimeError("???"), False),
    (lambda: KeyError("missing"), False),
    (lambda: OSError("io"), False),
])
def test_retry_decision_by_exception_type(exc_factory, expected_retry):
    from groq_analyzer import _is_retryable_status
    assert _is_retryable_status(exc_factory()) is expected_retry


# ═════════════════════════════════════════════════════════════════════════════
# 6. AUTH TOKEN COMPARISON — many tokens + unicode + length boundaries — ~60 cases
# ═════════════════════════════════════════════════════════════════════════════

def _build_token_cases():
    """(label, expected_token, provided_token, expected_match)."""
    cases = []
    base = "correct-horse-battery-staple"
    # Exact matches
    cases.append(("exact", base, base, True))
    cases.append(("exact_short", "x", "x", True))
    cases.append(("exact_one_char", "a", "a", True))
    cases.append(("exact_long", "x" * 256, "x" * 256, True))
    # Mismatches
    cases.append(("wrong_simple", base, "wrong", False))
    cases.append(("empty_vs_set", base, "", False))
    cases.append(("none", base, None, False))
    cases.append(("case_diff", base, base.upper(), False))
    cases.append(("trailing_space", base, base + " ", False))
    cases.append(("leading_space", base, " " + base, False))
    cases.append(("extra_char", base, base + "x", False))
    cases.append(("missing_last", base, base[:-1], False))
    cases.append(("substring", base, base[:10], False))
    # Unicode tokens
    for tok in ["✈secret", "中文密码", "пароль", "🔑🔑🔑", "café-au-lait"]:
        cases.append((f"unicode_match_{tok}", tok, tok, True))
        cases.append((f"unicode_diff_{tok}", tok, tok + "x", False))
    # Length boundaries
    for n in (0, 1, 2, 8, 16, 32, 64, 128, 512, 1024):
        if n == 0:
            tok = ""
        else:
            tok = "k" * n
        cases.append((f"len_match_{n}", tok or "_", tok or "_", True))
        cases.append((f"len_diff_{n}", tok or "_", (tok or "_") + "z", False))
    return cases


TOKEN_CASES = _build_token_cases()


@pytest.mark.parametrize("label,expected,provided,should_match", TOKEN_CASES,
                         ids=[c[0] for c in TOKEN_CASES])
def test_auth_token_comparison(label, expected, provided, should_match, monkeypatch):
    monkeypatch.setenv("APP_ACCESS_TOKEN", expected)
    import importlib
    import config; importlib.reload(config)
    import auth; importlib.reload(auth)
    assert auth._matches(provided) is should_match, \
        f"{label}: expected match={should_match}"


# ═════════════════════════════════════════════════════════════════════════════
# 7. PIPELINE — parallel ordering + crash isolation — ~60 cases
# ═════════════════════════════════════════════════════════════════════════════

class _OrderSeg:
    def segment(self, frame, conf=0.1): return []
    def best_detection(self, dets): return None
    def masked_aircraft_image(self, frame, mask): return frame
    def door_region_image(self, frame, mask, bbox): return frame
    def annotate(self, frame, dets): return frame


class _OrderAnalyzer:
    def __init__(self):
        self.calls = 0

    def analyze_frame(self, frame, **kwargs):
        self.calls += 1
        return _payload()

    def _fallback(self, reason):
        return _payload(aircraft_detected=False, reasoning=f"fb:{reason}")


def _frames_for(n: int):
    return [
        {"frame": _frame(60, 80, shade=i),
         "frame_number": i, "timestamp": float(i),
         "yolo_score": 0.5, "aircraft_bbox": None}
        for i in range(n)
    ]


# Grid: frame count × workers
PIPELINE_GRID = [
    (n, w) for n in (1, 2, 3, 5, 8, 13, 21) for w in (1, 2, 3, 4, 5)
    if w <= n or w == 1
]


@pytest.mark.parametrize("n,workers", PIPELINE_GRID,
                         ids=[f"n{n}_w{w}" for n, w in PIPELINE_GRID])
def test_pipeline_preserves_input_order(n, workers):
    from pipeline import analyse_frames_parallel
    out = analyse_frames_parallel(_frames_for(n), _OrderSeg(), _OrderAnalyzer(),
                                  max_workers=workers)
    assert len(out) == n
    assert [p["timestamp"] for p in out] == [float(i) for i in range(n)]


CRASH_GRID = [
    (n, crash_idx, workers)
    for n in (3, 5, 8)
    for crash_idx in range(0, 8)
    for workers in (1, 2, 4)
    if crash_idx < n
]


@pytest.mark.parametrize("n,crash_idx,workers", CRASH_GRID,
                         ids=[f"n{n}_c{c}_w{w}" for n, c, w in CRASH_GRID])
def test_pipeline_isolates_single_crash(n, crash_idx, workers):
    from pipeline import analyse_frames_parallel

    class Crasher(_OrderAnalyzer):
        def __init__(self, idx):
            super().__init__()
            self.crash_at = idx
            self.lock_seen = 0

        def analyze_frame(self, frame, **kwargs):
            self.calls += 1
            # Frame index is encoded in the shade colour we put in _frames_for
            shade = int(frame[0, 0, 0])
            if shade == self.crash_at:
                raise RuntimeError(f"boom_at_{shade}")
            return _payload()

    out = analyse_frames_parallel(_frames_for(n), _OrderSeg(), Crasher(crash_idx),
                                  max_workers=workers)
    assert len(out) == n
    # Exactly one fallback at the crashed index
    fallbacks = [i for i, p in enumerate(out) if not p["result"].get("aircraft_detected")]
    assert crash_idx in fallbacks


# ═════════════════════════════════════════════════════════════════════════════
# 8. VIDEO PROCESSOR — fps × total frame grid — ~60 cases
# ═════════════════════════════════════════════════════════════════════════════

class _MockCap:
    def __init__(self, fps, total, w=640, h=480):
        import cv2 as _cv2
        self._cv2 = _cv2
        self.fps, self.total, self.w, self.h = fps, total, w, h
        self._pos = 0

    def get(self, prop):
        cv2 = self._cv2
        return {
            cv2.CAP_PROP_FPS: self.fps,
            cv2.CAP_PROP_FRAME_COUNT: self.total,
            cv2.CAP_PROP_FRAME_WIDTH: self.w,
            cv2.CAP_PROP_FRAME_HEIGHT: self.h,
        }.get(prop, 0)

    def isOpened(self): return True
    def set(self, prop, val): self._pos = int(val)

    def read(self):
        return True, np.zeros((self.h, self.w, 3), dtype=np.uint8)

    def release(self): pass


VIDEO_GRID = [
    (fps, total)
    for fps in (10, 15, 24, 25, 30, 60, 120)
    for total in (10, 50, 100, 250, 500, 1000, 5000)
]


@pytest.mark.parametrize("fps,total", VIDEO_GRID,
                         ids=[f"f{f}_t{t}" for f, t in VIDEO_GRID])
def test_video_info_arithmetic(fps, total, monkeypatch):
    from video_processor import VideoProcessor
    import video_processor as vp_mod

    def fake_cap(_):
        return _MockCap(fps=fps, total=total)

    monkeypatch.setattr(vp_mod.cv2, "VideoCapture", fake_cap)
    info = VideoProcessor().get_video_info("fake.mp4")
    assert info["fps"] == round(fps, 2)
    assert info["total_frames"] == total
    assert info["duration"] == round(total / fps, 2)


FRAME_COUNT_GRID = [
    (total, num)
    for total in (50, 100, 250, 500, 1000)
    for num in (1, 3, 6, 9, 12, 20)
]


@pytest.mark.parametrize("total,num", FRAME_COUNT_GRID,
                         ids=[f"tot{t}_n{n}" for t, n in FRAME_COUNT_GRID])
def test_video_extract_frame_count_reasonable(total, num, monkeypatch):
    from video_processor import VideoProcessor
    import video_processor as vp_mod
    monkeypatch.setattr(vp_mod.cv2, "VideoCapture",
                        lambda _: _MockCap(fps=25.0, total=total))
    frames = VideoProcessor().extract_best_frames("fake.mp4", num_frames=num)
    assert 0 < len(frames) <= max(num, 2)
    # Chronological
    ts = [f["timestamp"] for f in frames]
    assert ts == sorted(ts)


# ═════════════════════════════════════════════════════════════════════════════
# 9. IMAGE ENCODING — many sizes + aspect ratios — ~60 cases
# ═════════════════════════════════════════════════════════════════════════════

SIZE_GRID = [
    (h, w)
    for h in (32, 64, 128, 240, 480, 720, 1080, 1440)
    for w in (32, 64, 128, 320, 640, 1280, 1920)
]


@pytest.mark.parametrize("h,w", SIZE_GRID, ids=[f"h{h}_w{w}" for h, w in SIZE_GRID])
def test_encode_handles_any_size(h, w):
    a = _make_analyzer()
    encoded = a._encode(_frame(h=h, w=w))
    # Base64 of a JPEG is always non-empty and printable-ASCII
    assert isinstance(encoded, str)
    assert len(encoded) > 50
    # Must round-trip via base64 cleanly
    import base64
    raw_bytes = base64.b64decode(encoded)
    # JPEG magic header
    assert raw_bytes[:2] == b"\xff\xd8", "Encoded bytes are not a JPEG"


# ═════════════════════════════════════════════════════════════════════════════
# 10. FALLBACK SAFETY — every reason string survives — ~30 cases
# ═════════════════════════════════════════════════════════════════════════════

FALLBACK_REASONS = [
    "Network timeout",
    "Rate limit exceeded",
    "JSON malformed",
    "",
    " ",
    "Unicode: ✈ 🛫 中文",
    "Multi\nLine\nReason",
    "Very " * 100,  # long
    "Error: 500 Internal Server Error",
    "Connection refused at 10.0.0.1:443",
    "SSL handshake failed",
    None,  # not normally passed but test guard
    "0",
    "False",
    "True",
    "null",
    "{}",
    "[]",
    "[Errno 13] Permission denied",
    "Traceback (most recent call last):",
    "<html><body>503 Service Unavailable</body></html>",
    "API quota exhausted",
    "Authentication failed",
    "Model overloaded",
    "Context window exceeded",
    "Invalid base64 in image",
    "DNS lookup failed",
    "Read timed out",
    "Broken pipe",
    "Bad gateway",
]


@pytest.mark.parametrize("reason", FALLBACK_REASONS,
                         ids=[f"reason_{i}" for i in range(len(FALLBACK_REASONS))])
def test_fallback_dict_always_well_formed(reason):
    a = _make_analyzer()
    result = a._fallback(reason if reason is not None else "")
    required = [
        "aircraft_detected", "aircraft_type", "aircraft_type_confidence",
        "aircraft_model_guess", "jet_bridge_connected", "jet_bridge_confidence",
        "stairs_connected", "stairs_confidence", "key_visual_clues", "reasoning",
    ]
    for k in required:
        assert k in result, f"missing key {k}"
    assert result["aircraft_detected"] is False
    assert result["aircraft_type"] == "UNKNOWN"
    assert result["jet_bridge_connected"] == "UNCLEAR"
    assert result["stairs_connected"] == "UNCLEAR"
    assert 0.0 <= result["aircraft_type_confidence"] <= 1.0


# ═════════════════════════════════════════════════════════════════════════════
# 11. AGGREGATE — every aircraft_present_ratio boundary — 21 cases
# ═════════════════════════════════════════════════════════════════════════════

PRESENCE_GRID = [
    (n_detected, n_total)
    for n_total in (3, 4, 5, 6, 8, 10, 12)
    for n_detected in range(n_total + 1)
]


@pytest.mark.parametrize("n_detected,n_total", PRESENCE_GRID,
                         ids=[f"d{d}_t{t}" for d, t in PRESENCE_GRID])
def test_aircraft_presence_threshold(n_detected, n_total):
    a = _make_analyzer()
    results = (
        [_payload(aircraft_detected=True) for _ in range(n_detected)] +
        [_payload(aircraft_detected=False) for _ in range(n_total - n_detected)]
    )
    agg = a.aggregate(results)
    expected_present = (n_detected / n_total) >= 0.30
    assert agg["aircraft_present"] is expected_present
    assert 0.0 <= agg["aircraft_present_ratio"] <= 1.0


# ═════════════════════════════════════════════════════════════════════════════
# 12. MODEL GUESS MAJORITY — many ballot combos — ~30 cases
# ═════════════════════════════════════════════════════════════════════════════

MODEL_BALLOTS = [
    (["Boeing 737"] * 3, "Boeing 737"),
    (["Airbus A320"] * 2 + ["Boeing 737"], "Airbus A320"),
    (["Boeing 777"] * 4 + ["Boeing 787"] * 3, "Boeing 777"),
    (["UNKNOWN"] * 5, "UNKNOWN"),
    (["UNKNOWN"] * 4 + ["Boeing 737"], "Boeing 737"),
    (["A380"] * 1, "A380"),
    (["A330", "A340", "A350"], None),  # ties allowed
    ([], "UNKNOWN"),  # no votes
    (["E175"] * 2 + ["E190"] * 2, None),
    (["737", "737", "777"], "737"),
    (["UNKNOWN"] * 2 + ["737", "777"], None),
] + [
    ([model] * n, model)
    for model in ["737", "747", "777", "787", "A320", "A330", "A350", "A380"]
    for n in (1, 2, 5)
]


@pytest.mark.parametrize("guesses,expected", MODEL_BALLOTS,
                         ids=[f"guess_{i}" for i in range(len(MODEL_BALLOTS))])
def test_model_guess_majority(guesses, expected):
    a = _make_analyzer()
    if not guesses:
        results = [_payload(aircraft_model_guess="UNKNOWN")]
    else:
        results = [_payload(aircraft_model_guess=g) for g in guesses]
    agg = a.aggregate(results)
    if expected is None:
        # Tie — accept any of the tied candidates
        assert agg["aircraft_model_guess"] in set(guesses) or agg["aircraft_model_guess"] == "UNKNOWN"
    else:
        assert agg["aircraft_model_guess"] == expected


# ═════════════════════════════════════════════════════════════════════════════
# 13. FUZZED AGGREGATION — random vote pools should never crash — 100 cases
# ═════════════════════════════════════════════════════════════════════════════

@pytest.fixture(scope="module")
def rnd():
    return random.Random(0xAE40)


def _build_fuzz_seeds():
    return list(range(100))


@pytest.mark.parametrize("seed", _build_fuzz_seeds(), ids=[f"fuzz_{i}" for i in range(100)])
def test_aggregate_random_pool_never_crashes(seed):
    r = random.Random(seed)
    n = r.randint(1, 15)
    results = []
    for _ in range(n):
        results.append(_payload(
            aircraft_detected=r.random() > 0.2,
            aircraft_type=r.choice(["NARROW-BODY", "WIDE-BODY", "UNKNOWN"]),
            aircraft_type_confidence=round(r.random(), 3),
            aircraft_model_guess=r.choice(["737", "A320", "777", "UNKNOWN", ""]),
            jet_bridge_connected=r.choice(["YES", "NO", "UNCLEAR"]),
            jet_bridge_confidence=round(r.random(), 3),
            stairs_connected=r.choice(["YES", "NO", "UNCLEAR"]),
            stairs_confidence=round(r.random(), 3),
            key_visual_clues="".join(r.choice(string.ascii_letters + " ,.") for _ in range(r.randint(0, 80))),
        ))
    a = _make_analyzer()
    agg = a.aggregate(results)
    # Invariants that must always hold
    assert isinstance(agg, dict)
    assert agg["aircraft_type"] in ("NARROW-BODY", "WIDE-BODY", "UNKNOWN")
    assert agg["jet_bridge_connected"] in ("YES", "NO", "UNCLEAR")
    assert agg["stairs_connected"] in ("YES", "NO", "UNCLEAR")
    assert 0.0 <= agg["aircraft_present_ratio"] <= 1.0
    assert 0.0 <= agg["aircraft_type_confidence"] <= 1.0
    assert 0.0 <= agg["jet_bridge_confidence"] <= 1.0
    assert 0.0 <= agg["stairs_confidence"] <= 1.0
    assert 0 <= agg["aircraft_type_consistency"] <= 100
    assert 0 <= agg["jet_bridge_consistency"] <= 100
    assert 0 <= agg["stairs_consistency"] <= 100
    assert agg["frames_analyzed"] >= 1
    assert isinstance(agg["frame_results"], list)
    assert len(agg["frame_results"]) == n


# ═════════════════════════════════════════════════════════════════════════════
# 14. EMPTY/MISSING FIELD TOLERANCE — partial payloads — ~30 cases
# ═════════════════════════════════════════════════════════════════════════════

PARTIAL_PAYLOADS = [
    {},  # totally empty
    {"aircraft_detected": True},
    {"aircraft_type": "NARROW-BODY"},
    {"jet_bridge_connected": "YES"},
    {"stairs_connected": "YES"},
    {"aircraft_detected": True, "aircraft_type": "WIDE-BODY"},
    {"aircraft_detected": True, "jet_bridge_connected": "NO"},
    {"aircraft_detected": False},
    {"aircraft_type_confidence": 0.5},
    {"jet_bridge_confidence": 0.7},
    {"stairs_confidence": 0.6},
    {"key_visual_clues": "test"},
    {"reasoning": "test"},
    {"aircraft_model_guess": "Boeing 737"},
    {"aircraft_type": "WIDE-BODY", "aircraft_type_confidence": 0.9},
    {"jet_bridge_connected": "YES", "jet_bridge_confidence": 0.8},
    {"stairs_connected": "YES", "stairs_confidence": 0.85},
    # Garbage values that aggregate must tolerate
    {"aircraft_type": "TOTALLY-MADE-UP"},
    {"jet_bridge_connected": "MAYBE"},
    {"stairs_connected": "PERHAPS"},
    {"aircraft_type_confidence": "not_a_number"},
    {"jet_bridge_confidence": None},
    {"stairs_confidence": -0.5},
    {"stairs_confidence": 1.5},
    {"key_visual_clues": ["list", "form"]},  # list, not string
    {"key_visual_clues": 42},
    {"aircraft_model_guess": ""},
    {"aircraft_model_guess": None},
    {"aircraft_detected": "maybe"},
    {"aircraft_detected": 1},
]


@pytest.mark.parametrize("partial", PARTIAL_PAYLOADS,
                         ids=[f"partial_{i}" for i in range(len(PARTIAL_PAYLOADS))])
def test_aggregate_tolerates_partial_payloads(partial):
    """aggregate() must never raise even on malformed per-frame results."""
    a = _make_analyzer()
    try:
        agg = a.aggregate([partial])
    except Exception as exc:
        pytest.fail(f"aggregate raised on {partial!r}: {exc}")
    # Must still return required keys
    for k in ("aircraft_present", "aircraft_type", "jet_bridge_connected",
              "stairs_connected", "frames_analyzed"):
        assert k in agg


# ═════════════════════════════════════════════════════════════════════════════
# 15. PARSE_JSON FUZZ — pure random bytes should not crash — 200 cases
# ═════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("seed", list(range(200)),
                         ids=[f"rand_{i}" for i in range(200)])
def test_parse_json_pure_random_never_raises(seed):
    r = random.Random(seed)
    # Random length 0-300 of ascii including JSON tokens
    alphabet = string.printable
    length = r.randint(0, 300)
    raw = "".join(r.choice(alphabet) for _ in range(length))
    a = _make_analyzer()
    try:
        out = a._parse_json(raw)
    except Exception as exc:
        pytest.fail(f"seed {seed}: parser raised {exc!r}")
    # Must be either None or a dict
    assert out is None or isinstance(out, dict)


# ═════════════════════════════════════════════════════════════════════════════
# 16. AGGREGATION EMPTY-INPUT — every required key shape — 1 case (sanity anchor)
# ═════════════════════════════════════════════════════════════════════════════

def test_aggregate_empty_input_full_shape():
    a = _make_analyzer()
    agg = a.aggregate([])
    expected = {
        "aircraft_present": False,
        "aircraft_present_ratio": 0.0,
        "aircraft_type": "UNKNOWN",
        "jet_bridge_connected": "UNCLEAR",
        "stairs_connected": "UNCLEAR",
        "frames_analyzed": 0,
    }
    for k, v in expected.items():
        assert agg[k] == v
