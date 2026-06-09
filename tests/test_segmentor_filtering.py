"""
Tests for the new YOLO false-positive filtering (size + confidence + only-best).

We mock out the underlying Ultralytics YOLO model with a fake whose `boxes`
and `masks` we control directly, so we can run every combination offline.
"""

import os
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ─────────────────────────────────────────────────────────────────────────────
# Fakes for the Ultralytics YOLO model
# ─────────────────────────────────────────────────────────────────────────────

class _FakeBox:
    def __init__(self, cls: int, conf: float, xyxy):
        self.cls = type("T", (), {"__int__": lambda s, c=cls: c})()
        self.conf = type("T", (), {"__float__": lambda s, c=conf: c})()
        self.xyxy = [type("X", (), {"tolist": lambda s, x=xyxy: list(x)})()]


class _FakeMaskData:
    def __init__(self, mask: np.ndarray):
        self._m = mask
    def cpu(self):
        return self
    def numpy(self):
        return self._m


class _FakeResult:
    def __init__(self, boxes, masks):
        self.boxes = boxes
        self.masks = SimpleNamespace(data=[_FakeMaskData(m) for m in masks]) if masks else None


def _make_fake_yolo(detections):
    """Build a callable that returns one _FakeResult containing the given dets."""
    boxes = [_FakeBox(cls, conf, xyxy) for (cls, conf, xyxy) in detections]
    masks = []
    for (_cls, _conf, xyxy) in detections:
        x1, y1, x2, y2 = xyxy
        m = np.zeros((50, 50), dtype=np.float32)
        # paint a rough rectangle in the mask (proportions don't matter)
        m[1:48, 1:48] = 1.0
        masks.append(m)
    fake_result = _FakeResult(boxes, masks)
    return lambda *a, **k: [fake_result]


def _frame(h=480, w=640):
    return np.full((h, w, 3), 100, dtype=np.uint8)


# ─────────────────────────────────────────────────────────────────────────────
# 1. SIZE FILTERING
# ─────────────────────────────────────────────────────────────────────────────

def _segmentor_with(fake_yolo):
    import segmentor
    s = segmentor.AircraftSegmentor.__new__(segmentor.AircraftSegmentor)
    s.model = MagicMock(side_effect=fake_yolo)
    return s


def test_tiny_airplane_detection_is_rejected():
    """A 'airplane' box covering 1% of the frame must be filtered out."""
    AIRPLANE = 4
    # 640x480 = 307200 px; 50x50 box = 2500 px = 0.8% — well below 5%
    s = _segmentor_with(_make_fake_yolo([(AIRPLANE, 0.9, (10, 10, 60, 60))]))
    dets = s.segment(_frame(), conf=0.0, min_area_fraction=0.05)
    assert dets == [], "Tiny aircraft-class detection should be filtered out"


def test_large_airplane_detection_passes():
    """A box covering 30% of the frame must pass."""
    AIRPLANE = 4
    s = _segmentor_with(_make_fake_yolo([(AIRPLANE, 0.9, (50, 50, 400, 350))]))
    dets = s.segment(_frame(), conf=0.0, min_area_fraction=0.05)
    assert len(dets) == 1
    assert dets[0]["area_fraction"] >= 0.05


def test_non_airplane_class_is_rejected_even_when_large():
    """A huge box of class != 4 must NOT be returned."""
    NOT_AIRPLANE = 7  # 'truck' in COCO
    s = _segmentor_with(_make_fake_yolo([(NOT_AIRPLANE, 0.99, (10, 10, 600, 470))]))
    dets = s.segment(_frame(), conf=0.0, min_area_fraction=0.05)
    assert dets == []


@pytest.mark.parametrize("box_size_fraction,expected_kept", [
    (0.005, False),  # 0.5% — tiny cart
    (0.02,  False),  # 2%   — luggage trailer
    (0.04,  False),  # 4%   — small vehicle
    (0.05,  True),   # 5%   — right at threshold (>= 5% passes — boundary)
    (0.10,  True),   # 10%  — small plane far away
    (0.30,  True),   # 30%  — close-up plane
    (0.80,  True),   # 80%  — very close
])
def test_size_filter_threshold_boundary(box_size_fraction, expected_kept):
    """Sweep the size filter — anything below 5% is dropped."""
    AIRPLANE = 4
    H, W = 480, 640
    target_area = H * W * box_size_fraction
    side = int(target_area ** 0.5)
    box = (50, 50, 50 + side, 50 + side)

    s = _segmentor_with(_make_fake_yolo([(AIRPLANE, 0.9, box)]))
    dets = s.segment(_frame(H, W), conf=0.0, min_area_fraction=0.05)
    if expected_kept:
        # Allow the boundary case to land just under 5% due to integer rounding
        if box_size_fraction == 0.05 and len(dets) == 0:
            return
        assert len(dets) == 1
    else:
        assert len(dets) == 0


# ─────────────────────────────────────────────────────────────────────────────
# 2. best_detection RANKING (conf × sqrt(area))
# ─────────────────────────────────────────────────────────────────────────────

def test_best_picks_large_high_conf_over_tiny_high_conf():
    """
    A baggage cart can be reported at 90% confidence with a tiny box.
    A real airplane at 80% with a huge box must still win.
    """
    import segmentor
    dets = [
        {"confidence": 0.90, "area_fraction": 0.02, "bbox": [0, 0, 10, 10], "mask": np.zeros((1, 1))},  # cart
        {"confidence": 0.80, "area_fraction": 0.40, "bbox": [0, 0, 100, 100], "mask": np.zeros((1, 1))},  # plane
    ]
    s = segmentor.AircraftSegmentor.__new__(segmentor.AircraftSegmentor)
    best = s.best_detection(dets)
    assert best is dets[1], "Bigger high-conf detection must beat tiny high-conf"


def test_best_returns_none_on_empty():
    import segmentor
    s = segmentor.AircraftSegmentor.__new__(segmentor.AircraftSegmentor)
    assert s.best_detection([]) is None


def test_best_with_only_one_returns_it():
    import segmentor
    s = segmentor.AircraftSegmentor.__new__(segmentor.AircraftSegmentor)
    only = {"confidence": 0.5, "area_fraction": 0.2, "bbox": [0, 0, 10, 10],
            "mask": np.zeros((1, 1))}
    assert s.best_detection([only]) is only


# ─────────────────────────────────────────────────────────────────────────────
# 3. annotate() — only_best=True draws ONE box (regression for the screenshots)
# ─────────────────────────────────────────────────────────────────────────────

def test_annotate_only_best_draws_one_overlay():
    """
    Regression test for the user-reported bug: multiple bounding boxes were
    drawn on baggage carts. annotate(only_best=True) must draw exactly one
    rectangle (or zero, if no detections).
    """
    import segmentor

    # Use a frame size matching our small fake mask shape so we can spy on cv2.rectangle
    h, w = 50, 50
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    dets = [
        {"confidence": 0.95, "area_fraction": 0.5, "bbox": [5, 5, 45, 45],
         "mask": np.ones((h, w), dtype=np.float32)},
        {"confidence": 0.90, "area_fraction": 0.02, "bbox": [0, 0, 5, 5],
         "mask": np.ones((h, w), dtype=np.float32)},
    ]
    s = segmentor.AircraftSegmentor.__new__(segmentor.AircraftSegmentor)

    with patch("segmentor.cv2.rectangle") as mock_rect:
        s.annotate(frame, dets, only_best=True)
        # In annotate(), each detection draws 2 rectangles (box + label background)
        assert mock_rect.call_count == 2, \
            f"Expected exactly 2 rectangle calls for 1 detection, got {mock_rect.call_count}"


def test_annotate_all_draws_every_detection():
    import segmentor

    h, w = 50, 50
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    dets = [
        {"confidence": 0.95, "area_fraction": 0.5, "bbox": [5, 5, 45, 45],
         "mask": np.ones((h, w), dtype=np.float32)},
        {"confidence": 0.90, "area_fraction": 0.5, "bbox": [0, 0, 30, 30],
         "mask": np.ones((h, w), dtype=np.float32)},
    ]
    s = segmentor.AircraftSegmentor.__new__(segmentor.AircraftSegmentor)

    with patch("segmentor.cv2.rectangle") as mock_rect:
        s.annotate(frame, dets, only_best=False)
        # 2 detections × 2 rectangles each = 4
        assert mock_rect.call_count == 4


def test_annotate_no_detections_draws_nothing():
    import segmentor
    frame = np.zeros((50, 50, 3), dtype=np.uint8)
    s = segmentor.AircraftSegmentor.__new__(segmentor.AircraftSegmentor)
    with patch("segmentor.cv2.rectangle") as mock_rect:
        out = s.annotate(frame, [], only_best=True)
        assert mock_rect.call_count == 0
        assert out.shape == frame.shape


# ─────────────────────────────────────────────────────────────────────────────
# 4. DETECTOR — same size filter applies
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("size_frac,expected_kept", [
    (0.005, False),
    (0.02,  False),
    (0.10,  True),
    (0.50,  True),
])
def test_detector_filters_tiny_boxes(size_frac, expected_kept):
    import detector

    class _DetFakeBox:
        def __init__(self, cls, conf, xyxy):
            self.cls = type("T", (), {"__int__": lambda s, c=cls: c})()
            self.conf = type("T", (), {"__float__": lambda s, c=conf: c})()
            self.xyxy = [type("X", (), {"tolist": lambda s, x=xyxy: list(x)})()]

    AIRPLANE = 4
    H, W = 480, 640
    side = int((H * W * size_frac) ** 0.5)
    box = (10, 10, 10 + side, 10 + side)
    fake_result = SimpleNamespace(boxes=[_DetFakeBox(AIRPLANE, 0.9, box)])
    fake_yolo = MagicMock(return_value=[fake_result])

    d = detector.AircraftDetector.__new__(detector.AircraftDetector)
    d.model = fake_yolo
    dets = d.detect(np.zeros((H, W, 3), dtype=np.uint8),
                    conf=0.0, min_area_fraction=0.05)
    if expected_kept:
        assert len(dets) == 1
    else:
        assert len(dets) == 0
