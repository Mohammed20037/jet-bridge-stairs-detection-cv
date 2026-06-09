import cv2
import numpy as np
from ultralytics import YOLO
from typing import List, Dict

import config


class AircraftDetector:
    AIRPLANE_CLS = config.COCO_AIRPLANE_CLASS

    def __init__(self, model_size: str = "n"):
        # Use 'm' or 'l' for better accuracy at the cost of speed
        self.model = YOLO(f"yolov8{model_size}.pt")

    def detect(self, frame: np.ndarray,
               conf: float = config.YOLO_CONF_THRESHOLD,
               min_area_fraction: float = config.YOLO_MIN_AREA_FRACTION) -> List[Dict]:
        """Detect aircraft. Filters out tiny boxes (carts, tugs, etc.)."""
        results = self.model(frame, conf=conf, verbose=False)
        h, w = frame.shape[:2]
        frame_area = float(h * w) or 1.0
        detections = []
        for r in results:
            for box in r.boxes:
                if int(box.cls) != self.AIRPLANE_CLS:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                area = max(0, (x2 - x1)) * max(0, (y2 - y1))
                if area / frame_area < min_area_fraction:
                    continue
                detections.append({
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "confidence": round(float(box.conf), 3),
                    "area_fraction": round(area / frame_area, 4),
                })
        return detections

    def annotate(self, frame: np.ndarray, detections: List[Dict]) -> np.ndarray:
        out = frame.copy()
        for d in detections:
            x1, y1, x2, y2 = d["bbox"]
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 255), 3)
            label = f"Aircraft {d['confidence']:.0%}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(out, (x1, y1 - th - 10), (x1 + tw + 6, y1), (0, 200, 255), -1)
            cv2.putText(out, label, (x1 + 3, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        return out
