import cv2
import numpy as np
from ultralytics import YOLO
from typing import Optional, Dict, List

import config


class AircraftSegmentor:
    """
    YOLOv8-seg segmentation layer that runs BEFORE classification.
    Isolates the aircraft body from background so Groq gets a
    clean, focused image rather than a cluttered airport scene.
    """
    AIRPLANE_CLS = config.COCO_AIRPLANE_CLASS

    def __init__(self):
        self.model = YOLO(config.YOLO_SEG_WEIGHTS)

    def segment(self, frame: np.ndarray,
                conf: float = config.YOLO_SEG_CONF_THRESHOLD,
                min_area_fraction: float = config.YOLO_MIN_AREA_FRACTION) -> List[Dict]:
        """
        Run instance segmentation. Returns aircraft detections that pass
        BOTH a confidence threshold AND a minimum-size filter.

        The size filter rejects YOLO's common false positives where a
        baggage cart or tug is labelled 'airplane' at low confidence —
        those bounding boxes occupy a tiny fraction of the frame, while
        a real aircraft at gate level always fills > 5% of the image.
        """
        results = self.model(frame, conf=conf, verbose=False)
        frame_h, frame_w = frame.shape[:2]
        frame_area = float(frame_h * frame_w) or 1.0
        detections = []
        for r in results:
            if r.masks is None:
                continue
            for i, box in enumerate(r.boxes):
                if int(box.cls) != self.AIRPLANE_CLS:
                    continue
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                bbox_area = max(0, (x2 - x1)) * max(0, (y2 - y1))
                area_fraction = bbox_area / frame_area
                if area_fraction < min_area_fraction:
                    continue   # too small to be a real aircraft
                # Resize mask from model output size back to original frame size
                raw_mask = r.masks.data[i].cpu().numpy()
                mask = cv2.resize(
                    raw_mask, (frame_w, frame_h),
                    interpolation=cv2.INTER_LINEAR,
                )
                detections.append({
                    "mask":       mask,
                    "bbox":       [x1, y1, x2, y2],
                    "confidence": round(float(box.conf), 3),
                    "area_fraction": round(area_fraction, 4),
                })
        return detections

    def best_detection(self, detections: List[Dict]) -> Optional[Dict]:
        """
        Pick the most likely real aircraft.

        We rank by confidence × sqrt(area) — a big high-confidence box
        beats a small high-confidence box (the cart problem) and beats a
        big low-confidence box (the background-noise problem).
        """
        if not detections:
            return None
        def score(d: Dict) -> float:
            return d["confidence"] * (d.get("area_fraction", 0.0) ** 0.5)
        return max(detections, key=score)

    def masked_aircraft_image(self, frame: np.ndarray,
                              mask: np.ndarray) -> np.ndarray:
        """
        Keep the aircraft pixels sharp, blur the background.
        This removes terminal buildings, vehicles, ground clutter —
        so Groq sees only the aircraft shape.
        """
        binary = (mask > 0.4).astype(np.uint8)
        m3 = np.stack([binary, binary, binary], axis=-1)

        # Blur background — keep at 70% brightness so the image isn't too dark
        bg = cv2.GaussianBlur(frame, (51, 51), 0)
        bg = (bg * 0.7).astype(np.uint8)

        result = frame * m3 + bg * (1 - m3)
        return result.astype(np.uint8)

    def door_region_image(self, frame: np.ndarray,
                          mask: np.ndarray,
                          bbox: List[int]) -> np.ndarray:
        """
        Return a crop focused on the aircraft door + adjacent terminal area
        so the LLM has the best chance of seeing a jet bridge or stairs.

        Strategy depends on how big the aircraft is in the frame:
          * If the aircraft already fills most of the frame (close-up nose
            or fuselage shot), return the FULL frame. Cropping further would
            just hide whatever sliver of the door area still exists.
          * Otherwise, expand the bbox symmetrically (left AND right) into
            the surrounding terminal area, and extend upward to catch a
            jet-bridge arm reaching down from terminal level. We pad both
            sides because the bridge can attach on either side depending on
            camera angle — biasing only right (as the old version did) lost
            the bridge whenever the camera was on the other side.
        """
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        bbox_area = bw * bh
        frame_area = max(1, h * w)
        area_frac = bbox_area / frame_area

        # Close-up: aircraft fills the frame — no useful terminal area to crop to.
        if area_frac >= 0.55:
            return frame

        pad_x = int(bw * 0.40)
        pad_top = int(bh * 0.40)
        pad_bot = int(bh * 0.10)

        door_x1 = max(0, x1 - pad_x)
        door_y1 = max(0, y1 - pad_top)
        door_x2 = min(w, x2 + pad_x)
        door_y2 = min(h, y2 + pad_bot)

        crop = frame[door_y1:door_y2, door_x1:door_x2]
        return crop if crop.size > 0 else frame

    def annotate(self, frame: np.ndarray,
                 detections: List[Dict],
                 only_best: bool = True) -> np.ndarray:
        """Draw coloured segmentation overlay on the frame.

        only_best=True (default): draw ONLY the best-ranked aircraft. This
        keeps the timeline clean and stops false positives (carts, crew)
        from being painted green even if they sneak past the area filter.
        Set only_best=False to draw every detection (useful for debugging).
        """
        out = frame.copy()
        to_draw = detections
        if only_best and detections:
            picked = self.best_detection(detections)
            to_draw = [picked] if picked is not None else []

        for d in to_draw:
            mask = (d["mask"] > 0.4).astype(np.uint8)
            color_overlay = out.copy()
            color_overlay[mask == 1] = (0, 200, 100)
            out = cv2.addWeighted(out, 0.65, color_overlay, 0.35, 0)

            x1, y1, x2, y2 = d["bbox"]
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 100), 2)
            label = f"Aircraft {d['confidence']:.0%}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            cv2.rectangle(out, (x1, y1 - th - 8), (x1 + tw + 4, y1), (0, 200, 100), -1)
            cv2.putText(out, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2)
        return out
