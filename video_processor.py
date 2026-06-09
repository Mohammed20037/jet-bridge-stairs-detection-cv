import cv2
import numpy as np
from typing import List, Dict


class VideoProcessor:
    def get_video_info(self, video_path: str) -> Dict:
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        info = {
            "total_frames": total,
            "fps":    round(fps, 2),
            "width":  int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "duration": round(total / fps, 2),
        }
        cap.release()
        return info

    def extract_frames(self, video_path: str, num_frames: int = 6) -> List[Dict]:
        """Extract evenly-spaced candidate frames from video."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        fps   = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        indices = np.linspace(0, total - 1, min(num_frames, total), dtype=int)

        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if ret:
                frames.append({
                    "frame":        frame,
                    "frame_number": int(idx),
                    "timestamp":    round(int(idx) / fps, 2),
                    "yolo_score":   0.0,
                    "aircraft_bbox": None,
                })
        cap.release()
        return frames

    def extract_best_frames(self, video_path: str,
                            num_frames: int = 6,
                            detector=None) -> List[Dict]:
        """
        Sample a large pool of frames, score each with YOLO,
        and return a DIVERSE selection of frames.

        Why diversity: simply picking the top-K highest-confidence YOLO frames
        biases toward extreme close-ups (an aircraft engine is a very confident
        "airplane" detection). Close-ups are great for body-type ID but useless
        for jet-bridge / stairs detection because the door area is out of frame.
        We split the budget so at least some frames are WIDE shots — aircraft
        visible but not filling the frame, so the terminal / bridge / stairs
        area is also captured.

        Falls back to even sampling if nothing is detected.
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        fps   = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        pool_size = min(total, max(num_frames * 5, 40))
        indices = np.linspace(0, total - 1, pool_size, dtype=int)

        candidates: List[Dict] = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if not ret:
                continue
            score = 0.0
            bbox  = None
            area_fraction = 0.0
            if detector is not None:
                dets = detector.detect(frame, conf=0.1)
                if dets:
                    best  = max(dets, key=lambda d: d["confidence"])
                    score = best["confidence"]
                    bbox  = best["bbox"]
                    area_fraction = float(best.get("area_fraction", 0.0))
            candidates.append({
                "frame":         frame,
                "frame_number":  int(idx),
                "timestamp":     round(int(idx) / fps, 2),
                "yolo_score":    score,
                "aircraft_bbox": bbox,
                "area_fraction": area_fraction,
            })
        cap.release()

        if detector is not None:
            detected = [c for c in candidates if c["yolo_score"] > 0]
            if detected:
                # Split the budget: roughly half "wide" shots, half best-confidence.
                # A wide shot is one where the aircraft is visible but does NOT
                # fill the frame — there is room for the door, the terminal,
                # and the jet bridge / stairs to be seen too.
                WIDE_AREA_MAX = 0.45  # bbox <= 45% of frame = wide enough
                wide_budget  = max(1, num_frames // 2)
                close_budget = num_frames - wide_budget

                wide_pool = sorted(
                    (c for c in detected if c["area_fraction"] <= WIDE_AREA_MAX),
                    key=lambda c: c["yolo_score"],
                    reverse=True,
                )
                close_pool = sorted(
                    detected,
                    key=lambda c: c["yolo_score"],
                    reverse=True,
                )

                chosen: List[Dict] = []
                seen: set = set()

                # Wide first — they are rarer and more important for gate context.
                for c in wide_pool[:wide_budget]:
                    chosen.append(c)
                    seen.add(c["frame_number"])

                # Fill the rest with the most confident frames not already chosen.
                for c in close_pool:
                    if len(chosen) >= num_frames:
                        break
                    if c["frame_number"] in seen:
                        continue
                    chosen.append(c)
                    seen.add(c["frame_number"])

                chosen.sort(key=lambda c: c["timestamp"])
                return chosen

        # fallback: evenly-spaced
        step = max(1, len(candidates) // num_frames)
        return candidates[::step][:num_frames]
