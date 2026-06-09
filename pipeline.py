"""
Frame-analysis pipeline.

Wraps per-frame segmentation + LLM call into a single function that is
safe to run from a thread pool (Groq calls are network-bound, so a
ThreadPoolExecutor gives near-linear speed-up up to the API rate limit).
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Dict, List, Optional

import config
from logging_setup import get_logger

log = get_logger(__name__)


def analyse_one_frame(frame_data: Dict, segmentor, analyzer) -> Dict:
    """Run segmentation and Groq analysis for a single frame.

    Pure function — no shared state mutated. Safe under threads.
    Returns the analyzer result dict plus `timestamp`, `yolo_count`,
    and the annotated/derived images needed by the UI.
    """
    frame = frame_data["frame"]
    ts = frame_data["timestamp"]
    bbox = frame_data.get("aircraft_bbox")

    # segment() already applies confidence + size filtering using config defaults.
    seg_dets = segmentor.segment(frame)
    best_seg = segmentor.best_detection(seg_dets)

    masked_aircraft = None
    door_region = None
    if best_seg is not None:
        masked_aircraft = segmentor.masked_aircraft_image(frame, best_seg["mask"])
        door_region = segmentor.door_region_image(frame, best_seg["mask"], best_seg["bbox"])
        bbox = best_seg["bbox"]

    annotated = segmentor.annotate(frame, seg_dets)

    result = analyzer.analyze_frame(
        frame,
        aircraft_bbox=bbox,
        masked_aircraft=masked_aircraft,
        door_region=door_region,
    )
    result["timestamp"] = ts
    result["yolo_count"] = len(seg_dets)

    return {
        "result": result,
        "annotated": annotated,
        "timestamp": ts,
        "seg_dets": seg_dets,
    }


def analyse_frames_parallel(
    frames_data: List[Dict],
    segmentor,
    analyzer,
    max_workers: Optional[int] = None,
    on_progress: Optional[Callable[[int, int], None]] = None,
) -> List[Dict]:
    """Analyse a list of frames in parallel.

    Args:
        frames_data: list of dicts from VideoProcessor.extract_best_frames.
        segmentor:   shared AircraftSegmentor (its underlying YOLO model
                     is thread-safe for inference).
        analyzer:    shared GroqAnalyzer.
        max_workers: thread count (defaults to config.MAX_PARALLEL_FRAMES).
        on_progress: optional callback (done_count, total) for UI updates.

    Returns:
        List of per-frame dicts, ordered by input timestamp.
    """
    if not frames_data:
        return []

    workers = max_workers or config.MAX_PARALLEL_FRAMES
    workers = max(1, min(workers, len(frames_data)))

    log.info("Analysing %d frames with %d parallel workers", len(frames_data), workers)

    results: List[Optional[Dict]] = [None] * len(frames_data)
    done = 0

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {
            ex.submit(analyse_one_frame, fd, segmentor, analyzer): idx
            for idx, fd in enumerate(frames_data)
        }
        for fut in as_completed(futures):
            idx = futures[fut]
            try:
                results[idx] = fut.result()
            except Exception as exc:
                log.exception("Frame %d analysis crashed: %s", idx, exc)
                # Build a safe placeholder so the pipeline never returns None
                results[idx] = {
                    "result": analyzer._fallback(f"Frame crashed: {exc}"),
                    "annotated": frames_data[idx]["frame"],
                    "timestamp": frames_data[idx]["timestamp"],
                    "seg_dets": [],
                }
            done += 1
            if on_progress is not None:
                try:
                    on_progress(done, len(frames_data))
                except Exception:
                    pass

    # results is always fully populated here (we wrote a placeholder on crash).
    # mypy/static-tools: the cast below is correct by construction.
    return [r for r in results if r is not None]
