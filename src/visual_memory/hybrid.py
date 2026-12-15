"""Combine objects from one detector with surfaces from another.

On the six checklist clips, SAM 3's surface boxes gave fewer wrong placements than YOLOE's (see
EVALUATION.md), but SAM 3 is far slower. Running it for the surfaces alone, and keeping the faster
detector's objects, is the cheaper of the two ways to use it.
"""
from visual_memory.pipeline_config import SURFACES

DEFAULT_SURFACE_PROMPTS = tuple(sorted(SURFACES - {"floor"}))


def is_surface(detection):
    return detection["label"].casefold() in SURFACES


def merge_surface_detections(object_detections, surface_detections):
    """Objects from the first list, surfaces from the second, ordered by frame like a normal run."""
    merged = [d for d in object_detections if not is_surface(d)]
    merged += [d for d in surface_detections if is_surface(d)]
    return sorted(merged, key=lambda d: (d["source_frame_index"], d["label"], -d["confidence"]))
