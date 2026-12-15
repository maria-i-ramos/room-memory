"""Estimate placement for a single distinctive object across ordered recordings."""
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from visual_memory.pipeline_config import (
    FLOOR_YIELDS_TO, MASK_SUPPORT_COVERAGE, MIN_DETECTION_CONFIDENCE, SAME_REGION_IOU, MIN_SUPPORTING_FRAMES,
    SURFACE_OVERLAP, SURFACE_REFERENCE_MIN_CONFIDENCE,
)
from visual_memory.search import load_detections
from visual_memory.surface_references import REFERENCE_SURFACES, support_points


def covers_object(surface, obj):
    """Require most of the object's image area to overlap a larger surface box."""
    x1, y1, x2, y2 = obj["xyxy"]
    a, b, c, d = surface["xyxy"]
    area = (x2 - x1) * (y2 - y1)
    overlap = max(0, min(c, x2) - max(a, x1)) * max(0, min(d, y2) - max(b, y1))
    return area > 0 and (c - a) * (d - b) > area and overlap >= SURFACE_OVERLAP * area


def box_iou(first, second):
    a, b, c, d = first
    e, f, g, h = second
    inside = max(0, min(c, g) - max(a, e)) * max(0, min(d, h) - max(b, f))
    union = (c - a) * (d - b) + (g - e) * (h - f) - inside
    return inside / union if union > 0 else 0.0


def one_label_per_region(covering):
    """When two differently labelled surfaces share almost the same box, keep the more confident one.

    Equal confidence keeps both, so the placement still reports the overlap rather than guessing.
    """
    kept = []
    for item in sorted(covering, key=lambda d: -d["confidence"]):
        if not any(other["label"].casefold() != item["label"].casefold()
                   and other["confidence"] > item["confidence"]
                   and box_iou(other["xyxy"], item["xyxy"]) >= SAME_REGION_IOU for other in kept):
            kept.append(item)
    return kept


def supporting_surfaces(items, obj, surfaces, use_masks):
    covering = _covering_items(items, obj, surfaces, use_masks)
    # Give the bed or rug priority before a higher-confidence floor can suppress it.
    if any(item["label"].casefold() in FLOOR_YIELDS_TO for item in covering):
        covering = [item for item in covering if item["label"].casefold() != "floor"]
    return {item["label"].casefold() for item in one_label_per_region(covering)}


def _covering_items(items, obj, surfaces, use_masks):
    candidates = [item for item in items if item["label"].casefold() in surfaces]
    if not use_masks or (not obj.get("polygon") and not any(item.get("polygon") for item in candidates)):
        # Keep older saved runs usable.
        return [item for item in candidates if covers_object(item, obj)]

    x1, y1, x2, y2 = obj["xyxy"]
    width, height = x2 - x1, y2 - y1
    if width <= 0 or height <= 0:
        return []
    # The surface mask may have a hole where the object occludes it. Sample
    # nearby pixels below and beside the object instead of inside its box.
    points = support_points(obj["xyxy"])
    matches = []
    for item in candidates:
        if not item.get("polygon"):
            continue
        contour = np.asarray(item["polygon"], dtype=np.float32)
        if cv2.contourArea(contour) <= width * height:
            continue
        covered = sum(cv2.pointPolygonTest(contour, point, False) >= 0 for point in points)
        if covered / len(points) >= MASK_SUPPORT_COVERAGE:
            matches.append(item)
    return matches


def placement(folder, query, surfaces):
    return estimate_placement(load_detections(folder), folder, query, surfaces)


def estimate_placement(detections, folder, query, surfaces, min_confidence=MIN_DETECTION_CONFIDENCE, *, use_masks=False, surface_references=None):
    frames = defaultdict(list)
    for item in detections:
        if item["confidence"] >= min_confidence:
            frames[item["source_frame_index"]].append(item)

    votes = defaultdict(list)
    ambiguous_support = {}
    strongest_vote = defaultdict(float)
    seen = False
    ambiguous = False
    # Why a clip ends up uncertain: kept so the evaluation and the app can say so.
    no_surface = 0          # frames where no surface box/mask covered the object
    overlapping = set()     # surface sets that claimed the same object at once
    undecided = 0           # colour check could not choose between bed and rug
    object_frames = 0       # frames where the object itself was detected
    for index, items in sorted(frames.items()):
        objects = [item for item in items if item["label"].casefold() == query.casefold()]
        if not objects:
            continue
        seen = True
        object_frames += 1
        multiple = len(objects) > 1
        ambiguous |= multiple
        frame = Path(folder) / "frames" / f"frame_{index:06d}.jpg"
        for obj in objects:
            matches = supporting_surfaces(items, obj, surfaces, use_masks)
            covered = bool(matches)
            if surface_references and matches and matches <= REFERENCE_SURFACES:
                # The surrounding color cannot validate the object's identity.
                if obj["confidence"] < max(SURFACE_REFERENCE_MIN_CONFIDENCE, min_confidence):
                    undecided += 1
                    continue
                label = surface_references.classify(frame, obj["xyxy"])
                matches = {label} if label in surfaces else set()
                undecided += not matches
            elif not covered:
                no_surface += 1
            if len(matches) > 1:
                overlapping.add(tuple(sorted(matches)))
            if len(matches) != 1:
                continue
            surface = matches.pop()
            if multiple:
                ambiguous_support[surface] = max(ambiguous_support.get(surface, 0), obj["confidence"])
                continue
            strongest_vote[surface] = max(strongest_vote[surface], obj["confidence"])
            votes[surface].append({
                "frame": str(frame),
                "seconds": obj["timestamp_seconds"], "object_box": obj["xyxy"],
                "source_frame_index": index,
            })
    if "floor" in votes and len(votes) > 1:
        # Floor is the weakest evidence: a lone frame where only the floor box covered the object
        # must not veto a surface that other frames chose. It counts only when nothing else voted.
        del votes["floor"]
    stronger_conflict = False
    if len(votes) == 1:
        surface, evidence = next(iter(votes.items()))
        stronger_conflict = any(other != surface and confidence > strongest_vote[surface]
                                for other, confidence in ambiguous_support.items())
        if len(evidence) >= MIN_SUPPORTING_FRAMES and not stronger_conflict:
            return {"status": "estimated", "location": surface, "evidence": evidence[-1],
                    "supporting_frames": len(evidence)}
    if ambiguous:
        return {"status": "multiple matching objects", "reason_code": "several_objects",
                "reason": "more than one object matched the name in a frame"}
    if not seen:
        return {"status": "object unseen", "reason_code": "object_not_detected",
                "reason": "the object was never detected in this recording"}
    code, reason = uncertainty_reason(votes, stronger_conflict, overlapping, undecided, no_surface, object_frames)
    return {"status": "location uncertain", "reason_code": code, "reason": reason,
            "surface_votes": {name: len(evidence) for name, evidence in votes.items()}}


def uncertainty_reason(votes, stronger_conflict, overlapping, undecided, no_surface, object_frames):
    """Name the main reason a detected object could not be placed.

    Codes, first one that applies wins:
      frames_disagree      frames named different surfaces
      seen_too_briefly     the object itself was detected in too few frames (a detection problem)
      outranked            a more confident detection of another object elsewhere won
      surface_lost         the object was seen often enough, but one surface was found in too few frames
      overlapping_surfaces several surfaces covered the object at once
      colour_undecided     the bed/rug colour check could not choose
      no_surface           no detected surface sat under the object
    """
    counts = {name: len(evidence) for name, evidence in votes.items()}
    if len(counts) > 1:
        detail = " vs ".join(f"{name} ({n})" for name, n in sorted(counts.items(), key=lambda kv: -kv[1]))
        return "frames_disagree", f"frames disagree on the surface: {detail}"
    if object_frames < MIN_SUPPORTING_FRAMES:
        return "seen_too_briefly", f"the object was detected in only {object_frames} frame{'s' * (object_frames != 1)}"
    if counts and stronger_conflict:
        return "outranked", "a more confident detection of another object elsewhere outranked it"
    if counts:
        (name, n), = counts.items()
        return "surface_lost", (f"seen in {object_frames} frames but only {n} had {name} under it "
                                f"(needs {MIN_SUPPORTING_FRAMES})")
    if overlapping:
        names = " / ".join(" + ".join(group) for group in sorted(overlapping))
        return "overlapping_surfaces", f"several surfaces cover it at once ({names})"
    if undecided:
        return "colour_undecided", "the colour check could not choose between the bed and the rug"
    return "no_surface", f"seen in {object_frames} frames but no detected surface sits under it"


def movement_history(folders, query, surfaces):
    surfaces = {name.casefold() for name in surfaces}
    if query.casefold() in surfaces:
        raise ValueError("Choose different prompts for the object and its supporting surfaces.")
    history, moves = [], []
    previous = None
    for folder in folders:
        sighting = {"run": str(folder), **placement(folder, query, surfaces)}
        history.append(sighting)
        if sighting["status"] != "estimated":
            continue
        if previous and previous["location"] != sighting["location"]:
            moves.append({"from": previous["location"], "to": sighting["location"],
                          "before": previous["evidence"], "after": sighting["evidence"]})
        previous = sighting
    return {"object": query, "sightings": history, "possible_moves": moves}
