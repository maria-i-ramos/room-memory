"""Shared detection defaults for the CLI and upload worker."""

DEFAULT_YOLOE_MODEL = "yoloe-11l-seg.pt"
ITEM_PROMPTS = {
    "eyeglasses": "glasses", "water bottle": "water bottle", "remote control": "remote",
    "compact camera": "camera", "card holder": "card holder", "keys": "keys",
    "medicine bottle": "pill bottle",
}
SURFACES = {"desk", "bed", "dresser", "rug", "floor"}
CONFIRMABLE_SURFACES = SURFACES
# The floor lies under the rug and the bed, so a floor box that also covers an object on either one
# is not a competing answer. Against a desk or a dresser it is: both stay, and the placement abstains.
FLOOR_YIELDS_TO = {"bed", "rug"}
# Two surface labels on nearly the same box are one region named twice (SAM 3 boxes a drawered
# vanity as both "desk" and "dresser"). Chosen after seeing the third-room clips IMG_2652-2654.
SAME_REGION_IOU = 0.9

# Decision thresholds. These were chosen while looking at IMG_2133-2138 and IMG_2367-2370,
# so the numbers reported on those clips are not held-out results. Change one only with a
# written reason in EVALUATION.md, then re-score on clips recorded after the change.
MIN_DETECTION_CONFIDENCE = 0.25         # detections below this are ignored everywhere
SURFACE_REFERENCE_MIN_CONFIDENCE = 0.5  # object confidence needed to trust a colour-reference surface check
MIN_SUPPORTING_FRAMES = 2               # frames that must agree before a surface is "estimated"
SURFACE_OVERLAP = 0.8                   # share of an object's box a surface box must cover
MASK_SUPPORT_COVERAGE = 0.6             # share of support points inside a surface mask
REID_REVIEW_THRESHOLD = 0.75            # CLIP similarity needed to offer a candidate for review
REID_AUTO_MATCH_THRESHOLD = 0.88        # similarity for an automatic match with one enrolled item
REID_RUNNER_UP_MARGIN = 0.08            # lead over the next-best enrolled item for an automatic match
REID_MIN_MATCHING_FRAMES = 2            # distinct frames that must match before a clip is "matched"
# Crop quality (object_reid.crop_quality). The three shape constants are fixed a-priori heuristics,
# not tuned. MIN_CROP_QUALITY = 0 keeps every crop; raise it only if scripts/evaluate_reid.py shows a gain.
CROP_SHARPNESS_HALF = 50                # Laplacian variance at which a crop counts as half sharp
CROP_FULL_SIZE_PIXELS = 80              # sqrt(box area) from which size no longer lowers quality
CROP_BORDER_PENALTY = 0.5               # multiplier when the box touches the frame edge (object cut off)
MIN_CROP_QUALITY = 0.0                  # crops scoring below this are not matched (0 = off)
# Not validated on any held-out recording; both only affect hints in the web app, never an answer.
ABSENCE_MIN_SURFACE_FRAMES = 3          # frames showing a surface before its absence of an item is worth mentioning
MAX_ALTERNATE_FRAMES = 3                # extra frames kept per sighting, at least ALTERNATE_MIN_GAP_SECONDS apart
ALTERNATE_MIN_GAP_SECONDS = 1.0


def room_prompts(include_bottle_candidates=False):
    prompts = [*ITEM_PROMPTS.values(), *sorted(SURFACES)]
    if include_bottle_candidates:
        prompts.append("bottle")
    return prompts
