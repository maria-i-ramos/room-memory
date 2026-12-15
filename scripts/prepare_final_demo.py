"""Prepare a fresh bottle-demo database and record the unaided search results."""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from visual_memory.object_reid import ClipEncoder, DinoEncoder, IdentityMatcher
from visual_memory.room_index import (
    add_reference_photo, confirm_surface, find_sightings, index_run, initialize,
    remember_item, resolve_belonging,
)


CATEGORY = "water bottle"
NAME = "Original bottle"
CHECKLIST = PROJECT / "data/checklists/cross_room_recordings.json"
# Capture times from the original MOV metadata. The enrollment clip is held out
# from the four evaluation clips.
CAPTURE_TIMES = {
    "IMG_2137": "2026-11-10T12:54:20-05:00",
    "IMG_2367": "2026-11-17T16:16:32-05:00",
    "IMG_2368": "2026-11-17T16:17:08-05:00",
    "IMG_2369": "2026-11-17T16:17:44-05:00",
    "IMG_2370": "2026-11-17T16:23:08-05:00",
}


def capture_time(run):
    return datetime.fromisoformat(CAPTURE_TIMES[run.name]).timestamp()


def search_snapshot(root, item):
    latest, located = find_sightings(root, item)
    keys = ("id", "name", "room", "seconds", "location", "status",
            "identity_status", "crop", "image")
    return {
        label: {key: row[key] for key in keys} if row else None
        for label, row in (("latest", latest), ("located", located))
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="New demo directory")
    parser.add_argument("--runs", type=Path, default=PROJECT / "data/outputs/cross-room-yoloe")
    parser.add_argument("--enrollment-run", type=Path,
                        default=PROJECT / "data/outputs/movement-current-yoloe/IMG_2137")
    parser.add_argument("--standing-photo", type=Path, default=PROJECT /
                        "data/room-app/reid-references-multiview/water-bottle/reference.jpg")
    parser.add_argument("--reid-weights", type=Path,
                        default=PROJECT / "weights/clip/ViT-B-32.pt")
    parser.add_argument("--reid-encoder", choices=["clip", "dino"], default="clip",
                        help="Appearance encoder for named items in the replay")
    args = parser.parse_args()
    recordings = json.loads(CHECKLIST.read_text())
    runs = [args.runs / Path(record["file"]).stem for record in recordings]
    for run in [args.enrollment_run, *runs]:
        if not (run / "detections.json").is_file() or not (run / "frames").is_dir():
            parser.error(f"Missing detections or sampled frames in {run}")
    if not args.standing_photo.is_file():
        parser.error(f"Missing {args.standing_photo}")
    if args.reid_encoder == "clip" and not args.reid_weights.is_file():
        parser.error(f"Missing {args.reid_weights}")
    if args.enrollment_run.name != "IMG_2137":
        parser.error("Use the verified IMG_2137 run for enrollment.")

    root = args.data_dir.resolve()
    try:
        root.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"Choose a new demo directory. {root} already exists.")
    initialize(root)
    seed = args.enrollment_run
    index_run(root, seed, room="Original room", recorded_at=capture_time(seed))
    category_sighting, _ = find_sightings(root, CATEGORY)
    if category_sighting is None or category_sighting["seconds"] != 0:
        parser.error("Expected the reviewed water-bottle frame at 0s in IMG_2137.")
    remember_item(root, category_sighting["id"], NAME)
    belonging = resolve_belonging(root, NAME)["key"]
    seed_sighting, _ = find_sightings(root, belonging)
    confirm_surface(root, seed_sighting["id"], "bed")
    with Image.open(args.standing_photo) as photo:
        add_reference_photo(root, NAME, photo.convert("RGB"))
    encoder = (DinoEncoder() if args.reid_encoder == "dino"
               else ClipEncoder(args.reid_weights.resolve()))
    matcher = IdentityMatcher(encoder)

    comparison = []
    for record, run in zip(recordings, runs):
        index_run(root, run, room=record["room"], recorded_at=capture_time(run),
                  identity_matcher=matcher)
        comparison.append({
            "recording": record,
            "category": search_snapshot(root, CATEGORY),
            "named_item": search_snapshot(root, belonging),
        })
    report = root / "comparison.json"
    report.write_text(json.dumps(comparison, indent=2) + "\n")
    print(f"Prepared demo at {root}")
    print(f"Saved the per-clip search results to {report}")


if __name__ == "__main__":
    main()
