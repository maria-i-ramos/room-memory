"""Score the surface detector on its own, with no objects involved.

The placement evaluation only exercises a surface when a verified object happens to sit on it, so
it has a few dozen data points. This script instead compares the detected desk / bed / dresser / rug
regions against regions you outline by hand on a handful of frames, which gives hundreds of
checks per run and shows exactly which surface is missed, mis-sized or mistaken for another.

Ground truth lives in data/surface_labels/<clip>.json, written by scripts/surface_labeler.html:

  {"clip": "IMG_2133", "frames": {"frame_000012.jpg": {"width": 1080, "height": 1920,
     "regions": [{"surface": "desk", "polygon": [[x, y], ...]}]}}}

A labelled frame is treated as complete: a surface you did not outline is taken to be not visible.
Do not pre-fill the outlines from the detector. That anchors the labels to the detector's mistakes
and inflates every number below.

Examples:
  python scripts/evaluate_surfaces.py --suggest 8 data/outputs/movement-yoloe-simple/IMG_2133
  python scripts/evaluate_surfaces.py
  python scripts/evaluate_surfaces.py --method mine=data/outputs/my-run --details
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))
from evaluate_placements import METHODS, wilson  # noqa: E402
from visual_memory.pipeline_config import MIN_DETECTION_CONFIDENCE, SURFACES  # noqa: E402
from visual_memory.search import load_detections  # noqa: E402

LABELS = PROJECT / "data/surface_labels"
FOUND_IOU = 0.5     # a region counts as found when a detection of its own label overlaps this much
CONFUSED_IOU = 0.3  # below this no detection is considered to describe the region at all


def raster(shape, region):
    """Boolean mask for a polygon (list of points) or a box [x1, y1, x2, y2]."""
    mask = np.zeros(shape, np.uint8)
    if region and isinstance(region[0], (int, float)):
        x1, y1, x2, y2 = (round(v) for v in region)
        cv2.rectangle(mask, (x1, y1), (x2, y2), 1, -1)
    else:
        cv2.fillPoly(mask, [np.round(np.asarray(region, dtype=np.float32)).astype(np.int32)], 1)
    return mask.astype(bool)


def iou(a, b):
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def load_labels(folder=LABELS):
    """{clip: {frame filename: {"width", "height", "regions": [...]}}}"""
    out = {}
    for path in sorted(Path(folder).glob("*.json")):
        data = json.loads(path.read_text())
        out[data.get("clip", path.stem)] = data["frames"]
    return out


def frame_detections(detections, filename, min_confidence):
    index = int(Path(filename).stem.split("_")[-1])
    return [d for d in detections
            if d["source_frame_index"] == index and d["label"].casefold() in SURFACES
            and d["confidence"] >= min_confidence]


def detection_mask(shape, detection):
    return raster(shape, detection.get("polygon") or detection["xyxy"])


def score(method_root, labels, min_confidence=MIN_DETECTION_CONFIDENCE):
    """One record per labelled region, plus the false detections nobody outlined."""
    regions, false_detections = [], []
    for clip, frames in labels.items():
        folder = Path(method_root) / clip
        if not (folder / "detections.json").is_file():
            continue
        detections = load_detections(folder)
        for filename, frame in frames.items():
            shape = (frame["height"], frame["width"])
            found = [(d["label"].casefold(), detection_mask(shape, d), d) for d in
                     frame_detections(detections, filename, min_confidence)]
            truths = [(r["surface"].casefold(), raster(shape, r["polygon"])) for r in frame["regions"]]
            for surface, truth in truths:
                same = max((iou(truth, m) for label, m, _ in found if label == surface), default=0.0)
                best_label, best = max(((label, iou(truth, m)) for label, m, _ in found),
                                       key=lambda pair: pair[1], default=(None, 0.0))
                mistaken = best_label if best >= CONFUSED_IOU and best_label != surface and best > same else None
                regions.append({"clip": clip, "frame": filename, "surface": surface, "iou": same,
                                "found": same >= FOUND_IOU, "mistaken_for": mistaken})
            for label, mask, detection in found:
                if not any(s == label and iou(t, mask) >= CONFUSED_IOU for s, t in truths):
                    false_detections.append({"clip": clip, "frame": filename, "surface": label,
                                             "confidence": round(detection["confidence"], 2)})
    return {"regions": regions, "false_detections": false_detections}


def summarize(result):
    by_surface = {}
    for surface in sorted(SURFACES):
        rows = [r for r in result["regions"] if r["surface"] == surface]
        if not rows:
            continue
        found = sum(r["found"] for r in rows)
        confused = {}
        for r in rows:
            if not r["found"] and r["mistaken_for"]:
                confused[r["mistaken_for"]] = confused.get(r["mistaken_for"], 0) + 1
        by_surface[surface] = {
            "regions": len(rows), "found": found, "recall_ci": wilson(found, len(rows)),
            "mean_iou": float(np.mean([r["iou"] for r in rows])),
            "mistaken_for": confused,
            "missed_entirely": sum(not r["found"] and not r["mistaken_for"] for r in rows),
            "false_detections": sum(f["surface"] == surface for f in result["false_detections"]),
        }
    return by_surface


def table(results):
    lines = []
    for name, result in results.items():
        summary = summarize(result)
        lines += [f"**{name}**", "",
                  "| Surface | Outlined | Found (IoU ≥ 0.5, 95% CI) | Mean IoU | Mistaken for another surface | Missed | False detections |",
                  "|---|---:|---|---:|---|---:|---:|"]
        for surface, s in summary.items():
            low, high = s["recall_ci"]
            mistaken = ", ".join(f"{label} ×{n}" for label, n in s["mistaken_for"].items()) or "-"
            lines.append(f"| {surface} | {s['regions']} | {s['found']} ({s['found'] / s['regions']:.0%}, {low:.0%}–{high:.0%}) | "
                         f"{s['mean_iou']:.2f} | {mistaken} | {s['missed_entirely']} | {s['false_detections']} |")
        lines.append("")
    return "\n".join(lines)


def suggest(folder, count):
    """Evenly spaced frames to outline, so the sample covers the whole recording."""
    frames = sorted(path.name for path in (Path(folder) / "frames").glob("frame_*.jpg"))
    if not frames:
        raise SystemExit(f"No frames in {folder}/frames")
    count = min(count, len(frames))
    return [frames[round(i * (len(frames) - 1) / max(count - 1, 1))] for i in range(count)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", type=Path, default=LABELS, help="Folder of <clip>.json outlines (default data/surface_labels)")
    parser.add_argument("--method", action="append", metavar="NAME=RUN_FOLDER",
                        help="A run folder holding one subfolder per labelled clip (repeatable). Default: the saved YOLOE and SAM3 runs.")
    parser.add_argument("--min-confidence", type=float, default=MIN_DETECTION_CONFIDENCE)
    parser.add_argument("--details", action="store_true", help="List every outlined region that was not found")
    parser.add_argument("--json", type=Path, help="Write the per-region records to this file")
    parser.add_argument("--suggest", type=int, metavar="N", help="Print N evenly spaced frames of a run folder to outline, then exit")
    parser.add_argument("folder", nargs="?", help="With --suggest: one clip's run folder")
    args = parser.parse_args()

    if args.suggest:
        if not args.folder:
            parser.error("--suggest needs a clip's run folder, e.g. data/outputs/movement-yoloe-simple/IMG_2133")
        print("\n".join(suggest(args.folder, args.suggest)))
        return

    labels = load_labels(args.labels)
    if not labels:
        raise SystemExit(f"No outlines in {args.labels}. Open scripts/surface_labeler.html, outline surfaces on a few "
                         "frames per clip, and save the JSON there. See EVALUATION.md.")
    methods = {name: PROJECT / folder for name, (folder, _) in METHODS.items()}
    if args.method:
        methods = {spec.partition("=")[0]: Path(spec.partition("=")[2]).resolve() for spec in args.method}
    results = {}
    for name, root in methods.items():
        if not root.is_dir():
            print(f"skipping {name}: {root} not found", file=sys.stderr)
            continue
        result = score(root, labels, args.min_confidence)
        if result["regions"]:
            results[name] = result
    count = sum(len(frames) for frames in labels.values())
    print(f"Outlined frames: {count} across {len(labels)} clip(s). A labelled frame is treated as complete.\n")
    print(table(results))
    if args.details:
        for name, result in results.items():
            print(f"\n{name}: regions not found")
            for r in result["regions"]:
                if not r["found"]:
                    other = f", looked like {r['mistaken_for']}" if r["mistaken_for"] else ""
                    print(f"  {r['clip']} {r['frame']} {r['surface']:<8} IoU {r['iou']:.2f}{other}")
    if args.json:
        args.json.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
