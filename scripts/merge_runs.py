"""Merge two saved runs without detecting anything again: objects from one, surfaces from the other.

Both folders must hold one sub-folder per clip (IMG_2133 ...) sampled at the same frame rate. Frames,
video info and the summary come from the objects run; only detections.json is combined.

Example (YOLOE objects with SAM 3 surfaces, then score it):
  python scripts/merge_runs.py data/outputs/movement-yoloe-simple data/outputs/movement-sam3 \\
      data/outputs/movement-hybrid
  python scripts/evaluate_placements.py --subset all
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from visual_memory.hybrid import merge_surface_detections  # noqa: E402


def merge_runs(objects_root, surfaces_root, out_root):
    objects_root, surfaces_root, out_root = map(Path, (objects_root, surfaces_root, out_root))
    merged = []
    for clip in sorted(p for p in objects_root.iterdir() if (p / "detections.json").is_file()):
        other = surfaces_root / clip.name
        if not (other / "detections.json").is_file():
            print(f"skipping {clip.name}: no surface run for it in {surfaces_root}", file=sys.stderr)
            continue
        frames = lambda folder: [f["source_frame_index"] for f in json.loads((folder / "frames.json").read_text())]
        if (clip / "frames.json").is_file() and (other / "frames.json").is_file() and frames(clip) != frames(other):
            print(f"skipping {clip.name}: the two runs sampled different frames", file=sys.stderr)
            continue
        target = out_root / clip.name
        target.mkdir(parents=True, exist_ok=True)
        for name in ("frames.json", "video_info.json"):
            if (clip / name).is_file():
                shutil.copy2(clip / name, target / name)
        if (clip / "frames").is_dir() and not (target / "frames").exists():
            shutil.copytree(clip / "frames", target / "frames")
        detections = merge_surface_detections(json.loads((clip / "detections.json").read_text()),
                                              json.loads((other / "detections.json").read_text()))
        (target / "detections.json").write_text(json.dumps(detections, indent=2))
        (target / "summary.json").write_text(json.dumps({
            "merged": True, "objects_from": str(clip), "surfaces_from": str(other),
            "detections": len(detections), "labels_seen": sorted({d["label"] for d in detections}),
        }, indent=2))
        merged.append(clip.name)
    return merged


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("objects_run", type=Path, help="Run folder whose object detections are kept")
    parser.add_argument("surfaces_run", type=Path, help="Run folder whose surface detections are kept")
    parser.add_argument("out", type=Path, help="Where to write the merged run")
    args = parser.parse_args()
    merged = merge_runs(args.objects_run, args.surfaces_run, args.out)
    if not merged:
        raise SystemExit("Nothing merged: check that both folders hold the same clip names.")
    print(f"Merged {len(merged)} clip(s) into {args.out}")


if __name__ == "__main__":
    main()
