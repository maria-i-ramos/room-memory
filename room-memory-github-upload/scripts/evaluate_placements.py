"""Score saved detection runs against the placement checklists, one unit for every method.

Unit: one verified (clip, object, surface) placement from data/checklists/IMG_*_objects.json.
For each placement the run's own search returns one of three outcomes:

  correct    it named the verified surface
  wrong      it named a different surface
  abstained  it did not name a surface (object unseen, location uncertain, or ambiguous)

Reporting "wrong" separately matters for this app: a wrong "on the desk" sends the user to the
wrong place, while an abstention only costs them a look at the evidence.

Examples:
  python scripts/evaluate_placements.py
  python scripts/evaluate_placements.py --subset all --json results.json
  python scripts/evaluate_placements.py --method mine=data/outputs/my-run --aliases "keys=key"
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from visual_memory.last_seen import summarize_clip
from visual_memory.pipeline_config import SURFACES
from visual_memory.search import load_detections

CHECKLISTS = PROJECT / "data/checklists"
REVIEW_TABLE = CHECKLISTS / "movement_review.md"

# Checklist surface wording -> detector surface prompt.
TRUTH_SURFACE = {"white dresser": "dresser", "floor (white rug)": "rug", "carpeted floor": "floor"}

# Prompts differ between saved runs, so each method maps checklist names to its own labels.
SIMPLE_PROMPTS = {
    "eyeglasses": "glasses", "water bottle": "bottle", "remote control": "remote",
    "compact camera": "camera", "card holder": "wallet", "keys": "key", "medicine bottle": "pill bottle",
}
METHODS = {
    "yoloe-original-prompts": ("data/outputs/movement-yoloe", {}),
    "yoloe-simple-prompts": ("data/outputs/movement-yoloe-simple", SIMPLE_PROMPTS),
    "sam3": ("data/outputs/movement-sam3", {}),
    # Saved with segmentation polygons, so --masks can test mask-based surface support.
    "yoloe-simple-prompts (mask run)": ("data/outputs/movement-yoloe-masks", SIMPLE_PROMPTS),
}
TABLE_NAMES = {"patterned eyeglasses": "eyeglasses", "keys on patterned lanyard": "keys"}


def wilson(successes, total, z=1.96):
    """95% Wilson score interval. Wide on purpose: these samples are small."""
    if total == 0:
        return (0.0, 0.0)
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def load_truth(subset, checklist_glob="IMG_213*_objects.json"):
    """Verified placements, optionally limited to the 29 listed in movement_review.md.

    Returns (rows, skipped). Placements on surfaces the detector has no prompt for (for example
    "carpeted floor") are skipped, because no setting could ever name them.
    """
    rows, skipped = [], 0
    for path in sorted(CHECKLISTS.glob(checklist_glob)):
        data = json.loads(path.read_text())
        for item in data["objects"]:
            if item.get("present") is True and item.get("surface"):
                surface = TRUTH_SURFACE.get(item["surface"], item["surface"])
                if surface not in SURFACES:
                    skipped += 1
                    continue
                rows.append({"clip": Path(data["video"]).stem, "object": item["object"], "surface": surface})
    if subset == "all":
        return rows, skipped
    listed = set()
    for line in REVIEW_TABLE.read_text().splitlines():
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) >= 5 and cells[1].startswith("IMG_"):
            name = cells[0].casefold()
            listed.add((Path(cells[1]).stem, TABLE_NAMES.get(name, name)))
    return [row for row in rows if (row["clip"], row["object"]) in listed], skipped


def supporting_frames(detections, folder, label, use_masks):
    from visual_memory.movement import estimate_placement
    return estimate_placement(detections, folder, label, SURFACES, use_masks=use_masks).get("supporting_frames", 0)


def score(method_root, aliases, truth, use_masks=False):
    outcomes = []
    for row in truth:
        folder = method_root / row["clip"]
        label = aliases.get(row["object"], row["object"])
        detections = load_detections(folder)
        result = summarize_clip(detections, folder, label, SURFACES, use_masks=use_masks)
        if result is None:
            outcome, why = "abstained", "no detection"
        elif result["status"] != "estimated":
            outcome, why = "abstained", result["status"]
        elif result["location"] == row["surface"]:
            outcome, why = "correct", ""
        else:
            outcome, why = "wrong", f"said {result['location']}"
        if result is not None and result["status"] == "estimated":
            why = f"{why} ({supporting_frames(detections, folder, label, use_masks)} frames)".strip()
        outcomes.append({**row, "outcome": outcome, "detail": why})
    return outcomes


def summarize(outcomes):
    n = len(outcomes)
    correct = sum(o["outcome"] == "correct" for o in outcomes)
    wrong = sum(o["outcome"] == "wrong" for o in outcomes)
    answered = correct + wrong
    return {
        "placements": n, "correct": correct, "wrong": wrong, "abstained": n - answered,
        "accuracy": correct / n if n else 0.0, "accuracy_ci": wilson(correct, n),
        "answered_precision": correct / answered if answered else None,
        "precision_ci": wilson(correct, answered) if answered else None,
        "coverage": answered / n if n else 0.0,
    }


def pct(value):
    return "n/a" if value is None else f"{value:.0%}"


def table(results):
    lines = ["| Method | Placements | Correct | Wrong | Abstained | Accuracy (95% CI) | Precision when it answers (95% CI) |",
             "|---|---:|---:|---:|---:|---|---|"]
    for name, outcomes in results.items():
        s = summarize(outcomes)
        a, p = s["accuracy_ci"], s["precision_ci"]
        precision = "n/a" if p is None else f"{pct(s['answered_precision'])} ({p[0]:.0%}–{p[1]:.0%}) of {s['correct'] + s['wrong']}"
        lines.append(f"| {name} | {s['placements']} | {s['correct']} | {s['wrong']} | {s['abstained']} | "
                     f"{pct(s['accuracy'])} ({a[0]:.0%}–{a[1]:.0%}) | {precision} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--subset", choices=["review29", "all"], default="review29",
                        help="review29: the 29 placements in movement_review.md (the README figure). all: every verified checklist placement.")
    parser.add_argument("--checklist-glob", default="IMG_213*_objects.json",
                        help="Checklists in data/checklists to score against (use with --subset all and --method for new clips)")
    parser.add_argument("--method", action="append", metavar="NAME=RUN_FOLDER",
                        help="Add a run folder holding IMG_2133..IMG_2138 (repeatable). Default: the saved YOLOE and SAM3 runs.")
    parser.add_argument("--aliases", default="", help="Checklist name to detector label for --method runs, e.g. 'keys=key,card holder=wallet'")
    parser.add_argument("--masks", action="store_true", help="Also score each method with mask-based surface support")
    parser.add_argument("--details", action="store_true", help="List every placement and its outcome")
    parser.add_argument("--json", type=Path, help="Write all outcomes to this file")
    args = parser.parse_args()

    methods = {name: (PROJECT / folder, aliases) for name, (folder, aliases) in METHODS.items()}
    if args.method:
        extra_aliases = dict(item.split("=", 1) for item in filter(None, (a.strip() for a in args.aliases.split(","))))
        methods = {}
        for spec in args.method:
            name, _, folder = spec.partition("=")
            methods[name] = (Path(folder).resolve(), extra_aliases)

    truth, skipped = load_truth(args.subset, args.checklist_glob)
    results = {}
    for name, (root, aliases) in methods.items():
        if not root.is_dir():
            print(f"skipping {name}: {root} not found", file=sys.stderr)
            continue
        results[name] = score(root, aliases, truth)
        has_polygons = any("polygon" in d for row in truth[:6] for d in load_detections(root / row["clip"]))
        if args.masks and has_polygons:
            results[f"{name}, mask-based surfaces"] = score(root, aliases, truth, use_masks=True)

    note = f" Skipped {skipped} on surfaces the detector cannot name." if skipped else ""
    print(f"Placements scored: {len(truth)} ({args.subset}).{note} Thresholds are frozen in pipeline_config.py.\n")
    print(table(results))
    if args.details:
        for name, outcomes in results.items():
            print(f"\n{name}")
            for o in outcomes:
                print(f"  {o['clip']} {o['object']:<16} truth={o['surface']:<8} {o['outcome']:<9} {o['detail']}")
    if args.json:
        args.json.write_text(json.dumps({name: {"summary": summarize(o), "outcomes": o} for name, o in results.items()}, indent=2))


if __name__ == "__main__":
    main()
