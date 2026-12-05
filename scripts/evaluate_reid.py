"""Compare identity encoders and crop choices on labelled crops of two similar belongings.

Question: given a crop the detector called "bottle", can the app say which of two enrolled bottles it
shows (or that it is neither)? Ground truth is data/reid_labels/*.json: every detector box in some
clips, labelled with the identity it shows, "other" for a different object, or "unclear" (skipped).

Scoring is leave-one-clip-out. To score the crops of one clip, only crops from the OTHER clips are
enrolled, as if the user had named the bottles in earlier recordings. Nothing is scored against a
photo from its own clip.

Reported for each encoder:
  forced choice   share of true crops given to the right identity when the nearest one is always taken
  gated           correct / wrong / abstained when a crop is accepted only if its lead over the other
                  identity is at least --margin (not calibrated per encoder)
  distractor AUC  how well the best similarity separates true crops from "other" objects
                  (1.0 = perfect, 0.5 = no better than chance)

Examples:
  python scripts/evaluate_reid.py --encoders color
  python scripts/evaluate_reid.py --encoders color,clip,clip+color --clip-weights weights/clip/ViT-B-32.pt
  python scripts/evaluate_reid.py --encoders color,clip,dino,clip+color,dino+color --details
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))
from evaluate_placements import wilson  # noqa: E402
from visual_memory.object_reid import (  # noqa: E402
    ClipEncoder, ColorEncoder, CombinedEncoder, DinoEncoder, crop_with_quality,
)
from visual_memory.search import load_detections  # noqa: E402

DEFAULT_LABELS = PROJECT / "data/reid_labels/third_room_bottles.json"


def load_records(labels_path, run_root=None):
    """One record per labelled crop: its image, quality, clip and truth. 'unclear' crops are dropped."""
    labels = json.loads(Path(labels_path).read_text())
    root = Path(run_root) if run_root else PROJECT / labels["run"]
    confidence = {}
    for clip in {c["clip"] for c in labels["crops"]}:
        for d in load_detections(root / clip):
            if d["label"].casefold() == labels["detector_label"]:
                confidence[(clip, d["source_frame_index"], tuple(round(v) for v in d["xyxy"]))] = d["confidence"]
    records = []
    for crop in labels["crops"]:
        if crop["label"] == "unclear":
            continue
        frame = root / crop["clip"] / "frames" / f"frame_{crop['frame']:06d}.jpg"
        conf = confidence.get((crop["clip"], crop["frame"], tuple(crop["box"])), 0.5)
        image, quality = crop_with_quality(frame, crop["box"], conf)
        if image is None:
            continue
        records.append({**crop, "image": image, "quality": quality["quality"], "confidence": conf})
    return labels["identities"], records


def embed(encoder, records, batch=16):
    vectors = []
    for start in range(0, len(records), batch):
        vectors.append(encoder.encode([r["image"] for r in records[start:start + batch]]))
    return np.vstack(vectors)


def enrol(pool, identities, strategy, k):
    """Choose enrolment crops per identity: all of them, the k best by quality, or the first k."""
    chosen = {}
    for name in identities:
        crops = [i for i in pool if pool[i]["label"] == name]
        if strategy == "best":
            crops = sorted(crops, key=lambda i: -pool[i]["quality"])[:k]
        elif strategy == "first":
            crops = crops[:k]
        chosen[name] = crops
    return chosen


def auc(positives, negatives):
    if not positives or not negatives:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in positives for n in negatives)
    return wins / (len(positives) * len(negatives))


def run(identities, records, vectors, strategy, k, margin, keep=1.0):
    """Leave-one-clip-out. Returns outcomes for true crops and similarity scores for distractors."""
    outcomes, true_scores, other_scores = [], [], []
    clips = sorted({r["clip"] for r in records})
    for clip in clips:
        test = [i for i, r in enumerate(records) if r["clip"] == clip]
        if keep < 1.0:  # judge only the crops that pass the quality filter, as the app would
            test = sorted(test, key=lambda i: -records[i]["quality"])[:max(1, round(len(test) * keep))]
        pool = {i: r for i, r in enumerate(records) if r["clip"] != clip and r["label"] in identities}
        enrolled = enrol(pool, identities, strategy, k)
        if any(not crops for crops in enrolled.values()):
            continue  # an identity with no crop in the other clips cannot be enrolled
        for i in test:
            sims = {name: float(max(vectors[j] @ vectors[i] for j in crops)) for name, crops in enrolled.items()}
            ranked = sorted(sims.items(), key=lambda kv: -kv[1])
            best, runner_up = ranked[0], ranked[1]
            truth = records[i]["label"]
            if truth == "other":
                other_scores.append(best[1])
                continue
            true_scores.append(best[1])
            gap = best[1] - runner_up[1]
            outcomes.append({"clip": clip, "truth": truth, "pred": best[0], "margin": gap,
                             "similarity": best[1], "id": i, "correct": best[0] == truth,
                             "answered": gap >= margin})
    return outcomes, true_scores, other_scores


def summarize(outcomes, true_scores, other_scores):
    n = len(outcomes)
    forced = sum(o["correct"] for o in outcomes)
    right = sum(o["correct"] and o["answered"] for o in outcomes)
    wrong = sum((not o["correct"]) and o["answered"] for o in outcomes)
    return {"n": n, "forced": forced, "forced_ci": wilson(forced, n), "right": right, "wrong": wrong,
            "abstained": n - right - wrong, "auc": auc(true_scores, other_scores)}


def make_encoders(names, clip_weights):
    base = {}

    def get(name):
        if name not in base:
            if name == "color":
                base[name] = ColorEncoder()
            elif name == "clip":
                if not clip_weights or not Path(clip_weights).is_file():
                    raise SystemExit("clip needs --clip-weights pointing at ViT-B-32.pt")
                base[name] = ClipEncoder(Path(clip_weights).resolve())
            elif name == "dino":
                base[name] = DinoEncoder()
            else:
                raise SystemExit(f"Unknown encoder '{name}'. Use color, clip, dino, or a blend such as clip+color.")
        return base[name]

    return {name: CombinedEncoder([(get(part), 1.0) for part in name.split("+")]) if "+" in name else get(name)
            for name in names}


def fmt(summary):
    low, high = summary["forced_ci"]
    auc_text = "n/a" if summary["auc"] is None else f"{summary['auc']:.2f}"
    return (f"{summary['forced']}/{summary['n']} ({summary['forced'] / summary['n']:.0%}, {low:.0%}–{high:.0%}) | "
            f"{summary['right']} / {summary['wrong']} / {summary['abstained']} | {auc_text}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--run", type=Path, help="Override the run folder named in the labels file")
    parser.add_argument("--encoders", default="color", help="Comma list: color, clip, dino, blends like clip+color")
    parser.add_argument("--clip-weights", type=Path, default=PROJECT / "weights/clip/ViT-B-32.pt")
    parser.add_argument("--k", type=int, default=3, help="Crops enrolled per identity for the best/first strategies")
    parser.add_argument("--margin", type=float, default=0.05, help="Lead over the other identity needed to answer")
    parser.add_argument("--details", action="store_true", help="List every wrong or abstained true crop")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    identities, records = load_records(args.labels, args.run)
    counts = defaultdict(int)
    for r in records:
        counts[r["label"]] += 1
    print(f"Crops: {dict(counts)} from {len({r['clip'] for r in records})} clips. Leave-one-clip-out; margin {args.margin}; k {args.k}.\n")

    encoders = make_encoders([e.strip() for e in args.encoders.split(",") if e.strip()], args.clip_weights)
    vectors = {name: embed(encoder, records) for name, encoder in encoders.items()}

    header = ["Encoder", "Enrolled from other clips", "Forced choice (95% CI)", "Gated: right / wrong / abstained", "Distractor AUC"]
    print("| " + " | ".join(header) + " |\n|---|---|---|---|---|")
    report = {}
    for name in encoders:
        for strategy, label in (("all", "all crops"), ("first", f"first {args.k}"), ("best", f"best {args.k} by quality")):
            outcomes, true_scores, other_scores = run(identities, records, vectors[name], strategy, args.k, args.margin)
            summary = summarize(outcomes, true_scores, other_scores)
            report[f"{name}/{strategy}"] = summary
            print(f"| {name} | {label} | {fmt(summary)} |")

    print("\nJudging only the best crops of each clip (enrolling the best k):\n")
    print("| Encoder | Crops kept | Forced choice (95% CI) | Gated: right / wrong / abstained | Distractor AUC |\n|---|---|---|---|---|")
    for name in encoders:
        for keep in (1.0, 0.75, 0.5):
            outcomes, true_scores, other_scores = run(identities, records, vectors[name], "best", args.k, args.margin, keep)
            summary = summarize(outcomes, true_scores, other_scores)
            report[f"{name}/keep{keep}"] = summary
            print(f"| {name} | {keep:.0%} | {fmt(summary)} |")

    if args.details:
        for name in encoders:
            outcomes, _, _ = run(identities, records, vectors[name], "best", args.k, args.margin)
            bad = [o for o in outcomes if not o["correct"] or not o["answered"]]
            print(f"\n{name}: crops not answered correctly (best {args.k} enrolled)")
            for o in bad:
                r = records[o["id"]]
                why = f"said {o['pred']}" if not o["correct"] else "margin too small"
                print(f"  {r['clip']} frame {r['frame']:>4} truth={o['truth']:<7} {why}  margin {o['margin']:.3f}  quality {r['quality']:.2f}")
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
    main()
