
import csv
import json
import re
from collections import Counter
from pathlib import Path


# Run this script from room-memory-github-upload.
GEMINI = Path(
    "data/outputs/gemini/gemini-3.6-flash/identification"
)
CHECKLISTS = Path("../data/checklists")
OUTPUT = Path("results/gemini_vs_pipeline")
OUTPUT.mkdir(parents=True, exist_ok=True)

DATASETS = {
    "original_six": {
        "videos": list(range(2133, 2139)),
        "surfaces": {"desk", "bed", "dresser", "rug"},
        "expected": 39,
    },
    "third_room": {
        "videos": [2652, 2653, 2654],
        "surfaces": {"desk", "dresser", "rug"},
        "expected": 20,
    },
}

# Published counts from Roshni's EVALUATION.md.
# These are reference results, not recomputed predictions.
ROSHNI = [
    {
        "dataset": "original_six",
        "method": "YOLOE simpler prompts",
        "correct": 16,
        "wrong": 3,
        "abstained": 20,
    },
    {
        "dataset": "original_six",
        "method": "YOLOE + SAM 3",
        "correct": 16,
        "wrong": 1,
        "abstained": 22,
    },
    {
        "dataset": "original_six",
        "method": "SAM 3 alone",
        "correct": 20,
        "wrong": 0,
        "abstained": 19,
    },
    {
        "dataset": "third_room",
        "method": "YOLOE",
        "correct": 5,
        "wrong": 4,
        "abstained": 11,
    },
    {
        "dataset": "third_room",
        "method": "YOLOE + SAM 3",
        "correct": 5,
        "wrong": 0,
        "abstained": 15,
    },
]


def clean(value):
    value = str(value or "").lower()
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return " ".join(value.split())


def object_kind(value):
    name = clean(value)

    if "pill bottle" in name or "medicine bottle" in name:
        return "medicine bottle"
    if "glasses" in name or "spectacles" in name:
        return "glasses"
    if "water bottle" in name or (
        "bottle" in name and "medicine" not in name
    ):
        return "water bottle"
    if "remote" in name:
        return "remote"
    if "camera" in name:
        return "camera"
    if "card holder" in name or "wallet" in name:
        return "wallet"
    if "key" in name or "lanyard" in name:
        return "keys"
    if "laptop" in name:
        return "laptop"
    if "charger" in name:
        return "charger"
    if "teddy" in name:
        return "teddy bear"

    return name


def color_detail(value):
    name = clean(value)

    for color in ["maroon", "red", "silver", "dark", "black"]:
        if re.search(r"\b" + color + r"\b", name):
            return color

    return ""


def surface_name(value):
    value = clean(value)

    if not value:
        return ""

    # Preserve rug vs. floor and desk vs. dresser.
    # These distinctions matter to the evaluation.
    if "dresser" in value:
        return "dresser"
    if "desk" in value or "vanity table" in value:
        return "desk"
    if "bed" in value:
        return "bed"
    if "rug" in value:
        return "rug"
    if "mantel" in value or "mantle" in value:
        return "mantel"
    if "chair" in value:
        return "chair"
    if "floor" in value or "carpet" in value:
        return "floor"

    return value


def load_checklist(video):
    path = CHECKLISTS / f"{Path(video).stem}_objects.json"

    if not path.exists():
        raise FileNotFoundError(f"Missing checklist: {path}")

    data = json.loads(path.read_text())

    if isinstance(data, list):
        return data

    objects = data.get("objects", [])

    if isinstance(objects, list):
        return objects

    if isinstance(objects, dict):
        result = []

        for name, value in objects.items():
            if isinstance(value, dict):
                item = dict(value)
                item.setdefault("object", name)
            else:
                item = {
                    "object": name,
                    "surface": value,
                    "present": True,
                }

            result.append(item)

        return result

    raise ValueError(f"Unexpected checklist format: {path}")


def load_predictions(video):
    path = GEMINI / f"{Path(video).stem}.json"

    if not path.exists():
        raise FileNotFoundError(f"Missing Gemini output: {path}")

    data = json.loads(path.read_text())
    return data.get("predictions", {}).get("objects", [])


def gt_name(item):
    return (
        item.get("object")
        or item.get("name")
        or item.get("object_id")
        or ""
    )


def match_prediction(ground_truth, all_ground_truth, predictions,
                     dataset):
    name = gt_name(ground_truth)
    kind = object_kind(name)

    candidates = [
        item for item in predictions
        if item.get("found", True) is not False
        and object_kind(item.get("name")) == kind
    ]

    if not candidates:
        return None, "object_not_reported"

    matching_gt = [
        item for item in all_ground_truth
        if item.get("present") is True
        and object_kind(gt_name(item)) == kind
    ]

    # When multiple physical objects share a category, demand
    # a distinguishing descriptor from Gemini.
    if len(matching_gt) > 1:
        specific = color_detail(name)

        if not specific:
            return None, "ambiguous_identity"

        candidates = [
            item for item in candidates
            if color_detail(
                str(item.get("name", "")) + " " +
                str(item.get("location", ""))
            ) == specific
        ]

        if len(candidates) != 1:
            return None, "ambiguous_identity"

    # The third-room dataset contains two laptops, but its
    # checklist only describes one. A generic "laptop"
    # prediction does not establish which physical laptop.
    elif dataset == "third_room" and kind == "laptop":
        candidates = [
            item for item in candidates
            if color_detail(
                str(item.get("name", "")) + " " +
                str(item.get("location", ""))
            ) in {"dark", "black"}
        ]

        if len(candidates) != 1:
            return None, "ambiguous_laptop_identity"

    elif len(candidates) != 1:
        return None, "multiple_predictions_same_class"

    prediction = candidates[0]

    if not surface_name(prediction.get("surface")):
        return prediction, "no_surface"

    return prediction, "matched"


def score_dataset(dataset_name, config):
    rows = []
    skipped = Counter()

    for number in config["videos"]:
        video = f"IMG_{number}.MOV"

        checklist = load_checklist(video)
        predictions = load_predictions(video)

        for obj in checklist:
            if not isinstance(obj, dict):
                continue

            if obj.get("present") is not True:
                skipped["not_verified_present"] += 1
                continue

            actual_surface = surface_name(obj.get("surface"))

            if actual_surface not in config["surfaces"]:
                skipped[f"ineligible_surface:{actual_surface}"] += 1
                continue

            pred, reason = match_prediction(
                obj, checklist, predictions, dataset_name
            )

            predicted_surface = (
                surface_name(pred.get("surface"))
                if pred is not None else ""
            )

            if not predicted_surface:
                outcome = "abstained"
            elif predicted_surface == actual_surface:
                outcome = "correct"
            else:
                outcome = "wrong"

            rows.append({
                "dataset": dataset_name,
                "video": video,
                "object_id": obj.get("object_id") or "",
                "object": gt_name(obj),
                "actual_surface": actual_surface,
                "gemini_object": (
                    pred.get("name", "") if pred else ""
                ),
                "gemini_surface": predicted_surface,
                "outcome": outcome,
                "reason": reason,
            })

    expected = config["expected"]

    if len(rows) != expected:
        print(
            f"WARNING: {dataset_name} has {len(rows)} eligible "
            f"placements; Roshni documented {expected}."
        )
        print("Review the checklist/eligibility rules before")
        print("treating these results as a matched comparison.")

    print(f"\n{dataset_name}: {len(rows)} scored placements")
    print("Skipped:", dict(skipped))

    return rows


def summarize(dataset, method, rows):
    counts = Counter(row["outcome"] for row in rows)

    correct = counts["correct"]
    wrong = counts["wrong"]
    abstained = counts["abstained"]

    total = correct + wrong + abstained
    answered = correct + wrong

    return {
        "dataset": dataset,
        "method": method,
        "correct": correct,
        "wrong": wrong,
        "abstained": abstained,
        "total": total,
        "correct_of_all_percent": (
            round(100 * correct / total, 1) if total else ""
        ),
        "precision_when_answered_percent": (
            round(100 * correct / answered, 1)
            if answered else ""
        ),
    }


def save_csv(path, rows):
    if not rows:
        return

    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    all_rows = []
    comparison = []
    sample_counts = {}

    for dataset, config in DATASETS.items():
        rows = score_dataset(dataset, config)
        all_rows.extend(rows)
        sample_counts[dataset] = len(rows)

        comparison.append(
            summarize(dataset, "Gemini 3.6 Flash", rows)
        )

    # Published pipeline results: include only for matching
    # placement counts. They are not raw re-scored predictions.
    for entry in ROSHNI:
        dataset = entry["dataset"]
        expected = DATASETS[dataset]["expected"]

        if sample_counts[dataset] != expected:
            print(
                f"Skipping published comparison for {dataset}: "
                "eligible placement counts do not match."
            )
            continue

        reported_rows = (
            [{"outcome": "correct"}] * entry["correct"]
            + [{"outcome": "wrong"}] * entry["wrong"]
            + [{"outcome": "abstained"}] * entry["abstained"]
        )

        comparison.append(
            summarize(dataset, entry["method"], reported_rows)
        )

    save_csv(
        OUTPUT / "gemini_placement_details.csv",
        all_rows
    )

    save_csv(
        OUTPUT / "placement_comparison.csv",
        comparison
    )

    print("\n=== GEMINI VS PIPELINE ===")

    for row in comparison:
        print(
            f"{row['dataset']} | {row['method']}\n"
            f"  Correct: {row['correct']}/{row['total']}\n"
            f"  Wrong: {row['wrong']}\n"
            f"  Abstained: {row['abstained']}\n"
            f"  Correct of all: "
            f"{row['correct_of_all_percent']}%\n"
            f"  Precision when answered: "
            f"{row['precision_when_answered_percent']}%"
        )

    print(f"\nSaved results to {OUTPUT}")


if __name__ == "__main__":
    main()
