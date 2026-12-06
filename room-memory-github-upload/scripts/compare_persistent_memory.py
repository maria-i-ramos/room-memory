import csv
import json
from pathlib import Path

ROOT = Path("results/gemini_vs_pipeline")
SOURCE = Path(
    "data/outputs/gemini/gemini-3.6-flash/movement"
)
EVAL = Path("results/gemini_evaluation/new_movement")

ROOT.mkdir(parents=True, exist_ok=True)

EXPERIMENTS = {
    "cross_room": "cross_room_four_video_sequence.json",
    "third_room": "third_room_sequence.json",
}


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def load_csv(path):
    if not path.exists():
        raise FileNotFoundError(path)
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def as_text(value):
    return "" if value is None else str(value)


def main():
    all_rows = []
    final_rows = []
    summary_rows = []

    for experiment, filename in EXPERIMENTS.items():
        data = load_json(SOURCE / filename)
        predictions = data.get("predictions", {})

        observations = load_csv(
            EVAL / f"{experiment}_observations.csv"
        )
        final_memory = load_csv(
            EVAL / f"{experiment}_final_memory.csv"
        )
        metrics = load_csv(
            EVAL / f"{experiment}_summary.csv"
        )

        # Combine verified locations with the saved
        # Gemini sequence predictions.
        lookup = {}

        for recording in predictions.get("recordings", []):
            video = recording.get("video", "")
            for obj in recording.get("objects", []):
                lookup[(video, obj.get("object_id"))] = obj

        for row in observations:
            key = (row["video"], row["object_id"])
            pred = lookup.get(key, {})

            all_rows.append({
                "experiment": experiment,
                "video": row["video"],
                "object_id": row["object_id"],
                "gt_present": row["ground_truth_present"],
                "gemini_visible": row["gemini_visible"],
                "gt_room": row["ground_truth_room"],
                "gemini_room": row["gemini_room"],
                "gt_surface": row["ground_truth_surface"],
                "gemini_surface": row["gemini_surface"],
                "surface_correct": row["surface_correct"],
                "gemini_location_detail":
                    as_text(pred.get("location")),
            })

        for row in final_memory:
            final_rows.append({
                "experiment": experiment,
                **row,
            })

        for row in metrics:
            summary_rows.append({
                "experiment": experiment,
                **row,
            })

    write_csv(
        ROOT / "sequence_tracking_details.csv",
        all_rows,
        [
            "experiment", "video", "object_id",
            "gt_present", "gemini_visible",
            "gt_room", "gemini_room",
            "gt_surface", "gemini_surface",
            "surface_correct", "gemini_location_detail",
        ],
    )

    write_csv(
        ROOT / "sequence_final_memory.csv",
        final_rows,
        [
            "experiment", "object_id",
            "last_verified_video", "gemini_last_seen_video",
            "verified_surface", "gemini_final_surface",
            "surface_correct",
            "video_matches_last_verified",
        ],
    )

    write_csv(
        ROOT / "sequence_summary.csv",
        summary_rows,
        [
            "experiment", "metric", "correct",
            "total", "accuracy_percent",
        ],
    )

    lines = [
        "# Gemini vs Room Memory: Tracking and Identity",
        "",
        "## Scope",
        "",
        "This report compares saved Gemini sequence results "
        "with documented Room Memory pipeline behavior. "
        "These are not identical experimental protocols.",
        "",
        "## Gemini sequence metrics",
        "",
        "| Experiment | Metric | Correct | Total | Accuracy |",
        "|---|---|---:|---:|---:|",
    ]

    for r in summary_rows:
        lines.append(
            f"| {r['experiment']} | {r['metric']} | "
            f"{r['correct']} | {r['total']} | "
            f"{r['accuracy_percent']}% |"
        )

    lines += [
        "",
        "These metrics compare verified sightings and "
        "change/no-change classifications. They do not "
        "establish persistent identity across sessions.",
        "",
        "## Cross-room Gemini observations",
        "",
        "| Video | Object | Verified surface | "
        "Gemini surface | Gemini visible |",
        "|---|---|---|---|---|",
    ]

    for r in all_rows:
        if r["experiment"] == "cross_room":
            lines.append(
                f"| {r['video']} | {r['object_id']} | "
                f"{r['gt_surface']} | {r['gemini_surface']} | "
                f"{r['gemini_visible']} |"
            )

    lines += [
        "",
        "## Similar-object Gemini observations",
        "",
        "| Video | Object | Verified surface | "
        "Gemini surface | Gemini visible |",
        "|---|---|---|---|---|",
    ]

    for r in all_rows:
        if r["experiment"] == "third_room" and (
            "bottle" in r["object_id"].lower()
            or "laptop" in r["object_id"].lower()
        ):
            lines.append(
                f"| {r['video']} | {r['object_id']} | "
                f"{r['gt_surface']} | {r['gemini_surface']} | "
                f"{r['gemini_visible']} |"
            )

    lines += [
        "",
        "## Roshni's documented pipeline findings",
        "",
        "Source: repository CROSS_ROOM_RESULTS.md "
        "and EVALUATION.md.",
        "",
        "- The original water bottle was retained as a "
        "review candidate in the cross-room clips; "
        "no automatic identity update was accepted.",
        "- In IMG_2370, the red bottle did not pass the "
        "automatic-update threshold for the original bottle.",
        "- The system nevertheless produced a misleading "
        "review suggestion for the original bottle.",
        "- Adding a red-bottle competitor reference "
        "improved separation, but a false review "
        "candidate still occurred.",
        "- In the third-room placement evaluation, "
        "both bottle identities shared the detector "
        "prompt 'bottle', creating ambiguity.",
        "",
        "## Interpretation and limitations",
        "",
        "- Gemini was given each sequence chronologically "
        "within a single request. This is not equivalent "
        "to maintaining a persistent object-memory database.",
        "- Room Memory has explicit identity enrollment, "
        "review thresholds, and conservative update logic.",
        "- Gemini room descriptions such as 'bedroom' "
        "do not establish identity of a particular room.",
        "- A correct final surface does not establish "
        "correct physical identity across recordings.",
        "- Last-verified-video matches are provisional "
        "when absence in later recordings is unverified.",
        "- The YOLOE/SAM 3 raw outputs were not available "
        "in this Codespace, so these results do not "
        "constitute a paired identity accuracy test.",
        "",
        "## Remaining evaluation",
        "",
        "- A matched persistent-memory identity score.",
        "- False automatic-update and false-review rates "
        "under a common test protocol.",
        "- End-to-end application reliability and speed "
        "under comparable execution conditions.",
        "",
    ]

    report = ROOT / "TRACKING_AND_IDENTITY_REPORT.md"
    report.write_text("\n".join(lines), encoding="utf-8")

    print("Comparison files saved:")
    for name in [
        "sequence_tracking_details.csv",
        "sequence_final_memory.csv",
        "sequence_summary.csv",
        "TRACKING_AND_IDENTITY_REPORT.md",
    ]:
        print(" ", ROOT / name)

    print("\nGemini summary:")
    for r in summary_rows:
        print(
            f"  {r['experiment']} | {r['metric']}: "
            f"{r['correct']}/{r['total']} "
            f"({r['accuracy_percent']}%)"
        )


if __name__ == "__main__":
    main()
