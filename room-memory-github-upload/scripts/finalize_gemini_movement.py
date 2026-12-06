
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


FOLDER = Path("results/gemini_evaluation/new_movement")
EXPERIMENTS = ["cross_room", "third_room"]


def read_csv(filename):
    with open(FOLDER / filename, newline="") as file:
        return list(csv.DictReader(file))


def save_csv(filename, rows, fields):
    with open(FOLDER / filename, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def is_true(value):
    return str(value).strip().lower() == "true"


def percentage(correct, total):
    return round(100 * correct / total, 1) if total else None


def add_metric(rows, experiment, name, correct, total):
    rows.append({
        "experiment": experiment,
        "metric": name,
        "correct": correct,
        "total": total,
        "accuracy_percent": percentage(correct, total)
    })


def evaluate_experiment(experiment):
    observations = read_csv(f"{experiment}_observations.csv")
    movements = read_csv(f"{experiment}_movement.csv")
    final_memory = read_csv(f"{experiment}_final_memory.csv")

    metrics = []
    failures = []

    # 1. Object detection coverage
    present = [
        row for row in observations
        if is_true(row["ground_truth_present"])
    ]

    detected = [
        row for row in present
        if is_true(row["gemini_visible"])
    ]

    add_metric(
        metrics, experiment,
        "Object detection coverage",
        len(detected), len(present)
    )

    # Record objects Gemini missed
    for row in present:
        if not is_true(row["gemini_visible"]):
            failures.append({
                "experiment": experiment,
                "failure_type": "Missed detection",
                "object_id": row["object_id"],
                "video": row["video"],
                "details": (
                    "Object verified present, but Gemini "
                    "did not mark it visible"
                )
            })

    # 2. Exact supporting-surface accuracy
    scored_surfaces = [
        row for row in observations
        if row["surface_correct"] in ("True", "False")
    ]

    correct_surfaces = sum(
        is_true(row["surface_correct"])
        for row in scored_surfaces
    )

    add_metric(
        metrics, experiment,
        "Supporting-surface accuracy",
        correct_surfaces, len(scored_surfaces)
    )

    # 3. End-to-end movement accuracy
    end_to_end_correct = sum(
        is_true(row["correct"])
        for row in movements
    )

    add_metric(
        metrics, experiment,
        "End-to-end movement accuracy",
        end_to_end_correct, len(movements)
    )

    # 4. Movement reasoning when both endpoints were detected
    # A populated True/False prediction means movement was scored.
    evaluable = [
        row for row in movements
        if row["gemini_moved"] in ("True", "False")
    ]

    conditional_correct = sum(
        is_true(row["correct"])
        for row in evaluable
    )

    add_metric(
        metrics, experiment,
        "Movement accuracy when detected",
        conditional_correct, len(evaluable)
    )

    # 5. Transitions blocked by missing observations
    blocked = [
        row for row in movements
        if row["gemini_moved"] not in ("True", "False")
    ]

    for row in blocked:
        failures.append({
            "experiment": experiment,
            "failure_type": "Movement blocked by missing observation",
            "object_id": row["object_id"],
            "video": (
                row["first_video"] + " to " + row["second_video"]
            ),
            "details": (
                "Ground truth moved: "
                + str(row["ground_truth_moved"])
                + "; Gemini movement prediction unavailable"
            )
        })

    # 6. Actual incorrect movement classifications
    for row in evaluable:
        if not is_true(row["correct"]):
            failures.append({
                "experiment": experiment,
                "failure_type": "Incorrect movement classification",
                "object_id": row["object_id"],
                "video": (
                    row["first_video"] + " to " + row["second_video"]
                ),
                "details": (
                    "Ground truth: "
                    + str(row["ground_truth_moved"])
                    + "; Gemini: "
                    + str(row["gemini_moved"])
                )
            })

    # 7. Final remembered surfaces
    add_metric(
        metrics, experiment,
        "Final surface accuracy",
        sum(
            is_true(row["surface_correct"])
            for row in final_memory
        ),
        len(final_memory)
    )

    # 8. Last verified recording
    add_metric(
        metrics, experiment,
        "Last verified recording match",
        sum(
            is_true(row["video_matches_last_verified"])
            for row in final_memory
        ),
        len(final_memory)
    )

    # 9. Room identity remains unresolved
    # Do not score "bedroom" as equivalent to a physical room ID.
    room_pairs = sorted({
        (
            row["ground_truth_room"],
            row["gemini_room"]
        )
        for row in observations
        if row["ground_truth_room"]
    })

    print(f"\n{experiment.upper()}")
    print("-" * 45)

    for metric in metrics:
        value = metric["accuracy_percent"]
        result = f"{value}%" if value is not None else "N/A"

        print(
            f"{metric['metric']}: "
            f"{metric['correct']}/{metric['total']} ({result})"
        )

    print(f"Blocked movement transitions: {len(blocked)}")

    print("Room labels:")
    for truth, predicted in room_pairs:
        print(f"  {truth!r} -> {predicted!r}")

    return metrics, failures, room_pairs


def create_graphs(metrics):
    # Show the main directly comparable tracking metrics
    selected = [
        "Object detection coverage",
        "Supporting-surface accuracy",
        "End-to-end movement accuracy",
        "Movement accuracy when detected",
        "Final surface accuracy"
    ]

    for experiment in EXPERIMENTS:
        rows = [
            row for row in metrics
            if row["experiment"] == experiment
            and row["metric"] in selected
            and row["accuracy_percent"] is not None
        ]

        names = [row["metric"] for row in rows]
        values = [row["accuracy_percent"] for row in rows]

        plt.figure(figsize=(11, 6))
        bars = plt.barh(names, values)

        plt.xlim(0, 110)
        plt.xlabel("Accuracy (%)")
        plt.title(
            f"Gemini Movement Evaluation: "
            f"{experiment.replace('_', ' ').title()}"
        )

        plt.gca().invert_yaxis()

        for bar, value, row in zip(bars, values, rows):
            plt.text(
                value + 1,
                bar.get_y() + bar.get_height() / 2,
                f"{value}% ({row['correct']}/{row['total']})",
                va="center"
            )

        plt.tight_layout()
        plt.savefig(
            FOLDER / f"{experiment}_validated_accuracy.png",
            dpi=180
        )
        plt.close()


def write_notes(metrics, failures, room_results):
    lines = [
        "# Gemini Movement Evaluation Notes",
        "",
        "Model: Gemini 3.6 Flash",
        "",
        "## Method",
        "",
        "Three recordings were supplied chronologically in each "
        "experiment. Gemini predicted object visibility, locations, "
        "last-seen recordings, and movement descriptions.",
        "",
        "Predictions were compared against Roshni's ground-truth "
        "checklists. No ground-truth locations were included "
        "in the Gemini prompt.",
        "",
        "## Validated metrics",
        ""
    ]

    for experiment in EXPERIMENTS:
        lines.append(
            f"### {experiment.replace('_', ' ').title()}"
        )
        lines.append("")

        for row in metrics:
            if row["experiment"] != experiment:
                continue

            value = row["accuracy_percent"]

            if value is None:
                result = "Not evaluated"
            else:
                result = (
                    f"{row['correct']}/{row['total']} "
                    f"({value}%)"
                )

            lines.append(f"- {row['metric']}: {result}")

        lines.append("")

    lines += [
        "## Interpretation",
        "",
        "**End-to-end movement accuracy** includes missing object "
        "observations as failures.",
        "",
        "**Movement accuracy when detected** measures change/no-change "
        "classification only for transitions with a usable Gemini "
        "prediction at both endpoints.",
        "",
        "A high conditional score does not mean exact location tracking "
        "was perfect, because a correct change/no-change classification "
        "does not require both predicted locations to match ground truth.",
        "",
        "The reported movement transitions compare consecutive verified "
        "sightings. They do not establish that the physical motion "
        "was observed directly.",
        "",
        "## Room identity limitation",
        "",
        "Gemini used generic labels such as 'bedroom' for rooms "
        "identified in ground truth as 'Original room', "
        "'Second room', and 'Third room'.",
        "",
        "These generic descriptions cannot be mapped reliably "
        "to distinct physical rooms. Exact-label room accuracy "
        "was previously 0%, but physical room-identity accuracy "
        "remains unresolved and should not be presented as "
        "a verified 0% failure rate.",
        "",
        "Room comparisons observed:",
        ""
    ]

    for experiment in EXPERIMENTS:
        lines.append(f"### {experiment}")
        lines.append("")

        for truth, prediction in room_results[experiment]:
            lines.append(
                f"- Ground truth: {truth!r}; "
                f"Gemini: {prediction!r}"
            )

        lines.append("")

    lines += [
        "## Identified failure cases",
        ""
    ]

    for failure in failures:
        lines.append(
            f"- **{failure['experiment']} / "
            f"{failure['object_id']}** "
            f"({failure['video']}): "
            f"{failure['failure_type']}. "
            f"{failure['details']}."
        )

    lines += [
        "",
        "## Further limitations",
        "",
        "- Last-verified-recording matches are not definitive "
        "last-visible-recording accuracy unless later recordings "
        "have been checked for object absence.",
        "- Supporting-surface normalization merges some categories, "
        "such as rug, carpet, and floor, and some distinct dressers.",
        "- Ground-truth completeness and stable object IDs "
        "should be checked before comparing against YOLO.",
        "- The available cross-room experiment includes "
        "IMG_2367 through IMG_2369; IMG_2370 remains unavailable.",
        "- These are small experiments. Scores should be interpreted "
        "with their correct/total counts rather than percentages alone.",
        ""
    ]

    path = FOLDER / "evaluation_notes.md"
    path.write_text("\n".join(lines))

    print(f"\nSaved notes to {path}")


def main():
    all_metrics = []
    all_failures = []
    room_results = {}

    for experiment in EXPERIMENTS:
        metrics, failures, room_pairs = evaluate_experiment(
            experiment
        )

        all_metrics.extend(metrics)
        all_failures.extend(failures)
        room_results[experiment] = room_pairs

    save_csv(
        "validated_metrics.csv",
        all_metrics,
        [
            "experiment", "metric",
            "correct", "total", "accuracy_percent"
        ]
    )

    save_csv(
        "failure_cases.csv",
        all_failures,
        [
            "experiment", "failure_type",
            "object_id", "video", "details"
        ]
    )

    create_graphs(all_metrics)
    write_notes(all_metrics, all_failures, room_results)

    print("\nFinal evaluation saved successfully!")
    print(f"Output folder: {FOLDER}")


if __name__ == "__main__":
    main()
