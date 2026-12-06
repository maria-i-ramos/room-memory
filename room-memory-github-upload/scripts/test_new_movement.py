
import os
import json
import csv
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from google import genai


MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")

VIDEO_FOLDERS = [
    Path("data/videos"),
    Path("../data/videos")
]

CHECKLIST_FOLDER = Path("data/checklists")

OUTPUT_FOLDER = (
    Path("data/outputs/gemini") / MODEL / "movement"
)

RESULTS_FOLDER = Path("results/gemini_evaluation/new_movement")

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)


# The two new movement experiments
EXPERIMENTS = {
    "cross_room": [
        "IMG_2367.MOV",
        "IMG_2368.MOV",
        "IMG_2369.MOV", 
        "IMG_2370.MOV"
    ],
    "third_room": [
        "IMG_2652.MOV",
        "IMG_2653.MOV",
        "IMG_2654.MOV"
    ]
}


def find_video(filename):
    for folder in VIDEO_FOLDERS:
        path = folder / filename

        if path.exists():
            return path

    raise FileNotFoundError(f"Missing video: {filename}")


def read_checklist(filename):
    name = Path(filename).stem
    path = CHECKLIST_FOLDER / f"{name}_objects.json"

    if not path.exists():
        raise FileNotFoundError(f"Missing checklist: {path}")

    with open(path) as file:
        data = json.load(file)

    # Support list-based and dictionary-based checklists
    if isinstance(data, list):
        data = {"video": filename, "objects": data}

    if not isinstance(data, dict):
        raise ValueError(f"Unexpected checklist format: {path}")

    return data


def get_objects(checklist):
    objects = checklist.get("objects")

    if objects is None:
        objects = checklist.get("observations", [])

    if isinstance(objects, dict):
        items = []

        for name, value in objects.items():
            if isinstance(value, dict):
                obj = dict(value)
                obj.setdefault("object", name)
            else:
                obj = {
                    "object": name,
                    "surface": value,
                    "present": True
                }

            items.append(obj)

        return items

    return objects if isinstance(objects, list) else []


def get_id(obj):
    if isinstance(obj, str):
        return obj.lower().strip().replace(" ", "_")

    value = (
        obj.get("object_id")
        or obj.get("object")
        or obj.get("name")
    )

    if not value:
        return None

    return str(value).lower().strip().replace(" ", "_")


def get_name(obj):
    if isinstance(obj, str):
        return obj

    return (
        obj.get("object")
        or obj.get("name")
        or obj.get("object_id")
        or "unknown"
    )


def normalize_surface(value):
    if value is None:
        return None

    text = str(value).lower().strip()

    if "dresser" in text:
        return "dresser"

    if "desk" in text:
        return "desk"

    if "bed" in text:
        return "bed"

    if "floor" in text or "rug" in text or "carpet" in text:
        return "floor"

    if "mantel" in text or "mantle" in text:
        return "mantel"

    return text


def normalize_room(value):
    if value is None:
        return None

    return str(value).lower().strip()


def load_ground_truth(videos):
    # Read all the checklists before running the experiment.
    # We use these only for scoring, not in Gemini's prompt.
    truth = {}
    object_names = {}

    for video in videos:
        checklist = read_checklist(video)
        observations = []

        for obj in get_objects(checklist):
            if not isinstance(obj, dict):
                continue

            object_id = get_id(obj)

            if not object_id:
                continue

            object_names[object_id] = get_name(obj)

            observations.append({
                "object_id": object_id,
                "present": obj.get("present"),
                "surface": obj.get("surface"),
                "room": obj.get("room", checklist.get("room"))
            })

        truth[video] = observations

    return truth, object_names


def upload_video(client, path):
    print(f"Uploading {path.name}...", flush=True)

    video = client.files.upload(file=str(path))

    while not video.state or video.state.name == "PROCESSING":
        print(f"Processing {path.name}...", flush=True)
        time.sleep(5)
        video = client.files.get(name=video.name)

    if video.state.name != "ACTIVE":
        raise RuntimeError(f"Could not process {path.name}")

    return video


def ask_gemini(experiment, videos, object_names):
    output = OUTPUT_FOLDER / f"{experiment}_four_video_sequence.json" if experiment == "cross_room" else OUTPUT_FOLDER / f"{experiment}_sequence.json"

    # Reuse successful predictions so we don't waste API quota
    if output.exists():
        print(f"Using saved predictions: {output}")

        with open(output) as file:
            return json.load(file)

    client = genai.Client(
        http_options={"timeout": 120000}
    )

    start = time.time()
    contents = []

    for index, filename in enumerate(videos, start=1):
        path = find_video(filename)
        uploaded = upload_video(client, path)

        contents.append(f"Recording {index}: {filename}")
        contents.append(uploaded)

    object_list = "\n".join(
        f"- {object_id}: {name}"
        for object_id, name in object_names.items()
    )

    prompt = f"""
    We are testing how well Gemini can track the same
    physical objects across several room recordings.

    These videos are in chronological order.

    Track these objects, using the exact object IDs:

    {object_list}

    PART 1: OBJECT LOCATIONS

    For each video and each object, return:
    - object_id
    - visible: true, false, or null if unsure
    - room: the room where it appears
    - surface: desk, dresser, bed, floor, mantel, etc.
    - location: a detailed description

    Only say an object is visible if you actually see it.

    If the object isn't visible, use null for room
    and surface. Do not assume it is absent from the
    room just because you can't see it.

    Treat similarly colored or similarly shaped
    objects as different physical objects when appropriate.

    PART 2: FINAL OBJECT MEMORY

    After watching all recordings, identify the last
    video where each physical object was actually visible.

    Return:
    - object_id
    - last_seen_video
    - final_room
    - final_surface
    - final_location
    - confidence: low, medium, or high

    PART 3: MOVEMENT

    Describe which objects changed rooms or surfaces.

    Also identify objects whose locations did not change.

    A change between recordings does not necessarily
    mean you watched the actual movement happen.

    Do not invent movements, objects, or locations.

    RETURN VALID JSON using this structure:

    {{
        "recordings": [
            {{
                "video": "filename",
                "objects": [
                    {{
                        "object_id": "object_id",
                        "visible": null,
                        "room": null,
                        "surface": null,
                        "location": null
                    }}
                ]
            }}
        ],
        "final_locations": [
            {{
                "object_id": "object_id",
                "last_seen_video": null,
                "final_room": null,
                "final_surface": null,
                "final_location": null,
                "confidence": "low"
            }}
        ],
        "movement_summary": [
            {{
                "object_id": "object_id",
                "explanation": ""
            }}
        ]
    }}

    Include every provided video and object.

    The example describes the format only.
    Base all predictions on the actual recordings.
    """

    contents.append(prompt)

    response = None

    for attempt in range(3):
        try:
            print(
                f"Asking Gemini: attempt {attempt + 1}/3",
                flush=True
            )

            response = client.models.generate_content(
                model=MODEL,
                contents=contents,
                config={
                    "response_mime_type": "application/json"
                }
            )

            break

        except Exception as error:
            code = getattr(error, "code", None)
            message = str(error).lower()

            if code == 429 and (
                "per day" in message
                or "per_day" in message
                or "daily" in message
            ):
                raise RuntimeError(
                    "Gemini daily quota exhausted."
                ) from error

            if code not in [429, 500, 502, 503, 504]:
                raise

            if attempt == 2:
                raise

            delay = 15 * (2 ** attempt)
            print(f"Temporary error {code}. Retrying...")
            time.sleep(delay)

    predictions = json.loads(response.text)

    if not isinstance(predictions, dict):
        raise ValueError("Gemini returned an unexpected JSON format")

    result = {
        "experiment": experiment,
        "model": MODEL,
        "videos": videos,
        "prompt": prompt,
        "predictions": predictions,
        "runtime_seconds": round(time.time() - start, 2)
    }

    with open(output, "w") as file:
        json.dump(result, file, indent=2)

    print(f"Saved predictions to {output}")

    return result


def save_csv(path, rows, columns):
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def evaluate(experiment, videos, truth, result):
    predictions = result["predictions"]

    predicted = {}

    for recording in predictions.get("recordings", []):
        video = recording.get("video")

        for obj in recording.get("objects", []):
            key = (video, obj.get("object_id"))
            predicted[key] = obj

    rows = []
    lookup = {}
    observed_ids = set()

    # Score only annotations confirmed present or absent
    for video in videos:
        for gt in truth[video]:
            object_id = gt["object_id"]
            present = gt["present"]

            if present is None:
                continue

            pred = predicted.get((video, object_id), {})
            visible = pred.get("visible")

            lookup[(video, object_id)] = pred

            if present is True:
                observed_ids.add(object_id)

            surface_correct = None
            room_correct = None

            if present is True and gt["surface"] is not None:
                surface_correct = (
                    visible is True
                    and normalize_surface(pred.get("surface"))
                    == normalize_surface(gt["surface"])
                )

            if present is True and gt["room"] is not None:
                room_correct = (
                    visible is True
                    and normalize_room(pred.get("room"))
                    == normalize_room(gt["room"])
                )

            rows.append({
                "video": video,
                "object_id": object_id,
                "ground_truth_present": present,
                "gemini_visible": visible,
                "ground_truth_room": gt["room"],
                "gemini_room": pred.get("room"),
                "room_correct": room_correct,
                "ground_truth_surface": gt["surface"],
                "gemini_surface": pred.get("surface"),
                "surface_correct": surface_correct
            })

    save_csv(
        RESULTS_FOLDER / f"{experiment}_observations.csv",
        rows,
        [
            "video", "object_id",
            "ground_truth_present", "gemini_visible",
            "ground_truth_room", "gemini_room", "room_correct",
            "ground_truth_surface", "gemini_surface",
            "surface_correct"
        ]
    )

    # Check movement between consecutive verified sightings
    movement_rows = []

    for object_id in sorted(observed_ids):
        sightings = []

        for video in videos:
            matches = [
                obj for obj in truth[video]
                if obj["object_id"] == object_id
                and obj["present"] is True
                and obj["surface"] is not None
            ]

            if matches:
                sightings.append((video, matches[0]))

        for (first_video, first), (second_video, second) in zip(
            sightings, sightings[1:]
        ):
            gt_moved = (
                normalize_surface(first["surface"])
                != normalize_surface(second["surface"])
            )

            if first["room"] is not None and second["room"] is not None:
                gt_moved = gt_moved or (
                    normalize_room(first["room"])
                    != normalize_room(second["room"])
                )

            first_pred = lookup.get((first_video, object_id), {})
            second_pred = lookup.get((second_video, object_id), {})

            usable = (
                first_pred.get("visible") is True
                and second_pred.get("visible") is True
                and first_pred.get("surface") is not None
                and second_pred.get("surface") is not None
            )

            predicted_moved = None
            correct = False

            if usable:
                predicted_moved = (
                    normalize_surface(first_pred["surface"])
                    != normalize_surface(second_pred["surface"])
                )

                if (
                    first_pred.get("room") is not None
                    and second_pred.get("room") is not None
                ):
                    predicted_moved = predicted_moved or (
                        normalize_room(first_pred["room"])
                        != normalize_room(second_pred["room"])
                    )

                correct = predicted_moved == gt_moved

            movement_rows.append({
                "object_id": object_id,
                "first_video": first_video,
                "second_video": second_video,
                "ground_truth_moved": gt_moved,
                "gemini_moved": predicted_moved,
                "correct": correct
            })

    save_csv(
        RESULTS_FOLDER / f"{experiment}_movement.csv",
        movement_rows,
        [
            "object_id", "first_video", "second_video",
            "ground_truth_moved", "gemini_moved", "correct"
        ]
    )

    # Compare final remembered locations with last verified sightings
    final_predictions = {
        obj.get("object_id"): obj
        for obj in predictions.get("final_locations", [])
    }

    final_rows = []

    for object_id in sorted(observed_ids):
        sightings = [
            (video, obj)
            for video in videos
            for obj in truth[video]
            if obj["object_id"] == object_id
            and obj["present"] is True
            and obj["surface"] is not None
        ]

        if not sightings:
            continue

        last_video, last_truth = sightings[-1]
        pred = final_predictions.get(object_id, {})

        surface_correct = (
            normalize_surface(pred.get("final_surface"))
            == normalize_surface(last_truth["surface"])
        )

        final_rows.append({
            "object_id": object_id,
            "last_verified_video": last_video,
            "gemini_last_seen_video": pred.get("last_seen_video"),
            "verified_surface": last_truth["surface"],
            "gemini_final_surface": pred.get("final_surface"),
            "surface_correct": surface_correct,
            "video_matches_last_verified": (
                pred.get("last_seen_video") == last_video
            )
        })

    save_csv(
        RESULTS_FOLDER / f"{experiment}_final_memory.csv",
        final_rows,
        [
            "object_id", "last_verified_video",
            "gemini_last_seen_video", "verified_surface",
            "gemini_final_surface", "surface_correct",
            "video_matches_last_verified"
        ]
    )

    # Calculate summary metrics
    surface_rows = [
        row for row in rows
        if row["surface_correct"] is not None
    ]

    room_rows = [
        row for row in rows
        if row["room_correct"] is not None
    ]

    metrics = [
        (
            "Surface accuracy",
            sum(row["surface_correct"] for row in surface_rows),
            len(surface_rows)
        ),
        (
            "Room accuracy",
            sum(row["room_correct"] for row in room_rows),
            len(room_rows)
        ),
        (
            "Movement accuracy",
            sum(row["correct"] for row in movement_rows),
            len(movement_rows)
        ),
        (
            "Final surface",
            sum(row["surface_correct"] for row in final_rows),
            len(final_rows)
        ),
        (
            "Last verified clip",
            sum(
                row["video_matches_last_verified"]
                for row in final_rows
            ),
            len(final_rows)
        )
    ]

    # Save summary for the report
    summary = []

    for name, correct, total in metrics:
        summary.append({
            "metric": name,
            "correct": correct,
            "total": total,
            "accuracy_percent": (
                round(100 * correct / total, 1)
                if total else None
            )
        })

    save_csv(
        RESULTS_FOLDER / f"{experiment}_summary.csv",
        summary,
        ["metric", "correct", "total", "accuracy_percent"]
    )

    # Graph accuracy for each metric with available annotations
    graph_rows = [
        row for row in summary
        if row["accuracy_percent"] is not None
    ]

    if graph_rows:
        names = [row["metric"] for row in graph_rows]
        values = [row["accuracy_percent"] for row in graph_rows]

        plt.figure(figsize=(10, 5))
        plt.bar(names, values)
        plt.ylabel("Accuracy (%)")
        plt.ylim(0, 105)
        plt.title(f"Gemini {experiment.replace('_', ' ').title()} Tracking")
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        plt.savefig(
            RESULTS_FOLDER / f"{experiment}_accuracy.png",
            dpi=180
        )
        plt.close()

    print()
    print(f"{experiment} evaluation finished!")

    for row in summary:
        if row["accuracy_percent"] is None:
            print(f"{row['metric']}: Not enough annotations")
        else:
            print(
                f"{row['metric']}: "
                f"{row['correct']}/{row['total']} "
                f"({row['accuracy_percent']}%)"
            )

    print(f"Results saved to {RESULTS_FOLDER}")


def main():
    if not os.getenv("GEMINI_API_KEY"):
        print("API key required for new Gemini requests.")

    for experiment, videos in EXPERIMENTS.items():
        print()
        print(f"Starting experiment: {experiment}")

        truth, object_names = load_ground_truth(videos)

        result = ask_gemini(
            experiment,
            videos,
            object_names
        )

        evaluate(experiment, videos, truth, result)

    print()
    print("All new movement experiments finished!")


if __name__ == "__main__":
    main()
