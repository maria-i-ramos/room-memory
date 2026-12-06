
import os
import json
import csv
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from google import genai


# Gemini settings
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")

VIDEO_NAMES = [
    "IMG_2133.MOV",
    "IMG_2134.MOV",
    "IMG_2135.MOV",
    "IMG_2136.MOV",
    "IMG_2137.MOV",
    "IMG_2138.MOV"
]

# Our videos might be in either project folder
VIDEO_FOLDERS = [
    Path("data/videos"),
    Path("../data/videos")
]

OUTPUT_FOLDER = Path("data/outputs/gemini") / MODEL / "movement"
RESULTS_FOLDER = Path("results/gemini_evaluation")

OUTPUT_FILE = OUTPUT_FOLDER / "six_video_sequence.json"

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)


# Stable names for the seven objects we're tracking
OBJECTS = {
    "glasses": "patterned eyeglasses",
    "remote": "remote control",
    "camera": "compact camera",
    "water_bottle": "water bottle",
    "card_holder": "card holder",
    "keys": "keys on patterned lanyard",
    "medicine_bottle": "medicine bottle"
}


# Roshni's verified observations from movement_review.md
#
# These are locations supported by specific frames.
# Missing entries mean we don't have a verified location
# for that object in that recording.
#
# They are NOT annotations of last-seen timestamps.

GROUND_TRUTH = {
    "glasses": {
        "IMG_2133.MOV": "desk",
        "IMG_2134.MOV": "bed",
        "IMG_2135.MOV": "bed",
        "IMG_2136.MOV": "dresser",
        "IMG_2138.MOV": "desk"
    },
    "remote": {
        "IMG_2133.MOV": "desk",
        "IMG_2134.MOV": "bed",
        "IMG_2137.MOV": "floor",
        "IMG_2138.MOV": "dresser"
    },
    "camera": {
        "IMG_2133.MOV": "desk",
        "IMG_2136.MOV": "bed",
        "IMG_2137.MOV": "bed",
        "IMG_2138.MOV": "dresser"
    },
    "water_bottle": {
        "IMG_2133.MOV": "desk",
        "IMG_2135.MOV": "dresser",
        "IMG_2136.MOV": "bed",
        "IMG_2137.MOV": "bed"
    },
    "card_holder": {
        "IMG_2133.MOV": "desk",
        "IMG_2137.MOV": "floor",
        "IMG_2138.MOV": "bed"
    },
    "keys": {
        "IMG_2135.MOV": "bed",
        "IMG_2136.MOV": "dresser",
        "IMG_2138.MOV": "desk"
    },
    "medicine_bottle": {
        "IMG_2133.MOV": "desk",
        "IMG_2134.MOV": "desk",
        "IMG_2135.MOV": "desk",
        "IMG_2136.MOV": "desk",
        "IMG_2137.MOV": "desk",
        "IMG_2138.MOV": "desk"
    }
}


def find_video(filename):
    for folder in VIDEO_FOLDERS:
        path = folder / filename

        if path.exists():
            return path

    raise FileNotFoundError(f"Cannot find {filename}")


def normalize_surface(surface):
    if surface is None:
        return None

    text = str(surface).lower().strip()

    if "dresser" in text:
        return "dresser"

    if "desk" in text:
        return "desk"

    if "bed" in text:
        return "bed"

    if "floor" in text or "rug" in text or "carpet" in text:
        return "floor"

    return text


def upload_video(client, path):
    print(f"Uploading {path.name}...", flush=True)

    video = client.files.upload(file=str(path))

    while not video.state or video.state.name == "PROCESSING":
        print(f"Processing {path.name}...", flush=True)
        time.sleep(5)
        video = client.files.get(name=video.name)

    if video.state.name != "ACTIVE":
        raise RuntimeError(f"Video processing failed: {path.name}")

    return video


def run_gemini():
    # Don't accidentally pay for the same experiment twice
    if OUTPUT_FILE.exists():
        print("Existing Gemini result found. Using saved response.")

        with open(OUTPUT_FILE) as file:
            return json.load(file)

    client = genai.Client(
        http_options={"timeout": 180000}
    )

    start = time.time()
    contents = []

    # Label each recording so Gemini can distinguish them
    for index, filename in enumerate(VIDEO_NAMES, start=1):
        path = find_video(filename)
        uploaded = upload_video(client, path)

        contents.append(
            f"Recording {index}: {filename}"
        )
        contents.append(uploaded)

    prompt = """
    We are testing object memory across six room recordings.

    The six videos above are in chronological order.

    Your task is to track the SAME physical objects across
    the recordings, even when they change locations.

    Track these seven objects:
    - glasses: patterned eyeglasses
    - remote: remote control
    - camera: compact camera
    - water_bottle: water bottle
    - card_holder: card holder
    - keys: keys on patterned lanyard
    - medicine_bottle: medicine bottle

    PART 1: INDIVIDUAL RECORDINGS

    For each of the six recordings, examine all seven objects.

    For every object, report:
    - object_id: use the exact ID from the list above
    - visible: true if you can clearly see it, false if
      you cannot see it, or null if you are unsure
    - surface: desk, bed, white dresser, floor, etc.
    - location: more detailed description if possible

    If an object is not visible, use null for surface.
    Not seeing an object does NOT prove it is absent.

    Base each recording's observations only on that recording.
    Do not copy a location from an earlier video.

    PART 2: FINAL OBJECT MEMORY

    After analyzing all six recordings, report the last
    location where you actually saw each object.

    For every object, report:
    - object_id
    - last_seen_video
    - final_surface
    - final_location
    - confidence: low, medium, or high

    Do not assume objects stay where they were last seen
    if the video provides evidence that they moved.

    PART 3: MOVEMENT SUMMARY

    Describe the location changes you observed for each
    object across the recordings.

    Include objects that stayed in the same location.

    Do not invent intermediate movements.
    You may describe a change in placement across two clips
    without claiming to have seen the physical movement.

    RETURN ONLY VALID JSON:

    {
      "recordings": [
        {
          "video": "IMG_2133.MOV",
          "objects": [
            {
              "object_id": "glasses",
              "visible": null,
              "surface": null,
              "location": null
            }
          ]
        }
      ],
      "final_locations": [
        {
          "object_id": "glasses",
          "last_seen_video": null,
          "final_surface": null,
          "final_location": null,
          "confidence": "low"
        }
      ],
      "movement_summary": [
        {
          "object_id": "glasses",
          "changes": [],
          "explanation": ""
        }
      ]
    }

    The JSON example describes the format only.
    Fill in predictions from the videos.

    Include all six recordings and all seven objects
    in each recording and final_locations.
    """

    contents.append(prompt)

    response = None

    for attempt in range(3):
        try:
            print(
                f"Asking {MODEL}: attempt {attempt + 1}/3",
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

            # A daily quota error won't be fixed by short retries
            if code == 429 and (
                "per day" in message
                or "per_day" in message
                or "daily" in message
            ):
                raise RuntimeError(
                    "Daily Gemini quota exhausted. "
                    "The experiment was not completed."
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
        raise ValueError("Gemini did not return a JSON object.")

    results = {
        "model": MODEL,
        "videos": VIDEO_NAMES,
        "prompt": prompt,
        "predictions": predictions,
        "runtime_seconds": round(time.time() - start, 2)
    }

    with open(OUTPUT_FILE, "w") as file:
        json.dump(results, file, indent=2)

    print(f"Saved Gemini predictions to {OUTPUT_FILE}")

    return results


def evaluate(results):
    predictions = results["predictions"]

    # Organize Gemini's predictions by video and object
    predicted_locations = {}

    for recording in predictions.get("recordings", []):
        video = recording.get("video")

        for obj in recording.get("objects", []):
            object_id = obj.get("object_id")
            predicted_locations[(video, object_id)] = obj

    rows = []

    for object_id, observations in GROUND_TRUTH.items():
        for video, true_surface in observations.items():
            prediction = predicted_locations.get(
                (video, object_id), {}
            )

            visible = prediction.get("visible")
            predicted_surface = prediction.get("surface")

            correct = (
                visible is True
                and normalize_surface(predicted_surface)
                == normalize_surface(true_surface)
            )

            rows.append({
                "video": video,
                "object": OBJECTS[object_id],
                "ground_truth_surface": true_surface,
                "gemini_surface": predicted_surface,
                "gemini_visible": visible,
                "correct": correct
            })

    # Save individual observation comparisons
    csv_path = RESULTS_FOLDER / "six_video_observations.csv"

    with open(csv_path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "video",
                "object",
                "ground_truth_surface",
                "gemini_surface",
                "gemini_visible",
                "correct"
            ]
        )
        writer.writeheader()
        writer.writerows(rows)

    # GRAPH 1: Per-object verified location accuracy
    names = []
    accuracies = []

    for object_id, name in OBJECTS.items():
        object_rows = [
            row for row in rows if row["object"] == name
        ]

        if not object_rows:
            continue

        accuracy = (
            sum(row["correct"] for row in object_rows)
            / len(object_rows) * 100
        )

        names.append(name)
        accuracies.append(accuracy)

    plt.figure(figsize=(10, 5))
    plt.barh(names, accuracies)
    plt.xlabel("Correct Verified Locations (%)")
    plt.xlim(0, 105)
    plt.title("Gemini: Six-Video Object Location Accuracy")
    plt.tight_layout()
    plt.savefig(
        RESULTS_FOLDER / "six_video_location_accuracy.png",
        dpi=180
    )
    plt.close()

    # Evaluate Gemini's final remembered location
    final_predictions = {}

    for obj in predictions.get("final_locations", []):
        final_predictions[obj.get("object_id")] = obj

    final_rows = []

    for object_id, observations in GROUND_TRUTH.items():
        # The last confirmed sighting in chronological order
        last_video = next(
            video for video in reversed(VIDEO_NAMES)
            if video in observations
        )

        true_surface = observations[last_video]
        prediction = final_predictions.get(object_id, {})

        predicted_surface = prediction.get("final_surface")
        predicted_video = prediction.get("last_seen_video")

        # Location and clip identity are evaluated separately
        surface_correct = (
            normalize_surface(predicted_surface)
            == normalize_surface(true_surface)
        )

        video_correct = predicted_video == last_video

        final_rows.append({
            "object": OBJECTS[object_id],
            "ground_truth_last_verified_video": last_video,
            "gemini_last_seen_video": predicted_video,
            "ground_truth_surface": true_surface,
            "gemini_final_surface": predicted_surface,
            "surface_correct": surface_correct,
            "video_correct": video_correct
        })

    final_path = RESULTS_FOLDER / "six_video_final_memory.csv"

    with open(final_path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(final_rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(final_rows)

    # GRAPH 2: Final location and last-seen clip accuracy
    surface_correct = sum(
        row["surface_correct"] for row in final_rows
    )

    video_correct = sum(
        row["video_correct"] for row in final_rows
    )

    total_objects = len(final_rows)

    plt.figure(figsize=(8, 5))
    plt.bar(
        ["Final Surface", "Last-Seen Recording"],
        [
            100 * surface_correct / total_objects,
            100 * video_correct / total_objects
        ]
    )
    plt.ylabel("Accuracy (%)")
    plt.ylim(0, 105)
    plt.title("Gemini: Final Object Memory Accuracy")
    plt.tight_layout()
    plt.savefig(
        RESULTS_FOLDER / "six_video_final_memory.png",
        dpi=180
    )
    plt.close()

    total_correct = sum(row["correct"] for row in rows)

    print()
    print("Six-video evaluation finished!")
    print(
        f"Verified location observations: "
        f"{total_correct}/{len(rows)} correct"
    )
    print(
        f"Final surfaces: "
        f"{surface_correct}/{total_objects} correct"
    )
    print(
        f"Last-seen recordings: "
        f"{video_correct}/{total_objects} correct"
    )
    print(f"Saved graphs and CSV files to {RESULTS_FOLDER}")


def main():
    if not os.getenv("GEMINI_API_KEY") and not OUTPUT_FILE.exists():
        raise ValueError("GEMINI_API_KEY is missing")

    results = run_gemini()
    evaluate(results)


if __name__ == "__main__":
    main()
