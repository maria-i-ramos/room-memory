# Where Did My Stuff Go?

Room Memory is a local web app that answers questions like **“Where are my glasses?”** Upload a short video, name the room, and search for an item. You’ll see a highlighted frame, the last known location, and earlier sightings across rooms.

[App screenshots and figures](https://github.com/maria-i-ramos/room-memory/tree/roshni-pipeline/outputs/) · [Two-bottle demo](FINAL_DEMO.md) · [Video collection](data/videos/) · [Gemini comparison](https://github.com/maria-i-ramos/room-memory/blob/main/GEMINI_VS_ROOM_MEMORY_COMBINED_DRAFT.md)

## How it works

- **Find objects.** The [Flask app](https://github.com/maria-i-ramos/room-memory/blob/roshni-pipeline/scripts/room_app.py) processes uploads in the background. YOLOE checks two frames per second, and [SQLite](https://github.com/maria-i-ramos/room-memory/blob/roshni-pipeline/src/visual_memory/room_index.py) stores sightings across uploads.
- **Estimate where they are.** The [pipeline](https://github.com/maria-i-ramos/room-memory/blob/roshni-pipeline/src/visual_memory/process.py) checks for consistent evidence across frames before reporting a location like “on the desk.” The [hybrid version](https://github.com/maria-i-ramos/room-memory/blob/roshni-pipeline/src/visual_memory/hybrid.py) uses YOLOE for belongings and SAM 3 for surfaces.
- **Tell similar items apart.** Save reference photos and give a bottle a name. The [item matcher](https://github.com/maria-i-ramos/room-memory/blob/roshni-pipeline/src/visual_memory/object_reid.py) compares new sightings with those photos using DINOv2 or CLIP. When saved items compete for a match, it automatically gives appearance and color histograms equal weight.
- **Keep the history accurate.** Rename rooms, correct a surface, or confirm or reject a possible match. An uncertain sighting stays available for review without replacing the last reliable location.

## Experiments and results

| Question | Where to look |
| --- | --- |
| Which models found objects and surfaces? | [Original YOLO baselines](PROJECT_GUIDE.md), [YOLOE](YOLOE_RESULTS.md), [FastSAM](FASTSAM_RESULTS.md), [SAM 3](SAM3_RESULTS.md) and [surface comparison figure](https://github.com/maria-i-ramos/room-memory/blob/roshni-pipeline/outputs/sam3_surface_comparison.png) |
| Could we follow an item as it moved? | [Movement analysis](https://github.com/maria-i-ramos/room-memory/blob/roshni-pipeline/src/visual_memory/movement.py), [cross-room tests](CROSS_ROOM_RESULTS.md) and [named-item results](REID_RESULTS.md) |
| Did color help distinguish two bottles? | [Red vs. maroon experiment](REID_ENCODER_COMPARISON.md), [evaluation code](scripts/evaluate_reid.py) and [bottle figure](https://github.com/maria-i-ramos/room-memory/blob/roshni-pipeline/outputs/Bottle_Reidentification_Figure.png) |
| How did Gemini compare? | [Comparison report](https://github.com/maria-i-ramos/room-memory/blob/main/COMPARISON_REPORT.md), [experiment scripts](https://github.com/maria-i-ramos/room-memory/tree/main/room-memory-github-upload/scripts) and [results and graphs](https://github.com/maria-i-ramos/room-memory/tree/main/room-memory-github-upload/results) on `main` |
| How did we score the results? | [Video checklists](data/checklists/), [placement and surface scoring](EVALUATION.md), [surface labeling tool](scripts/surface_labeler.html) and [tests](tests/) |

On the original six videos, adding SAM 3 to YOLOE reduced incorrect placements from **three to one**. Both versions got **16 of 39** placements right. The hybrid version left more unanswered. Gemini got **38 of 39** right under a different scoring procedure, so the comparison is preliminary.

In a separate test where the model had to choose between two bottles, CLIP identified **13 of 19** cropped images correctly. Adding color raised that to **18 of 19**. This small test did not measure DINOv2.

## Run the app locally

These steps use the [roshni-pipeline branch](https://github.com/maria-i-ramos/room-memory/tree/roshni-pipeline). On a Mac with Git and Python 3.10 or newer, run these commands from the repository root.

```bash
git switch roshni-pipeline
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[detection,web]'
.venv/bin/python scripts/room_app.py
```

Open [Room Memory](http://127.0.0.1:8000). The default app runs on CPU and supports category searches like “water bottle.” The first upload may download model weights. Uploads and sightings stay local.

To enable additional features, append the relevant flags to the last command.

| Feature | Flag |
| --- | --- |
| Named items with DINOv2 | `--reid-encoder dino` (downloads weights on first use) |
| Named items with CLIP | `--reid-weights weights/clip/ViT-B-32.pt` |
| SAM 3 surface detection | `--surface-model ~/Downloads/sam3.pt` |

See the [setup and replay guide](START_HERE.md) for model downloads and instructions to replay the six original movement videos and four cross-room videos. The [demo walkthrough](FINAL_DEMO.md) uses CLIP and saved detections.
