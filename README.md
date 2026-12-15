# Where Did My Stuff Go?

Room Memory is a local web app that answers questions like **“Where are my glasses?”** Upload a short video, name the room, and search for an item. You’ll see a highlighted frame, the last known location, and earlier sightings across rooms.

[App screenshots and figures](outputs/) · [Earlier two-bottle demo](FINAL_DEMO.md) · [Datasets](#datasets) · [Gemini comparison](https://github.com/maria-i-ramos/room-memory/blob/main/GEMINI_VS_ROOM_MEMORY_COMBINED_DRAFT.md)

## How we process a video

We use **DINOv2 as our only image encoder for matching named items**. YOLOE finds objects, and optional SAM 3 identifies surfaces. CLIP appears in earlier experiments and the archived demo instructions.

| Step | What happens | Code |
| --- | --- | --- |
| Upload | Flask queues the video for background processing. The worker normally runs a separate Python process. | [room_app.py](scripts/room_app.py), [run_baseline.py](scripts/run_baseline.py) |
| Sample | Read video metadata and extract two frames per second. | [process.py](src/visual_memory/process.py), [video.py](src/visual_memory/video.py), [frames.py](src/visual_memory/frames.py) |
| Detect | YOLOE finds objects using our prompts. When enabled, SAM 3 supplies surface masks for places like desks and beds. | [pipeline_config.py](src/visual_memory/pipeline_config.py), [detect.py](src/visual_memory/detect.py), [hybrid.py](src/visual_memory/hybrid.py) |
| Match | Compare each item with saved reference photos using DINOv2. When multiple saved items compete, appearance and color histograms get equal weight. | [object_reid.py](src/visual_memory/object_reid.py) |
| Remember and search | Combine sightings across frames, store them in SQLite, and show the latest reliable location and highlighted history. Users can rename rooms, correct locations, and review uncertain matches. | [last_seen.py](src/visual_memory/last_seen.py), [room_index.py](src/visual_memory/room_index.py), [search.py](src/visual_memory/search.py) |

## Datasets

| Collection | What’s included |
| --- | --- |
| [Shared videos](data/videos/) | 22 clips. IMG_2133–2138 show the original movement sequence, 2367–2370 cover two rooms, and 2652–2654 show the third room. The remaining clips are 4203, 4206–4207 and 4569–4574. |
| [Maria’s Gemini baseline videos](https://github.com/maria-i-ramos/room-memory/tree/main/room-memory-github-upload/data/videos/) | Nine additional files in `room-memory-github-upload/data/videos/` covering 0040, 0787, 4866, 4867, 4869, 4887, 4889, 4890 and 6256. |
| Videos at the repository root | [IMG_4884](https://github.com/maria-i-ramos/room-memory/blob/main/IMG_4884.mp4), [IMG_4885](https://github.com/maria-i-ramos/room-memory/blob/main/IMG_4885.mp4) and [IMG_4886](https://github.com/maria-i-ramos/room-memory/blob/main/IMG_4886.mp4). [IMG_0787](https://github.com/maria-i-ramos/room-memory/blob/main/IMG_0787.mp4) also appears in Maria’s folder. Count it once. |
| Labels | [Shared checklists](data/checklists/), [baseline checklists](https://github.com/maria-i-ramos/room-memory/tree/main/room-memory-github-upload/data/checklists/), [bottle identities](data/reid_labels/) and [surface labeling instructions](data/surface_labels/) |
| Saved predictions | [Pipeline outputs](data/outputs/), [Gemini responses](https://github.com/maria-i-ramos/room-memory/tree/main/room-memory-github-upload/data/outputs/gemini/) and [baseline evaluation tables and graphs](https://github.com/maria-i-ramos/room-memory/tree/main/room-memory-github-upload/results/) |

The [placement comparison](https://github.com/maria-i-ramos/room-memory/blob/main/COMPARISON_REPORT.md) uses the same six original videos and three third-room videos for both systems. Maria’s [Gemini scripts](https://github.com/maria-i-ramos/room-memory/tree/main/room-memory-github-upload/scripts/) also cover movement and memory tests.

## Experiments and results

| Question | Where to look |
| --- | --- |
| Which models found objects and surfaces? | [Original YOLO baselines](PROJECT_GUIDE.md), [YOLOE](YOLOE_RESULTS.md), [FastSAM](FASTSAM_RESULTS.md), [SAM 3](SAM3_RESULTS.md) and [surface comparison figure](outputs/sam3_surface_comparison.png) |
| Could we follow an item as it moved? | [Movement analysis](src/visual_memory/movement.py), [cross-room tests](CROSS_ROOM_RESULTS.md) and [named-item results](REID_RESULTS.md) |
| Did color help distinguish two bottles? | [Red vs. maroon experiment](REID_ENCODER_COMPARISON.md), [evaluation code](scripts/evaluate_reid.py) and [bottle figure](outputs/Bottle_Reidentification_Figure.png) |
| How did we score the results? | [Video checklists](data/checklists/), [placement and surface scoring](EVALUATION.md), [surface labeling tool](scripts/surface_labeler.html) and [tests](tests/) |

On the original six videos, adding SAM 3 to YOLOE reduced incorrect placements from **three to one**. Both versions got **16 of 39** placements right. The hybrid version left more unanswered. Gemini got **38 of 39** right under a different scoring procedure, so the comparison is preliminary.

In a separate test where the model had to choose between two bottles, CLIP identified **13 of 19** cropped images correctly. Adding color raised that to **18 of 19**. This small test did not measure DINOv2.

## Run the app with DINOv2

From the repository root on a Mac with Git and Python 3.10 or newer, run

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[detection,web]'
.venv/bin/python scripts/room_app.py --reid-encoder dino
```

Open [Room Memory](http://127.0.0.1:8000). Keep `--reid-encoder dino` in the launch command to enable named-item matching. Model weights download on first use. Uploads and sightings stay local.

For SAM 3 surfaces, add `--surface-model ~/Downloads/sam3.pt` to the last command after [downloading the checkpoint](START_HERE.md).
