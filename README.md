# Where Did My Stuff Go?

Room Memory is a local web app for finding where you last saw a belonging. Upload a short room video, optionally label the room, then ask a question like **“Where are my glasses?”** The app shows the latest location estimate or confirmation, a highlighted frame, and a timeline of earlier sightings.

New uploads are sampled at two frames per second and processed in the background with **YOLOE**. The app stores sightings in **SQLite**. With optional **CLIP** matching, you can name a specific belonging and save reference photos. An uncertain match appears for review without replacing the last reliable location, and you can dismiss it with **Not this item**.

## Quick start

On a Mac, install **Python 3.10 or newer** and **Git**. From the repository root:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[detection,web]'
.venv/bin/python scripts/room_app.py
```

Open [Room Memory](http://127.0.0.1:8000). The install command brings in the Python dependencies, and the first upload can download the YOLOE checkpoint and its text encoder. The default pipeline runs on CPU. SQLite comes with Python, and SAM3 weights aren't required.

- [Enable CLIP matching for named belongings](START_HERE.md#remember-a-specific-belonging)
- [Set up and run the web app](START_HERE.md#run-room-memory-in-a-browser)
- [Replay the six original movement recordings](START_HERE.md#replay-the-six-original-movement-recordings)
- [Replay the four cross-room recordings](START_HERE.md#replay-the-cross-room-recordings)
- [Results so far](PROJECT_GUIDE.md#results-so-far)
- [Cross-room and red-bottle-only results](CROSS_ROOM_RESULTS.md)
- [Final demo walkthrough and side-by-side results](FINAL_DEMO.md)
- [How placements are scored, and what is not held out](EVALUATION.md)
- Surface detection can be scored on its own: outline surfaces with `scripts/surface_labeler.html`, then run `python scripts/evaluate_surfaces.py` (steps in [EVALUATION.md](EVALUATION.md))
- [Original YOLO baselines and later model comparisons](PROJECT_GUIDE.md)

The app runs locally for one user. It can search clips recorded in different rooms and displays the room name when one was provided. The repository includes the six original movement recordings, IMG_2133–IMG_2138. New uploads, generated evidence, model weights, and the SQLite database stay local.
