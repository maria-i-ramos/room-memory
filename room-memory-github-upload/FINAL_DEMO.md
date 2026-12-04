# Room Memory final demo

Open [Original bottle in Room Memory](http://127.0.0.1:8001/?q=Original+bottle) after launching the app from the project directory.

```bash
.venv/bin/python scripts/room_app.py --port 8001 \
  --data-dir data/room-app/final-demo \
  --reid-weights ../weights/clip/ViT-B-32.pt
```

## Walkthrough

1. Show the original dark water bottle and the red bottle. Search **Original bottle**. The starting answer is the confirmed bed sighting in the original room from IMG_2137. Check the highlighted bottle together.
2. Open **Search the whole water bottle category**. In **Sighting history**, open IMG_2369 at 2.0s. The highlighted candidate is the red bottle, even though the original is visible elsewhere in the recording.
3. Return to **Original bottle** under **Remembered items**. Open IMG_2369 at 6.0s in its timeline. The candidate is the original bottle on the carpeted floor in the second room. Choose **Review item match** and **Confirm item and save photo**. Then open **Confirm or correct the location**, select **Floor**, and save. The answer becomes **Last confirmed on the floor in Second room**.
4. Show the later IMG_2370 recording, which contains only the red bottle. In this replay the named search proposes a different small object for review. Click **Not this item**. The second-room floor stays as the confirmed location.

## Comparison on the same four recordings

These are the states after indexing each recording in order, before the demo review actions. The starting condition is a verified bed sighting in IMG_2137 and two reference views of the original bottle. The test clips supplied no reference photos. The crops behind both searches were visually checked.

| New recording | Ground truth for the original bottle | Category search | Named-item search |
|---|---|---|---|
| IMG_2367 | Desk in the original room | Shows the original bottle without a surface answer. | Shows the original for review and keeps the confirmed bed sighting. |
| IMG_2368 | Carpeted floor in the second room | Shows the original bottle and incorrectly estimates the desk. | Shows the original for review and keeps the confirmed bed sighting. |
| IMG_2369 | Carpeted floor in the second room, with the red bottle also visible | The new candidate is the red bottle. The answer carries forward the prior desk estimate. | Shows the original for review and keeps the confirmed bed sighting. |
| IMG_2370 | Absent. The latest true sighting remains IMG_2369. | Updates the answer to a false detection on the desk. | Shows a false review candidate and keeps the confirmed bed sighting. |

The named search produced **three correct review candidates, one false review candidate, and zero automatic location updates** in this replay. The visible confirmation step is what advances the memory to the latest true location.

## Prepare a fresh copy for rehearsal

The setup uses saved YOLOE outputs and local CLIP weights. Use a new directory for each rehearsal so the earlier confirmed sighting and review candidates start in the same state.

```bash
.venv/bin/python scripts/prepare_final_demo.py --data-dir data/room-app/final-demo-rehearsal
```

Pass that directory to the launch command above. Check the IMG_2137 enrollment image before presenting. Each copy includes a local `comparison.json` with the current candidate, the located answer, and links to their evidence within that directory. The four cross-room clips can be processed again with [the replay instructions](START_HERE.md#replay-the-cross-room-recordings). To use those generated outputs, pass their parent folder with `--runs` and check the resulting candidates before presenting.
