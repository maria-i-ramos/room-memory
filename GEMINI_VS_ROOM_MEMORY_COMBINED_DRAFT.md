# Gemini vs. Room Memory — consolidated evaluation (draft)

**Status:** Existing analyses consolidated. New incremental baseline and strictly matched end-to-end runtime tests are **not yet run**. The test runner `finish_comparison.py` generates the updated final report when those outputs exist.

## 1. Experimental setups

- **Gemini 3.6 Flash, initial baseline:** independent single-video identification and all-videos-at-once sequence prompts. Those experiments were saved to the project repository.
- **Room Memory:** YOLOE object detection, optional SAM 3 surfaces, CLIP named-item matching, user confirmation, and a persistent SQLite sightings database.
- **Caution:** The original sequence baseline had the whole set of videos at once, whereas Room Memory sees new uploads incrementally. An apples-to-apples incremental Gemini baseline is the main remaining experiment. The new runner feeds one recording at a time with the model's previous *text memory only*.

## 2. Placement accuracy — preliminary and method-dependent

| Dataset | Model | Correct | Wrong | Abstained | Correct of all | Precision if answered |
|---|---|---:|---:|---:|---:|---:|
| Original six, 39 placements | Gemini 3.6 Flash | 38 | 0 | 1 | 97.4% | 100% |
| Original six, 39 placements | YOLOE simpler prompts | 16 | 3 | 20 | 41.0% | 84.2% |
| Original six, 39 placements | YOLOE + SAM 3 | 16 | 1 | 22 | 41.0% | 94.1% |
| Original six, 39 placements | SAM 3 alone | 20 | 0 | 19 | 51.3% | 100% |
| Third room, 20 eligible placements | Gemini 3.6 Flash | 8 | 0 | 12 | 40.0% | 100% |
| Third room, 20 eligible placements | YOLOE | 5 | 4 | 11 | 25.0% | 55.6% |
| Third room, 20 eligible placements | YOLOE + SAM 3 | 5 | 0 | 15 | 25.0% | 100% |

**Limitations:** The pipeline scores are drawn from `EVALUATION.md`; Gemini was rescored with a distinct object-matching procedure. Third-room mantel and chair placements were excluded to match the pipeline's supported surface categories. The original room was used in pipeline development. These are not independent, identical-protocol generalization estimates.

## 3. Gemini all-videos-at-once sequence experiments

| Metric | Cross-room 4 videos | Third-room 3 videos |
|---|---:|---:|
| Surface accuracy | 9/11 (81.8%) | 22/26 (84.6%) |
| End-to-end change/no-change accuracy | 6/7 (85.7%) | 15/17 (88.2%) |
| Final verified surface | 4/4 | 8/9 |
| Last verified recording | 4/4 | 9/9 |

Gemini kept the original dark and red water bottles distinct in the cross-room sequence and the red and maroon bottles distinct in the third-room sequence. In the first two third-room clips Gemini described the maroon bottle's rug as **floor**; this is not counted as a strict surface match. Generic `bedroom` labels did not prove the identity of a particular room.

These were sequence-wide prompts, not a test of memory retained over independent uploads. Movement accuracy tests the direction of a change/no-change decision, and can be correct even if an endpoint was localized incorrectly.

## 4. Room Memory identity and update reliability

Roshni's `FINAL_DEMO.md` describes **three correct review candidates and one false review candidate** for the named original bottle across the four cross-room clips, with **zero automatic updates** in that replay. In the red-only last recording the app preserved its older confirmed location rather than accepting the red bottle as the original; however, it still suggested a false review candidate. This explicitly separates the reliability of an automatically updated answer from the reliability of suggestions shown for review.

`REID_RESULTS.md` describes 13 inspected object crops: YOLOE label mapping gave 8 correct / 5 wrong; CLIP with multiple references gave 10 correct / 0 wrong / 3 abstentions. These are **crop identity matches, not the same unit as a per-video Gemini memory score**.

## 5. Remaining experiments (not yet measured)

1. **Incremental Gemini memory:** Run original-six, four cross-room and three third-room videos, with one video per call and only the prior text memory passed forward. Score positive sighting surfaces, explicitly verified absences, false identity updates, and final memory after each clip. Requires new Gemini calls and access to videos in Codespaces.
2. **Direct paired end-to-end memory comparison:** Current pipeline documentation provides useful but differently structured results; its raw saved runs are not on the working Codespace. Without paired output at the same checkpoints we should not claim a single head-to-head memory accuracy percentage.
3. **Comparable runtime/cost:** Gemini upload plus inference can be timed by the new runner, but Roshni's documented CPU/M3 pipeline measurements differ in hardware and timing boundaries. A matched runtime or monetary comparison remains unestablished.
4. **Exact last-visible timestamps:** Intentionally not scored because there are no independent timestamp annotations; the incomplete sample is excluded.

## 6. Overall conclusion

Gemini performed strongly on the original six-video **placement** benchmark, and its all-at-once sequence outputs correctly distinguished the named water bottles. Room Memory implements a persistent, reviewable database and a safeguard against automatically overwriting verified item locations from uncertain matches. A definitive claim about which system performs better at *incremental long-term object memory* depends on the remaining matched test evidence; neither reported placement figures nor within-sequence Gemini accuracy resolves it.

## 7. Project evidence

- `room-memory-github-upload/results/gemini_vs_pipeline/placement_comparison.csv`
- `room-memory-github-upload/results/gemini_vs_pipeline/gemini_placement_details.csv`
- `room-memory-github-upload/results/gemini_vs_pipeline/sequence_tracking_details.csv`
- `room-memory-github-upload/results/gemini_vs_pipeline/BOTTLE_IDENTITY_AUDIT.md`
- `data/checklists/IMG_*_objects.json`
- `EVALUATION.md`, `FINAL_DEMO.md`, `CROSS_ROOM_RESULTS.md`, `REID_RESULTS.md`
