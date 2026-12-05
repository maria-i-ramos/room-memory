# Evaluation: how placements are scored, and what is not yet proven

Run everything below from this folder:

```bash
.venv/bin/python scripts/evaluate_placements.py                      # the 29 placements in the README
.venv/bin/python scripts/evaluate_placements.py --subset all --masks # every verified checklist placement
.venv/bin/python scripts/evaluate_placements.py --details            # one line per placement
```

## One unit, three outcomes

The unit is one verified placement: an object seen on a known surface in one clip, taken from `data/checklists/IMG_*_objects.json`. For each placement, the search over that clip's saved detections returns one of:

- **correct**: it named the verified surface.
- **wrong**: it named a different surface.
- **abstained**: it named no surface (object not detected, location uncertain, or several candidates).

For this app a wrong answer is worse than an abstention. A wrong "on the desk" sends someone to the wrong place, while an abstention only costs them a look at the highlighted frame. So each table gives the share of all placements answered correctly and, separately, the **precision when it answers**. Intervals are 95% Wilson intervals. They are wide, and they should be: these are small samples.

## Results on the six original clips (IMG_2133–IMG_2138)

The 29 placements are the ones listed in `data/checklists/movement_review.md`. The 39 include the ten that were checklist-annotated later. All 39 come from the same six clips.

| Placements | Method | Correct | Wrong | Abstained | Correct of all (95% CI) | Precision when it answers (95% CI) |
|---|---|---:|---:|---:|---|---|
| 29 | YOLOE, original prompts | 4 | 2 | 23 | 14% (5%–31%) | 67% (30%–90%) of 6 |
| 29 | YOLOE, simpler prompts | 10 | 3 | 16 | 34% (20%–53%) | 77% (50%–92%) of 13 |
| 29 | YOLOE, simpler prompts, mask-based surfaces | 9 | 2 | 18 | 31% (17%–49%) | 82% (52%–95%) of 11 |
| 29 | SAM 3 | 13 | 0 | 16 | 45% (28%–62%) | 100% (77%–100%) of 13 |
| 39 | YOLOE, original prompts | 8 | 2 | 29 | 21% (11%–36%) | 80% (49%–94%) of 10 |
| 39 | YOLOE, simpler prompts | 16 | 3 | 20 | 41% (27%–57%) | 84% (62%–94%) of 19 |
| 39 | YOLOE, simpler prompts, mask-based surfaces | 16 | 2 | 21 | 41% (27%–57%) | 89% (67%–97%) of 18 |
| 39 | SAM 3 | 20 | 0 | 19 | 51% (36%–66%) | 100% (84%–100%) of 20 |

The 10/29 and 13/29 figures in the README reproduce exactly. What the README did not say is that YOLOE gave three wrong answers and SAM 3 none.

**What the wrong answers are.** YOLOE's three wrong answers are two distinct mistakes, repeated across runs:

- The white rug is labelled `bed`, so the remote and the card holder on the rug in IMG_2137 are placed on the bed (two answers).
- The water bottle on the dresser in IMG_2135 is placed on the desk (one answer).

**Why a simple abstention rule does not help.** The obvious fix is to abstain when few frames agree. It does not work here: the wrong answers were supported by 3 to 6 frames, the same range as the correct ones (2 to 6). The surface detector is confidently wrong in a consistent way, so the remedies are better surface evidence (the existing `--surface-references` option, or a floor prompt) and the **Confirm or correct the location** step, not a threshold. I did not tune any threshold against this result.

## Why placements fail, split by cause

`evaluate_placements.py` prints, under the results table, what stopped each abstention. Each reason is also stored on the placement (`reason_code`, `reason`, and the per-surface frame counts in `surface_votes`). It never changes an answer.

| Reason | Whose problem |
|---|---|
| `object_not_detected`, `several_objects`, `seen_too_briefly` | the object detector, not the surface |
| `no_surface`, `overlapping_surfaces`, `colour_undecided`, `frames_disagree`, `surface_lost` | surface evidence |
| `outranked` | a competing detection of another object |

On the 29 placements with simpler prompts, 19 did not come out right: 10 were object-detection problems (7 never detected, 3 detected in under two frames), and 9 were surface problems (3 wrong answers, 2 disagreeing frames, 4 where the object was seen often enough but one surface was found in too few frames). So surface detection is about half of the failures, not most of them. Better surface evidence cannot recover the other half.

## YOLOE objects with SAM 3 surfaces

`scripts/merge_runs.py` combines two saved runs without detecting anything again, taking objects from one and desk, bed, dresser and rug from the other. `run_baseline.py --surface-model sam3.pt` does the same for a new clip in one command: YOLOE is asked for objects only, then SAM 3 runs on every sampled frame for the surface prompts only. SAM 3 has to see every frame because the placement test compares boxes frame by frame and the camera moves.

```bash
python scripts/merge_runs.py data/outputs/movement-yoloe-simple data/outputs/movement-sam3 data/outputs/movement-hybrid
python scripts/evaluate_placements.py --subset all
```

| Placements | Method | Correct | Wrong | Abstained | Precision when it answers (95% CI) |
|---|---|---:|---:|---:|---|
| 29 | YOLOE alone | 10 | 3 | 16 | 77% (50%–92%) of 13 |
| 29 | YOLOE objects + SAM 3 surfaces | 10 | 1 | 18 | 91% (62%–98%) of 11 |
| 29 | SAM 3 alone | 13 | 0 | 16 | 100% (77%–100%) of 13 |
| 39 | YOLOE alone | 16 | 3 | 20 | 84% (62%–94%) of 19 |
| 39 | YOLOE objects + SAM 3 surfaces | 16 | 1 | 22 | 94% (73%–99%) of 17 |
| 39 | SAM 3 alone | 20 | 0 | 19 | 100% (84%–100%) of 20 |

What it shows: SAM 3's surfaces remove two of YOLOE's three wrong answers (the rug placements) and turn two or three answers into abstentions, mostly because frames disagreed on the surface. It does not add correct answers, and SAM 3 alone still scores best. The intervals overlap heavily, all of it is on the clips the settings were chosen on, and the saved SAM 3 run used 11 prompts. Timing of a surfaces-only run (four prompts, M3 GPU) was later measured at about 10 seconds per frame (see the held-out section), not the 6 seconds first guessed: most of SAM 3's time is encoding each frame, so fewer prompts save little.

## First held-out result: a third room (IMG_2652-2654)

Three clips of a different room (white vanity desk, white dresser, patterned rug, a mantel and a chair), recorded after every setting here was frozen. The checklists (`data/checklists/IMG_2652-2654_objects.json`) were written from the owner's description and a look at the frames before any detector ran. They hold 26 placements; the 20 on desk, dresser or rug are scored, and the 6 on the mantel and the chair are skipped because the detector has no such surface. Objects move between clips (the two bottles, the remote). The detector was given `glasses, bottle, remote, camera, teddy bear, charger, keys, laptop` plus the five surfaces. Both bottle names map to the prompt `bottle`.

| Method (20 placements) | Correct | Wrong | Abstained | Correct of all (95% CI) | Precision when it answers (95% CI) |
|---|---:|---:|---:|---|---|
| YOLOE alone | 5 | 4 | 11 | 25% (11%–47%) | 56% (27%–81%) of 9 |
| YOLOE objects + SAM 3 surfaces | 5 | 0 | 15 | 25% (11%–47%) | 100% (57%–100%) of 5 |

```bash
python scripts/evaluate_placements.py --subset all --checklist-glob 'IMG_265*_objects.json' \
  --method yoloe=data/outputs/new-yoloe --method hybrid=data/outputs/new-hybrid \
  --aliases 'eyeglasses=glasses,red water bottle=bottle,maroon water bottle=bottle,remote control=remote' --details
```

What it shows:

- **YOLOE alone is worse here than on the six tuned clips** (precision 56% against 77-84%). All four wrong answers said "desk": the remote and the laptop on the dresser (three answers) and the maroon bottle on the rug. The white dresser was boxed only 1-2 times per clip while `desk` was boxed 7-12 times, and the desk box also covers the mantel. This is the same dresser-read-as-desk mistake seen on the tuned clips, so it is not specific to them.
- **SAM 3's surfaces removed all four wrong answers** and turned the remote and laptop on the dresser into correct answers. The total correct is still 5, because three camera-on-desk placements that YOLOE got right became abstentions (`overlapping_surfaces`: SAM 3's desk and dresser boxes both cover the camera).
- **Most remaining failures are objects, not surfaces.** Eight placements abstained because several objects matched the name (two bottles share a prompt, there are two laptops, the teddy bear was boxed twice in one clip), and three because the keys were never detected in any clip.
- **Small sample.** 5 answers is too few to claim 100%; the interval is 57%-100%. Treat this as the first untuned evidence that SAM 3's surfaces are safer, not as a measured accuracy.
- **Cost.** SAM 3 for the four surface prompts took 244 s (25 frames), 287 s (29 frames) and 226 s (19 frames) on an M3 GPU: about 10 seconds per frame, against about 10 seconds for YOLOE on a whole clip.
- **Not tested here:** the `floor` surface (nothing listed sits on bare carpet), bed placements, and the absence hint.

### Same region named twice (added after the third-room result)

SAM 3 boxed the vanity in IMG_2652-2654 twice with an identical box, as `desk` (about 0.95) and as `dresser` (about 0.92), so every object on it was "covered by two surfaces" and the placement abstained. The first idea, to prefer the smaller box, cannot work: the two boxes are the same size. The rule now in `movement.py` (`one_label_per_region`, `SAME_REGION_IOU = 0.9` in `pipeline_config.py`) is: if two differently labelled surfaces have boxes with IoU of at least 0.9 and different confidences, keep the more confident label; equal confidence still reports the overlap. It was chosen after seeing these clips, so these clips are no longer a clean test of it.

| Third room, YOLOE objects + SAM 3 surfaces | Correct | Wrong | Abstained |
|---|---:|---:|---:|
| Before the rule, all 20 | 5 | 0 | 15 |
| After the rule, all 20 | 5 | 0 | 15 |
| After the rule, without the three laptop rows (17) | 5 | 0 | 12 |
| YOLOE alone, without the three laptop rows (17) | 5 | 2 | 10 |

The totals did not move, but the answers did: the camera on the desk became correct in IMG_2653 and IMG_2654, while the laptop answers became abstentions. The reason is a gap in the checklist, not a detector error. The room has **two laptops**, a silver one on the desk and a dark one on the dresser, and the checklists list only the dark one. Before the rule, the desk frames abstained and left only the dresser frames to vote, which happened to match the checklist. Now the desk frames correctly vote `desk`, which disagrees with the dresser frames. With one prompt, `laptop`, the app cannot tell them apart, so the laptop rows are unreliable and are best set aside, as the last two rows do. Setting them aside after seeing the results is a post-hoc choice.

On the six tuned clips the rule changes one placement: YOLOE objects + SAM 3 surfaces goes from 16 / 1 / 22 to 17 / 1 / 21 of 39. YOLOE alone and SAM 3 alone are unchanged.

## The floor surface

`floor` is now a detector prompt and a surface the search can name, because objects lying on the carpet were being claimed by a desk box. It is a deliberately cautious fix:

- Floor yields to the bed and the rug (`FLOOR_YIELDS_TO` in `pipeline_config.py`): a floor box that also covers an object on either is not a competing answer.
- Against a desk or a dresser it does not yield. When both boxes cover the object the placement abstains (`overlapping_surfaces`) instead of silently choosing the desk. So the expected gain is fewer wrong answers and some placements on the floor answered correctly, not more answers overall.
- Floor is a last resort across the whole clip: if any other surface received a vote, floor votes are discarded. Without this, one frame where only a floor box covered the object cost two correct answers in the first floor run (29 placements: 10 correct became 9; 39 placements: 16 became 14). That rule was added after seeing that result, so the figures below are tuned on these clips.
- Saved runs made before this change have no floor detections, so their scores are unchanged.

To measure it, run the same prompts plus `floor` and score them next to the old run:

```bash
for id in 2133 2134 2135 2136 2137 2138; do
  .venv/bin/python scripts/run_baseline.py "data/videos/IMG_${id}.MOV" \
    --model yoloe-11l-seg.pt --out "data/outputs/movement-yoloe-floor/IMG_${id}" \
    --prompt glasses --prompt bottle --prompt remote --prompt camera \
    --prompt wallet --prompt key --prompt "pill bottle" \
    --prompt desk --prompt bed --prompt dresser --prompt rug --prompt floor || break
done
.venv/bin/python scripts/evaluate_placements.py --subset all --details
```

The six clips contain no checklist placement on a bare floor, so this run can only show whether adding `floor` costs correct answers or adds wrong ones on the desk, bed, dresser and rug. It cannot show that floor placements are found. That needs the new clips described below, with some objects left on the carpet.

## Scoring the surface detector on its own

The placement table can only test a surface when a verified object sits on it, so it has few data points and cannot tell a missed surface from a missed object. `scripts/evaluate_surfaces.py` compares the detector's desk, bed, dresser and rug regions with outlines you draw by hand, frame by frame.

1. List evenly spaced frames to outline (about 8 per clip, across at least three clips):
   `.venv/bin/python scripts/evaluate_surfaces.py --suggest 8 data/outputs/movement-yoloe-simple/IMG_2133`
2. Open `scripts/surface_labeler.html` in a browser, enter the clip name, open those frame images, and outline every visible surface (keys 1-5 choose desk, bed, dresser, rug, floor). Save the JSON into `data/surface_labels/`.
   Outline all visible surfaces on a frame, because a surface you leave out counts as not visible. Do not start from the detector's boxes: that copies its mistakes into the answer key.
3. Score:
   `.venv/bin/python scripts/evaluate_surfaces.py --details`

For each surface it reports how many outlines were found (a detection of the same label with IoU of at least 0.5, with a Wilson interval), the mean IoU, how many were **mistaken for another surface** (for example the rug detected as `bed`), how many were missed entirely, and how many detections matched nothing you outlined. Masks are used when the run saved polygons, boxes otherwise. Use it to compare surface changes before trying them on placements, and keep a separate set of frames for the final number so you are not tuning on what you report.

## What is and is not held out

None of these numbers is a held-out result. The thresholds in `pipeline_config.py` were chosen while looking at these clips and the cross-room clips (IMG_2367–IMG_2370), and the prompt wording was changed after seeing the first YOLOE run. All 39 placements come from the same six clips, from one person's rooms, so the figures describe this footage rather than rooms in general.

Frozen settings, all in `src/visual_memory/pipeline_config.py`:

| Setting | Value | Used for |
|---|---:|---|
| `MIN_DETECTION_CONFIDENCE` | 0.25 | detections below this are ignored |
| `MIN_SUPPORTING_FRAMES` | 2 | frames that must agree before a surface is "estimated" |
| `SURFACE_OVERLAP` | 0.8 | share of the object's box a surface box must cover |
| `MASK_SUPPORT_COVERAGE` | 0.6 | share of support points inside a surface mask |
| `SURFACE_REFERENCE_MIN_CONFIDENCE` | 0.5 | object confidence needed for a colour-reference surface check |
| `SAME_REGION_IOU` | 0.9 | two surface labels on nearly the same box count as one region |
| `REID_REVIEW_THRESHOLD` | 0.75 | CLIP similarity to offer a candidate for review |
| `REID_AUTO_MATCH_THRESHOLD` | 0.88 | similarity for an automatic match with one enrolled item |
| `REID_RUNNER_UP_MARGIN` | 0.08 | lead over the next-best enrolled item |
| `REID_MIN_MATCHING_FRAMES` | 2 | distinct frames needed to call a clip "matched" |
| `ABSENCE_MIN_SURFACE_FRAMES` | 3 | frames showing a surface before "not seen there since" is mentioned |
| `MAX_ALTERNATE_FRAMES`, `ALTERNATE_MIN_GAP_SECONDS` | 3, 1.0 | extra frames kept per sighting |

## How to get a held-out number

1. Freeze the settings above. Commit them. Change one only with a written reason added to this file.
2. Record new clips: at least three, on a different day or in different lighting, with every object left on a known surface (desk, bed, dresser or rug) and noted down. Aim for at least 20 placements, because with fewer the interval stays wider than the differences you want to measure.
3. Write each clip's checklist (`data/checklists/IMG_xxxx_objects.json`, same format as the existing ones) **before** running the detector.
4. Process the clips, then score them without touching any setting:

   ```bash
   .venv/bin/python scripts/evaluate_placements.py --subset all \
     --checklist-glob 'IMG_25*_objects.json' --method held-out=data/outputs/held-out \
     --aliases 'eyeglasses=glasses,card holder=wallet,keys=key,medicine bottle=pill bottle,water bottle=bottle,remote control=remote,compact camera=camera'
   ```

   Placements on surfaces the detector has no prompt for (a windowsill, say) are skipped and counted separately, not scored as wrong.
5. Report correct, wrong and abstained as separate counts, with the interval.

## Hints that are not scored

The web app shows two things that are not placements and are not validated against any checklist:

- **"Worth a look" / "not seen there since".** When a located answer's surface appeared in at least `ABSENCE_MIN_SURFACE_FRAMES` frames of a *later recording of the same room* that has no sighting of the item at all, the app says so. It never changes or hides the saved answer. Detector recall is low (see the abstentions above), so a missed item looks the same as a moved one. Treat the hint as a prompt to go and look. Validating it needs clips where an item is known to have been removed from a surface that is still filmed.
- **Other moments in this recording.** Up to three more frames of the same sighting, at least one second apart.
