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

   Placements on surfaces the detector has no prompt for (a carpeted floor, say) are skipped and counted separately, not scored as wrong.
5. Report correct, wrong and abstained as separate counts, with the interval.

## Hints that are not scored

The web app shows two things that are not placements and are not validated against any checklist:

- **"Worth a look" / "not seen there since".** When a located answer's surface appeared in at least `ABSENCE_MIN_SURFACE_FRAMES` frames of a *later recording of the same room* that has no sighting of the item at all, the app says so. It never changes or hides the saved answer. Detector recall is low (see the abstentions above), so a missed item looks the same as a moved one. Treat the hint as a prompt to go and look. Validating it needs clips where an item is known to have been removed from a surface that is still filmed.
- **Other moments in this recording.** Up to three more frames of the same sighting, at least one second apart.
