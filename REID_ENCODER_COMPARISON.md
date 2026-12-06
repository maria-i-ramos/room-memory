# Re-identification: red vs maroon water bottle

Question: when the detector says "bottle", can the app tell which of two named bottles it is, or that it is neither?

## Setup
- Data: 46 detector boxes labelled `bottle` in the three third-room clips (IMG_2652/2653/2654, run `data/outputs/new-yoloe`): 10 red, 9 maroon, 26 other objects, plus crops marked unclear (dropped). Labels: `data/reid_labels/third_room_bottles.json`.
- Protocol: leave-one-clip-out. A clip's crops are scored against references taken only from the other two clips. Nothing is matched against a crop from its own clip.
- Margin gate: an answer is given only if the best identity leads the other by at least 0.05 (not tuned per encoder).
- Command: `python scripts/evaluate_reid.py --encoders color,clip,clip+color --details`

## Results (19 true crops, enrolling the best 3 per identity by crop quality)
| Encoder | Forced choice (95% CI) | Gated right / wrong / abstained | Distractor AUC |
|---|---|---|---|
| CLIP ViT-B/32 (current) | 13/19 = 68% (46–85%) | 4 / 1 / 14 | 0.76 |
| Colour only (Lab histogram) | 19/19 = 100% (83–100%) | 17 / 0 / 2 | 0.99 |
| CLIP + colour | 18/19 = 95% (75–99%) | 12 / 0 / 7 | 0.98 |
| DINOv2 | not run (needs a Hugging Face download; blocked here) | | |

## Crop selection
- Enrolling the best 3 crops by quality vs the first 3 vs all: no clear difference for colour (19/19 every time); CLIP 13 / 14 / 13 of 19; CLIP+colour 18 / 17 / 18 of 19. Quality-picked references abstain a little less for CLIP+colour (7 vs 6 to 10 abstentions), but the gaps are one or two crops.
- Judging only the best 50% of test crops removed the hardest cases (colour 16/16, CLIP+colour 16/16, but CLIP still 12/16). The filter helps by discarding blurry or cut-off crops, at the price of answering on fewer frames.

## What this does and does not show
- Colour separates these two bottles well; CLIP alone is close to chance-plus on them (68%, interval reaches 46%). Blending adds CLIP's help in telling bottles from other objects but did not beat colour alone here.
- 19 scored crops from three clips of one room, so the intervals are wide. One clip's lighting does not stand in for others. Colour will fail on two bottles of the same colour; that case is not tested.
- The blend halves the similarity scale, so a fixed 0.05 margin is stricter for it; its abstentions would fall with a margin calibrated for it.
- Crop-quality constants are a-priori heuristics (not fitted). `MIN_CROP_QUALITY` stays 0 (off), so the app's behaviour is unchanged.
- The crop labels were drafted by Claude from contact sheets and have not been checked by the owner.
