# Gemini Movement Evaluation Notes

Model: Gemini 3.6 Flash

## Method

Three recordings were supplied chronologically in each experiment. Gemini predicted object visibility, locations, last-seen recordings, and movement descriptions.

Predictions were compared against Roshni's ground-truth checklists. No ground-truth locations were included in the Gemini prompt.

## Validated metrics

### Cross Room

- Object detection coverage: 10/11 (90.9%)
- Supporting-surface accuracy: 9/11 (81.8%)
- End-to-end movement accuracy: 6/7 (85.7%)
- Movement accuracy when detected: 6/6 (100.0%)
- Final surface accuracy: 4/4 (100.0%)
- Last verified recording match: 4/4 (100.0%)

### Third Room

- Object detection coverage: 25/26 (96.2%)
- Supporting-surface accuracy: 22/26 (84.6%)
- End-to-end movement accuracy: 15/17 (88.2%)
- Movement accuracy when detected: 15/15 (100.0%)
- Final surface accuracy: 8/9 (88.9%)
- Last verified recording match: 9/9 (100.0%)

## Interpretation

**End-to-end movement accuracy** includes missing object observations as failures.

**Movement accuracy when detected** measures change/no-change classification only for transitions with a usable Gemini prediction at both endpoints.

A high conditional score does not mean exact location tracking was perfect, because a correct change/no-change classification does not require both predicted locations to match ground truth.

The reported movement transitions compare consecutive verified sightings. They do not establish that the physical motion was observed directly.

## Room identity limitation

Gemini used generic labels such as 'bedroom' for rooms identified in ground truth as 'Original room', 'Second room', and 'Third room'.

These generic descriptions cannot be mapped reliably to distinct physical rooms. Exact-label room accuracy was previously 0%, but physical room-identity accuracy remains unresolved and should not be presented as a verified 0% failure rate.

Room comparisons observed:

### cross_room

- Ground truth: 'Original room'; Gemini: ''
- Ground truth: 'Original room'; Gemini: 'bedroom'
- Ground truth: 'Second room'; Gemini: 'bedroom'

### third_room

- Ground truth: 'Third room (mantel, vanity desk, dresser, rug)'; Gemini: ''
- Ground truth: 'Third room (mantel, vanity desk, dresser, rug)'; Gemini: 'bedroom'

## Identified failure cases

- **cross_room / keys** (IMG_2367.MOV): Missed detection. Object verified present, but Gemini did not mark it visible.
- **cross_room / keys** (IMG_2367.MOV to IMG_2368.MOV): Movement blocked by missing observation. Ground truth moved: True; Gemini movement prediction unavailable.
- **third_room / remote** (IMG_2653.MOV): Missed detection. Object verified present, but Gemini did not mark it visible.
- **third_room / remote** (IMG_2652.MOV to IMG_2653.MOV): Movement blocked by missing observation. Ground truth moved: False; Gemini movement prediction unavailable.
- **third_room / remote** (IMG_2653.MOV to IMG_2654.MOV): Movement blocked by missing observation. Ground truth moved: True; Gemini movement prediction unavailable.

## Further limitations

- Last-verified-recording matches are not definitive last-visible-recording accuracy unless later recordings have been checked for object absence.
- Supporting-surface normalization merges some categories, such as rug, carpet, and floor, and some distinct dressers.
- Ground-truth completeness and stable object IDs should be checked before comparing against YOLO.
- The available cross-room experiment includes IMG_2367 through IMG_2369; IMG_2370 remains unavailable.
- These are small experiments. Scores should be interpreted with their correct/total counts rather than percentages alone.
