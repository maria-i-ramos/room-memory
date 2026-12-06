# Gemini vs Room Memory: Tracking and Identity

## Scope

This report compares saved Gemini sequence results with documented Room Memory pipeline behavior. These are not identical experimental protocols.

## Gemini sequence metrics

| Experiment | Metric | Correct | Total | Accuracy |
|---|---|---:|---:|---:|
| cross_room | Surface accuracy | 9 | 11 | 81.8% |
| cross_room | Room accuracy | 0 | 11 | 0.0% |
| cross_room | Movement accuracy | 6 | 7 | 85.7% |
| cross_room | Final surface | 4 | 4 | 100.0% |
| cross_room | Last verified clip | 4 | 4 | 100.0% |
| third_room | Surface accuracy | 22 | 26 | 84.6% |
| third_room | Room accuracy | 0 | 26 | 0.0% |
| third_room | Movement accuracy | 15 | 17 | 88.2% |
| third_room | Final surface | 8 | 9 | 88.9% |
| third_room | Last verified clip | 9 | 9 | 100.0% |

These metrics compare verified sightings and change/no-change classifications. They do not establish persistent identity across sessions.

## Cross-room Gemini observations

| Video | Object | Verified surface | Gemini surface | Gemini visible |
|---|---|---|---|---|
| IMG_2367.MOV | glasses | white dresser | nightstand | True |
| IMG_2367.MOV | keys | bed |  | False |
| IMG_2367.MOV | original-bottle | desk | desk | True |
| IMG_2368.MOV | glasses | white dresser | dresser | True |
| IMG_2368.MOV | keys | desk | desk | True |
| IMG_2368.MOV | original-bottle | carpeted floor | floor | True |
| IMG_2369.MOV | glasses | white dresser | dresser | True |
| IMG_2369.MOV | keys | desk | desk | True |
| IMG_2369.MOV | original-bottle | carpeted floor | floor | True |
| IMG_2369.MOV | red-bottle | white dresser | dresser | True |
| IMG_2370.MOV | original-bottle |  |  | False |
| IMG_2370.MOV | red-bottle | desk | desk | True |

## Similar-object Gemini observations

| Video | Object | Verified surface | Gemini surface | Gemini visible |
|---|---|---|---|---|
| IMG_2652.MOV | third-room-red-bottle | dresser | dresser | True |
| IMG_2652.MOV | third-room-maroon-bottle | rug | floor | True |
| IMG_2652.MOV | third-room-dark-laptop | dresser | dresser | True |
| IMG_2653.MOV | third-room-red-bottle | mantel | mantel | True |
| IMG_2653.MOV | third-room-maroon-bottle | rug | floor | True |
| IMG_2653.MOV | third-room-dark-laptop | dresser | dresser | True |
| IMG_2654.MOV | third-room-red-bottle | rug | rug | True |
| IMG_2654.MOV | third-room-maroon-bottle | dresser | dresser | True |
| IMG_2654.MOV | third-room-dark-laptop | dresser | dresser | True |

## Roshni's documented pipeline findings

Source: repository CROSS_ROOM_RESULTS.md and EVALUATION.md.

- The original water bottle was retained as a review candidate in the cross-room clips; no automatic identity update was accepted.
- In IMG_2370, the red bottle did not pass the automatic-update threshold for the original bottle.
- The system nevertheless produced a misleading review suggestion for the original bottle.
- Adding a red-bottle competitor reference improved separation, but a false review candidate still occurred.
- In the third-room placement evaluation, both bottle identities shared the detector prompt 'bottle', creating ambiguity.

## Interpretation and limitations

- Gemini was given each sequence chronologically within a single request. This is not equivalent to maintaining a persistent object-memory database.
- Room Memory has explicit identity enrollment, review thresholds, and conservative update logic.
- Gemini room descriptions such as 'bedroom' do not establish identity of a particular room.
- A correct final surface does not establish correct physical identity across recordings.
- Last-verified-video matches are provisional when absence in later recordings is unverified.
- The YOLOE/SAM 3 raw outputs were not available in this Codespace, so these results do not constitute a paired identity accuracy test.

## Remaining evaluation

- A matched persistent-memory identity score.
- False automatic-update and false-review rates under a common test protocol.
- End-to-end application reliability and speed under comparable execution conditions.
