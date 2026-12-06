# Room Memory vs. Gemini — Completed Placement Comparison

**Status:** Preliminary placement comparison completed; broader object-memory evaluation still in progress.  
**Model baseline:** Gemini 3.6 Flash, saved single-video identification predictions.  
**Pipeline comparisons:** YOLOE, YOLOE objects + SAM 3 surfaces, and SAM 3 as reported by Roshni in `EVALUATION.md`.  
**Datasets:** `IMG_2133–2138.MOV` (original room) and `IMG_2652–2654.MOV` (third room).

## Results: eligible supporting-surface placements

Each verified object-on-surface observation in a recording is one **placement**. The three outcomes are **correct** (predicted the ground-truth supporting surface), **wrong** (predicted a different surface), and **abstained** (no unambiguous, usable prediction). **Correct of all** is correct / (correct + wrong + abstained); **precision when answered** is correct / (correct + wrong). Counts, not only percentages, should be reported.

### Original six recordings — 39 placements

| System / run | Correct | Wrong | Abstained | Correct of all | Precision when answered |
|---|---:|---:|---:|---:|---:|
| Gemini 3.6 Flash (local re-scoring) | 38 | 0 | 1 | 97.4% | 100.0% (38/38) |
| YOLOE, simpler prompts (documented) | 16 | 3 | 20 | 41.0% | 84.2% (16/19) |
| YOLOE objects + SAM 3 surfaces (documented) | 16 | 1 | 22 | 41.0% | 94.1% (16/17) |
| SAM 3 alone (documented) | 20 | 0 | 19 | 51.3% | 100.0% (20/20) |

Gemini's one abstention was **keys on the dresser in `IMG_2137.MOV`**, not reported in its saved identification output. The 38 remaining checklist rows were matched by the comparison script to Gemini-reported object categories and surfaces. These matches have been reviewed in a terminal listing, **not independently checked against all video frames**.

### Third-room recordings — 20 eligible placements

| System / run | Correct | Wrong | Abstained | Correct of all | Precision when answered |
|---|---:|---:|---:|---:|---:|
| Gemini 3.6 Flash (local re-scoring) | 8 | 0 | 12 | 40.0% | 100.0% (8/8) |
| YOLOE (documented) | 5 | 4 | 11 | 25.0% | 55.6% (5/9) |
| YOLOE objects + SAM 3 surfaces (documented) | 5 | 0 | 15 | 25.0% | 100.0% (5/5) |

Roshni's third-room evaluation only scores placements on **desk, dresser, or rug**. Three chair and three mantel placements are excluded; one absent-object annotation is excluded. Gemini's third-room abstentions break down as **six objects not reported**, **three ambiguous water-bottle identities**, and **three ambiguous laptop identities**. The original checklist describes the dark laptop on the dresser, but the scene also contains a silver laptop; a generic model output is therefore not enough to establish which laptop was detected.

## Method and provenance

- **Ground truth:** Roshni's `data/checklists/IMG_*_objects.json` files, with recording-group context in `data/checklists/roshni_checklists.md` and `movement_review.md`.
- **Gemini predictions:** `room-memory-github-upload/data/outputs/gemini/gemini-3.6-flash/identification/IMG_*.json`.
- **Gemini scoring implementation:** `room-memory-github-upload/scripts/compare_gemini_placements.py`.
- **Detailed Gemini rows:** `room-memory-github-upload/results/gemini_vs_pipeline/gemini_placement_details.csv`.
- **Summary comparison CSV:** `room-memory-github-upload/results/gemini_vs_pipeline/placement_comparison.csv`.
- **YOLOE/SAM 3 counts:** Transcribed from the existing `EVALUATION.md`. They were **not recomputed from the advanced pipeline's raw predictions**, which were absent from the current Codespace under the referenced `data/outputs/movement-*` and `data/outputs/new-*` directories.
- **Dataset eligibility:** 39 original-six checklist placements; 20 third-room placements on supported surfaces. Equal totals do **not** by themselves prove identical scoring semantics or perfect one-to-one alignment of placement rows.

The Gemini scorer normalizes object categories (e.g., compact camera/digital camera; card holder/wallet) and supporting-surface names, but preserves distinctions such as **desk vs. dresser** and **rug vs. floor**. It abstains when bottle or laptop identity is ambiguous. The pipeline's documented results apply its own detection and surface-voting rules, including abstentions. Consequently, this is a **preliminary aligned aggregate comparison**, not a fully paired re-scoring of all systems under a shared implementation.

## Interpretation

On the included checklist placements, Gemini has greater **correct-placement coverage** than the documented YOLOE/SAM 3 runs. The tested SAM 3 configurations tend to avoid wrong surface answers by abstaining more often. The third-room experiment illustrates the importance of distinguishing similarly looking objects; conservative identity matching reduces Gemini's answer coverage.

**Do not interpret these tables as proof that Gemini is better at persistent object memory overall.** Single-video placement, cross-video identity continuity, preserving verified memory, mistaken updates, and processing costs are distinct capabilities. The original six recordings also informed Roshni's pipeline design/tuning; these are not independent held-out estimates of broad generalization. Sample sizes are small. A later pipeline adjustment (including the same-region rule and floor prompts) may not be reflected in each documented comparison row.

## Completed work, separate from this placement comparison

Gemini has 33 saved single-video identification outputs and saved chronological movement experiments for the original six videos, cross-room `IMG_2367–2370`, and third room `IMG_2652–2654`. The new movement evaluations and their method notes are under `room-memory-github-upload/results/gemini_evaluation/new_movement/`. Their movement classification metrics are not directly comparable to the pipeline placement counts above.

## Not completed or not independently verified

- Paired **cross-room identity-tracking** comparison against Roshni's pipeline.
- **Persistent object memory** evaluation (including failure to overwrite a verified bottle identity and correct last-known-location retrieval).
- Unified **processing time, hardware, and API cost** comparison.
- Independently verified **last-visible timestamp accuracy**; the manual annotation queue was prepared but not verified.
- Fully paired evaluation on identical placement rows with both systems' raw per-placement predictions and reconciled scoring policy.

## Next work

1. Compare the cross-room identity and memory outcomes from `CROSS_ROOM_RESULTS.md` against Gemini's saved four-video sequence, reporting distinct metrics for identity, surface, and remembered last location.
2. Document hardware/runtime and inference/API cost assumptions before any cost claims.
3. If raw YOLOE/SAM 3 prediction outputs become available, perform a row-level paired comparison and investigate discrepancies.

**Reporting note:** Do not describe the timestamp annotations as verified ground truth, or room labels like “bedroom” as confirmed room identity.
