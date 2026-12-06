# Gemini vs. Room Memory: Bottle Identity Audit

## Overview

This audit examines whether Gemini 3.6 Flash correctly distinguishes and tracks physical water bottles across two chronological recording sequences.

The Gemini predictions were generated using all videos in each sequence together, with object identities supplied in the prompt.

## 1. Cross-Room Tracking

| Recording | Original Bottle | Red Bottle |
|---|---|---|
| IMG_2367 | Desk | Not visible |
| IMG_2368 | Floor | Not visible |
| IMG_2369 | Floor | Dresser |
| IMG_2370 | Not visible | Desk |

### Final remembered locations

- Original bottle: Floor, last seen in IMG_2369.MOV.
- Red bottle: Desk, last seen in IMG_2370.MOV.

Gemini maintained separate identities for the original and red bottles throughout the four recordings.

In IMG_2370, Gemini did not mistake the red bottle for the original bottle.

## 2. Third-Room Tracking

| Recording | Red Bottle | Maroon Bottle |
|---|---|---|
| IMG_2652 | Dresser | Floor |
| IMG_2653 | Mantel | Floor |
| IMG_2654 | Rug | Dresser |

### Final remembered locations

- Red bottle: Rug, last seen in IMG_2654.MOV.
- Maroon bottle: Dresser, last seen in IMG_2654.MOV.

Gemini maintained distinct identities for both bottles across the three recordings.

Note: Gemini labeled the maroon bottle's surface as "floor" in the first two recordings, while the ground truth specifies "rug." These are not equivalent under strict surface scoring.

## 3. Comparison with Room Memory

Roshni's CROSS_ROOM_RESULTS.md documents that Room Memory avoided automatically updating the original bottle's identity when the red bottle appeared.

However, it generated a misleading review candidate in IMG_2370.

The Room Memory pipeline uses enrolled object references, similarity thresholds, and conservative identity updates.

Gemini correctly distinguished the bottles in its sequence-level predictions, but it did not demonstrate persistence across independent sessions.

## 4. Important Limitations

- Gemini received the entire chronological sequence in one request.
- Gemini was supplied object identities in its prompt.
- Room Memory maintains a persistent database and processes recordings incrementally.
- Correct location predictions do not independently establish reliable long-term identity tracking.
- The two systems have not undergone an identical persistent-memory evaluation protocol.

## Conclusion

Gemini demonstrated correct bottle identity consistency across both tested sequences.

Room Memory demonstrated conservative identity-update behavior but produced a misleading review suggestion in the red-bottle-only test.

These findings are useful qualitative evidence, but do not establish that either system is superior at long-term persistent object memory.
