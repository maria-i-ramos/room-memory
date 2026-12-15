# Object placement checklists

The 13 recordings below use one checklist per clip, named `IMG_<number>_objects.json`.

| Recordings | Placement notes |
|---|---|
| IMG_2133–IMG_2138 | [Original room movement summary](movement_review.md) |
| IMG_2367–IMG_2370 | [Cross-room summary](cross_room_recordings.json) |
| IMG_2652–IMG_2654 | [Third-room changes by clip](#third-room-changes-by-clip) |

## Third-room changes by clip

| Object | [IMG_2652](IMG_2652_objects.json) | [IMG_2653](IMG_2653_objects.json) | [IMG_2654](IMG_2654_objects.json) |
|---|---|---|---|
| Red water bottle | Dresser | Moved to mantel | Moved to rug |
| Maroon water bottle | Rug | Stayed on rug | Moved to dresser |
| Remote control | Dresser | Stayed on dresser | Moved to rug |
| Eyeglasses | Recorded absent | First seen on mantel | Stayed on mantel |
| Dark laptop | Dresser | Stayed on dresser | Stayed on dresser |
| Camera | Desk | Stayed on desk | Stayed on desk |
| Teddy bear | Rug | Stayed on rug | Stayed on rug |
| Keys | Rug | Stayed on rug | Stayed on rug |
| Charger | Chair | Stayed on chair | Stayed on chair |

## Checklist fields

Each file records the video, recording set, room, and object observations. Every observation has the same core fields.

| Field | Meaning |
|---|---|
| `object`, `object_id` | Object label used by the detector and a stable identifier for the annotated item. IDs starting with `third-room-` identify items within that set. |
| `present` | `true` for confirmed presence, `false` for confirmed absence, or `null` when unverified. A missing object row supplies no annotation for that item. |
| `surface` | The annotated surface, or `null` if there is no confirmed placement. |
| `previous_verified_sighting` | The earlier video, room, and surface used for comparison, or `null` when no comparison is recorded. The third-room comparisons use only that set. |
| `change` | `moved`, `unchanged`, `first verified sighting`, `confirmed absent`, or `unverified`. An unchanged placement means the recorded room and surface agree. |
| `evidence` | Video timestamp and source frame index when annotated, otherwise `null`. |

Optional descriptions and notes retain details about the object or its placement. The third-room laptop row refers to the dark laptop on the dresser. The silver laptop is outside that annotation.
