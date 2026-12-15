import json

from visual_memory.movement import estimate_placement, movement_history


def test_ambiguous_frame_cannot_veto_agreement_or_mask_a_clear_conflict(tmp_path):
    detections = [
        {"label": label, "xyxy": [5, 5, 8, 8] if label == "glasses" else [0, 0, 20, 20],
         "confidence": 0.9, "source_frame_index": frame, "timestamp_seconds": frame / 2}
        for frame, labels in enumerate([
            ["glasses", "bed"], ["glasses", "bed"],
            ["glasses", "glasses", "desk"], ["glasses", "desk"],
        ])
        for label in labels
    ]
    surfaces = {"bed", "desk"}
    estimate = estimate_placement(detections[:-2], tmp_path, "glasses", surfaces)
    assert estimate["location"] == "bed"
    assert estimate["supporting_frames"] == 2
    assert estimate["evidence"]["source_frame_index"] == 1

    conflict = estimate_placement(detections, tmp_path, "glasses", surfaces)
    assert "location" not in conflict

    weak_bed_evidence = [
        {**item, "confidence": 0.3} if item["source_frame_index"] in (0, 1)
        and item["label"] == "glasses" else item for item in detections[:-2]
    ]
    conflict = estimate_placement(weak_bed_evidence, tmp_path, "glasses", surfaces)
    assert conflict["status"] == "multiple matching objects"


def test_ordered_moves_retain_evidence_and_skip_uncertain_clips(tmp_path):
    folders = []
    for name, labels in [
        ("z", ["keys", "desk"]), ("y", []), ("x", ["keys", "bed", "desk"]),
        ("w", ["keys", "keys", "bed"]), ("v", ["keys", "bed"]), ("u", ["keys", "bed"]),
    ]:
        folder = tmp_path / name
        folder.mkdir()
        detections = [
            {"label": label, "xyxy": [5, 5, 8, 8] if label == "keys" else [0, 0, 20, 20],
             "confidence": 0.9, "source_frame_index": frame, "timestamp_seconds": frame / 2}
            for frame in range(2) for label in labels
        ]
        (folder / "detections.json").write_text(json.dumps(detections))
        folders.append(folder)
    result = movement_history(folders, "Keys", ["desk", "bed"])
    assert [s["status"] for s in result["sightings"]] == [
        "estimated", "object unseen", "location uncertain", "multiple matching objects",
        "estimated", "estimated",
    ]
    move, = result["possible_moves"]
    assert (move["from"], move["to"]) == ("desk", "bed")
    assert move["before"]["frame"] == str(folders[0] / "frames/frame_000001.jpg")
    assert move["after"]["frame"] == str(folders[4] / "frames/frame_000001.jpg")


def _detections(frames, box_for):
    return [{"label": label, "xyxy": box_for(label), "confidence": 0.9, "source_frame_index": i,
             "timestamp_seconds": i / 2}
            for i, labels in enumerate(frames) for label in labels]


def _box(label):
    return [5, 5, 8, 8] if label == "keys" else {"desk": [0, 0, 20, 20], "bed": [0, 0, 20, 20], "rug": [30, 30, 50, 50]}[label]


def test_uncertain_placements_say_why(tmp_path):
    def why(frames):
        result = estimate_placement(_detections(frames, _box), tmp_path, "keys", {"desk", "bed", "rug"})
        return result["status"], result.get("reason_code")

    # Disagreeing frames, a single supporting frame, a surface that is never under the object,
    # two surfaces claiming it at once, and an object seen only once.
    assert why([["keys", "desk"], ["keys", "bed"]]) == ("location uncertain", "frames_disagree")
    assert why([["keys", "desk"], ["keys"], ["keys"]]) == ("location uncertain", "surface_lost")
    assert why([["keys", "rug"], ["keys", "rug"]]) == ("location uncertain", "no_surface")
    assert why([["keys", "desk", "bed"], ["keys", "desk", "bed"]]) == ("location uncertain", "overlapping_surfaces")
    assert why([["keys", "desk"]]) == ("location uncertain", "seen_too_briefly")
    assert why([["desk"]]) == ("object unseen", "object_not_detected")
    assert why([["keys", "keys", "desk"], ["keys", "desk"]])[0] == "multiple matching objects"


def test_reason_does_not_change_the_answer(tmp_path):
    answer = estimate_placement(_detections([["keys", "desk"]] * 2, _box), tmp_path, "keys", {"desk"})
    assert answer["status"] == "estimated" and answer["location"] == "desk" and "reason" not in answer
    vote_counts = estimate_placement(_detections([["keys", "desk"], ["keys", "bed"]], _box), tmp_path, "keys", {"desk", "bed"})
    assert vote_counts["surface_votes"] == {"desk": 1, "bed": 1}


def test_floor_yields_to_bed_and_rug_but_not_to_a_desk(tmp_path):
    def boxes(label):
        return [5, 5, 8, 8] if label == "keys" else [0, 0, 100, 100]

    def answer(surface, others=(), floor_confidence=0.9):
        frames = [["keys", surface, *others]] * 2
        detections = _detections(frames, boxes)
        for detection in detections:
            if detection["label"] == "floor":
                detection["confidence"] = floor_confidence
        return estimate_placement(detections, tmp_path, "keys", {"desk", "bed", "rug", "floor", "dresser"})

    assert answer("floor")["location"] == "floor"                       # bare floor: floor wins
    assert answer("rug", ["floor"])["location"] == "rug"                # rug lies on the floor
    assert answer("bed", ["floor"])["location"] == "bed"
    assert answer("rug", ["floor"], floor_confidence=0.99)["location"] == "rug"
    assert answer("bed", ["floor"], floor_confidence=0.99)["location"] == "bed"
    both = answer("desk", ["floor"])                                     # a desk box over the floor: no silent pick
    assert both["status"] == "location uncertain" and both["reason_code"] == "overlapping_surfaces"
    assert "desk + floor" in both["reason"]


def test_a_stray_floor_frame_cannot_veto_other_surfaces(tmp_path):
    big = [0, 0, 100, 100]

    def estimate(frames):
        dets = []
        for i, labels in enumerate(frames):
            for label in labels:
                box = [5, 5, 8, 8] if label == "keys" else big
                dets.append({"label": label, "xyxy": box, "confidence": 0.9,
                             "source_frame_index": i, "timestamp_seconds": i / 2})
        return estimate_placement(dets, tmp_path, "keys", {"desk", "floor"})

    # keys have two frames on the desk and one where only the floor box covers them.
    assert estimate([["keys", "desk"], ["keys", "desk"], ["keys", "floor"]])["location"] == "desk"
    # floor alone still answers.
    assert estimate([["keys", "floor"]] * 2)["location"] == "floor"
    # one desk frame is still too few, so the clip abstains rather than trusting floor.
    result = estimate([["keys", "desk"], ["keys", "floor"], ["keys", "floor"]])
    assert result["status"] == "location uncertain"


def test_one_region_named_twice_goes_to_the_more_confident_label(tmp_path):
    def estimate(desk_conf, dresser_conf, dresser_box=(0, 0, 100, 100)):
        dets = []
        for i in range(2):
            dets += [
                {"label": "keys", "xyxy": [5, 5, 8, 8], "confidence": 0.9, "source_frame_index": i, "timestamp_seconds": i},
                {"label": "desk", "xyxy": [0, 0, 100, 100], "confidence": desk_conf, "source_frame_index": i, "timestamp_seconds": i},
                {"label": "dresser", "xyxy": list(dresser_box), "confidence": dresser_conf, "source_frame_index": i, "timestamp_seconds": i},
            ]
        return estimate_placement(dets, tmp_path, "keys", {"desk", "dresser"})

    assert estimate(0.97, 0.88)["location"] == "desk"          # same box: the more confident label wins
    assert estimate(0.80, 0.95)["location"] == "dresser"
    tie = estimate(0.9, 0.9)                                    # same box and same confidence: no guess
    assert tie["reason_code"] == "overlapping_surfaces"
    different = estimate(0.97, 0.88, dresser_box=(0, 0, 100, 60))   # genuinely different regions: both stay
    assert different["reason_code"] == "overlapping_surfaces"
