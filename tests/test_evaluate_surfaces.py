import json

import numpy as np

import evaluate_surfaces as es

W, H = 100, 80
DESK = [[0, 0], [100, 0], [100, 40], [0, 40]]
BED = [[0, 40], [100, 40], [100, 80], [0, 80]]


def det(label, box, frame=0, confidence=0.9, polygon=None):
    item = {"label": label, "xyxy": box, "confidence": confidence, "source_frame_index": frame, "timestamp_seconds": 0}
    return {**item, "polygon": polygon} if polygon else item


def run(tmp_path, detections, clip="IMG_1"):
    folder = tmp_path / "run" / clip
    folder.mkdir(parents=True)
    (folder / "detections.json").write_text(json.dumps(detections))
    return tmp_path / "run"


def labels(*regions):
    return {"IMG_1": {"frame_000000.jpg": {"width": W, "height": H,
                                            "regions": [{"surface": s, "polygon": p} for s, p in regions]}}}


def test_iou_of_boxes_and_polygons():
    shape = (H, W)
    assert es.iou(es.raster(shape, DESK), es.raster(shape, [0, 0, 99, 39])) > 0.95
    assert es.iou(es.raster(shape, DESK), es.raster(shape, BED)) < 0.05


def test_found_missed_and_confused_regions_are_told_apart(tmp_path):
    root = run(tmp_path, [det("desk", [0, 0, 99, 39]),           # desk found
                           det("bed", [0, 40, 99, 79])])           # bed found
    result = es.score(root, labels(("desk", DESK), ("bed", BED)))
    assert [r["found"] for r in result["regions"]] == [True, True]
    assert result["false_detections"] == []

    # The rug region is detected, but as "bed": a confusion, not a miss.
    root = run(tmp_path / "b", [det("bed", [0, 40, 99, 79])])
    result = es.score(root, labels(("rug", BED)))
    region, = result["regions"]
    assert not region["found"] and region["mistaken_for"] == "bed"
    assert es.summarize(result)["rug"]["mistaken_for"] == {"bed": 1}

    # Nothing detected at all: a plain miss.
    root = run(tmp_path / "c", [])
    summary = es.summarize(es.score(root, labels(("desk", DESK))))
    assert summary["desk"]["missed_entirely"] == 1 and summary["desk"]["found"] == 0


def test_detection_nobody_outlined_is_a_false_detection(tmp_path):
    root = run(tmp_path, [det("desk", [0, 0, 99, 39]), det("dresser", [0, 40, 99, 79], confidence=0.6)])
    result = es.score(root, labels(("desk", DESK)))
    assert [(f["surface"], f["confidence"]) for f in result["false_detections"]] == [("dresser", 0.6)]
    assert es.summarize(result)["desk"]["false_detections"] == 0


def test_mask_polygon_is_used_when_present_and_low_confidence_ignored(tmp_path):
    # The box covers the whole frame but the mask only the top half: IoU should follow the mask.
    root = run(tmp_path, [det("desk", [0, 0, 100, 80], polygon=DESK),
                          det("bed", [0, 40, 99, 79], confidence=0.1)])
    result = es.score(root, labels(("desk", DESK), ("bed", BED)))
    desk, bed = result["regions"]
    assert desk["iou"] > 0.95
    assert not bed["found"]            # the only bed detection is under the confidence floor


def test_suggested_frames_are_evenly_spaced(tmp_path):
    frames = tmp_path / "frames"
    frames.mkdir()
    for i in range(21):
        (frames / f"frame_{i:06d}.jpg").write_bytes(b"x")
    assert es.suggest(tmp_path, 3) == ["frame_000000.jpg", "frame_000010.jpg", "frame_000020.jpg"]
    assert len(es.suggest(tmp_path, 99)) == 21


def test_labels_load_by_clip(tmp_path):
    (tmp_path / "IMG_9.json").write_text(json.dumps({"clip": "IMG_9", "frames": {"frame_000001.jpg": {"width": 1, "height": 1, "regions": []}}}))
    assert list(es.load_labels(tmp_path)) == ["IMG_9"]
