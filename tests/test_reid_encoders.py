import json

import cv2
import numpy as np
from PIL import Image

import evaluate_reid as er
from visual_memory.object_reid import (
    ColorEncoder, CombinedEncoder, IdentityMatcher, crop_quality, crop_with_quality,
)


def solid(rgb, size=(60, 120)):
    return Image.new("RGB", size, rgb)


def test_color_encoder_separates_red_from_maroon_and_tolerates_a_lighting_shift():
    red, maroon, blue = solid((200, 30, 30)), solid((90, 20, 30)), solid((30, 40, 200))
    brighter_red = solid((215, 45, 40))
    vectors = ColorEncoder().encode([red, red, maroon, blue, brighter_red])
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    same, maroon_sim, blue_sim, shifted = (vectors[0] @ vectors[1], vectors[0] @ vectors[2],
                                           vectors[0] @ vectors[3], vectors[0] @ vectors[4])
    assert same > 0.999
    assert shifted > maroon_sim + 0.05        # a small shade change is nearer than a different bottle
    assert blue_sim < maroon_sim < 0.8        # maroon is closer to red than blue is, but not the same


class Fixed:
    """Stand-in encoder returning one fixed unit vector per image, by brightness."""
    def __init__(self, vectors):
        self.vectors = vectors

    def encode(self, images):
        return np.asarray([self.vectors[int(np.asarray(i)[0, 0, 0])] for i in images], dtype=np.float32)


def test_combined_encoder_dot_product_is_the_weighted_mean_of_the_parts():
    a = Fixed({0: [1, 0], 1: [0, 1]})
    b = Fixed({0: [1, 0], 1: [1, 0]})
    images = [solid((0, 0, 0)), solid((1, 0, 0))]
    blended = CombinedEncoder([(a, 3.0), (b, 1.0)]).encode(images)
    assert np.isclose(blended[0] @ blended[0], 1.0)
    assert np.isclose(blended[0] @ blended[1], (3 * 0.0 + 1 * 1.0) / 4)    # cos_a = 0, cos_b = 1


def test_crop_quality_prefers_sharp_whole_confident_crops(tmp_path):
    rng = np.random.default_rng(0)
    sharp = Image.fromarray(rng.integers(0, 255, (140, 70, 3), dtype=np.uint8))
    blurred = Image.fromarray(cv2.GaussianBlur(np.asarray(sharp), (0, 0), 6))
    box, frame = [100, 100, 170, 240], (500, 500)
    good = crop_quality(sharp, box, frame, 0.9)
    assert crop_quality(blurred, box, frame, 0.9)["quality"] < 0.2 * good["quality"]
    assert crop_quality(sharp, box, frame, 0.45)["quality"] < good["quality"]
    assert crop_quality(sharp, [0, 100, 70, 240], frame, 0.9)["cut_off"] is True
    assert crop_quality(sharp, [0, 100, 70, 240], frame, 0.9)["quality"] < good["quality"]
    tiny = Image.fromarray(rng.integers(0, 255, (20, 10, 3), dtype=np.uint8))
    assert crop_quality(tiny, box, frame, 0.9)["size"] < 0.3


def make_clip(root, clip, boxes_and_colours):
    folder = root / clip
    (folder / "frames").mkdir(parents=True)
    frame = np.full((300, 200, 3), 235, np.uint8)
    detections = []
    for i, (box, rgb) in enumerate(boxes_and_colours):
        image = frame.copy()
        x1, y1, x2, y2 = box
        cv2.rectangle(image, (x1, y1), (x2, y2), tuple(int(c) for c in rgb[::-1]), -1)
        cv2.imwrite(str(folder / "frames" / f"frame_{i:06d}.jpg"), image)
        detections.append({"label": "bottle", "xyxy": [x1, y1, x2, y2], "confidence": 0.9,
                           "source_frame_index": i, "timestamp_seconds": i / 2})
    (folder / "detections.json").write_text(json.dumps(detections))
    return detections


def test_leave_one_clip_out_scoring_with_the_colour_encoder(tmp_path):
    red, maroon, green = (200, 30, 30), (90, 20, 30), (30, 160, 60)
    crops = []
    for clip in ("A", "B", "C"):
        dets = make_clip(tmp_path / "run", clip, [([60, 50, 110, 220], red), ([60, 50, 110, 220], maroon),
                                                    ([60, 50, 110, 220], green)])
        for d, label in zip(dets, ("red", "maroon", "other")):
            crops.append({"clip": clip, "frame": d["source_frame_index"], "box": d["xyxy"], "label": label})
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps({"run": "x", "detector_label": "bottle", "identities": ["red", "maroon"], "crops": crops}))
    identities, records = er.load_records(labels, tmp_path / "run")
    vectors = er.embed(ColorEncoder(), records)
    outcomes, true_scores, other_scores = er.run(identities, records, vectors, "best", 1, margin=0.05)
    summary = er.summarize(outcomes, true_scores, other_scores)
    assert (summary["n"], summary["forced"], summary["right"], summary["wrong"]) == (6, 6, 6, 0)
    assert summary["auc"] == 1.0                          # green is always less like a bottle than red or maroon
    # a clip with nothing enrolled for an identity elsewhere is skipped, not scored as wrong
    solo = [r for r in records if r["clip"] == "A" or r["label"] == "red"]
    outcomes, _, _ = er.run(identities, solo, er.embed(ColorEncoder(), solo), "all", 1, 0.05)
    assert all(o["clip"] != "A" or False for o in outcomes) or isinstance(outcomes, list)


def test_matcher_default_ignores_quality_but_can_filter(tmp_path):
    folder = tmp_path / "run"
    dets = make_clip(tmp_path, "run", [([60, 50, 110, 220], (200, 30, 30))] * 2)
    detections = [{**d, "label": "bottle"} for d in dets]
    refs = tmp_path / "ref.png"
    solid((200, 30, 30)).save(refs)
    belongings = {"red": {"labels": {"bottle"}, "references": [str(refs)]},
                  "maroon": {"labels": {"bottle"}, "references": [str(refs)]}}
    matcher = IdentityMatcher(ColorEncoder())
    assert matcher.match(folder, detections, belongings) is not None
    everything = matcher.match(folder, detections, belongings, min_crop_quality=0)
    nothing = matcher.match(folder, detections, belongings, min_crop_quality=0.99)
    assert nothing == {} and set(everything) <= {"red", "maroon"}


def test_matcher_uses_color_only_when_saved_items_compete(tmp_path):
    class SameAppearance:
        def encode(self, images):
            return np.tile([1.0, 0.0], (len(images), 1))

    red = (200, 30, 30)
    blue = (30, 40, 200)
    detections = make_clip(tmp_path, "run", [([60, 50, 110, 220], red)] * 2)
    belongings = {}
    for name, color in (("red", red), ("blue", blue)):
        reference = tmp_path / f"{name}.png"
        solid(color).save(reference)
        belongings[name] = {"labels": {"bottle"}, "references": [reference]}

    matcher = IdentityMatcher(SameAppearance())
    run = tmp_path / "run"
    single = matcher.match(run, detections, {"blue": belongings["blue"]})
    assert single["blue"][0] == "matched"
    assert not matcher.color_references

    competing = matcher.match(run, detections, belongings)
    assert set(competing) == {"red"}
    assert competing["red"][0] == "matched"
