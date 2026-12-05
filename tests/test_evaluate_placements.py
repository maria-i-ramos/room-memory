import pytest

import evaluate_placements as ev
from conftest import PROJECT, write_run

ON = lambda surface: [("glasses", 0.9), (surface, 0.9)]


def test_wilson_interval_is_sane():
    assert ev.wilson(0, 0) == (0.0, 0.0)
    low, high = ev.wilson(10, 29)
    assert 0.19 < low < 0.20 and 0.52 < high < 0.54  # the README's 10/29
    assert ev.wilson(0, 5)[0] == 0.0 and ev.wilson(5, 5)[1] == 1.0
    assert ev.wilson(13, 13)[0] > 0.7  # a perfect record on 13 answers still leaves real doubt


def test_each_outcome_is_scored_separately(tmp_path):
    write_run(tmp_path / "IMG_2133", [ON("desk")] * 3)                   # right surface
    write_run(tmp_path / "IMG_2134", [ON("bed")] * 3)                    # wrong surface
    write_run(tmp_path / "IMG_2135", [[("desk", 0.9)]] * 3)              # nothing detected
    write_run(tmp_path / "IMG_2136", [ON("desk"), [("desk", 0.9)]])      # one frame only: uncertain
    truth = [{"clip": f"IMG_{n}", "object": "eyeglasses", "surface": "desk"} for n in (2133, 2134, 2135, 2136)]
    outcomes = ev.score(tmp_path, {"eyeglasses": "glasses"}, truth)
    assert [o["outcome"] for o in outcomes] == ["correct", "wrong", "abstained", "abstained"]
    assert [o["detail"] for o in outcomes][2:] == ["no detection", "location uncertain"]
    summary = ev.summarize(outcomes)
    assert (summary["correct"], summary["wrong"], summary["abstained"]) == (1, 1, 2)
    assert summary["answered_precision"] == 0.5 and summary["coverage"] == 0.5
    assert "| 4 | 1 | 1 | 2 |" in ev.table({"synthetic": outcomes})


@pytest.mark.skipif(not ev.REVIEW_TABLE.is_file(), reason="checklists are not in this checkout")
def test_truth_subsets_match_the_published_counts():
    assert len(ev.load_truth("review29")[0]) == 29
    everything, skipped = ev.load_truth("all")
    assert len(everything) == 39 and skipped == 0
    assert {row["surface"] for row in everything} <= {"desk", "bed", "dresser", "rug"}


@pytest.mark.skipif(not (PROJECT / "data/outputs/movement-yoloe-simple/IMG_2133/detections.json").is_file(),
                    reason="saved runs are not in this checkout")
def test_readme_figures_reproduce():
    truth, _ = ev.load_truth("review29")
    simple = ev.summarize(ev.score(PROJECT / "data/outputs/movement-yoloe-simple", ev.SIMPLE_PROMPTS, truth))
    assert (simple["correct"], simple["wrong"], simple["abstained"]) == (10, 3, 16)
    if (PROJECT / "data/outputs/movement-sam3/IMG_2133/detections.json").is_file():
        sam = ev.summarize(ev.score(PROJECT / "data/outputs/movement-sam3", {}, truth))
        assert (sam["correct"], sam["wrong"]) == (13, 0)


def test_unnameable_surfaces_are_skipped_not_counted_wrong(tmp_path, monkeypatch):
    import json
    folder = tmp_path / "checklists"
    folder.mkdir()
    (folder / "IMG_9000_objects.json").write_text(json.dumps({"video": "IMG_9000.MOV", "objects": [
        {"object": "keys", "present": True, "surface": "carpeted floor"},
        {"object": "keys", "present": True, "surface": "desk"},
        {"object": "keys", "present": False, "surface": None},
    ]}))
    monkeypatch.setattr(ev, "CHECKLISTS", folder)
    rows, skipped = ev.load_truth("all", "IMG_9000_objects.json")
    assert rows == [{"clip": "IMG_9000", "object": "keys", "surface": "desk"}] and skipped == 1


def test_abstentions_are_broken_down_by_cause(tmp_path):
    write_run(tmp_path / "IMG_2133", [[("desk", 0.9)]] * 3)                       # object never detected
    write_run(tmp_path / "IMG_2134", [ON("desk"), ON("bed")])                      # frames disagree
    write_run(tmp_path / "IMG_2135", [ON("bed")] * 3)                              # wrong answer
    truth = [{"clip": f"IMG_{n}", "object": "eyeglasses", "surface": "desk"} for n in (2133, 2134, 2135)]
    outcomes = ev.score(tmp_path, {"eyeglasses": "glasses"}, truth)
    assert ev.abstention_breakdown(outcomes) == {"object_not_detected": 1, "frames_disagree": 1}
    text = "\n".join(ev.breakdown_lines({"synthetic": outcomes}))
    assert "1 object never detected" in text and "1 answered with the wrong surface" in text
