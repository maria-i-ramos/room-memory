import json
import sys

import merge_runs
import pytest

from conftest import write_run
from visual_memory.hybrid import merge_surface_detections


def det(label, frame=0, confidence=0.9):
    return {"label": label, "confidence": confidence, "source_frame_index": frame, "timestamp_seconds": frame / 2,
            "xyxy": [0, 0, 10, 10]}


def test_objects_come_from_the_first_run_and_surfaces_from_the_second():
    objects = [det("glasses"), det("desk", confidence=0.3), det("bed", 1)]
    surfaces = [det("desk", confidence=0.8), det("rug", 1), det("glasses", 1)]
    merged = merge_surface_detections(objects, surfaces)
    assert [(d["label"], d["confidence"]) for d in merged] == [("desk", 0.8), ("glasses", 0.9), ("rug", 0.9)]
    assert merged[0]["source_frame_index"] == 0 and merged[-1]["source_frame_index"] == 1


def test_merge_runs_writes_a_scoreable_run(tmp_path):
    write_run(tmp_path / "yoloe/IMG_1", [[("glasses", 0.9), ("bed", 0.9)]] * 3)
    write_run(tmp_path / "sam/IMG_1", [[("glasses", 0.5), ("desk", 0.9)]] * 3)
    write_run(tmp_path / "sam/IMG_9", [[("desk", 0.9)]])           # no matching object run: ignored
    merged = merge_runs.merge_runs(tmp_path / "yoloe", tmp_path / "sam", tmp_path / "out")
    assert merged == ["IMG_1"]
    detections = json.loads((tmp_path / "out/IMG_1/detections.json").read_text())
    assert {(d["label"], d["confidence"]) for d in detections} == {("glasses", 0.9), ("desk", 0.9)}
    assert (tmp_path / "out/IMG_1/frames/frame_000000.jpg").is_file()
    from visual_memory.movement import estimate_placement
    assert estimate_placement(detections, tmp_path / "out/IMG_1", "glasses", {"desk", "bed"})["location"] == "desk"


def test_runs_sampled_at_different_frames_are_not_merged(tmp_path, capsys):
    write_run(tmp_path / "a/IMG_1", [[("glasses", 0.9)]] * 3)
    write_run(tmp_path / "b/IMG_1", [[("desk", 0.9)]] * 2)
    assert merge_runs.merge_runs(tmp_path / "a", tmp_path / "b", tmp_path / "out") == []
    assert "different frames" in capsys.readouterr().err


def test_surface_model_option_runs_two_detectors_and_merges(tmp_path, monkeypatch):
    import run_baseline
    calls = []

    def fake_detect(frames, folder, model_name, prompts, device=None, **kw):
        calls.append((model_name, list(prompts)))
        labels = ["desk"] if model_name.endswith("sam3.pt") else ["keys", "bed"]
        return [det(label) for label in labels]

    monkeypatch.setattr(run_baseline, "detect_objects", fake_detect)
    monkeypatch.setattr(run_baseline, "inspect_video", lambda v: {"duration_seconds": 1, "fps": 30})
    monkeypatch.setattr(run_baseline, "extract_frames", lambda *a: [{"source_frame_index": 0}])
    (tmp_path / "sam3.pt").write_bytes(b"x")
    out = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["run_baseline.py", "clip.mov", "--out", str(out), "--model", "yoloe-11l-seg.pt",
                                      "--surface-model", str(tmp_path / "sam3.pt")])
    run_baseline.main()
    (_, yoloe_prompts), (_, sam_prompts) = calls
    assert "desk" not in yoloe_prompts and "glasses" in yoloe_prompts      # YOLOE is asked for objects only
    assert sam_prompts == ["bed", "desk", "dresser", "rug"]
    labels = {d["label"] for d in json.loads((out / "detections.json").read_text())}
    assert labels == {"keys", "desk"}                                        # YOLOE's bed was replaced by SAM 3's desk
    summary = json.loads((out / "summary.json").read_text())
    assert summary["surface_model"].endswith("sam3.pt") and "surface_seconds" in summary


def test_surface_model_needs_an_existing_checkpoint(tmp_path, monkeypatch):
    import run_baseline
    monkeypatch.setattr(sys, "argv", ["run_baseline.py", "clip.mov", "--out", str(tmp_path / "o"),
                                      "--surface-model", str(tmp_path / "missing.pt")])
    with pytest.raises(SystemExit):
        run_baseline.main()
