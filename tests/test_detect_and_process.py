import json
import sys
import types

import cv2
import numpy as np
import pytest

from visual_memory import detect, process
from conftest import write_run


class FakePrediction:
    boxes = []
    names = {}


@pytest.fixture
def fake_ultralytics(monkeypatch):
    built = []

    class YOLOE:
        def __init__(self, name):
            built.append(name)

        def get_text_pe(self, prompts):
            return list(prompts)

        def set_classes(self, prompts, embeddings):
            pass

        def predict(self, image, **options):
            return [FakePrediction()]

    module = types.ModuleType("ultralytics")
    module.YOLO = module.YOLOE = YOLOE
    monkeypatch.setitem(sys.modules, "ultralytics", module)
    monkeypatch.setattr(detect, "_MODEL_CACHE", {})
    return built


def run_detection(tmp_path, **options):
    run = write_run(tmp_path / "run", [[("desk", 0.9)]])
    frames = json.loads((run / "frames.json").read_text())
    return detect.detect_objects(frames, run / "frames", model_name="yoloe-11l-seg.pt",
                                 prompts=["glasses", "desk"], **options)


def test_model_is_loaded_every_time_by_default(tmp_path, fake_ultralytics):
    run_detection(tmp_path)
    run_detection(tmp_path)
    assert len(fake_ultralytics) == 2


def test_model_is_loaded_once_when_reused_and_separately_per_prompt_set(tmp_path, fake_ultralytics):
    run_detection(tmp_path, reuse_model=True)
    run_detection(tmp_path, reuse_model=True)
    assert len(fake_ultralytics) == 1
    run = write_run(tmp_path / "run2", [[("desk", 0.9)]])
    frames = json.loads((run / "frames.json").read_text())
    detect.detect_objects(frames, run / "frames", model_name="yoloe-11l-seg.pt",
                          prompts=["glasses", "desk", "bottle"], reuse_model=True)
    assert len(fake_ultralytics) == 2


@pytest.mark.parametrize("hybrid", [False, True])
def test_process_video_writes_the_files_the_indexer_expects(tmp_path, monkeypatch, hybrid):
    video = tmp_path / "room.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 6, (64, 48))
    if not writer.isOpened():
        pytest.skip("this OpenCV build cannot write test videos")
    for i in range(18):
        writer.write(np.full((48, 64, 3), i * 10, np.uint8))
    writer.release()
    seen = []

    def fake_detect(frames, folder, **options):
        seen.append(options)
        labels = ["bed"] if options["model_name"] == "sam3.pt" else ["keys", "desk"]
        return [{"label": label, "confidence": 0.9, "timestamp_seconds": 0.0, "source_frame_index": 0,
                 "xyxy": [0, 0, 10, 10]} for label in labels]

    monkeypatch.setattr(process, "detect_objects", fake_detect)
    summary = process.process_video(video, tmp_path / "out", model="yoloe-11l-seg.pt", device="cpu",
                                    include_bottle_candidates=True, surface_model="sam3.pt" if hybrid else None)
    assert seen[0]["reuse_model"] is True and "bottle" in seen[0]["prompts"] and seen[0]["device"] == "cpu"
    for name in ("video_info.json", "frames.json", "detections.json", "summary.json"):
        assert (tmp_path / "out" / name).is_file()
    assert summary["frames_processed"] == len(list((tmp_path / "out" / "frames").glob("*.jpg"))) >= 5
    if hybrid:
        assert "desk" not in seen[0]["prompts"]
        assert list(seen[1]["prompts"]) == ["bed", "desk", "dresser", "rug"]
        assert summary["surface_model"] == "sam3.pt"
        assert summary["labels_seen"] == ["bed", "keys"]
    else:
        assert len(seen) == 1
        assert summary["labels_seen"] == ["desk", "keys"]
