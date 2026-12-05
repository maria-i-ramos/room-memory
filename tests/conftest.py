"""Allow tests to find our code in the src and scripts folders, and build tiny synthetic runs."""
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))

import pytest

SURFACE_BOX = [0, 0, 100, 80]
ITEM_BOX = [40, 30, 50, 40]  # sits well inside SURFACE_BOX


def write_run(folder, frames):
    """Write a processed-run folder. `frames` is a list (one entry per sampled frame, 2 per second)
    of [(label, confidence), ...]; items sit on the surface box, surfaces fill the frame."""
    import cv2
    import numpy as np

    folder = Path(folder)
    (folder / "frames").mkdir(parents=True, exist_ok=True)
    detections, info = [], []
    for index, labels in enumerate(frames):
        cv2.imwrite(str(folder / "frames" / f"frame_{index:06d}.jpg"), np.full((80, 100, 3), 90 + index, np.uint8))
        info.append({"filename": f"frame_{index:06d}.jpg", "timestamp_seconds": index / 2, "source_frame_index": index})
        for label, confidence in labels:
            is_surface = label in {"desk", "bed", "dresser", "rug"}
            detections.append({
                "label": label, "confidence": confidence, "timestamp_seconds": index / 2,
                "source_frame_index": index, "xyxy": SURFACE_BOX if is_surface else ITEM_BOX,
            })
    (folder / "detections.json").write_text(json.dumps(detections))
    (folder / "frames.json").write_text(json.dumps(info))
    (folder / "video_info.json").write_text(json.dumps({"path": f"{folder.name}.MOV"}))
    return folder


@pytest.fixture
def make_run(tmp_path):
    def build(name, frames):
        return write_run(tmp_path / "runs-src" / name, frames)
    return build
