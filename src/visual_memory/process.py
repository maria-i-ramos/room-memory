"""Process one recording in this Python process, optionally reusing the loaded detector."""
import json
import time
from pathlib import Path

from visual_memory.detect import detect_objects
from visual_memory.frames import extract_frames
from visual_memory.pipeline_config import DEFAULT_YOLOE_MODEL, room_prompts
from visual_memory.video import inspect_video


def process_video(video, out, *, model=DEFAULT_YOLOE_MODEL, device=None,
                  include_bottle_candidates=False, fps=2, reuse_model=True):
    """Write the same files as scripts/run_baseline.py does for a YOLOE model."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    info = inspect_video(video)
    (out / "video_info.json").write_text(json.dumps(info, indent=2))
    frames_folder = out / "frames"
    frames = extract_frames(video, frames_folder, fps)
    (out / "frames.json").write_text(json.dumps(frames, indent=2))
    prompts = room_prompts(include_bottle_candidates)
    start = time.perf_counter()
    detections = detect_objects(frames, frames_folder, model_name=str(model), prompts=prompts,
                                device=device, reuse_model=reuse_model)
    seconds = time.perf_counter() - start
    (out / "detections.json").write_text(json.dumps(detections, indent=2))
    summary = {
        "frames_processed": len(frames), "detections": len(detections),
        "labels_seen": sorted({item["label"] for item in detections}),
        "processing_seconds": round(seconds, 2), "model": str(model),
        "device": device or "auto", "prompts": prompts,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
