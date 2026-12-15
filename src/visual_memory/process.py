"""Process one recording in this Python process, optionally reusing the loaded detector."""
import json
import time
from pathlib import Path

from visual_memory.detect import detect_objects
from visual_memory.frames import extract_frames
from visual_memory.hybrid import DEFAULT_SURFACE_PROMPTS, merge_surface_detections
from visual_memory.pipeline_config import DEFAULT_YOLOE_MODEL, SURFACES, room_prompts
from visual_memory.video import inspect_video


def process_video(video, out, *, model=DEFAULT_YOLOE_MODEL, device=None,
                  include_bottle_candidates=False, fps=2, reuse_model=True, surface_model=None):
    """Write the same files as scripts/run_baseline.py does for a YOLOE model."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    info = inspect_video(video)
    (out / "video_info.json").write_text(json.dumps(info, indent=2))
    frames_folder = out / "frames"
    frames = extract_frames(video, frames_folder, fps)
    (out / "frames.json").write_text(json.dumps(frames, indent=2))
    prompts = room_prompts(include_bottle_candidates)
    if surface_model is not None:
        prompts = [prompt for prompt in prompts if prompt not in SURFACES]
    start = time.perf_counter()
    detections = detect_objects(frames, frames_folder, model_name=str(model), prompts=prompts,
                                device=device, reuse_model=reuse_model)
    seconds = time.perf_counter() - start
    surface_summary = {}
    if surface_model is not None:
        start = time.perf_counter()
        surfaces = detect_objects(frames, frames_folder, model_name=str(surface_model),
                                  prompts=DEFAULT_SURFACE_PROMPTS, device=device)
        surface_summary = {"surface_model": str(surface_model), "surface_prompts": DEFAULT_SURFACE_PROMPTS,
                           "surface_seconds": round(time.perf_counter() - start, 2)}
        detections = merge_surface_detections(detections, surfaces)
    (out / "detections.json").write_text(json.dumps(detections, indent=2))
    summary = {
        "frames_processed": len(frames), "detections": len(detections),
        "labels_seen": sorted({item["label"] for item in detections}),
        "processing_seconds": round(seconds, 2), "model": str(model),
        "device": device or "auto", "prompts": prompts,
        **surface_summary,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
