#!/usr/bin/env python3
"""Incremental Gemini video-memory benchmark + transparent consolidated report.
Run from repository root or its room-memory-github-upload subdirectory.
Requires google-genai only for `run`; `score`/`report` use the stdlib.
"""
import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

SEQUENCES = {
    "original_six": [f"IMG_{n}.MOV" for n in range(2133, 2139)],
    "cross_room": [f"IMG_{n}.MOV" for n in range(2367, 2371)],
    "third_room": [f"IMG_{n}.MOV" for n in range(2652, 2655)],
}
# Identity descriptions were established before model requests; no GT surfaces exposed.
IDENTITIES = {
    "original_six": {
        "glasses": "patterned eyeglasses", "remote": "remote control",
        "camera": "compact camera", "original-bottle": "original dark water bottle",
        "card-holder": "card holder or wallet", "keys": "keys on patterned lanyard",
        "medicine-bottle": "small medicine/pill bottle",
    },
    "cross_room": {
        "original-bottle": "the original dark water bottle",
        "red-bottle": "the distinct red water bottle with a blue lid",
        "glasses": "eyeglasses", "keys": "keys on patterned lanyard",
    },
    "third_room": {
        "third-room-red-bottle": "red water bottle",
        "third-room-maroon-bottle": "distinct maroon water bottle",
        "remote": "remote control", "glasses": "eyeglasses",
        "third-room-dark-laptop": "dark laptop (different from silver laptop)",
        "third-room-camera": "camera", "third-room-teddy-bear": "teddy bear",
        "third-room-keys": "keys", "third-room-charger": "charger",
    },
}
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")


def project_root():
    cwd = Path.cwd()
    if (cwd / "room-memory-github-upload").is_dir() and (cwd / "data/checklists").is_dir():
        return cwd
    if cwd.name == "room-memory-github-upload" and (cwd.parent / "data/checklists").is_dir():
        return cwd.parent
    raise RuntimeError("Run inside /workspaces/room-memory or room-memory-github-upload")


def paths():
    root = project_root()
    child = root / "room-memory-github-upload"
    out = child / "results" / "gemini_vs_pipeline" / "incremental"
    out.mkdir(parents=True, exist_ok=True)
    return root, child, out


def read_json(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def put_json(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(p, records, columns):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(records)


def find_video(root, child, filename):
    for folder in (root / "data/videos", child / "data/videos"):
        candidate = folder / filename
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Missing video {filename}; looked in root and upload/data/videos")


def initial_memory(sequence):
    return {item: {"last_seen_video": None, "surface": None, "location": None} for item in IDENTITIES[sequence]}


def norm_surface(surface):
    if surface is None:
        return None
    s = str(surface).lower().strip()
    if not s:
        return None
    # Preserve rug/floor, desk/dresser, chair/mantel distinctions.
    if "dresser" in s: return "dresser"
    if "desk" in s or "vanity table" in s: return "desk"
    if "rug" in s: return "rug"
    if "carpet" in s or "floor" in s: return "floor"
    if "bed" in s: return "bed"
    if "mantel" in s or "mantle" in s: return "mantel"
    if "chair" in s: return "chair"
    return s


def validate_observation(objs, ids):
    if not isinstance(objs, list):
        raise ValueError("Expected objects array")
    observed = {}
    for obj in objs:
        if not isinstance(obj, dict):
            raise ValueError("Invalid object element")
        key = obj.get("object_id")
        if key not in ids or key in observed:
            raise ValueError(f"Unknown or repeated object id: {key}")
        if obj.get("visible") not in (True, False, None):
            raise ValueError(f"Invalid visibility for {key}")
        observed[key] = obj
    if set(observed) != set(ids):
        raise ValueError(f"Expected IDs {set(ids)}, got {set(observed)}")
    return observed


def advance_state(state, observations, video):
    new_state = json.loads(json.dumps(state))
    for item, obj in observations.items():
        surface = norm_surface(obj.get("surface"))
        # Only update last-confirmed *model observation* when a surface is supplied.
        # Neither an absent nor an uncertain item overwrites previous memory.
        if obj.get("visible") is True and surface:
            new_state[item] = {
                "last_seen_video": video, "surface": surface,
                "location": obj.get("location"),
            }
    return new_state


def prompt_for(seq, video, state):
    # We do not include any ground-truth surface or ground-truth outcome.
    identity_list = "\n".join(f"- {k}: {v}" for k, v in IDENTITIES[seq].items())
    return f"""You are maintaining object memory while receiving ONE NEW room video at a time.
Current new recording: {video}.
You have NO access to older videos. You may use prior text memory provided below.
Objects to track (physical identity matters):\n{identity_list}

Memory from previous recordings (these are your own earlier observations, NOT ground truth):
{json.dumps(state, ensure_ascii=False)}

Analyze ONLY the new uploaded video. For EVERY listed object, return object_id,
visible (true/false/null when uncertain), surface (desk, dresser, bed, rug, floor,
mantel, chair, etc. or null), and location (short detailed description or null).
If two similar objects cannot be distinguished, set visible=null for the ambiguous
identity rather than guessing. An item not seen in this recording must not be
claimed to have moved, and its older last-known location should not be erased.
Generic room type words do not establish a specific physical room identity.
Return JSON only: {{"objects": [{{"object_id": "...", "visible": true,
"surface": "...", "location": "..."}}]}}.
No explanations and no copying example values; use video evidence."""


def run_seq(seq, model):
    try:
        from google import genai
    except ImportError as e:
        raise SystemExit("Install google-genai in the Codespace before running API tests") from e
    root, child, out = paths()
    if not os.getenv("GEMINI_API_KEY"):
        raise SystemExit("GEMINI_API_KEY missing. Use your existing Codespace secret.")
    client = genai.Client(http_options={"timeout": 120000})
    state = initial_memory(seq)
    base = out / "raw" / seq
    base.mkdir(parents=True, exist_ok=True)
    for n, video in enumerate(SEQUENCES[seq], 1):
        target = base / f"{n:02d}_{Path(video).stem}.json"
        if target.exists():
            data = read_json(target)
            if data.get("model") != model or data.get("video") != video:
                raise ValueError(f"Existing result incompatible: {target}")
            observations = validate_observation(data["objects"], IDENTITIES[seq])
            state = advance_state(state, observations, video)
            print(f"Reused {video}", flush=True)
            continue
        path = find_video(root, child, video)
        content_prompt = prompt_for(seq, video, state)
        start = time.perf_counter()
        print(f"Uploading {video} (sequential {n}/{len(SEQUENCES[seq])})", flush=True)
        up = client.files.upload(file=str(path))
        while up.state is None or up.state.name == "PROCESSING":
            time.sleep(3)
            up = client.files.get(name=up.name)
        if up.state.name != "ACTIVE":
            raise RuntimeError(f"Video processing failed: {video}")
        response = None
        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model=model, contents=[content_prompt, up],
                    config={"response_mime_type": "application/json"},
                )
                break
            except Exception as e:
                message = str(e).lower()
                if "quota" in message and ("day" in message or "per_day" in message):
                    raise
                if attempt == 2 or not any(x in message for x in ("429", "500", "502", "503", "504", "unavailable")):
                    raise
                time.sleep(15 * 2**attempt)
        response_json = json.loads(response.text)
        objs = response_json.get("objects", [])
        observations = validate_observation(objs, IDENTITIES[seq])
        state = advance_state(state, observations, video)
        put_json(target, {
            "protocol": "incremental-one-new-video-per-call-v1",
            "sequence": seq, "video": video, "model": model,
            "seconds_upload_plus_inference": round(time.perf_counter() - start, 3),
            "prompt": content_prompt, "objects": objs, "memory_after": state,
        })
        print(f"Saved {target}; running memory now has {sum(v['last_seen_video'] is not None for v in state.values())} located items", flush=True)
    print(f"Completed incremental sequence {seq}.")


def gt_rows(root, seq, video):
    data = read_json(root / "data/checklists" / f"{Path(video).stem}_objects.json")
    return [x for x in data.get("objects", []) if x.get("object_id")]


def score_seq(seq):
    root, child, out = paths()
    base = out / "raw" / seq
    ids = IDENTITIES[seq]
    state = initial_memory(seq)
    truth_memory = initial_memory(seq)
    rows = []
    latency = []
    for i, video in enumerate(SEQUENCES[seq], 1):
        p = base / f"{i:02d}_{Path(video).stem}.json"
        if not p.exists():
            print(f"MISSING: {p}. Run --run {seq} before scoring.")
            return None
        data = read_json(p)
        obs = validate_observation(data["objects"], ids)
        state = advance_state(state, obs, video)
        secs = data.get("seconds_upload_plus_inference")
        if isinstance(secs, (int, float)):
            latency.append(secs)
        reference = {x["object_id"]: x for x in gt_rows(root, seq, video)}
        # Update reference memory from positive independent checklist observations only.
        for key, row in reference.items():
            if key in ids and row.get("present") is True and row.get("surface"):
                truth_memory[key] = {"last_seen_video": video, "surface": norm_surface(row["surface"]), "location": None}
        for key, gt in reference.items():
            if key not in ids or gt.get("present") not in (True, False):
                continue
            item = obs[key]
            visible = item.get("visible")
            gt_visible = gt["present"]
            predicted_surface = norm_surface(item.get("surface")) if visible is True else None
            actual_surface = norm_surface(gt.get("surface")) if gt_visible else None
            # Explicit absent GT means the physical object is not in this recording;
            # successful behavior avoids an incorrect identity update.
            false_update = not gt_visible and state[key]["last_seen_video"] == video
            observation_correct = (visible is True and predicted_surface == actual_surface) if gt_visible else (visible is False)
            expected = truth_memory[key]
            predicted = state[key]
            memory_correct = (predicted["last_seen_video"] == expected["last_seen_video"] and predicted["surface"] == expected["surface"])
            rows.append({
                "sequence": seq, "video": video, "object_id": key,
                "ground_truth_present": gt_visible, "predicted_visible": visible,
                "ground_truth_surface": actual_surface or "",
                "predicted_surface": predicted_surface or "",
                "observation_correct": observation_correct,
                "false_identity_update": false_update,
                "expected_memory_video": expected["last_seen_video"] or "",
                "predicted_memory_video": predicted["last_seen_video"] or "",
                "expected_memory_surface": expected["surface"] or "",
                "predicted_memory_surface": predicted["surface"] or "",
                "memory_correct": memory_correct,
            })
    cols = list(rows[0]) if rows else []
    if rows:
        write_csv(out / f"{seq}_incremental_details.csv", rows, cols)
    positives = [x for x in rows if x["ground_truth_present"]]
    absences = [x for x in rows if not x["ground_truth_present"]]
    summary = {
        "sequence": seq, "model": MODEL,
        "annotated_positive_sightings": len(positives),
        "correct_positive_surface_observations": sum(x["observation_correct"] for x in positives),
        "annotated_absences": len(absences),
        "correct_absence_responses": sum(x["observation_correct"] for x in absences),
        "false_identity_updates_on_annotated_absences": sum(x["false_identity_update"] for x in absences),
        "memory_correct_checkpoints": sum(x["memory_correct"] for x in rows),
        "memory_checkpoints": len(rows),
        "video_calls": len(SEQUENCES[seq]),
        "sum_upload_plus_inference_seconds": round(sum(latency), 2),
        "timed_calls": len(latency),
    }
    put_json(out / f"{seq}_incremental_summary.json", summary)
    return summary


def all_scores():
    reports = []
    for seq in SEQUENCES:
        result = score_seq(seq)
        if result:
            reports.append(result)
            print(f"{seq}: {result['memory_correct_checkpoints']}/{result['memory_checkpoints']} memory checkpoints; {result['false_identity_updates_on_annotated_absences']} false updates on explicitly annotated absences")
    _, _, out = paths()
    if reports:
        write_csv(out / "incremental_summary.csv", reports, list(reports[0]))
    return reports


def read_metrics(path):
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def report():
    root, child, out = paths()
    main = child / "results/gemini_vs_pipeline"
    placement = read_metrics(main / "placement_comparison.csv")
    incremental = all_scores()
    lines = [
        "# Gemini vs Room Memory — consolidated evaluation",
        "",
        "## Experimental status and fairness",
        "",
        "This report is generated from checked-in Gemini aggregate placement results, existing Gemini movement evaluations,",
        "the documented Room Memory pipeline experiments, and any newly completed **incremental Gemini** tests.",
        "Gemini's prior sequence-level experiments received all recordings in one prompt. Room Memory uses incremental",
        "recordings and a SQLite history with optional CLIP enrollment and conservative identity updates.",
        "Neither the preliminary placement comparison nor the incremental experiment alone is a matched end-to-end test",
        "of these systems. The incremental experiment passes previous text predictions as memory, but not the older videos.",
        "",
        "## Placement accuracy (previously completed)", "",
        "| Dataset | Method | Correct | Wrong | Abstained | Correct of all | Precision when answered |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    if placement:
        for x in placement:
            lines.append(f"| {x.get('dataset','')} | {x.get('method','')} | {x.get('correct','')} | {x.get('wrong','')} | {x.get('abstained','')} | {x.get('correct_of_all_percent','')}% | {x.get('precision_when_answered_percent','')}% |")
    else:
        lines.append("| Not available: placement_comparison.csv not found | | | | | | |")
    lines += [
        "", "The documented pipeline methods and the Gemini matcher are not identical. Gemini object matching may be",
        "conservative for ambiguous bottles and laptops. Original-six footage was used during pipeline development.",
        "The third-room comparator excludes chair and mantel placements. These scores are descriptive, not proof",
        "of generalization or statistically significant superiority.",
        "", "## Sequence-level Gemini tracking (previously completed)", "",
        "| Sequence | Surface accuracy | Change/no-change movement | Final surface |",
        "|---|---:|---:|---:|",
        "| Cross-room (2367–2370) | 9/11 (81.8%) | 6/7 (85.7%) | 4/4 |",
        "| Third room (2652–2654) | 22/26 (84.6%) | 15/17 (88.2%) | 8/9 |",
        "", "Movement is scored as change/no-change between verified sightings and can be correct without exact endpoint locations.",
        "Strict identity of physical rooms was not established by Gemini's generic label 'bedroom'.",
        "", "## Incremental Gemini memory: one new video per request", "",
    ]
    if incremental:
        lines += [
            "| Sequence | Positive surface observations | Correct absence responses | False identity updates on annotated absence | Correct memory checkpoints | Upload + inference time (s) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for d in incremental:
            lines.append(f"| {d['sequence']} | {d['correct_positive_surface_observations']}/{d['annotated_positive_sightings']} | {d['correct_absence_responses']}/{d['annotated_absences']} | {d['false_identity_updates_on_annotated_absences']} | {d['memory_correct_checkpoints']}/{d['memory_checkpoints']} | {d['sum_upload_plus_inference_seconds']} |")
    else:
        lines += ["**NOT COMPLETED.** Run `python scripts/finish_comparison.py run --sequence all` in Codespaces, then regenerate this report."]
    missing = [s for s in SEQUENCES if s not in {x["sequence"] for x in incremental}]
    if missing:
        lines += ["", "Missing incremental sequences: " + ", ".join(missing) + "."]
    lines += [
        "", "The incremental test is conditioned on provided identity descriptions, without leaking ground-truth locations.",
        "Model state is updated only for objects reported visible with a non-empty surface. The stored state is a model",
        "belief, NOT a human-confirmed memory. Correctness is checked against the last *verified checklist sighting*.",
        "An unannotated absence is not counted as an absence. For the original-six clips, only objects that appear in a",
        "given clip's checklist are scored; other identities remain unverified rather than assumed absent.",
        "", "## Documented Room Memory identity findings", "",
        "- `CROSS_ROOM_RESULTS.md`: original-bottle candidates appeared in clips 2367–2369, with no automatic named-item location update.",
        "- `FINAL_DEMO.md`: for the named search, three correct and one false review candidates occurred across four clips; zero automatic updates in this replay.",
        "- The red-only 2370 clip did not force an incorrect confirmed-location update, but produced a misleading review candidate.",
        "- `REID_RESULTS.md`: on 13 inspected detection crops, label mapping was 8 correct/5 wrong; multi-view CLIP was 10 correct/0 wrong/3 abstentions.",
        "- These pipeline results come from different experimental units (candidates, placements, saved database states).",
        "  They are **not** combined into one accuracy percentage or presented as an exact paired comparison.",
        "", "## Runtime and cost", "",
        "- Incremental Gemini `seconds_upload_plus_inference` includes video upload and processing, and is not an isolated model-inference benchmark.",
        "- Room Memory reports clip-specific CPU detection times and SAM 3 M3 timings in `EVALUATION.md` and `CROSS_ROOM_RESULTS.md`.",
        "- Hardware, prompts, clip lengths, and execution boundaries differ; **no comparable speed ratio or monetary cost conclusion is justified**.",
        "- Monetary cost requires actual token usage and billing rates; no reliable dollar comparison is available here.",
        "", "## Timestamp accuracy", "",
        "Not scored: the 25-object annotation sample has no independently verified last-visible timestamps.",
        "", "## Conclusion", "",
        "Gemini's prior all-at-once video baseline delivered high placement coverage on the original-room clips and correctly",
        "separated the known bottles within its supplied sequences. Room Memory adds a separate persistent, editable evidence",
        "database, review and rejection controls, and conservative automatic updates. Incremental results above (if present)",
        "test whether Gemini can retain correct last-known surfaces without repeated access to the earlier videos.",
        "The data are insufficient to declare a winner at fully autonomous, cross-session, end-to-end object memory.",
        "", "## Files used", "",
        "- `room-memory-github-upload/results/gemini_vs_pipeline/placement_comparison.csv`",
        "- `room-memory-github-upload/results/gemini_evaluation/new_movement/`",
        "- `room-memory-github-upload/data/outputs/gemini/gemini-3.6-flash/movement/`",
        "- `data/checklists/IMG_*_objects.json`",
        "- `EVALUATION.md`, `CROSS_ROOM_RESULTS.md`, `REID_RESULTS.md`, `FINAL_DEMO.md`",
        "- `room-memory-github-upload/results/gemini_vs_pipeline/incremental/` (new test outputs, if available)",
        "",
    ]
    dest = main / "GEMINI_VS_ROOM_MEMORY_FINAL_REPORT.md"
    dest.write_text("\n".join(lines), encoding="utf-8")
    print("Wrote:", dest)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="action", required=True)
    r = sub.add_parser("run", help="Make new per-recording Gemini calls; resume if interrupted")
    r.add_argument("--sequence", choices=[*SEQUENCES, "all"], default="all")
    r.add_argument("--model", default=MODEL)
    sub.add_parser("score", help="Score only completed sequences using checklist truth")
    sub.add_parser("report", help="Generate final report (marks incomplete work honestly)")
    args = p.parse_args()
    if args.action == "run":
        for seq in SEQUENCES if args.sequence == "all" else [args.sequence]:
            run_seq(seq, args.model)
    elif args.action == "score":
        all_scores()
    elif args.action == "report":
        report()


if __name__ == "__main__":
    main()
