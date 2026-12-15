"""Launch the local room memory app."""
import argparse
import fcntl
import hmac
import io
import secrets
import sqlite3
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from flask import Flask, abort, flash, jsonify, redirect, render_template, request, send_file, session, url_for
from PIL import Image, ImageOps

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from visual_memory.last_seen import object_name
from visual_memory.object_reid import ClipEncoder, DinoEncoder, IdentityMatcher
from visual_memory.pipeline_config import CONFIRMABLE_SURFACES, DEFAULT_YOLOE_MODEL, ITEM_PROMPTS
from visual_memory.process import process_video
from visual_memory.room_index import (
    add_reference_photo, alternate_frames_for, belonging_names, confirm_surface, connect,
    dismiss_candidate, enrolled_belongings, index_run, initialize, latest_sightings,
    remember_item, resolve_belonging, resolve_source, sighting_history, unseen_since,
)
from visual_memory.search import resolve_query
from visual_memory.surface_references import SurfaceReferences


def process_queue(root, device, stop, surface_references=None, identity_matcher=None, reuse_model=False,
                  *, surface_model=None):
    while not stop.is_set():
        with connect(root) as db:
            clip = db.execute("""
                UPDATE clips SET status = 'processing'
                WHERE id = (SELECT id FROM clips WHERE status = 'queued' ORDER BY id LIMIT 1)
                RETURNING id, source
            """).fetchone()
        if clip is None:
            stop.wait(1)
            continue

        run = root / "runs" / str(clip["id"])
        try:
            run.mkdir(parents=True, exist_ok=True)
            video = resolve_source(root, clip["source"])
            bottles = bool(identity_matcher and any(
                "bottle" in item["labels"] for item in enrolled_belongings(root).values()))
            if reuse_model:
                # Keeps the detector loaded between uploads, but a crash in the model takes the app with it.
                with (run / "processing.log").open("w") as log:
                    try:
                        summary = process_video(video, run, model=PROJECT / DEFAULT_YOLOE_MODEL, device=device,
                                                include_bottle_candidates=bottles, surface_model=surface_model)
                        log.write(f"Done {summary}\n")
                    except Exception:
                        import traceback
                        log.write(traceback.format_exc())
                        raise
            else:
                command = [
                    sys.executable, str(PROJECT / "scripts/run_baseline.py"), str(video),
                    "--out", str(run), "--model", str(PROJECT / DEFAULT_YOLOE_MODEL), "--device", device,
                ]
                if bottles:
                    command.append("--include-bottle-candidates")
                if surface_model is not None:
                    command.extend(["--surface-model", str(surface_model)])
                with (run / "processing.log").open("w") as log:
                    subprocess.run(command, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT,
                                   check=True, timeout=1800)
            index_run(root, run, clip["id"], surface_references=surface_references,
                      identity_matcher=identity_matcher)
        except Exception:
            # Keep the queue moving even when a particular recording fails.
            import traceback
            traceback.print_exc()
            message = f"Processing failed. See runs/{clip['id']}/processing.log."
            with connect(root) as db:
                db.execute("UPDATE clips SET status = 'failed', error = ? WHERE id = ?", (message, clip["id"]))


def create_app(root, reid_enabled=False):
    app = Flask(__name__, template_folder="room_templates")
    app.config.update(
        SECRET_KEY=secrets.token_hex(32), TRUSTED_HOSTS=["127.0.0.1", "localhost"],
        MAX_CONTENT_LENGTH=251 * 1024 * 1024, SESSION_COOKIE_SAMESITE="Strict",
    )

    @app.template_filter("recorded")
    def recorded(timestamp):
        return datetime.fromtimestamp(timestamp).strftime("%b %d, %Y at %I:%M %p") if timestamp is not None else ""

    @app.template_filter("ago")
    def ago(timestamp):
        if timestamp is None:
            return ""
        seconds = max(0, datetime.now().timestamp() - timestamp)
        for size, unit in ((86400 * 365, "year"), (86400 * 30, "month"), (86400 * 7, "week"),
                           (86400, "day"), (3600, "hour"), (60, "minute")):
            if seconds >= size:
                count = int(seconds // size)
                return f"{count} {unit}{'' if count == 1 else 's'} ago"
        return "just now"

    def overview():
        """Latest answer for every searchable item, for the home screen."""
        cards = []
        for name in belonging_names(root):
            belonging = resolve_belonging(root, name)
            latest, located = latest_sightings(sighting_history(root, belonging["key"]))
            cards.append({"query": name, "title": name, "named": True, "latest": latest, "located": located,
                          "unseen": len(unseen_since(root, located)) if located else 0})
        for key, prompt in ITEM_PROMPTS.items():
            latest, located = latest_sightings(sighting_history(root, key))
            cards.append({"query": key, "title": key, "named": False, "latest": latest, "located": located,
                          "unseen": len(unseen_since(root, located)) if located else 0})
        return cards

    @app.get("/")
    def home():
        if "upload_token" not in session:
            session["upload_token"] = secrets.token_urlsafe(32)
        query = request.args.get("q", "").strip()
        category_search = request.args.get("category") == "1"
        history = []
        category = None
        label = ""
        if query:
            try:
                name = object_name(query)
                belonging = resolve_belonging(root, name)
                if belonging and not category_search:
                    label = belonging["name"]
                    category = belonging["category"]
                    history = sighting_history(root, belonging["key"])
                else:
                    label, _ = resolve_query(name, ITEM_PROMPTS)
                    history = sighting_history(root, label)
            except ValueError as exc:
                flash(str(exc))
        latest, located = latest_sightings(history)
        selected_id = request.args.get("sighting", type=int)
        selected = next((row for row in history if row["id"] == selected_id), None)
        comparison_source = selected or located or latest
        category_sighting = None
        if category and comparison_source:
            category_sighting = next(
                (row["id"] for row in sighting_history(root, category)
                 if row["clip_id"] == comparison_source["clip_id"]),
                None,
            )
        shown = [row for row in (located, latest, selected) if row is not None]
        with connect(root) as db:
            rooms = db.execute("""
                SELECT DISTINCT room FROM clips WHERE room IS NOT NULL AND trim(room) != ''
                ORDER BY room COLLATE NOCASE, room
            """).fetchall()
        return render_template(
            "room.html", query=query, label=label, latest=latest, located=located,
            history=history, selected=selected, category=category, category_search=category_search,
            category_sighting=category_sighting,
            items=ITEM_PROMPTS, surfaces=sorted(CONFIRMABLE_SURFACES),
            overview=[] if query else overview(),
            alternates=alternate_frames_for(root, {row["id"] for row in shown}),
            unseen=unseen_since(root, located),
            upload_token=session["upload_token"],
            reid_enabled=reid_enabled, remembered=belonging_names(root),
            rooms=[row["room"] for row in rooms],
            now=datetime.now().strftime("%Y-%m-%dT%H:%M"),
        )

    def check_form_token():
        token = session.get("upload_token")
        if not token or not hmac.compare_digest(token, request.form.get("upload_token", "")):
            abort(400, "Refresh the local app before submitting this form.")

    @app.post("/rooms/rename")
    def rename_room():
        check_form_token()
        current = request.form.get("current_room", "")
        new = " ".join(request.form.get("new_room", "").split())
        if not current or not new or len(new) > 80:
            flash("Choose a room and enter a new name up to 80 characters.")
        else:
            with connect(root) as db:
                db.execute("BEGIN IMMEDIATE")
                rooms = {row["room"] for row in db.execute(
                    "SELECT DISTINCT room FROM clips WHERE room IS NOT NULL"
                )}
                if current not in rooms:
                    flash("That room no longer exists. Choose a room from the updated list.")
                elif current == new:
                    flash("Enter a different room name.")
                elif any(room.casefold() == new.casefold() for room in rooms - {current}):
                    flash("That name is already used by another room. Choose a different name.")
                else:
                    db.execute("UPDATE clips SET room = ? WHERE room = ?", (new, current))
                    flash(f"Renamed {current} to {new}.")
        return redirect(url_for("home", q=request.form.get("q") or None,
                                category=request.form.get("category") or None,
                                sighting=request.form.get("sighting", type=int)), code=303)

    @app.post("/upload")
    def upload():
        check_form_token()
        video = request.files.get("video")
        name = Path(video.filename or "").name if video else ""
        if Path(name).suffix.lower() not in {".mov", ".mp4", ".m4v"}:
            flash("Choose a MOV, MP4, or M4V recording.")
            return redirect(url_for("home"), code=303)
        try:
            timestamp = datetime.strptime(request.form.get("recorded_at", ""), "%Y-%m-%dT%H:%M").timestamp()
        except (ValueError, OverflowError, OSError):
            flash("Enter the recording date and time.")
            return redirect(url_for("home"), code=303)
        room = " ".join(request.form.get("room", "").split())
        if len(room) > 80:
            flash("Enter a room name up to 80 characters.")
            return redirect(url_for("home"), code=303)

        folder = root / "uploads"
        folder.mkdir(exist_ok=True)
        path = folder / f"{uuid4().hex}{Path(name).suffix.lower()}"
        try:
            video.save(path)
            if not 0 < path.stat().st_size <= 250 * 1024 * 1024:
                path.unlink()
                flash("Choose a nonempty recording up to 250 MB.")
                return redirect(url_for("home"), code=303)
            with connect(root) as db:
                db.execute("""
                    INSERT INTO clips(name, recorded_at, room, source, status)
                    VALUES (?, ?, ?, ?, 'queued')
                """, (name, timestamp, room or None, path.relative_to(root).as_posix()))
        except (OSError, sqlite3.Error):
            path.unlink(missing_ok=True)
            raise
        flash("Recording uploaded. Search is available while it processes.")
        return redirect(url_for("home"), code=303)

    @app.errorhandler(413)
    def too_large(_error):
        flash("That upload is too large. Choose a recording up to 250 MB.")
        return redirect(url_for("home"), code=303)

    @app.get("/clips")
    def clips():
        with connect(root) as db:
            rows = db.execute("""
                SELECT name, room, recorded_at, status, error FROM clips
                ORDER BY id DESC LIMIT 30
            """).fetchall()
        return jsonify([{**dict(row), "recorded": recorded(row["recorded_at"])} for row in rows])

    @app.get("/evidence/<int:sighting_id>")
    def evidence(sighting_id):
        with connect(root) as db:
            row = db.execute("SELECT image FROM sightings WHERE id = ?", (sighting_id,)).fetchone()
        if row is None:
            abort(404)
        image = root / row["image"]
        if not image.is_file():
            abort(404)
        return send_file(image, mimetype="image/jpeg", max_age=0)

    @app.get("/evidence/<int:sighting_id>/frame/<int:number>")
    def evidence_frame(sighting_id, number):
        with connect(root) as db:
            rows = db.execute("SELECT image FROM sighting_frames WHERE sighting_id = ? ORDER BY seconds",
                              (sighting_id,)).fetchall()
        if not 0 <= number < len(rows) or not (root / rows[number]["image"]).is_file():
            abort(404)
        return send_file(root / rows[number]["image"], mimetype="image/jpeg", max_age=0)

    @app.get("/evidence/<int:sighting_id>/crop")
    def evidence_crop(sighting_id):
        with connect(root) as db:
            row = db.execute("SELECT image, crop FROM sightings WHERE id = ?", (sighting_id,)).fetchone()
        if row is None:
            abort(404)
        for name in (row["crop"], row["image"]):
            if name and (root / name).is_file():
                return send_file(root / name, mimetype="image/jpeg", max_age=0)
        abort(404)

    @app.post("/sightings/<int:sighting_id>/surface")
    def set_surface(sighting_id):
        check_form_token()
        try:
            item = confirm_surface(root, sighting_id, request.form.get("surface"))
        except ValueError as exc:
            abort(400, str(exc))
        if item is None:
            abort(404)
        flash("Location confirmed for this recording.")
        return redirect(url_for("home", q=item), code=303)

    @app.post("/sightings/<int:sighting_id>/dismiss")
    def dismiss(sighting_id):
        check_form_token()
        name = dismiss_candidate(root, sighting_id)
        if name is None:
            abort(404)
        flash("Suggestion dismissed.")
        return redirect(url_for("home", q=name), code=303)

    @app.post("/sightings/<int:sighting_id>/remember")
    def remember(sighting_id):
        if not reid_enabled:
            abort(404)
        check_form_token()
        try:
            name = remember_item(root, sighting_id, request.form.get("name", ""))
        except ValueError as exc:
            flash(str(exc))
            return redirect(url_for("home", q=request.form.get("query", "")), code=303)
        if name is None:
            abort(404)
        flash(f"Saved a reference photo for {name}.")
        belonging = resolve_belonging(root, name)
        if any(row["id"] == sighting_id for row in sighting_history(root, belonging["key"])):
            return redirect(url_for("home", q=name, sighting=sighting_id,
                                    _anchor=f"sighting-{sighting_id}"), code=303)
        return redirect(url_for("home", q=name), code=303)

    @app.post("/reference-photo")
    def reference_photo():
        if not reid_enabled:
            abort(404)
        check_form_token()
        name = request.form.get("name", "")
        upload = request.files.get("photo")
        try:
            if upload is None:
                raise ValueError()
            limit = 10 * 1024 * 1024
            data = upload.stream.read(limit + 1)
            if len(data) > limit:
                raise ValueError()
            with Image.open(io.BytesIO(data), formats=["JPEG", "PNG"]) as image:
                if image.width * image.height > 32_000_000:
                    raise ValueError()
                photo = ImageOps.exif_transpose(image).convert("RGB")
                photo.thumbnail((1024, 1024))
        except (OSError, ValueError, Image.DecompressionBombError):
            flash("Choose a JPG or PNG photo up to 10 MB and 32 megapixels.")
            return redirect(url_for("home", q=name), code=303)
        label = add_reference_photo(root, name, photo)
        if label is None:
            abort(404)
        flash(f"Saved another reference photo for {label}.")
        return redirect(url_for("home", q=label), code=303)

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT / "data/room-app")
    parser.add_argument("--import-runs", nargs="+", type=Path, default=[], help="Saved runs, oldest first")
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--surface-references", type=Path, help="Folder with cropped bed and rug examples")
    parser.add_argument("--surface-model", type=Path, metavar="SAM3_CHECKPOINT",
                        help="Use SAM 3 to detect bed, desk, dresser and rug in new uploads")
    parser.add_argument("--reuse-model", action="store_true",
                        help="Keep YOLOE loaded between uploads (faster; a model crash then stops the app)")
    parser.add_argument("--reid-weights", type=Path, help="Local CLIP ViT-B/32 weights for remembering named items")
    parser.add_argument("--reid-encoder", choices=["clip", "dino"], default="clip",
                        help="Appearance encoder for named items. DINOv2 uses cached timm weights.")
    args = parser.parse_args()
    surface_model = args.surface_model.resolve() if args.surface_model is not None else None
    if surface_model is not None and not surface_model.is_file():
        parser.error(f"Missing SAM 3 checkpoint: {surface_model}. See START_HERE.md.")
    encoder = None
    if args.reid_encoder == "dino":
        encoder = DinoEncoder()
    elif args.reid_weights:
        if not args.reid_weights.is_file():
            parser.error(f"Missing CLIP weights: {args.reid_weights}")
        encoder = ClipEncoder(args.reid_weights.resolve())
    matcher = IdentityMatcher(encoder) if encoder is not None else None
    try:
        references = SurfaceReferences(args.surface_references) if args.surface_references else None
    except ValueError as exc:
        parser.error(str(exc))
    root = args.data_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / "app.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("The app is already running with this data folder.")
        initialize(root)
        for run in args.import_runs:
            index_run(root, run, surface_references=references, identity_matcher=matcher)
        with connect(root) as db:
            db.execute("UPDATE clips SET status = 'queued' WHERE status = 'processing'")
        stop = threading.Event()
        worker = threading.Thread(target=process_queue,
                                  args=(root, args.device, stop, references, matcher, args.reuse_model),
                                  kwargs={"surface_model": surface_model}, daemon=True)
        worker.start()
        try:
            create_app(root, reid_enabled=matcher is not None).run(host="127.0.0.1", port=args.port, use_reloader=False)
        finally:
            stop.set()
            worker.join(timeout=1)


if __name__ == "__main__":
    main()
