"""The SQLite index: absence hints, alternate frames and portable sources."""
import json
import sqlite3
from pathlib import Path

from visual_memory import room_index as ri

ON_BED = [("remote", 0.9), ("bed", 0.9)]
BED_ONLY = [("bed", 0.9)]
ON_DESK = [("remote", 0.9), ("desk", 0.9)]


def make_root(tmp_path):
    root = tmp_path / "app"
    ri.initialize(root)
    return root


def remote_history(root):
    history = ri.sighting_history(root, "remote control")
    return ri.latest_sightings(history)


def test_surface_visible_but_item_missing_in_a_later_recording_of_the_same_room(tmp_path, make_run):
    root = make_root(tmp_path)
    ri.index_run(root, make_run("a", [ON_BED] * 4), room="Bedroom", recorded_at=100)
    ri.index_run(root, make_run("earlier", [BED_ONLY] * 4), room="Bedroom", recorded_at=50)
    ri.index_run(root, make_run("b", [BED_ONLY] * 4), room="Bedroom", recorded_at=200)
    ri.index_run(root, make_run("other-room", [BED_ONLY] * 4), room="Guest room", recorded_at=300)
    ri.index_run(root, make_run("glimpse", [BED_ONLY] * 2), room="Bedroom", recorded_at=250)

    _, located = remote_history(root)
    assert (located["location"], located["status"]) == ("bed", "estimated")
    assert [clip["name"] for clip in ri.unseen_since(root, located)] == ["b.MOV"]


def test_a_later_sighting_of_the_item_anywhere_cancels_the_hint(tmp_path, make_run):
    root = make_root(tmp_path)
    ri.index_run(root, make_run("a", [ON_BED] * 4), room="Bedroom", recorded_at=100)
    ri.index_run(root, make_run("b", [BED_ONLY + [("remote", 0.9)]] * 4), room="Bedroom", recorded_at=200)
    _, located = remote_history(root)
    assert ri.unseen_since(root, located) == []


def test_unlabeled_recordings_do_not_count_as_the_same_room(tmp_path, make_run):
    root = make_root(tmp_path)
    ri.index_run(root, make_run("a", [ON_BED] * 4), recorded_at=100)
    ri.index_run(root, make_run("b", [BED_ONLY] * 4), recorded_at=200)
    _, located = remote_history(root)
    assert located["room"] is None
    assert ri.unseen_since(root, located) == []


def test_dismissing_a_false_candidate_turns_it_into_absence(tmp_path, make_run):
    root = make_root(tmp_path)
    ri.index_run(root, make_run("a", [ON_BED] * 4), room="Bedroom", recorded_at=100)
    ri.index_run(root, make_run("b", [BED_ONLY] * 4), room="Bedroom", recorded_at=200)
    with ri.connect(root) as db:
        db.execute("""INSERT INTO sightings(clip_id, item, location, status, seconds, confidence, image, identity_status)
                      VALUES (2, 'remote control', NULL, 'location uncertain', 0, .5, 'x.jpg', 'review')""")
    _, located = remote_history(root)
    assert ri.unseen_since(root, located) == []  # an unreviewed candidate is not absence
    with ri.connect(root) as db:
        db.execute("UPDATE sightings SET identity_status = 'dismissed' WHERE clip_id = 2")
    assert [clip["name"] for clip in ri.unseen_since(root, located)] == ["b.MOV"]


def test_no_hint_for_unlocated_or_unconfirmable_sightings(tmp_path, make_run):
    root = make_root(tmp_path)
    ri.index_run(root, make_run("a", [[("remote", 0.9)]] * 4), room="Bedroom", recorded_at=100)
    ri.index_run(root, make_run("b", [BED_ONLY] * 4), room="Bedroom", recorded_at=200)
    latest, located = remote_history(root)
    assert located is None and latest["location"] is None
    assert ri.unseen_since(root, latest) == [] and ri.unseen_since(root, None) == []
    # The "floor" surface is never detected, so confirming it cannot be contradicted.
    ri.confirm_surface(root, latest["id"], "floor")
    _, located = remote_history(root)
    assert ri.unseen_since(root, located) == []


def test_alternate_frames_are_spread_out_and_capped(tmp_path, make_run):
    root = make_root(tmp_path)
    confidences = [0.5, 0.6, 0.95, 0.7, 0.4, 0.8, 0.45, 0.65, 0.55, 0.9]  # frame i is at i/2 seconds
    frames = [[("remote", c), ("bed", 0.9)] for c in confidences]
    ri.index_run(root, make_run("a", frames), room="Bedroom", recorded_at=100)
    _, located = remote_history(root)
    chosen = located["seconds"]
    extras = ri.alternate_frames_for(root, [located["id"]])[located["id"]]
    seconds = [row["seconds"] for row in extras]
    assert 1 <= len(seconds) <= 3
    assert chosen not in seconds and all(abs(s - chosen) >= 1.0 for s in seconds)
    assert seconds[0] == 1.0  # the most confident frame that is far enough from the chosen one
    assert all(abs(a - b) >= 1.0 for i, a in enumerate(seconds) for b in seconds[i + 1:])
    assert all((root / row["image"]).is_file() for row in extras)


def test_sources_are_stored_relative_and_legacy_paths_are_repaired(tmp_path, make_run):
    root = make_root(tmp_path)
    inside = root / "runs" / "7"
    inside.parent.mkdir(parents=True)
    make_run("seed", [ON_BED] * 4).rename(inside)
    ri.index_run(root, inside, room="Bedroom", recorded_at=1)
    with ri.connect(root) as db:
        assert db.execute("SELECT source FROM clips").fetchone()["source"] == "runs/7"
        db.execute("UPDATE clips SET source = ?", (str(inside),))  # how older databases spelled it
    ri.initialize(root)
    ri.index_run(root, inside, room="Bedroom", recorded_at=1)  # re-importing must not duplicate the clip
    with ri.connect(root) as db:
        assert db.execute("SELECT source FROM clips").fetchall()[0]["source"] == "runs/7"
        assert db.execute("SELECT COUNT(*) FROM clips").fetchone()[0] == 1
        # A database copied from another machine names the original checkout.
        db.execute("UPDATE clips SET source = ?", ("/Users/someone/room-memory/room-memory-github-upload/data/outputs/x/IMG_1",))
    ri.initialize(root)
    with ri.connect(root) as db:
        assert db.execute("SELECT source FROM clips").fetchone()["source"] == "data/outputs/x/IMG_1"
    assert ri.resolve_source(root, "runs/7") == root / "runs" / "7"
    assert ri.resolve_source(root, "/Users/someone/room-memory/room-memory-github-upload/data/outputs/x/IMG_1") \
        == ri.PROJECT / "data/outputs/x/IMG_1"


def test_surface_visibility_is_backfilled_for_older_databases(tmp_path, make_run):
    root = make_root(tmp_path)
    run = make_run("a", [BED_ONLY, BED_ONLY, [("desk", 0.9)]])
    ri.index_run(root, run, room="Bedroom", recorded_at=1)
    with ri.connect(root) as db:
        db.execute("DELETE FROM clip_surfaces")
    ri.initialize(root)
    with ri.connect(root) as db:
        counts = {r["surface"]: (r["frames"], r["total_frames"]) for r in db.execute("SELECT * FROM clip_surfaces")}
    assert counts["bed"] == (2, 3) and counts["desk"] == (1, 3) and counts["rug"] == (0, 3)
