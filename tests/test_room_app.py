"""The local web app, driven through Flask's test client on synthetic recordings."""
import re

import numpy as np
import pytest

pytest.importorskip("flask")

import room_app
from visual_memory import room_index as ri
from visual_memory.object_reid import IdentityMatcher

BOTTLE_ON_DESK = [("water bottle", 0.9), ("desk", 0.9)]
DESK_ONLY = [("desk", 0.9)]


class SameVectorEncoder:
    """Pretends every crop looks identical to every reference photo."""
    def encode(self, images):
        return np.tile(np.array([0.5, 0.5, 0.5, 0.5]), (len(images), 1))


@pytest.fixture
def root(tmp_path):
    folder = tmp_path / "app"
    ri.initialize(folder)
    return folder


def client_for(root, reid=False):
    client = room_app.create_app(root, reid_enabled=reid).test_client()
    client.get("/")
    with client.session_transaction() as session:
        return client, session["upload_token"]


def page(client, **query):
    response = client.get("/", query_string=query)
    assert response.status_code == 200
    return response.get_data(as_text=True)


def test_home_lists_every_tracked_item_even_with_no_recordings(root):
    client, _ = client_for(root)
    html = page(client)
    assert "Where did you put it?" in html and "Not seen yet" in html and "Add a recording" in html


def test_search_shows_the_answer_evidence_and_other_frames(root, make_run):
    ri.index_run(root, make_run("a", [BOTTLE_ON_DESK] * 6), room="Bedroom", recorded_at=1_000_000)
    client, _ = client_for(root)
    html = page(client, q="water bottle")
    assert "On the desk" in html and "in Bedroom" in html and "Other moments in this recording" in html
    _, located = ri.find_sightings(root, "water bottle")
    assert client.get(f"/evidence/{located['id']}").mimetype == "image/jpeg"
    assert client.get(f"/evidence/{located['id']}/crop").mimetype == "image/jpeg"
    assert client.get(f"/evidence/{located['id']}/frame/0").mimetype == "image/jpeg"
    assert client.get(f"/evidence/{located['id']}/frame/99").status_code == 404
    assert client.get("/evidence/9999").status_code == 404


def test_not_seen_since_hint_appears_on_the_answer_and_the_overview(root, make_run):
    ri.index_run(root, make_run("a", [BOTTLE_ON_DESK] * 4), room="Bedroom", recorded_at=1_000_000)
    client, _ = client_for(root)
    assert "Worth a look" not in page(client, q="water bottle")
    ri.index_run(root, make_run("b", [DESK_ONLY] * 4), room="Bedroom", recorded_at=2_000_000)
    html = page(client, q="water bottle")
    assert "Worth a look" in html and "b.MOV" in html and "not proof" in html
    assert "not seen there since" in page(client)


def test_rename_room_updates_recordings_and_sightings(root, make_run):
    ri.index_run(root, make_run("a", [BOTTLE_ON_DESK] * 4), room="Original room", recorded_at=1)
    ri.index_run(root, make_run("b", [DESK_ONLY] * 4), room="Original room", recorded_at=2)
    ri.index_run(root, make_run("c", [DESK_ONLY] * 4), room="Second room", recorded_at=3)
    client, token = client_for(root)
    assert 'data-open="rooms-dialog"' in page(client, q="water bottle")

    fields = {"current_room": "Original room", "new_room": "  My   bedroom  ", "q": "water bottle"}
    assert client.post("/rooms/rename", data=fields).status_code == 400
    conflict = client.post("/rooms/rename", data={**fields, "upload_token": token, "new_room": "second ROOM"},
                           follow_redirects=True)
    assert "already used by another room" in conflict.get_data(as_text=True)
    assert [row["room"] for row in client.get("/clips").json] == ["Second room", "Original room", "Original room"]

    response = client.post("/rooms/rename", data={**fields, "upload_token": token}, follow_redirects=True)
    html = response.get_data(as_text=True)
    assert "in My bedroom" in html and "Worth a look" in html and "b.MOV" in html
    assert '<option value="My bedroom"></option>' in html
    assert 'value="Original room"' not in html
    assert [row["room"] for row in client.get("/clips").json] == ["Second room", "My bedroom", "My bedroom"]


def test_forms_need_the_token_and_validate_input(root, make_run):
    ri.index_run(root, make_run("a", [BOTTLE_ON_DESK] * 4), room="Bedroom", recorded_at=1)
    client, token = client_for(root)
    _, located = ri.find_sightings(root, "water bottle")
    url = f"/sightings/{located['id']}/surface"
    assert client.post(url, data={"surface": "bed"}).status_code == 400
    assert client.post(url, data={"upload_token": "wrong", "surface": "bed"}).status_code == 400
    assert client.post(url, data={"upload_token": token, "surface": "ceiling"}).status_code == 400
    assert client.post("/sightings/9999/surface", data={"upload_token": token, "surface": "bed"}).status_code == 404
    response = client.post(url, data={"upload_token": token, "surface": "floor"})
    assert response.status_code == 303
    html = page(client, q="water bottle")
    assert "On the floor" in html and "Confirmed" in html
    # Only unreviewed identity matches can be dismissed.
    assert client.post(f"/sightings/{located['id']}/dismiss", data={"upload_token": token}).status_code == 404


def test_upload_queues_a_recording_with_a_relative_source(root):
    client, token = client_for(root)
    fields = {"upload_token": token, "recorded_at": "2026-12-01T10:30", "room": "  Study  room "}
    response = client.post("/upload", data={**fields, "video": (__import__("io").BytesIO(b"not really a video"), "room.mp4")},
                           content_type="multipart/form-data")
    assert response.status_code == 303
    with ri.connect(root) as db:
        clip = db.execute("SELECT * FROM clips").fetchone()
    assert (clip["status"], clip["room"], clip["name"]) == ("queued", "Study room", "room.mp4")
    assert clip["source"].startswith("uploads/") and (root / clip["source"]).is_file()
    assert ri.resolve_source(root, clip["source"]) == root / clip["source"]
    rows = client.get("/clips").get_json()
    assert rows[0]["name"] == "room.mp4" and rows[0]["status"] == "queued"


@pytest.mark.parametrize("filename,recorded_at,expected", [
    ("notes.txt", "2026-12-01T10:30", "MOV, MP4, or M4V"),
    ("room.mp4", "yesterday", "recording date"),
])
def test_upload_rejects_bad_input_without_queueing(root, filename, recorded_at, expected):
    import io
    client, token = client_for(root)
    response = client.post("/upload", data={"upload_token": token, "recorded_at": recorded_at,
                                            "video": (io.BytesIO(b"x"), filename)},
                           content_type="multipart/form-data", follow_redirects=True)
    assert expected in response.get_data(as_text=True)
    with ri.connect(root) as db:
        assert db.execute("SELECT COUNT(*) FROM clips").fetchone()[0] == 0


def test_remember_then_review_then_dismiss(root, make_run):
    ri.index_run(root, make_run("a", [BOTTLE_ON_DESK] * 4), room="Bedroom", recorded_at=1_000)
    client, token = client_for(root, reid=True)
    _, located = ri.find_sightings(root, "water bottle")
    response = client.post(f"/sightings/{located['id']}/remember",
                           data={"upload_token": token, "name": "Blue bottle", "query": "water bottle"})
    assert response.status_code == 303
    assert "Blue bottle" in page(client)
    first_category_id = located["id"]

    # A later recording with one uncertain look-alike: the named search offers it for review only.
    matcher = IdentityMatcher(SameVectorEncoder())
    ri.index_run(root, make_run("b", [[("water bottle", 0.9), ("desk", 0.9)]] + [DESK_ONLY] * 3),
                 room="Bedroom", recorded_at=2_000, identity_matcher=matcher)
    html = page(client, q="Blue bottle")
    assert "Is this your Blue bottle?" in html and "Not this item" in html and "Yes, that" in html
    assert "Photo similarity score 1.00" in html
    assert "Last confirmed" not in html or "On the desk" in html  # the earlier answer is still there

    candidate = next(row for row in ri.sighting_history(root, ri.resolve_belonging(root, "Blue bottle")["key"])
                     if row["identity_status"] == "review")
    newest_category, _ = ri.find_sightings(root, "water bottle")
    assert newest_category["id"] != first_category_id
    assert f'category=1&amp;sighting={first_category_id}">Show any water bottle' in html
    selected = page(client, q="Blue bottle", sighting=candidate["id"])
    assert f'category=1&amp;sighting={newest_category["id"]}">Show any water bottle' in selected
    assert client.post(f"/sightings/{candidate['id']}/dismiss", data={"upload_token": token}).status_code == 303
    assert "Is this your Blue bottle?" not in page(client, q="Blue bottle")


def test_remember_is_unavailable_without_clip_weights(root, make_run):
    ri.index_run(root, make_run("a", [BOTTLE_ON_DESK] * 4), room="Bedroom", recorded_at=1)
    client, token = client_for(root, reid=False)
    _, located = ri.find_sightings(root, "water bottle")
    assert client.post(f"/sightings/{located['id']}/remember", data={"upload_token": token, "name": "x"}).status_code == 404


def test_unknown_items_and_empty_queries_are_handled(root):
    client, _ = client_for(root)
    assert "No sightings of" in page(client, q="where is my toaster")
    assert client.get("/", query_string={"q": "   "}).status_code == 200


def test_untrusted_hosts_are_rejected(root):
    client = room_app.create_app(root).test_client()
    assert client.get("/", headers={"Host": "evil.example"}).status_code == 400
