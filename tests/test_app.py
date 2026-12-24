import io
import json
import tempfile

import pytest
import torch
from PIL import Image

import app as dashboard
from emotion import evaluate, predict, train as training
from emotion.dataset import check
from emotion.models import MODELS, ModelSpec


@pytest.fixture
def empty(tmp_path):
    return dashboard.create_app(tmp_path / "models", tmp_path / "results").test_client()


@pytest.fixture
def ready(make_dataset, tmp_path, monkeypatch):
    for module in (training, evaluate):
        monkeypatch.setattr(module, "device", lambda: torch.device("cpu"))
    for name in list(MODELS):
        monkeypatch.delitem(MODELS, name)
    monkeypatch.setitem(MODELS, "tiny", ModelSpec("Tiny", "note", 48, 1, lambda pretrained: torch.nn.Sequential(
        torch.nn.Flatten(), torch.nn.Linear(48 * 48, 4))))
    root = make_dataset(3)
    results = tmp_path / "results"
    results.mkdir()
    (results / "dataset.json").write_text(json.dumps(check(root)))
    training.train("tiny", root, [], tmp_path / "models", max_epochs=1)
    evaluate.finish(root, tmp_path / "models", results)
    make = lambda: dashboard.create_app(tmp_path / "models", results).test_client()
    make.root = root
    return make


def photo(size=(100, 100)):
    out = io.BytesIO()
    Image.effect_noise(size, 80).convert("RGB").save(out, "PNG")
    return out.getvalue()


def test_no_results_returns_ready_false(empty):
    assert empty.get("/api/results").json == {"ready": False}
    assert empty.get("/api/dataset").json == {"ready": False}
    assert empty.get("/api/faces").json == {"ready": False}
    assert empty.get("/api/meaning").json == {"ready": False}
    r = empty.post("/api/predict", data=photo())
    assert (r.status_code, r.json["code"]) == (409, "not_ready")


def test_results_carry_headlines(ready):
    r = ready().get("/api/results").json
    assert r["ready"] and r["winner"] == "tiny"
    assert r["headline"]["title"] and r["models"]["tiny"]["curve_headline"]


def test_model_choice_and_meaning_have_their_data(ready):
    c = ready()
    r = c.get("/api/results").json
    assert r["cutoff"] == 60 and r["confidence"]["images"] == 12 and r["confidence_notes"]["title"]
    m = c.get("/api/meaning").json
    assert m["ready"] and m["implications"] and m["recommendations"] and m["improvements"]


def test_results_from_before_confidence_was_saved_still_open(ready, tmp_path):
    path = tmp_path / "results" / "results.json"
    c = ready()
    old = json.loads(path.read_text())
    del old["confidence"]
    path.write_text(json.dumps(old))
    assert c.get("/api/results").json["ready"]
    assert c.get("/api/meaning").json == {"ready": False}


def test_upload_leaves_no_file_on_disk(ready, tmp_path, monkeypatch):
    monkeypatch.setattr(predict, "detect_faces", lambda img: [(100, 100, 500, 500)])
    spool = tmp_path / "spool"
    spool.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(spool))
    def no_temp(*a, **k):
        raise AssertionError("a temporary file was opened")
    for name in ("TemporaryFile", "NamedTemporaryFile", "SpooledTemporaryFile", "mkstemp"):
        monkeypatch.setattr(tempfile, name, no_temp)
    before = {p for p in tmp_path.rglob("*")}
    data = photo((1200, 1200))
    assert len(data) > 1_000_000
    r = ready().post("/api/predict", data=data)
    assert r.status_code == 200 and set(r.json["scores"]) == {"happy", "sad", "surprise", "neutral"}
    assert {p for p in tmp_path.rglob("*")} == before


@pytest.mark.parametrize("data, faces, code, words", [
    (b"nope", [], "bad_file", "JPG or PNG"),
    (b"x" * (10 * 1024 * 1024 + 1), [], "too_big", "10 MB"),
    (photo(), [], "no_face", "No face"),
    (photo(), [(0, 0, 30, 30), (50, 50, 30, 30)], "many_faces", "More than one face"),
])
def test_each_photo_error_has_plain_message(ready, monkeypatch, data, faces, code, words):
    monkeypatch.setattr(predict, "detect_faces", lambda img: faces)
    r = ready().post("/api/predict", data=data)
    assert (r.status_code, r.json["code"]) == (400, code)
    assert words in r.json["message"]


def test_faces_can_be_shown_and_classified(ready):
    c = ready()
    faces = c.get("/api/faces").json["faces"]
    assert len(faces) in (4, 5)
    assert c.get("/api/faces/0").mimetype == "image/png"
    assert "verdict" in c.post("/api/faces/0/predict").json


def test_face_number_out_of_range_is_404(ready):
    assert ready().get("/api/faces/99").status_code == 404
    assert ready().post("/api/faces/99/predict").status_code == 404


def test_review_progress_survives_restart(ready):
    first = ready()
    assert first.get("/api/review").json["total"] == 12
    assert first.post("/api/review/0", json={"answer": "doubtful"}).status_code == 200
    again = ready().get("/api/review").json
    assert again["done"] == 1 and again["items"][0]["answer"] == "doubtful"


def test_review_refuses_other_answers(ready):
    assert ready().post("/api/review/0", json={"answer": "maybe"}).status_code == 400
    assert ready().post("/api/review/99", json={"answer": "ok"}).status_code == 404


def test_label_check_status_on_dataset_tab(ready):
    c = ready()
    label = lambda: c.get("/api/dataset").json["checks"][-1]["result"]
    assert label() == "Not done yet"
    c.post("/api/review/0", json={"answer": "doubtful"})
    assert label() == "1 of 12 checked"
    for i in range(1, 12):
        c.post(f"/api/review/{i}", json={"answer": "ok"})
    assert label() == "1 doubtful"


def test_post_from_another_site_is_refused(ready):
    c = ready()
    assert c.post("/api/review/0", json={"answer": "ok"}, headers={"Origin": "https://example.com"}).status_code == 403
    assert c.post("/api/review/0", json={"answer": "ok"}, headers={"Origin": "http://localhost"}).status_code == 200


def test_unknown_host_name_is_refused(ready):
    assert ready().get("/api/faces/0", headers={"Host": "evil.example:8530"}).status_code == 403


def test_challenge_hides_every_answer_until_the_end(ready, tmp_path):
    c = ready()
    start = c.get("/api/challenge").json
    n = start["total"]
    assert start == {"ready": True, "total": n, "answers": [None] * n} and n >= 2
    image = c.get("/api/challenge/0/image")
    assert image.mimetype == "image/png" and "Content-Disposition" not in image.headers
    for i in range(n):
        assert "result" not in c.get("/api/challenge").json
        assert c.post(f"/api/challenge/{i}", json={"answer": "sad"}).json == {"saved": True}
    c = ready()
    r = c.get("/api/challenge").json["result"]
    assert r["total"] == n and r["by_emotion"]["sad"]["you"] == n // 2 and r["by_emotion"]["neutral"]["you"] == 0
    assert c.post("/api/challenge/0", json={"answer": "neutral"}).status_code == 409


def test_challenge_answers_can_be_changed_before_the_end_and_must_be_valid(ready):
    c = ready()
    c.post("/api/challenge/0", json={"answer": "sad"})
    c.post("/api/challenge/0", json={"answer": "neutral"})
    assert ready().get("/api/challenge").json["answers"][0] == "neutral"
    assert c.post("/api/challenge/0", json={"answer": "happy"}).status_code == 400
    assert c.post("/api/challenge/99", json={"answer": "sad"}).status_code == 404
    assert c.get("/api/challenge/99/image").status_code == 404


def test_challenge_needs_a_trained_model(empty):
    assert empty.get("/api/challenge").json == {"ready": False}
    assert empty.post("/api/challenge/0", json={"answer": "sad"}).status_code == 404
