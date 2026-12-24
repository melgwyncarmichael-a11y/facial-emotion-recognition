import json
import re

from emotion.public import page, snapshot

RESULTS = {"ready": True, "winner": "simple_cnn", "weights": "abc123", "test_data": "def456", "test": {"total": 128}}
DUEL = {"ready": True, "total": 50, "answers": ["sad"] * 50,
        "result": {"total": 50, "you": 44, "model": 43, "both_right": 40, "only_you": 4, "only_model": 3, "both_wrong": 3,
                   "title": "You got 44 of 50, the model got 43", "text": "The same score.",
                   "rows": [{"path": "test/sad/1.jpg"}]}}


def made():
    return snapshot(RESULTS, {"ready": True, "title": "</script><b>"}, DUEL)


def test_snapshot_leaves_out_file_names_answers_and_checksums():
    text = json.dumps(made())
    for private in ("abc123", "def456", "test/sad", "rows", "answers", "You got"):
        assert private not in text
    assert made()["challenge"]["result"]["title"] == "I got 44 of 50, the model got 43"
    assert "40" in made()["challenge"]["result"]["text"]


def test_page_is_one_file_with_only_the_shareable_tabs():
    html = page(made())
    assert re.findall(r'<main id="tab-(\w+)"', html) == ["results", "models", "meaning"]
    assert re.findall(r'<a href="#(\w+)"', html) == ["results", "models", "meaning"]
    assert "/static/" not in html and "url(fonts/" not in html
    assert "Runs only on this laptop" not in html


def test_page_data_cannot_close_its_own_script():
    assert "</script><b>" not in page(made())
