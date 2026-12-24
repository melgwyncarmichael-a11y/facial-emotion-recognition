import json

import pytest
import torch

from emotion import evaluate, train as training
from emotion.models import MODELS, ModelSpec

MOCKUP = [[29, 0, 1, 2], [1, 22, 0, 9], [1, 0, 30, 1], [2, 5, 0, 25]]


def labels_from(matrix):
    true, pred = [], []
    for t, row in enumerate(matrix):
        for p, n in enumerate(row):
            true += [t] * n
            pred += [p] * n
    return true, pred


def test_mockup_matrix_gives_mockup_scores():
    s = evaluate.score(*labels_from(MOCKUP))
    assert s["matrix"] == MOCKUP
    assert (s["correct"], s["total"]) == (106, 128)
    assert round(s["accuracy"], 3) == 0.828
    assert round(s["macro_f1"], 2) == 0.83
    assert round(s["per_class"]["surprise"]["f1"], 2) == 0.95
    assert round(s["per_class"]["sad"]["recall"], 3) == 0.688
    assert round(s["per_class"]["neutral"]["precision"], 3) == 0.676


def test_never_predicted_class_scores_zero():
    s = evaluate.score([0, 1, 2, 3], [0, 0, 2, 3])
    assert s["per_class"]["sad"] == {"recall": 0.0, "precision": 0.0, "f1": 0.0}


def test_winner_has_best_validation_f1_not_accuracy():
    assert evaluate.pick_winner({"a": {"val_f1": 0.7, "val_acc": 0.9}, "b": {"val_f1": 0.8, "val_acc": 0.8}}) == "b"


@pytest.fixture
def trained(make_dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(training, "device", lambda: torch.device("cpu"))
    monkeypatch.setattr(evaluate, "device", lambda: torch.device("cpu"))
    for name in list(MODELS):
        monkeypatch.delitem(MODELS, name)
    for name in ("one", "two"):
        monkeypatch.setitem(MODELS, name, ModelSpec(name, "note", 48, 1, lambda pretrained: torch.nn.Sequential(
            torch.nn.Flatten(), torch.nn.Linear(48 * 48, 4))))
    root = make_dataset(3)
    for name in MODELS:
        training.train(name, root, [], tmp_path / "models", max_epochs=1)
    return root, tmp_path / "models", tmp_path / "results"


def test_test_images_are_scored_once_and_only_for_the_winner(trained, monkeypatch):
    splits = []
    real = evaluate.load_split
    monkeypatch.setattr(evaluate, "load_split", lambda root, split, size: splits.append(split) or real(root, split, size))
    first = evaluate.finish(*trained)
    second = evaluate.finish(*trained)
    assert splits.count("test") == 1
    assert second["test"] == first["test"]
    assert first["test"]["total"] == 12
    assert "test" not in first["models"]["one"]
    assert json.loads((trained[2] / "results.json").read_text())["winner"] == first["winner"]


def test_changed_winner_weights_are_scored_again(trained, monkeypatch):
    first = evaluate.finish(*trained)
    path = trained[1] / f"{first['winner']}.pt"
    torch.save({k: v + 1 for k, v in torch.load(path).items()}, path)
    splits = []
    real = evaluate.load_split
    monkeypatch.setattr(evaluate, "load_split", lambda root, split, size: splits.append(split) or real(root, split, size))
    evaluate.finish(*trained)
    assert "test" in splits


def test_confidence_counts_answers_and_right_ones_at_each_cutoff():
    probs = torch.tensor([[.9, .1, 0, 0], [.7, .3, 0, 0], [.55, .45, 0, 0], [.2, .8, 0, 0]])
    c = evaluate.confidence(probs, [0, 1, 0, 1])
    at = lambda e, cut: tuple(c["by_emotion"][e][k][c["cutoffs"].index(cut)] for k in ("answered", "right"))
    assert c["images"] == 4 and c["by_emotion"]["happy"]["leaned"] == 3
    assert at("happy", 50) == (3, 2)
    assert at("happy", 60) == (2, 1)
    assert at("happy", 80) == (1, 1)
    assert at("sad", 60) == (1, 1)
    assert at("neutral", 60) == (0, 0)
    assert sum(b["images"] for b in c["bands"]) == 4
    band = next(b for b in c["bands"] if b["from"] == 70)
    assert (band["images"], band["right"]) == (1, 0) and abs(band["confidence"] - .7) < 1e-6


def test_confidence_is_added_to_old_results_without_scoring_the_test_again(trained, monkeypatch):
    evaluate.finish(*trained)
    path = trained[2] / "results.json"
    old = json.loads(path.read_text())
    del old["confidence"]
    path.write_text(json.dumps(old))
    splits = []
    real = evaluate.load_split
    monkeypatch.setattr(evaluate, "load_split", lambda root, split, size: splits.append(split) or real(root, split, size))
    new = evaluate.finish(*trained)
    assert splits == ["validation"]
    assert new["test"] == old["test"] and new["confidence"]["images"] == 12


def test_finish_refuses_while_a_model_is_untrained(trained):
    (trained[1] / "two.json").unlink()
    with pytest.raises(SystemExit, match="two"):
        evaluate.finish(*trained)


def test_finish_refuses_models_trained_on_other_data(trained):
    training.train("two", trained[0], ["train/sad/0.png"], trained[1], max_epochs=1)
    with pytest.raises(SystemExit, match="two"):
        evaluate.finish(*trained)


def test_changed_test_images_are_scored_again(trained):
    evaluate.finish(*trained)
    for p in (trained[0] / "test").rglob("0.png"):
        p.unlink()
    assert evaluate.finish(*trained)["test"]["total"] == 8


def test_dashboard_weights_change_only_with_the_scores(trained):
    r = evaluate.finish(*trained)
    final = (trained[1] / "final.pt").read_bytes()
    (trained[1] / f"{r['winner']}.pt").write_bytes(b"newer weights")
    assert (trained[1] / "final.pt").read_bytes() == final
