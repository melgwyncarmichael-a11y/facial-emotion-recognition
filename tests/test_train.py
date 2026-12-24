import shutil
from collections import Counter

import pytest
import torch
from PIL import Image

from emotion import train as training
from emotion.config import CLASSES
from emotion.models import MODELS, ModelSpec, preprocess


@pytest.fixture(autouse=True)
def small_and_on_cpu(monkeypatch):
    monkeypatch.setattr(training, "device", lambda: torch.device("cpu"))
    tiny = ModelSpec("Tiny", "", 48, 1, lambda pretrained: torch.nn.Sequential(
        torch.nn.Flatten(), torch.nn.Linear(48 * 48, 4)))
    monkeypatch.setitem(MODELS, "tiny", tiny)


@pytest.mark.parametrize("name", ["simple_cnn", "deeper_cnn", "vgg16", "efficientnet"])
def test_every_model_outputs_four_scores(name):
    spec = MODELS[name]
    x = preprocess(Image.new("RGB", (120, 90)), spec)
    assert x.shape == (spec.channels, spec.size, spec.size)
    model = spec.build(pretrained=False).eval()
    assert model(x[None]).shape == (1, 4)


def test_excluded_files_not_loaded(make_dataset):
    root = make_dataset(2)
    images, labels = training.load_split(root, "train", 48, ["train/sad/1.png"])
    assert images.shape == (7, 48, 48)
    assert Counter(labels.tolist())[CLASSES.index("sad")] == 1


def test_class_weights_favour_smaller_class():
    w = training.class_weights(torch.tensor([0, 0, 0, 1, 2, 2, 3, 3]))
    assert w[1] == pytest.approx(3 * w[0])
    assert w[1] > w[2] > w[0]


def test_augmentation_only_on_training_images(make_dataset, tmp_path, monkeypatch):
    seen = []
    real = training.augment
    monkeypatch.setattr(training, "augment", lambda x: seen.append(len(x)) or real(x))
    training.train("tiny", make_dataset({"train": 3, "validation": 2, "test": 1}), [], tmp_path / "m", max_epochs=1)
    assert sum(seen) == 12


def test_training_never_opens_test_folder(make_dataset, tmp_path):
    root = make_dataset(2)
    shutil.rmtree(root / "test")
    result = training.train("tiny", root, [], tmp_path / "m", max_epochs=1)
    assert len(result["history"]) == 1


def test_resume_continues_from_last_epoch(make_dataset, tmp_path):
    root = make_dataset(3)
    first = training.train("tiny", root, [], tmp_path / "m", max_epochs=2)
    second = training.train("tiny", root, [], tmp_path / "m", max_epochs=4)
    assert [h["epoch"] for h in second["history"]] == [1, 2, 3, 4]
    assert second["history"][:2] == first["history"]


def test_changed_training_data_starts_again(make_dataset, tmp_path):
    root = make_dataset(3)
    training.train("tiny", root, [], tmp_path / "m", max_epochs=2)
    again = training.train("tiny", root, ["train/sad/0.png"], tmp_path / "m", max_epochs=1)
    assert [h["epoch"] for h in again["history"]] == [1]


def test_best_epoch_is_the_highest_validation_f1(make_dataset, tmp_path):
    r = training.train("tiny", make_dataset(3), [], tmp_path / "m", max_epochs=5)
    best = max(h["val_f1"] for h in r["history"])
    assert r["val_f1"] == best == r["history"][r["best_epoch"] - 1]["val_f1"]


def test_replaced_pictures_with_the_same_names_start_again(make_dataset, tmp_path):
    root = make_dataset(3)
    first = training.train("tiny", root, [], tmp_path / "m", max_epochs=2)
    for p in (root / "train").rglob("*.png"):
        Image.open(p).rotate(180).save(p)
    again = training.train("tiny", root, [], tmp_path / "m", max_epochs=2)
    assert again["history"] != first["history"]


def test_interrupted_retraining_leaves_no_finished_result(make_dataset, tmp_path, monkeypatch):
    root = make_dataset(3)
    training.train("tiny", root, [], tmp_path / "m", max_epochs=1)
    calls = []

    def stop(x):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return x

    monkeypatch.setattr(training, "augment", stop)
    with pytest.raises(KeyboardInterrupt):
        training.train("tiny", root, ["train/sad/0.png"], tmp_path / "m", max_epochs=3)
    assert not (tmp_path / "m" / "tiny.json").exists()


def test_saved_weights_match_the_best_epoch(make_dataset, tmp_path):
    root = make_dataset(3)
    r = training.train("tiny", root, [], tmp_path / "m", max_epochs=5)
    model = MODELS["tiny"].build(False)
    model.load_state_dict(torch.load(tmp_path / "m" / "tiny.pt"))
    x, y = training.load_split(root, "validation", 48)
    guess = training.predict_all(model, x, MODELS["tiny"], torch.device("cpu")).argmax(1)
    assert (guess == y).float().mean().item() == pytest.approx(r["val_acc"])


def test_broken_numbers_stop_training(make_dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(training, "augment", lambda x: x * float("nan"))
    with pytest.raises(SystemExit, match="tiny"):
        training.train("tiny", make_dataset(2), [], tmp_path / "m", max_epochs=1)
    assert not (tmp_path / "m" / "tiny.json").exists()


def test_large_photo_is_as_soft_as_the_training_images():
    big = Image.effect_noise((800, 800), 90)
    small = big.resize((48, 48), Image.BILINEAR)
    for name in ("deeper_cnn", "vgg16"):
        assert torch.allclose(preprocess(big, MODELS[name]), preprocess(small, MODELS[name]))
