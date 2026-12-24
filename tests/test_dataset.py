import shutil
import zipfile

import pytest
from PIL import Image

from emotion import dataset
from emotion.config import CLASSES
from emotion.dataset import DatasetError, check, label_sample, prepare


def zip_folder(folder, target, prefix="", extra=()):
    with zipfile.ZipFile(target, "w") as z:
        for f in folder.rglob("*"):
            if f.is_file():
                z.write(f, prefix + str(f.relative_to(folder)))
        for name in extra:
            z.writestr(name, b"junk")
    return target


def test_wrapper_folder_and_mac_files_ignored(make_dataset, tmp_path):
    src = make_dataset(2)
    z = zip_folder(src, tmp_path / "d.zip", "Facial images/", [
        "__MACOSX/Facial images/train/happy/._0.png",
        "Facial images/train/happy/.DS_Store",
        "Facial images/train/happy/._1.png",
    ])
    result = check(prepare(z, tmp_path / "data"))
    assert result["counts"] == {s: {c: 2 for c in CLASSES} for s in ("train", "validation", "test")}
    assert result["unreadable"] == []


def test_missing_emotion_folder_named_in_error(make_dataset, tmp_path):
    src = make_dataset(1)
    shutil.rmtree(src / "validation" / "sad")
    with pytest.raises(DatasetError, match="validation/sad"):
        prepare(zip_folder(src, tmp_path / "d.zip"), tmp_path / "data")


def test_zip_cannot_write_outside_data_dir(make_dataset, tmp_path):
    z = zip_folder(make_dataset(1), tmp_path / "d.zip", extra=["../x"])
    with pytest.raises(DatasetError):
        prepare(z, tmp_path / "data")
    assert not (tmp_path / "x").exists()


def test_unreadable_file_reported_not_fatal(make_dataset):
    root = make_dataset(2)
    (root / "train" / "happy" / "0.png").write_bytes(b"not a picture")
    result = check(root)
    assert result["unreadable"] == ["train/happy/0.png"]
    assert result["counts"]["train"]["happy"] == 1
    assert "train/happy/0.png" in result["excluded_from_train"]


def test_exact_copy_of_test_image_excluded_from_train(make_dataset):
    root = make_dataset(2)
    shutil.copy(root / "test" / "sad" / "0.png", root / "train" / "sad" / "copy.png")
    result = check(root)
    assert result["excluded_from_train"] == ["train/sad/copy.png"]
    assert ["test/sad/0.png", "train/sad/copy.png"] in result["exact_duplicates"]
    assert (root / "train" / "sad" / "copy.png").exists()


def test_near_copy_listed_and_excluded(make_dataset):
    root = make_dataset(2)
    original = Image.open(root / "test" / "sad" / "0.png")
    original.point(lambda v: min(255, v + 3)).save(root / "train" / "sad" / "near.png")
    result = check(root)
    assert result["near_duplicates"] == [["train/sad/near.png", "test/sad/0.png"]]
    assert result["excluded_from_train"] == ["train/sad/near.png"]


def test_merely_similar_pictures_are_not_copies(make_dataset):
    root = make_dataset(2)
    a = Image.open(root / "test" / "sad" / "0.png")
    b = Image.open(root / "train" / "sad" / "0.png")
    Image.blend(a, b, 0.45).save(root / "train" / "sad" / "similar.png")
    assert check(root)["near_duplicates"] == []


def test_recheck_uses_the_unpacked_data(make_dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(dataset, "DATA_DIR", make_dataset(1))
    monkeypatch.setattr(dataset, "RESULTS_DIR", tmp_path / "results")
    dataset.main("--recheck")
    assert (tmp_path / "results" / "dataset.json").exists()


def test_label_sample_is_25_per_emotion_and_repeatable(make_dataset):
    root = make_dataset({"train": 30, "validation": 1, "test": 1})
    sample = label_sample(root, ["train/happy/0.png"])
    assert sample == label_sample(root, ["train/happy/0.png"])
    assert len(set(sample)) == 100
    assert all(sum(p.startswith(f"train/{c}/") for p in sample) == 25 for c in CLASSES)
    assert "train/happy/0.png" not in sample


def test_grey_picture_saved_as_rgb_counts_as_grey(make_dataset):
    root = make_dataset(1)
    for p in root.rglob("*.png"):
        Image.open(p).convert("RGB").save(p)
    assert check(root)["sizes"] == {"48 × 48 grey": 12}


def test_empty_emotion_folder_is_an_error(make_dataset):
    root = make_dataset(1)
    (root / "train" / "sad" / "0.png").rename(root / "train" / "sad" / "0.webp")
    with pytest.raises(DatasetError, match="train/sad"):
        check(root)


def test_files_of_other_types_are_reported(make_dataset):
    root = make_dataset(1)
    (root / "train" / "sad" / "extra.webp").write_bytes(b"x")
    assert check(root)["skipped"] == ["train/sad/extra.webp"]


def test_damaged_zip_does_not_block_the_next_try(make_dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(dataset, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(dataset, "RESULTS_DIR", tmp_path / "results")
    good = zip_folder(make_dataset(1), tmp_path / "good.zip")
    raw = bytearray(good.read_bytes())
    raw[200:230] = b"\0" * 30
    (tmp_path / "bad.zip").write_bytes(raw)
    with pytest.raises(SystemExit, match="zip"):
        dataset.main(tmp_path / "bad.zip")
    dataset.main(good)
    assert (tmp_path / "results" / "dataset.json").exists()
