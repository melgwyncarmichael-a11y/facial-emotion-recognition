import io

import numpy as np
import pytest
import torch
from PIL import Image

from emotion import predict
from emotion.models import MODELS, ModelSpec
from emotion.predict import PhotoError, Predictor, explain, find_face, read_photo


def encode(img, fmt="PNG", **kw):
    out = io.BytesIO()
    img.save(out, fmt, **kw)
    return out.getvalue()


def scores(happy=0.0, sad=0.0, surprise=0.0, neutral=0.0):
    return {"happy": happy, "sad": sad, "surprise": surprise, "neutral": neutral}


def test_sideways_photo_is_turned_upright():
    img = Image.new("RGB", (80, 40), "black")
    exif = Image.Exif()
    exif[0x0112] = 6
    assert read_photo(encode(img, "JPEG", exif=exif)).size == (40, 80)


def test_transparent_png_goes_on_white():
    assert read_photo(encode(Image.new("RGBA", (10, 10), (0, 0, 0, 0)))).getpixel((5, 5)) == (255, 255, 255)


def test_grey_and_16_bit_png_accepted():
    assert read_photo(encode(Image.new("L", (10, 10), 90))).getpixel((5, 5)) == (90, 90, 90)
    deep = Image.fromarray(np.full((10, 10), 128 * 256, dtype=np.uint16))
    assert read_photo(encode(deep)).getpixel((5, 5)) == (128, 128, 128)


@pytest.mark.parametrize("data", [b"", b"hello", encode(Image.new("RGB", (9, 9)), "GIF"),
                                  encode(Image.new("RGB", (200, 200), "red"))[:150]])
def test_not_a_whole_jpg_or_png_is_bad_file(data):
    with pytest.raises(PhotoError) as e:
        read_photo(data)
    assert e.value.code == "bad_file"


def test_over_10mb_is_too_big():
    with pytest.raises(PhotoError) as e:
        read_photo(b"x" * (10 * 1024 * 1024 + 1))
    assert e.value.code == "too_big"


def test_huge_picture_in_a_small_file_is_too_big():
    with pytest.raises(PhotoError) as e:
        read_photo(encode(Image.new("1", (12000, 12000))))
    assert e.value.code == "too_big"


@pytest.mark.parametrize("faces, code", [([], "no_face"), ([(0, 0, 30, 30), (50, 0, 28, 28)], "many_faces")])
def test_zero_and_two_detections_raise(monkeypatch, faces, code):
    monkeypatch.setattr(predict, "detect_faces", lambda img: faces)
    with pytest.raises(PhotoError) as e:
        find_face(Image.new("RGB", (100, 100)))
    assert e.value.code == code


def test_tiny_background_face_is_ignored(monkeypatch):
    monkeypatch.setattr(predict, "detect_faces", lambda img: [(20, 20, 60, 70), (0, 0, 8, 8)])
    crop = find_face(Image.new("RGB", (100, 100)))
    assert crop.width == crop.height >= 70


def test_face_at_the_edge_still_gives_a_square(monkeypatch):
    monkeypatch.setattr(predict, "detect_faces", lambda img: [(-10, -5, 60, 80)])
    crop = find_face(Image.new("RGB", (100, 100), "white"))
    assert crop.width == crop.height
    assert crop.convert("L").getextrema() == (255, 255)


def test_real_detector_finds_no_face_in_a_blank_picture():
    assert predict.detect_faces(Image.new("RGB", (300, 200), "grey")) == []


def test_exactly_60_is_sure():
    r = explain(scores(happy=0.60, sad=0.40))
    assert r["sure"] and r["verdict"] == "Happy"


def test_59_9_is_not_sure():
    r = explain(scores(happy=0.599, sad=0.401))
    assert not r["sure"] and r["verdict"] == "Not sure"


def test_not_sure_names_top_two_emotions():
    assert explain(scores(0.03, 0.47, 0.02, 0.48))["why"].startswith("Neutral and sad are almost tied.")
    assert explain(scores(0.55, 0.25, 0.1, 0.1))["why"].startswith("Happy and sad score highest.")


def test_predict_returns_scores_and_the_crop(tmp_path, monkeypatch):
    spec = ModelSpec("Tiny", "", 48, 1, lambda pretrained: torch.nn.Sequential(
        torch.nn.Flatten(), torch.nn.Linear(48 * 48, 4)))
    monkeypatch.setitem(MODELS, "tiny", spec)
    torch.save(spec.build(False).state_dict(), tmp_path / "final.pt")
    monkeypatch.setattr(predict, "detect_faces", lambda img: [(10, 10, 50, 50)])
    p = Predictor(tmp_path, "tiny")
    r = p.predict(Image.new("RGB", (100, 100)), crop=True)
    assert set(r) == {"scores", "verdict", "sure", "why", "crop_png"}
    assert sum(r["scores"].values()) == pytest.approx(1)
    monkeypatch.setattr(predict, "detect_faces", lambda img: [])
    assert p.predict(Image.new("L", (48, 48)), crop=False)["crop_png"]
