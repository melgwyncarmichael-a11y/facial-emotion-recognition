"""One photo in, one face out, four scores back. Nothing is written to disk."""
import base64
import io
import threading
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

from emotion.config import CLASSES, CUTOFF, MAX_UPLOAD_BYTES
from emotion.evaluate import load_model
from emotion.models import MODELS, preprocess

DETECTOR = str(Path(__file__).parent / "assets" / "face_detector.onnx")
MAX_PIXELS = 60_000_000

MESSAGES = {
    "bad_file": "That file could not be opened. Choose a JPG or PNG photo.",
    "too_big": "That photo is too big. Choose one under 10 MB and 60 megapixels.",
    "no_face": "No face found. Try a clear photo of one face looking at the camera.",
    "many_faces": "More than one face found. Choose a photo with just one.",
}


class PhotoError(Exception):
    def __init__(self, code):
        super().__init__(MESSAGES[code])
        self.code = code


def read_photo(data):
    if len(data) > MAX_UPLOAD_BYTES:
        raise PhotoError("too_big")
    try:
        img = Image.open(io.BytesIO(data), formats=["JPEG", "PNG"])
        if img.width * img.height > MAX_PIXELS:
            raise PhotoError("too_big")
        img.load()
        img = ImageOps.exif_transpose(img)
    except Image.DecompressionBombError:
        raise PhotoError("too_big") from None
    except PhotoError:
        raise
    except Exception:  # Pillow raises many kinds of error for damaged files
        raise PhotoError("bad_file") from None
    if img.mode.startswith("I"):  # 16-bit grey
        img = Image.fromarray((np.asarray(img).astype(np.uint32) >> 8).astype(np.uint8))
    if img.has_transparency_data:
        img = img.convert("RGBA")
        img = Image.alpha_composite(Image.new("RGBA", img.size, "white"), img)
    return img.convert("RGB")


def detect_faces(img):
    """Face boxes as (x, y, width, height) in the photo's own pixels."""
    scale = min(1.0, 640 / max(img.size))
    small = img.convert("RGB").resize([max(1, round(s * scale)) for s in img.size])
    pad = max(small.size) // 5  # helps when the face fills the whole photo
    bgr = cv2.copyMakeBorder(np.asarray(small)[:, :, ::-1].copy(), pad, pad, pad, pad, cv2.BORDER_CONSTANT)
    detector = cv2.FaceDetectorYN.create(DETECTOR, "", (bgr.shape[1], bgr.shape[0]), score_threshold=0.7)
    _, found = detector.detect(bgr)
    if found is None:
        return []
    return [((x - pad) / scale, (y - pad) / scale, w / scale, h / scale) for x, y, w, h in found[:, :4].tolist()]


def find_face(img):
    """The one face in the photo, as a square crop."""
    faces = sorted(detect_faces(img), key=lambda f: f[2] * f[3], reverse=True)
    if not faces:
        raise PhotoError("no_face")
    x, y, w, h = faces[0]
    if any(f[2] * f[3] >= 0.1 * w * h for f in faces[1:]):
        raise PhotoError("many_faces")
    side = round(max(w, h) * 1.05)
    left, top = round(x + w / 2 - side / 2), round(y + h / 2 - side / 2)
    # Past the photo's edge, repeat the edge pixels.
    columns = np.clip(np.arange(left, left + side), 0, img.width - 1)
    rows = np.clip(np.arange(top, top + side), 0, img.height - 1)
    return Image.fromarray(np.asarray(img.convert("RGB"))[np.ix_(rows, columns)])


def explain(scores):
    first, second = sorted(CLASSES, key=lambda c: scores[c], reverse=True)[:2]
    if scores[first] >= CUTOFF:
        return {"verdict": first.capitalize(), "sure": True,
                "why": "The top score reaches the 60% cut-off, so the dashboard gives an answer."}
    close = scores[first] - scores[second] < 0.05
    return {"verdict": "Not sure", "sure": False,
            "why": f"{first.capitalize()} and {second} {'are almost tied' if close else 'score highest'}. "
                   "No score reaches the 60% cut-off, so the dashboard says so instead of guessing."}


class Predictor:
    def __init__(self, models_dir, winner):
        self.spec = MODELS[winner]
        self.model = load_model(winner, models_dir, torch.device("cpu"), "final.pt")
        self.lock = threading.Lock()

    def predict(self, img, crop):
        face = find_face(img) if crop else img
        with self.lock, torch.inference_mode():
            p = self.model(preprocess(face, self.spec)[None]).softmax(1)[0].tolist()
        scores = dict(zip(CLASSES, p))
        shown = face.convert("L")
        shown.thumbnail((400, 400))
        out = io.BytesIO()
        shown.save(out, "PNG")
        return {"scores": scores, **explain(scores), "crop_png": base64.b64encode(out.getvalue()).decode()}
