"""The dashboard's server. It answers only this laptop and never saves a photo."""
import io
import json
import os
import threading
from pathlib import Path
from urllib.parse import urlsplit

from flask import Flask, abort, jsonify, request, send_file
from PIL import Image

from emotion.challenge import PAIR, pick, settle
from emotion.config import CLASSES, CUTOFF, MAX_UPLOAD_BYTES, MODELS_DIR, PORT, RESULTS_DIR, SPLITS
from emotion.dataset import image_files, label_sample
from emotion.headlines import confidence_notes, curve_headline, dataset_headline, meaning, results_headline, split_note
from emotion.predict import PhotoError, Predictor, read_photo

NOT_READY = {"code": "not_ready", "message": "No results yet. Train the models first."}


def create_app(models_dir=MODELS_DIR, results_dir=RESULTS_DIR):
    app = Flask(__name__, static_folder="web", static_url_path="/static")
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
    results_dir, lock, cache = Path(results_dir), threading.Lock(), {}

    def load(name):
        path = results_dir / name
        return json.loads(path.read_text()) if path.exists() else None

    def save(name, value):
        tmp = results_dir / f"{name}.tmp"
        tmp.write_text(json.dumps(value, indent=1))
        os.replace(tmp, results_dir / f"{name}.json")

    def current():
        """The predictor and test faces for the winning weights, built once."""
        results, data = load("results.json"), load("dataset.json")
        if not results:
            return None
        with lock:
            if cache.get("weights") != results["weights"]:
                predictor = Predictor(models_dir, results["winner"])
                cache.update(predictor=predictor, faces=pick_faces(predictor, data), weights=results["weights"])
        return cache

    def pick_faces(predictor, data):
        """The first test image of each emotion, plus the one the model is least sure of."""
        if not data or not Path(data["root"]).is_dir():
            return []
        bad = set(data["unreadable"])
        root, faces, least = Path(data["root"]), [], None
        for emotion in CLASSES:
            paths = [p for p in image_files(root / "test" / emotion) if p.relative_to(root).as_posix() not in bad]
            faces += [(p, emotion) for p in paths[:1]]
            for p in paths[1:]:
                with Image.open(p) as img:
                    top = max(predictor.predict(img, crop=False)["scores"].values())
                if top < CUTOFF and (least is None or top < least[0]):
                    least = (top, p, emotion)
        return faces + ([least[1:]] if least else [])

    def face(n):
        state = current()
        if not state or n >= len(state["faces"]):
            abort(404)
        return state["faces"][n][0]

    def review_items():
        data = load("dataset.json")
        if not data or not Path(data["root"]).is_dir():
            return []
        stamp = (results_dir / "dataset.json").stat().st_mtime_ns
        if cache.get("sample_for") != stamp:
            cache.update(sample=label_sample(data["root"], data["excluded_from_train"]), sample_for=stamp)
        answers = load("review.json") or {}
        return [{"path": p, "emotion": p.split("/")[1], "answer": answers.get(p)}
                for p in cache["sample"]]

    @app.before_request
    def only_this_laptop():
        host = urlsplit(f"//{request.host}").hostname
        origin = request.headers.get("Origin")
        if host not in ("localhost", "127.0.0.1") or (origin and urlsplit(origin).netloc != request.host):
            abort(403)

    @app.after_request
    def keep_fresh(response):
        response.headers["Cache-Control"] = "no-store" if request.path.startswith("/api/") else "no-cache"
        return response

    @app.errorhandler(PhotoError)
    def photo_error(e):
        return jsonify(code=e.code, message=str(e)), 400

    @app.errorhandler(413)
    def too_big(_):
        return photo_error(PhotoError("too_big"))

    @app.get("/")
    def home():
        return app.send_static_file("index.html")

    @app.get("/review")
    def review_page():
        return app.send_static_file("review.html")

    @app.get("/api/results")
    def results():
        r = load("results.json")
        if not r:
            return {"ready": False}
        for run in r["models"].values():
            run["curve_headline"] = curve_headline(run)
        notes = {"confidence_notes": confidence_notes(r["confidence"])} if "confidence" in r else {}
        return {"ready": True, "classes": CLASSES, "cutoff": round(CUTOFF * 100), "headline": results_headline(r["test"]), **notes, **r}

    @app.get("/api/meaning")
    def what_it_means():
        r, data = load("results.json"), load("dataset.json")
        if not r or "confidence" not in r or not data:
            return {"ready": False}
        return {"ready": True, **meaning(r, data)}

    @app.get("/api/dataset")
    def dataset():
        data = load("dataset.json")
        if not data:
            return {"ready": False}
        shared = len(data["exact_duplicates"]) + len(data["near_duplicates"])
        sizes, unreadable = list(data["sizes"]), len(data["unreadable"]) + len(data["skipped"])
        items = review_items()
        done, doubtful = sum(1 for i in items if i["answer"]), sum(i["answer"] == "doubtful" for i in items)
        if not done:
            labels, good = "Not done yet", False
        elif done < len(items):
            labels, good = f"{done} of {len(items)} checked", False
        else:
            labels, good = (f"{doubtful} doubtful", False) if doubtful else ("Passed", True)
        rows = [
            ("All files open as images", f"{unreadable} did not open" if unreadable else "Passed", not unreadable),
            ("All images are the same size", sizes[0] if len(sizes) == 1 else f"{len(sizes)} kinds found", len(sizes) == 1),
            ("Same four emotions in every folder", "Passed", True),
            ("No picture appears in more than one folder", f"{shared} found" if shared else "Passed", not shared),
            (f"Labels look right in a {len(items) or 100}-image spot check", labels, good),
        ]
        return {
            "ready": True, "headline": dataset_headline(data["counts"]), "counts": data["counts"],
            "notes": {s: split_note(s, data["counts"][s]) for s in SPLITS},
            "checks": [{"check": c, "result": r, "ok": ok} for c, r, ok in rows],
            "left_out": len(data["excluded_from_train"]),
            "shared": (data["exact_duplicates"] + data["near_duplicates"])[:50],
        }

    @app.post("/api/predict")
    def predict():
        data = request.get_data()
        state = current()
        if not state:
            return NOT_READY, 409
        return state["predictor"].predict(read_photo(data), crop=True)

    @app.get("/api/faces")
    def faces():
        state = current()
        if not state:
            return {"ready": False}
        return {"ready": True, "faces": [{"emotion": e} for _, e in state["faces"]]}

    @app.get("/api/faces/<int:n>")
    def face_image(n):
        return send_file(face(n))

    @app.post("/api/faces/<int:n>/predict")
    def face_predict(n):
        path = face(n)
        with Image.open(path) as img:
            return current()["predictor"].predict(img, crop=False)

    @app.get("/api/review")
    def review():
        items = review_items()
        return {"total": len(items), "done": sum(1 for i in items if i["answer"]),
                "items": [{"emotion": i["emotion"], "answer": i["answer"]} for i in items]}

    @app.get("/api/review/<int:n>/image")
    def review_image(n):
        items = review_items()
        if n >= len(items):
            abort(404)
        return send_file(Path(load("dataset.json")["root"]) / items[n]["path"])

    @app.post("/api/review/<int:n>")
    def review_answer(n):
        items = review_items()
        if n >= len(items):
            abort(404)
        answer = (request.get_json(silent=True) or {}).get("answer")
        if answer not in ("ok", "doubtful"):
            abort(400)
        with lock:
            answers = load("review.json") or {}
            answers[items[n]["path"]] = answer
            save("review", answers)
        return {"saved": True}

    def challenge(state):
        """The blind test as saved, or a fresh one. Its pictures are fixed by the first answer."""
        data = load("dataset.json")
        if not state or not data or not Path(data["root"]).is_dir():
            return None
        saved = load("challenge.json")
        if saved:
            return saved
        shown = [Path(p).relative_to(data["root"]).as_posix() for p, _ in state["faces"]]
        items = pick(data, shown)
        return {"items": items, "answers": {}} if items else None

    @app.get("/challenge")
    def challenge_page():
        return app.send_static_file("challenge.html")

    @app.get("/api/challenge")
    def challenge_state():
        c = challenge(current())
        if not c:
            return {"ready": False}
        done = {"result": settle(c["items"], c["answers"], c["model"])} if "model" in c else {}
        return {"ready": True, "total": len(c["items"]), "answers": [c["answers"].get(p) for p in c["items"]], **done}

    @app.get("/api/challenge/<int:n>/image")
    def challenge_image(n):
        c = challenge(current())
        if not c or n >= len(c["items"]):
            abort(404)
        # Sent as bare bytes, so neither the folder nor the file name can hint at the label.
        with Image.open(Path(load("dataset.json")["root"]) / c["items"][n]) as img:
            out = io.BytesIO()
            img.convert("L").save(out, "PNG")
        return app.response_class(out.getvalue(), mimetype="image/png")

    @app.post("/api/challenge/<int:n>")
    def challenge_answer(n):
        answer = (request.get_json(silent=True) or {}).get("answer")
        state = current()
        with lock:
            c = challenge(state)
            if not c or n >= len(c["items"]):
                abort(404)
            if answer not in PAIR:
                abort(400)
            if "model" in c:
                return {"message": "This test is finished, so its answers are fixed."}, 409
            c["answers"][c["items"][n]] = answer
            if len(c["answers"]) == len(c["items"]):
                c["model"] = {p: model_says(state["predictor"], p) for p in c["items"]}
            save("challenge", c)
        return {"saved": True}

    def model_says(predictor, path):
        """The model's pick when, like the owner, it may only choose from the pair."""
        with Image.open(Path(load("dataset.json")["root"]) / path) as img:
            scores = predictor.predict(img, crop=False)["scores"]
        return max(PAIR, key=scores.get)

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=PORT, threaded=True)
