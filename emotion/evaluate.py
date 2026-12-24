"""Pick the winner on validation, then score it once on the test images."""
import hashlib
import json
import shutil
from pathlib import Path

import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from emotion.config import CLASSES, CUTOFF, MODELS_DIR, RESULTS_DIR
from emotion.models import MODELS
from emotion.train import device, fingerprint_of, load_split, predict_all


def score(y_true, y_pred):
    ids = range(len(CLASSES))
    matrix = confusion_matrix(y_true, y_pred, labels=ids)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=ids, average=None, zero_division=0)
    correct, total = int(matrix.trace()), int(matrix.sum())
    return {
        "matrix": matrix.tolist(), "correct": correct, "total": total,
        "accuracy": correct / total, "macro_f1": float(f1.mean()),
        "per_class": {c: {"recall": float(recall[i]), "precision": float(precision[i]), "f1": float(f1[i])}
                      for i, c in enumerate(CLASSES)},
    }


def confidence(probs, y_true):
    """How often the model answers, and is right, at every cut-off. Counts are by the emotion it leans to."""
    top, pred = probs.double().max(1)
    hit, cuts = pred == torch.as_tensor(y_true), list(range(25, 96))
    by_emotion = {}
    for i, c in enumerate(CLASSES):
        kept = [(pred == i) & (top >= cut / 100 - 1e-6) for cut in cuts]
        by_emotion[c] = {"leaned": int((pred == i).sum()), "answered": [int(k.sum()) for k in kept],
                         "right": [int((k & hit).sum()) for k in kept]}
    bands, edges = [], [0, 40, 50, 60, 70, 80, 90, 101]
    for low, high in zip(edges, edges[1:]):
        band = (top >= low / 100 - 1e-6) & (top < high / 100 - 1e-6)
        if band.any():
            bands.append({"from": low, "to": min(high, 100), "images": int(band.sum()),
                          "confidence": top[band].mean().item(), "right": int((band & hit).sum())})
    return {"images": len(probs), "cutoffs": cuts, "by_emotion": by_emotion, "bands": bands}


def pick_winner(runs):
    return max(runs, key=lambda name: runs[name]["val_f1"])


def load_model(name, models_dir, dev, file=None):
    model = MODELS[name].build(pretrained=False)
    model.load_state_dict(torch.load(Path(models_dir) / (file or f"{name}.pt"), map_location="cpu", weights_only=True))
    return model.to(dev).eval()


def finish(root, models_dir, results_dir, excluded=()):
    models_dir, target = Path(models_dir), Path(results_dir) / "results.json"
    waiting = [n for n in MODELS if not (models_dir / f"{n}.json").exists()]
    if waiting:
        raise SystemExit("Not trained yet: " + ", ".join(waiting))
    runs = {n: json.loads((models_dir / f"{n}.json").read_text()) for n in MODELS}
    now = fingerprint_of(root, ("train", "validation"), excluded)
    stale = [n for n in MODELS if runs[n].pop("fingerprint", None) != now]
    if stale:
        raise SystemExit("The dataset has changed since these were trained. Train them again: " + ", ".join(stale))
    winner, test_data = pick_winner(runs), fingerprint_of(root, ("test",))
    weights = hashlib.sha256((models_dir / f"{winner}.pt").read_bytes()).hexdigest()
    old = json.loads(target.read_text()) if target.exists() else {}
    # Validation and training pictures cannot have changed here: the fingerprint above covers them.
    scored = (old.get("winner"), old.get("weights"), old.get("test_data")) == (winner, weights, test_data)
    if scored and "confidence" in old:
        test, not_sure, sure = old["test"], old["val_not_sure_rate"], old["confidence"]
    else:
        spec, dev = MODELS[winner], device()
        model = load_model(winner, models_dir, dev)
        images, labels = load_split(root, "validation", spec.size)
        probs = predict_all(model, images, spec, dev)
        not_sure, sure = (probs.max(1).values < CUTOFF).float().mean().item(), confidence(probs, labels)
        if scored:
            test = old["test"]
        else:
            images, labels = load_split(root, "test", spec.size)
            test = score(labels, predict_all(model, images, spec, dev).argmax(1))
    result = {
        "winner": winner, "weights": weights, "test_data": test_data, "test": test, "val_not_sure_rate": not_sure,
        "confidence": sure,
        "models": {n: {"label": MODELS[n].label, "note": MODELS[n].note, **runs[n]} for n in MODELS},
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    # The dashboard uses this copy, so later training cannot swap the model behind these scores.
    shutil.copyfile(models_dir / f"{winner}.pt", models_dir / "final.pt")
    target.write_text(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    data = json.loads((RESULTS_DIR / "dataset.json").read_text())
    r = finish(data["root"], MODELS_DIR, RESULTS_DIR, data["excluded_from_train"])
    print(f"Winner: {r['winner']}. Test: {r['test']['correct']} of {r['test']['total']} correct, "
          f"macro F1 {r['test']['macro_f1']:.2f}. Not sure on {r['val_not_sure_rate']:.0%} of validation images.")
