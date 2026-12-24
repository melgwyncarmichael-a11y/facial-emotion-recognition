"""Train the models. Never reads the test folder."""
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import f1_score
from torch import nn
from torch.nn import functional as F

from emotion.config import CLASSES, MODELS_DIR, RESULTS_DIR, PATIENCE
from emotion.dataset import image_files
from emotion.models import MODELS, normalise, to_grey

BATCH = 64
HEAD_EPOCHS = 3  # pretrained models: epochs spent on the new top layer alone


def device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_split(root, split, size, excluded=()):
    """Every readable picture in a split as (n, size, size) bytes, plus labels."""
    root, excluded = Path(root), set(excluded)
    images, labels = [], []
    for label, emotion in enumerate(CLASSES):
        for path in image_files(root / split / emotion):
            if path.relative_to(root).as_posix() in excluded:
                continue
            try:
                with Image.open(path) as img:
                    images.append(to_grey(img, size))
            except (OSError, SyntaxError, ValueError):
                continue
            labels.append(label)
    return torch.from_numpy(np.stack(images)), torch.tensor(labels)


def class_weights(labels):
    n = torch.bincount(labels, minlength=len(CLASSES)).float()
    return len(labels) / (len(CLASSES) * n)


def augment(x):
    """Random flip, turn of up to 10 degrees, shift of up to 8% and zoom of up to 10%."""
    n = len(x)

    def rand(limit):
        return (torch.rand(n) * 2 - 1) * limit

    turn, zoom = rand(math.radians(10)), 1 + rand(0.10)
    flip = torch.where(torch.rand(n) < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(turn) * zoom, torch.sin(turn) * zoom
    theta = torch.stack([
        torch.stack([cos * flip, -sin, rand(0.16)], 1),
        torch.stack([sin * flip, cos, rand(0.16)], 1),
    ], 1).to(x.device)
    grid = F.affine_grid(theta, (n, 1, *x.shape[1:]), align_corners=False)
    # Clamping repeats the edge pixels, so no black border appears.
    return F.grid_sample(x[:, None], grid.clamp(-0.98, 0.98), align_corners=False)[:, 0]


def predict_all(model, images, spec, dev):
    model.eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(images), 256):
            x = images[i:i + 256].to(dev).float() / 255
            out.append(model(normalise(x, spec)).softmax(1).cpu())
    return torch.cat(out)


def fingerprint_of(root, splits, excluded=(), seed=42):
    """Changes whenever a picture, its name, its label or the training settings change."""
    h = hashlib.sha256(json.dumps([sorted(excluded), seed]).encode())
    for split in splits:
        for emotion in CLASSES:
            for p in image_files(Path(root) / split / emotion):
                h.update(p.relative_to(root).as_posix().encode() + hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def _save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train(name, root, excluded, out_dir, max_epochs=40, patience=PATIENCE, seed=42):
    """Train one model, or carry on from its last finished epoch."""
    spec, dev, out_dir = MODELS[name], device(), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint, summary = out_dir / f"{name}.checkpoint.pt", out_dir / f"{name}.json"
    fingerprint = fingerprint_of(root, ("train", "validation"), excluded, seed)
    torch.manual_seed(seed)

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True) if checkpoint.exists() else None
    if saved and saved["fingerprint"] != fingerprint:
        saved = None
    model = spec.build(pretrained=saved is None).to(dev)
    head, block = list(model.parameters()), []
    if spec.last_block:
        for p in model.parameters():
            p.requires_grad = False
        head, block = list(model.classifier.parameters()), list(spec.last_block(model).parameters())
        for p in head:
            p.requires_grad = True
    groups = [{"params": head, "lr": 1e-3}] + ([{"params": block, "lr": 1e-4}] if block else [])
    optimiser = torch.optim.AdamW(groups, weight_decay=1e-4)
    slower = torch.optim.lr_scheduler.ReduceLROnPlateau(optimiser, mode="max", factor=0.5, patience=2)

    history, best, best_weights = [], {"val_f1": -1.0}, None
    if saved:
        model.load_state_dict(saved["model"])
        optimiser.load_state_dict(saved["optimiser"])
        slower.load_state_dict(saved["slower"])
        torch.set_rng_state(saved["rng"])
        history, best, best_weights = saved["history"], saved["best"], saved["best_weights"]

    def finished():
        return len(history) >= max_epochs or (history and len(history) - best["epoch"] >= patience)

    if not finished():
        summary.unlink(missing_ok=True)  # a result on disk always means a finished run
        x_train, y_train = load_split(root, "train", spec.size, excluded)
        x_val, y_val = load_split(root, "validation", spec.size)
        loss_of = nn.CrossEntropyLoss(class_weights(y_train).to(dev), label_smoothing=0.05)
    while not finished():
        epoch, started = len(history) + 1, time.time()
        for p in block:
            p.requires_grad = epoch > HEAD_EPOCHS
        model.train()
        if spec.last_block:
            model.features.eval()  # keep the pretrained averages steady
        right = 0
        order = torch.randperm(len(x_train))
        for i in range(0, len(order), BATCH):
            pick = order[i:i + BATCH]
            x = augment(x_train[pick].to(dev).float() / 255)
            y = y_train[pick].to(dev)
            scores = model(normalise(x, spec))
            loss = loss_of(scores, y)
            if not torch.isfinite(loss):
                raise SystemExit(f"{name}: training broke down at epoch {epoch}. Check the dataset, then run it again.")
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            right += (scores.argmax(1) == y).sum().item()
        guess = predict_all(model, x_val, spec, dev).argmax(1)
        f1 = f1_score(y_val, guess, labels=range(len(CLASSES)), average="macro", zero_division=0)
        history.append({
            "epoch": epoch, "train_acc": right / len(y_train),
            "val_acc": (guess == y_val).float().mean().item(), "val_f1": float(f1),
        })
        slower.step(f1)
        if f1 > best["val_f1"]:
            best = {"epoch": epoch, "val_f1": float(f1), "val_acc": history[-1]["val_acc"]}
            best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        _save({"fingerprint": fingerprint, "model": model.state_dict(), "optimiser": optimiser.state_dict(),
               "slower": slower.state_dict(), "rng": torch.get_rng_state(), "history": history, "best": best,
               "best_weights": best_weights}, checkpoint)
        print(f"{name} epoch {epoch}: train {history[-1]['train_acc']:.3f}, validation {history[-1]['val_acc']:.3f}, "
              f"F1 {f1:.3f}, {time.time() - started:.0f}s", flush=True)

    _save(best_weights, out_dir / f"{name}.pt")
    result = {"fingerprint": fingerprint, "history": history, "best_epoch": best["epoch"], "val_acc": best["val_acc"], "val_f1": best["val_f1"]}
    summary.write_text(json.dumps(result, indent=1))
    return result


def main(names):
    data = json.loads((RESULTS_DIR / "dataset.json").read_text())
    if names == ["--time"]:  # one epoch each, thrown away, to estimate how long training takes
        with tempfile.TemporaryDirectory() as scratch:
            for name in MODELS:
                train(name, data["root"], data["excluded_from_train"], scratch, max_epochs=1)
        return
    for name in names or MODELS:
        train(name, data["root"], data["excluded_from_train"], MODELS_DIR)


if __name__ == "__main__":
    main(sys.argv[1:])
