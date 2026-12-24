"""Unpack the dataset, check it, and list what training should leave out."""
import hashlib
import json
import random
import shutil
import sys
import zipfile
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from emotion.config import CLASSES, DATA_DIR, RESULTS_DIR, SPLITS

IMAGE_TYPES = {".jpg", ".jpeg", ".png"}
# Chosen by eye on this dataset: above 0.90 nearly all pairs are the same photo, below it mostly different people.
SAME_PHOTO = 0.90


class DatasetError(Exception):
    pass


def prepare(zip_path, data_dir):
    """Unpack the zip and return the folder that holds train, validation and test."""
    data_dir = Path(data_dir)
    base = data_dir.resolve()
    with zipfile.ZipFile(zip_path) as z:
        entries = [e for e in z.infolist() if not e.is_dir() and not _is_junk(e.filename)]
        for e in entries:
            if not (base / e.filename).resolve().is_relative_to(base):
                raise DatasetError(f"The zip holds an unsafe path: {e.filename}")
        for e in entries:
            z.extract(e, data_dir)
    return find_root(data_dir)


def find_root(data_dir):
    candidates = [Path(data_dir), *sorted(p for p in Path(data_dir).rglob("*") if p.is_dir())]
    root = max(candidates, key=lambda p: sum((p / s).is_dir() for s in SPLITS))
    missing = [f"{s}/{c}" for s in SPLITS for c in CLASSES if not (root / s / c).is_dir()]
    if missing:
        raise DatasetError("Missing folders: " + ", ".join(missing))
    return root


def _is_junk(name):
    return any(part.startswith(".") and part != ".." or part == "__MACOSX" for part in Path(name).parts)


def image_files(folder):
    return sorted(
        p for p in Path(folder).iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_TYPES and not p.name.startswith(".")
    )


def _other_files(folder):
    return sorted(p for p in Path(folder).iterdir()
                  if p.is_file() and p.suffix.lower() not in IMAGE_TYPES and not p.name.startswith("."))


def check(root):
    root = Path(root)
    skipped = [p.relative_to(root).as_posix() for s in SPLITS for c in CLASSES for p in _other_files(root / s / c)]
    counts = {s: {c: 0 for c in CLASSES} for s in SPLITS}
    unreadable, sizes, by_pixels, looks = [], Counter(), defaultdict(list), {}
    for split in SPLITS:
        for emotion in CLASSES:
            for path in image_files(root / split / emotion):
                rel = path.relative_to(root).as_posix()
                try:
                    with Image.open(path) as img:
                        is_grey, grey = _is_grey(img), img.convert("L")
                except (OSError, SyntaxError, ValueError):
                    unreadable.append(rel)
                    continue
                counts[split][emotion] += 1
                colour = "grey" if is_grey else "colour"
                sizes[f"{grey.width} × {grey.height} {colour}"] += 1
                key = hashlib.sha256(f"{grey.size}".encode() + grey.tobytes()).hexdigest()
                by_pixels[key].append(rel)
                looks[rel] = _pattern(grey)

    empty = [f"{s}/{c}" for s in SPLITS for c in CLASSES if not counts[s][c]]
    if empty:
        raise DatasetError("No usable JPG or PNG pictures in: " + ", ".join(empty))

    exact = [sorted(g) for g in by_pixels.values() if len({p.rsplit("/", 1)[0] for p in g}) > 1]
    excluded = {p for p in unreadable if p.startswith("train/")}
    for group in exact:
        if any(not p.startswith("train/") for p in group):
            excluded.update(p for p in group if p.startswith("train/"))
    near = _near_copies(looks, excluded)
    excluded.update(p for p, _ in near)
    return {
        "root": str(root),
        "counts": counts,
        "unreadable": unreadable,
        "skipped": skipped,
        "sizes": dict(sizes.most_common()),
        "exact_duplicates": sorted(exact),
        "near_duplicates": near,
        "excluded_from_train": sorted(excluded),
    }


def _is_grey(img):
    if img.mode in ("1", "L", "LA"):
        return True
    rgb = np.asarray(img.convert("RGB"), dtype=np.int16)
    return bool(np.ptp(rgb, axis=2).max() <= 8)


def _pattern(grey):
    """The picture without its brightness and contrast, so two can be compared by one multiplication."""
    a = np.asarray(grey.resize((48, 48), Image.BILINEAR), dtype=np.float32).ravel()
    a = a - a.mean()
    return a / (np.linalg.norm(a) + 1e-6)


def _near_copies(looks, excluded):
    train = [p for p in looks if p.startswith("train/") and p not in excluded]
    held_out = [p for p in looks if not p.startswith("train/")]
    if not train:
        return []
    patterns, pairs = np.stack([looks[p] for p in train]), []
    for start in range(0, len(held_out), 512):
        block = held_out[start:start + 512]
        for i, j in np.argwhere(np.stack([looks[p] for p in block]) @ patterns.T >= SAME_PHOTO):
            pairs.append([train[j], block[i]])
    return sorted(pairs)


def label_sample(root, excluded, seed=42):
    """25 training images per emotion for a person to check, the same every time."""
    root, excluded, rng = Path(root), set(excluded), random.Random(seed)
    sample = []
    for emotion in CLASSES:
        names = [p.relative_to(root).as_posix() for p in image_files(root / "train" / emotion)]
        names = [n for n in names if n not in excluded]
        sample += rng.sample(names, min(25, len(names)))
    return sample


def main(zip_path):
    if zip_path == "--recheck":
        try:
            return _save(check(find_root(DATA_DIR)))
        except DatasetError as e:
            raise SystemExit(str(e))
    if DATA_DIR.exists() and any(DATA_DIR.iterdir()):
        raise SystemExit(f"{DATA_DIR} already has files. Move them away first, then run this again.")
    try:
        result = check(prepare(zip_path, DATA_DIR))
    except (DatasetError, zipfile.BadZipFile, zlib.error, OSError) as e:
        # Safe to clear: the folder was empty before this run.
        shutil.rmtree(DATA_DIR, ignore_errors=True)
        raise SystemExit(str(e) if isinstance(e, DatasetError) else f"The zip could not be unpacked: {e}")
    _save(result)


def _save(result):
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "dataset.json").write_text(json.dumps(result, indent=1))
    for split, counts in result["counts"].items():
        print(f"{split:<11}{sum(counts.values()):>7}  {counts}")
    print("Sizes:", result["sizes"])
    for key in ("unreadable", "skipped", "exact_duplicates", "near_duplicates", "excluded_from_train"):
        print(f"{key.replace('_', ' ')}: {len(result[key])}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m emotion.dataset path/to/dataset.zip   (or --recheck)")
    main(sys.argv[1])
