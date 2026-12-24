"""A blind test: the owner and the model sort the same sad and neutral test pictures."""
import random
from math import comb
from pathlib import Path

from emotion.dataset import image_files

PAIR = ("sad", "neutral")


def _emotion(path):
    return path.split("/")[1]


def pick(data, shown, size=25, seed=42):
    """Equal numbers of sad and neutral test pictures, mixed up, the same every time.

    Left out: pictures already shown with their label, copies the model was picked on, copies with
    labels that disagree, and pictures that appear twice in the test folder.
    """
    root, rng, unfair = Path(data["root"]), random.Random(seed), set(shown) | set(data["unreadable"])
    for group in data["exact_duplicates"] + data["near_duplicates"]:
        test = [p for p in group if p.startswith("test/")]
        if len(test) > 1 or len({_emotion(p) for p in group}) > 1 or any(p.startswith("validation/") for p in group):
            unfair.update(test)
    pools = [[n for n in (p.relative_to(root).as_posix() for p in image_files(root / "test" / e)) if n not in unfair] for e in PAIR]
    each = min(size, *map(len, pools))
    items = [n for pool in pools for n in rng.sample(pool, each)]
    rng.shuffle(items)
    return items


def _luck(a, b):
    """The chance of a split at least this uneven if both were equally good."""
    n = a + b
    return min(1, 2 * sum(comb(n, k) for k in range(max(a, b), n + 1)) / 2 ** n) if n else 1


def settle(items, you, model):
    rows = [{"actual": _emotion(p), "you": you[p], "model": model[p]} for p in items]
    right = lambda who, some: sum(r[who] == r["actual"] for r in some)
    both = sum(r["you"] == r["actual"] == r["model"] for r in rows)
    yours, its, total = right("you", rows), right("model", rows), len(rows)
    only_you, only_model = yours - both, its - both
    if yours == its:
        text = "The same score."
    elif _luck(only_you, only_model) >= 0.05:
        text = f"That is too close to call: with {total} pictures, luck alone could explain the gap."
    else:
        text = f"{'You' if yours > its else 'The model'} read them better, by more than luck would usually explain."
    return {
        "title": f"You got {yours} of {total}, the model got {its}", "text": text, "total": total, "you": yours, "model": its,
        "both_right": both, "only_you": only_you, "only_model": only_model, "both_wrong": total - both - only_you - only_model,
        "by_emotion": {e: {"total": len(some), "you": right("you", some), "model": right("model", some)}
                       for e in PAIR for some in [[r for r in rows if r["actual"] == e]]},
        "rows": rows,
    }
