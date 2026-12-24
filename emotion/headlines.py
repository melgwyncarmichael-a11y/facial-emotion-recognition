"""Sentences for the dashboard, written from the numbers by fixed rules."""
from itertools import combinations

from emotion.config import CLASSES, CUTOFF, PATIENCE


def results_headline(test):
    matrix, mistakes = test["matrix"], test["total"] - test["correct"]
    if mistakes == 0:
        return {"title": "Every test face was read correctly",
                "text": f"All {test['total']} test images got the right label.", "faces": ["happy", "surprise"]}
    swaps = {(a, b): matrix[a][b] + matrix[b][a] for a, b in combinations(range(len(CLASSES)), 2)}
    (a, b), count = max(swaps.items(), key=lambda item: item[1])
    tied = list(swaps.values()).count(count) > 1
    if mistakes < 2 or tied or count * 2 < mistakes:
        weakest = sorted(CLASSES, key=lambda c: test["per_class"][c]["f1"])[:2]
        noun = "answer was" if mistakes == 1 else "answers were"
        return {"title": "Mistakes are spread across the emotions",
                "text": f"{mistakes} of {test['total']} {noun} wrong. "
                        f"{weakest[0].capitalize()} and {weakest[1]} have the lowest scores.", "faces": weakest}
    pair = [CLASSES[a], CLASSES[b]]
    others = [c for c in CLASSES if c not in pair]
    text = f"{count} of the {mistakes} wrong answers swap one for the other."
    if all(test["per_class"][c]["recall"] >= 0.9 for c in others):
        text += f" {others[0].capitalize()} and {others[1]} are rarely missed."
    return {"title": f"{pair[0].capitalize()} and {pair[1]} faces cause {'half' if count * 2 == mistakes else 'most'} of the mistakes",
            "text": text, "faces": pair}


def curve_headline(run):
    if run["best_epoch"] == len(run["history"]):
        return f"Still improving at epoch {run['best_epoch']}"
    if len(run["history"]) - run["best_epoch"] < PATIENCE:  # training hit the epoch limit, it did not stall
        return f"Best score came at epoch {run['best_epoch']} of {len(run['history'])}"
    return f"Learning stalls after epoch {run['best_epoch']}"


def _fewest(counts):
    low = min(counts.values())
    return [] if low == max(counts.values()) else [c for c in CLASSES if counts[c] == low]


def _join(names):
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def dataset_headline(counts):
    few = _fewest(counts["train"])
    if not few:
        return "Every emotion has the same number of pictures"
    return f"{_join(few).capitalize()} {'has' if len(few) == 1 else 'have'} the fewest pictures to learn from"


def split_note(split, counts):
    few = _fewest(counts)
    if not few:
        return "Evenly split, so accuracy is fair to every emotion."
    if split == "train":
        return f"Class weights make up for having fewer {_join(few)} pictures."
    return f"There are fewer {_join(few)} pictures here, so read accuracy together with macro F1."


GOAL = 0.85  # an emotion is called dependable when this share of its answers is right
LIVE = round(CUTOFF * 100)


def needed_cutoff(conf, emotion):
    """The lowest cut-off that reaches GOAL, or None. Under 20 answers is too few to judge."""
    e = conf["by_emotion"][emotion]
    for cut, answered, right in zip(conf["cutoffs"], e["answered"], e["right"]):
        if answered >= 20 and right / answered >= GOAL:
            return cut
    return None


def _answer_rate(conf, emotion, cut):
    e = conf["by_emotion"][emotion]
    return e["answered"][conf["cutoffs"].index(cut)] / max(e["leaned"], 1)


def _right_rate(conf, emotion):
    e, at = conf["by_emotion"][emotion], conf["cutoffs"].index(LIVE)
    return e["right"][at] / e["answered"][at] if e["answered"][at] else 0


def _split(conf):
    good = [c for c in CLASSES if _right_rate(conf, c) >= GOAL]
    return good, [c for c in CLASSES if c not in good]


def confidence_notes(conf):
    said = sum(b["confidence"] * b["images"] for b in conf["bands"]) / conf["images"]
    right = sum(b["right"] for b in conf["bands"]) / conf["images"]
    off = sum(abs(b["confidence"] * b["images"] - b["right"]) for b in conf["bands"]) / conf["images"]
    if off <= 0.05:
        title = "The confidence scores can be trusted"
    elif said > right:
        title = "The model is surer than it should be"
    else:
        title = "The model is more often right than it claims"
    need = {c: needed_cutoff(conf, c) for c in CLASSES}
    higher = [c for c in CLASSES if need[c] and need[c] > LIVE]
    never = [c for c in CLASSES if need[c] is None]
    lines = []
    if higher:
        cuts = [f"{c} would need a {need[c]}% cut-off" if i == 0 else f"{c} {need[c]}%" for i, c in enumerate(higher)]
        cost = [f"{_answer_rate(conf, c, need[c]):.0%} of its {c} calls" for c in higher]
        lines.append(f"To be right {GOAL:.0%} of the time, {_join(cuts)}. The model would then answer only {_join(cost)}.")
    if never:
        lines.append(f"{_join(never).capitalize()} never {'reaches' if len(never) == 1 else 'reach'} {GOAL:.0%}, whatever the cut-off.")
    if not lines:
        lines.append(f"All four emotions are already right at least {GOAL:.0%} of the time at {LIVE}%, so separate cut-offs would add little.")
    else:
        lines.append(f"One {LIVE}% cut-off is simpler to explain and still answers most pictures." if
                     sum(conf["by_emotion"][c]["answered"][conf["cutoffs"].index(LIVE)] for c in CLASSES) * 2 > conf["images"]
                     else f"One {LIVE}% cut-off is simpler to explain.")
    return {"title": title, "text": f"On average, the score is {100 * off:.1f} points away from how often the model was right.",
            "cutoff_text": " ".join(lines), "needed": need}


def meaning(results, data):
    """What the results mean, for the What it means tab."""
    conf, run = results["confidence"], results["models"][results["winner"]]
    good, care = _split(conf)
    rates = lambda names: _join([f"{c} answers are right {_right_rate(conf, c):.0%} of the time" for c in names]).capitalize() + "."
    if not care:
        title = "All four emotions are dependable when the model answers"
    elif not good:
        title = "Double-check every answer"
    else:
        title = f"Trust {_join(good)}, double-check {_join(care)}"
    implications = []
    if good:
        implications.append({"title": f"{_join(good).capitalize()} {'is' if len(good) == 1 else 'are'} dependable", "icon": "check", "text": rates(good)})
    if care:
        implications.append({"title": f"{_join(care).capitalize()} {'needs' if len(care) == 1 else 'need'} care", "icon": "care", "text": rates(care)})
    implications += [
        {"title": "It reads expressions, not feelings", "icon": "face", "text": "A sad face is not proof that someone is sad. The model only sees one still picture."},
        {"title": "It knows four expressions", "icon": "four", "text": "Anger, fear and disgust have no answer of their own, so they come back as one of the four or as Not sure."}]
    recommendations = [{"title": "Keep the Not sure answer", "icon": "unsure", "text": "Showing no answer is better than showing a weak guess as if it were certain."}]
    if care:
        recommendations.append({"title": f"Have a person check {_join(care)}", "icon": "you", "text": "These are the answers most likely to be wrong."})
    recommendations += [
        {"title": "Use it where a mistake is cheap", "icon": "safe", "text": "Sorting photos or a demo suits it. A decision about a person does not."},
        {"title": "Keep it away from mental health, hiring and discipline", "icon": "stop", "text": "These results do not show it can judge any of them, and a wrong answer could harm someone."}]
    groups = data["exact_duplicates"]  # near matches can be different photos, so make no claim from them
    both = sum({"validation", "test"} <= {p.split("/")[0] for p in g} for g in groups)
    mixed = sum(len({p.split("/")[1] for p in g}) > 1 for g in groups)
    total = results["test"]["total"]
    improvements = []
    if care:
        text = f"Check the {_join(care)} pictures first, because that is where most weak answers are."
        if mixed:
            text += f" {mixed} {'group' if mixed == 1 else 'groups'} of identical pictures already {'has' if mixed == 1 else 'have'} labels that disagree."
        improvements.append({"title": "Clean up the labels", "icon": "label", "text": text})
    text = f"With {total:,} test pictures, one extra mistake moves accuracy by {100 / total:.1f} points."
    if both:
        text += f" {both} {'picture is' if both == 1 else 'pictures are'} in both validation and test, which may flatter the score."
    improvements.append({"title": "Collect a bigger, separate test set", "icon": "more", "text": text})
    if len(run["history"]) - run["best_epoch"] < PATIENCE:
        improvements.append({"title": f"Train the {run['label']} for longer", "icon": "time",
                             "text": f"Training reached its {len(run['history'])}-epoch limit with the best score at epoch {run['best_epoch']}. A longer run might gain a little more."})
    improvements.append({"title": "Test it on everyday photos of different people", "icon": "people",
                         "text": "Results by age, skin tone and gender have not been measured, so nobody knows yet who it works less well for."})
    source = f"Percentages are from the validation images, counting only the ones it answered at the {LIVE}% cut-off."
    return {"title": title, "source": source, "implications": implications, "recommendations": recommendations, "improvements": improvements}
