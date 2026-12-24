from emotion.evaluate import score
from emotion.headlines import confidence_notes, curve_headline, dataset_headline, meaning, needed_cutoff, results_headline, split_note
from tests.test_evaluate import MOCKUP, labels_from


def headline(matrix):
    return results_headline(score(*labels_from(matrix)))


def test_headline_names_worst_pair():
    h = headline(MOCKUP)
    assert h["title"] == "Sad and neutral faces cause most of the mistakes"
    assert h["text"] == "14 of the 22 wrong answers swap one for the other. Happy and surprise are rarely missed."
    assert h["faces"] == ["sad", "neutral"]


def test_no_claim_that_others_are_rarely_missed_when_they_are():
    h = headline([[20, 3, 0, 9], [1, 10, 0, 21], [1, 0, 30, 1], [2, 20, 0, 10]])
    assert "rarely missed" not in h["text"]


def test_headline_when_no_pair_has_half_the_mistakes():
    h = headline([[8, 1, 1, 0], [0, 8, 1, 1], [1, 0, 8, 1], [1, 1, 0, 8]])
    assert h["title"] == "Mistakes are spread across the emotions"


def test_headline_when_no_mistakes():
    h = headline([[5, 0, 0, 0], [0, 5, 0, 0], [0, 0, 5, 0], [0, 0, 0, 5]])
    assert h["title"] == "Every test face was read correctly"


def test_curve_headline():
    history = [{"epoch": i} for i in range(1, 22)]
    assert curve_headline({"history": history, "best_epoch": 15}) == "Learning stalls after epoch 15"
    assert curve_headline({"history": history, "best_epoch": 21}) == "Still improving at epoch 21"


def test_curve_headline_does_not_claim_a_stall_when_training_hit_the_limit():
    history = [{"epoch": i} for i in range(1, 41)]
    assert curve_headline({"history": history, "best_epoch": 37}) == "Best score came at epoch 37 of 40"


def test_headline_when_one_pair_is_exactly_half():
    h = headline([[28, 1, 2, 1], [2, 23, 2, 5], [1, 0, 30, 1], [0, 5, 0, 27]])
    assert h["title"] == "Sad and neutral faces cause half of the mistakes"
    assert h["text"] == "10 of the 20 wrong answers swap one for the other."
    assert h["faces"] == ["sad", "neutral"]


def test_two_pairs_with_half_each_are_not_singled_out():
    h = headline([[8, 2, 0, 0], [0, 10, 0, 0], [0, 0, 8, 2], [0, 0, 0, 10]])
    assert h["title"] == "Mistakes are spread across the emotions"


def test_dataset_headline():
    def h(*n):
        return dataset_headline({"train": dict(zip(["happy", "sad", "surprise", "neutral"], n))})
    assert h(9, 9, 5, 9) == "Surprise has the fewest pictures to learn from"
    assert h(9, 5, 5, 9) == "Sad and surprise have the fewest pictures to learn from"
    assert h(9, 9, 9, 9) == "Every emotion has the same number of pictures"


def test_split_notes_follow_the_counts():
    even = dict(happy=32, sad=32, surprise=32, neutral=32)
    assert split_note("test", even) == "Evenly split, so accuracy is fair to every emotion."
    assert "surprise" in split_note("train", {**even, "surprise": 10})
    assert "Evenly" not in split_note("test", {**even, "surprise": 10})


CUTS = list(range(25, 96))


def sure(happy=.95, sad=.7, surprise=.9, neutral=.7, sad_later=.9, gap=0.0):
    """100 answers per emotion up to a 69% cut-off, 40 from 70%, where sad and neutral reach sad_later."""
    def rows(low, high):
        n = [100 if c < 70 else 40 for c in CUTS]
        return {"leaned": 100, "answered": n, "right": [round(k * (low if k == 100 else high)) for k in n]}
    return {"images": 400, "cutoffs": CUTS,
            "by_emotion": {"happy": rows(happy, happy), "sad": rows(sad, sad_later),
                           "surprise": rows(surprise, surprise), "neutral": rows(neutral, sad_later)},
            "bands": [{"from": 70, "to": 80, "images": 400, "confidence": .75, "right": round(400 * (.75 - gap))}]}


def test_needed_cutoff():
    c = sure()
    assert needed_cutoff(c, "happy") == 25
    assert needed_cutoff(c, "sad") == 70
    assert needed_cutoff(sure(sad_later=.8), "sad") is None


def test_confidence_notes_follow_the_numbers():
    n = confidence_notes(sure())
    assert n["title"] == "The confidence scores can be trusted"
    assert "sad would need a 70% cut-off and neutral 70%" in n["cutoff_text"]
    assert "40% of its sad calls and 40% of its neutral calls" in n["cutoff_text"]
    assert confidence_notes(sure(gap=.2))["title"] == "The model is surer than it should be"
    assert confidence_notes(sure(gap=-.2))["title"] == "The model is more often right than it claims"
    assert "never" in confidence_notes(sure(sad_later=.8))["cutoff_text"]
    assert "add little" in confidence_notes(sure(sad=.95, neutral=.95, sad_later=.95))["cutoff_text"]


def results_for(conf, best=37):
    return {"winner": "a", "confidence": conf, "test": score(*labels_from(MOCKUP)),
            "models": {"a": {"label": "Deeper CNN", "best_epoch": best, "history": [{}] * 40}}}


DATA = {"exact_duplicates": [["test/sad/a.jpg", "validation/sad/b.jpg"], ["train/sad/c.jpg", "train/neutral/d.jpg"]],
        "near_duplicates": [["train/sad/c.jpg", "test/happy/e.jpg"], ["validation/sad/f.jpg", "test/sad/g.jpg"]]}


def words(m, part):
    return " ".join(i["title"] + " " + i["text"] for i in m[part])


def test_meaning_names_the_emotions_that_need_care():
    m = meaning(results_for(sure()), DATA)
    assert m["title"] == "Trust happy and surprise, double-check sad and neutral"
    assert "validation" in m["source"] and "60%" in m["source"]
    assert "sad and neutral" in words(m, "recommendations").lower()
    assert "mental health" in words(m, "recommendations")
    assert "1 picture is" in words(m, "improvements")
    assert "1 group" in words(m, "improvements")
    assert "40-epoch limit" in words(m, "improvements")


def test_meaning_when_every_emotion_or_none_is_dependable():
    good = meaning(results_for(sure(sad=.95, neutral=.95), best=20), {"exact_duplicates": [], "near_duplicates": []})
    assert good["title"] == "All four emotions are dependable when the model answers"
    assert "epoch limit" not in words(good, "improvements")
    assert "both" not in words(good, "improvements")
    bad = meaning(results_for(sure(.5, .5, .5, .5)), DATA)
    assert bad["title"] == "Double-check every answer"


def test_every_point_has_an_icon_the_page_can_draw():
    from pathlib import Path
    drawn = (Path(__file__).parents[1] / "web" / "icons.js").read_text()
    for conf in (sure(), sure(.5, .5, .5, .5), sure(sad=.95, neutral=.95)):
        m = meaning(results_for(conf), DATA)
        for part in ("implications", "recommendations", "improvements"):
            for item in m[part]:
                assert f"\n  {item['icon']}: " in drawn, item["title"]
