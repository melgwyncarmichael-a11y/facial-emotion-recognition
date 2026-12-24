from emotion.challenge import PAIR, pick, settle


def data(root, exact=(), near=()):
    return {"root": str(root), "unreadable": [], "exact_duplicates": list(exact), "near_duplicates": list(near)}


def test_pick_is_balanced_sad_and_neutral_test_pictures_in_a_steady_mixed_order(make_dataset):
    d = data(make_dataset(8))
    items = pick(d, [], size=6)
    assert sorted(p.split("/")[1] for p in items) == ["neutral"] * 6 + ["sad"] * 6
    assert all(p.startswith("test/") for p in items)
    assert items == pick(d, [], size=6)
    assert items != sorted(items)


def test_pick_leaves_out_pictures_that_would_be_unfair(make_dataset):
    d = data(make_dataset(8), exact=[["test/sad/1.png", "validation/sad/1.png"], ["test/neutral/2.png", "train/sad/2.png"],
                                     ["test/sad/5.png", "train/sad/5.png"]],
             near=[["test/sad/3.png", "test/sad/4.png"]])
    items = pick(d, ["test/sad/0.png"], size=25)
    assert {f"test/sad/{i}.png" for i in (0, 1, 3, 4)}.isdisjoint(items) and "test/neutral/2.png" not in items
    assert "test/sad/5.png" in items
    assert sum("/sad/" in p for p in items) == sum("/neutral/" in p for p in items) == 4


def outcome(only_you, only_model, both=10):
    items = [f"test/sad/{i}.png" for i in range(only_you + only_model + both)]
    you = {p: "neutral" if only_you <= i < only_you + only_model else "sad" for i, p in enumerate(items)}
    model = {p: "neutral" if i < only_you else "sad" for i, p in enumerate(items)}
    return settle(items, you, model)


def test_settle_counts_each_side():
    r = settle(["test/sad/a", "test/sad/b", "test/neutral/c", "test/neutral/d"],
               {"test/sad/a": "sad", "test/sad/b": "neutral", "test/neutral/c": "neutral", "test/neutral/d": "sad"},
               {"test/sad/a": "sad", "test/sad/b": "sad", "test/neutral/c": "sad", "test/neutral/d": "sad"})
    assert (r["total"], r["you"], r["model"]) == (4, 2, 2)
    assert (r["both_right"], r["only_you"], r["only_model"], r["both_wrong"]) == (1, 1, 1, 1)
    assert r["by_emotion"] == {"sad": {"total": 2, "you": 1, "model": 2}, "neutral": {"total": 2, "you": 1, "model": 0}}
    assert r["rows"][1] == {"actual": "sad", "you": "neutral", "model": "sad"}


def test_only_a_gap_bigger_than_luck_is_called_a_win():
    assert outcome(3, 1)["title"] == "You got 13 of 14, the model got 11"
    assert "too close to call" in outcome(3, 1)["text"]
    assert "You read them better" in outcome(9, 1)["text"]
    assert "The model read them better" in outcome(1, 9)["text"]
    assert "same score" in outcome(2, 2)["text"]


def test_pair():
    assert PAIR == ("sad", "neutral")
