"""Item text as SpecGR builds it (docs/design.md, 8.8-a)."""

from gvcr.m2.text import clean, item_text


def test_clean_removes_markup_breaks_and_non_ascii():
    assert clean("  <b>Fast</b>&amp; fun\n\tgame  ") == "Fast& fun game"
    assert clean("Pokémon") == "Pok mon"


def test_item_text_orders_fields_and_closes_lists():
    record = {
        "title": "Zelda",
        "features": ["Open world", "<i>Puzzles</i>"],
        "categories": [],
        "description": None,
    }
    assert item_text(record) == "Zelda Open world, Puzzles.   "
    assert item_text({}) == "    "  # four empty fields, one space each


def test_each_period_is_encoded_apart():
    """An encoder whose output depends on the rest of its batch: items of one period must get
    the same vectors whatever items of later periods exist (8.8-i)."""
    import numpy as np

    from gvcr.m2.text import encode_by_period

    def encode(group):  # each text's vector: its length and the batch's longest length
        longest = max(len(t) for t in group)
        return np.array([[len(t), longest] for t in group], dtype=np.float32)

    texts = ["a", "bbb", "cc", "dddddddd", "ee"]
    first = np.array([0, 1, 0, 2, 1])
    alone = encode_by_period(encode, texts[:3] + [texts[4]], first[[0, 1, 2, 4]])
    every = encode_by_period(encode, texts, first)
    assert np.array_equal(every[[0, 1, 2, 4]], alone)  # the period-2 item changes nothing
    assert every[0].tolist() == [1, 2]  # period 0's batch: "a" and "cc"
