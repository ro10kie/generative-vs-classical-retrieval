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
