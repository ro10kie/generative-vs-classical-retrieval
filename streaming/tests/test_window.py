import struct

import pytest

from gvcr_stream.window import EMPTY, WINDOW, Window, add_click, decode, encode, store_key


def test_clicks_are_appended_oldest_first_and_counted():
    w = add_click(None, 10, 1_000)
    w = add_click(w, 11, 1_000)  # equal times keep arrival order
    w = add_click(w, 10, 2_500)  # a repeat is a new click
    assert w == Window(3, 2_500, (10, 11, 10))


def test_the_window_keeps_the_last_51_clicks_and_the_full_count():
    w = EMPTY
    for i in range(WINDOW + 9):
        w = add_click(w, i, 100 * i)
    assert w.count == WINDOW + 9
    assert w.last_ts == 100 * (WINDOW + 8)
    assert w.aids == tuple(range(9, WINDOW + 9))


def test_encode_layout_and_round_trip():
    w = Window(3, 1_661_724_000_123, (5, 0, 1_855_602))
    b = encode(w)
    assert b == struct.pack("<qi3i", 1_661_724_000_123, 3, 5, 0, 1_855_602)
    assert len(b) == 12 + 4 * 3
    assert decode(b) == w
    assert decode(encode(EMPTY)) == EMPTY


@pytest.mark.parametrize("n", [0, 11, 13, 14])
def test_decode_refuses_other_lengths(n):
    with pytest.raises(ValueError):
        decode(b"\x00" * n)


def test_store_key():
    assert store_key(12_899_778) == b"s:12899778"


@pytest.mark.parametrize(
    "header, aids",
    [
        ((1_000, 3), (5, 6)),  # an id missing
        ((1_000, 1), (5, 6)),  # an id too many
        ((-1, 1), (5,)),  # clicks without a time
        ((1_000, 0), ()),  # a time without clicks
        ((1_000, -1), ()),
        ((1_000, 60), tuple(range(52))),  # more than the window
    ],
)
def test_decode_refuses_inconsistent_values(header, aids):
    with pytest.raises(ValueError):
        decode(struct.pack(f"<qi{len(aids)}i", *header, *aids))


def test_decode_accepts_a_full_window_of_a_longer_session():
    w = Window(60, 5, tuple(range(WINDOW)))
    assert decode(encode(w)) == w
