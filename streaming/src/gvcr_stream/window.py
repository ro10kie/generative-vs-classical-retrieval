"""A session's click window: what the Flink job keeps per session and writes to the store
(docs/design.md, 6.5-a).

A window is the session's click count, the time of its last click (milliseconds) and its last
WINDOW clicks (item ids, oldest first) -- the input of the served model (6.4-d). Only clicks
change it; carts and orders pass by.

Store value, little-endian: int64 last-click time at offset 0, int32 click count at offset 8,
then the item ids as int32 from offset 12, so 12 + 4 * len(aids) bytes; each field is aligned to
its size. The C++ service reads the same layout.
"""

from __future__ import annotations

import struct
from typing import NamedTuple

WINDOW = 51  # the served model's window (configs/m1.toml, two_tower.window)
CLICK = 0  # event type code of a click (gvcr.data.TYPE_CODES in the main package)

_HEADER = struct.Struct("<qi")


class Window(NamedTuple):
    count: int  # clicks the session has had, including those that left the window
    last_ts: int  # time of the last click, ms; -1 before the first
    aids: tuple[int, ...]  # the last WINDOW clicks, oldest first


EMPTY = Window(0, -1, ())


def add_click(window: Window | None, aid: int, ts: int, size: int = WINDOW) -> Window:
    """The window after one more click. `window` None is a session not seen before."""
    w = window or EMPTY
    return Window(w.count + 1, ts, (w.aids + (aid,))[-size:])


def store_key(session: int) -> bytes:
    return b"s:%d" % session


def encode(window: Window) -> bytes:
    n = len(window.aids)
    return _HEADER.pack(window.last_ts, window.count) + struct.pack(f"<{n}i", *window.aids)


def decode(value: bytes, size: int = WINDOW) -> Window:
    """The inverse of `encode`. Refuses a value whose length or header does not fit a window:
    min(count, size) ids, and a last time of -1 exactly when there are no clicks."""
    body = len(value) - _HEADER.size
    if body < 0 or body % 4:
        raise ValueError(f"not a window value: {len(value)} bytes")
    last_ts, count = _HEADER.unpack_from(value)
    aids = struct.unpack_from(f"<{body // 4}i", value, _HEADER.size)
    if count < 0 or len(aids) != min(count, size) or (count == 0) != (last_ts == -1):
        raise ValueError(f"not a window value: count {count}, last time {last_ts}, {len(aids)} ids")
    return Window(count, last_ts, aids)
