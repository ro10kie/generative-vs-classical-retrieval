"""Click sequences for the two-tower retriever (docs/design.md, sections 4.4 and 6.1).

Each session is reduced to its click events in file order and its last `window` clicks
(51, as in the TRON code) are kept. Sequences are stored right-padded: row i holds the session's
clicks in positions 0 .. length-1 and 0 after that. Item index = aid + 1, so 0 is padding.

Right padding (TRON pads on the left) lets a recurrent session tower start from a zero state at
the session's first click, which the C++ online path (checkpoint 4) does too.

Position t (1 <= t < length) is a target: its context is positions 0 .. t-1, as in
gvcr.click_protocol.click_targets, whose rows (session, t) match these positions exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from gvcr.click_protocol import TRON_WINDOW
from gvcr.data import TYPE_CODES

PAD = 0


@dataclass
class Sequences:
    sessions: np.ndarray  # int32 [n]
    items: np.ndarray  # int32 [n, window], aid + 1, right-padded with 0
    ts: np.ndarray  # int64 [n, window], milliseconds, 0 where padded
    lengths: np.ndarray  # int16 [n], min_clicks .. window

    def __len__(self) -> int:
        return len(self.sessions)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, sessions=self.sessions, items=self.items, ts=self.ts, lengths=self.lengths)
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> Sequences:
        with np.load(path) as z:
            return cls(z["sessions"], z["items"], z["ts"], z["lengths"])

    def targets(self) -> int:
        """Number of target positions."""
        return int((self.lengths.astype(np.int64) - 1).sum())


def click_sequences(
    events: pl.DataFrame | pl.LazyFrame, window: int = TRON_WINDOW, min_clicks: int = 2
) -> Sequences:
    """Last `window` clicks of every session with at least `min_clicks` clicks (2: sessions with
    a target; 1: every session that can be queried). Timestamps stay in milliseconds, so a
    feature delay of N seconds is exact (whole seconds would blur it by up to a second each
    way)."""
    clicks = (
        events.lazy()
        .filter(pl.col("type") == TYPE_CODES["clicks"])
        .sort("session", "pos")
        .group_by("session", maintain_order=True)
        .agg(pl.col("aid").tail(window), pl.col("ts").tail(window))
        .filter(pl.col("aid").list.len() >= min_clicks)
        .collect()
    )
    n = clicks.height
    lengths = clicks["aid"].list.len().to_numpy().astype(np.int16)
    items = np.zeros((n, window), dtype=np.int32)
    ts = np.zeros((n, window), dtype=np.int64)
    rows = np.repeat(np.arange(n), lengths)
    cols = np.concatenate([np.arange(k) for k in lengths]) if n else np.zeros(0, dtype=np.int64)
    items[rows, cols] = clicks["aid"].explode().to_numpy().astype(np.int32) + 1
    ts[rows, cols] = clicks["ts"].explode().to_numpy().astype(np.int64)
    return Sequences(clicks["session"].to_numpy().astype(np.int32), items, ts, lengths)


def item_click_counts(seq: Sequences, n_items: int) -> np.ndarray:
    """How often each item index is a training target (positions 1 .. length-1); for logQ."""
    mask = np.arange(seq.items.shape[1])[None, :] < seq.lengths[:, None]
    mask[:, 0] = False
    return np.bincount(seq.items[mask], minlength=n_items).astype(np.int64)


def predictions_frame(sessions: np.ndarray, t: np.ndarray, top_items: np.ndarray) -> pl.DataFrame:
    """Predictions for gvcr.click_protocol.score_click_predictions. `top_items` holds item
    indices [n, k], best first; they are mapped back to aids."""
    aids = (top_items.astype(np.int64) - 1).astype(np.int32)
    return pl.DataFrame(
        {
            "session": sessions.astype(np.int32),
            "t": t.astype(np.int16),
            "pred": pl.Series(aids).cast(pl.List(pl.Int32)),
        }
    )
