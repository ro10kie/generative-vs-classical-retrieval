"""Truncate evaluation sessions and build their labels (docs/design.md, section 4.2).

Mirrors `ground_truth` and `split_events` in the organizers' `src/labels.py` / `src/testset.py`:
a session cut after its first `cut` events (by `pos`) is labelled from the events at positions
>= `cut`:

    clicks  the item of the first later click
    carts   the set of items carted later
    orders  the set of items ordered later

Item-0 quirk (decision 4.2-a): the reference tests the click label for truth, so a next click on
item 0 gives no click label. It is reproduced here: `clicks` is null in that case.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from gvcr.data import TYPE_CODES

LABEL_SCHEMA = {
    "session": pl.Int32,
    "clicks": pl.Int32,
    "carts": pl.List(pl.Int32),
    "orders": pl.List(pl.Int32),
}


def draw_cuts(session_lengths: pl.DataFrame, seed: int) -> pl.DataFrame:
    """Draw one cut per session, uniform over [1, n - 1] where n is the session's event count.

    `session_lengths` has columns `session` and `n` (n >= 2). Sessions are processed in ascending
    session-id order, so the draw depends only on the seed and the set of sessions.
    """
    lengths = session_lengths.sort("session")
    if lengths.height and lengths["n"].min() < 2:
        raise ValueError("every evaluation session needs at least 2 events")
    rng = np.random.default_rng(seed)
    # numpy's upper bound is exclusive: integers(1, n) is uniform over 1 .. n - 1.
    cuts = rng.integers(1, lengths["n"].to_numpy())
    return lengths.select("session").with_columns(cut=pl.Series(cuts, dtype=pl.Int16))


def truncate(events: pl.DataFrame, cuts: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Split evaluation sessions at their cuts.

    `events` must have `pos` numbered 0 .. n-1 inside each session. Returns
    (visible events: pos < cut, labels: one row per session).
    """
    joined = events.join(cuts, on="session", how="inner", validate="m:1")
    visible = joined.filter(pl.col("pos") < pl.col("cut")).drop("cut")
    later = joined.filter(pl.col("pos") >= pl.col("cut"))

    first_click = (
        later.filter(pl.col("type") == TYPE_CODES["clicks"])
        .sort("session", "pos")
        .group_by("session", maintain_order=True)
        .agg(pl.col("aid").first().alias("clicks"))
        # Item-0 quirk (decision 4.2-a).
        .with_columns(pl.when(pl.col("clicks") != 0).then(pl.col("clicks")).alias("clicks"))
    )

    def item_set(type_name: str) -> pl.DataFrame:
        return (
            later.filter(pl.col("type") == TYPE_CODES[type_name])
            .group_by("session")
            .agg(pl.col("aid").unique().sort().alias(type_name))
        )

    labels = (
        cuts.select("session")
        .join(first_click, on="session", how="left")
        .join(item_set("carts"), on="session", how="left")
        .join(item_set("orders"), on="session", how="left")
        .with_columns(
            pl.col("carts").fill_null(pl.lit([], dtype=pl.List(pl.Int32))),
            pl.col("orders").fill_null(pl.lit([], dtype=pl.List(pl.Int32))),
        )
        .select(list(LABEL_SCHEMA))
        .cast(LABEL_SCHEMA)
        .sort("session")
    )
    return visible.sort("session", "pos"), labels
