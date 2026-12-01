"""The organizers' click-only Recall@20 protocol (docs/design.md, section 4.4).

Reproduces what the TRON code evaluates (otto-de/TRON, `src/preprocessing.py`,
`src/sasrec/dataset.py`, `src/shared/evaluate.py`):

- every session is reduced to its click events, in file order;
- only the last `window` clicks are kept (window = max_session_length + 1 = 51 for TRON);
- every position after the first is a target: the context is the clicks before it inside the
  window, the target is the click at that position;
- Recall@k is the fraction of all targets found in the top k (a micro-average over targets),
  MRR@k the mean reciprocal rank with 0 outside the top k.

This module only builds targets and scores predictions; models produce the predictions.
The full test week is held-out data: it is read only for frozen configurations (section 4.5).
"""

from __future__ import annotations

import polars as pl

from gvcr.data import TYPE_CODES

TRON_WINDOW = 51


def click_targets(events: pl.DataFrame, window: int = TRON_WINDOW) -> pl.DataFrame:
    """One row per target position.

    Returns columns: session, t (index of the target inside the window, t >= 1),
    target (Int32), context (List[Int32], the clicks before the target inside the window).
    """
    clicks = (
        events.filter(pl.col("type") == TYPE_CODES["clicks"])
        .sort("session", "pos")
        .group_by("session", maintain_order=True)
        .agg(pl.col("aid").tail(window).alias("clicks"))
        .filter(pl.col("clicks").list.len() >= 2)
    )
    targets = (
        clicks.with_columns(t=pl.int_ranges(1, pl.col("clicks").list.len()))
        .explode("t")
        .with_columns(
            target=pl.col("clicks").list.get(pl.col("t")),
            context=pl.col("clicks").list.head(pl.col("t")),
        )
        .select(
            "session",
            pl.col("t").cast(pl.Int16),
            pl.col("target").cast(pl.Int32),
            pl.col("context").cast(pl.List(pl.Int32)),
        )
    )
    return targets


def score_click_predictions(
    targets: pl.DataFrame, predictions: pl.DataFrame, k: int = 20
) -> dict[str, float]:
    """Score predictions against `click_targets` output.

    `predictions` has columns session, t, pred (List[Int32], best first). A target without a
    prediction row counts as a miss.
    """
    j = (
        targets.select("session", "t", "target")
        .join(
            predictions.select("session", "t", pl.col("pred").list.head(k)),
            on=["session", "t"],
            how="left",
            validate="1:1",
        )
        .with_row_index("row")
    )
    # Rank of the first prediction equal to the target (0-based); absent if not in the top k.
    first_hit = (
        j.drop_nulls("pred")
        .with_columns(rank=pl.int_ranges(pl.col("pred").list.len()))
        .explode(["pred", "rank"])
        .filter(pl.col("pred") == pl.col("target"))
        .group_by("row")
        .agg(pl.col("rank").min())
    )
    n = j.height
    reciprocal = first_hit.select((1.0 / (pl.col("rank") + 1)).sum()).item() or 0.0
    return {"recall": first_hit.height / n, "mrr": reciprocal / n, "targets": n}
