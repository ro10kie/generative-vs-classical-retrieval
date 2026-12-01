"""Competition metric and NDCG (docs/design.md, section 4.2).

`recall_at_k` reproduces `get_scores` in the organizers' `src/evaluate.py` exactly:

- clicks: a hit if the label item is among the first k predictions;
- carts, orders: |set(first k predictions) & label set|;
- denominator: the number of sessions with a click label, or the sum over sessions of
  min(k, |label set|) for carts and orders;
- a labelled session with no prediction row, or an empty prediction list, scores 0 hits;
- prediction rows for sessions without labels are ignored;
- a click label on item 0 counts as no label (decision 4.2-a; gvcr.labels already writes null).

Predictions are one row per session: `session` plus list columns `clicks`, `carts`, `orders`,
each ordered best first. Null lists are treated as empty.
"""

from __future__ import annotations

import math

import polars as pl

from gvcr.data import TYPE_NAMES

WEIGHTS = {"clicks": 0.10, "carts": 0.30, "orders": 0.60}


def _label_sets(labels: pl.DataFrame, type_name: str) -> pl.DataFrame:
    """Sessions that have a label of this type, with the label as a list of items."""
    if type_name == "clicks":
        return labels.filter(pl.col("clicks").is_not_null() & (pl.col("clicks") != 0)).select(
            "session", pl.concat_list("clicks").alias("label")
        )
    return labels.filter(pl.col(type_name).list.len() > 0).select(
        "session", pl.col(type_name).alias("label")
    )


def _joined(labels: pl.DataFrame, predictions: pl.DataFrame, type_name: str, k: int):
    # One prediction row per session: a repeated row would repeat the label row in the join and
    # count that session twice in hits and denominator.
    if not predictions["session"].is_unique().all():
        raise ValueError("predictions have more than one row for some session")
    lab = _label_sets(labels, type_name)
    pred = predictions.select("session", pl.col(type_name).list.head(k).alias("pred"))
    return lab.join(pred, on="session", how="left").with_columns(
        pl.col("pred").fill_null(pl.lit([], dtype=pl.List(pl.Int32)))
    )


def recall_at_k(labels: pl.DataFrame, predictions: pl.DataFrame, k: int = 20) -> dict[str, float]:
    """Recall@k per event type and the weighted total, as in the organizers' evaluate.py."""
    out: dict[str, float] = {}
    for type_name in TYPE_NAMES:
        j = _joined(labels, predictions, type_name, k)
        hits = j.select(
            pl.col("label").list.set_intersection(pl.col("pred").list.unique()).list.len().sum()
        ).item()
        denom = j.select(pl.col("label").list.len().clip(upper_bound=k).sum()).item()
        out[type_name] = hits / denom
    out["total"] = sum(out[t] * WEIGHTS[t] for t in TYPE_NAMES)
    return out


def ndcg_at_k(labels: pl.DataFrame, predictions: pl.DataFrame, k: int = 20) -> dict[str, float]:
    """Mean NDCG@k per event type, binary relevance, over the sessions that have a label.

    A repeated prediction counts once, at its first position; positions are not renumbered
    after removing repeats, so a repeat wastes its slot. The ideal DCG places
    min(k, |label|) relevant items at the top.
    """
    discounts = [1.0 / math.log2(i + 2) for i in range(k)]
    ideal = pl.DataFrame(
        {"m": list(range(k + 1)), "idcg": [sum(discounts[:m]) for m in range(k + 1)]},
        schema={"m": pl.UInt32, "idcg": pl.Float64},
    )
    out: dict[str, float] = {}
    for type_name in TYPE_NAMES:
        j = _joined(labels, predictions, type_name, k).with_row_index("row")
        gains = (
            j.select("row", "label", "pred")
            .with_columns(rank=pl.int_ranges(pl.col("pred").list.len()))
            .explode(["pred", "rank"])
            .filter(pl.col("pred").is_not_null())
            # A repeated item keeps only its first position; the repeat's slot earns nothing.
            .unique(subset=["row", "pred"], keep="first", maintain_order=True)
            .filter(pl.col("label").list.contains(pl.col("pred")))
            .group_by("row")
            .agg(dcg=(1.0 / (pl.col("rank") + 2).cast(pl.Float64).log(2)).sum())
        )
        per_session = (
            j.select("row", m=pl.col("label").list.len().clip(upper_bound=k).cast(pl.UInt32))
            .join(gains, on="row", how="left")
            .with_columns(pl.col("dcg").fill_null(0.0))
            .join(ideal, on="m", how="left")
        )
        out[type_name] = per_session.select((pl.col("dcg") / pl.col("idcg")).mean()).item()
    return out
