"""Co-visitation matrices, reproducing Chris Deotte's "Candidate ReRank Model - [LB 0.575]"
(Kaggle notebook, version 5), read on 2026-11-30.

All three matrices are built the same way, from the events a run may use (decision 4.3-a):

1. timestamps in seconds (the notebook divides milliseconds by 1000);
2. per session, the 30 most recent events (by timestamp, then file order);
3. all ordered pairs (x, y) of those events in the same session with aid_x != aid_y and
   |ts_x - ts_y| < window;
4. one pair per (session, aid_x, aid_y): the notebook keeps whichever row the merge returns
   first, which is not deterministic on GPU; here the most recent x, then the most recent y;
5. weight per kept pair, summed over sessions, then the top `top_k` aid_y per aid_x by weight.
   Ties (unordered in the notebook) are broken by smaller aid_y.

Matrix          events used         window    weight of a kept pair              top_k
carts_orders    all                 24 h      by type of y: click 1, cart 6, order 3   15
buy2buy         carts and orders    14 days   1                                  15
clicks          all                 24 h      1 + 3 (ts_x - t0) / (t1 - t0)      20

For the clicks matrix t0 and t1 are the smallest and largest timestamps of the data used; the
notebook hard-codes those of the full competition data (1659304800, 1662328791).

Sessions are processed in chunks and partial sums are written per range of aid_x, so memory
stays bounded on a 16 GB machine.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

TAIL = 30
DAY_S = 24 * 60 * 60
TYPE_WEIGHT = {0: 1.0, 1: 6.0, 2: 3.0}
# Weights are summed in float64 (the notebook uses float32) so that chunked and in-memory builds
# agree to rounding and tie-breaks do not depend on summation order.


@dataclass(frozen=True)
class MatrixSpec:
    name: str
    window_s: int
    top_k: int
    weight: str  # "type" (by type of y), "one", or "time" (by ts_x)
    buys_only: bool = False
    tail: int = TAIL
    type_weight: tuple[float, float, float] = (1.0, 6.0, 3.0)  # click, cart, order


# The notebook's values; configs/m1.toml repeats them so they can be changed per run.
SPECS = {
    "carts_orders": MatrixSpec("carts_orders", DAY_S, 15, "type"),
    "buy2buy": MatrixSpec("buy2buy", 14 * DAY_S, 15, "one", buys_only=True),
    "clicks": MatrixSpec("clicks", DAY_S, 20, "time"),
}


def specs_from_config(section: dict) -> dict[str, MatrixSpec]:
    """MatrixSpecs from the [covisit] section of a configuration."""
    tw = tuple(float(x) for x in section["type_weight"])
    return {
        name: MatrixSpec(
            name=name,
            window_s=int(m["window_hours"] * 3600),
            top_k=int(m["top_k"]),
            weight=m["weight"],
            buys_only=bool(m["buys_only"]),
            tail=int(section["tail"]),
            type_weight=tw,
        )
        for name, m in section["matrices"].items()
    }


def to_seconds(events: pl.LazyFrame | pl.DataFrame):
    """Millisecond timestamps to whole seconds, as the notebook does with (ts / 1000).astype(int32).
    Timestamps are non-negative, so truncation and floor agree."""
    return events.with_columns((pl.col("ts") // 1000).cast(pl.Int32).alias("ts"))


def session_tails(events: pl.DataFrame, buys_only: bool, tail: int = TAIL) -> pl.DataFrame:
    """Step 2: the `tail` most recent events of each session, with recency rank r (0 = latest)."""
    if buys_only:
        events = events.filter(pl.col("type").is_in([1, 2]))
    return (
        events.sort(["session", "ts", "pos"], descending=[False, True, True])
        .with_columns(r=pl.int_range(pl.len(), dtype=pl.Int16).over("session"))
        .filter(pl.col("r") < tail)
        .select("session", "aid", "ts", "type", "r")
    )


def pair_weights(events: pl.DataFrame, spec: MatrixSpec, t0: int, t1: int) -> pl.DataFrame:
    """Steps 2-5 for one chunk of whole sessions: summed weight per (aid_x, aid_y)."""
    tails = session_tails(events, spec.buys_only, spec.tail)
    pairs = (
        tails.join(tails, on="session", suffix="_y")
        .rename({"aid": "aid_x", "ts": "ts_x", "type": "type_x", "r": "r_x"})
        .filter(
            (pl.col("aid_x") != pl.col("aid_y"))
            & ((pl.col("ts_x") - pl.col("ts_y")).abs() < spec.window_s)
        )
        .sort(["session", "aid_x", "aid_y", "r_x", "r_y"])
        .unique(subset=["session", "aid_x", "aid_y"], keep="first", maintain_order=True)
    )
    if spec.weight == "type":
        type_weight = dict(enumerate(spec.type_weight))
        weight = pl.col("type_y").replace_strict(type_weight, return_dtype=pl.Float64)
    elif spec.weight == "one":
        weight = pl.lit(1.0, dtype=pl.Float64)
    elif spec.weight == "time":
        weight = (1 + 3 * (pl.col("ts_x") - t0) / (t1 - t0)).cast(pl.Float64)
    else:
        raise ValueError(f"unknown weight {spec.weight!r} for matrix {spec.name}")
    # The weight is materialised per pair first: a literal inside agg() would not broadcast
    # to the group's length.
    return pairs.with_columns(w=weight).group_by("aid_x", "aid_y").agg(wgt=pl.col("w").sum())


def top_k(weights: pl.DataFrame, k: int) -> pl.DataFrame:
    """The k heaviest aid_y per aid_x; ties broken by smaller aid_y. Adds rank (0 = heaviest)."""
    return (
        weights.sort(["aid_x", "wgt", "aid_y"], descending=[False, True, False])
        .with_columns(rank=pl.int_range(pl.len(), dtype=pl.Int32).over("aid_x"))
        .filter(pl.col("rank") < k)
    )


def build_matrix(events: pl.DataFrame, spec: MatrixSpec) -> pl.DataFrame:
    """In-memory build, for tests and small data. `events` has ts in seconds."""
    t0, t1 = int(events["ts"].min()), int(events["ts"].max())
    return top_k(pair_weights(events, spec, t0, t1), spec.top_k)


def build_matrix_chunked(
    events: pl.LazyFrame,
    spec: MatrixSpec,
    out_path: Path,
    work_dir: Path,
    n_session_chunks: int = 16,
    n_aid_parts: int = 4,
) -> int:
    """Build one matrix from a lazy event table (ts in seconds) too large for memory.

    Each session chunk's partial sums are split by aid_x range and written to disk; each aid_x
    range is then reduced and cut to top_k. Returns the number of rows written.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    stats = events.select(
        t0=pl.col("ts").min(),
        t1=pl.col("ts").max(),
        lo=pl.col("session").min(),
        hi=pl.col("session").max(),
        max_aid=pl.col("aid").max(),
    ).collect()
    t0, t1, lo, hi, max_aid = stats.row(0)
    session_bounds = np.linspace(lo, hi + 1, n_session_chunks + 1).astype(np.int64)
    aid_bounds = np.linspace(0, max_aid + 1, n_aid_parts + 1).astype(np.int64)

    for i in range(n_session_chunks):
        chunk = events.filter(
            pl.col("session").is_between(session_bounds[i], session_bounds[i + 1], closed="left")
        ).collect()
        partial = pair_weights(chunk, spec, t0, t1)
        for p in range(n_aid_parts):
            part = partial.filter(
                pl.col("aid_x").is_between(aid_bounds[p], aid_bounds[p + 1], closed="left")
            )
            part.write_parquet(work_dir / f"{spec.name}-part{p}-chunk{i:03d}.parquet")
        del chunk, partial

    tops = []
    for p in range(n_aid_parts):
        files = sorted(work_dir.glob(f"{spec.name}-part{p}-chunk*.parquet"))
        summed = pl.read_parquet(files).group_by("aid_x", "aid_y").agg(pl.col("wgt").sum())
        tops.append(top_k(summed, spec.top_k))
        for f in files:
            f.unlink()
    result = pl.concat(tops)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Write then rename, so an interrupted run never leaves a partial matrix in the cache.
    tmp_path = out_path.with_suffix(".parquet.tmp")
    result.write_parquet(tmp_path)
    tmp_path.replace(out_path)
    return result.height
