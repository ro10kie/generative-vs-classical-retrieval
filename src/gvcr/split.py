"""Local validation split cut from the training file (docs/design.md, section 4.1).

Mirrors `train_test_split`, `trim_session` and `filter_unknown_items` in the organizers'
`src/testset.py`:

1. split_ts = max_ts - days * day_length, where max_ts is the largest last-event timestamp.
2. Sessions whose first event is after split_ts go to validation. Every other session keeps its
   events with ts < split_ts and stays in training if at least 2 events remain.
3. Validation events on items absent from the kept training sessions are removed; validation
   sessions with fewer than 2 events left are dropped.
4. Each validation session is truncated at a random cut (gvcr.labels).

`pos` is renumbered 0 .. n-1 after every filter, as rewriting the event list does in the reference.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from gvcr.data import read_events
from gvcr.labels import draw_cuts, truncate

MS_PER_DAY = 24 * 60 * 60 * 1000


@dataclass(frozen=True)
class ValidationSplit:
    train: pl.DataFrame  # cut training sessions
    visible: pl.DataFrame  # validation events before each session's cut
    labels: pl.DataFrame  # one row per validation session (gvcr.labels.LABEL_SCHEMA)
    full: pl.DataFrame  # validation sessions after filtering, before truncation
    split_ts: int


def renumber_pos(events: pl.DataFrame) -> pl.DataFrame:
    """Renumber `pos` to 0 .. n-1 inside each session, keeping the existing order."""
    return events.sort("session", "pos").with_columns(
        pos=pl.int_range(pl.len(), dtype=pl.Int16).over("session")
    )


def compute_split_ts(events: pl.LazyFrame, days: int, day_length: int = MS_PER_DAY) -> int:
    """Step 1: max_ts is the largest timestamp of a session's last event (file order)."""
    last_ts = events.group_by("session").agg(pl.col("ts").sort_by("pos").last())
    max_ts = last_ts.select(pl.col("ts").max()).collect(engine="streaming").item()
    return int(max_ts) - days * day_length


def assign_sessions(events: pl.DataFrame, split_ts: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Step 2 for any subset of whole sessions. Returns (training events, validation events
    before the unknown-item filter)."""
    events = events.sort("session", "pos")
    first_ts = pl.col("ts").first().over("session")
    is_valid = first_ts > split_ts
    train = events.filter(~is_valid & (pl.col("ts") < split_ts))
    train = renumber_pos(train.filter(pl.len().over("session") >= 2))
    valid = events.filter(is_valid)
    return train, valid


def filter_valid(valid: pl.DataFrame, train_items: pl.DataFrame) -> pl.DataFrame:
    """Step 3: drop events on items absent from training, then sessions with < 2 events.
    `train_items` has one column `aid`."""
    valid = valid.join(train_items, on="aid", how="semi")
    return renumber_pos(valid.filter(pl.len().over("session") >= 2))


def split_sessions(
    events: pl.DataFrame, days: int, day_length: int = MS_PER_DAY
) -> tuple[pl.DataFrame, pl.DataFrame, int]:
    """Steps 1-3 in memory. Returns (training events, filtered validation events, split_ts)."""
    split_ts = compute_split_ts(events.lazy(), days, day_length)
    train, valid = assign_sessions(events, split_ts)
    valid = filter_valid(valid, train.select(pl.col("aid").unique()))
    return train, valid, split_ts


def make_validation_split(
    events: pl.DataFrame, days: int = 7, seed: int = 42, day_length: int = MS_PER_DAY
) -> ValidationSplit:
    train, valid, split_ts = split_sessions(events, days, day_length)
    lengths = valid.group_by("session").agg(n=pl.len())
    cuts = draw_cuts(lengths, seed)
    visible, labels = truncate(valid, cuts)
    return ValidationSplit(
        train=train, visible=visible, labels=labels, full=valid, split_ts=split_ts
    )


def split_parquet(
    events_path: Path,
    out_dir: Path,
    days: int = 7,
    seed: int = 42,
    day_length: int = MS_PER_DAY,
    n_chunks: int = 8,
) -> dict[str, int]:
    """The same split for an event table too large to process at once.

    Sessions are independent except for split_ts and the set of training items, so sessions are
    processed in `n_chunks` ranges of session ids and the two global quantities are computed
    across chunks. Writes train.parquet, valid_full.parquet, valid_visible.parquet and
    valid_labels.parquet into `out_dir`; returns their row counts and split_ts.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    events = read_events(events_path)
    split_ts = compute_split_ts(events, days, day_length)
    lo, hi = events.select(lo=pl.col("session").min(), hi=pl.col("session").max()).collect().row(0)
    bounds = np.linspace(lo, hi + 1, n_chunks + 1).astype(np.int64)

    tmp = out_dir / "_chunks"
    tmp.mkdir(exist_ok=True)
    for i in range(n_chunks):
        chunk = events.filter(pl.col("session").is_between(bounds[i], bounds[i + 1], closed="left"))
        train, valid = assign_sessions(chunk.collect(), split_ts)
        train.write_parquet(tmp / f"train-{i:03d}.parquet")
        valid.write_parquet(tmp / f"valid-{i:03d}.parquet")
        del train, valid

    train_files = sorted(tmp.glob("train-*.parquet"))
    pl.scan_parquet(train_files).sink_parquet(tmp / "train.parquet")
    train_items = pl.scan_parquet(tmp / "train.parquet").select(pl.col("aid").unique()).collect()
    valid = pl.read_parquet(sorted(tmp.glob("valid-*.parquet")))
    valid = filter_valid(valid, train_items)
    cuts = draw_cuts(valid.group_by("session").agg(n=pl.len()), seed)
    visible, labels = truncate(valid, cuts)

    valid.write_parquet(tmp / "valid_full.parquet")
    visible.write_parquet(tmp / "valid_visible.parquet")
    labels.write_parquet(tmp / "valid_labels.parquet")
    # Move the finished outputs into place last, so an interrupted run leaves no partial split.
    for name in ("train", "valid_full", "valid_visible", "valid_labels"):
        (tmp / f"{name}.parquet").replace(out_dir / f"{name}.parquet")
    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()
    return {
        "split_ts": split_ts,
        "train_events": pl.scan_parquet(out_dir / "train.parquet")
        .select(pl.len())
        .collect()
        .item(),
        "valid_sessions": labels.height,
        "valid_full_events": valid.height,
        "valid_visible_events": visible.height,
    }


def dev_subsample(frame: pl.DataFrame, buckets: int = 10) -> pl.DataFrame:
    """The fixed development subsample (decision 4.2-b): sessions whose id hashes to bucket 0.

    Uses a fixed multiplicative hash, not polars' `hash`, whose output may change across versions.
    """
    h = (pl.col("session").cast(pl.UInt64) * 2654435761) % (2**32)
    return frame.filter(h % buckets == 0)
