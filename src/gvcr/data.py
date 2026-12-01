"""Convert OTTO session files (JSON lines) into a flat event table.

Each input line is one session: {"session": int, "events": [{"aid": int, "ts": int, "type": str}]}.
The output has one row per event:

    session  Int32   session id
    pos      Int16   index of the event inside its session, in file order (sessions have <= 500 events)
    aid      Int32   item id
    ts       Int64   timestamp, unchanged from the file
    type     Int8    0 = clicks, 1 = carts, 2 = orders

`pos` keeps the file order of events. The organizers' label code walks events in that order, so
labels must be built from `pos`, not from a sort by `ts` (timestamps can tie).
"""

from __future__ import annotations

import io
from collections.abc import Iterator
from pathlib import Path

import polars as pl

TYPE_NAMES = ("clicks", "carts", "orders")
TYPE_CODES = {name: code for code, name in enumerate(TYPE_NAMES)}

EVENT_SCHEMA = {
    "session": pl.Int32,
    "pos": pl.Int16,
    "aid": pl.Int32,
    "ts": pl.Int64,
    "type": pl.Int8,
}

_JSON_SCHEMA = {
    "session": pl.Int64,
    "events": pl.List(pl.Struct({"aid": pl.Int64, "ts": pl.Int64, "type": pl.String})),
}


def sessions_to_events(sessions: pl.DataFrame) -> pl.DataFrame:
    """Flatten a frame with columns `session` and `events` (list of structs) into event rows."""
    events = (
        sessions.with_columns(pos=pl.int_ranges(pl.col("events").list.len()))
        .explode(["events", "pos"])
        .unnest("events")
    )
    unknown = events.filter(~pl.col("type").is_in(TYPE_NAMES))
    if unknown.height:
        raise ValueError(f"unknown event types: {unknown['type'].unique().to_list()}")
    return events.select(
        pl.col("session").cast(pl.Int32, strict=True),
        pl.col("pos").cast(pl.Int16, strict=True),
        pl.col("aid").cast(pl.Int32, strict=True),
        pl.col("ts").cast(pl.Int64, strict=True),
        pl.col("type").replace_strict(TYPE_CODES, return_dtype=pl.Int8),
    )


def _line_batches(path: Path, lines_per_batch: int) -> Iterator[bytes]:
    batch: list[bytes] = []
    with path.open("rb") as f:
        for line in f:
            batch.append(line)
            if len(batch) == lines_per_batch:
                yield b"".join(batch)
                batch = []
    if batch:
        yield b"".join(batch)


def convert_jsonl(src: Path, dst: Path, lines_per_batch: int = 250_000) -> int:
    """Convert one OTTO JSON-lines file into a Parquet event table. Returns the number of events.

    The file is read in batches of sessions so that memory stays bounded on a 16 GB machine.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".parquet.tmp")
    parts = []
    tmp.mkdir(parents=True, exist_ok=True)
    total = 0
    for i, chunk in enumerate(_line_batches(src, lines_per_batch)):
        sessions = pl.read_ndjson(io.BytesIO(chunk), schema=_JSON_SCHEMA)
        events = sessions_to_events(sessions)
        part = tmp / f"part-{i:05d}.parquet"
        events.write_parquet(part)
        parts.append(part)
        total += events.height
    pl.scan_parquet(parts).sink_parquet(dst)
    for part in parts:
        part.unlink()
    tmp.rmdir()
    return total


def read_events(path: Path) -> pl.LazyFrame:
    """Lazily read an event table written by `convert_jsonl` and check its schema."""
    lf = pl.scan_parquet(path)
    schema = dict(lf.collect_schema())
    if schema != EVENT_SCHEMA:
        raise ValueError(f"{path}: schema {schema} != {EVENT_SCHEMA}")
    return lf


def events_to_jsonl_sessions(events: pl.DataFrame) -> list[dict]:
    """Inverse of `sessions_to_events`, for tests: rebuild session dicts in the file's format."""
    out = []
    for (session,), group in events.sort("session", "pos").group_by("session", maintain_order=True):
        out.append(
            {
                "session": int(session),
                "events": [
                    {"aid": int(a), "ts": int(t), "type": TYPE_NAMES[int(k)]}
                    for a, t, k in zip(group["aid"], group["ts"], group["type"], strict=True)
                ],
            }
        )
    return out
