"""Unit tests for conversion, cuts, the development subsample, NDCG and the click protocol."""

import json
import math

import numpy as np
import polars as pl
import pytest
from conftest import random_sessions

from gvcr.click_protocol import click_targets, score_click_predictions
from gvcr.data import EVENT_SCHEMA, convert_jsonl, events_to_jsonl_sessions, read_events
from gvcr.labels import draw_cuts
from gvcr.metrics import ndcg_at_k
from gvcr.split import dev_subsample

START_TS = 1_659_304_800_000


def test_convert_jsonl_round_trip(rng, tmp_path):
    sessions = [s for s in random_sessions(rng, 700, 50, START_TS, 10**9) if s["events"]]
    src = tmp_path / "s.jsonl"
    src.write_text("".join(json.dumps(s) + "\n" for s in sessions))
    dst = tmp_path / "s.parquet"
    n = convert_jsonl(src, dst, lines_per_batch=97)  # several batches, last one partial
    events = read_events(dst).collect()
    assert n == events.height == sum(len(s["events"]) for s in sessions)
    assert dict(events.schema) == EVENT_SCHEMA
    assert events_to_jsonl_sessions(events) == sessions


def test_convert_rejects_unknown_type(tmp_path):
    src = tmp_path / "bad.jsonl"
    src.write_text(
        json.dumps({"session": 1, "events": [{"aid": 1, "ts": 1, "type": "views"}]}) + "\n"
    )
    with pytest.raises(ValueError, match="unknown event types"):
        convert_jsonl(src, tmp_path / "bad.parquet")


def test_draw_cuts_range_and_determinism():
    lengths = pl.DataFrame(
        {"session": [3, 1, 2], "n": [2, 5, 500]}, schema={"session": pl.Int32, "n": pl.UInt32}
    )
    a = draw_cuts(lengths, seed=7)
    assert a.equals(draw_cuts(lengths.reverse(), seed=7))  # independent of input order
    assert a["session"].to_list() == [1, 2, 3]
    big = pl.DataFrame(
        {"session": np.arange(20000), "n": np.full(20000, 4)},
        schema={"session": pl.Int32, "n": pl.UInt32},
    )
    cuts = draw_cuts(big, seed=1)["cut"]
    assert set(cuts.unique().to_list()) == {1, 2, 3}  # uniform over [1, n-1]
    with pytest.raises(ValueError):
        draw_cuts(
            pl.DataFrame({"session": [1], "n": [1]}, schema={"session": pl.Int32, "n": pl.UInt32}),
            seed=0,
        )


def test_dev_subsample_is_fixed_and_about_ten_percent():
    frame = pl.DataFrame({"session": np.arange(100_000, dtype=np.int32)})
    sub = dev_subsample(frame)
    assert 9_000 < sub.height < 11_000
    assert sub.equals(dev_subsample(frame.reverse()).sort("session"))
    assert sub["session"].head(3).to_list() == dev_subsample(frame)["session"].head(3).to_list()


def test_ndcg_hand_computed():
    labels = pl.DataFrame(
        {
            "session": [1, 2, 3],
            "clicks": [5, 9, None],
            "carts": [[1, 2], [], [4]],
            "orders": [[], [3], []],
        },
        schema={
            "session": pl.Int32,
            "clicks": pl.Int32,
            "carts": pl.List(pl.Int32),
            "orders": pl.List(pl.Int32),
        },
    )
    preds = pl.DataFrame(
        {
            "session": [1, 2],
            "clicks": [[7, 5], [9]],
            "carts": [[2, 2, 9, 1], [1]],
            "orders": [[1], [8]],
        },
        schema={
            "session": pl.Int32,
            "clicks": pl.List(pl.Int32),
            "carts": pl.List(pl.Int32),
            "orders": pl.List(pl.Int32),
        },
    )
    d = lambda i: 1 / math.log2(i + 2)
    out = ndcg_at_k(labels, preds, k=20)
    # clicks: session 1 hit at rank 1, session 2 at rank 0.
    assert out["clicks"] == pytest.approx((d(1) / d(0) + 1.0) / 2)
    # carts: session 1 preds [2, 2, 9, 1] hit at ranks 0 and 3 (the repeat wastes rank 1);
    # session 3 has no prediction row.
    assert out["carts"] == pytest.approx(((d(0) + d(3)) / (d(0) + d(1)) + 0.0) / 2)
    # orders: only session 2 is labelled, and misses.
    assert out["orders"] == pytest.approx(0.0)


def tron_targets(clicks: list[int], window: int) -> list[tuple[int, list[int]]]:
    """Direct transcription of otto-de/TRON src/sasrec/dataset.py: last `window` clicks,
    labels = clicks[1:], each position sees the clicks before it inside the window."""
    clicks = clicks[-window:]
    return [(clicks[t], clicks[:t]) for t in range(1, len(clicks))]


def test_click_targets_match_tron_construction(rng):
    sessions = [
        s for s in random_sessions(rng, 300, 40, START_TS, 10**9, max_len=80) if s["events"]
    ]
    frame = pl.DataFrame(
        sessions,
        schema={
            "session": pl.Int64,
            "events": pl.List(pl.Struct({"aid": pl.Int64, "ts": pl.Int64, "type": pl.String})),
        },
    )
    from gvcr.data import sessions_to_events

    events = sessions_to_events(frame)
    for window in (5, 51):
        targets = click_targets(events, window=window)
        expected = []
        for s in sessions:
            clicks = [e["aid"] for e in s["events"] if e["type"] == "clicks"]
            expected += [(s["session"], tgt, ctx) for tgt, ctx in tron_targets(clicks, window)]
        got = [(r["session"], r["target"], r["context"]) for r in targets.iter_rows(named=True)]
        assert got == expected


def test_score_click_predictions():
    targets = pl.DataFrame(
        {
            "session": [1, 1, 2],
            "t": [1, 2, 1],
            "target": [10, 11, 12],
            "context": [[9], [9, 10], [3]],
        },
        schema={
            "session": pl.Int32,
            "t": pl.Int16,
            "target": pl.Int32,
            "context": pl.List(pl.Int32),
        },
    )
    preds = pl.DataFrame(
        {"session": [1, 1], "t": [1, 2], "pred": [[4, 10, 10], [5] * 20 + [11]]},
        schema={"session": pl.Int32, "t": pl.Int16, "pred": pl.List(pl.Int32)},
    )
    out = score_click_predictions(targets, preds, k=20)
    # (1,1) hit at rank 1; (1,2) target is 21st -> miss at k=20; (2,1) has no prediction -> miss.
    assert out["recall"] == pytest.approx(1 / 3)
    assert out["mrr"] == pytest.approx((1 / 2) / 3)
    assert out["targets"] == 3


def test_chunked_split_equals_in_memory_split(rng, tmp_path):
    from gvcr.data import sessions_to_events
    from gvcr.split import MS_PER_DAY, make_validation_split, split_parquet

    gaps = (0, 0, 1_000, 60_000, 3_600_000)
    sessions = [
        s
        for s in random_sessions(rng, 2000, 500, START_TS, 28 * MS_PER_DAY, gaps=gaps)
        if s["events"]
    ]
    frame = pl.DataFrame(
        sessions,
        schema={
            "session": pl.Int64,
            "events": pl.List(pl.Struct({"aid": pl.Int64, "ts": pl.Int64, "type": pl.String})),
        },
    )
    events = sessions_to_events(frame)
    events.write_parquet(tmp_path / "events.parquet")

    expected = make_validation_split(events, days=7, seed=3)
    counts = split_parquet(
        tmp_path / "events.parquet", tmp_path / "out", days=7, seed=3, n_chunks=5
    )
    assert counts["split_ts"] == expected.split_ts
    assert (
        pl.read_parquet(tmp_path / "out" / "train.parquet")
        .sort("session", "pos")
        .equals(expected.train)
    )
    assert pl.read_parquet(tmp_path / "out" / "valid_full.parquet").equals(expected.full)
    assert pl.read_parquet(tmp_path / "out" / "valid_visible.parquet").equals(expected.visible)
    assert pl.read_parquet(tmp_path / "out" / "valid_labels.parquet").equals(expected.labels)
    assert expected.labels.height > 50


def test_metrics_reject_repeated_prediction_rows():
    from gvcr.metrics import recall_at_k

    labels = pl.DataFrame(
        {"session": [1, 2], "clicks": [5, 6], "carts": [[], []], "orders": [[], []]},
        schema={
            "session": pl.Int32,
            "clicks": pl.Int32,
            "carts": pl.List(pl.Int32),
            "orders": pl.List(pl.Int32),
        },
    )
    preds = pl.DataFrame(
        {
            "session": [1, 1, 2],
            "clicks": [[5], [5], [9]],
            "carts": [[], [], []],
            "orders": [[], [], []],
        },
        schema={
            "session": pl.Int32,
            **{t: pl.List(pl.Int32) for t in ("clicks", "carts", "orders")},
        },
    )
    with pytest.raises(ValueError, match="more than one row"):
        recall_at_k(labels, preds)
    with pytest.raises(ValueError, match="more than one row"):
        ndcg_at_k(labels, preds)
