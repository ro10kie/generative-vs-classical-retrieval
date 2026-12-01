"""Exact agreement with the organizers' unmodified scripts (tests/reference/otto_recsys)."""

import json
import random
from copy import deepcopy

import pandas as pd
import polars as pl
import pytest
from conftest import random_sessions
from src.evaluate import get_scores
from src.testset import split_events, train_test_split

from gvcr.data import TYPE_NAMES, events_to_jsonl_sessions, sessions_to_events
from gvcr.labels import truncate
from gvcr.metrics import recall_at_k
from gvcr.split import MS_PER_DAY, split_sessions

START_TS = 1_659_304_800_000  # 2022-08-01, milliseconds


def to_frame(sessions: list[dict]) -> pl.DataFrame:
    frame = pl.DataFrame(
        sessions,
        schema={
            "session": pl.Int64,
            "events": pl.List(pl.Struct({"aid": pl.Int64, "ts": pl.Int64, "type": pl.String})),
        },
    )
    return sessions_to_events(frame)


def reference_labels(labels: dict) -> dict:
    """Normalise a reference label dict: absent keys become None / empty sets."""
    return {
        "clicks": labels.get("clicks"),
        "carts": set(labels.get("carts", set())),
        "orders": set(labels.get("orders", set())),
    }


def test_truncate_matches_split_events_for_every_cut(rng):
    sessions = [
        s for s in random_sessions(rng, 400, 30, START_TS, 10 * MS_PER_DAY) if len(s["events"]) >= 2
    ]
    events = to_frame(sessions)
    checked = 0
    for s in sessions:
        n = len(s["events"])
        single = events.filter(pl.col("session") == s["session"])
        for cut in range(1, n):
            ref_visible, ref_labels = split_events(deepcopy(s["events"]), split_idx=cut)
            cuts = pl.DataFrame(
                {"session": [s["session"]], "cut": [cut]},
                schema={"session": pl.Int32, "cut": pl.Int16},
            )
            visible, labels = truncate(single, cuts)
            assert events_to_jsonl_sessions(visible)[0]["events"] == ref_visible
            row = labels.row(0, named=True)
            ours = {
                "clicks": row["clicks"],
                "carts": set(row["carts"]),
                "orders": set(row["orders"]),
            }
            assert ours == reference_labels(ref_labels), (s, cut)
            checked += 1
    assert checked > 1000


def test_item_zero_click_label_is_dropped_like_the_reference():
    events = [
        {"aid": 5, "ts": START_TS, "type": "clicks"},
        {"aid": 0, "ts": START_TS + 1, "type": "clicks"},
        {"aid": 7, "ts": START_TS + 2, "type": "clicks"},
    ]
    _, ref_labels = split_events(deepcopy(events), split_idx=1)
    assert "clicks" not in ref_labels
    frame = to_frame([{"session": 1, "events": events}])
    cuts = pl.DataFrame({"session": [1], "cut": [1]}, schema={"session": pl.Int32, "cut": pl.Int16})
    _, labels = truncate(frame, cuts)
    assert labels["clicks"].to_list() == [None]


def run_reference_split(sessions: list[dict], tmp_path, days: int):
    src = tmp_path / "train.jsonl"
    src.write_text("".join(json.dumps(s) + "\n" for s in sessions))
    max_ts = max(s["events"][-1]["ts"] for s in sessions)  # as get_max_ts
    chunks = pd.read_json(src, lines=True, chunksize=50)
    train_path, test_path = tmp_path / "ref_train.jsonl", tmp_path / "ref_test.jsonl"
    train_test_split(chunks, train_path, test_path, max_ts, days)
    read = lambda p: [json.loads(line) for line in p.read_text().splitlines()]
    return read(train_path), read(test_path)


@pytest.mark.parametrize("days", [2, 7])
@pytest.mark.parametrize("n_items", [80, 3000])  # 3000: many validation items unseen in train
def test_split_sessions_matches_train_test_split(rng, tmp_path, days, n_items):
    # Hour-scale gaps, so that some sessions start inside even a 2-day window.
    gaps = (0, 0, 1_000, 60_000, 3_600_000)
    sessions = [
        s
        for s in random_sessions(rng, 600, n_items, START_TS, 28 * MS_PER_DAY, gaps=gaps)
        if s["events"]
    ]
    ref_train, ref_test = run_reference_split(sessions, tmp_path, days)
    train, valid, _ = split_sessions(to_frame(sessions), days)
    assert events_to_jsonl_sessions(train) == sorted(ref_train, key=lambda s: s["session"])
    assert events_to_jsonl_sessions(valid) == sorted(ref_test, key=lambda s: s["session"])
    assert len(ref_test) > 5 and len(ref_train) > 100


def random_labels_and_predictions(rng: random.Random, n_sessions: int, n_items: int):
    labels, predictions = {}, {}
    for sid in range(n_sessions):
        clicks = rng.choice([None, 0, rng.randrange(n_items)])
        carts = set(rng.sample(range(n_items), rng.choice([0, 0, 1, 3, 25])))
        orders = set(rng.sample(range(n_items), rng.choice([0, 0, 1, 2, 30])))
        if clicks is None and not carts and not orders:
            continue  # the reference keeps only sessions with at least one label in practice
        labels[sid] = {"clicks": clicks, "carts": carts, "orders": orders}
        if rng.random() < 0.15:
            continue  # session missing from the predictions
        predictions[sid] = {
            t: [rng.randrange(n_items) for _ in range(rng.choice([0, 5, 20, 30]))]
            for t in TYPE_NAMES
        }
    # Predictions for sessions without labels are ignored by both implementations.
    predictions[n_sessions + 1] = {t: [1, 2, 3] for t in TYPE_NAMES}
    return labels, predictions


def test_recall_matches_get_scores(rng):
    labels, predictions = random_labels_and_predictions(rng, 3000, 60)
    ref = get_scores(labels, predictions)

    label_frame = pl.DataFrame(
        [
            {
                "session": s,
                "clicks": v["clicks"],
                "carts": sorted(v["carts"]),
                "orders": sorted(v["orders"]),
            }
            for s, v in labels.items()
        ],
        schema={
            "session": pl.Int32,
            "clicks": pl.Int32,
            "carts": pl.List(pl.Int32),
            "orders": pl.List(pl.Int32),
        },
    )
    pred_frame = pl.DataFrame(
        [{"session": s, **v} for s, v in predictions.items()],
        schema={"session": pl.Int32, **{t: pl.List(pl.Int32) for t in TYPE_NAMES}},
    )
    ours = recall_at_k(label_frame, pred_frame)
    for key in [*TYPE_NAMES, "total"]:
        assert ours[key] == pytest.approx(ref[key], abs=1e-12), key
