"""Click sequences, query positions under feature delay, and exact top-k retrieval."""

import numpy as np
import polars as pl
import pytest
import torch
from conftest import random_sessions

from gvcr.click_protocol import click_targets, score_click_predictions
from gvcr.data import sessions_to_events
from gvcr.sequences import click_sequences, item_click_counts, predictions_frame
from gvcr.tower_eval import query_positions, top_k_targets
from gvcr.two_tower import TwoTower

SCHEMA = {
    "session": pl.Int64,
    "events": pl.List(pl.Struct({"aid": pl.Int64, "ts": pl.Int64, "type": pl.String})),
}


@pytest.fixture
def events(rng):
    sessions = [
        s
        for s in random_sessions(rng, 300, 30, 1_659_304_800_000, 10**9, max_len=70)
        if s["events"]
    ]
    return sessions_to_events(pl.DataFrame(sessions, schema=SCHEMA))


@pytest.mark.parametrize("window", [5, 51])
def test_sequence_positions_are_the_click_protocol_targets(events, window):
    seq = click_sequences(events, window)
    targets = click_targets(events, window)
    assert seq.targets() == targets.height
    rows, ts, _ = query_positions(seq.ts, seq.lengths, 0)
    from_seq = pl.DataFrame(
        {"session": seq.sessions[rows], "t": ts.astype(np.int16), "target": seq.items[rows, ts] - 1}
    )
    expected = targets.select("session", "t", "target").cast(
        {"target": pl.Int64, "session": pl.Int32}
    )
    assert (
        from_seq.cast({"target": pl.Int64})
        .sort("session", "t")
        .equals(expected.sort("session", "t"))
    )
    assert (seq.items[np.arange(seq.items.shape[1])[None, :] >= seq.lengths[:, None]] == 0).all()


def test_item_click_counts_count_targets_only():
    from gvcr.sequences import Sequences

    seq = Sequences(
        np.array([1, 2], np.int32),
        np.array([[3, 4, 4, 0], [5, 3, 0, 0]], np.int32),
        np.zeros((2, 4), np.int32),
        np.array([3, 2], np.int16),
    )
    counts = item_click_counts(seq, 6)
    assert counts.tolist() == [0, 0, 0, 1, 2, 0]


def test_query_positions_under_delay():
    ts = np.array([[100, 101, 160, 400, 0]], np.int64) * 1000  # milliseconds
    lengths = np.array([4], np.int16)
    _rows, t, j = query_positions(ts, lengths, delay_s=0)
    assert t.tolist() == [1, 2, 3] and j.tolist() == [0, 1, 2]
    _, t, j = query_positions(ts, lengths, delay_s=30)
    # target at 101: no click at or before 71 -> empty; at 160: clicks <= 130 -> position 1;
    # at 400: clicks <= 370 -> position 2.
    assert j.tolist() == [-1, 1, 2]


def test_delay_is_exact_to_the_millisecond():
    # Whole seconds would make 9,999 ms and 10,001 ms "9 s" and "10 s": a click 2 ms old would
    # count as one second old.
    ts = np.array([[9_999, 10_001, 11_000]], np.int64)
    _, t, j = query_positions(ts, np.array([3], np.int16), delay_s=1)
    assert t.tolist() == [1, 2] and j.tolist() == [-1, 0]


def test_no_context_share_counts_targets_scored_with_the_empty_session():
    from gvcr.sequences import Sequences
    from gvcr.tower_eval import no_context_share

    ts = np.array([[100, 101, 160, 400, 0]], np.int64) * 1000
    seq = Sequences(np.array([1], np.int32), np.ones((1, 5), np.int32), ts, np.array([4], np.int16))
    assert no_context_share(seq, 0) == 0.0
    assert no_context_share(seq, 30) == 1 / 3


def test_exact_top_k_matches_brute_force_and_never_predicts_padding(events):
    torch.manual_seed(0)
    seq = click_sequences(events, 8)
    model = TwoTower(31, 8, 8).eval()
    sessions, t, top = top_k_targets(model, seq, k=5, block=17, query_chunk=13)
    assert (top != 0).all()
    with torch.no_grad():
        states = model.session_states(torch.from_numpy(seq.items))
        table = model.item_vectors()
    rows, _ts, js = query_positions(seq.ts, seq.lengths, 0)
    scores = states[torch.from_numpy(rows), torch.from_numpy(js)] @ table[1:].T
    expected = (scores.topk(5, dim=1).indices + 1).numpy()
    assert np.array_equal(top, expected)
    result = score_click_predictions(
        click_targets(events, 8), predictions_frame(sessions, t, top), 5
    )
    assert 0 <= result["recall"] <= 1 and result["targets"] == len(top)


def test_query_vectors_are_the_queries_of_exact_top_k(events):
    from gvcr.tower_eval import query_vectors

    torch.manual_seed(0)
    seq = click_sequences(events, 8)
    model = TwoTower(31, 8, 8).eval()
    for delay in (0, 60):
        sessions, t, queries = query_vectors(model, seq, delay_s=delay, block=17)
        s2, t2, top = top_k_targets(model, seq, k=5, delay_s=delay, block=17, query_chunk=13)
        assert np.array_equal(sessions, s2) and np.array_equal(t, t2)
        with torch.no_grad():
            table = model.item_vectors()[1:].numpy()
        expected = np.argsort(-(queries @ table.T), axis=1, kind="stable")[:, :5] + 1
        assert np.array_equal(top, expected)


def test_session_top_k_queries_the_state_after_the_last_click(events):
    from gvcr.tower_eval import session_top_k

    torch.manual_seed(0)
    seq = click_sequences(events, 8, min_clicks=1)
    assert seq.lengths.min() == 1  # one-click sessions are queried too
    model = TwoTower(31, 8, 8).eval()
    sessions, top, scores = session_top_k(model, seq, k=5, block=17, query_chunk=13)
    with torch.no_grad():
        states = model.session_states(torch.from_numpy(seq.items))
        last = states[torch.arange(len(seq)), torch.from_numpy(seq.lengths.astype(np.int64) - 1)]
        full = last @ model.item_vectors()[1:].T
    best = full.topk(5, dim=1)
    assert np.array_equal(sessions, seq.sessions)
    assert np.array_equal(top, (best.indices + 1).numpy())
    assert np.allclose(scores, best.values.numpy(), atol=1e-6)
