"""Click-protocol recall by kind of target (gvcr.click_slices), against hand-worked cases and a
plain-Python reference."""

import polars as pl
import pytest
from conftest import random_sessions

from gvcr.click_protocol import click_targets, score_click_predictions
from gvcr.click_slices import slice_click_predictions, target_hits
from gvcr.data import sessions_to_events

TARGETS = {"session": pl.Int32, "t": pl.Int16, "target": pl.Int32, "context": pl.List(pl.Int32)}
PREDS = {"session": pl.Int32, "t": pl.Int16, "pred": pl.List(pl.Int32)}


def frames(rows):
    """rows: (session, t, target, context, pred or None)."""
    targets = pl.DataFrame([r[:4] for r in rows], schema=TARGETS, orient="row")
    preds = pl.DataFrame(
        [(r[0], r[1], r[4]) for r in rows if r[4] is not None], schema=PREDS, orient="row"
    )
    return targets, preds


def test_kinds_and_the_three_lists_on_hand_worked_targets():
    targets, preds = frames(
        [
            # last: the click just before; the model misses it, the history list has it first.
            (1, 2, 7, [5, 7], [1, 2, 3]),
            # earlier: clicked before, not just before; the model has it third.
            (1, 3, 5, [5, 7, 7], [1, 2, 5]),
            # new, found by the model at rank 3. History [7, 5] takes two of the three places,
            # so "history, then model" is [7, 5, 1] and loses it.
            (2, 2, 9, [5, 7], [1, 2, 9]),
            # new, model's best item: history [4], then model [9, 3] -> [4, 9, 3] keeps it.
            (3, 1, 9, [4], [9, 3, 2]),
            # earlier, beyond the k most recent distinct items (history is [4, 3, 2]); the model's
            # list repeats history items, which must not take two places: [4, 3, 2].
            (4, 4, 1, [1, 2, 3, 4], [4, 3, 8]),
            # no prediction row: an empty model list; history still finds the repeat.
            (5, 1, 6, [6], None),
        ]
    )
    hits = target_hits(targets, preds, k=3).sort("session", "t")
    assert hits["kind"].to_list() == ["last", "earlier", "new", "new", "earlier", "last"]
    assert hits["hit"].to_list() == [False, True, True, True, False, False]
    assert hits["hit_history"].to_list() == [True, True, False, False, False, True]
    assert hits["hit_both"].to_list() == [True, True, False, True, False, True]
    assert hits["context_clicks"].to_list() == ["2", "3-5", "2", "1", "3-5", "1"]

    out = slice_click_predictions(targets, preds, k=3)
    kinds = out["by_kind"]
    assert out["targets"] == 6 and out["k"] == 3
    assert kinds["all"] == {
        "targets": 6,
        "share": 1.0,
        "recall": 3 / 6,
        "recall_history": 3 / 6,
        "recall_history_then_model": 4 / 6,
    }
    assert kinds["last"]["targets"] == 2 and kinds["last"]["recall"] == 0.0
    assert kinds["last"]["recall_history"] == 1.0
    assert kinds["earlier"]["targets"] == 2 and kinds["earlier"]["recall"] == 0.5
    assert kinds["new"]["share"] == pytest.approx(2 / 6) and kinds["new"]["recall"] == 1.0
    assert kinds["new"]["recall_history"] == 0.0
    assert kinds["new"]["recall_history_then_model"] == 0.5
    assert kinds["repeat"]["targets"] == 4 and kinds["repeat"]["recall"] == 0.25
    two = out["by_context_clicks"]["2"]
    assert two["targets"] == 2 and two["repeat_share"] == 0.5
    assert two["recall_repeat"] == 0.0 and two["recall_new"] == 1.0
    empty = out["by_context_clicks"]["21+"]
    assert empty["targets"] == 0 and empty["recall"] is None and empty["repeat_share"] is None


def reference(targets, preds, k):
    """The same quantities with plain Python lists."""
    by = {(r["session"], r["t"]): r["pred"][:k] for r in preds.iter_rows(named=True)}
    rows = []
    for r in targets.iter_rows(named=True):
        context, target, pred = r["context"], r["target"], by.get((r["session"], r["t"]), [])
        history = []
        for item in reversed(context):
            if item not in history:
                history.append(item)
        history = history[:k]
        both = history + [item for item in dict.fromkeys(pred) if item not in history]
        kind = "last" if context[-1] == target else "earlier" if target in context else "new"
        rows.append((kind, target in pred, target in history, target in both[:k]))
    return rows


@pytest.mark.parametrize("k", [3, 20])
def test_matches_a_plain_python_reference_on_random_sessions(rng, k):
    sessions = [s for s in random_sessions(rng, 300, 25, 1_659_304_800_000, 10**9, max_len=70)]
    schema = {
        "session": pl.Int64,
        "events": pl.List(pl.Struct({"aid": pl.Int64, "ts": pl.Int64, "type": pl.String})),
    }
    events = sessions_to_events(pl.DataFrame([s for s in sessions if s["events"]], schema=schema))
    targets = click_targets(events, 51)
    # Predictions with repeats of context items, repeats inside the list and some rows missing.
    preds = targets.filter(pl.col("session") % 7 != 0).select(
        "session",
        "t",
        pred=pl.struct("session", "t", "context").map_elements(
            lambda r: [rng.choice(r["context"] + list(range(25))) for _ in range(k + 2)],
            return_dtype=pl.List(pl.Int32),
        ),
    )
    hits = target_hits(targets, preds, k)
    got = list(zip(hits["kind"], hits["hit"], hits["hit_history"], hits["hit_both"], strict=True))
    assert got == reference(targets, preds, k)
    out = slice_click_predictions(targets, preds, k)
    assert {kind for kind, *_ in got} == {"last", "earlier", "new"}
    assert sum(out["by_kind"][kind]["targets"] for kind in ("last", "earlier", "new")) == len(got)
    assert sum(b["targets"] for b in out["by_context_clicks"].values()) == len(got)
    plain = score_click_predictions(targets, preds, k)
    assert out["by_kind"]["all"]["recall"] == pytest.approx(plain["recall"], abs=1e-12)
