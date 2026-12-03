"""Click-protocol recall by kind of target (docs/design.md, section 4.6).

Every target of the organizers' click-only protocol (gvcr.click_protocol.click_targets) is one of

- last:    the same item as the click just before it;
- earlier: an item clicked earlier in the context, but not the one just before;
- new:     an item that is not among the context clicks,

where the context is the clicks before the target inside the window. The first two are
"repeat" targets: a rule that only looks at the session could find them.

Three top-k lists are scored on the same targets:

- the model's predictions;
- history: the distinct context items, most recent first. It never finds a new target;
- history, then model: the history list, followed by the model's predictions that are not
  already in it, cut to k. The model's first k predictions are enough to build it exactly when
  they are distinct, as the items of a top-k search are: with m history items there are k - m
  places left, and k distinct predictions hold at least k - m items outside the history.

Nothing here changes a prediction that is reported elsewhere; the two history lists are
reference lines that show how much of a model's missing recall sits on repeat targets.
"""

from __future__ import annotations

import polars as pl

KINDS = ("last", "earlier", "new")
# Number of context clicks: (upper bound, label); anything above the last bound is "21+".
CONTEXT_BUCKETS = ((1, "1"), (2, "2"), (5, "3-5"), (10, "6-10"), (20, "11-20"))
LAST_BUCKET = "21+"
LISTS = {"recall": "hit", "recall_history": "hit_history", "recall_history_then_model": "hit_both"}


def target_hits(targets: pl.DataFrame, predictions: pl.DataFrame, k: int = 20) -> pl.DataFrame:
    """One row per target: its kind, its context-length bucket and whether each of the three
    lists holds it in the top k. `targets` comes from click_targets; `predictions` has columns
    session, t, pred (List[Int32], best first). A target without a prediction row has an empty
    model list, as in score_click_predictions."""
    no_pred = pl.lit([], dtype=pl.List(pl.Int32))
    j = targets.join(
        predictions.select("session", "t", pl.col("pred").list.head(k)),
        on=["session", "t"],
        how="left",
        validate="1:1",
        maintain_order="left",  # rows stay in the order of `targets`
    ).with_columns(
        pred=pl.col("pred").fill_null(no_pred),
        # Distinct context items, most recent first: reverse, then keep first occurrences.
        history=pl.col("context").list.reverse().list.unique(maintain_order=True).list.head(k),
    )
    bucket = pl.lit(LAST_BUCKET)
    for bound, label in reversed(CONTEXT_BUCKETS):
        bucket = pl.when(pl.col("t") <= bound).then(pl.lit(label)).otherwise(bucket)
    target = pl.col("target")
    return j.select(
        "session",
        "t",
        kind=pl.when(pl.col("context").list.last() == target)
        .then(pl.lit("last"))
        .when(pl.col("context").list.contains(target))
        .then(pl.lit("earlier"))
        .otherwise(pl.lit("new")),
        context_clicks=bucket,  # t is the number of clicks before the target inside the window
        hit=pl.col("pred").list.contains(target),
        hit_history=pl.col("history").list.contains(target),
        hit_both=pl.concat_list("history", "pred")
        .list.unique(maintain_order=True)
        .list.head(k)
        .list.contains(target),
    )


def _rates(hits: pl.DataFrame, total: int) -> dict:
    """Targets, their share of all targets, and the recall of each list (None without targets)."""
    n = hits.height
    out: dict = {"targets": n, "share": n / total if total else None}
    for name, column in LISTS.items():
        out[name] = hits[column].sum() / n if n else None
    return out


def slice_click_predictions(targets: pl.DataFrame, predictions: pl.DataFrame, k: int = 20) -> dict:
    """Recall@k of the three lists over all targets, by kind of target, and by number of context
    clicks. `by_kind["all"]["recall"]` is the plain click-protocol recall of the predictions."""
    hits = target_hits(targets, predictions, k)
    n = hits.height
    by_kind = {"all": _rates(hits, n)}
    by_kind["repeat"] = _rates(hits.filter(pl.col("kind") != "new"), n)
    for kind in KINDS:
        by_kind[kind] = _rates(hits.filter(pl.col("kind") == kind), n)
    by_context = {}
    for label in [label for _, label in CONTEXT_BUCKETS] + [LAST_BUCKET]:
        part = hits.filter(pl.col("context_clicks") == label)
        repeat, new = part.filter(pl.col("kind") != "new"), part.filter(pl.col("kind") == "new")
        by_context[label] = {
            **_rates(part, n),
            "repeat_share": repeat.height / part.height if part.height else None,
            "recall_repeat": _rates(repeat, n)["recall"],
            "recall_new": _rates(new, n)["recall"],
        }
    return {"k": k, "targets": n, "by_kind": by_kind, "by_context_clicks": by_context}
