"""Candidates and features for the GBDT re-ranker (docs/design.md, section 6.0).

For each evaluation session, two candidate sets are built: one for clicks and one shared by
carts and orders ("buys"). A candidate comes from the session's history, the co-visitation
matrices (gvcr.covisit), the hand-written rules' top 20 (gvcr.rules) or the most popular items.
At most `n_candidates` are kept per session, in this order of priority:

    1. the rules' list, by its rank (so the candidates always contain what the rules return);
    2. other history items, most recent first;
    3. other co-visited items, by how many history items point at them, then summed weight;
    4. popular items.

With a two-tower source (gvcr.tower_eval.session_top_k), the session's top `n_tower` two-tower
items that the cut did not keep are added after it, so the other sources' candidates are
unchanged; every candidate then carries the two-tower rank and cosine (null if outside the
stored top list).

Every candidate carries the features below. The ranker is trained on validation candidates
(statistics from three training weeks) and applied to test candidates (four weeks), so features
that grow with the amount of data are expressed as shares of all events of that type or as
ratios to the session's strongest candidate. Features only use the events a prediction may use
(section 4.3): the history is the visible part of the session, the matrices and item counts come
from the run's statistics data. Nulls mean "not applicable" (for example, no co-visitation
link); LightGBM handles them natively.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from gvcr.rules import RuleParams, covisit_predictions

KINDS = ("clicks", "buys")
# Which matrices feed each candidate set, and from which history items.
MATRIX_SOURCES = {
    "clicks": (("clicks", "all"),),
    "buys": (("carts_orders", "all"), ("buy2buy", "buys")),
}
# Matrix features for every candidate set, so both models see all three signals.
ALL_MATRIX_FEATURES = (("clicks", "all"), ("carts_orders", "all"), ("buy2buy", "buys"))


@dataclass(frozen=True)
class CandidateParams:
    n_candidates: int = 50
    n_covisit: int = 40  # co-visited items considered before the cut to n_candidates

    @classmethod
    def from_config(cls, section: dict) -> CandidateParams:
        return cls(int(section["n_candidates"]), int(section["n_covisit"]))


def history_table(history: pl.DataFrame, rp: RuleParams) -> pl.DataFrame:
    """Per (session, aid): recency rank among unique items, counts per type, time since the last
    interaction (s), and the rules' history scores (gvcr.rules). `history` has ts in seconds."""
    h = history.sort(["session", "ts", "pos"]).with_columns(
        i=pl.int_range(pl.len(), dtype=pl.Int32).over("session"),
        n=pl.len().over("session").cast(pl.Int32),
        end_ts=pl.col("ts").max().over("session"),
    )
    frac = pl.when(pl.col("n") > 1).then(pl.col("i") / (pl.col("n") - 1)).otherwise(0.0)
    tw = pl.col("type").replace_strict(dict(enumerate(rp.type_weight)), return_dtype=pl.Float64)
    c0, b0 = rp.clicks_log_start, rp.buys_log_start
    per_item = h.group_by("session", "aid").agg(
        last_i=pl.col("i").max(),
        hist_clicks=(pl.col("type") == 0).sum().cast(pl.Int16),
        hist_carts=(pl.col("type") == 1).sum().cast(pl.Int16),
        hist_orders=(pl.col("type") == 2).sum().cast(pl.Int16),
        since_last_s=(pl.col("end_ts") - pl.col("ts")).min().cast(pl.Int32),
        hist_score_clicks=((2.0 ** (c0 + (1 - c0) * frac) - 1.0) * tw).sum(),
        hist_score_buys=((2.0 ** (b0 + (1 - b0) * frac) - 1.0) * tw).sum(),
    )
    return per_item.with_columns(
        hist_urank=pl.col("last_i").rank("ordinal", descending=True).over("session").cast(pl.Int16)
        - 1
    ).drop("last_i")


def session_table(history: pl.DataFrame) -> pl.DataFrame:
    return history.group_by("session").agg(
        s_events=pl.len().cast(pl.Int32),
        s_unique=pl.col("aid").n_unique().cast(pl.Int32),
        s_clicks=(pl.col("type") == 0).sum().cast(pl.Int32),
        s_carts=(pl.col("type") == 1).sum().cast(pl.Int32),
        s_orders=(pl.col("type") == 2).sum().cast(pl.Int32),
        s_duration_s=(pl.col("ts").max() - pl.col("ts").min()).cast(pl.Int32),
    )


def covisit_table(
    history: pl.DataFrame, matrix: pl.DataFrame, source: str, name: str
) -> pl.DataFrame:
    """Per (session, candidate): summed matrix weight and number of history items linking to it.
    `source` is "all" (every history item) or "buys" (carted or ordered items only)."""
    src = history if source == "all" else history.filter(pl.col("type").is_in([1, 2]))
    items = src.select("session", "aid").unique()
    return (
        items.join(matrix, left_on="aid", right_on="aid_x")
        .group_by("session", pl.col("aid_y").alias("aid"))
        .agg(
            pl.col("wgt").sum().alias(f"cv_{name}_wgt"),
            pl.len().cast(pl.Int16).alias(f"cv_{name}_cnt"),
        )
    )


def item_table(stats_events: pl.LazyFrame, week_events: pl.DataFrame) -> pl.DataFrame:
    """Item popularity per type over the run's statistics data and over the evaluation week's
    visible events, and conversion ratios over the statistics data."""

    def counts(frame, prefix):
        return frame.group_by("aid").agg(
            (pl.col("type") == 0).sum().cast(pl.Int32).alias(f"{prefix}_clicks"),
            (pl.col("type") == 1).sum().cast(pl.Int32).alias(f"{prefix}_carts"),
            (pl.col("type") == 2).sum().cast(pl.Int32).alias(f"{prefix}_orders"),
        )

    all_counts = counts(stats_events, "pop").collect(engine="streaming")
    week = counts(week_events.lazy(), "week").collect()
    counts_cols = [f"{p}_{t}" for p in ("pop", "week") for t in ("clicks", "carts", "orders")]
    return (
        all_counts.join(week, on="aid", how="full", coalesce=True)
        .with_columns(
            cart_rate=((pl.col("pop_carts") + 0.0) / (pl.col("pop_clicks") + 10.0)).cast(
                pl.Float32
            ),
            order_rate=((pl.col("pop_orders") + 0.0) / (pl.col("pop_clicks") + 10.0)).cast(
                pl.Float32
            ),
        )
        .with_columns(
            [
                (pl.col(c) / pl.col(c).sum()).cast(pl.Float32).alias(f"{c}_share")
                for c in counts_cols
            ]
        )
        .drop(counts_cols)
    )


def _rules_ranks(
    history, matrices, pad_clicks, pad_orders, rp: RuleParams
) -> dict[str, pl.DataFrame]:
    pred = covisit_predictions(history, matrices, pad_clicks, pad_orders, rp)
    out = {}
    for kind, col in (("clicks", "clicks"), ("buys", "orders")):
        out[kind] = (
            pred.select("session", pl.col(col).alias("aid"))
            .with_columns(rule_rank=pl.int_ranges(pl.col("aid").list.len()))
            .explode(["aid", "rule_rank"])
            .drop_nulls("aid")
            .with_columns(pl.col("rule_rank").cast(pl.Int16))
            .unique(subset=["session", "aid"], keep="first", maintain_order=True)
        )
    return out


def build_candidates(
    history: pl.DataFrame,
    matrices: dict[str, pl.DataFrame],
    stats_events: pl.LazyFrame,
    week_events: pl.DataFrame,
    pad_clicks: list[int],
    pad_orders: list[int],
    rp: RuleParams,
    cp: CandidateParams,
    candidate_matrices: dict[str, pl.DataFrame] | None = None,
    tower: pl.DataFrame | None = None,
    n_tower: int = 0,
) -> dict[str, pl.DataFrame]:
    """Candidate tables with features, one per kind ("clicks", "buys").

    history:      visible events of the sessions to rank (ts in seconds)
    matrices:     the rules' co-visitation matrices (for the rules' lists)
    candidate_matrices: matrices for co-visited candidates and features; by default `matrices`,
                  or wider ones that keep more items per source item
    stats_events: the run's statistics data (section 4.3), for item counts
    week_events:  visible events of all evaluation sessions, for this week's item counts
    tower:        two-tower top lists (session, aid, tower_rank, tower_score), or None
    n_tower:      how many of each session's top two-tower items become candidates
    """
    hist = history_table(history, rp)
    sess = session_table(history)
    items = item_table(stats_events, week_events)
    ranks = _rules_ranks(history, matrices, pad_clicks, pad_orders, rp)
    cand_m = candidate_matrices or matrices
    cv = {
        name: covisit_table(history, cand_m[name], source, name)
        for name, source in ALL_MATRIX_FEATURES
    }
    popular = {"clicks": pad_clicks, "buys": pad_orders}
    sessions = history.select("session").unique()
    if tower is not None:
        tower = tower.join(sessions, on="session").with_columns(
            pl.col("aid").cast(history.schema["aid"])
        )
        tower_src = tower.filter(pl.col("tower_rank") < n_tower).select(
            "session", "aid", tower_src=pl.col("tower_rank")
        )

    out = {}
    for kind in KINDS:
        # Co-visited candidates from this kind's matrices, ordered by link count then weight.
        linked = (
            pl.concat(
                [
                    cv[name].select(
                        "session", "aid", cnt=pl.col(f"cv_{name}_cnt"), wgt=pl.col(f"cv_{name}_wgt")
                    )
                    for name, _ in MATRIX_SOURCES[kind]
                ]
            )
            .group_by("session", "aid")
            .agg(pl.col("cnt").sum(), pl.col("wgt").sum())
        )
        linked = (
            linked.sort(["session", "cnt", "wgt", "aid"], descending=[False, True, True, False])
            .with_columns(cv_order=pl.int_range(pl.len(), dtype=pl.Int32).over("session"))
            .filter(pl.col("cv_order") < cp.n_covisit)
            .select("session", "aid", "cv_order")
        )
        pop = sessions.join(
            pl.DataFrame(
                {"aid": popular[kind], "pop_rank": range(len(popular[kind]))},
                schema={"aid": pl.Int32, "pop_rank": pl.Int32},
            ),
            how="cross",
        )
        sources = [ranks[kind], hist, linked, pop]
        if tower is not None:
            sources.append(tower_src)
        keys = pl.concat([f.select("session", "aid") for f in sources]).unique()
        cands = (
            keys.join(ranks[kind], on=["session", "aid"], how="left")
            .join(hist, on=["session", "aid"], how="left")
            .join(linked, on=["session", "aid"], how="left")
            .join(pop, on=["session", "aid"], how="left")
            .with_columns(
                priority=pl.when(pl.col("rule_rank").is_not_null())
                .then(pl.col("rule_rank").cast(pl.Int64))
                .when(pl.col("hist_urank").is_not_null())
                .then(100 + pl.col("hist_urank").cast(pl.Int64))
                .when(pl.col("cv_order").is_not_null())
                .then(10_000 + pl.col("cv_order").cast(pl.Int64))
                .when(pl.col("pop_rank").is_not_null())
                .then(1_000_000 + pl.col("pop_rank").cast(pl.Int64))
                # null: a two-tower item only, not subject to the cut
            )
        )
        kept = (
            cands.filter(pl.col("priority").is_not_null())
            .sort(["session", "priority", "aid"])
            .with_columns(cand_rank=pl.int_range(pl.len(), dtype=pl.Int16).over("session"))
            .filter(pl.col("cand_rank") < cp.n_candidates)
        )
        if tower is not None:
            cands = cands.join(tower_src, on=["session", "aid"], how="left")
            added = (
                cands.filter(pl.col("tower_src").is_not_null())
                .join(kept.select("session", "aid"), on=["session", "aid"], how="anti")
                .sort(["session", "tower_src"])
                .with_columns(
                    cand_rank=(cp.n_candidates + pl.int_range(pl.len()).over("session")).cast(
                        pl.Int16
                    )
                )
                .drop("tower_src")
            )
            kept = pl.concat([kept, added.select(kept.columns)]).join(
                tower.select("session", "aid", "tower_rank", "tower_score"),
                on=["session", "aid"],
                how="left",
            )
        cands = kept.drop("priority", "cv_order")
        for name, _ in ALL_MATRIX_FEATURES:
            w = f"cv_{name}_wgt"
            cands = (
                cands.join(cv[name], on=["session", "aid"], how="left")
                # Matrix weights grow with the data; keep only their ratio to the session's max
                # over the regular candidates (two-tower additions leave the ratios unchanged).
                .with_columns(
                    (
                        pl.col(w)
                        / pl.col(w)
                        .filter(pl.col("cand_rank") < cp.n_candidates)
                        .max()
                        .over("session")
                    )
                    .cast(pl.Float32)
                    .alias(f"{w}_rel")
                )
                .drop(w)
            )
        out[kind] = (
            cands.join(sess, on="session", how="left")
            .join(items, on="aid", how="left")
            .with_columns(in_history=pl.col("hist_urank").is_not_null().cast(pl.Int8))
            .sort("session", "cand_rank")
        )
    return out


def attach_targets(cands: dict[str, pl.DataFrame], labels: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """Add 0/1 targets: `y_clicks` to the clicks set, `y_carts` and `y_orders` to the buys set.
    Labels follow gvcr.labels (a null click label means none)."""
    click = labels.select(
        "session", aid=pl.col("clicks"), y_clicks=pl.lit(1, dtype=pl.Int8)
    ).drop_nulls("aid")

    def item_set(col: str) -> pl.DataFrame:
        return (
            labels.select("session", pl.col(col).alias("aid"))
            .explode("aid")
            .drop_nulls("aid")
            .with_columns(pl.lit(1, dtype=pl.Int8).alias(f"y_{col}"))
            .unique()
        )

    clicks = cands["clicks"].join(click, on=["session", "aid"], how="left")
    buys = (
        cands["buys"]
        .join(item_set("carts"), on=["session", "aid"], how="left")
        .join(item_set("orders"), on=["session", "aid"], how="left")
    )
    return {
        "clicks": clicks.with_columns(pl.col("y_clicks").fill_null(0)),
        "buys": buys.with_columns(pl.col("y_carts").fill_null(0), pl.col("y_orders").fill_null(0)),
    }


def candidate_recall(
    cands: dict[str, pl.DataFrame], labels: pl.DataFrame, k: int = 20
) -> dict[str, float]:
    """The best Recall@k a perfect ranker could reach on these candidates (same denominators as
    gvcr.metrics.recall_at_k)."""
    from gvcr.metrics import recall_at_k

    perfect = {}
    with_y = attach_targets(cands, labels)
    for t, kind in (("clicks", "clicks"), ("carts", "buys"), ("orders", "buys")):
        perfect[t] = (
            with_y[kind]
            .sort(["session", f"y_{t}"], descending=[False, True])
            .group_by("session", maintain_order=True)
            .agg(pl.col("aid").cast(pl.Int32).alias(t))
        )
    pred = (
        perfect["clicks"]
        .join(perfect["carts"], on="session", how="full", coalesce=True)
        .join(perfect["orders"], on="session", how="full", coalesce=True)
    )
    return recall_at_k(labels, pred, k)
