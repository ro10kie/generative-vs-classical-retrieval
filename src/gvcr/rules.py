"""Popularity baseline and the hand-written re-ranking rules of "Candidate ReRank Model -
[LB 0.575]" (Chris Deotte, Kaggle notebook version 5), vectorised.

`suggest_clicks` / `suggest_buys` in the notebook, per session with events in time order:

clicks
  - unique_aids: the session's items, most recent first.
  - If there are >= 20 unique items: score each item by sum over its events of
    w_i * type_weight, w = logspace(0.1, 1, n, base 2) - 1 over the n events in time order
    (later events weigh more), type_weight click 1, cart 6, order 3; return the top 20.
  - Otherwise: concatenate the "clicks" co-visitation lists of unique_aids (most recent item
    first); take the 20 most frequent items of that list, drop those already in unique_aids;
    return unique_aids followed by them, up to 20.
buys (the same list is submitted for carts and orders)
  - unique_buys: the session's carted or ordered items, most recent first.
  - If there are >= 20 unique items: the history score above with w = logspace(0.5, 1, n,
    base 2) - 1, plus 0.1 for every occurrence of an item in the "buy2buy" lists of
    unique_buys; return the top 20.
  - Otherwise: concatenate the "carts_orders" lists of unique_aids and then the "buy2buy" lists
    of unique_buys; take the 20 most frequent, drop those in unique_aids; return unique_aids
    followed by them, up to 20.

Ties: the notebook uses `Counter.most_common`, which keeps insertion order among equal counts.
That is reproduced by ranking ties by first appearance (in time order for history scores, in
list-concatenation order for co-visitation counts).

Padding: the notebook intends to pad short lists with the 20 most clicked (clicks) or ordered
(buys) items of the test week, but compares the integer `type` column with the strings
'clicks' / 'orders', so its padding lists are empty. Here padding is applied as intended, with
items already in the list skipped, and can be switched off to reproduce the notebook exactly.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

N = 20


@dataclass(frozen=True)
class RuleParams:
    """The notebook's values; configs/m1.toml repeats them so they can be changed per run."""

    n: int = N
    clicks_log_start: float = 0.1
    buys_log_start: float = 0.5
    buy2buy_bonus: float = 0.1
    type_weight: tuple[float, float, float] = (1.0, 6.0, 3.0)  # click, cart, order

    @classmethod
    def from_config(cls, section: dict) -> RuleParams:
        return cls(
            n=int(section["n"]),
            clicks_log_start=float(section["clicks_log_start"]),
            buys_log_start=float(section["buys_log_start"]),
            buy2buy_bonus=float(section["buy2buy_bonus"]),
            type_weight=tuple(float(x) for x in section["type_weight"]),
        )


DEFAULT = RuleParams()


def popular(events: pl.DataFrame, type_code: int, n: int = N) -> list[int]:
    """The n most frequent items among events of one type; ties broken by smaller aid."""
    return (
        events.filter(pl.col("type") == type_code)
        .group_by("aid")
        .agg(c=pl.len())
        .sort(["c", "aid"], descending=[True, False])
        .head(n)["aid"]
        .to_list()
    )


def popularity_predictions(sessions: pl.DataFrame, events: pl.DataFrame) -> pl.DataFrame:
    """The popularity rung: every session gets the most clicked / carted / ordered items."""
    lists = {name: popular(events, code) for code, name in enumerate(("clicks", "carts", "orders"))}
    return sessions.select("session").with_columns(
        **{name: pl.lit(items, dtype=pl.List(pl.Int32)) for name, items in lists.items()}
    )


def _ordered_history(history: pl.DataFrame) -> pl.DataFrame:
    """Events in time order (ts, then file order) with index i and session length n."""
    return (
        history.sort(["session", "ts", "pos"])
        .with_columns(
            i=pl.int_range(pl.len(), dtype=pl.Int32).over("session"),
            n=pl.len().over("session").cast(pl.Int32),
        )
        .select("session", "aid", "type", "i", "n")
    )


def _unique_recent(events: pl.DataFrame) -> pl.DataFrame:
    """Unique items per session, most recent first: columns session, aid, urank."""
    return (
        events.group_by("session", "aid")
        .agg(last=pl.col("i").max())
        .sort(["session", "last"], descending=[False, True])
        .with_columns(urank=pl.int_range(pl.len(), dtype=pl.Int32).over("session"))
        .select("session", "aid", "urank")
    )


def _history_scores(h: pl.DataFrame, start: float, p: RuleParams) -> pl.DataFrame:
    """Sum of (2^(start + (1 - start) * i / (n - 1)) - 1) * type_weight per (session, aid),
    i.e. np.logspace(start, 1, n, base=2) - 1, with the first event index as tie-breaker."""
    frac = pl.when(pl.col("n") > 1).then(pl.col("i") / (pl.col("n") - 1)).otherwise(0.0)
    w = pl.lit(2.0).pow(start + (1.0 - start) * frac) - 1.0
    tw = pl.col("type").replace_strict(dict(enumerate(p.type_weight)), return_dtype=pl.Float64)
    return h.group_by("session", "aid").agg(score=(w * tw).sum(), first=pl.col("i").min())


def _top_n(scored: pl.DataFrame, n: int = N) -> pl.DataFrame:
    """Top n per session by score desc, then first appearance asc; adds slot 0..n-1."""
    return (
        scored.sort(["session", "score", "first"], descending=[False, True, False])
        .with_columns(slot=pl.int_range(pl.len(), dtype=pl.Int32).over("session"))
        .filter(pl.col("slot") < n)
        .select("session", "aid", "slot")
    )


def _covisit_candidates(
    unique: pl.DataFrame, matrix: pl.DataFrame, rank_col: str, offset: int = 0
) -> pl.DataFrame:
    """Concatenated co-visitation lists: (session, aid, seq) with seq the position in the
    concatenation (source item rank first, then rank inside the list)."""
    return unique.join(matrix, left_on="aid", right_on="aid_x").select(
        "session",
        pl.col("aid_y").alias("aid"),
        seq=offset + pl.col(rank_col).cast(pl.Int64) * 1000 + pl.col("rank").cast(pl.Int64),
    )


def _most_common_minus_history(
    cands: pl.DataFrame, unique: pl.DataFrame, n_unique: pl.DataFrame, n: int
) -> pl.DataFrame:
    """Counter(cands).most_common(n), then drop history items, then keep n - n_unique."""
    counted = cands.group_by("session", "aid").agg(
        score=pl.len().cast(pl.Float64), first=pl.col("seq").min()
    )
    top = _top_n(counted, n)
    top = top.join(unique.select("session", "aid"), on=["session", "aid"], how="anti")
    return (
        top.sort("session", "slot")
        .with_columns(k=pl.int_range(pl.len(), dtype=pl.Int32).over("session"))
        .join(n_unique, on="session")
        .filter(pl.col("k") < n - pl.col("nu"))
        .select("session", "aid", slot=pl.col("nu") + pl.col("k"))
    )


def _assemble(
    sessions: pl.DataFrame, ranked: pl.DataFrame, pad: list[int], name: str, n: int
) -> pl.DataFrame:
    """Lists in slot order, then `pad` items not already in the list, up to n in total."""
    if pad:
        have = ranked.group_by("session").agg(nh=pl.len().cast(pl.Int32))
        pad_rows = (
            sessions.select("session")
            .join(
                pl.DataFrame(
                    {"aid": pad, "p": range(len(pad))}, schema={"aid": pl.Int32, "p": pl.Int32}
                ),
                how="cross",
            )
            .join(ranked.select("session", "aid"), on=["session", "aid"], how="anti")
            .join(have, on="session", how="left")
            .with_columns(pl.col("nh").fill_null(0))
            .sort("session", "p")
            .with_columns(
                slot=pl.col("nh") + pl.int_range(pl.len(), dtype=pl.Int32).over("session")
            )
            .filter(pl.col("slot") < n)
            .select("session", "aid", "slot")
        )
        ranked = pl.concat([ranked.select("session", "aid", "slot"), pad_rows])
    lists = (
        ranked.sort("session", "slot")
        .group_by("session", maintain_order=True)
        .agg(pl.col("aid").cast(pl.Int32).alias(name))
    )
    return (
        sessions.select("session")
        .join(lists, on="session", how="left")
        .with_columns(pl.col(name).fill_null(pl.lit([], dtype=pl.List(pl.Int32))))
    )


def suggest_clicks(
    history: pl.DataFrame, clicks_matrix: pl.DataFrame, pad: list[int], p: RuleParams = DEFAULT
) -> pl.DataFrame:
    """Click predictions for every session in `history` (ts in seconds)."""
    h = _ordered_history(history)
    unique = _unique_recent(h)
    n_unique = unique.group_by("session").agg(nu=pl.len().cast(pl.Int32))
    long_ids = n_unique.filter(pl.col("nu") >= p.n).select("session")
    short = n_unique.filter(pl.col("nu") < p.n)

    long_ranked = _top_n(
        _history_scores(h.join(long_ids, on="session"), p.clicks_log_start, p), p.n
    )
    short_unique = unique.join(short.select("session"), on="session")
    cands = _covisit_candidates(short_unique, clicks_matrix, "urank")
    short_ranked = pl.concat(
        [
            short_unique.select("session", "aid", slot=pl.col("urank")),
            _most_common_minus_history(cands, short_unique, short, p.n),
        ]
    )
    sessions = n_unique.select("session").sort("session")
    return _assemble(sessions, pl.concat([long_ranked, short_ranked]), pad, "clicks", p.n)


def suggest_buys(
    history: pl.DataFrame,
    carts_orders_matrix: pl.DataFrame,
    buy2buy_matrix: pl.DataFrame,
    pad: list[int],
    p: RuleParams = DEFAULT,
) -> pl.DataFrame:
    """Cart and order predictions (the same list) for every session in `history`."""
    h = _ordered_history(history)
    unique = _unique_recent(h)
    unique_buys = _unique_recent(h.filter(pl.col("type").is_in([1, 2]))).rename({"urank": "brank"})
    n_unique = unique.group_by("session").agg(nu=pl.len().cast(pl.Int32))
    long_ids = n_unique.filter(pl.col("nu") >= p.n).select("session")
    short = n_unique.filter(pl.col("nu") < p.n)

    # Sessions with >= n unique items: history score plus a bonus per buy2buy occurrence.
    hist = _history_scores(h.join(long_ids, on="session"), p.buys_log_start, p)
    n_events = h.group_by("session").agg(n=pl.len().cast(pl.Int64))
    b2b = (
        _covisit_candidates(unique_buys.join(long_ids, on="session"), buy2buy_matrix, "brank")
        .group_by("session", "aid")
        .agg(extra=(pl.len() * p.buy2buy_bonus).cast(pl.Float64), seq=pl.col("seq").min())
        .join(n_events, on="session")
    )
    long_scored = (
        hist.join(b2b, on=["session", "aid"], how="full", coalesce=True)
        .with_columns(
            score=pl.col("score").fill_null(0.0) + pl.col("extra").fill_null(0.0),
            # New items enter the Counter after all history items, in buy2buy order.
            first=pl.coalesce(pl.col("first").cast(pl.Int64), pl.col("n") + pl.col("seq")),
        )
        .select("session", "aid", "score", "first")
    )
    long_ranked = _top_n(long_scored, p.n)

    # Sessions with < 20 unique items: carts_orders lists of unique_aids, then buy2buy lists.
    short_unique = unique.join(short.select("session"), on="session")
    c2 = _covisit_candidates(short_unique, carts_orders_matrix, "urank")
    c3 = _covisit_candidates(
        unique_buys.join(short.select("session"), on="session"),
        buy2buy_matrix,
        "brank",
        offset=10**9,
    )
    short_ranked = pl.concat(
        [
            short_unique.select("session", "aid", slot=pl.col("urank")),
            _most_common_minus_history(pl.concat([c2, c3]), short_unique, short, p.n),
        ]
    )
    sessions = n_unique.select("session").sort("session")
    return _assemble(sessions, pl.concat([long_ranked, short_ranked]), pad, "buys", p.n)


def covisit_predictions(
    history: pl.DataFrame,
    matrices: dict[str, pl.DataFrame],
    pad_clicks: list[int],
    pad_orders: list[int],
    p: RuleParams = DEFAULT,
) -> pl.DataFrame:
    """Prediction frame for gvcr.metrics: clicks, and the buys list as both carts and orders."""
    clicks = suggest_clicks(history, matrices["clicks"], pad_clicks, p)
    buys = suggest_buys(history, matrices["carts_orders"], matrices["buy2buy"], pad_orders, p)
    return clicks.join(buys, on="session", how="full", coalesce=True).select(
        "session", "clicks", carts=pl.col("buys"), orders=pl.col("buys")
    )
