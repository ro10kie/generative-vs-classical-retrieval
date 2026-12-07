"""Data preparation of milestone 2: what scripts/m2_prepare.py and notebooks/m2_01 call.

Converts and checks the split files (gvcr.m2.data; for the smoke configuration, builds the
stand-in, gvcr.m2.smoke), then counts without any prediction (docs/design.md, 8.3-i, step 1):
the cases and their unseen share against SpecGR's Table A2 (8.3-b), the same-timestamp cases
(8.3-g), the cases the history cap cuts, and the items with a title and a description (8.2).
It also checks every case's history, as the harness builds it, against the official files'
history column, and measures how far the order of ASINs follows when an item first occurs
(the reason items are numbered by a hash, 8.3-f). Everything goes to
<results_dir>/dataset/<category>.json.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl

from gvcr.m2.data import PERIODS, M2Paths, convert, item_text_counts, read_split_files
from gvcr.m2.harness import PERIOD_CODE, Dataset, case_counts, cases, load_dataset
from gvcr.m2.heldout import log_count_read
from gvcr.m2.published import SPECGR_ITEM_ORDER, SPECGR_TABLE_A2
from gvcr.m2.smoke import make_smoke_data
from gvcr.provenance import code_digest, provenance, write_result


def compare_with_specgr(category: str, counts: dict) -> dict:
    """Our counts, rounded as SpecGR's Table A2 gives them, next to the table, and the item
    counts next to SpecGR's configuration files."""
    items, periods = counts["items"], counts["periods"]
    ours = {
        "items_k": round(items["all"] / 1000, 1),
        "unseen_items_share": round(items["without_training_row"] / items["all"], 3),
        "train_examples_k": round(periods["train"]["cases"] / 1000, 1),
        "valid_cases_k": round(periods["valid"]["cases"] / 1000, 1),
        "valid_unseen_share": round(periods["valid"]["unseen_share"], 3),
        "test_cases_k": round(periods["test"]["cases"] / 1000, 1),
        "test_unseen_share": round(periods["test"]["unseen_share"], 3),
    }
    table = SPECGR_TABLE_A2.get(category, {})
    out = {
        name: {"ours": value, "specgr": table.get(name), "matches": table.get(name) == value}
        for name, value in ours.items()
    }
    order = SPECGR_ITEM_ORDER.get(category, {})
    for name, value in (
        ("train_items", items["with_training_row"]),
        ("valid_catalogue", items["valid_catalogue"]),
    ):
        out[name] = {"ours": value, "specgr": order.get(name), "matches": order.get(name) == value}
    return out


def history_check(paths: M2Paths, ds: Dataset, cap: int) -> dict:
    """Per period: every case's history as the harness builds it (cut to `cap`) against the last
    `cap` items of the history column of the row it comes from in the official files. A case
    is matched to its row by user and item, which identify a row (8.3-a)."""
    items = pl.read_parquet(paths.items).select("parent_asin", "item")
    users = pl.read_parquet(paths.users)
    raw = read_split_files({p: paths.split_file(p) for p in PERIODS})
    out = {}
    for code, period in enumerate(PERIODS):
        official = (
            raw.filter((pl.col("period") == code) & (pl.col("history") != ""))
            .with_row_index("row")
            .with_columns(token=pl.col("history").str.split(" ").list.tail(cap))
            .explode("token")
            .join(items, left_on="token", right_on="parent_asin", how="left", maintain_order="left")
            .group_by("row", maintain_order=True)
            .agg(pl.col("user_id").first(), pl.col("parent_asin").first(), official=pl.col("item"))
        )
        cs = cases(ds, period, cap)
        built = (
            pl.DataFrame({"user": cs.user, "item": cs.target, "n": cs.hist_len})
            .with_columns(pl.Series("history", cs.history).arr.to_list())
            .with_columns(built=pl.col("history").list.head(pl.col("n")))
            .join(users, on="user")
            .join(items, on="item")
        )
        joined = built.join(official, on=["user_id", "parent_asin"], how="inner")
        out[period] = {
            "cases": len(cs),
            "file_rows_with_history": official.height,
            "matched": joined.height,
            "mismatches": int((joined["built"] != joined["official"]).sum()),
        }
    return out


def history_lengths(ds: Dataset, caps: tuple[int, ...]) -> dict:
    """Per period: how long the cases' whole histories are, and what each cap cuts: the cases
    and the share of their history items left out (8.3-b). A case's whole history is its user's
    earlier rows, so its length is the row's position; no prediction is involved."""
    out = {}
    for period in PERIODS if ds.heldout else PERIODS[:2]:
        n = ds.pos[(ds.period == PERIOD_CODE[period]) & (ds.pos > 0)].astype(np.int64)
        out[period] = {
            "cases": len(n),
            "mean": float(n.mean()),
            "median": float(np.median(n)),
            "p90": float(np.quantile(n, 0.9)),
            "p99": float(np.quantile(n, 0.99)),
            "max": int(n.max()),
            "cut": {
                str(c): {
                    "cases": int((n > c).sum()),
                    "share_of_cases": float((n > c).mean()),
                    "share_of_history_items_left_out": float(np.maximum(n - c, 0).sum() / n.sum()),
                }
                for c in caps
            },
        }
    return out


def count_history_lengths(cfg: dict, caps: tuple[int, ...] = (20, 50)) -> dict:
    """`history_lengths` of the configured category over all three periods (the test period is
    read for counts, 8.3-i step 1, and the read is logged), written to
    <results_dir>/dataset/<category>-history-lengths.json."""
    ds = load_dataset(cfg, allow_heldout=True)
    lengths = history_lengths(ds, tuple(caps))
    log_count_read(cfg, f"history lengths and what caps {list(caps)} cut (8.3-b, 8.9-b)")
    category = cfg["data"]["category"]
    record = {"experiment": "m2_history_lengths", "category": category, "periods": lengths,
              **provenance(cfg, seed=None)}  # fmt: skip
    write_result(
        Path(cfg["paths"]["results_dir"]) / "dataset" / f"{category}-history-lengths.json", record
    )
    return lengths


def require_histories_match(out: dict) -> None:
    """Raise unless every case was matched to its row of the official files and every history
    equals the official one (the inner joins of history_check drop what they cannot match)."""
    bad = {
        period: b
        for period, b in out.items()
        if b["mismatches"] or not b["cases"] == b["file_rows_with_history"] == b["matched"]
    }
    if bad:
        raise ValueError(f"histories differ from the official files: {bad}")


def item_order(items: pl.DataFrame) -> dict:
    """Spearman correlation of an item's first interaction with the order of its ASIN string
    and with its index (the hash order), and the share of items without a training row among
    the last tenth and the first half of the ASIN order."""
    df = items.with_columns(asin_rank=pl.col("parent_asin").rank("ordinal"))
    n = df.height
    no_row = pl.col("train_rows") == 0
    return {
        "spearman_first_ts_asin_order": df.select(
            pl.corr("asin_rank", "first_ts", method="spearman")
        ).item(),
        "spearman_first_ts_item_index": df.select(
            pl.corr("item", "first_ts", method="spearman")
        ).item(),
        "share_without_training_row_last_tenth_of_asin_order": df.filter(
            pl.col("asin_rank") > n - n // 10
        )
        .select(no_row.mean())
        .item(),
        "share_without_training_row_first_half_of_asin_order": df.filter(
            pl.col("asin_rank") <= n // 2
        )
        .select(no_row.mean())
        .item(),
    }


def prepare(cfg: dict, force: bool = False, log: Callable[[str], None] | None = None) -> dict:
    """Convert and check the configured category, count its cases and item text, and write the
    record (<results_dir>/dataset/<category>.json). `log(what)` records a read of the test
    period for counts (8.3-i, step 1); by default it is appended to the held-out log. A run on
    Modal passes a list's `append` instead, and its caller appends the reads to the local log
    (gvcr.m2.modal_app.prepare_data)."""
    if log is None:

        def log(what: str) -> None:
            log_count_read(cfg, what)

    paths = M2Paths.from_config(cfg)
    conversion = make_smoke_data(cfg, force) if cfg.get("smoke") else convert(cfg, force)
    # The test period is read for counts without any prediction (8.3-i, step 1), and logged.
    ds = load_dataset(cfg, allow_heldout=True)
    cap = int(cfg["eval"]["history_cap"])
    counts = case_counts(ds, cap)
    log("case counts: cases, unseen share, cut, same-timestamp (8.3-b, 8.3-g)")
    # The smoke stand-in has no split files of its own to check against.
    histories = None if cfg.get("smoke") else history_check(paths, ds, cap)
    if histories is not None:
        log("check: every case's history against the official history column")
        require_histories_match(histories)
    # The smoke stand-in has no metadata of its own; its items are items of the real category.
    meta_dir = Path(cfg["smoke_data"]["source_data_dir"]) if cfg.get("smoke") else paths.data
    meta_file = M2Paths(meta_dir, paths.results, paths.category).meta_file
    record = {
        "experiment": "m2_data",
        "category": paths.category,
        "history_cap": cap,
        "conversion": conversion,
        "case_counts": counts,
        "specgr_comparison": compare_with_specgr(paths.category, counts),
        "history_check": histories,
        "item_order": item_order(pl.read_parquet(paths.items)),
        "item_text": item_text_counts(meta_file, pl.read_parquet(paths.items)),
        "code_digest": code_digest("m2/data", "m2/harness", "m2/smoke", "m2/prepare"),
        **provenance(cfg, seed=None),
    }
    write_result(paths.results / "dataset" / f"{paths.category}.json", record)
    return record
