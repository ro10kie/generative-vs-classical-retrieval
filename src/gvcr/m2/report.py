"""Milestone 2's tables, built from result files (never typed by hand)."""

from __future__ import annotations

import polars as pl


def specgr_table(record: dict) -> pl.DataFrame:
    """The data counts next to SpecGR's Table A2 and its item order (results/m2/dataset/)."""
    return pl.DataFrame(
        [{"count": name, **{k: str(v) for k, v in row.items()}} for name, row in
         record["specgr_comparison"].items()]
    )  # fmt: skip


def case_count_table(record: dict) -> pl.DataFrame:
    """Rows, cases and the counts of 8.3-b and 8.3-g per period."""
    return pl.DataFrame(
        [{"period": period, **block} for period, block in record["case_counts"]["periods"].items()],
        strict=False,
    )


def item_text_table(record: dict) -> pl.DataFrame:
    text = record["item_text"]
    return pl.DataFrame(
        [{"items": group, **text[group]} for group in
         ("all_items", "items_with_training_row", "items_without_training_row")]
    )  # fmt: skip
